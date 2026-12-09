"""Triton PagedAttention with Query-Side Adjoint RoPE (FP16/BF16/FP8/INT8/INT4).

Features:
- Query-side Adjoint RoPE R(-Delta_b) in registers with `prev_delta` caching (skips
  redundant cos/sin loads & rotations across contiguous blocks of the same chunk).
- GQA-Grouped + Split-KV (FlashDecoding) kernel for high SM occupancy at small batch
  sizes and up to 8x lower KV HBM reads on GQA models (Qwen2.5, Llama-3, Gemma-2).
- Split-KV support across FP16/BF16, FP8, INT8, and INT4 (K8g/V32g).
- Native FP16 and BF16 support, 64-bit physical block indexing (>2 GiB pools),
  optional attention logit softcapping (Gemma-2), and sliding-window masking.
"""

import math
from typing import Optional, Tuple
import torch
import triton
import triton.language as tl


@triton.jit
def _triton_splitkv_reduce_kernel(
    Mid_out_ptr,    # (B, H, NUM_SPLITS, HEAD_DIM) FP32
    Mid_m_ptr,      # (B, H, NUM_SPLITS) FP32
    Mid_l_ptr,      # (B, H, NUM_SPLITS) FP32
    Out_ptr,        # (B, H, 1, HEAD_DIM) FP16/BF16
    stride_mob, stride_moh, stride_mos, stride_mod,
    stride_mmb, stride_mmh, stride_mms,
    stride_mlb, stride_mlh, stride_mls,
    stride_ob, stride_oh, stride_om, stride_od,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)

    m_global = -float("inf")
    l_global = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    m_base = Mid_m_ptr + cur_batch * stride_mmb + cur_head * stride_mmh
    l_base = Mid_l_ptr + cur_batch * stride_mlb + cur_head * stride_mlh
    o_base = Mid_out_ptr + cur_batch * stride_mob + cur_head * stride_moh + offs_d * stride_mod

    for s in range(NUM_SPLITS):
        l_s = tl.load(l_base + s * stride_mls)
        if l_s > 0.0:
            m_s = tl.load(m_base + s * stride_mms)
            o_s = tl.load(o_base + s * stride_mos)
            m_new = tl.maximum(m_global, m_s)
            w_prev = tl.exp(m_global - m_new)
            w_s = tl.exp(m_s - m_new)
            acc = acc * w_prev + o_s * w_s
            l_global = l_global * w_prev + l_s * w_s
            m_global = m_new

    l_safe = tl.where(l_global > 0.0, l_global, 1.0)
    out = (acc / l_safe).to(Out_ptr.dtype.element_ty)
    out_offset = cur_batch * stride_ob + cur_head * stride_oh + offs_d * stride_od
    tl.store(Out_ptr + out_offset, out)


@triton.jit
def _triton_adjoint_paged_attn_decode_kernel(
    Q_ptr,              # (batch_size, num_heads, 1, head_dim) FP16/BF16
    K_pool_ptr,         # (max_blocks, num_kv_heads, BLOCK_SIZE, head_dim) FP16/BF16
    V_pool_ptr,         # (max_blocks, num_kv_heads, BLOCK_SIZE, head_dim) FP16/BF16
    Out_ptr,            # (batch_size, num_heads, 1, head_dim) FP16/BF16
    Block_table_ptr,    # (batch_size, max_blocks_per_seq) INT32
    Offset_table_ptr,   # (batch_size, max_blocks_per_seq) INT32
    Block_start_ptr,    # (batch_size, max_blocks_per_seq) INT32
    Valid_lens_ptr,     # (batch_size, max_blocks_per_seq) INT32
    Seq_lens_ptr,       # (batch_size,) INT32
    Cos_cache_ptr,      # (max_delta_span, head_dim) FP16/BF16
    Sin_cache_ptr,      # (max_delta_span, head_dim) FP16/BF16
    sm_scale: tl.constexpr,
    delta_bias: tl.constexpr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_btb, stride_btn,
    stride_otb, stride_otn,
    stride_bsb, stride_bsn,
    stride_vlb, stride_vln,
    stride_cos_d, stride_cos_dim,
    stride_sin_d, stride_sin_dim,
    num_total_blocks: int,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SOFTCAP: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    IS_FP8: tl.constexpr = False,
):
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    kv_head = cur_head // (num_heads // num_kv_heads)

    seq_len = tl.load(Seq_lens_ptr + cur_batch)
    if seq_len <= 0:
        return

    offs_d = tl.arange(0, HEAD_DIM)
    rot_idx = (offs_d + HEAD_DIM // 2) % HEAD_DIM
    rot_sign = tl.where(offs_d < HEAD_DIM // 2, -1.0, 1.0).to(tl.float32)

    q_offset = cur_batch * stride_qb + cur_head * stride_qh + offs_d * stride_qd
    q_rot_offset = cur_batch * stride_qb + cur_head * stride_qh + rot_idx * stride_qd
    q = tl.load(Q_ptr + q_offset).to(tl.float32)
    q_rot = (tl.load(Q_ptr + q_rot_offset).to(tl.float32)) * rot_sign

    m_prev = -float("inf")
    l_prev = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
    offs_n = tl.arange(0, BLOCK_SIZE)

    prev_delta = tl.full([], -2147483647, tl.int32)
    q_adj = tl.zeros([HEAD_DIM], dtype=tl.float32)
    win_start = seq_len - SLIDING_WINDOW if SLIDING_WINDOW > 0 else 0

    for b in range(num_total_blocks):
        blk_start = tl.load(Block_start_ptr + cur_batch * stride_bsb + b * stride_bsn)
        valid_len = tl.load(Valid_lens_ptr + cur_batch * stride_vlb + b * stride_vln)
        in_window = (blk_start + valid_len > win_start) if SLIDING_WINDOW > 0 else True
        if (blk_start < seq_len and valid_len > 0) and in_window:
            phys_block = tl.load(Block_table_ptr + cur_batch * stride_btb + b * stride_btn).to(tl.int64)
            delta = tl.load(Offset_table_ptr + cur_batch * stride_otb + b * stride_otn)

            if delta != prev_delta:
                delta_row = delta + delta_bias
                cos_val = tl.load(Cos_cache_ptr + delta_row * stride_cos_d + offs_d * stride_cos_dim).to(tl.float32)
                sin_val = tl.load(Sin_cache_ptr + delta_row * stride_sin_d + offs_d * stride_sin_dim).to(tl.float32)
                q_adj = q * cos_val - q_rot * sin_val
                prev_delta = delta

            token_indices = blk_start + offs_n
            valid_mask = (offs_n < valid_len) & (token_indices < seq_len)
            if SLIDING_WINDOW > 0:
                valid_mask = valid_mask & (token_indices >= win_start)
            k_mask = valid_mask[:, None]

            k_ptrs = (
                K_pool_ptr
                + phys_block * stride_kb
                + kv_head * stride_kh
                + offs_n[:, None] * stride_kn
                + offs_d[None, :] * stride_kd
            )
            k = tl.load(k_ptrs, mask=k_mask, other=0.0).to(tl.float32)

            scores = tl.sum(k * q_adj[None, :], 1) * sm_scale
            if SOFTCAP > 0.0:
                x_cap = scores / SOFTCAP
                x_abs = tl.where(x_cap >= 0.0, x_cap, -x_cap)
                e_neg = tl.exp(-2.0 * x_abs)
                t_abs = (1.0 - e_neg) / (1.0 + e_neg)
                scores = SOFTCAP * tl.where(x_cap >= 0.0, t_abs, -t_abs)
            scores = tl.where(valid_mask, scores, -float("inf"))

            m_curr = tl.max(scores, 0)
            m_new = tl.maximum(m_prev, m_curr)
            p = tl.exp(scores - m_new)
            p = tl.where(valid_mask, p, 0.0)

            alpha = tl.exp(m_prev - m_new)
            l_new = alpha * l_prev + tl.sum(p, 0)

            v_ptrs = (
                V_pool_ptr
                + phys_block * stride_vb
                + kv_head * stride_vh
                + offs_n[:, None] * stride_vn
                + offs_d[None, :] * stride_vd
            )
            v = tl.load(v_ptrs, mask=k_mask, other=0.0).to(tl.float32)
            v_out = tl.sum(p[:, None] * v, 0)

            acc = acc * alpha + v_out
            m_prev = m_new
            l_prev = l_new

    l_safe = tl.where(l_prev > 0.0, l_prev, 1.0)
    out = (acc / l_safe).to(Out_ptr.dtype.element_ty)

    out_offset = cur_batch * stride_ob + cur_head * stride_oh + offs_d * stride_od
    tl.store(Out_ptr + out_offset, out)


@triton.jit
def _triton_adjoint_paged_attn_gqa_splitkv_kernel(
    Q_ptr,              # (B, H, 1, D) FP16/BF16
    K_pool_ptr,         # (max_blocks, KVH, BLOCK_SIZE, D) FP16/BF16
    V_pool_ptr,         # (max_blocks, KVH, BLOCK_SIZE, D) FP16/BF16
    Mid_out_ptr,        # (B, H, NUM_SPLITS, D) FP32 (or Out_ptr when NUM_SPLITS==1)
    Mid_m_ptr,          # (B, H, NUM_SPLITS) FP32
    Mid_l_ptr,          # (B, H, NUM_SPLITS) FP32
    Block_table_ptr,    # (B, max_blocks) INT32
    Offset_table_ptr,   # (B, max_blocks) INT32
    Block_start_ptr,    # (B, max_blocks) INT32
    Valid_lens_ptr,     # (B, max_blocks) INT32
    Seq_lens_ptr,       # (B,) INT32
    Cos_cache_ptr,      # (max_delta_span, D) FP16/BF16
    Sin_cache_ptr,      # (max_delta_span, D) FP16/BF16
    sm_scale: tl.constexpr,
    delta_bias: tl.constexpr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_mob, stride_moh, stride_mos, stride_mod,
    stride_mmb, stride_mmh, stride_mms,
    stride_mlb, stride_mlh, stride_mls,
    stride_btb, stride_btn,
    stride_otb, stride_otn,
    stride_bsb, stride_bsn,
    stride_vlb, stride_vln,
    stride_cos_d, stride_cos_dim,
    stride_sin_d, stride_sin_dim,
    num_total_blocks: int,
    GQA_GROUP: tl.constexpr,
    G_TILE: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SOFTCAP: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    USE_TF32: tl.constexpr,
):
    """GQA-Grouped + Split-KV (FlashDecoding) Adjoint PagedAttention.

    Loads each physical K and V block ONCE across all GQA query heads sharing
    `kv_head`, and splits the block loop across `NUM_SPLITS` threadblocks to
    maximize SM occupancy at low batch sizes and long contexts.
    """
    cur_batch = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)

    seq_len = tl.load(Seq_lens_ptr + cur_batch)
    offs_g = tl.arange(0, G_TILE)
    g_mask = offs_g < GQA_GROUP
    cur_heads = kv_head * GQA_GROUP + offs_g
    offs_d = tl.arange(0, HEAD_DIM)

    if seq_len <= 0:
        if NUM_SPLITS > 1:
            tl.store(Mid_m_ptr + cur_batch * stride_mmb + cur_heads * stride_mmh + split_id * stride_mms, -float("inf"), mask=g_mask)
            tl.store(Mid_l_ptr + cur_batch * stride_mlb + cur_heads * stride_mlh + split_id * stride_mls, 0.0, mask=g_mask)
        return

    blocks_per_split = (num_total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    b_start = split_id * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, num_total_blocks)

    rot_idx = (offs_d + HEAD_DIM // 2) % HEAD_DIM
    rot_sign = tl.where(offs_d < HEAD_DIM // 2, -1.0, 1.0).to(tl.float32)

    q_base = Q_ptr + cur_batch * stride_qb + cur_heads[:, None] * stride_qh
    q_mask = g_mask[:, None]
    q = tl.load(q_base + offs_d[None, :] * stride_qd, mask=q_mask, other=0.0).to(tl.float32)
    q_rot = tl.load(q_base + rot_idx[None, :] * stride_qd, mask=q_mask, other=0.0).to(tl.float32) * rot_sign[None, :]

    m_prev = tl.full([G_TILE], -float("inf"), dtype=tl.float32)
    l_prev = tl.zeros([G_TILE], dtype=tl.float32)
    acc = tl.zeros([G_TILE, HEAD_DIM], dtype=tl.float32)
    offs_n = tl.arange(0, BLOCK_SIZE)

    prev_delta = tl.full([], -2147483647, tl.int32)
    q_adj = tl.zeros([G_TILE, HEAD_DIM], dtype=tl.float32)
    win_start = seq_len - SLIDING_WINDOW if SLIDING_WINDOW > 0 else 0

    for b in range(b_start, b_end):
        blk_start = tl.load(Block_start_ptr + cur_batch * stride_bsb + b * stride_bsn)
        valid_len = tl.load(Valid_lens_ptr + cur_batch * stride_vlb + b * stride_vln)
        in_window = (blk_start + valid_len > win_start) if SLIDING_WINDOW > 0 else True
        if (blk_start < seq_len and valid_len > 0) and in_window:
            phys_block = tl.load(Block_table_ptr + cur_batch * stride_btb + b * stride_btn).to(tl.int64)
            delta = tl.load(Offset_table_ptr + cur_batch * stride_otb + b * stride_otn)

            if delta != prev_delta:
                delta_row = delta + delta_bias
                cos_val = tl.load(Cos_cache_ptr + delta_row * stride_cos_d + offs_d * stride_cos_dim).to(tl.float32)
                sin_val = tl.load(Sin_cache_ptr + delta_row * stride_sin_d + offs_d * stride_sin_dim).to(tl.float32)
                q_adj = q * cos_val[None, :] - q_rot * sin_val[None, :]
                prev_delta = delta

            token_indices = blk_start + offs_n
            valid_mask = (offs_n < valid_len) & (token_indices < seq_len)
            if SLIDING_WINDOW > 0:
                valid_mask = valid_mask & (token_indices >= win_start)
            kv_mask = valid_mask[:, None]

            k_ptrs = (
                K_pool_ptr
                + phys_block * stride_kb
                + kv_head * stride_kh
                + offs_n[:, None] * stride_kn
                + offs_d[None, :] * stride_kd
            )
            k = tl.load(k_ptrs, mask=kv_mask, other=0.0)

            # Tensor Core MMA: (G_TILE, HEAD_DIM) x (HEAD_DIM, BLOCK_SIZE) -> (G_TILE, BLOCK_SIZE)
            if USE_TF32:
                scores = tl.dot(q_adj, tl.trans(k.to(tl.float32)), input_precision="tf32") * sm_scale
            else:
                scores = tl.dot(q_adj, tl.trans(k.to(tl.float32)), input_precision="ieee") * sm_scale

            if SOFTCAP > 0.0:
                x_cap = scores / SOFTCAP
                x_abs = tl.where(x_cap >= 0.0, x_cap, -x_cap)
                e_neg = tl.exp(-2.0 * x_abs)
                t_abs = (1.0 - e_neg) / (1.0 + e_neg)
                scores = SOFTCAP * tl.where(x_cap >= 0.0, t_abs, -t_abs)

            scores = tl.where(valid_mask[None, :], scores, -float("inf"))

            m_curr = tl.max(scores, axis=1)
            m_new = tl.maximum(m_prev, m_curr)
            p = tl.exp(scores - m_new[:, None])
            p = tl.where(valid_mask[None, :], p, 0.0)

            alpha = tl.exp(m_prev - m_new)
            alpha = tl.where(m_new > -float("inf"), alpha, 0.0)
            l_new = alpha * l_prev + tl.sum(p, axis=1)

            v_ptrs = (
                V_pool_ptr
                + phys_block * stride_vb
                + kv_head * stride_vh
                + offs_n[:, None] * stride_vn
                + offs_d[None, :] * stride_vd
            )
            v = tl.load(v_ptrs, mask=kv_mask, other=0.0)
            if USE_TF32:
                v_out = tl.dot(p, v.to(tl.float32), input_precision="tf32")
            else:
                v_out = tl.dot(p, v.to(tl.float32), input_precision="ieee")

            acc = acc * alpha[:, None] + v_out
            m_prev = m_new
            l_prev = l_new

    if NUM_SPLITS == 1:
        l_safe = tl.where(l_prev > 0.0, l_prev, 1.0)
        out = (acc / l_safe[:, None]).to(Mid_out_ptr.dtype.element_ty)
        out_ptrs = Mid_out_ptr + cur_batch * stride_mob + cur_heads[:, None] * stride_moh + offs_d[None, :] * stride_mod
        tl.store(out_ptrs, out, mask=g_mask[:, None])
    else:
        out_ptrs = (
            Mid_out_ptr
            + cur_batch * stride_mob
            + cur_heads[:, None] * stride_moh
            + split_id * stride_mos
            + offs_d[None, :] * stride_mod
        )
        tl.store(out_ptrs, acc, mask=g_mask[:, None])
        tl.store(Mid_m_ptr + cur_batch * stride_mmb + cur_heads * stride_mmh + split_id * stride_mms, m_prev, mask=g_mask)
        tl.store(Mid_l_ptr + cur_batch * stride_mlb + cur_heads * stride_mlh + split_id * stride_mls, l_prev, mask=g_mask)


_GLOBAL_COS_SIN_CACHE = {}
_INV_FREQ_SIG_CACHE = {}
_DEVICE_BF16_CACHE = {}
_DEVICE_SM_COUNT_CACHE = {}


def resolve_effective_delta_bias(
    delta_bias: int,
    offset_tables: torch.Tensor,
    trust_delta_bias: bool = False,
) -> int:
    """Resolve safe RoPE delta table half-span without host sync during CUDA graph capture."""
    if trust_delta_bias or (offset_tables.is_cuda and torch.cuda.is_current_stream_capturing()):
        return int(delta_bias)
    max_abs_delta = int(offset_tables.abs().max().item()) if offset_tables.numel() > 0 else 0
    return max(int(delta_bias), max_abs_delta + 32)


def get_cos_sin_cache(
    head_dim: int,
    base: float = 10000.0,
    max_delta: int = 32768,
    device: torch.device = torch.device("cuda:0"),
    dtype: torch.dtype = torch.float16,
    inv_freq: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Retrieves or builds cached cos/sin tables for Adjoint RoPE deltas [-max_delta, max_delta].

    Supports custom `inv_freq` (Llama-3.1/3.2 smooth scaling, YaRN) and both FP16/BF16 dtypes.
    Avoids per-call GPU->CPU `.item()` syncs so CUDA Graph capture and eager decode stay sync-free.
    """
    dev = torch.device(device)
    freq_sig = None
    if inv_freq is not None:
        # Fast sync-free lookup by (tensor object id, data_ptr, numel, device)
        fast_k = (id(inv_freq), int(inv_freq.data_ptr()), int(inv_freq.numel()), dev)
        freq_sig = _INV_FREQ_SIG_CACHE.get(fast_k)
        if freq_sig is None:
            if inv_freq.is_cuda and torch.cuda.is_current_stream_capturing():
                freq_sig = ("ptr", int(inv_freq.data_ptr()), int(inv_freq.numel()))
            else:
                freq_sig = (float(inv_freq[0].item()), float(inv_freq[-1].item()), int(inv_freq.numel()))
                _INV_FREQ_SIG_CACHE[fast_k] = freq_sig

    key_typed = (head_dim, float(base), max_delta, dev, dtype, freq_sig)
    if key_typed in _GLOBAL_COS_SIN_CACHE:
        return _GLOBAL_COS_SIN_CACHE[key_typed]

    # Check legacy 4-tuple cache populated by model engines with custom inv_freq
    # Never satisfy a float32 request by upcasting a lower-precision float16/bfloat16 cache!
    legacy_key = (head_dim, float(base), max_delta, dev)
    if freq_sig is None and legacy_key in _GLOBAL_COS_SIN_CACHE:
        cos_l, sin_l, db_l = _GLOBAL_COS_SIN_CACHE[legacy_key]
        if cos_l.dtype == dtype:
            return cos_l, sin_l, db_l
        if dtype != torch.float32 or cos_l.dtype == torch.float32:
            cos_c, sin_c = cos_l.to(dtype), sin_l.to(dtype)
            _GLOBAL_COS_SIN_CACHE[key_typed] = (cos_c, sin_c, db_l)
            return cos_c, sin_c, db_l

    delta_bias = max_delta
    deltas = torch.arange(-max_delta, max_delta + 1, device=dev, dtype=torch.float32)

    if inv_freq is not None:
        angles = deltas.unsqueeze(-1) * inv_freq.to(device=dev, dtype=torch.float32).unsqueeze(0)
        angles = torch.cat([angles, angles], dim=-1)
        cos = torch.cos(angles).to(dtype=dtype)
        sin = torch.sin(angles).to(dtype=dtype)
    else:
        from dag_kv.core.rope_adjoint import compute_rope_angles
        cos, sin = compute_rope_angles(deltas, head_dim, base=base, device=dev, dtype=dtype)

    _GLOBAL_COS_SIN_CACHE[key_typed] = (cos, sin, delta_bias)
    if freq_sig is None and dtype == torch.float16:
        _GLOBAL_COS_SIN_CACHE[legacy_key] = (cos, sin, delta_bias)
    return cos, sin, delta_bias


def _supports_native_bf16(device: torch.device) -> bool:
    """Returns True if CUDA device natively supports PTX .bf16 instructions (Ampere sm_80+)."""
    dev = torch.device(device)
    cached = _DEVICE_BF16_CACHE.get(dev)
    if cached is not None:
        return cached
    try:
        res = torch.cuda.get_device_capability(dev)[0] >= 8
    except Exception:
        res = False
    _DEVICE_BF16_CACHE[dev] = res
    return res


def _choose_num_splits(batch_size: int, num_heads_grid: int, max_blocks: int, device: torch.device) -> int:
    """Heuristically chooses FlashDecoding Split-KV factor based on SM occupancy and block count."""
    if max_blocks < 32:
        return 1
    dev = torch.device(device)
    sm_count = _DEVICE_SM_COUNT_CACHE.get(dev)
    if sm_count is None:
        try:
            sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
        except Exception:
            sm_count = 68
        _DEVICE_SM_COUNT_CACHE[dev] = sm_count
    active_ctas = batch_size * num_heads_grid
    if active_ctas >= sm_count * 2:
        return 1
    target_splits = max(1, (sm_count * 2) // max(1, active_ctas))
    max_useful_splits = max(1, max_blocks // 16)
    splits = min(target_splits, max_useful_splits, 16)
    # Round down to power of 2 for clean codegen caching
    p = 1
    while p * 2 <= splits:
        p *= 2
    return p


def triton_adjoint_paged_attention(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    offset_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: Optional[float] = None,
    base: float = 10000.0,
    block_start_tables: Optional[torch.Tensor] = None,
    valid_lens_tables: Optional[torch.Tensor] = None,
    delta_bias: int = 32768,
    attn_logit_softcapping: float = 0.0,
    sliding_window: int = 0,
    inv_freq: Optional[torch.Tensor] = None,
    num_splits: Optional[int] = None,
    return_lse: bool = False,
    trust_delta_bias: bool = False,
):
    assert q.dtype in (torch.float16, torch.bfloat16), f"Expected FP16 or BF16 q, got {q.dtype}"
    assert k_pool.dtype == q.dtype and v_pool.dtype == q.dtype, (
        f"Mismatched dtypes: q={q.dtype}, k_pool={k_pool.dtype}, v_pool={v_pool.dtype}"
    )
    if q.dtype == torch.bfloat16 and not _supports_native_bf16(q.device):
        raise RuntimeError(f"Native Triton BF16 requires sm_80+; device {q.device} is sm_{torch.cuda.get_device_capability(q.device)[0]}{torch.cuda.get_device_capability(q.device)[1]}")

    batch_size, num_heads, q_len, head_dim = q.shape
    assert q_len == 1, "Decode PagedAttention expects q_len == 1"
    num_kv_heads = k_pool.shape[1]
    block_size = k_pool.shape[2]
    max_blocks = block_tables.shape[1]
    gqa_group = num_heads // num_kv_heads

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    block_tables = block_tables.to(torch.int32).contiguous()
    offset_tables = offset_tables.to(torch.int32).contiguous()
    seq_lens = seq_lens.to(torch.int32).contiguous()

    if block_start_tables is None:
        block_start_tables = (
            torch.arange(max_blocks, device=q.device, dtype=torch.int32) * block_size
        ).unsqueeze(0).expand(batch_size, -1).contiguous()
    else:
        block_start_tables = block_start_tables.to(torch.int32).contiguous()

    if valid_lens_tables is None:
        valid_lens_tables = torch.clamp(
            seq_lens.unsqueeze(1) - block_start_tables, min=0, max=block_size
        ).to(torch.int32).contiguous()
    else:
        valid_lens_tables = valid_lens_tables.to(torch.int32).contiguous()

    eff_bias = resolve_effective_delta_bias(delta_bias, offset_tables, trust_delta_bias=trust_delta_bias)
    cos_cache, sin_cache, delta_bias_val = get_cos_sin_cache(
        head_dim=head_dim, base=base, max_delta=eff_bias,
        device=q.device, dtype=q.dtype, inv_freq=inv_freq,
    )

    out = torch.empty_like(q)

    # Use GQA-Grouped + Split-KV kernel when block_size >= 16 (or >= 8 when return_lse) and (long context or explicit split)
    splits = num_splits if num_splits is not None else _choose_num_splits(batch_size, num_kv_heads, max_blocks, q.device)
    if return_lse and splits < 2:
        splits = 2
    use_gqa_splitkv = (
        (block_size >= 16 or (return_lse and block_size >= 8))
        and gqa_group <= 32
        and (splits > 1 or (max_blocks >= 32 and gqa_group >= 4) or num_splits is not None or return_lse)
    )

    if use_gqa_splitkv:
        g_tile = 16 if gqa_group <= 16 else 32
        use_tf32 = _supports_native_bf16(q.device)
        cos_f32, sin_f32, delta_bias_val = get_cos_sin_cache(
            head_dim=head_dim, base=base, max_delta=eff_bias,
            device=q.device, dtype=torch.float32, inv_freq=inv_freq,
        )
        with torch.cuda.device(q.device):
            if splits == 1:
                dummy_m = torch.empty((1,), dtype=torch.float32, device=q.device)
                dummy_l = torch.empty((1,), dtype=torch.float32, device=q.device)
                _triton_adjoint_paged_attn_gqa_splitkv_kernel[(batch_size, num_kv_heads, 1)](
                    q, k_pool, v_pool, out, dummy_m, dummy_l,
                    block_tables, offset_tables, block_start_tables, valid_lens_tables, seq_lens,
                    cos_f32, sin_f32,
                    sm_scale=sm_scale, delta_bias=delta_bias_val,
                    stride_qb=q.stride(0), stride_qh=q.stride(1), stride_qm=q.stride(2), stride_qd=q.stride(3),
                    stride_kb=k_pool.stride(0), stride_kh=k_pool.stride(1), stride_kn=k_pool.stride(2), stride_kd=k_pool.stride(3),
                    stride_vb=v_pool.stride(0), stride_vh=v_pool.stride(1), stride_vn=v_pool.stride(2), stride_vd=v_pool.stride(3),
                    stride_mob=out.stride(0), stride_moh=out.stride(1), stride_mos=0, stride_mod=out.stride(3),
                    stride_mmb=0, stride_mmh=0, stride_mms=0,
                    stride_mlb=0, stride_mlh=0, stride_mls=0,
                    stride_btb=block_tables.stride(0), stride_btn=block_tables.stride(1),
                    stride_otb=offset_tables.stride(0), stride_otn=offset_tables.stride(1),
                    stride_bsb=block_start_tables.stride(0), stride_bsn=block_start_tables.stride(1),
                    stride_vlb=valid_lens_tables.stride(0), stride_vln=valid_lens_tables.stride(1),
                    stride_cos_d=cos_f32.stride(0), stride_cos_dim=cos_f32.stride(1),
                    stride_sin_d=sin_f32.stride(0), stride_sin_dim=sin_f32.stride(1),
                    num_total_blocks=max_blocks,
                    GQA_GROUP=gqa_group, G_TILE=g_tile, NUM_SPLITS=1,
                    BLOCK_SIZE=block_size, HEAD_DIM=head_dim,
                    SOFTCAP=float(attn_logit_softcapping),
                    SLIDING_WINDOW=int(sliding_window),
                    USE_TF32=use_tf32,
                    num_warps=4, num_stages=2,
                )
            else:
                mid_out = torch.empty((batch_size, num_heads, splits, head_dim), dtype=torch.float32, device=q.device)
                mid_m = torch.empty((batch_size, num_heads, splits), dtype=torch.float32, device=q.device)
                mid_l = torch.empty((batch_size, num_heads, splits), dtype=torch.float32, device=q.device)
                _triton_adjoint_paged_attn_gqa_splitkv_kernel[(batch_size, num_kv_heads, splits)](
                    q, k_pool, v_pool, mid_out, mid_m, mid_l,
                    block_tables, offset_tables, block_start_tables, valid_lens_tables, seq_lens,
                    cos_f32, sin_f32,
                    sm_scale=sm_scale, delta_bias=delta_bias_val,
                    stride_qb=q.stride(0), stride_qh=q.stride(1), stride_qm=q.stride(2), stride_qd=q.stride(3),
                    stride_kb=k_pool.stride(0), stride_kh=k_pool.stride(1), stride_kn=k_pool.stride(2), stride_kd=k_pool.stride(3),
                    stride_vb=v_pool.stride(0), stride_vh=v_pool.stride(1), stride_vn=v_pool.stride(2), stride_vd=v_pool.stride(3),
                    stride_mob=mid_out.stride(0), stride_moh=mid_out.stride(1), stride_mos=mid_out.stride(2), stride_mod=mid_out.stride(3),
                    stride_mmb=mid_m.stride(0), stride_mmh=mid_m.stride(1), stride_mms=mid_m.stride(2),
                    stride_mlb=mid_l.stride(0), stride_mlh=mid_l.stride(1), stride_mls=mid_l.stride(2),
                    stride_btb=block_tables.stride(0), stride_btn=block_tables.stride(1),
                    stride_otb=offset_tables.stride(0), stride_otn=offset_tables.stride(1),
                    stride_bsb=block_start_tables.stride(0), stride_bsn=block_start_tables.stride(1),
                    stride_vlb=valid_lens_tables.stride(0), stride_vln=valid_lens_tables.stride(1),
                    stride_cos_d=cos_f32.stride(0), stride_cos_dim=cos_f32.stride(1),
                    stride_sin_d=sin_f32.stride(0), stride_sin_dim=sin_f32.stride(1),
                    num_total_blocks=max_blocks,
                    GQA_GROUP=gqa_group, G_TILE=g_tile, NUM_SPLITS=splits,
                    BLOCK_SIZE=block_size, HEAD_DIM=head_dim,
                    SOFTCAP=float(attn_logit_softcapping),
                    SLIDING_WINDOW=int(sliding_window),
                    USE_TF32=use_tf32,
                    num_warps=4, num_stages=2,
                )
                _triton_splitkv_reduce_kernel[(batch_size, num_heads)](
                    mid_out, mid_m, mid_l, out,
                    mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
                    mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
                    mid_l.stride(0), mid_l.stride(1), mid_l.stride(2),
                    out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                    NUM_SPLITS=splits, HEAD_DIM=head_dim,
                    num_warps=2,
                )
                if return_lse:
                    m_max = mid_m.max(dim=-1, keepdim=True).values
                    valid_m = m_max > -float("inf")
                    scaled_l = torch.where(
                        valid_m & (mid_m > -float("inf")),
                        mid_l * torch.exp(torch.where(valid_m, mid_m - m_max, torch.zeros_like(mid_m))),
                        torch.zeros_like(mid_l),
                    )
                    l_sum = scaled_l.sum(dim=-1)
                    lse = torch.where(
                        l_sum > 0.0,
                        m_max.squeeze(-1) + torch.log(l_sum),
                        torch.full_like(l_sum, -float("inf")),
                    ).unsqueeze(-1)
                    return out, lse
        return out

    grid = (batch_size, num_heads)
    with torch.cuda.device(q.device):
        _triton_adjoint_paged_attn_decode_kernel[grid](
            q, k_pool, v_pool, out,
            block_tables, offset_tables, block_start_tables, valid_lens_tables, seq_lens,
            cos_cache, sin_cache,
            sm_scale=sm_scale,
            delta_bias=delta_bias_val,
            stride_qb=q.stride(0), stride_qh=q.stride(1), stride_qm=q.stride(2), stride_qd=q.stride(3),
            stride_kb=k_pool.stride(0), stride_kh=k_pool.stride(1), stride_kn=k_pool.stride(2), stride_kd=k_pool.stride(3),
            stride_vb=v_pool.stride(0), stride_vh=v_pool.stride(1), stride_vn=v_pool.stride(2), stride_vd=v_pool.stride(3),
            stride_ob=out.stride(0), stride_oh=out.stride(1), stride_om=out.stride(2), stride_od=out.stride(3),
            stride_btb=block_tables.stride(0), stride_btn=block_tables.stride(1),
            stride_otb=offset_tables.stride(0), stride_otn=offset_tables.stride(1),
            stride_bsb=block_start_tables.stride(0), stride_bsn=block_start_tables.stride(1),
            stride_vlb=valid_lens_tables.stride(0), stride_vln=valid_lens_tables.stride(1),
            stride_cos_d=cos_cache.stride(0), stride_cos_dim=cos_cache.stride(1),
            stride_sin_d=sin_cache.stride(0), stride_sin_dim=sin_cache.stride(1),
            num_total_blocks=max_blocks,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            BLOCK_SIZE=block_size,
            HEAD_DIM=head_dim,
            SOFTCAP=float(attn_logit_softcapping),
            SLIDING_WINDOW=int(sliding_window),
            num_warps=4,
            num_stages=2,
        )

    return out


def torch_adjoint_paged_attention_reference(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    offset_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: Optional[float] = None,
    base: float = 10000.0,
) -> torch.Tensor:
    from dag_kv.core.rope_adjoint import apply_adjoint_rope

    batch_size, num_heads, q_len, head_dim = q.shape
    num_kv_heads = k_pool.shape[1]
    block_size = k_pool.shape[2]
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    out = torch.zeros_like(q)
    gqa_ratio = num_heads // num_kv_heads

    for b in range(batch_size):
        slen = seq_lens[b].item()
        if slen <= 0:
            continue
        num_blocks = (slen + block_size - 1) // block_size

        for h in range(num_heads):
            kv_h = h // gqa_ratio
            q_vec = q[b, h, 0]

            all_scores = []
            all_v = []

            for blk_idx in range(num_blocks):
                phys_id = block_tables[b, blk_idx].item()
                delta = offset_tables[b, blk_idx].item()
                valid_tokens = min(block_size, slen - blk_idx * block_size)

                q_adj = apply_adjoint_rope(q_vec, delta, dim=head_dim, base=base).view(1, head_dim)
                k_blk = k_pool[phys_id, kv_h, :valid_tokens]
                v_blk = v_pool[phys_id, kv_h, :valid_tokens]

                score_blk = (q_adj * k_blk).sum(dim=-1).view(-1) * sm_scale
                all_scores.append(score_blk)
                all_v.append(v_blk)

            scores_cat = torch.cat(all_scores, dim=0)
            v_cat = torch.cat(all_v, dim=0)

            probs = torch.softmax(scores_cat.to(torch.float32), dim=-1).to(q.dtype)
            out_vec = (probs.unsqueeze(-1) * v_cat).sum(dim=0)
            out[b, h, 0] = out_vec

    return out


@triton.jit
def _triton_adjoint_paged_attn_int4_decode_kernel(
    Q_ptr,              # (batch_size, num_heads, 1, head_dim) FP16/BF16
    K_pool_ptr,         # (max_blocks, num_kv_heads, BLOCK_SIZE, head_dim // 2) UINT8
    V_pool_ptr,         # (max_blocks, num_kv_heads, BLOCK_SIZE, head_dim // 2) UINT8
    K_scale_ptr,        # (max_blocks, num_kv_heads, BLOCK_SIZE, K_NG) FP16/BF16
    V_scale_ptr,        # (max_blocks, num_kv_heads, BLOCK_SIZE, V_NG) FP16/BF16
    Out_ptr,            # (B, H, 1, D) or Mid_out (B, H, NUM_SPLITS, D)
    Mid_m_ptr,          # (B, H, NUM_SPLITS) FP32
    Mid_l_ptr,          # (B, H, NUM_SPLITS) FP32
    Block_table_ptr,    # (batch_size, max_blocks_per_seq) INT32
    Offset_table_ptr,   # (batch_size, max_blocks_per_seq) INT32
    Block_start_ptr,    # (batch_size, max_blocks_per_seq) INT32
    Valid_lens_ptr,     # (batch_size, max_blocks_per_seq) INT32
    Seq_lens_ptr,       # (batch_size,) INT32
    Cos_cache_ptr,      # (max_delta_span, head_dim) FP16/BF16
    Sin_cache_ptr,      # (max_delta_span, head_dim) FP16/BF16
    sm_scale: tl.constexpr,
    delta_bias: tl.constexpr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ksb, stride_ksh, stride_ksn, stride_ksg,
    stride_vsb, stride_vsh, stride_vsn, stride_vsg,
    stride_ob, stride_oh, stride_os, stride_od,
    stride_mmb, stride_mmh, stride_mms,
    stride_mlb, stride_mlh, stride_mls,
    stride_btb, stride_btn,
    stride_otb, stride_otn,
    stride_bsb, stride_bsn,
    stride_vlb, stride_vln,
    stride_cos_d, stride_cos_dim,
    stride_sin_d, stride_sin_dim,
    num_total_blocks: int,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    K_GROUP_HALF_DIM: tl.constexpr,
    V_GROUP_HALF_DIM: tl.constexpr,
    SOFTCAP: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    IS_FP8: tl.constexpr = False,
):
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    split_id = tl.program_id(2)
    kv_head = cur_head // (num_heads // num_kv_heads)

    seq_len = tl.load(Seq_lens_ptr + cur_batch)
    if seq_len <= 0:
        if NUM_SPLITS > 1:
            tl.store(Mid_m_ptr + cur_batch * stride_mmb + cur_head * stride_mmh + split_id * stride_mms, -float("inf"))
            tl.store(Mid_l_ptr + cur_batch * stride_mlb + cur_head * stride_mlh + split_id * stride_mls, 0.0)
        return

    blocks_per_split = (num_total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    b_start = split_id * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, num_total_blocks)

    HALF_DIM: tl.constexpr = HEAD_DIM // 2
    offs_half = tl.arange(0, HALF_DIM)
    k_group_idx = offs_half // K_GROUP_HALF_DIM
    v_group_idx = offs_half // V_GROUP_HALF_DIM
    offs_even = offs_half * 2
    offs_odd = offs_half * 2 + 1

    rot_idx_even = (offs_even + HALF_DIM) % HEAD_DIM
    rot_sign_even = tl.where(offs_even < HALF_DIM, -1.0, 1.0).to(tl.float32)

    rot_idx_odd = (offs_odd + HALF_DIM) % HEAD_DIM
    rot_sign_odd = tl.where(offs_odd < HALF_DIM, -1.0, 1.0).to(tl.float32)

    q_even = tl.load(Q_ptr + cur_batch * stride_qb + cur_head * stride_qh + offs_even * stride_qd).to(tl.float32)
    q_rot_even = (tl.load(Q_ptr + cur_batch * stride_qb + cur_head * stride_qh + rot_idx_even * stride_qd).to(tl.float32)) * rot_sign_even

    q_odd = tl.load(Q_ptr + cur_batch * stride_qb + cur_head * stride_qh + offs_odd * stride_qd).to(tl.float32)
    q_rot_odd = (tl.load(Q_ptr + cur_batch * stride_qb + cur_head * stride_qh + rot_idx_odd * stride_qd).to(tl.float32)) * rot_sign_odd

    m_prev = -float("inf")
    l_prev = 0.0
    acc_even = tl.zeros([HALF_DIM], dtype=tl.float32)
    acc_odd = tl.zeros([HALF_DIM], dtype=tl.float32)
    offs_n = tl.arange(0, BLOCK_SIZE)

    prev_delta = tl.full([], -2147483647, tl.int32)
    q_adj_even = tl.zeros([HALF_DIM], dtype=tl.float32)
    q_adj_odd = tl.zeros([HALF_DIM], dtype=tl.float32)
    win_start = seq_len - SLIDING_WINDOW if SLIDING_WINDOW > 0 else 0

    for b in range(b_start, b_end):
        blk_start = tl.load(Block_start_ptr + cur_batch * stride_bsb + b * stride_bsn)
        valid_len = tl.load(Valid_lens_ptr + cur_batch * stride_vlb + b * stride_vln)
        in_window = (blk_start + valid_len > win_start) if SLIDING_WINDOW > 0 else True
        if (blk_start < seq_len and valid_len > 0) and in_window:
            phys_block = tl.load(Block_table_ptr + cur_batch * stride_btb + b * stride_btn).to(tl.int64)
            delta = tl.load(Offset_table_ptr + cur_batch * stride_otb + b * stride_otn)

            if delta != prev_delta:
                delta_row = delta + delta_bias
                cos_even = tl.load(Cos_cache_ptr + delta_row * stride_cos_d + offs_even * stride_cos_dim).to(tl.float32)
                sin_even = tl.load(Sin_cache_ptr + delta_row * stride_sin_d + offs_even * stride_sin_dim).to(tl.float32)
                cos_odd = tl.load(Cos_cache_ptr + delta_row * stride_cos_d + offs_odd * stride_cos_dim).to(tl.float32)
                sin_odd = tl.load(Sin_cache_ptr + delta_row * stride_sin_d + offs_odd * stride_sin_dim).to(tl.float32)
                q_adj_even = q_even * cos_even - q_rot_even * sin_even
                q_adj_odd = q_odd * cos_odd - q_rot_odd * sin_odd
                prev_delta = delta

            token_indices = blk_start + offs_n
            valid_mask = (offs_n < valid_len) & (token_indices < seq_len)
            if SLIDING_WINDOW > 0:
                valid_mask = valid_mask & (token_indices >= win_start)
            k_mask = valid_mask[:, None]

            k_ptrs = (
                K_pool_ptr
                + phys_block * stride_kb
                + kv_head * stride_kh
                + offs_n[:, None] * stride_kn
                + offs_half[None, :] * stride_kd
            )
            k_packed = tl.load(k_ptrs, mask=k_mask, other=0)

            k_scale_ptrs = (
                K_scale_ptr
                + phys_block * stride_ksb
                + kv_head * stride_ksh
                + offs_n[:, None] * stride_ksn
                + k_group_idx[None, :] * stride_ksg
            )
            k_scales = tl.load(k_scale_ptrs, mask=k_mask, other=0.0).to(tl.float32)

            k_low = ((k_packed & 0x0F).to(tl.int32) - 8).to(tl.float32) * k_scales
            k_high = (((k_packed >> 4) & 0x0F).to(tl.int32) - 8).to(tl.float32) * k_scales

            dot_even = tl.sum(k_low * q_adj_even[None, :], 1)
            dot_odd = tl.sum(k_high * q_adj_odd[None, :], 1)
            scores = (dot_even + dot_odd) * sm_scale
            if SOFTCAP > 0.0:
                x_cap = scores / SOFTCAP
                x_abs = tl.where(x_cap >= 0.0, x_cap, -x_cap)
                e_neg = tl.exp(-2.0 * x_abs)
                t_abs = (1.0 - e_neg) / (1.0 + e_neg)
                scores = SOFTCAP * tl.where(x_cap >= 0.0, t_abs, -t_abs)
            scores = tl.where(valid_mask, scores, -float("inf"))

            m_curr = tl.max(scores, 0)
            m_new = tl.maximum(m_prev, m_curr)
            p = tl.exp(scores - m_new)
            p = tl.where(valid_mask, p, 0.0)

            alpha = tl.exp(m_prev - m_new)
            l_new = alpha * l_prev + tl.sum(p, 0)

            v_ptrs = (
                V_pool_ptr
                + phys_block * stride_vb
                + kv_head * stride_vh
                + offs_n[:, None] * stride_vn
                + offs_half[None, :] * stride_vd
            )
            v_packed = tl.load(v_ptrs, mask=k_mask, other=0)

            v_scale_ptrs = (
                V_scale_ptr
                + phys_block * stride_vsb
                + kv_head * stride_vsh
                + offs_n[:, None] * stride_vsn
                + v_group_idx[None, :] * stride_vsg
            )
            v_scales = tl.load(v_scale_ptrs, mask=k_mask, other=0.0).to(tl.float32)

            v_low = ((v_packed & 0x0F).to(tl.int32) - 8).to(tl.float32) * v_scales
            v_high = (((v_packed >> 4) & 0x0F).to(tl.int32) - 8).to(tl.float32) * v_scales

            acc_even = alpha * acc_even + tl.sum(p[:, None] * v_low, 0)
            acc_odd = alpha * acc_odd + tl.sum(p[:, None] * v_high, 0)

            m_prev = m_new
            l_prev = l_new

    if NUM_SPLITS == 1:
        if l_prev > 0.0:
            acc_even = acc_even / l_prev
            acc_odd = acc_odd / l_prev
        out_even_offset = cur_batch * stride_ob + cur_head * stride_oh + offs_even * stride_od
        out_odd_offset = cur_batch * stride_ob + cur_head * stride_oh + offs_odd * stride_od
        tl.store(Out_ptr + out_even_offset, acc_even.to(Out_ptr.dtype.element_ty))
        tl.store(Out_ptr + out_odd_offset, acc_odd.to(Out_ptr.dtype.element_ty))
    else:
        base_o = cur_batch * stride_ob + cur_head * stride_oh + split_id * stride_os
        tl.store(Out_ptr + base_o + offs_even * stride_od, acc_even)
        tl.store(Out_ptr + base_o + offs_odd * stride_od, acc_odd)
        tl.store(Mid_m_ptr + cur_batch * stride_mmb + cur_head * stride_mmh + split_id * stride_mms, m_prev)
        tl.store(Mid_l_ptr + cur_batch * stride_mlb + cur_head * stride_mlh + split_id * stride_mls, l_prev)


def triton_adjoint_paged_attention_int4(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_tables: torch.Tensor,
    offset_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: Optional[float] = None,
    base: float = 10000.0,
    block_start_tables: Optional[torch.Tensor] = None,
    valid_lens_tables: Optional[torch.Tensor] = None,
    delta_bias: int = 32768,
    attn_logit_softcapping: float = 0.0,
    sliding_window: int = 0,
    inv_freq: Optional[torch.Tensor] = None,
    num_splits: Optional[int] = None,
    return_lse: bool = False,
    trust_delta_bias: bool = False,
):
    """Fused INT4 Adjoint PagedAttention with SRAM dequantization and Split-KV."""
    assert q.dtype in (torch.float16, torch.bfloat16), f"q must be float16 or bfloat16, got {q.dtype}"
    assert k_pool.dtype == torch.uint8 and v_pool.dtype == torch.uint8

    orig_dtype = q.dtype
    cdt = q.dtype if (q.dtype == torch.float16 or (q.dtype == torch.bfloat16 and _supports_native_bf16(q.device))) else torch.float16
    q = q if q.dtype == cdt else q.to(cdt)

    batch_size, num_heads, q_len, head_dim = q.shape
    assert q_len == 1, "Decode PagedAttention expects q_len == 1"
    num_kv_heads = k_pool.shape[1]
    block_size = k_pool.shape[2]
    max_blocks = block_tables.shape[1]

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    block_tables = block_tables.to(torch.int32).contiguous()
    offset_tables = offset_tables.to(torch.int32).contiguous()
    seq_lens = seq_lens.to(torch.int32).contiguous()

    if block_start_tables is None:
        block_start_tables = (
            torch.arange(max_blocks, device=q.device, dtype=torch.int32) * block_size
        ).unsqueeze(0).expand(batch_size, -1).contiguous()
    else:
        block_start_tables = block_start_tables.to(torch.int32).contiguous()

    if valid_lens_tables is None:
        valid_lens_tables = torch.clamp(
            seq_lens.unsqueeze(1) - block_start_tables, min=0, max=block_size
        ).to(torch.int32).contiguous()
    else:
        valid_lens_tables = valid_lens_tables.to(torch.int32).contiguous()

    cos_cache, sin_cache, delta_bias_val = get_cos_sin_cache(
        head_dim=head_dim, base=base, max_delta=delta_bias,
        device=q.device, dtype=q.dtype, inv_freq=inv_freq,
    )

    k_scales_s = k_scales.unsqueeze(-1) if k_scales.dim() == 3 else k_scales
    v_scales_s = v_scales.unsqueeze(-1) if v_scales.dim() == 3 else v_scales
    if k_scales_s.dtype != q.dtype:
        k_scales_s = k_scales_s.to(dtype=q.dtype)
    if v_scales_s.dtype != q.dtype:
        v_scales_s = v_scales_s.to(dtype=q.dtype)
    k_group_half_dim = (head_dim // 2) // k_scales_s.shape[-1]
    v_group_half_dim = (head_dim // 2) // v_scales_s.shape[-1]

    out = torch.empty_like(q)
    splits = num_splits if num_splits is not None else _choose_num_splits(batch_size, num_heads, max_blocks, q.device)

    with torch.cuda.device(q.device):
        if splits == 1:
            dummy_m = torch.empty((1,), dtype=torch.float32, device=q.device)
            dummy_l = torch.empty((1,), dtype=torch.float32, device=q.device)
            _triton_adjoint_paged_attn_int4_decode_kernel[(batch_size, num_heads, 1)](
                q, k_pool, v_pool, k_scales_s, v_scales_s, out, dummy_m, dummy_l,
                block_tables, offset_tables, block_start_tables, valid_lens_tables, seq_lens,
                cos_cache, sin_cache,
                sm_scale=sm_scale, delta_bias=delta_bias_val,
                stride_qb=q.stride(0), stride_qh=q.stride(1), stride_qm=q.stride(2), stride_qd=q.stride(3),
                stride_kb=k_pool.stride(0), stride_kh=k_pool.stride(1), stride_kn=k_pool.stride(2), stride_kd=k_pool.stride(3),
                stride_vb=v_pool.stride(0), stride_vh=v_pool.stride(1), stride_vn=v_pool.stride(2), stride_vd=v_pool.stride(3),
                stride_ksb=k_scales_s.stride(0), stride_ksh=k_scales_s.stride(1), stride_ksn=k_scales_s.stride(2), stride_ksg=k_scales_s.stride(3),
                stride_vsb=v_scales_s.stride(0), stride_vsh=v_scales_s.stride(1), stride_vsn=v_scales_s.stride(2), stride_vsg=v_scales_s.stride(3),
                stride_ob=out.stride(0), stride_oh=out.stride(1), stride_os=0, stride_od=out.stride(3),
                stride_mmb=0, stride_mmh=0, stride_mms=0,
                stride_mlb=0, stride_mlh=0, stride_mls=0,
                stride_btb=block_tables.stride(0), stride_btn=block_tables.stride(1),
                stride_otb=offset_tables.stride(0), stride_otn=offset_tables.stride(1),
                stride_bsb=block_start_tables.stride(0), stride_bsn=block_start_tables.stride(1),
                stride_vlb=valid_lens_tables.stride(0), stride_vln=valid_lens_tables.stride(1),
                stride_cos_d=cos_cache.stride(0), stride_cos_dim=cos_cache.stride(1),
                stride_sin_d=sin_cache.stride(0), stride_sin_dim=sin_cache.stride(1),
                num_total_blocks=max_blocks, num_heads=num_heads, num_kv_heads=num_kv_heads,
                NUM_SPLITS=1, BLOCK_SIZE=block_size, HEAD_DIM=head_dim,
                K_GROUP_HALF_DIM=k_group_half_dim, V_GROUP_HALF_DIM=v_group_half_dim,
                SOFTCAP=float(attn_logit_softcapping), SLIDING_WINDOW=int(sliding_window),
                num_warps=4, num_stages=2,
            )
        else:
            mid_out = torch.empty((batch_size, num_heads, splits, head_dim), dtype=torch.float32, device=q.device)
            mid_m = torch.empty((batch_size, num_heads, splits), dtype=torch.float32, device=q.device)
            mid_l = torch.empty((batch_size, num_heads, splits), dtype=torch.float32, device=q.device)
            _triton_adjoint_paged_attn_int4_decode_kernel[(batch_size, num_heads, splits)](
                q, k_pool, v_pool, k_scales_s, v_scales_s, mid_out, mid_m, mid_l,
                block_tables, offset_tables, block_start_tables, valid_lens_tables, seq_lens,
                cos_cache, sin_cache,
                sm_scale=sm_scale, delta_bias=delta_bias_val,
                stride_qb=q.stride(0), stride_qh=q.stride(1), stride_qm=q.stride(2), stride_qd=q.stride(3),
                stride_kb=k_pool.stride(0), stride_kh=k_pool.stride(1), stride_kn=k_pool.stride(2), stride_kd=k_pool.stride(3),
                stride_vb=v_pool.stride(0), stride_vh=v_pool.stride(1), stride_vn=v_pool.stride(2), stride_vd=v_pool.stride(3),
                stride_ksb=k_scales_s.stride(0), stride_ksh=k_scales_s.stride(1), stride_ksn=k_scales_s.stride(2), stride_ksg=k_scales_s.stride(3),
                stride_vsb=v_scales_s.stride(0), stride_vsh=v_scales_s.stride(1), stride_vsn=v_scales_s.stride(2), stride_vsg=v_scales_s.stride(3),
                stride_ob=mid_out.stride(0), stride_oh=mid_out.stride(1), stride_os=mid_out.stride(2), stride_od=mid_out.stride(3),
                stride_mmb=mid_m.stride(0), stride_mmh=mid_m.stride(1), stride_mms=mid_m.stride(2),
                stride_mlb=mid_l.stride(0), stride_mlh=mid_l.stride(1), stride_mls=mid_l.stride(2),
                stride_btb=block_tables.stride(0), stride_btn=block_tables.stride(1),
                stride_otb=offset_tables.stride(0), stride_otn=offset_tables.stride(1),
                stride_bsb=block_start_tables.stride(0), stride_bsn=block_start_tables.stride(1),
                stride_vlb=valid_lens_tables.stride(0), stride_vln=valid_lens_tables.stride(1),
                stride_cos_d=cos_cache.stride(0), stride_cos_dim=cos_cache.stride(1),
                stride_sin_d=sin_cache.stride(0), stride_sin_dim=sin_cache.stride(1),
                num_total_blocks=max_blocks, num_heads=num_heads, num_kv_heads=num_kv_heads,
                NUM_SPLITS=splits, BLOCK_SIZE=block_size, HEAD_DIM=head_dim,
                K_GROUP_HALF_DIM=k_group_half_dim, V_GROUP_HALF_DIM=v_group_half_dim,
                SOFTCAP=float(attn_logit_softcapping), SLIDING_WINDOW=int(sliding_window),
                num_warps=4, num_stages=2,
            )
            _triton_splitkv_reduce_kernel[(batch_size, num_heads)](
                mid_out, mid_m, mid_l, out,
                mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
                mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
                mid_l.stride(0), mid_l.stride(1), mid_l.stride(2),
                out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                NUM_SPLITS=splits, HEAD_DIM=head_dim,
                num_warps=2,
            )

    return out if out.dtype == orig_dtype else out.to(orig_dtype)


@triton.jit
def _triton_adjoint_paged_attn_int8_decode_kernel(
    Q_ptr,              # (batch_size, num_heads, 1, head_dim) FP16/BF16
    K_pool_ptr,         # (max_blocks, num_kv_heads, BLOCK_SIZE, head_dim) INT8 or FP8
    V_pool_ptr,         # (max_blocks, num_kv_heads, BLOCK_SIZE, head_dim) INT8 or FP8
    K_scale_ptr,        # (max_blocks, num_kv_heads, BLOCK_SIZE) FP16/BF16
    V_scale_ptr,        # (max_blocks, num_kv_heads, BLOCK_SIZE) FP16/BF16
    Out_ptr,            # (B, H, 1, D) or Mid_out (B, H, NUM_SPLITS, D)
    Mid_m_ptr,          # (B, H, NUM_SPLITS) FP32
    Mid_l_ptr,          # (B, H, NUM_SPLITS) FP32
    Block_table_ptr,    # (batch_size, max_blocks_per_seq) INT32
    Offset_table_ptr,   # (batch_size, max_blocks_per_seq) INT32
    Block_start_ptr,    # (batch_size, max_blocks_per_seq) INT32
    Valid_lens_ptr,     # (batch_size, max_blocks_per_seq) INT32
    Seq_lens_ptr,       # (batch_size,) INT32
    Cos_cache_ptr,      # (max_delta_span, head_dim) FP16/BF16
    Sin_cache_ptr,      # (max_delta_span, head_dim) FP16/BF16
    sm_scale: tl.constexpr,
    delta_bias: tl.constexpr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ksb, stride_ksh, stride_ksn,
    stride_vsb, stride_vsh, stride_vsn,
    stride_ob, stride_oh, stride_os, stride_od,
    stride_mmb, stride_mmh, stride_mms,
    stride_mlb, stride_mlh, stride_mls,
    stride_btb, stride_btn,
    stride_otb, stride_otn,
    stride_bsb, stride_bsn,
    stride_vlb, stride_vln,
    stride_cos_d, stride_cos_dim,
    stride_sin_d, stride_sin_dim,
    num_total_blocks: int,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SOFTCAP: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    IS_FP8: tl.constexpr = False,
):
    """Fused INT8/FP8 Adjoint PagedAttention decode kernel with Split-KV and delta caching."""
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    split_id = tl.program_id(2)
    kv_head = cur_head // (num_heads // num_kv_heads)

    seq_len = tl.load(Seq_lens_ptr + cur_batch)
    if seq_len <= 0:
        if NUM_SPLITS > 1:
            tl.store(Mid_m_ptr + cur_batch * stride_mmb + cur_head * stride_mmh + split_id * stride_mms, -float("inf"))
            tl.store(Mid_l_ptr + cur_batch * stride_mlb + cur_head * stride_mlh + split_id * stride_mls, 0.0)
        return

    blocks_per_split = (num_total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    b_start = split_id * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, num_total_blocks)

    HALF_DIM: tl.constexpr = HEAD_DIM // 2
    offs_d = tl.arange(0, HEAD_DIM)
    rot_idx = (offs_d + HALF_DIM) % HEAD_DIM
    rot_sign = tl.where(offs_d < HALF_DIM, -1.0, 1.0).to(tl.float32)

    q_vec = tl.load(Q_ptr + cur_batch * stride_qb + cur_head * stride_qh + offs_d * stride_qd).to(tl.float32)
    q_rot = tl.load(Q_ptr + cur_batch * stride_qb + cur_head * stride_qh + rot_idx * stride_qd).to(tl.float32) * rot_sign

    m_prev = -float("inf")
    l_prev = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
    offs_n = tl.arange(0, BLOCK_SIZE)

    prev_delta = tl.full([], -2147483647, tl.int32)
    q_adj = tl.zeros([HEAD_DIM], dtype=tl.float32)
    win_start = seq_len - SLIDING_WINDOW if SLIDING_WINDOW > 0 else 0

    for b in range(b_start, b_end):
        blk_start = tl.load(Block_start_ptr + cur_batch * stride_bsb + b * stride_bsn)
        valid_len = tl.load(Valid_lens_ptr + cur_batch * stride_vlb + b * stride_vln)
        in_window = (blk_start + valid_len > win_start) if SLIDING_WINDOW > 0 else True
        if (blk_start < seq_len and valid_len > 0) and in_window:
            phys_block = tl.load(Block_table_ptr + cur_batch * stride_btb + b * stride_btn).to(tl.int64)
            delta = tl.load(Offset_table_ptr + cur_batch * stride_otb + b * stride_otn)

            if delta != prev_delta:
                delta_row = delta + delta_bias
                cos_d = tl.load(Cos_cache_ptr + delta_row * stride_cos_d + offs_d * stride_cos_dim).to(tl.float32)
                sin_d = tl.load(Sin_cache_ptr + delta_row * stride_sin_d + offs_d * stride_sin_dim).to(tl.float32)
                q_adj = q_vec * cos_d - q_rot * sin_d
                prev_delta = delta

            token_indices = blk_start + offs_n
            valid_mask = (offs_n < valid_len) & (token_indices < seq_len)
            if SLIDING_WINDOW > 0:
                valid_mask = valid_mask & (token_indices >= win_start)
            kv_mask = valid_mask[:, None]

            k_ptrs = (
                K_pool_ptr
                + phys_block * stride_kb
                + kv_head * stride_kh
                + offs_n[:, None] * stride_kn
                + offs_d[None, :] * stride_kd
            )
            k_q = tl.load(k_ptrs, mask=kv_mask, other=0.0 if IS_FP8 else 0).to(tl.float32)

            k_scale_ptrs = (
                K_scale_ptr
                + phys_block * stride_ksb
                + kv_head * stride_ksh
                + offs_n * stride_ksn
            )
            k_scales = tl.load(k_scale_ptrs, mask=valid_mask, other=0.0).to(tl.float32)

            scores = tl.sum(k_q * q_adj[None, :], 1) * k_scales * sm_scale
            if SOFTCAP > 0.0:
                x_cap = scores / SOFTCAP
                x_abs = tl.where(x_cap >= 0.0, x_cap, -x_cap)
                e_neg = tl.exp(-2.0 * x_abs)
                t_abs = (1.0 - e_neg) / (1.0 + e_neg)
                scores = SOFTCAP * tl.where(x_cap >= 0.0, t_abs, -t_abs)
            scores = tl.where(valid_mask, scores, -float("inf"))

            m_curr = tl.max(scores, 0)
            m_new = tl.maximum(m_prev, m_curr)
            p = tl.exp(scores - m_new)
            p = tl.where(valid_mask, p, 0.0)

            alpha = tl.exp(m_prev - m_new)
            l_new = alpha * l_prev + tl.sum(p, 0)

            v_ptrs = (
                V_pool_ptr
                + phys_block * stride_vb
                + kv_head * stride_vh
                + offs_n[:, None] * stride_vn
                + offs_d[None, :] * stride_vd
            )
            v_q = tl.load(v_ptrs, mask=kv_mask, other=0.0 if IS_FP8 else 0).to(tl.float32)

            v_scale_ptrs = (
                V_scale_ptr
                + phys_block * stride_vsb
                + kv_head * stride_vsh
                + offs_n * stride_vsn
            )
            v_scales = tl.load(v_scale_ptrs, mask=valid_mask, other=0.0).to(tl.float32)

            p_scaled = p * v_scales
            acc = alpha * acc + tl.sum(p_scaled[:, None] * v_q, 0)

            m_prev = m_new
            l_prev = l_new

    if NUM_SPLITS == 1:
        if l_prev > 0.0:
            acc = acc / l_prev
        out_ptrs = Out_ptr + cur_batch * stride_ob + cur_head * stride_oh + offs_d * stride_od
        tl.store(out_ptrs, acc.to(Out_ptr.dtype.element_ty))
    else:
        out_ptrs = Out_ptr + cur_batch * stride_ob + cur_head * stride_oh + split_id * stride_os + offs_d * stride_od
        tl.store(out_ptrs, acc)
        tl.store(Mid_m_ptr + cur_batch * stride_mmb + cur_head * stride_mmh + split_id * stride_mms, m_prev)
        tl.store(Mid_l_ptr + cur_batch * stride_mlb + cur_head * stride_mlh + split_id * stride_mls, l_prev)


def triton_adjoint_paged_attention_int8(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_tables: torch.Tensor,
    offset_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: Optional[float] = None,
    base: float = 10000.0,
    block_start_tables: Optional[torch.Tensor] = None,
    valid_lens_tables: Optional[torch.Tensor] = None,
    delta_bias: int = 32768,
    attn_logit_softcapping: float = 0.0,
    sliding_window: int = 0,
    inv_freq: Optional[torch.Tensor] = None,
    num_splits: Optional[int] = None,
    return_lse: bool = False,
    trust_delta_bias: bool = False,
):
    """Fused INT8/FP8 Adjoint PagedAttention with in-SRAM dequantization and Split-KV."""
    assert q.is_cuda and k_pool.is_cuda and v_pool.is_cuda
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    valid_pool_dtypes = (torch.int8, fp8_dt) if fp8_dt is not None else (torch.int8,)
    assert k_pool.dtype in valid_pool_dtypes and v_pool.dtype in valid_pool_dtypes

    orig_dtype = q.dtype
    compute_dtype = q.dtype if (q.dtype == torch.float16 or (q.dtype == torch.bfloat16 and _supports_native_bf16(q.device))) else torch.float16
    q_in = q if q.dtype == compute_dtype else q.to(compute_dtype)

    batch_size, num_heads, _, head_dim = q_in.shape
    _, num_kv_heads, block_size, _ = k_pool.shape
    max_blocks = block_tables.shape[1]

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    block_tables = block_tables.to(torch.int32).contiguous()
    offset_tables = offset_tables.to(torch.int32).contiguous()
    seq_lens = seq_lens.to(torch.int32).contiguous()

    if block_start_tables is None:
        block_start_tables = (
            torch.arange(max_blocks, device=q.device, dtype=torch.int32).unsqueeze(0).expand(batch_size, -1)
            * block_size
        ).contiguous()
    else:
        block_start_tables = block_start_tables.to(torch.int32).contiguous()

    if valid_lens_tables is None:
        valid_lens_tables = torch.clamp(
            seq_lens.unsqueeze(1) - block_start_tables, min=0, max=block_size
        ).to(torch.int32).contiguous()
    else:
        valid_lens_tables = valid_lens_tables.to(torch.int32).contiguous()

    cos_cache, sin_cache, delta_bias_val = get_cos_sin_cache(
        head_dim=head_dim, base=base, max_delta=delta_bias,
        device=q.device, dtype=compute_dtype, inv_freq=inv_freq,
    )

    k_scales_s = k_scales.squeeze(-1) if k_scales.dim() == 4 else k_scales
    v_scales_s = v_scales.squeeze(-1) if v_scales.dim() == 4 else v_scales
    if k_scales_s.dtype != compute_dtype:
        k_scales_s = k_scales_s.to(dtype=compute_dtype)
    if v_scales_s.dtype != compute_dtype:
        v_scales_s = v_scales_s.to(dtype=compute_dtype)

    out = torch.empty_like(q_in)
    splits = num_splits if num_splits is not None else _choose_num_splits(batch_size, num_heads, max_blocks, q.device)
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    is_fp8 = bool(fp8_dt is not None and k_pool.dtype == fp8_dt)

    with torch.cuda.device(q.device):
        if splits == 1:
            dummy_m = torch.empty((1,), dtype=torch.float32, device=q.device)
            dummy_l = torch.empty((1,), dtype=torch.float32, device=q.device)
            _triton_adjoint_paged_attn_int8_decode_kernel[(batch_size, num_heads, 1)](
                q_in, k_pool, v_pool, k_scales_s, v_scales_s, out, dummy_m, dummy_l,
                block_tables, offset_tables, block_start_tables, valid_lens_tables, seq_lens,
                cos_cache, sin_cache,
                sm_scale=sm_scale, delta_bias=delta_bias_val,
                stride_qb=q_in.stride(0), stride_qh=q_in.stride(1), stride_qm=q_in.stride(2), stride_qd=q_in.stride(3),
                stride_kb=k_pool.stride(0), stride_kh=k_pool.stride(1), stride_kn=k_pool.stride(2), stride_kd=k_pool.stride(3),
                stride_vb=v_pool.stride(0), stride_vh=v_pool.stride(1), stride_vn=v_pool.stride(2), stride_vd=v_pool.stride(3),
                stride_ksb=k_scales_s.stride(0), stride_ksh=k_scales_s.stride(1), stride_ksn=k_scales_s.stride(2),
                stride_vsb=v_scales_s.stride(0), stride_vsh=v_scales_s.stride(1), stride_vsn=v_scales_s.stride(2),
                stride_ob=out.stride(0), stride_oh=out.stride(1), stride_os=0, stride_od=out.stride(3),
                stride_mmb=0, stride_mmh=0, stride_mms=0,
                stride_mlb=0, stride_mlh=0, stride_mls=0,
                stride_btb=block_tables.stride(0), stride_btn=block_tables.stride(1),
                stride_otb=offset_tables.stride(0), stride_otn=offset_tables.stride(1),
                stride_bsb=block_start_tables.stride(0), stride_bsn=block_start_tables.stride(1),
                stride_vlb=valid_lens_tables.stride(0), stride_vln=valid_lens_tables.stride(1),
                stride_cos_d=cos_cache.stride(0), stride_cos_dim=cos_cache.stride(1),
                stride_sin_d=sin_cache.stride(0), stride_sin_dim=sin_cache.stride(1),
                num_total_blocks=max_blocks, num_heads=num_heads, num_kv_heads=num_kv_heads,
                NUM_SPLITS=1, BLOCK_SIZE=block_size, HEAD_DIM=head_dim,
                SOFTCAP=float(attn_logit_softcapping), SLIDING_WINDOW=int(sliding_window),
                IS_FP8=is_fp8,
                num_warps=4, num_stages=2,
            )
        else:
            mid_out = torch.empty((batch_size, num_heads, splits, head_dim), dtype=torch.float32, device=q.device)
            mid_m = torch.empty((batch_size, num_heads, splits), dtype=torch.float32, device=q.device)
            mid_l = torch.empty((batch_size, num_heads, splits), dtype=torch.float32, device=q.device)
            _triton_adjoint_paged_attn_int8_decode_kernel[(batch_size, num_heads, splits)](
                q_in, k_pool, v_pool, k_scales_s, v_scales_s, mid_out, mid_m, mid_l,
                block_tables, offset_tables, block_start_tables, valid_lens_tables, seq_lens,
                cos_cache, sin_cache,
                sm_scale=sm_scale, delta_bias=delta_bias_val,
                stride_qb=q_in.stride(0), stride_qh=q_in.stride(1), stride_qm=q_in.stride(2), stride_qd=q_in.stride(3),
                stride_kb=k_pool.stride(0), stride_kh=k_pool.stride(1), stride_kn=k_pool.stride(2), stride_kd=k_pool.stride(3),
                stride_vb=v_pool.stride(0), stride_vh=v_pool.stride(1), stride_vn=v_pool.stride(2), stride_vd=v_pool.stride(3),
                stride_ksb=k_scales_s.stride(0), stride_ksh=k_scales_s.stride(1), stride_ksn=k_scales_s.stride(2),
                stride_vsb=v_scales_s.stride(0), stride_vsh=v_scales_s.stride(1), stride_vsn=v_scales_s.stride(2),
                stride_ob=mid_out.stride(0), stride_oh=mid_out.stride(1), stride_os=mid_out.stride(2), stride_od=mid_out.stride(3),
                stride_mmb=mid_m.stride(0), stride_mmh=mid_m.stride(1), stride_mms=mid_m.stride(2),
                stride_mlb=mid_l.stride(0), stride_mlh=mid_l.stride(1), stride_mls=mid_l.stride(2),
                stride_btb=block_tables.stride(0), stride_btn=block_tables.stride(1),
                stride_otb=offset_tables.stride(0), stride_otn=offset_tables.stride(1),
                stride_bsb=block_start_tables.stride(0), stride_bsn=block_start_tables.stride(1),
                stride_vlb=valid_lens_tables.stride(0), stride_vln=valid_lens_tables.stride(1),
                stride_cos_d=cos_cache.stride(0), stride_cos_dim=cos_cache.stride(1),
                stride_sin_d=sin_cache.stride(0), stride_sin_dim=sin_cache.stride(1),
                num_total_blocks=max_blocks, num_heads=num_heads, num_kv_heads=num_kv_heads,
                NUM_SPLITS=splits, BLOCK_SIZE=block_size, HEAD_DIM=head_dim,
                SOFTCAP=float(attn_logit_softcapping), SLIDING_WINDOW=int(sliding_window),
                IS_FP8=is_fp8,
                num_warps=4, num_stages=2,
            )
            _triton_splitkv_reduce_kernel[(batch_size, num_heads)](
                mid_out, mid_m, mid_l, out,
                mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
                mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
                mid_l.stride(0), mid_l.stride(1), mid_l.stride(2),
                out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                NUM_SPLITS=splits, HEAD_DIM=head_dim,
                num_warps=2,
            )

    return out if out.dtype == orig_dtype else out.to(orig_dtype)
