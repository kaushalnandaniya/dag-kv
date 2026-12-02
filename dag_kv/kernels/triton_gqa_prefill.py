"""GQA-Grouped + Split-KV (FlashDecoding) Tiled Adjoint Prefill Triton Kernels.

Packs `BLOCK_Q * GQA_GROUP` query×head pairs into the M dimension of a single Tensor-Core
MMA tile (`BLOCK_M = 64` or `32`), loading each physical KV block ONCE across all GQA query
heads sharing a KV head (up to 4x-8x fewer KV HBM reads than head-parallel prefill), and
splits the KV block loop across `NUM_SPLITS` CTAs to saturate GPU SMs and load-balance
causal masking across short/medium suffixes and long contexts (2.7K-32K+).

Supports FP16/BF16, INT8/FP8 (native E4M3 on sm_89+), and K8V4 (INT8-K / Group-32 INT4-V),
with `prev_delta` register caching, FP32 cos/sin tables, logit softcapping, and sliding-window
masking. All dynamic sequence/block strides are marked `do_not_specialize` to prevent
mid-serving JIT recompilation stalls.
"""

from typing import Optional
import torch
import triton
import triton.language as tl

from .triton_adjoint_paged_attn import _DEVICE_SM_COUNT_CACHE


def _get_sm_count(device: torch.device) -> int:
    dev = torch.device(device)
    sm = _DEVICE_SM_COUNT_CACHE.get(dev)
    if sm is None:
        try:
            sm = int(torch.cuda.get_device_properties(dev).multi_processor_count)
        except Exception:
            sm = 64
        _DEVICE_SM_COUNT_CACHE[dev] = sm
    return sm


def choose_prefill_splits(
    batch_size: int,
    num_kv_heads: int,
    num_q_tiles: int,
    max_blocks: int,
    device: torch.device,
) -> int:
    """Selects Split-KV factor in {1, 2, 4, 8} to maximize SM occupancy and causal balance."""
    if max_blocks < 32:
        return 1
    sm = _get_sm_count(device)
    base_ctas = batch_size * num_kv_heads * num_q_tiles
    if max_blocks >= 128 and base_ctas <= sm:
        return 8
    if max_blocks >= 64 and base_ctas < 2 * sm:
        return 4
    if max_blocks >= 32 and base_ctas < sm:
        return 2
    return 1


_GQA_PREFILL_NO_SPEC = [
    "q_len", "num_total_blocks", "num_q_tiles",
    "stride_qb", "stride_qh", "stride_qpb",
    "stride_ob", "stride_oh", "stride_om",
    "stride_mmb", "stride_mmh", "stride_mmm",
    "stride_mlb", "stride_mlh", "stride_mlm",
    "stride_btb", "stride_otb", "stride_bsb", "stride_vlb",
]

_REDUCE_NO_SPEC = [
    "q_len",
    "stride_mob", "stride_moh", "stride_mom",
    "stride_mmb", "stride_mmh", "stride_mmm",
    "stride_mlb", "stride_mlh", "stride_mlm",
    "stride_ob", "stride_oh", "stride_om",
]


@triton.jit(do_not_specialize=_REDUCE_NO_SPEC)
def _triton_prefill_splitkv_reduce_kernel(
    Mid_out_ptr, Mid_m_ptr, Mid_l_ptr, Out_ptr,
    stride_mob, stride_moh, stride_mom, stride_mos, stride_mod,
    stride_mmb, stride_mmh, stride_mmm, stride_mms,
    stride_mlb, stride_mlh, stride_mlm, stride_mls,
    stride_ob, stride_oh, stride_om, stride_od,
    q_len: int,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    q_idx = tl.program_id(2)
    offs_d = tl.arange(0, HEAD_DIM)

    m_global = -float("inf")
    l_global = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    m_base = Mid_m_ptr + cur_batch * stride_mmb + cur_head * stride_mmh + q_idx * stride_mmm
    l_base = Mid_l_ptr + cur_batch * stride_mlb + cur_head * stride_mlh + q_idx * stride_mlm
    o_base = Mid_out_ptr + cur_batch * stride_mob + cur_head * stride_moh + q_idx * stride_mom + offs_d * stride_mod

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
    tl.store(
        Out_ptr + cur_batch * stride_ob + cur_head * stride_oh + q_idx * stride_om + offs_d * stride_od,
        out,
    )


@triton.jit(do_not_specialize=_GQA_PREFILL_NO_SPEC)
def _triton_gqa_prefill_fp_kernel(
    Q_ptr, Q_pos_ptr, K_pool_ptr, V_pool_ptr,
    Out_ptr, Mid_m_ptr, Mid_l_ptr,
    Block_table_ptr, Offset_table_ptr, Block_start_ptr, Valid_lens_ptr,
    Cos_cache_ptr, Sin_cache_ptr,
    sm_scale: tl.constexpr, delta_bias: tl.constexpr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_qpb, stride_qpm,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_os, stride_od,
    stride_mmb, stride_mmh, stride_mmm, stride_mms,
    stride_mlb, stride_mlh, stride_mlm, stride_mls,
    stride_btb, stride_btn, stride_otb, stride_otn,
    stride_bsb, stride_bsn, stride_vlb, stride_vln,
    stride_cos_d, stride_cos_dim, stride_sin_d, stride_sin_dim,
    q_len: int, num_total_blocks: int, num_q_tiles: int,
    GQA_GROUP: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_M: tl.constexpr,
    NUM_SPLITS: tl.constexpr, BLOCK_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr,
    SOFTCAP: tl.constexpr, SLIDING_WINDOW: tl.constexpr, USE_TF32: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    kvh_qt = tl.program_id(1)
    split_id = tl.program_id(2)
    kv_head = kvh_qt // num_q_tiles
    tile_q = kvh_qt % num_q_tiles

    offs_r = tl.arange(0, BLOCK_M)
    q_local = offs_r // GQA_GROUP
    g_local = offs_r % GQA_GROUP
    q_idx = tile_q * BLOCK_Q + q_local
    cur_head = kv_head * GQA_GROUP + g_local
    m_in_bounds = (offs_r < BLOCK_Q * GQA_GROUP) & (q_idx < q_len)
    q_pos = tl.load(Q_pos_ptr + cur_batch * stride_qpb + q_idx * stride_qpm, mask=m_in_bounds, other=-1)
    m_valid = m_in_bounds & (q_pos >= 0)

    max_q_pos = tl.max(tl.where(m_valid, q_pos, -1), axis=0)
    if max_q_pos < 0:
        if NUM_SPLITS > 1:
            tl.store(Mid_m_ptr + cur_batch * stride_mmb + cur_head * stride_mmh + q_idx * stride_mmm + split_id * stride_mms, -float("inf"), mask=m_in_bounds)
            tl.store(Mid_l_ptr + cur_batch * stride_mlb + cur_head * stride_mlh + q_idx * stride_mlm + split_id * stride_mls, 0.0, mask=m_in_bounds)
        return
    max_causal_limit = max_q_pos + 1
    min_q_pos = tl.min(tl.where(m_valid, q_pos, 2147483647), axis=0)
    min_win_start = (min_q_pos + 1 - SLIDING_WINDOW) if SLIDING_WINDOW > 0 else 0

    blocks_per_split = (num_total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    b_start = split_id * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, num_total_blocks)

    offs_d = tl.arange(0, HEAD_DIM)
    rot_idx = (offs_d + HEAD_DIM // 2) % HEAD_DIM
    rot_sign = tl.where(offs_d < HEAD_DIM // 2, -1.0, 1.0).to(tl.float32)

    q_base = Q_ptr + cur_batch * stride_qb + cur_head[:, None] * stride_qh + q_idx[:, None] * stride_qm
    q_mask = m_valid[:, None]
    q = tl.load(q_base + offs_d[None, :] * stride_qd, mask=q_mask, other=0.0).to(tl.float32)
    q_rot = tl.load(q_base + rot_idx[None, :] * stride_qd, mask=q_mask, other=0.0).to(tl.float32) * rot_sign[None, :]

    m_prev = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_prev = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    offs_n = tl.arange(0, BLOCK_SIZE)

    prev_delta = tl.full([], -2147483647, tl.int32)
    q_adj = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for b in range(b_start, b_end):
        blk_start = tl.load(Block_start_ptr + cur_batch * stride_bsb + b * stride_bsn)
        valid_len = tl.load(Valid_lens_ptr + cur_batch * stride_vlb + b * stride_vln)
        in_win = (blk_start + valid_len > min_win_start) if SLIDING_WINDOW > 0 else True
        if (blk_start < max_causal_limit and valid_len > 0) and in_win:
            phys_block = tl.load(Block_table_ptr + cur_batch * stride_btb + b * stride_btn).to(tl.int64)
            delta = tl.load(Offset_table_ptr + cur_batch * stride_otb + b * stride_otn)

            if delta != prev_delta:
                delta_row = delta + delta_bias
                cos_val = tl.load(Cos_cache_ptr + delta_row * stride_cos_d + offs_d * stride_cos_dim).to(tl.float32)
                sin_val = tl.load(Sin_cache_ptr + delta_row * stride_sin_d + offs_d * stride_sin_dim).to(tl.float32)
                q_adj = q * cos_val[None, :] - q_rot * sin_val[None, :]
                prev_delta = delta

            tok_idx = blk_start + offs_n
            n_valid = offs_n < valid_len
            causal_mask = m_valid[:, None] & n_valid[None, :] & (tok_idx[None, :] <= q_pos[:, None])
            if SLIDING_WINDOW > 0:
                causal_mask = causal_mask & (tok_idx[None, :] >= (q_pos[:, None] + 1 - SLIDING_WINDOW))

            kv_mask = n_valid[:, None]
            k = tl.load(
                K_pool_ptr + phys_block * stride_kb + kv_head * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                mask=kv_mask, other=0.0,
            ).to(tl.float32)
            if USE_TF32:
                scores = tl.dot(q_adj, tl.trans(k), input_precision="tf32") * sm_scale
            else:
                scores = tl.dot(q_adj, tl.trans(k), input_precision="ieee") * sm_scale

            if SOFTCAP > 0.0:
                x_cap = scores / SOFTCAP
                x_abs = tl.where(x_cap >= 0.0, x_cap, -x_cap)
                e_neg = tl.exp(-2.0 * x_abs)
                t_abs = (1.0 - e_neg) / (1.0 + e_neg)
                scores = SOFTCAP * tl.where(x_cap >= 0.0, t_abs, -t_abs)

            scores = tl.where(causal_mask, scores, -float("inf"))
            m_curr = tl.max(scores, axis=1)
            m_new = tl.maximum(m_prev, m_curr)
            p = tl.where(causal_mask, tl.exp(scores - m_new[:, None]), 0.0)
            alpha = tl.where(m_new > -float("inf"), tl.exp(m_prev - m_new), 0.0)
            l_new = alpha * l_prev + tl.sum(p, axis=1)

            v = tl.load(
                V_pool_ptr + phys_block * stride_vb + kv_head * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                mask=kv_mask, other=0.0,
            ).to(tl.float32)
            if USE_TF32:
                v_out = tl.dot(p, v, input_precision="tf32")
            else:
                v_out = tl.dot(p, v, input_precision="ieee")

            acc = acc * alpha[:, None] + v_out
            m_prev = m_new
            l_prev = l_new

    if NUM_SPLITS == 1:
        l_safe = tl.where(l_prev > 0.0, l_prev, 1.0)
        out = tl.where(m_valid[:, None], acc / l_safe[:, None], 0.0).to(Out_ptr.dtype.element_ty)
        out_ptrs = Out_ptr + cur_batch * stride_ob + cur_head[:, None] * stride_oh + q_idx[:, None] * stride_om + offs_d[None, :] * stride_od
        tl.store(out_ptrs, out, mask=m_in_bounds[:, None])
    else:
        out_ptrs = Out_ptr + cur_batch * stride_ob + cur_head[:, None] * stride_oh + q_idx[:, None] * stride_om + split_id * stride_os + offs_d[None, :] * stride_od
        tl.store(out_ptrs, acc, mask=m_in_bounds[:, None])
        tl.store(Mid_m_ptr + cur_batch * stride_mmb + cur_head * stride_mmh + q_idx * stride_mmm + split_id * stride_mms, m_prev, mask=m_in_bounds)
        tl.store(Mid_l_ptr + cur_batch * stride_mlb + cur_head * stride_mlh + q_idx * stride_mlm + split_id * stride_mls, l_prev, mask=m_in_bounds)


@triton.jit(do_not_specialize=_GQA_PREFILL_NO_SPEC)
def _triton_gqa_prefill_int8_kernel(
    Q_ptr, Q_pos_ptr, K_pool_ptr, V_pool_ptr, K_scale_ptr, V_scale_ptr,
    Out_ptr, Mid_m_ptr, Mid_l_ptr,
    Block_table_ptr, Offset_table_ptr, Block_start_ptr, Valid_lens_ptr,
    Cos_cache_ptr, Sin_cache_ptr,
    sm_scale: tl.constexpr, delta_bias: tl.constexpr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_qpb, stride_qpm,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ksb, stride_ksh, stride_ksn,
    stride_vsb, stride_vsh, stride_vsn,
    stride_ob, stride_oh, stride_om, stride_os, stride_od,
    stride_mmb, stride_mmh, stride_mmm, stride_mms,
    stride_mlb, stride_mlh, stride_mlm, stride_mls,
    stride_btb, stride_btn, stride_otb, stride_otn,
    stride_bsb, stride_bsn, stride_vlb, stride_vln,
    stride_cos_d, stride_cos_dim, stride_sin_d, stride_sin_dim,
    q_len: int, num_total_blocks: int, num_q_tiles: int,
    GQA_GROUP: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_M: tl.constexpr,
    NUM_SPLITS: tl.constexpr, BLOCK_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr,
    SOFTCAP: tl.constexpr, SLIDING_WINDOW: tl.constexpr,
    USE_TF32: tl.constexpr, USE_FP8_DOT: tl.constexpr,
    IS_FP8: tl.constexpr = False,
):
    cur_batch = tl.program_id(0)
    kvh_qt = tl.program_id(1)
    split_id = tl.program_id(2)
    kv_head = kvh_qt // num_q_tiles
    tile_q = kvh_qt % num_q_tiles

    offs_r = tl.arange(0, BLOCK_M)
    q_local = offs_r // GQA_GROUP
    g_local = offs_r % GQA_GROUP
    q_idx = tile_q * BLOCK_Q + q_local
    cur_head = kv_head * GQA_GROUP + g_local
    m_in_bounds = (offs_r < BLOCK_Q * GQA_GROUP) & (q_idx < q_len)
    q_pos = tl.load(Q_pos_ptr + cur_batch * stride_qpb + q_idx * stride_qpm, mask=m_in_bounds, other=-1)
    m_valid = m_in_bounds & (q_pos >= 0)

    max_q_pos = tl.max(tl.where(m_valid, q_pos, -1), axis=0)
    if max_q_pos < 0:
        if NUM_SPLITS > 1:
            tl.store(Mid_m_ptr + cur_batch * stride_mmb + cur_head * stride_mmh + q_idx * stride_mmm + split_id * stride_mms, -float("inf"), mask=m_in_bounds)
            tl.store(Mid_l_ptr + cur_batch * stride_mlb + cur_head * stride_mlh + q_idx * stride_mlm + split_id * stride_mls, 0.0, mask=m_in_bounds)
        return
    max_causal_limit = max_q_pos + 1
    min_q_pos = tl.min(tl.where(m_valid, q_pos, 2147483647), axis=0)
    min_win_start = (min_q_pos + 1 - SLIDING_WINDOW) if SLIDING_WINDOW > 0 else 0

    blocks_per_split = (num_total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    b_start = split_id * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, num_total_blocks)

    offs_d = tl.arange(0, HEAD_DIM)
    rot_idx = (offs_d + HEAD_DIM // 2) % HEAD_DIM
    rot_sign = tl.where(offs_d < HEAD_DIM // 2, -1.0, 1.0).to(tl.float32)

    q_base = Q_ptr + cur_batch * stride_qb + cur_head[:, None] * stride_qh + q_idx[:, None] * stride_qm
    q_mask = m_valid[:, None]
    q = tl.load(q_base + offs_d[None, :] * stride_qd, mask=q_mask, other=0.0).to(tl.float32)
    q_rot = tl.load(q_base + rot_idx[None, :] * stride_qd, mask=q_mask, other=0.0).to(tl.float32) * rot_sign[None, :]

    m_prev = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_prev = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    offs_n = tl.arange(0, BLOCK_SIZE)

    prev_delta = tl.full([], -2147483647, tl.int32)
    q_adj = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    q_sc = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    q_fp8 = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float8e4nv) if USE_FP8_DOT else tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for b in range(b_start, b_end):
        blk_start = tl.load(Block_start_ptr + cur_batch * stride_bsb + b * stride_bsn)
        valid_len = tl.load(Valid_lens_ptr + cur_batch * stride_vlb + b * stride_vln)
        in_win = (blk_start + valid_len > min_win_start) if SLIDING_WINDOW > 0 else True
        if (blk_start < max_causal_limit and valid_len > 0) and in_win:
            phys_block = tl.load(Block_table_ptr + cur_batch * stride_btb + b * stride_btn).to(tl.int64)
            delta = tl.load(Offset_table_ptr + cur_batch * stride_otb + b * stride_otn)

            if delta != prev_delta:
                delta_row = delta + delta_bias
                cos_val = tl.load(Cos_cache_ptr + delta_row * stride_cos_d + offs_d * stride_cos_dim).to(tl.float32)
                sin_val = tl.load(Sin_cache_ptr + delta_row * stride_sin_d + offs_d * stride_sin_dim).to(tl.float32)
                q_adj = q * cos_val[None, :] - q_rot * sin_val[None, :]
                if USE_FP8_DOT:
                    q_sc = tl.maximum(tl.max(tl.abs(q_adj), axis=1) / 448.0, 1e-6)
                    q_fp8 = (q_adj / q_sc[:, None]).to(tl.float8e4nv)
                prev_delta = delta

            tok_idx = blk_start + offs_n
            n_valid = offs_n < valid_len
            causal_mask = m_valid[:, None] & n_valid[None, :] & (tok_idx[None, :] <= q_pos[:, None])
            if SLIDING_WINDOW > 0:
                causal_mask = causal_mask & (tok_idx[None, :] >= (q_pos[:, None] + 1 - SLIDING_WINDOW))

            k_q_raw = tl.load(
                K_pool_ptr + phys_block * stride_kb + kv_head * stride_kh + offs_d[:, None] * stride_kd + offs_n[None, :] * stride_kn,
                mask=n_valid[None, :], other=0.0 if IS_FP8 else 0,
            )
            k_sc = tl.load(
                K_scale_ptr + phys_block * stride_ksb + kv_head * stride_ksh + offs_n * stride_ksn,
                mask=n_valid, other=0.0,
            ).to(tl.float32)

            if USE_FP8_DOT:
                scores = tl.dot(q_fp8, k_q_raw, out_dtype=tl.float32) * (q_sc[:, None] * sm_scale) * k_sc[None, :]
            elif USE_TF32:
                scores = tl.dot(q_adj, k_q_raw.to(tl.float32), input_precision="tf32") * k_sc[None, :] * sm_scale
            else:
                scores = tl.dot(q_adj, k_q_raw.to(tl.float32), input_precision="ieee") * k_sc[None, :] * sm_scale

            if SOFTCAP > 0.0:
                x_cap = scores / SOFTCAP
                x_abs = tl.where(x_cap >= 0.0, x_cap, -x_cap)
                e_neg = tl.exp(-2.0 * x_abs)
                t_abs = (1.0 - e_neg) / (1.0 + e_neg)
                scores = SOFTCAP * tl.where(x_cap >= 0.0, t_abs, -t_abs)

            scores = tl.where(causal_mask, scores, -float("inf"))
            m_curr = tl.max(scores, axis=1)
            m_new = tl.maximum(m_prev, m_curr)
            p = tl.where(causal_mask, tl.exp(scores - m_new[:, None]), 0.0)
            alpha = tl.where(m_new > -float("inf"), tl.exp(m_prev - m_new), 0.0)
            l_new = alpha * l_prev + tl.sum(p, axis=1)

            kv_mask = n_valid[:, None]
            v_q = tl.load(
                V_pool_ptr + phys_block * stride_vb + kv_head * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                mask=kv_mask, other=0.0 if IS_FP8 else 0,
            ).to(tl.float32)
            v_sc = tl.load(
                V_scale_ptr + phys_block * stride_vsb + kv_head * stride_vsh + offs_n * stride_vsn,
                mask=n_valid, other=0.0,
            ).to(tl.float32)
            v_deq = v_q * v_sc[:, None]

            if USE_TF32:
                v_out = tl.dot(p, v_deq, input_precision="tf32")
            else:
                v_out = tl.dot(p, v_deq, input_precision="ieee")

            acc = acc * alpha[:, None] + v_out
            m_prev = m_new
            l_prev = l_new

    if NUM_SPLITS == 1:
        l_safe = tl.where(l_prev > 0.0, l_prev, 1.0)
        out = tl.where(m_valid[:, None], acc / l_safe[:, None], 0.0).to(Out_ptr.dtype.element_ty)
        out_ptrs = Out_ptr + cur_batch * stride_ob + cur_head[:, None] * stride_oh + q_idx[:, None] * stride_om + offs_d[None, :] * stride_od
        tl.store(out_ptrs, out, mask=m_in_bounds[:, None])
    else:
        out_ptrs = Out_ptr + cur_batch * stride_ob + cur_head[:, None] * stride_oh + q_idx[:, None] * stride_om + split_id * stride_os + offs_d[None, :] * stride_od
        tl.store(out_ptrs, acc, mask=m_in_bounds[:, None])
        tl.store(Mid_m_ptr + cur_batch * stride_mmb + cur_head * stride_mmh + q_idx * stride_mmm + split_id * stride_mms, m_prev, mask=m_in_bounds)
        tl.store(Mid_l_ptr + cur_batch * stride_mlb + cur_head * stride_mlh + q_idx * stride_mlm + split_id * stride_mls, l_prev, mask=m_in_bounds)


@triton.jit(do_not_specialize=_GQA_PREFILL_NO_SPEC)
def _triton_gqa_prefill_k8v4_kernel(
    Q_ptr, Q_pos_ptr, K_pool_ptr, V_pool_ptr, K_scale_ptr, V_scale_ptr,
    Out_ptr, Mid_m_ptr, Mid_l_ptr,
    Block_table_ptr, Offset_table_ptr, Block_start_ptr, Valid_lens_ptr,
    Cos_cache_ptr, Sin_cache_ptr,
    sm_scale: tl.constexpr, delta_bias: tl.constexpr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_qpb, stride_qpm,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ksb, stride_ksh, stride_ksn,
    stride_vsb, stride_vsh, stride_vsn, stride_vsg,
    stride_ob, stride_oh, stride_om, stride_os, stride_od,
    stride_mmb, stride_mmh, stride_mmm, stride_mms,
    stride_mlb, stride_mlh, stride_mlm, stride_mls,
    stride_btb, stride_btn, stride_otb, stride_otn,
    stride_bsb, stride_bsn, stride_vlb, stride_vln,
    stride_cos_d, stride_cos_dim, stride_sin_d, stride_sin_dim,
    q_len: int, num_total_blocks: int, num_q_tiles: int,
    GQA_GROUP: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_M: tl.constexpr,
    NUM_SPLITS: tl.constexpr, BLOCK_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr,
    V_GROUP_HALF_DIM: tl.constexpr, SOFTCAP: tl.constexpr, SLIDING_WINDOW: tl.constexpr,
    USE_TF32: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    kvh_qt = tl.program_id(1)
    split_id = tl.program_id(2)
    kv_head = kvh_qt // num_q_tiles
    tile_q = kvh_qt % num_q_tiles

    offs_r = tl.arange(0, BLOCK_M)
    q_local = offs_r // GQA_GROUP
    g_local = offs_r % GQA_GROUP
    q_idx = tile_q * BLOCK_Q + q_local
    cur_head = kv_head * GQA_GROUP + g_local
    m_in_bounds = (offs_r < BLOCK_Q * GQA_GROUP) & (q_idx < q_len)
    q_pos = tl.load(Q_pos_ptr + cur_batch * stride_qpb + q_idx * stride_qpm, mask=m_in_bounds, other=-1)
    m_valid = m_in_bounds & (q_pos >= 0)

    max_q_pos = tl.max(tl.where(m_valid, q_pos, -1), axis=0)
    if max_q_pos < 0:
        if NUM_SPLITS > 1:
            tl.store(Mid_m_ptr + cur_batch * stride_mmb + cur_head * stride_mmh + q_idx * stride_mmm + split_id * stride_mms, -float("inf"), mask=m_in_bounds)
            tl.store(Mid_l_ptr + cur_batch * stride_mlb + cur_head * stride_mlh + q_idx * stride_mlm + split_id * stride_mls, 0.0, mask=m_in_bounds)
        return
    max_causal_limit = max_q_pos + 1
    min_q_pos = tl.min(tl.where(m_valid, q_pos, 2147483647), axis=0)
    min_win_start = (min_q_pos + 1 - SLIDING_WINDOW) if SLIDING_WINDOW > 0 else 0

    blocks_per_split = (num_total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    b_start = split_id * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, num_total_blocks)

    HALF: tl.constexpr = HEAD_DIM // 2
    offs_d = tl.arange(0, HEAD_DIM)
    rot_idx = (offs_d + HALF) % HEAD_DIM
    rot_sign = tl.where(offs_d < HALF, -1.0, 1.0).to(tl.float32)

    q_base = Q_ptr + cur_batch * stride_qb + cur_head[:, None] * stride_qh + q_idx[:, None] * stride_qm
    q_mask = m_valid[:, None]
    q = tl.load(q_base + offs_d[None, :] * stride_qd, mask=q_mask, other=0.0).to(tl.float32)
    q_rot = tl.load(q_base + rot_idx[None, :] * stride_qd, mask=q_mask, other=0.0).to(tl.float32) * rot_sign[None, :]

    offs_h = tl.arange(0, HALF)
    v_grp = offs_h // V_GROUP_HALF_DIM
    offs_e = offs_h * 2
    offs_o = offs_h * 2 + 1
    offs_n = tl.arange(0, BLOCK_SIZE)

    m_prev = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_prev = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc_e = tl.zeros([BLOCK_M, HALF], dtype=tl.float32)
    acc_o = tl.zeros([BLOCK_M, HALF], dtype=tl.float32)

    prev_delta = tl.full([], -2147483647, tl.int32)
    q_adj = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for b in range(b_start, b_end):
        blk_start = tl.load(Block_start_ptr + cur_batch * stride_bsb + b * stride_bsn)
        valid_len = tl.load(Valid_lens_ptr + cur_batch * stride_vlb + b * stride_vln)
        in_win = (blk_start + valid_len > min_win_start) if SLIDING_WINDOW > 0 else True
        if (blk_start < max_causal_limit and valid_len > 0) and in_win:
            phys_block = tl.load(Block_table_ptr + cur_batch * stride_btb + b * stride_btn).to(tl.int64)
            delta = tl.load(Offset_table_ptr + cur_batch * stride_otb + b * stride_otn)

            if delta != prev_delta:
                delta_row = delta + delta_bias
                cos_val = tl.load(Cos_cache_ptr + delta_row * stride_cos_d + offs_d * stride_cos_dim).to(tl.float32)
                sin_val = tl.load(Sin_cache_ptr + delta_row * stride_sin_d + offs_d * stride_sin_dim).to(tl.float32)
                q_adj = q * cos_val[None, :] - q_rot * sin_val[None, :]
                prev_delta = delta

            tok_idx = blk_start + offs_n
            n_valid = offs_n < valid_len
            causal_mask = m_valid[:, None] & n_valid[None, :] & (tok_idx[None, :] <= q_pos[:, None])
            if SLIDING_WINDOW > 0:
                causal_mask = causal_mask & (tok_idx[None, :] >= (q_pos[:, None] + 1 - SLIDING_WINDOW))

            k_i8_t = tl.load(
                K_pool_ptr + phys_block * stride_kb + kv_head * stride_kh + offs_d[:, None] * stride_kd + offs_n[None, :] * stride_kn,
                mask=n_valid[None, :], other=0,
            ).to(tl.float32)
            k_sc = tl.load(
                K_scale_ptr + phys_block * stride_ksb + kv_head * stride_ksh + offs_n * stride_ksn,
                mask=n_valid, other=0.0,
            ).to(tl.float32)

            if USE_TF32:
                scores = tl.dot(q_adj, k_i8_t, input_precision="tf32") * k_sc[None, :] * sm_scale
            else:
                scores = tl.dot(q_adj, k_i8_t, input_precision="ieee") * k_sc[None, :] * sm_scale

            if SOFTCAP > 0.0:
                x_cap = scores / SOFTCAP
                x_abs = tl.where(x_cap >= 0.0, x_cap, -x_cap)
                e_neg = tl.exp(-2.0 * x_abs)
                t_abs = (1.0 - e_neg) / (1.0 + e_neg)
                scores = SOFTCAP * tl.where(x_cap >= 0.0, t_abs, -t_abs)

            scores = tl.where(causal_mask, scores, -float("inf"))
            m_curr = tl.max(scores, axis=1)
            m_new = tl.maximum(m_prev, m_curr)
            p = tl.where(causal_mask, tl.exp(scores - m_new[:, None]), 0.0)
            alpha = tl.where(m_new > -float("inf"), tl.exp(m_prev - m_new), 0.0)
            l_new = alpha * l_prev + tl.sum(p, axis=1)

            kv_mask = n_valid[:, None]
            vp = tl.load(
                V_pool_ptr + phys_block * stride_vb + kv_head * stride_vh + offs_n[:, None] * stride_vn + offs_h[None, :] * stride_vd,
                mask=kv_mask, other=0,
            ).to(tl.int32)
            vs = tl.load(
                V_scale_ptr + phys_block * stride_vsb + kv_head * stride_vsh + offs_n[:, None] * stride_vsn + v_grp[None, :] * stride_vsg,
                mask=kv_mask, other=0.0,
            ).to(tl.float32)
            ve = ((vp & 0x0F) - 8).to(tl.float32) * vs
            vo = (((vp >> 4) & 0x0F) - 8).to(tl.float32) * vs

            if USE_TF32:
                acc_e = acc_e * alpha[:, None] + tl.dot(p, ve, input_precision="tf32")
                acc_o = acc_o * alpha[:, None] + tl.dot(p, vo, input_precision="tf32")
            else:
                acc_e = acc_e * alpha[:, None] + tl.dot(p, ve, input_precision="ieee")
                acc_o = acc_o * alpha[:, None] + tl.dot(p, vo, input_precision="ieee")

            m_prev = m_new
            l_prev = l_new

    if NUM_SPLITS == 1:
        l_safe = tl.where(l_prev > 0.0, l_prev, 1.0)
        out_e = tl.where(m_valid[:, None], acc_e / l_safe[:, None], 0.0).to(Out_ptr.dtype.element_ty)
        out_o = tl.where(m_valid[:, None], acc_o / l_safe[:, None], 0.0).to(Out_ptr.dtype.element_ty)
        out_base = Out_ptr + cur_batch * stride_ob + cur_head[:, None] * stride_oh + q_idx[:, None] * stride_om
        tl.store(out_base + offs_e[None, :] * stride_od, out_e, mask=m_in_bounds[:, None])
        tl.store(out_base + offs_o[None, :] * stride_od, out_o, mask=m_in_bounds[:, None])
    else:
        out_base = Out_ptr + cur_batch * stride_ob + cur_head[:, None] * stride_oh + q_idx[:, None] * stride_om + split_id * stride_os
        tl.store(out_base + offs_e[None, :] * stride_od, acc_e, mask=m_in_bounds[:, None])
        tl.store(out_base + offs_o[None, :] * stride_od, acc_o, mask=m_in_bounds[:, None])
        tl.store(Mid_m_ptr + cur_batch * stride_mmb + cur_head * stride_mmh + q_idx * stride_mmm + split_id * stride_mms, m_prev, mask=m_in_bounds)
        tl.store(Mid_l_ptr + cur_batch * stride_mlb + cur_head * stride_mlh + q_idx * stride_mlm + split_id * stride_mls, l_prev, mask=m_in_bounds)


def launch_gqa_prefill_attention(
    mode: str,
    q_in: torch.Tensor,
    q_positions: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    ks: Optional[torch.Tensor],
    vs: Optional[torch.Tensor],
    out: torch.Tensor,
    block_tables: torch.Tensor,
    offset_tables: torch.Tensor,
    block_start_tables: torch.Tensor,
    valid_lens_tables: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    sm_scale: float,
    delta_bias_val: int,
    attn_logit_softcapping: float,
    sliding_window: int,
    use_tf32: bool,
    use_fp8_dot: bool = False,
) -> None:
    """Launches the optimal GQA-packed + Split-KV tiled prefill kernel for FP16/INT8/K8V4."""
    batch_size, num_heads, q_len, head_dim = q_in.shape
    num_kv_heads = k_pool.shape[1]
    block_size = k_pool.shape[2]
    max_blocks = block_tables.shape[1]
    gqa_group = num_heads // num_kv_heads

    block_m = 64 if (gqa_group <= 16 and head_dim <= 128 and q_len >= 4) else 32
    block_q = max(1, block_m // gqa_group)
    num_q_tiles = (q_len + block_q - 1) // block_q
    splits = choose_prefill_splits(batch_size, num_kv_heads, num_q_tiles, max_blocks, q_in.device)

    if splits == 1:
        dst_out = out
        mid_m = torch.empty((1,), dtype=torch.float32, device=q_in.device)
        mid_l = torch.empty((1,), dtype=torch.float32, device=q_in.device)
        so_b, so_h, so_m, so_s, so_d = out.stride(0), out.stride(1), out.stride(2), 0, out.stride(3)
        smm_b = smm_h = smm_m = smm_s = 0
        sml_b = sml_h = sml_m = sml_s = 0
    else:
        dst_out = torch.empty((batch_size, num_heads, q_len, splits, head_dim), dtype=torch.float32, device=q_in.device)
        mid_m = torch.empty((batch_size, num_heads, q_len, splits), dtype=torch.float32, device=q_in.device)
        mid_l = torch.empty((batch_size, num_heads, q_len, splits), dtype=torch.float32, device=q_in.device)
        so_b, so_h, so_m, so_s, so_d = dst_out.stride(0), dst_out.stride(1), dst_out.stride(2), dst_out.stride(3), dst_out.stride(4)
        smm_b, smm_h, smm_m, smm_s = mid_m.stride(0), mid_m.stride(1), mid_m.stride(2), mid_m.stride(3)
        sml_b, sml_h, sml_m, sml_s = mid_l.stride(0), mid_l.stride(1), mid_l.stride(2), mid_l.stride(3)

    grid = (batch_size, num_kv_heads * num_q_tiles, splits)
    common_kw = dict(
        sm_scale=sm_scale, delta_bias=delta_bias_val,
        stride_qb=q_in.stride(0), stride_qh=q_in.stride(1), stride_qm=q_in.stride(2), stride_qd=q_in.stride(3),
        stride_qpb=q_positions.stride(0), stride_qpm=q_positions.stride(1),
        stride_kb=k_pool.stride(0), stride_kh=k_pool.stride(1), stride_kn=k_pool.stride(2), stride_kd=k_pool.stride(3),
        stride_vb=v_pool.stride(0), stride_vh=v_pool.stride(1), stride_vn=v_pool.stride(2), stride_vd=v_pool.stride(3),
        stride_ob=so_b, stride_oh=so_h, stride_om=so_m, stride_os=so_s, stride_od=so_d,
        stride_mmb=smm_b, stride_mmh=smm_h, stride_mmm=smm_m, stride_mms=smm_s,
        stride_mlb=sml_b, stride_mlh=sml_h, stride_mlm=sml_m, stride_mls=sml_s,
        stride_btb=block_tables.stride(0), stride_btn=block_tables.stride(1),
        stride_otb=offset_tables.stride(0), stride_otn=offset_tables.stride(1),
        stride_bsb=block_start_tables.stride(0), stride_bsn=block_start_tables.stride(1),
        stride_vlb=valid_lens_tables.stride(0), stride_vln=valid_lens_tables.stride(1),
        stride_cos_d=cos_cache.stride(0), stride_cos_dim=cos_cache.stride(1),
        stride_sin_d=sin_cache.stride(0), stride_sin_dim=sin_cache.stride(1),
        q_len=q_len, num_total_blocks=max_blocks, num_q_tiles=num_q_tiles,
        GQA_GROUP=gqa_group, BLOCK_Q=block_q, BLOCK_M=block_m, NUM_SPLITS=splits,
        BLOCK_SIZE=block_size, HEAD_DIM=head_dim,
        SOFTCAP=float(attn_logit_softcapping), SLIDING_WINDOW=int(sliding_window),
        USE_TF32=use_tf32,
        num_warps=4, num_stages=2,
    )

    if mode == "k8v4":
        v_group_half_dim = (head_dim // 2) // vs.shape[-1]
        _triton_gqa_prefill_k8v4_kernel[grid](
            q_in, q_positions, k_pool, v_pool, ks, vs, dst_out, mid_m, mid_l,
            block_tables, offset_tables, block_start_tables, valid_lens_tables, cos_cache, sin_cache,
            stride_ksb=ks.stride(0), stride_ksh=ks.stride(1), stride_ksn=ks.stride(2),
            stride_vsb=vs.stride(0), stride_vsh=vs.stride(1), stride_vsn=vs.stride(2), stride_vsg=vs.stride(3),
            V_GROUP_HALF_DIM=v_group_half_dim,
            **common_kw,
        )
    elif mode == "int8":
        fp8_dt = getattr(torch, "float8_e4m3fn", None)
        is_fp8 = bool(fp8_dt is not None and k_pool.dtype == fp8_dt)
        _triton_gqa_prefill_int8_kernel[grid](
            q_in, q_positions, k_pool, v_pool, ks, vs, dst_out, mid_m, mid_l,
            block_tables, offset_tables, block_start_tables, valid_lens_tables, cos_cache, sin_cache,
            stride_ksb=ks.stride(0), stride_ksh=ks.stride(1), stride_ksn=ks.stride(2),
            stride_vsb=vs.stride(0), stride_vsh=vs.stride(1), stride_vsn=vs.stride(2),
            USE_FP8_DOT=use_fp8_dot,
            IS_FP8=is_fp8,
            **common_kw,
        )
    else:
        _triton_gqa_prefill_fp_kernel[grid](
            q_in, q_positions, k_pool, v_pool, dst_out, mid_m, mid_l,
            block_tables, offset_tables, block_start_tables, valid_lens_tables, cos_cache, sin_cache,
            **common_kw,
        )

    if splits > 1:
        _triton_prefill_splitkv_reduce_kernel[(batch_size, num_heads, q_len)](
            dst_out, mid_m, mid_l, out,
            dst_out.stride(0), dst_out.stride(1), dst_out.stride(2), dst_out.stride(3), dst_out.stride(4),
            mid_m.stride(0), mid_m.stride(1), mid_m.stride(2), mid_m.stride(3),
            mid_l.stride(0), mid_l.stride(1), mid_l.stride(2), mid_l.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            q_len=q_len, NUM_SPLITS=splits, HEAD_DIM=head_dim,
            num_warps=2,
        )
