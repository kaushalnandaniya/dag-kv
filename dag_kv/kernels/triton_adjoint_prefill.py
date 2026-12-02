"""Tiled Batched Adjoint Prefill Triton Kernel (BLOCK_M=16).

Replaces sequential token-by-token suffix decode with a single fused causal
attention pass over both paged canonical chunks (with per-block Adjoint RoPE
offsets R(-Delta_b)) and newly appended suffix/draft tokens.

Loads each physical KV block ONCE per 16 query tokens (16x lower KV HBM reads
compared to single-token loops), supporting FP16/BF16, FP8/INT8, K8V4, INT4,
register delta caching, attention logit softcapping, and sliding-window masking.
"""

import math
from typing import Optional
import torch
import triton
import triton.language as tl

from .triton_adjoint_paged_attn import _supports_native_bf16, get_cos_sin_cache
from .triton_gqa_prefill import launch_gqa_prefill_attention


_DEVICE_FP8_CACHE = {}


def _supports_native_fp8(device: torch.device) -> bool:
    """Returns True on Ada (sm_89) and Hopper (sm_90+) supporting native FP8 E4M3 Tensor Cores."""
    dev = torch.device(device)
    cached = _DEVICE_FP8_CACHE.get(dev)
    if cached is not None:
        return cached
    try:
        major, minor = torch.cuda.get_device_capability(dev)
        res = (major > 8) or (major == 8 and minor >= 9)
    except Exception:
        res = False
    _DEVICE_FP8_CACHE[dev] = res
    return res


_PREFILL_NO_SPEC = [
    "q_len", "num_total_blocks",
    "stride_qb", "stride_qh", "stride_qpb",
    "stride_ob", "stride_oh",
    "stride_btb", "stride_otb", "stride_bsb", "stride_vlb",
]


@triton.jit(do_not_specialize=_PREFILL_NO_SPEC)
def _triton_adjoint_prefill_fp_kernel(
    Q_ptr,              # (B, H, Q_LEN, D) FP16/BF16
    Q_pos_ptr,          # (B, Q_LEN) INT32
    K_pool_ptr,         # (max_blocks, KVH, BLOCK_SIZE, D) FP16/BF16
    V_pool_ptr,         # (max_blocks, KVH, BLOCK_SIZE, D) FP16/BF16
    Out_ptr,            # (B, H, Q_LEN, D) FP16/BF16
    Block_table_ptr,    # (B, max_blocks) INT32
    Offset_table_ptr,   # (B, max_blocks) INT32
    Block_start_ptr,    # (B, max_blocks) INT32
    Valid_lens_ptr,     # (B, max_blocks) INT32
    Cos_cache_ptr,      # (max_delta_span, D) FP16/BF16
    Sin_cache_ptr,      # (max_delta_span, D) FP16/BF16
    sm_scale: tl.constexpr,
    delta_bias: tl.constexpr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_qpb, stride_qpm,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_btb, stride_btn,
    stride_otb, stride_otn,
    stride_bsb, stride_bsn,
    stride_vlb, stride_vln,
    stride_cos_d, stride_cos_dim,
    stride_sin_d, stride_sin_dim,
    q_len: int,
    num_total_blocks: int,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SOFTCAP: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    USE_TF32: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    tile_m = tl.program_id(2)
    kv_head = cur_head // (num_heads // num_kv_heads)

    offs_m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_in_bounds = offs_m < q_len
    q_pos = tl.load(Q_pos_ptr + cur_batch * stride_qpb + offs_m * stride_qpm, mask=m_in_bounds, other=-1)
    m_valid = m_in_bounds & (q_pos >= 0)

    max_q_pos = tl.max(tl.where(m_valid, q_pos, -1), axis=0)
    if max_q_pos < 0:
        return
    max_causal_limit = max_q_pos + 1

    min_q_pos = tl.min(tl.where(m_valid, q_pos, 2147483647), axis=0)
    min_win_start = (min_q_pos + 1 - SLIDING_WINDOW) if SLIDING_WINDOW > 0 else 0

    offs_d = tl.arange(0, HEAD_DIM)
    rot_idx = (offs_d + HEAD_DIM // 2) % HEAD_DIM
    rot_sign = tl.where(offs_d < HEAD_DIM // 2, -1.0, 1.0).to(tl.float32)

    q_base = Q_ptr + cur_batch * stride_qb + cur_head * stride_qh + offs_m[:, None] * stride_qm
    q_mask = m_valid[:, None]
    q = tl.load(q_base + offs_d[None, :] * stride_qd, mask=q_mask, other=0.0).to(tl.float32)
    q_rot = tl.load(q_base + rot_idx[None, :] * stride_qd, mask=q_mask, other=0.0).to(tl.float32) * rot_sign[None, :]

    m_prev = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_prev = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    offs_n = tl.arange(0, BLOCK_SIZE)

    prev_delta = tl.full([], -2147483647, tl.int32)
    q_adj = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for b in range(num_total_blocks):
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
            k_ptrs = (
                K_pool_ptr
                + phys_block * stride_kb
                + kv_head * stride_kh
                + offs_n[:, None] * stride_kn
                + offs_d[None, :] * stride_kd
            )
            k = tl.load(k_ptrs, mask=kv_mask, other=0.0)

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

            scores = tl.where(causal_mask, scores, -float("inf"))

            m_curr = tl.max(scores, axis=1)
            m_new = tl.maximum(m_prev, m_curr)
            p = tl.exp(scores - m_new[:, None])
            p = tl.where(causal_mask, p, 0.0)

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

    l_safe = tl.where(l_prev > 0.0, l_prev, 1.0)
    out = tl.where(m_valid[:, None], acc / l_safe[:, None], 0.0).to(Out_ptr.dtype.element_ty)
    out_ptrs = Out_ptr + cur_batch * stride_ob + cur_head * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(out_ptrs, out, mask=m_in_bounds[:, None])


@triton.jit(do_not_specialize=_PREFILL_NO_SPEC)
def _triton_adjoint_prefill_int8_kernel(
    Q_ptr, Q_pos_ptr,
    K_pool_ptr, V_pool_ptr, K_scale_ptr, V_scale_ptr, Out_ptr,
    Block_table_ptr, Offset_table_ptr, Block_start_ptr, Valid_lens_ptr,
    Cos_cache_ptr, Sin_cache_ptr,
    sm_scale: tl.constexpr, delta_bias: tl.constexpr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_qpb, stride_qpm,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ksb, stride_ksh, stride_ksn,
    stride_vsb, stride_vsh, stride_vsn,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_btb, stride_btn, stride_otb, stride_otn,
    stride_bsb, stride_bsn, stride_vlb, stride_vln,
    stride_cos_d, stride_cos_dim, stride_sin_d, stride_sin_dim,
    q_len: int, num_total_blocks: int,
    num_heads: tl.constexpr, num_kv_heads: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr,
    SOFTCAP: tl.constexpr, SLIDING_WINDOW: tl.constexpr, USE_TF32: tl.constexpr,
    USE_FP8_DOT: tl.constexpr,
    IS_FP8: tl.constexpr = False,
):
    """Tiled BLOCK_M=16 Adjoint Prefill for INT8 / FP8 KV pools."""
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    tile_m = tl.program_id(2)
    kv_head = cur_head // (num_heads // num_kv_heads)

    offs_m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_in_bounds = offs_m < q_len
    q_pos = tl.load(Q_pos_ptr + cur_batch * stride_qpb + offs_m * stride_qpm, mask=m_in_bounds, other=-1)
    m_valid = m_in_bounds & (q_pos >= 0)

    max_q_pos = tl.max(tl.where(m_valid, q_pos, -1), axis=0)
    if max_q_pos < 0:
        return
    max_causal_limit = max_q_pos + 1
    min_q_pos = tl.min(tl.where(m_valid, q_pos, 2147483647), axis=0)
    min_win_start = (min_q_pos + 1 - SLIDING_WINDOW) if SLIDING_WINDOW > 0 else 0

    offs_d = tl.arange(0, HEAD_DIM)
    rot_idx = (offs_d + HEAD_DIM // 2) % HEAD_DIM
    rot_sign = tl.where(offs_d < HEAD_DIM // 2, -1.0, 1.0).to(tl.float32)

    q_base = Q_ptr + cur_batch * stride_qb + cur_head * stride_qh + offs_m[:, None] * stride_qm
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

    for b in range(num_total_blocks):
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

            kv_mask = n_valid[:, None]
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
            p = tl.exp(scores - m_new[:, None])
            p = tl.where(causal_mask, p, 0.0)

            alpha = tl.exp(m_prev - m_new)
            alpha = tl.where(m_new > -float("inf"), alpha, 0.0)
            l_new = alpha * l_prev + tl.sum(p, axis=1)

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

    l_safe = tl.where(l_prev > 0.0, l_prev, 1.0)
    out = tl.where(m_valid[:, None], acc / l_safe[:, None], 0.0).to(Out_ptr.dtype.element_ty)
    out_ptrs = Out_ptr + cur_batch * stride_ob + cur_head * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(out_ptrs, out, mask=m_in_bounds[:, None])


@triton.jit(do_not_specialize=_PREFILL_NO_SPEC)
def _triton_adjoint_prefill_k8v4_kernel(
    Q_ptr, Q_pos_ptr,
    K_pool_ptr, V_pool_ptr, K_scale_ptr, V_scale_ptr, Out_ptr,
    Block_table_ptr, Offset_table_ptr, Block_start_ptr, Valid_lens_ptr,
    Cos_cache_ptr, Sin_cache_ptr,
    sm_scale: tl.constexpr, delta_bias: tl.constexpr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_qpb, stride_qpm,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ksb, stride_ksh, stride_ksn,
    stride_vsb, stride_vsh, stride_vsn, stride_vsg,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_btb, stride_btn, stride_otb, stride_otn,
    stride_bsb, stride_bsn, stride_vlb, stride_vln,
    stride_cos_d, stride_cos_dim, stride_sin_d, stride_sin_dim,
    q_len: int, num_total_blocks: int,
    num_heads: tl.constexpr, num_kv_heads: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr,
    V_GROUP_HALF_DIM: tl.constexpr,
    SOFTCAP: tl.constexpr, SLIDING_WINDOW: tl.constexpr, USE_TF32: tl.constexpr,
):
    """Tiled BLOCK_M=16 Tensor-Core Adjoint Prefill / Sparse Bridge kernel for K8V4 pools.

    Loads each INT8-Key / Group-32-INT4-Value physical KV block ONCE per 16 query tokens
    (16x lower HBM traffic than single-token loops), unpacks INT4 value nibbles in SRAM,
    caches `prev_delta` in registers, and computes QK^T and PV on Tensor Cores (`tl.dot`).
    """
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    tile_m = tl.program_id(2)
    kv_head = cur_head // (num_heads // num_kv_heads)

    offs_m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_in_bounds = offs_m < q_len
    q_pos = tl.load(Q_pos_ptr + cur_batch * stride_qpb + offs_m * stride_qpm, mask=m_in_bounds, other=-1)
    m_valid = m_in_bounds & (q_pos >= 0)

    max_q_pos = tl.max(tl.where(m_valid, q_pos, -1), axis=0)
    if max_q_pos < 0:
        return
    max_causal_limit = max_q_pos + 1
    min_q_pos = tl.min(tl.where(m_valid, q_pos, 2147483647), axis=0)
    min_win_start = (min_q_pos + 1 - SLIDING_WINDOW) if SLIDING_WINDOW > 0 else 0

    HALF: tl.constexpr = HEAD_DIM // 2
    offs_d = tl.arange(0, HEAD_DIM)
    rot_idx = (offs_d + HALF) % HEAD_DIM
    rot_sign = tl.where(offs_d < HALF, -1.0, 1.0).to(tl.float32)

    q_base = Q_ptr + cur_batch * stride_qb + cur_head * stride_qh + offs_m[:, None] * stride_qm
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

    for b in range(num_total_blocks):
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
            p = tl.exp(scores - m_new[:, None])
            p = tl.where(causal_mask, p, 0.0)

            alpha = tl.exp(m_prev - m_new)
            alpha = tl.where(m_new > -float("inf"), alpha, 0.0)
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

            # Keep P @ V in FP32/TF32 (inner dim BLOCK_SIZE=16 is memory-bound, and avoids
            # FP16 min-normal 6.1e-5 underflow on distant long-context needle weights).
            if USE_TF32:
                acc_e = acc_e * alpha[:, None] + tl.dot(p, ve, input_precision="tf32")
                acc_o = acc_o * alpha[:, None] + tl.dot(p, vo, input_precision="tf32")
            else:
                acc_e = acc_e * alpha[:, None] + tl.dot(p, ve, input_precision="ieee")
                acc_o = acc_o * alpha[:, None] + tl.dot(p, vo, input_precision="ieee")

            m_prev = m_new
            l_prev = l_new

    l_safe = tl.where(l_prev > 0.0, l_prev, 1.0)
    out_e = tl.where(m_valid[:, None], acc_e / l_safe[:, None], 0.0).to(Out_ptr.dtype.element_ty)
    out_o = tl.where(m_valid[:, None], acc_o / l_safe[:, None], 0.0).to(Out_ptr.dtype.element_ty)
    out_base = Out_ptr + cur_batch * stride_ob + cur_head * stride_oh + offs_m[:, None] * stride_om
    tl.store(out_base + offs_e[None, :] * stride_od, out_e, mask=m_in_bounds[:, None])
    tl.store(out_base + offs_o[None, :] * stride_od, out_o, mask=m_in_bounds[:, None])


def triton_adjoint_prefill_attention(
    q: torch.Tensor,
    q_positions: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    offset_tables: torch.Tensor,
    sm_scale: Optional[float] = None,
    base: float = 10000.0,
    block_start_tables: Optional[torch.Tensor] = None,
    valid_lens_tables: Optional[torch.Tensor] = None,
    k_scales: Optional[torch.Tensor] = None,
    v_scales: Optional[torch.Tensor] = None,
    delta_bias: int = 32768,
    attn_logit_softcapping: float = 0.0,
    sliding_window: int = 0,
    inv_freq: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Tiled batched Adjoint Prefill over paged canonical + suffix KV pools.

    Supports FP16/BF16 and INT8/FP8 via tiled BLOCK_M=16 Tensor Core kernels;
    for K8V4/INT4 or block_size < 16 dispatches cleanly through sparse bridge kernels.
    """
    batch_size, num_heads, q_len, head_dim = q.shape
    if q_len == 0:
        return torch.empty_like(q)

    num_kv_heads = k_pool.shape[1]
    block_size = k_pool.shape[2]
    max_blocks = block_tables.shape[1]

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    block_tables = block_tables.to(torch.int32).contiguous()
    offset_tables = offset_tables.to(torch.int32).contiguous()
    q_positions = q_positions.to(torch.int32).contiguous()

    if block_start_tables is None:
        block_start_tables = (
            torch.arange(max_blocks, device=q.device, dtype=torch.int32) * block_size
        ).unsqueeze(0).expand(batch_size, -1).contiguous()
    else:
        block_start_tables = block_start_tables.to(torch.int32).contiguous()

    if valid_lens_tables is None:
        valid_lens_tables = torch.full(
            (batch_size, max_blocks), block_size, device=q.device, dtype=torch.int32
        )
    else:
        valid_lens_tables = valid_lens_tables.to(torch.int32).contiguous()

    is_k8v4 = (
        k_scales is not None
        and v_scales is not None
        and k_pool.dtype == torch.int8
        and v_pool.dtype == torch.uint8
    )

    # For block_size < 16 or INT4 (both uint8), delegate to quantized sparse bridge fast-path
    if block_size < 16 or (k_pool.dtype == torch.uint8) or (v_pool.dtype == torch.uint8 and not is_k8v4):
        from .dispatch import sparse_bridge_attention
        return sparse_bridge_attention(
            q_bridge=q,
            bridge_positions=q_positions,
            k_pool=k_pool,
            v_pool=v_pool,
            block_tables=block_tables,
            offset_tables=offset_tables,
            sm_scale=sm_scale,
            base=base,
            block_start_tables=block_start_tables,
            valid_lens_tables=valid_lens_tables,
            k_scales=k_scales,
            v_scales=v_scales,
            delta_bias=delta_bias,
            attn_logit_softcapping=attn_logit_softcapping,
            sliding_window=sliding_window,
            inv_freq=inv_freq,
        )

    orig_dtype = q.dtype
    cdt = q.dtype if (q.dtype == torch.float16 or (q.dtype == torch.bfloat16 and _supports_native_bf16(q.device))) else torch.float16
    if k_scales is None and k_pool.dtype == torch.bfloat16 and not _supports_native_bf16(q.device):
        raise RuntimeError("Native Triton BF16 requires sm_80+")
    q_in = q if q.dtype == cdt else q.to(cdt)
    # Use FP32 cos/sin cache to preserve RoPE precision at large deltas and avoid a
    # Triton 3.1.0 LLVM codegen bug when loading FP16 cos/sin inside nested branches.
    cos_cache, sin_cache, delta_bias_val = get_cos_sin_cache(
        head_dim=head_dim, base=base, max_delta=delta_bias,
        device=q.device, dtype=torch.float32, inv_freq=inv_freq,
    )

    out = torch.empty_like(q_in)
    BLOCK_M = 16
    num_m_tiles = (q_len + BLOCK_M - 1) // BLOCK_M
    use_tf32 = _supports_native_bf16(q.device)
    grid = (batch_size, num_heads, num_m_tiles)

    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    is_int8_or_fp8 = (not is_k8v4) and k_scales is not None and v_scales is not None and (
        k_pool.dtype == torch.int8 or (fp8_dt is not None and k_pool.dtype == fp8_dt)
    )
    gqa_group = num_heads // num_kv_heads
    use_gqa_prefill = (
        gqa_group >= 2
        and gqa_group <= 32
        and max_blocks >= 16
        and block_size >= 16
    )

    with torch.cuda.device(q.device):
        if is_k8v4:
            ks = (k_scales.squeeze(-1) if k_scales.dim() == 4 else k_scales).to(cdt)
            vs = (v_scales.unsqueeze(-1) if v_scales.dim() == 3 else v_scales).to(cdt)
            if use_gqa_prefill:
                launch_gqa_prefill_attention(
                    "k8v4", q_in, q_positions, k_pool, v_pool, ks, vs, out,
                    block_tables, offset_tables, block_start_tables, valid_lens_tables,
                    cos_cache, sin_cache, sm_scale, delta_bias_val,
                    attn_logit_softcapping, sliding_window, use_tf32,
                )
            else:
                num_v_groups = vs.shape[-1]
                v_group_half_dim = (head_dim // 2) // num_v_groups
                k8v4_bm = 16
                k8v4_grid = (batch_size, num_heads, (q_len + k8v4_bm - 1) // k8v4_bm)
                _triton_adjoint_prefill_k8v4_kernel[k8v4_grid](
                    q_in, q_positions, k_pool, v_pool, ks, vs, out,
                    block_tables, offset_tables, block_start_tables, valid_lens_tables,
                    cos_cache, sin_cache,
                    sm_scale=sm_scale, delta_bias=delta_bias_val,
                    stride_qb=q_in.stride(0), stride_qh=q_in.stride(1), stride_qm=q_in.stride(2), stride_qd=q_in.stride(3),
                    stride_qpb=q_positions.stride(0), stride_qpm=q_positions.stride(1),
                    stride_kb=k_pool.stride(0), stride_kh=k_pool.stride(1), stride_kn=k_pool.stride(2), stride_kd=k_pool.stride(3),
                    stride_vb=v_pool.stride(0), stride_vh=v_pool.stride(1), stride_vn=v_pool.stride(2), stride_vd=v_pool.stride(3),
                    stride_ksb=ks.stride(0), stride_ksh=ks.stride(1), stride_ksn=ks.stride(2),
                    stride_vsb=vs.stride(0), stride_vsh=vs.stride(1), stride_vsn=vs.stride(2), stride_vsg=vs.stride(3),
                    stride_ob=out.stride(0), stride_oh=out.stride(1), stride_om=out.stride(2), stride_od=out.stride(3),
                    stride_btb=block_tables.stride(0), stride_btn=block_tables.stride(1),
                    stride_otb=offset_tables.stride(0), stride_otn=offset_tables.stride(1),
                    stride_bsb=block_start_tables.stride(0), stride_bsn=block_start_tables.stride(1),
                    stride_vlb=valid_lens_tables.stride(0), stride_vln=valid_lens_tables.stride(1),
                    stride_cos_d=cos_cache.stride(0), stride_cos_dim=cos_cache.stride(1),
                    stride_sin_d=sin_cache.stride(0), stride_sin_dim=sin_cache.stride(1),
                    q_len=q_len, num_total_blocks=max_blocks,
                    num_heads=num_heads, num_kv_heads=num_kv_heads,
                    BLOCK_M=k8v4_bm, BLOCK_SIZE=block_size, HEAD_DIM=head_dim,
                    V_GROUP_HALF_DIM=v_group_half_dim,
                    SOFTCAP=float(attn_logit_softcapping), SLIDING_WINDOW=int(sliding_window),
                    USE_TF32=use_tf32,
                    num_warps=4, num_stages=2,
                )
        elif is_int8_or_fp8:
            ks = (k_scales.squeeze(-1) if k_scales.dim() == 4 else k_scales).to(cdt)
            vs = (v_scales.squeeze(-1) if v_scales.dim() == 4 else v_scales).to(cdt)
            use_fp8_dot = bool(
                fp8_dt is not None
                and k_pool.dtype == fp8_dt
                and _supports_native_fp8(q.device)
            )
            if use_gqa_prefill:
                launch_gqa_prefill_attention(
                    "int8", q_in, q_positions, k_pool, v_pool, ks, vs, out,
                    block_tables, offset_tables, block_start_tables, valid_lens_tables,
                    cos_cache, sin_cache, sm_scale, delta_bias_val,
                    attn_logit_softcapping, sliding_window, use_tf32, use_fp8_dot=use_fp8_dot,
                )
            else:
                _triton_adjoint_prefill_int8_kernel[grid](
                    q_in, q_positions, k_pool, v_pool, ks, vs, out,
                    block_tables, offset_tables, block_start_tables, valid_lens_tables,
                    cos_cache, sin_cache,
                    sm_scale=sm_scale, delta_bias=delta_bias_val,
                    stride_qb=q_in.stride(0), stride_qh=q_in.stride(1), stride_qm=q_in.stride(2), stride_qd=q_in.stride(3),
                    stride_qpb=q_positions.stride(0), stride_qpm=q_positions.stride(1),
                    stride_kb=k_pool.stride(0), stride_kh=k_pool.stride(1), stride_kn=k_pool.stride(2), stride_kd=k_pool.stride(3),
                    stride_vb=v_pool.stride(0), stride_vh=v_pool.stride(1), stride_vn=v_pool.stride(2), stride_vd=v_pool.stride(3),
                    stride_ksb=ks.stride(0), stride_ksh=ks.stride(1), stride_ksn=ks.stride(2),
                    stride_vsb=vs.stride(0), stride_vsh=vs.stride(1), stride_vsn=vs.stride(2),
                    stride_ob=out.stride(0), stride_oh=out.stride(1), stride_om=out.stride(2), stride_od=out.stride(3),
                    stride_btb=block_tables.stride(0), stride_btn=block_tables.stride(1),
                    stride_otb=offset_tables.stride(0), stride_otn=offset_tables.stride(1),
                    stride_bsb=block_start_tables.stride(0), stride_bsn=block_start_tables.stride(1),
                    stride_vlb=valid_lens_tables.stride(0), stride_vln=valid_lens_tables.stride(1),
                    stride_cos_d=cos_cache.stride(0), stride_cos_dim=cos_cache.stride(1),
                    stride_sin_d=sin_cache.stride(0), stride_sin_dim=sin_cache.stride(1),
                    q_len=q_len, num_total_blocks=max_blocks,
                    num_heads=num_heads, num_kv_heads=num_kv_heads,
                    BLOCK_M=BLOCK_M, BLOCK_SIZE=block_size, HEAD_DIM=head_dim,
                    SOFTCAP=float(attn_logit_softcapping), SLIDING_WINDOW=int(sliding_window),
                    USE_TF32=use_tf32,
                    USE_FP8_DOT=use_fp8_dot,
                    IS_FP8=bool(fp8_dt is not None and k_pool.dtype == fp8_dt),
                    num_warps=4, num_stages=2,
                )
        else:
            if use_gqa_prefill:
                launch_gqa_prefill_attention(
                    "fp", q_in, q_positions, k_pool, v_pool, None, None, out,
                    block_tables, offset_tables, block_start_tables, valid_lens_tables,
                    cos_cache, sin_cache, sm_scale, delta_bias_val,
                    attn_logit_softcapping, sliding_window, use_tf32,
                )
            else:
                _triton_adjoint_prefill_fp_kernel[grid](
                    q_in, q_positions, k_pool, v_pool, out,
                    block_tables, offset_tables, block_start_tables, valid_lens_tables,
                    cos_cache, sin_cache,
                    sm_scale=sm_scale, delta_bias=delta_bias_val,
                    stride_qb=q_in.stride(0), stride_qh=q_in.stride(1), stride_qm=q_in.stride(2), stride_qd=q_in.stride(3),
                    stride_qpb=q_positions.stride(0), stride_qpm=q_positions.stride(1),
                    stride_kb=k_pool.stride(0), stride_kh=k_pool.stride(1), stride_kn=k_pool.stride(2), stride_kd=k_pool.stride(3),
                    stride_vb=v_pool.stride(0), stride_vh=v_pool.stride(1), stride_vn=v_pool.stride(2), stride_vd=v_pool.stride(3),
                    stride_ob=out.stride(0), stride_oh=out.stride(1), stride_om=out.stride(2), stride_od=out.stride(3),
                    stride_btb=block_tables.stride(0), stride_btn=block_tables.stride(1),
                    stride_otb=offset_tables.stride(0), stride_otn=offset_tables.stride(1),
                    stride_bsb=block_start_tables.stride(0), stride_bsn=block_start_tables.stride(1),
                    stride_vlb=valid_lens_tables.stride(0), stride_vln=valid_lens_tables.stride(1),
                    stride_cos_d=cos_cache.stride(0), stride_cos_dim=cos_cache.stride(1),
                    stride_sin_d=sin_cache.stride(0), stride_sin_dim=sin_cache.stride(1),
                    q_len=q_len, num_total_blocks=max_blocks,
                    num_heads=num_heads, num_kv_heads=num_kv_heads,
                    BLOCK_M=BLOCK_M, BLOCK_SIZE=block_size, HEAD_DIM=head_dim,
                    SOFTCAP=float(attn_logit_softcapping), SLIDING_WINDOW=int(sliding_window),
                    USE_TF32=use_tf32,
                    num_warps=4, num_stages=2,
                )

    return out if out.dtype == orig_dtype else out.to(orig_dtype)
