"""Pure PyTorch Fallback Kernels for Adjoint PagedAttention, Sparse Bridge Repair & Adjoint Prefill.

Hardware-agnostic vectorized implementation designed for:
1. Apple Silicon (MPS)
2. CPU-only and ARM environments
3. AMD ROCm without Triton JIT or non-Triton PyTorch builds
4. CPU-Offloaded KV Pooling (when q is on GPU and k_pool/v_pool reside in Pinned Host RAM)
5. CI/CD test runners without GPUs
"""

import math
from typing import Optional
import torch

from dag_kv.core.rope_adjoint import apply_adjoint_rope, apply_rope_half


def _apply_adjoint_with_inv_freq(
    q_vec: torch.Tensor,
    delta: int,
    head_dim: int,
    base: float,
    inv_freq: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if delta == 0:
        return q_vec
    if inv_freq is not None:
        pos = torch.tensor([float(delta)], dtype=torch.float32, device=q_vec.device)
        angles = pos.unsqueeze(-1) * inv_freq.to(device=q_vec.device, dtype=torch.float32).unsqueeze(0)
        angles = torch.cat([angles, angles], dim=-1)
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        while cos.dim() < q_vec.dim():
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)
        from dag_kv.core.rope_adjoint import rotate_half
        return (q_vec * cos) - (rotate_half(q_vec) * sin)
    return apply_adjoint_rope(q_vec, delta=delta, dim=head_dim, base=base)


def _dequant_block(blk: torch.Tensor, scales: Optional[torch.Tensor], device: torch.device) -> torch.Tensor:
    blk_dev = blk.to(device, non_blocking=True) if blk.device != device else blk
    if scales is None:
        return blk_dev.to(torch.float32)
    sc_dev = scales.to(device, non_blocking=True) if scales.device != device else scales
    if blk_dev.dtype == torch.uint8:
        from dag_kv.core.quantizer import KVQuantizer
        return KVQuantizer.dequantize_int4(blk_dev, sc_dev, out_dtype=torch.float32)
    sc_f = sc_dev.to(torch.float32)
    if sc_f.dim() == blk_dev.dim() - 1:
        sc_f = sc_f.unsqueeze(-1)
    return blk_dev.to(torch.float32) * sc_f


def pytorch_adjoint_paged_attention(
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
    k_scales: Optional[torch.Tensor] = None,
    v_scales: Optional[torch.Tensor] = None,
    delta_bias: int = 32768,
    attn_logit_softcapping: float = 0.0,
    sliding_window: int = 0,
    inv_freq: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Vectorized PyTorch implementation of Adjoint PagedAttention decode."""
    batch_size, num_heads, q_len, head_dim = q.shape
    max_blocks, num_kv_heads, block_size, _ = k_pool.shape
    device = q.device
    out_dtype = q.dtype

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    num_total_blocks = block_tables.shape[1]
    gqa_ratio = num_heads // num_kv_heads

    if block_start_tables is None:
        block_start_tables = (
            torch.arange(num_total_blocks, device=device, dtype=torch.int32).unsqueeze(0).expand(batch_size, -1)
            * block_size
        )
    if valid_lens_tables is None:
        valid_lens_tables = torch.full(
            (batch_size, num_total_blocks), block_size, device=device, dtype=torch.int32
        )

    out = torch.zeros((batch_size, num_heads, q_len, head_dim), dtype=out_dtype, device=device)

    for b_idx in range(batch_size):
        seq_len = int(seq_lens[b_idx].item())
        if seq_len <= 0:
            continue

        win_start = (seq_len - sliding_window) if sliding_window > 0 else 0
        q_b = q[b_idx, :, 0, :].to(torch.float32)  # (num_heads, head_dim)
        m_prev = torch.full((num_heads,), float("-inf"), device=device, dtype=torch.float32)
        l_prev = torch.zeros((num_heads,), device=device, dtype=torch.float32)
        acc = torch.zeros((num_heads, head_dim), device=device, dtype=torch.float32)

        prev_delta = None
        q_adj = q_b

        for blk_idx in range(num_total_blocks):
            blk_start = int(block_start_tables[b_idx, blk_idx].item())
            valid_len = int(valid_lens_tables[b_idx, blk_idx].item())

            if blk_start >= seq_len or valid_len <= 0:
                continue
            if sliding_window > 0 and blk_start + valid_len <= win_start:
                continue

            phys_block = int(block_tables[b_idx, blk_idx].item())
            delta = int(offset_tables[b_idx, blk_idx].item())

            if delta != prev_delta:
                q_adj = _apply_adjoint_with_inv_freq(q_b, delta=delta, head_dim=head_dim, base=base, inv_freq=inv_freq)
                prev_delta = delta

            k_blk = _dequant_block(k_pool[phys_block], k_scales[phys_block] if k_scales is not None else None, device)
            v_blk = _dequant_block(v_pool[phys_block], v_scales[phys_block] if v_scales is not None else None, device)

            if gqa_ratio > 1:
                k_blk = k_blk.repeat_interleave(gqa_ratio, dim=0)
                v_blk = v_blk.repeat_interleave(gqa_ratio, dim=0)

            offs = torch.arange(block_size, device=device)
            tok_pos = blk_start + offs
            mask = (offs < valid_len) & (tok_pos < seq_len)
            if sliding_window > 0:
                mask = mask & (tok_pos >= win_start)

            if not mask.any():
                continue

            scores = torch.sum(q_adj.unsqueeze(1) * k_blk, dim=-1) * sm_scale
            if attn_logit_softcapping > 0.0:
                scores = attn_logit_softcapping * torch.tanh(scores / attn_logit_softcapping)
            scores[:, ~mask] = float("-inf")

            m_curr = torch.max(scores, dim=-1).values
            m_new = torch.maximum(m_prev, m_curr)

            p = torch.exp(scores - m_new.unsqueeze(-1))
            p[:, ~mask] = 0.0

            alpha = torch.exp(m_prev - m_new)
            alpha = torch.where(torch.isnan(alpha), torch.zeros_like(alpha), alpha)
            l_new = alpha * l_prev + torch.sum(p, dim=-1)

            p_v = torch.bmm(p.unsqueeze(1), v_blk).squeeze(1)
            acc = alpha.unsqueeze(-1) * acc + p_v

            m_prev = m_new
            l_prev = l_new

        l_prev_safe = torch.clamp(l_prev.unsqueeze(-1), min=1e-8)
        out_b = acc / l_prev_safe
        out[b_idx, :, 0, :] = out_b.to(out_dtype)

    return out


def pytorch_sparse_bridge_attention(
    q_bridge: torch.Tensor,
    bridge_positions: torch.Tensor,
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
    """Vectorized PyTorch implementation of Fused Ragged Micro-Prefill / Adjoint Prefill."""
    batch_size, num_heads, num_bridge, head_dim = q_bridge.shape
    max_blocks, num_kv_heads, block_size, _ = k_pool.shape
    device = q_bridge.device
    out_dtype = q_bridge.dtype

    if num_bridge == 0:
        return torch.empty_like(q_bridge)

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    num_total_blocks = block_tables.shape[1]
    gqa_ratio = num_heads // num_kv_heads

    if block_start_tables is None:
        block_start_tables = (
            torch.arange(num_total_blocks, device=device, dtype=torch.int32).unsqueeze(0).expand(batch_size, -1)
            * block_size
        )
    if valid_lens_tables is None:
        valid_lens_tables = torch.full(
            (batch_size, num_total_blocks), block_size, device=device, dtype=torch.int32
        )

    out = torch.zeros((batch_size, num_heads, num_bridge, head_dim), dtype=out_dtype, device=device)

    for b_idx in range(batch_size):
        q_pos_b = bridge_positions[b_idx].to(device=device, dtype=torch.int32)  # (num_bridge,)
        valid_q = q_pos_b >= 0
        if not valid_q.any():
            continue

        max_causal = int(q_pos_b[valid_q].max().item()) + 1
        min_win = (int(q_pos_b[valid_q].min().item()) + 1 - sliding_window) if sliding_window > 0 else 0

        q_b = q_bridge[b_idx].to(torch.float32)  # (num_heads, num_bridge, head_dim)
        m_prev = torch.full((num_heads, num_bridge), float("-inf"), device=device, dtype=torch.float32)
        l_prev = torch.zeros((num_heads, num_bridge), device=device, dtype=torch.float32)
        acc = torch.zeros((num_heads, num_bridge, head_dim), device=device, dtype=torch.float32)

        prev_delta = None
        q_adj = q_b
        offs = torch.arange(block_size, device=device, dtype=torch.int32)

        for blk_idx in range(num_total_blocks):
            blk_start = int(block_start_tables[b_idx, blk_idx].item())
            valid_len = int(valid_lens_tables[b_idx, blk_idx].item())

            if blk_start >= max_causal or valid_len <= 0:
                continue
            if sliding_window > 0 and blk_start + valid_len <= min_win:
                continue

            phys_block = int(block_tables[b_idx, blk_idx].item())
            delta = int(offset_tables[b_idx, blk_idx].item())

            if delta != prev_delta:
                q_adj = _apply_adjoint_with_inv_freq(q_b, delta=delta, head_dim=head_dim, base=base, inv_freq=inv_freq)
                prev_delta = delta

            k_blk = _dequant_block(k_pool[phys_block], k_scales[phys_block] if k_scales is not None else None, device)
            v_blk = _dequant_block(v_pool[phys_block], v_scales[phys_block] if v_scales is not None else None, device)

            if gqa_ratio > 1:
                k_blk = k_blk.repeat_interleave(gqa_ratio, dim=0)
                v_blk = v_blk.repeat_interleave(gqa_ratio, dim=0)

            tok_pos = blk_start + offs  # (block_size,)
            n_mask = offs < valid_len  # (block_size,)
            # (num_bridge, block_size)
            causal_mask = valid_q.unsqueeze(1) & n_mask.unsqueeze(0) & (tok_pos.unsqueeze(0) <= q_pos_b.unsqueeze(1))
            if sliding_window > 0:
                causal_mask = causal_mask & (tok_pos.unsqueeze(0) >= (q_pos_b.unsqueeze(1) + 1 - sliding_window))

            if not causal_mask.any():
                continue

            # (H, num_bridge, D) @ (H, D, block_size) -> (H, num_bridge, block_size)
            scores = torch.matmul(q_adj, k_blk.transpose(-1, -2)) * sm_scale
            if attn_logit_softcapping > 0.0:
                scores = attn_logit_softcapping * torch.tanh(scores / attn_logit_softcapping)
            scores = scores.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))

            m_curr = torch.max(scores, dim=-1).values  # (H, num_bridge)
            m_new = torch.maximum(m_prev, m_curr)

            p = torch.exp(scores - m_new.unsqueeze(-1))
            p = p.masked_fill(~causal_mask.unsqueeze(0), 0.0)

            alpha = torch.exp(m_prev - m_new)
            alpha = torch.where(torch.isnan(alpha) | torch.isinf(m_new), torch.zeros_like(alpha), alpha)
            l_new = alpha * l_prev + torch.sum(p, dim=-1)

            p_v = torch.matmul(p, v_blk)  # (H, num_bridge, D)
            acc = alpha.unsqueeze(-1) * acc + p_v

            m_prev = m_new
            l_prev = l_new

        l_safe = torch.clamp(l_prev.unsqueeze(-1), min=1e-8)
        out_b = torch.where(valid_q.view(1, num_bridge, 1), acc / l_safe, torch.zeros_like(acc))
        out[b_idx] = out_b.to(out_dtype)

    return out


pytorch_adjoint_prefill_attention = pytorch_sparse_bridge_attention
