"""Apple Silicon Native MLX Backend for Query-Side Adjoint RoPE PagedAttention.

Automatically engages on Apple Silicon (M1/M2/M3/M4) when `mlx` (`mlx.core`) is
installed, keeping physical KV blocks 100% read-only in Unified Memory and applying
Query-Side Adjoint counter-rotation R(-Delta_b) in MLX Metal kernels.
"""

import math
from typing import Optional
import torch

_HAS_MLX = False
try:
    import mlx.core as mx  # type: ignore[import-not-found]
    _HAS_MLX = True
except ImportError:
    mx = None
    _HAS_MLX = False


def is_mlx_available() -> bool:
    """Returns True if Apple MLX (`mlx.core`) is installed and importable."""
    return _HAS_MLX


def _mlx_rotate_half(x):
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def mlx_adjoint_paged_attention(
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
    attn_logit_softcapping: float = 0.0,
    sliding_window: int = 0,
    inv_freq: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Executes Query-Side Adjoint RoPE PagedAttention natively on Apple Silicon via MLX."""
    if not _HAS_MLX:
        raise RuntimeError("MLX backend requested but `mlx` is not installed (Apple Silicon only)")

    orig_dev = q.device
    orig_dtype = q.dtype
    B, H, _, D = q.shape
    _, KVH, BS, _ = k_pool.shape
    M = block_tables.shape[1]
    gqa = H // KVH
    scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(D)

    q_mx = mx.array(q.detach().cpu().float().numpy())
    k_mx = mx.array(k_pool.detach().cpu().float().numpy())
    v_mx = mx.array(v_pool.detach().cpu().float().numpy())
    bt_np = block_tables.detach().cpu().numpy()
    ot_np = offset_tables.detach().cpu().numpy()
    sl_np = seq_lens.detach().cpu().numpy()
    bs_np = block_start_tables.detach().cpu().numpy() if block_start_tables is not None else None
    vl_np = valid_lens_tables.detach().cpu().numpy() if valid_lens_tables is not None else None

    if inv_freq is not None:
        inv_f = mx.array(inv_freq.detach().cpu().float().numpy())
    else:
        inv_f = 1.0 / (base ** (mx.arange(0, D, 2, dtype=mx.float32) / float(D)))

    out_batches = []
    for b in range(B):
        s_len = int(sl_np[b])
        if s_len <= 0:
            out_batches.append(mx.zeros((H, 1, D), dtype=mx.float32))
            continue

        qb = q_mx[b, :, 0, :]  # (H, D)
        qb_rot = _mlx_rotate_half(qb)
        m_prev = mx.full((H,), -1e30, dtype=mx.float32)
        l_prev = mx.zeros((H,), dtype=mx.float32)
        acc = mx.zeros((H, D), dtype=mx.float32)

        for lb in range(M):
            b_start = int(bs_np[b, lb]) if bs_np is not None else lb * BS
            if b_start >= s_len:
                continue
            v_len = int(vl_np[b, lb]) if vl_np is not None else BS
            v_len = min(v_len, s_len - b_start)
            if v_len <= 0:
                continue

            pid = int(bt_np[b, lb])
            delta = int(ot_np[b, lb])
            if delta != 0:
                ang = float(delta) * inv_f
                ang = mx.concatenate([ang, ang], axis=-1)
                q_adj = qb * mx.cos(ang) - qb_rot * mx.sin(ang)
            else:
                q_adj = qb

            kb = k_mx[pid, :, :v_len, :]
            vb = v_mx[pid, :, :v_len, :]
            if gqa > 1:
                kb = mx.repeat(kb, gqa, axis=0)
                vb = mx.repeat(vb, gqa, axis=0)

            scores = mx.sum(q_adj[:, None, :] * kb, axis=-1) * scale  # (H, v_len)
            if attn_logit_softcapping > 0.0:
                scores = attn_logit_softcapping * mx.tanh(scores / attn_logit_softcapping)
            if sliding_window > 0:
                t_pos = mx.arange(b_start, b_start + v_len, dtype=mx.int32)
                win_mask = t_pos >= (s_len - sliding_window)
                scores = mx.where(win_mask[None, :], scores, mx.array(-1e30, dtype=mx.float32))

            m_curr = mx.max(scores, axis=-1)
            m_new = mx.maximum(m_prev, m_curr)
            p = mx.exp(scores - m_new[:, None])
            alpha = mx.exp(m_prev - m_new)
            l_new = alpha * l_prev + mx.sum(p, axis=-1)
            acc = acc * alpha[:, None] + mx.sum(p[:, :, None] * vb, axis=1)
            m_prev = m_new
            l_prev = l_new

        out_batches.append((acc / mx.maximum(l_prev, 1e-12)[:, None])[:, None, :])

    out_mx = mx.stack(out_batches, axis=0)
    mx.eval(out_mx)
    import numpy as np
    return torch.from_numpy(np.array(out_mx)).to(device=orig_dev, dtype=orig_dtype)
