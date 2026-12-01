"""Fused Triton Decode Kernel for DeepSeek-V2/V3/R1 MLA Decoupled Adjoint RoPE.

Computes exact Multi-Head Latent Attention (MLA) over read-only paged canonical
blocks in ONE fused online-softmax kernel pass:
    Score(q, k; Delta_b) = (<q_nope, k_nope> + <R(-Delta_b) q_rope, k_rope>) * sm_scale

Supports both:
- Expanded MLA (`k_nope` per KV head, `v` per KV head, `k_rope` shared or per KV head)
- Absorbed Latent MLA (`k_nope_pool = v_pool = c_kv_pool` with `kvh = 1` and
  `D_NOPE = D_V = kv_lora_rank`, e.g., 512, paired with shared MQA `k_rope` of dim 64)

Features 64-bit physical block indexing (>2 GiB pools), `prev_delta` register caching
(skipping redundant RoPE loads within the same chunk), and Turing sm_75+ compatibility.
"""

import math
from typing import Optional
import torch
import triton
import triton.language as tl

from .triton_adjoint_paged_attn import _supports_native_bf16, get_cos_sin_cache


@triton.jit
def _triton_adjoint_mla_decode_kernel(
    Q_nope_ptr,         # (B, H, 1, D_NOPE)
    Q_rope_ptr,         # (B, H, 1, D_ROPE)
    K_nope_pool_ptr,    # (N, KVH_N, BS, D_NOPE)
    K_rope_pool_ptr,    # (N, KVH_R, BS, D_ROPE)
    V_pool_ptr,         # (N, KVH_V, BS, D_V)
    Out_ptr,            # (B, H, 1, D_V)
    Block_table_ptr,    # (B, M) INT32
    Offset_table_ptr,   # (B, M) INT32
    Block_start_ptr,    # (B, M) INT32
    Valid_lens_ptr,     # (B, M) INT32
    Seq_lens_ptr,       # (B,) INT32
    Cos_cache_ptr,      # (max_span, D_ROPE)
    Sin_cache_ptr,      # (max_span, D_ROPE)
    sm_scale: tl.constexpr,
    delta_bias: tl.constexpr,
    sqnb, sqnh, sqnd,
    sqrb, sqrh, sqrd,
    sknb, sknh, sknn, sknd,
    skrb, skrh, skrn, skrd,
    svb, svh, svn, svd,
    sob, soh, sod,
    sbtb, sbtn, sotb, sotn, sbsb, sbsn, svlb, svln,
    scd, scdim, ssd, ssdim,
    num_total_blocks: int,
    num_heads: tl.constexpr,
    kvh_nope: tl.constexpr,
    kvh_rope: tl.constexpr,
    kvh_v: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_NOPE_PAD: tl.constexpr,
    D_ROPE: tl.constexpr,
    D_V: tl.constexpr,
    D_V_PAD: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)

    seq_len = tl.load(Seq_lens_ptr + cur_batch)
    if seq_len <= 0:
        return

    h_nope = cur_head // (num_heads // kvh_nope)
    h_rope = cur_head // (num_heads // kvh_rope)
    h_v = cur_head // (num_heads // kvh_v)

    offs_dn = tl.arange(0, D_NOPE_PAD)
    mask_dn = offs_dn < D_NOPE
    offs_dr = tl.arange(0, D_ROPE)
    offs_dv = tl.arange(0, D_V_PAD)
    mask_dv = offs_dv < D_V
    offs_n = tl.arange(0, BLOCK_SIZE)

    rot_idx = (offs_dr + D_ROPE // 2) % D_ROPE
    rot_sign = tl.where(offs_dr < D_ROPE // 2, -1.0, 1.0).to(tl.float32)

    q_nope = tl.load(
        Q_nope_ptr + cur_batch * sqnb + cur_head * sqnh + offs_dn * sqnd,
        mask=mask_dn, other=0.0,
    ).to(tl.float32)
    q_rope = tl.load(
        Q_rope_ptr + cur_batch * sqrb + cur_head * sqrh + offs_dr * sqrd,
    ).to(tl.float32)
    q_rope_rot = tl.load(
        Q_rope_ptr + cur_batch * sqrb + cur_head * sqrh + rot_idx * sqrd,
    ).to(tl.float32) * rot_sign

    m_prev = -float("inf")
    l_prev = 0.0
    acc = tl.zeros([D_V_PAD], dtype=tl.float32)

    prev_delta = -2147483647
    q_rope_adj = q_rope

    for lb in range(num_total_blocks):
        b_start = tl.load(Block_start_ptr + cur_batch * sbsb + lb * sbsn)
        v_len = tl.load(Valid_lens_ptr + cur_batch * svlb + lb * svln)
        if (b_start < seq_len) and (v_len > 0):
            phys_block = tl.load(Block_table_ptr + cur_batch * sbtb + lb * sbtn).to(tl.int64)
            delta = tl.load(Offset_table_ptr + cur_batch * sotb + lb * sotn)

            if delta != prev_delta:
                if delta != 0:
                    d_idx = delta + delta_bias
                    cos_d = tl.load(Cos_cache_ptr + d_idx * scd + offs_dr * scdim).to(tl.float32)
                    sin_d = tl.load(Sin_cache_ptr + d_idx * ssd + offs_dr * ssdim).to(tl.float32)
                    q_rope_adj = q_rope * cos_d - q_rope_rot * sin_d
                else:
                    q_rope_adj = q_rope
                prev_delta = delta

            tok_pos = b_start + offs_n
            n_mask = (offs_n < v_len) & (tok_pos < seq_len)

            kn_ptrs = K_nope_pool_ptr + phys_block * sknb + h_nope * sknh + offs_n[:, None] * sknn + offs_dn[None, :] * sknd
            kr_ptrs = K_rope_pool_ptr + phys_block * skrb + h_rope * skrh + offs_n[:, None] * skrn + offs_dr[None, :] * skrd
            v_ptrs = V_pool_ptr + phys_block * svb + h_v * svh + offs_n[:, None] * svn + offs_dv[None, :] * svd

            k_nope_blk = tl.load(kn_ptrs, mask=n_mask[:, None] & mask_dn[None, :], other=0.0).to(tl.float32)
            k_rope_blk = tl.load(kr_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)

            scores = (tl.sum(q_nope[None, :] * k_nope_blk, axis=1) + tl.sum(q_rope_adj[None, :] * k_rope_blk, axis=1)) * sm_scale
            scores = tl.where(n_mask, scores, -float("inf"))

            m_curr = tl.max(scores, axis=0)
            m_new = tl.maximum(m_prev, m_curr)
            p = tl.exp(scores - m_new)
            p = tl.where(n_mask, p, 0.0)
            alpha = tl.where(m_new > -float("inf"), tl.exp(m_prev - m_new), 0.0)
            l_new = alpha * l_prev + tl.sum(p, axis=0)

            v_blk = tl.load(v_ptrs, mask=n_mask[:, None] & mask_dv[None, :], other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
            m_prev = m_new
            l_prev = l_new

    l_safe = tl.where(l_prev > 0.0, l_prev, 1.0)
    out = (acc / l_safe).to(Out_ptr.dtype.element_ty)
    tl.store(Out_ptr + cur_batch * sob + cur_head * soh + offs_dv * sod, out, mask=mask_dv)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def triton_adjoint_mla_paged_attention(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_nope_pool: torch.Tensor,
    k_rope_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    offset_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: Optional[float] = None,
    base: float = 10000.0,
    block_start_tables: Optional[torch.Tensor] = None,
    valid_lens_tables: Optional[torch.Tensor] = None,
    delta_bias: int = 32768,
    inv_freq: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Triton Adjoint RoPE PagedAttention for DeepSeek MLA (expanded or absorbed latent)."""
    assert q_nope.is_cuda and q_rope.is_cuda
    orig_dtype = q_nope.dtype
    cdt = (
        orig_dtype
        if (orig_dtype in (torch.float16, torch.float32) or (orig_dtype == torch.bfloat16 and _supports_native_bf16(q_nope.device)))
        else torch.float16
    )

    qn = q_nope if q_nope.dtype == cdt else q_nope.to(cdt)
    qr = q_rope if q_rope.dtype == cdt else q_rope.to(cdt)
    kn = k_nope_pool if k_nope_pool.dtype == cdt else k_nope_pool.to(cdt)
    kr = k_rope_pool if k_rope_pool.dtype == cdt else k_rope_pool.to(cdt)
    vp = v_pool if v_pool.dtype == cdt else v_pool.to(cdt)

    B, H, _, d_nope = qn.shape
    d_rope = qr.shape[-1]
    _, kvh_n, BS, _ = kn.shape
    kvh_r = kr.shape[1]
    kvh_v = vp.shape[1]
    d_v = vp.shape[-1]
    M = block_tables.shape[1]

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(d_nope + d_rope)

    bt = block_tables.to(torch.int32).contiguous()
    ot = offset_tables.to(torch.int32).contiguous()
    sl = seq_lens.to(torch.int32).contiguous()
    bs = (
        (torch.arange(M, device=qn.device, dtype=torch.int32).unsqueeze(0).expand(B, -1) * BS).contiguous()
        if block_start_tables is None
        else block_start_tables.to(torch.int32).contiguous()
    )
    vl = (
        torch.clamp(sl.unsqueeze(1) - bs, min=0, max=BS).to(torch.int32).contiguous()
        if valid_lens_tables is None
        else valid_lens_tables.to(torch.int32).contiguous()
    )

    cos_dt = cdt if cdt in (torch.float16, torch.bfloat16) else torch.float16
    cc, sc, db = get_cos_sin_cache(
        head_dim=d_rope, base=base, max_delta=delta_bias,
        device=qn.device, dtype=cos_dt, inv_freq=inv_freq,
    )

    out = torch.empty((B, H, 1, d_v), dtype=cdt, device=qn.device)
    with torch.cuda.device(qn.device):
        _triton_adjoint_mla_decode_kernel[(B, H)](
            qn, qr, kn, kr, vp, out,
            bt, ot, bs, vl, sl, cc, sc,
            sm_scale=sm_scale, delta_bias=db,
            sqnb=qn.stride(0), sqnh=qn.stride(1), sqnd=qn.stride(3),
            sqrb=qr.stride(0), sqrh=qr.stride(1), sqrd=qr.stride(3),
            sknb=kn.stride(0), sknh=kn.stride(1), sknn=kn.stride(2), sknd=kn.stride(3),
            skrb=kr.stride(0), skrh=kr.stride(1), skrn=kr.stride(2), skrd=kr.stride(3),
            svb=vp.stride(0), svh=vp.stride(1), svn=vp.stride(2), svd=vp.stride(3),
            sob=out.stride(0), soh=out.stride(1), sod=out.stride(3),
            sbtb=bt.stride(0), sbtn=bt.stride(1),
            sotb=ot.stride(0), sotn=ot.stride(1),
            sbsb=bs.stride(0), sbsn=bs.stride(1),
            svlb=vl.stride(0), svln=vl.stride(1),
            scd=cc.stride(0), scdim=cc.stride(1),
            ssd=sc.stride(0), ssdim=sc.stride(1),
            num_total_blocks=M,
            num_heads=H,
            kvh_nope=kvh_n,
            kvh_rope=kvh_r,
            kvh_v=kvh_v,
            BLOCK_SIZE=BS,
            D_NOPE=d_nope,
            D_NOPE_PAD=_next_pow2(d_nope),
            D_ROPE=d_rope,
            D_V=d_v,
            D_V_PAD=_next_pow2(d_v),
            num_warps=4,
            num_stages=2,
        )
    return out if out.dtype == orig_dtype else out.to(orig_dtype)
