"""Fused K8V4 Adjoint PagedAttention Kernel (INT8 Keys + Group-32 INT4 Values).

Supports FP16/BF16 queries, Split-KV (FlashDecoding), register delta caching,
attention logit softcapping, and sliding-window masking.
"""
import math
from typing import Optional
import torch
import triton
import triton.language as tl
from .triton_adjoint_paged_attn import (
    _choose_num_splits,
    _supports_native_bf16,
    _triton_splitkv_reduce_kernel,
    get_cos_sin_cache,
    resolve_effective_delta_bias,
)


@triton.jit
def _k8v4_decode_kernel(
    Q_ptr, K_ptr, V_ptr, Ks_ptr, Vs_ptr, Out_ptr, Mid_m_ptr, Mid_l_ptr,
    Bt_ptr, Ot_ptr, Bs_ptr, Vl_ptr, Sl_ptr, Cos_ptr, Sin_ptr,
    sm_scale: tl.constexpr, delta_bias: tl.constexpr,
    sqb, sqh, sqm, sqd, skb, skh, skn, skd, svb, svh, svn, svd,
    sksb, sksh, sksn, svsb, svsh, svsn, svsg, sob, soh, sos, sod,
    smmb, smmh, smms, smlb, smlh, smls,
    sbtb, sbtn, sotb, sotn, sbsb, sbsn, svlb, svln, scd, scdim, ssd, ssdim,
    num_total_blocks: int, num_heads: tl.constexpr, num_kv_heads: tl.constexpr,
    NUM_SPLITS: tl.constexpr, BLOCK_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr,
    V_GROUP_HALF_DIM: tl.constexpr, SOFTCAP: tl.constexpr, SLIDING_WINDOW: tl.constexpr,
):
    cb = tl.program_id(0)
    ch = tl.program_id(1)
    split_id = tl.program_id(2)
    kvh = ch // (num_heads // num_kv_heads)
    seq_len = tl.load(Sl_ptr + cb)
    if seq_len <= 0:
        if NUM_SPLITS > 1:
            tl.store(Mid_m_ptr + cb * smmb + ch * smmh + split_id * smms, -float("inf"))
            tl.store(Mid_l_ptr + cb * smlb + ch * smlh + split_id * smls, 0.0)
        return

    blocks_per_split = (num_total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    b_start = split_id * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, num_total_blocks)

    HALF: tl.constexpr = HEAD_DIM // 2
    od = tl.arange(0, HEAD_DIM)
    ridx = (od + HALF) % HEAD_DIM
    rsgn = tl.where(od < HALF, -1.0, 1.0).to(tl.float32)
    q_vec = tl.load(Q_ptr + cb * sqb + ch * sqh + od * sqd).to(tl.float32)
    q_rot = tl.load(Q_ptr + cb * sqb + ch * sqh + ridx * sqd).to(tl.float32) * rsgn

    oh = tl.arange(0, HALF)
    vg = oh // V_GROUP_HALF_DIM
    oe = oh * 2
    oo = oh * 2 + 1
    on = tl.arange(0, BLOCK_SIZE)

    m_prev = -float("inf")
    l_prev = 0.0
    acc_e = tl.zeros([HALF], dtype=tl.float32)
    acc_o = tl.zeros([HALF], dtype=tl.float32)

    prev_delta = tl.full([], -2147483647, tl.int32)
    q_adj = tl.zeros([HEAD_DIM], dtype=tl.float32)
    win_start = seq_len - SLIDING_WINDOW if SLIDING_WINDOW > 0 else 0

    for b in range(b_start, b_end):
        bstart = tl.load(Bs_ptr + cb * sbsb + b * sbsn)
        vlen = tl.load(Vl_ptr + cb * svlb + b * svln)
        in_window = (bstart + vlen > win_start) if SLIDING_WINDOW > 0 else True
        if (bstart < seq_len and vlen > 0) and in_window:
            pb = tl.load(Bt_ptr + cb * sbtb + b * sbtn).to(tl.int64)
            delta = tl.load(Ot_ptr + cb * sotb + b * sotn)
            if delta != prev_delta:
                drow = delta + delta_bias
                cd = tl.load(Cos_ptr + drow * scd + od * scdim).to(tl.float32)
                sd = tl.load(Sin_ptr + drow * ssd + od * ssdim).to(tl.float32)
                q_adj = q_vec * cd - q_rot * sd
                prev_delta = delta

            tok_idx = bstart + on
            vm = (on < vlen) & (tok_idx < seq_len)
            if SLIDING_WINDOW > 0:
                vm = vm & (tok_idx >= win_start)
            km = vm[:, None]
            k8 = tl.load(K_ptr + pb * skb + kvh * skh + on[:, None] * skn + od[None, :] * skd, mask=km, other=0).to(tl.float32)
            ks = tl.load(Ks_ptr + pb * sksb + kvh * sksh + on * sksn, mask=vm, other=0.0).to(tl.float32)

            sc = tl.sum(k8 * q_adj[None, :], 1) * ks * sm_scale
            if SOFTCAP > 0.0:
                x_cap = sc / SOFTCAP
                x_abs = tl.where(x_cap >= 0.0, x_cap, -x_cap)
                e_neg = tl.exp(-2.0 * x_abs)
                t_abs = (1.0 - e_neg) / (1.0 + e_neg)
                sc = SOFTCAP * tl.where(x_cap >= 0.0, t_abs, -t_abs)
            sc = tl.where(vm, sc, -float("inf"))

            m_new = tl.maximum(m_prev, tl.max(sc, 0))
            p = tl.where(vm, tl.exp(sc - m_new), 0.0)
            alpha = tl.exp(m_prev - m_new)
            l_new = alpha * l_prev + tl.sum(p, 0)

            vp = tl.load(V_ptr + pb * svb + kvh * svh + on[:, None] * svn + oh[None, :] * svd, mask=km, other=0).to(tl.int32)
            ve = ((vp & 0x0F) - 8).to(tl.float32)
            vo = (((vp >> 4) & 0x0F) - 8).to(tl.float32)
            vs = tl.load(Vs_ptr + pb * svsb + kvh * svsh + on[:, None] * svsn + vg[None, :] * svsg, mask=km, other=0.0).to(tl.float32)

            ps = p[:, None] * vs
            acc_e = alpha * acc_e + tl.sum(ps * ve, 0)
            acc_o = alpha * acc_o + tl.sum(ps * vo, 0)
            m_prev = m_new
            l_prev = l_new

    if NUM_SPLITS == 1:
        if l_prev > 0.0:
            acc_e = acc_e / l_prev
            acc_o = acc_o / l_prev
        ob = Out_ptr + cb * sob + ch * soh
        tl.store(ob + oe * sod, acc_e.to(Out_ptr.dtype.element_ty))
        tl.store(ob + oo * sod, acc_o.to(Out_ptr.dtype.element_ty))
    else:
        ob = Out_ptr + cb * sob + ch * soh + split_id * sos
        tl.store(ob + oe * sod, acc_e)
        tl.store(ob + oo * sod, acc_o)
        tl.store(Mid_m_ptr + cb * smmb + ch * smmh + split_id * smms, m_prev)
        tl.store(Mid_l_ptr + cb * smlb + ch * smlh + split_id * smls, l_prev)


def triton_adjoint_paged_attention_k8v4(
    q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
    k_scales: torch.Tensor, v_scales: torch.Tensor,
    block_tables: torch.Tensor, offset_tables: torch.Tensor, seq_lens: torch.Tensor,
    sm_scale: Optional[float] = None, base: float = 10000.0,
    block_start_tables: Optional[torch.Tensor] = None, valid_lens_tables: Optional[torch.Tensor] = None,
    delta_bias: int = 32768,
    attn_logit_softcapping: float = 0.0,
    sliding_window: int = 0,
    inv_freq: Optional[torch.Tensor] = None,
    num_splits: Optional[int] = None,
    return_lse: bool = False,
    trust_delta_bias: bool = False,
):
    assert q.is_cuda and k_pool.dtype == torch.int8 and v_pool.dtype == torch.uint8
    orig = q.dtype
    cdt = q.dtype if (q.dtype == torch.float16 or (q.dtype == torch.bfloat16 and _supports_native_bf16(q.device))) else torch.float16
    qf = q if q.dtype == cdt else q.to(cdt)
    B, H, _, D = qf.shape
    _, KVH, BS, _ = k_pool.shape
    M = block_tables.shape[1]
    sm_scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(D)
    bt = block_tables.to(torch.int32).contiguous()
    ot = offset_tables.to(torch.int32).contiguous()
    sl = seq_lens.to(torch.int32).contiguous()
    bs = (torch.arange(M, device=q.device, dtype=torch.int32).unsqueeze(0).expand(B, -1) * BS).contiguous() if block_start_tables is None else block_start_tables.to(torch.int32).contiguous()
    vl = torch.clamp(sl.unsqueeze(1) - bs, min=0, max=BS).to(torch.int32).contiguous() if valid_lens_tables is None else valid_lens_tables.to(torch.int32).contiguous()
    eff_bias = resolve_effective_delta_bias(delta_bias, ot, trust_delta_bias=trust_delta_bias)
    cc, sc, db = get_cos_sin_cache(head_dim=D, base=base, max_delta=eff_bias, device=q.device, dtype=cdt, inv_freq=inv_freq)
    ks = (k_scales.squeeze(-1) if k_scales.dim() == 4 else k_scales).to(cdt)
    vs = (v_scales.unsqueeze(-1) if v_scales.dim() == 3 else v_scales).to(cdt)
    out = torch.empty_like(qf)
    splits = num_splits if num_splits is not None else _choose_num_splits(B, H, M, q.device)
    if return_lse and splits < 2:
        splits = 2

    with torch.cuda.device(q.device):
        if splits == 1:
            dm = torch.empty((1,), dtype=torch.float32, device=q.device)
            dl = torch.empty((1,), dtype=torch.float32, device=q.device)
            _k8v4_decode_kernel[(B, H, 1)](
                qf, k_pool, v_pool, ks, vs, out, dm, dl, bt, ot, bs, vl, sl, cc, sc,
                sm_scale=sm_scale, delta_bias=db,
                sqb=qf.stride(0), sqh=qf.stride(1), sqm=qf.stride(2), sqd=qf.stride(3),
                skb=k_pool.stride(0), skh=k_pool.stride(1), skn=k_pool.stride(2), skd=k_pool.stride(3),
                svb=v_pool.stride(0), svh=v_pool.stride(1), svn=v_pool.stride(2), svd=v_pool.stride(3),
                sksb=ks.stride(0), sksh=ks.stride(1), sksn=ks.stride(2),
                svsb=vs.stride(0), svsh=vs.stride(1), svsn=vs.stride(2), svsg=vs.stride(3),
                sob=out.stride(0), soh=out.stride(1), sos=0, sod=out.stride(3),
                smmb=0, smmh=0, smms=0, smlb=0, smlh=0, smls=0,
                sbtb=bt.stride(0), sbtn=bt.stride(1), sotb=ot.stride(0), sotn=ot.stride(1),
                sbsb=bs.stride(0), sbsn=bs.stride(1), svlb=vl.stride(0), svln=vl.stride(1),
                scd=cc.stride(0), scdim=cc.stride(1), ssd=sc.stride(0), ssdim=sc.stride(1),
                num_total_blocks=M, num_heads=H, num_kv_heads=KVH, NUM_SPLITS=1,
                BLOCK_SIZE=BS, HEAD_DIM=D, V_GROUP_HALF_DIM=(D // 2) // vs.shape[-1],
                SOFTCAP=float(attn_logit_softcapping), SLIDING_WINDOW=int(sliding_window),
                num_warps=4, num_stages=2,
            )
        else:
            mid_out = torch.empty((B, H, splits, D), dtype=torch.float32, device=q.device)
            mid_m = torch.empty((B, H, splits), dtype=torch.float32, device=q.device)
            mid_l = torch.empty((B, H, splits), dtype=torch.float32, device=q.device)
            _k8v4_decode_kernel[(B, H, splits)](
                qf, k_pool, v_pool, ks, vs, mid_out, mid_m, mid_l, bt, ot, bs, vl, sl, cc, sc,
                sm_scale=sm_scale, delta_bias=db,
                sqb=qf.stride(0), sqh=qf.stride(1), sqm=qf.stride(2), sqd=qf.stride(3),
                skb=k_pool.stride(0), skh=k_pool.stride(1), skn=k_pool.stride(2), skd=k_pool.stride(3),
                svb=v_pool.stride(0), svh=v_pool.stride(1), svn=v_pool.stride(2), svd=v_pool.stride(3),
                sksb=ks.stride(0), sksh=ks.stride(1), sksn=ks.stride(2),
                svsb=vs.stride(0), svsh=vs.stride(1), svsn=vs.stride(2), svsg=vs.stride(3),
                sob=mid_out.stride(0), soh=mid_out.stride(1), sos=mid_out.stride(2), sod=mid_out.stride(3),
                smmb=mid_m.stride(0), smmh=mid_m.stride(1), smms=mid_m.stride(2),
                smlb=mid_l.stride(0), smlh=mid_l.stride(1), smls=mid_l.stride(2),
                sbtb=bt.stride(0), sbtn=bt.stride(1), sotb=ot.stride(0), sotn=ot.stride(1),
                sbsb=bs.stride(0), sbsn=bs.stride(1), svlb=vl.stride(0), svln=vl.stride(1),
                scd=cc.stride(0), scdim=cc.stride(1), ssd=sc.stride(0), ssdim=sc.stride(1),
                num_total_blocks=M, num_heads=H, num_kv_heads=KVH, NUM_SPLITS=splits,
                BLOCK_SIZE=BS, HEAD_DIM=D, V_GROUP_HALF_DIM=(D // 2) // vs.shape[-1],
                SOFTCAP=float(attn_logit_softcapping), SLIDING_WINDOW=int(sliding_window),
                num_warps=4, num_stages=2,
            )
            _triton_splitkv_reduce_kernel[(B, H)](
                mid_out, mid_m, mid_l, out,
                mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3),
                mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
                mid_l.stride(0), mid_l.stride(1), mid_l.stride(2),
                out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                NUM_SPLITS=splits, HEAD_DIM=D,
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
                res_out = out if out.dtype == orig else out.to(orig)
                return res_out, lse
    return out if out.dtype == orig else out.to(orig)
