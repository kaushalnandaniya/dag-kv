"""128K–256K+ Multi-GPU & Multi-Node Ring / Context-Parallel Adjoint Attention.

Generalizes DAG-KV's Query-Side Adjoint RoPE (`R(-Delta_b)`) across `W` distributed
KV shards (in-process multi-GPU PCIe/NVLink `cuda:0..cuda:W-1` or multi-node
`torch.distributed` NCCL/Gloo/RoCE ranks).

Mathematical Equivalence (Distributed Adjoint LSE Reduction):
Let global canonical block set `B_total` be partitioned into disjoint rank shards
`B_0 u B_1 u ... u B_{W-1}` (either striped round-robin for causal balance or
contiguous ring spans), keeping every block's global RoPE offset `Delta_b` and
global start position `block_start_b`. For query `q` at global position `p_q`:
  1. Each rank `r` evaluates fused Triton Adjoint Attention (`FP16/BF16` or `K8V4`)
     over ONLY its local `1/W` read-only KV pool, producing normalized partial output
     `O_r in R^{B x H x Q x D}` and log-sum-exp `LSE_r = m_r + log(l_r) in R^{B x H x Q}`.
  2. Ranks exchange ONLY `(O_r, LSE_r)` (`O(B*H*Q*D)` bytes — >1,000x smaller than
     shipping KV blocks) and combine via associative LogSumExp:
         LSE* = logsumexp_r(LSE_r),   O* = sum_r exp(LSE_r - LSE*) * O_r
     yielding machine-precision equivalence to single-GPU full-context attention.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from dag_kv.core.quantizer import KVQuantizer
from dag_kv.core.rope_adjoint import apply_adjoint_rope

try:
    from .triton_adjoint_paged_attn import triton_adjoint_paged_attention
    from .triton_k8v4_paged_attn import triton_adjoint_paged_attention_k8v4
    _HAS_TRITON_CP = True
except Exception:
    _HAS_TRITON_CP = False


def combine_context_parallel_lse(
    shard_outputs: Sequence[torch.Tensor],
    shard_lses: Sequence[torch.Tensor],
    target_device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Numerically stable online LogSumExp combiner across `W` context-parallel shards.

    Args:
        shard_outputs: Sequence of `W` tensors, each `(B, H, Q_LEN, D)`.
        shard_lses: Sequence of `W` float32 tensors, each `(B, H, Q_LEN)` (`-inf` if empty).
        target_device: Destination device for combined output (defaults to `shard_outputs[0].device`).

    Returns:
        `(combined_out, combined_lse)` on `target_device`.
    """
    if not shard_outputs or len(shard_outputs) != len(shard_lses):
        raise ValueError("combine_context_parallel_lse expects non-empty matching outputs and LSEs")

    dev = target_device if target_device is not None else shard_outputs[0].device
    orig_dtype = shard_outputs[0].dtype

    outs_f32 = torch.stack([o.to(device=dev, dtype=torch.float32, non_blocking=True) for o in shard_outputs], dim=0)
    lses_f32 = torch.stack([l.to(device=dev, dtype=torch.float32, non_blocking=True) for l in shard_lses], dim=0)

    # lses_f32: (W, B, H, Q)
    m_star = lses_f32.max(dim=0, keepdim=True).values  # (1, B, H, Q)
    has_valid = m_star > -float("inf")
    shifted = torch.where(has_valid & (lses_f32 > -float("inf")), lses_f32 - m_star, torch.full_like(lses_f32, -float("inf")))
    weights_unnorm = torch.where(has_valid & (lses_f32 > -float("inf")), torch.exp(shifted), torch.zeros_like(lses_f32))
    denom = weights_unnorm.sum(dim=0, keepdim=True)  # (1, B, H, Q)
    weights = torch.where(denom > 0.0, weights_unnorm / torch.clamp(denom, min=1e-30), torch.zeros_like(weights_unnorm))

    combined = (outs_f32 * weights.unsqueeze(-1)).sum(dim=0).to(dtype=orig_dtype)
    global_lse = torch.where(
        denom.squeeze(0) > 0.0,
        m_star.squeeze(0) + torch.log(torch.clamp(denom.squeeze(0), min=1e-30)),
        torch.full_like(m_star.squeeze(0), -float("inf")),
    )
    return combined, global_lse


def pytorch_local_shard_adjoint_lse(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    offset_tables: torch.Tensor,
    block_start_tables: torch.Tensor,
    valid_lens_tables: torch.Tensor,
    seq_lens: Optional[torch.Tensor] = None,
    q_positions: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    base: float = 10000.0,
    k_scales: Optional[torch.Tensor] = None,
    v_scales: Optional[torch.Tensor] = None,
    attn_logit_softcapping: float = 0.0,
    sliding_window: int = 0,
    inv_freq: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference / CPU / multi-token PyTorch local-shard Adjoint Attention returning `(out, lse)`."""
    B, H, Q_LEN, D = q.shape
    _, KVH, BS, _ = k_pool.shape
    M = block_tables.shape[1]
    gqa = H // KVH
    scale = sm_scale if sm_scale is not None else (1.0 / math.sqrt(D))
    dev = q.device

    if q_positions is None:
        assert seq_lens is not None, "Either seq_lens or q_positions must be provided"
        q_pos = (seq_lens.to(torch.long).unsqueeze(1) - Q_LEN) + torch.arange(Q_LEN, device=dev, dtype=torch.long).unsqueeze(0)
    else:
        q_pos = q_positions.to(torch.long)

    out_f32 = torch.zeros((B, H, Q_LEN, D), dtype=torch.float32, device=dev)
    lse_f32 = torch.full((B, H, Q_LEN), -float("inf"), dtype=torch.float32, device=dev)

    if M == 0:
        return out_f32.to(dtype=q.dtype), lse_f32

    for b in range(B):
        q_b = q[b].float()  # (H, Q, D)
        qp_b = q_pos[b]     # (Q,)
        m_acc = torch.full((H, Q_LEN), -float("inf"), dtype=torch.float32, device=dev)
        l_acc = torch.zeros((H, Q_LEN), dtype=torch.float32, device=dev)
        o_acc = torch.zeros((H, Q_LEN, D), dtype=torch.float32, device=dev)

        for lb in range(M):
            vlen = int(valid_lens_tables[b, lb].item())
            if vlen <= 0:
                continue
            bstart = int(block_start_tables[b, lb].item())
            if bstart > int(qp_b.max().item()):
                continue
            pb = int(block_tables[b, lb].item())
            delta = int(offset_tables[b, lb].item())

            if k_scales is not None and v_scales is not None:
                if k_pool.dtype == torch.int8 and v_pool.dtype == torch.uint8:
                    kb, vb = KVQuantizer.dequantize_k8v4(
                        k_pool[pb : pb + 1], k_scales[pb : pb + 1],
                        v_pool[pb : pb + 1], v_scales[pb : pb + 1],
                        out_dtype=torch.float32,
                    )
                    kb, vb = kb[0, :, :vlen, :], vb[0, :, :vlen, :]
                elif k_pool.dtype == torch.uint8 and v_pool.dtype == torch.uint8:
                    kb = KVQuantizer.dequantize_int4(k_pool[pb : pb + 1], k_scales[pb : pb + 1], out_dtype=torch.float32)[0, :, :vlen, :]
                    vb = KVQuantizer.dequantize_int4(v_pool[pb : pb + 1], v_scales[pb : pb + 1], out_dtype=torch.float32)[0, :, :vlen, :]
                else:
                    kb = KVQuantizer.dequantize_int8(k_pool[pb : pb + 1], k_scales[pb : pb + 1], out_dtype=torch.float32)[0, :, :vlen, :]
                    vb = KVQuantizer.dequantize_int8(v_pool[pb : pb + 1], v_scales[pb : pb + 1], out_dtype=torch.float32)[0, :, :vlen, :]
            else:
                kb = k_pool[pb, :, :vlen, :].float()
                vb = v_pool[pb, :, :vlen, :].float()

            if gqa > 1:
                kb = kb.repeat_interleave(gqa, dim=0)
                vb = vb.repeat_interleave(gqa, dim=0)

            if delta != 0:
                q_rot = apply_adjoint_rope(q_b, delta=delta, dim=D, base=base, inv_freq=inv_freq)
            else:
                q_rot = q_b

            # scores: (H, Q, vlen)
            scores = torch.matmul(q_rot, kb.transpose(-1, -2)) * scale
            if attn_logit_softcapping > 0.0:
                scores = attn_logit_softcapping * torch.tanh(scores / attn_logit_softcapping)

            tok_pos = bstart + torch.arange(vlen, device=dev, dtype=torch.long)
            mask = tok_pos.unsqueeze(0) <= qp_b.unsqueeze(1)  # (Q, vlen)
            if sliding_window > 0:
                mask = mask & (tok_pos.unsqueeze(0) > (qp_b.unsqueeze(1) - sliding_window))
            if not mask.any():
                continue

            scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
            m_blk = scores.max(dim=-1).values  # (H, Q)
            m_new = torch.maximum(m_acc, m_blk)
            valid_q = m_new > -float("inf")

            alpha = torch.where(
                valid_q & (m_acc > -float("inf")),
                torch.exp(torch.where(valid_q, m_acc - m_new, torch.zeros_like(m_acc))),
                torch.zeros_like(m_acc),
            )
            p = torch.where(
                mask.unsqueeze(0) & valid_q.unsqueeze(-1),
                torch.exp(torch.where(valid_q.unsqueeze(-1), scores - m_new.unsqueeze(-1), torch.zeros_like(scores))),
                torch.zeros_like(scores),
            )
            l_new = alpha * l_acc + p.sum(dim=-1)
            o_acc = o_acc * alpha.unsqueeze(-1) + torch.matmul(p, vb)
            m_acc = m_new
            l_acc = l_new

        has_l = l_acc > 0.0
        out_f32[b] = torch.where(has_l.unsqueeze(-1), o_acc / torch.clamp(l_acc.unsqueeze(-1), min=1e-30), torch.zeros_like(o_acc))
        lse_f32[b] = torch.where(has_l, m_acc + torch.log(torch.clamp(l_acc, min=1e-30)), torch.full_like(l_acc, -float("inf")))

    return out_f32.to(dtype=q.dtype), lse_f32


def local_shard_adjoint_attention_with_lse(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    offset_tables: torch.Tensor,
    block_start_tables: torch.Tensor,
    valid_lens_tables: torch.Tensor,
    seq_lens: Optional[torch.Tensor] = None,
    q_positions: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    base: float = 10000.0,
    k_scales: Optional[torch.Tensor] = None,
    v_scales: Optional[torch.Tensor] = None,
    prefer_triton: bool = True,
    attn_logit_softcapping: float = 0.0,
    sliding_window: int = 0,
    inv_freq: Optional[torch.Tensor] = None,
    num_splits: Optional[int] = None,
    delta_bias: int = 32768,
    trust_delta_bias: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Executes local-shard Adjoint Attention and returns `(out_shard, lse_shard)`.

    Uses fused Split-KV Triton kernels on CUDA (`FP16`/`BF16` and `K8V4`) with dynamic
    256K+ RoPE delta support, falling back cleanly to PyTorch on CPU/MPS.
    """
    B, H, Q_LEN, D = q.shape
    M = block_tables.shape[1]
    if M == 0:
        empty_out = torch.zeros_like(q)
        empty_lse = torch.full((B, H, Q_LEN), -float("inf"), dtype=torch.float32, device=q.device)
        return empty_out, empty_lse

    on_cuda = _HAS_TRITON_CP and prefer_triton and q.is_cuda and k_pool.is_cuda
    is_k8v4 = (k_scales is not None and v_scales is not None and k_pool.dtype == torch.int8 and v_pool.dtype == torch.uint8)
    is_fp = (k_scales is None and k_pool.dtype in (torch.float16, torch.bfloat16) and q.dtype == k_pool.dtype)

    if on_cuda and (is_k8v4 or is_fp):
        if Q_LEN == 1:
            eff_sl = (q_positions[:, 0].to(torch.int32) + 1) if q_positions is not None else seq_lens
            assert eff_sl is not None
            if is_k8v4:
                return triton_adjoint_paged_attention_k8v4(
                    q=q, k_pool=k_pool, v_pool=v_pool, k_scales=k_scales, v_scales=v_scales,
                    block_tables=block_tables, offset_tables=offset_tables, seq_lens=eff_sl,
                    sm_scale=sm_scale, base=base, block_start_tables=block_start_tables,
                    valid_lens_tables=valid_lens_tables, delta_bias=delta_bias,
                    attn_logit_softcapping=attn_logit_softcapping,
                    sliding_window=sliding_window, inv_freq=inv_freq,
                    num_splits=num_splits, return_lse=True, trust_delta_bias=trust_delta_bias,
                )
            return triton_adjoint_paged_attention(
                q=q, k_pool=k_pool, v_pool=v_pool,
                block_tables=block_tables, offset_tables=offset_tables, seq_lens=eff_sl,
                sm_scale=sm_scale, base=base, block_start_tables=block_start_tables,
                valid_lens_tables=valid_lens_tables, delta_bias=delta_bias,
                attn_logit_softcapping=attn_logit_softcapping,
                sliding_window=sliding_window, inv_freq=inv_freq,
                num_splits=num_splits, return_lse=True, trust_delta_bias=trust_delta_bias,
            )
        # Multi-token suffix query batching over Triton Split-KV (fast for short suffixes Q_LEN <= 32)
        if Q_LEN <= 32:
            if q_positions is None:
                assert seq_lens is not None
                qp = (seq_lens.to(torch.int32).unsqueeze(1) - Q_LEN) + torch.arange(Q_LEN, device=q.device, dtype=torch.int32).unsqueeze(0)
            else:
                qp = q_positions.to(torch.int32)
            outs_q, lses_q = [], []
            for qi in range(Q_LEN):
                qi_sl = qp[:, qi] + 1
                o_i, l_i = local_shard_adjoint_attention_with_lse(
                    q=q[:, :, qi : qi + 1, :],
                    k_pool=k_pool, v_pool=v_pool,
                    block_tables=block_tables, offset_tables=offset_tables,
                    block_start_tables=block_start_tables, valid_lens_tables=valid_lens_tables,
                    seq_lens=qi_sl, sm_scale=sm_scale, base=base,
                    k_scales=k_scales, v_scales=v_scales,
                    prefer_triton=True, attn_logit_softcapping=attn_logit_softcapping,
                    sliding_window=sliding_window, inv_freq=inv_freq, num_splits=num_splits,
                )
                outs_q.append(o_i)
                lses_q.append(l_i)
            return torch.cat(outs_q, dim=2), torch.cat(lses_q, dim=2)

    return pytorch_local_shard_adjoint_lse(
        q=q, k_pool=k_pool, v_pool=v_pool,
        block_tables=block_tables, offset_tables=offset_tables,
        block_start_tables=block_start_tables, valid_lens_tables=valid_lens_tables,
        seq_lens=seq_lens, q_positions=q_positions, sm_scale=sm_scale, base=base,
        k_scales=k_scales, v_scales=v_scales,
        attn_logit_softcapping=attn_logit_softcapping,
        sliding_window=sliding_window, inv_freq=inv_freq,
    )


@dataclass
class ContextParallelShardState:
    """Device-local read-only KV pool + global RoPE block metadata for one CP shard."""

    rank: int
    device: torch.device
    k_pool: torch.Tensor
    v_pool: torch.Tensor
    block_tables: torch.Tensor
    offset_tables: torch.Tensor
    block_start_tables: torch.Tensor
    valid_lens_tables: torch.Tensor
    k_scales: Optional[torch.Tensor] = None
    v_scales: Optional[torch.Tensor] = None
    eff_delta_bias: int = 32768
    stream: Optional[Any] = None
    done_event: Optional[Any] = None


class ContextParallelAdjointEngine:
    """Multi-GPU & Multi-Node Ring / Context-Parallel Adjoint Attention Engine (128K–256K+).

    Supports:
    1. **In-Process Multi-GPU Sharding (`devices=[cuda:0, cuda:1, ...]`)**:
       Stripes or ring-partitions physical KV blocks across local GPUs (cutting per-GPU
       KV VRAM by `1/W`), launches Triton Split-KV kernels concurrently on per-GPU CUDA
       streams, and combines `(O_r, LSE_r)` via PCIe P2P / NVLink on `devices[0]`.
    2. **Distributed Multi-Node Process Group (`dist_group`)**:
       Exchanges compact `(O_r, LSE_r)` tensors across `torch.distributed` NCCL/Gloo/RoCE
       ranks (`all_gather`), enabling 128K–256K+ disaggregated context parallelism.
    """

    def __init__(
        self,
        devices: Optional[Sequence[Any]] = None,
        partition_mode: str = "striped",
        base: float = 10000.0,
        sm_scale: Optional[float] = None,
        attn_logit_softcapping: float = 0.0,
        sliding_window: int = 0,
        dist_group: Optional[Any] = None,
    ):
        if partition_mode not in ("striped", "contiguous"):
            raise ValueError(f"Unsupported partition_mode={partition_mode!r}; use 'striped' or 'contiguous'")
        if devices is None:
            if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
                devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
            elif torch.cuda.is_available():
                devices = [torch.device("cuda:0")]
            else:
                devices = [torch.device("cpu")]
        self.devices: List[torch.device] = [torch.device(d) for d in devices]
        self.world_size: int = len(self.devices)
        self.partition_mode = partition_mode
        self.base = float(base)
        self.sm_scale = sm_scale
        self.attn_logit_softcapping = float(attn_logit_softcapping)
        self.sliding_window = int(sliding_window)
        self.dist_group = dist_group
        self.shards: List[ContextParallelShardState] = []

    def shard_global_kv_pool(
        self,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        block_tables: torch.Tensor,
        offset_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        block_start_tables: Optional[torch.Tensor] = None,
        valid_lens_tables: Optional[torch.Tensor] = None,
        k_scales: Optional[torch.Tensor] = None,
        v_scales: Optional[torch.Tensor] = None,
    ) -> List[ContextParallelShardState]:
        """Partitions a global paged KV pool & sequence block tables across `self.devices`.

        Only blocks referenced by each shard's assigned logical block columns are copied
        to that shard's GPU, cutting per-GPU KV HBM footprint strictly by `~1/W`.
        """
        B, M = block_tables.shape
        BS = k_pool.shape[2]
        if block_start_tables is None:
            block_start_tables = (
                torch.arange(M, device=block_tables.device, dtype=torch.int32).unsqueeze(0).expand(B, -1) * BS
            ).contiguous()
        if valid_lens_tables is None:
            valid_lens_tables = torch.clamp(
                seq_lens.to(torch.int32).unsqueeze(1) - block_start_tables.to(torch.int32),
                min=0, max=BS,
            ).to(torch.int32).contiguous()

        W = self.world_size
        self.shards = []

        for r, dev in enumerate(self.devices):
            if self.partition_mode == "striped":
                col_idx = torch.arange(r, M, W, device=block_tables.device, dtype=torch.long)
            else:
                per_rank = (M + W - 1) // W
                c0 = min(M, r * per_rank)
                c1 = min(M, (r + 1) * per_rank)
                col_idx = torch.arange(c0, c1, device=block_tables.device, dtype=torch.long)

            if col_idx.numel() == 0:
                empty_kp = k_pool[:1].to(dev)
                empty_vp = v_pool[:1].to(dev)
                empty_ks = k_scales[:1].to(dev) if k_scales is not None else None
                empty_vs = v_scales[:1].to(dev) if v_scales is not None else None
                z_i32 = torch.zeros((B, 0), dtype=torch.int32, device=dev)
                stream = torch.cuda.Stream(device=dev) if dev.type == "cuda" else None
                ev = torch.cuda.Event() if dev.type == "cuda" else None
                self.shards.append(ContextParallelShardState(
                    rank=r, device=dev, k_pool=empty_kp, v_pool=empty_vp,
                    block_tables=z_i32, offset_tables=z_i32,
                    block_start_tables=z_i32, valid_lens_tables=z_i32,
                    k_scales=empty_ks, v_scales=empty_vs, eff_delta_bias=32768,
                    stream=stream, done_event=ev,
                ))
                continue

            sub_bt = block_tables.index_select(1, col_idx)
            sub_ot = offset_tables.index_select(1, col_idx)
            sub_bs = block_start_tables.index_select(1, col_idx)
            sub_vl = valid_lens_tables.index_select(1, col_idx)
            max_abs_d = int(sub_ot.abs().max().item()) if sub_ot.numel() > 0 else 0
            eff_db = max(32768, max_abs_d + 32)

            # Compact physical blocks referenced on shard r -> 1/W physical KV memory on device r!
            uniq_phys, inv_map = torch.unique(sub_bt.reshape(-1), sorted=True, return_inverse=True)
            local_bt = inv_map.view(sub_bt.shape).to(dtype=torch.int32, device=dev).contiguous()

            kp_r = k_pool.index_select(0, uniq_phys.to(k_pool.device)).to(dev, non_blocking=True).contiguous()
            vp_r = v_pool.index_select(0, uniq_phys.to(v_pool.device)).to(dev, non_blocking=True).contiguous()
            ks_r = k_scales.index_select(0, uniq_phys.to(k_scales.device)).to(dev, non_blocking=True).contiguous() if k_scales is not None else None
            vs_r = v_scales.index_select(0, uniq_phys.to(v_scales.device)).to(dev, non_blocking=True).contiguous() if v_scales is not None else None

            stream = torch.cuda.Stream(device=dev) if dev.type == "cuda" else None
            ev = torch.cuda.Event() if dev.type == "cuda" else None
            self.shards.append(ContextParallelShardState(
                rank=r,
                device=dev,
                k_pool=kp_r,
                v_pool=vp_r,
                block_tables=local_bt,
                offset_tables=sub_ot.to(dtype=torch.int32, device=dev).contiguous(),
                block_start_tables=sub_bs.to(dtype=torch.int32, device=dev).contiguous(),
                valid_lens_tables=sub_vl.to(dtype=torch.int32, device=dev).contiguous(),
                k_scales=ks_r,
                v_scales=vs_r,
                eff_delta_bias=eff_db,
                stream=stream,
                done_event=ev,
            ))
        return self.shards

    def forward(
        self,
        q: torch.Tensor,
        seq_lens: Optional[torch.Tensor] = None,
        q_positions: Optional[torch.Tensor] = None,
        prefer_triton: bool = True,
        inv_freq: Optional[torch.Tensor] = None,
        num_splits: Optional[int] = None,
        return_lse: bool = False,
    ):
        """Executes Context-Parallel Adjoint Attention across all configured GPU shards."""
        if not self.shards:
            raise RuntimeError("Call shard_global_kv_pool(...) before ContextParallelAdjointEngine.forward(...)")

        primary_dev = q.device
        shard_outs: List[Optional[torch.Tensor]] = [None] * len(self.shards)
        shard_lses: List[Optional[torch.Tensor]] = [None] * len(self.shards)

        # 1. Dispatch local shard queries concurrently across per-device CUDA streams (zero CPU-GPU sync)
        primary_stream = torch.cuda.current_stream(primary_dev) if primary_dev.type == "cuda" else None
        ready_event = None
        if primary_dev.type == "cuda" and primary_stream is not None:
            ready_event = torch.cuda.Event()
            primary_stream.record_event(ready_event)

        for idx, sh in enumerate(self.shards):
            if sh.device.type == "cuda" and sh.stream is not None:
                with torch.cuda.device(sh.device), torch.cuda.stream(sh.stream):
                    if ready_event is not None:
                        sh.stream.wait_event(ready_event)
                    q_r = q if sh.device == primary_dev else q.to(sh.device, non_blocking=True)
                    sl_r = (seq_lens if sh.device == primary_dev else seq_lens.to(sh.device, non_blocking=True)) if seq_lens is not None else None
                    qp_r = (q_positions if sh.device == primary_dev else q_positions.to(sh.device, non_blocking=True)) if q_positions is not None else None
                    if_r = (inv_freq if sh.device == primary_dev else inv_freq.to(sh.device, non_blocking=True)) if inv_freq is not None else None
                    o_r, l_r = local_shard_adjoint_attention_with_lse(
                        q=q_r,
                        k_pool=sh.k_pool, v_pool=sh.v_pool,
                        block_tables=sh.block_tables, offset_tables=sh.offset_tables,
                        block_start_tables=sh.block_start_tables, valid_lens_tables=sh.valid_lens_tables,
                        seq_lens=sl_r, q_positions=qp_r,
                        sm_scale=self.sm_scale, base=self.base,
                        k_scales=sh.k_scales, v_scales=sh.v_scales,
                        prefer_triton=prefer_triton,
                        attn_logit_softcapping=self.attn_logit_softcapping,
                        sliding_window=self.sliding_window,
                        inv_freq=if_r, num_splits=num_splits,
                        delta_bias=sh.eff_delta_bias, trust_delta_bias=True,
                    )
                    if sh.device != primary_dev:
                        o_r = o_r.to(primary_dev, non_blocking=True)
                        l_r = l_r.to(primary_dev, non_blocking=True)
                    shard_outs[idx] = o_r
                    shard_lses[idx] = l_r
                    if sh.done_event is not None:
                        sh.stream.record_event(sh.done_event)
            else:
                q_r = q.to(sh.device)
                sl_r = seq_lens.to(sh.device) if seq_lens is not None else None
                qp_r = q_positions.to(sh.device) if q_positions is not None else None
                if_r = inv_freq.to(sh.device) if inv_freq is not None else None
                o_r, l_r = local_shard_adjoint_attention_with_lse(
                    q=q_r,
                    k_pool=sh.k_pool, v_pool=sh.v_pool,
                    block_tables=sh.block_tables, offset_tables=sh.offset_tables,
                    block_start_tables=sh.block_start_tables, valid_lens_tables=sh.valid_lens_tables,
                    seq_lens=sl_r, q_positions=qp_r,
                    sm_scale=self.sm_scale, base=self.base,
                    k_scales=sh.k_scales, v_scales=sh.v_scales,
                    prefer_triton=prefer_triton,
                    attn_logit_softcapping=self.attn_logit_softcapping,
                    sliding_window=self.sliding_window,
                    inv_freq=if_r, num_splits=num_splits,
                    delta_bias=sh.eff_delta_bias, trust_delta_bias=True,
                )
                shard_outs[idx] = o_r
                shard_lses[idx] = l_r

        if primary_dev.type == "cuda" and primary_stream is not None:
            for sh in self.shards:
                if sh.done_event is not None:
                    primary_stream.wait_event(sh.done_event)

        local_outs = [o for o in shard_outs if o is not None]
        local_lses = [l for l in shard_lses if l is not None]
        combined_out, combined_lse = combine_context_parallel_lse(local_outs, local_lses, target_device=primary_dev)

        # 2. Optional multi-node torch.distributed ring / all_gather reduction
        if self.dist_group is not None and dist.is_available() and dist.is_initialized():
            ws = dist.get_world_size(group=self.dist_group)
            if ws > 1:
                gathered_o = [torch.empty_like(combined_out) for _ in range(ws)]
                gathered_l = [torch.empty_like(combined_lse) for _ in range(ws)]
                dist.all_gather(gathered_o, combined_out.contiguous(), group=self.dist_group)
                dist.all_gather(gathered_l, combined_lse.contiguous(), group=self.dist_group)
                combined_out, combined_lse = combine_context_parallel_lse(gathered_o, gathered_l, target_device=primary_dev)

        return (combined_out, combined_lse) if return_lse else combined_out

    def per_device_kv_bytes(self) -> Dict[str, int]:
        """Returns physical KV + scale bytes resident on each context-parallel shard."""
        stats: Dict[str, int] = {}
        for sh in self.shards:
            b_cnt = sh.k_pool.numel() * sh.k_pool.element_size() + sh.v_pool.numel() * sh.v_pool.element_size()
            if sh.k_scales is not None:
                b_cnt += sh.k_scales.numel() * sh.k_scales.element_size()
            if sh.v_scales is not None:
                b_cnt += sh.v_scales.numel() * sh.v_scales.element_size()
            stats[f"rank{sh.rank}:{sh.device}"] = int(b_cnt)
        return stats
