"""Universal Kernel Dispatcher for DAG-KV.

Dynamically selects between hardware-optimized Triton JIT kernels (NVIDIA/AMD)
and pure PyTorch native fallbacks (Apple Silicon MPS, CPU, and CPU-offloaded pools).
"""

import logging
from typing import Optional
import torch
from dag_kv.core.quantizer import KVQuantizer

from .pytorch_fallbacks import (
    pytorch_adjoint_paged_attention,
    pytorch_adjoint_prefill_attention,
    pytorch_sparse_bridge_attention,
)

logger = logging.getLogger("dag_kv.kernels")

_HAS_TRITON = False
try:
    import triton  # noqa: F401
    import triton.language as tl  # noqa: F401
    from .triton_adjoint_paged_attn import (
        triton_adjoint_paged_attention,
        triton_adjoint_paged_attention_int8,
        triton_adjoint_paged_attention_int4,
    )
    from .triton_k8v4_paged_attn import triton_adjoint_paged_attention_k8v4
    from .triton_kv_write import triton_fused_kv_quant_write
    from .triton_sparse_stitch import triton_sparse_bridge_attention
    from .triton_adjoint_prefill import triton_adjoint_prefill_attention
    _HAS_TRITON = True
except (ImportError, Exception):
    _HAS_TRITON = False


def is_triton_available() -> bool:
    """Returns True if Triton runtime is available and importable."""
    return _HAS_TRITON


def _is_fp8_dtype(dt: torch.dtype) -> bool:
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    return fp8_dt is not None and dt == fp8_dt


def adjoint_paged_attention(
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
    prefer_triton: bool = True,
    delta_bias: int = 32768,
    attn_logit_softcapping: float = 0.0,
    sliding_window: int = 0,
    inv_freq: Optional[torch.Tensor] = None,
    num_splits: Optional[int] = None,
) -> torch.Tensor:
    """Universal Adjoint PagedAttention with automated backend dispatch."""
    on_cuda = _HAS_TRITON and prefer_triton and q.is_cuda and k_pool.is_cuda

    if on_cuda and k_scales is not None and v_scales is not None:
        if k_pool.dtype == torch.uint8 and v_pool.dtype == torch.uint8:
            try:
                return triton_adjoint_paged_attention_int4(
                    q=q, k_pool=k_pool, v_pool=v_pool, k_scales=k_scales, v_scales=v_scales,
                    block_tables=block_tables, offset_tables=offset_tables, seq_lens=seq_lens,
                    sm_scale=sm_scale, base=base, block_start_tables=block_start_tables,
                    valid_lens_tables=valid_lens_tables, delta_bias=delta_bias,
                    attn_logit_softcapping=attn_logit_softcapping, sliding_window=sliding_window,
                    inv_freq=inv_freq, num_splits=num_splits,
                )
            except Exception as exc:
                logger.warning("Triton INT4 decode fallback triggered: %s", exc)

        elif k_pool.dtype == torch.int8 and v_pool.dtype == torch.uint8:
            try:
                return triton_adjoint_paged_attention_k8v4(
                    q=q, k_pool=k_pool, v_pool=v_pool, k_scales=k_scales, v_scales=v_scales,
                    block_tables=block_tables, offset_tables=offset_tables, seq_lens=seq_lens,
                    sm_scale=sm_scale, base=base, block_start_tables=block_start_tables,
                    valid_lens_tables=valid_lens_tables, delta_bias=delta_bias,
                    attn_logit_softcapping=attn_logit_softcapping, sliding_window=sliding_window,
                    inv_freq=inv_freq, num_splits=num_splits,
                )
            except Exception as exc:
                logger.warning("Triton K8V4 decode fallback triggered: %s", exc)

        elif (k_pool.dtype == torch.int8 and v_pool.dtype == torch.int8) or (
            _is_fp8_dtype(k_pool.dtype) and _is_fp8_dtype(v_pool.dtype)
        ):
            try:
                return triton_adjoint_paged_attention_int8(
                    q=q, k_pool=k_pool, v_pool=v_pool, k_scales=k_scales, v_scales=v_scales,
                    block_tables=block_tables, offset_tables=offset_tables, seq_lens=seq_lens,
                    sm_scale=sm_scale, base=base, block_start_tables=block_start_tables,
                    valid_lens_tables=valid_lens_tables, delta_bias=delta_bias,
                    attn_logit_softcapping=attn_logit_softcapping, sliding_window=sliding_window,
                    inv_freq=inv_freq, num_splits=num_splits,
                )
            except Exception as exc:
                logger.warning("Triton INT8/FP8 decode fallback triggered: %s", exc)

    if on_cuda and k_scales is None and k_pool.dtype in (torch.float16, torch.bfloat16):
        try:
            return triton_adjoint_paged_attention(
                q=q, k_pool=k_pool, v_pool=v_pool, block_tables=block_tables,
                offset_tables=offset_tables, seq_lens=seq_lens, sm_scale=sm_scale,
                base=base, block_start_tables=block_start_tables,
                valid_lens_tables=valid_lens_tables, delta_bias=delta_bias,
                attn_logit_softcapping=attn_logit_softcapping, sliding_window=sliding_window,
                inv_freq=inv_freq, num_splits=num_splits,
            )
        except Exception as exc:
            logger.warning("Triton FP16/BF16 decode fallback triggered: %s", exc)

    if (
        k_scales is None
        and q.device.type == "mps"
        and k_pool.device.type == "mps"
    ):
        try:
            from .mlx_backend import is_mlx_available, mlx_adjoint_paged_attention
            if is_mlx_available():
                return mlx_adjoint_paged_attention(
                    q=q, k_pool=k_pool, v_pool=v_pool, block_tables=block_tables,
                    offset_tables=offset_tables, seq_lens=seq_lens, sm_scale=sm_scale,
                    base=base, block_start_tables=block_start_tables,
                    valid_lens_tables=valid_lens_tables,
                    attn_logit_softcapping=attn_logit_softcapping,
                    sliding_window=sliding_window, inv_freq=inv_freq,
                )
        except Exception as exc:
            logger.warning("MLX fallback triggered: %s", exc)

    return pytorch_adjoint_paged_attention(
        q=q, k_pool=k_pool, v_pool=v_pool, block_tables=block_tables,
        offset_tables=offset_tables, seq_lens=seq_lens, sm_scale=sm_scale,
        base=base, block_start_tables=block_start_tables,
        valid_lens_tables=valid_lens_tables, k_scales=k_scales, v_scales=v_scales,
        delta_bias=delta_bias, attn_logit_softcapping=attn_logit_softcapping,
        sliding_window=sliding_window, inv_freq=inv_freq,
    )


def sparse_bridge_attention(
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
    prefer_triton: bool = True,
    delta_bias: int = 32768,
    attn_logit_softcapping: float = 0.0,
    sliding_window: int = 0,
    inv_freq: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Universal Sparse Bridge Ragged Micro-Prefill with automated backend dispatch."""
    on_cuda = _HAS_TRITON and prefer_triton and q_bridge.is_cuda and k_pool.is_cuda

    can_use_triton_quant = (
        on_cuda
        and k_scales is not None
        and v_scales is not None
        and (
            (k_pool.dtype == torch.int8 and v_pool.dtype in (torch.int8, torch.uint8))
            or (k_pool.dtype == torch.uint8 and v_pool.dtype == torch.uint8)
            or (_is_fp8_dtype(k_pool.dtype) and _is_fp8_dtype(v_pool.dtype))
        )
    )

    if can_use_triton_quant:
        try:
            bsz, num_heads, num_bridge, head_dim = q_bridge.shape
            if num_bridge == 0:
                return torch.empty_like(q_bridge)
            block_size = k_pool.shape[2]

            # Fast path: use tiled BLOCK_M=16 Tensor Core kernel for INT8 / FP8 / K8V4 when >= 4 bridge tokens!
            # Cuts KV HBM traffic up to 16x and replaces per-token decode loops with a single fused launch.
            if (
                block_size >= 16
                and num_bridge >= 4
                and k_pool.dtype != torch.uint8
            ):
                return triton_adjoint_prefill_attention(
                    q=q_bridge,
                    q_positions=bridge_positions,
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

            max_blocks = block_tables.shape[1]
            bm = bsz * num_bridge

            q_flat = q_bridge.transpose(1, 2).reshape(bm, num_heads, 1, head_dim).contiguous()
            seq_lens_flat = torch.clamp(bridge_positions.reshape(bm) + 1, min=0).to(torch.int32).contiguous()
            bt_flat = block_tables.unsqueeze(1).expand(bsz, num_bridge, max_blocks).reshape(bm, max_blocks).contiguous()
            ot_flat = offset_tables.unsqueeze(1).expand(bsz, num_bridge, max_blocks).reshape(bm, max_blocks).contiguous()

            if block_start_tables is not None:
                bs_flat = block_start_tables.unsqueeze(1).expand(bsz, num_bridge, max_blocks).reshape(bm, max_blocks).contiguous()
            else:
                bs_flat = (
                    torch.arange(max_blocks, device=q_bridge.device, dtype=torch.int32) * block_size
                ).unsqueeze(0).expand(bm, -1).contiguous()

            if valid_lens_tables is not None:
                vl_flat = valid_lens_tables.unsqueeze(1).expand(bsz, num_bridge, max_blocks).reshape(bm, max_blocks).contiguous()
            else:
                vl_flat = torch.full((bm, max_blocks), block_size, device=q_bridge.device, dtype=torch.int32)

            if k_pool.dtype == torch.uint8:
                fn = triton_adjoint_paged_attention_int4
            elif v_pool.dtype == torch.uint8:
                fn = triton_adjoint_paged_attention_k8v4
            else:
                fn = triton_adjoint_paged_attention_int8

            out_flat = fn(
                q=q_flat, k_pool=k_pool, v_pool=v_pool, k_scales=k_scales, v_scales=v_scales,
                block_tables=bt_flat, offset_tables=ot_flat, seq_lens=seq_lens_flat,
                sm_scale=sm_scale, base=base, block_start_tables=bs_flat,
                valid_lens_tables=vl_flat, delta_bias=delta_bias,
                attn_logit_softcapping=attn_logit_softcapping, sliding_window=sliding_window,
                inv_freq=inv_freq, num_splits=1,
            )
            out_bridge = out_flat.squeeze(2).reshape(bsz, num_bridge, num_heads, head_dim).transpose(1, 2).contiguous()
            if (bridge_positions < 0).any():
                valid_pos_mask = (bridge_positions >= 0).unsqueeze(1).unsqueeze(-1)
                out_bridge = torch.where(valid_pos_mask, out_bridge, torch.zeros_like(out_bridge))
            return out_bridge
        except Exception as exc:
            logger.warning("Triton quantized bridge fallback triggered: %s", exc)

    if on_cuda and k_scales is None and k_pool.dtype in (torch.float16, torch.bfloat16):
        try:
            return triton_sparse_bridge_attention(
                q_bridge=q_bridge, bridge_positions=bridge_positions, k_pool=k_pool,
                v_pool=v_pool, block_tables=block_tables, offset_tables=offset_tables,
                sm_scale=sm_scale, base=base, block_start_tables=block_start_tables,
                valid_lens_tables=valid_lens_tables, delta_bias=delta_bias,
                attn_logit_softcapping=attn_logit_softcapping, sliding_window=sliding_window,
                inv_freq=inv_freq,
            )
        except Exception as exc:
            logger.warning("Triton FP16/BF16 bridge fallback triggered: %s", exc)

    return pytorch_sparse_bridge_attention(
        q_bridge=q_bridge, bridge_positions=bridge_positions, k_pool=k_pool,
        v_pool=v_pool, block_tables=block_tables, offset_tables=offset_tables,
        sm_scale=sm_scale, base=base, block_start_tables=block_start_tables,
        valid_lens_tables=valid_lens_tables, k_scales=k_scales, v_scales=v_scales,
        delta_bias=delta_bias, attn_logit_softcapping=attn_logit_softcapping,
        sliding_window=sliding_window, inv_freq=inv_freq,
    )


def adjoint_prefill_attention(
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
    prefer_triton: bool = True,
    delta_bias: int = 32768,
    attn_logit_softcapping: float = 0.0,
    sliding_window: int = 0,
    inv_freq: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Universal Batched Adjoint Prefill for multi-token suffixes & speculative verification."""
    if _HAS_TRITON and prefer_triton and q.is_cuda and k_pool.is_cuda:
        try:
            return triton_adjoint_prefill_attention(
                q=q, q_positions=q_positions, k_pool=k_pool, v_pool=v_pool,
                block_tables=block_tables, offset_tables=offset_tables,
                sm_scale=sm_scale, base=base, block_start_tables=block_start_tables,
                valid_lens_tables=valid_lens_tables, k_scales=k_scales, v_scales=v_scales,
                delta_bias=delta_bias, attn_logit_softcapping=attn_logit_softcapping,
                sliding_window=sliding_window, inv_freq=inv_freq,
            )
        except Exception as exc:
            logger.warning("Triton adjoint prefill fallback triggered: %s", exc)

    return pytorch_adjoint_prefill_attention(
        q_bridge=q, bridge_positions=q_positions, k_pool=k_pool, v_pool=v_pool,
        block_tables=block_tables, offset_tables=offset_tables, sm_scale=sm_scale,
        base=base, block_start_tables=block_start_tables,
        valid_lens_tables=valid_lens_tables, k_scales=k_scales, v_scales=v_scales,
        delta_bias=delta_bias, attn_logit_softcapping=attn_logit_softcapping,
        sliding_window=sliding_window, inv_freq=inv_freq,
    )


def fused_kv_quant_write(
    k_in: torch.Tensor, v_in: torch.Tensor,
    k_pool_l: torch.Tensor, v_pool_l: torch.Tensor,
    k_scale_l: torch.Tensor, v_scale_l: torch.Tensor,
    phys_ids: torch.Tensor, slot_offs: torch.Tensor,
    quantization: str,
) -> None:
    """Fused quantize + pack + scatter write (Triton on CUDA, PyTorch fallback on CPU/MPS/offload)."""
    if _HAS_TRITON and k_in.is_cuda and k_pool_l.is_cuda:
        triton_fused_kv_quant_write(
            k_in, v_in, k_pool_l, v_pool_l, k_scale_l, v_scale_l, phys_ids, slot_offs,
            k_group_size=KVQuantizer.INT4_K_GROUP_SIZE, v_group_size=KVQuantizer.INT4_V_GROUP_SIZE,
        )
        return
    if quantization == "fp8":
        kq, ksc = KVQuantizer.quantize_fp8(k_in, dim=-1)
        vq, vsc = KVQuantizer.quantize_fp8(v_in, dim=-1)
    elif quantization == "int8":
        kq, ksc = KVQuantizer.quantize_int8(k_in, dim=-1)
        vq, vsc = KVQuantizer.quantize_int8(v_in, dim=-1)
    elif quantization == "k8v4":
        kq, ksc = KVQuantizer.quantize_int8(k_in, dim=-1)
        vq, vsc = KVQuantizer.quantize_int4(v_in, dim=-1, group_size=KVQuantizer.INT4_V_GROUP_SIZE)
    else:
        kq, ksc = KVQuantizer.quantize_int4(k_in, dim=-1, group_size=KVQuantizer.INT4_K_GROUP_SIZE)
        vq, vsc = KVQuantizer.quantize_int4(v_in, dim=-1, group_size=KVQuantizer.INT4_V_GROUP_SIZE)
    pool_dev = k_pool_l.device
    phys_d = phys_ids.to(pool_dev)
    slots_d = slot_offs.to(pool_dev)
    k_pool_l[phys_d, :, slots_d, :] = kq.to(pool_dev)
    v_pool_l[phys_d, :, slots_d, :] = vq.to(pool_dev)
    k_scale_l[phys_d, :, slots_d, :] = ksc.to(pool_dev, dtype=k_scale_l.dtype)
    v_scale_l[phys_d, :, slots_d, :] = vsc.to(pool_dev, dtype=v_scale_l.dtype)
