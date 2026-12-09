"""Kernel implementations and unified dispatch for DAG-KV."""

from .context_parallel import (
    ContextParallelAdjointEngine,
    ContextParallelShardState,
    combine_context_parallel_lse,
    local_shard_adjoint_attention_with_lse,
    pytorch_local_shard_adjoint_lse,
)
from .dispatch import (
    adjoint_paged_attention,
    adjoint_prefill_attention,
    fused_kv_quant_write,
    sparse_bridge_attention,
    is_triton_available,
)
from .pytorch_fallbacks import (
    pytorch_adjoint_paged_attention,
    pytorch_adjoint_prefill_attention,
    pytorch_sparse_bridge_attention,
)

# Export legacy / direct Triton functions for backward compatibility with existing tests
try:
    from .triton_adjoint_paged_attn import (
        triton_adjoint_paged_attention,
        triton_adjoint_paged_attention_int8,
        triton_adjoint_paged_attention_int4,
        get_cos_sin_cache,  # noqa: F401
        _GLOBAL_COS_SIN_CACHE,
    )
    from .triton_k8v4_paged_attn import triton_adjoint_paged_attention_k8v4
    from .triton_sparse_stitch import triton_sparse_bridge_attention
    from .triton_adjoint_prefill import triton_adjoint_prefill_attention
except ImportError:
    triton_adjoint_paged_attention = pytorch_adjoint_paged_attention
    triton_adjoint_paged_attention_int8 = pytorch_adjoint_paged_attention
    triton_adjoint_paged_attention_int4 = pytorch_adjoint_paged_attention
    triton_adjoint_paged_attention_k8v4 = pytorch_adjoint_paged_attention
    triton_sparse_bridge_attention = pytorch_sparse_bridge_attention
    triton_adjoint_prefill_attention = pytorch_adjoint_prefill_attention
    _GLOBAL_COS_SIN_CACHE = {}

__all__ = [
    "adjoint_paged_attention",
    "adjoint_prefill_attention",
    "sparse_bridge_attention",
    "fused_kv_quant_write",
    "is_triton_available",
    "pytorch_adjoint_paged_attention",
    "pytorch_adjoint_prefill_attention",
    "pytorch_sparse_bridge_attention",
    "triton_adjoint_paged_attention",
    "triton_adjoint_paged_attention_int8",
    "triton_adjoint_paged_attention_int4",
    "triton_adjoint_paged_attention_k8v4",
    "triton_sparse_bridge_attention",
    "triton_adjoint_prefill_attention",
    "ContextParallelAdjointEngine",
    "ContextParallelShardState",
    "combine_context_parallel_lse",
    "local_shard_adjoint_attention_with_lse",
    "pytorch_local_shard_adjoint_lse",
    "_GLOBAL_COS_SIN_CACHE",
]
