"""DAG-KV: Position-Decoupled Graph KV Cache with Query-Side Adjoint RoPE & LSE-Bounded Sparse Bridge Repair."""

__version__ = "0.10.1"

from .chunkers.ast_chunker import ASTCodeChunker, ASTDeltaCache, DeltaSyncStats
from .chunkers.document_chunker import MarkdownChunker, SlidingDocumentChunker
from .core.block_manager import BlockManager, LogicalBlock, OffsetBlockTable, PhysicalBlock
from .core.lse_probe import (
    LSEProbe,
    compute_lse_perturbation,
    compute_query_relevance_scores,
    select_adaptive_bridge_tokens,
    select_bridge_tokens,
    select_submodular_bridge_tokens,
)
from .core.quantizer import KVQuantizer
from .core.rope_adjoint import apply_adjoint_rope, apply_rope_half, compute_rope_angles
from .core.sink_canonicalizer import CanonicalChunk, SinkCanonicalizer
from .devices.device_manager import DeviceInfo, DeviceManager, get_device_manager
from .devices.shard_config import QuantizationMode, ShardConfig, TopologyMode
from .integrations.huggingface import DAGKVModelWrapper, patch_hf_model
from .integrations.langchain import DAGKVDocumentCache, DAGKVLangChainRunnable
from .integrations.llamaindex import DAGKVNodeCache, DAGKVResponseSynthesizer
from .integrations.mcp_server import DAGKVMCPServer
from .integrations.sglang_plugin import (
    DAGKVSGLangHiCacheStorage,
    DAGKVSGLangRadixAdapter,
    SGLangSegmentMatch,
)
from .integrations.vllm import (
    DAGKVvLLMAttentionAdapter,
    DAGKVvLLMBlockManagerPlugin,
    DAGKVvLLMKVConnector,
)
from .integrations.vllm_plugin import (
    DAGKVAttentionMetadata,
    DAGKVAttentionMetadataBuilder,
    DAGKVConnectorMetadata,
    DAGKVSegmentOp,
    DAGKVvLLMAttentionBackend,
    DAGKVvLLMAttentionImpl,
    DAGKVvLLMConnector,
    get_vllm_attention_backend,
)
from .kernels.context_parallel import (
    ContextParallelAdjointEngine,
    ContextParallelShardState,
    combine_context_parallel_lse,
    local_shard_adjoint_attention_with_lse,
)
from .kernels.dispatch import (
    adjoint_paged_attention,
    adjoint_prefill_attention,
    fused_kv_quant_write,
    is_triton_available,
    sparse_bridge_attention,
)
from .kernels.mlx_backend import is_mlx_available
from .models.auto_engine import AutoDAGKVEngine
from .models.base_engine import DAGKVEngine
from .models.cuda_graph_runner import CUDAGraphDecodeRunner
from .models.deepseek_engine import DeepSeekDAGKVEngine, adjoint_mla_paged_attention
from .models.deepseek_mla_engine import DeepSeekMLADAGKVEngine, adjoint_mla_prefill_attention
from .models.gemma_engine import Gemma2DAGKVEngine
from .models.hybrid_deltanet_engine import (
    HybridCanonicalChunk,
    HybridDeltaNetDAGKVEngine,
    apply_partial_rope_delta,
    compute_gated_deltanet_chunk_operator,
)
from .models.llama_engine import LlamaDAGKVEngine
from .models.mistral_engine import MistralDAGKVEngine
from .models.qwen2_dag_patch import Qwen2DAGKVEngine
from .models.qwen3_engine import Qwen3DAGKVEngine
from .models.sharded_engine import ShardedDAGKVEngine
from .models.tensor_parallel_engine import TensorParallelDAGKVEngine
from .observability.tracing import configure_otel_tracing, get_tracer, is_otel_available, trace_span
from .persistence.async_prefetch import AsyncTierPrefetcher
from .persistence.disk_cache import DiskKVCache
from .persistence.pinned_cpu_pool import PinnedCPUPool
from .persistence.rdma_store import (
    BinaryStreamKVServer,
    BinaryStreamKVStore,
    DisaggregatedRDMAWorker,
    NCCLRDMAKVStore,
    NIXLRDMAKVStore,
    configure_nccl_rdma_env,
    detect_best_rdma_transport,
    detect_rdma_hcas,
    is_nccl_rdma_available,
    is_nixl_available,
    is_ucx_available,
)
from .persistence.remote_store import (
    DAGKVCacheNodeServer,
    RedisKVStore,
    RemoteKVStore,
    S3KVStore,
    SharedHTTPKVStore,
)
from .serving.async_server import AsyncServer
from .serving.scheduler import ContinuousBatchingScheduler
from .serving.speculative import PromptLookupDrafter, SpeculativeDecoder
from .worker.dual_gpu_pipeline import DualGPUPipeline
from .worker.universal_pipeline import UniversalPipeline

__all__ = [
    "__version__",
    "ASTCodeChunker",
    "ASTDeltaCache",
    "DeltaSyncStats",
    "MarkdownChunker",
    "SlidingDocumentChunker",
    "BlockManager",
    "OffsetBlockTable",
    "LogicalBlock",
    "PhysicalBlock",
    "LSEProbe",
    "compute_lse_perturbation",
    "compute_query_relevance_scores",
    "select_bridge_tokens",
    "select_submodular_bridge_tokens",
    "select_adaptive_bridge_tokens",
    "KVQuantizer",
    "apply_adjoint_rope",
    "apply_rope_half",
    "compute_rope_angles",
    "CanonicalChunk",
    "SinkCanonicalizer",
    "DeviceInfo",
    "DeviceManager",
    "get_device_manager",
    "QuantizationMode",
    "ShardConfig",
    "TopologyMode",
    "DAGKVModelWrapper",
    "patch_hf_model",
    "DAGKVDocumentCache",
    "DAGKVLangChainRunnable",
    "DAGKVNodeCache",
    "DAGKVResponseSynthesizer",
    "DAGKVMCPServer",
    "DAGKVvLLMBlockManagerPlugin",
    "DAGKVvLLMAttentionAdapter",
    "DAGKVvLLMKVConnector",
    "DAGKVvLLMConnector",
    "DAGKVConnectorMetadata",
    "DAGKVSegmentOp",
    "DAGKVAttentionMetadata",
    "DAGKVAttentionMetadataBuilder",
    "DAGKVvLLMAttentionImpl",
    "DAGKVvLLMAttentionBackend",
    "get_vllm_attention_backend",
    "adjoint_paged_attention",
    "adjoint_prefill_attention",
    "sparse_bridge_attention",
    "fused_kv_quant_write",
    "is_triton_available",
    "is_mlx_available",
    "DAGKVEngine",
    "AutoDAGKVEngine",
    "CUDAGraphDecodeRunner",
    "Qwen2DAGKVEngine",
    "Qwen3DAGKVEngine",
    "LlamaDAGKVEngine",
    "MistralDAGKVEngine",
    "Gemma2DAGKVEngine",
    "HybridCanonicalChunk",
    "HybridDeltaNetDAGKVEngine",
    "apply_partial_rope_delta",
    "compute_gated_deltanet_chunk_operator",
    "DeepSeekDAGKVEngine",
    "DeepSeekMLADAGKVEngine",
    "adjoint_mla_paged_attention",
    "adjoint_mla_prefill_attention",
    "ShardedDAGKVEngine",
    "TensorParallelDAGKVEngine",
    "is_otel_available",
    "get_tracer",
    "trace_span",
    "configure_otel_tracing",
    "AsyncTierPrefetcher",
    "DiskKVCache",
    "PinnedCPUPool",
    "RemoteKVStore",
    "SharedHTTPKVStore",
    "RedisKVStore",
    "S3KVStore",
    "DAGKVCacheNodeServer",
    "NIXLRDMAKVStore",
    "BinaryStreamKVServer",
    "BinaryStreamKVStore",
    "DisaggregatedRDMAWorker",
    "NCCLRDMAKVStore",
    "configure_nccl_rdma_env",
    "detect_best_rdma_transport",
    "detect_rdma_hcas",
    "is_nccl_rdma_available",
    "is_nixl_available",
    "is_ucx_available",
    "ContinuousBatchingScheduler",
    "PromptLookupDrafter",
    "SpeculativeDecoder",
    "AsyncServer",
    "DualGPUPipeline",
    "UniversalPipeline",
    "ContextParallelAdjointEngine",
    "ContextParallelShardState",
    "combine_context_parallel_lse",
    "local_shard_adjoint_attention_with_lse",
    "DAGKVSGLangHiCacheStorage",
    "DAGKVSGLangRadixAdapter",
    "SGLangSegmentMatch",
]
