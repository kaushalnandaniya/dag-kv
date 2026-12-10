"""Model wrappers, CUDA Graph runner, and architecture adapters for DAG-KV."""

from .auto_engine import AutoDAGKVEngine
from .base_engine import DAGKVEngine
from .cuda_graph_runner import CUDAGraphDecodeRunner
from .deepseek_engine import DeepSeekDAGKVEngine, adjoint_mla_paged_attention
from .gemma_engine import Gemma2DAGKVEngine
from .hybrid_deltanet_engine import (
    HybridCanonicalChunk,
    HybridDeltaNetDAGKVEngine,
    apply_partial_rope_delta,
    compute_gated_deltanet_chunk_operator,
)
from .llama_engine import LlamaDAGKVEngine
from .mistral_engine import MistralDAGKVEngine
from .qwen2_dag_patch import Qwen2DAGKVEngine
from .qwen3_engine import Qwen3DAGKVEngine
from .sharded_engine import ShardedDAGKVEngine
from .tensor_parallel_engine import TensorParallelDAGKVEngine

__all__ = [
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
    "adjoint_mla_paged_attention",
    "ShardedDAGKVEngine",
    "TensorParallelDAGKVEngine",
]
