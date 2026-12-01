"""Qwen3 Architecture Adapter for DAG-KV Engine (with QK-Norm before RoPE)."""

from typing import List, Optional, Tuple
import torch
from .qwen2_dag_patch import Qwen2DAGKVEngine


class Qwen3DAGKVEngine(Qwen2DAGKVEngine):
    """DAG-KV Engine tailored for Qwen3 models featuring per-head QK RMSNorm."""

    def apply_qk_norm(self, layer, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Applies Qwen3 per-head q_norm and k_norm before Rotary Position Embeddings."""
        attn = layer.self_attn
        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            q = attn.q_norm(q)
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            k = attn.k_norm(k)
        return q, k
