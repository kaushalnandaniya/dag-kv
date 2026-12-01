"""DeepSeek-V2 / DeepSeek-V3 Architecture Adapter for DAG-KV Engine.

Supports both standard GQA/DeepSeek-MoE models and Multi-Head Latent Attention
(MLA) models where RoPE is applied strictly to the decoupled `k_rope` subspace
while the compressed latent `c_kv` remains inherently position-invariant.
"""

from typing import List, Optional, Tuple
import torch
from .base_engine import DAGKVEngine


class DeepSeekDAGKVEngine(DAGKVEngine):
    """DAG-KV Engine tailored for DeepSeek / DeepSeek-V2 / DeepSeek-V3 architectures."""

    def _get_rope_base(self) -> float:
        return float(getattr(self.config, "rope_theta", 10000.0) or 10000.0)

    def _get_head_dim(self) -> int:
        # DeepSeek MLA defines qk_nope_head_dim + qk_rope_head_dim; fall back to standard head_dim
        nope = getattr(self.config, "qk_nope_head_dim", None)
        rope = getattr(self.config, "qk_rope_head_dim", None)
        if nope is not None and rope is not None:
            return int(nope) + int(rope)
        return super()._get_head_dim()

    @property
    def is_mla(self) -> bool:
        return (
            getattr(self.config, "kv_lora_rank", None) is not None
            and getattr(self.config, "qk_rope_head_dim", None) is not None
        )

    def _get_sink_config(self) -> Tuple[str, Optional[List[int]]]:
        vocab_size = getattr(self.config, "vocab_size", 102400)
        if hasattr(self.tokenizer, "encode"):
            try:
                ids = self.tokenizer.encode("<|begin_of_sentence|>System:\n", add_special_tokens=False)
                if len(ids) >= 4:
                    return "<|begin_of_sentence|>System:\n", ids[:4]
            except Exception:
                pass
        sink_ids = [min(i, vocab_size - 1) for i in range(4)]
        return "System:\n", sink_ids
