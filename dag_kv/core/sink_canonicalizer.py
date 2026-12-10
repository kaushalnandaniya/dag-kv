"""Canonical Sink Prefix & KV Extraction (Pillar 2).

Solves Position-Zero Norm Pathology (StreamingLLM / Attention Sinks):
LLMs develop massive activation norms on the first 1-4 tokens at position 0.
Every chunk is pre-filled with a fixed 4-token canonical sink prefix:
    SINK_PREFIX = "<|im_start|>system\n" (padded or mapped to 4 tokens)
placing chunk tokens at canonical positions [4, ..., L_c + 3].
After pre-fill, the 4 sink slots are stripped, preserving the clean canonical
KV vectors and per-token local Log-Sum-Exp scalars.
"""

import hashlib
import weakref
from typing import Any, Dict, List, Optional, Tuple, Union
import torch


# Default 4-token canonical sink prefix IDs for Qwen2.5 tokenizer:
# "<|im_start|>system\n" -> [151644, 8948, 198] + newline [198] = 4 tokens
DEFAULT_QWEN_SINK_IDS = [151644, 8948, 198, 198]


class CanonicalChunk:
    """Stored representation of an isolated canonical document chunk.

    Supports both eager full-KV storage (for direct transfer/serialization) and
    zero-duplication BlockManager-backed mode (where full GPU k_cache/v_cache
    are released once registered into the paged pool, while compact Layer-1
    probe tensors remain available for O(1) bridge selection and k_cache/v_cache
    can be lazily reconstructed on demand).
    """

    def __init__(
        self,
        chunk_id: str,
        token_ids: torch.Tensor,
        k_cache: Optional[torch.Tensor],
        v_cache: Optional[torch.Tensor],
        lse_local: Optional[torch.Tensor],
        canonical_positions: torch.Tensor,
        length: int,
        metadata: Optional[Dict] = None,
        q_probe: Optional[torch.Tensor] = None,
        k_probe: Optional[torch.Tensor] = None,
        lse_layer1: Optional[torch.Tensor] = None,
        _block_manager: Optional[Any] = None,
        _device: Optional[torch.device] = None,
        _dtype: Optional[torch.dtype] = None,
    ):
        self.chunk_id = chunk_id
        self.token_ids = token_ids
        self._k_cache = k_cache
        self._v_cache = v_cache
        self._lse_local = lse_local
        self.canonical_positions = canonical_positions
        self.length = length
        self.metadata = metadata if metadata is not None else {}
        self.q_probe = q_probe
        self.k_probe = k_probe
        self.lse_layer1 = lse_layer1
        self._block_manager_ref = weakref.ref(_block_manager) if _block_manager is not None else None
        self._device = _device or (k_cache.device if k_cache is not None else token_ids.device)
        self._dtype = _dtype or (k_cache.dtype if k_cache is not None else torch.float16)

    @property
    def _block_manager(self) -> Optional[Any]:
        return self._block_manager_ref() if self._block_manager_ref is not None else None

    @_block_manager.setter
    def _block_manager(self, value: Optional[Any]):
        self._block_manager_ref = weakref.ref(value) if value is not None else None

    @property
    def has_materialized_kv(self) -> bool:
        return self._k_cache is not None and self._v_cache is not None

    @property
    def k_cache(self) -> Optional[torch.Tensor]:
        if self._k_cache is not None:
            return self._k_cache
        if self._block_manager is not None:
            recon = self._block_manager.reconstruct_chunk_kv(
                self.chunk_id, device=self._device, dtype=self._dtype
            )
            if recon is not None:
                return recon[0]
        return None

    @k_cache.setter
    def k_cache(self, value: Optional[torch.Tensor]):
        self._k_cache = value
        if value is not None:
            self._device = value.device
            self._dtype = value.dtype

    @property
    def v_cache(self) -> Optional[torch.Tensor]:
        if self._v_cache is not None:
            return self._v_cache
        if self._block_manager is not None:
            recon = self._block_manager.reconstruct_chunk_kv(
                self.chunk_id, device=self._device, dtype=self._dtype
            )
            if recon is not None:
                return recon[1]
        return None

    @v_cache.setter
    def v_cache(self, value: Optional[torch.Tensor]):
        self._v_cache = value

    @property
    def lse_local(self) -> Optional[torch.Tensor]:
        if self._lse_local is not None:
            return self._lse_local
        if self.lse_layer1 is not None:
            return self.lse_layer1
        return None

    @lse_local.setter
    def lse_local(self, value: Optional[torch.Tensor]):
        self._lse_local = value

    def get_layer1_lse(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """Returns Layer-1 local LSE tensor of shape (num_heads, L_c)."""
        if self.lse_layer1 is not None:
            t = self.lse_layer1
        elif self._lse_local is not None:
            t = self._lse_local[1] if self._lse_local.dim() == 3 and self._lse_local.shape[0] > 1 else (
                self._lse_local[0] if self._lse_local.dim() == 3 else self._lse_local
            )
        else:
            raise ValueError(f"Chunk {self.chunk_id} has no Layer-1 LSE available")
        return t.to(device) if device is not None else t

    def get_layer1_k(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """Returns Layer-1 canonical Key slice of shape (num_kv_heads, L_c, head_dim)."""
        if self.k_probe is not None:
            t = self.k_probe
        elif self._k_cache is not None:
            t = self._k_cache[1] if self._k_cache.shape[0] > 1 else self._k_cache[0]
        elif self._block_manager is not None:
            t = self._block_manager.reconstruct_chunk_layer_k(
                self.chunk_id, layer_idx=min(1, self._block_manager.num_layers - 1),
                device=device or self._device, dtype=self._dtype,
            )
            if t is not None:
                return t
            raise KeyError(f"Chunk {self.chunk_id} not found in backing BlockManager")
        else:
            raise ValueError(f"Chunk {self.chunk_id} has no Layer-1 K available")
        return t.to(device) if device is not None else t

    def get_layer1_q(self, device: Optional[torch.device] = None) -> Optional[torch.Tensor]:
        """Returns true Layer-1 canonical Query slice (num_heads, L_c, head_dim) if captured."""
        if self.q_probe is None:
            return None
        return self.q_probe.to(device) if device is not None else self.q_probe

    def release_full_kv(self, block_manager: Any, keep_probe_on_cpu: bool = False) -> None:
        """Releases duplicate full-layer KV tensors once registered in BlockManager.

        Preserves compact Layer-1 probe slices (q_probe, k_probe, lse_layer1) so
        subsequent bridge repair runs in O(1) without holding a duplicate FP16
        copy of all layers in GPU VRAM.
        """
        if self._k_cache is not None and self.k_probe is None and self._k_cache.shape[0] > 0:
            l1 = min(1, self._k_cache.shape[0] - 1)
            self.k_probe = self._k_cache[l1].detach().clone()
        if self._lse_local is not None and self.lse_layer1 is None:
            if self._lse_local.dim() == 3:
                l1 = min(1, self._lse_local.shape[0] - 1)
                self.lse_layer1 = self._lse_local[l1].detach().clone()
            else:
                self.lse_layer1 = self._lse_local.detach().clone()

        if keep_probe_on_cpu:
            if self.q_probe is not None:
                self.q_probe = self.q_probe.detach().cpu()
            if self.k_probe is not None:
                self.k_probe = self.k_probe.detach().cpu()
            if self.lse_layer1 is not None:
                self.lse_layer1 = self.lse_layer1.detach().cpu()

        self._block_manager = block_manager
        self._device = block_manager.device
        self._dtype = block_manager.dtype
        self._k_cache = None
        self._v_cache = None
        self._lse_local = None
        if isinstance(self.metadata, dict):
            self.metadata.pop("_prequantized", None)

    def to(self, device: Union[str, torch.device], non_blocking: bool = True) -> "CanonicalChunk":
        """Move chunk tensors to target device asynchronously."""
        target = torch.device(device)
        k_t = self._k_cache.to(target, non_blocking=non_blocking) if self._k_cache is not None else None
        v_t = self._v_cache.to(target, non_blocking=non_blocking) if self._v_cache is not None else None
        lse_t = self._lse_local.to(target, non_blocking=non_blocking) if self._lse_local is not None else None
        qp_t = self.q_probe.to(target, non_blocking=non_blocking) if self.q_probe is not None else None
        kp_t = self.k_probe.to(target, non_blocking=non_blocking) if self.k_probe is not None else None
        l1_t = self.lse_layer1.to(target, non_blocking=non_blocking) if self.lse_layer1 is not None else None
        return CanonicalChunk(
            chunk_id=self.chunk_id,
            token_ids=self.token_ids.to(target, non_blocking=non_blocking),
            k_cache=k_t,
            v_cache=v_t,
            lse_local=lse_t,
            canonical_positions=self.canonical_positions.to(target, non_blocking=non_blocking),
            length=self.length,
            metadata=self.metadata,
            q_probe=qp_t,
            k_probe=kp_t,
            lse_layer1=l1_t,
            _block_manager=self._block_manager if k_t is None else None,
            _device=target,
            _dtype=self._dtype,
        )

    def __repr__(self) -> str:
        mat = "materialized" if self.has_materialized_kv else "pool-backed"
        return f"CanonicalChunk(id={self.chunk_id[:12]}, len={self.length}, {mat})"


class SinkCanonicalizer:
    """Manages sink token injection and post-prefill KV stripping."""

    def __init__(
        self,
        sink_prefix: str = "<|im_start|>system\n",
        num_sink_tokens: int = 4,
        sink_token_ids: Optional[List[int]] = None,
    ):
        self.sink_prefix = sink_prefix
        self.num_sink_tokens = num_sink_tokens
        if sink_token_ids is not None:
            self.sink_token_ids = list(sink_token_ids)[:num_sink_tokens]
            while len(self.sink_token_ids) < num_sink_tokens:
                self.sink_token_ids.append(198)  # pad with newline
        else:
            self.sink_token_ids = DEFAULT_QWEN_SINK_IDS[:num_sink_tokens]

    @property
    def sink_hash(self) -> str:
        """Short deterministic hash of the sink prefix configuration."""
        data = ",".join(str(i) for i in self.sink_token_ids).encode("utf-8")
        return hashlib.sha256(data).hexdigest()[:12]

    @staticmethod
    def compute_chunk_hash(token_ids: Union[torch.Tensor, List[int]]) -> str:
        """Computes content SHA256 of token sequence."""
        if isinstance(token_ids, torch.Tensor):
            data = token_ids.detach().cpu().to(torch.int64).numpy().tobytes()
        else:
            data = torch.tensor(token_ids, dtype=torch.int64).numpy().tobytes()
        return hashlib.sha256(data).hexdigest()

    def prepare_prefill_input(
        self,
        chunk_token_ids: Union[torch.Tensor, List[int]],
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepends sink tokens to chunk tokens for isolated prefill.

        Returns:
            (input_ids, attention_mask, position_ids)
            where position_ids start at 0 and chunk tokens sit at [num_sink, ...].
        """
        if not isinstance(chunk_token_ids, torch.Tensor):
            chunk_tokens = torch.tensor(chunk_token_ids, dtype=torch.int64, device=device)
        else:
            chunk_tokens = chunk_token_ids.to(dtype=torch.int64, device=device)

        if chunk_tokens.dim() == 1:
            chunk_tokens = chunk_tokens.unsqueeze(0)

        batch_size = chunk_tokens.shape[0]
        sink_tensor = torch.tensor(
            self.sink_token_ids, dtype=torch.int64, device=chunk_tokens.device
        ).unsqueeze(0).expand(batch_size, -1)

        input_ids = torch.cat([sink_tensor, chunk_tokens], dim=-1)
        total_len = input_ids.shape[-1]
        attention_mask = torch.ones((batch_size, total_len), dtype=torch.long, device=input_ids.device)
        position_ids = torch.arange(total_len, dtype=torch.long, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)

        return input_ids, attention_mask, position_ids

    def canonicalize_kv(
        self,
        full_k: torch.Tensor,
        full_v: torch.Tensor,
        full_lse: torch.Tensor,
        chunk_token_ids: torch.Tensor,
        metadata: Optional[Dict] = None,
        q_probe_full: Optional[torch.Tensor] = None,
    ) -> CanonicalChunk:
        """Strips the 4 sink positions and packages the canonical chunk.

        Args:
            full_k: (num_layers, num_kv_heads, total_len, head_dim) or (layers, batch, kv_heads, seq_len, head_dim)
            full_v: same shape as full_k
            full_lse: (num_layers, num_heads, total_len) or (layers, batch, heads, seq_len) or (num_heads, total_len)
            chunk_token_ids: (L_c,) token ids of the chunk
            metadata: optional dict
            q_probe_full: optional Layer-1 rotated queries (num_heads, total_len, head_dim)
        """
        s = self.num_sink_tokens

        # Normalize shapes: ensure seq_len is along dim -2 for KV, dim -1 for LSE
        k_clean = full_k[..., s:, :]
        v_clean = full_v[..., s:, :]
        lse_clean = full_lse[..., s:]

        # Squeeze batch dimension if present and batch_size == 1
        if k_clean.dim() == 5 and k_clean.shape[1] == 1:
            k_clean = k_clean.squeeze(1)
            v_clean = v_clean.squeeze(1)
            if lse_clean.dim() == 4 and lse_clean.shape[1] == 1:
                lse_clean = lse_clean.squeeze(1)

        # Preserve bfloat16 natively when provided; otherwise normalize to float16
        kv_dtype = torch.bfloat16 if full_k.dtype == torch.bfloat16 else torch.float16
        k_clean = k_clean.to(dtype=kv_dtype)
        v_clean = v_clean.to(dtype=kv_dtype)
        lse_clean = lse_clean.to(dtype=torch.float32)

        q_probe = None
        if q_probe_full is not None:
            q_probe = q_probe_full[..., s:, :]
            if q_probe.dim() == 4 and q_probe.shape[0] == 1:
                q_probe = q_probe.squeeze(0)
            q_probe = q_probe.to(dtype=kv_dtype).detach()

        l1_idx = min(1, k_clean.shape[0] - 1)
        k_probe = k_clean[l1_idx].detach()
        lse_layer1 = lse_clean[l1_idx].detach() if lse_clean.dim() == 3 else lse_clean.detach()

        raw_ids = chunk_token_ids.squeeze() if chunk_token_ids.dim() > 1 else chunk_token_ids
        if raw_ids.dim() == 0:
            raw_ids = raw_ids.unsqueeze(0)
        length = raw_ids.shape[0]
        canonical_positions = torch.arange(s, s + length, dtype=torch.long, device=raw_ids.device)
        chunk_id = self.compute_chunk_hash(raw_ids)

        return CanonicalChunk(
            chunk_id=chunk_id,
            token_ids=raw_ids.detach().cpu(),
            k_cache=k_clean,
            v_cache=v_clean,
            lse_local=lse_clean,
            canonical_positions=canonical_positions,
            length=length,
            metadata=metadata or {},
            q_probe=q_probe,
            k_probe=k_probe,
            lse_layer1=lse_layer1,
        )
