"""Pinned Host Memory Pool for Fast Asynchronous Staging between NVMe, CPU RAM, and GPU VRAM."""

from collections import OrderedDict
from typing import Dict, Optional
import torch
from dag_kv.core.sink_canonicalizer import CanonicalChunk


class PinnedCPUPool:
    """Page-locked (pinned) Host RAM staging pool & Tier-2 CPU KV cache for PCIe DMA."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_num_blocks: int = 1024,
        block_size: int = 16,
        dtype: torch.dtype = torch.float32,
        max_cached_chunks: int = 256,
    ):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_num_blocks = max_num_blocks
        self.block_size = block_size
        self.dtype = dtype
        self.max_cached_chunks = max_cached_chunks

        pool_shape = (max_num_blocks, num_layers, num_kv_heads, block_size, head_dim)
        self._can_pin = torch.cuda.is_available()

        if self._can_pin:
            self.k_staging = torch.zeros(pool_shape, dtype=dtype, device="cpu").pin_memory()
            self.v_staging = torch.zeros(pool_shape, dtype=dtype, device="cpu").pin_memory()
        else:
            self.k_staging = torch.zeros(pool_shape, dtype=dtype, device="cpu")
            self.v_staging = torch.zeros(pool_shape, dtype=dtype, device="cpu")

        # Tier-2 Pinned Host RAM LRU chunk cache: chunk_id -> pinned CPU CanonicalChunk
        self._cpu_chunks: OrderedDict[str, CanonicalChunk] = OrderedDict()

    def _pin_tensor(self, t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if t is None:
            return None
        cpu_t = t.detach().to("cpu", copy=False).contiguous()
        if self._can_pin and not cpu_t.is_pinned():
            return cpu_t.pin_memory()
        return cpu_t

    def put_chunk(self, chunk: CanonicalChunk) -> None:
        """Stores a chunk's KV tensors in pinned Host RAM (Tier-2 cache) with LRU eviction."""
        if chunk.chunk_id in self._cpu_chunks:
            self._cpu_chunks.move_to_end(chunk.chunk_id)
            return
        while len(self._cpu_chunks) >= self.max_cached_chunks:
            self._cpu_chunks.popitem(last=False)

        pinned_chunk = CanonicalChunk(
            chunk_id=chunk.chunk_id,
            token_ids=chunk.token_ids.detach().cpu(),
            k_cache=self._pin_tensor(chunk.k_cache),
            v_cache=self._pin_tensor(chunk.v_cache),
            lse_local=None,
            canonical_positions=chunk.canonical_positions.detach().cpu(),
            length=chunk.length,
            metadata=dict(chunk.metadata),
            q_probe=self._pin_tensor(chunk.q_probe),
            k_probe=self._pin_tensor(chunk.k_probe),
            lse_layer1=self._pin_tensor(chunk.lse_layer1),
        )
        self._cpu_chunks[chunk.chunk_id] = pinned_chunk

    def has_chunk(self, chunk_id: str) -> bool:
        return chunk_id in self._cpu_chunks

    def get_chunk(
        self,
        chunk_id: str,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
        non_blocking: bool = True,
    ) -> Optional[CanonicalChunk]:
        """Retrieves a Tier-2 pinned chunk and asynchronously DMAs it to `device`."""
        cached = self._cpu_chunks.get(chunk_id)
        if cached is None:
            return None
        self._cpu_chunks.move_to_end(chunk_id)
        return self.stage_and_transfer(cached, device=device, dtype=dtype, non_blocking=non_blocking)

    def stage_and_transfer(
        self,
        chunk: CanonicalChunk,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
        non_blocking: bool = True,
    ) -> CanonicalChunk:
        """Copies chunk tensors to pinned host RAM, then transfers to device asynchronously."""
        target_dev = torch.device(device)
        target_dtype = dtype or (torch.float16 if target_dev.type == "cuda" else torch.float32)

        k_raw = chunk.k_cache
        v_raw = chunk.v_cache
        k_pinned = self._pin_tensor(k_raw) if k_raw is not None else None
        v_pinned = self._pin_tensor(v_raw) if v_raw is not None else None

        k_dev = k_pinned.to(target_dev, dtype=target_dtype, non_blocking=non_blocking) if k_pinned is not None else None
        v_dev = v_pinned.to(target_dev, dtype=target_dtype, non_blocking=non_blocking) if v_pinned is not None else None
        tok_dev = chunk.token_ids.to(target_dev, non_blocking=non_blocking)
        lse_dev = chunk.lse_local.to(target_dev, non_blocking=non_blocking) if chunk.lse_local is not None else None
        pos_dev = chunk.canonical_positions.to(target_dev, non_blocking=non_blocking)
        qp_dev = chunk.q_probe.to(target_dev, dtype=target_dtype, non_blocking=non_blocking) if chunk.q_probe is not None else None
        kp_dev = chunk.k_probe.to(target_dev, dtype=target_dtype, non_blocking=non_blocking) if chunk.k_probe is not None else None
        l1_dev = chunk.lse_layer1.to(target_dev, dtype=torch.float32, non_blocking=non_blocking) if chunk.lse_layer1 is not None else None

        return CanonicalChunk(
            chunk_id=chunk.chunk_id,
            token_ids=tok_dev,
            k_cache=k_dev,
            v_cache=v_dev,
            lse_local=lse_dev,
            canonical_positions=pos_dev,
            length=chunk.length,
            metadata=chunk.metadata,
            q_probe=qp_dev,
            k_probe=kp_dev,
            lse_layer1=l1_dev,
        )
