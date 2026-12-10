"""Paged Block Manager, Content-SHA256 Registry & Adaptive Memory Pools.

Manages physical KV cache memory across hardware platforms:
1. Physical memory pool allocated upfront across CUDA, Apple Silicon MPS, or Host RAM (CPU).
2. Content-addressable SHA256 storage for canonical chunks.
3. Logical-to-Physical OffsetBlockTable mapping with per-block RoPE Delta.
4. Copy-on-Write (CoW) Shadow Blocks for request-private Bridge Token updates.
5. Dynamic Block Sizes (8, 16, 32, 64) and Runtime Quantization (FP16/BF16, FP8, INT8, K8V4, INT4).
6. Pinned Host Memory for CPU-Offloaded KV Pooling and LRU Eviction Callbacks.
"""

from collections import OrderedDict
from dataclasses import dataclass
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union
import torch

from .quantizer import KVQuantizer
from .sink_canonicalizer import CanonicalChunk

logger = logging.getLogger(__name__)


@dataclass
class LogicalBlock:
    """Logical block descriptor in a sequence's block table."""
    logical_idx: int
    physical_idx: int
    delta: int                # Delta = global_start - canonical_pos_start (e.g. G - 4)
    is_cow_shadow: bool = False
    valid_tokens: int = 16


@dataclass
class PhysicalBlock:
    """Metadata for a physical block in the pool."""
    block_id: int
    ref_count: int = 0
    is_canonical: bool = False
    chunk_id: Optional[str] = None


class OffsetBlockTable:
    """Per-sequence block table maintaining physical mappings and RoPE offsets."""

    def __init__(self, seq_id: str, block_size: int = 16):
        self.seq_id = seq_id
        self.block_size = block_size
        self.blocks: List[LogicalBlock] = []

    def append_block(
        self,
        physical_idx: int,
        delta: int,
        is_cow_shadow: bool = False,
        valid_tokens: Optional[int] = None,
    ):
        logical_idx = len(self.blocks)
        v_tokens = self.block_size if valid_tokens is None else valid_tokens
        self.blocks.append(
            LogicalBlock(
                logical_idx=logical_idx,
                physical_idx=physical_idx,
                delta=delta,
                is_cow_shadow=is_cow_shadow,
                valid_tokens=v_tokens,
            )
        )

    def get_physical_indices(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """Returns 1D tensor of physical block IDs."""
        return torch.tensor([b.physical_idx for b in self.blocks], dtype=torch.int32, device=device)

    def get_deltas(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """Returns 1D tensor of integer RoPE offsets Delta."""
        return torch.tensor([b.delta for b in self.blocks], dtype=torch.int32, device=device)

    def get_valid_tokens(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """Returns 1D tensor of valid token counts per logical block."""
        return torch.tensor([b.valid_tokens for b in self.blocks], dtype=torch.int32, device=device)

    def get_block_starts(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """Returns 1D tensor of cumulative starting global positions for each logical block."""
        starts = []
        cum = 0
        for b in self.blocks:
            starts.append(cum)
            cum += b.valid_tokens
        return torch.tensor(starts, dtype=torch.int32, device=device)

    def get_chunk_groups(self) -> List[Tuple[int, List[LogicalBlock]]]:
        """Groups contiguous blocks with identical delta (representing a chunk or decode tail)."""
        if not self.blocks:
            return []
        groups = []
        cur_delta = self.blocks[0].delta
        cur_blocks = [self.blocks[0]]
        for b in self.blocks[1:]:
            if b.delta == cur_delta:
                cur_blocks.append(b)
            else:
                groups.append((cur_delta, cur_blocks))
                cur_delta = b.delta
                cur_blocks = [b]
        groups.append((cur_delta, cur_blocks))
        return groups

    def __len__(self) -> int:
        return len(self.blocks)


class BlockManager:
    """Central Paged KV Cache Memory Manager supporting Adjoint Offsets and CoW."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_num_blocks: int = 4096,
        block_size: int = 16,
        device: Union[str, torch.device] = "cuda:0",
        dtype: Optional[torch.dtype] = None,
        quantization: str = "none",
        pin_memory: bool = False,
        enable_lru: bool = True,
        disk_store: Optional[Any] = None,
    ):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_num_blocks = max_num_blocks
        self.block_size = block_size
        self.device = torch.device(device)
        self.quantization = quantization.lower()
        self.pin_memory = pin_memory
        self.enable_lru = enable_lru
        self.disk_store = disk_store

        # Determine optimal computation and storage dtype
        if dtype is not None:
            self.dtype = dtype
        else:
            if self.device.type == "cuda":
                self.dtype = torch.float16
            elif self.device.type == "mps":
                self.dtype = torch.float32
            else:
                self.dtype = torch.float32

        if self.quantization == "fp8":
            fp8_dt = getattr(torch, "float8_e4m3fn", None)
            if fp8_dt is not None:
                self.storage_dtype, k_dt, v_dt, k_d, v_d, ks_d, vs_d = fp8_dt, fp8_dt, fp8_dt, head_dim, head_dim, 1, 1
            else:
                self.quantization = "int8"
                self.storage_dtype, k_dt, v_dt, k_d, v_d, ks_d, vs_d = torch.int8, torch.int8, torch.int8, head_dim, head_dim, 1, 1
        elif self.quantization == "int8":
            self.storage_dtype, k_dt, v_dt, k_d, v_d, ks_d, vs_d = torch.int8, torch.int8, torch.int8, head_dim, head_dim, 1, 1
        elif self.quantization == "k8v4":
            self.storage_dtype, k_dt, v_dt, k_d, v_d = torch.int8, torch.int8, torch.uint8, head_dim, head_dim // 2
            ks_d, vs_d = 1, KVQuantizer.num_int4_groups(head_dim, group_size=KVQuantizer.INT4_V_GROUP_SIZE)
        elif self.quantization == "int4":
            self.storage_dtype, k_dt, v_dt, k_d, v_d = torch.uint8, torch.uint8, torch.uint8, head_dim // 2, head_dim // 2
            ks_d = KVQuantizer.num_int4_groups(head_dim, group_size=KVQuantizer.INT4_K_GROUP_SIZE)
            vs_d = KVQuantizer.num_int4_groups(head_dim, group_size=KVQuantizer.INT4_V_GROUP_SIZE)
        else:
            self.storage_dtype, k_dt, v_dt, k_d, v_d, ks_d, vs_d = self.dtype, self.dtype, self.dtype, head_dim, head_dim, 0, 0

        k_sh = (max_num_blocks, num_layers, num_kv_heads, block_size, k_d)
        v_sh = (max_num_blocks, num_layers, num_kv_heads, block_size, v_d)
        if self.device.type == "cpu" and self.pin_memory and torch.cuda.is_available():
            self.k_pool = torch.zeros(k_sh, dtype=k_dt, device="cpu").pin_memory()
            self.v_pool = torch.zeros(v_sh, dtype=v_dt, device="cpu").pin_memory()
        else:
            self.k_pool = torch.zeros(k_sh, dtype=k_dt, device=self.device)
            self.v_pool = torch.zeros(v_sh, dtype=v_dt, device=self.device)

        if self.quantization in ("fp8", "int8", "k8v4", "int4"):
            sdt = torch.float32 if self.device.type == "cpu" else (torch.bfloat16 if self.dtype == torch.bfloat16 else torch.float16)
            if self.device.type == "cpu" and self.pin_memory and torch.cuda.is_available():
                self.k_scale_pool = torch.ones((max_num_blocks, num_layers, num_kv_heads, block_size, ks_d), dtype=sdt, device="cpu").pin_memory()
                self.v_scale_pool = torch.ones((max_num_blocks, num_layers, num_kv_heads, block_size, vs_d), dtype=sdt, device="cpu").pin_memory()
            else:
                self.k_scale_pool = torch.ones((max_num_blocks, num_layers, num_kv_heads, block_size, ks_d), dtype=sdt, device=self.device)
                self.v_scale_pool = torch.ones((max_num_blocks, num_layers, num_kv_heads, block_size, vs_d), dtype=sdt, device=self.device)
        else:
            self.k_scale_pool = None
            self.v_scale_pool = None

        # Free list & metadata tracking
        self.free_blocks: List[int] = list(range(max_num_blocks))
        self.physical_metadata: Dict[int, PhysicalBlock] = {
            i: PhysicalBlock(block_id=i) for i in range(max_num_blocks)
        }

        # Canonical Content Registry: chunk_id (SHA256) -> list of physical block IDs
        self.canonical_registry: Dict[str, List[int]] = {}
        self.canonical_lengths: Dict[str, int] = {}
        self.canonical_lru: OrderedDict[str, float] = OrderedDict()
        # Compact CPU companion metadata for lossless lazy NVMe spill on LRU eviction
        self.canonical_chunk_meta: Dict[str, Dict[str, Any]] = {}
        self.evictions: int = 0
        self._eviction_callbacks: List[Callable[[str], None]] = []

    def get_chunk_spill_meta(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """Returns compact CPU companion metadata (token_ids, positions, Layer-1 LSE/Q1) for spill."""
        return self.canonical_chunk_meta.get(chunk_id)

    def register_eviction_callback(self, callback: Callable[[str], None]) -> None:
        """Registers a callback invoked with `chunk_id` whenever a canonical chunk is evicted."""
        self._eviction_callbacks.append(callback)

    def touch(self, chunk_id: str):
        """Refreshes a chunk's position in the LRU eviction queue."""
        if chunk_id in self.canonical_lru:
            self.canonical_lru.move_to_end(chunk_id)

    def is_chunk_evictable(self, chunk_id: str) -> bool:
        """Returns True if chunk is in canonical registry and has zero active sequences (ref_count == 1)."""
        if chunk_id not in self.canonical_registry:
            return False
        for b_id in self.canonical_registry[chunk_id]:
            if self.physical_metadata[b_id].ref_count > 1:
                return False
        return True

    def evict_chunk(self, chunk_id: str) -> bool:
        """Evicts an unreferenced canonical chunk from physical memory pools."""
        if not self.is_chunk_evictable(chunk_id):
            return False

        # Spill to disk BEFORE freeing physical blocks so disk_store can read pool data + companion meta
        if self.disk_store is not None and hasattr(self.disk_store, "on_evict"):
            try:
                self.disk_store.on_evict(self, chunk_id)
            except Exception as exc:
                logger.warning("Disk spill failed during eviction of chunk %s: %s", chunk_id, exc)

        for b_id in self.canonical_registry[chunk_id]:
            self.free_block(b_id)

        self.canonical_registry.pop(chunk_id, None)
        self.canonical_lengths.pop(chunk_id, None)
        self.canonical_lru.pop(chunk_id, None)
        self.canonical_chunk_meta.pop(chunk_id, None)
        self.evictions += 1

        for cb in self._eviction_callbacks:
            try:
                cb(chunk_id)
            except Exception:
                pass
        return True

    def invalidate_chunk(self, chunk_id: str) -> bool:
        """Explicitly evicts an unreferenced chunk (e.g., after an IDE file edit)."""
        return self.evict_chunk(chunk_id)

    def evict_lru(self, protected_chunks: Optional[Set[str]] = None) -> bool:
        """Evicts the coldest unreferenced canonical chunk."""
        protected = set(protected_chunks or [])
        for c_id in list(self.canonical_lru.keys()):
            if c_id not in protected and self.is_chunk_evictable(c_id):
                return self.evict_chunk(c_id)
        return False

    def ensure_capacity(self, blocks_needed: int, protected_chunks: Optional[Set[str]] = None) -> int:
        """Proactively frees canonical blocks until at least `blocks_needed` are available."""
        protected = set(protected_chunks or [])
        freed = 0
        while len(self.free_blocks) < blocks_needed:
            if not self.evict_lru(protected_chunks=protected):
                break
            freed += 1
        return freed

    def allocate_block(
        self,
        is_canonical: bool = False,
        chunk_id: Optional[str] = None,
        protected_chunks: Optional[Set[str]] = None,
    ) -> int:
        """Allocates a single physical block with automatic LRU eviction fallback."""
        if not self.free_blocks and self.enable_lru:
            while not self.free_blocks:
                evicted = self.evict_lru(protected_chunks=protected_chunks)
                if not evicted:
                    break

        if not self.free_blocks:
            raise MemoryError(
                f"DAG-KV BlockManager out of memory: {self.max_num_blocks} blocks exhausted "
                "and no inactive canonical chunks available for LRU eviction"
            )
        block_id = self.free_blocks.pop(0)
        meta = self.physical_metadata[block_id]
        meta.ref_count = 1
        meta.is_canonical = is_canonical
        meta.chunk_id = chunk_id
        return block_id

    def free_block(self, block_id: int):
        """Decrements ref_count and returns to free list if ref_count reaches 0."""
        meta = self.physical_metadata[block_id]
        meta.ref_count -= 1
        if meta.ref_count <= 0:
            meta.ref_count = 0
            meta.is_canonical = False
            meta.chunk_id = None
            self.free_blocks.append(block_id)

    def _quantize_kv(
        self, k_tensor: torch.Tensor, v_tensor: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.quantization == "fp8":
            kq, ks = KVQuantizer.quantize_fp8(k_tensor, dim=-1)
            vq, vs = KVQuantizer.quantize_fp8(v_tensor, dim=-1)
            return kq, vq, ks, vs
        elif self.quantization == "int8":
            kq, ks = KVQuantizer.quantize_int8(k_tensor, dim=-1)
            vq, vs = KVQuantizer.quantize_int8(v_tensor, dim=-1)
            return kq, vq, ks, vs
        elif self.quantization == "k8v4":
            kq, ks = KVQuantizer.quantize_int8(k_tensor, dim=-1)
            vq, vs = KVQuantizer.quantize_int4(v_tensor, dim=-1, group_size=KVQuantizer.INT4_V_GROUP_SIZE)
            return kq, vq, ks, vs
        elif self.quantization == "int4":
            kq, ks = KVQuantizer.quantize_int4(k_tensor, dim=-1, group_size=KVQuantizer.INT4_K_GROUP_SIZE)
            vq, vs = KVQuantizer.quantize_int4(v_tensor, dim=-1, group_size=KVQuantizer.INT4_V_GROUP_SIZE)
            return kq, vq, ks, vs
        return k_tensor, v_tensor, None, None

    def _dequantize_k(self, k_stored: torch.Tensor, k_scale: Optional[torch.Tensor], out_dtype: torch.dtype) -> torch.Tensor:
        if self.quantization == "int4":
            return KVQuantizer.dequantize_int4(k_stored, k_scale, out_dtype=out_dtype)
        elif self.quantization in ("int8", "k8v4"):
            return KVQuantizer.dequantize_int8(k_stored, k_scale, out_dtype=out_dtype)
        elif self.quantization == "fp8":
            return KVQuantizer.dequantize_fp8(k_stored, k_scale, out_dtype=out_dtype)
        return k_stored.to(out_dtype)

    def _dequantize_v(self, v_stored: torch.Tensor, v_scale: Optional[torch.Tensor], out_dtype: torch.dtype) -> torch.Tensor:
        if self.quantization in ("k8v4", "int4"):
            return KVQuantizer.dequantize_int4(v_stored, v_scale, out_dtype=out_dtype)
        elif self.quantization == "int8":
            return KVQuantizer.dequantize_int8(v_stored, v_scale, out_dtype=out_dtype)
        elif self.quantization == "fp8":
            return KVQuantizer.dequantize_fp8(v_stored, v_scale, out_dtype=out_dtype)
        return v_stored.to(out_dtype)

    def reconstruct_chunk_layer_k(
        self,
        chunk_id: str,
        layer_idx: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Optional[torch.Tensor]:
        """Reconstructs a single layer's canonical K tensor (num_kv_heads, L_c, head_dim) from the pool."""
        if chunk_id not in self.canonical_registry:
            return None
        phys_ids = self.canonical_registry[chunk_id]
        length = self.canonical_lengths[chunk_id]
        target_dev = torch.device(device) if device is not None else self.device
        target_dt = dtype or self.dtype

        parts = []
        remaining = length
        for pid in phys_ids:
            take = min(remaining, self.block_size)
            k_blk = self.k_pool[pid, layer_idx, :, :take, :]
            ks_blk = self.k_scale_pool[pid, layer_idx, :, :take, :] if self.k_scale_pool is not None else None
            parts.append(self._dequantize_k(k_blk, ks_blk, target_dt))
            remaining -= take
        return torch.cat(parts, dim=1).to(target_dev, dtype=target_dt)

    def reconstruct_chunk_kv(
        self,
        chunk_id: str,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Reconstructs full (num_layers, num_kv_heads, L_c, head_dim) K and V tensors from physical blocks."""
        if chunk_id not in self.canonical_registry:
            return None
        phys_ids = self.canonical_registry[chunk_id]
        length = self.canonical_lengths[chunk_id]
        target_dev = torch.device(device) if device is not None else self.device
        target_dt = dtype or self.dtype

        k_parts, v_parts = [], []
        remaining = length
        for pid in phys_ids:
            take = min(remaining, self.block_size)
            k_blk = self.k_pool[pid, :, :, :take, :]
            v_blk = self.v_pool[pid, :, :, :take, :]
            ks_blk = self.k_scale_pool[pid, :, :, :take, :] if self.k_scale_pool is not None else None
            vs_blk = self.v_scale_pool[pid, :, :, :take, :] if self.v_scale_pool is not None else None
            k_parts.append(self._dequantize_k(k_blk, ks_blk, target_dt))
            v_parts.append(self._dequantize_v(v_blk, vs_blk, target_dt))
            remaining -= take
        return (
            torch.cat(k_parts, dim=2).to(target_dev, dtype=target_dt),
            torch.cat(v_parts, dim=2).to(target_dev, dtype=target_dt),
        )

    def extract_chunk_quantized_tensors(self, chunk_id: str) -> Optional[Dict[str, torch.Tensor]]:
        """Extracts raw (possibly quantized) packed blocks + scales for fast NVMe spilling."""
        if chunk_id not in self.canonical_registry:
            return None
        phys_ids = self.canonical_registry[chunk_id]
        length = self.canonical_lengths[chunk_id]
        k_parts, v_parts, ks_parts, vs_parts = [], [], [], []
        remaining = length
        for pid in phys_ids:
            take = min(remaining, self.block_size)
            k_parts.append(self.k_pool[pid, :, :, :take, :].detach().cpu())
            v_parts.append(self.v_pool[pid, :, :, :take, :].detach().cpu())
            if self.k_scale_pool is not None:
                ks_parts.append(self.k_scale_pool[pid, :, :, :take, :].detach().cpu())
                vs_parts.append(self.v_scale_pool[pid, :, :, :take, :].detach().cpu())
            remaining -= take
        out: Dict[str, torch.Tensor] = {
            "k_stored": torch.cat(k_parts, dim=2).contiguous(),
            "v_stored": torch.cat(v_parts, dim=2).contiguous(),
        }
        if ks_parts:
            out["k_scales"] = torch.cat(ks_parts, dim=2).contiguous()
            out["v_scales"] = torch.cat(vs_parts, dim=2).contiguous()
        return out

    def _capture_chunk_spill_meta(self, chunk: CanonicalChunk) -> Dict[str, Any]:
        """Snapshots compact CPU companion tensors so lazy eviction spills stay 100% lossless."""
        meta_rec: Dict[str, Any] = {
            "token_ids": chunk.token_ids.detach().cpu().to(torch.int64).contiguous(),
            "canonical_positions": chunk.canonical_positions.detach().cpu().to(torch.int64).contiguous(),
        }
        try:
            lse_l1 = chunk.get_layer1_lse(device=torch.device("cpu"))
            if lse_l1 is not None:
                meta_rec["lse_layer1"] = lse_l1.detach().cpu().to(torch.float32).contiguous()
        except Exception:
            pass
        if chunk.q_probe is not None:
            meta_rec["q_probe"] = chunk.q_probe.detach().cpu().contiguous()
        if isinstance(chunk.metadata, dict):
            user_meta = {
                str(k): str(v)
                for k, v in chunk.metadata.items()
                if not str(k).startswith("_")
            }
            if user_meta:
                meta_rec["user_metadata"] = user_meta
        return meta_rec

    def register_canonical_chunk(
        self,
        chunk: CanonicalChunk,
        protected_chunks: Optional[Set[str]] = None,
    ) -> List[int]:
        """Loads a CanonicalChunk into read-only physical pool blocks.

        Deduplicates via SHA256: if already cached, increments ref count and touches LRU.
        """
        if chunk.chunk_id in self.canonical_registry:
            self.touch(chunk.chunk_id)
            if chunk.chunk_id not in self.canonical_chunk_meta:
                self.canonical_chunk_meta[chunk.chunk_id] = self._capture_chunk_spill_meta(chunk)
            block_ids = self.canonical_registry[chunk.chunk_id]
            for b_id in block_ids:
                self.physical_metadata[b_id].ref_count += 1
            return block_ids

        length = chunk.length
        num_blocks = (length + self.block_size - 1) // self.block_size
        allocated_blocks: List[int] = []

        # Fast path: if chunk carries pre-quantized tensors matching our quantization mode
        preq = chunk.metadata.get("_prequantized") if isinstance(chunk.metadata, dict) else None
        if preq is not None and preq.get("quantization") == self.quantization:
            k_storage = preq["k_stored"].to(self.device)
            v_storage = preq["v_stored"].to(self.device)
            k_scale = preq.get("k_scales").to(self.device) if preq.get("k_scales") is not None else None
            v_scale = preq.get("v_scales").to(self.device) if preq.get("v_scales") is not None else None
        else:
            raw_k = chunk.k_cache
            raw_v = chunk.v_cache
            if raw_k is None or raw_v is None:
                raise ValueError(f"Cannot register chunk {chunk.chunk_id}: no KV tensors available")
            k_cache = raw_k.to(self.device, dtype=self.dtype)
            v_cache = raw_v.to(self.device, dtype=self.dtype)
            k_storage, v_storage, k_scale, v_scale = self._quantize_kv(k_cache, v_cache)

        try:
            for b_idx in range(num_blocks):
                start = b_idx * self.block_size
                end = min(start + self.block_size, length)
                block_len = end - start

                phys_id = self.allocate_block(
                    is_canonical=True,
                    chunk_id=chunk.chunk_id,
                    protected_chunks=protected_chunks,
                )
                allocated_blocks.append(phys_id)

                self.k_pool[phys_id, :, :, :block_len, :] = k_storage[:, :, start:end, :]
                self.v_pool[phys_id, :, :, :block_len, :] = v_storage[:, :, start:end, :]

                if self.k_scale_pool is not None and k_scale is not None and v_scale is not None:
                    self.k_scale_pool[phys_id, :, :, :block_len, :] = k_scale[:, :, start:end, :].to(self.k_scale_pool.dtype)
                    self.v_scale_pool[phys_id, :, :, :block_len, :] = v_scale[:, :, start:end, :].to(self.v_scale_pool.dtype)
        except Exception:
            for pid in allocated_blocks:
                self.free_block(pid)
            raise

        self.canonical_registry[chunk.chunk_id] = allocated_blocks
        self.canonical_lengths[chunk.chunk_id] = length
        self.canonical_lru[chunk.chunk_id] = time.time()
        self.canonical_chunk_meta[chunk.chunk_id] = self._capture_chunk_spill_meta(chunk)
        return allocated_blocks

    def assemble_dag_sequence(
        self,
        seq_id: str,
        chunk_sequence: List[Tuple[CanonicalChunk, int]],  # List of (chunk, global_start_pos)
        sink_offset: int = 4,
    ) -> OffsetBlockTable:
        """Constructs an OffsetBlockTable for a stitched sequence of chunks.

        For each chunk c starting at global position G_c:
        Its tokens sit at canonical positions p in [sink_offset, ..., L_c + sink_offset - 1].
        Therefore, delta = G_c - sink_offset.
        """
        table = OffsetBlockTable(seq_id=seq_id, block_size=self.block_size)
        protected = {chunk.chunk_id for chunk, _ in chunk_sequence}

        for chunk, global_start in chunk_sequence:
            delta = global_start - sink_offset
            phys_blocks = self.register_canonical_chunk(chunk, protected_chunks=protected)
            self.touch(chunk.chunk_id)

            remaining = chunk.length
            for p_id in phys_blocks:
                v_tokens = min(remaining, self.block_size)
                table.append_block(
                    physical_idx=p_id,
                    delta=delta,
                    is_cow_shadow=False,
                    valid_tokens=v_tokens,
                )
                remaining -= v_tokens

        return table

    def create_cow_shadow_block(self, table: OffsetBlockTable, logical_idx: int) -> int:
        """Creates a private Copy-on-Write shadow block for a bridge repair.

        Replaces the logical table entry with the new shadow block, leaving the
        original canonical physical block intact and unmodified in memory.
        """
        log_block = table.blocks[logical_idx]
        old_phys_id = log_block.physical_idx

        if log_block.is_cow_shadow and self.physical_metadata[old_phys_id].ref_count <= 1:
            return old_phys_id

        new_phys_id = self.allocate_block(is_canonical=False, chunk_id=None)

        self.k_pool[new_phys_id].copy_(self.k_pool[old_phys_id])
        self.v_pool[new_phys_id].copy_(self.v_pool[old_phys_id])

        if self.k_scale_pool is not None and self.v_scale_pool is not None:
            self.k_scale_pool[new_phys_id].copy_(self.k_scale_pool[old_phys_id])
            self.v_scale_pool[new_phys_id].copy_(self.v_scale_pool[old_phys_id])

        self.free_block(old_phys_id)

        log_block.physical_idx = new_phys_id
        log_block.is_cow_shadow = True
        return new_phys_id

    def create_cow_shadow_blocks_batch(
        self, table: OffsetBlockTable, logical_indices: List[int]
    ) -> List[int]:
        """Batched CoW shadow block materialization using a single vectorized pool copy."""
        need_alloc: Dict[int, Tuple[int, int]] = {}
        for l_idx in logical_indices:
            if l_idx in need_alloc:
                continue
            log_block = table.blocks[l_idx]
            old_pid = log_block.physical_idx
            if log_block.is_cow_shadow and self.physical_metadata[old_pid].ref_count <= 1:
                continue
            new_pid = self.allocate_block(is_canonical=False, chunk_id=None)
            need_alloc[l_idx] = (old_pid, new_pid)

        if need_alloc:
            old_ids = [pair[0] for pair in need_alloc.values()]
            new_ids = [pair[1] for pair in need_alloc.values()]
            pool_dev = self.k_pool.device
            old_t = torch.tensor(old_ids, dtype=torch.long, device=pool_dev)
            new_t = torch.tensor(new_ids, dtype=torch.long, device=pool_dev)
            self.k_pool[new_t] = self.k_pool[old_t]
            self.v_pool[new_t] = self.v_pool[old_t]
            if self.k_scale_pool is not None and self.v_scale_pool is not None:
                self.k_scale_pool[new_t] = self.k_scale_pool[old_t]
                self.v_scale_pool[new_t] = self.v_scale_pool[old_t]

            for l_idx, (old_pid, new_pid) in need_alloc.items():
                self.free_block(old_pid)
                table.blocks[l_idx].physical_idx = new_pid
                table.blocks[l_idx].is_cow_shadow = True

        return [table.blocks[l_idx].physical_idx for l_idx in logical_indices]

    def free_sequence(self, table: OffsetBlockTable):
        """Releases all logical block references held by a completed sequence table."""
        for log_block in table.blocks:
            self.free_block(log_block.physical_idx)
        table.blocks.clear()
