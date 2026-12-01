"""vLLM Integration Plugin, Attention Adapter & KVConnector for DAG-KV (v0.4.0).

Provides three interoperable layers for integrating DAG-KV into vLLM engines:
1. `DAGKVvLLMBlockManagerPlugin`: Content-SHA256 canonical block registry with
   proper reference counting, LRU eviction, CoW shadow tracking, and Adjoint RoPE
   offset table tensor construction.
2. `DAGKVvLLMAttentionAdapter`: Bridges vLLM paged KV cache tensors directly to
   DAG-KV's fused Triton `adjoint_paged_attention` & `adjoint_prefill_attention`.
3. `DAGKVvLLMKVConnector`: Implements the vLLM v1 `KVConnectorBase_V1` lifecycle
   (`get_num_new_matched_tokens`, `update_state_after_alloc`, `start_load_kv`,
   `wait_for_layer_load`, `save_kv_layer`) backed by `DiskKVCache` for
   permutation-invariant chunk reuse across vLLM workers.
"""

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import time
from typing import Any, Dict, List, Optional, Tuple
import torch

from dag_kv.kernels.dispatch import adjoint_paged_attention, adjoint_prefill_attention
from dag_kv.persistence.disk_cache import DiskKVCache


@dataclass
class VLLMBlockMapping:
    """Represents a mapped vLLM physical block with RoPE delta offset."""
    logical_block_id: int
    physical_block_id: int
    delta: int
    valid_tokens: int
    is_cow_shadow: bool = False


class DAGKVvLLMBlockManagerPlugin:
    """vLLM BlockManager extension for permutation-invariant KV cache sharing."""

    def __init__(self, block_size: int = 16, bridge_top_k: float = 0.04):
        self.block_size = block_size
        self.bridge_top_k = bridge_top_k

        # Content SHA256 -> List[physical_block_id]
        self.canonical_blocks: Dict[str, List[int]] = {}
        self.canonical_lengths: Dict[str, int] = {}
        self.canonical_lru: OrderedDict[str, float] = OrderedDict()
        # Physical block ref counts (1 for canonical ownership + 1 per active sequence)
        self.block_ref_counts: Dict[int, int] = {}
        # Active sequence block tables: seq_id -> List[VLLMBlockMapping]
        self.sequence_tables: Dict[str, List[VLLMBlockMapping]] = {}

    @staticmethod
    def hash_tokens(token_ids: List[int]) -> str:
        """Computes SHA-256 for a sequence of token IDs."""
        data = torch.tensor(token_ids, dtype=torch.int64).numpy().tobytes()
        return hashlib.sha256(data).hexdigest()

    def lookup_canonical_blocks(self, chunk_hash: str) -> Optional[List[int]]:
        """Returns physical block IDs if chunk is already cached in vLLM pool."""
        blocks = self.canonical_blocks.get(chunk_hash, None)
        if blocks is not None and chunk_hash in self.canonical_lru:
            self.canonical_lru.move_to_end(chunk_hash)
        return blocks

    def register_chunk(
        self,
        chunk_hash: str,
        physical_block_ids: List[int],
        num_tokens: Optional[int] = None,
    ) -> None:
        """Registers newly computed physical blocks under content SHA256."""
        if chunk_hash in self.canonical_blocks:
            self.canonical_lru.move_to_end(chunk_hash)
            return
        self.canonical_blocks[chunk_hash] = list(physical_block_ids)
        self.canonical_lengths[chunk_hash] = (
            num_tokens if num_tokens is not None else len(physical_block_ids) * self.block_size
        )
        self.canonical_lru[chunk_hash] = time.time()
        for b_id in physical_block_ids:
            self.block_ref_counts[b_id] = self.block_ref_counts.get(b_id, 0) + 1

    def assemble_sequence_mapping(
        self,
        seq_id: str,
        chunk_hashes_and_lengths: List[Tuple[str, int]],
        global_start_offset: int = 4,
        sink_offset: int = 4,
    ) -> List[VLLMBlockMapping]:
        """Constructs an offset-aware block table and increments physical ref counts."""
        mappings: List[VLLMBlockMapping] = []
        current_global_pos = global_start_offset
        logical_id = 0

        for chunk_hash, length in chunk_hashes_and_lengths:
            delta = current_global_pos - sink_offset
            phys_blocks = self.lookup_canonical_blocks(chunk_hash) or []
            remaining = length

            for p_id in phys_blocks:
                v_tokens = min(remaining, self.block_size)
                self.block_ref_counts[p_id] = self.block_ref_counts.get(p_id, 0) + 1
                mappings.append(
                    VLLMBlockMapping(
                        logical_block_id=logical_id,
                        physical_block_id=p_id,
                        delta=delta,
                        valid_tokens=v_tokens,
                        is_cow_shadow=False,
                    )
                )
                logical_id += 1
                remaining -= v_tokens

            current_global_pos += length

        self.sequence_tables[seq_id] = mappings
        return mappings

    def mark_cow_shadow(
        self, seq_id: str, logical_block_id: int, new_physical_block_id: int
    ) -> Optional[int]:
        """Replaces a shared canonical block with a request-private CoW shadow block."""
        mappings = self.sequence_tables.get(seq_id)
        if not mappings or logical_block_id >= len(mappings):
            return None
        m = mappings[logical_block_id]
        old_pid = m.physical_block_id
        if old_pid in self.block_ref_counts:
            self.block_ref_counts[old_pid] = max(0, self.block_ref_counts[old_pid] - 1)
        self.block_ref_counts[new_physical_block_id] = self.block_ref_counts.get(new_physical_block_id, 0) + 1
        m.physical_block_id = new_physical_block_id
        m.is_cow_shadow = True
        return old_pid

    def release_sequence(self, seq_id: str) -> List[int]:
        """Releases sequence mappings, decrements physical ref counts, and returns freed block IDs."""
        mappings = self.sequence_tables.pop(seq_id, None)
        if not mappings:
            return []
        freed_blocks: List[int] = []
        for m in mappings:
            pid = m.physical_block_id
            if pid in self.block_ref_counts:
                self.block_ref_counts[pid] = max(0, self.block_ref_counts[pid] - 1)
                if self.block_ref_counts[pid] == 0:
                    freed_blocks.append(pid)
                    del self.block_ref_counts[pid]
        return freed_blocks

    def evict_lru_chunk(self) -> Optional[Tuple[str, List[int]]]:
        """Evicts the coldest unreferenced canonical chunk (all block ref_counts == 1)."""
        for c_hash in list(self.canonical_lru.keys()):
            phys_ids = self.canonical_blocks.get(c_hash, [])
            if all(self.block_ref_counts.get(pid, 0) <= 1 for pid in phys_ids):
                self.canonical_blocks.pop(c_hash, None)
                self.canonical_lengths.pop(c_hash, None)
                self.canonical_lru.pop(c_hash, None)
                for pid in phys_ids:
                    self.block_ref_counts.pop(pid, None)
                return c_hash, phys_ids
        return None

    def build_attention_tensors(
        self,
        seq_ids: List[str],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Packs per-sequence VLLMBlockMappings into padded GPU attention tensors."""
        tables = [self.sequence_tables[sid] for sid in seq_ids]
        bsz = len(tables)
        max_blks = max((len(t) for t in tables), default=1)
        bt = torch.zeros((bsz, max_blks), dtype=torch.int32, device=device)
        ot = torch.zeros((bsz, max_blks), dtype=torch.int32, device=device)
        bs = torch.zeros((bsz, max_blks), dtype=torch.int32, device=device)
        vl = torch.zeros((bsz, max_blks), dtype=torch.int32, device=device)
        sl = torch.zeros((bsz,), dtype=torch.int32, device=device)

        for i, mappings in enumerate(tables):
            cum = 0
            for j, m in enumerate(mappings):
                bt[i, j] = m.physical_block_id
                ot[i, j] = m.delta
                bs[i, j] = cum
                vl[i, j] = m.valid_tokens
                cum += m.valid_tokens
            sl[i] = cum
        return bt, ot, bs, vl, sl


class DAGKVvLLMAttentionAdapter:
    """Drop-in vLLM Attention Backend adapter forwarding paged KV pools to Adjoint RoPE kernels."""

    def __init__(
        self,
        plugin: DAGKVvLLMBlockManagerPlugin,
        rope_base: float = 1000000.0,
        sm_scale: Optional[float] = None,
        attn_logit_softcapping: float = 0.0,
        sliding_window: int = 0,
        inv_freq: Optional[torch.Tensor] = None,
    ):
        self.plugin = plugin
        self.rope_base = rope_base
        self.sm_scale = sm_scale
        self.attn_logit_softcapping = attn_logit_softcapping
        self.sliding_window = sliding_window
        self.inv_freq = inv_freq

    @staticmethod
    def _normalize_vllm_kv_layout(
        kv_cache: torch.Tensor, num_kv_heads: int, block_size: int
    ) -> torch.Tensor:
        """Accepts either DAG-KV (B, KVH, BS, D) or vLLM (B, BS, KVH, D) layout."""
        if kv_cache.shape[1] == num_kv_heads and kv_cache.shape[2] == block_size:
            return kv_cache
        if kv_cache.shape[1] == block_size and kv_cache.shape[2] == num_kv_heads:
            return kv_cache.transpose(1, 2)
        return kv_cache

    def forward_decode(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        seq_ids: List[str],
        num_kv_heads: Optional[int] = None,
        k_scales: Optional[torch.Tensor] = None,
        v_scales: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Runs fused Adjoint PagedAttention decode for a batch of vLLM sequences."""
        bs = self.plugin.block_size
        kvh = num_kv_heads or k_cache.shape[1]
        k_norm = self._normalize_vllm_kv_layout(k_cache, kvh, bs)
        v_norm = self._normalize_vllm_kv_layout(v_cache, kvh, bs)
        bt, ot, bstart, vl, sl = self.plugin.build_attention_tensors(seq_ids, device=q.device)
        return adjoint_paged_attention(
            q=q, k_pool=k_norm, v_pool=v_norm,
            block_tables=bt, offset_tables=ot, seq_lens=sl,
            sm_scale=self.sm_scale, base=self.rope_base,
            block_start_tables=bstart, valid_lens_tables=vl,
            k_scales=k_scales, v_scales=v_scales,
            attn_logit_softcapping=self.attn_logit_softcapping,
            sliding_window=self.sliding_window, inv_freq=self.inv_freq,
        )

    def forward_prefill(
        self,
        q: torch.Tensor,
        q_positions: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        seq_ids: List[str],
        num_kv_heads: Optional[int] = None,
        k_scales: Optional[torch.Tensor] = None,
        v_scales: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Runs tiled Batched Adjoint Prefill for multi-token vLLM suffixes."""
        bs = self.plugin.block_size
        kvh = num_kv_heads or k_cache.shape[1]
        k_norm = self._normalize_vllm_kv_layout(k_cache, kvh, bs)
        v_norm = self._normalize_vllm_kv_layout(v_cache, kvh, bs)
        bt, ot, bstart, vl, _ = self.plugin.build_attention_tensors(seq_ids, device=q.device)
        return adjoint_prefill_attention(
            q=q, q_positions=q_positions, k_pool=k_norm, v_pool=v_norm,
            block_tables=bt, offset_tables=ot, sm_scale=self.sm_scale,
            base=self.rope_base, block_start_tables=bstart, valid_lens_tables=vl,
            k_scales=k_scales, v_scales=v_scales,
            attn_logit_softcapping=self.attn_logit_softcapping,
            sliding_window=self.sliding_window, inv_freq=self.inv_freq,
        )


class DAGKVvLLMKVConnector:
    """vLLM v1 KVConnectorBase_V1-compatible connector for permutation-invariant chunk caching.

    Allows vLLM workers to query, load, and persist position-decoupled canonical chunks
    across requests regardless of document/file ordering.
    """

    def __init__(
        self,
        plugin: Optional[DAGKVvLLMBlockManagerPlugin] = None,
        disk_cache: Optional[DiskKVCache] = None,
        block_size: int = 16,
    ):
        self.plugin = plugin or DAGKVvLLMBlockManagerPlugin(block_size=block_size)
        self.disk_cache = disk_cache
        self._pending_loads: Dict[str, List[Tuple[str, List[int]]]] = {}

    def get_num_new_matched_tokens(
        self,
        chunk_token_lists: List[List[int]],
    ) -> Tuple[int, List[Tuple[str, bool]]]:
        """Reports how many prompt tokens hit canonical RAM or NVMe DAG-KV storage."""
        matched_tokens = 0
        hits: List[Tuple[str, bool]] = []
        for toks in chunk_token_lists:
            chash = self.plugin.hash_tokens(toks)
            in_ram = self.plugin.lookup_canonical_blocks(chash) is not None
            in_disk = (not in_ram) and (self.disk_cache is not None and self.disk_cache.has_chunk(chash))
            hit = in_ram or in_disk
            if hit:
                matched_tokens += len(toks)
            hits.append((chash, hit))
        return matched_tokens, hits

    def update_state_after_alloc(
        self,
        req_id: str,
        chunk_hashes_and_blocks: List[Tuple[str, List[int]]],
    ) -> None:
        """Records target vLLM physical block IDs allocated to receive loaded canonical chunks."""
        self._pending_loads[req_id] = list(chunk_hashes_and_blocks)

    def start_load_kv(
        self,
        req_id: str,
        kv_caches_by_layer: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> int:
        """Loads canonical chunks from NVMe DiskKVCache directly into vLLM's per-layer KV tensors."""
        pending = self._pending_loads.pop(req_id, [])
        if not pending or self.disk_cache is None:
            return 0
        loaded_chunks = 0
        bs = self.plugin.block_size
        for chash, target_block_ids in pending:
            if not self.disk_cache.has_chunk(chash):
                continue
            target_dev = kv_caches_by_layer[0][0].device
            target_dt = kv_caches_by_layer[0][0].dtype
            chunk = self.disk_cache.load_chunk(chash, device=target_dev, dtype=target_dt)
            if chunk is None or chunk.k_cache is None or chunk.v_cache is None:
                continue
            for l_idx, (k_layer, v_layer) in enumerate(kv_caches_by_layer):
                rem = chunk.length
                for b_i, pid in enumerate(target_block_ids):
                    take = min(rem, bs)
                    if take <= 0:
                        break
                    st = b_i * bs
                    k_layer[pid, :, :take, :] = chunk.k_cache[l_idx, :, st : st + take, :]
                    v_layer[pid, :, :take, :] = chunk.v_cache[l_idx, :, st : st + take, :]
                    rem -= take
            self.plugin.register_chunk(chash, target_block_ids, num_tokens=chunk.length)
            loaded_chunks += 1
        return loaded_chunks

    def save_kv_layer(
        self,
        chunk_hash: str,
        token_ids: List[int],
        physical_block_ids: List[int],
        kv_caches_by_layer: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Registers vLLM physical blocks canonically and optionally persists to DiskKVCache."""
        self.plugin.register_chunk(chunk_hash, physical_block_ids, num_tokens=len(token_ids))
        if self.disk_cache is not None and not self.disk_cache.has_chunk(chunk_hash):
            from dag_kv.core.sink_canonicalizer import CanonicalChunk
            bs = self.plugin.block_size
            length = len(token_ids)
            k_layers, v_layers = [], []
            for k_l, v_l in kv_caches_by_layer:
                kp, vp = [], []
                rem = length
                for pid in physical_block_ids:
                    take = min(rem, bs)
                    if take <= 0:
                        break
                    kp.append(k_l[pid, :, :take, :].detach().cpu())
                    vp.append(v_l[pid, :, :take, :].detach().cpu())
                    rem -= take
                k_layers.append(torch.cat(kp, dim=1))
                v_layers.append(torch.cat(vp, dim=1))
            chunk = CanonicalChunk(
                chunk_id=chunk_hash,
                token_ids=torch.tensor(token_ids, dtype=torch.int64),
                k_cache=torch.stack(k_layers, dim=0),
                v_cache=torch.stack(v_layers, dim=0),
                lse_local=torch.zeros((1, length), dtype=torch.float32),
                canonical_positions=torch.arange(4, 4 + length, dtype=torch.long),
                length=length,
            )
            self.disk_cache.save_chunk(chunk)
