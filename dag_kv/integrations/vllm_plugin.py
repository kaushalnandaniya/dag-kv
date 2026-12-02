"""Zero-Fork vLLM Plugin Entry Point (`vllm.general_plugins`).

Registered in `pyproject.toml` under `[project.entry-points."vllm.general_plugins"]`:
    dag_kv = "dag_kv.integrations.vllm_plugin:register"

When vLLM initializes, `vllm.plugins.load_general_plugins()` automatically calls
`register()`, wiring `DAGKVConnector` into:
- **vLLM v1** (`KVConnectorFactory.register_connector` when present), and
- **vLLM v0 (`0.6.x`)** (`KVConnectorFactory.create_connector` idempotent hook).

Users can launch vLLM with:
    vllm serve Qwen/Qwen2.5-7B-Instruct \
      --kv-transfer-config '{"kv_connector":"DAGKVConnector","kv_role":"kv_both"}'
"""

from dataclasses import dataclass
import logging
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import torch

from dag_kv.integrations.vllm import DAGKVvLLMBlockManagerPlugin, DAGKVvLLMKVConnector
from dag_kv.kernels.dispatch import adjoint_paged_attention, adjoint_prefill_attention
from dag_kv.persistence.disk_cache import DiskKVCache

logger = logging.getLogger("dag_kv.vllm_plugin")

_PLUGIN_REGISTERED = False


def _resolve_vllm_kv_base():
    """Returns vLLM's KVConnectorBase_V1 (vLLM >= 0.8 / 0.34+) or KVConnectorBase (v0), else object."""
    for mod_path, cls_name in (
        ("vllm.distributed.kv_transfer.kv_connector.v1.base", "KVConnectorBase_V1"),
        ("vllm.distributed.kv_transfer.kv_connector.base", "KVConnectorBase"),
    ):
        try:
            mod = __import__(mod_path, fromlist=[cls_name])
            cls = getattr(mod, cls_name, None)
            if cls is not None:
                return cls
        except Exception:
            continue
    return object


def _resolve_vllm_kv_metadata_base():
    """Returns vLLM v1's KVConnectorMetadata base class when installed, else object."""
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
        return KVConnectorMetadata
    except Exception:
        return object


_VLLMBase = _resolve_vllm_kv_base()
_VLLMKVMetaBase = _resolve_vllm_kv_metadata_base()


@dataclass
class DAGKVConnectorMetadata(_VLLMKVMetaBase):  # type: ignore[misc]
    """vLLM v1 KVConnectorMetadata payload carrying per-request canonical chunk bindings."""

    requests_to_load: Dict[str, List[Tuple[str, List[int]]]] = None  # type: ignore[assignment]
    requests_to_save: Dict[str, Tuple[str, List[int], List[int]]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.requests_to_load is None:
            self.requests_to_load = {}
        if self.requests_to_save is None:
            self.requests_to_save = {}


class DAGKVvLLMConnector(_VLLMBase):  # type: ignore[misc]
    """Production vLLM KVConnector backed by DAG-KV canonical chunk storage.

    Implements BOTH:
    - **vLLM v1 (`0.8+` / `0.34.0` `KVConnectorBase_V1`)** full 7-method lifecycle:
      `get_num_new_matched_tokens`, `update_state_after_alloc`, `build_connector_meta`,
      `start_load_kv`, `wait_for_layer_load`, `save_kv_layer`, `wait_for_save`.
    - **vLLM v0 (`0.6.x` `KVConnectorBase`)** interface:
      `send_kv_caches_and_hidden_states`, `recv_kv_caches_and_hidden_states`, `close`.
    """

    def __init__(
        self,
        rank: Any = 0,
        local_rank: Any = 0,
        config: Optional[Any] = None,
        cache_dir: Optional[str] = None,
        block_size: int = 16,
        remote_store: Optional[Any] = None,
        vllm_config: Optional[Any] = None,
        role: Optional[Any] = None,
        kv_cache_config: Optional[Any] = None,
    ):
        # Detect vLLM v1 constructor signature: (vllm_config, role, kv_cache_config=None)
        if vllm_config is not None:
            config = vllm_config
            resolved_role = role
            resolved_kv_cfg = kv_cache_config
            rank = 0
            local_rank = 0
        elif not isinstance(rank, int) and rank is not None:
            # Positional v1 invocation: DAGKVvLLMConnector(vllm_config, role, kv_cache_config)
            config = rank
            resolved_role = local_rank if not isinstance(local_rank, int) else role
            resolved_kv_cfg = kv_cache_config
            rank = 0
            local_rank = 0
        else:
            resolved_role = role
            resolved_kv_cfg = kv_cache_config

        self.rank = int(rank) if isinstance(rank, int) else 0
        self.local_rank = int(local_rank) if isinstance(local_rank, int) else 0
        self.vllm_config = config
        self._vllm_config = config
        self._role = resolved_role
        self._kv_cache_config = resolved_kv_cfg
        self._connector_metadata: Optional[DAGKVConnectorMetadata] = None
        self._pending_v1_loads: Dict[str, List[Tuple[str, List[int]]]] = {}
        self._pending_v1_saves: Dict[str, Tuple[str, List[int], List[int]]] = {}
        self._loaded_layers: Dict[str, bool] = {}

        extra = {}
        if config is not None:
            kvt = getattr(config, "kv_transfer_config", None)
            if kvt is not None:
                extra = getattr(kvt, "kv_connector_extra_config", None) or {}
            cache_cfg = getattr(config, "cache_config", None)
            if cache_cfg is not None and getattr(cache_cfg, "block_size", None):
                block_size = int(cache_cfg.block_size)

        resolved_dir = (
            cache_dir
            or extra.get("cache_dir")
            or os.environ.get("DAG_KV_CACHE_DIR")
            or os.path.join(tempfile.gettempdir(), "dag_kv_vllm_cache")
        )
        model_ns = "vllm_default"
        if config is not None:
            mcfg = getattr(config, "model_config", None)
            if mcfg is not None and getattr(mcfg, "model", None):
                model_ns = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(mcfg.model))

        if remote_store is None and (extra.get("remote_url") or os.environ.get("DAG_KV_REMOTE_URL")):
            from dag_kv.persistence.remote_store import SharedHTTPKVStore
            remote_store = SharedHTTPKVStore(
                base_url=extra.get("remote_url") or os.environ["DAG_KV_REMOTE_URL"],
                namespace=model_ns,
            )

        self.block_size = int(block_size)
        self.plugin = DAGKVvLLMBlockManagerPlugin(block_size=self.block_size)
        disk_kwargs = {"cache_dir": resolved_dir, "namespace": model_ns}
        if remote_store is not None:
            disk_kwargs["remote_store"] = remote_store
        self.disk_cache = DiskKVCache(**disk_kwargs)
        self.v1_connector = DAGKVvLLMKVConnector(
            plugin=self.plugin,
            disk_cache=self.disk_cache,
            block_size=self.block_size,
        )
        self._closed = False

    # --- vLLM v1 (`KVConnectorBase_V1`, 0.8+ / 0.34.0) full 7-method lifecycle ---

    def _split_tokens_into_chunks(self, token_ids: List[int]) -> List[List[int]]:
        """Partitions a flat request token list into canonical block-aligned chunks."""
        if not token_ids:
            return []
        # Match whole prompt first if directly cached as a single canonical chunk
        full_hash = self.plugin.hash_tokens(token_ids)
        if self.disk_cache.has_chunk(full_hash):
            return [token_ids]
        # Otherwise scan block-aligned segments
        bs = self.block_size
        return [token_ids[i : i + bs] for i in range(0, len(token_ids), bs)]

    def get_num_new_matched_tokens(
        self,
        request_or_chunks: Any = None,
        num_computed_tokens: Optional[int] = None,
        *,
        request: Optional[Any] = None,
        chunk_token_lists: Optional[List[List[int]]] = None,
    ):
        """Dual-mode matched-token lookup.

        - Legacy DAG-KV signature: `get_num_new_matched_tokens(chunk_token_lists: List[List[int]])`
        - vLLM v1 `KVConnectorBase_V1`: `get_num_new_matched_tokens(request, num_computed_tokens) -> (int, bool)`
        """
        if chunk_token_lists is not None:
            return self.v1_connector.get_num_new_matched_tokens(chunk_token_lists)
        if request is not None:
            request_or_chunks = request
        if isinstance(request_or_chunks, list) and num_computed_tokens is None:
            return self.v1_connector.get_num_new_matched_tokens(request_or_chunks)

        toks = (
            getattr(request_or_chunks, "all_token_ids", None)
            or getattr(request_or_chunks, "prompt_token_ids", None)
            or []
        )
        tok_list = list(toks)
        computed = int(num_computed_tokens or 0)
        remaining = tok_list[computed:]
        if not remaining:
            return 0, False
        chunks = self._split_tokens_into_chunks(remaining)
        matched, _ = self.v1_connector.get_num_new_matched_tokens(chunks)
        return int(matched), False

    def update_state_after_alloc(
        self,
        req_or_id: Any = None,
        blocks_or_pairs: Any = None,
        num_external_tokens: Optional[int] = None,
        *,
        request: Optional[Any] = None,
        blocks: Optional[Any] = None,
        req_id: Optional[str] = None,
        chunk_hashes_and_blocks: Optional[List[Tuple[str, List[int]]]] = None,
    ) -> None:
        """Dual-mode post-allocation state update (legacy tuple list or vLLM v1 `Request` + `KVCacheBlocks`)."""
        if req_id is not None and chunk_hashes_and_blocks is not None:
            self.v1_connector.update_state_after_alloc(req_id, chunk_hashes_and_blocks)
            return
        if request is not None:
            req_or_id = request
        if blocks is not None:
            blocks_or_pairs = blocks
        if isinstance(req_or_id, str) and num_external_tokens is None:
            self.v1_connector.update_state_after_alloc(req_or_id, blocks_or_pairs)
            return

        rid = str(getattr(req_or_id, "request_id", req_or_id))
        toks = list(
            getattr(req_or_id, "all_token_ids", None)
            or getattr(req_or_id, "prompt_token_ids", None)
            or []
        )
        # Extract physical block IDs from vLLM v1 KVCacheBlocks or raw int list
        if hasattr(blocks_or_pairs, "get_block_ids"):
            raw_ids = blocks_or_pairs.get_block_ids()
            phys_ids = list(raw_ids[0]) if raw_ids and isinstance(raw_ids[0], (list, tuple)) else list(raw_ids)
        elif hasattr(blocks_or_pairs, "blocks"):
            b0 = blocks_or_pairs.blocks[0] if blocks_or_pairs.blocks else []
            phys_ids = [int(getattr(b, "block_id", b)) for b in b0]
        else:
            phys_ids = [int(x) for x in (blocks_or_pairs or [])]

        if not toks or not phys_ids:
            return

        ext = int(num_external_tokens or 0)
        full_hash = self.plugin.hash_tokens(toks)
        if ext > 0 and self.disk_cache.has_chunk(full_hash):
            pair = [(full_hash, phys_ids)]
            self._pending_v1_loads[rid] = pair
            self.v1_connector.update_state_after_alloc(rid, pair)
        elif ext > 0:
            chunks = self._split_tokens_into_chunks(toks)
            pairs: List[Tuple[str, List[int]]] = []
            cursor = 0
            for ch in chunks:
                n_blk = max(1, (len(ch) + self.block_size - 1) // self.block_size)
                chash = self.plugin.hash_tokens(ch)
                if self.disk_cache.has_chunk(chash) and cursor + n_blk <= len(phys_ids):
                    pairs.append((chash, phys_ids[cursor : cursor + n_blk]))
                cursor += n_blk
            if pairs:
                self._pending_v1_loads[rid] = pairs
                self.v1_connector.update_state_after_alloc(rid, pairs)
        else:
            self._pending_v1_saves[rid] = (full_hash, toks, phys_ids)

    def build_connector_meta(self, scheduler_output: Any) -> DAGKVConnectorMetadata:
        """vLLM v1 scheduler hook: packages pending loads/saves into `KVConnectorMetadata`."""
        meta = DAGKVConnectorMetadata(
            requests_to_load=dict(self._pending_v1_loads),
            requests_to_save=dict(self._pending_v1_saves),
        )
        self._pending_v1_loads.clear()
        self._pending_v1_saves.clear()
        self._connector_metadata = meta
        return meta

    def bind_connector_metadata(self, connector_metadata: Any) -> None:
        self._connector_metadata = connector_metadata

    def clear_connector_metadata(self) -> None:
        self._connector_metadata = None
        self._loaded_layers.clear()

    def start_load_kv(
        self,
        forward_context_or_req_id: Any = None,
        kv_caches_by_layer: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        *,
        forward_context: Optional[Any] = None,
        req_id: Optional[str] = None,
        **kwargs: Any,
    ):
        """Dual-mode KV loader (legacy `(req_id, kv_caches_by_layer)` or vLLM v1 `(forward_context)`)."""
        if req_id is not None and kv_caches_by_layer is not None:
            return self.v1_connector.start_load_kv(req_id, kv_caches_by_layer)
        if forward_context is not None:
            forward_context_or_req_id = forward_context
        if isinstance(forward_context_or_req_id, str) and kv_caches_by_layer is not None:
            return self.v1_connector.start_load_kv(forward_context_or_req_id, kv_caches_by_layer)

        meta = self._connector_metadata
        if meta is None or not getattr(meta, "requests_to_load", None):
            return 0

        # Extract per-layer KV caches from vLLM v1 ForwardContext.no_compile_layers
        no_compile = getattr(forward_context_or_req_id, "no_compile_layers", None) or {}
        layer_names = list(no_compile.keys())
        layer_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for lname in layer_names:
            attn = no_compile[lname]
            kv_c = getattr(attn, "kv_cache", None)
            if kv_c is None:
                continue
            if isinstance(kv_c, (list, tuple)):
                kv_c = kv_c[0]
            if torch.is_tensor(kv_c) and kv_c.ndim >= 5 and kv_c.shape[0] == 2:
                # View (num_blocks, BS, KVH, D) -> (num_blocks, KVH, BS, D) for DAG-KV block writer
                layer_pairs.append((kv_c[0].transpose(1, 2), kv_c[1].transpose(1, 2)))

        total_loaded = 0
        if layer_pairs:
            for rid, pairs in meta.requests_to_load.items():
                self.v1_connector.update_state_after_alloc(rid, pairs)
                total_loaded += self.v1_connector.start_load_kv(rid, layer_pairs)
        for lname in layer_names:
            self._loaded_layers[lname] = True
        return total_loaded

    def wait_for_layer_load(self, layer_name: str) -> None:
        """vLLM v1 per-layer synchronization barrier (synchronous copy completes in `start_load_kv`)."""
        self._loaded_layers[layer_name] = True

    def save_kv_layer(
        self,
        *args: Any,
        layer_name: Optional[str] = None,
        kv_layer: Optional[torch.Tensor] = None,
        attn_metadata: Optional[Any] = None,
        chunk_hash: Optional[str] = None,
        token_ids: Optional[List[int]] = None,
        physical_block_ids: Optional[List[int]] = None,
        kv_caches_by_layer: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        **kwargs: Any,
    ) -> None:
        """Dual-mode KV saver.

        - Legacy DAG-KV signature: `save_kv_layer(chunk_hash, token_ids, physical_block_ids, kv_caches_by_layer)`
        - vLLM v1 `KVConnectorBase_V1`: `save_kv_layer(layer_name, kv_layer, attn_metadata, **kwargs)`
        """
        if kv_caches_by_layer is not None or len(args) == 4:
            ch = args[0] if len(args) >= 1 else chunk_hash
            toks = args[1] if len(args) >= 2 else token_ids
            pids = args[2] if len(args) >= 3 else physical_block_ids
            caches = args[3] if len(args) >= 4 else kv_caches_by_layer
            assert ch is not None and toks is not None and pids is not None and caches is not None
            self.v1_connector.save_kv_layer(ch, toks, pids, caches)
            return

        lname = args[0] if len(args) >= 1 else layer_name
        kvl = args[1] if len(args) >= 2 else kv_layer
        # vLLM v1 per-layer capture into in-flight layer buffer, flushed in wait_for_save()
        if not hasattr(self, "_v1_layer_buffer"):
            self._v1_layer_buffer: Dict[str, torch.Tensor] = {}
        if lname is not None and torch.is_tensor(kvl):
            self._v1_layer_buffer[str(lname)] = kvl

    def wait_for_save(self) -> None:
        """vLLM v1 hook flushing buffered layer KVs for all pending save requests into DiskKVCache."""
        meta = self._connector_metadata
        buf = getattr(self, "_v1_layer_buffer", None)
        if not meta or not getattr(meta, "requests_to_save", None) or not buf:
            return
        layer_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for lname in sorted(buf.keys()):
            kv_c = buf[lname]
            if kv_c.ndim >= 5 and kv_c.shape[0] == 2:
                layer_pairs.append((kv_c[0].transpose(1, 2), kv_c[1].transpose(1, 2)))
        if layer_pairs:
            for _req_id, (chash, toks, phys_ids) in meta.requests_to_save.items():
                if not self.disk_cache.has_chunk(chash):
                    self.v1_connector.save_kv_layer(chash, toks, phys_ids, layer_pairs)
        buf.clear()

    # --- vLLM v0 (0.6.x) KVConnectorBase interface ---

    @staticmethod
    def _extract_slot_and_tokens(model_input: Any) -> Tuple[Optional[List[int]], Optional[List[int]]]:
        toks = getattr(model_input, "input_tokens", None)
        attn_meta = getattr(model_input, "attn_metadata", None)
        slots = getattr(attn_meta, "slot_mapping", None) if attn_meta is not None else None
        tok_list = toks.detach().cpu().tolist() if torch.is_tensor(toks) else (list(toks) if toks is not None else None)
        slot_list = slots.detach().cpu().tolist() if torch.is_tensor(slots) else (list(slots) if slots is not None else None)
        return tok_list, slot_list

    def send_kv_caches_and_hidden_states(
        self,
        model_executable: torch.nn.Module,
        model_input: Any,
        kv_caches: List[torch.Tensor],
        hidden_or_intermediate_states: Any,
    ) -> None:
        """Persists newly computed KV blocks into DAG-KV's canonical cache by content SHA256."""
        tok_list, slot_list = self._extract_slot_and_tokens(model_input)
        if not tok_list or not slot_list or not kv_caches:
            return

        # Extract per-token K/V from vLLM's unified `(2, num_blocks, block_size, kv_heads, head_dim)` cache
        chash = self.plugin.hash_tokens(tok_list)
        if self.disk_cache.has_chunk(chash):
            return

        valid_pairs = [(i, s) for i, s in enumerate(slot_list) if s >= 0]
        if not valid_pairs:
            return

        k_layers, v_layers = [], []
        for layer_kv in kv_caches:
            # Handle vLLM `(2, num_blocks, block_size, kvh, d)` or tuple `(k, v)`
            if isinstance(layer_kv, (tuple, list)):
                k_buf, v_buf = layer_kv[0], layer_kv[1]
            else:
                k_buf, v_buf = layer_kv[0], layer_kv[1]
            # Flatten `(num_blocks * block_size, ...)` to index directly by slot_mapping
            k_flat = k_buf.reshape(-1, *k_buf.shape[2:])
            v_flat = v_buf.reshape(-1, *v_buf.shape[2:])
            idx_t = torch.tensor([s for _, s in valid_pairs], dtype=torch.long, device=k_flat.device)
            k_toks = k_flat.index_select(0, idx_t)  # (L, KVH, D)
            v_toks = v_flat.index_select(0, idx_t)  # (L, KVH, D)
            k_layers.append(k_toks.transpose(0, 1).contiguous().cpu())  # (KVH, L, D)
            v_layers.append(v_toks.transpose(0, 1).contiguous().cpu())

        from dag_kv.core.sink_canonicalizer import CanonicalChunk
        length = len(valid_pairs)
        chunk = CanonicalChunk(
            chunk_id=chash,
            token_ids=torch.tensor(tok_list[:length], dtype=torch.int64),
            k_cache=torch.stack(k_layers, dim=0),
            v_cache=torch.stack(v_layers, dim=0),
            lse_local=torch.zeros((1, length), dtype=torch.float32),
            canonical_positions=torch.arange(4, 4 + length, dtype=torch.long),
            length=length,
        )
        self.disk_cache.save_chunk(chunk)

    def recv_kv_caches_and_hidden_states(
        self,
        model_executable: torch.nn.Module,
        model_input: Any,
        kv_caches: List[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], bool, Any]:
        """Injects matching canonical KVs from DAG-KV into vLLM's KV cache slots."""
        tok_list, slot_list = self._extract_slot_and_tokens(model_input)
        if not tok_list or not slot_list or not kv_caches:
            return None, False, model_input

        chash = self.plugin.hash_tokens(tok_list)
        if not self.disk_cache.has_chunk(chash):
            return None, False, model_input

        valid_slots = [s for s in slot_list if s >= 0]
        if not valid_slots:
            return None, False, model_input

        first_kv = kv_caches[0][0] if isinstance(kv_caches[0], (tuple, list)) else kv_caches[0][0]
        chunk = self.disk_cache.load_chunk(chash, device=first_kv.device, dtype=first_kv.dtype)
        if chunk is None or chunk.k_cache is None or chunk.v_cache is None:
            return None, False, model_input

        n_copy = min(len(valid_slots), chunk.length)
        idx_t = torch.tensor(valid_slots[:n_copy], dtype=torch.long, device=first_kv.device)
        for l_idx, layer_kv in enumerate(kv_caches):
            k_buf, v_buf = layer_kv[0], layer_kv[1]
            k_flat = k_buf.reshape(-1, *k_buf.shape[2:])
            v_flat = v_buf.reshape(-1, *v_buf.shape[2:])
            k_src = chunk.k_cache[l_idx, :, :n_copy, :].transpose(0, 1).contiguous()
            v_src = chunk.v_cache[l_idx, :, :n_copy, :].transpose(0, 1).contiguous()
            k_flat.index_copy_(0, idx_t, k_src)
            v_flat.index_copy_(0, idx_t, v_src)

        # Return bypass=False so vLLM still produces final hidden states cleanly, or cached KV is pre-populated
        return None, False, model_input

    def close(self) -> None:
        self._closed = True


# ---------------------------------------------------------------------------
# Native vLLM Paged-Attention Adjoint RoPE Backend Hook
# ---------------------------------------------------------------------------

def _resolve_vllm_attn_bases():
    """Returns (AttentionBackend, AttentionImpl) across vLLM v1 (`0.34+`) and v0 (`0.6.x`), else (object, object)."""
    for mod_path in (
        "vllm.v1.attention.backend",
        "vllm.attention.backends.abstract",
    ):
        try:
            mod = __import__(mod_path, fromlist=["AttentionBackend", "AttentionImpl"])
            ab = getattr(mod, "AttentionBackend", None)
            ai = getattr(mod, "AttentionImpl", None)
            if ab is not None and ai is not None:
                return ab, ai
        except Exception:
            continue
    return object, object


_VLLMAttnBackendBase, _VLLMAttnImplBase = _resolve_vllm_attn_bases()


class DAGKVAttentionMetadataBuilder:
    """vLLM v1 `AttentionMetadataBuilder` companion constructing `DAGKVAttentionMetadata`."""

    def __init__(self, kv_cache_spec: Any = None, layer_names: Optional[List[str]] = None, vllm_config: Any = None, device: Any = None):
        self.kv_cache_spec = kv_cache_spec
        self.layer_names = layer_names or []
        self.vllm_config = vllm_config
        self.device = device

    def build(
        self,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        slot_mapping: Optional[torch.Tensor] = None,
        offset_tables: Optional[torch.Tensor] = None,
        block_start_tables: Optional[torch.Tensor] = None,
        valid_lens_tables: Optional[torch.Tensor] = None,
        query_positions: Optional[torch.Tensor] = None,
        rope_base: float = 10000.0,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> "DAGKVAttentionMetadata":
        return DAGKVAttentionMetadata(
            block_tables=block_tables,
            seq_lens=seq_lens,
            slot_mapping=slot_mapping,
            offset_tables=offset_tables,
            block_start_tables=block_start_tables,
            valid_lens_tables=valid_lens_tables,
            query_positions=query_positions,
            rope_base=rope_base,
            inv_freq=inv_freq,
        )


@dataclass
class DAGKVAttentionMetadata:
    """Metadata bridging vLLM paged block tables to DAG-KV Query-Side Adjoint RoPE kernels."""

    block_tables: torch.Tensor                         # (B, max_blocks) int32
    seq_lens: torch.Tensor                             # (B,) int32
    slot_mapping: Optional[torch.Tensor] = None        # (num_tokens,) int64/int32
    offset_tables: Optional[torch.Tensor] = None       # (B, max_blocks) int32 per-block RoPE Delta_b
    block_start_tables: Optional[torch.Tensor] = None  # (B, max_blocks) int32
    valid_lens_tables: Optional[torch.Tensor] = None   # (B, max_blocks) int32
    query_positions: Optional[torch.Tensor] = None     # (B, Q_LEN) int32 for multi-token prefill
    num_prefill_tokens: int = 0
    num_decode_tokens: int = 0
    rope_base: float = 10000.0
    inv_freq: Optional[torch.Tensor] = None


class DAGKVvLLMAttentionImpl(_VLLMAttnImplBase):  # type: ignore[misc]
    """Native vLLM AttentionImpl executing DAG-KV's Triton Adjoint PagedAttention & GQA Prefill.

    Drops directly into vLLM's worker attention layer so permuted canonical KV blocks
    stored in vLLM's standard `(2, num_blocks, block_size, num_kv_heads, head_dim)` pool
    receive exact query-side Adjoint RoPE phase shifts `R(-Delta_b)` in SRAM registers
    without mutating HBM or duplicating KV blocks.
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        scale: float,
        num_kv_heads: Optional[int] = None,
        alibi_slopes: Optional[List[float]] = None,
        sliding_window: Optional[int] = None,
        kv_cache_dtype: str = "auto",
        blocksparse_params: Optional[Dict[str, Any]] = None,
        logits_soft_cap: Optional[float] = None,
        rope_base: float = 10000.0,
        **kwargs: Any,
    ):
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.scale = float(scale)
        self.num_kv_heads = int(num_kv_heads) if num_kv_heads is not None else self.num_heads
        self.alibi_slopes = alibi_slopes
        self.sliding_window = int(sliding_window) if sliding_window else 0
        self.kv_cache_dtype = kv_cache_dtype
        self.logits_soft_cap = float(logits_soft_cap) if logits_soft_cap else 0.0
        self.rope_base = float(rope_base)

    @staticmethod
    def _scatter_kv_to_vllm_cache(
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: Optional[torch.Tensor],
    ) -> None:
        """Scatters `(N, KVH, D)` keys/values into vLLM's `(2, num_blocks, block_size, KVH, D)` cache."""
        if slot_mapping is None or key is None or value is None or key.numel() == 0:
            return
        slots = slot_mapping.reshape(-1).to(dtype=torch.long, device=kv_cache.device)
        valid = slots >= 0
        if not valid.any():
            return
        valid_slots = slots[valid]
        k_flat = kv_cache[0].reshape(-1, kv_cache.shape[-2], kv_cache.shape[-1])
        v_flat = kv_cache[1].reshape(-1, kv_cache.shape[-2], kv_cache.shape[-1])
        k_src = key.reshape(-1, kv_cache.shape[-2], kv_cache.shape[-1])[valid].to(dtype=k_flat.dtype)
        v_src = value.reshape(-1, kv_cache.shape[-2], kv_cache.shape[-1])[valid].to(dtype=v_flat.dtype)
        k_flat.index_copy_(0, valid_slots, k_src)
        v_flat.index_copy_(0, valid_slots, v_src)

    def forward(
        self,
        *args: Any,
        query: Optional[torch.Tensor] = None,
        key: Optional[torch.Tensor] = None,
        value: Optional[torch.Tensor] = None,
        kv_cache: Optional[torch.Tensor] = None,
        attn_metadata: Optional[DAGKVAttentionMetadata] = None,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
        attn_type: str = "decoder",
        output: Optional[torch.Tensor] = None,
        output_scale: Optional[torch.Tensor] = None,
        output_block_scale: Optional[torch.Tensor] = None,
        layer: Optional[Any] = None,
    ) -> torch.Tensor:
        """Executes Adjoint RoPE attention directly over vLLM's paged KV cache tensor.

        Supports BOTH:
        - vLLM v0 signature: `forward(query, key, value, kv_cache, attn_metadata, ...)`
        - vLLM v1 (`0.34+`) signature: `forward(layer, query, key, value, kv_cache, attn_metadata, output, ...)`
        """
        if args:
            # Distinguish vLLM v1 leading `layer` (non-Tensor) from v0 leading `query` (Tensor)
            if not torch.is_tensor(args[0]):
                layer = args[0]
                rest = args[1:]
            else:
                rest = args
            if len(rest) >= 1 and query is None:
                query = rest[0]
            if len(rest) >= 2 and key is None:
                key = rest[1]
            if len(rest) >= 3 and value is None:
                value = rest[2]
            if len(rest) >= 4 and kv_cache is None:
                kv_cache = rest[3]
            if len(rest) >= 5 and attn_metadata is None:
                attn_metadata = rest[4]
            if len(rest) >= 6 and output is None and torch.is_tensor(rest[5]):
                output = rest[5]

        assert query is not None and kv_cache is not None and attn_metadata is not None
        orig_shape = query.shape
        if kv_cache is not None and kv_cache.numel() > 0:
            self._scatter_kv_to_vllm_cache(key, value, kv_cache, getattr(attn_metadata, "slot_mapping", None))

        # Transpose zero-copy view from vLLM (num_blocks, BS, KVH, D) -> DAG-KV (num_blocks, KVH, BS, D)
        k_pool = kv_cache[0].transpose(1, 2)
        v_pool = kv_cache[1].transpose(1, 2)

        bt = attn_metadata.block_tables
        B = bt.shape[0]
        ot = attn_metadata.offset_tables
        if ot is None:
            ot = torch.zeros_like(bt)
        bs = getattr(attn_metadata, "block_start_tables", None)
        vl = getattr(attn_metadata, "valid_lens_tables", None)
        rope_base = getattr(attn_metadata, "rope_base", self.rope_base)
        inv_freq = getattr(attn_metadata, "inv_freq", None)

        q_flat = query.reshape(-1, self.num_heads, self.head_dim)
        total_tokens = q_flat.shape[0]
        q_pos = getattr(attn_metadata, "query_positions", None)

        if q_pos is not None or total_tokens > B:
            q_len = total_tokens // B
            q_4d = q_flat.view(B, q_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
            if q_pos is None:
                # Derive contiguous trailing query positions from seq_lens
                ends = attn_metadata.seq_lens.to(torch.int32).unsqueeze(1)
                q_pos = (ends - q_len) + torch.arange(q_len, device=query.device, dtype=torch.int32).unsqueeze(0)
            attn_out = adjoint_prefill_attention(
                q=q_4d,
                q_positions=q_pos,
                k_pool=k_pool,
                v_pool=v_pool,
                block_tables=bt,
                offset_tables=ot,
                sm_scale=self.scale,
                base=rope_base,
                block_start_tables=bs,
                valid_lens_tables=vl,
                attn_logit_softcapping=self.logits_soft_cap,
                sliding_window=self.sliding_window,
                inv_freq=inv_freq,
            )
            res = attn_out.transpose(1, 2).reshape(orig_shape)
        else:
            q_4d = q_flat.view(B, 1, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
            attn_out = adjoint_paged_attention(
                q=q_4d,
                k_pool=k_pool,
                v_pool=v_pool,
                block_tables=bt,
                offset_tables=ot,
                seq_lens=attn_metadata.seq_lens,
                sm_scale=self.scale,
                base=rope_base,
                block_start_tables=bs,
                valid_lens_tables=vl,
                attn_logit_softcapping=self.logits_soft_cap,
                sliding_window=self.sliding_window,
                inv_freq=inv_freq,
            )
            res = attn_out.transpose(1, 2).reshape(orig_shape)

        if output is not None:
            output.copy_(res)
            return output
        return res


class DAGKVvLLMAttentionBackend(_VLLMAttnBackendBase):  # type: ignore[misc]
    """vLLM AttentionBackend descriptor exposing DAG-KV's Adjoint RoPE kernels."""

    @staticmethod
    def get_name() -> str:
        return "DAG_KV_ADJOINT"

    @staticmethod
    def get_impl_cls() -> Type[DAGKVvLLMAttentionImpl]:
        return DAGKVvLLMAttentionImpl

    @staticmethod
    def get_builder_cls() -> Type[DAGKVAttentionMetadataBuilder]:
        return DAGKVAttentionMetadataBuilder

    @staticmethod
    def get_metadata_cls() -> Type[DAGKVAttentionMetadata]:
        return DAGKVAttentionMetadata

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> Tuple[int, ...]:
        return (2, num_blocks, block_size, num_kv_heads, head_dim)

    @staticmethod
    def swap_blocks(
        src_kv_cache: torch.Tensor,
        dst_kv_cache: torch.Tensor,
        src_to_dst: torch.Tensor,
    ) -> None:
        if src_to_dst.numel() == 0:
            return
        src_idx = src_to_dst[:, 0].to(dtype=torch.long, device=src_kv_cache.device)
        dst_idx = src_to_dst[:, 1].to(dtype=torch.long, device=dst_kv_cache.device)
        dst_kv_cache[:, dst_idx] = src_kv_cache[:, src_idx].to(device=dst_kv_cache.device)

    @staticmethod
    def copy_blocks(
        kv_caches: List[torch.Tensor],
        src_to_dists: torch.Tensor,
    ) -> None:
        if src_to_dists.numel() == 0:
            return
        for kv_cache in kv_caches:
            src_idx = src_to_dists[:, 0].to(dtype=torch.long, device=kv_cache.device)
            dst_idx = src_to_dists[:, 1].to(dtype=torch.long, device=kv_cache.device)
            kv_cache[:, dst_idx] = kv_cache[:, src_idx]


def get_vllm_attention_backend() -> Type[DAGKVvLLMAttentionBackend]:
    """Returns the native vLLM Adjoint RoPE AttentionBackend class."""
    return DAGKVvLLMAttentionBackend


def register() -> bool:
    """Entry point invoked automatically by `vllm.plugins.load_general_plugins()`."""
    global _PLUGIN_REGISTERED
    if _PLUGIN_REGISTERED:
        return True

    registered_any = False

    # 1. vLLM v1 native KVConnectorFactory.register_connector (vLLM >= 0.8)
    for mod_path in (
        "vllm.distributed.kv_transfer.kv_connector.factory",
        "vllm.distributed.kv_transfer.kv_connector.v1.factory",
    ):
        try:
            mod = __import__(mod_path, fromlist=["KVConnectorFactory"])
            factory = getattr(mod, "KVConnectorFactory", None)
            if factory is None:
                continue
            if hasattr(factory, "register_connector"):
                factory.register_connector(
                    "DAGKVConnector",
                    "dag_kv.integrations.vllm_plugin",
                    "DAGKVvLLMConnector",
                )
                registered_any = True
                logger.info("Registered DAGKVConnector via vLLM v1 KVConnectorFactory.register_connector")
            elif hasattr(factory, "create_connector") and not getattr(factory.create_connector, "_dag_kv_wrapped", False):
                orig_create = factory.create_connector

                @staticmethod
                def _wrapped_create(rank: int, local_rank: int, config: Any):
                    kvt = getattr(config, "kv_transfer_config", None)
                    name = getattr(kvt, "kv_connector", None) if kvt is not None else None
                    if name in ("DAGKVConnector", "DAGKVvLLMConnector"):
                        return DAGKVvLLMConnector(rank=rank, local_rank=local_rank, config=config)
                    return orig_create(rank, local_rank, config)

                _wrapped_create.__func__._dag_kv_wrapped = True  # type: ignore[attr-defined]
                factory.create_connector = _wrapped_create
                registered_any = True
                logger.info("Registered DAGKVConnector via vLLM v0 KVConnectorFactory.create_connector hook")
        except ImportError:
            continue
        except Exception as exc:
            logger.warning("DAG-KV vLLM plugin hook skipped for %s: %s", mod_path, exc)

    _PLUGIN_REGISTERED = True
    return registered_any
