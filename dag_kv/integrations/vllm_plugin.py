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
    """Returns vLLM's KVConnectorBase when vLLM is installed, else object."""
    try:
        from vllm.distributed.kv_transfer.kv_connector.base import KVConnectorBase
        return KVConnectorBase
    except Exception:
        return object


_VLLMBase = _resolve_vllm_kv_base()


class DAGKVvLLMConnector(_VLLMBase):  # type: ignore[misc]
    """Production vLLM KVConnector backed by DAG-KV canonical chunk storage.

    Implements BOTH:
    - vLLM v0 (`KVConnectorBase`) interface: `send_kv_caches_and_hidden_states`,
      `recv_kv_caches_and_hidden_states`, `close`
    - vLLM v1 (`KVConnectorBase_V1`) interface: `get_num_new_matched_tokens`,
      `update_state_after_alloc`, `start_load_kv`, `save_kv_layer`
    """

    def __init__(
        self,
        rank: int = 0,
        local_rank: int = 0,
        config: Optional[Any] = None,
        cache_dir: Optional[str] = None,
        block_size: int = 16,
        remote_store: Optional[Any] = None,
    ):
        self.rank = rank
        self.local_rank = local_rank
        self.vllm_config = config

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

    # --- vLLM v1 lifecycle delegates ---

    def get_num_new_matched_tokens(self, chunk_token_lists: List[List[int]]):
        return self.v1_connector.get_num_new_matched_tokens(chunk_token_lists)

    def update_state_after_alloc(self, req_id: str, chunk_hashes_and_blocks: List[Tuple[str, List[int]]]) -> None:
        self.v1_connector.update_state_after_alloc(req_id, chunk_hashes_and_blocks)

    def start_load_kv(self, req_id: str, kv_caches_by_layer: List[Tuple[torch.Tensor, torch.Tensor]]) -> int:
        return self.v1_connector.start_load_kv(req_id, kv_caches_by_layer)

    def save_kv_layer(
        self,
        chunk_hash: str,
        token_ids: List[int],
        physical_block_ids: List[int],
        kv_caches_by_layer: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        self.v1_connector.save_kv_layer(chunk_hash, token_ids, physical_block_ids, kv_caches_by_layer)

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
    """Returns (AttentionBackend, AttentionImpl) when vLLM is installed, else (object, object)."""
    try:
        from vllm.attention.backends.abstract import AttentionBackend, AttentionImpl
        return AttentionBackend, AttentionImpl
    except Exception:
        return object, object


_VLLMAttnBackendBase, _VLLMAttnImplBase = _resolve_vllm_attn_bases()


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
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: DAGKVAttentionMetadata,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
        attn_type: str = "decoder",
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Executes Adjoint RoPE attention directly over vLLM's paged KV cache tensor."""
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
