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

from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field
import gc
import logging
import math
import os
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple, Type
import weakref

import torch
import torch.nn.functional as F

from dag_kv.integrations.vllm import DAGKVvLLMBlockManagerPlugin, DAGKVvLLMKVConnector
from dag_kv.kernels.dispatch import adjoint_paged_attention, adjoint_prefill_attention
from dag_kv.persistence.disk_cache import DiskKVCache

try:
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed as _vllm_gpu_sync_allowed
except Exception:
    _vllm_gpu_sync_allowed = nullcontext

# Shared in-process pinned-RAM store keyed by (cache_dir, seg_hash, layer_name)
# Enables zero-disk DMA loads when vLLM v1 scheduler & worker share a process.
_INPROC_SEG_CACHE: Dict[str, Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]]]] = {}
_INPROC_SEG_LOCK = threading.Lock()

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
class DAGKVSegmentOp:
    """Single canonical segment load/save descriptor for live vLLM v1 execution."""

    seg_hash: str
    start_pos: int
    length: int
    block_ids: List[int]
    is_store: bool
    req_id: str = ""


@dataclass
class DAGKVConnectorMetadata(_VLLMKVMetaBase):  # type: ignore[misc]
    """vLLM v1 KVConnectorMetadata payload carrying per-request canonical chunk bindings."""

    requests_to_load: Dict[str, List[Tuple[str, List[int]]]] = field(default_factory=dict)
    requests_to_save: Dict[str, Tuple[str, List[int], List[int]]] = field(default_factory=dict)
    segment_ops: List[DAGKVSegmentOp] = field(default_factory=list)
    prompt_tokens_by_req: Dict[str, List[int]] = field(default_factory=dict)
    full_blocks_by_req: Dict[str, List[int]] = field(default_factory=dict)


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
        self._kv_transfer_config = getattr(config, "kv_transfer_config", None) if config is not None else None
        self._role = resolved_role
        self._kv_cache_config = resolved_kv_cfg
        self._kv_cache_manager = None
        self._connector_metadata: Optional[DAGKVConnectorMetadata] = None
        self._pending_v1_loads: Dict[str, List[Tuple[str, List[int]]]] = {}
        self._pending_v1_saves: Dict[str, Tuple[str, List[int], List[int]]] = {}
        self._pending_v1_seg_loads: Dict[str, List[DAGKVSegmentOp]] = {}
        self._matched_start_pos: Dict[str, int] = {}
        self._loaded_layers: Dict[str, bool] = {}

        extra: Dict[str, Any] = {}
        rope_theta = 10000.0
        rope_scaling_cfg: Optional[Dict[str, Any]] = None
        num_kv_heads: Optional[int] = None
        head_dim: Optional[int] = None
        num_head_slots: Optional[int] = None
        kv_head_major_slots = False
        if config is not None:
            kvt = getattr(config, "kv_transfer_config", None)
            if kvt is not None:
                extra = getattr(kvt, "kv_connector_extra_config", None) or {}
            cache_cfg = getattr(config, "cache_config", None)
            if cache_cfg is not None and getattr(cache_cfg, "block_size", None):
                block_size = int(cache_cfg.block_size)
            mcfg = getattr(config, "model_config", None)
            hf_cfg = getattr(mcfg, "hf_config", None) if mcfg is not None else None
            if hf_cfg is not None:
                rt = getattr(hf_cfg, "rope_theta", None)
                rp = getattr(hf_cfg, "rope_parameters", None)
                rs = getattr(hf_cfg, "rope_scaling", None)
                if isinstance(rp, dict):
                    if rt is None and rp.get("rope_theta") is not None:
                        rt = rp["rope_theta"]
                    if rp.get("rope_type") or rp.get("type"):
                        rope_scaling_cfg = dict(rp)
                if rope_scaling_cfg is None and isinstance(rs, dict):
                    rope_scaling_cfg = dict(rs)
                if rt is not None:
                    rope_theta = float(rt)
                kvh_val = getattr(hf_cfg, "num_key_value_heads", None) or getattr(hf_cfg, "num_attention_heads", None)
                if kvh_val is not None:
                    num_kv_heads = int(kvh_val)
                hd_val = getattr(hf_cfg, "head_dim", None)
                if hd_val is None and getattr(hf_cfg, "hidden_size", None) and getattr(hf_cfg, "num_attention_heads", None):
                    hd_val = int(hf_cfg.hidden_size) // int(hf_cfg.num_attention_heads)
                if hd_val is not None:
                    head_dim = int(hd_val)

        # Inspect vLLM 0.34.0 RFC #42082 KVCacheConfig (AttentionSpec) when provided
        if resolved_kv_cfg is not None:
            groups = getattr(resolved_kv_cfg, "kv_cache_groups", None) or []
            for grp in groups:
                spec = getattr(grp, "kv_cache_spec", None)
                if spec is None:
                    continue
                if getattr(spec, "block_size", None):
                    block_size = int(spec.block_size)
                if getattr(spec, "num_kv_heads", None):
                    num_kv_heads = int(spec.num_kv_heads)
                if getattr(spec, "head_size", None):
                    head_dim = int(spec.head_size)
                if getattr(spec, "num_head_slots", None) is not None:
                    num_head_slots = int(spec.num_head_slots)
                kv_head_major_slots = bool(getattr(spec, "kv_head_major_slots", False))
                break

        self._num_kv_heads = num_kv_heads
        self._head_dim = head_dim
        self._num_head_slots = num_head_slots
        self._kv_head_major_slots = kv_head_major_slots

        self.rope_theta = float(extra.get("rope_theta", rope_theta))
        self._rope_scaling_cfg: Optional[Dict[str, Any]] = extra.get("rope_scaling") or rope_scaling_cfg
        self._custom_inv_freq_cpu: Optional[torch.Tensor] = None
        self.segment_blocks = max(1, int(extra.get("segment_blocks", 4)))
        self.rope_rerotate = bool(extra.get("rope_rerotate", True))
        raw_delim = extra.get("chunk_delimiter_ids")
        self.chunk_delimiters: List[List[int]] = []
        if raw_delim:
            if isinstance(raw_delim[0], (list, tuple)):
                self.chunk_delimiters = [[int(x) for x in seq] for seq in raw_delim if seq]
            else:
                self.chunk_delimiters = [[int(x) for x in raw_delim]]
        self.chunk_delimiter_ids: Optional[List[int]] = self.chunk_delimiters[0] if self.chunk_delimiters else None
        self.enable_segment_cache = bool(extra.get("enable_segment_cache", True))
        self.min_segment_tokens = max(int(block_size), int(extra.get("min_segment_tokens", block_size)))
        self.persist_to_disk = bool(extra.get("persist_to_disk", False))
        self.cache_device = str(extra.get("cache_device", "cuda" if (torch.cuda.is_available() and not self.persist_to_disk) else "cpu"))
        self.enable_bridge_repair = bool(extra.get("enable_bridge_repair", False))
        self.bridge_top_k = float(extra.get("bridge_top_k", 0.04))
        self.bridge_boundary_tokens = max(0, int(extra.get("bridge_boundary_tokens", 8)))
        self.bridge_recompute_tail_blocks = max(0, int(extra.get("bridge_recompute_tail_blocks", 0)))
        self._rope_cos_sin_cache: Dict[Tuple[int, int, str, str], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._pending_req_tokens: Dict[str, List[int]] = {}
        self._pending_req_blocks: Dict[str, List[int]] = {}
        self._bound_model_ref: Optional[Any] = None

        resolved_dir = (
            cache_dir
            or extra.get("cache_dir")
            or extra.get("shared_storage_path")
            or os.environ.get("DAG_KV_CACHE_DIR")
            or os.path.join(tempfile.gettempdir(), "dag_kv_vllm_cache")
        )
        self._seg_dir = os.path.join(resolved_dir, "vllm_v1_segments")
        os.makedirs(self._seg_dir, exist_ok=True)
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
        # Live telemetry counters
        self.external_hit_tokens: int = 0
        self.external_hit_requests: int = 0
        self.loaded_segments: int = 0
        self.saved_segments: int = 0
        self.total_load_ms: float = 0.0
        self.total_save_ms: float = 0.0
        self.repaired_bridge_tokens: int = 0
        self.repaired_requests: int = 0
        self.total_bridge_repair_ms: float = 0.0

    def bind_model_executable(self, model: torch.nn.Module) -> None:
        """Binds a live decoder CausalLM module (vLLM or HuggingFace) for Sparse CoW Bridge Repair."""
        self._bound_model_ref = weakref.ref(model)
        inner = getattr(model, "model", model)
        rot_emb = getattr(inner, "rotary_emb", None)
        inv = getattr(rot_emb, "inv_freq", None) if rot_emb is not None else None
        if torch.is_tensor(inv) and inv.numel() > 0:
            self._custom_inv_freq_cpu = inv.detach().float().cpu()
            self._rope_cos_sin_cache.clear()

    def _resolve_model_executable(self, no_compile_layers: Dict[str, Any]) -> Optional[torch.nn.Module]:
        """Resolves bound or auto-discovered worker CausalLM owning `no_compile_layers`."""
        if self._bound_model_ref is not None:
            m = self._bound_model_ref()
            if m is not None:
                return m
        if not no_compile_layers:
            return None
        sample_attn = next(iter(no_compile_layers.values()))
        for obj in gc.get_objects():
            if not isinstance(obj, torch.nn.Module):
                continue
            inner = getattr(obj, "model", None)
            if inner is None or not hasattr(inner, "layers") or not hasattr(inner, "embed_tokens"):
                continue
            try:
                if any(mod is sample_attn for mod in obj.modules()):
                    self._bound_model_ref = weakref.ref(obj)
                    return obj
            except Exception:
                continue
        return None

    @property
    def requires_kv_delivery(self) -> bool:
        return False

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: Any) -> Optional[str]:
        return None

    # --- vLLM v1 (`KVConnectorBase_V1`, 0.8+ / 0.34.0) full 7-method lifecycle ---

    def _seg_ready_path(self, seg_hash: str) -> str:
        return os.path.join(self._seg_dir, f"{seg_hash}.ready")

    def _seg_layer_path(self, seg_hash: str, layer_name: str) -> str:
        safe_l = "".join(c if c.isalnum() or c in "-_." else "_" for c in layer_name)
        return os.path.join(self._seg_dir, f"{seg_hash}__{safe_l}.pt")

    def _has_segment(self, seg_hash: str) -> bool:
        with _INPROC_SEG_LOCK:
            d = _INPROC_SEG_CACHE.get(self._seg_dir)
            if d is not None and seg_hash in d and d[seg_hash]:
                return True
        return os.path.exists(self._seg_ready_path(seg_hash))

    def _segment_spans(self, token_ids: List[int], start_pos: int = 0) -> List[Tuple[int, int, str]]:
        """Partitions `[start_pos, aligned_end)` into block-aligned canonical `(pos, length, sha256)` segments.

        Respects `chunk_delimiter_ids` when configured, else splits into fixed `segment_blocks * block_size`
        canonical segments (with any trailing `block_size`-aligned remainder segment).
        """
        bs = self.block_size
        n_total = len(token_ids)
        # Keep at least 1 trailing suffix token for vLLM forward pass (same rule as vLLM ExampleConnector)
        aligned_end = ((n_total - 1) // bs) * bs if n_total > bs else 0
        if aligned_end <= start_pos:
            return []

        boundaries: List[int] = [start_pos]
        if self.chunk_delimiters:
            pos = start_pos + bs
            while pos < aligned_end:
                for delim in self.chunk_delimiters:
                    dlen = len(delim)
                    if pos + dlen <= aligned_end and token_ids[pos : pos + dlen] == delim:
                        boundaries.append(pos)
                        break
                pos += bs
        else:
            step = self.segment_blocks * bs
            pos = start_pos + step
            while pos < aligned_end:
                boundaries.append(pos)
                pos += step
        if boundaries[-1] != aligned_end:
            boundaries.append(aligned_end)

        spans: List[Tuple[int, int, str]] = []
        for a, b in zip(boundaries[:-1], boundaries[1:]):
            if b > a:
                spans.append((a, b - a, self.plugin.hash_tokens(token_ids[a:b])))
        return spans

    def _build_inv_freq(self, d: int, device: torch.device) -> torch.Tensor:
        """Constructs exact RoPE inverse frequencies (supporting Llama-3 piecewise & linear scaling)."""
        if self._custom_inv_freq_cpu is not None and self._custom_inv_freq_cpu.numel() == d // 2:
            return self._custom_inv_freq_cpu.to(device=device, dtype=torch.float32)
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, d, 2, device=device, dtype=torch.float32) / float(d))
        )
        rs = self._rope_scaling_cfg
        if isinstance(rs, dict):
            rtype = str(rs.get("rope_type") or rs.get("type") or "").lower()
            if rtype == "llama3":
                factor = float(rs.get("factor", 8.0))
                low_ff = float(rs.get("low_freq_factor", 1.0))
                high_ff = float(rs.get("high_freq_factor", 4.0))
                old_ctx = float(rs.get("original_max_position_embeddings", 8192))
                low_wl = old_ctx / low_ff
                high_wl = old_ctx / high_ff
                wavelen = (2.0 * math.pi) / inv_freq
                inv_llama = torch.where(wavelen > low_wl, inv_freq / factor, inv_freq)
                smooth = (old_ctx / wavelen - low_ff) / max(1e-6, high_ff - low_ff)
                smoothed = (1.0 - smooth) * (inv_freq / factor) + smooth * inv_freq
                is_med = (wavelen >= high_wl) & (wavelen <= low_wl)
                inv_freq = torch.where(is_med, smoothed, inv_llama)
            elif rtype == "linear":
                inv_freq = inv_freq / max(1e-6, float(rs.get("factor", 1.0)))
        return inv_freq

    def _rotate_keys_fast(self, k: torch.Tensor, delta: int) -> torch.Tensor:
        """Applies exact FP32 R(-delta) to keys `(L, KVH, D)` using cached GPU `(cos, sin)` tables."""
        if delta == 0 or k.ndim != 3 or (k.shape[-1] % 2 != 0):
            return k
        d = k.shape[-1]
        key = (int(delta), d, str(k.device), "float32")
        cached = self._rope_cos_sin_cache.get(key)
        if cached is None:
            inv_freq = self._build_inv_freq(d, k.device)
            angles = float(delta) * inv_freq  # (d//2,)
            cos = torch.cat((torch.cos(angles), torch.cos(angles)), dim=-1).view(1, 1, d)
            sin = torch.cat((torch.sin(angles), torch.sin(angles)), dim=-1).view(1, 1, d)
            self._rope_cos_sin_cache[key] = (cos, sin)
        else:
            cos, sin = cached
        k_f32 = k.float()
        half = d // 2
        k_rot_half = torch.cat((-k_f32[..., half:], k_f32[..., :half]), dim=-1)
        return (k_f32 * cos - k_rot_half * sin).to(dtype=k.dtype)

    @staticmethod
    def _extract_kv_slice(
        kv_layer: torch.Tensor,
        block_ids: List[int],
        length: int,
        block_size: int,
        num_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        num_head_slots: Optional[int] = None,
        kv_head_major_slots: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, str]:
        """Extracts `(k_src, v_src)` of shape `(L, KVH, D)` from vLLM's paged `kv_layer`.

        Supports both vLLM 0.34.0 RFC #42082 4D views `[B, H, N, C]` (FlashAttention
        `[B, KVH, BS, 2*D]`, FlashInfer `[B, 2*KVH, BS, D]`, B12X `[B, 2, BS, KVH*D]`)
        and legacy vLLM v1 5D views `(2, B, BS, KVH, D)` / `(B, 2, BS, KVH, D)`.
        """
        n_blk = (length + block_size - 1) // block_size
        b_idx = torch.tensor(block_ids[:n_blk], dtype=torch.long, device=kv_layer.device)
        if kv_layer.ndim == 5 and kv_layer.shape[0] == 2:
            # (2, num_blocks, BS, KVH, D)
            k = kv_layer[0].index_select(0, b_idx).reshape(-1, kv_layer.shape[3], kv_layer.shape[4])[:length]
            v = kv_layer[1].index_select(0, b_idx).reshape(-1, kv_layer.shape[3], kv_layer.shape[4])[:length]
            return k, v, "2_N_BS_H_D"
        if kv_layer.ndim == 5 and kv_layer.shape[1] == 2:
            # (num_blocks, 2, BS, KVH, D)
            sel = kv_layer.index_select(0, b_idx)
            k = sel[:, 0].reshape(-1, kv_layer.shape[3], kv_layer.shape[4])[:length]
            v = sel[:, 1].reshape(-1, kv_layer.shape[3], kv_layer.shape[4])[:length]
            return k, v, "N_2_BS_H_D"

        # 4D vLLM 0.34.0 RFC #42082 standardized logical view [B, H_slots, N, C]
        if kv_layer.ndim == 4:
            h_slots = kv_layer.shape[1]
            c_dim = kv_layer.shape[3]
            sel = kv_layer.index_select(0, b_idx)  # (n_blk, h_slots, BS, c_dim)
            # Case A (FlashAttention / default dense): [B, KVH, BS, 2 * head_dim]
            if (
                num_head_slots is None
                and head_dim is not None
                and c_dim == 2 * head_dim
                and (num_kv_heads is None or h_slots == num_kv_heads)
            ):
                # transpose(1, 2) -> (n_blk, BS, KVH, 2*D) -> split along D
                kv_bnh = sel.transpose(1, 2).contiguous()
                k, v = kv_bnh.split(head_dim, dim=-1)
                return k.reshape(-1, h_slots, head_dim)[:length], v.reshape(-1, h_slots, head_dim)[:length], "B_KVH_BS_2D"
            # Case B (FlashInfer): [B, 2 * KVH, BS, head_dim]
            if (
                num_kv_heads is not None
                and head_dim is not None
                and h_slots == 2 * num_kv_heads
                and c_dim == head_dim
            ):
                if kv_head_major_slots:
                    k_b = sel[:, 0::2].transpose(1, 2).contiguous()
                    v_b = sel[:, 1::2].transpose(1, 2).contiguous()
                else:
                    k_b = sel[:, :num_kv_heads].transpose(1, 2).contiguous()
                    v_b = sel[:, num_kv_heads:].transpose(1, 2).contiguous()
                return k_b.reshape(-1, num_kv_heads, head_dim)[:length], v_b.reshape(-1, num_kv_heads, head_dim)[:length], "B_2KVH_BS_D"
            # Case C (B12X / packed 2-slot): [B, 2, BS, KVH * head_dim]
            if h_slots == 2:
                kvh_eff = num_kv_heads or 1
                hd_eff = (c_dim // kvh_eff) if head_dim is None else head_dim
                k = sel[:, 0].reshape(-1, kvh_eff, hd_eff)[:length]
                v = sel[:, 1].reshape(-1, kvh_eff, hd_eff)[:length]
                return k, v, "B_2_BS_FLAT"
            # Generic 4D fallback (2, num_blocks, BS, flat_dim)
            if kv_layer.shape[0] == 2:
                kvh_eff = num_kv_heads or 1
                hd_eff = (c_dim // kvh_eff) if head_dim is None else head_dim
                k = kv_layer[0].index_select(0, b_idx).reshape(-1, kvh_eff, hd_eff)[:length]
                v = kv_layer[1].index_select(0, b_idx).reshape(-1, kvh_eff, hd_eff)[:length]
                return k, v, "2_B_BS_FLAT"
            # Last resort: split C in half as (K, V)
            hd_half = c_dim // 2
            kv_bnh = sel.transpose(1, 2).contiguous()
            k, v = kv_bnh.split(hd_half, dim=-1)
            return k.reshape(-1, h_slots, hd_half)[:length], v.reshape(-1, h_slots, hd_half)[:length], "B_KVH_BS_2D"

        raise ValueError(f"Unsupported vLLM kv_layer shape: {tuple(kv_layer.shape)}")

    @staticmethod
    def _inject_kv_slice(
        kv_layer: torch.Tensor,
        k_dst: torch.Tensor,
        v_dst: torch.Tensor,
        block_ids: List[int],
        length: int,
        block_size: int,
        num_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        num_head_slots: Optional[int] = None,
        kv_head_major_slots: bool = False,
    ) -> None:
        """Scatters `(k_dst, v_dst)` of shape `(L, KVH, D)` into vLLM's paged `kv_layer`."""
        n_blk = (length + block_size - 1) // block_size
        b_idx = torch.tensor(block_ids[:n_blk], dtype=torch.long, device=kv_layer.device)
        full_len = n_blk * block_size
        if kv_layer.ndim == 5 and kv_layer.shape[0] == 2:
            h, d = kv_layer.shape[3], kv_layer.shape[4]
            if length == full_len:
                kv_layer[0, b_idx] = k_dst.view(n_blk, block_size, h, d)
                kv_layer[1, b_idx] = v_dst.view(n_blk, block_size, h, d)
            else:
                for bi, pid in enumerate(block_ids[:n_blk]):
                    s = bi * block_size
                    e = min(length, s + block_size)
                    kv_layer[0, pid, : e - s] = k_dst[s:e]
                    kv_layer[1, pid, : e - s] = v_dst[s:e]
            return
        if kv_layer.ndim == 5 and kv_layer.shape[1] == 2:
            h, d = kv_layer.shape[3], kv_layer.shape[4]
            if length == full_len:
                kv_layer[b_idx, 0] = k_dst.view(n_blk, block_size, h, d)
                kv_layer[b_idx, 1] = v_dst.view(n_blk, block_size, h, d)
            else:
                for bi, pid in enumerate(block_ids[:n_blk]):
                    s = bi * block_size
                    e = min(length, s + block_size)
                    kv_layer[pid, 0, : e - s] = k_dst[s:e]
                    kv_layer[pid, 1, : e - s] = v_dst[s:e]
            return

        if kv_layer.ndim == 4:
            h_slots = kv_layer.shape[1]
            c_dim = kv_layer.shape[3]
            # Case A (FlashAttention / default dense): [B, KVH, BS, 2 * head_dim]
            if (
                num_head_slots is None
                and head_dim is not None
                and c_dim == 2 * head_dim
                and (num_kv_heads is None or h_slots == num_kv_heads)
            ):
                kv_cat = torch.cat((k_dst, v_dst), dim=-1)  # (L, KVH, 2*D)
                if length == full_len:
                    kv_layer[b_idx] = kv_cat.view(n_blk, block_size, h_slots, c_dim).transpose(1, 2)
                else:
                    for bi, pid in enumerate(block_ids[:n_blk]):
                        s = bi * block_size
                        e = min(length, s + block_size)
                        kv_layer[pid, :, : e - s, :] = kv_cat[s:e].transpose(0, 1)
                return
            # Case B (FlashInfer): [B, 2 * KVH, BS, head_dim]
            if (
                num_kv_heads is not None
                and head_dim is not None
                and h_slots == 2 * num_kv_heads
                and c_dim == head_dim
            ):
                if length == full_len:
                    k_b = k_dst.view(n_blk, block_size, num_kv_heads, head_dim).transpose(1, 2)
                    v_b = v_dst.view(n_blk, block_size, num_kv_heads, head_dim).transpose(1, 2)
                    if kv_head_major_slots:
                        kv_layer[b_idx, 0::2] = k_b
                        kv_layer[b_idx, 1::2] = v_b
                    else:
                        kv_layer[b_idx, :num_kv_heads] = k_b
                        kv_layer[b_idx, num_kv_heads:] = v_b
                else:
                    for bi, pid in enumerate(block_ids[:n_blk]):
                        s = bi * block_size
                        e = min(length, s + block_size)
                        kb = k_dst[s:e].transpose(0, 1)
                        vb = v_dst[s:e].transpose(0, 1)
                        if kv_head_major_slots:
                            kv_layer[pid, 0::2, : e - s] = kb
                            kv_layer[pid, 1::2, : e - s] = vb
                        else:
                            kv_layer[pid, :num_kv_heads, : e - s] = kb
                            kv_layer[pid, num_kv_heads:, : e - s] = vb
                return
            # Case C: [B, 2, BS, flat_dim]
            if h_slots == 2:
                if length == full_len:
                    kv_layer[b_idx, 0] = k_dst.reshape(n_blk, block_size, c_dim)
                    kv_layer[b_idx, 1] = v_dst.reshape(n_blk, block_size, c_dim)
                else:
                    for bi, pid in enumerate(block_ids[:n_blk]):
                        s = bi * block_size
                        e = min(length, s + block_size)
                        kv_layer[pid, 0, : e - s] = k_dst[s:e].reshape(e - s, c_dim)
                        kv_layer[pid, 1, : e - s] = v_dst[s:e].reshape(e - s, c_dim)
                return
            if kv_layer.shape[0] == 2:
                if length == full_len:
                    kv_layer[0, b_idx] = k_dst.reshape(n_blk, block_size, c_dim)
                    kv_layer[1, b_idx] = v_dst.reshape(n_blk, block_size, c_dim)
                else:
                    for bi, pid in enumerate(block_ids[:n_blk]):
                        s = bi * block_size
                        e = min(length, s + block_size)
                        kv_layer[0, pid, : e - s] = k_dst[s:e].reshape(e - s, c_dim)
                        kv_layer[1, pid, : e - s] = v_dst[s:e].reshape(e - s, c_dim)
                return
            kv_cat = torch.cat((k_dst, v_dst), dim=-1)
            if length == full_len:
                kv_layer[b_idx] = kv_cat.view(n_blk, block_size, h_slots, c_dim).transpose(1, 2)
            else:
                for bi, pid in enumerate(block_ids[:n_blk]):
                    s = bi * block_size
                    e = min(length, s + block_size)
                    kv_layer[pid, :, : e - s, :] = kv_cat[s:e].transpose(0, 1)

    @staticmethod
    def _scatter_sparse_kv_positions(
        kv_layer: torch.Tensor,
        k_bridge: torch.Tensor,
        v_bridge: torch.Tensor,
        positions: torch.Tensor,
        block_ids: List[int],
        block_size: int,
        num_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        num_head_slots: Optional[int] = None,
        kv_head_major_slots: bool = False,
    ) -> None:
        """Scatters sparse `(B_len, KVH, D)` CoW bridge updates into request-private paged blocks."""
        if positions.numel() == 0:
            return
        b_table = torch.tensor(block_ids, dtype=torch.long, device=kv_layer.device)
        pos_l = positions.to(dtype=torch.long, device=kv_layer.device)
        log_blks = torch.div(pos_l, block_size, rounding_mode="floor")
        offsets = pos_l % block_size
        phys_blks = b_table.index_select(0, log_blks)

        kb = k_bridge.to(device=kv_layer.device, dtype=kv_layer.dtype)
        vb = v_bridge.to(device=kv_layer.device, dtype=kv_layer.dtype)

        if kv_layer.ndim == 5 and kv_layer.shape[0] == 2:
            kv_layer[0, phys_blks, offsets] = kb
            kv_layer[1, phys_blks, offsets] = vb
            return
        if kv_layer.ndim == 5 and kv_layer.shape[1] == 2:
            kv_layer[phys_blks, 0, offsets] = kb
            kv_layer[phys_blks, 1, offsets] = vb
            return
        if kv_layer.ndim == 4:
            h_slots = kv_layer.shape[1]
            c_dim = kv_layer.shape[3]
            if (
                num_head_slots is None
                and head_dim is not None
                and c_dim == 2 * head_dim
                and (num_kv_heads is None or h_slots == num_kv_heads)
            ):
                kv_layer[phys_blks, :, offsets, :] = torch.cat((kb, vb), dim=-1)
                return
            if (
                num_kv_heads is not None
                and head_dim is not None
                and h_slots == 2 * num_kv_heads
                and c_dim == head_dim
            ):
                if kv_head_major_slots:
                    kv_layer[phys_blks, 0::2, offsets, :] = kb
                    kv_layer[phys_blks, 1::2, offsets, :] = vb
                else:
                    kv_layer[phys_blks, :num_kv_heads, offsets, :] = kb
                    kv_layer[phys_blks, num_kv_heads:, offsets, :] = vb
                return
            if h_slots == 2:
                kv_layer[phys_blks, 0, offsets, :] = kb.reshape(-1, c_dim)
                kv_layer[phys_blks, 1, offsets, :] = vb.reshape(-1, c_dim)
                return
            if kv_layer.shape[0] == 2:
                kv_layer[0, phys_blks, offsets, :] = kb.reshape(-1, c_dim)
                kv_layer[1, phys_blks, offsets, :] = vb.reshape(-1, c_dim)
                return
            kv_layer[phys_blks, :, offsets, :] = torch.cat((kb, vb), dim=-1)
            return
        raise ValueError(f"Unsupported kv_layer shape for sparse CoW scatter: {tuple(kv_layer.shape)}")

    def select_bridge_token_positions(
        self,
        prompt_token_ids: List[int],
        req_ops: List[DAGKVSegmentOp],
        k_l0: torch.Tensor,
        v_l1: torch.Tensor,
        matched_end: int,
    ) -> torch.Tensor:
        """Selects sparse CoW bridge token indices combining boundary sinks, KV norms & Query-IDF."""
        device = k_l0.device
        ordered = sorted(req_ops, key=lambda o: o.start_pos)
        if len(ordered) == 0:
            return torch.empty((0,), dtype=torch.long, device=device)

        doc_slice = prompt_token_ids[:matched_end]
        query_tail = prompt_token_ids[matched_end:]
        L_doc = max(1, len(doc_slice))
        freq = Counter(doc_slice)
        q_idf = {
            t: float(L_doc) / (1.0 + freq[t])
            for t in set(query_tail)
            if 0 < freq[t] < max(4, int(L_doc * 0.05))
        }

        selected: List[int] = []
        for idx, op in enumerate(ordered):
            # First segment starting at 0 (or directly behind fixed system prefix already in order)
            # only needs interior repair if preceded by another loaded/computed segment
            if idx == 0 and op.start_pos == 0:
                continue
            seg_start = op.start_pos
            seg_end = min(matched_end, seg_start + op.length)
            seg_len = seg_end - seg_start
            if seg_len <= 0:
                continue

            budget = max(4, int(round(seg_len * self.bridge_top_k)))
            n_bnd = min(self.bridge_boundary_tokens, seg_len, max(2, budget // 2))
            selected.extend(range(seg_start, seg_start + n_bnd))

            rem = seg_len - n_bnd
            n_int = min(rem, max(2, budget - n_bnd))
            if rem > 0 and n_int > 0:
                s0 = seg_start + n_bnd
                vn = v_l1[s0:seg_end].float().norm(dim=(-1, -2))
                kn = k_l0[s0:seg_end].float().norm(dim=(-1, -2))
                sal = vn / (vn.mean() + 1e-5) + kn / (kn.mean() + 1e-5)
                if q_idf:
                    boost = torch.zeros_like(sal)
                    for p in range(seg_start, seg_end):
                        w = q_idf.get(prompt_token_ids[p], 0.0)
                        if w > 0.0:
                            lo = max(s0, p - 3) - s0
                            hi = min(seg_end, p + 12) - s0
                            if hi > lo:
                                boost[lo:hi] += w * 0.05
                    sal = sal + boost
                topk = torch.topk(sal, k=n_int).indices + s0
                selected.extend(topk.detach().cpu().tolist())

        if not selected:
            return torch.empty((0,), dtype=torch.long, device=device)
        return torch.tensor(sorted(set(selected)), dtype=torch.long, device=device)

    def _run_sparse_cow_bridge_repair(
        self,
        model_exec: torch.nn.Module,
        kv_layers: List[torch.Tensor],
        prompt_token_ids: List[int],
        full_block_ids: List[int],
        req_ops: List[DAGKVSegmentOp],
    ) -> int:
        """Runs a 1-pass Sparse CoW Bridge Refresh over selected ~4% bridge tokens across layers.

        Leaves canonical `_INPROC_SEG_CACHE` buffers 100% read-only; scatters repaired `(K, V)`
        strictly into this request's allocated physical `full_block_ids`.
        """
        if not kv_layers or not req_ops or not full_block_ids:
            return 0
        inner = getattr(model_exec, "model", None)
        layers = getattr(inner, "layers", None) if inner is not None else None
        embed_fn = getattr(inner, "embed_tokens", None) if inner is not None else None
        if layers is None or embed_fn is None or len(layers) != len(kv_layers):
            return 0

        matched_end = max(op.start_pos + op.length for op in req_ops)
        if matched_end <= self.block_size or matched_end > len(prompt_token_ids):
            return 0

        k0, _, _ = self._extract_kv_slice(
            kv_layers[0], full_block_ids, matched_end, self.block_size,
            num_kv_heads=self._num_kv_heads, head_dim=self._head_dim,
            num_head_slots=self._num_head_slots, kv_head_major_slots=self._kv_head_major_slots,
        )
        v1_idx = 1 if len(kv_layers) > 1 else 0
        _, v1, _ = self._extract_kv_slice(
            kv_layers[v1_idx], full_block_ids, matched_end, self.block_size,
            num_kv_heads=self._num_kv_heads, head_dim=self._head_dim,
            num_head_slots=self._num_head_slots, kv_head_major_slots=self._kv_head_major_slots,
        )
        bridge_pos = self.select_bridge_token_positions(prompt_token_ids, req_ops, k0, v1, matched_end)
        b_len = int(bridge_pos.numel())
        if b_len == 0:
            return 0

        dev = kv_layers[0].device
        with torch.no_grad():
            tok_tensor = torch.tensor(prompt_token_ids[:matched_end], dtype=torch.long, device=dev)
            b_toks = tok_tensor.index_select(0, bridge_pos)  # (B_len,)
            h = embed_fn(b_toks.unsqueeze(0))                # (1, B_len, hidden)
            compute_dt = h.dtype

            # Precompute causal mask (1, 1, B_len, matched_end)
            all_pos = torch.arange(matched_end, device=dev, dtype=torch.long)
            causal = torch.where(
                all_pos.unsqueeze(0) <= bridge_pos.unsqueeze(1),
                0.0,
                float("-inf"),
            ).to(dtype=compute_dt).unsqueeze(0).unsqueeze(0)

            hf_rotary = getattr(inner, "rotary_emb", None)
            hf_cos_sin = hf_rotary(h, bridge_pos.unsqueeze(0)) if callable(hf_rotary) else None

            for l_idx, layer in enumerate(layers):
                res = h
                ln_out = layer.input_layernorm(h)
                hn = ln_out[0] if isinstance(ln_out, tuple) else ln_out
                sa = layer.self_attn

                if hasattr(sa, "qkv_proj"):
                    # Native vLLM fused QKV + rotary_emb path
                    qkv = sa.qkv_proj(hn.squeeze(0))
                    if isinstance(qkv, tuple):
                        qkv = qkv[0]
                    n_h = int(sa.num_heads)
                    n_kvh = int(sa.num_kv_heads)
                    hd = int(sa.head_dim)
                    qf, kf, vf = qkv.split([sa.q_size, sa.kv_size, sa.kv_size], dim=-1)
                    if getattr(sa, "q_norm", None) is not None:
                        qf = sa.q_norm(qf.view(-1, n_h, hd)).view_as(qf)
                    if getattr(sa, "k_norm", None) is not None:
                        kf = sa.k_norm(kf.view(-1, n_kvh, hd)).view_as(kf)
                    qf, kf = sa.rotary_emb(bridge_pos, qf, kf)
                    q = qf.view(1, b_len, n_h, hd).transpose(1, 2)
                    kb_lkd = kf.view(b_len, n_kvh, hd)
                    vb_lkd = vf.view(b_len, n_kvh, hd)
                else:
                    # HuggingFace q_proj / k_proj / v_proj path
                    cfg = getattr(model_exec, "config", None)
                    n_h = int(getattr(sa, "num_heads", None) or getattr(cfg, "num_attention_heads"))
                    n_kvh = int(getattr(sa, "num_key_value_heads", None) or getattr(cfg, "num_key_value_heads", n_h))
                    hd = int(getattr(sa, "head_dim", None) or (hn.shape[-1] // n_h))
                    q = sa.q_proj(hn).view(1, b_len, n_h, hd).transpose(1, 2)
                    kb = sa.k_proj(hn).view(1, b_len, n_kvh, hd).transpose(1, 2)
                    vb = sa.v_proj(hn).view(1, b_len, n_kvh, hd).transpose(1, 2)
                    if getattr(sa, "q_norm", None) is not None:
                        q = sa.q_norm(q)
                    if getattr(sa, "k_norm", None) is not None:
                        kb = sa.k_norm(kb)
                    if hf_cos_sin is not None:
                        cos_b, sin_b = hf_cos_sin
                        cos_u = cos_b.unsqueeze(1)
                        sin_u = sin_b.unsqueeze(1)
                        half = hd // 2
                        q_rh = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
                        k_rh = torch.cat((-kb[..., half:], kb[..., :half]), dim=-1)
                        q = (q * cos_u) + (q_rh * sin_u)
                        kb = (kb * cos_u) + (k_rh * sin_u)
                    kb_lkd = kb.squeeze(0).transpose(0, 1).contiguous()
                    vb_lkd = vb.squeeze(0).transpose(0, 1).contiguous()

                kvl = kv_layers[l_idx]
                self._scatter_sparse_kv_positions(
                    kvl, kb_lkd, vb_lkd, bridge_pos, full_block_ids, self.block_size,
                    num_kv_heads=self._num_kv_heads or n_kvh,
                    head_dim=self._head_dim or hd,
                    num_head_slots=self._num_head_slots,
                    kv_head_major_slots=self._kv_head_major_slots,
                )
                k_seq, v_seq, _ = self._extract_kv_slice(
                    kvl, full_block_ids, matched_end, self.block_size,
                    num_kv_heads=self._num_kv_heads or n_kvh,
                    head_dim=self._head_dim or hd,
                    num_head_slots=self._num_head_slots,
                    kv_head_major_slots=self._kv_head_major_slots,
                )
                # k_seq: (matched_end, KVH, D) -> (1, KVH, matched_end, D)
                k_4d = k_seq.to(dtype=compute_dt).transpose(0, 1).unsqueeze(0)
                v_4d = v_seq.to(dtype=compute_dt).transpose(0, 1).unsqueeze(0)
                gqa = max(1, n_h // n_kvh)
                if gqa > 1:
                    k_4d = k_4d.repeat_interleave(gqa, dim=1)
                    v_4d = v_4d.repeat_interleave(gqa, dim=1)
                q_c = q.to(compute_dt)
                try:
                    ao = F.scaled_dot_product_attention(q_c, k_4d, v_4d, attn_mask=causal)
                except RuntimeError:
                    # Fallback when host cuDNN SDP backend mismatches (e.g. CUDA 13 + small head_dim)
                    scale = 1.0 / math.sqrt(hd)
                    sc = torch.matmul(q_c.float(), k_4d.float().transpose(-1, -2)) * scale
                    if causal.dtype == torch.bool:
                        sc = sc.masked_fill(~causal, float("-inf"))
                    else:
                        sc = sc + causal.float()
                    ao = torch.matmul(torch.softmax(sc, dim=-1), v_4d.float()).to(compute_dt)
                ao_flat = ao.transpose(1, 2).contiguous().view(1, b_len, n_h * hd)
                o_proj_out = sa.o_proj(ao_flat.squeeze(0) if hasattr(sa, "qkv_proj") else ao_flat)
                if isinstance(o_proj_out, tuple):
                    o_proj_out = o_proj_out[0]
                h = res + o_proj_out.view_as(res)

                pln_out = layer.post_attention_layernorm(h)
                hn2 = pln_out[0] if isinstance(pln_out, tuple) else pln_out
                mlp_out = layer.mlp(hn2.squeeze(0) if hasattr(sa, "qkv_proj") else hn2)
                if isinstance(mlp_out, tuple):
                    mlp_out = mlp_out[0]
                h = h + mlp_out.view_as(h)

        return b_len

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
          Scans canonical block-aligned document segments starting from `num_computed_tokens`,
          returning contiguous external hits even when documents are arbitrarily permuted!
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
        if computed >= len(tok_list):
            return 0, False

        # 1. Check live vLLM v1 canonical segment cache first (supports permuted multi-doc hits!)
        if self.enable_segment_cache:
            spans = self._segment_spans(tok_list, start_pos=computed)
            seg_matched = 0
            for _pos, seg_len, seg_hash in spans:
                if self._has_segment(seg_hash):
                    seg_matched += seg_len
                else:
                    break
            if seg_matched > 0 and self.bridge_recompute_tail_blocks > 0:
                tail_hold = self.bridge_recompute_tail_blocks * self.block_size
                if seg_matched > tail_hold:
                    seg_matched -= tail_hold
            if seg_matched > 0:
                rid = str(getattr(request_or_chunks, "request_id", ""))
                if rid:
                    self._matched_start_pos[rid] = computed
                self.external_hit_tokens += seg_matched
                self.external_hit_requests += 1
                return int(seg_matched), False

        # 2. Fall back to DiskKVCache whole-chunk lookup
        remaining = tok_list[computed:]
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
        computed = self._matched_start_pos.pop(
            rid, int(getattr(req_or_id, "num_computed_tokens", 0) or 0)
        )
        # Prefer canonical segment load plan when segments exist
        if ext > 0 and self.enable_segment_cache:
            spans = self._segment_spans(toks, start_pos=computed)
            seg_ops: List[DAGKVSegmentOp] = []
            loaded_toks = 0
            for pos, seg_len, seg_hash in spans:
                if loaded_toks >= ext:
                    break
                if self._has_segment(seg_hash):
                    b_start = pos // self.block_size
                    b_end = (pos + seg_len + self.block_size - 1) // self.block_size
                    if b_end <= len(phys_ids):
                        seg_ops.append(DAGKVSegmentOp(
                            seg_hash=seg_hash,
                            start_pos=pos,
                            length=seg_len,
                            block_ids=phys_ids[b_start:b_end],
                            is_store=False,
                            req_id=rid,
                        ))
                        loaded_toks += seg_len
                else:
                    break
            if seg_ops:
                self._pending_v1_seg_loads[rid] = seg_ops
                self._pending_req_tokens[rid] = toks
                self._pending_req_blocks[rid] = phys_ids
                return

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
        """vLLM v1 scheduler hook: packages pending loads/saves into `DAGKVConnectorMetadata`."""
        seg_ops: List[DAGKVSegmentOp] = []
        handled_rids = set()

        prompt_tokens_by_req: Dict[str, List[int]] = {}
        full_blocks_by_req: Dict[str, List[int]] = {}

        # Real vLLM 0.34.0 SchedulerOutput path (`scheduled_new_reqs`)
        new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None) or []
        for new_req in new_reqs:
            rid = str(getattr(new_req, "req_id", ""))
            toks = list(getattr(new_req, "prompt_token_ids", None) or [])
            raw_bids = getattr(new_req, "block_ids", None) or []
            phys_ids = list(raw_bids[0]) if raw_bids and isinstance(raw_bids[0], (list, tuple)) else list(raw_bids)
            if not toks or not phys_ids:
                continue

            # Attach any matched segment loads recorded in update_state_after_alloc
            load_ops = self._pending_v1_seg_loads.pop(rid, [])
            self._pending_req_tokens.pop(rid, None)
            self._pending_req_blocks.pop(rid, None)
            loaded_hashes = {op.seg_hash for op in load_ops}
            seg_ops.extend(load_ops)
            if load_ops:
                handled_rids.add(rid)
                prompt_tokens_by_req[rid] = toks
                full_blocks_by_req[rid] = phys_ids

            # Schedule canonical segment saves for any uncached document segments of this prompt!
            if self.enable_segment_cache:
                for pos, seg_len, seg_hash in self._segment_spans(toks, start_pos=0):
                    if seg_len < self.min_segment_tokens:
                        continue
                    if seg_hash in loaded_hashes or self._has_segment(seg_hash):
                        continue
                    b_start = pos // self.block_size
                    b_end = (pos + seg_len + self.block_size - 1) // self.block_size
                    if b_end <= len(phys_ids):
                        seg_ops.append(DAGKVSegmentOp(
                            seg_hash=seg_hash,
                            start_pos=pos,
                            length=seg_len,
                            block_ids=phys_ids[b_start:b_end],
                            is_store=True,
                            req_id=rid,
                        ))
                        handled_rids.add(rid)

        # Drain any remaining segment loads (e.g. unit tests calling build_connector_meta(None))
        for rid_rem, ops in self._pending_v1_seg_loads.items():
            seg_ops.extend(ops)
            if rid_rem in self._pending_req_tokens:
                prompt_tokens_by_req[rid_rem] = self._pending_req_tokens[rid_rem]
            if rid_rem in self._pending_req_blocks:
                full_blocks_by_req[rid_rem] = self._pending_req_blocks[rid_rem]
        self._pending_v1_seg_loads.clear()
        self._pending_req_tokens.clear()
        self._pending_req_blocks.clear()

        legacy_saves = {k: v for k, v in self._pending_v1_saves.items() if k not in handled_rids}
        meta = DAGKVConnectorMetadata(
            requests_to_load=dict(self._pending_v1_loads),
            requests_to_save=legacy_saves,
            segment_ops=seg_ops,
            prompt_tokens_by_req=prompt_tokens_by_req,
            full_blocks_by_req=full_blocks_by_req,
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
        if meta is None:
            return 0

        no_compile = getattr(forward_context_or_req_id, "no_compile_layers", None) or {}
        layer_names = list(no_compile.keys())
        total_loaded = 0

        # 1. Live vLLM v1 canonical segment loads with exact RoPE re-rotation R(+dst_pos)!
        load_ops = [op for op in getattr(meta, "segment_ops", []) if not op.is_store]
        if load_ops and no_compile:
            t0 = time.perf_counter()
            with _vllm_gpu_sync_allowed():
                for lname in layer_names:
                    attn = no_compile[lname]
                    kv_c = getattr(attn, "kv_cache", None)
                    if kv_c is None:
                        continue
                    if isinstance(kv_c, (list, tuple)):
                        kv_c = kv_c[0]
                    if not torch.is_tensor(kv_c) or kv_c.ndim < 4:
                        continue

                    for op in load_ops:
                        kv_pair = None
                        with _INPROC_SEG_LOCK:
                            d = _INPROC_SEG_CACHE.get(self._seg_dir)
                            if d is not None and op.seg_hash in d:
                                kv_pair = d[op.seg_hash].get(lname)
                        if kv_pair is None:
                            p = self._seg_layer_path(op.seg_hash, lname)
                            if os.path.exists(p):
                                loaded_dict = torch.load(p, map_location="cpu", weights_only=True)
                                kv_pair = (loaded_dict["k"], loaded_dict["v"])
                        if kv_pair is None:
                            continue
                        k_canon = kv_pair[0]
                        v_src = kv_pair[1]
                        if k_canon.device != kv_c.device or k_canon.dtype != kv_c.dtype:
                            k_canon = k_canon.to(device=kv_c.device, dtype=kv_c.dtype, non_blocking=True)
                        if v_src.device != kv_c.device or v_src.dtype != kv_c.dtype:
                            v_src = v_src.to(device=kv_c.device, dtype=kv_c.dtype, non_blocking=True)
                        if self.rope_rerotate and op.start_pos != 0:
                            # Re-rotate canonical pos-0 keys to target global pos `op.start_pos`: R(+start_pos) k_canon
                            k_rot = self._rotate_keys_fast(k_canon, delta=-op.start_pos)
                        else:
                            k_rot = k_canon
                        self._inject_kv_slice(
                            kv_c, k_rot, v_src, op.block_ids, op.length, self.block_size,
                            num_kv_heads=self._num_kv_heads,
                            head_dim=self._head_dim,
                            num_head_slots=self._num_head_slots,
                            kv_head_major_slots=self._kv_head_major_slots,
                        )
                        total_loaded += op.length
            self.loaded_segments += len(load_ops)
            self.total_load_ms += (time.perf_counter() - t0) * 1000.0

            # Optional 1-pass Sparse CoW Bridge Repair over loaded request-private blocks
            if self.enable_bridge_repair:
                model_exec = self._resolve_model_executable(no_compile)
                if model_exec is not None:
                    kv_layers_list: List[torch.Tensor] = []
                    for lname in layer_names:
                        kv_c = getattr(no_compile[lname], "kv_cache", None)
                        if isinstance(kv_c, (list, tuple)):
                            kv_c = kv_c[0]
                        if torch.is_tensor(kv_c) and kv_c.ndim >= 4:
                            kv_layers_list.append(kv_c)
                    req_toks_map = getattr(meta, "prompt_tokens_by_req", None) or {}
                    req_blks_map = getattr(meta, "full_blocks_by_req", None) or {}
                    ops_by_req: Dict[str, List[DAGKVSegmentOp]] = {}
                    for op in load_ops:
                        if op.req_id:
                            ops_by_req.setdefault(op.req_id, []).append(op)
                    for rid_k, rops in ops_by_req.items():
                        ptoks = req_toks_map.get(rid_k)
                        fblks = req_blks_map.get(rid_k)
                        if ptoks and fblks and kv_layers_list:
                            tr0 = time.perf_counter()
                            n_rep = self._run_sparse_cow_bridge_repair(
                                model_exec, kv_layers_list, ptoks, fblks, rops,
                            )
                            self.total_bridge_repair_ms += (time.perf_counter() - tr0) * 1000.0
                            if n_rep > 0:
                                self.repaired_bridge_tokens += n_rep
                                self.repaired_requests += 1

        # 2. Legacy DiskKVCache requests_to_load path
        if getattr(meta, "requests_to_load", None):
            layer_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for lname in layer_names:
                attn = no_compile[lname]
                kv_c = getattr(attn, "kv_cache", None)
                if kv_c is None:
                    continue
                if isinstance(kv_c, (list, tuple)):
                    kv_c = kv_c[0]
                if torch.is_tensor(kv_c) and kv_c.ndim >= 5 and kv_c.shape[0] == 2:
                    layer_pairs.append((kv_c[0].transpose(1, 2), kv_c[1].transpose(1, 2)))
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
          Extracts uncached canonical segments, un-rotates keys by `R(-src_pos)` into canonical
          position-0 coordinates on GPU, and persists them to pinned RAM / shared storage.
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
        if lname is None or not torch.is_tensor(kvl):
            return

        meta = self._connector_metadata
        store_ops = [op for op in getattr(meta, "segment_ops", []) if op.is_store] if meta is not None else []
        if store_ops:
            t0 = time.perf_counter()
            if not hasattr(self, "_pending_ready_hashes"):
                self._pending_ready_hashes: set = set()
            with _vllm_gpu_sync_allowed():
                for op in store_ops:
                    k_src, v_src, _ = self._extract_kv_slice(
                        kvl, op.block_ids, op.length, self.block_size,
                        num_kv_heads=self._num_kv_heads,
                        head_dim=self._head_dim,
                        num_head_slots=self._num_head_slots,
                        kv_head_major_slots=self._kv_head_major_slots,
                    )
                    if self.rope_rerotate and op.start_pos != 0:
                        # Un-rotate source keys to canonical pos-0: R(-start_pos) k_src
                        k_canon = self._rotate_keys_fast(k_src, delta=op.start_pos)
                    else:
                        k_canon = k_src
                    if self.cache_device == "cuda" and k_canon.is_cuda and not self.persist_to_disk:
                        k_store = k_canon.detach().clone()
                        v_store = v_src.detach().clone()
                    else:
                        k_store = k_canon.detach().to("cpu", non_blocking=False)
                        v_store = v_src.detach().to("cpu", non_blocking=False)
                        if torch.cuda.is_available():
                            try:
                                k_store = k_store.pin_memory()
                                v_store = v_store.pin_memory()
                            except Exception:
                                pass
                    with _INPROC_SEG_LOCK:
                        _INPROC_SEG_CACHE.setdefault(self._seg_dir, {}).setdefault(op.seg_hash, {})[str(lname)] = (k_store, v_store)
                    if self.persist_to_disk:
                        p = self._seg_layer_path(op.seg_hash, str(lname))
                        if not os.path.exists(p):
                            torch.save({"k": k_store.cpu(), "v": v_store.cpu()}, p)
                    self._pending_ready_hashes.add(op.seg_hash)
            self.total_save_ms += (time.perf_counter() - t0) * 1000.0
            return

        # Legacy per-layer buffer path (when using requests_to_save)
        if not hasattr(self, "_v1_layer_buffer"):
            self._v1_layer_buffer: Dict[str, torch.Tensor] = {}
        self._v1_layer_buffer[str(lname)] = kvl

    def wait_for_save(self) -> None:
        """vLLM v1 hook finalizing segment readiness markers and flushing legacy DiskKVCache saves."""
        pending_ready = getattr(self, "_pending_ready_hashes", None)
        if pending_ready:
            for sh in pending_ready:
                rp = self._seg_ready_path(sh)
                if not os.path.exists(rp):
                    with open(rp, "w", encoding="utf-8") as f:
                        f.write("1")
                    self.saved_segments += 1
            pending_ready.clear()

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
                for alias in ("DAGKVConnector", "DAGKVvLLMConnector"):
                    try:
                        factory.register_connector(
                            alias,
                            "dag_kv.integrations.vllm_plugin",
                            "DAGKVvLLMConnector",
                        )
                    except ValueError:
                        pass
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


# Direct module-level alias so vLLM 0.34+ KVConnectorFactory resolves
# `kv_connector="DAGKVConnector"` directly without requiring prior `register()`.
DAGKVConnector = DAGKVvLLMConnector
