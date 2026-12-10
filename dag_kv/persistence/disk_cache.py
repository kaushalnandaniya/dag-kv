"""NVMe / SSD Disk KV Persistence & 3-Tier Offloading for Canonical Chunks.

Features (v0.4.0):
- Zero-copy safetensors NVMe serialization with PyTorch fallback.
- Model/quantization/sink namespace isolation preventing cross-model cache collisions.
- Compact Layer-1-only LSE + Q1 probe persistence (~28x smaller LSE metadata).
- Real `on_evict(block_manager, chunk_id)` lazy spilling from VRAM to NVMe (saving
  already-quantized packed blocks + scales when evicted under memory pressure).
- LRU disk byte quota (`max_disk_bytes`) preventing unbounded disk growth.
- Optional Tier-2 `PinnedCPUPool` async DMA staging on reload.
"""

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Union
import torch

from dag_kv.core.sink_canonicalizer import CanonicalChunk
from dag_kv.observability.tracing import trace_span

_HAS_SAFETENSORS = False
try:
    import safetensors.torch
    _HAS_SAFETENSORS = True
except ImportError:
    _HAS_SAFETENSORS = False


class DiskKVCache:
    """Manages persistent 4-tier canonical chunk storage (Pinned RAM -> NVMe -> Cluster Fabric)."""

    SCHEMA_VERSION: str = "1.0"

    def __init__(
        self,
        cache_dir: Optional[Union[str, Path]] = None,
        namespace: Optional[str] = None,
        max_disk_bytes: Optional[int] = None,
        pinned_pool: Optional[Any] = None,
        store_layer1_lse_only: bool = True,
        remote_store: Optional[Any] = None,
        remote_write_through: bool = True,
        lazy_spill: bool = False,
    ):
        if cache_dir is None:
            base_dir = Path.home() / ".cache" / "dag-kv" / "canonical_chunks"
        else:
            base_dir = Path(cache_dir)

        self.namespace = namespace
        self.cache_dir = (base_dir / namespace) if namespace else base_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_disk_bytes = max_disk_bytes
        self.pinned_pool = pinned_pool
        self.store_layer1_lse_only = store_layer1_lse_only
        self.remote_store = remote_store
        self.remote_write_through = remote_write_through
        self.lazy_spill = lazy_spill

        self._meta_file = self.cache_dir / "index.json"
        self._index: Dict[str, Dict] = self._load_index()
        self.disk_evictions: int = 0
        self.spill_writes: int = 0
        self.spill_loads: int = 0
        self.remote_hits: int = 0
        self.remote_puts: int = 0

    @classmethod
    def _validate_and_migrate_meta(cls, meta: Dict[str, Any]) -> Dict[str, Any]:
        """Validates frozen schema version and migrates legacy v0.x metadata entries."""
        out = dict(meta)
        ver = str(out.get("schema_version", "0.9"))
        if ver.split(".")[0] not in ("0", "1"):
            raise ValueError(f"Unsupported DAG-KV disk schema version: {ver} (expected 1.x)")
        out["schema_version"] = cls.SCHEMA_VERSION
        return out

    def _load_index(self) -> Dict[str, Dict]:
        if self._meta_file.exists():
            try:
                with open(self._meta_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save_index(self):
        try:
            with open(self._meta_file, "w", encoding="utf-8") as f:
                json.dump(self._index, f, indent=2)
        except Exception:
            pass

    def _get_chunk_path(self, chunk_id: str) -> Path:
        ext = ".safetensors" if _HAS_SAFETENSORS else ".pt"
        return self.cache_dir / f"{chunk_id}{ext}"

    def total_disk_bytes(self) -> int:
        total = 0
        for entry in self._index.values():
            size = entry.get("size_bytes")
            if isinstance(size, int):
                total += size
            else:
                p = Path(entry.get("path", ""))
                if p.exists():
                    total += p.stat().st_size
        return total

    def _enforce_disk_quota(self, protected_id: Optional[str] = None) -> int:
        if self.max_disk_bytes is None or self.max_disk_bytes <= 0:
            return 0
        evicted = 0
        while self.total_disk_bytes() > self.max_disk_bytes:
            # Find coldest entry by last_accessed (or created_at)
            candidates = [
                (meta.get("last_accessed", meta.get("created_at", 0.0)), cid)
                for cid, meta in self._index.items()
                if cid != protected_id
            ]
            if not candidates:
                break
            candidates.sort(key=lambda x: x[0])
            _, coldest_id = candidates[0]
            if self.delete_chunk(coldest_id):
                evicted += 1
                self.disk_evictions += 1
            else:
                break
        return evicted

    def has_chunk(self, chunk_id: str) -> bool:
        """Returns True if the chunk is present in Tier-2 RAM, Tier-3 NVMe, or Tier-4 Cluster Fabric."""
        if self.pinned_pool is not None and self.pinned_pool.has_chunk(chunk_id):
            return True
        path_st = self.cache_dir / f"{chunk_id}.safetensors"
        path_pt = self.cache_dir / f"{chunk_id}.pt"
        if path_st.exists() or path_pt.exists():
            return True
        if self.remote_store is not None:
            try:
                return bool(self.remote_store.has_chunk(chunk_id))
            except Exception:
                return False
        return False

    def save_chunk(self, chunk: CanonicalChunk, metadata: Optional[Dict] = None) -> Path:
        """Serializes and saves a CanonicalChunk to disk (with compact Layer-1 LSE + Q1 probe)."""
        chunk_path = self._get_chunk_path(chunk.chunk_id)
        k_tensor = chunk.k_cache
        v_tensor = chunk.v_cache
        if k_tensor is None or v_tensor is None:
            raise ValueError(f"Cannot persist chunk {chunk.chunk_id}: no KV tensors materialized or pool-backed")

        tensors: Dict[str, torch.Tensor] = {
            "k_cache": k_tensor.detach().cpu().contiguous(),
            "v_cache": v_tensor.detach().cpu().contiguous(),
            "token_ids": chunk.token_ids.detach().cpu().contiguous(),
            "canonical_positions": chunk.canonical_positions.detach().cpu().contiguous(),
        }

        if self.store_layer1_lse_only:
            try:
                tensors["lse_layer1"] = chunk.get_layer1_lse().detach().cpu().to(torch.float32).contiguous()
            except Exception:
                if chunk.lse_local is not None:
                    tensors["lse_local"] = chunk.lse_local.detach().cpu().contiguous()
        elif chunk.lse_local is not None:
            tensors["lse_local"] = chunk.lse_local.detach().cpu().contiguous()

        if chunk.q_probe is not None:
            tensors["q_probe"] = chunk.q_probe.detach().cpu().contiguous()

        now = time.time()
        meta_dict = {
            "schema_version": self.SCHEMA_VERSION,
            "chunk_id": chunk.chunk_id,
            "length": str(chunk.length),
            "created_at": str(now),
            "format": "fp_compact",
        }
        if self.namespace:
            meta_dict["namespace"] = self.namespace
        if metadata:
            meta_dict.update({k: str(v) for k, v in metadata.items()})

        if _HAS_SAFETENSORS:
            safetensors.torch.save_file(tensors, str(chunk_path), metadata=meta_dict)
        else:
            torch.save({"tensors": tensors, "meta": meta_dict}, chunk_path)

        size_bytes = chunk_path.stat().st_size if chunk_path.exists() else 0
        self._index[chunk.chunk_id] = {
            "schema_version": self.SCHEMA_VERSION,
            "length": chunk.length,
            "path": str(chunk_path),
            "created_at": now,
            "last_accessed": now,
            "size_bytes": size_bytes,
            "format": "fp_compact",
        }
        if self.remote_store is not None and self.remote_write_through and chunk_path.exists():
            try:
                self.remote_store.put_chunk(chunk.chunk_id, chunk_path.read_bytes(), meta_dict)
                self.remote_puts += 1
            except Exception:
                pass
        self._enforce_disk_quota(protected_id=chunk.chunk_id)
        self._save_index()
        return chunk_path

    def load_chunk(
        self,
        chunk_id: str,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Optional[CanonicalChunk]:
        """Loads a CanonicalChunk from Tier-2 PinnedCPUPool or NVMe disk into target device."""
        target_dev = torch.device(device) if device is not None else torch.device("cpu")

        # Check Tier-2 pinned RAM pool first
        if self.pinned_pool is not None and self.pinned_pool.has_chunk(chunk_id):
            return self.pinned_pool.get_chunk(chunk_id, device=target_dev, dtype=dtype)

        path_st = self.cache_dir / f"{chunk_id}.safetensors"
        path_pt = self.cache_dir / f"{chunk_id}.pt"

        file_meta: Dict = {}
        if not (path_st.exists() or path_pt.exists()) and self.remote_store is not None:
            # Tier-4 Cluster Fabric fetch + promote to local NVMe cache
            with trace_span("dagkv.tier4_remote_fetch", {"chunk_id": chunk_id, "namespace": self.namespace or "default"}) as sp:
                fetched = self.remote_store.get_chunk(chunk_id)
                sp.set_attribute("hit", fetched is not None)
            if fetched is not None:
                raw_bytes, rmeta = fetched
                rmeta = self._validate_and_migrate_meta(rmeta)
                dest_path = path_st if _HAS_SAFETENSORS else path_pt
                dest_path.write_bytes(raw_bytes)
                now = time.time()
                self._index[chunk_id] = {
                    "schema_version": self.SCHEMA_VERSION,
                    "length": int(rmeta.get("length", 0)),
                    "path": str(dest_path),
                    "created_at": float(rmeta.get("created_at", now)),
                    "last_accessed": now,
                    "size_bytes": len(raw_bytes),
                    "quantization": str(rmeta.get("quantization", "none")),
                    "format": str(rmeta.get("format", "fp_compact")),
                }
                self.remote_hits += 1
                self._enforce_disk_quota(protected_id=chunk_id)
                self._save_index()

        if path_st.exists() and _HAS_SAFETENSORS:
            tensors = safetensors.torch.load_file(str(path_st), device="cpu")
            entry = dict(self._index.get(chunk_id, {}))
            if not entry or "quantization" not in entry:
                try:
                    with safetensors.safe_open(str(path_st), framework="pt", device="cpu") as sf:
                        st_meta = sf.metadata() or {}
                    for k, v in st_meta.items():
                        entry.setdefault(k, v)
                except Exception:
                    pass
            length = int(
                entry.get(
                    "length",
                    tensors["token_ids"].shape[0]
                    if "token_ids" in tensors
                    else (tensors["k_stored"].shape[2] if "k_stored" in tensors else 0),
                )
            )
            file_meta = self._validate_and_migrate_meta(entry)
        elif path_pt.exists():
            data = torch.load(path_pt, map_location="cpu", weights_only=False)
            tensors = data["tensors"]
            file_meta = self._validate_and_migrate_meta(data.get("meta", {}))
            length = int(
                file_meta.get(
                    "length",
                    tensors["token_ids"].shape[0]
                    if "token_ids" in tensors
                    else (tensors["k_stored"].shape[2] if "k_stored" in tensors else 0),
                )
            )
        else:
            return None

        if chunk_id in self._index:
            self._index[chunk_id]["last_accessed"] = time.time()

        # Handle quantized spill format (saved via on_evict)
        if "k_stored" in tensors and "v_stored" in tensors:
            quant_mode = file_meta.get("quantization", "none")
            preq = {
                "quantization": quant_mode,
                "k_stored": tensors["k_stored"],
                "v_stored": tensors["v_stored"],
                "k_scales": tensors.get("k_scales"),
                "v_scales": tensors.get("v_scales"),
            }
            meta_out = dict(file_meta)
            if isinstance(file_meta.get("user_metadata"), dict):
                for uk, uv in file_meta["user_metadata"].items():
                    meta_out.setdefault(uk, uv)
            meta_out["_prequantized"] = preq
            lse_l1 = tensors.get("lse_layer1")
            tok_ids = tensors.get("token_ids", torch.zeros((length,), dtype=torch.int64))
            canon_pos = tensors.get("canonical_positions", torch.arange(4, 4 + length, dtype=torch.long))
            q_probe_raw = tensors.get("q_probe")
            target_q_dtype = dtype if dtype is not None else (q_probe_raw.dtype if q_probe_raw is not None else torch.float16)
            self.spill_loads += 1
            return CanonicalChunk(
                chunk_id=chunk_id,
                token_ids=tok_ids.to(target_dev, dtype=torch.int64),
                k_cache=None,
                v_cache=None,
                lse_local=lse_l1.to(target_dev, dtype=torch.float32) if lse_l1 is not None else None,
                canonical_positions=canon_pos.to(target_dev, dtype=torch.long),
                length=length,
                metadata=meta_out,
                q_probe=q_probe_raw.to(target_dev, dtype=target_q_dtype) if q_probe_raw is not None else None,
                lse_layer1=lse_l1.to(target_dev, dtype=torch.float32) if lse_l1 is not None else None,
                _device=target_dev,
                _dtype=target_q_dtype,
            )

        target_dtype = dtype if dtype is not None else tensors["k_cache"].dtype
        lse_local_t = tensors.get("lse_local")
        lse_l1_t = tensors.get("lse_layer1")
        q_probe_t = tensors.get("q_probe")

        k_t = tensors["k_cache"]
        v_t = tensors["v_cache"]
        l1_idx = min(1, k_t.shape[0] - 1)
        k_probe_t = k_t[l1_idx]

        cpu_chunk = CanonicalChunk(
            chunk_id=chunk_id,
            token_ids=tensors["token_ids"],
            k_cache=k_t,
            v_cache=v_t,
            lse_local=lse_local_t if lse_local_t is not None else lse_l1_t,
            canonical_positions=tensors["canonical_positions"],
            length=length,
            metadata=file_meta,
            q_probe=q_probe_t,
            k_probe=k_probe_t,
            lse_layer1=lse_l1_t if lse_l1_t is not None else (
                lse_local_t[l1_idx] if (lse_local_t is not None and lse_local_t.dim() == 3) else lse_local_t
            ),
        )

        if self.pinned_pool is not None and target_dev.type == "cuda":
            return self.pinned_pool.stage_and_transfer(cpu_chunk, device=target_dev, dtype=target_dtype)

        return CanonicalChunk(
            chunk_id=chunk_id,
            token_ids=cpu_chunk.token_ids.to(target_dev),
            k_cache=cpu_chunk.k_cache.to(target_dev, dtype=target_dtype),
            v_cache=cpu_chunk.v_cache.to(target_dev, dtype=target_dtype),
            lse_local=cpu_chunk.lse_local.to(target_dev, dtype=torch.float32) if cpu_chunk.lse_local is not None else None,
            canonical_positions=cpu_chunk.canonical_positions.to(target_dev),
            length=length,
            metadata=file_meta,
            q_probe=cpu_chunk.q_probe.to(target_dev, dtype=target_dtype) if cpu_chunk.q_probe is not None else None,
            k_probe=cpu_chunk.k_probe.to(target_dev, dtype=target_dtype) if cpu_chunk.k_probe is not None else None,
            lse_layer1=cpu_chunk.lse_layer1.to(target_dev, dtype=torch.float32) if cpu_chunk.lse_layer1 is not None else None,
        )

    def delete_chunk(self, chunk_id: str) -> bool:
        """Deletes a cached chunk from disk."""
        deleted = False
        for ext in (".safetensors", ".pt"):
            p = self.cache_dir / f"{chunk_id}{ext}"
            if p.exists():
                p.unlink()
                deleted = True
        self._index.pop(chunk_id, None)
        self._save_index()
        if self.remote_store is not None:
            try:
                if self.remote_store.delete_chunk(chunk_id):
                    deleted = True
            except Exception:
                pass
        return deleted

    def list_cached_chunks(self) -> List[str]:
        """Returns list of chunk IDs persisted in cache."""
        return list(self._index.keys())

    def clear(self) -> int:
        """Removes all cached chunk files and resets index."""
        count = 0
        for p in self.cache_dir.glob("*.safetensors"):
            p.unlink()
            count += 1
        for p in self.cache_dir.glob("*.pt"):
            p.unlink()
            count += 1
        self._index.clear()
        self._save_index()
        return count

    def on_evict(self, block_manager, chunk_id: str) -> None:
        """Lazily spills an evicted VRAM canonical chunk (quantized blocks + companion meta) to NVMe."""
        if self.has_chunk(chunk_id):
            return
        extracted = block_manager.extract_chunk_quantized_tensors(chunk_id)
        if extracted is None:
            return

        length = block_manager.canonical_lengths.get(chunk_id, int(extracted["k_stored"].shape[2]))
        spill_meta = (
            block_manager.get_chunk_spill_meta(chunk_id)
            if hasattr(block_manager, "get_chunk_spill_meta")
            else None
        )
        user_meta: Dict[str, str] = {}
        if isinstance(spill_meta, dict):
            for key in ("token_ids", "canonical_positions", "lse_layer1", "q_probe"):
                val = spill_meta.get(key)
                if torch.is_tensor(val):
                    extracted[key] = val.detach().cpu().contiguous()
            if isinstance(spill_meta.get("user_metadata"), dict):
                user_meta = {str(k): str(v) for k, v in spill_meta["user_metadata"].items()}

        chunk_path = self._get_chunk_path(chunk_id)
        now = time.time()
        meta_dict = {
            "schema_version": self.SCHEMA_VERSION,
            "chunk_id": chunk_id,
            "length": str(length),
            "quantization": str(block_manager.quantization),
            "created_at": str(now),
            "format": "quant_spill",
        }
        if self.namespace:
            meta_dict["namespace"] = self.namespace
        for uk, uv in user_meta.items():
            meta_dict.setdefault(uk, uv)

        if _HAS_SAFETENSORS:
            safetensors.torch.save_file(extracted, str(chunk_path), metadata=meta_dict)
        else:
            torch.save({"tensors": extracted, "meta": meta_dict}, chunk_path)

        size_bytes = chunk_path.stat().st_size if chunk_path.exists() else 0
        self._index[chunk_id] = {
            "schema_version": self.SCHEMA_VERSION,
            "length": length,
            "path": str(chunk_path),
            "created_at": now,
            "last_accessed": now,
            "size_bytes": size_bytes,
            "quantization": str(block_manager.quantization),
            "format": "quant_spill",
            "has_companion_meta": spill_meta is not None,
            "user_metadata": user_meta,
        }
        if self.remote_store is not None and self.remote_write_through and chunk_path.exists():
            try:
                self.remote_store.put_chunk(chunk_id, chunk_path.read_bytes(), meta_dict)
                self.remote_puts += 1
            except Exception:
                pass
        self.spill_writes += 1
        self._enforce_disk_quota(protected_id=chunk_id)
        self._save_index()
