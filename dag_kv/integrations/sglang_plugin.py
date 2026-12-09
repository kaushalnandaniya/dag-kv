"""Zero-Fork SGLang RadixAttention & HiCache Storage Adapter for DAG-KV.

Bridges SGLang's token-indexed KV pools (`MHATokenToKVPool` `[N_tok, KVH, D]` and
`MLATokenToKVPool` `[N_tok, 1, d_c + d_r]`) and SGLang's `HiCacheStorage` tiering
interface to DAG-KV's canonical position-0 segment store:

- Un-rotates computed document segments by `R(-src_pos)` into immutable canonical
  position-0 coordinates on save (`save_segments_from_token_pool`).
- Matches arbitrarily permuted multi-document RAG / IDE segments (`0%` Radix tree hit
  -> `100%` DAG-KV canonical hit) and injects exact `R(+dst_pos)` aligned keys directly
  into SGLang's `req_to_token` physical token indices (`inject_permuted_segments`).
- For DeepSeek MLA (`MLATokenToKVPool`), leaves the `d_c`-dimensional compressed latent
  slice untouched (strictly position-invariant) and rotates ONLY the trailing `d_r`
  decoupled RoPE key slice!
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch


@dataclass
class SGLangSegmentMatch:
    """Descriptor for one matched canonical segment inside an SGLang prompt."""

    seg_hash: str
    start_pos: int
    length: int


class DAGKVSGLangHiCacheStorage:
    """SGLang `HiCacheStorage`-compatible KV backend backed by DAG-KV canonical memory."""

    def __init__(self, cache_device: str = "cpu"):
        self.cache_device = cache_device
        self._store: Dict[str, Any] = {}
        self.hits: int = 0
        self.misses: int = 0

    def exists(self, key: str) -> bool:
        ok = key in self._store
        if ok:
            self.hits += 1
        else:
            self.misses += 1
        return ok

    def get(self, key: str, target_location: Optional[torch.Tensor] = None) -> Optional[Any]:
        val = self._store.get(key)
        if val is None:
            return None
        if target_location is not None and torch.is_tensor(val):
            target_location.copy_(val.to(device=target_location.device, dtype=target_location.dtype))
            return target_location
        return val

    def set(self, key: str, value: Any) -> bool:
        if torch.is_tensor(value):
            v_store = value.detach().to(self.cache_device).clone()
            self._store[key] = v_store
        elif isinstance(value, tuple):
            self._store[key] = tuple(
                x.detach().to(self.cache_device).clone() if torch.is_tensor(x) else x
                for x in value
            )
        else:
            self._store[key] = value
        return True

    def batch_exists(self, keys: Sequence[str]) -> List[bool]:
        return [self.exists(k) for k in keys]

    def batch_get(self, keys: Sequence[str], target_locations: Optional[Sequence[Optional[torch.Tensor]]] = None) -> List[Optional[Any]]:
        if target_locations is None:
            return [self.get(k) for k in keys]
        return [self.get(k, loc) for k, loc in zip(keys, target_locations)]

    def batch_set(self, keys: Sequence[str], values: Sequence[Any]) -> bool:
        for k, v in zip(keys, values):
            self.set(k, v)
        return True

    def clear(self) -> None:
        self._store.clear()


class DAGKVSGLangRadixAdapter:
    """Zero-fork order-invariant KV segment adapter for SGLang `MHATokenToKVPool` & `MLATokenToKVPool`."""

    def __init__(
        self,
        rope_theta: float = 1000000.0,
        page_size: int = 16,
        segment_pages: int = 4,
        chunk_delimiters: Optional[List[List[int]]] = None,
        is_mla: bool = False,
        mla_kv_lora_rank: int = 512,
        mla_qk_rope_head_dim: int = 64,
        storage: Optional[DAGKVSGLangHiCacheStorage] = None,
        cache_device: Optional[str] = None,
    ):
        self.rope_theta = float(rope_theta)
        self.page_size = max(1, int(page_size))
        self.segment_pages = max(1, int(segment_pages))
        self.chunk_delimiters = [list(d) for d in (chunk_delimiters or []) if d]
        self.is_mla = bool(is_mla)
        self.mla_kv_lora_rank = int(mla_kv_lora_rank)
        self.mla_qk_rope_head_dim = int(mla_qk_rope_head_dim)
        resolved_dev = cache_device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = storage if storage is not None else DAGKVSGLangHiCacheStorage(cache_device=resolved_dev)
        self._rope_cache: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
        self.loaded_tokens: int = 0
        self.saved_segments: int = 0

    @staticmethod
    def hash_tokens(token_ids: Sequence[int]) -> str:
        arr = ",".join(str(int(x)) for x in token_ids).encode("utf-8")
        return hashlib.sha256(arr).hexdigest()

    def _rotate_keys(self, k: torch.Tensor, delta: int) -> torch.Tensor:
        """Applies exact FP32 NeoX half-rotated `R(-delta)` to `(L, H, D)` keys."""
        if delta == 0 or k.ndim != 3 or (k.shape[-1] % 2 != 0):
            return k
        d = k.shape[-1]
        key = (int(delta), d, str(k.device))
        cached = self._rope_cache.get(key)
        if cached is None:
            inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, d, 2, device=k.device, dtype=torch.float32) / float(d)))
            angles = float(delta) * inv_freq
            cos = torch.cat((torch.cos(angles), torch.cos(angles)), dim=-1).view(1, 1, d)
            sin = torch.cat((torch.sin(angles), torch.sin(angles)), dim=-1).view(1, 1, d)
            self._rope_cache[key] = (cos, sin)
        else:
            cos, sin = cached
        kf = k.float()
        half = d // 2
        k_rh = torch.cat((-kf[..., half:], kf[..., :half]), dim=-1)
        return (kf * cos - k_rh * sin).to(dtype=k.dtype)

    def segment_spans(self, token_ids: Sequence[int], start_pos: int = 0) -> List[Tuple[int, int, str]]:
        """Splits `[start_pos, aligned_end)` into page-aligned canonical `(pos, length, sha256)` spans."""
        ps = self.page_size
        n_total = len(token_ids)
        aligned_end = ((n_total - 1) // ps) * ps if n_total > ps else 0
        if aligned_end <= start_pos:
            return []

        tok_list = list(token_ids)
        boundaries = [start_pos]
        if self.chunk_delimiters:
            pos = start_pos + ps
            while pos < aligned_end:
                for delim in self.chunk_delimiters:
                    dlen = len(delim)
                    if pos + dlen <= aligned_end and tok_list[pos : pos + dlen] == delim:
                        boundaries.append(pos)
                        break
                pos += ps
        else:
            step = self.segment_pages * ps
            pos = start_pos + step
            while pos < aligned_end:
                boundaries.append(pos)
                pos += step
        if boundaries[-1] != aligned_end:
            boundaries.append(aligned_end)

        spans: List[Tuple[int, int, str]] = []
        for a, b in zip(boundaries[:-1], boundaries[1:]):
            if b > a:
                spans.append((a, b - a, self.hash_tokens(tok_list[a:b])))
        return spans

    def match_permuted_prefix(self, token_ids: Sequence[int], radix_matched_len: int = 0) -> Tuple[int, List[SGLangSegmentMatch]]:
        """Extends SGLang's `RadixCache.match_prefix` across arbitrarily reordered segments."""
        matches: List[SGLangSegmentMatch] = []
        total_ext = 0
        for pos, length, sh in self.segment_spans(token_ids, start_pos=radix_matched_len):
            if self.storage.exists(f"{sh}::ready"):
                matches.append(SGLangSegmentMatch(seg_hash=sh, start_pos=pos, length=length))
                total_ext += length
            else:
                break
        return total_ext, matches

    def save_segments_from_token_pool(
        self,
        token_ids: Sequence[int],
        pool_loc_indices: torch.Tensor,
        k_buffers_by_layer: Sequence[torch.Tensor],
        v_buffers_by_layer: Optional[Sequence[torch.Tensor]] = None,
    ) -> int:
        """Extracts uncached segments from SGLang's token-to-KV pool, un-rotating keys by `R(-src_pos)`."""
        saved = 0
        locs = pool_loc_indices.to(dtype=torch.long)
        for pos, length, sh in self.segment_spans(token_ids, start_pos=0):
            if self.storage.exists(f"{sh}::ready"):
                continue
            seg_locs = locs[pos : pos + length]
            for l_idx, k_buf in enumerate(k_buffers_by_layer):
                sl = seg_locs.to(k_buf.device)
                if self.is_mla:
                    # MLATokenToKVPool: kv_buf shape (max_tokens, 1, d_c + d_r)
                    kv_raw = k_buf.index_select(0, sl)
                    c_kv = kv_raw[..., : self.mla_kv_lora_rank]
                    k_pe = kv_raw[..., self.mla_kv_lora_rank : self.mla_kv_lora_rank + self.mla_qk_rope_head_dim]
                    k_pe_canon = self._rotate_keys(k_pe, delta=pos) if pos != 0 else k_pe
                    self.storage.set(f"{sh}::L{l_idx}", torch.cat((c_kv, k_pe_canon), dim=-1))
                else:
                    assert v_buffers_by_layer is not None
                    v_buf = v_buffers_by_layer[l_idx]
                    k_src = k_buf.index_select(0, sl)
                    v_src = v_buf.index_select(0, sl.to(v_buf.device))
                    k_canon = self._rotate_keys(k_src, delta=pos) if pos != 0 else k_src
                    self.storage.set(f"{sh}::L{l_idx}", (k_canon, v_src))
            self.storage.set(f"{sh}::ready", True)
            saved += 1
        self.saved_segments += saved
        return saved

    def inject_permuted_segments(
        self,
        matches: Sequence[SGLangSegmentMatch],
        pool_loc_indices: torch.Tensor,
        k_buffers_by_layer: Sequence[torch.Tensor],
        v_buffers_by_layer: Optional[Sequence[torch.Tensor]] = None,
    ) -> int:
        """Loads matched canonical segments into SGLang's token-to-KV pool with `R(+dst_pos)` alignment."""
        if not matches:
            return 0
        locs = pool_loc_indices.to(dtype=torch.long)
        injected = 0
        for m in matches:
            seg_locs = locs[m.start_pos : m.start_pos + m.length]
            for l_idx, k_buf in enumerate(k_buffers_by_layer):
                stored = self.storage.get(f"{m.seg_hash}::L{l_idx}")
                if stored is None:
                    continue
                sl = seg_locs.to(k_buf.device)
                if self.is_mla:
                    kv_c = stored.to(device=k_buf.device, dtype=k_buf.dtype)
                    c_kv = kv_c[..., : self.mla_kv_lora_rank]
                    k_pe_c = kv_c[..., self.mla_kv_lora_rank : self.mla_kv_lora_rank + self.mla_qk_rope_head_dim]
                    k_pe_dst = self._rotate_keys(k_pe_c, delta=-m.start_pos) if m.start_pos != 0 else k_pe_c
                    k_buf.index_copy_(0, sl, torch.cat((c_kv, k_pe_dst), dim=-1))
                else:
                    assert v_buffers_by_layer is not None
                    v_buf = v_buffers_by_layer[l_idx]
                    kc, vc = stored
                    kc_d = kc.to(device=k_buf.device, dtype=k_buf.dtype)
                    vc_d = vc.to(device=v_buf.device, dtype=v_buf.dtype)
                    k_dst = self._rotate_keys(kc_d, delta=-m.start_pos) if m.start_pos != 0 else kc_d
                    k_buf.index_copy_(0, sl, k_dst)
                    v_buf.index_copy_(0, sl.to(v_buf.device), vc_d)
            injected += m.length
        self.loaded_tokens += injected
        return injected
