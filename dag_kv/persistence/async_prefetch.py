"""Async CUDA-Stream Tier-3/Tier-4 KV Prefetch Pipeline for DAG-KV.

Overlaps Tier-2 (Pinned RAM), Tier-3 (NVMe safetensors), and Tier-4 (Cluster HTTP /
Redis / S3 / NIXL RDMA) chunk loads with GPU compute using:
  1. Background I/O worker pool reading & deserializing chunk tensors into pinned CPU memory.
  2. Dedicated CUDA copy stream (`torch.cuda.Stream`) issuing `non_blocking=True` H2D DMA.
  3. Per-chunk `torch.cuda.Event` synchronization (`current_stream.wait_event(ev)`),
     avoiding expensive global `torch.cuda.synchronize()` barriers.
"""

from concurrent.futures import Future, ThreadPoolExecutor
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple
import torch

from dag_kv.core.sink_canonicalizer import CanonicalChunk
from dag_kv.persistence.disk_cache import DiskKVCache


class AsyncTierPrefetcher:
    """Overlaps Tier-2/3/4 chunk fetches and pinned H2D DMA with active GPU compute."""

    def __init__(
        self,
        disk_cache: DiskKVCache,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float16,
        max_workers: int = 4,
    ):
        self.disk_cache = disk_cache
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.dtype = dtype
        self._executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="dagkv_prefetch")
        self._copy_stream = (
            torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        )
        self._lock = threading.Lock()
        self._inflight: Dict[str, Future] = {}

        # Telemetry
        self.prefetches_submitted: int = 0
        self.prefetch_hits: int = 0
        self.prefetch_misses: int = 0
        self.total_dma_ms: float = 0.0
        self.bytes_transferred: int = 0

    def _load_and_dma_chunk(
        self,
        chunk_id: str,
        target_device: torch.device,
        target_dtype: torch.dtype,
    ) -> Tuple[Optional[CanonicalChunk], Optional[Any]]:
        """Worker routine: loads chunk from Tier-2/3/4 and schedules async H2D DMA on copy_stream."""
        t0 = time.perf_counter()
        # Load onto CPU first (pinned if CUDA target for true async DMA)
        chunk_cpu = self.disk_cache.load_chunk(chunk_id, device="cpu", dtype=target_dtype)
        if chunk_cpu is None:
            with self._lock:
                self.prefetch_misses += 1
            return None, None

        n_bytes = 0
        for ten in (chunk_cpu.k_cache, chunk_cpu.v_cache, chunk_cpu.q_probe, chunk_cpu.k_probe, chunk_cpu.lse_layer1):
            if ten is not None:
                n_bytes += ten.numel() * ten.element_size()

        if target_device.type != "cuda":
            with self._lock:
                self.prefetch_hits += 1
                self.bytes_transferred += n_bytes
                self.total_dma_ms += (time.perf_counter() - t0) * 1000.0
            return chunk_cpu, None

        # Pin CPU tensors and issue non-blocking H2D DMA on dedicated copy stream
        stream = self._copy_stream
        if stream is None or stream.device != target_device:
            stream = torch.cuda.Stream(device=target_device)

        def _to_gpu_async(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t is None:
                return None
            if t.device.type == "cpu" and not t.is_pinned():
                try:
                    t = t.pin_memory()
                except Exception:
                    pass
            return t.to(device=target_device, non_blocking=True)

        with torch.cuda.stream(stream):
            k_gpu = _to_gpu_async(chunk_cpu.k_cache)
            v_gpu = _to_gpu_async(chunk_cpu.v_cache)
            tids_gpu = _to_gpu_async(chunk_cpu.token_ids)
            cpos_gpu = _to_gpu_async(chunk_cpu.canonical_positions)
            lse_gpu = _to_gpu_async(chunk_cpu.lse_local)
            qp_gpu = _to_gpu_async(chunk_cpu.q_probe)
            kp_gpu = _to_gpu_async(chunk_cpu.k_probe)
            lse1_gpu = _to_gpu_async(chunk_cpu.lse_layer1)
            done_event = torch.cuda.Event()
            done_event.record(stream)

        gpu_chunk = CanonicalChunk(
            chunk_id=chunk_cpu.chunk_id,
            token_ids=tids_gpu,
            k_cache=k_gpu,
            v_cache=v_gpu,
            lse_local=lse_gpu,
            canonical_positions=cpos_gpu,
            length=chunk_cpu.length,
            metadata=chunk_cpu.metadata,
            q_probe=qp_gpu,
            k_probe=kp_gpu,
            lse_layer1=lse1_gpu,
            _device=target_device,
            _dtype=target_dtype,
        )
        with self._lock:
            self.prefetch_hits += 1
            self.bytes_transferred += n_bytes
            self.total_dma_ms += (time.perf_counter() - t0) * 1000.0
        return gpu_chunk, done_event

    def prefetch_chunks(
        self,
        chunk_ids: Iterable[str],
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> List[str]:
        """Submits non-blocking background prefetch + H2D DMA jobs for `chunk_ids`."""
        tgt_dev = torch.device(device) if device is not None else self.device
        tgt_dt = dtype if dtype is not None else self.dtype
        submitted: List[str] = []
        with self._lock:
            for cid in chunk_ids:
                if cid in self._inflight:
                    continue
                fut = self._executor.submit(self._load_and_dma_chunk, cid, tgt_dev, tgt_dt)
                self._inflight[cid] = fut
                self.prefetches_submitted += 1
                submitted.append(cid)
        return submitted

    def wait_chunk(self, chunk_id: str, timeout: Optional[float] = None) -> Optional[CanonicalChunk]:
        """Waits for a prefetched chunk and orders its DMA event onto the current CUDA stream."""
        with self._lock:
            fut = self._inflight.pop(chunk_id, None)
        if fut is None:
            chunk, ev = self._load_and_dma_chunk(chunk_id, self.device, self.dtype)
        else:
            chunk, ev = fut.result(timeout=timeout)
        if ev is not None and chunk is not None and self.device.type == "cuda":
            torch.cuda.current_stream(self.device).wait_event(ev)
        return chunk

    def prefetch_and_register(
        self,
        engine: Any,
        chunk_ids: List[str],
    ) -> Dict[str, CanonicalChunk]:
        """Prefetches missing chunks asynchronously and registers them into `engine`."""
        to_fetch = [
            cid for cid in chunk_ids
            if not (cid in engine._chunk_cache and cid in engine.block_manager.canonical_registry)
        ]
        self.prefetch_chunks(to_fetch, device=engine.device, dtype=engine.dtype)

        resolved: Dict[str, CanonicalChunk] = {}
        for cid in chunk_ids:
            if cid in engine._chunk_cache and cid in engine.block_manager.canonical_registry:
                resolved[cid] = engine._chunk_cache[cid]
                continue
            chunk = self.wait_chunk(cid)
            if chunk is None:
                continue
            if chunk.k_cache is not None and chunk.v_cache is not None:
                if cid not in engine.block_manager.canonical_registry:
                    engine.block_manager.register_canonical_chunk(chunk)
                chunk.release_full_kv(engine.block_manager)
            engine._chunk_cache[cid] = chunk
            resolved[cid] = chunk
        return resolved

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "device": str(self.device),
                "has_copy_stream": self._copy_stream is not None,
                "prefetches_submitted": self.prefetches_submitted,
                "prefetch_hits": self.prefetch_hits,
                "prefetch_misses": self.prefetch_misses,
                "bytes_transferred": self.bytes_transferred,
                "total_dma_ms": round(self.total_dma_ms, 2),
                "inflight": len(self._inflight),
            }

    def close(self) -> None:
        self._executor.shutdown(wait=True)
