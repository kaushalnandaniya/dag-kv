"""DAG-KV OpenAI-Compatible Serving Endpoints (/v1/chat/completions).

Cleanly decoupled from `benchmarks/` — delegates to `AutoDAGKVEngine`,
`ContinuousBatchingScheduler`, and `AsyncServer`, while retaining backward-compatible
`DAGKVService` and `create_http_server` helpers for synchronous callers.
"""

import json
import threading
import time
from typing import Dict, List, Optional, Tuple
import uuid
import torch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from dag_kv.models import AutoDAGKVEngine
from dag_kv.serving.async_server import AsyncServer
from dag_kv.serving.scheduler import ContinuousBatchingScheduler, parse_files_and_query


class DAGKVService:
    """Manages canonical file KV blocks, LRU eviction, and DAG stitching for HTTP requests."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        max_num_blocks: int = 768,
        engine: Optional[object] = None,
        sharded: bool = False,
        quantization: str = "none",
        block_size: int = 16,
    ):
        if engine is not None:
            self.engine = engine
        else:
            self.engine = AutoDAGKVEngine.from_pretrained(
                model_name,
                max_num_blocks=max_num_blocks,
                quantization=quantization,
                block_size=block_size,
                sharded=sharded,
            )

        self._lock = threading.RLock()
        self.total_requests = 0
        self.total_file_hits = 0
        self.total_file_lookups = 0

    def _parse_files_and_query(
        self, messages: List[Dict[str, str]], explicit_chunks: Optional[List[str]] = None
    ) -> Tuple[List[str], str]:
        return parse_files_and_query(messages, explicit_chunks=explicit_chunks)

    @torch.inference_mode()
    def chat_completion(self, payload: Dict) -> Dict:
        t_start = time.perf_counter()
        messages = payload.get("messages", [])
        max_tokens = int(payload.get("max_tokens", 16))
        dag_chunks = payload.get("dag_chunks") or payload.get("documents")

        file_segments, query_str = self._parse_files_and_query(messages, explicit_chunks=dag_chunks)

        with self._lock:
            self.total_requests += 1
            active_chunks = []
            hits = 0

            t_prefill_start = time.perf_counter()
            for seg in file_segments:
                self.total_file_lookups += 1
                tok_ids = torch.tensor(
                    self.engine.tokenizer.encode(seg, add_special_tokens=False),
                    dtype=torch.int64,
                    device=self.engine.device,
                )
                h_key = self.engine.canonicalizer.compute_chunk_hash(tok_ids)
                if h_key in self.engine._chunk_cache and h_key in self.engine.block_manager.canonical_registry:
                    chunk = self.engine._chunk_cache[h_key]
                    self.engine.block_manager.touch(h_key)
                    hits += 1
                    self.total_file_hits += 1
                else:
                    chunk = self.engine.prefill_canonical_chunk(tok_ids)
                active_chunks.append(chunk)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - t_prefill_start) * 1000.0

            t_stitch_start = time.perf_counter()
            req_id = f"req_{uuid.uuid4().hex[:8]}"
            table, doc_tokens = self.engine.assemble_prompt_dag(active_chunks, seq_id=req_id)
            try:
                q_ids = self.engine.tokenizer.encode(query_str, add_special_tokens=False) if query_str else []
                cur_pos = len(doc_tokens)
                if len(q_ids) > 1 and hasattr(self.engine, "repair_and_prefill_suffix"):
                    logits, _ = self.engine.repair_and_prefill_suffix(table, active_chunks, q_ids, start_pos=cur_pos)
                    cur_pos += len(q_ids)
                else:
                    if len(active_chunks) > 1:
                        self.engine.repair_bridge_tokens(table, active_chunks)
                    if len(q_ids) > 1 and hasattr(self.engine, "append_and_prefill_tokens"):
                        logits = self.engine.append_and_prefill_tokens(table, q_ids, start_pos=cur_pos)
                        cur_pos += len(q_ids)
                    elif len(q_ids) == 1:
                        logits = self.engine.append_and_decode(table, token_id=q_ids[0], current_pos=cur_pos)
                        cur_pos += 1
                    else:
                        init_tok = doc_tokens[-1] if doc_tokens else 0
                        logits = self.engine.append_and_decode(table, token_id=init_tok, current_pos=cur_pos)
                        cur_pos += 1

                gen_ids = []
                eos_id = getattr(self.engine.tokenizer, "eos_token_id", None)
                for step in range(max_tokens):
                    next_tok = int(torch.argmax(logits, dim=-1).item())
                    gen_ids.append(next_tok)
                    if next_tok == eos_id or step == max_tokens - 1:
                        break
                    logits = self.engine.append_and_decode(table, token_id=next_tok, current_pos=cur_pos)
                    cur_pos += 1
            finally:
                if hasattr(self.engine, "free_sequence"):
                    self.engine.free_sequence(table)
                else:
                    self.engine.block_manager.free_sequence(table)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            stitch_decode_ms = (time.perf_counter() - t_stitch_start) * 1000.0
            total_ms = (time.perf_counter() - t_start) * 1000.0

        answer_text = self.engine.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        evictions_count = self.engine.block_manager.evictions
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:10]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": payload.get("model", "dag-kv"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer_text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(doc_tokens) + len(q_ids),
                "completion_tokens": len(gen_ids),
                "total_tokens": len(doc_tokens) + len(q_ids) + len(gen_ids),
            },
            "dag_kv_telemetry": {
                "files_attached": len(file_segments),
                "canonical_file_hits": hits,
                "canonical_hit_rate": round(hits / max(1, len(file_segments)) * 100.0, 1),
                "prefill_ms": round(prefill_ms, 1),
                "stitch_and_decode_ms": round(stitch_decode_ms, 1),
                "total_latency_ms": round(total_ms, 1),
                "lru_evictions_total": evictions_count,
            },
        }


def create_http_server(service: DAGKVService, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path in ("/health", "/v1/health"):
                body = b'{"status": "ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path in ("/v1/pool/stats", "/stats"):
                bm = service.engine.block_manager
                body = json.dumps({
                    "total_requests": service.total_requests,
                    "total_file_hits": service.total_file_hits,
                    "total_file_lookups": service.total_file_lookups,
                    "free_blocks": len(bm.free_blocks),
                    "lru_evictions": bm.evictions,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path == "/v1/chat/completions":
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                resp = service.chat_completion(payload)
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    return ThreadingHTTPServer((host, port), Handler)
