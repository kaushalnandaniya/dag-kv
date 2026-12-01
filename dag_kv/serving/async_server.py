"""Async OpenAI-Compatible HTTP Serving Endpoint (v0.4.0).

Built on pure standard-library asyncio with zero external framework dependencies.
Endpoints:
- POST /v1/chat/completions  (SSE streaming & non-streaming, dag_chunks, sampling controls, disconnect cancellation)
- GET  /v1/models            (OpenAI model discovery)
- POST /v1/cache/prefill     (IDE / LSP pre-warming & AST delta sync)
- POST /v1/cache/invalidate  (Explicit canonical chunk eviction)
- GET  /v1/pool/stats, /stats
- GET  /metrics              (Prometheus exposition metrics)
- GET  /health, /v1/health
- OPTIONS *                  (CORS preflight)
"""

import asyncio
import json
import time
from typing import Optional
from .scheduler import ContinuousBatchingScheduler


_CORS_HEADERS = (
    b"Access-Control-Allow-Origin: *\r\n"
    b"Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    b"Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
)


class AsyncServer:
    """Async HTTP/1.1 server handling continuous batching, SSE streaming, and cache APIs."""

    def __init__(
        self,
        scheduler: ContinuousBatchingScheduler,
        host: str = "127.0.0.1",
        port: int = 8000,
        model_id: Optional[str] = None,
    ):
        self.scheduler = scheduler
        self.host = host
        self.port = port
        self.model_id = model_id or getattr(
            getattr(scheduler.engine, "config", None), "_name_or_path", "dag-kv-model"
        ) or "dag-kv-model"
        self.server: Optional[asyncio.Server] = None

    async def start(self):
        """Starts the scheduler loop and binds the TCP socket server."""
        self.scheduler.start()
        self.server = await asyncio.start_server(
            self._handle_client,
            self.host,
            self.port,
        )

    async def stop(self):
        """Stops the TCP server and continuous batching scheduler."""
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
        self.scheduler.stop()

    @staticmethod
    async def _read_body(reader: asyncio.StreamReader, headers: dict) -> bytes:
        if "chunked" in headers.get("transfer-encoding", "").lower():
            chunks = []
            while True:
                size_line = await reader.readline()
                if not size_line:
                    break
                size_str = size_line.decode("utf-8").strip().split(";", 1)[0]
                chunk_size = int(size_str, 16)
                if chunk_size == 0:
                    await reader.readline()
                    break
                data = await reader.readexactly(chunk_size)
                chunks.append(data)
                await reader.readexactly(2)  # trailing CRLF
            return b"".join(chunks)

        content_length = int(headers.get("content-length", 0))
        return await reader.readexactly(content_length) if content_length > 0 else b""

    @staticmethod
    async def _send_response(
        writer: asyncio.StreamWriter,
        status: bytes,
        body: bytes,
        content_type: bytes = b"application/json",
    ) -> None:
        resp = (
            b"HTTP/1.1 " + status + b"\r\n"
            + _CORS_HEADERS
            + b"Content-Type: " + content_type + b"\r\n"
            + b"Content-Length: " + str(len(body)).encode("utf-8") + b"\r\n"
            + b"Connection: close\r\n\r\n"
            + body
        )
        writer.write(resp)
        await writer.drain()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        active_req_id: Optional[str] = None
        try:
            line = await reader.readline()
            if not line:
                return

            req_line = line.decode("utf-8", errors="replace").strip()
            parts = req_line.split()
            if len(parts) < 2:
                return

            method, raw_path = parts[0], parts[1]
            path = raw_path.split("?", 1)[0]
            headers = {}
            while True:
                h_line = await reader.readline()
                if not h_line or h_line == b"\r\n" or h_line == b"\n":
                    break
                decoded_h = h_line.decode("utf-8", errors="replace").strip()
                if ":" in decoded_h:
                    k, v = decoded_h.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            if method == "OPTIONS":
                await self._send_response(writer, b"204 No Content", b"")
                return

            body_bytes = await self._read_body(reader, headers)

            if method == "GET" and path in ("/v1/pool/stats", "/stats"):
                bm = self.scheduler.engine.block_manager
                stats = {
                    "total_requests": self.scheduler.total_requests,
                    "total_file_hits": self.scheduler.total_file_hits,
                    "total_file_lookups": self.scheduler.total_file_lookups,
                    "completed_requests": self.scheduler.completed_requests,
                    "cancelled_requests": self.scheduler.cancelled_requests,
                    "running_batch_size": len(self.scheduler.running_batch),
                    "waiting_queue_size": self.scheduler.waiting_queue.qsize(),
                    "free_blocks": len(bm.free_blocks),
                    "evictions": bm.evictions,
                }
                await self._send_response(writer, b"200 OK", json.dumps(stats).encode("utf-8"))

            elif method == "GET" and path == "/metrics":
                metrics_txt = self.scheduler.get_prometheus_metrics().encode("utf-8")
                await self._send_response(
                    writer, b"200 OK", metrics_txt, content_type=b"text/plain; version=0.0.4; charset=utf-8"
                )

            elif method == "GET" and path in ("/health", "/v1/health"):
                await self._send_response(writer, b"200 OK", b'{"status": "ok"}')

            elif method == "GET" and path == "/v1/models":
                models_resp = {
                    "object": "list",
                    "data": [
                        {
                            "id": self.model_id,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "dag-kv",
                        }
                    ],
                }
                await self._send_response(writer, b"200 OK", json.dumps(models_resp).encode("utf-8"))

            elif method == "POST" and path == "/v1/cache/prefill":
                payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
                res = await self.scheduler.prefill_chunks(
                    chunks=payload.get("chunks"),
                    filepath=payload.get("filepath"),
                    source=payload.get("source"),
                    use_ast_delta=bool(payload.get("ast_delta", False)),
                )
                await self._send_response(writer, b"200 OK", json.dumps(res).encode("utf-8"))

            elif method == "POST" and path == "/v1/cache/invalidate":
                payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
                chunk_id = payload.get("chunk_id", "")
                ok = await self.scheduler.invalidate_chunk(chunk_id)
                await self._send_response(
                    writer, b"200 OK", json.dumps({"chunk_id": chunk_id, "evicted": ok}).encode("utf-8")
                )

            elif method == "POST" and path == "/v1/chat/completions":
                payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
                messages = payload.get("messages", [])
                max_tokens = int(payload.get("max_tokens", 16))
                temperature = float(payload.get("temperature", 0.0))
                top_p = float(payload.get("top_p", 1.0))
                top_k = int(payload.get("top_k", 0))
                repetition_penalty = float(payload.get("repetition_penalty", 1.0))
                stop = payload.get("stop")
                dag_chunks = payload.get("dag_chunks") or payload.get("documents")
                stream = bool(payload.get("stream", False))
                model_name = payload.get("model", self.model_id)

                if stream:
                    header = (
                        b"HTTP/1.1 200 OK\r\n"
                        + _CORS_HEADERS
                        + b"Content-Type: text/event-stream\r\n"
                        + b"Cache-Control: no-cache\r\n"
                        + b"Connection: close\r\n\r\n"
                    )
                    writer.write(header)
                    await writer.drain()

                    req = await self.scheduler.add_request(
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        repetition_penalty=repetition_penalty,
                        stop=stop,
                        dag_chunks=dag_chunks,
                        stream=True,
                        model=model_name,
                    )
                    active_req_id = req.request_id

                    try:
                        async for token_dict in self.scheduler.stream_tokens(req):
                            if "token" in token_dict:
                                chunk_data = {
                                    "id": f"chatcmpl-{req.request_id}",
                                    "object": "chat.completion.chunk",
                                    "created": int(time.time()),
                                    "model": model_name,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {"content": token_dict["token"]},
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                                writer.write(f"data: {json.dumps(chunk_data)}\n\n".encode("utf-8"))
                                await writer.drain()

                            if token_dict.get("done"):
                                stop_data = {
                                    "id": f"chatcmpl-{req.request_id}",
                                    "object": "chat.completion.chunk",
                                    "created": int(time.time()),
                                    "model": model_name,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {},
                                            "finish_reason": token_dict.get("finish_reason", "stop"),
                                        }
                                    ],
                                }
                                writer.write(f"data: {json.dumps(stop_data)}\n\n".encode("utf-8"))
                                writer.write(b"data: [DONE]\n\n")
                                await writer.drain()
                                active_req_id = None
                                break
                    except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
                        if active_req_id is not None:
                            self.scheduler.cancel_request(active_req_id)
                            active_req_id = None
                else:
                    resp_dict = await self.scheduler.generate_response(
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        repetition_penalty=repetition_penalty,
                        stop=stop,
                        dag_chunks=dag_chunks,
                        model=model_name,
                    )
                    await self._send_response(writer, b"200 OK", json.dumps(resp_dict).encode("utf-8"))
            else:
                await self._send_response(writer, b"404 Not Found", b'{"error": "Not Found"}')

        except (ConnectionResetError, BrokenPipeError):
            if active_req_id is not None:
                self.scheduler.cancel_request(active_req_id)
        except Exception as e:
            if active_req_id is not None:
                self.scheduler.cancel_request(active_req_id)
            try:
                err_body = json.dumps({"error": str(e)}).encode("utf-8")
                await self._send_response(writer, b"500 Internal Server Error", err_body)
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
