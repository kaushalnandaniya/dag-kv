"""Model Context Protocol (MCP) JSON-RPC 2.0 Stdio Server for DAG-KV.

Exposes DAG-KV canonical chunk caching, AST-delta code sync, invalidation,
cache telemetry, and order-invariant stitched querying to any MCP-compatible
IDE or agent (Claude Code, Cursor, Cline, OpenHands) with zero extra dependencies.

Launch via CLI:
    dag-kv mcp --model Qwen/Qwen2.5-3B-Instruct --quantization k8v4
"""

import json
import sys
from typing import Any, Dict, IO, List, Optional

from dag_kv.chunkers.ast_chunker import ASTDeltaCache


MCP_PROTOCOL_VERSION = "2024-11-05"

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "dagkv_prefill_chunk",
        "description": "Prefills and caches a canonical position-zero document or code chunk in read-only DAG-KV memory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Raw document or source code content to canonicalize."},
                "metadata": {"type": "object", "description": "Optional metadata dictionary (e.g. filepath, doc_id)."},
            },
            "required": ["text"],
        },
    },
    {
        "name": "dagkv_sync_file_ast",
        "description": "Synchronizes an edited source code file using multi-language AST-delta caching, reusing unchanged functions/classes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "filepath": {"type": "string", "description": "Path/filename (extension determines language parser)."},
                "source_code": {"type": "string", "description": "Full current contents of the source file."},
            },
            "required": ["filepath", "source_code"],
        },
    },
    {
        "name": "dagkv_invalidate_chunk",
        "description": "Evicts a stale canonical chunk by its SHA256 chunk_id from VRAM and disk.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "chunk_id": {"type": "string", "description": "Canonical chunk_id returned by prefill or AST sync."},
            },
            "required": ["chunk_id"],
        },
    },
    {
        "name": "dagkv_cache_stats",
        "description": "Returns live DAG-KV block utilization, cached chunk count, and AST sync statistics.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "dagkv_query_dag",
        "description": "Assembles cached chunks in ANY permutation with 100% zero-copy KV reuse, repairs sparse LSE bridges, and generates an answer.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "chunk_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ordered list of cached chunk_ids to assemble.",
                },
                "prompt_suffix": {"type": "string", "description": "User question or instruction suffix."},
                "max_new_tokens": {"type": "integer", "default": 64},
                "temperature": {"type": "number", "default": 0.0},
            },
            "required": ["chunk_ids", "prompt_suffix"],
        },
    },
]


class DAGKVMCPServer:
    """Zero-dependency MCP JSON-RPC 2.0 server wrapping a DAGKVEngine."""

    def __init__(self, engine: Any, server_version: str = "0.10.0"):
        self.engine = engine
        self.server_version = server_version
        self.ast_cache = ASTDeltaCache(auto_invalidate_stale=True)

    def _call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "dagkv_prefill_chunk":
            chunk = self.engine.prefill_canonical_chunk(
                str(args["text"]),
                metadata=args.get("metadata"),
            )
            return {"chunk_id": chunk.chunk_id, "length_tokens": chunk.length}

        if name == "dagkv_sync_file_ast":
            chunks, stats = self.ast_cache.sync_file(
                filepath=str(args["filepath"]),
                source=str(args["source_code"]),
                engine=self.engine,
            )
            return {
                "filepath": str(args["filepath"]),
                "chunk_ids": [c.chunk_id for c in chunks],
                "total_nodes": stats.total_nodes,
                "reused_nodes": stats.reused_nodes,
                "reindexed_nodes": stats.reindexed_nodes,
                "token_reuse_pct": round(stats.token_reuse_pct, 2),
            }

        if name == "dagkv_invalidate_chunk":
            cid = str(args["chunk_id"])
            removed = bool(self.engine.block_manager.invalidate_chunk(cid))
            return {"chunk_id": cid, "invalidated": removed}

        if name == "dagkv_cache_stats":
            bm = self.engine.block_manager
            used = bm.max_num_blocks - len(bm.free_blocks)
            return {
                "cached_chunks": len(bm.canonical_registry),
                "blocks_used": used,
                "blocks_total": bm.max_num_blocks,
                "utilization_pct": round(100.0 * used / max(1, bm.max_num_blocks), 2),
                "quantization": getattr(self.engine, "quantization", "none"),
                "tracked_ast_files": len(self.ast_cache._file_nodes),
            }

        if name == "dagkv_query_dag":
            chunk_ids = list(args["chunk_ids"])
            chunks = []
            for cid in chunk_ids:
                c = self.engine._chunk_cache.get(cid)
                if c is None:
                    raise KeyError(f"Chunk not found in cache: {cid}")
                chunks.append(c)
            gen_tokens, text = self.engine.generate(
                chunks=chunks,
                prompt_suffix=str(args["prompt_suffix"]),
                max_new_tokens=int(args.get("max_new_tokens", 64)),
                temperature=float(args.get("temperature", 0.0)),
            )
            return {"text": text, "num_tokens": len(gen_tokens), "chunks_reused": len(chunks)}

        raise ValueError(f"Unknown tool: {name}")

    def handle_request(self, req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Handles a single JSON-RPC 2.0 request object; returns None for notifications."""
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        # Notifications carry no id and expect no response
        if method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "dag-kv", "version": self.server_version},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOL_DEFINITIONS}
            elif method == "tools/call":
                tool_name = params.get("name", "")
                tool_args = params.get("arguments") or {}
                payload = self._call_tool(tool_name, tool_args)
                result = {
                    "content": [{"type": "text", "text": json.dumps(payload)}],
                    "isError": False,
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            if method == "tools/call":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": str(exc)},
            }

    def serve_stdio(self, stdin: Optional[IO[str]] = None, stdout: Optional[IO[str]] = None) -> None:
        """Runs newline-delimited JSON-RPC 2.0 loop over stdio."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        for raw in in_stream:
            line = raw.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
                out_stream.write(json.dumps(err) + "\n")
                out_stream.flush()
                continue
            resp = self.handle_request(req)
            if resp is not None:
                out_stream.write(json.dumps(resp) + "\n")
                out_stream.flush()
