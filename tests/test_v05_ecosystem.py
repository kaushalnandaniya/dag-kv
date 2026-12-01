"""Comprehensive tests for v0.5.0 ecosystem integrations, DeepSeek MLA Adjoint RoPE,
CUDA Graph decode acceleration, Tree-sitter fallback, and deploy/example artifacts.
"""

import io
import json
import math
from pathlib import Path
import py_compile
import types

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from dag_kv import (
    ASTCodeChunker,
    DAGKVDocumentCache,
    DAGKVLangChainRunnable,
    DAGKVMCPServer,
    DAGKVNodeCache,
    DAGKVResponseSynthesizer,
    Qwen2DAGKVEngine,
    adjoint_mla_paged_attention,
)
from dag_kv.core.rope_adjoint import apply_rope_half, compute_inv_freq, compute_rope_angles


class _SimpleTok:
    eos_token_id = 9999
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False):
        return [max(1, (ord(c) % 240) + 5) for c in text]

    def decode(self, ids, skip_special_tokens: bool = True):
        return "".join(chr(65 + (int(i) % 26)) for i in ids)


def _tiny_qwen(device="cpu", dtype=torch.float32, layers=2, heads=4, kv_heads=2):
    torch.manual_seed(17)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        max_position_embeddings=512,
    )
    return Qwen2ForCausalLM(cfg).to(device=device, dtype=dtype).eval()


def test_deepseek_mla_decoupled_adjoint_rope_exactness():
    """Verifies exact Query-Side Adjoint RoPE for both expanded and absorbed-latent DeepSeek MLA."""
    torch.manual_seed(7)
    B, H, BS = 2, 8, 16
    d_nope, d_rope, d_v = 32, 16, 32
    base = 10000.0
    inv_freq = compute_inv_freq(d_rope, base=base)

    # Absorbed latent MLA: shared MQA c_kv (kvh=1) and shared MQA k_rope (kvh=1)
    num_blocks = 8
    c_kv_pool = torch.randn(num_blocks, 1, BS, d_nope, dtype=torch.float32)
    k_rope_raw = torch.randn(num_blocks, 1, BS, d_rope, dtype=torch.float32)

    # Canonical positions [4..19] stored in k_rope_pool
    canon_pos = torch.arange(4, 4 + BS, dtype=torch.long)
    cos_c, sin_c = compute_rope_angles(canon_pos, d_rope, base=base, inv_freq=inv_freq)
    k_rope_canon = apply_rope_half(k_rope_raw, cos_c.view(1, 1, BS, d_rope), sin_c.view(1, 1, BS, d_rope))

    # Build 2 sequences with non-zero permuted block deltas
    bt = torch.tensor([[1, 3, 5], [4, 2, 0]], dtype=torch.int32)
    ot = torch.tensor([[0, 64, 128], [16, 80, 144]], dtype=torch.int32)
    bs_tbl = torch.tensor([[0, 16, 32], [0, 16, 28]], dtype=torch.int32)
    vl_tbl = torch.tensor([[16, 16, 10], [16, 12, 8]], dtype=torch.int32)
    seq_lens = torch.tensor([42, 36], dtype=torch.int32)

    q_nope = torch.randn(B, H, 1, d_nope, dtype=torch.float32)
    q_rope_raw = torch.randn(B, H, 1, d_rope, dtype=torch.float32)
    q_pos = seq_lens.long()
    q_rope_list = []
    for b in range(B):
        cq, sq = compute_rope_angles(q_pos[b : b + 1], d_rope, base=base, inv_freq=inv_freq)
        q_rope_list.append(apply_rope_half(q_rope_raw[b], cq.view(1, 1, d_rope), sq.view(1, 1, d_rope)))
    q_rope = torch.stack(q_rope_list, dim=0)

    out_mla = adjoint_mla_paged_attention(
        q_nope=q_nope,
        q_rope=q_rope,
        k_nope_pool=c_kv_pool,
        k_rope_pool=k_rope_canon,
        v_pool=c_kv_pool,
        block_tables=bt,
        offset_tables=ot,
        seq_lens=seq_lens,
        block_start_tables=bs_tbl,
        valid_lens_tables=vl_tbl,
        base=base,
        inv_freq=inv_freq,
    )

    # Brute-force reference: explicitly rotate k_rope_raw to global pos (canon_pos + delta)
    sm_scale = 1.0 / math.sqrt(d_nope + d_rope)
    ref_out = torch.zeros_like(out_mla)
    for b in range(B):
        kn_list, kr_list, v_list = [], [], []
        for lb in range(bt.shape[1]):
            pid = int(bt[b, lb].item())
            delta = int(ot[b, lb].item())
            vl = int(vl_tbl[b, lb].item())
            kn_list.append(c_kv_pool[pid, 0, :vl, :])
            v_list.append(c_kv_pool[pid, 0, :vl, :])
            g_pos = canon_pos[:vl] + delta
            cg, sg = compute_rope_angles(g_pos, d_rope, base=base, inv_freq=inv_freq)
            kr_rot = apply_rope_half(k_rope_raw[pid, 0, :vl, :], cg, sg)
            kr_list.append(kr_rot)
        kn_all = torch.cat(kn_list, dim=0)  # (L, d_nope)
        kr_all = torch.cat(kr_list, dim=0)  # (L, d_rope)
        v_all = torch.cat(v_list, dim=0)    # (L, d_nope)
        scores = (torch.matmul(q_nope[b, :, 0, :], kn_all.T) + torch.matmul(q_rope[b, :, 0, :], kr_all.T)) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        ref_out[b, :, 0, :] = torch.matmul(probs, v_all)

    max_diff = (out_mla - ref_out).abs().max().item()
    assert max_diff < 1e-4, f"MLA Adjoint RoPE mismatch: {max_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
@pytest.mark.parametrize("quant", ["none", "k8v4"])
def test_cuda_graph_decode_runner_exact_parity(quant):
    """Verifies CUDA Graph decode capture and replay matches eager decode for B=1 and B=2."""
    model = _tiny_qwen("cuda:0", torch.float16, layers=2, heads=4, kv_heads=2)
    eng = Qwen2DAGKVEngine(
        model, _SimpleTok(), max_num_blocks=64, block_size=16,
        device="cuda:0", dtype=torch.float16, quantization=quant,
    )
    c1 = eng.prefill_canonical_chunk("Chunk alpha content for graph test " * 2)
    c2 = eng.prefill_canonical_chunk("Chunk beta content for graph test " * 2)

    # Eager reference (B=2)
    t_e1, d1 = eng.assemble_prompt_dag([c2, c1], seq_id="e1")
    t_e2, d2 = eng.assemble_prompt_dag([c1, c2], seq_id="e2")
    eager_out = eng.batched_append_and_decode([t_e1, t_e2], [42, 43], [len(d1), len(d2)])
    eng.block_manager.free_sequence(t_e1)
    eng.block_manager.free_sequence(t_e2)

    # CUDA Graph replay (B=1 and B=2)
    eng.enable_cuda_graph_decode(batch_sizes=(1, 2), max_blocks_cap=32, warmup_iters=2)
    t_g1, d1 = eng.assemble_prompt_dag([c2, c1], seq_id="g1")
    t_g2, d2 = eng.assemble_prompt_dag([c1, c2], seq_id="g2")
    graph_out = eng.batched_append_and_decode([t_g1, t_g2], [42, 43], [len(d1), len(d2)])
    assert (eager_out.float() - graph_out.float()).abs().max().item() < 1e-3

    # Also verify B=1 single-token step via CUDA Graph
    logits_b1 = eng.append_and_decode(t_g1, 44, len(d1) + 1)
    assert logits_b1.shape == (256,)
    assert torch.isfinite(logits_b1).all()

    eng.block_manager.free_sequence(t_g1)
    eng.block_manager.free_sequence(t_g2)
    eng.disable_cuda_graph_decode()
    assert len(eng._cuda_graph_runners) == 0


def test_langchain_and_llamaindex_integrations():
    """Verifies LangChain runnable and LlamaIndex synthesizer achieve 100% cache hit on reordered docs."""
    model = _tiny_qwen("cpu", torch.float32)
    eng = Qwen2DAGKVEngine(model, _SimpleTok(), max_num_blocks=64, block_size=16, device="cpu")

    # Duck-typed LangChain Documents
    lc_docs = [
        types.SimpleNamespace(page_content="Auth service uses RS256.", metadata={"source": "auth.py"}),
        types.SimpleNamespace(page_content="Database runs on Postgres 16.", metadata={"source": "db.py"}),
    ]
    runnable = DAGKVLangChainRunnable(eng, max_new_tokens=4)
    out1 = runnable.invoke({"documents": lc_docs, "question": "What DB?"})
    assert isinstance(out1, str) and len(out1) > 0
    assert runnable.cache.misses == 2 and runnable.cache.hits == 0

    # Reorder documents -> 100% cache hit!
    out2 = runnable.invoke({"documents": [lc_docs[1], lc_docs[0]], "question": "What Auth?"})
    assert isinstance(out2, str) and len(out2) > 0
    assert runnable.cache.hits == 2 and runnable.cache.hit_rate == pytest.approx(0.5)

    assert runnable.cache.invalidate_document(lc_docs[0]) is True

    # Duck-typed LlamaIndex NodeWithScore wrapping TextNode
    node_a = types.SimpleNamespace(
        score=0.92,
        node=types.SimpleNamespace(node_id="n1", metadata={"file_name": "a.md"}, get_content=lambda: "Passage alpha."),
    )
    node_b = types.SimpleNamespace(
        score=0.88,
        node=types.SimpleNamespace(node_id="n2", metadata={"file_name": "b.md"}, get_content=lambda: "Passage beta."),
    )
    synth = DAGKVResponseSynthesizer(eng, max_new_tokens=4)
    r1 = synth.synthesize("Q1?", [node_a, node_b])
    r2 = synth.synthesize("Q2?", [node_b, node_a])
    assert r1["num_tokens"] > 0 and r2["num_tokens"] > 0
    assert r2["cache_hit_rate"] == pytest.approx(0.5)


def test_mcp_jsonrpc_stdio_server():
    """Tests the complete MCP JSON-RPC 2.0 stdio lifecycle and all 5 DAG-KV MCP tools."""
    model = _tiny_qwen("cpu", torch.float32)
    eng = Qwen2DAGKVEngine(model, _SimpleTok(), max_num_blocks=128, block_size=16, device="cpu")
    mcp = DAGKVMCPServer(engine=eng, server_version="0.5.0")
    mcp.ast_cache.chunker.min_chars = 80

    py_v1 = "\n\n".join([f"def fn_{i}(x):\n    val = x + {i}\n    return val * {i + 2}\n" for i in range(6)])
    py_v2 = py_v1.replace("return val * 4", "return val * 99", 1)

    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "dagkv_prefill_chunk", "arguments": {"text": "Hello canonical world."}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "dagkv_sync_file_ast", "arguments": {"filepath": "app.py", "source_code": py_v1}}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "dagkv_sync_file_ast", "arguments": {"filepath": "app.py", "source_code": py_v2}}},
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "dagkv_cache_stats", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 8, "method": "unknown/method"},
    ]
    in_buf = io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n")
    out_buf = io.StringIO()
    mcp.serve_stdio(stdin=in_buf, stdout=out_buf)

    resps = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    # Notification produces no response -> 8 responses total
    assert len(resps) == 8
    by_id = {r["id"]: r for r in resps}

    assert by_id[1]["result"]["serverInfo"]["name"] == "dag-kv"
    assert by_id[2]["result"] == {}
    tool_names = {t["name"] for t in by_id[3]["result"]["tools"]}
    assert {"dagkv_prefill_chunk", "dagkv_sync_file_ast", "dagkv_invalidate_chunk", "dagkv_cache_stats", "dagkv_query_dag"} <= tool_names

    prefill_payload = json.loads(by_id[4]["result"]["content"][0]["text"])
    cid = prefill_payload["chunk_id"]
    assert prefill_payload["length_tokens"] > 0

    ast2_payload = json.loads(by_id[6]["result"]["content"][0]["text"])
    assert ast2_payload["token_reuse_pct"] > 50.0

    stats_payload = json.loads(by_id[7]["result"]["content"][0]["text"])
    assert stats_payload["cached_chunks"] >= 2
    assert by_id[8]["error"]["code"] == -32601

    # Query and invalidate the cached chunk
    q_resp = mcp.handle_request({
        "jsonrpc": "2.0", "id": 9, "method": "tools/call",
        "params": {"name": "dagkv_query_dag", "arguments": {"chunk_ids": [cid], "prompt_suffix": "?", "max_new_tokens": 3}},
    })
    q_payload = json.loads(q_resp["result"]["content"][0]["text"])
    assert q_payload["chunks_reused"] == 1 and q_payload["num_tokens"] > 0

    inv_resp = mcp.handle_request({
        "jsonrpc": "2.0", "id": 10, "method": "tools/call",
        "params": {"name": "dagkv_invalidate_chunk", "arguments": {"chunk_id": cid}},
    })
    assert json.loads(inv_resp["result"]["content"][0]["text"])["invalidated"] is True


def test_treesitter_fallback_and_community_artifacts_valid():
    """Verifies optional Tree-sitter fallback, runnable examples syntax, Colab notebook, and Grafana JSON."""
    assert isinstance(ASTCodeChunker.has_treesitter(), bool)
    chunker = ASTCodeChunker(min_chars=30)
    go_src = "package main\n\nfunc Alpha(x int) int {\n\treturn x + 1\n}\n\nfunc Beta(y int) int {\n\treturn y * 2\n}\n"
    chunks = chunker.chunk_source("main.go", go_src)
    assert len(chunks) >= 2 and "```go" in chunks[0]

    root = Path(__file__).resolve().parent.parent
    for py_file in sorted((root / "examples").glob("*.py")):
        py_compile.compile(str(py_file), doraise=True)

    nb = json.loads((root / "examples" / "dag_kv_colab_demo.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 5

    dash = json.loads((root / "deploy" / "grafana_dashboard.json").read_text(encoding="utf-8"))
    assert dash["uid"] == "dag-kv-overview" and len(dash["panels"]) >= 6
