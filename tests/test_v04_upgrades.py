"""Comprehensive Regression & Feature Tests for DAG-KV v0.4.0 Upgrades."""

import asyncio
import json
import socket
import tempfile
import urllib.request
import pytest
import torch
import torch.nn.functional as F
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from dag_kv import (
    ASTCodeChunker,
    ASTDeltaCache,
    AsyncServer,
    AutoDAGKVEngine,
    BlockManager,
    ContinuousBatchingScheduler,
    DAGKVvLLMAttentionAdapter,
    DAGKVvLLMBlockManagerPlugin,
    DAGKVvLLMKVConnector,
    DeepSeekDAGKVEngine,
    DiskKVCache,
    Gemma2DAGKVEngine,
    KVQuantizer,
    MarkdownChunker,
    PinnedCPUPool,
    QuantizationMode,
    Qwen2DAGKVEngine,
    Qwen3DAGKVEngine,
    ShardConfig,
    ShardedDAGKVEngine,
    SlidingDocumentChunker,
    adjoint_paged_attention,
    adjoint_prefill_attention,
    compute_lse_perturbation,
    is_triton_available,
    patch_hf_model,
    select_adaptive_bridge_tokens,
    select_submodular_bridge_tokens,
)
from dag_kv.kernels.pytorch_fallbacks import (
    pytorch_adjoint_paged_attention,
    pytorch_adjoint_prefill_attention,
)


class _SimpleTok:
    eos_token_id = 9999

    def encode(self, text, add_special_tokens=False):
        return [max(3, ord(c) % 240) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        if isinstance(ids, int):
            ids = [ids]
        return "".join(chr(65 + (i % 26)) for i in ids if i != self.eos_token_id)


def _tiny_qwen(device="cpu", dtype=torch.float32, layers=4, heads=4, kv_heads=2):
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        max_position_embeddings=1024,
    )
    return Qwen2ForCausalLM(cfg).to(device=device, dtype=dtype).eval()


def test_chunk_cache_zero_duplication_and_lru_eviction_sync():
    """Verifies engine._chunk_cache releases full KV tensors and syncs on LRU eviction."""
    model = _tiny_qwen("cpu", torch.float32, layers=2, heads=2, kv_heads=2)
    eng = Qwen2DAGKVEngine(model, _SimpleTok(), max_num_blocks=4, block_size=16, device="cpu", quantization="k8v4")

    c1 = eng.prefill_canonical_chunk("A" * 16)
    c2 = eng.prefill_canonical_chunk("B" * 16)
    c3 = eng.prefill_canonical_chunk("C" * 16)

    # Full KV tensors must be released from CanonicalChunk once registered in BlockManager
    assert not c1.has_materialized_kv
    assert c1.q_probe is not None  # Exact Layer-1 Q1 captured!
    assert c1.k_probe is not None
    assert c1.lse_layer1 is not None
    # Lazy reconstruction still works seamlessly when caller accesses .k_cache
    recon_k = c1.k_cache
    assert recon_k is not None and recon_k.shape == (2, 2, 16, 64)

    # Sink (1 blk) + c1 + c2 + c3 = 4 blocks full. Adding c4 must evict c1 from BOTH BM and _chunk_cache!
    c4 = eng.prefill_canonical_chunk("D" * 16)
    assert eng.block_manager.evictions >= 1
    assert c1.chunk_id not in eng.block_manager.canonical_registry
    assert c1.chunk_id not in eng._chunk_cache
    assert c4.chunk_id in eng._chunk_cache


def test_k8v4_and_fp8_quantization_modes_and_hf_wrapper():
    assert QuantizationMode("k8v4") == QuantizationMode.K8V4
    assert QuantizationMode("fp8") == QuantizationMode.FP8

    torch.manual_seed(0)
    x = torch.randn(2, 2, 16, 64, dtype=torch.float32)
    q8, s8 = KVQuantizer.quantize_fp8(x, dim=-1)
    xr = KVQuantizer.dequantize_fp8(q8, s8, out_dtype=torch.float32)
    assert F.cosine_similarity(x.flatten(), xr.flatten(), dim=0).item() > 0.99

    model = _tiny_qwen("cpu", torch.float32, layers=2, heads=2, kv_heads=2)
    wrapper = patch_hf_model(model, _SimpleTok(), quantization="k8v4", max_num_blocks=32)
    c1 = wrapper.prefill_chunk("hello world alpha ")
    c2 = wrapper.prefill_chunk("hello world beta ")
    out = wrapper.generate([c2, c1], prompt_suffix="Q:", max_new_tokens=4)
    assert isinstance(out, str) and len(out) > 0


def test_rope_aware_lse_submodular_and_adaptive_bridge_selection():
    torch.manual_seed(7)
    q = torch.randn(4, 64, 64)
    k_prior = torch.randn(2, 64, 64)
    lse_local = torch.randn(4, 64)

    # Exact RoPE-aware multi-segment perturbation
    alpha_0 = compute_lse_perturbation(q, k_prior, lse_local, prior_segments=[(0, 32, 64), (32, 64, 32)])
    assert alpha_0.shape == (64,) and torch.all((alpha_0 >= 0.0) & (alpha_0 <= 1.0))

    # Submodular NMS must always anchor token 0 and spread peaks
    alpha_clustered = torch.zeros(100)
    alpha_clustered[10:15] = torch.tensor([0.91, 0.95, 0.99, 0.94, 0.90])
    alpha_clustered[60] = 0.85
    sub = select_submodular_bridge_tokens(alpha_clustered, top_k_percent=0.04, repulsion_radius=2)
    idxs = sub.bridge_indices.tolist()
    assert 0 in idxs and 12 in idxs and 60 in idxs

    # Adaptive selector allocates 0 tokens when all alphas are below threshold
    low_alpha = torch.full((64,), 0.01)
    ad_low = select_adaptive_bridge_tokens(low_alpha, alpha_threshold=0.20, min_percent=0.0, max_percent=0.08)
    assert ad_low.num_bridge_tokens == 0
    high_alpha = torch.full((64,), 0.80)
    ad_high = select_adaptive_bridge_tokens(high_alpha, alpha_threshold=0.20, min_percent=0.0, max_percent=0.08)
    assert ad_high.num_bridge_tokens == int(round(64 * 0.08))


def test_batched_adjoint_prefill_and_speculative_verification_parity():
    """Verifies batched suffix prefill matches sequential decode logits and speculative rollback is leak-free."""
    torch.manual_seed(11)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev.startswith("cuda") else torch.float32
    model = _tiny_qwen(dev, dtype, layers=4, heads=4, kv_heads=2)
    eng = Qwen2DAGKVEngine(
        model, _SimpleTok(), max_num_blocks=64, block_size=16, device=dev, dtype=dtype,
        bridge_strategy="submodular", pyramid_schedule=[(2, 0.5)],
    )
    c1 = eng.prefill_canonical_chunk("Context chunk one with data " * 2)
    c2 = eng.prefill_canonical_chunk("Context chunk two with details " * 2)

    suffix_ids = eng.tokenizer.encode("Question: summarize both chunks now!", add_special_tokens=False)

    # 1. Sequential decode baseline
    t_seq, doc_toks = eng.assemble_prompt_dag([c1, c2], seq_id="seq")
    eng.repair_bridge_tokens(t_seq, [c1, c2])
    cp = len(doc_toks)
    for tk in suffix_ids:
        logits_seq = eng.append_and_decode(t_seq, tk, cp)
        cp += 1

    # 2. Batched Adjoint Prefill
    t_bat, doc_toks2 = eng.assemble_prompt_dag([c1, c2], seq_id="bat")
    eng.repair_bridge_tokens(t_bat, [c1, c2])
    logits_bat = eng.append_and_prefill_tokens(t_bat, suffix_ids, start_pos=len(doc_toks2))

    cos = F.cosine_similarity(logits_seq.float(), logits_bat.float(), dim=0).item()
    assert cos > 0.999, f"Batched prefill vs sequential decode diverged: cos={cos}"

    # 3. Speculative Draft Verification + Rollback check
    free_before_spec = len(eng.block_manager.free_blocks)
    first_tok = int(torch.argmax(logits_bat).item())
    # Pass intentionally wrong draft tokens to exercise rollback
    accepted, _, new_pos = eng.verify_draft_tokens(t_bat, first_tok, [1, 2, 3, 4, 5], current_pos=cp)
    assert len(accepted) >= 1 and new_pos >= cp + 1

    eng.block_manager.free_sequence(t_seq)
    eng.block_manager.free_sequence(t_bat)
    # No leaked blocks after freeing both tables
    sink_b = 1 if eng._sink_phys_block is not None else 0
    canon_b = sum(len(v) for v in eng.block_manager.canonical_registry.values())
    assert len(eng.block_manager.free_blocks) == eng.block_manager.max_num_blocks - (canon_b + sink_b)


@pytest.mark.skipif(not torch.cuda.is_available() or not is_triton_available(), reason="CUDA + Triton required")
def test_triton_gqa_splitkv_softcap_swa_and_prefill_parity():
    torch.manual_seed(21)
    dev = torch.device("cuda:0")
    B, H, KVH, BS, D = 2, 16, 2, 16, 128
    nblk = 64  # 1024 tokens
    q = torch.randn(B, H, 1, D, device=dev, dtype=torch.float16)
    kp = torch.randn(nblk, KVH, BS, D, device=dev, dtype=torch.float16)
    vp = torch.randn(nblk, KVH, BS, D, device=dev, dtype=torch.float16)
    bt = torch.arange(nblk, device=dev, dtype=torch.int32).unsqueeze(0).expand(B, -1).contiguous()
    ot = torch.tensor([[0] * 16 + [512] * 16 + [-256] * 16 + [1024] * 16] * B, device=dev, dtype=torch.int32)
    sl = torch.tensor([1024, 700], device=dev, dtype=torch.int32)

    for softcap, sw in [(0.0, 0), (50.0, 256)]:
        o_tr = adjoint_paged_attention(
            q, kp, vp, bt, ot, sl, attn_logit_softcapping=softcap, sliding_window=sw, num_splits=4
        )
        o_pt = pytorch_adjoint_paged_attention(
            q.float(), kp.float(), vp.float(), bt, ot, sl, attn_logit_softcapping=softcap, sliding_window=sw
        ).to(torch.float16)
        assert (o_tr.float() - o_pt.float()).abs().max().item() < 2e-2

    # Batched Adjoint Prefill FP16 & INT8
    q_pf = torch.randn(B, H, 32, D, device=dev, dtype=torch.float16)
    q_pos = torch.arange(992, 1024, device=dev, dtype=torch.int32).unsqueeze(0).expand(B, -1).contiguous()
    p_tr = adjoint_prefill_attention(q_pf, q_pos, kp, vp, bt, ot, attn_logit_softcapping=50.0, sliding_window=256)
    p_pt = pytorch_adjoint_prefill_attention(
        q_pf.float(), q_pos, kp.float(), vp.float(), bt, ot, attn_logit_softcapping=50.0, sliding_window=256
    ).to(torch.float16)
    assert (p_tr.float() - p_pt.float()).abs().max().item() < 2e-2

    k8, ks8 = KVQuantizer.quantize_int8(kp, dim=-1)
    v8, vs8 = KVQuantizer.quantize_int8(vp, dim=-1)
    p8_tr = adjoint_prefill_attention(q_pf, q_pos, k8, v8, bt, ot, k_scales=ks8, v_scales=vs8)
    p8_pt = pytorch_adjoint_prefill_attention(
        q_pf.float(), q_pos, k8, v8, bt, ot, k_scales=ks8.float(), v_scales=vs8.float()
    ).to(torch.float16)
    assert F.cosine_similarity(p8_tr.flatten().float(), p8_pt.flatten().float(), dim=0).item() > 0.9999


def test_gemma2_softcap_swa_qwen3_deepseek_routing():
    tok = _SimpleTok()
    g_cfg = Gemma2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=2,
        head_dim=32, attn_logit_softcapping=50.0, sliding_window=64,
    )
    g_model = Gemma2ForCausalLM(g_cfg).eval()
    g_eng = AutoDAGKVEngine.from_model(g_model, tok, max_num_blocks=32, block_size=16)
    assert isinstance(g_eng, Gemma2DAGKVEngine)
    assert g_eng._get_attn_logit_softcapping(0) == 50.0
    assert g_eng._get_sliding_window(0) == 64 and g_eng._get_sliding_window(1) == 0

    # Qwen3 and DeepSeek routing via model_type
    q_model = _tiny_qwen("cpu", torch.float32, layers=2, heads=2, kv_heads=2)
    q_model.config.model_type = "qwen3"
    assert isinstance(AutoDAGKVEngine.from_model(q_model, tok, max_num_blocks=16), Qwen3DAGKVEngine)
    q_model.config.model_type = "deepseek_v3"
    assert isinstance(AutoDAGKVEngine.from_model(q_model, tok, max_num_blocks=16), DeepSeekDAGKVEngine)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires 2 CUDA GPUs")
def test_sharded_engine_and_ping_pong_overlap_parity():
    torch.manual_seed(99)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = Qwen2ForCausalLM(cfg).to(dtype=torch.float16).eval()
    # Manually shard layers 0..1 on cuda:0 and layers 2..3 + norm + lm_head on cuda:1
    model.model.embed_tokens.to("cuda:0")
    model.model.layers[0].to("cuda:0")
    model.model.layers[1].to("cuda:0")
    model.model.layers[2].to("cuda:1")
    model.model.layers[3].to("cuda:1")
    model.model.norm.to("cuda:1")
    model.lm_head.to("cuda:1")

    eng = AutoDAGKVEngine.from_model(model, _SimpleTok(), max_num_blocks=64, block_size=16, quantization="k8v4")
    assert isinstance(eng, ShardedDAGKVEngine)

    c1 = eng.prefill_canonical_chunk("Sharded chunk alpha " * 2)
    c2 = eng.prefill_canonical_chunk("Sharded chunk beta " * 2)

    ta_seq, tok_a = eng.assemble_prompt_dag([c1, c2], seq_id="sa")
    tb_seq, tok_b = eng.assemble_prompt_dag([c2, c1], seq_id="sb")
    ta_pp, _ = eng.assemble_prompt_dag([c1, c2], seq_id="pa")
    tb_pp, _ = eng.assemble_prompt_dag([c2, c1], seq_id="pb")

    # Sequential reference
    la = eng.batched_append_and_decode([ta_seq], [10], [len(tok_a)])
    tok_a1 = int(torch.argmax(la, dim=-1).item())
    la2 = eng.batched_append_and_decode([ta_seq], [tok_a1], [len(tok_a) + 1])
    tok_a2 = int(torch.argmax(la2, dim=-1).item())

    lb = eng.batched_append_and_decode([tb_seq], [11], [len(tok_b)])
    tok_b1 = int(torch.argmax(lb, dim=-1).item())
    lb2 = eng.batched_append_and_decode([tb_seq], [tok_b1], [len(tok_b) + 1])
    tok_b2 = int(torch.argmax(lb2, dim=-1).item())

    # Ping-Pong overlap
    gen_a, gen_b = eng.ping_pong_decode_steps(
        [ta_pp], [10], [len(tok_a)],
        [tb_pp], [11], [len(tok_b)],
        num_steps=2,
    )
    assert gen_a == [[tok_a1], [tok_a2]]
    assert gen_b == [[tok_b1], [tok_b2]]

    for t in (ta_seq, tb_seq, ta_pp, tb_pp):
        eng.free_sequence(t)


def test_ast_multilang_delta_and_document_chunkers():
    chunker = ASTCodeChunker(min_chars=40)
    ts_src = (
        "export function alpha(x: number): number {\n  const scaled = x * 2;\n  return scaled + 1;\n}\n\n"
        "export class Service {\n  run(input: string): number {\n    return input.length + 42;\n  }\n}\n\n"
        "export function beta(y: number): number {\n  const shifted = y + 10;\n  return shifted * 2;\n}\n"
    )
    ts_chunks = chunker.chunk_source("service.ts", ts_src)
    assert len(ts_chunks) >= 2 and ts_chunks[0].startswith("### FILE: service.ts\n```typescript")

    rs_src = (
        "pub fn first(a: i32) -> i32 {\n    let x = a + 1;\n    let y = x * 2;\n    y + 3\n}\n\n"
        "pub struct Cache {\n    pub size: usize,\n    pub capacity: usize,\n}\n\n"
        "pub fn second(b: i32) -> i32 {\n    let y = b - 1;\n    let z = y * 3;\n    z + 4\n}\n"
    )
    rs_chunks = chunker.chunk_source("lib.rs", rs_src)
    assert len(rs_chunks) >= 2 and "```rust" in rs_chunks[0]

    # Live edit delta caching on Python source
    model = _tiny_qwen("cpu", torch.float32, layers=2, heads=2, kv_heads=2)
    eng = Qwen2DAGKVEngine(model, _SimpleTok(), max_num_blocks=64, block_size=16, device="cpu")
    py_src = "\n\n".join([f"def func_{i}(x):\n    val = x + {i}\n    return val * {i + 1}\n" for i in range(8)])
    delta = ASTDeltaCache(chunker=ASTCodeChunker(min_chars=80), auto_invalidate_stale=True)
    c_init, st1 = delta.sync_file("mod.py", py_src, eng)
    assert st1.reindexed_nodes == len(c_init) and st1.reused_nodes == 0

    py_edited = py_src.replace("return val * 5", "return val * 99")
    c_edit, st2 = delta.sync_file("mod.py", py_edited, eng)
    assert st2.reused_nodes >= len(c_edit) - 1
    assert st2.token_reuse_pct > 70.0

    # Markdown & sliding document chunkers
    md = "# Title\nIntro text.\n```python\n# not a heading\nx = 1\n```\n## Section 2\nBody text.\n"
    md_chunks = MarkdownChunker(min_chars=20).chunk(md)
    assert len(md_chunks) == 2 and "# not a heading" in md_chunks[0]
    sl_chunks = SlidingDocumentChunker(target_chars=25, max_chars=40).chunk("Para one text.\n\nPara two text.\n\nPara three text.")
    assert len(sl_chunks) >= 2


def test_3tier_disk_cache_namespace_spill_quota_and_pinned_pool():
    with tempfile.TemporaryDirectory() as tmp:
        pinned = PinnedCPUPool(num_layers=2, num_kv_heads=2, head_dim=64, max_num_blocks=8, block_size=16)
        disk_a = DiskKVCache(cache_dir=tmp, namespace="model_a", pinned_pool=pinned)
        disk_b = DiskKVCache(cache_dir=tmp, namespace="model_b")

        bm = BlockManager(2, 2, 64, max_num_blocks=2, block_size=16, device="cpu", quantization="int8", disk_store=disk_a)
        from dag_kv.core.sink_canonicalizer import CanonicalChunk
        def _mk(cid):
            return CanonicalChunk(
                cid, torch.arange(16), torch.randn(2, 2, 16, 64), torch.randn(2, 2, 16, 64),
                torch.zeros(2, 2, 16), torch.arange(4, 20), 16,
            )

        c1, c2, c3 = _mk("c1"), _mk("c2"), _mk("c3")
        bm.register_canonical_chunk(c1)
        bm.register_canonical_chunk(c2)
        # Registering c3 evicts c1 and spills quantized c1 to disk_a!
        bm.register_canonical_chunk(c3)
        assert disk_a.spill_writes == 1
        assert disk_a.has_chunk("c1")
        assert not disk_b.has_chunk("c1")  # Namespace isolated!

        # Reload spilled quantized chunk seamlessly
        reloaded = disk_a.load_chunk("c1", device="cpu")
        assert reloaded is not None and "_prequantized" in reloaded.metadata
        bm.register_canonical_chunk(reloaded)
        assert "c1" in bm.canonical_registry

        # Tier-2 PinnedCPUPool cache hit
        pinned.put_chunk(c2)
        assert pinned.has_chunk("c2")
        hit_c2 = pinned.get_chunk("c2", device=torch.device("cpu"))
        assert hit_c2 is not None and hit_c2.chunk_id == "c2"

        # Disk quota enforcement
        disk_q = DiskKVCache(cache_dir=tmp, namespace="quota_test", max_disk_bytes=1)
        disk_q.save_chunk(c1)
        disk_q.save_chunk(c2)
        assert disk_q.disk_evictions >= 1
        assert not disk_q.has_chunk("c1") and disk_q.has_chunk("c2")


def test_cpu_offloaded_kv_pool_execution():
    """Verifies ShardConfig.cpu_offloaded_kv executes compute on device with KV pool on CPU."""
    compute_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if compute_dev.startswith("cuda") else torch.float32
    model = _tiny_qwen(compute_dev, dtype, layers=2, heads=2, kv_heads=2)
    cfg = ShardConfig.cpu_offloaded_kv(compute_device=compute_dev, max_num_blocks=32, block_size=16, dtype=dtype)
    eng = Qwen2DAGKVEngine(model, _SimpleTok(), shard_config=cfg)
    assert eng.block_manager.device == torch.device("cpu")
    c1 = eng.prefill_canonical_chunk("Offloaded chunk A " * 2)
    c2 = eng.prefill_canonical_chunk("Offloaded chunk B " * 2)
    ids, text = eng.generate([c2, c1], prompt_suffix="Query?", max_new_tokens=4)
    assert len(ids) == 4 and len(text) > 0


def test_vllm_refcounts_attention_adapter_and_kv_connector():
    with tempfile.TemporaryDirectory() as tmp:
        disk = DiskKVCache(cache_dir=tmp, namespace="vllm_ns")
        plugin = DAGKVvLLMBlockManagerPlugin(block_size=16)
        conn = DAGKVvLLMKVConnector(plugin=plugin, disk_cache=disk, block_size=16)

        toks_a = list(range(10, 26))
        h_a = plugin.hash_tokens(toks_a)
        k_l0 = torch.randn(4, 2, 16, 64)
        v_l0 = torch.randn(4, 2, 16, 64)
        conn.save_kv_layer(h_a, toks_a, [0], [(k_l0, v_l0)])

        matched, hits = conn.get_num_new_matched_tokens([toks_a])
        assert matched == 16 and hits[0][1] is True

        # Assemble -> refcount goes 1 -> 2; CoW shadow swaps; release decrements properly
        plugin.assemble_sequence_mapping("s1", [(h_a, 16)], global_start_offset=4)
        assert plugin.block_ref_counts[0] == 2
        plugin.mark_cow_shadow("s1", 0, new_physical_block_id=3)
        assert plugin.block_ref_counts[0] == 1 and plugin.block_ref_counts[3] == 1

        # Attention adapter works on vLLM (B, BS, KVH, D) layout
        adapter = DAGKVvLLMAttentionAdapter(plugin=plugin)
        q = torch.randn(1, 4, 1, 64)
        out = adapter.forward_decode(q, k_l0.transpose(1, 2), v_l0.transpose(1, 2), ["s1"], num_kv_heads=2)
        assert out.shape == (1, 4, 1, 64) and not torch.isnan(out).any()

        freed = plugin.release_sequence("s1")
        assert 3 in freed and 3 not in plugin.block_ref_counts
        assert plugin.block_ref_counts[0] == 1

        # Simulate fresh worker loading from DiskKVCache via connector
        plugin2 = DAGKVvLLMBlockManagerPlugin(block_size=16)
        conn2 = DAGKVvLLMKVConnector(plugin=plugin2, disk_cache=disk, block_size=16)
        m2, _ = conn2.get_num_new_matched_tokens([toks_a])
        assert m2 == 16
        k_new = torch.zeros_like(k_l0)
        v_new = torch.zeros_like(v_l0)
        conn2.update_state_after_alloc("req_new", [(h_a, [2])])
        loaded = conn2.start_load_kv("req_new", [(k_new, v_new)])
        assert loaded == 1 and torch.allclose(k_new[2], k_l0[0])


def test_async_server_v04_endpoints_sampling_and_cancellation():
    async def _run():
        model = _tiny_qwen("cpu", torch.float32, layers=2, heads=2, kv_heads=2)
        eng = Qwen2DAGKVEngine(model, _SimpleTok(), max_num_blocks=64, block_size=16, device="cpu")
        sched = ContinuousBatchingScheduler(eng, max_batch_size=4, step_interval_s=0.001)

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()

        server = AsyncServer(sched, host="127.0.0.1", port=port, model_id="test-model-v04")
        await server.start()
        base = f"http://127.0.0.1:{port}"
        try:
            # 1. /v1/models
            def _get(path):
                with urllib.request.urlopen(f"{base}{path}", timeout=10) as r:
                    return r.status, r.read().decode("utf-8")

            st, body = await asyncio.to_thread(_get, "/v1/models")
            assert st == 200 and json.loads(body)["data"][0]["id"] == "test-model-v04"

            # 2. /v1/cache/prefill (AST delta) & /v1/cache/invalidate
            def _post(path, data):
                req = urllib.request.Request(
                    f"{base}{path}", data=json.dumps(data).encode("utf-8"),
                    headers={"Content-Type": "application/json"}, method="POST",
                )
                with urllib.request.urlopen(req, timeout=15) as r:
                    return r.status, json.loads(r.read().decode("utf-8"))

            st, pre = await asyncio.to_thread(
                _post, "/v1/cache/prefill",
                {"filepath": "a.py", "source": "def f():\n    return 1\n", "ast_delta": True},
            )
            assert st == 200 and pre["mode"] == "ast_delta" and len(pre["chunk_ids"]) >= 1

            # 3. Structured dag_chunks + top_p / repetition_penalty / stop
            st, comp = await asyncio.to_thread(
                _post, "/v1/chat/completions",
                {
                    "model": "test-model-v04",
                    "dag_chunks": ["Chunk one data.", "Chunk two data."],
                    "messages": [{"role": "user", "content": "Answer now"}],
                    "max_tokens": 6,
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "top_k": 20,
                    "repetition_penalty": 1.1,
                },
            )
            assert st == 200 and comp["usage"]["completion_tokens"] <= 6

            # 4. Prometheus /metrics
            st, metrics = await asyncio.to_thread(_get, "/metrics")
            assert st == 200 and "dag_kv_requests_total" in metrics and "dag_kv_free_blocks" in metrics

            # 5. Cache invalidate
            st, inv = await asyncio.to_thread(_post, "/v1/cache/invalidate", {"chunk_id": pre["chunk_ids"][0]})
            assert st == 200 and inv["evicted"] is True
        finally:
            await server.stop()

    asyncio.run(_run())
