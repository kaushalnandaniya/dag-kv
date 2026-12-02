"""Regression & Feature Test Suite for DAG-KV v0.6.1 Performance & Accuracy Upgrades.

Covers:
  1. Tiled BLOCK_M=16 K8V4, INT8, and FP16 Triton Adjoint Prefill exact parity vs PyTorch
     reference (including regression guard for Triton 3.1.0 LLVM FP16 cos/sin miscompilation).
  2. Fused single-pass `repair_and_prefill_suffix()` parity vs separate repair + suffix prefill
     across FP16 and K8V4, with and without pyramid pruning.
  3. Latent `delta != 0` CoW tail-block append guard regression test.
  4. Hybrid Prefix-Chain Bypass: full hit, partial prefix hit, zero `free_blocks` leakage,
     chunk eviction/invalidation cleanup, and coverage-aware query invalidation.
  5. Neural-IDF Query-Guided Global LSE (`compute_query_relevance_scores`) unit & engine tests.
  6. Batched CoW shadow allocation (`create_cow_shadow_blocks_batch`) correctness & refcounts.
  7. `CUDAGraphDecodeRunner` bit-exact parity vs padded eager decode on K8V4 pools.
"""

import logging
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from dag_kv import (
    Qwen2DAGKVEngine,
    is_triton_available,
)
from dag_kv.core.lse_probe import compute_query_relevance_scores
from dag_kv.kernels.pytorch_fallbacks import pytorch_adjoint_prefill_attention


class _DummyTokenizer:
    eos_token_id = 2
    bos_token_id = 1
    pad_token_id = 0
    all_special_ids = [0, 1, 2]

    def encode(self, text: str, add_special_tokens: bool = False):
        return [10 + (ord(c) % 80) for c in text]

    def decode(self, ids, skip_special_tokens: bool = True):
        return "".join(chr(32 + (i % 90)) for i in ids)

    def convert_tokens_to_ids(self, tok: str):
        return -1


def _make_tiny_qwen(seed: int = 7, num_heads: int = 8, num_kv_heads: int = 2, head_dim: int = 64):
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=num_heads * head_dim,
        intermediate_size=num_heads * head_dim * 2,
        num_hidden_layers=3,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=1024,
        rope_theta=10000.0,
    )
    return Qwen2ForCausalLM(cfg).eval()


# ---------------------------------------------------------------------------
# 1. Tiled BLOCK_M=16 Triton Prefill Parity (FP16, INT8, K8V4)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_triton_available()),
    reason="Requires CUDA + Triton",
)
@pytest.mark.parametrize("mode", ["fp16", "int8", "k8v4"])
def test_triton_adjoint_prefill_parity_all_modes(mode, caplog):
    """Verifies tiled BLOCK_M=16 prefill kernels match PyTorch reference with zero fallbacks.

    Also guards against the Triton 3.1.0 LLVM codegen bug where FP16 cos/sin loads inside
    nested branches miscompiled 1.0 -> 2.15e-41 in INT8 prefill.
    """
    from dag_kv.kernels.dispatch import adjoint_prefill_attention

    torch.manual_seed(123)
    dev = "cuda:0"
    B, H, KVH, BS, D, M = 1, 16, 2, 16, 128, 12
    q_len = 29  # non-multiple of BLOCK_M=16
    q = torch.randn(B, H, q_len, D, device=dev, dtype=torch.float16)
    q_pos = torch.arange(M * BS - q_len, M * BS, device=dev, dtype=torch.int32).unsqueeze(0)
    bt = torch.arange(M, device=dev, dtype=torch.int32).unsqueeze(0)
    ot = torch.zeros(B, M, device=dev, dtype=torch.int32)
    ot[0, 3:7] = 64
    ot[0, 7:] = -32
    bs = (torch.arange(M, device=dev, dtype=torch.int32) * BS).unsqueeze(0)
    vl = torch.full((B, M), BS, device=dev, dtype=torch.int32)
    vl[0, -1] = 11  # partial tail block

    if mode == "fp16":
        k_pool = torch.randn(M, KVH, BS, D, device=dev, dtype=torch.float16) * 0.5
        v_pool = torch.randn(M, KVH, BS, D, device=dev, dtype=torch.float16) * 0.5
        ks, vs = None, None
    elif mode == "int8":
        k_pool = torch.randint(-127, 127, (M, KVH, BS, D), device=dev, dtype=torch.int8)
        v_pool = torch.randint(-127, 127, (M, KVH, BS, D), device=dev, dtype=torch.int8)
        ks = torch.rand(M, KVH, BS, 1, device=dev, dtype=torch.float16) * 0.1 + 0.01
        vs = torch.rand(M, KVH, BS, 1, device=dev, dtype=torch.float16) * 0.1 + 0.01
    else:
        k_pool = torch.randint(-127, 127, (M, KVH, BS, D), device=dev, dtype=torch.int8)
        v_pool = torch.randint(0, 255, (M, KVH, BS, D // 2), device=dev, dtype=torch.uint8)
        ks = torch.rand(M, KVH, BS, 1, device=dev, dtype=torch.float16) * 0.1 + 0.01
        vs = torch.rand(M, KVH, BS, D // 32, device=dev, dtype=torch.float16) * 0.1 + 0.01

    with caplog.at_level(logging.WARNING, logger="dag_kv.kernels"):
        o_tri = adjoint_prefill_attention(
            q=q, q_positions=q_pos, k_pool=k_pool, v_pool=v_pool,
            block_tables=bt, offset_tables=ot,
            block_start_tables=bs, valid_lens_tables=vl,
            k_scales=ks, v_scales=vs,
            attn_logit_softcapping=30.0,
            sliding_window=96,
        )
    assert "fallback" not in caplog.text.lower()

    o_ref = pytorch_adjoint_prefill_attention(
        q_bridge=q, bridge_positions=q_pos, k_pool=k_pool, v_pool=v_pool,
        block_tables=bt, offset_tables=ot,
        block_start_tables=bs, valid_lens_tables=vl,
        k_scales=ks, v_scales=vs,
        attn_logit_softcapping=30.0,
        sliding_window=96,
    )
    max_diff = (o_tri - o_ref).abs().max().item()
    # Ampere/Hopper/Blackwell (sm_80+) execute FP32 tl.dot on 10-bit TF32 Tensor Cores;
    # for synthetic INT8 V values up to magnitude ~12.7, ~0.2% relative error (~0.025) is expected.
    tol = 2.5e-2 if (mode == "int8" and torch.cuda.get_device_capability(dev)[0] >= 8) else 5e-3
    assert max_diff < tol, f"{mode} prefill parity failed: max_diff={max_diff} (tol={tol})"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_hopper_blackwell_native_fp8_prefill_and_decode_parity():
    """Verifies sm_89+ native FP8 E4M3 Tensor Core GQA-SplitKV prefill and FP8 decode parity."""
    from dag_kv.kernels.dispatch import adjoint_prefill_attention
    from dag_kv.kernels.pytorch_fallbacks import pytorch_adjoint_paged_attention, pytorch_adjoint_prefill_attention
    from dag_kv.kernels.triton_adjoint_paged_attn import triton_adjoint_paged_attention_int8
    from dag_kv.kernels.triton_adjoint_prefill import _supports_native_fp8

    dev = torch.device("cuda:0")
    if not _supports_native_fp8(dev):
        pytest.skip("Native FP8 Tensor Core path requires Ada/Hopper/Blackwell (sm_89+)")

    torch.manual_seed(7)
    B, H, M, H_kv, D, BS = 1, 16, 64, 2, 128, 16
    num_blocks = 32
    q = torch.randn(B, H, M, D, device=dev, dtype=torch.float16) * 0.5
    k_raw = torch.randn(num_blocks, H_kv, BS, D, device=dev, dtype=torch.float16) * 0.5
    v_raw = torch.randn(num_blocks, H_kv, BS, D, device=dev, dtype=torch.float16) * 0.5
    ks = k_raw.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 448.0
    vs = v_raw.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 448.0
    k_fp8 = (k_raw.float() / ks).clamp(-448, 448).to(torch.float8_e4m3fn)
    v_fp8 = (v_raw.float() / vs).clamp(-448, 448).to(torch.float8_e4m3fn)

    bt = torch.arange(num_blocks, device=dev, dtype=torch.int32).unsqueeze(0)
    ot = torch.zeros_like(bt)
    ot[:, 8:] = 17
    q_pos = torch.arange(448, 448 + M, device=dev, dtype=torch.int32).unsqueeze(0)
    bs_tbl = (torch.arange(num_blocks, device=dev, dtype=torch.int32) * BS).unsqueeze(0)
    vl_tbl = torch.full((1, num_blocks), BS, device=dev, dtype=torch.int32)

    o_tri = adjoint_prefill_attention(
        q=q, q_positions=q_pos, k_pool=k_fp8, v_pool=v_fp8,
        block_tables=bt, offset_tables=ot, block_start_tables=bs_tbl, valid_lens_tables=vl_tbl,
        k_scales=ks.squeeze(-1).half(), v_scales=vs.squeeze(-1).half(), base=1000000.0,
    )
    k_deq = (k_fp8.float() * ks).half()
    v_deq = (v_fp8.float() * vs).half()
    o_ref = pytorch_adjoint_prefill_attention(
        q_bridge=q, bridge_positions=q_pos, k_pool=k_deq, v_pool=v_deq,
        block_tables=bt, offset_tables=ot, block_start_tables=bs_tbl, valid_lens_tables=vl_tbl,
        base=1000000.0,
    )
    assert (o_tri.float() - o_ref.float()).abs().max().item() < 1e-2

    from dag_kv.kernels.pytorch_fallbacks import pytorch_adjoint_paged_attention
    q_dec = q[:, :, -1:, :].contiguous()
    sl = torch.tensor([512], device=dev, dtype=torch.int32)
    d_tri = triton_adjoint_paged_attention_int8(
        q=q_dec, k_pool=k_fp8, v_pool=v_fp8,
        k_scales=ks.squeeze(-1).half(), v_scales=vs.squeeze(-1).half(),
        block_tables=bt, offset_tables=ot, seq_lens=sl,
        block_start_tables=bs_tbl, valid_lens_tables=vl_tbl, base=1000000.0,
    )
    d_ref = pytorch_adjoint_paged_attention(
        q=q_dec, k_pool=k_deq, v_pool=v_deq,
        block_tables=bt, offset_tables=ot, seq_lens=sl,
        block_start_tables=bs_tbl, valid_lens_tables=vl_tbl, base=1000000.0,
    )
    assert (d_tri.float() - d_ref.float()).abs().max().item() < 5e-3


# ---------------------------------------------------------------------------
# 2. Fused Single-Pass Repair+Suffix & Non-Zero-Delta CoW Tail-Block Guard
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("quant", ["none", "k8v4"])
def test_fused_repair_and_prefill_parity_and_delta_tail_guard(quant):
    """Fused repair_and_prefill_suffix matches separate repair + prefill and guards delta!=0 tails."""
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev.startswith("cuda") else torch.float32
    model = _make_tiny_qwen(seed=11).to(device=dev, dtype=dt)
    tok = _DummyTokenizer()

    eng = Qwen2DAGKVEngine(
        model=model, tokenizer=tok, device=dev, dtype=dt,
        block_size=16, max_num_blocks=256, quantization=quant,
        bridge_top_k=0.25, enable_prefix_bypass=False, enable_query_guided_bridge=False,
    )
    # Chunk lengths deliberately NOT multiples of 16 so final block is partial (valid_tokens < 16)
    c0 = eng.prefill_canonical_chunk(list(range(20, 43)))   # 23 tokens
    c1 = eng.prefill_canonical_chunk(list(range(50, 75)))   # 25 tokens -> last block has 9 valid toks, delta != 0
    c2 = eng.prefill_canonical_chunk(list(range(80, 101)))  # 21 tokens -> last block has 5 valid toks, delta != 0
    suffix = [15, 16, 17, 18, 19, 20]

    # Separate path (with 100% repair on final partial block to force CoW shadow on delta != 0 tail block!)
    t_sep, toks_sep = eng.assemble_prompt_dag([c0, c1, c2], seq_id="sep")
    eng.repair_bridge_tokens(t_sep, [c0, c1, c2], top_k_percent=1.0)
    # Verify last doc block is now a CoW shadow with delta != 0
    last_doc_blk = t_sep.blocks[-1]
    assert last_doc_blk.is_cow_shadow and last_doc_blk.delta != 0 and last_doc_blk.valid_tokens < 16
    l_sep = eng.append_and_prefill_tokens(t_sep, suffix, start_pos=len(toks_sep))
    # Verify suffix allocated a FRESH delta=0 block rather than appending into the delta!=0 tail!
    assert t_sep.blocks[-1].delta == 0
    assert t_sep.blocks[-1].valid_tokens == len(suffix)

    # Fused single-pass path
    t_fus, toks_fus = eng.assemble_prompt_dag([c0, c1, c2], seq_id="fus")
    l_fus, st_fus = eng.repair_and_prefill_suffix(
        t_fus, [c0, c1, c2], suffix, start_pos=len(toks_fus), top_k_percent=1.0
    )
    assert st_fus["fused_pass"] is True
    assert t_fus.blocks[-1].delta == 0
    assert t_fus.blocks[-1].valid_tokens == len(suffix)

    max_diff = (l_sep - l_fus).abs().max().item()
    tol = 5e-2 if quant == "k8v4" else 1e-2
    assert max_diff < tol, f"Fused vs separate mismatch ({quant}): max_diff={max_diff}"

    # Verify pyramid pruning on fused pass preserves all suffix tokens
    t_pyr, toks_pyr = eng.assemble_prompt_dag([c0, c1, c2], seq_id="pyr")
    l_pyr, _ = eng.repair_and_prefill_suffix(
        t_pyr, [c0, c1, c2], suffix, start_pos=len(toks_pyr),
        top_k_percent=0.5, pyramid_schedule=[(1, 0.5)], return_all_logits=True,
    )
    assert l_pyr.shape[0] == len(suffix)

    eng.block_manager.free_sequence(t_sep)
    eng.block_manager.free_sequence(t_fus)
    eng.block_manager.free_sequence(t_pyr)


# ---------------------------------------------------------------------------
# 3. Hybrid Prefix-Chain Bypass: Full Hit, Partial Hit, Zero Leakage, Invalidation
# ---------------------------------------------------------------------------
def test_hybrid_prefix_chain_bypass_lifecycle_and_zero_block_leak():
    """Tests full prefix hit, partial prefix hit, zero free_blocks leak, and chunk invalidation."""
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev.startswith("cuda") else torch.float32
    model = _make_tiny_qwen(seed=21).to(device=dev, dtype=dt)
    tok = _DummyTokenizer()

    eng = Qwen2DAGKVEngine(
        model=model, tokenizer=tok, device=dev, dtype=dt,
        block_size=16, max_num_blocks=256, quantization="none",
        bridge_top_k=0.20, enable_prefix_bypass=True, enable_query_guided_bridge=False,
    )
    c0 = eng.prefill_canonical_chunk(list(range(10, 42)))
    c1 = eng.prefill_canonical_chunk(list(range(42, 74)))
    c2 = eng.prefill_canonical_chunk(list(range(74, 106)))
    c3 = eng.prefill_canonical_chunk(list(range(106, 138)))
    free_before = len(eng.block_manager.free_blocks)
    suffix = [15, 16, 17, 18]

    # 1) Cold miss on [c0, c1, c2] -> computes & snapshots compact deltas
    t1, d1 = eng.assemble_prompt_dag([c0, c1, c2], seq_id="r1")
    l1, s1 = eng.repair_and_prefill_suffix(t1, [c0, c1, c2], suffix, start_pos=len(d1))
    assert s1["prefix_bypass_hit"] is False
    assert s1["num_recomputed"] > 0
    eng.block_manager.free_sequence(t1)
    # Zero physical blocks pinned by prefix bypass cache!
    assert len(eng.block_manager.free_blocks) == free_before

    # 2) Full prefix hit on [c0, c1, c2] -> 0 recomputed bridge tokens, matching logits!
    t2, d2 = eng.assemble_prompt_dag([c0, c1, c2], seq_id="r2")
    l2, s2 = eng.repair_and_prefill_suffix(t2, [c0, c1, c2], suffix, start_pos=len(d2))
    assert s2["prefix_bypass_hit"] is True
    assert s2["num_recomputed"] == 0
    assert s2["num_repaired"] == s1["num_repaired"]
    assert (l1 - l2).abs().max().item() < 2e-2
    eng.block_manager.free_sequence(t2)
    assert len(eng.block_manager.free_blocks) == free_before

    # 3) Partial prefix hit on [c0, c1, c3] -> bypasses c1, repairs ONLY c3!
    t3, d3 = eng.assemble_prompt_dag([c0, c1, c3], seq_id="r3")
    _, s3 = eng.repair_and_prefill_suffix(t3, [c0, c1, c3], suffix, start_pos=len(d3))
    assert s3["prefix_bypass_chunks"] == 2
    assert s3["prefix_bypass_hit"] is False
    assert 0 < s3["num_recomputed"] < s1["num_repaired"]
    eng.block_manager.free_sequence(t3)
    assert len(eng.block_manager.free_blocks) == free_before

    # 4) Invalidating c1 automatically purges all cached prefix entries containing c1
    assert len(eng._repaired_prefix_deltas) > 0
    eng.invalidate_chunk(c1.chunk_id)
    assert all(c1.chunk_id not in k[0] for k in eng._repaired_prefix_deltas.keys())


# ---------------------------------------------------------------------------
# 4. Neural-IDF Query-Guided Global LSE Relevance Unit Test
# ---------------------------------------------------------------------------
def test_compute_query_relevance_scores_suppresses_boilerplate_and_highlights_needle():
    """Verifies Neural-IDF suppresses frequent filler tokens and boosts rare query spans."""
    torch.manual_seed(0)
    H = 64
    vocab = torch.nn.functional.normalize(torch.randn(100, H), dim=-1)
    # 4 chunks of 80 tokens each made of repeated boilerplate tokens [0..9]
    boiler = torch.arange(80) % 10
    chunks = [boiler.clone() for _ in range(4)]
    # Plant a unique rare entity token 77 at pos 30 of chunk 2 (followed by value at pos 31..36)
    chunks[2][30] = 77
    chunks[2][31] = 78

    all_ids = torch.cat(chunks, dim=0)
    c_emb = vocab[all_ids]
    # Query contains BOTH boilerplate tokens [0, 1, 2] AND rare entity token 77!
    q_emb = vocab[torch.tensor([0, 1, 2, 77])]

    rels = compute_query_relevance_scores(c_emb, q_emb, [80, 80, 80, 80], window_right=8, window_left=2)
    assert len(rels) == 4
    # Boilerplate chunks 0, 1, 3 must stay near zero
    for ci in (0, 1, 3):
        assert rels[ci].max().item() < 0.05
    # Chunk 2 must peak at 1.0 around pos 30..38 (covering both key 77 and adjacent value 78..38!)
    assert rels[2][30].item() > 0.95
    assert rels[2][35].item() > 0.95
    assert rels[2][0].item() < 0.05

    # Query containing ONLY boilerplate tokens -> gracefully falls back to all zeros
    rels_generic = compute_query_relevance_scores(c_emb, vocab[torch.tensor([0, 1, 2])], [80, 80, 80, 80])
    assert all(r.max().item() == 0.0 for r in rels_generic)


# ---------------------------------------------------------------------------
# 5. Batched CoW Shadow Allocation & Refcounts
# ---------------------------------------------------------------------------
def test_create_cow_shadow_blocks_batch_dedup_and_refcounts():
    """Verifies batched CoW shadows deduplicate repeated logical blocks and keep exact refcounts."""
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev.startswith("cuda") else torch.float32
    model = _make_tiny_qwen(seed=33).to(device=dev, dtype=dt)
    tok = _DummyTokenizer()
    eng = Qwen2DAGKVEngine(
        model=model, tokenizer=tok, device=dev, dtype=dt,
        block_size=16, max_num_blocks=128, quantization="k8v4",
    )
    c0 = eng.prefill_canonical_chunk(list(range(10, 58)))  # 48 tokens = 3 blocks
    free_start = len(eng.block_manager.free_blocks)

    tbl, _ = eng.assemble_prompt_dag([c0], seq_id="cow_batch")
    orig_p1 = tbl.blocks[1].physical_idx
    orig_p2 = tbl.blocks[2].physical_idx
    # Request shadows with duplicate indices [1, 1, 2, 1] -> only 2 blocks should be allocated!
    out_phys = eng.block_manager.create_cow_shadow_blocks_batch(tbl, [1, 1, 2, 1])
    assert out_phys[0] == out_phys[1] == out_phys[3]
    assert out_phys[0] != orig_p1 and out_phys[2] != orig_p2
    assert len(eng.block_manager.free_blocks) == free_start - 2
    assert torch.equal(eng.block_manager.k_pool[out_phys[0]], eng.block_manager.k_pool[orig_p1])
    assert torch.equal(eng.block_manager.v_pool[out_phys[2]], eng.block_manager.v_pool[orig_p2])

    eng.block_manager.free_sequence(tbl)
    assert len(eng.block_manager.free_blocks) == free_start


# ---------------------------------------------------------------------------
# 6. CUDAGraphDecodeRunner Bit-Exact Parity on Padded K8V4
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_triton_available()),
    reason="Requires CUDA + Triton",
)
def test_cuda_graph_decode_runner_exact_parity_k8v4():
    """Verifies CUDA Graph decode replay matches padded eager decode bit-for-bit on K8V4."""
    dev = "cuda:0"
    model = _make_tiny_qwen(seed=55, num_heads=16, num_kv_heads=2, head_dim=64).to(device=dev, dtype=torch.float16)
    tok = _DummyTokenizer()
    eng = Qwen2DAGKVEngine(
        model=model, tokenizer=tok, device=dev, dtype=torch.float16,
        block_size=16, max_num_blocks=256, quantization="k8v4",
        bridge_top_k=0.10, enable_prefix_bypass=False,
    )
    c0 = eng.prefill_canonical_chunk(list(range(10, 60)))
    c1 = eng.prefill_canonical_chunk(list(range(60, 110)))
    tbl, dtoks = eng.assemble_prompt_dag([c0, c1], seq_id="cg_test")
    suffix = [15, 16, 17, 18, 19]
    logits, _ = eng.repair_and_prefill_suffix(tbl, [c0, c1], suffix, start_pos=len(dtoks))

    cur_p = len(dtoks) + len(suffix)
    tok0 = int(torch.argmax(logits).item())
    # Allocate decode slot manually so both eager(padded=64) and cg(64) run on identical block state
    last_blk = tbl.blocks[-1]
    p, slot = last_blk.physical_idx, last_blk.valid_tokens
    last_blk.valid_tokens += 1
    M = 64
    n_b = len(tbl.blocks)

    bt = torch.zeros((1, M), dtype=torch.int32, device=dev)
    ot = torch.zeros((1, M), dtype=torch.int32, device=dev)
    bs = torch.zeros((1, M), dtype=torch.int32, device=dev)
    vl = torch.zeros((1, M), dtype=torch.int32, device=dev)
    sl = torch.tensor([cur_p + 1], dtype=torch.int32, device=dev)
    bt[0, :n_b] = tbl.get_physical_indices(device=dev)
    ot[0, :n_b] = tbl.get_deltas(device=dev)
    bs[0, :n_b] = tbl.get_block_starts(device=dev)
    vl[0, :n_b] = tbl.get_valid_tokens(device=dev)

    out_eager_pad = eng._forward_decode_tensors(
        torch.tensor([[tok0]], dtype=torch.long, device=dev),
        torch.tensor([float(cur_p)], dtype=torch.float32, device=dev),
        torch.tensor([p], dtype=torch.long, device=dev),
        torch.tensor([slot], dtype=torch.long, device=dev),
        bt, ot, bs, vl, sl,
    )

    eng.enable_cuda_graph_decode(batch_sizes=(1,), max_blocks_cap=M)
    out_cg = eng._cuda_graph_runners[1].replay([tok0], [cur_p], [p], [slot], [tbl])
    assert (out_eager_pad - out_cg).abs().max().item() == 0.0
    eng.block_manager.free_sequence(tbl)


# ---------------------------------------------------------------------------
# 7. GQA-Grouped Split-KV Tiled Prefill (incl. non-pow2 GQA=7 & splits=8)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_triton_available()),
    reason="Requires CUDA + Triton",
)
@pytest.mark.parametrize("h_kvh", [(16, 2), (28, 4)])
def test_gqa_grouped_splitkv_prefill_parity(h_kvh):
    """Verifies GQA-packed Split-KV prefill (incl. odd GQA=7 & splits=8) across FP16/INT8/K8V4."""
    from dag_kv.kernels.triton_adjoint_prefill import triton_adjoint_prefill_attention

    torch.manual_seed(77)
    dev = "cuda:0"
    H, KVH = h_kvh
    B, BS, D, M, q_len = 1, 16, 128, 136, 27  # M>=128 triggers splits=8!
    q = torch.randn(B, H, q_len, D, device=dev, dtype=torch.float16)
    q_pos = torch.arange(M * BS - q_len, M * BS, device=dev, dtype=torch.int32).unsqueeze(0)
    bt = torch.arange(M, device=dev, dtype=torch.int32).unsqueeze(0)
    ot = torch.zeros(B, M, device=dev, dtype=torch.int32)
    ot[0, 10:] = 96
    bs = (torch.arange(M, device=dev, dtype=torch.int32) * BS).unsqueeze(0)
    vl = torch.full((B, M), BS, device=dev, dtype=torch.int32)
    vl[0, -1] = 13

    # FP16
    kf = torch.randn(M, KVH, BS, D, device=dev, dtype=torch.float16) * 0.4
    vf = torch.randn(M, KVH, BS, D, device=dev, dtype=torch.float16) * 0.4
    o_fp = triton_adjoint_prefill_attention(q, q_pos, kf, vf, bt, ot, block_start_tables=bs, valid_lens_tables=vl, attn_logit_softcapping=30.0, sliding_window=128)
    r_fp = pytorch_adjoint_prefill_attention(q, q_pos, kf, vf, bt, ot, block_start_tables=bs, valid_lens_tables=vl, attn_logit_softcapping=30.0, sliding_window=128)
    assert (o_fp - r_fp).abs().max().item() < 2e-3

    # K8V4
    ki = torch.randint(-127, 127, (M, KVH, BS, D), device=dev, dtype=torch.int8)
    vu = torch.randint(0, 255, (M, KVH, BS, D // 2), device=dev, dtype=torch.uint8)
    ks = torch.rand(M, KVH, BS, 1, device=dev, dtype=torch.float16) * 0.08 + 0.01
    vsu = torch.rand(M, KVH, BS, D // 32, device=dev, dtype=torch.float16) * 0.08 + 0.01
    o_k8 = triton_adjoint_prefill_attention(q, q_pos, ki, vu, bt, ot, block_start_tables=bs, valid_lens_tables=vl, k_scales=ks, v_scales=vsu, attn_logit_softcapping=30.0, sliding_window=128)
    r_k8 = pytorch_adjoint_prefill_attention(q, q_pos, ki, vu, bt, ot, block_start_tables=bs, valid_lens_tables=vl, k_scales=ks, v_scales=vsu, attn_logit_softcapping=30.0, sliding_window=128)
    assert (o_k8 - r_k8).abs().max().item() < 2e-3


# ---------------------------------------------------------------------------
# 8. Prompt-Lookup Speculative Decoding & Batched Ragged Multi-Request Prefill
# ---------------------------------------------------------------------------
def test_speculative_decoding_lossless_and_batched_ragged_prefill():
    """Verifies 100% lossless speculative decode (with rollback) and ragged B=3 batched prefill."""
    from dag_kv import PromptLookupDrafter

    # Drafter unit check
    drafter = PromptLookupDrafter(max_ngram=3, min_ngram=2, max_draft_tokens=4)
    drafter.reset([10, 20, 30, 40, 50, 60, 70])
    assert drafter.draft([99, 20, 30], k=3) == [40, 50, 60]
    assert drafter.draft([1, 2, 3], k=3) == []

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev.startswith("cuda") else torch.float32
    model = _make_tiny_qwen(seed=91).to(device=dev, dtype=dt)
    tok = _DummyTokenizer()
    eng = Qwen2DAGKVEngine(
        model=model, tokenizer=tok, device=dev, dtype=dt,
        block_size=16, max_num_blocks=256, quantization="k8v4",
    )
    c0 = eng.prefill_canonical_chunk(list(range(20, 60)))
    c1 = eng.prefill_canonical_chunk(list(range(60, 100)))
    free_before = len(eng.block_manager.free_blocks)

    # 1) Lossless speculative decoding with mixed accepted & rejected drafts
    std_ids, _ = eng.generate([c0, c1], prompt_suffix="query", max_new_tokens=14, temperature=0.0)
    spec_res = eng.generate_speculative(
        [c0, c1], prompt_suffix="query", max_new_tokens=14, draft_k=4,
        draft_fn=lambda ctx, k: [std_ids[min(len(std_ids) - 1, len(ctx) % len(std_ids))], 77, 88, 99][:k],
    )
    assert spec_res["tokens"] == std_ids
    assert spec_res["verify_steps"] > 0
    assert len(eng.block_manager.free_blocks) == free_before

    # 2) Ragged B=3 batched suffix prefill matches serial prefill
    q_lists = [[15, 16, 17], [20, 21, 22, 23, 24, 25, 26], [30, 31, 32, 33]]
    orders = [[c0, c1], [c1, c0], [c0, c1]]
    ser_logits = []
    for i in range(3):
        tb, dt_toks = eng.assemble_prompt_dag(orders[i], seq_id=f"s_{i}")
        ser_logits.append(eng.append_and_prefill_tokens(tb, q_lists[i], start_pos=len(dt_toks)))
        eng.block_manager.free_sequence(tb)

    bat_tables, bat_starts = [], []
    for i in range(3):
        tb, dt_toks = eng.assemble_prompt_dag(orders[i], seq_id=f"b_{i}")
        bat_tables.append(tb)
        bat_starts.append(len(dt_toks))
    bat_logits = eng.batched_append_and_prefill_tokens(bat_tables, q_lists, bat_starts)
    for i in range(3):
        assert (ser_logits[i] - bat_logits[i]).abs().max().item() < 5e-2
        eng.block_manager.free_sequence(bat_tables[i])
    assert len(eng.block_manager.free_blocks) == free_before


# ---------------------------------------------------------------------------
# 9. Native vLLM Adjoint AttentionBackend Hook (CPU + GPU)
# ---------------------------------------------------------------------------
def test_vllm_native_adjoint_attention_backend():
    """Verifies DAGKVvLLMAttentionBackend decode/prefill/swap_blocks/copy_blocks on CPU or GPU."""
    import math
    from dag_kv import (
        DAGKVAttentionMetadata,
        DAGKVvLLMAttentionBackend,
        DAGKVvLLMAttentionImpl,
        get_vllm_attention_backend,
    )
    from dag_kv.kernels.pytorch_fallbacks import pytorch_adjoint_paged_attention

    assert get_vllm_attention_backend() is DAGKVvLLMAttentionBackend
    assert DAGKVvLLMAttentionBackend.get_name() == "DAG_KV_ADJOINT"
    assert DAGKVvLLMAttentionBackend.get_impl_cls() is DAGKVvLLMAttentionImpl

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev.startswith("cuda") else torch.float32
    B, H, KVH, BS, D, M = 1, 8, 2, 16, 64, 8
    kv_shape = DAGKVvLLMAttentionBackend.get_kv_cache_shape(M, BS, KVH, D)
    assert kv_shape == (2, M, BS, KVH, D)
    kv_cache = torch.randn(kv_shape, device=dev, dtype=dt) * 0.3

    impl = DAGKVvLLMAttentionImpl(num_heads=H, head_dim=D, scale=1.0 / math.sqrt(D), num_kv_heads=KVH)
    q = torch.randn(B, H * D, device=dev, dtype=dt)
    k_new = torch.randn(B, KVH, D, device=dev, dtype=dt) * 0.3
    v_new = torch.randn(B, KVH, D, device=dev, dtype=dt) * 0.3
    bt = torch.arange(M, device=dev, dtype=torch.int32).unsqueeze(0)
    ot = torch.zeros(B, M, device=dev, dtype=torch.int32)
    ot[0, 3:] = 48
    sl = torch.tensor([M * BS], device=dev, dtype=torch.int32)
    meta = DAGKVAttentionMetadata(
        block_tables=bt, seq_lens=sl,
        slot_mapping=torch.tensor([M * BS - 1], device=dev, dtype=torch.long),
        offset_tables=ot,
    )
    out = impl.forward(q, k_new, v_new, kv_cache, meta)
    ref = pytorch_adjoint_paged_attention(
        q.view(B, 1, H, D).transpose(1, 2), kv_cache[0].transpose(1, 2), kv_cache[1].transpose(1, 2), bt, ot, sl
    ).transpose(1, 2).reshape(B, H * D)
    assert (out - ref).abs().max().item() < 5e-3

    # Verify copy_blocks & swap_blocks
    DAGKVvLLMAttentionBackend.copy_blocks([kv_cache], torch.tensor([[0, 1]], dtype=torch.long))
    assert torch.equal(kv_cache[:, 0], kv_cache[:, 1])
    dst_cache = torch.zeros_like(kv_cache)
    DAGKVvLLMAttentionBackend.swap_blocks(kv_cache, dst_cache, torch.tensor([[2, 5]], dtype=torch.long))
    assert torch.equal(dst_cache[:, 5], kv_cache[:, 2])


# ---------------------------------------------------------------------------
# 10. AsyncTierPrefetcher + NIXLRDMAKVStore + Interactive Demo Smoke Test
# ---------------------------------------------------------------------------
def test_async_prefetcher_rdma_store_and_demo_smoke(tmp_path):
    """Verifies AsyncTierPrefetcher, NIXLRDMAKVStore (P2P/SHM + wire), and demo/app.py state."""
    from dag_kv import AsyncTierPrefetcher, DiskKVCache, NIXLRDMAKVStore

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev.startswith("cuda") else torch.float32
    rdma = NIXLRDMAKVStore(backend="auto", namespace="test_rdma")
    disk = DiskKVCache(cache_dir=tmp_path, namespace="test_pf", remote_store=rdma)

    model = _make_tiny_qwen(seed=101).to(device=dev, dtype=dt)
    tok = _DummyTokenizer()
    e0 = Qwen2DAGKVEngine(model=model, tokenizer=tok, device=dev, dtype=dt, block_size=16, max_num_blocks=128, disk_store=disk)
    c0 = e0.prefill_canonical_chunk(list(range(20, 56)))
    c1 = e0.prefill_canonical_chunk(list(range(56, 92)))

    # Direct tensor P2P/DMA transfer (cross-GPU when 2 GPUs available)
    k0, v0 = e0.block_manager.reconstruct_chunk_kv(c0.chunk_id, device=dev, dtype=dt)
    rdma.put_tensors(c0.chunk_id, {"k": k0, "v": v0}, keep_on_gpu=(dev.startswith("cuda")))
    dst_dev = "cuda:1" if (torch.cuda.is_available() and torch.cuda.device_count() >= 2) else dev
    got_t, _ = rdma.get_tensors(c0.chunk_id, dst_device=dst_dev)
    assert torch.equal(got_t["k"].cpu(), k0.cpu()) and torch.equal(got_t["v"].cpu(), v0.cpu())

    # Async CUDA-stream / background thread prefetcher into fresh engine
    e1 = Qwen2DAGKVEngine(model=model, tokenizer=tok, device=dev, dtype=dt, block_size=16, max_num_blocks=128, disk_store=disk)
    pf = AsyncTierPrefetcher(disk_cache=disk, device=torch.device(dev), dtype=dt, max_workers=2)
    resolved = pf.prefetch_and_register(e1, [c0.chunk_id, c1.chunk_id])
    assert set(resolved.keys()) == {c0.chunk_id, c1.chunk_id}
    assert not resolved[c0.chunk_id].has_materialized_kv
    k1, v1 = e1.block_manager.reconstruct_chunk_kv(c0.chunk_id, device=dev, dtype=dt)
    assert torch.equal(k0.cpu(), k1.cpu()) and torch.equal(v0.cpu(), v1.cpu())
    pf.close()

    # Demo app CPU simulation smoke test (zero gradio import required)
    import importlib.util
    from pathlib import Path
    demo_path = Path(__file__).resolve().parent.parent / "demo" / "app.py"
    spec = importlib.util.spec_from_file_location("dag_kv_demo_app", str(demo_path))
    demo_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo_mod)
    state = demo_mod._DemoState(model_id=None, quantization="k8v4", cpu_demo=True)
    ans, met = state.run_permuted_rag("Doc B (Beta Passkey), Doc A (Alpha Passkey)", "What are passkeys?", True)
    assert "849201" in ans and "100%" in met
    ast_md1 = state.run_ast_edit(demo_mod.DEFAULT_CODE)
    ast_md2 = state.run_ast_edit(demo_mod.DEFAULT_CODE.replace("x * factor", "x * factor * 1.0"))
    assert "CACHED" in ast_md2
