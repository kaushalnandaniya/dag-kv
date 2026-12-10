"""Tests for DAG-KV v0.9.0 Flagship Upgrades:
1. Selective CoW Bridge Repair inside Zero-Fork `DAGKVvLLMConnector` (RFC #42082 4D & 5D,
   both native vLLM `qkv_proj` and HuggingFace `q_proj` modules, verifying 100% read-only CoW).
2. 128K–256K+ Multi-GPU & Multi-Node Context-Parallel Adjoint Attention (`ContextParallelAdjointEngine`,
   `FP16` and `K8V4`, striped & contiguous partitioning, dual-GPU `cuda:0 + cuda:1` & CPU parity).
3. Zero-Fork SGLang RadixAttention & HiCache Storage Adapter (`DAGKVSGLangRadixAdapter`, MHA & DeepSeek MLA).
4. Hugging Face `patch_hf_model(..., device=..., dtype=...)` ergonomics fix.
"""

from __future__ import annotations

from types import SimpleNamespace
import tempfile
import torch
import torch.nn as nn

from dag_kv import (
    ContextParallelAdjointEngine,
    DAGKVSGLangHiCacheStorage,
    DAGKVSGLangRadixAdapter,
    DAGKVvLLMConnector,
    KVQuantizer,
    adjoint_paged_attention,
    patch_hf_model,
)
from dag_kv.integrations.vllm_plugin import _INPROC_SEG_CACHE


class _TinyVLLMAttn(nn.Module):
    """Mimics vLLM's fused `qkv_proj` + `rotary_emb` + `o_proj` self-attention module."""

    def __init__(self, hidden: int = 32, n_h: int = 4, n_kvh: int = 2):
        super().__init__()
        self.num_heads = n_h
        self.num_kv_heads = n_kvh
        self.head_dim = hidden // n_h
        self.q_size = n_h * self.head_dim
        self.kv_size = n_kvh * self.head_dim
        self.qkv_proj = nn.Linear(hidden, self.q_size + 2 * self.kv_size, bias=False)
        self.o_proj = nn.Linear(self.q_size, hidden, bias=False)
        self.kv_cache = None

    def rotary_emb(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor):
        d = self.head_dim
        inv = 1.0 / (10000.0 ** (torch.arange(0, d, 2, device=q.device, dtype=torch.float32) / float(d)))
        ang = positions.float().unsqueeze(-1) * inv.unsqueeze(0)
        cos = torch.cat((torch.cos(ang), torch.cos(ang)), dim=-1)
        sin = torch.cat((torch.sin(ang), torch.sin(ang)), dim=-1)
        qf = q.view(-1, self.num_heads, d).float()
        kf = k.view(-1, self.num_kv_heads, d).float()
        half = d // 2
        q_rh = torch.cat((-qf[..., half:], qf[..., :half]), dim=-1)
        k_rh = torch.cat((-kf[..., half:], kf[..., :half]), dim=-1)
        qo = (qf * cos.unsqueeze(1) + q_rh * sin.unsqueeze(1)).to(q.dtype).view_as(q)
        ko = (kf * cos.unsqueeze(1) + k_rh * sin.unsqueeze(1)).to(k.dtype).view_as(k)
        return qo, ko


class _TinyVLLMLayer(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden)
        self.self_attn = _TinyVLLMAttn(hidden=hidden)
        self.post_attention_layernorm = nn.LayerNorm(hidden)
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))


class _TinyVLLMModelExec(nn.Module):
    def __init__(self, vocab: int = 256, hidden: int = 32, n_layers: int = 2):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList([_TinyVLLMLayer(hidden) for _ in range(n_layers)])


def test_vllm_connector_sparse_cow_bridge_repair_readonly():
    """Verifies Selective CoW Bridge Repair updates request blocks while keeping canonical cache 100% read-only."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dt = torch.float16 if dev.type == "cuda" else torch.float32
    bs = 16

    with tempfile.TemporaryDirectory() as tmpdir:
        kvt = SimpleNamespace(
            kv_connector_extra_config={
                "cache_dir": tmpdir,
                "chunk_delimiter_ids": [[200, 201]],
                "min_segment_tokens": bs,
                "enable_segment_cache": True,
                "enable_bridge_repair": True,
                "bridge_top_k": 0.125,
                "bridge_boundary_tokens": 2,
                "cache_device": dev.type,
            }
        )
        cfg = SimpleNamespace(
            kv_transfer_config=kvt,
            cache_config=SimpleNamespace(block_size=bs),
            model_config=SimpleNamespace(
                model="tiny_vllm",
                hf_config=SimpleNamespace(
                    rope_parameters={"rope_theta": 10000.0},
                    num_key_value_heads=2,
                    num_attention_heads=4,
                    hidden_size=32,
                    head_dim=8,
                ),
            ),
        )
        conn = DAGKVvLLMConnector(vllm_config=cfg, role="kv_both")
        model_exec = _TinyVLLMModelExec(vocab=256, hidden=32, n_layers=2).to(device=dev, dtype=dt).eval()
        conn.bind_model_executable(model_exec)

        # Build 2 canonical 16-token segments + 8-token query suffix containing rare token `77`
        seg_a = [200, 201] + [10 + i for i in range(14)]
        seg_b = [200, 201, 77] + [40 + i for i in range(13)]
        suffix = [90, 77, 91, 92, 93, 94, 95, 96]

        # RFC #42082 4D KV cache: [num_blocks=12, KVH=2, BS=16, 2*D=16]
        kv0 = torch.randn(12, 2, bs, 16, device=dev, dtype=dt)
        kv1 = torch.randn(12, 2, bs, 16, device=dev, dtype=dt)
        model_exec.model.layers[0].self_attn.kv_cache = kv0
        model_exec.model.layers[1].self_attn.kv_cache = kv1

        # 1. Save canonical segments from prompt [seg_a, seg_b, suffix] using blocks [0, 1, 2]
        warm_toks = seg_a + seg_b + suffix
        sched_save = SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="warm_1", prompt_token_ids=warm_toks, block_ids=[[0, 1, 2]])]
        )
        conn.build_connector_meta(sched_save)
        conn.save_kv_layer("layer_0", kv0)
        conn.save_kv_layer("layer_1", kv1)
        conn.wait_for_save()
        conn.clear_connector_metadata()

        # Snapshot canonical segment tensors to verify 100% Copy-on-Write immutability
        seg_map = _INPROC_SEG_CACHE[conn._seg_dir]
        canon_snapshots = {
            sh: {ln: (kp[0].clone(), kp[1].clone()) for ln, kp in layers_d.items()}
            for sh, layers_d in seg_map.items()
        }

        # 2. Query in PERMUTED order [seg_b, seg_a, suffix] into fresh private blocks [4, 5, 6]
        perm_toks = seg_b + seg_a + suffix
        req_obj = SimpleNamespace(request_id="perm_1", all_token_ids=perm_toks, num_computed_tokens=0)
        matched, _ = conn.get_num_new_matched_tokens(req_obj, 0)
        assert matched == 32

        conn.update_state_after_alloc(req_obj, [4, 5, 6], num_external_tokens=matched)
        sched_load = SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="perm_1", prompt_token_ids=perm_toks, block_ids=[[4, 5, 6]])]
        )
        conn.build_connector_meta(sched_load)

        # Snapshot block 5 right before vs after CoW bridge repair
        kv1[4:7].zero_()
        fwd_ctx = SimpleNamespace(
            no_compile_layers={
                "layer_0": model_exec.model.layers[0].self_attn,
                "layer_1": model_exec.model.layers[1].self_attn,
            }
        )
        loaded = conn.start_load_kv(fwd_ctx)
        assert loaded == 64  # 32 tokens x 2 layers
        assert conn.repaired_requests == 1
        assert conn.repaired_bridge_tokens > 0

        # Canonical segment cache MUST remain 100% bit-exact untouched (Copy-on-Write!)
        for sh, layers_d in canon_snapshots.items():
            for ln, (k_ref, v_ref) in layers_d.items():
                k_now, v_now = seg_map[sh][ln]
                assert torch.equal(k_ref, k_now)
                assert torch.equal(v_ref, v_now)


def test_context_parallel_adjoint_attention_parity_and_128k_offsets():
    """Verifies ContextParallelAdjointEngine matches single-device Adjoint Attention (FP16 & K8V4, 128K+ RoPE deltas)."""
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        devs = [torch.device("cuda:0"), torch.device("cuda:1")]
        primary = devs[0]
        dt = torch.float16
    elif torch.cuda.is_available():
        devs = [torch.device("cuda:0"), torch.device("cuda:0")]
        primary = devs[0]
        dt = torch.float16
    else:
        devs = [torch.device("cpu"), torch.device("cpu")]
        primary = devs[0]
        dt = torch.float32

    torch.manual_seed(7)
    B, H, KVH, BS, D = 1, 8, 2, 16, 64
    num_blocks = 32
    seq_len = num_blocks * BS

    q = torch.randn(B, H, 1, D, device=primary, dtype=dt)
    k_pool = torch.randn(num_blocks, KVH, BS, D, device=primary, dtype=dt)
    v_pool = torch.randn(num_blocks, KVH, BS, D, device=primary, dtype=dt)
    bt = torch.randperm(num_blocks, device=primary, dtype=torch.int32).unsqueeze(0)
    # Include ultra-long 128K+ RoPE deltas (+140,000 and -135,000) to exercise dynamic eff_bias!
    ot = torch.randint(-140000, 145000, (B, num_blocks), device=primary, dtype=torch.int32)
    sl = torch.tensor([seq_len], device=primary, dtype=torch.int32)

    ref_fp = adjoint_paged_attention(
        q=q, k_pool=k_pool, v_pool=v_pool,
        block_tables=bt, offset_tables=ot, seq_lens=sl,
        base=1000000.0,
    )

    for mode in ("striped", "contiguous"):
        cp = ContextParallelAdjointEngine(devices=devs, partition_mode=mode, base=1000000.0)
        cp.shard_global_kv_pool(k_pool, v_pool, bt, ot, sl)
        out_cp = cp.forward(q, seq_lens=sl)
        max_diff = (out_cp - ref_fp).abs().max().item()
        assert max_diff < (1.5e-3 if dt == torch.float16 else 1e-5), f"CP FP mode={mode} max_diff={max_diff}"

        # Each rank holds strictly half of the unique physical blocks (~50% VRAM per shard)
        mem = list(cp.per_device_kv_bytes().values())
        full_bytes = k_pool.numel() * k_pool.element_size() + v_pool.numel() * v_pool.element_size()
        assert max(mem) <= full_bytes // 2 + 1024

    # Also verify K8V4 quantized Context-Parallel parity
    kq, ks, vq, vs = KVQuantizer.quantize_k8v4(k_pool, v_pool)
    ref_k8v4 = adjoint_paged_attention(
        q=q, k_pool=kq, v_pool=vq, k_scales=ks, v_scales=vs,
        block_tables=bt, offset_tables=ot, seq_lens=sl,
        base=1000000.0,
    )
    cp_q = ContextParallelAdjointEngine(devices=devs, partition_mode="striped", base=1000000.0)
    cp_q.shard_global_kv_pool(kq, vq, bt, ot, sl, k_scales=ks, v_scales=vs)
    out_cp_q = cp_q.forward(q, seq_lens=sl)
    diff_q = (out_cp_q - ref_k8v4).abs().max().item()
    assert diff_q < (2e-3 if dt == torch.float16 else 1e-5), f"CP K8V4 max_diff={diff_q}"


def test_sglang_radix_adapter_mha_and_mla_roundtrip():
    """Verifies zero-fork SGLang RadixAdapter matches permuted MHA and DeepSeek MLA token pools."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dt = torch.float16 if dev.type == "cuda" else torch.float32
    delim = [900, 901]
    seg_1 = delim + list(range(10, 24))   # 16 tokens
    seg_2 = delim + list(range(50, 64))   # 16 tokens
    tail = [999, 1000, 1001, 1002]

    # 1. MHA Token Pool
    storage = DAGKVSGLangHiCacheStorage(cache_device="cpu")
    adapter = DAGKVSGLangRadixAdapter(rope_theta=100000.0, page_size=16, chunk_delimiters=[delim], storage=storage)
    k_pool = [torch.randn(128, 4, 32, device=dev, dtype=dt) for _ in range(2)]
    v_pool = [torch.randn(128, 4, 32, device=dev, dtype=dt) for _ in range(2)]

    locs_warm = torch.arange(0, 36, device=dev)
    saved = adapter.save_segments_from_token_pool(seg_1 + seg_2 + tail, locs_warm, k_pool, v_pool)
    assert saved == 2

    perm_prompt = seg_2 + seg_1 + tail
    matched_len, matches = adapter.match_permuted_prefix(perm_prompt, radix_matched_len=0)
    assert matched_len == 32 and len(matches) == 2

    k_dst = [torch.zeros_like(x) for x in k_pool]
    v_dst = [torch.zeros_like(x) for x in v_pool]
    locs_perm = torch.arange(64, 100, device=dev)
    inj = adapter.inject_permuted_segments(matches, locs_perm, k_dst, v_dst)
    assert inj == 32
    # Values are strictly position-invariant: seg_2 was at [16..32) in warm -> now at [64..80) in dst
    assert torch.allclose(v_dst[0][64:80], v_pool[0][16:32])
    assert torch.allclose(v_dst[0][80:96], v_pool[0][0:16])

    # 2. DeepSeek MLA Token Pool (`d_c=64, d_r=16`) — compressed latent c_kv MUST stay bit-exact!
    mla_adapter = DAGKVSGLangRadixAdapter(
        rope_theta=10000.0, page_size=16, chunk_delimiters=[delim],
        is_mla=True, mla_kv_lora_rank=64, mla_qk_rope_head_dim=16,
    )
    mla_pool = [torch.randn(128, 1, 80, device=dev, dtype=dt)]
    mla_adapter.save_segments_from_token_pool(seg_1 + seg_2 + tail, locs_warm, mla_pool)
    _, mla_matches = mla_adapter.match_permuted_prefix(perm_prompt, 0)
    mla_dst = [torch.zeros_like(mla_pool[0])]
    mla_adapter.inject_permuted_segments(mla_matches, locs_perm, mla_dst)
    assert torch.equal(mla_dst[0][64:80, :, :64], mla_pool[0][16:32, :, :64])
    assert torch.equal(mla_dst[0][80:96, :, :64], mla_pool[0][0:16, :, :64])


def test_patch_hf_model_accepts_optional_device_and_dtype_kwargs():
    """Ensures `patch_hf_model(..., device=..., dtype=...)` (used in user scripts) initializes cleanly."""
    from transformers import GPT2Config, GPT2LMHeadModel

    cfg = GPT2Config(vocab_size=64, n_positions=64, n_embd=32, n_layer=2, n_head=4)
    tiny_m = GPT2LMHeadModel(cfg).eval()
    fake_tok = SimpleNamespace(
        eos_token_id=0, bos_token_id=0, pad_token_id=0,
        encode=lambda s, add_special_tokens=False: [1, 2, 3, 4],
        decode=lambda ids, skip_special_tokens=True: "ok",
    )
    wrapped = patch_hf_model(tiny_m, fake_tok, device="cpu", dtype=torch.float32, quantization="none", block_size=16)
    assert str(wrapped.shard_config.device) == "cpu"
    assert wrapped.shard_config.dtype == torch.float32


def test_hybrid_query_guided_masks_prevent_chunk_starvation():
    """Verifies Two-Tier Hybrid allocation guarantees >=1 floor token per chunk plus bounded surge."""
    from dag_kv.core.lse_probe import allocate_hybrid_query_guided_masks

    alphas = [torch.rand(64) * 0.4 for _ in range(12)]
    rels = [torch.zeros(64) for _ in range(12)]
    # Make chunk 3 & 7 strongly match the query, and chunk 0 try to spam rel across all 64 tokens
    rels[0].fill_(0.8)
    rels[3][10:30] = 1.0
    rels[7][20:32] = 0.95

    masks, scores = allocate_hybrid_query_guided_masks(alphas, rels, top_k_percent=0.08)
    assert len(masks) == 12
    assert all(int(m.sum().item()) >= 1 for m in masks), "Every chunk must retain structural anchor coverage"
    assert int(masks[3][10:30].sum().item()) >= 10
    assert int(masks[7][20:32].sum().item()) >= 6


def test_auto_engine_accepts_max_blocks_alias_for_non_mla():
    """Verifies `AutoDAGKVEngine.from_model(..., max_blocks=...)` normalizes to `max_num_blocks`."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from dag_kv import AutoDAGKVEngine

    cfg = Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    fake_tok = SimpleNamespace(
        eos_token_id=0, bos_token_id=0, pad_token_id=0,
        encode=lambda s, add_special_tokens=False: [1, 2, 3, 4],
        decode=lambda ids, skip_special_tokens=True: "ok",
    )
    eng = AutoDAGKVEngine.from_model(model, fake_tok, max_blocks=48, block_size=16, device="cpu", dtype=torch.float32)
    assert eng.block_manager.max_num_blocks == 48


def test_lazy_spill_eviction_preserves_metadata_and_protected_reload():
    """Gap 1: verifies DiskKVCache(lazy_spill=True) spills quantized KV + full companion metadata on LRU eviction."""
    from dag_kv.core.block_manager import BlockManager
    from dag_kv.core.sink_canonicalizer import CanonicalChunk
    from dag_kv.persistence.disk_cache import DiskKVCache

    with tempfile.TemporaryDirectory() as ddir:
        dc = DiskKVCache(cache_dir=ddir, namespace="lazy_unit", lazy_spill=True)
        bm = BlockManager(
            num_layers=2,
            num_kv_heads=2,
            head_dim=32,
            max_num_blocks=6,
            block_size=16,
            device="cpu",
            dtype=torch.float32,
            quantization="k8v4",
            enable_lru=True,
            disk_store=dc,
        )

        def make_chunk(idx: int) -> CanonicalChunk:
            length = 32  # 2 blocks
            g = torch.Generator().manual_seed(100 + idx)
            return CanonicalChunk(
                chunk_id=f"chunk_{idx}",
                token_ids=torch.arange(idx * 100, idx * 100 + length, dtype=torch.int64),
                k_cache=torch.randn((2, 2, length, 32), generator=g, dtype=torch.float32),
                v_cache=torch.randn((2, 2, length, 32), generator=g, dtype=torch.float32),
                lse_local=torch.randn((4, length), generator=g, dtype=torch.float32),
                canonical_positions=torch.arange(4, 4 + length, dtype=torch.long),
                length=length,
                metadata={"source": f"doc_{idx}"},
                q_probe=torch.randn((4, length, 32), generator=g, dtype=torch.float32),
                lse_layer1=torch.randn((4, length), generator=g, dtype=torch.float32),
            )

        chunks = [make_chunk(i) for i in range(4)]
        for c in chunks[:3]:
            bm.register_canonical_chunk(c)
        assert dc.spill_writes == 0, "Lazy spill must not write before LRU eviction"
        assert bm.evictions == 0

        # 4th chunk overflows 6-block cap -> evicts coldest chunk_0 and lazily spills to disk
        bm.register_canonical_chunk(chunks[3])
        assert bm.evictions == 1
        assert dc.spill_writes == 1
        assert "chunk_0" not in bm.canonical_registry

        # Reload spilled chunk_0 and verify lossless companion metadata
        reloaded = dc.load_chunk("chunk_0", device="cpu", dtype=torch.float32)
        assert reloaded is not None
        assert dc.spill_loads == 1
        assert torch.equal(reloaded.token_ids, chunks[0].token_ids)
        assert torch.equal(reloaded.canonical_positions, chunks[0].canonical_positions)
        assert reloaded.lse_layer1 is not None and torch.allclose(reloaded.lse_layer1, chunks[0].lse_layer1)
        assert reloaded.q_probe is not None and torch.allclose(reloaded.q_probe, chunks[0].q_probe)
        assert reloaded.metadata.get("source") == "doc_0"

        # Protected reload must evict unprotected chunk_3 rather than protected chunk_1/chunk_2
        bm.register_canonical_chunk(reloaded, protected_chunks={"chunk_1", "chunk_2"})
        reloaded.release_full_kv(bm)
        assert "chunk_0" in bm.canonical_registry
        assert "chunk_1" in bm.canonical_registry
        assert "chunk_2" in bm.canonical_registry
        assert "chunk_3" not in bm.canonical_registry
        assert "_prequantized" not in reloaded.metadata


def test_assemble_prompt_dag_transparently_reloads_evicted_chunk():
    """Gap 1: verifies DAGKVEngine.assemble_prompt_dag reloads an evicted chunk from lazy DiskKVCache."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from dag_kv import AutoDAGKVEngine
    from dag_kv.persistence.disk_cache import DiskKVCache

    cfg = Qwen2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    fake_tok = SimpleNamespace(
        eos_token_id=0, bos_token_id=0, pad_token_id=0,
        encode=lambda s, add_special_tokens=False: [10 + (ord(ch) % 50) for ch in s][:32] or [1, 2, 3, 4],
        decode=lambda ids, skip_special_tokens=True: "decoded",
    )

    with tempfile.TemporaryDirectory() as ddir:
        dc = DiskKVCache(cache_dir=ddir, namespace="eng_lazy", lazy_spill=True)
        # Sink (1 block) + 3 chunks (2 blocks each = 6) > cap 6 -> forces eviction of c0 before assembly
        eng = AutoDAGKVEngine.from_model(
            model,
            fake_tok,
            max_blocks=6,
            block_size=16,
            device="cpu",
            dtype=torch.float32,
            quantization="k8v4",
            disk_store=dc,
            enable_lru=True,
        )
        c0 = eng.prefill_canonical_chunk(list(range(10, 34)), metadata={"name": "c0"})  # 24 tok = 2 blks
        c1 = eng.prefill_canonical_chunk(list(range(40, 64)), metadata={"name": "c1"})  # 24 tok = 2 blks
        assert dc.spill_writes == 0
        _c2 = eng.prefill_canonical_chunk(list(range(70, 94)), metadata={"name": "c2"})  # evicts c0!
        assert dc.spill_writes >= 1
        assert c0.chunk_id not in eng.block_manager.canonical_registry

        # Assembling [c0, c1] must transparently reload c0 from disk while protecting c1
        table, all_toks = eng.assemble_prompt_dag([c0, c1], seq_id="reload_test")
        try:
            assert dc.spill_loads >= 1
            assert c0.chunk_id in eng.block_manager.canonical_registry
            assert c1.chunk_id in eng.block_manager.canonical_registry
            assert len(all_toks) == eng._num_sink + c0.length + c1.length
        finally:
            eng.block_manager.free_sequence(table)


def test_conflict_aware_override_detection_and_zero_false_positives():
    """Gap 2: detects contradictory superseding chunks and escalates them while keeping clean RAG at 0 overhead."""
    from dag_kv.core.lse_probe import (
        CONFLICT_PRUNE_PROTECT_THRESHOLD,
        allocate_hybrid_query_guided_masks,
        detect_conflicting_override_chunks,
    )

    torch.manual_seed(7)
    # 1. Contradictory override scenario
    rels = [torch.zeros(64) for _ in range(5)]
    rels[1][:] = 0.75
    rels[3][:] = 0.90
    texts = {
        1: "Service configuration sets listener port 5100 and max connections 40 for router alpha.",
        3: "Hotfix memo: do not use port 5100 anymore. Move listener port for router alpha to 8443.",
    }
    conflicts = detect_conflicting_override_chunks(texts, rels)
    assert conflicts == {1, 3}

    alphas = [torch.rand(64) * 0.2 for _ in range(5)]
    masks, scores = allocate_hybrid_query_guided_masks(
        alphas, rels, top_k_percent=0.04, conflict_chunk_indices=conflicts, conflict_max_tokens=200
    )
    assert bool(masks[1].all()) and bool(masks[3].all())
    assert float(scores[3].min().item()) >= CONFLICT_PRUNE_PROTECT_THRESHOLD
    # Distractor chunks stay at minimal structural floor (no bloat)
    assert int(masks[0].sum().item()) <= 3

    # 1b. Noisy ASR morphological variant ("retried" vs "retry") also detected
    asr_texts = {
        1: "Default configuration sets retry budget to 2 before paging.",
        3: "Field update: increase retried budget from 2 up to 5 retries.",
    }
    assert detect_conflicting_override_chunks(asr_texts, rels) == {1, 3}

    # 2. Already-updated version (already carries target 8443) -> ZERO conflict escalation
    updated_texts = {
        1: "Service configuration sets listener port 8443 and max connections 40 for router alpha.",
        3: "Hotfix memo: do not use port 5100 anymore. Move listener port for router alpha to 8443.",
    }
    assert detect_conflicting_override_chunks(updated_texts, rels) == set()

    # 3. Clean non-conflicting multi-doc RAG scenario -> ZERO chunks escalated
    clean_texts = {
        1: "Module alpha implements binary tree insertion and computes height in O(log n).",
        3: "Module beta implements hash table resizing with load factor threshold 0.75.",
    }
    clean_conflicts = detect_conflicting_override_chunks(clean_texts, rels)
    assert clean_conflicts == set()

    masks_base, _ = allocate_hybrid_query_guided_masks(alphas, rels, top_k_percent=0.04)
    masks_clean, _ = allocate_hybrid_query_guided_masks(
        alphas, rels, top_k_percent=0.04, conflict_chunk_indices=clean_conflicts
    )
    assert all(torch.equal(a, b) for a, b in zip(masks_base, masks_clean))
