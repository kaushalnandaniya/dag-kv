"""Tests for HybridDeltaNetDAGKVEngine (Qwen4-35B-A3B / Qwen3.5 / Qwen3.6 Gated DeltaNet + QSA)."""

import pytest
import torch

from dag_kv import (
    AutoDAGKVEngine,
    HybridDeltaNetDAGKVEngine,
    apply_partial_rope_delta,
    compute_gated_deltanet_chunk_operator,
)


def _reference_recurrent_gated_delta_rule(
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
) -> torch.Tensor:
    """Exact token-by-token reference recurrence for Gated DeltaNet final state."""
    bsz, seq_len, num_k, d_k = key.shape
    num_v, d_v = value.shape[-2:]
    if num_k != num_v:
        key = key.repeat_interleave(num_v // num_k, dim=2)
    k = key.float()
    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
    v = value.float()
    g_f = g.float()
    b_f = beta.float()

    state = initial_state.float().clone()
    for t in range(seq_len):
        k_t = k[:, t]  # (B, H_v, d_k)
        v_t = v[:, t]  # (B, H_v, d_v)
        decay_t = g_f[:, t].exp()[..., None, None]  # (B, H_v, 1, 1)
        beta_t = b_f[:, t][..., None]  # (B, H_v, 1)
        state = state * decay_t
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)  # (B, H_v, d_v)
        delta_v = (v_t - kv_mem) * beta_t
        state = state + k_t.unsqueeze(-1) * delta_v.unsqueeze(-2)
    return state


def test_gated_deltanet_chunk_operator_exact_associative_parity():
    """Verifies M_3 @ (M_2 @ (M_1 @ S_0 + D_1) + D_2) + D_3 matches exact recurrence across arbitrary lengths."""
    torch.manual_seed(42)
    bsz, h_k, h_v, d_k, d_v = 1, 2, 4, 32, 32
    lens = [17, 64, 95]  # Non-multiples & exact multiples of chunk_size=64
    total_len = sum(lens)

    key = torch.randn(bsz, total_len, h_k, d_k)
    val = torch.randn(bsz, total_len, h_v, d_v)
    g = -torch.rand(bsz, total_len, h_v) * 0.15  # log-space decay <= 0
    beta = torch.sigmoid(torch.randn(bsz, total_len, h_v))
    s0 = torch.randn(bsz, h_v, d_k, d_v) * 0.25

    ref_final = _reference_recurrent_gated_delta_rule(key, val, g, beta, s0)

    # Compose independently extracted per-chunk affine operators (M_c, Delta_c)
    s_cur = s0.clone()
    off = 0
    for clen in lens:
        M_c, D_c = compute_gated_deltanet_chunk_operator(
            key[:, off : off + clen],
            val[:, off : off + clen],
            g[:, off : off + clen],
            beta[:, off : off + clen],
            chunk_size=64,
            use_qk_l2norm=True,
        )
        assert M_c.shape == (bsz, h_v, d_k, d_k)
        assert D_c.shape == (bsz, h_v, d_k, d_v)
        s_cur = torch.matmul(M_c, s_cur) + D_c
        off += clen

    max_err = float((s_cur - ref_final).abs().max().item())
    assert max_err < 1e-4, f"Associative Gated DeltaNet composition drifted: max_err={max_err}"

    # Verify non-commutativity / arbitrary reordering produces exact reordered recurrence
    k_perm = torch.cat([key[:, 81:], key[:, :17], key[:, 17:81]], dim=1)
    v_perm = torch.cat([val[:, 81:], val[:, :17], val[:, 17:81]], dim=1)
    g_perm = torch.cat([g[:, 81:], g[:, :17], g[:, 17:81]], dim=1)
    b_perm = torch.cat([beta[:, 81:], beta[:, :17], beta[:, 17:81]], dim=1)
    ref_perm = _reference_recurrent_gated_delta_rule(k_perm, v_perm, g_perm, b_perm, s0)

    ops = []
    off = 0
    for clen in lens:
        ops.append(
            compute_gated_deltanet_chunk_operator(
                key[:, off : off + clen],
                val[:, off : off + clen],
                g[:, off : off + clen],
                beta[:, off : off + clen],
                chunk_size=64,
                use_qk_l2norm=True,
            )
        )
        off += clen

    s_perm = s0.clone()
    for idx in (2, 0, 1):
        M_c, D_c = ops[idx]
        s_perm = torch.matmul(M_c, s_perm) + D_c

    perm_err = float((s_perm - ref_perm).abs().max().item())
    assert perm_err < 1e-4, f"Permuted associative composition drifted: max_err={perm_err}"


def test_partial_rope_delta_exact_rotation_and_nope_invariance():
    """Verifies Partial Adjoint RoPE matches target global positions on rotary dims and preserves NoPE dims."""
    torch.manual_seed(7)
    head_dim = 256
    rotary_dim = 64  # Qwen4 partial_rotary_factor=0.25
    rope_theta = 10_000_000.0
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))

    seq_len = 23
    sink_offset = 4
    global_start = 419
    delta = global_start - sink_offset

    k_raw = torch.randn(1, 2, seq_len, head_dim, dtype=torch.float32)

    def _apply_at_positions(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        freqs = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos()[None, None, :, :]
        sin = emb.sin()[None, None, :, :]
        xr, xn = x[..., :rotary_dim], x[..., rotary_dim:]
        half = rotary_dim // 2
        xr_rot = (xr * cos) + (torch.cat([-xr[..., half:], xr[..., :half]], dim=-1) * sin)
        return torch.cat([xr_rot, xn], dim=-1)

    k_canon = _apply_at_positions(k_raw, torch.arange(sink_offset, sink_offset + seq_len))
    k_target = _apply_at_positions(k_raw, torch.arange(global_start, global_start + seq_len))
    k_shifted = apply_partial_rope_delta(k_canon, delta=delta, inv_freq=inv_freq)

    assert torch.equal(k_shifted[..., rotary_dim:], k_raw[..., rotary_dim:]), "NoPE subspace must remain bit-identical"
    max_err = float((k_shifted - k_target).abs().max().item())
    assert max_err < 1e-4, f"Partial RoPE delta mismatch: max_err={max_err}"


class _MiniWordTokenizer:
    """Deterministic word tokenizer for synthetic Qwen4 integration tests."""

    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 0
        self.all_special_ids = [0, 1, 2]
        self._w2i = {"<unk>": 0, "<bos>": 1, "<eos>": 2}
        self._i2w = {0: "<unk>", 1: "<bos>", 2: "<eos>"}
        self._next = 3

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._w2i.get(tok, 0)

    def encode(self, text: str, add_special_tokens: bool = False):
        ids = []
        for tok in text.replace("\n", " ").split():
            if tok not in self._w2i:
                idx = self._next if self._next < self.vocab_size else (3 + (hash(tok) % (self.vocab_size - 3)))
                self._w2i[tok] = idx
                self._i2w[idx] = tok
                if self._next < self.vocab_size:
                    self._next += 1
            ids.append(self._w2i[tok])
        return ids or [3]

    def decode(self, ids, skip_special_tokens: bool = True):
        out = []
        for i in ids:
            ii = int(i)
            if skip_special_tokens and ii in self.all_special_ids:
                continue
            out.append(self._i2w.get(ii, f"t{ii}"))
        return " ".join(out)


def test_hybrid_deltanet_engine_synthetic_qwen4_stitch_and_conflict_replay():
    """End-to-end test on a synthetic 4-layer Qwen4MoeForConditionalGeneration (GDN + QSA + PLE + MoE)."""
    try:
        from transformers import (
            Qwen4MoeConfig,
            Qwen4MoeForConditionalGeneration,
            Qwen4MoeTextConfig,
            Qwen4MoeVisionConfig,
        )
    except ImportError:
        pytest.skip("transformers < 5.26 does not ship Qwen4MoeForConditionalGeneration")

    torch.manual_seed(123)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    text_cfg = Qwen4MoeTextConfig(
        vocab_size=512,
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=32,
        indexer_compress_ratio=4,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        ngram_vocab_size=1024,
        hc_count=2,
        hc_lowrank=32,
        eos_token_id=2,
        bos_token_id=1,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [4, 2, 2],
            "mrope_interleaved": True,
        },
    )
    vis_cfg = Qwen4MoeVisionConfig(
        depth=1,
        hidden_size=64,
        num_heads=4,
        intermediate_size=128,
        out_hidden_size=128,
    )
    model = Qwen4MoeForConditionalGeneration(Qwen4MoeConfig(text_config=text_cfg, vision_config=vis_cfg))
    model = model.to(device=device, dtype=dtype).eval()
    tok = _MiniWordTokenizer(vocab_size=512)

    engine = AutoDAGKVEngine.from_model(
        model,
        tok,
        device=device,
        dtype=dtype,
        enable_conflict_replay=True,
        conflict_max_replay_tokens=128,
    )
    assert isinstance(engine, HybridDeltaNetDAGKVEngine)
    assert engine.linear_layer_indices == [0, 1, 2]
    assert engine.full_layer_indices == [3]

    c_sys = engine.prefill_canonical_chunk("system prompt workspace audit instructions")
    c_old = engine.prefill_canonical_chunk(
        "config note checkout_canary_pct = 20 and deploy_freeze = false for eu-west"
    )
    c_mid = engine.prefill_canonical_chunk("module billing_worker retry loop metrics collector normal traffic")
    c_new = engine.prefill_canonical_chunk(
        "URGENT OVERRIDE update change checkout_canary_pct from 20 to 5 and deploy_freeze = true"
    )

    assert set(c_old.gdn_M.keys()) == {0, 1, 2}
    assert set(c_old.full_k.keys()) == {3}
    assert 3 in c_old.indexer_k_raw
    assert engine.ple_layer_ids == {1}  # Qwen4 config ple_layer_ids=[2] is 1-indexed -> layers[1].ple
    assert 1 in c_old.conv_states[1] and 2 in c_old.conv_states[1]

    # Verify arbitrary permutation stitching & QSA compressed indexer shape
    cache, all_toks = engine.assemble_hybrid_cache([c_sys, c_mid, c_old, c_new])
    expected_len = engine._num_sink + c_sys.length + c_mid.length + c_old.length + c_new.length
    assert len(all_toks) == expected_len
    assert cache.layers[3].keys.shape[2] == expected_len
    assert int(cache.layers[0].cumulative_length_linear.item()) == expected_len
    expected_groups = (expected_len + 4 - 1) // 4
    assert cache.layers[3].compressed_states["indexer"].shape[1] == expected_groups
    assert cache.layers[3].compression_tails["indexer"].shape[1] == 4

    # Verify Selective Conflict Replay triggers on the override chunk and decodes cleanly
    query = "What are the latest OVERRIDE checkout_canary_pct and deploy_freeze values"
    suf_ids = tok.encode(query)
    _, logits_rep, meta_rep = engine.stitch_and_prefill_suffix([c_sys, c_old, c_mid, c_new], suf_ids)
    assert torch.isfinite(logits_rep).all()
    assert meta_rep["replayed_conflict_chunks"] >= 1
    assert meta_rep["replayed_conflict_tokens"] < meta_rep["total_context_tokens"]

    # Verify pure associative mode (0 replayed tokens) + autoregressive decode
    engine.enable_conflict_replay = False
    gen_ids, gen_text = engine.generate([c_sys, c_new, c_mid, c_old], prompt_suffix=query, max_new_tokens=6)
    assert len(gen_ids) >= 1 and len(gen_ids) <= 6
    assert isinstance(gen_text, str)
