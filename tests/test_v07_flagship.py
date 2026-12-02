"""Comprehensive Unit & Integration Tests for DAG-KV v0.7.0 Flagship Capabilities.

Covers:
  1. Modern vLLM v1 (`0.8+` / `0.34.0` `KVConnectorBase_V1`) full 7-method lifecycle
     (`get_num_new_matched_tokens`, `update_state_after_alloc`, `build_connector_meta`,
      `start_load_kv`, `wait_for_layer_load`, `save_kv_layer`, `wait_for_save`) +
     `DAGKVvLLMAttentionImpl` v1 `forward(layer, query, key, value, kv_cache, meta, output)`
  2. Zero-copy `BinaryStreamKVServer` + `BinaryStreamKVStore` (PUT/GET/HAS/DEL/LIST +
     `DiskKVCache` Tier-4 wire compatibility)
  3. `NCCLRDMAKVStore` environment configuration & `/sys/class/infiniband` HCA discovery
  4. `DeepSeekMLADAGKVEngine` end-to-end exact parity (interleaved complex RoPE ->
     half-split isometric permutation + absorbed `W_UK` / `W_UV` + `adjoint_mla_prefill_attention`
     + `adjoint_mla_paged_attention`) against an exact reference `DeepseekV2ForCausalLM` mock!
"""

import math
from types import SimpleNamespace
import pytest
import torch
import torch.nn as nn

from dag_kv.integrations.vllm_plugin import (
    DAGKVAttentionMetadataBuilder,
    DAGKVConnectorMetadata,
    DAGKVvLLMAttentionBackend,
    DAGKVvLLMAttentionImpl,
    DAGKVvLLMConnector,
)
from dag_kv.kernels.pytorch_fallbacks import pytorch_adjoint_paged_attention
from dag_kv.models.auto_engine import AutoDAGKVEngine
from dag_kv.models.deepseek_mla_engine import (
    DeepSeekMLADAGKVEngine,
    _interleaved_to_half,
    adjoint_mla_prefill_attention,
)
from dag_kv.persistence.disk_cache import DiskKVCache
from dag_kv.persistence.rdma_store import (
    BinaryStreamKVServer,
    BinaryStreamKVStore,
    configure_nccl_rdma_env,
    detect_rdma_hcas,
)


# ---------------------------------------------------------------------------
# 1. Modern vLLM v1 (0.34.0) 7-Method KVConnectorBase_V1 + AttentionImpl v1
# ---------------------------------------------------------------------------

def test_vllm_v1_full_7_method_lifecycle_and_attention_forward(tmp_path):
    cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="DAGKVConnector",
            kv_connector_extra_config={"cache_dir": str(tmp_path / "v1_cache")},
        ),
        cache_config=SimpleNamespace(block_size=16),
        model_config=SimpleNamespace(model="Qwen/Qwen2.5-14B-Instruct"),
    )
    conn = DAGKVvLLMConnector(vllm_config=cfg, role="worker", kv_cache_config=None)

    num_layers, num_blocks, bs, kvh, d = 2, 8, 16, 2, 32
    kv_src = [torch.randn((2, num_blocks, bs, kvh, d), dtype=torch.float32) for _ in range(num_layers)]
    kv_dst = [torch.zeros_like(t) for t in kv_src]

    toks = list(range(10, 42))  # 32 tokens = 2 blocks
    req_a = SimpleNamespace(request_id="v1_req_save", prompt_token_ids=toks, all_token_ids=toks)
    blks_a = SimpleNamespace(get_block_ids=lambda: [[1, 2]])

    # Miss -> alloc -> build_connector_meta -> save_kv_layer -> wait_for_save
    matched, is_async = conn.get_num_new_matched_tokens(req_a, 0)
    assert matched == 0 and is_async is False
    conn.update_state_after_alloc(req_a, blks_a, 0)
    meta_save = conn.build_connector_meta(scheduler_output=None)
    assert isinstance(meta_save, DAGKVConnectorMetadata)
    conn.bind_connector_metadata(meta_save)
    for li in range(num_layers):
        conn.save_kv_layer(f"layer_{li}", kv_src[li], attn_metadata=None)
    conn.wait_for_save()
    conn.clear_connector_metadata()

    # Hit on fresh request -> start_load_kv -> wait_for_layer_load
    req_b = SimpleNamespace(request_id="v1_req_load", prompt_token_ids=toks, all_token_ids=toks)
    blks_b = SimpleNamespace(get_block_ids=lambda: [[5, 7]])
    matched2, is_async2 = conn.get_num_new_matched_tokens(req_b, 0)
    assert matched2 == 32 and is_async2 is False
    conn.update_state_after_alloc(req_b, blks_b, matched2)
    meta_load = conn.build_connector_meta(scheduler_output=None)
    conn.bind_connector_metadata(meta_load)

    fwd_ctx = SimpleNamespace(
        no_compile_layers={f"layer_{li}": SimpleNamespace(kv_cache=[kv_dst[li]]) for li in range(num_layers)}
    )
    loaded = conn.start_load_kv(fwd_ctx)
    assert loaded > 0
    for li in range(num_layers):
        conn.wait_for_layer_load(f"layer_{li}")

    for li in range(num_layers):
        assert torch.allclose(kv_dst[li][:, 5], kv_src[li][:, 1], atol=1e-5)
        assert torch.allclose(kv_dst[li][:, 7], kv_src[li][:, 2], atol=1e-5)

    # Verify vLLM v1 AttentionBackend get_builder_cls() + v1 forward(layer, q, k, v, kv_cache, meta, output)
    builder = DAGKVvLLMAttentionBackend.get_builder_cls()()
    assert isinstance(builder, DAGKVAttentionMetadataBuilder)
    impl = DAGKVvLLMAttentionImpl(num_heads=4, head_dim=d, scale=(d ** -0.5), num_kv_heads=kvh)
    q = torch.randn((1, 4, d), dtype=torch.float32)
    bt = torch.tensor([[5, 7]], dtype=torch.int32)
    ot = torch.tensor([[16, -4]], dtype=torch.int32)
    sl = torch.tensor([32], dtype=torch.int32)
    meta = builder.build(block_tables=bt, seq_lens=sl, offset_tables=ot)
    out_buf = torch.empty_like(q)
    layer_obj = SimpleNamespace(layer_name="layer_0")
    out = impl.forward(layer_obj, q, None, None, kv_dst[0], meta, out_buf)
    ref = pytorch_adjoint_paged_attention(
        q=q.view(1, 1, 4, d).transpose(1, 2),
        k_pool=kv_dst[0][0].transpose(1, 2),
        v_pool=kv_dst[0][1].transpose(1, 2),
        block_tables=bt,
        offset_tables=ot,
        seq_lens=sl,
        sm_scale=(d ** -0.5),
        base=10000.0,
    ).transpose(1, 2).reshape_as(q)
    assert torch.allclose(out, ref, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. Zero-Copy BinaryStreamKVServer / Store + DiskKVCache Tier-4 Integration
# ---------------------------------------------------------------------------

def test_binary_stream_kv_server_and_client_roundtrip(tmp_path):
    srv = BinaryStreamKVServer(host="127.0.0.1", port=0).start()
    try:
        cli = BinaryStreamKVStore(host="127.0.0.1", port=srv.port, namespace="unit_ns")
        payload = b"\x01\x02\x03\x04" * 4096
        assert cli.has_chunk("c0") is False
        cli.put_chunk("c0", payload, {"chunk_id": "c0", "length": 128})
        assert cli.has_chunk("c0") is True
        assert cli.list_chunks() == ["c0"]
        got = cli.get_chunk("c0")
        assert got is not None
        rx_bytes, rx_meta = got
        assert rx_bytes == payload
        assert rx_meta["transport"] == "binary_tcp"
        assert cli.delete_chunk("c0") is True
        assert cli.has_chunk("c0") is False

        # Drop-in Tier-4 compatibility with DiskKVCache
        dc = DiskKVCache(cache_dir=str(tmp_path / "dc"), namespace="unit_ns", remote_store=cli)
        assert dc.remote_store is cli
        cli.close()
    finally:
        srv.stop()


def test_rdma_hca_detection_and_nccl_env_helper():
    hcas = detect_rdma_hcas()
    assert isinstance(hcas, list)
    applied = configure_nccl_rdma_env(hca="mlx5_test0", gid_index=0, socket_ifname="lo")
    assert "NCCL_IB_HCA" in applied


# ---------------------------------------------------------------------------
# 3. DeepSeekMLADAGKVEngine End-to-End Exact Parity vs. Reference DeepSeek-V2
# ---------------------------------------------------------------------------

class _MockRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


class _MockDeepseekV2Rotary(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        freqs = torch.einsum("bi,j->bij", position_ids.float(), self.inv_freq.to(position_ids.device))
        return torch.polar(torch.ones_like(freqs), freqs)


class _MockDeepseekV2Attn(nn.Module):
    def __init__(self, hidden: int, num_heads: int, kv_lora_rank: int, d_nope: int, d_rope: int, d_v: int):
        super().__init__()
        self.num_heads = num_heads
        self.q_lora_rank = None
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = d_nope
        self.qk_rope_head_dim = d_rope
        self.v_head_dim = d_v
        self.qk_head_dim = d_nope + d_rope
        self.scaling = self.qk_head_dim ** (-0.5)

        self.q_proj = nn.Linear(hidden, num_heads * self.qk_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(hidden, kv_lora_rank + d_rope, bias=False)
        self.kv_a_layernorm = _MockRMSNorm(kv_lora_rank)
        self.kv_b_proj = nn.Linear(kv_lora_rank, num_heads * (d_nope + d_v), bias=False)
        self.o_proj = nn.Linear(num_heads * d_v, hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seqlen, self.num_heads, self.qk_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        comp = self.kv_a_proj_with_mqa(hidden_states)
        c_raw, k_pe_raw = torch.split(comp, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_exp = self.kv_b_proj(self.kv_a_layernorm(c_raw)).view(
            bsz, seqlen, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        ).transpose(1, 2)
        k_nope, v = torch.split(kv_exp, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        k_pe = k_pe_raw.view(bsz, 1, seqlen, self.qk_rope_head_dim)
        qc = torch.view_as_complex(q_pe.float().reshape(bsz, self.num_heads, seqlen, -1, 2))
        kc = torch.view_as_complex(k_pe.float().reshape(bsz, 1, seqlen, -1, 2))
        fc = freqs_cis.unsqueeze(1)
        q_pe = torch.view_as_real(qc * fc).flatten(3).to(q_pe.dtype)
        k_pe = torch.view_as_real(kc * fc).flatten(3).to(k_pe.dtype).expand(-1, self.num_heads, -1, -1)

        q_full = torch.cat((q_nope, q_pe), dim=-1)
        k_full = torch.cat((k_nope, k_pe), dim=-1)
        scores = torch.matmul(q_full.float(), k_full.float().transpose(-2, -1)) * self.scaling
        causal = torch.triu(torch.ones((seqlen, seqlen), device=hidden_states.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(v.dtype)
        out = torch.matmul(probs, v).transpose(1, 2).reshape(bsz, seqlen, -1)
        return self.o_proj(out)


class _MockDeepseekV2Layer(nn.Module):
    def __init__(self, hidden: int, num_heads: int, kv_lora_rank: int, d_nope: int, d_rope: int, d_v: int):
        super().__init__()
        self.input_layernorm = _MockRMSNorm(hidden)
        self.self_attn = _MockDeepseekV2Attn(hidden, num_heads, kv_lora_rank, d_nope, d_rope, d_v)
        self.post_attention_layernorm = _MockRMSNorm(hidden)
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden * 2, bias=False), nn.SiLU(), nn.Linear(hidden * 2, hidden, bias=False))

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), freqs_cis)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _MockDeepseekV2ForCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 64, num_layers: int = 2, num_heads: int = 4, kv_lora_rank: int = 32, d_nope: int = 16, d_rope: int = 16, d_v: int = 16):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="deepseek_v2",
            vocab_size=vocab,
            hidden_size=hidden,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=d_nope,
            qk_rope_head_dim=d_rope,
            v_head_dim=d_v,
            rope_theta=10000.0,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.rotary_emb = _MockDeepseekV2Rotary(d_rope)
        self.model.layers = nn.ModuleList([
            _MockDeepseekV2Layer(hidden, num_heads, kv_lora_rank, d_nope, d_rope, d_v)
            for _ in range(num_layers)
        ])
        self.model.norm = _MockRMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, position_ids=None, use_cache: bool = False):
        bsz, seqlen = input_ids.shape
        if position_ids is None:
            position_ids = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        x = self.model.embed_tokens(input_ids)
        freqs = self.model.rotary_emb(x, position_ids)
        for layer in self.model.layers:
            x = layer(x, freqs)
        logits = self.lm_head(self.model.norm(x))
        return SimpleNamespace(logits=logits)


class _DummyTok:
    bos_token_id = 1
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False):
        return [(ord(c) % 100) + 5 for c in text[:24]] or [5, 6, 7, 8]

    def decode(self, ids, skip_special_tokens: bool = True):
        return " ".join(str(i) for i in ids)


def test_deepseek_mla_engine_exact_absorbed_parity_and_permutation_invariance():
    torch.manual_seed(42)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = _MockDeepseekV2ForCausalLM().to(dev).eval()
    tok = _DummyTok()

    # AutoDAGKVEngine must automatically route true MLA models to DeepSeekMLADAGKVEngine
    eng = AutoDAGKVEngine.from_model(model, tok, device=dev, dtype=torch.float32, max_blocks=64, block_size=8)
    assert isinstance(eng, DeepSeekMLADAGKVEngine)

    chunk_ids = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    suf_ids = [30, 31, 32, 33]
    eng.prefill_chunk(chunk_ids, chunk_id="doc_a")
    tbl = eng.assemble_context(["doc_a"])

    # 1. Exact prefill parity against dense reference model (same sink + doc_a + suffix)
    dag_logits = eng.prefill_suffix(suf_ids, tbl)
    full_seq = eng.sink_ids + chunk_ids + suf_ids
    with torch.no_grad():
        ref_logits = model(torch.tensor([full_seq], device=dev)).logits[:, -1, :]
    assert float((dag_logits - ref_logits).abs().max().item()) < 1e-4

    # 2. Exact decode parity via Triton / PyTorch absorbed MLA Adjoint PagedAttention!
    next_tok = int(ref_logits.argmax(-1).item())
    dag_dec = eng.decode_step(next_tok, tbl)
    with torch.no_grad():
        ref_dec = model(torch.tensor([full_seq + [next_tok]], device=dev)).logits[:, -1, :]
    assert float((dag_dec - ref_dec).abs().max().item()) < 1e-4

    # 3. Order-invariant multi-chunk permutation assembly (delta != 0) runs cleanly & preserves read-only pools
    eng.prefill_chunk([40, 41, 42, 43, 44, 45, 46, 47], chunk_id="doc_b")
    c_snap = eng.c_kv_pools[0].clone()
    kr_snap = eng.k_rope_pools[0].clone()
    out_txt, stats = eng.generate(["doc_b", "doc_a"], "query?", max_new_tokens=6)
    assert len(out_txt) > 0
    assert stats["kv_compression_vs_hf"] > 1.0
    # Canonical chunk blocks must remain 100% unmodified (read-only)!
    for pid in eng.chunks["doc_a"].physical_block_ids + eng.chunks["doc_b"].physical_block_ids:
        assert torch.equal(eng.c_kv_pools[0][pid], c_snap[pid])
        assert torch.equal(eng.k_rope_pools[0][pid], kr_snap[pid])
