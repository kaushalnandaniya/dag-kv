"""Comprehensive Unit & Integration Tests for DAG-KV v0.8.0 Systems Upgrades.

Covers:
1. Fused Split-KV Triton Absorbed & Expanded MLA Prefill kernel exact numerical parity
   (contiguous suffix prefill AND arbitrary sparse bridge-repair query positions).
2. Live vLLM v1 (`0.34+`) permuted multi-document segment caching in `DAGKVvLLMConnector`
   with exact GPU RoPE un-rotation `R(-src_pos)` on save and `R(+dst_pos)` on load.
3. End-to-end `DisaggregatedRDMAWorker` GPU/CPU KV transfer of quantized `K8V4` canonical
   chunks + Layer-1 Q1/LSE probes from Producer engine to Consumer engine with zero prefill.
"""

from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from dag_kv.core.rope_adjoint import apply_rope_half, compute_rope_angles
from dag_kv.integrations.vllm_plugin import DAGKVConnector, DAGKVvLLMConnector
from dag_kv.models.auto_engine import AutoDAGKVEngine
from dag_kv.models.deepseek_mla_engine import adjoint_mla_prefill_attention
from dag_kv.persistence.rdma_store import DisaggregatedRDMAWorker


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU + Triton")
def test_triton_adjoint_mla_prefill_parity_and_splitkv():
    """Verifies Split-KV Triton MLA prefill matches exact PyTorch reference on Absorbed & Expanded MLA."""
    from dag_kv.kernels.triton_mla_adjoint_attn import triton_adjoint_mla_prefill_attention

    dev = torch.device("cuda:0")
    torch.manual_seed(123)
    B, H, Q, BS, M = 1, 16, 24, 16, 40
    D_C, D_R = 512, 64
    N_BLKS = M + 4

    q_abs = torch.randn(B, H, Q, D_C, device=dev, dtype=torch.float16) * 0.1
    q_rope = torch.randn(B, H, Q, D_R, device=dev, dtype=torch.float16) * 0.1
    c_pool = torch.randn(N_BLKS, 1, BS, D_C, device=dev, dtype=torch.float16) * 0.1
    kr_pool = torch.randn(N_BLKS, 1, BS, D_R, device=dev, dtype=torch.float16) * 0.1

    bt = torch.arange(M, device=dev, dtype=torch.int32).unsqueeze(0)
    ot = torch.cat(
        [
            torch.zeros(1, 1, dtype=torch.int32),
            torch.full((1, 19), 256, dtype=torch.int32),
            torch.full((1, 20), -128, dtype=torch.int32),
        ],
        dim=1,
    ).to(dev)
    bs = (torch.arange(M, device=dev, dtype=torch.int32) * BS).unsqueeze(0)
    vl = torch.full((1, M), BS, device=dev, dtype=torch.int32)
    vl[0, -1] = 10
    sm_scale = (128 + 64) ** -0.5

    # 1. Contiguous suffix prefill (num_splits=1 and num_splits=4)
    q_pos_suffix = torch.arange(M * BS - 6 - Q, M * BS - 6, device=dev, dtype=torch.int32).unsqueeze(0)
    ref_s = adjoint_mla_prefill_attention(
        q_abs, q_rope, q_pos_suffix, c_pool, kr_pool, bt, ot, bs, vl, sm_scale, prefer_triton=False
    )
    tri_s1 = triton_adjoint_mla_prefill_attention(
        q_abs, q_rope, q_pos_suffix, c_pool, kr_pool, c_pool, bt, ot, bs, vl, sm_scale, num_splits=1
    )
    tri_s4 = triton_adjoint_mla_prefill_attention(
        q_abs, q_rope, q_pos_suffix, c_pool, kr_pool, c_pool, bt, ot, bs, vl, sm_scale, num_splits=4
    )
    assert (tri_s1 - ref_s).abs().max().item() < 1e-3
    assert (tri_s4 - ref_s).abs().max().item() < 1e-3

    # 2. Arbitrary non-contiguous sparse bridge-repair query positions
    q_pos_sparse = torch.linspace(20, M * BS - 10, Q, device=dev).to(torch.int32).unsqueeze(0)
    ref_b = adjoint_mla_prefill_attention(
        q_abs, q_rope, q_pos_sparse, c_pool, kr_pool, bt, ot, bs, vl, sm_scale, prefer_triton=False
    )
    tri_b = adjoint_mla_prefill_attention(
        q_abs, q_rope, q_pos_sparse, c_pool, kr_pool, bt, ot, bs, vl, sm_scale, prefer_triton=True
    )
    assert (tri_b - ref_b).abs().max().item() < 1e-3


def test_vllm_v1_permuted_segment_cache_with_rope_rerotation(tmp_path):
    """Proves DAGKVvLLMConnector hits 100% on permuted docs and phase-aligns Keys exactly via R(+dst_pos)."""
    bs = 16
    kvh, d = 2, 32
    rope_theta = 1000000.0

    # Two distinct 64-token documents (4 blocks each) + 16-token query suffixes
    doc_a = list(range(100, 164))
    doc_b = list(range(500, 564))
    q1 = list(range(900, 916))
    q2 = list(range(950, 966))

    prompt1 = doc_a + doc_b + q1          # [Doc_A @ 0..63, Doc_B @ 64..127, Q1 @ 128..143]
    prompt2 = doc_b + doc_a + q2          # Permuted: [Doc_B @ 0..63, Doc_A @ 64..127, Q2 @ 128..143]

    fake_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={
                "cache_dir": str(tmp_path),
                "segment_blocks": 4,
                "rope_rerotate": True,
            },
            is_kv_producer=False,
        ),
        cache_config=SimpleNamespace(block_size=bs),
        model_config=SimpleNamespace(
            model="test/qwen-mock",
            hf_config=SimpleNamespace(rope_theta=rope_theta),
        ),
    )

    sched_conn = DAGKVvLLMConnector(vllm_config=fake_cfg, role="scheduler")
    work_conn = DAGKVvLLMConnector(vllm_config=fake_cfg, role="worker")

    # Ground-truth unrotated keys & values for Doc_A and Doc_B
    torch.manual_seed(7)
    k_raw_a = torch.randn(1, kvh, 64, d, dtype=torch.float32)
    v_raw_a = torch.randn(1, kvh, 64, d, dtype=torch.float32)
    k_raw_b = torch.randn(1, kvh, 64, d, dtype=torch.float32)
    v_raw_b = torch.randn(1, kvh, 64, d, dtype=torch.float32)

    # Rotate keys as vLLM FlashAttention computes them for Prompt 1 (Doc_A @ 0..63, Doc_B @ 64..127)
    pos_0_64 = torch.arange(0, 64, dtype=torch.float32)
    pos_64_128 = torch.arange(64, 128, dtype=torch.float32)
    cos0, sin0 = compute_rope_angles(pos_0_64, d, base=rope_theta)
    cos64, sin64 = compute_rope_angles(pos_64_128, d, base=rope_theta)

    k_a_at_0 = apply_rope_half(k_raw_a, cos0, sin0)[0].transpose(0, 1)      # (64, KVH, D)
    k_b_at_64 = apply_rope_half(k_raw_b, cos64, sin64)[0].transpose(0, 1)   # (64, KVH, D)

    # Populate vLLM v1 layout [num_blocks, 2, BS, KVH, D] for Prompt 1 (blocks 0..8)
    kv_layer_p1 = torch.zeros((16, 2, bs, kvh, d), dtype=torch.float32)
    kv_layer_p1[0:4, 0] = k_a_at_0.view(4, bs, kvh, d)
    kv_layer_p1[0:4, 1] = v_raw_a[0].transpose(0, 1).view(4, bs, kvh, d)
    kv_layer_p1[4:8, 0] = k_b_at_64.view(4, bs, kvh, d)
    kv_layer_p1[4:8, 1] = v_raw_b[0].transpose(0, 1).view(4, bs, kvh, d)

    # Step 1: Prompt 1 misses external cache, runs prefill, saves canonical segments
    req1 = SimpleNamespace(request_id="req1", prompt_token_ids=prompt1, num_computed_tokens=0)
    m1, _ = sched_conn.get_num_new_matched_tokens(req1, 0)
    assert m1 == 0
    sched_out1 = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="req1", prompt_token_ids=prompt1, block_ids=[list(range(9))])]
    )
    meta1 = sched_conn.build_connector_meta(sched_out1)
    assert len([op for op in meta1.segment_ops if op.is_store]) == 2

    work_conn.bind_connector_metadata(meta1)
    work_conn.save_kv_layer("model.layers.0.self_attn.attn", kv_layer_p1, attn_metadata=None)
    work_conn.wait_for_save()
    work_conn.clear_connector_metadata()

    # Step 2: Permuted Prompt 2 ([Doc_B, Doc_A, Q2]) -> MUST hit 128/128 document tokens!
    req2 = SimpleNamespace(request_id="req2", prompt_token_ids=prompt2, num_computed_tokens=0)
    m2, _ = sched_conn.get_num_new_matched_tokens(req2, 0)
    assert m2 == 128, f"Expected 128 matched tokens on permuted prompt, got {m2}"

    p2_blocks = [10, 11, 12, 13, 14, 15, 2, 3, 4]
    sched_conn.update_state_after_alloc(req2, SimpleNamespace(get_block_ids=lambda: [p2_blocks]), num_external_tokens=128)
    sched_out2 = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="req2", prompt_token_ids=prompt2, block_ids=[p2_blocks])]
    )
    meta2 = sched_conn.build_connector_meta(sched_out2)
    load_ops = [op for op in meta2.segment_ops if not op.is_store]
    assert len(load_ops) == 2

    # Inject loaded KV into fresh zeroed vLLM buffer for Prompt 2
    kv_layer_p2 = torch.zeros((16, 2, bs, kvh, d), dtype=torch.float32)
    fwd_ctx = SimpleNamespace(
        no_compile_layers={"model.layers.0.self_attn.attn": SimpleNamespace(kv_cache=kv_layer_p2)}
    )
    work_conn.bind_connector_metadata(meta2)
    loaded = work_conn.start_load_kv(fwd_ctx)
    work_conn.wait_for_layer_load("model.layers.0.self_attn.attn")
    assert loaded == 128

    # Exact verification: Doc_B @ pos 0..63 must match R(0..63) k_raw_b, Doc_A @ pos 64..127 must match R(64..127) k_raw_a!
    expected_b_at_0 = apply_rope_half(k_raw_b, cos0, sin0)[0].transpose(0, 1)
    expected_a_at_64 = apply_rope_half(k_raw_a, cos64, sin64)[0].transpose(0, 1)

    got_b = kv_layer_p2[p2_blocks[0:4], 0].reshape(64, kvh, d)
    got_a = kv_layer_p2[p2_blocks[4:8], 0].reshape(64, kvh, d)
    got_vb = kv_layer_p2[p2_blocks[0:4], 1].reshape(64, kvh, d)
    got_va = kv_layer_p2[p2_blocks[4:8], 1].reshape(64, kvh, d)

    assert (got_b - expected_b_at_0).abs().max().item() < 1e-4
    assert (got_a - expected_a_at_64).abs().max().item() < 1e-4
    assert (got_vb - v_raw_b[0].transpose(0, 1)).abs().max().item() < 1e-6
    assert (got_va - v_raw_a[0].transpose(0, 1)).abs().max().item() < 1e-6

    # Also verify vLLM 0.34.0 RFC #42082 4D FlashAttention layout [B, KVH, BS, 2*D] & DAGKVConnector alias!
    assert DAGKVConnector is DAGKVvLLMConnector
    kv_4d = torch.zeros((16, kvh, bs, 2 * d), dtype=torch.float32)
    kv_a_cat = torch.cat((k_a_at_0, v_raw_a[0].transpose(0, 1)), dim=-1)  # (64, KVH, 2*D)
    kv_4d[0:4] = kv_a_cat.view(4, bs, kvh, 2 * d).transpose(1, 2)
    k_ext, v_ext, layout = DAGKVConnector._extract_kv_slice(
        kv_4d, [0, 1, 2, 3], 64, bs, num_kv_heads=kvh, head_dim=d
    )
    assert layout == "B_KVH_BS_2D"
    assert (k_ext - k_a_at_0).abs().max().item() < 1e-6
    assert (v_ext - v_raw_a[0].transpose(0, 1)).abs().max().item() < 1e-6
    kv_4d_dst = torch.zeros_like(kv_4d)
    DAGKVConnector._inject_kv_slice(
        kv_4d_dst, k_ext, v_ext, [6, 7, 8, 9], 64, bs, num_kv_heads=kvh, head_dim=d
    )
    k_chk, v_chk, _ = DAGKVConnector._extract_kv_slice(
        kv_4d_dst, [6, 7, 8, 9], 64, bs, num_kv_heads=kvh, head_dim=d
    )
    assert (k_chk - k_a_at_0).abs().max().item() < 1e-6
    assert (v_chk - v_raw_a[0].transpose(0, 1)).abs().max().item() < 1e-6


class _LoopbackRDMAStore:
    """In-memory loopback stand-in for `NCCLRDMAKVStore` to test `DisaggregatedRDMAWorker` on single node."""

    def __init__(self, device: torch.device):
        self.device = device
        self._queue: List[Tuple[Dict[str, torch.Tensor], Dict[str, Any]]] = []

    def send_tensors(self, tensors: Dict[str, torch.Tensor], dst_rank: int, metadata: Dict[str, Any]):
        cloned = {k: v.detach().clone().to(self.device) for k, v in tensors.items()}
        self._queue.append((cloned, dict(metadata)))
        nbytes = sum(t.numel() * t.element_size() for t in cloned.values())
        return {"bytes": nbytes, "transfer_ms": 0.1, "throughput_gb_s": 10.0}

    def recv_tensors(self, src_rank: int):
        tensors, meta = self._queue.pop(0)
        return tensors, meta


class _SimpleTok:
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [max(5, (ord(c) % 200) + 10) for c in text]

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr((int(i) % 26) + 97) for i in ids)


def test_disaggregated_rdma_worker_k8v4_zero_prefill_parity():
    """Verifies Producer -> Consumer K8V4 chunk transfer via DisaggregatedRDMAWorker yields exact parity."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dt = torch.float16 if dev.type == "cuda" else torch.float32
    torch.manual_seed(42)

    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model_prod = Qwen2ForCausalLM(cfg).to(dev, dtype=dt).eval()
    model_cons = Qwen2ForCausalLM(cfg).to(dev, dtype=dt).eval()
    model_cons.load_state_dict(model_prod.state_dict())

    tok = _SimpleTok()
    eng_prod = AutoDAGKVEngine.from_model(
        model_prod, tok, device=str(dev), dtype=dt, quantization="k8v4", block_size=16, max_num_blocks=128
    )
    eng_cons = AutoDAGKVEngine.from_model(
        model_cons, tok, device=str(dev), dtype=dt, quantization="k8v4", block_size=16, max_num_blocks=128
    )

    doc_a = "Alpha document with unique technical terms 849201. " * 2
    doc_b = "Beta document with telemetry records 371654. " * 2
    query_ids = tok.encode("What are the two records?", add_special_tokens=False)

    # Producer prefills Doc A & Doc B in K8V4
    ca_prod = eng_prod.prefill_canonical_chunk(doc_a)
    cb_prod = eng_prod.prefill_canonical_chunk(doc_b)

    # Transfer both quantized K8V4 chunks + Layer-1 probes directly via DisaggregatedRDMAWorker
    rdma_bus = _LoopbackRDMAStore(device=dev)
    worker = DisaggregatedRDMAWorker(rdma_bus)  # type: ignore[arg-type]
    tx_a = worker.send_canonical_chunk(eng_prod, ca_prod, dst_rank=1)
    tx_b = worker.send_canonical_chunk(eng_prod, cb_prod, dst_rank=1)
    assert tx_a["bytes"] > 0 and tx_b["bytes"] > 0

    ca_cons, info_a = worker.recv_canonical_chunk(eng_cons, src_rank=0)
    cb_cons, info_b = worker.recv_canonical_chunk(eng_cons, src_rank=0)
    assert info_a["chunk_id"] == ca_prod.chunk_id
    assert info_b["chunk_id"] == cb_prod.chunk_id
    assert ca_cons.q_probe is not None and ca_cons.lse_layer1 is not None

    # Consumer stitches in PERMUTED order [Doc_B, Doc_A] with ZERO prefill recomputation!
    tbl_prod, toks_prod = eng_prod.assemble_prompt_dag([cb_prod, ca_prod], seq_id="p_perm")
    logits_prod, _ = eng_prod.repair_and_prefill_suffix(tbl_prod, [cb_prod, ca_prod], query_ids, start_pos=len(toks_prod))

    tbl_cons, toks_cons = eng_cons.assemble_prompt_dag([cb_cons, ca_cons], seq_id="c_perm")
    logits_cons, _ = eng_cons.repair_and_prefill_suffix(tbl_cons, [cb_cons, ca_cons], query_ids, start_pos=len(toks_cons))

    max_diff = (logits_prod.float() - logits_cons.float()).abs().max().item()
    assert max_diff < 1e-3, f"Disaggregated RDMA consumer diverged from producer: max_diff={max_diff}"
    assert int(logits_prod.argmax(-1).item()) == int(logits_cons.argmax(-1).item())
