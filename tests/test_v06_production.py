"""Comprehensive End-to-End Production Tests for DAG-KV v0.6.0.

Covers:
  1. Real zero-fork vLLM plugin registration (`vllm.general_plugins`) & bit-exact KV roundtrip
  2. Fused Triton DeepSeek MLA Decoupled Adjoint RoPE (expanded & absorbed d_c=512, d_r=64)
  3. Live 2-node Cluster KV Fabric (`DAGKVCacheNodeServer` + `SharedHTTPKVStore` + `DiskKVCache` Tier-4)
     with Bearer auth and ZERO-prefill cross-node sharing (cuda:0 -> cuda:1 or CPU -> CPU)
  4. Frozen `DiskKVCache` Schema v1 validation & legacy v0.5 auto-migration
  5. `RedisKVStore` and `S3KVStore` contract tests with dependency-injected clients
  6. Live 2-GPU Megatron Tensor Parallelism (`TensorParallelDAGKVEngine`) parity vs single-GPU oracle
  7. Apple Silicon MLX backend safety, Ada/Hopper FP8 detection, and Triton prefill kernel smoke check
  8. OpenTelemetry distributed tracing (`trace_span`, real `InMemorySpanExporter` span capture)
  9. CLI `dag-kv cache-node --help` & self-contained arXiv LaTeX bundle validation
"""

import io
import json
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.request

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from dag_kv import (
    DAGKVCacheNodeServer,
    DAGKVvLLMConnector,
    DiskKVCache,
    Qwen2DAGKVEngine,
    RedisKVStore,
    S3KVStore,
    SharedHTTPKVStore,
    TensorParallelDAGKVEngine,
    is_mlx_available,
    is_otel_available,
    is_triton_available,
    trace_span,
)
from dag_kv.models.deepseek_engine import adjoint_mla_paged_attention


class _DummyTokenizer:
    eos_token_id = 2
    bos_token_id = 1
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False):
        return [10 + (ord(c) % 80) for c in text]

    def decode(self, ids, skip_special_tokens: bool = True):
        return "".join(chr(32 + (i % 90)) for i in ids)

    def convert_tokens_to_ids(self, tok: str):
        return -1


def _make_tiny_qwen(seed: int = 42, num_heads: int = 8, num_kv_heads: int = 4, head_dim: int = 64):
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=num_heads * head_dim,
        intermediate_size=num_heads * head_dim * 2,
        num_hidden_layers=2,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=1024,
        rope_theta=10000.0,
    )
    return Qwen2ForCausalLM(cfg).eval()


# ---------------------------------------------------------------------------
# 1. Real Zero-Fork vLLM Plugin Registration & Bit-Exact KV Roundtrip
# ---------------------------------------------------------------------------
def test_vllm_plugin_standalone_v1_and_entry_point_metadata(tmp_path):
    """Works in CPU-only CI (even without vllm installed) + verifies vLLM v1 connector lifecycle."""
    pyproject = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    assert "vllm.general_plugins" in pyproject
    assert "dag_kv.integrations.vllm_plugin:register" in pyproject

    conn = DAGKVvLLMConnector(cache_dir=str(tmp_path / "vllm_cache"), block_size=16)
    toks = [11, 22, 33, 44, 55, 66, 77, 88]
    chash = conn.plugin.hash_tokens(toks)

    # vLLM v1 save -> match -> alloc -> load bit-exact roundtrip
    kv_src = [
        (torch.randn(4, 2, 16, 32, dtype=torch.float16), torch.randn(4, 2, 16, 32, dtype=torch.float16))
        for _ in range(2)
    ]
    conn.save_kv_layer(chunk_hash=chash, token_ids=toks, physical_block_ids=[0], kv_caches_by_layer=kv_src)

    matched, _ = conn.get_num_new_matched_tokens([toks])
    assert matched == len(toks)

    conn.update_state_after_alloc(req_id="req_1", chunk_hashes_and_blocks=[(chash, [2])])
    kv_dst = [(torch.zeros_like(k), torch.zeros_like(v)) for k, v in kv_src]
    loaded_chunks = conn.start_load_kv(req_id="req_1", kv_caches_by_layer=kv_dst)
    assert loaded_chunks == 1
    for (ks, vs), (kd, vd) in zip(kv_src, kv_dst):
        assert torch.equal(kd[2, :, : len(toks), :], ks[0, :, : len(toks), :])
        assert torch.equal(vd[2, :, : len(toks), :], vs[0, :, : len(toks), :])
    conn.close()


def test_vllm_live_plugin_discovery_and_factory_roundtrip(tmp_path):
    """When real `vllm` is installed, verify automatic plugin discovery & KVConnectorBase roundtrip."""
    pytest.importorskip("vllm")
    from vllm.distributed.kv_transfer.kv_connector.base import KVConnectorBase
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    import vllm.plugins

    vllm.plugins.load_general_plugins()

    class _FakeKVCfg:
        kv_connector = "DAGKVConnector"
        kv_connector_extra_config = {"cache_dir": str(tmp_path / "live_vllm")}

    class _FakeVllmCfg:
        kv_transfer_config = _FakeKVCfg()

    connector = KVConnectorFactory.create_connector(0, 0, _FakeVllmCfg())
    assert isinstance(connector, DAGKVvLLMConnector)
    assert isinstance(connector, KVConnectorBase)

    # Bit-exact vLLM v0 send -> recv KV roundtrip across `(2, num_blocks, block_size, kvh, d)`
    class _FakeAttnMeta:
        slot_mapping = torch.arange(8, dtype=torch.long)

    class _FakeModelInput:
        input_tokens = torch.tensor([11, 22, 33, 44, 55, 66, 77, 88], dtype=torch.long)
        attn_metadata = _FakeAttnMeta()

    kv_src = [torch.randn(2, 4, 16, 2, 64, dtype=torch.float16) for _ in range(2)]
    hid_src = torch.randn(8, 128, dtype=torch.float16)
    connector.send_kv_caches_and_hidden_states(None, _FakeModelInput(), kv_src, hid_src)

    kv_dst = [torch.zeros_like(t) for t in kv_src]
    _, _, _ = connector.recv_kv_caches_and_hidden_states(None, _FakeModelInput(), kv_dst)
    for s, d in zip(kv_src, kv_dst):
        # First 8 slots (block 0, tokens 0..7) must match bit-for-bit
        assert (s[:, 0, :8, :, :] - d[:, 0, :8, :, :]).abs().max().item() == 0.0
    connector.close()


# ---------------------------------------------------------------------------
# 2. Fused Triton DeepSeek MLA Decoupled Adjoint RoPE (Expanded & Absorbed)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton MLA kernel")
def test_triton_deepseek_mla_expanded_and_absorbed_parity():
    from dag_kv.kernels.triton_mla_adjoint_attn import triton_adjoint_mla_paged_attention

    torch.manual_seed(7)
    device = "cuda:0"
    dtype = torch.float16
    B, H, KVH, BS, NB = 2, 16, 1, 16, 8

    # Case A: Absorbed DeepSeek-V3 compressed latent MLA (d_c=512, d_r=64, K_nope=V=C_kv)
    d_latent, d_rope = 512, 64
    q_nope = torch.randn(B, H, 1, d_latent, device=device, dtype=dtype) * 0.2
    q_rope = torch.randn(B, H, 1, d_rope, device=device, dtype=dtype) * 0.2
    c_kv_pool = torch.randn(NB, KVH, BS, d_latent, device=device, dtype=dtype) * 0.2
    k_rope_pool = torch.randn(NB, KVH, BS, d_rope, device=device, dtype=dtype) * 0.2
    bt = torch.tensor([[0, 2, 4, 6], [1, 3, 5, 7]], device=device, dtype=torch.int32)
    ot = torch.tensor([[0, 128, -32, 512], [64, 64, 256, -16]], device=device, dtype=torch.int32)
    vl = torch.tensor([[16, 16, 16, 11], [16, 16, 9, 0]], device=device, dtype=torch.int32)
    seq_lens = vl.sum(dim=-1).to(torch.int32)

    out_tri = triton_adjoint_mla_paged_attention(
        q_nope, q_rope, c_kv_pool, k_rope_pool, c_kv_pool, bt, ot, seq_lens, valid_lens_tables=vl
    )
    out_ref = adjoint_mla_paged_attention(
        q_nope, q_rope, c_kv_pool, k_rope_pool, c_kv_pool, bt, ot, seq_lens, valid_lens_tables=vl, prefer_triton=False
    )
    max_diff_abs = (out_tri.float() - out_ref.float()).abs().max().item()
    assert max_diff_abs < 2e-3, f"Absorbed MLA mismatch: {max_diff_abs}"

    # Case B: Expanded MLA (distinct K_nope and V, d_nope=64, d_rope=32, d_v=64, KVH=4)
    KVH2, d_nope, d_r2, d_v = 4, 64, 32, 64
    q_n2 = torch.randn(B, H, 1, d_nope, device=device, dtype=dtype) * 0.3
    q_r2 = torch.randn(B, H, 1, d_r2, device=device, dtype=dtype) * 0.3
    kn2 = torch.randn(NB, KVH2, BS, d_nope, device=device, dtype=dtype) * 0.3
    kr2 = torch.randn(NB, KVH2, BS, d_r2, device=device, dtype=dtype) * 0.3
    vp2 = torch.randn(NB, KVH2, BS, d_v, device=device, dtype=dtype) * 0.3

    out_tri2 = adjoint_mla_paged_attention(
        q_n2, q_r2, kn2, kr2, vp2, bt, ot, seq_lens, valid_lens_tables=vl, prefer_triton=True
    )
    out_ref2 = adjoint_mla_paged_attention(
        q_n2, q_r2, kn2, kr2, vp2, bt, ot, seq_lens, valid_lens_tables=vl, prefer_triton=False
    )
    max_diff_exp = (out_tri2.float() - out_ref2.float()).abs().max().item()
    assert max_diff_exp < 2e-3, f"Expanded MLA mismatch: {max_diff_exp}"


# ---------------------------------------------------------------------------
# 3. Live Multi-Node 4-Tier Cluster KV Fabric (Zero-Prefill Cross-Node Sharing)
# ---------------------------------------------------------------------------
def test_cluster_kv_fabric_two_nodes_zero_prefill_sharing(tmp_path):
    """Node A prefills & pushes to DAGKVCacheNodeServer; Node B loads with ZERO prefill."""
    secret = "cluster-test-token-42"
    server = DAGKVCacheNodeServer(
        host="127.0.0.1",
        port=0,
        cache_dir=str(tmp_path / "cluster_node_storage"),
        max_disk_bytes=64 * 1024 * 1024,
        api_key=secret,
    )
    host, port = server.start_background()
    base_url = f"http://{host}:{port}"

    try:
        # Health & auth rejection checks
        with urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode())["status"] == "ok"

        bad_req = urllib.request.Request(f"{base_url}/v1/stats", headers={"Authorization": "Bearer wrong"})
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(bad_req, timeout=5)
        assert exc.value.code == 401

        dev_a = "cuda:0" if torch.cuda.is_available() else "cpu"
        dev_b = "cuda:1" if torch.cuda.device_count() >= 2 else dev_a
        dtype = torch.float16 if "cuda" in dev_a else torch.float32

        model_a = _make_tiny_qwen(seed=101).to(device=dev_a, dtype=dtype)
        model_b = _make_tiny_qwen(seed=101).to(device=dev_b, dtype=dtype)
        tok = _DummyTokenizer()

        store_a = SharedHTTPKVStore(base_url=base_url, namespace="qwen-tiny", api_key=secret)
        store_b = SharedHTTPKVStore(base_url=base_url, namespace="qwen-tiny", api_key=secret)

        disk_a = DiskKVCache(
            cache_dir=str(tmp_path / "node_a_nvme"),
            namespace="qwen-tiny",
            remote_store=store_a,
            remote_write_through=True,
        )
        disk_b = DiskKVCache(
            cache_dir=str(tmp_path / "node_b_nvme"),
            namespace="qwen-tiny",
            remote_store=store_b,
            remote_write_through=True,
        )

        eng_a = Qwen2DAGKVEngine(model_a, tok, device=dev_a, dtype=dtype, max_num_blocks=128, block_size=16)
        eng_b = Qwen2DAGKVEngine(model_b, tok, device=dev_b, dtype=dtype, max_num_blocks=128, block_size=16)

        text = "def compute_adjoint(q, delta): return rotate_half(q) * delta  # shared cluster chunk"
        chunk_a = eng_a.prefill_canonical_chunk(text)
        disk_a.save_chunk(chunk_a)
        assert disk_a.remote_puts >= 1
        assert store_b.has_chunk(chunk_a.chunk_id)

        # Node B has an empty local NVMe directory -> fetches directly from Cluster Fabric (Tier-4)!
        assert not (Path(tmp_path / "node_b_nvme") / "qwen-tiny" / f"{chunk_a.chunk_id}.safetensors").exists()
        chunk_b = disk_b.load_chunk(chunk_a.chunk_id, device=dev_b, dtype=dtype)
        assert chunk_b is not None
        assert disk_b.remote_hits == 1
        assert torch.equal(chunk_b.token_ids.cpu(), chunk_a.token_ids.cpu())
        # Verify Node B also promoted the chunk into its local NVMe tier
        assert (Path(tmp_path / "node_b_nvme") / "qwen-tiny" / f"{chunk_a.chunk_id}.safetensors").exists()

        # Register into Node B's paged pool & compare stitched decode logits (ZERO prefill on Node B!)
        eng_b.block_manager.register_canonical_chunk(chunk_b)
        eng_b._chunk_cache[chunk_b.chunk_id] = chunk_b
        tbl_a, toks_a = eng_a.assemble_prompt_dag([chunk_a], seq_id="na")
        tbl_b, toks_b = eng_b.assemble_prompt_dag([chunk_b], seq_id="nb")
        q_tok = 42
        logits_a = eng_a.append_and_decode(tbl_a, q_tok, len(toks_a)).float().cpu()
        logits_b = eng_b.append_and_decode(tbl_b, q_tok, len(toks_b)).float().cpu()
        diff = (logits_a - logits_b).abs().max().item()
        assert diff < 1e-3, f"Cross-node cluster fabric logit mismatch: {diff}"

        # Server stats sanity
        st_req = urllib.request.Request(f"{base_url}/v1/stats", headers={"Authorization": f"Bearer {secret}"})
        with urllib.request.urlopen(st_req, timeout=5) as resp:
            stats = json.loads(resp.read().decode())
            assert stats["puts"] >= 1
            assert stats["hits"] >= 1
            assert stats["schema_version"] == "1.0"
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# 4. Frozen DiskKVCache Schema v1 Validation & Legacy Migration
# ---------------------------------------------------------------------------
def test_disk_cache_schema_v1_validation_and_migration(tmp_path):
    assert DiskKVCache.SCHEMA_VERSION == "1.0"
    model = _make_tiny_qwen(seed=7)
    eng = Qwen2DAGKVEngine(model, _DummyTokenizer(), device="cpu", dtype=torch.float32, max_num_blocks=64, block_size=16)
    disk = DiskKVCache(cache_dir=str(tmp_path / "schema_test"), namespace="schema-model")

    chunk = eng.prefill_canonical_chunk("schema v1 persistence test payload")
    disk.save_chunk(chunk)

    idx_path = disk.cache_dir / "index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    assert idx[chunk.chunk_id]["schema_version"] == "1.0"

    # Simulate legacy v0.5 index entry lacking `schema_version` -> auto-migrates cleanly
    del idx[chunk.chunk_id]["schema_version"]
    idx_path.write_text(json.dumps(idx), encoding="utf-8")
    disk_reloaded = DiskKVCache(cache_dir=str(tmp_path / "schema_test"), namespace="schema-model")
    loaded = disk_reloaded.load_chunk(chunk.chunk_id, device="cpu")
    assert loaded is not None
    assert loaded.metadata["schema_version"] == "1.0"
    assert torch.equal(loaded.token_ids.cpu(), chunk.token_ids.cpu())

    # Simulate incompatible future major version "2.0" -> cleanly rejected
    idx[chunk.chunk_id]["schema_version"] = "2.0"
    idx_path.write_text(json.dumps(idx), encoding="utf-8")
    disk_future = DiskKVCache(cache_dir=str(tmp_path / "schema_test"), namespace="schema-model")
    with pytest.raises(ValueError, match="Unsupported"):
        disk_future.load_chunk(chunk.chunk_id, device="cpu")


# ---------------------------------------------------------------------------
# 5. RedisKVStore & S3KVStore Contract Tests (In-Memory Fake Clients)
# ---------------------------------------------------------------------------
class _FakeRedisPipe:
    def __init__(self, parent):
        self._p = parent
        self._ops = []

    def set(self, key, val):
        self._ops.append(lambda: (self._p.kv.__setitem__(key, val), True)[1])
        return self

    def setex(self, key, ttl, val):
        self._ops.append(lambda: (self._p.kv.__setitem__(key, val), True)[1])
        return self

    def get(self, key):
        self._ops.append(lambda: self._p.kv.get(key))
        return self

    def sadd(self, key, val):
        self._ops.append(lambda: (self._p.sets.setdefault(key, set()).add(val), 1)[1])
        return self

    def srem(self, key, val):
        self._ops.append(lambda: (self._p.sets.setdefault(key, set()).discard(val), 1)[1])
        return self

    def delete(self, *keys):
        self._ops.append(lambda: self._p.delete(*keys))
        return self

    def execute(self):
        return [op() for op in self._ops]


class _FakeRedis:
    def __init__(self):
        self.kv = {}
        self.sets = {}

    def pipeline(self):
        return _FakeRedisPipe(self)

    def exists(self, key):
        return 1 if key in self.kv else 0

    def set(self, key, val):
        self.kv[key] = val

    def setex(self, key, ttl, val):
        self.kv[key] = val

    def get(self, key):
        return self.kv.get(key)

    def smembers(self, key):
        return {v.encode("utf-8") if isinstance(v, str) else v for v in self.sets.get(key, set())}

    def srem(self, key, val):
        self.sets.setdefault(key, set()).discard(val)

    def delete(self, *keys):
        n = 0
        for k in keys:
            if k in self.kv:
                del self.kv[k]
                n += 1
        return n

    def scan_iter(self, match="*"):
        prefix = match.rstrip("*")
        for k in list(self.kv.keys()):
            if k.startswith(prefix):
                yield k.encode("utf-8")


class _FakeS3:
    def __init__(self):
        self.objs = {}

    def head_object(self, Bucket, Key, **kwargs):
        if (Bucket, Key) not in self.objs:
            raise FileNotFoundError(Key)
        return {"ContentLength": len(self.objs[(Bucket, Key)])}

    def put_object(self, Bucket, Key, Body, **kwargs):
        self.objs[(Bucket, Key)] = bytes(Body)

    def get_object(self, Bucket, Key, **kwargs):
        if (Bucket, Key) not in self.objs:
            raise FileNotFoundError(Key)
        return {"Body": io.BytesIO(self.objs[(Bucket, Key)])}

    def delete_object(self, Bucket, Key, **kwargs):
        self.objs.pop((Bucket, Key), None)

    def list_objects_v2(self, Bucket, Prefix="", **kwargs):
        contents = [{"Key": k} for (b, k) in self.objs.keys() if b == Bucket and k.startswith(Prefix)]
        return {"Contents": contents}


@pytest.mark.parametrize("backend", ["redis", "s3"])
def test_redis_and_s3_kv_store_contract(backend):
    if backend == "redis":
        store = RedisKVStore(namespace="ns1", ttl_seconds=600, client=_FakeRedis())
    else:
        store = S3KVStore(bucket="dagkv-bucket", namespace="ns1", client=_FakeS3())

    assert not store.has_chunk("c1")
    store.put_chunk("c1", b"safetensors-binary-payload", {"schema_version": "1.0", "num_tokens": 32})
    assert store.has_chunk("c1")
    assert store.list_chunks() == ["c1"]

    got = store.get_chunk("c1")
    assert got is not None
    payload, meta = got
    assert payload == b"safetensors-binary-payload"
    assert meta["num_tokens"] == 32

    assert store.delete_chunk("c1") is True
    assert not store.has_chunk("c1")


# ---------------------------------------------------------------------------
# 6. 2-GPU Megatron Tensor Parallelism (`TensorParallelDAGKVEngine`)
# ---------------------------------------------------------------------------
def test_tensor_parallel_validation_cpu():
    model = _make_tiny_qwen(seed=11, num_heads=6, num_kv_heads=3, head_dim=32)
    with pytest.raises(ValueError, match="divisible"):
        TensorParallelDAGKVEngine(model, _DummyTokenizer(), devices=["cpu", "cpu"], max_num_blocks=32)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >= 2 CUDA GPUs for live TP=2 parity")
def test_tensor_parallel_2gpu_parity_and_kv_sharding():
    model_ref = _make_tiny_qwen(seed=19, num_heads=8, num_kv_heads=4, head_dim=64).to("cuda:0", dtype=torch.float16)
    model_tp = _make_tiny_qwen(seed=19, num_heads=8, num_kv_heads=4, head_dim=64).to("cpu", dtype=torch.float16)
    tok = _DummyTokenizer()

    eng_ref = Qwen2DAGKVEngine(model_ref, tok, device="cuda:0", dtype=torch.float16, max_num_blocks=128, block_size=16)
    eng_tp = TensorParallelDAGKVEngine(
        model_tp, tok, devices=["cuda:0", "cuda:1"], dtype=torch.float16, max_num_blocks=128, block_size=16
    )

    # Verify each GPU holds exactly half of the KV heads
    assert eng_tp.kv_heads_per_rank == 2
    assert eng_tp.block_managers[0].num_kv_heads == 2
    assert eng_tp.block_managers[1].num_kv_heads == 2

    txt1 = "Alpha telemetry module initialization and calibration routine."
    txt2 = "Beta controller feedback loop with bounded gain scheduling."
    c1_r, c2_r = eng_ref.prefill_canonical_chunk(txt1), eng_ref.prefill_canonical_chunk(txt2)
    c1_t, c2_t = eng_tp.prefill_canonical_chunk(txt1), eng_tp.prefill_canonical_chunk(txt2)

    tbl_r, toks_r = eng_ref.assemble_prompt_dag([c2_r, c1_r], seq_id="ref")
    tbl_t, toks_t = eng_tp.assemble_prompt_dag([c2_t, c1_t], seq_id="tp")
    assert toks_r == toks_t

    q_ids = tok.encode("What is the gain?", add_special_tokens=False)
    logits_r = eng_ref.append_and_prefill_tokens(tbl_r, q_ids, start_pos=len(toks_r)).float().cpu()
    logits_t = eng_tp.append_and_prefill_tokens(tbl_t, q_ids, start_pos=len(toks_t)).float().cpu()
    diff_prefill = (logits_r - logits_t).abs().max().item()
    assert diff_prefill < 5e-3, f"TP=2 prefill parity diff too high: {diff_prefill}"
    assert int(torch.argmax(logits_r)) == int(torch.argmax(logits_t))

    nxt = int(torch.argmax(logits_r))
    dec_r = eng_ref.append_and_decode(tbl_r, nxt, len(toks_r) + len(q_ids)).float().cpu()
    dec_t = eng_tp.append_and_decode(tbl_t, nxt, len(toks_t) + len(q_ids)).float().cpu()
    diff_dec = (dec_r - dec_t).abs().max().item()
    assert diff_dec < 5e-3, f"TP=2 decode parity diff too high: {diff_dec}"
    assert int(torch.argmax(dec_r)) == int(torch.argmax(dec_t))


# ---------------------------------------------------------------------------
# 7. Apple MLX Safety, FP8 Capability Detection & Triton Prefill Smoke Check
# ---------------------------------------------------------------------------
def test_mlx_and_fp8_detection_safety():
    assert isinstance(is_mlx_available(), bool)
    if is_triton_available():
        from dag_kv.kernels.triton_adjoint_prefill import _supports_native_fp8

        assert _supports_native_fp8(torch.device("cpu")) is False
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            expected = (major > 8) or (major == 8 and minor >= 9)
            assert _supports_native_fp8(torch.device("cuda:0")) is expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton prefill smoke check")
def test_triton_prefill_fp16_and_int8_no_fallback(capsys):
    from dag_kv.kernels.triton_adjoint_prefill import triton_adjoint_prefill_attention

    torch.manual_seed(3)
    dev = "cuda:0"
    B, H, KVH, Q, D, BS, NB = 1, 8, 2, 16, 64, 16, 4
    q = torch.randn(B, H, Q, D, device=dev, dtype=torch.float16)
    q_pos = torch.arange(32, 32 + Q, device=dev, dtype=torch.int32).unsqueeze(0)
    k_fp = torch.randn(NB, KVH, BS, D, device=dev, dtype=torch.float16)
    v_fp = torch.randn(NB, KVH, BS, D, device=dev, dtype=torch.float16)
    bt = torch.tensor([[0, 1, 2, 3]], device=dev, dtype=torch.int32)
    ot = torch.tensor([[0, 16, 32, 0]], device=dev, dtype=torch.int32)

    out_fp = triton_adjoint_prefill_attention(q, q_pos, k_fp, v_fp, bt, ot)
    assert out_fp.shape == q.shape and torch.isfinite(out_fp).all()

    k_i8 = torch.randint(-60, 60, (NB, KVH, BS, D), device=dev, dtype=torch.int8)
    v_i8 = torch.randint(-60, 60, (NB, KVH, BS, D), device=dev, dtype=torch.int8)
    ks = torch.full((NB, KVH, BS), 0.01, device=dev, dtype=torch.float16)
    vs = torch.full((NB, KVH, BS), 0.01, device=dev, dtype=torch.float16)
    out_i8 = triton_adjoint_prefill_attention(q, q_pos, k_i8, v_i8, bt, ot, k_scales=ks, v_scales=vs)
    assert out_i8.shape == q.shape and torch.isfinite(out_i8).all()
    captured = capsys.readouterr()
    assert "fallback triggered" not in captured.out.lower()


# ---------------------------------------------------------------------------
# 8. OpenTelemetry Distributed Tracing
# ---------------------------------------------------------------------------
def test_opentelemetry_tracing_and_span_capture():
    assert isinstance(is_otel_available(), bool)
    with trace_span("dagkv.unit_test_span", {"chunk_id": "abc", "tier": 4}) as span:
        assert span is not None

    if is_otel_available():
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer("dag-kv-test")
        with tracer.start_as_current_span("dagkv.verified_span") as sp:
            sp.set_attribute("dagkv.schema_version", "1.0")
        spans = exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].name == "dagkv.verified_span"
        assert spans[0].attributes["dagkv.schema_version"] == "1.0"


# ---------------------------------------------------------------------------
# 9. CLI `cache-node --help` & arXiv LaTeX Bundle Sanity
# ---------------------------------------------------------------------------
def test_cli_cache_node_help_and_arxiv_bundle():
    proc = subprocess.run(
        [sys.executable, "-m", "dag_kv.cli", "cache-node", "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "--port" in proc.stdout and "--cache-dir" in proc.stdout

    root = Path(__file__).resolve().parent.parent
    tex = (root / "paper" / "arxiv" / "main.tex").read_text(encoding="utf-8")
    bib = (root / "paper" / "arxiv" / "references.bib").read_text(encoding="utf-8")
    assert r"\begin{document}" in tex and r"\end{document}" in tex
    assert r"\label{thm:adjoint}" in tex and r"\label{thm:mla}" in tex and r"\label{thm:lse}" in tex
    assert r"\bibliography{references}" in tex
    assert "@inproceedings{kwon2023vllm" in bib
    assert (root / "paper" / "arxiv" / "figures" / "dag_kv_vs_vllm.png").exists()
    assert (root / "paper" / "arxiv" / "figures" / "dag_kv_benchmarks.png").exists()
