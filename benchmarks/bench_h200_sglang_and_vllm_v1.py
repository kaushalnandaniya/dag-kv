#!/usr/bin/env python3
"""Live H200 Verification of (A) vLLM 0.34.0 v1 Plugin & (B) SGLang RadixAttention Head-to-Head.

Modes:
  --mode vllm_v1 : Runs inside vLLM 0.34.0 env on GPU to verify `KVConnectorBase_V1`
                   full 7-method lifecycle, `KVConnectorFactory` registration, and
                   `vllm.v1.attention.backend.AttentionBackend` exact GPU parity.
  --mode sglang  : Runs inside SGLang env on H200 with RadixAttention enabled on the
                   exact same 4.6K / 9.2K / 18.5K Permuted RULER, Same-Order Prefix Hit,
                   and Live IDE Edit (`pytorch_fallbacks.py`) workloads as `h200_vs_vllm_results.json`.
"""

import argparse
import gc
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import torch


def _make_ruler_chunks(ctx_target: int, num_chunks: int = 8):
    unit = (
        "Telemetry record: distributed storage cluster health check passed nominal "
        "latency threshold across all shards with zero checksum mismatches. "
    )
    toks_per_unit = 22
    reps = max(4, (ctx_target // num_chunks) // toks_per_unit)
    chunks = []
    for i in range(num_chunks):
        if i == 1:
            body = f"Log Section A: {unit * 2}The PASSKEY_ALPHA value is 849201. " + unit * max(1, reps - 2)
        elif i == 5:
            body = f"Log Section B: {unit * 2}The PASSKEY_BETA value is 371654. " + unit * max(1, reps - 2)
        else:
            body = f"Log Section {i}: {unit * reps}"
        chunks.append(body + "\n")
    return chunks


def run_vllm_v1_verify(out_path: str) -> None:
    import vllm
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole
    from vllm.v1.attention.backend import AttentionBackend, AttentionImpl
    from dag_kv.integrations.vllm_plugin import (
        DAGKVAttentionMetadata,
        DAGKVvLLMAttentionBackend,
        DAGKVvLLMAttentionImpl,
        DAGKVvLLMConnector,
        register,
    )
    from dag_kv.kernels.pytorch_fallbacks import pytorch_adjoint_paged_attention

    dev = torch.device("cuda:0")
    reg_ok = register()
    assert issubclass(DAGKVvLLMConnector, KVConnectorBase_V1)
    assert issubclass(DAGKVvLLMAttentionBackend, AttentionBackend)
    assert issubclass(DAGKVvLLMAttentionImpl, AttentionImpl)

    with tempfile.TemporaryDirectory() as td:
        fake_cfg = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_connector="DAGKVConnector", kv_connector_extra_config={"cache_dir": td}),
            cache_config=SimpleNamespace(block_size=16),
            model_config=SimpleNamespace(model="Qwen/Qwen2.5-14B-Instruct"),
        )
        conn = DAGKVvLLMConnector(vllm_config=fake_cfg, role=KVConnectorRole.WORKER, kv_cache_config=None)

        # Build GPU KV tensors in vLLM `(2, num_blocks, block_size, kvh, d)` layout
        num_layers, num_blocks, bs, kvh, d = 2, 8, 16, 4, 64
        kv_src = [torch.randn((2, num_blocks, bs, kvh, d), dtype=torch.float16, device=dev) for _ in range(num_layers)]
        kv_dst = [torch.zeros_like(t) for t in kv_src]

        toks = list(range(100, 132))  # 32 tokens = 2 blocks
        req_save = SimpleNamespace(request_id="req_save_0", prompt_token_ids=toks, all_token_ids=toks)
        blocks_save = SimpleNamespace(get_block_ids=lambda: [[1, 3]])

        # 1. Miss -> update_state_after_alloc (save path) -> build_meta -> save_kv_layer -> wait_for_save
        matched0, is_async0 = conn.get_num_new_matched_tokens(req_save, 0)
        assert matched0 == 0 and not is_async0
        conn.update_state_after_alloc(req_save, blocks_save, 0)
        meta_save = conn.build_connector_meta(scheduler_output=None)
        conn.bind_connector_metadata(meta_save)
        for li in range(num_layers):
            conn.save_kv_layer(f"model.layers.{li}.self_attn", kv_src[li], attn_metadata=None)
        conn.wait_for_save()
        conn.clear_connector_metadata()

        # 2. Hit on fresh request -> match -> alloc -> build_meta -> start_load_kv -> wait_for_layer_load
        req_load = SimpleNamespace(request_id="req_load_1", prompt_token_ids=toks, all_token_ids=toks)
        blocks_load = SimpleNamespace(get_block_ids=lambda: [[4, 6]])
        matched1, is_async1 = conn.get_num_new_matched_tokens(req_load, 0)
        assert matched1 == 32 and not is_async1
        conn.update_state_after_alloc(req_load, blocks_load, matched1)
        meta_load = conn.build_connector_meta(scheduler_output=None)
        conn.bind_connector_metadata(meta_load)
        fwd_ctx = SimpleNamespace(
            no_compile_layers={f"model.layers.{li}.self_attn": SimpleNamespace(kv_cache=[kv_dst[li]]) for li in range(num_layers)}
        )
        conn.start_load_kv(fwd_ctx)
        for li in range(num_layers):
            conn.wait_for_layer_load(f"model.layers.{li}.self_attn")

        # Verify BIT-EXACT KV injection into destination blocks [4, 6] from source blocks [1, 3]
        max_kv_diff = 0.0
        for li in range(num_layers):
            d0 = float((kv_dst[li][:, 4] - kv_src[li][:, 1]).abs().max().item())
            d1 = float((kv_dst[li][:, 6] - kv_src[li][:, 3]).abs().max().item())
            max_kv_diff = max(max_kv_diff, d0, d1)
        assert max_kv_diff == 0.0, f"Expected bit-exact KV load, got {max_kv_diff}"

        # 3. Verify vLLM v1 AttentionBackend + AttentionImpl.forward(layer, q, k, v, kv_cache, meta, output)
        impl_cls = DAGKVvLLMAttentionBackend.get_impl_cls()
        builder_cls = DAGKVvLLMAttentionBackend.get_builder_cls()
        impl = impl_cls(num_heads=8, head_dim=d, scale=(d ** -0.5), num_kv_heads=kvh)
        q = torch.randn((1, 8, d), dtype=torch.float16, device=dev)
        bt = torch.tensor([[4, 6]], dtype=torch.int32, device=dev)
        ot = torch.tensor([[16, -8]], dtype=torch.int32, device=dev)
        sl = torch.tensor([32], dtype=torch.int32, device=dev)
        meta = builder_cls().build(block_tables=bt, seq_lens=sl, offset_tables=ot)
        out_buf = torch.empty_like(q)
        dummy_layer = SimpleNamespace(layer_name="model.layers.0.self_attn")
        res = impl.forward(dummy_layer, q, None, None, kv_dst[0], meta, out_buf)
        ref = pytorch_adjoint_paged_attention(
            q=q.view(1, 1, 8, d).transpose(1, 2),
            k_pool=kv_dst[0][0].transpose(1, 2),
            v_pool=kv_dst[0][1].transpose(1, 2),
            block_tables=bt,
            offset_tables=ot,
            seq_lens=sl,
            sm_scale=(d ** -0.5),
            base=10000.0,
        ).transpose(1, 2).reshape_as(q)
        attn_max_diff = float((res.float() - ref.float()).abs().max().item())
        assert attn_max_diff < 5e-3, f"Attention diff too high: {attn_max_diff}"

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "vllm_version": vllm.__version__,
        "register_ok": reg_ok,
        "subclasses_KVConnectorBase_V1": True,
        "subclasses_v1_AttentionBackend": True,
        "v1_matched_tokens": matched1,
        "v1_kv_roundtrip_max_diff": max_kv_diff,
        "v1_attention_backend_max_diff": round(attn_max_diff, 6),
        "status": "PASSED",
    }
    Path(out_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== vLLM 0.34.0 v1 PLUGIN VERIFICATION ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def run_sglang_bench(models_csv: str, ctxs_csv: str, out_path: str) -> None:
    import sglang as sgl
    from transformers import AutoTokenizer

    models = [m.strip() for m in models_csv.split(",") if m.strip()]
    ctxs = [int(x.strip()) for x in ctxs_csv.split(",") if x.strip()]
    gpu_name = torch.cuda.get_device_name(0)
    out = {
        "gpu": gpu_name,
        "sglang_version": getattr(sgl, "__version__", "unknown"),
        "models": {},
    }

    base_order = [0, 1, 2, 3, 4, 5, 6, 7]
    perm_orders = [
        [7, 6, 5, 4, 3, 2, 1, 0],
        [5, 2, 7, 1, 0, 6, 3, 4],
        [2, 1, 4, 0, 7, 5, 3, 6],
    ]

    # Real IDE edit file
    ide_src = Path("dag_kv/kernels/pytorch_fallbacks.py").read_text(encoding="utf-8")
    ide_edited = ide_src.replace(
        '"""Pure PyTorch Reference & Fallback Implementations for DAG-KV Attention Kernels."""',
        '"""Pure PyTorch Reference & Fallback Implementations for DAG-KV Attention Kernels (edited v1)."""',
        1,
    )
    if ide_edited == ide_src:
        ide_edited = "# Edited header comment for live IDE benchmark\n" + ide_src

    for model_id in models:
        print(f"\n=== SGLang RadixAttention Benchmark: {model_id} ===", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id)
        engine = sgl.Engine(
            model_path=model_id,
            dtype="float16",
            disable_radix_cache=False,
            mem_fraction_static=0.80,
            context_length=32768,
            log_level="error",
        )
        m_res = {"ruler_by_ctx": {}, "ide_edit": {}}
        q_str = "\nQuestion: What are the exact 6-digit values of PASSKEY_ALPHA and PASSKEY_BETA? Answer concisely.<|im_end|>\n<|im_start|>assistant\n"
        sp_ttft = {"temperature": 0.0, "max_new_tokens": 1}
        sp_em = {"temperature": 0.0, "max_new_tokens": 48}

        # Warmup engine
        _ = engine.generate(["Warmup prompt for SGLang RadixAttention."], sp_ttft)

        for ctx_target in ctxs:
            docs = _make_ruler_chunks(ctx_target, num_chunks=8)
            base_prompt = "".join(docs[i] for i in base_order) + q_str
            actual_toks = len(tok.encode(base_prompt, add_special_tokens=False))

            # 1. Populate RadixTree with base_order
            _ = engine.generate([base_prompt], sp_ttft)

            # 2. Same-order prefix hit (RadixAttention best case)
            so_prompt = "".join(docs[i] for i in base_order) + "\n[SameOrderControl] " + q_str
            so_times = []
            for _ in range(3):
                t0 = time.perf_counter()
                _ = engine.generate([so_prompt], sp_ttft)
                so_times.append((time.perf_counter() - t0) * 1000.0)
            so_ms = sum(so_times) / len(so_times)

            # 3. Permuted RULER across 3 strictly permuted orders (RadixTree 0% hit!)
            perm_times = []
            em_hits = 0
            for perm in perm_orders:
                p_prompt = "".join(docs[i] for i in perm) + q_str
                t0 = time.perf_counter()
                _ = engine.generate([p_prompt], sp_ttft)
                perm_times.append((time.perf_counter() - t0) * 1000.0)
                gen_out = engine.generate([p_prompt], sp_em)[0]["text"]
                if "849201" in gen_out and "371654" in gen_out:
                    em_hits += 1
            mean_perm = sum(perm_times) / len(perm_times)
            m_res["ruler_by_ctx"][str(ctx_target)] = {
                "actual_tokens": actual_toks,
                "same_order_ttft_ms": round(so_ms, 2),
                "permuted_ttft_ms": round(mean_perm, 2),
                "em": f"{em_hits}/{len(perm_orders)}",
            }
            print(f"  [SGLang {model_id} {actual_toks} tok] SameOrder={so_ms:.2f}ms | Permuted={mean_perm:.2f}ms | EM={em_hits}/3", flush=True)

        # 4. Live IDE Edit (`pytorch_fallbacks.py`)
        ide_q = "\nQuestion: Which function computes fallback paged attention? Answer concisely.<|im_end|>\n<|im_start|>assistant\n"
        _ = engine.generate([ide_src + ide_q], sp_ttft)
        edit_times = []
        for r_i in range(3):
            mod = ide_edited.replace("edited v1", f"edited v{r_i+1}")
            t0 = time.perf_counter()
            _ = engine.generate([mod + ide_q], sp_ttft)
            edit_times.append((time.perf_counter() - t0) * 1000.0)
        m_res["ide_edit"] = {
            "file": "dag_kv/kernels/pytorch_fallbacks.py",
            "ttft_ms": round(sum(edit_times) / len(edit_times), 2),
        }
        print(f"  [SGLang {model_id} IDE Edit] TTFT={m_res['ide_edit']['ttft_ms']:.2f}ms", flush=True)

        out["models"][model_id] = m_res
        engine.shutdown()
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(2.0)

    Path(out_path).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== SGLANG RADIXATTENTION SUMMARY ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["vllm_v1", "sglang"], required=True)
    p.add_argument("--models", type=str, default="Qwen/Qwen2.5-3B-Instruct,Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--ctxs", type=str, default="4096,8192,16384")
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()
    if args.mode == "vllm_v1":
        run_vllm_v1_verify(args.out)
    else:
        run_sglang_bench(args.models, args.ctxs, args.out)


if __name__ == "__main__":
    main()
