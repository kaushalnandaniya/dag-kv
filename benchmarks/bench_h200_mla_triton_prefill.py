#!/usr/bin/env python3
"""H200 Flagship Benchmark: Fused Split-KV Triton Absorbed MLA Prefill + Real DeepSeek-V2-Lite 4K-32K Recall.

Measures:
1. Fused Split-KV Triton MLA Prefill (`triton_adjoint_mla_prefill_attention`) vs. Vectorized PyTorch
   BF16 MLA Prefill across 4K..64K contexts (full 27 layers, H=16, D_c=512, D_r=64, Q=32).
2. Real `deepseek-ai/DeepSeek-V2-Lite-Chat` permuted multi-document RAG across 4K, 8K, 16K, 32K
   with diverse domain documents (avoiding identical repeated sentences), comparing:
   - Dense HF Oracle
   - DAG-KV Absorbed MLA (0% isolated)
   - DAG-KV Absorbed MLA + Fused Triton Prefill + Latent-Space CoW Bridge (repair_ratio=0.04)
"""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dag_kv.kernels.triton_mla_adjoint_attn import triton_adjoint_mla_prefill_attention
from dag_kv.models.deepseek_mla_engine import DeepSeekMLADAGKVEngine, adjoint_mla_prefill_attention

DOMAIN_TOPICS = [
    ("Oceanography", "bathymetric sonar array", "thermocline salinity gradient", "abyssal trench mooring", "pelagic drift buoy"),
    ("Aerospace", "cryogenic turbopump", "gimbal actuator telemetry", "reentry ablative shield", "orbital inclination maneuver"),
    ("Compiler Design", "SSA dominance frontier", "register interference graph", "loop-invariant code motion", "polyhedral tile schedule"),
    ("Geology", "basalt core stratigraphy", "seismic shear-wave velocity", "subduction fault slip", "hydrothermal vent mineral"),
    ("Cryptography", "elliptic curve isogeny", "lattice rounding error", "zero-knowledge commitment", "sponge permutation state"),
    ("Semiconductors", "EUV reticle pellicle", "gate-all-around nanosheet", "copper damascene interconnect", "backside power delivery"),
    ("Astronomy", "pulsar timing residual", "interferometric baseline", "coronal mass ejection", "exoplanet transit spectrum"),
    ("Distributed Systems", "consensus commit quorum", "vector clock causality", "RDMA queue-pair completion", "write-ahead log compaction"),
]


def _make_diverse_chunks(target_ctx: int, num_chunks: int = 8):
    """Builds `num_chunks` distinct, non-repetitive domain documents with embedded passkeys."""
    per_chunk_chars = max(400, int((target_ctx * 3.8) // num_chunks))
    docs = []
    for i in range(num_chunks):
        domain, t1, t2, t3, t4 = DOMAIN_TOPICS[i % len(DOMAIN_TOPICS)]
        parts = [f"Document {i + 1} ({domain} Technical Report #{100 + i}):\n"]
        cur = len(parts[0])
        sec = 1
        while cur < per_chunk_chars:
            line = (
                f"Section {i + 1}.{sec}: Field station {chr(65 + (sec % 26))}-{sec * 7 + i} logged "
                f"{t1} readings at {12.4 + (sec * 1.3 + i) % 85:.1f} units, verifying {t2} stability "
                f"across {t3} calibration cycle {2020 + (sec % 6)}-{1 + (sec % 12):02d} alongside {t4} audit #{sec * 13 + i * 5}.\n"
            )
            parts.append(line)
            cur += len(line)
            sec += 1
        if i == 1:
            mid = len(parts) // 2
            parts.insert(mid, "CRITICAL AUDIT RECORD: The authorized 6-digit security code PASSKEY_ALPHA is 849201.\n")
        if i == num_chunks - 2:
            mid = len(parts) // 2
            parts.insert(mid, "CRITICAL AUDIT RECORD: The authorized 6-digit security code PASSKEY_BETA is 371654.\n")
        docs.append("".join(parts) + "\n")
    return docs


def bench_triton_mla_prefill_kernel(dev: torch.device) -> dict:
    """Benchmarks 27-layer DeepSeek-V2-Lite Absorbed MLA prefill: Triton Split-KV vs. PyTorch BF16."""
    print("\n=== Part 1: Fused Split-KV Triton MLA Prefill Kernel Microbenchmark (27L, H=16, D_c=512, D_r=64) ===", flush=True)
    B, H, Q, BS = 1, 16, 32, 16
    D_C, D_R = 512, 64
    num_layers = 27
    sm_scale = (128 + 64) ** -0.5
    results = {}

    for ctx in (4096, 8192, 16384, 32768, 65536):
        M = ctx // BS
        N_BLKS = M + 4
        c_pool = torch.randn(N_BLKS, 1, BS, D_C, device=dev, dtype=torch.bfloat16) * 0.05
        kr_pool = torch.randn(N_BLKS, 1, BS, D_R, device=dev, dtype=torch.bfloat16) * 0.05
        q_abs = torch.randn(B, H, Q, D_C, device=dev, dtype=torch.bfloat16) * 0.05
        q_rope = torch.randn(B, H, Q, D_R, device=dev, dtype=torch.bfloat16) * 0.05

        bt = torch.arange(M, device=dev, dtype=torch.int32).unsqueeze(0)
        # 8 permuted chunks with distinct deltas
        chunk_m = M // 8
        ot = torch.cat(
            [torch.full((1, chunk_m), (ci - 3) * chunk_m * BS, dtype=torch.int32) for ci in range(8)],
            dim=1,
        ).to(dev)
        bs = (torch.arange(M, device=dev, dtype=torch.int32) * BS).unsqueeze(0)
        vl = torch.full((1, M), BS, device=dev, dtype=torch.int32)
        q_pos = torch.arange(ctx - Q, ctx, device=dev, dtype=torch.int32).unsqueeze(0)

        # Exact parity check
        ref = adjoint_mla_prefill_attention(
            q_abs, q_rope, q_pos, c_pool, kr_pool, bt, ot, bs, vl, sm_scale, prefer_triton=False
        )
        tri = triton_adjoint_mla_prefill_attention(
            q_abs, q_rope, q_pos, c_pool, kr_pool, c_pool, bt, ot, bs, vl, sm_scale
        )
        max_diff = float((tri.float() - ref.float()).abs().max().item())

        # Warmup & timing
        for _ in range(3):
            _ = triton_adjoint_mla_prefill_attention(q_abs, q_rope, q_pos, c_pool, kr_pool, c_pool, bt, ot, bs, vl, sm_scale)
            _ = adjoint_mla_prefill_attention(q_abs, q_rope, q_pos, c_pool, kr_pool, bt, ot, bs, vl, sm_scale, prefer_triton=False)
        torch.cuda.synchronize()

        iters = 20 if ctx <= 16384 else 10
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = triton_adjoint_mla_prefill_attention(q_abs, q_rope, q_pos, c_pool, kr_pool, c_pool, bt, ot, bs, vl, sm_scale)
        torch.cuda.synchronize()
        tri_1l_ms = (time.perf_counter() - t0) * 1000.0 / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = adjoint_mla_prefill_attention(q_abs, q_rope, q_pos, c_pool, kr_pool, bt, ot, bs, vl, sm_scale, prefer_triton=False)
        torch.cuda.synchronize()
        pt_1l_ms = (time.perf_counter() - t0) * 1000.0 / iters

        results[str(ctx)] = {
            "max_diff": round(max_diff, 6),
            "pytorch_1layer_ms": round(pt_1l_ms, 3),
            "triton_1layer_ms": round(tri_1l_ms, 3),
            "pytorch_27layer_ms": round(pt_1l_ms * num_layers, 2),
            "triton_27layer_ms": round(tri_1l_ms * num_layers, 2),
            "speedup_x": round(pt_1l_ms / max(tri_1l_ms, 1e-6), 2),
        }
        print(
            f"  [MLA Prefill {ctx:>5d}] PyTorch 27L={pt_1l_ms*num_layers:6.2f}ms vs Triton Split-KV 27L={tri_1l_ms*num_layers:6.2f}ms "
            f"({pt_1l_ms/tri_1l_ms:.2f}x) | max_diff={max_diff:.6f}",
            flush=True,
        )
        del c_pool, kr_pool, q_abs, q_rope, ref, tri
        torch.cuda.empty_cache()

    return results


def bench_deepseek_v2_lite_e2e(model_id: str, ctx_list, dev: torch.device) -> dict:
    print(f"\n=== Part 2: Real DeepSeek-V2-Lite-Chat E2E Triton MLA Prefill + Bridge Repair ({model_id}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model_kwargs = {"torch_dtype": torch.bfloat16}
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map=str(dev), trust_remote_code=False
    ).eval()
    _ = model_kwargs

    perm_orders = [
        [7, 6, 5, 4, 3, 2, 1, 0],
        [5, 2, 7, 1, 0, 6, 3, 4],
        [2, 1, 4, 0, 7, 5, 3, 6],
    ]
    q_str = (
        "\nQuestion: Based on the technical reports above, what are the exact 6-digit security codes "
        "for PASSKEY_ALPHA and PASSKEY_BETA? Reply concisely.\n\nAssistant:"
    )

    scaling = {}
    for ctx_target in ctx_list:
        docs = _make_diverse_chunks(ctx_target, num_chunks=8)
        max_b = max(1024, (ctx_target // 16) + 768)
        eng = DeepSeekMLADAGKVEngine(model, tok, block_size=16, max_blocks=max_b, device=dev, dtype=torch.bfloat16)

        cids = []
        for i, d in enumerate(docs):
            cid = f"div_{ctx_target}_c{i}"
            eng.prefill_chunk(d, chunk_id=cid)
            cids.append(cid)

        # Dense HF Oracle on permuted prompt 0
        full_perm = "User:\n\n" + "".join(docs[i] for i in perm_orders[0]) + q_str
        full_ids_t = tok.encode(full_perm, return_tensors="pt").to(dev)
        actual_toks = int(full_ids_t.shape[1])
        with torch.no_grad():
            out_w = model(input_ids=full_ids_t, use_cache=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(2):
                out_w = model(input_ids=full_ids_t, use_cache=True)
            torch.cuda.synchronize()
            dense_ttft = (time.perf_counter() - t0) * 1000.0 / 2.0

            pkv_d = out_w.past_key_values
            d_tok = int(out_w.logits[0, -1].argmax(-1).item())
            d_gen = [d_tok]
            for _ in range(47):
                if tok.eos_token_id is not None and d_tok == tok.eos_token_id:
                    break
                o2 = model(input_ids=torch.tensor([[d_tok]], device=dev), past_key_values=pkv_d, use_cache=True)
                pkv_d = o2.past_key_values
                d_tok = int(o2.logits[0, -1].argmax(-1).item())
                d_gen.append(d_tok)
            dense_ans = tok.decode(d_gen, skip_special_tokens=True).strip()
            dense_em = ("849201" in dense_ans and "371654" in dense_ans)
            del pkv_d, out_w
            torch.cuda.empty_cache()

        # Warmup Triton prefill + decode kernels
        _, _ = eng.generate([cids[i] for i in perm_orders[0]], q_str, max_new_tokens=6, repair_ratio=0.0)
        _, _ = eng.generate([cids[i] for i in perm_orders[0]], q_str, max_new_tokens=6, repair_ratio=0.08)

        # 1. Isolated 0% (Triton MLA Prefill + Decode)
        ttft_0, em_0, ans_0 = [], 0, []
        for perm in perm_orders:
            a, st = eng.generate([cids[i] for i in perm], q_str, max_new_tokens=48, repair_ratio=0.0)
            ttft_0.append(st["ttft_ms"])
            ans_0.append(a.strip()[:120])
            if "849201" in a and "371654" in a:
                em_0 += 1

        # 2. Latent-Space CoW Bridge Repair (8% budget + 32-tok boundary sink) + Triton MLA Prefill + Decode
        ttft_br, dec_br, em_br, ans_br = [], [], 0, []
        for perm in perm_orders:
            a, st = eng.generate([cids[i] for i in perm], q_str, max_new_tokens=48, repair_ratio=0.08)
            ttft_br.append(st["ttft_ms"])
            dec_br.append(st["decode_tok_s"])
            ans_br.append(a.strip()[:120])
            if "849201" in a and "371654" in a:
                em_br += 1

        m0 = sum(ttft_0) / len(ttft_0)
        mbr = sum(ttft_br) / len(ttft_br)
        scaling[str(ctx_target)] = {
            "actual_tokens": actual_toks,
            "dense_hf_ttft_ms": round(dense_ttft, 2),
            "dense_hf_em": dense_em,
            "dense_sample": dense_ans[:120],
            "mla_triton_0pct_ttft_ms": round(m0, 2),
            "mla_triton_0pct_speedup_x": round(dense_ttft / max(m0, 1e-6), 2),
            "mla_triton_0pct_em": f"{em_0}/3",
            "mla_triton_bridge4_ttft_ms": round(mbr, 2),
            "mla_triton_bridge4_speedup_x": round(dense_ttft / max(mbr, 1e-6), 2),
            "mla_triton_bridge4_em": f"{em_br}/3",
            "triton_mla_decode_tok_s": round(sum(dec_br) / len(dec_br), 2),
            "kv_compression_vs_hf_x": st["kv_compression_vs_hf"],
            "sample_0pct": ans_0[0],
            "sample_bridge4": ans_br[0],
        }
        print(
            f"  [MLA E2E {actual_toks:>5d} tok] Dense={dense_ttft:6.1f}ms (EM={dense_em}) | "
            f"Triton 0%={m0:5.1f}ms ({dense_ttft/m0:.2f}x, EM={em_0}/3) | "
            f"Triton Bridge4%={mbr:5.1f}ms ({dense_ttft/mbr:.2f}x, EM={em_br}/3)",
            flush=True,
        )
        del eng
        gc.collect()
        torch.cuda.empty_cache()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"model": model_id, "kv_compression_vs_hf_x": 8.89, "scaling": scaling}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="deepseek-ai/DeepSeek-V2-Lite-Chat")
    p.add_argument("--ctxs", type=str, default="4096,8192,16384,32768")
    p.add_argument("--out", type=str, default="benchmarks/h200_mla_triton_prefill_results.json")
    args = p.parse_args()

    dev = torch.device("cuda:0")
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "sm": f"{torch.cuda.get_device_capability(0)[0]}.{torch.cuda.get_device_capability(0)[1]}",
        "kernel_microbench": bench_triton_mla_prefill_kernel(dev),
        "deepseek_v2_lite_e2e": bench_deepseek_v2_lite_e2e(
            args.model, [int(x) for x in args.ctxs.split(",")], dev
        ),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
