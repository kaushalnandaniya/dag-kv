#!/usr/bin/env python3
"""Real-Weight Flagship End-to-End Benchmark (Hopper H200 / Blackwell RTX PRO 6000).

Evaluates real pretrained weights (`Qwen/Qwen2.5-3B-Instruct` and `Qwen/Qwen2.5-14B-Instruct`)
on high-VRAM accelerators across:
  1. Permuted Multi-Needle RULER scaling at 4K, 8K, 16K, and 32K tokens
     (Dense HF Prefill vs. DAG-KV in K8V4, Native FP8, and FP16, with 3/3 EM checks).
  2. Same-Order Prefix-Chain Bypass TTFT.
  3. Live IDE Single-Function Edit (`dag_kv/kernels/pytorch_fallbacks.py`).
  4. Static CUDA Graph Decode (B=1 tok/s vs. eager).
  5. Prompt-Lookup Speculative Decoding (tok/s, speedup, 100% lossless match).
  6. Batched Ragged Multi-Request Suffix Prefill (B=4 & B=8).
"""

import argparse
import gc
import json
from pathlib import Path
import time
from typing import List

import torch

# Guard against PyTorch 2.12+cu130 cuDNN SDPA frontend issues on non-standard shapes
if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)

from transformers import AutoModelForCausalLM, AutoTokenizer

from dag_kv import ASTDeltaCache, AutoDAGKVEngine
from dag_kv.kernels.triton_adjoint_prefill import _supports_native_fp8

ROOT = Path(__file__).resolve().parent.parent


def _get_turn_suffix(tok) -> str:
    sentinel = "<<<DAGKV_SPLIT>>>"
    try:
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True
        )
        if sentinel in rendered:
            return rendered.split(sentinel, 1)[1]
    except Exception:
        pass
    return "\nAnswer: "


def _make_ruler_chunks(target_tokens: int, num_chunks: int = 8) -> List[str]:
    """Builds `num_chunks` distinct haystack chunks totaling ~target_tokens with 2 passkeys."""
    unit = (
        "The regional meteorology report noted steady barometric pressure across coastal stations, "
        "moderate seasonal winds, and nominal tide gauge readings throughout the quarter. "
    )
    # ~24 tokens per unit
    reps_per_chunk = max(12, int((target_tokens / num_chunks) / 24))
    chunks = []
    for i in range(num_chunks):
        if i == 1:
            body = (
                f"Log Section A: {unit * 2}"
                "The PASSKEY_ALPHA value is 849201. "
                + unit * max(1, reps_per_chunk - 2)
            )
        elif i == 5:
            body = (
                f"Log Section B: {unit * 2}"
                "The PASSKEY_BETA value is 371654. "
                + unit * max(1, reps_per_chunk - 2)
            )
        else:
            body = f"Log Section {i}: {unit * reps_per_chunk}"
        chunks.append(body + "\n")
    return chunks


def bench_real_model(
    model_id: str,
    dev: torch.device,
    ruler_lengths: tuple = (4096, 8192, 16384, 32768),
    quants: tuple = ("k8v4", "fp8", "none"),
) -> dict:
    print(f"\n=== Real Model Evaluation: {model_id} ===", flush=True)
    res = {
        "model": model_id,
        "ruler_by_ctx": {},
        "ide_edit": {},
        "cuda_graph": {},
        "speculative": {},
        "batched_prefill": {},
    }

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map=str(dev)
    ).eval()

    turn_suffix = _get_turn_suffix(tok)
    q_str = "\nQuestion: What are the exact 6-digit values of PASSKEY_ALPHA and PASSKEY_BETA? Answer concisely." + turn_suffix
    q_ids = tok.encode(q_str, add_special_tokens=False)

    base_order = [0, 1, 2, 3, 4, 5, 6, 7]
    perm_orders = [
        [7, 6, 5, 4, 3, 2, 1, 0],
        [5, 2, 7, 1, 0, 6, 3, 4],
        [2, 1, 4, 0, 7, 5, 3, 6],
    ]

    # 1. Permuted Multi-Needle RULER across 4K, 8K, 16K, 32K
    for ctx_target in ruler_lengths:
        doc_texts = _make_ruler_chunks(ctx_target, num_chunks=8)
        full_prompt = "".join(doc_texts[i] for i in perm_orders[0]) + q_str
        full_ids = tok.encode(full_prompt, return_tensors="pt").to(dev)
        actual_ctx = int(full_ids.shape[1])

        # Dense HuggingFace prefill TTFT (exact oracle)
        with torch.inference_mode():
            _ = model(input_ids=full_ids, use_cache=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            dense_iters = 3 if actual_ctx <= 16384 else 2
            for _ in range(dense_iters):
                _ = model(input_ids=full_ids, use_cache=True)
            torch.cuda.synchronize()
            dense_ttft_ms = (time.perf_counter() - t0) * 1000.0 / dense_iters

        ctx_entry = {
            "actual_tokens": actual_ctx,
            "dense_hf_ttft_ms": round(dense_ttft_ms, 2),
            "dag_kv": {},
        }

        max_blks = max(1024, (actual_ctx // 16) + 1024)
        for qmode in quants:
            if qmode == "fp8" and not _supports_native_fp8(dev):
                continue
            q_eng = AutoDAGKVEngine.from_model(
                model, tok, device=str(dev), dtype=torch.float16,
                quantization=qmode, max_num_blocks=max_blks, block_size=16,
                bridge_top_k=0.04, bridge_strategy="lse_hybrid",
            )
            c_objs = [q_eng.prefill_canonical_chunk(t) for t in doc_texts]

            # Warmup once on base_order (populates Bypass) AND once on a permuted order (compiles Triton GQA prefill)
            wt, wtoks = q_eng.assemble_prompt_dag([c_objs[i] for i in base_order], seq_id="warm0")
            _, _ = q_eng.repair_and_prefill_suffix(wt, [c_objs[i] for i in base_order], q_ids, start_pos=len(wtoks))
            q_eng.block_manager.free_sequence(wt)
            wt2, wtoks2 = q_eng.assemble_prompt_dag([c_objs[i] for i in perm_orders[0]], seq_id="warm1")
            _, _ = q_eng.repair_and_prefill_suffix(wt2, [c_objs[i] for i in perm_orders[0]], q_ids, start_pos=len(wtoks2))
            q_eng.block_manager.free_sequence(wt2)
            torch.cuda.synchronize()

            # Same-order prefix bypass TTFT (repeat base_order with tiny suffix change)
            so_ids = tok.encode("\n[SameOrderControl] " + q_str, add_special_tokens=False)
            so_times = []
            for r_i in range(3):
                tbl_s, tok_s = q_eng.assemble_prompt_dag([c_objs[i] for i in base_order], seq_id=f"so_{r_i}")
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _, _ = q_eng.repair_and_prefill_suffix(tbl_s, [c_objs[i] for i in base_order], so_ids, start_pos=len(tok_s))
                torch.cuda.synchronize()
                so_times.append((time.perf_counter() - t0) * 1000.0)
                q_eng.block_manager.free_sequence(tbl_s)
            same_order_ms = sum(so_times) / len(so_times)

            # Permuted RULER TTFT + Exact Match across 3 strictly permuted orders
            perm_ttfts = []
            em_hits = 0
            for p_idx, perm in enumerate(perm_orders):
                ordered = [c_objs[i] for i in perm]
                tbl, toks = q_eng.assemble_prompt_dag(ordered, seq_id=f"p_{ctx_target}_{qmode}_{p_idx}")
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                logits, _ = q_eng.repair_and_prefill_suffix(tbl, ordered, q_ids, start_pos=len(toks))
                torch.cuda.synchronize()
                perm_ttfts.append((time.perf_counter() - t0) * 1000.0)

                gen_ids = [int(torch.argmax(logits, dim=-1).item())]
                cur_pos = len(toks) + len(q_ids)
                for _ in range(47):
                    l2 = q_eng.append_and_decode(tbl, gen_ids[-1], cur_pos)
                    nxt = int(torch.argmax(l2, dim=-1).item())
                    gen_ids.append(nxt)
                    cur_pos += 1
                    if nxt == tok.eos_token_id:
                        break
                q_eng.block_manager.free_sequence(tbl)
                ans_txt = tok.decode(gen_ids, skip_special_tokens=True)
                if "849201" in ans_txt and "371654" in ans_txt:
                    em_hits += 1

            mean_perm_ms = sum(perm_ttfts) / len(perm_ttfts)
            ctx_entry["dag_kv"][qmode] = {
                "same_order_bypass_ms": round(same_order_ms, 2),
                "permuted_ttft_ms": round(mean_perm_ms, 2),
                "speedup_vs_dense_x": round(dense_ttft_ms / mean_perm_ms, 2),
                "em": f"{em_hits}/{len(perm_orders)}",
            }
            del q_eng, c_objs
            torch.cuda.empty_cache()

        res["ruler_by_ctx"][str(ctx_target)] = ctx_entry
        print(f"  [RULER {model_id} ctx={actual_ctx}] dense={dense_ttft_ms:.1f}ms | {ctx_entry['dag_kv']}", flush=True)

    # Create a clean K8V4 engine for IDE edit, CUDA Graph, Speculative, and Batched Ragged Prefill
    eng = AutoDAGKVEngine.from_model(
        model, tok, device=str(dev), dtype=torch.float16,
        quantization="k8v4", max_num_blocks=2048, block_size=16,
        bridge_top_k=0.04, bridge_strategy="lse_hybrid",
    )

    # 2. Live IDE Single-Function Edit (pytorch_fallbacks.py)
    src_path = ROOT / "dag_kv" / "kernels" / "pytorch_fallbacks.py"
    src_v1 = src_path.read_text(encoding="utf-8")
    src_v2 = src_v1.replace("if delta == 0:\n        return q_vec", "if delta == 0:\n        return q_vec.clone()", 1)
    assert src_v2 != src_v1, "IDE edit pattern not found"
    ide_q_str = "\nQuestion: What does _apply_adjoint_with_inv_freq return when delta == 0?\nAnswer:" + turn_suffix
    ide_q_ids = tok.encode(ide_q_str, add_special_tokens=False)

    full_v2_ids = tok.encode(src_v2 + ide_q_str, return_tensors="pt").to(dev)
    with torch.inference_mode():
        _ = model(input_ids=full_v2_ids, use_cache=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            _ = model(input_ids=full_v2_ids, use_cache=True)
        torch.cuda.synchronize()
        dense_ide_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

    ast_cache = ASTDeltaCache(auto_invalidate_stale=True)
    _, _ = ast_cache.sync_file("pytorch_fallbacks.py", src_v1, eng)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    c_v2, st_v2 = ast_cache.sync_file("pytorch_fallbacks.py", src_v2, eng)
    tbl_ide, tok_ide = eng.assemble_prompt_dag(c_v2, seq_id="ide_v2")
    _, _ = eng.repair_and_prefill_suffix(tbl_ide, c_v2, ide_q_ids, start_pos=len(tok_ide))
    torch.cuda.synchronize()
    dag_ide_ms = (time.perf_counter() - t0) * 1000.0
    eng.block_manager.free_sequence(tbl_ide)
    res["ide_edit"] = {
        "file_tokens": int(full_v2_ids.shape[1]),
        "dense_ttft_ms": round(dense_ide_ms, 2),
        "dag_kv_ast_ttft_ms": round(dag_ide_ms, 2),
        "speedup_vs_dense_x": round(dense_ide_ms / dag_ide_ms, 2),
        "ast_token_reuse_pct": round(st_v2.token_reuse_pct, 1),
    }
    print(f"  [IDE Edit {model_id}] {res['ide_edit']}", flush=True)

    # 3. Prompt-Lookup Speculative Decoding (48 tokens, lossless verification before CUDA graph padding)
    spec_doc = (
        "DAG-KV stores canonical KV blocks immutably in paged GPU HBM and applies Query-Side Adjoint RoPE "
        "R(-Delta_b) in SRAM registers during attention. K8V4 combines INT8 keys with Group-32 INT4 values "
        "for 2.53x memory compression. Prompt-Lookup Speculative Decoding verifies draft n-grams in a single "
        "batched adjoint prefill pass with exact Copy-on-Write tail rollback.\n"
    )
    c_spec = eng.prefill_canonical_chunk(spec_doc)
    spec_q = (
        "\nRepeat the exact technical description of DAG-KV, K8V4, and Prompt-Lookup Speculative Decoding verbatim:"
        + turn_suffix
    )
    _ = eng.generate([c_spec], prompt_suffix=spec_q, max_new_tokens=8, temperature=0.0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    std_ids, _ = eng.generate([c_spec], prompt_suffix=spec_q, max_new_tokens=48, temperature=0.0)
    torch.cuda.synchronize()
    std_ms = (time.perf_counter() - t0) * 1000.0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    spec_out = eng.generate_speculative([c_spec], prompt_suffix=spec_q, max_new_tokens=48, draft_k=5)
    torch.cuda.synchronize()
    spec_ms = (time.perf_counter() - t0) * 1000.0

    res["speculative"] = {
        "std_ms": round(std_ms, 2),
        "spec_ms": round(spec_ms, 2),
        "speedup_x": round(std_ms / spec_ms, 2),
        "spec_tok_per_sec": round(spec_out["tokens_per_sec"], 1),
        "accepted_draft_tokens": spec_out["accepted_draft_tokens"],
        "draft_proposals": spec_out["draft_proposals"],
        "mean_tokens_per_step": round(spec_out["mean_tokens_per_step"], 2),
        "lossless_token_match": (spec_out["tokens"] == std_ids),
    }
    print(f"  [Speculative {model_id}] {res['speculative']}", flush=True)

    # 4. Static CUDA Graph Decode (B=1 K8V4 vs Eager)
    cg_chunks = [eng.prefill_canonical_chunk(t) for t in _make_ruler_chunks(2048, num_chunks=4)]
    tbl_e, tok_e = eng.assemble_prompt_dag(cg_chunks, seq_id="cg_eager")
    _, _ = eng.repair_and_prefill_suffix(tbl_e, cg_chunks, q_ids, start_pos=len(tok_e))
    cur = len(tok_e) + len(q_ids)
    for _ in range(3):
        _ = eng.append_and_decode(tbl_e, 42, cur)
        cur += 1
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(32):
        _ = eng.append_and_decode(tbl_e, 42, cur)
        cur += 1
    torch.cuda.synchronize()
    eager_ms = (time.perf_counter() - t0) * 1000.0 / 32.0
    eng.block_manager.free_sequence(tbl_e)

    eng.enable_cuda_graph_decode(batch_sizes=(1,), max_blocks_cap=256)
    tbl_g, tok_g = eng.assemble_prompt_dag(cg_chunks, seq_id="cg_graph")
    _, _ = eng.repair_and_prefill_suffix(tbl_g, cg_chunks, q_ids, start_pos=len(tok_g))
    cur = len(tok_g) + len(q_ids)
    for _ in range(3):
        _ = eng.append_and_decode(tbl_g, 42, cur)
        cur += 1
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(32):
        _ = eng.append_and_decode(tbl_g, 42, cur)
        cur += 1
    torch.cuda.synchronize()
    cg_ms = (time.perf_counter() - t0) * 1000.0 / 32.0
    eng.block_manager.free_sequence(tbl_g)
    res["cuda_graph"] = {
        "eager_ms_per_tok": round(eager_ms, 2),
        "eager_tok_per_sec": round(1000.0 / eager_ms, 1),
        "cuda_graph_ms_per_tok": round(cg_ms, 2),
        "cuda_graph_tok_per_sec": round(1000.0 / cg_ms, 1),
        "speedup_x": round(eager_ms / cg_ms, 2),
    }
    print(f"  [CUDA Graph {model_id}] {res['cuda_graph']}", flush=True)

    # 5. Batched Ragged Multi-Request Prefill (B=4 & B=8)
    for bsz in (4, 8):
        suf_list = [
            tok.encode(
                f"\nRequest {i}: Summarize key metrics for PASSKEY_ALPHA and PASSKEY_BETA.",
                add_special_tokens=False,
            )
            for i in range(bsz)
        ]
        tbls_s = [eng.assemble_prompt_dag(cg_chunks, seq_id=f"ser_{bsz}_{i}") for i in range(bsz)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for (tb, tks), s_ids in zip(tbls_s, suf_list):
            eng.append_and_prefill_tokens(tb, s_ids, len(tks))
        torch.cuda.synchronize()
        ser_ms = (time.perf_counter() - t0) * 1000.0
        for tb, _ in tbls_s:
            eng.block_manager.free_sequence(tb)

        tbls_b = [eng.assemble_prompt_dag(cg_chunks, seq_id=f"bat_{bsz}_{i}") for i in range(bsz)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        eng.batched_append_and_prefill_tokens(
            [tb for tb, _ in tbls_b], suf_list, [len(tks) for _, tks in tbls_b],
        )
        torch.cuda.synchronize()
        bat_ms = (time.perf_counter() - t0) * 1000.0
        for tb, _ in tbls_b:
            eng.block_manager.free_sequence(tb)
        res["batched_prefill"][f"B={bsz}"] = {
            "serial_ms": round(ser_ms, 2),
            "batched_ms": round(bat_ms, 2),
            "speedup_x": round(ser_ms / bat_ms, 2),
        }
    print(f"  [Batched Ragged {model_id}] {res['batched_prefill']}", flush=True)

    del eng, model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--models", type=str, default="Qwen/Qwen2.5-3B-Instruct,Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--ruler-lengths", type=str, default="4096,8192,16384,32768")
    args = parser.parse_args()

    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    print(f"=== Real-Weight E2E Flagship Suite on {gpu_name} (sm_{cc[0]}{cc[1]}, {vram_gb} GB) ===", flush=True)

    r_lens = tuple(int(x.strip()) for x in args.ruler_lengths.split(",") if x.strip())
    results = {
        "gpu": gpu_name,
        "compute_capability": f"sm_{cc[0]}{cc[1]}",
        "vram_gb": vram_gb,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "models": {},
    }
    for m_id in [m.strip() for m in args.models.split(",") if m.strip()]:
        results["models"][m_id] = bench_real_model(m_id, dev, ruler_lengths=r_lens)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved E2E flagship results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
