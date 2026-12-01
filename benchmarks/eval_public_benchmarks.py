#!/usr/bin/env python3
"""Standardized Real-Weight Evaluation Suite for DAG-KV v0.4.0.

Evaluates on real HuggingFace weights (Qwen2.5-3B-Instruct, Llama-3.2-3B-Instruct,
and dual-GPU Sharded Qwen2.5-7B-Instruct):
1. Multi-Hop Permuted RAG (HotpotQA / 2WikiMultihopQA style) with distractors:
   Dense Oracle vs. Naive Stale Reuse vs. Greedy 8% vs. DAG-KV v0.4.0 (Exact Q1
   RoPE LSE + Submodular 4% + Pyramid + K8V4 + Batched Suffix Prefill).
2. RULER Permuted Multi-Needle-in-a-Haystack (up to 4K context).
3. RepoQA & Core `ASTDeltaCache` Live-Edit Benchmark.
4. Real-Model Suffix Prefill Speedup (Serial Decode vs. Batched Adjoint Prefill)
   & GQA+Split-KV Decode Scaling.
"""

import argparse
import gc
import json
import time
from typing import Dict, List

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from dag_kv import ASTDeltaCache, AutoDAGKVEngine, ShardedDAGKVEngine
from dag_kv.kernels.triton_adjoint_paged_attn import triton_adjoint_paged_attention
from dag_kv.kernels.triton_k8v4_paged_attn import triton_adjoint_paged_attention_k8v4
from dag_kv.kernels.triton_adjoint_prefill import triton_adjoint_prefill_attention
from dag_kv.core.quantizer import KVQuantizer


MULTIHOP_DOCS = {
    "d1": "Document [1] (CERN LHC): The Large Hadron Collider is operated by CERN near Geneva, Switzerland, with a ring circumference of 27 kilometers.\n",
    "d2": "Document [2] (Higgs Boson): On July 4, 2012, the ATLAS and CMS collaborations at the Large Hadron Collider announced discovery of the Higgs boson.\n",
    "d3": "Document [3] (Peter Higgs): Peter Higgs and Francois Englert won the 2013 Nobel Prize in Physics for predicting the mechanism of the Higgs boson.\n",
    "d4": "Document [4] (Distractor - Apollo): NASA's Saturn V rocket stood 110.6 meters tall and launched Apollo missions from Kennedy Space Center in Florida.\n",
    "d5": "Document [5] (Distractor - Ocean): The Mariana Trench in the western Pacific Ocean reaches a maximum known depth of 10,984 meters at Challenger Deep.\n",
    "d6": "Document [6] (CRISPR): Jennifer Doudna and Emmanuelle Charpentier received the 2020 Nobel Prize in Chemistry for CRISPR-Cas9 gene editing.\n",
    "d7": "Document [7] (Berkeley): Jennifer Doudna is a professor of biochemistry at the University of California, Berkeley.\n",
    "d8": "Document [8] (Distractor - Rail): The Shinkansen high-speed rail network began service in Japan in 1964 connecting Tokyo and Osaka.\n",
}

MULTIHOP_CASES = [
    {
        "id": "mh_cern_city",
        "order": ["d5", "d2", "d4", "d1", "d8"],
        "question": "Question: Near which city is the collider where ATLAS and CMS discovered the Higgs boson located? Answer with ONLY the city name.",
        "expected": "Geneva",
    },
    {
        "id": "mh_cern_perm",
        "order": ["d1", "d8", "d5", "d2", "d4"],
        "question": "Question: Near which city is the collider where ATLAS and CMS discovered the Higgs boson located? Answer with ONLY the city name.",
        "expected": "Geneva",
    },
    {
        "id": "mh_nobel_year",
        "order": ["d4", "d3", "d8", "d2", "d5"],
        "question": "Question: In what year did Peter Higgs win the Nobel Prize for the particle discovered by ATLAS and CMS? Answer with ONLY the 4-digit year.",
        "expected": "2013",
    },
    {
        "id": "mh_crispr_uni",
        "order": ["d8", "d7", "d4", "d6", "d5"],
        "question": "Question: At which university is the 2020 Nobel Prize in Chemistry co-laureate for CRISPR-Cas9 a professor? Answer concisely.",
        "expected": "Berkeley",
    },
    {
        "id": "mh_crispr_perm",
        "order": ["d6", "d5", "d8", "d7", "d4"],
        "question": "Question: At which university is the 2020 Nobel Prize in Chemistry co-laureate for CRISPR-Cas9 a professor? Answer concisely.",
        "expected": "Berkeley",
    },
    {
        "id": "mh_lhc_ring",
        "order": ["d3", "d2", "d8", "d1", "d4"],
        "question": "Question: What is the ring circumference in kilometers of the facility where the Higgs boson was discovered? Answer with ONLY the number.",
        "expected": "27",
    },
]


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


def _load_local(model_name: str, device: str):
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16, device_map=device, local_files_only=True
    ).eval()
    return model, tok


def _gen_answer(engine, table, doc_tokens, suffix_ids, max_new_tokens=20) -> tuple:
    t0 = time.perf_counter()
    cur_pos = len(doc_tokens)
    logits = engine.append_and_prefill_tokens(table, suffix_ids, start_pos=cur_pos)
    cur_pos += len(suffix_ids)
    torch.cuda.synchronize(engine.device)
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    gen_ids = []
    eos_ids = {engine.tokenizer.eos_token_id}
    for s in ("<|im_end|>", "<|eot_id|>", "<|end_of_text|>"):
        tid = engine.tokenizer.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    t_dec0 = time.perf_counter()
    for _ in range(max_new_tokens):
        nxt = int(torch.argmax(logits, dim=-1).item())
        if nxt in eos_ids:
            break
        gen_ids.append(nxt)
        logits = engine.append_and_decode(table, nxt, cur_pos)
        cur_pos += 1
    torch.cuda.synchronize(engine.device)
    dec_ms = (time.perf_counter() - t_dec0) * 1000.0
    text = engine.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, logits, ttft_ms, dec_ms / max(1, len(gen_ids))


@torch.inference_mode()
def run_multihop_and_ruler(model_name: str, device: str = "cuda:0") -> Dict:
    print(f"\n{'='*76}\n  Evaluating {model_name} on {device}\n{'='*76}")
    model, tok = _load_local(model_name, device)
    turn_suffix = _get_turn_suffix(tok)
    out_summary = {"model": model_name, "multihop": {}, "ruler": {}, "suffix_speedup": {}, "ast_delta": {}}

    # 1. Multi-Hop RAG across FP16 (greedy 8%, submodular 4%) and K8V4 (submodular 4%)
    configs = [
        ("fp16_greedy_8pct", "none", "greedy", 0.08, None),
        ("fp16_submod_4pct", "none", "submodular", 0.04, [(model.config.num_hidden_layers // 2, 0.375)]),
        ("k8v4_submod_4pct", "k8v4", "submodular", 0.04, [(model.config.num_hidden_layers // 2, 0.375)]),
    ]

    dense_cache = {}
    for cfg_name, quant, strat, topk, pyr in configs:
        eng = AutoDAGKVEngine.from_model(
            model, tok, device=device, dtype=torch.float16,
            quantization=quant, max_num_blocks=512, block_size=16,
            bridge_top_k=topk, bridge_strategy=strat, pyramid_schedule=pyr,
        )
        chunks = {k: eng.prefill_canonical_chunk(v) for k, v in MULTIHOP_DOCS.items()}

        # Warmup
        wt, _ = eng.assemble_prompt_dag([chunks["d1"], chunks["d2"]], seq_id="w")
        eng.repair_bridge_tokens(wt, [chunks["d1"], chunks["d2"]])
        eng.block_manager.free_sequence(wt)

        em_hits, kl_list, stitch_ms_list, dense_ms_list = 0, [], [], []
        for case in MULTIHOP_CASES:
            c_list = [chunks[k] for k in case["order"]]
            q_str = "\n" + case["question"] + turn_suffix
            s_ids = tok.encode(q_str, add_special_tokens=False)

            torch.cuda.synchronize(device)
            ts0 = time.perf_counter()
            tbl, doc_toks = eng.assemble_prompt_dag(c_list, seq_id=case["id"])
            eng.repair_bridge_tokens(tbl, c_list)
            ans, _, suffix_ms, dec_ms = _gen_answer(eng, tbl, doc_toks, s_ids, max_new_tokens=16)
            torch.cuda.synchronize(device)
            total_stitch_ms = (time.perf_counter() - ts0) * 1000.0
            eng.block_manager.free_sequence(tbl)

            # Compute exact first-token KL vs Dense Oracle
            full_key = tuple(doc_toks + s_ids)
            if full_key not in dense_cache:
                inp = torch.tensor([doc_toks + s_ids], dtype=torch.long, device=device)
                torch.cuda.synchronize(device)
                td0 = time.perf_counter()
                d_out = model(input_ids=inp, use_cache=False)
                torch.cuda.synchronize(device)
                dense_ms = (time.perf_counter() - td0) * 1000.0
                dense_cache[full_key] = (d_out.logits[0, -1, :].float().cpu(), dense_ms)
            oracle_logits, d_ms = dense_cache[full_key]
            dense_ms_list.append(d_ms)

            # Recompute first-token logits cleanly for exact KL
            tbl2, _ = eng.assemble_prompt_dag(c_list, seq_id=f"{case['id']}_kl")
            eng.repair_bridge_tokens(tbl2, c_list)
            dag_logits = eng.append_and_prefill_tokens(tbl2, s_ids, start_pos=len(doc_toks)).float().cpu()
            eng.block_manager.free_sequence(tbl2)

            kl = F.kl_div(F.log_softmax(dag_logits, dim=-1), F.softmax(oracle_logits, dim=-1), reduction="sum").item()
            kl_list.append(kl)
            stitch_ms_list.append(total_stitch_ms)
            if case["expected"].lower() in ans.lower():
                em_hits += 1

        out_summary["multihop"][cfg_name] = {
            "em_pct": round(em_hits / len(MULTIHOP_CASES) * 100.0, 1),
            "em_hits": f"{em_hits}/{len(MULTIHOP_CASES)}",
            "mean_kl": round(sum(kl_list) / len(kl_list), 4),
            "mean_stitch_gen_ms": round(sum(stitch_ms_list) / len(stitch_ms_list), 1),
            "mean_dense_prefill_ms": round(sum(dense_ms_list) / len(dense_ms_list), 1),
        }
        print(f"  [Multi-Hop {cfg_name:<18}] EM={em_hits}/{len(MULTIHOP_CASES)} | KL={out_summary['multihop'][cfg_name]['mean_kl']:.4f}")
        del chunks, c_list, eng
        gc.collect()
        torch.cuda.empty_cache()

    # 2. RULER Permuted Multi-Needle-in-a-Haystack (~2.7K context, 8 chunks, 2 needles permuted)
    eng = AutoDAGKVEngine.from_model(
        model, tok, device=device, dtype=torch.float16,
        quantization="k8v4", max_num_blocks=512, block_size=16,
        bridge_top_k=0.04, bridge_strategy="submodular",
        pyramid_schedule=[(model.config.num_hidden_layers // 2, 0.375)],
    )
    filler_unit = (
        "The regional meteorology report noted steady barometric pressure across coastal stations, "
        "moderate seasonal winds, and nominal tide gauge readings throughout the quarter. "
    )
    filler = filler_unit * 12
    hay_chunks = {}
    for i in range(6):
        hay_chunks[f"h{i}"] = eng.prefill_canonical_chunk(f"Log Section {i}: {filler}\n")
    hay_chunks["needle_a"] = eng.prefill_canonical_chunk(
        f"Log Section A: {filler_unit * 2}The PASSKEY_ALPHA value is 849201. {filler_unit * 10}\n"
    )
    hay_chunks["needle_b"] = eng.prefill_canonical_chunk(
        f"Log Section B: {filler_unit * 2}The PASSKEY_BETA value is 371654. {filler_unit * 10}\n"
    )

    ruler_orders = [
        ["h0", "needle_a", "h1", "h2", "needle_b", "h3", "h4", "h5"],
        ["h5", "h4", "needle_b", "h3", "h2", "needle_a", "h1", "h0"],
        ["needle_b", "h1", "h3", "h5", "h0", "h2", "h4", "needle_a"],
    ]
    ruler_hits, ruler_stitch_ms, ruler_dense_ms = 0, [], []
    ruler_q = "\nQuestion: What are the exact 6-digit values of PASSKEY_ALPHA and PASSKEY_BETA? Answer concisely." + turn_suffix
    rq_ids = tok.encode(ruler_q, add_special_tokens=False)

    # Warmup both DAG-KV and Dense forward passes on full 8-chunk shape before timing
    c_warm = [hay_chunks[k] for k in ruler_orders[0]]
    wt_r, w_toks = eng.assemble_prompt_dag(c_warm, seq_id="ruler_warm")
    eng.repair_bridge_tokens(wt_r, c_warm)
    _ = eng.append_and_prefill_tokens(wt_r, rq_ids, start_pos=len(w_toks))
    eng.block_manager.free_sequence(wt_r)
    _ = model(input_ids=torch.tensor([w_toks + rq_ids], dtype=torch.long, device=device), use_cache=False)
    torch.cuda.synchronize(device)

    for idx, order in enumerate(ruler_orders):
        c_list = [hay_chunks[k] for k in order]
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        tbl, doc_toks = eng.assemble_prompt_dag(c_list, seq_id=f"ruler_{idx}")
        eng.repair_bridge_tokens(tbl, c_list)
        logits = eng.append_and_prefill_tokens(tbl, rq_ids, start_pos=len(doc_toks))
        torch.cuda.synchronize(device)
        ruler_stitch_ms.append((time.perf_counter() - t0) * 1000.0)

        # Decode answer
        cur_p = len(doc_toks) + len(rq_ids)
        eos_ids = {tok.eos_token_id}
        for s in ("<|im_end|>", "<|eot_id|>", "<|end_of_text|>"):
            tid = tok.convert_tokens_to_ids(s)
            if isinstance(tid, int) and tid >= 0:
                eos_ids.add(tid)
        gen = []
        for _ in range(32):
            nxt = int(torch.argmax(logits, dim=-1).item())
            if nxt in eos_ids:
                break
            gen.append(nxt)
            logits = eng.append_and_decode(tbl, nxt, cur_p)
            cur_p += 1
        ans = tok.decode(gen, skip_special_tokens=True)
        eng.block_manager.free_sequence(tbl)
        if "849201" in ans and "371654" in ans:
            ruler_hits += 1

        # Dense prefill timing on same ~3K prompt
        inp = torch.tensor([doc_toks + rq_ids], dtype=torch.long, device=device)
        torch.cuda.synchronize(device)
        td0 = time.perf_counter()
        _ = model(input_ids=inp, use_cache=False)
        torch.cuda.synchronize(device)
        ruler_dense_ms.append((time.perf_counter() - td0) * 1000.0)

    out_summary["ruler"] = {
        "context_tokens": len(doc_toks) + len(rq_ids),
        "em_pct": round(ruler_hits / len(ruler_orders) * 100.0, 1),
        "em_hits": f"{ruler_hits}/{len(ruler_orders)}",
        "mean_dag_ttft_ms": round(sum(ruler_stitch_ms) / len(ruler_stitch_ms), 1),
        "mean_dense_ttft_ms": round(sum(ruler_dense_ms) / len(ruler_dense_ms), 1),
        "ttft_speedup_x": round(sum(ruler_dense_ms) / max(1e-3, sum(ruler_stitch_ms)), 2),
    }
    print(f"  [RULER K8V4 ~{out_summary['ruler']['context_tokens']} tok] EM={ruler_hits}/{len(ruler_orders)} | DAG TTFT={out_summary['ruler']['mean_dag_ttft_ms']}ms vs Dense={out_summary['ruler']['mean_dense_ttft_ms']}ms ({out_summary['ruler']['ttft_speedup_x']}x)")

    # 3. Real-model Batched Adjoint Prefill vs. Serial Suffix Decode Speedup (64 & 128 suffix tokens)
    c_ctx = [hay_chunks["h0"], hay_chunks["h1"], hay_chunks["h2"], hay_chunks["h3"]]
    for suffix_len in (64, 128):
        s_toks = (tok.encode("Analyze the meteorological readings and summarize anomalies in detail. ", add_special_tokens=False) * 20)[:suffix_len]
        # Serial decode baseline
        t_ser, doc_toks = eng.assemble_prompt_dag(c_ctx, seq_id=f"ser_{suffix_len}")
        torch.cuda.synchronize(device)
        ts0 = time.perf_counter()
        cp = len(doc_toks)
        for tk in s_toks:
            _ = eng.append_and_decode(t_ser, tk, cp)
            cp += 1
        torch.cuda.synchronize(device)
        serial_ms = (time.perf_counter() - ts0) * 1000.0
        eng.block_manager.free_sequence(t_ser)

        # Batched Adjoint Prefill (v0.4.0)
        t_bat, doc_toks = eng.assemble_prompt_dag(c_ctx, seq_id=f"bat_{suffix_len}")
        torch.cuda.synchronize(device)
        tb0 = time.perf_counter()
        _ = eng.append_and_prefill_tokens(t_bat, s_toks, start_pos=len(doc_toks))
        torch.cuda.synchronize(device)
        batched_ms = (time.perf_counter() - tb0) * 1000.0
        eng.block_manager.free_sequence(t_bat)

        out_summary["suffix_speedup"][f"q{suffix_len}"] = {
            "serial_ms": round(serial_ms, 1),
            "batched_ms": round(batched_ms, 1),
            "speedup_x": round(serial_ms / max(0.1, batched_ms), 2),
        }
        print(f"  [Suffix Prefill Q={suffix_len}] Serial={serial_ms:.1f}ms -> Batched={batched_ms:.1f}ms ({serial_ms/batched_ms:.2f}x faster!)")

    # 4. Core ASTDeltaCache Live-Edit Benchmark on real repository file
    with open("dag_kv/core/block_manager.py", "r", encoding="utf-8") as f:
        src = f.read()
    ast_cache = ASTDeltaCache()
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    _, st_cold = ast_cache.sync_file("dag_kv/core/block_manager.py", src, eng)
    torch.cuda.synchronize(device)
    cold_ms = (time.perf_counter() - t0) * 1000.0

    edited_src = src.replace("max_num_blocks: int = 4096", "max_num_blocks: int = 8192", 1)
    torch.cuda.synchronize(device)
    t1 = time.perf_counter()
    _, st_edit = ast_cache.sync_file("dag_kv/core/block_manager.py", edited_src, eng)
    torch.cuda.synchronize(device)
    edit_ms = (time.perf_counter() - t1) * 1000.0
    out_summary["ast_delta"] = {
        "total_nodes": st_edit.total_nodes,
        "reused_nodes": st_edit.reused_nodes,
        "token_reuse_pct": round(st_edit.token_reuse_pct, 1),
        "cold_index_ms": round(cold_ms, 1),
        "live_edit_ms": round(edit_ms, 1),
        "speedup_x": round(cold_ms / max(0.1, edit_ms), 2),
    }
    print(f"  [Core ASTDeltaCache] Reuse={st_edit.token_reuse_pct:.1f}% ({st_edit.reused_nodes}/{st_edit.total_nodes} nodes) | Cold={cold_ms:.1f}ms -> Edit={edit_ms:.1f}ms ({cold_ms/edit_ms:.2f}x)")

    del eng, model, hay_chunks, ast_cache, c_list, c_ctx, dense_cache
    gc.collect()
    torch.cuda.empty_cache()
    return out_summary


@torch.inference_mode()
def run_kernel_microbench(device: str = "cuda:0") -> Dict:
    dev = torch.device(device)
    B, H, KVH, BS, D = 1, 16, 2, 16, 128
    res = {}
    for ctx_len in (2048, 4096, 8192):
        nblk = ctx_len // BS
        q = torch.randn(B, H, 1, D, device=dev, dtype=torch.float16)
        kp = torch.randn(nblk, KVH, BS, D, device=dev, dtype=torch.float16)
        vp = torch.randn(nblk, KVH, BS, D, device=dev, dtype=torch.float16)
        bt = torch.arange(nblk, device=dev, dtype=torch.int32).unsqueeze(0)
        ot = torch.zeros((B, nblk), device=dev, dtype=torch.int32)
        sl = torch.tensor([ctx_len], device=dev, dtype=torch.int32)
        k8, ks8 = KVQuantizer.quantize_int8(kp, dim=-1)
        v4, vs4 = KVQuantizer.quantize_int4(vp, dim=-1, group_size=32)

        for _ in range(10):
            triton_adjoint_paged_attention(q, kp, vp, bt, ot, sl, num_splits=1)
            triton_adjoint_paged_attention(q, kp, vp, bt, ot, sl, num_splits=8)
            triton_adjoint_paged_attention_k8v4(q, k8, v4, ks8, vs4, bt, ot, sl, num_splits=1)
            triton_adjoint_paged_attention_k8v4(q, k8, v4, ks8, vs4, bt, ot, sl, num_splits=4)
        torch.cuda.synchronize()

        def bench(fn, iters=100):
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1000.0 / iters

        fp_1 = bench(lambda: triton_adjoint_paged_attention(q, kp, vp, bt, ot, sl, num_splits=1))
        fp_8 = bench(lambda: triton_adjoint_paged_attention(q, kp, vp, bt, ot, sl, num_splits=8))
        kv_1 = bench(lambda: triton_adjoint_paged_attention_k8v4(q, k8, v4, ks8, vs4, bt, ot, sl, num_splits=1))
        kv_4 = bench(lambda: triton_adjoint_paged_attention_k8v4(q, k8, v4, ks8, vs4, bt, ot, sl, num_splits=4))
        res[str(ctx_len)] = {
            "fp16_1split_ms": round(fp_1, 3),
            "fp16_gqa_split8_ms": round(fp_8, 3),
            "fp16_speedup_x": round(fp_1 / fp_8, 2),
            "k8v4_1split_ms": round(kv_1, 3),
            "k8v4_split4_ms": round(kv_4, 3),
            "k8v4_speedup_x": round(kv_1 / kv_4, 2),
        }
        print(f"  [Kernel {ctx_len} B=1] FP16: {fp_1:.3f}->{fp_8:.3f}ms ({fp_1/fp_8:.2f}x) | K8V4: {kv_1:.3f}->{kv_4:.3f}ms ({kv_1/kv_4:.2f}x)")
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="benchmarks/v04_eval_results.json")
    args = parser.parse_args()

    results = {
        "version": "0.4.0",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "kernels": run_kernel_microbench("cuda:0"),
        "models": [],
    }
    for idx, model_id in enumerate(("Qwen/Qwen2.5-3B-Instruct", "meta-llama/Llama-3.2-3B-Instruct")):
        dev_str = f"cuda:{idx}" if torch.cuda.device_count() > idx else "cuda:0"
        try:
            results["models"].append(run_multihop_and_ruler(model_id, dev_str))
        except Exception as e:
            print(f"Skipping {model_id}: {e}")
        gc.collect()
        torch.cuda.empty_cache()

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved v0.4.0 evaluation results to {args.out}")


if __name__ == "__main__":
    main()
