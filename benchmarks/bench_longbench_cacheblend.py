#!/usr/bin/env python3
"""Standardized Large-N LongBench Evaluation: Dense Oracle vs. Isolated Concat vs. CacheBlend (HKVD) vs. DAG-KV.

Evaluates real LongBench multi-document QA & code completion datasets:
  - HotpotQA (`hotpotqa.jsonl`, multi-hop Wikipedia QA, F1)
  - 2WikiMultihopQA (`2wikimqa.jsonl`, multi-hop QA, F1)
  - MuSiQue (`musique.jsonl`, 2-4 hop compositional QA, F1)
  - RepoBench-P (`repobench-p.jsonl`, cross-file repository code completion, Edit-Sim)

Splits each LongBench context into document/file chunks, permutes chunk order on
multi-document QA tasks (or preserves realistic cross-file repository structure on
RepoBench-P), and evaluates 4 methods on identical real samples:
  1. Dense HF Oracle (full O(N^2) prefill, 100% compute)
  2. Isolated Chunk Concatenation (0% bridge repair — shows cross-chunk loss)
  3. CacheBlend-style HKVD Recompute Baseline (Layer-1 KV-deviation top-15% recompute)
  4. DAG-KV (Exact Layer-1 Q_1 RoPE-aware LSE + Submodular Pyramid 4.0% -> 1.5%, K8V4 / FP8)

Saves complete per-task F1 / Edit-Sim / TTFT / speedup JSON to `--out`.
"""

import argparse
from collections import Counter
import difflib
import json
from pathlib import Path
import re
import string
import time
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dag_kv.models.auto_engine import AutoDAGKVEngine

# PyTorch 2.12+cu130 stability guard on Hopper/Blackwell
if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)


# --- Official LongBench Metrics (THUDM/LongBench metrics.py) ---

def _normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def qa_f1_score(prediction: str, ground_truths: List[str]) -> float:
    pred = prediction.strip().split("\n")[0]
    pred_toks = _normalize_answer(pred).split()
    if not pred_toks:
        return 0.0
    best = 0.0
    for gt in ground_truths:
        gt_toks = _normalize_answer(gt).split()
        if not gt_toks:
            continue
        common = Counter(pred_toks) & Counter(gt_toks)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        prec = num_same / len(pred_toks)
        rec = num_same / len(gt_toks)
        f1 = 2 * prec * rec / (prec + rec)
        best = max(best, f1)
    return best * 100.0


def code_sim_score(prediction: str, ground_truths: List[str]) -> float:
    all_lines = prediction.lstrip("\n").split("\n")
    pred_line = ""
    for line in all_lines:
        if ("`" not in line) and ("#" not in line) and ("//" not in line) and line.strip():
            pred_line = line.strip()
            break
    if not pred_line and all_lines:
        pred_line = all_lines[0].strip()
    best = 0.0
    for gt in ground_truths:
        ratio = difflib.SequenceMatcher(None, pred_line, gt.strip()).ratio()
        best = max(best, ratio)
    return best * 100.0


def split_longbench_chunks(context: str, task: str, tokenizer, max_ctx_tokens: int = 8192) -> List[str]:
    """Splits a LongBench sample into natural passages/files capped cleanly at `max_ctx_tokens`."""
    if task == "repobench-p":
        parts = re.split(r"(?=\n# Path:|\n// Path:|\n\n# |\nclass |\ndef )", context)
    else:
        parts = re.split(r"(?=Passage \d+:)", context)
    parts = [p.strip() for p in parts if p and len(p.strip()) > 32]
    if len(parts) < 3:
        # Paragraph fallback
        raw_p = [p.strip() for p in context.split("\n\n") if len(p.strip()) > 32]
        if len(raw_p) >= 3:
            # Group into ~6 balanced chunks
            step = max(1, len(raw_p) // 6)
            parts = ["\n\n".join(raw_p[i : i + step]) for i in range(0, len(raw_p), step)]
        else:
            step = max(256, len(context) // 6)
            parts = [context[i : i + step] for i in range(0, len(context), step)]

    # Cap total token count so all baselines fit cleanly and fast
    kept: List[str] = []
    tok_sum = 0
    for p in parts:
        ids = tokenizer.encode(p, add_special_tokens=False)
        if len(ids) < 16:
            continue
        if tok_sum + len(ids) > max_ctx_tokens:
            rem = max_ctx_tokens - tok_sum
            if rem >= 128:
                kept.append(tokenizer.decode(ids[:rem], skip_special_tokens=True))
                tok_sum += rem
            break
        kept.append(p)
        tok_sum += len(ids)
    # Merge if too many tiny chunks (>10) so per-chunk amortizes realistically
    while len(kept) > 10:
        merged = []
        for i in range(0, len(kept), 2):
            if i + 1 < len(kept):
                merged.append(kept[i] + "\n\n" + kept[i + 1])
            else:
                merged.append(kept[i])
        kept = merged
    return kept


def build_suffix(task: str, question: str) -> str:
    if task == "repobench-p":
        return f"\n{question}\n# Complete the next single line of code only:\n"
    return f"\n\nAnswer the question concisely based only on the passages above. Give only the short answer with no explanation.\nQuestion: {question}\nAnswer:"


def run_dense_hf(model, tokenizer, full_text: str, max_new_tokens: int, device: str) -> Tuple[str, float]:
    ids = tokenizer(full_text, return_tensors="pt").input_ids.to(device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
        pkv = out.past_key_values
        next_tok = int(torch.argmax(out.logits[0, -1]).item())
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    gen = [next_tok]
    eos = tokenizer.eos_token_id
    with torch.no_grad():
        for _ in range(max_new_tokens - 1):
            if eos is not None and next_tok == eos:
                break
            out = model(input_ids=torch.tensor([[next_tok]], device=device), past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            next_tok = int(torch.argmax(out.logits[0, -1]).item())
            gen.append(next_tok)
    return tokenizer.decode(gen, skip_special_tokens=True), ttft_ms


def run_dagkv_mode(
    engine,
    tokenizer,
    ordered_chunks: List[Any],
    suffix: str,
    max_new_tokens: int,
    repair_ratio: float,
    strategy: str = "lse_hybrid",
    pyramid_schedule: Any = None,
    query_guided: bool = True,
    seq_id: str = "req",
) -> Tuple[str, float]:
    """Runs DAG-KV in Isolated (0%), CacheBlend-style HKVD (15% greedy top-k), or DAG-KV Submodular Pyramid (4%->1.5%)."""
    engine.bridge_top_k = float(repair_ratio)
    engine.bridge_strategy = strategy
    engine.pyramid_schedule = pyramid_schedule
    engine.enable_query_guided_bridge = bool(query_guided)
    engine.enable_prefix_bypass = False

    q_ids = tokenizer.encode(suffix, add_special_tokens=False)
    if not q_ids:
        q_ids = [tokenizer.eos_token_id or 0]

    tbl, toks = engine.assemble_prompt_dag(ordered_chunks, seq_id=seq_id)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if repair_ratio <= 0.0:
        logits = engine.append_and_prefill_tokens(tbl, q_ids, start_pos=len(toks))
    else:
        logits, _ = engine.repair_and_prefill_suffix(tbl, ordered_chunks, q_ids, start_pos=len(toks))
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    gen_ids = [int(torch.argmax(logits, dim=-1).item())]
    cur_pos = len(toks) + len(q_ids)
    eos = tokenizer.eos_token_id
    for _ in range(max_new_tokens - 1):
        if eos is not None and gen_ids[-1] == eos:
            break
        l2 = engine.append_and_decode(tbl, gen_ids[-1], cur_pos)
        nxt = int(torch.argmax(l2, dim=-1).item())
        gen_ids.append(nxt)
        cur_pos += 1

    engine.block_manager.free_sequence(tbl)
    return tokenizer.decode(gen_ids, skip_special_tokens=True), ttft_ms


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--data-dir", type=str, default="data/longbench")
    p.add_argument("--tasks", type=str, default="hotpotqa,2wikimqa,musique,repobench-p")
    p.add_argument("--samples-per-task", type=int, default=40)
    p.add_argument("--max-ctx-tokens", type=int, default=6144)
    p.add_argument("--quant", type=str, default="k8v4")
    p.add_argument("--out", type=str, default="benchmarks/h200_longbench_cacheblend_results.json")
    args = p.parse_args()

    device = "cuda:0"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[LongBench] GPU={gpu_name} model={args.model} quant={args.quant} N={args.samples_per_task}/task")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map=device)
    model.eval()

    engine = AutoDAGKVEngine.from_model(
        model=model,
        tokenizer=tokenizer,
        block_size=16,
        max_num_blocks=8192,
        quantization=args.quant,
        device=device,
        dtype=torch.float16,
    )

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    results: Dict[str, Any] = {
        "gpu": gpu_name,
        "model": args.model,
        "quantization": args.quant,
        "samples_per_task": args.samples_per_task,
        "max_ctx_tokens": args.max_ctx_tokens,
        "tasks": {},
    }

    for task in tasks:
        fpath = Path(args.data_dir) / f"{task}.jsonl"
        if not fpath.exists():
            print(f"[WARN] Missing {fpath}, skipping")
            continue
        rows = [json.loads(line) for line in fpath.read_text(encoding="utf-8").splitlines() if line.strip()]
        # Pick deterministic medium-to-long samples (<=12K chars so we get rich multi-doc prompts)
        selected = rows[: args.samples_per_task]
        metric_fn = code_sim_score if task == "repobench-p" else qa_f1_score
        max_gen = 24 if task != "repobench-p" else 32

        scores = {"dense_oracle": [], "isolated_0pct": [], "cacheblend_hkvd_15pct": [], "dagkv_submod_4pct": []}
        ttfts = {"dense_oracle": [], "isolated_0pct": [], "cacheblend_hkvd_15pct": [], "dagkv_submod_4pct": []}
        ctx_lens = []

        for idx, row in enumerate(selected):
            chunks = split_longbench_chunks(row["context"], task, tokenizer, max_ctx_tokens=args.max_ctx_tokens)
            if len(chunks) < 2:
                continue
            # Permute chunks on multi-doc QA tasks so prefix caching gets 0% hit!
            order = list(range(len(chunks)))
            if task != "repobench-p" and len(order) >= 3:
                order = order[len(order) // 2 :] + order[: len(order) // 2]

            # Prefill canonical chunks cleanly
            c_objs = [engine.prefill_canonical_chunk(txt) for txt in chunks]
            perm_objs = [c_objs[i] for i in order]
            perm_text = "".join(chunks[i] for i in order)
            suffix = build_suffix(task, row["input"])
            full_prompt = perm_text + suffix
            ctx_lens.append(len(tokenizer.encode(full_prompt, add_special_tokens=False)))
            answers = row["answers"] if isinstance(row["answers"], list) else [str(row["answers"])]

            # 1. Dense HF Oracle
            pred_dense, t_dense = run_dense_hf(model, tokenizer, full_prompt, max_gen, device)
            # 2. Isolated Concat (0% repair)
            pred_iso, t_iso = run_dagkv_mode(
                engine, tokenizer, perm_objs, suffix, max_gen,
                repair_ratio=0.0, strategy="topk", pyramid_schedule=None, query_guided=False, seq_id=f"{task}_{idx}_iso",
            )
            # 3. CacheBlend-style HKVD Recompute Baseline (15% greedy top-k, flat across layers)
            pred_cb, t_cb = run_dagkv_mode(
                engine, tokenizer, perm_objs, suffix, max_gen,
                repair_ratio=0.15, strategy="topk", pyramid_schedule=None, query_guided=False, seq_id=f"{task}_{idx}_cb",
            )
            # 4. DAG-KV (4% -> 1.5% Submodular Pyramid + Query-Guided LSE)
            mid_l = engine.num_layers // 2
            pred_dag, t_dag = run_dagkv_mode(
                engine, tokenizer, perm_objs, suffix, max_gen,
                repair_ratio=0.04, strategy="lse_hybrid",
                pyramid_schedule=[(0, 0.04), (mid_l, 0.015)], query_guided=True, seq_id=f"{task}_{idx}_dag",
            )

            # Release canonical chunks for this sample so VRAM stays flat across all samples
            for c in c_objs:
                engine.invalidate_chunk(c.chunk_id)
            engine.clear_prefix_cache()

            scores["dense_oracle"].append(metric_fn(pred_dense, answers))
            scores["isolated_0pct"].append(metric_fn(pred_iso, answers))
            scores["cacheblend_hkvd_15pct"].append(metric_fn(pred_cb, answers))
            scores["dagkv_submod_4pct"].append(metric_fn(pred_dag, answers))

            ttfts["dense_oracle"].append(t_dense)
            ttfts["isolated_0pct"].append(t_iso)
            ttfts["cacheblend_hkvd_15pct"].append(t_cb)
            ttfts["dagkv_submod_4pct"].append(t_dag)

            if (idx + 1) % 10 == 0 or (idx + 1) == len(selected):
                print(
                    f"  [{task} {idx+1}/{len(selected)}] "
                    f"Oracle={sum(scores['dense_oracle'])/len(scores['dense_oracle']):.1f} | "
                    f"Iso0%={sum(scores['isolated_0pct'])/len(scores['isolated_0pct']):.1f} | "
                    f"CB-15%={sum(scores['cacheblend_hkvd_15pct'])/len(scores['cacheblend_hkvd_15pct']):.1f} ({sum(ttfts['cacheblend_hkvd_15pct'])/len(ttfts['cacheblend_hkvd_15pct']):.1f}ms) | "
                    f"DAG-KV-4%={sum(scores['dagkv_submod_4pct'])/len(scores['dagkv_submod_4pct']):.1f} ({sum(ttfts['dagkv_submod_4pct'])/len(ttfts['dagkv_submod_4pct']):.1f}ms)"
                )

        n_eval = len(ctx_lens)
        avg = lambda xs: round(sum(xs) / max(len(xs), 1), 2)
        t_dense_avg = avg(ttfts["dense_oracle"])
        t_cb_avg = avg(ttfts["cacheblend_hkvd_15pct"])
        t_dag_avg = avg(ttfts["dagkv_submod_4pct"])
        results["tasks"][task] = {
            "num_samples": n_eval,
            "avg_tokens": avg(ctx_lens),
            "metric": "edit_sim" if task == "repobench-p" else "f1",
            "scores": {k: avg(v) for k, v in scores.items()},
            "ttft_ms": {k: avg(v) for k, v in ttfts.items()},
            "speedup_dagkv_vs_dense": round(t_dense_avg / max(t_dag_avg, 1e-6), 2),
            "speedup_dagkv_vs_cacheblend15": round(t_cb_avg / max(t_dag_avg, 1e-6), 2),
        }

    # Macro averages across all tasks
    all_t = list(results["tasks"].values())
    if all_t:
        results["macro_avg"] = {
            "total_samples": sum(x["num_samples"] for x in all_t),
            "scores": {
                k: round(sum(x["scores"][k] for x in all_t) / len(all_t), 2)
                for k in ("dense_oracle", "isolated_0pct", "cacheblend_hkvd_15pct", "dagkv_submod_4pct")
            },
            "ttft_ms": {
                k: round(sum(x["ttft_ms"][k] for x in all_t) / len(all_t), 2)
                for k in ("dense_oracle", "isolated_0pct", "cacheblend_hkvd_15pct", "dagkv_submod_4pct")
            },
        }
        results["macro_avg"]["speedup_dagkv_vs_dense"] = round(
            results["macro_avg"]["ttft_ms"]["dense_oracle"] / max(results["macro_avg"]["ttft_ms"]["dagkv_submod_4pct"], 1e-6), 2
        )
        results["macro_avg"]["speedup_dagkv_vs_cacheblend15"] = round(
            results["macro_avg"]["ttft_ms"]["cacheblend_hkvd_15pct"] / max(results["macro_avg"]["ttft_ms"]["dagkv_submod_4pct"], 1e-6), 2
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== LONGBENCH + CACHEBLEND SUMMARY ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
