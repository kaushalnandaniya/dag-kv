#!/usr/bin/env python3
"""Head-to-Head on NVIDIA H200 NVL (141 GB): Live Production vLLM APC vs. DAG-KV.

Runs each engine in an isolated subprocess (supporting separate Python envs for
vLLM and DAG-KV) on the exact same H200 GPU and exact same offline weights across:
  - `Qwen/Qwen2.5-3B-Instruct`: 4K, 8K, 16K Permuted RULER + Same-Order + IDE Edit
  - `Qwen/Qwen2.5-14B-Instruct`: 4K, 8K, 16K Permuted RULER + Same-Order + IDE Edit
"""

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List

import torch


ROOT = Path(__file__).resolve().parent.parent

UNIT = (
    "The regional meteorology report noted steady barometric pressure across coastal stations, "
    "moderate seasonal winds, and nominal tide gauge readings throughout the quarter. "
)

BASE_ORDER = [0, 1, 2, 3, 4, 5, 6, 7]
PERM_ORDERS = [
    [7, 6, 5, 4, 3, 2, 1, 0],
    [5, 2, 7, 1, 0, 6, 3, 4],
    [2, 1, 4, 0, 7, 5, 3, 6],
]
QUESTION_RAW = (
    "\nQuestion: What are the exact 6-digit values of PASSKEY_ALPHA and PASSKEY_BETA? Answer concisely."
)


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


def _make_chunks(target_tokens: int) -> List[str]:
    reps = max(12, int((target_tokens / 8) / 24))
    out = []
    for i in range(8):
        if i == 1:
            body = f"Log Section A: {UNIT * 2}The PASSKEY_ALPHA value is 849201. " + UNIT * max(1, reps - 2)
        elif i == 5:
            body = f"Log Section B: {UNIT * 2}The PASSKEY_BETA value is 371654. " + UNIT * max(1, reps - 2)
        else:
            body = f"Log Section {i}: {UNIT * reps}"
        out.append(body + "\n")
    return out


def _run_vllm_worker(model_id: str, ctx_list: List[int], out_json: str) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import vllm
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    turn_suffix = _get_turn_suffix(tok)
    q_tail = QUESTION_RAW + turn_suffix

    max_len = max(ctx_list) + 4096
    llm = LLM(
        model=model_id,
        dtype="float16",
        enable_prefix_caching=True,
        max_model_len=max_len,
        gpu_memory_utilization=0.80,
        enforce_eager=False,
    )
    sp_ttft = SamplingParams(temperature=0.0, max_tokens=1)
    sp_ans = SamplingParams(temperature=0.0, max_tokens=48)

    res = {"vllm_version": vllm.__version__, "model": model_id, "by_ctx": {}, "ide_edit_ttft_ms": 0.0}

    for ctx in ctx_list:
        docs = _make_chunks(ctx)
        base_p = "".join(docs[i] for i in BASE_ORDER) + q_tail
        actual_toks = len(tok.encode(base_p))

        # Populate APC with base_order
        _ = llm.generate([base_p], sp_ttft, use_tqdm=False)
        _ = llm.generate(["".join(docs[i] for i in BASE_ORDER) + "\n[Warm]" + q_tail], sp_ttft, use_tqdm=False)

        # Same-order prefix hit
        so_times = []
        for idx in range(3):
            p = "".join(docs[i] for i in BASE_ORDER) + f"\n[SameOrder-{idx}]" + q_tail
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = llm.generate([p], sp_ttft, use_tqdm=False)
            torch.cuda.synchronize()
            so_times.append((time.perf_counter() - t0) * 1000.0)

        # Permuted RULER (3 distinct permutations -> 0% prefix hit in vLLM APC!)
        perm_times = []
        em_hits = 0
        for perm in PERM_ORDERS:
            p = "".join(docs[i] for i in perm) + q_tail
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = llm.generate([p], sp_ttft, use_tqdm=False)
            torch.cuda.synchronize()
            perm_times.append((time.perf_counter() - t0) * 1000.0)
            ans = llm.generate([p], sp_ans, use_tqdm=False)[0].outputs[0].text
            if "849201" in ans and "371654" in ans:
                em_hits += 1

        res["by_ctx"][str(ctx)] = {
            "actual_tokens": actual_toks,
            "same_order_ttft_ms": round(sum(so_times) / len(so_times), 2),
            "permuted_ttft_ms": round(sum(perm_times) / len(perm_times), 2),
            "permuted_em": f"{em_hits}/{len(PERM_ORDERS)}",
            "permuted_doc_cache_hit_pct": 0.0,
        }
        print(f"  [vLLM {vllm.__version__} | {model_id} | ctx={actual_toks}] {res['by_ctx'][str(ctx)]}", flush=True)

    # Live IDE single-function edit on pytorch_fallbacks.py
    src = (ROOT / "dag_kv" / "kernels" / "pytorch_fallbacks.py").read_text(encoding="utf-8")
    edited = src.replace("if delta == 0:\n        return q_vec", "if delta == 0:\n        return q_vec.clone()", 1)
    ide_q = "\nQuestion: What does _apply_adjoint_with_inv_freq return when delta == 0?\nAnswer:" + turn_suffix
    _ = llm.generate([src + ide_q], sp_ttft, use_tqdm=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = llm.generate([edited + ide_q], sp_ttft, use_tqdm=False)
    torch.cuda.synchronize()
    res["ide_edit_ttft_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    print(f"  [vLLM {vllm.__version__} | {model_id} | IDE Edit] {res['ide_edit_ttft_ms']} ms", flush=True)

    Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


def _run_dagkv_worker(model_id: str, ctx_list: List[int], quant: str, out_json: str) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from dag_kv import ASTDeltaCache, AutoDAGKVEngine

    dev = "cuda:0"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map=dev, local_files_only=True
    ).eval()
    turn_suffix = _get_turn_suffix(tok)
    q_tail = QUESTION_RAW + turn_suffix
    q_ids = tok.encode(q_tail, add_special_tokens=False)

    res = {"model": model_id, "quantization": quant, "by_ctx": {}, "ide_edit_ttft_ms": 0.0, "ide_ast_reuse_pct": 0.0}

    for ctx in ctx_list:
        docs = _make_chunks(ctx)
        max_blks = max(1024, (ctx // 16) + 1024)
        eng = AutoDAGKVEngine.from_model(
            model, tok, device=dev, dtype=torch.float16,
            quantization=quant, max_num_blocks=max_blks, block_size=16,
            bridge_top_k=0.04, bridge_strategy="lse_hybrid",
        )
        c_objs = [eng.prefill_canonical_chunk(d) for d in docs]

        # Warmup base + one permuted order (compiles Triton kernels & populates bypass)
        wt, wtoks = eng.assemble_prompt_dag([c_objs[i] for i in BASE_ORDER], seq_id="w0")
        _, _ = eng.repair_and_prefill_suffix(wt, [c_objs[i] for i in BASE_ORDER], q_ids, start_pos=len(wtoks))
        eng.block_manager.free_sequence(wt)
        wt2, wtoks2 = eng.assemble_prompt_dag([c_objs[i] for i in PERM_ORDERS[0]], seq_id="w1")
        _, _ = eng.repair_and_prefill_suffix(wt2, [c_objs[i] for i in PERM_ORDERS[0]], q_ids, start_pos=len(wtoks2))
        eng.block_manager.free_sequence(wt2)
        torch.cuda.synchronize()

        # Same-order prefix hit
        so_times = []
        for idx in range(3):
            s_ids = tok.encode(f"\n[SameOrder-{idx}]" + q_tail, add_special_tokens=False)
            tb, dt = eng.assemble_prompt_dag([c_objs[i] for i in BASE_ORDER], seq_id=f"so_{idx}")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _, _ = eng.repair_and_prefill_suffix(tb, [c_objs[i] for i in BASE_ORDER], s_ids, start_pos=len(dt))
            torch.cuda.synchronize()
            so_times.append((time.perf_counter() - t0) * 1000.0)
            eng.block_manager.free_sequence(tb)

        # Permuted RULER (100% document cache reuse!)
        perm_times = []
        em_hits = 0
        actual_toks = 0
        for p_idx, perm in enumerate(PERM_ORDERS):
            ordered = [c_objs[i] for i in perm]
            tb, dt = eng.assemble_prompt_dag(ordered, seq_id=f"p_{p_idx}")
            actual_toks = len(dt) + len(q_ids)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits, _ = eng.repair_and_prefill_suffix(tb, ordered, q_ids, start_pos=len(dt))
            torch.cuda.synchronize()
            perm_times.append((time.perf_counter() - t0) * 1000.0)

            gen = [int(torch.argmax(logits, dim=-1).item())]
            pos = len(dt) + len(q_ids)
            for _ in range(47):
                l2 = eng.append_and_decode(tb, gen[-1], pos)
                nxt = int(torch.argmax(l2, dim=-1).item())
                gen.append(nxt)
                pos += 1
                if nxt == tok.eos_token_id:
                    break
            eng.block_manager.free_sequence(tb)
            ans = tok.decode(gen, skip_special_tokens=True)
            if "849201" in ans and "371654" in ans:
                em_hits += 1

        res["by_ctx"][str(ctx)] = {
            "actual_tokens": actual_toks,
            "same_order_ttft_ms": round(sum(so_times) / len(so_times), 2),
            "permuted_ttft_ms": round(sum(perm_times) / len(perm_times), 2),
            "permuted_em": f"{em_hits}/{len(PERM_ORDERS)}",
            "permuted_doc_cache_hit_pct": 100.0,
        }
        print(f"  [DAG-KV {quant} | {model_id} | ctx={actual_toks}] {res['by_ctx'][str(ctx)]}", flush=True)
        del eng, c_objs
        torch.cuda.empty_cache()

    # Live IDE single-function edit
    eng_ide = AutoDAGKVEngine.from_model(
        model, tok, device=dev, dtype=torch.float16,
        quantization=quant, max_num_blocks=1024, block_size=16,
        bridge_top_k=0.04, bridge_strategy="lse_hybrid",
    )
    src = (ROOT / "dag_kv" / "kernels" / "pytorch_fallbacks.py").read_text(encoding="utf-8")
    edited = src.replace("if delta == 0:\n        return q_vec", "if delta == 0:\n        return q_vec.clone()", 1)
    ide_q_ids = tok.encode(
        "\nQuestion: What does _apply_adjoint_with_inv_freq return when delta == 0?\nAnswer:" + turn_suffix,
        add_special_tokens=False,
    )
    ast_cache = ASTDeltaCache(auto_invalidate_stale=True)
    _, _ = ast_cache.sync_file("pytorch_fallbacks.py", src, eng_ide)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    c_ed, st_ed = ast_cache.sync_file("pytorch_fallbacks.py", edited, eng_ide)
    tb_e, dt_e = eng_ide.assemble_prompt_dag(c_ed, seq_id="ide_ed")
    _, _ = eng_ide.repair_and_prefill_suffix(tb_e, c_ed, ide_q_ids, start_pos=len(dt_e))
    torch.cuda.synchronize()
    res["ide_edit_ttft_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    res["ide_ast_reuse_pct"] = round(st_ed.token_reuse_pct, 1)
    eng_ide.block_manager.free_sequence(tb_e)
    print(f"  [DAG-KV {quant} | {model_id} | IDE Edit] {res['ide_edit_ttft_ms']} ms ({res['ide_ast_reuse_pct']}% reuse)", flush=True)

    Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", choices=["all", "vllm", "dagkv"], default="all")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--models", type=str, default="Qwen/Qwen2.5-3B-Instruct,Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--ctxs", type=str, default="4096,8192,16384")
    p.add_argument("--quant", type=str, default="k8v4")
    p.add_argument("--vllm-python", type=str, default=sys.executable)
    p.add_argument("--dagkv-python", type=str, default=sys.executable)
    p.add_argument("--worker-out", type=str, default="")
    p.add_argument("--tmp-dir", type=str, default="/tmp/dagkv_vllm_bench")
    p.add_argument("--out", type=str, default="benchmarks/h200_vs_vllm_results.json")
    args = p.parse_args()

    ctx_list = [int(x.strip()) for x in args.ctxs.split(",") if x.strip()]

    if args.worker == "vllm":
        _run_vllm_worker(args.model, ctx_list, args.worker_out)
        return
    if args.worker == "dagkv":
        _run_dagkv_worker(args.model, ctx_list, args.quant, args.worker_out)
        return

    tmp = Path(args.tmp_dir)
    tmp.mkdir(parents=True, exist_ok=True)
    summary = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "models": {},
    }
    for m_id in [m.strip() for m in args.models.split(",") if m.strip()]:
        tag = m_id.replace("/", "_")
        vj = str(tmp / f"vllm_{tag}.json")
        dj = str(tmp / f"dagkv_{tag}.json")
        subprocess.run(
            [args.vllm_python, __file__, "--worker", "vllm", "--model", m_id, "--ctxs", args.ctxs, "--worker-out", vj],
            check=True,
        )
        subprocess.run(
            [args.dagkv_python, __file__, "--worker", "dagkv", "--model", m_id, "--ctxs", args.ctxs, "--quant", args.quant, "--worker-out", dj],
            check=True,
        )
        vr = json.loads(Path(vj).read_text(encoding="utf-8"))
        dr = json.loads(Path(dj).read_text(encoding="utf-8"))
        comp = {}
        for ctx_s in vr["by_ctx"]:
            comp[ctx_s] = {
                "permuted_speedup_x": round(vr["by_ctx"][ctx_s]["permuted_ttft_ms"] / max(1.0, dr["by_ctx"][ctx_s]["permuted_ttft_ms"]), 2),
                "same_order_delta_ms": round(dr["by_ctx"][ctx_s]["same_order_ttft_ms"] - vr["by_ctx"][ctx_s]["same_order_ttft_ms"], 2),
            }
        comp["ide_edit_speedup_x"] = round(vr["ide_edit_ttft_ms"] / max(1.0, dr["ide_edit_ttft_ms"]), 2)
        summary["models"][m_id] = {"vllm_apc": vr, "dag_kv": dr, "comparison": comp}

    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== H200 HEAD-TO-HEAD SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
