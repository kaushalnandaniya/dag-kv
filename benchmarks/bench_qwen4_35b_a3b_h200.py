#!/usr/bin/env python3
"""Frontier Hybrid MoE Brutal Multimodal Benchmark: Qwen/Qwen4-35B-A3B-FP8 on NVIDIA H200.

Tests DAG-KV's `HybridDeltaNetDAGKVEngine` (Exact Associative Gated-DeltaNet State Operators +
Exact Partial Adjoint RoPE + Bit-Exact QSA Indexer Re-Compression + Optional Selective Conflict
Chunk Replay) on the exact same 30-item brutal multimodal workspace used in
`bench_brutal_realworld_multimodal.py`:
  - 20 real repository files (`2200` chars/file) + 2 service modules (`gateway_router.py`, `billing_ledger.py`)
  - 5 live Whisper-ASR transcribed multi-speaker voice memos (with contradictory spoken overrides)
  - Noisy Slack alert logs, Kubernetes OOMKilled tracebacks, and stale YAML telemetry

Compares three inference paths apples-to-apples on the exact same model weights and Qwen4 non-thinking
chat protocol (`enable_thinking=False`):
  1. Dense FP8/BF16 Baseline (`Qwen4MoeForConditionalGeneration` chunked prefill + greedy decode)
  2. DAG-KV Hybrid Associative (`enable_conflict_replay=False`, 0% chunk token recomputation)
  3. DAG-KV Hybrid Associative + Selective Conflict Replay (`enable_conflict_replay=True`)
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoTokenizer, DynamicCache, FineGrainedFP8Config, Qwen4MoeForConditionalGeneration

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bench_brutal_realworld_multimodal import (  # noqa: E402
    SERVICE_GATEWAY_V2,
    SERVICE_LEDGER_V2,
    _check_facts,
    build_heterogeneous_items,
    generate_and_transcribe_voice_memos,
)
from dag_kv import ASTCodeChunker, ASTDeltaCache, AutoDAGKVEngine, HybridDeltaNetDAGKVEngine  # noqa: E402


def _build_qwen4_chat_split(
    tok: Any,
    sys_msg: str,
    question: str,
) -> Tuple[List[int], List[int]]:
    """Extracts exact Qwen4 control-token prefix & suffix IDs via official `apply_chat_template`."""
    sentinel = "DAGKV_CORPUS_BODY_SPLIT_MARKER_9917"
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": f"{sentinel}\n\nQuestion: {question}"},
    ]
    enc = tok.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=False,
    )
    if hasattr(enc, "input_ids"):
        full_ids = enc.input_ids
    elif isinstance(enc, dict) and "input_ids" in enc:
        full_ids = enc["input_ids"]
    else:
        full_ids = enc
    if isinstance(full_ids, torch.Tensor):
        full_ids = full_ids.tolist()
    if full_ids and isinstance(full_ids[0], list):
        full_ids = full_ids[0]
    full_ids = [int(x) for x in full_ids]

    sent_ids = [int(x) for x in tok.encode(sentinel, add_special_tokens=False)]
    match_pos = -1
    for i in range(len(full_ids) - len(sent_ids) + 1):
        if full_ids[i : i + len(sent_ids)] == sent_ids:
            match_pos = i
            break
    if match_pos < 0:
        raise RuntimeError("Could not locate sentinel marker inside Qwen4 chat template token IDs.")
    return full_ids[:match_pos], full_ids[match_pos + len(sent_ids) :]


def _eos_id_set(tok: Any, model: Any) -> set:
    eos_set = set()
    for src in (
        getattr(tok, "eos_token_id", None),
        getattr(getattr(model.config, "text_config", model.config), "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ):
        if isinstance(src, (list, tuple)):
            eos_set.update(int(x) for x in src)
        elif isinstance(src, int):
            eos_set.add(src)
    return eos_set


@torch.inference_mode()
def _dense_qwen4_prefill_and_generate(
    model: Any,
    tok: Any,
    prompt_ids: List[int],
    dev: torch.device,
    max_new: int = 80,
    chunk_sz: int = 1024,
) -> Tuple[str, float, float]:
    """Dense baseline: chunked full prefill into native Qwen4 DynamicCache + greedy decode."""
    eos_set = _eos_id_set(tok, model)
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    cache = DynamicCache(config=model.config.text_config)
    logits = None
    for st in range(0, len(prompt_ids), chunk_sz):
        c_t = torch.tensor([prompt_ids[st : st + chunk_sz]], dtype=torch.long, device=dev)
        out = model(input_ids=c_t, cache=cache, use_cache=True)
        logits = out.logits[:, -1, :]
    nxt = int(torch.argmax(logits[0], dim=-1).item())
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    gen_ids = [nxt]
    for _ in range(max_new - 1):
        if nxt in eos_set:
            break
        out = model(input_ids=torch.tensor([[nxt]], dtype=torch.long, device=dev), cache=cache, use_cache=True)
        nxt = int(torch.argmax(out.logits[0, -1, :], dim=-1).item())
        gen_ids.append(nxt)
    torch.cuda.synchronize()
    e2e_ms = (time.perf_counter() - t0) * 1000.0
    del cache
    return tok.decode(gen_ids, skip_special_tokens=True).strip(), ttft_ms, e2e_ms


@torch.inference_mode()
def _hybrid_dag_ttft_and_generate(
    engine: HybridDeltaNetDAGKVEngine,
    tok: Any,
    chunks: List[Any],
    suffix_ids: List[int],
    max_new: int = 80,
) -> Tuple[str, float, float, Dict[str, Any]]:
    """Separates true Hybrid DAG-KV TTFT (O(K) DeltaNet composition + QSA stitch + suffix) from decode."""
    eos_set = _eos_id_set(tok, engine.model)
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    cache, logits, meta = engine.stitch_and_prefill_suffix(chunks, suffix_ids)
    nxt = int(torch.argmax(logits, dim=-1).item())
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    gen_ids = [nxt]
    for _ in range(max_new - 1):
        if nxt in eos_set:
            break
        out = engine.model(
            input_ids=torch.tensor([[nxt]], dtype=torch.long, device=engine.device),
            cache=cache,
            use_cache=True,
        )
        nxt = int(torch.argmax(out.logits[0, -1, :], dim=-1).item())
        gen_ids.append(nxt)
    torch.cuda.synchronize()
    e2e_ms = (time.perf_counter() - t0) * 1000.0
    del cache
    return tok.decode(gen_ids, skip_special_tokens=True).strip(), ttft_ms, e2e_ms, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="H200 Qwen4-35B-A3B-FP8 Brutal Multimodal Benchmark")
    parser.add_argument("--model-path", required=True, help="Local path or HF repo ID for Qwen4-35B-A3B-FP8")
    parser.add_argument(
        "--voice-json",
        default=str(ROOT / "benchmarks" / "h200_brutal_realworld_results.json"),
        help="Existing H200 results JSON with verified Whisper ASR transcripts (exact parity)",
    )
    parser.add_argument("--voice-wav-dir", default=None, help="Optional WAV dir to re-run Whisper ASR live")
    parser.add_argument("--chars-per-file", type=int, default=2200)
    parser.add_argument("--num-repo-files", type=int, default=20)
    parser.add_argument("--out", default=str(ROOT / "benchmarks" / "h200_qwen4_35b_a3b_results.json"))
    args = parser.parse_args()

    # Load verified Whisper transcripts (exact same audio transcripts as H200 32B/14B runs!)
    if args.voice_wav_dir:
        print("Stage 0: Running live Whisper GPU ASR...", flush=True)
        voice_data = generate_and_transcribe_voice_memos(voice_wav_dir=args.voice_wav_dir)
    else:
        vj = json.loads(Path(args.voice_json).read_text())
        voice_data = vj.get("voice_asr_transcripts") or vj["stage_0_voice_asr"]
        print(f"Stage 0: Loaded {len(voice_data)} verified H200 Whisper GPU ASR voice transcripts.", flush=True)

    items = build_heterogeneous_items(
        voice_data,
        chars_per_repo_file=args.chars_per_file,
        num_repo_files=args.num_repo_files,
    )
    print(f"Built {len(items)} multimodal items (20 repo files + 2 service files + 3 logs + 5 voice memos).", flush=True)

    print(f"\nLoading {args.model_path} onto NVIDIA H200...", flush=True)
    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    # Dequantize 128x128 FP8 MoE expert blocks cleanly to Hopper BF16 Tensor Cores while keeping
    # the 20B PLE n-gram table in FP8Embedding (~90 GB total VRAM on 141 GB H200, zero external kernel deps)
    raw_cfg = json.loads((Path(args.model_path) / "config.json").read_text())
    q_dict = dict(raw_cfg.get("quantization_config") or {})
    q_dict["dequantize"] = True
    q_cfg = FineGrainedFP8Config.from_dict(q_dict)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        quantization_config=q_cfg,
        use_kernels=False,
    ).eval()
    load_s = time.perf_counter() - t_load0

    ple_dev = "none"
    for lay in model.model.language_model.layers:
        if getattr(lay, "ple", None) is not None:
            ple_dev = str(lay.ple.ple_embedding.ngram_embedding.weight.device)
            break
    vram_loaded_gb = torch.cuda.memory_allocated(0) / (1024**3)
    print(
        f"Loaded Qwen4-35B-A3B-FP8 in {load_s:.1f}s | VRAM={vram_loaded_gb:.2f} GB | "
        f"PLE ngram_embedding device={ple_dev}",
        flush=True,
    )

    engine = AutoDAGKVEngine.from_model(
        model,
        tok,
        device="cuda:0",
        dtype=torch.bfloat16,
        enable_conflict_replay=False,
        conflict_max_replay_tokens=320,
    )
    assert isinstance(engine, HybridDeltaNetDAGKVEngine), f"Expected HybridDeltaNetDAGKVEngine, got {type(engine)}"
    print(
        f"Initialized HybridDeltaNetDAGKVEngine: {len(engine.linear_layer_indices)} Gated-DeltaNet + "
        f"{len(engine.full_layer_indices)} QSA Full-Attention + {len(engine.ple_layer_ids)} PLE layers",
        flush=True,
    )

    # Pre-index all initial multimodal items once via ASTDeltaCache + canonical prefill
    ast_cache = ASTDeltaCache(chunker=ASTCodeChunker(min_chars=800, max_chars=4096), auto_invalidate_stale=True)
    by_key_chunks: Dict[str, List[Any]] = {}
    t_warm0 = time.perf_counter()
    for it in items:
        if it["key"] == "voice_05_post_edit":
            continue
        if it["kind"] in ("code_repo", "code_service"):
            chs, _ = ast_cache.sync_file(it["path"], it["text"], engine)
            by_key_chunks[it["key"]] = chs
        else:
            by_key_chunks[it["key"]] = [engine.prefill_canonical_chunk(it["text"], metadata={"key": it["key"]})]
    torch.cuda.synchronize()
    warm_ms = (time.perf_counter() - t_warm0) * 1000.0
    total_indexed_chunks = sum(len(v) for v in by_key_chunks.values())
    print(f"Pre-indexed {len(by_key_chunks)} items ({total_indexed_chunks} chunks) in {warm_ms:.1f} ms", flush=True)

    sys_msg = (
        "You are an engineering incident assistant analyzing interleaved repository files, "
        "terminal logs, Slack messages, and Whisper voice-memo transcripts. "
        "Later overrides in voice memos and edited code files supersede earlier values. "
        "Respond concisely with ONLY the requested exact tokens/numbers separated by commas."
    )
    q1 = (
        "After applying all latest voice overrides over earlier standup values, list: "
        "(1) active gateway override port, (2) canary token, (3) updated retry budget, "
        "(4) shard quorum, (5) crashed K8s pod name, and (6) gateway default shard group."
    )
    req_q1 = [
        ["9743"],
        ["ZETA-418", "Zeta 418", "Zeta418"],
        [r"re:(?:^|[,\s:`*])5(?![.\d])"],
        ["QUORUM-62", "quorum 62", "62"],
        ["billing-worker-49"],
        ["eu-central-shard-3"],
    ]
    sys_ids_q1, suf_ids_q1 = _build_qwen4_chat_split(tok, sys_msg, q1)
    sys_chunk_q1 = engine.prefill_canonical_chunk(sys_ids_q1, metadata={"key": "sys_q1"})

    repo_keys = [it["key"] for it in items if it["kind"] == "code_repo"]
    k_half = max(1, len(repo_keys) // 2)
    orders = [
        (
            "order_1_interleaved",
            repo_keys[:4]
            + ["voice_01_standup", "slack_ops_884"]
            + repo_keys[4:k_half]
            + ["svc_gateway", "voice_02_override", "k8s_traceback"]
            + repo_keys[k_half:]
            + ["voice_03_arch", "yaml_alert_config", "voice_04_field_patch", "svc_ledger"],
        ),
        (
            "order_2_voice_first",
            ["voice_04_field_patch", "voice_02_override", "k8s_traceback"]
            + list(reversed(repo_keys[k_half:]))
            + ["svc_gateway", "voice_01_standup", "slack_ops_884"]
            + list(reversed(repo_keys[:k_half]))
            + ["svc_ledger", "voice_03_arch", "yaml_alert_config"],
        ),
        (
            "order_3_mid_swap",
            repo_keys[2:8]
            + ["voice_03_arch", "svc_gateway", "voice_02_override"]
            + repo_keys[:2]
            + ["k8s_traceback", "voice_04_field_patch"]
            + repo_keys[8:]
            + ["yaml_alert_config", "voice_01_standup", "slack_ops_884", "svc_ledger"],
        ),
        (
            "order_4_subset_noise",
            [repo_keys[-1], "yaml_alert_config", "voice_01_standup", "svc_gateway"]
            + repo_keys[1:7]
            + ["voice_04_field_patch", "slack_ops_884", "k8s_traceback", "voice_02_override", "voice_03_arch", "svc_ledger"],
        ),
    ]

    # Warmup kernels on tiny subset before timing
    warm_chunks = [sys_chunk_q1] + by_key_chunks[repo_keys[0]] + by_key_chunks["voice_02_override"]
    _ = _hybrid_dag_ttft_and_generate(engine, tok, warm_chunks, suf_ids_q1, max_new=4)

    perm_records = []
    for idx, (oname, key_seq) in enumerate(orders):
        dag_chunks = [sys_chunk_q1]
        for k in key_seq:
            dag_chunks.extend(by_key_chunks[k])

        body_text = "".join(next(it["text"] for it in items if it["key"] == k) for k in key_seq)
        full_prompt_ids = sys_ids_q1 + [int(x) for x in tok.encode(body_text, add_special_tokens=False)] + suf_ids_q1
        n_toks = len(full_prompt_ids)

        # 1. Dense FP8/BF16 Baseline on order_1 and order_4
        dense_ans, dense_ttft_ms, dense_e2e_ms, dense_eval = None, None, None, None
        if idx in (0, len(orders) - 1):
            dense_ans, dense_ttft_ms, dense_e2e_ms = _dense_qwen4_prefill_and_generate(
                model, tok, full_prompt_ids, engine.device, max_new=80
            )
            dense_eval = _check_facts(dense_ans, req_q1)

        # 2. DAG-KV Pure Associative (0-token chunk recomputation)
        engine.enable_conflict_replay = False
        assoc_ans, assoc_ttft_ms, assoc_e2e_ms, assoc_meta = _hybrid_dag_ttft_and_generate(
            engine, tok, dag_chunks, suf_ids_q1, max_new=80
        )
        assoc_eval = _check_facts(assoc_ans, req_q1)

        # 3. DAG-KV Associative + Selective Conflict Replay
        engine.enable_conflict_replay = True
        rep_ans, rep_ttft_ms, rep_e2e_ms, rep_meta = _hybrid_dag_ttft_and_generate(
            engine, tok, dag_chunks, suf_ids_q1, max_new=80
        )
        rep_eval = _check_facts(rep_ans, req_q1)

        rec = {
            "order": oname,
            "tokens": n_toks,
            "num_chunks": len(dag_chunks),
            "dense_ttft_ms": round(dense_ttft_ms, 2) if dense_ttft_ms is not None else None,
            "dense_e2e_ms": round(dense_e2e_ms, 2) if dense_e2e_ms is not None else None,
            "dense_passed": dense_eval["passed"] if dense_eval else None,
            "dense_hits": f"{dense_eval['hits']}/{dense_eval['total']}" if dense_eval else None,
            "dense_answer": dense_ans[:160] if dense_ans else None,
            "assoc_ttft_ms": round(assoc_ttft_ms, 2),
            "assoc_e2e_ms": round(assoc_e2e_ms, 2),
            "assoc_passed": assoc_eval["passed"],
            "assoc_hits": f"{assoc_eval['hits']}/{assoc_eval['total']}",
            "assoc_ttft_speedup_x": round(dense_ttft_ms / assoc_ttft_ms, 2) if dense_ttft_ms else None,
            "assoc_answer": assoc_ans[:160],
            "replay_ttft_ms": round(rep_ttft_ms, 2),
            "replay_e2e_ms": round(rep_e2e_ms, 2),
            "replayed_conflict_chunks": rep_meta["replayed_conflict_chunks"],
            "replayed_conflict_tokens": rep_meta["replayed_conflict_tokens"],
            "replay_passed": rep_eval["passed"],
            "replay_hits": f"{rep_eval['hits']}/{rep_eval['total']}",
            "replay_ttft_speedup_x": round(dense_ttft_ms / rep_ttft_ms, 2) if dense_ttft_ms else None,
            "replay_answer": rep_ans[:160],
        }
        perm_records.append(rec)
        print(
            f"  [{oname}] {n_toks} tok ({len(dag_chunks)} ch) | "
            f"Assoc TTFT {assoc_ttft_ms:.1f}ms ({rec['assoc_hits']}) | "
            f"Replay TTFT {rep_ttft_ms:.1f}ms ({rec['replay_hits']}, rep={rep_meta['replayed_conflict_tokens']} tok)"
            + (
                f" | Dense TTFT {dense_ttft_ms:.1f}ms ({rec['dense_hits']}) "
                f"[Assoc {rec['assoc_ttft_speedup_x']}x, Replay {rec['replay_ttft_speedup_x']}x]"
                if dense_ttft_ms
                else ""
            ),
            flush=True,
        )

    # Trial 2: Surgical AST Code Edits + Spliced New Whisper Voice Patch #5
    t_edit0 = time.perf_counter()
    gw_new, gw_stats = ast_cache.sync_file("services/gateway_router.py", SERVICE_GATEWAY_V2, engine)
    ld_new, ld_stats = ast_cache.sync_file("services/billing_ledger.py", SERVICE_LEDGER_V2, engine)
    unchanged_it = next(it for it in items if it["kind"] == "code_repo")
    _, un_stats = ast_cache.sync_file(unchanged_it["path"], unchanged_it["text"], engine)
    v5_item = next(it for it in items if it["key"] == "voice_05_post_edit")
    v5_chunk = engine.prefill_canonical_chunk(v5_item["text"], metadata={"key": "voice_05_post_edit"})
    torch.cuda.synchronize()
    edit_sync_ms = (time.perf_counter() - t_edit0) * 1000.0

    by_key_chunks["svc_gateway"] = gw_new
    by_key_chunks["svc_ledger"] = ld_new
    by_key_chunks["voice_05_post_edit"] = [v5_chunk]

    edit_order = (
        repo_keys[:5]
        + ["voice_02_override", "svc_gateway"]
        + repo_keys[5:]
        + ["voice_05_post_edit", "svc_ledger", "k8s_traceback", "voice_04_field_patch"]
    )
    edited_text = "".join(
        (
            SERVICE_GATEWAY_V2
            if k == "svc_gateway"
            else SERVICE_LEDGER_V2
            if k == "svc_ledger"
            else next(it["text"] for it in items if it["key"] == k)
        )
        for k in edit_order
    )
    q2 = (
        "Following the latest code hotfixes and voice patch, state ONLY: "
        "(1) updated gateway health path, (2) updated gateway timeout_ms, "
        "(3) updated billing ledger batch cap, and (4) fallback telemetry socket port."
    )
    sys_ids_q2, suf_ids_q2 = _build_qwen4_chat_split(tok, sys_msg, q2)
    sys_chunk_q2 = engine.prefill_canonical_chunk(sys_ids_q2, metadata={"key": "sys_q2"})

    full_edit_ids = sys_ids_q2 + [int(x) for x in tok.encode(edited_text, add_special_tokens=False)] + suf_ids_q2
    dense_ans2, dense_ttft2, dense_e2e2 = _dense_qwen4_prefill_and_generate(
        model, tok, full_edit_ids, engine.device, max_new=56
    )
    dense_eval2 = _check_facts(dense_ans2, ["/readyz/v3", "4850", "772", "8895"], forbidden=["/healthz/v1", "1500", "256", "7001"])

    dag_chunks2 = [sys_chunk_q2]
    for k in edit_order:
        dag_chunks2.extend(by_key_chunks[k])

    engine.enable_conflict_replay = False
    assoc_ans2, assoc_ttft2, assoc_e2e2, _ = _hybrid_dag_ttft_and_generate(
        engine, tok, dag_chunks2, suf_ids_q2, max_new=56
    )
    assoc_eval2 = _check_facts(assoc_ans2, ["/readyz/v3", "4850", "772", "8895"], forbidden=["/healthz/v1", "1500", "256", "7001"])

    engine.enable_conflict_replay = True
    rep_ans2, rep_ttft2, rep_e2e2, rep_meta2 = _hybrid_dag_ttft_and_generate(
        engine, tok, dag_chunks2, suf_ids_q2, max_new=56
    )
    rep_eval2 = _check_facts(rep_ans2, ["/readyz/v3", "4850", "772", "8895"], forbidden=["/healthz/v1", "1500", "256", "7001"])

    tot_reused = gw_stats.reused_tokens + ld_stats.reused_tokens + un_stats.reused_tokens
    tot_new = gw_stats.new_tokens + ld_stats.new_tokens + un_stats.new_tokens
    reuse_pct = round(100.0 * tot_reused / max(1, tot_reused + tot_new), 2)

    edit_record = {
        "tokens": len(full_edit_ids),
        "edit_sync_ms": round(edit_sync_ms, 2),
        "ast_token_reuse_pct_across_edited_plus_check": reuse_pct,
        "dense_re_prefill_ms": round(dense_ttft2, 2),
        "dense_e2e_ms": round(dense_e2e2, 2),
        "dense_passed": dense_eval2["passed"],
        "dense_hits": f"{dense_eval2['hits']}/{dense_eval2['total']}",
        "dense_leaked_stale": dense_eval2["leaked_stale"],
        "dense_answer": dense_ans2[:160],
        "assoc_delta_ttft_ms": round(assoc_ttft2, 2),
        "assoc_delta_e2e_ms": round(assoc_e2e2, 2),
        "assoc_ttft_speedup_vs_dense_x": round(dense_ttft2 / assoc_ttft2, 2),
        "assoc_passed": assoc_eval2["passed"],
        "assoc_hits": f"{assoc_eval2['hits']}/{assoc_eval2['total']}",
        "assoc_leaked_stale": assoc_eval2["leaked_stale"],
        "assoc_answer": assoc_ans2[:160],
        "replay_delta_ttft_ms": round(rep_ttft2, 2),
        "replay_delta_e2e_ms": round(rep_e2e2, 2),
        "replay_replayed_tokens": rep_meta2["replayed_conflict_tokens"],
        "replay_ttft_speedup_vs_dense_x": round(dense_ttft2 / rep_ttft2, 2),
        "replay_passed": rep_eval2["passed"],
        "replay_hits": f"{rep_eval2['hits']}/{rep_eval2['total']}",
        "replay_leaked_stale": rep_eval2["leaked_stale"],
        "replay_answer": rep_ans2[:160],
    }
    print(
        f"  [Trial 2 AST Edit + Voice #5] {len(full_edit_ids)} tok | AST reuse {reuse_pct}% | "
        f"Assoc TTFT {assoc_ttft2:.1f}ms ({edit_record['assoc_hits']}, {edit_record['assoc_ttft_speedup_vs_dense_x']}x) | "
        f"Replay TTFT {rep_ttft2:.1f}ms ({edit_record['replay_hits']}, {edit_record['replay_ttft_speedup_vs_dense_x']}x) | "
        f"Dense TTFT {dense_ttft2:.1f}ms ({edit_record['dense_hits']})",
        flush=True,
    )

    peak_vram_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
    report = {
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "architecture": {
            "model_type": getattr(model.config, "model_type", "qwen4_moe"),
            "num_layers": engine.num_layers,
            "linear_deltanet_layers": len(engine.linear_layer_indices),
            "full_qsa_attention_layers": len(engine.full_layer_indices),
            "ple_ngram_layers": len(engine.ple_layer_ids),
            "num_routed_experts": getattr(model.config.text_config, "num_experts", None),
            "active_experts_per_tok": getattr(model.config.text_config, "num_experts_per_tok", None),
            "quantization": "FineGrainedFP8 (128x128 block, BF16 attention/DeltaNet)",
            "ple_ngram_device": ple_dev,
        },
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
            "vram_loaded_gb": round(vram_loaded_gb, 2),
            "vram_peak_gb": round(peak_vram_gb, 2),
            "model_load_s": round(load_s, 2),
        },
        "corpus": {
            "num_items": len(items),
            "num_indexed_chunks": total_indexed_chunks,
            "chars_per_file": args.chars_per_file,
            "warm_index_ms": round(warm_ms, 2),
        },
        "trial_1_chaos_permutations": perm_records,
        "trial_2_ast_edits_plus_voice_patch": edit_record,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved verified Qwen4-35B-A3B-FP8 benchmark JSON -> {out_path}", flush=True)

    del engine, model, ast_cache
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
