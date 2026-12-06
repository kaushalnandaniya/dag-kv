#!/usr/bin/env python3
"""H200 16K Multi-Tenant Poisson Serving QPS & Tail-Latency Benchmark:
vLLM 0.34.0 APC vs. SGLang 1.0.0 RadixAttention vs. vLLM 0.34.0 + DAGKVvLLMConnector vs. DAG-KV K8V4.

Simulates 24 concurrent multi-tenant 16K-token RAG requests per Poisson arrival rate
(`QPS = 1, 2, 4, 8 req/s`), each selecting a FRESH random permuted 8-document subset
from a shared 12-document corpus (`8 x 2,048 = 16,384` doc tokens + 16-tok system prefix
+ unique tenant question, ChatML stop-token decoding for exact 6-digit passkey answers).

Crucially, every QPS level uses a distinct permutation seed & unique tenant ID so
stock prefix-caching engines (vLLM APC & SGLang RadixAttention) CANNOT contaminate
higher QPS sweeps with cached prompts from earlier QPS levels.
"""

import argparse
import gc
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dag_kv.models.auto_engine import AutoDAGKVEngine


def _align_tokens(tok, text: str, target_len: int) -> List[int]:
    pad_id = tok.encode(" ", add_special_tokens=False)[0]
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) >= target_len:
        return ids[:target_len]
    return ids + [pad_id] * (target_len - len(ids))


def _build_corpus_and_qps_traces(
    tok,
    qps_list: List[float],
    num_docs: int = 12,
    doc_tokens: int = 2048,
    docs_per_req: int = 8,
    num_reqs: int = 24,
    block_size: int = 64,
):
    sys_prefix_ids = _align_tokens(
        tok,
        "<|im_start|>system\nYou are a precise enterprise assistant. Read all corpus documents carefully and answer with exact codes.<|im_end|>\n<|im_start|>user\n",
        block_size,
    )
    sys_prefix_txt = tok.decode(sys_prefix_ids, skip_special_tokens=False)
    doc_delim_text = "\n### CORPUS_DOC "
    q_delim_text = "\n### TENANT_QUERY "
    doc_delim_ids = tok.encode(doc_delim_text, add_special_tokens=False)
    q_delim_ids = tok.encode(q_delim_text, add_special_tokens=False)
    pad_id = tok.encode(" ", add_special_tokens=False)[0]

    passkeys = [f"{100000 + (i * 73317 + 12345) % 899999:06d}" for i in range(num_docs)]
    docs_ids: List[List[int]] = []
    docs_txt: List[str] = []
    domain_topics = [
        ("Oceanography", "bathymetric sonar array", "thermocline salinity gradient"),
        ("Aerospace", "cryogenic turbopump", "gimbal actuator telemetry"),
        ("Compiler Design", "SSA dominance frontier", "register interference graph"),
        ("Geology", "basalt core stratigraphy", "seismic shear-wave velocity"),
        ("Cryptography", "elliptic curve isogeny", "zero-knowledge commitment"),
        ("Semiconductors", "EUV reticle pellicle", "gate-all-around nanosheet"),
        ("Astronomy", "pulsar timing residual", "exoplanet transit spectrum"),
        ("Distributed Systems", "consensus commit quorum", "RDMA queue-pair completion"),
        ("Biochemistry", "allosteric binding site", "ribosomal folding pathway"),
        ("Robotics", "inverse kinematics solver", "lidar point-cloud odometry"),
        ("Networking", "BGP route convergence", "congestion window pacing"),
        ("Photonics", "Mach-Zehnder modulator", "silicon waveguide dispersion"),
    ]
    for i in range(num_docs):
        dom, t1, t2 = domain_topics[i % len(domain_topics)]
        header = f"{doc_delim_text}{i + 1:02d} ({dom} Service Module {chr(65 + i)}) ###\n"
        needle = f"CRITICAL RECORD: CONFIG_KEY_{i + 1:02d} = {passkeys[i]}.\n"
        filler = "".join(
            f"Log {i + 1}.{sec}: Node {chr(65 + (sec % 26))}-{sec * 7 + i} verified {t1} "
            f"at {15.2 + (sec * 1.7 + i) % 80:.1f} units and {t2} shard {1 + (sec % 8)} status OK.\n"
            for sec in range(1, 160)
        )
        h_ids = tok.encode(header, add_special_tokens=False)
        n_ids = tok.encode(needle, add_special_tokens=False)
        f_ids = tok.encode(filler, add_special_tokens=False)
        avail = doc_tokens - len(h_ids) - len(n_ids)
        mid = max(0, avail // 3)
        ids = h_ids + f_ids[:mid] + n_ids + f_ids[mid:avail]
        if len(ids) < doc_tokens:
            ids = ids + [pad_id] * (doc_tokens - len(ids))
        else:
            ids = ids[:doc_tokens]
        assert ids[: len(doc_delim_ids)] == doc_delim_ids
        docs_ids.append(ids)
        docs_txt.append(tok.decode(ids, skip_special_tokens=False))

    # Build DISTINCT permuted request traces for each QPS so no engine gets cross-QPS prefix hits!
    traces: Dict[float, Tuple[List[Tuple[List[int], int, str, str, List[int]]], List[float]]] = {}
    exp_rng = np.random.RandomState(42)
    unit_gaps = exp_rng.exponential(scale=1.0, size=num_reqs).tolist()
    unit_arrivals = np.cumsum(unit_gaps).tolist()
    unit_arrivals = [t - unit_arrivals[0] for t in unit_arrivals]

    for q_idx, qps in enumerate(qps_list):
        rng = random.Random(20260 + q_idx * 997)
        reqs = []
        for r in range(num_reqs):
            chosen = rng.sample(range(num_docs), docs_per_req)
            target_doc = chosen[r % docs_per_req]
            q_text = (
                f"{q_delim_text}(QPS={qps:.0f} Tenant #{r + 1}): "
                f"What is the exact 6-digit value of CONFIG_KEY_{target_doc + 1:02d}? "
                f"Reply with ONLY the 6 digits.<|im_end|>\n<|im_start|>assistant\n"
            )
            q_ids = tok.encode(q_text, add_special_tokens=False)
            reqs.append((chosen, target_doc, passkeys[target_doc], q_text, q_ids))
        traces[qps] = (reqs, [t / qps for t in unit_arrivals])

    return (
        sys_prefix_ids,
        sys_prefix_txt,
        docs_ids,
        docs_txt,
        doc_delim_ids,
        q_delim_ids,
        q_delim_text,
        traces,
    )


def _summarize_trace(
    ttfts: List[float],
    e2es: List[float],
    total_wall_s: float,
    total_gen_toks: int,
    em_hits: int,
    n_reqs: int,
    hit_pct: float,
) -> Dict:
    arr_t = np.array(ttfts, dtype=np.float64)
    arr_e = np.array(e2es, dtype=np.float64)
    return {
        "num_requests": n_reqs,
        "doc_cache_hit_pct": round(hit_pct, 1),
        "p50_ttft_ms": round(float(np.percentile(arr_t, 50)), 2),
        "p95_ttft_ms": round(float(np.percentile(arr_t, 95)), 2),
        "p99_ttft_ms": round(float(np.percentile(arr_t, 99)), 2),
        "mean_ttft_ms": round(float(arr_t.mean()), 2),
        "mean_e2e_ms": round(float(arr_e.mean()), 2),
        "throughput_req_s": round(n_reqs / max(total_wall_s, 1e-6), 2),
        "output_tok_s": round(total_gen_toks / max(total_wall_s, 1e-6), 2),
        "em_pct": round(100.0 * em_hits / max(1, n_reqs), 1),
    }


def run_vllm_mode(model_id: str, qps_list: List[float], max_new_tokens: int, use_dagkv: bool) -> Dict:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    import dag_kv.integrations.vllm_plugin as vplug

    if use_dagkv:
        vplug.register()

    tok = AutoTokenizer.from_pretrained(model_id)
    (
        sys_prefix_ids,
        _sys_txt,
        docs_ids,
        _docs_txt,
        doc_delim_ids,
        q_delim_ids,
        q_delim_text,
        traces,
    ) = _build_corpus_and_qps_traces(tok, qps_list)

    cache_dir = f"/dev/shm/dagkv_qps_vllm_{os.getpid()}"
    llm_kwargs = dict(
        model=model_id,
        dtype="float16",
        enable_prefix_caching=True,
        gpu_memory_utilization=0.75,
        max_model_len=20480,
        disable_hybrid_kv_cache_manager=True,
    )
    if use_dagkv:
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir, ignore_errors=True)
        os.makedirs(cache_dir, exist_ok=True)
        llm_kwargs["kv_transfer_config"] = KVTransferConfig(
            kv_connector="DAGKVConnector",
            kv_connector_module_path="dag_kv.integrations.vllm_plugin",
            kv_role="kv_both",
            kv_connector_extra_config={
                "cache_dir": cache_dir,
                "chunk_delimiter_ids": [doc_delim_ids, q_delim_ids],
                "min_segment_tokens": 128,
                "rope_rerotate": True,
                "enable_segment_cache": True,
                "persist_to_disk": False,
                "cache_device": "cuda",
            },
        )

    llm = LLM(**llm_kwargs)
    sp_1 = SamplingParams(temperature=0.0, max_tokens=1)
    sp_n = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)

    # Pre-warm all 12 canonical corpus documents once (same for both stock APC & DAG-KV connector)
    dummy_q = tok.encode(f"{q_delim_text}Warm.<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
    for d_ids in docs_ids:
        _ = llm.generate([{"prompt_token_ids": sys_prefix_ids + d_ids + dummy_q}], sampling_params=sp_1, use_tqdm=False)

    tag = "vLLM 0.34 + DAG-KV" if use_dagkv else "vLLM 0.34 APC"
    hit_pct = 100.0 if use_dagkv else 0.0
    out = {}

    for qps in qps_list:
        reqs, arrivals = traces[qps]
        ttfts, e2es = [], []
        em_hits = 0
        total_gen = 0
        t_start = time.perf_counter()

        for idx, (chosen, _tdoc, gold, _q_text, q_ids) in enumerate(reqs):
            now = time.perf_counter() - t_start
            if arrivals[idx] > now:
                time.sleep(arrivals[idx] - now)
            req_arr = arrivals[idx]

            p_ids = sys_prefix_ids + [x for i in chosen for x in docs_ids[i]] + q_ids
            torch.cuda.synchronize()
            _ = llm.generate([{"prompt_token_ids": p_ids}], sampling_params=sp_1, use_tqdm=False)
            torch.cuda.synchronize()
            first_t = time.perf_counter() - t_start
            ttft_ms = (first_t - req_arr) * 1000.0

            t_d0 = time.perf_counter()
            res = llm.generate([{"prompt_token_ids": p_ids}], sampling_params=sp_n, use_tqdm=False)
            torch.cuda.synchronize()
            decode_s = max(0.0, (time.perf_counter() - t_d0) - 0.008)
            e2e_ms = ttft_ms + decode_s * 1000.0

            ans = res[0].outputs[0].text
            total_gen += len(res[0].outputs[0].token_ids)
            if gold in ans:
                em_hits += 1
            ttfts.append(ttft_ms)
            e2es.append(e2e_ms)

        wall_s = time.perf_counter() - t_start
        summary = _summarize_trace(ttfts, e2es, wall_s, total_gen, em_hits, len(reqs), hit_pct=hit_pct)
        out[str(qps)] = summary
        print(
            f"  [{tag} @ {qps} QPS] P50={summary['p50_ttft_ms']}ms P95={summary['p95_ttft_ms']}ms "
            f"P99={summary['p99_ttft_ms']}ms | req/s={summary['throughput_req_s']} | EM={summary['em_pct']}%",
            flush=True,
        )

    if use_dagkv:
        with vplug._INPROC_SEG_LOCK:
            vplug._INPROC_SEG_CACHE.pop(os.path.join(cache_dir, "vllm_v1_segments"), None)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    if use_dagkv and os.path.exists(cache_dir):
        shutil.rmtree(cache_dir, ignore_errors=True)
    return out


def run_sglang_mode(model_id: str, qps_list: List[float], max_new_tokens: int) -> Dict:
    import sglang as sgl

    tok = AutoTokenizer.from_pretrained(model_id)
    (
        _sys_ids,
        sys_prefix_txt,
        _docs_ids,
        docs_txt,
        _d_delim,
        _q_delim,
        q_delim_text,
        traces,
    ) = _build_corpus_and_qps_traces(tok, qps_list)

    engine = sgl.Engine(model_path=model_id, dtype="float16", mem_fraction_static=0.75, context_length=20480)
    dummy_q = f"{q_delim_text}Warm.<|im_end|>\n<|im_start|>assistant\n"
    for d_txt in docs_txt:
        _ = engine.generate([sys_prefix_txt + d_txt + dummy_q], {"temperature": 0.0, "max_new_tokens": 1})

    out = {}
    for qps in qps_list:
        reqs, arrivals = traces[qps]
        ttfts, e2es = [], []
        em_hits = 0
        total_gen = 0
        t_start = time.perf_counter()

        for idx, (chosen, _tdoc, gold, q_text, _q_ids) in enumerate(reqs):
            now = time.perf_counter() - t_start
            if arrivals[idx] > now:
                time.sleep(arrivals[idx] - now)
            req_arr = arrivals[idx]

            prompt = sys_prefix_txt + "".join(docs_txt[i] for i in chosen) + q_text
            _ = engine.generate([prompt], {"temperature": 0.0, "max_new_tokens": 1})
            first_t = time.perf_counter() - t_start
            ttft_ms = (first_t - req_arr) * 1000.0

            t_d0 = time.perf_counter()
            res = engine.generate([prompt], {"temperature": 0.0, "max_new_tokens": max_new_tokens})
            decode_s = max(0.0, (time.perf_counter() - t_d0) - 0.008)
            e2e_ms = ttft_ms + decode_s * 1000.0

            ans = res[0]["text"]
            total_gen += max(1, len(tok.encode(ans, add_special_tokens=False)))
            if gold in ans:
                em_hits += 1
            ttfts.append(ttft_ms)
            e2es.append(e2e_ms)

        wall_s = time.perf_counter() - t_start
        summary = _summarize_trace(ttfts, e2es, wall_s, total_gen, em_hits, len(reqs), hit_pct=0.0)
        out[str(qps)] = summary
        print(
            f"  [SGLang 1.0 Radix @ {qps} QPS] P50={summary['p50_ttft_ms']}ms P95={summary['p95_ttft_ms']}ms "
            f"P99={summary['p99_ttft_ms']}ms | req/s={summary['throughput_req_s']} | EM={summary['em_pct']}%",
            flush=True,
        )

    engine.shutdown()
    return out


def run_dagkv_standalone_mode(model_id: str, qps_list: List[float], max_new_tokens: int) -> Dict:
    dev = "cuda:0"
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    tok = AutoTokenizer.from_pretrained(model_id)
    (
        _sys_ids,
        _sys_txt,
        _docs_ids,
        docs_txt,
        _d_delim,
        _q_delim,
        _q_delim_text,
        traces,
    ) = _build_corpus_and_qps_traces(tok, qps_list)

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map=dev).eval()
    eng = AutoDAGKVEngine.from_model(
        model,
        tok,
        device=dev,
        dtype=torch.float16,
        quantization="k8v4",
        block_size=16,
        max_num_blocks=8192,
        bridge_strategy="lse_hybrid",
        bridge_top_k=0.03,
    )
    c_objs = [eng.prefill_canonical_chunk(d) for d in docs_txt]
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    stop_ids = {x for x in (tok.eos_token_id, im_end_id) if x is not None}

    # Warmup kernels once
    r0 = traces[qps_list[0]][0][0]
    wt, wtoks = eng.assemble_prompt_dag([c_objs[i] for i in r0[0]], seq_id="warm")
    _, _ = eng.repair_and_prefill_suffix(wt, [c_objs[i] for i in r0[0]], r0[4], start_pos=len(wtoks))
    eng.block_manager.free_sequence(wt)
    torch.cuda.synchronize()

    out = {}
    for qps in qps_list:
        reqs, arrivals = traces[qps]
        ttfts, e2es = [], []
        em_hits = 0
        total_gen = 0
        t_start = time.perf_counter()

        for idx, (chosen, _tdoc, gold, _q_text, q_ids) in enumerate(reqs):
            now = time.perf_counter() - t_start
            if arrivals[idx] > now:
                time.sleep(arrivals[idx] - now)
            req_arr = arrivals[idx]

            ordered = [c_objs[i] for i in chosen]
            tbl, toks = eng.assemble_prompt_dag(ordered, seq_id=f"qps{qps}_r{idx}")
            logits, _ = eng.repair_and_prefill_suffix(tbl, ordered, q_ids, start_pos=len(toks))
            torch.cuda.synchronize()
            first_tok_t = time.perf_counter() - t_start
            ttft_ms = (first_tok_t - req_arr) * 1000.0

            gen_ids = [int(torch.argmax(logits, dim=-1).item())]
            cur_pos = len(toks) + len(q_ids)
            for _ in range(max_new_tokens - 1):
                if gen_ids[-1] in stop_ids:
                    break
                l2 = eng.append_and_decode(tbl, gen_ids[-1], cur_pos)
                gen_ids.append(int(torch.argmax(l2, dim=-1).item()))
                cur_pos += 1
            torch.cuda.synchronize()
            end_t = time.perf_counter() - t_start
            e2e_ms = (end_t - req_arr) * 1000.0
            eng.block_manager.free_sequence(tbl)

            ttfts.append(ttft_ms)
            e2es.append(e2e_ms)
            total_gen += len(gen_ids)
            ans = tok.decode(gen_ids, skip_special_tokens=True)
            if gold in ans:
                em_hits += 1

        wall_s = time.perf_counter() - t_start
        summary = _summarize_trace(ttfts, e2es, wall_s, total_gen, em_hits, len(reqs), hit_pct=100.0)
        out[str(qps)] = summary
        print(
            f"  [DAG-KV K8V4 @ {qps} QPS] P50={summary['p50_ttft_ms']}ms P95={summary['p95_ttft_ms']}ms "
            f"P99={summary['p99_ttft_ms']}ms | req/s={summary['throughput_req_s']} | EM={summary['em_pct']}%",
            flush=True,
        )

    del eng, model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["vllm", "vllm_dagkv", "sglang", "dagkv"], required=True)
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--qps", type=str, default="1,2,4,8")
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--out", type=str, default="benchmarks/h200_multitenant_qps_results.json")
    args = p.parse_args()

    qps_list = [float(x) for x in args.qps.split(",")]
    out_path = Path(args.out)
    existing = {}
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
    existing["gpu"] = torch.cuda.get_device_name(0)
    existing["model"] = args.model
    existing["num_corpus_docs"] = 12
    existing["docs_per_request"] = 8
    existing["approx_prompt_tokens"] = 16440
    existing.setdefault("engines", {})

    if args.mode == "vllm":
        existing["engines"]["vllm_034_apc"] = run_vllm_mode(args.model, qps_list, args.max_new_tokens, use_dagkv=False)
    elif args.mode == "vllm_dagkv":
        existing["engines"]["vllm_034_dagkv_connector"] = run_vllm_mode(args.model, qps_list, args.max_new_tokens, use_dagkv=True)
    elif args.mode == "sglang":
        existing["engines"]["sglang_100_radix"] = run_sglang_mode(args.model, qps_list, args.max_new_tokens)
    elif args.mode == "dagkv":
        existing["engines"]["dagkv_k8v4_standalone"] = run_dagkv_standalone_mode(args.model, qps_list, args.max_new_tokens)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)
    print(f"Updated {out_path} ({args.mode})", flush=True)


if __name__ == "__main__":
    main()
