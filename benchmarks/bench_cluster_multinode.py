#!/usr/bin/env python3
"""True 2-Node Cross-Architecture Cluster KV Fabric Benchmark.

Runs across two separate physical Slurm GPU nodes connected over the cluster
interconnect (e.g., `gpunode2` NVIDIA H200 NVL -> `gpunode1` NVIDIA RTX PRO 6000
Blackwell over `192.168.10.0/24`):
  - `--role producer` (H200): starts `DAGKVCacheNodeServer`, prefills real
    `Qwen/Qwen2.5-3B-Instruct` canonical chunks in K8V4 & FP16 into Tier-4
    cluster fabric, records exact stitched reference answer + top logits,
    and writes handoff metadata.
  - `--role consumer` (RTX PRO 6000 Blackwell): connects over the physical
    network via `SharedHTTPKVStore` + `AsyncTierPrefetcher`, pulls all canonical
    chunks with ZERO prefill recomputation, measures real cross-node transfer
    latency & throughput (MB/s), executes stitched adjoint decode in permuted
    order on Blackwell, and verifies exact cross-architecture answer + logit
    agreement!
"""

import argparse
import json
from pathlib import Path
import socket
import time

import torch

if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)

from transformers import AutoModelForCausalLM, AutoTokenizer

from dag_kv import (
    AsyncTierPrefetcher,
    AutoDAGKVEngine,
    DAGKVCacheNodeServer,
    DiskKVCache,
    SharedHTTPKVStore,
)


MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
UNIT = (
    "The regional meteorology report noted steady barometric pressure across coastal stations, "
    "moderate seasonal winds, and nominal tide gauge readings throughout the quarter. "
)


def _build_docs():
    return [
        f"Log Section 0: {UNIT * 16}\n",
        f"Log Section A: {UNIT * 2}The PASSKEY_ALPHA value is 849201. {UNIT * 14}\n",
        f"Log Section 2: {UNIT * 16}\n",
        f"Log Section B: {UNIT * 2}The PASSKEY_BETA value is 371654. {UNIT * 14}\n",
    ]


def run_producer(args):
    dev = "cuda:0"
    handoff_p = Path(args.handoff)
    done_p = Path(args.done_flag)
    handoff_p.unlink(missing_ok=True)
    done_p.unlink(missing_ok=True)

    cache_dir = Path(args.scratch) / "node_a_cache"
    server_dir = Path(args.scratch) / "cluster_node_store"
    server = DAGKVCacheNodeServer(
        host="0.0.0.0",
        port=args.port,
        cache_dir=str(server_dir),
        api_key=args.token,
        max_disk_bytes=8 * 1024 ** 3,
    )
    _, bound_port = server.start_background()
    remote_url = f"http://{args.advertise_ip}:{bound_port}"
    print(f"[Producer {socket.gethostname()}] Cache node listening at {remote_url}", flush=True)

    try:
        tok = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=torch.float16, device_map=dev
        ).eval()

        remote = SharedHTTPKVStore(
            base_url=f"http://127.0.0.1:{bound_port}",
            namespace="qwen25-3b-cluster",
            api_key=args.token,
        )
        disk = DiskKVCache(cache_dir=str(cache_dir), namespace="qwen25-3b-cluster", remote_store=remote)
        eng = AutoDAGKVEngine.from_model(
            model, tok, device=dev, dtype=torch.float16,
            quantization="k8v4", max_num_blocks=2048, block_size=16,
            bridge_top_k=0.04, disk_store=disk,
        )

        docs = _build_docs()
        t0 = time.perf_counter()
        chunks = [eng.prefill_canonical_chunk(d) for d in docs]
        torch.cuda.synchronize()
        prefill_and_push_ms = (time.perf_counter() - t0) * 1000.0

        # Evaluate reference decode logits & answer on permuted order [3, 1, 2, 0]
        perm = [3, 1, 2, 0]
        ordered = [chunks[i] for i in perm]
        q_str = "\nQuestion: What are PASSKEY_ALPHA and PASSKEY_BETA?\nAnswer:"
        q_ids = tok.encode(q_str, add_special_tokens=False)

        tbl, dtoks = eng.assemble_prompt_dag(ordered, seq_id="prod_ref")
        ref_logits, _ = eng.repair_and_prefill_suffix(tbl, ordered, q_ids, start_pos=len(dtoks))
        top1_tok = int(torch.argmax(ref_logits, dim=-1).item())
        top_vals, top_idx = torch.topk(ref_logits.float().cpu(), k=16)
        eng.block_manager.free_sequence(tbl)

        _, ref_ans = eng.generate(ordered, prompt_suffix=q_str, max_new_tokens=28, temperature=0.0)

        # Compute serialized bytes in cluster store
        total_bytes = sum(p.stat().st_size for p in server_dir.rglob("*.safetensors"))

        handoff = {
            "producer_host": socket.gethostname(),
            "producer_gpu": torch.cuda.get_device_name(0),
            "producer_cc": f"sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}",
            "remote_url": remote_url,
            "namespace": "qwen25-3b-cluster",
            "chunk_ids": [c.chunk_id for c in chunks],
            "chunk_lengths": [c.length for c in chunks],
            "total_tokens": sum(c.length for c in chunks),
            "perm": perm,
            "q_str": q_str,
            "producer_prefill_push_ms": round(prefill_and_push_ms, 2),
            "total_serialized_bytes": total_bytes,
            "ref_top1_tok": top1_tok,
            "ref_top16_idx": top_idx.tolist(),
            "ref_top16_vals": [round(float(x), 5) for x in top_vals.tolist()],
            "ref_answer": ref_ans,
        }
        handoff_p.write_text(json.dumps(handoff, indent=2), encoding="utf-8")
        print(f"[Producer] Published {len(chunks)} chunks ({total_bytes / 1e6:.2f} MB) -> waiting for consumer...", flush=True)

        deadline = time.time() + 300.0
        while time.time() < deadline:
            if done_p.exists():
                print("[Producer] Consumer finished! Shutting down cache node.", flush=True)
                break
            time.sleep(1.0)
    finally:
        server.stop()


def run_consumer(args):
    dev = "cuda:0"
    handoff_p = Path(args.handoff)
    done_p = Path(args.done_flag)

    deadline = time.time() + 300.0
    while time.time() < deadline and not handoff_p.exists():
        time.sleep(1.0)
    if not handoff_p.exists():
        raise TimeoutError(f"Handoff file {handoff_p} did not appear")

    handoff = json.loads(handoff_p.read_text(encoding="utf-8"))
    print(f"[Consumer {socket.gethostname()}] Connecting to {handoff['remote_url']} (from {handoff['producer_gpu']})", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map=dev
    ).eval()

    cache_dir = Path(args.scratch) / "node_b_cache"
    remote = SharedHTTPKVStore(
        base_url=handoff["remote_url"],
        namespace=handoff["namespace"],
        api_key=args.token,
        timeout=30.0,
    )
    disk = DiskKVCache(cache_dir=str(cache_dir), namespace=handoff["namespace"], remote_store=remote)
    eng = AutoDAGKVEngine.from_model(
        model, tok, device=dev, dtype=torch.float16,
        quantization="k8v4", max_num_blocks=2048, block_size=16,
        bridge_top_k=0.04, disk_store=disk,
    )

    # Pull all canonical chunks over the physical cluster network via AsyncTierPrefetcher (ZERO prefill!)
    pf = AsyncTierPrefetcher(disk_cache=disk, device=torch.device(dev), dtype=torch.float16, max_workers=4)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    resolved = pf.prefetch_and_register(eng, handoff["chunk_ids"])
    torch.cuda.synchronize()
    fetch_and_register_ms = (time.perf_counter() - t0) * 1000.0
    pf.close()

    chunks = [resolved[cid] for cid in handoff["chunk_ids"]]
    ordered = [chunks[i] for i in handoff["perm"]]
    q_ids = tok.encode(handoff["q_str"], add_special_tokens=False)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    tbl, dtoks = eng.assemble_prompt_dag(ordered, seq_id="cons_verify")
    cons_logits, _ = eng.repair_and_prefill_suffix(tbl, ordered, q_ids, start_pos=len(dtoks))
    torch.cuda.synchronize()
    consumer_ttft_ms = (time.perf_counter() - t0) * 1000.0
    cons_top1 = int(torch.argmax(cons_logits, dim=-1).item())

    # Compare top-16 logit agreement across Hopper H200 -> Blackwell RTX PRO 6000!
    ref_idx = torch.tensor(handoff["ref_top16_idx"], dtype=torch.long)
    ref_vals = torch.tensor(handoff["ref_top16_vals"], dtype=torch.float32)
    cons_vals = cons_logits.float().cpu()[ref_idx]
    top16_max_diff = float((cons_vals - ref_vals).abs().max().item())
    eng.block_manager.free_sequence(tbl)

    _, cons_ans = eng.generate(ordered, prompt_suffix=handoff["q_str"], max_new_tokens=28, temperature=0.0)

    total_mb = handoff["total_serialized_bytes"] / (1024.0 * 1024.0)
    eff_mbps = total_mb / max(1e-6, fetch_and_register_ms / 1000.0)

    summary = {
        "producer_host": handoff["producer_host"],
        "producer_gpu": handoff["producer_gpu"],
        "producer_cc": handoff["producer_cc"],
        "consumer_host": socket.gethostname(),
        "consumer_gpu": torch.cuda.get_device_name(0),
        "consumer_cc": f"sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}",
        "model": MODEL_ID,
        "quantization": "k8v4",
        "remote_url": handoff["remote_url"],
        "num_chunks": len(chunks),
        "total_tokens": handoff["total_tokens"],
        "total_serialized_mb": round(total_mb, 2),
        "producer_prefill_push_ms": handoff["producer_prefill_push_ms"],
        "consumer_zero_prefill_fetch_register_ms": round(fetch_and_register_ms, 2),
        "effective_network_to_gpu_mb_per_s": round(eff_mbps, 1),
        "consumer_permuted_ttft_ms": round(consumer_ttft_ms, 2),
        "remote_hits": disk.remote_hits,
        "top1_token_match": (cons_top1 == handoff["ref_top1_tok"]),
        "top16_logit_max_diff": round(top16_max_diff, 5),
        "exact_passkey_match": ("849201" in cons_ans and "371654" in cons_ans),
        "producer_answer": handoff["ref_answer"],
        "consumer_answer": cons_ans,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== 2-NODE CROSS-ARCHITECTURE CLUSTER FABRIC SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    done_p.write_text("done\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=["producer", "consumer"], required=True)
    p.add_argument("--advertise-ip", type=str, default="192.168.10.2")
    p.add_argument("--port", type=int, default=9123)
    p.add_argument("--token", type=str, default="dagkv-cluster-bench-token")
    p.add_argument("--scratch", type=str, default="/tmp/dagkv_multinode")
    p.add_argument("--handoff", type=str, default="benchmarks/multinode_handoff.json")
    p.add_argument("--done-flag", type=str, default="benchmarks/multinode_done.flag")
    p.add_argument("--out", type=str, default="benchmarks/multinode_h200_to_blackwell_results.json")
    args = p.parse_args()
    if args.role == "producer":
        run_producer(args)
    else:
        run_consumer(args)


if __name__ == "__main__":
    main()
