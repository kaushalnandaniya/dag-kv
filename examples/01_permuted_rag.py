#!/usr/bin/env python3
"""Example 01: 100% KV Reuse Across Dynamically Permuted RAG Documents."""

import argparse
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from dag_kv import patch_hf_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--quantization", default="k8v4", choices=["none", "int8", "k8v4", "int4", "fp8"])
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if device.startswith("cuda") and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(0)[0] >= 8
        else (torch.float16 if device.startswith("cuda") else torch.float32)
    )

    print(f"Loading {args.model} on {device} (quantization={args.quantization})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dev_map = None if device == "cpu" else device
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map=dev_map)
    if device == "cpu":
        model = model.to("cpu")
    model = model.eval()

    dag = patch_hf_model(
        model,
        tokenizer,
        quantization=args.quantization,
        block_size=16,
        bridge_strategy="submodular",
        bridge_top_k=0.04,
    )

    docs = {
        "auth": "### FILE: auth.py\nAuthentication uses RS256 JWT tokens signed by KMS key `kms-prod-auth-09` with a 15-minute TTL.\n",
        "db": "### FILE: database.py\nPrimary datastore is PostgreSQL 16 running on `pg-primary.internal:5432` with PgBouncer pooling.\n",
        "cache": "### FILE: cache.py\nSession state and rate limits are stored in Redis Cluster 7.2 with 300s sliding expiration.\n",
    }

    # 1. Prefill each document ONCE in canonical position-zero storage
    t0 = time.perf_counter()
    chunks = {k: dag.prefill_chunk(text) for k, text in docs.items()}
    print(f"Canonicalized 3 documents once in {(time.perf_counter() - t0)*1000:.1f} ms")

    # 2. Query across TWO completely different permutations with 100% KV cache reuse!
    permutations = [
        (["auth", "db", "cache"], "\nQuestion: Which database engine and port are used? Answer concisely.\nAnswer:"),
        (["cache", "auth", "db"], "\nQuestion: What JWT signing algorithm and key ID are used? Answer concisely.\nAnswer:"),
    ]
    for order, question in permutations:
        t1 = time.perf_counter()
        ans = dag.generate([chunks[k] for k in order], prompt_suffix=question, max_new_tokens=24)
        ms = (time.perf_counter() - t1) * 1000.0
        clean_ans = ans.split("### FILE:")[0].strip().splitlines()[0].strip() if ans.strip() else ans.strip()
        print(f"\nOrder {order} ({ms:.1f} ms, 100% KV hit):")
        print(f"  -> {clean_ans}")


if __name__ == "__main__":
    main()
