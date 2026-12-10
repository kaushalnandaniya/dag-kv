#!/usr/bin/env bash
# Turnkey DAG-KV v0.9.0 Cluster Benchmark Suite for NVIDIA H200 (141 GB) / Blackwell (96 GB)
# Run directly inside a cluster GPU allocation (no hardcoded hosts or credentials).
set -euo pipefail

echo "=== DAG-KV Cluster Runner ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv

MODELS="${DAGKV_CLUSTER_MODELS:-Qwen/Qwen2.5-32B-Instruct Qwen/Qwen2.5-14B-Instruct}"

echo "[1/4] Brutal Real-World Multimodal (Many Repo Files + Whisper Voice + Logs + Surgical Edits + CoW Bridge)..."
python3 benchmarks/bench_brutal_realworld_multimodal.py \
  --mode cluster \
  --models ${MODELS} \
  --num-repo-files 20 \
  --chars-per-file 2200 \
  --out benchmarks/cluster_brutal_results.json

echo "[2/4] v0.9.0 Flagship Suite (Zero-Fork CoW Bridge, 256K Context Parallel, Zero-Fork SGLang Radix/HiCache)..."
python3 benchmarks/bench_v09_flagship.py

echo "[3/4] Real DeepSeek-V2-Lite-Chat Absorbed MLA + Qwen2.5-32B 33.8K Native FP8..."
python3 benchmarks/bench_deepseek_mla_and_32b.py

if python3 -c "import vllm" 2>/dev/null; then
  echo "[4/4] Live Unpatched vLLM v1 E2E Connector Suite..."
  python3 benchmarks/bench_h200_vllm_v1_live_e2e.py
else
  echo "[4/4] Skipping live vLLM E2E (vllm package not present in current env)."
fi

echo "Done! Inspect benchmarks/cluster_brutal_results.json and benchmarks/v09_flagship_results.json."
