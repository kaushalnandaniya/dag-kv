---
title: DAG-KV Interactive Playground
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Position-Decoupled Graph KV Cache Interactive Playground
---

# ⚡ DAG-KV Interactive Playground

Interactive playground for **[DAG-KV](https://github.com/kaushalnandaniya/dag-kv)** (`pip install dag-kv`) — **Position-Decoupled Graph KV Caching** for Transformers, DeepSeek MLA, and Hybrid Linear-Attention MoE models (`Qwen4-35B-A3B`).

## What You Can Try Live (CPU Space — Zero GPU Required)

1. **Permuted Multi-Doc RAG (Prefix-Tree vs. DAG-KV + Live LSE Probe):** Reorder cached chunks freely and watch standard Prefix Trees drop to **0% hit rate** while DAG-KV maintains **100% zero-copy hit rate** with live `LSEProbe` sparse bridge repair budgets (`~4%` CoW repair).
2. **Live IDE AST-Delta Editor:** Edit any function (even at line 1) and run `ASTCodeChunker` live to inspect function-level cache reuse vs. prefix invalidation.
3. **Live `Qwen4-35B-A3B` Hybrid DeltaNet & Partial Adjoint RoPE Verifier:** Runs `compute_gated_deltanet_chunk_operator` (Theorem 4) and `apply_partial_rope_delta` (Theorem 1) live in PyTorch on arbitrary chunk permutations and compares directly against exact sequential recurrence (`max |Δ| < 1e-4`).
4. **Verified H200 Benchmarks (`v0.10.1`):** Explore H200 NVL benchmarks across `Qwen4-35B-A3B-FP8`, `Qwen2.5-32B`, `vLLM 0.34`, `SGLang 1.0`, `DeepSeek MLA`, and `100GbE RoCE RDMA`.

## Links

- **GitHub:** https://github.com/kaushalnandaniya/dag-kv
- **PyPI:** `pip install dag-kv` (https://pypi.org/project/dag-kv/)
- **Documentation:** https://kaushalnandaniya.github.io/dag-kv/

## Run Locally with GPU Weights

```bash
pip install dag-kv gradio
python demo/app.py --model Qwen/Qwen2.5-3B-Instruct --quantization k8v4
```
