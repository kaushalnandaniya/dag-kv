---
title: DAG-KV Interactive Playground
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: apache-2.0
short_description: Position-Decoupled Graph KV Cache Interactive Playground
---

# ⚡ DAG-KV Interactive Playground

Zero-cold-start interactive playground for **[DAG-KV](https://github.com/kaushalnandaniya/dag-kv)** (`pip install dag-kv`) — **Position-Decoupled Graph KV Caching** for standard GQA Transformers, absorbed DeepSeek MLA, and frontier hybrid Gated-DeltaNet + QSA MoE models (`Qwen4-35B-A3B`).

Runs **live in your browser** (zero server latency, zero queue):
1. **Permuted Multi-Doc RAG + Live `LSEProbe`:** Reorder chunks freely and watch Prefix Trees collapse to `0%` while DAG-KV holds `100%` zero-copy cache reuse.
2. **Live IDE AST-Delta Editor:** Edit line 1 of a file and compare AST function-level reuse against prefix invalidation live.
3. **Live `Qwen4-35B-A3B` Theorem 4 & Partial Adjoint RoPE Verifier:** Runs exact affine Gated-DeltaNet chunk operator composition `(M_c, Δ_c)` and SO(2) Partial Adjoint RoPE against token-by-token ground truth in real Float64 math.
4. **Verified NVIDIA H200 NVL Benchmarks (`v0.10.1`):** Full tables, 300-DPI figures, and raw `Qwen4-35B-A3B-FP8` JSON telemetry.

- **GitHub:** https://github.com/kaushalnandaniya/dag-kv
- **PyPI:** https://pypi.org/project/dag-kv/
- **Docs:** https://kaushalnandaniya.github.io/dag-kv/
