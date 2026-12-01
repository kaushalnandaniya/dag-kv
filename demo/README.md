---
title: DAG-KV Interactive Playground
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
license: apache-2.0
---

# DAG-KV Interactive Playground (Hugging Face Spaces)

Live interactive demo of **DAG-KV** — Position-Decoupled Graph KV Caching with Query-Side Adjoint RoPE, Query-Guided Global LSE Bridge Repair, GQA-Grouped Split-KV Prefill, Prompt-Lookup Speculative Decoding, and AST-Delta IDE Code Caching.

## Run Locally

```bash
pip install -e . gradio
python demo/app.py --model Qwen/Qwen2.5-3B-Instruct --quantization k8v4
```

Pass `--cpu-demo` (or run on a CPU-only Space) to launch the interactive AST-Delta + Prefix-Tree vs. DAG-KV cache simulation without requiring GPU weights.
