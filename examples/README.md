# DAG-KV Examples Cookbook

Copy-pasteable, runnable examples demonstrating every major capability of **DAG-KV**.

| Example | What It Demonstrates | Run Command |
|---|---|---|
| [`01_permuted_rag.py`](01_permuted_rag.py) | 100% KV cache reuse across dynamically permuted RAG documents (`K8V4` + Submodular Bridge Repair) | `python examples/01_permuted_rag.py` |
| [`02_ide_ast_delta.py`](02_ide_ast_delta.py) | Live IDE file edit with `ASTDeltaCache` (re-prefills only the edited function) | `python examples/02_ide_ast_delta.py` |
| [`03_speculative_decoding.py`](03_speculative_decoding.py) | Speculative draft token verification (`verify_draft_tokens`) over shared canonical KV pools | `python examples/03_speculative_decoding.py` |
| [`04_streaming_openai_client.py`](04_streaming_openai_client.py) | Async OpenAI-compatible client using `/v1/cache/prefill`, SSE streaming, and `/metrics` | `python examples/04_streaming_openai_client.py` |
| [`05_vllm_kv_connector.py`](05_vllm_kv_connector.py) | Integrating `DAGKVvLLMKVConnector` & `DAGKVvLLMAttentionAdapter` with vLLM | `python examples/05_vllm_kv_connector.py` |
| [`interactive_visualizer.py`](interactive_visualizer.py) | Zero-dependency local web visualizer: drag/reorder chunks and watch live LSE bridge heatmaps | `python examples/interactive_visualizer.py` |
| [`dag_kv_colab_demo.ipynb`](dag_kv_colab_demo.ipynb) | Interactive Google Colab notebook (runs on free T4 `sm_75` GPU!) | Open in Colab |

---

## Using DAG-KV with Continue.dev / Cline / Cursor

Launch the OpenAI-compatible async server backed by `K8V4` + NVMe persistence:
```bash
dag-kv serve --host 0.0.0.0 --port 8000 \
  --model Qwen/Qwen2.5-7B-Instruct --sharded \
  --quantization k8v4 --bridge-strategy submodular --bridge-top-k 0.04 \
  --disk-cache ~/.cache/dag_kv --max-disk-gb 16
```

Point **Continue.dev** (`~/.continue/config.yaml`) at your DAG-KV server:
```yaml
models:
  - name: DAG-KV Local (Qwen2.5-7B)
    provider: openai
    model: Qwen/Qwen2.5-7B-Instruct
    apiBase: http://localhost:8000/v1
    apiKey: local-dag-kv
```

Or connect any **MCP-compatible coding agent** (Claude Code, Cursor, Cline) directly via stdio:
```bash
dag-kv mcp --model Qwen/Qwen2.5-3B-Instruct --quantization k8v4
```
