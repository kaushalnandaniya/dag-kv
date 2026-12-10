# DAG-KV `v0.10`: Position-Decoupled Graph KV Caching for Standard Transformers, DeepSeek MLA & Frontier `Qwen4-35B-A3B` Hybrid MoE

Standard LLM prefix caches (vLLM APC, SGLang RadixAttention) collapse to **0% cache hit rate** whenever retrieved RAG passages are reordered or a single function near the top of a file is edited.

**DAG-KV `v0.10`** solves order-invariant KV reuse across **all three modern LLM architectures** — standard GQA Transformers, absorbed DeepSeek MLA, and frontier hybrid Gated-DeltaNet + QSA MoE models (`Qwen/Qwen4-35B-A3B`):

1. **Frontier `Qwen/Qwen4-35B-A3B-FP8` Hybrid Engine (`HybridDeltaNetDAGKVEngine`):**
   - Computes exact WY/UT associative affine state operators $(M_c, \Delta_c)$ for all 30 Gated-DeltaNet linear layers ($S_{\text{next}} = M_c S_{\text{prev}} + \Delta_c$), exact Partial Adjoint RoPE + bit-exact QSA indexer re-compression for all 10 sparse-attention layers, and Selective Conflict Replay (`2.6%` conflict tokens).
   - Live on a single **NVIDIA H200 NVL (141 GB)** on a brutal 30-item multimodal corpus (22 real code/service files + 5 live noisy Whisper GPU ASR voice memos with contradictory overrides + K8s/Slack logs, ~9.6K tokens): **`24/24 (100%)`** across all 4 chaos permutations (**`4.23×`** TTFT / **`1.66×`** E2E vs Dense; **`13.06×`** pure-associative TTFT) and **`4/4 (100%, 0 stale leaks)`** on live AST edits + voice patch #5 (**`13.13×`** TTFT / **`2.24×`** E2E, `0` replayed tokens).
2. **Production Storage & Override Hardening:**
   - Lazy NVMe auto-spill on LRU eviction (`DiskKVCache(lazy_spill=True)`) with `protected_chunks` cold-reload pinning (`0` block leaks under tight-VRAM thrash).
   - Domain-agnostic conflict-aware temporal override resolution (`detect_conflicting_override_chunks`) + smooth length-scaled structural bridge floors.
3. **Zero-Fork Production Serving (`vLLM`, `SGLang`, `100GbE RoCE`, `256K` Context Parallel):**
   - Beats live H200 `vLLM 0.34.0` APC (`4.77×`), `SGLang 1.0.0` Radix (`4.29×`), and CacheBlend-15% on LongBench (`N=111`, `40.70` vs `40.36` @ `2.10×` faster).
   - Zero-fork `DAGKVvLLMConnector` CoW Bridge (`100%` EM at `5.11×–6.88×`), `DAGKVSGLangRadixAdapter` (`32.95 GB/s`), Split-KV Triton DeepSeek MLA (`14.59×`, `8.89×` KV compression), `256K` dual-GPU `ContextParallelAdjointEngine`, and live 2-node `100GbE RoCE` RDMA (`10.44 GB/s`).

## Try `dag-kv` in 30 Seconds

```bash
pip install -U dag-kv
dag-kv info
```

```python
from dag_kv import DAGKVModelWrapper

dag = DAGKVModelWrapper.from_pretrained("Qwen/Qwen2.5-3B-Instruct", quantization="k8v4")
doc_a = dag.prefill_chunk("### FILE: db.py\nPrimary datastore: PostgreSQL 16 on port 5432.\n")
doc_b = dag.prefill_chunk("### FILE: auth.py\nAuth uses RS256 JWT tokens signed by kms-prod-09.\n")

# 100% KV reuse in ANY order:
print(dag.generate([doc_b, doc_a], prompt_suffix="\nQuestion: Which database and port are used?\nAnswer:"))
```

Repo: https://github.com/kaushalnandaniya/dag-kv | Docs: https://kaushalnandaniya.github.io/dag-kv/ | Paper: `paper/dag_kv_arxiv_preprint.pdf`
