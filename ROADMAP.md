# DAG-KV Public Roadmap

DAG-KV aims to make **position-decoupled, order-invariant KV caching** a standard primitive across open-source LLM serving engines, coding assistants, and RAG pipelines.

---

## Shipped — `v0.4.0`
- [x] Zero-duplication pool-backed `CanonicalChunk` + weakref LRU eviction sync
- [x] GQA-grouped & Split-KV (FlashDecoding) Triton decode kernels (`FP16`, `BF16`, `FP8`, `INT8`, `K8V4`, `INT4`)
- [x] Tiled `BLOCK_M=16` Batched Adjoint Prefill (`append_and_prefill_tokens`) & speculative verification (`verify_draft_tokens`)
- [x] Exact Layer-1 $Q_1$ RoPE-aware LSE probing + 1D NMS submodular, adaptive, and pyramid bridge repair
- [x] First-class multi-GPU `ShardedDAGKVEngine` with dual-GPU Ping-Pong overlap
- [x] Model adapters for Qwen-2/2.5/3, Llama-2/3, Mistral, Gemma-2 (softcapping + SWA), DeepSeek
- [x] Multi-language `ASTDeltaCache` & Markdown/sliding document chunkers
- [x] 3-tier HBM → `PinnedCPUPool` → model-namespaced NVMe `DiskKVCache` with lazy spill & LRU quotas
- [x] Interleaved async OpenAI/SSE serving (`/v1/chat/completions`, `/v1/cache/*`, Prometheus `/metrics`)
- [x] vLLM `DAGKVvLLMKVConnector` & `DAGKVvLLMAttentionAdapter` plugins

---

## Shipped — `v0.5.0` (Adoption & Ecosystem)
- [x] **DeepSeek MLA Decoupled Adjoint RoPE:** Apply $\mathcal{R}(-\Delta_b)$ strictly to the decoupled RoPE slice ($k_R$) while leaving compressed latent KV ($c_{KV}$) untouched
- [x] **CUDA Graph Decode Runner:** Static-buffer CUDA Graph capture/replay (**2.17× faster** B=1 K8V4 decode at **63.6 tok/s**, `0.000000` max diff)
- [x] **Ecosystem Integrations:** LangChain, LlamaIndex, and Model Context Protocol (MCP) server (`dag-kv mcp`)
- [x] **Optional Tree-sitter Backend:** Exact multi-language AST chunking verified live with `tree-sitter-language-pack` (TypeScript, Rust, Go, etc.)
- [x] **Developer Experience:** `examples/` cookbook, interactive visualizer, Google Colab T4 notebook, Grafana dashboard, Docker Compose stack, and live MkDocs docs site

---

## Shipped — `v0.6.0` (Full End-to-End Production Stack)
- [x] **Zero-Fork vLLM General Plugin (`vllm.general_plugins`):** Auto-registered `DAGKVvLLMConnector` subclassing real `KVConnectorBase` (vLLM v0 & v1 lifecycle, live-verified bit-exact roundtrip against `vllm 0.6.6.post1`)
- [x] **Fused Triton DeepSeek MLA Kernel (`triton_mla_adjoint_attn.py`):** Expanded & absorbed DeepSeek-V3 compressed latent (`d_c=512, d_r=64`) decode — **152.5× faster** than PyTorch (`1.152 ms`, `1e-6` max diff on RTX 2080 Ti)
- [x] **Live Head-to-Head vs. Real vLLM APC (`benchmarks/bench_vs_vllm_apc.py`):** Beats live `vllm 0.6.6.post1` APC on permuted 2.7K RULER TTFT and live IDE edits (`92.7%` AST reuse)
- [x] **In-Process Megatron Tensor Parallelism (`TensorParallelDAGKVEngine`):** Live-verified TP=2 on dual RTX 2080 Ti (`max_diff = 4.9e-4`, `100%` top-1 agreement, ½ KV pool per GPU)
- [x] **4-Tier Cluster KV Fabric (`dag_kv/persistence/remote_store.py`):** Zero-dependency `dag-kv cache-node` daemon + `SharedHTTPKVStore`, `RedisKVStore`, `S3KVStore`, and Tier-4 `DiskKVCache` integration (live-verified zero-prefill cross-GPU sharing)
- [x] **Frozen On-Disk & Wire Schema v1 (`SCHEMA_VERSION = "1.0"`):** Automatic legacy v0.x migration and incompatible-major rejection
- [x] **OpenTelemetry Distributed Tracing (`dag_kv/observability/tracing.py`):** Real OTel span instrumentation with graceful no-op fallback
- [x] **Apple Silicon MLX Backend (`mlx_backend.py`) & Ada/Hopper Native FP8 Tensor Core Prefill (`sm_89+`):** Implemented and routed automatically via `dispatch.py`
- [x] **Self-Contained arXiv LaTeX Package (`paper/arxiv/main.tex` + `references.bib`):** Full mathematical proofs (Theorems 1–3) + refreshed 3-page PDF (`paper/dag_kv_paper.pdf`)

---

## Completed — `v0.6.1` (GQA-SplitKV Prefill, Speculative Decoding, Native vLLM Backend & Async RDMA)
- [x] **GQA-Grouped Split-KV Tiled Prefill (`triton_gqa_prefill.py`):** Packs `BLOCK_Q × GQA_GROUP` into `BLOCK_M=64` with Split-KV causal reduction (`FP16`, `INT8`, `K8V4`), accelerating live head-to-head vs. `vllm 0.6.6.post1` APC to **4.05×** on permuted 2.7K RULER (`93.7 ms` vs `379.4 ms`, `3/3 EM`), **2.89×** on live IDE edits (`147.7 ms` vs `427.2 ms`), and **`54.0 ms`** on same-order prefix hits (within `2.1 ms` of C++ vLLM); scales to **16K context** (`75.86 ms` FP16 / `96.16 ms` K8V4 at `Q=32`, 36 layers)
- [x] **Query-Guided Global LSE (Neural-IDF) & Hybrid Prefix-Chain Bypass:** Boosts permuted 2.7K RULER at 4% bridge budget to **3/3 (100%) EM across FP16, INT8, and K8V4**, with zero-leak CoW prefix bypass (`4.11×` faster same-order TTFT than `v0.6.0`)
- [x] **Prompt-Lookup Speculative Decoding & Batched Ragged Prefill (`speculative.py`, `scheduler.py`):** Zero-VRAM n-gram drafter + `verify_draft_tokens()` hitting **`104.28 tok/s`** (**`1.77×`** faster, `3.36 tok/step`, 100% lossless) and batched multi-request suffix prefill (**`2.54×`** at `B=4`)
- [x] **Native vLLM Adjoint `AttentionBackend` (`DAGKVvLLMAttentionBackend`):** Subclasses real `vllm.attention.backends.abstract.AttentionImpl` (`DAG_KV_ADJOINT`), live-verified on `vllm 0.6.6.post1` GPU (`max_diff = 3.05e-5`)
- [x] **Async CUDA-Stream Tier-3/4 Prefetcher & RDMA/NIXL/UCX/P2P Store (`async_prefetch.py`, `rdma_store.py`):** Dedicated CUDA-stream pinned DMA (`1.79×` NVMe→GPU overlap) + `NIXLRDMAKVStore` (`5.25 GB/s` dual-GPU `cuda:0 → cuda:1` direct tensor transfer)
- [x] **Interactive Gradio / Hugging Face Spaces Playground (`demo/app.py`) & `v0.6.1` Scaling Suite (`benchmarks/bench_v061_suite.py`):** 3-tab live UI (Permuted RAG + Speculative, AST-Delta Editor, Benchmark Explorer) + `118/118` passing GPU tests

---

## Future Hardware & Scale Milestones (`v1.0.0+`)
- [ ] **Modern Accelerator Silicon Benchmarks:** Direct profiling of Ada/Hopper (`RTX 4090`, `A100`, `H100`, `B200`) native FP8 Tensor Core prefill and Apple M2/M3/M4 Metal/MLX throughput on physical target hardware (auto-detection hooks live in `benchmarks/bench_v061_suite.py`)
- [ ] **Multi-Node InfiniBand / RoCE RDMA Cluster Profiling:** Multi-host NIC throughput profiling of `NIXLRDMAKVStore` over physical InfiniBand/RoCE fabric with `nixl` / `ucx-py`
- [ ] **Extended External Benchmark Matrix:** 32K–128K LongBench / RepoBench apples-to-apples comparisons against SGLang RadixAttention and CacheBlend on 80 GB GPUs

---

Have a feature request or want to own a milestone? Open a GitHub Issue or check our [`CONTRIBUTING.md`](CONTRIBUTING.md)!
