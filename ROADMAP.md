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

## Shipped — `v0.5.0` (Current PyPI Release — Adoption & Ecosystem)
- [x] **DeepSeek MLA Decoupled Adjoint RoPE:** Apply $\mathcal{R}(-\Delta_b)$ strictly to the decoupled RoPE slice ($k_R$) while leaving compressed latent KV ($c_{KV}$) untouched
- [x] **CUDA Graph Decode Runner:** Static-buffer CUDA Graph capture/replay for low-latency GPU decode
- [x] **Ecosystem Integrations:** LangChain, LlamaIndex, and Model Context Protocol (MCP) server (`dag-kv mcp`)
- [x] **Optional Tree-sitter Backend:** Exact multi-language AST chunking when `tree-sitter` is installed
- [x] **Developer Experience:** `examples/` cookbook, interactive visualizer, Google Colab T4 notebook, Grafana dashboard, Docker Compose stack, and MkDocs docs site
- [ ] **Zero-Fork vLLM v1 E2E Plugin CI:** End-to-end multi-document RAG verification inside live `vllm serve`
- [ ] **Modern GPU Benchmarks:** Verified Ampere/Ada/Hopper (`A100`, `4090`, `H100`) BF16/FP8 Tensor Core numbers
- [ ] **Head-to-Head Public Benchmark Suite:** Apples-to-apples LongBench, RULER (4K–32K), and RepoBench comparison vs. vLLM APC, SGLang RadixAttention, and CacheBlend

---

## Planned — `v0.6.0` (Research & Local Dev)
- [ ] **Apple Silicon MLX / Metal Kernel Backend** for native M2/M3/M4 acceleration
- [ ] **Tensor Parallelism (TP)** alongside Pipeline Sharding for 32B–70B models
- [ ] **8-Page arXiv Preprint** (`cs.CL` / `cs.DC`) + single-command paper reproduction harness
- [ ] **Paged FP8 Tensor Core Prefill** (`sm_89` / `sm_90` `tl.dot` E4M3)

---

## Planned — `v1.0.0` (Cluster-Scale DAG KV Fabric)
- [ ] **Distributed Tier-3 KV Fabric** over Redis, S3, NIXL, and RDMA for multi-node shared canonical pools
- [ ] **OpenTelemetry Tracing** + production autoscaling metrics
- [ ] **Frozen Wire & On-Disk Schemas** with backwards-compatibility guarantees for `DiskKVCache` and HTTP/vLLM APIs

---

Have a feature request or want to own a milestone? Open a GitHub Issue or check our [`CONTRIBUTING.md`](CONTRIBUTING.md)!
