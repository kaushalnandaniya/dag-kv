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

## Shipped — `v0.6.1` (GQA-SplitKV Prefill, Speculative Decoding, Native vLLM Backend & Async RDMA)
- [x] **GQA-Grouped Split-KV Tiled Prefill (`triton_gqa_prefill.py`):** Packs `BLOCK_Q × GQA_GROUP` into `BLOCK_M=64` with Split-KV causal reduction (`FP16`, `INT8`, `K8V4`), accelerating live head-to-head vs. `vllm 0.6.6.post1` APC to **4.05×** on permuted 2.7K RULER (`93.7 ms` vs `379.4 ms`, `3/3 EM`), **2.89×** on live IDE edits (`147.7 ms` vs `427.2 ms`), and **`54.0 ms`** on same-order prefix hits (within `2.1 ms` of C++ vLLM); scales to **16K context** (`75.86 ms` FP16 / `96.16 ms` K8V4 at `Q=32`, 36 layers)
- [x] **Query-Guided Global LSE (Neural-IDF) & Hybrid Prefix-Chain Bypass:** Boosts permuted 2.7K RULER at 4% bridge budget to **3/3 (100%) EM across FP16, INT8, and K8V4**, with zero-leak CoW prefix bypass (`4.11×` faster same-order TTFT than `v0.6.0`)
- [x] **Prompt-Lookup Speculative Decoding & Batched Ragged Prefill (`speculative.py`, `scheduler.py`):** Zero-VRAM n-gram drafter + `verify_draft_tokens()` hitting **`104.28 tok/s`** (**`1.77×`** faster, `3.36 tok/step`, 100% lossless) and batched multi-request suffix prefill (**`2.54×`** at `B=4`)
- [x] **Native vLLM Adjoint `AttentionBackend` (`DAGKVvLLMAttentionBackend`):** Subclasses real `vllm.attention.backends.abstract.AttentionImpl` (`DAG_KV_ADJOINT`), live-verified on `vllm 0.6.6.post1` GPU (`max_diff = 3.05e-5`)
- [x] **Async CUDA-Stream Tier-3/4 Prefetcher & RDMA/NIXL/UCX/P2P Store (`async_prefetch.py`, `rdma_store.py`):** Dedicated CUDA-stream pinned DMA (`1.79×` NVMe→GPU overlap) + `NIXLRDMAKVStore` (`5.25 GB/s` dual-GPU `cuda:0 → cuda:1` direct tensor transfer)
- [x] **Interactive Gradio / Hugging Face Spaces Playground (`demo/app.py`) & `v0.6.1` Scaling Suite (`benchmarks/bench_v061_suite.py`):** 3-tab live UI (Permuted RAG + Speculative, AST-Delta Editor, Benchmark Explorer) + `118/118` passing GPU tests

---

## Shipped — `v0.6.2` (Flagship Hopper H200 + Blackwell RTX PRO 6000 Validation & Live `vLLM 0.34.0` Head-to-Head)
- [x] **Real Hopper H200 NVL (141 GB, `sm_90`) & Blackwell RTX PRO 6000 (96 GB, `sm_120`) Native FP8 Tensor Cores:** Fixed Triton `3.7.0` `fp8e4nv` typed-zero loading, hoisted per-row FP8 query scaling inside `if delta != prev_delta:`, verified exact parity (`max_diff = 0.000824` prefill / `0.000031` decode) on BOTH Hopper and Blackwell, and verified `transformers 4.57+` (`head_dim=None`) compatibility
- [x] **Live Head-to-Head vs. Production `vLLM 0.34.0` APC on NVIDIA H200 (141 GB):** Beats `vLLM 0.34.0` by **4.77×** (`102.1 ms` vs `487.1 ms`) on `Qwen2.5-14B` `9.2K` permuted RULER, **4.00×** (`292.2 ms` vs `1,168.9 ms`) at `18.5K`, **2.21×** on Live IDE edits (`92.7%` reuse), and **even beats `vLLM 0.34.0` on `Qwen2.5-3B` Same-Order Prefix Hits** (`25.0 ms` vs `32.3 ms` at `18.5K`) — `3/3 (100%)` EM on every row
- [x] **36.8K–64K Long-Context & 14B Scaling on H200 + Blackwell:** `Qwen2.5-14B` `36.8K` Permuted RULER reaches **5.15×** (`860.3 ms` vs `4,432.8 ms`, `3/3 EM`) in Native FP8 and **71.6×** (`61.9 ms`) on Same-Order Bypass; `Qwen2.5-14B` Speculative Decoding hits **`352.1 tok/s` (`5.04×`, `39/39` acceptance, 100% lossless)**; Blackwell `sm_120` 64K GQA-SplitKV hits **`33.27 ms` (K8V4, `1.44×` faster than FP16)** and DeepSeek-V3 MLA hits **`107×` (`2.00 ms` @ 16K, `8.01 ms` @ 64K)**
- [x] **True 2-Node Cross-Architecture Cluster KV Fabric (`gpunode2` H200 → `gpunode1` Blackwell):** Verified live over `192.168.10.0/24` (`0.21 ms` RTT) — `4/4` remote hits (`69.63 MB`) transferred at **`99.9 MB/s`** end-to-end with zero prefill on Blackwell

---

## Shipped — `v0.7.0` (External Baselines, DeepSeek-V2-Lite MLA, 32B Scaling, vLLM v1 & 100GbE RoCE RDMA)
- [x] **Standardized Real LongBench (`N=111`) vs. CacheBlend HKVD `15%` (`benchmarks/bench_longbench_cacheblend.py`):** Evaluated on `Qwen2.5-14B-Instruct` (K8V4) across HotpotQA, 2WikiMultihopQA, MuSiQue, and RepoBench-P on NVIDIA H200 — DAG-KV (`4% → 1.5%`) achieves **`40.70` macro avg**, outperforming CacheBlend-15% (`40.36`) at **`2.10×` lower TTFT** (`88.3 ms` vs. `185.7 ms`; up to `3.70×` faster on MuSiQue) and **`4.65×` faster than Dense Oracle** (`410.3 ms`; up to `10.06×` on MuSiQue)
- [x] **Live 3-Way H200 Production Head-to-Head (`vLLM 0.34.0` APC vs. `SGLang 1.0.0` RadixAttention vs. DAG-KV):** DAG-KV outperforms live `SGLang 1.0.0` (FA3 + FlashInfer + Prefill CUDA Graphs) by **`2.27×–2.76×`** on `Qwen2.5-3B` and **`4.29×` (`9.2K`) / `3.42×` (`18.5K`)** on `Qwen2.5-14B` permuted RULER (`3/3 EM`), while matching SGLang within `0.47 ms` on `18.5K` same-order prefix hits (`25.04 ms` vs `24.57 ms`)
- [x] **Native `vLLM v1` (`0.8+`/`0.34.0`) Plugin Upgrade & Live GPU Verification:** Upgraded `DAGKVvLLMConnector` to full 7-method `KVConnectorBase_V1` lifecycle + `DAGKVConnectorMetadata` and `DAGKVvLLMAttentionBackend` to `vllm.v1.attention.backend.AttentionBackend` + `DAGKVAttentionMetadataBuilder` — verified live on H200 `vLLM 0.34.0` (`0.0` KV roundtrip max diff, `0.000488` AttentionImpl parity)
- [x] **Live 2-Node 100GbE RoCE Direct RDMA (`NCCLRDMAKVStore` + `BinaryStreamKVStore`):** Benchmarked live over physical Broadcom Thor `100 Gb/s` RoCE NICs (`bnxt_re0`, GID 0) from Hopper H200 (`gpunode2`) → Blackwell RTX PRO 6000 (`gpunode1`): **`10.44 GB/s` (`83.50 Gbps`, `91.8%` of `91.0 Gbps` `ib_write_bw` ceiling, `107×` faster than HTTP, bit-exact checksum verified)**
- [x] **Real `DeepSeek-V2-Lite-Chat` Absorbed MLA Engine (`DeepSeekMLADAGKVEngine`):** Full end-to-end absorbed-weight `W_UK`/`W_UV` MLA engine with isometric interleaved-to-half RoPE permutation, Triton MLA decode, and **Latent-Space Query-Guided CoW MLA Bridge Repair** — **`8.89×` native KV compression**, **`3/3 (100%)` EM** on permuted 6-doc RAG (vs `1/3` isolated `0%`), and **`8.48×` faster prefill at `32.0K`** (`199.8 ms` vs `1,695.1 ms`)
- [x] **32B-Class Single-H200 Scaling (`Qwen/Qwen2.5-32B-Instruct`, 64 GB FP16):** Native FP8 reaches **`10.03×` (`8.4K`)**, **`8.09×` (`17.0K`)**, and **`7.00×` (`33.8K`: `963.7 ms` vs `6,741.3 ms`)** with `3/3 (100%)` EM on every context length, plus **`242.0 tok/s` (`6.50×`, `40` accepted draft tokens, 100% lossless)** Prompt-Lookup speculative decoding
- [x] **Camera-Ready arXiv LaTeX Preprint & Launch Kit:** Compiled 10-page arXiv PDF (`paper/dag_kv_arxiv_preprint.pdf`), upload-ready tarball (`paper/dag_kv_arxiv.tar.gz`), refreshed ReportLab PDF (`paper/dag_kv_paper.pdf`), `CHANGELOG.md`, `docs/launch_post.md`, and Hugging Face Spaces `demo/requirements.txt`

---

## Shipped — `v0.8.0` (Production Serving Systems: Triton MLA Prefill, Live vLLM v1 Segment Connector, Multi-Tenant QPS & Disaggregated `100GbE RoCE`)
- [x] **Fused Split-KV Triton Absorbed MLA Prefill Kernel (`triton_adjoint_mla_prefill_attention`):** Single `c_kv` SRAM tile reuse (`2×` less HBM traffic) + Split-KV online LSE reduction — **`14.59×` (`4K`) → `5.72×` (`16K`) → `2.35×` (`64K`)** on 27-layer `DeepSeek-V2-Lite` (H200, `max_diff ≤ 1.5e-5`, `8.89×` KV compression)
- [x] **Live Unpatched `vLLM 0.34.0` v1 Segment Cache (`DAGKVvLLMConnector`):** RFC `#42082` `4D` layouts + GPU RoPE `R(-src)` / `R(+dst)` alignment — **`0%` → `100%`** permuted segment hit and **`6.08×` / `10.90×` / `18.00×`** TTFT speedup on `Qwen2.5-14B` (`4K/8K/16K`)
- [x] **4-Way 16K Multi-Tenant Poisson QPS Serving (`Qwen2.5-14B`, H200):** `DAG-KV K8V4 + Bridge` achieves **`1.84 req/s` (`100%` EM, `2.08×–4.29×` lower P50/P99)** and `vLLM 0.34 + DAGKVConnector` achieves **`6.62 req/s` (`P99 = 1.06 s`, `20.0×` lower than `21.24 s` APC)**
- [x] **Live 2-Node `100GbE RoCE` Disaggregated Prefill → Decode (`DisaggregatedRDMAWorker`):** H200 → Blackwell (`bnxt_re0`, `337.68 MB` `K8V4` + probes @ `39.72 Gbps`) serves `18.5K` permuted queries with zero prefill at **`5.99×` warm (`98.9 ms`) / `3.58×` cold (`165.3 ms`)**

---

## Shipped — `v0.9.0` (Zero-Fork CoW Bridge Repair, `256K` Context Parallelism & Zero-Fork SGLang Adapter)
- [x] **Selective Sparse CoW Bridge Repair inside Zero-Fork `DAGKVvLLMConnector`:** Recomputes only `~3.85%–3.99%` boundary/KV-norm/Query-IDF tokens across RFC `#42082` `4D` vLLM KV caches with Llama-3 piecewise scaled RoPE support — lifting zero-fork `vLLM` permuted RULER from `0/3 → 3/3 (100% EM)` (`5.13×–6.88×` TTFT on Qwen2.5-3B, `5.11×–10.10×` & `3/3 EM` on Llama-3.2-3B)
- [x] **128K–256K+ Ultra-Long Ring / Context-Parallel Adjoint Attention (`ContextParallelAdjointEngine`):** Dynamic `eff_bias` Triton K8V4/FP16 LSE-exact distributed attention with CUDA-event stream overlap and `4.06 KB/layer` merge payload — scaling `36L` `Qwen2.5-3B` up to `262,144` tokens on dual `11 GB` RTX 2080 Ti (`1.82 GB/GPU`, `5.07×` less than FP16 which OOMs at `128K+`, `1.81×` @ `128K`, `1.51×` @ `256K`, `max_diff = 8e-6`)
- [x] **Zero-Fork SGLang RadixAttention & HiCache Permuted Adapter (`DAGKVSGLangRadixAdapter`):** Sub-tree segment matching + GPU `R(-src)`/`R(+dst)` alignment for `MHATokenToKVPool` (`32.95 GB/s` @ 16K) and DeepSeek `MLATokenToKVPool` (`31.74 GB/s` @ 32K, `0.0` `c_kv` latent drift)
- [x] **v0.8.x Ergonomics & Polish:** `patch_hf_model(..., device=..., dtype=...)` kwargs, Gradio 5/6 compatibility in `demo/app.py`, grouped weekly Dependabot PRs, and `tests/test_v09_flagship.py`

---

## Shipped — `v0.10.0` / `v0.10.1` (Frontier `Qwen4-35B-A3B` Hybrid DeltaNet + QSA MoE, Lazy LRU Spill & Launch Polish)
- [x] **Hybrid Gated-DeltaNet + Full/QSA Attention Engine (`HybridDeltaNetDAGKVEngine`):** Exact WY/UT associative affine operators `(M_c, Delta_c)` across 30 linear layers + Partial Adjoint RoPE & bit-exact QSA indexer re-compression across 10 sparse-attention layers + 1-indexed PLE state restoration + Selective Conflict Replay — live-verified on **`Qwen/Qwen4-35B-A3B-FP8`** (H200 NVL: **`24/24 (100%)`** chaos orders @ **`4.23×`** TTFT / **`1.66×`** E2E; **`4/4 (100%, 0 stale leaks)`** live AST edit @ **`13.13×`** TTFT / **`2.24×`** E2E; **`13.06×–13.48×`** pure-associative TTFT)
- [x] **Lazy Auto-Spill on LRU Eviction & Conflict-Aware Temporal Override Resolution:** `DiskKVCache(lazy_spill=True)` with `protected_chunks` cold-reload pinning + domain-agnostic `detect_conflicting_override_chunks` & smooth structural bridge floors across `DAGKVEngine`, `ShardedDAGKVEngine`, and `DAGKVvLLMConnector`
- [x] **End-User Launch Polish (`v0.10.1`):** Auto-BF16 on `sm_80+` GPUs and `Qwen4MoeForConditionalGeneration` routing in `AutoDAGKVEngine.from_pretrained` / `DAGKVModelWrapper.from_pretrained`, multi-GPU `ShardedDAGKVEngine` kwarg filtering, CLI `--bridge-strategy` + `lazy_spill=True` + hybrid guard, and refreshed launch README & docs

---

## Future Hardware & Ecosystem Milestones (`v1.0.0+`)
- [ ] **Custom Triton Paged-Attention vLLM/SGLang Kernel Dispatch at Decode:** Execute SRAM Query-Side Adjoint RoPE directly inside live `vLLM` / `SGLang` attention workers with zero HBM key re-rotation copy
- [ ] **2-Node H200 ↔ Blackwell NVLink/100GbE RoCE Context Parallelism:** Benchmark `ContextParallelAdjointEngine` up to `512K–1M` tokens over NCCL + `100GbE RoCE` RDMA
- [ ] **Apple Silicon M2/M3/M4 Physical Profiling:** Direct hardware benchmarking of `mlx_backend.py` on physical Apple Silicon machines
- [ ] **Upstream PRs & Native Framework Packages:** Official `vllm-dag-kv` and `sglang-dag-kv` community plugin releases

---

Have a feature request or want to own a milestone? Open a GitHub Issue or check our [`CONTRIBUTING.md`](CONTRIBUTING.md)!
