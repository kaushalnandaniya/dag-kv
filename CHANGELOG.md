# Changelog

All notable changes to **DAG-KV** are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

---

## [0.10.1] — End-User Launch Polish, Auto-BF16 / `Qwen4` Loader Fixes & Streamlined Docs

### Fixed
- **CLI (`dag_kv/cli.py`):** Accepted `lse_hybrid` alongside `submodular`/`greedy`/`adaptive` in `--bridge-strategy`, enabled `DiskKVCache(..., lazy_spill=True)` by default in `dag-kv serve`, and guarded `engine.block_manager` assignment when serving `HybridDeltaNetDAGKVEngine`.
- **Hugging Face Wrapper & Auto-Engine (`dag_kv/models/auto_engine.py`, `dag_kv/integrations/huggingface.py`):** Auto-selected `torch.bfloat16` on Ampere/Hopper/Blackwell (`sm_80+`) GPUs (preventing FP16 overflow on 14B/32B models), added `Qwen4MoeForConditionalGeneration` + `trust_remote_code` auto-loading in `from_pretrained()`, filtered multi-GPU `ShardedDAGKVEngine` kwargs cleanly in `AutoDAGKVEngine.from_model()`, and aligned `DAGKVModelWrapper` defaults (`quantization="k8v4"`, `bridge_top_k=0.04`, `max_new_tokens=64`).
- **Examples (`examples/01..03`):** Fixed CPU-safe `device_map=None`, auto-BF16 selection, and concise output formatting (fixing truncated answer in `02_ide_ast_delta.py`).

### Changed
- **Launch-Ready `README.md` & Synced Docs:** Streamlined `README.md` with Install + 3-line GPU-first Quickstart at the top and 2 clean headline benchmark tables, and synced `docs/index.md`, `docs/quickstart.md`, `docs/benchmarks.md`, `docs/deployment.md`, `docs/integrations.md`, `docs/launch_post.md`, `benchmarks/README.md`, and `ROADMAP.md` to `v0.10.1`.

---

## [0.10.0] — Frontier `Qwen4-35B-A3B` Hybrid Gated-DeltaNet + QSA MoE Engine, Lazy LRU Auto-Spill & Conflict-Aware Temporal Override Resolution

### Added
- **Hybrid Gated-DeltaNet + Full/QSA Attention Engine (`dag_kv/models/hybrid_deltanet_engine.py`, `tests/test_hybrid_deltanet.py`):**
  - Added `HybridDeltaNetDAGKVEngine`, `HybridCanonicalChunk`, `compute_gated_deltanet_chunk_operator`, and `apply_partial_rope_delta`, auto-dispatched via `AutoDAGKVEngine.from_model()` for `Qwen4-35B-A3B` / `Qwen3.5` hybrid linear-attention + sparse-attention MoE models.
  - Extracts exact per-chunk WY/UT associative affine operators `(M_c, Delta_c)` (`S_{after} = M_c @ S_{prior} + Delta_c`) across all 30 Gated-DeltaNet layers, applies exact Partial Adjoint RoPE (`rotary_dim=64` of `256`) + bit-exact QSA indexer group/tail re-compression across all 10 full-attention layers, restores 1-indexed PLE n-gram/short-conv states (`state_idx=1, 2`), and supports Selective Conflict Replay (`enable_conflict_replay=True`).
  - Live-verified on **`Qwen/Qwen4-35B-A3B-FP8`** on a single **NVIDIA H200 NVL (141 GB)** (`89.02 GB` peak VRAM, `benchmarks/bench_qwen4_35b_a3b_h200.py`, `benchmarks/h200_qwen4_35b_a3b_results.json`): achieves **`24/24 (100%)`** across all 4 brutal multimodal chaos orders (`9,626` tokens, `248` replayed conflict tokens = `2.6%`, **`4.23×`** TTFT / **`1.66×`** E2E vs Dense; **`13.06×`** pure-associative TTFT) and **`4/4 (100%, 0 stale leaks)`** on Trial 2 live AST edits + Whisper voice patch #5 (**`13.13×`** TTFT / **`2.24×`** E2E, `0` replayed tokens).
- **Gap 1 — Lazy Auto-Spill on LRU Eviction & Lossless Protected Reload (`disk_cache.py`, `block_manager.py`, `sink_canonicalizer.py`, `base_engine.py`):**
  - Added `DiskKVCache(lazy_spill=True)`, `BlockManager.evict_lru_chunk()` callback spilling evicted canonical `K8V4`/`FP8`/`INT4` chunks transparently to NVMe only on eviction (eliminating eager hot-prefill disk write overhead), and `protected_chunks` pinning during cold NVMe reload to prevent cascading self-eviction under tight VRAM (`0` block leaks, `100%` EM).
- **Gap 2 — Conflict-Aware Temporal Override Resolution & Smooth Structural Floor (`lse_probe.py`, `base_engine.py`, `sharded_engine.py`, `vllm_plugin.py`):**
  - Added domain-agnostic `detect_conflicting_override_chunks`, length-scaled smooth structural bridge floor, and pyramid protection across `DAGKVEngine`, `ShardedDAGKVEngine`, and `DAGKVvLLMConnector`, plus an exact-math SDPA fallback in `vllm_plugin.py` when CUDA 13 cuDNN SDP sublibraries mismatch.
- **Brutal Real-World Multimodal Stress Suite (`benchmarks/bench_brutal_realworld_multimodal.py`, `benchmarks/h200_brutal_realworld_results.json`, `benchmarks/brutal_realworld_results.json`):**
  - Evaluates 20 real repo files + 2 service modules + 5 live noisy Edge-TTS → Whisper GPU ASR voice memos + K8s/Slack/YAML across chaos permutations, surgical AST edits, and tight-VRAM LRU eviction thrash on H200 (`Qwen2.5-32B`, `Qwen2.5-14B`, `vLLM 0.34.0`) and Dual RTX 2080 Ti.

---

## [0.9.0] — Selective CoW Bridge Repair in Zero-Fork `vLLM`, `256K` Context Parallelism & Zero-Fork `SGLang` Radix/HiCache Adapter

### Added
- **Selective Sparse CoW Bridge Repair inside Zero-Fork `DAGKVvLLMConnector` (`dag_kv/integrations/vllm_plugin.py`):**
  - Added `enable_bridge_repair=True` (configurable `bridge_top_k`, `bridge_boundary_tokens`, `bridge_recompute_tail_blocks`), `DAGKVSegmentOp.req_id`, `select_bridge_token_positions`, `_run_sparse_cow_bridge_repair`, `_scatter_sparse_kv_positions`, and automatic piecewise Llama-3 RoPE `inv_freq` extraction (`_build_inv_freq`).
  - Lifts permuted 8-doc RULER exact-match inside zero-fork `vLLM v1` RFC `#42082` `4D [B, KVH, BS, 2*D]` KV buffers from `0/3 → 3/3 (100% EM)` (`4K`) and `1/3 → 3/3 (100% EM)` (`6K`) on `Qwen2.5-3B-Instruct` by updating only `~3.85%–3.99%` boundary/KV-norm/Query-IDF tokens in CoW shadow positions while keeping `5.13×–6.88×` TTFT speedup (`benchmarks/bench_v09_flagship.py`), and fixes `meta-llama/Llama-3.2-3B-Instruct` to `3/3 (100% EM)` at `5.11×–10.10×`.
- **Multi-GPU & Multi-Node `128K–256K+` Ring / Context-Parallel Adjoint Attention (`dag_kv/kernels/context_parallel.py`):**
  - Added `ContextParallelAdjointEngine`, `ContextParallelShardState`, `local_shard_adjoint_attention_with_lse`, and `combine_context_parallel_lse` alongside dynamic `max_abs_delta` RoPE `eff_bias`, `return_lse=True`, and CUDA-event synchronization (`trust_delta_bias=True`) across `triton_adjoint_paged_attn.py` and `triton_k8v4_paged_attn.py`, plus `KVQuantizer.quantize_k8v4` / `dequantize_k8v4`.
  - Scales 36-layer `Qwen2.5-3B` attention from `16K → 262,144 (256K)` tokens across dual RTX 2080 Ti (`cuda:0 + cuda:1`) where single-GPU FP16 (`4,608 MB` @ 128K, `9,216 MB` @ 256K) OOMs (`>10.75 GB`): `CP K8V4` uses `909.0 MB/GPU` @ 128K (`74.06 ms`, `1.81×` vs single-GPU K8V4) and `1,818.0 MB/GPU` @ 256K (`136.91 ms`, `1.51×` vs single-GPU K8V4, `5.07×` VRAM reduction vs FP16, `max_diff = 8e-6`, `4.06 KB/layer` LSE payload).
- **Zero-Fork SGLang RadixAttention & HiCache Permuted Segment Adapter (`dag_kv/integrations/sglang_plugin.py`):**
  - Added `DAGKVSGLangRadixAdapter`, `DAGKVSGLangHiCacheStorage`, and `SGLangSegmentMatch` supporting SGLang `MHATokenToKVPool` (`Qwen2.5-7B` 28L: `22.75–26.55 ms`, up to `32.95 GB/s` at `16K`) and DeepSeek `MLATokenToKVPool` (`DeepSeek-V2-Lite` 27L: `25.23–29.90 ms`, up to `31.74 GB/s` at `32K`, `0.0` latent `c_kv` drift) for `0% → 100%` permuted hit rate.
- **v0.8.x Polish, Packaging & Testing (`dag_kv/integrations/huggingface.py`, `demo/app.py`, `tests/test_v09_flagship.py`):**
  - Added explicit `device=`/`dtype=` kwargs to `DAGKVModelWrapper` & `patch_hf_model` (`examples/01_permuted_rag.py` verified end-to-end on `Qwen2.5-3B-Instruct`), grouped Dependabot PRs in `.github/dependabot.yml`, added Gradio 5/6 signature compatibility to `demo/app.py`, added `benchmarks/plot_v09_flagship.py` (`assets/dag_kv_v09_flagship.png`), and wired `tests/test_v09_flagship.py` into CI.

---

## [0.8.0] — Split-KV Triton MLA Prefill, Live `vLLM 0.34.0` Segment Connector, 16K Multi-Tenant QPS & Disaggregated `100GbE RoCE`

### Added
- **Fused Split-KV Triton Absorbed MLA Prefill Kernel (`triton_adjoint_mla_prefill_attention`):**
  - Reuses the single `c_kv` SRAM tile for both key-score GEMM and value projection (`V_IS_K_NOPE`, `2×` lower HBM traffic), with Split-KV online LSE reduction across `S ∈ {1, 4, 8}` and query-side Adjoint RoPE `R(-Δ_b)` strictly on decoupled `q_rope` registers.
  - Verified up to **`14.59×`** at `4K` (`3.99 ms` vs. `58.21 ms`), **`9.42×`** at `8K`, **`5.72×`** at `16K`, **`3.61×`** at `32K`, and **`2.35×`** at `64K` (`max_diff ≤ 1.5e-5`) across 27 layers of `DeepSeek-V2-Lite` on NVIDIA H200 NVL (`benchmarks/bench_h200_mla_triton_prefill.py`), alongside vectorized leading boundary-sink + z-normalized Latent-Space CoW Bridge Repair.
- **Live Zero-Fork `vLLM 0.34.0` v1 Permuted Segment Cache Connector (`DAGKVvLLMConnector` / `DAGKVConnector`):**
  - Added canonical segment slicing (`DAGKVSegmentOp`), automatic `transformers 5.x` `rope_parameters["rope_theta"]` extraction, GPU-resident canonical key caching (`R(-src_pos)` on save, `R(+dst_pos)` on load), and vLLM `0.34.0` RFC `#42082` `4D [B, KVH, BS, 2*D]` / FlashInfer / B12X layout support (`benchmarks/bench_h200_vllm_v1_live_e2e.py`).
  - Lifts unpatched `vLLM 0.34.0` from `0%` → `100%` permuted doc segment hits, cutting `Qwen2.5-14B` TTFT by **`6.08×` (`4K`)**, **`10.90×` (`8K`)**, and **`18.00×` (`16K`: `50.27 ms` vs. `904.68 ms`)** (`2.42×–8.63×` on `Qwen2.5-3B`, Layer-0 `K_diff = 0.0156`, `V_diff = 0.0000`).
- **4-Way 16K Multi-Tenant Poisson Serving QPS Benchmark (`benchmarks/bench_h200_multitenant_qps.py`):**
  - Evaluated `24 req/QPS` (`QPS = 1, 2, 4, 8`, ~`16.4K` tokens) on `Qwen2.5-14B-Instruct` (H200): `DAG-KV K8V4 + LSE CoW Bridge` hits **`1.84 req/s` (`100%` EM, `2.08×–4.29×` lower P50/P99 TTFT than vLLM APC & SGLang Radix)**, while `vLLM 0.34.0 + DAGKVConnector` reaches **`6.62 req/s` (`P99 = 1.06 s` vs. `21.24 s` APC / `22.04 s` SGLang)**.
- **End-to-End Disaggregated Prefill → Decode Worker over `100GbE RoCE RDMA` (`DisaggregatedRDMAWorker`):**
  - Added `DisaggregatedRDMAWorker` (`send_canonical_chunk`, `recv_canonical_chunk`) in `dag_kv/persistence/rdma_store.py` for zero-CPU-copy GPU transfer of quantized `K8V4` KV pools, scales, and Layer-1 `Q_1`/LSE probes.
  - Verified live across two cluster nodes (**H200 `gpunode2` → Blackwell RTX PRO 6000 `gpunode1`** over `bnxt_re0`, `18.5K` `Qwen2.5-3B` `K8V4`, `337.68 MB` in `66.41 ms` @ `39.72 Gbps`): **`5.99×` warm (`98.86 ms`)** and **`3.58×` cold (`165.28 ms`)** vs. Blackwell dense prefill (`592.34 ms`) with zero local prefill (`benchmarks/bench_disagg_roce_14b.py`).
- **Regression Suite & Visual Assets (`tests/test_v08_systems.py`, `assets/dag_kv_v08_systems.png`):**
  - Added `tests/test_v08_systems.py` (wired into GitHub Actions CI) and updated README, MkDocs documentation, and the arXiv LaTeX / ReportLab papers.

---

## [0.7.1] — Open-Source Packaging, Documentation Overhaul & CI Linting

### Added
- **Standard Open-Source Repository Files:** Full official Apache License 2.0 text (`LICENSE`), GitHub citation metadata (`CITATION.cff`), PEP 561 typing marker (`dag_kv/py.typed`), `.pre-commit-config.yaml`, `.github/dependabot.yml`, and `.github/ISSUE_TEMPLATE/config.yml`.
- **Dedicated Benchmark Documentation:** Added `docs/benchmarks.md` (wired into `mkdocs.yml`) and `benchmarks/README.md` with exact reproduction commands.
- **Ruff Lint & Packaging Gate in CI:** Added a `Lint (Ruff) & Package Check` job (`ruff check dag_kv tests` + `python -m build` + `twine check --strict`) and expanded Ubuntu CI to Python `3.10`, `3.11`, and `3.12`.

### Changed
- **Streamlined `README.md`:** Rewrote `README.md` to ~210 concise lines with live GitHub Actions/Docs/PyPI badges, Latest News, top-level Quickstart, native Mermaid architecture diagram, and Support Matrix.
- **Complete PyPI Metadata (`pyproject.toml`):** Added `[project.urls]`, `keywords`, PyPI `classifiers`, `py.typed` package data, and `[tool.ruff]` configuration; synced `requirements.txt`, `SECURITY.md`, `CONTRIBUTING.md`, and issue templates.
- **Lint Hygiene:** Resolved all 92 Ruff lint warnings across `dag_kv/` and `tests/`.

---

## [0.7.0] — External Baselines, Real DeepSeek-V2-Lite MLA, 32B Scaling, vLLM v1 & 100GbE RoCE RDMA

### Added
- **End-to-End Absorbed-Weight DeepSeek-V2/V3/R1 MLA Engine (`DeepSeekMLADAGKVEngine`):**
  - Stores only compressed latent `c_kv` (`kv_lora_rank`, 1 MQA head) and decoupled RoPE key `k_pe` (`qk_rope_head_dim`, 1 MQA head) — delivering **8.89× native KV VRAM compression** on real pretrained `deepseek-ai/DeepSeek-V2-Lite-Chat` before any quantization.
  - Handles DeepSeek-V2 interleaved complex RoPE via exact orthogonal even/odd permutation `P(x) = [x[..., 0::2], x[..., 1::2]]`, dispatching decode directly to `triton_adjoint_mla_paged_attention` (`107×–152×` vs. PyTorch).
  - Auto-dispatched by `AutoDAGKVEngine.from_model()` whenever `kv_lora_rank > 0` and `kv_a_proj_with_mqa` is present.
- **Full Modern `vLLM v1` (`0.8+` / `0.34.0`) Plugin Support (`vllm_plugin.py`):**
  - Subclasses real `KVConnectorBase_V1` implementing all 7 lifecycle hooks (`get_num_new_matched_tokens`, `update_state_after_alloc`, `build_connector_meta`, `start_load_kv`, `wait_for_layer_load`, `save_kv_layer`, `wait_for_save`) alongside `DAGKVConnectorMetadata` and `DAGKVAttentionMetadataBuilder`.
  - Subclasses real `vllm.v1.attention.backend.AttentionBackend` / `AttentionImpl` supporting both v0 and v1 `forward(layer, query, key, value, kv_cache, attn_metadata, output)` signatures.
  - Live GPU-verified on NVIDIA H200 NVL with `vllm 0.34.0` (`register_ok=True`, `v1_kv_roundtrip_max_diff=0.0`, `v1_attention_backend_max_diff=0.000488`).
- **High-Throughput Multi-Node RDMA & Binary Streaming KV Fabric (`rdma_store.py`):**
  - `NCCLRDMAKVStore`: Zero-copy GPU-to-GPU Direct RoCE/InfiniBand RDMA over `torch.distributed` NCCL (`bnxt_re0` / `mlx5_0`) with `detect_rdma_hcas()` and `configure_nccl_rdma_env()`.
  - `BinaryStreamKVServer` & `BinaryStreamKVStore`: Persistent-connection zero-copy binary TCP framing implementing `RemoteKVStore` without HTTP/JSON/disk overhead.
- **Standardized External Baselines & Large-N Benchmarks (`benchmarks/`):**
  - `bench_longbench_cacheblend.py`: Large-N real LongBench evaluation (HotpotQA, 2WikiMultihopQA, MuSiQue, RepoBench-P) comparing Dense Oracle vs. Isolated Concat vs. CacheBlend-style HKVD (15%) vs. DAG-KV (4%→1.5%).
  - `bench_h200_sglang_and_vllm_v1.py`: Live 3-way H200 head-to-head comparing `vLLM 0.34.0` APC, `SGLang` RadixAttention, and DAG-KV.
  - `bench_deepseek_mla_and_32b.py`: Real `DeepSeek-V2-Lite-Chat` MLA & `Qwen2.5-32B-Instruct` H200 scaling suite.
  - `bench_multinode_rdma_100g.py`: Live 2-node 100GbE RoCE RDMA (`bnxt_re0`) Hopper H200 → Blackwell RTX PRO 6000 KV transfer benchmark.
- **Production Packaging & Release Assets:**
  - Compiled arXiv LaTeX PDF and upload-ready `paper/dag_kv_arxiv.tar.gz`.
  - Hugging Face Spaces ready `demo/requirements.txt` + `demo/README.md` + `demo/app.py`.
  - `tests/test_v07_flagship.py` regression suite covering all v0.7.0 modules.

---

## [0.6.2] — Flagship Hopper H200 + Blackwell RTX PRO 6000 Validation

### Fixed
- **Native Hopper (`sm_90`) & Blackwell (`sm_120`) FP8 Triton `3.7.0` Kernels:** Fixed masked-load `fp8e4nv` zero casting (`other=0.0 if IS_FP8 else 0`) and hoisted per-row (`axis=1`) FP8 query scaling inside `if delta != prev_delta:`, achieving `8.2e-4` prefill / `3.1e-5` decode parity and `3/3 (100%)` EM on `Qwen2.5-14B` up to `36.8K`.
- **`transformers 4.57+` Compatibility:** Guarded `getattr(config, "head_dim", None) or ...` across all engine classes.

### Validated
- Live H200 NVL (141 GB) head-to-head vs. production `vLLM 0.34.0` APC: **4.77×** (`9.2K`) and **4.00×** (`18.5K`) on `Qwen2.5-14B` (`3/3 EM`), **2.21×** on Live IDE edits (`92.7%` AST reuse), and **1.29×** faster even on `Qwen2.5-3B` `18.5K` same-order prefix hits.
- `Qwen2.5-14B` Native FP8 `36.8K` scaling (**5.15×** permuted, **71.6×** bypass, `3/3 EM`) and lossless speculative decoding (**352.1 tok/s**, **5.04×**, `39/39` accepted).
- RTX PRO 6000 Blackwell (`sm_120`, 96 GB) `64K` GQA-SplitKV K8V4 (**33.27 ms**, **1.44×** faster than FP16) and DeepSeek-V3 MLA (**107.3×** at `16K`, `8.01 ms` at `64K`).
- Live 2-node cross-architecture H200 → Blackwell HTTP KV fabric (`4/4` hits, `99.9 MB/s`, zero prefill).

---

## [0.6.1] — GQA-SplitKV Prefill, Speculative Decoding, Native vLLM Backend & Async RDMA
- Added GQA-grouped Split-KV tiled prefill (`triton_gqa_prefill.py`), Query-Guided Global LSE (Neural-IDF), Hybrid Prefix-Chain Bypass, Prompt-Lookup Speculative Decoding (`speculative.py`), Batched Ragged Prefill, native `DAGKVvLLMAttentionBackend`, `AsyncTierPrefetcher`, `NIXLRDMAKVStore` (`5.25 GB/s` dual-GPU P2P), and Gradio playground (`demo/app.py`).

## [0.6.0] — Full End-to-End Production Stack
- Added zero-fork `vllm.general_plugins` connector, fused Triton DeepSeek MLA decode kernel (`152.5×`), in-process Megatron `TP=2` (`TensorParallelDAGKVEngine`), 4-tier Cluster KV Fabric (`dag-kv cache-node`, HTTP/Redis/S3), `SCHEMA_VERSION="1.0"`, OpenTelemetry tracing, Apple Silicon MLX backend, and self-contained arXiv LaTeX bundle.

## [0.5.0] — Adoption & Ecosystem
- Added static-buffer CUDA Graph decode runner (`2.17×` faster B=1 K8V4 decode), LangChain/LlamaIndex/MCP integrations (`dag-kv mcp`), Tree-sitter multi-language AST chunking, cookbook examples, Colab notebook, Grafana/Docker Compose stack, and MkDocs Material docs site.

## [0.4.0] — Zero-Duplication Pools, Tiled Prefill, Quantized Kernels & Multi-GPU Serving
- Added pool-backed `CanonicalChunk`, GQA+Split-KV FlashDecoding kernels (`FP16/BF16/FP8/INT8/K8V4/INT4`), tiled batched adjoint prefill (`27×–35×`), exact Layer-1 `Q_1` LSE + submodular pyramid repair, dual-GPU Ping-Pong `ShardedDAGKVEngine`, 3-tier NVMe persistence, and async OpenAI SSE server.
