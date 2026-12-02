# Architecture

## 1. Query-Side Adjoint RoPE in $SO(2)$ (Standard GQA & DeepSeek MLA)

Every chunk is prefilled once at canonical offsets $[4, \dots, L_c + 3]$ (behind a shared 4-token canonical attention sink). When chunk $c$ is mounted at global offset $\Delta_b$, its key stays **100% immutable in HBM**:

$$\langle \tilde{q}_{\text{global}}, \mathcal{R}(\Delta_b)\tilde{k}_{\text{canon}} \rangle = \langle \mathcal{R}(-\Delta_b)\tilde{q}_{\text{global}}, \tilde{k}_{\text{canon}} \rangle$$

For **DeepSeek-V2 / V3 / R1 Multi-Head Latent Attention (MLA)**, `DeepSeekMLADAGKVEngine` (auto-selected by `AutoDAGKVEngine`) absorbs `W_UK` and `W_UV` directly into the query/output projections so physical blocks store **only** compressed latents $c_{KV}$ ($d_c = 512$, 1 MQA head) and canonical decoupled RoPE keys $k_R$ ($d_r = 64$, 1 MQA head) — delivering **8.89× native KV VRAM compression** vs. expanded HF caches on real pretrained `DeepSeek-V2-Lite-Chat` before any quantization. `triton_adjoint_mla_paged_attention` counter-rotates *only* $q_R$ (**152.5×** on RTX 2080 Ti; **107.3×** on Blackwell `sm_120`, `8.01 ms` @ `64K`), paired with **Latent-Space Query-Guided MLA Bridge Repair** (`3/3` EM on permuted 6-doc RAG and **8.48×** TTFT speedup at `32K`).

## 2. Exact Layer-1 $Q_1$ LSE Perturbation & Submodular Bridge Repair

Isolated prefill captures true rotated Layer-1 queries $Q_1$ via a lightweight forward pre-hook and stores compact local Log-Sum-Exp scalars $\ell_i^{\text{local}}$. At stitch time, exact RoPE-aligned cross-chunk perturbation weights

$$\alpha_i = \sigma\big(\ell_{i \to \text{prior}} - \ell_i^{\text{local}}\big)$$

rank tokens for 1D NMS submodular or `lse_hybrid` selection (default `4.0%`, optionally pyramid-pruned to `1.5%` at mid-depth) and micro-prefill into request-private **Copy-on-Write (CoW) shadow blocks**.

## 3. Fused Triton Kernels, CUDA Graphs & Multi-GPU Parallelism

- **Decode:** GQA-grouped + Split-KV (FlashDecoding) Triton kernels for `FP16`, `BF16`, `FP8`, `INT8`, `K8V4`, and `INT4 (K8g/V32g)` with 64-bit physical block indexing (`>2 GiB` pools) and static-shape **CUDA Graph replay** (`enable_cuda_graph_decode()`, **2.17× faster** B=1 K8V4 decode at `63.6 tok/s`).
- **Suffix Prefill:** GQA-grouped Split-KV tiled prefill (`triton_gqa_prefill.py`, `BLOCK_M=64`, **`33.27 ms`** @ `64K` K8V4 on Blackwell `sm_120`) with hoisted per-row Ada/Hopper/Blackwell (`sm_89+`/`sm_90`/`sm_120`) **Native FP8 E4M3 Tensor Core** dispatch (`5.15×` @ `36.8K` on H200 `Qwen2.5-14B`, `3/3 EM`).
- **Multi-GPU Topologies:** Choose between **In-Process Megatron Tensor Parallelism** (`TensorParallelDAGKVEngine`, sharding both weights and KV heads by `1/TP`) and **Pipeline Sharding with Ping-Pong Overlap** (`ShardedDAGKVEngine`).
- **Cross-Platform Backends:** Automatic dispatch to NVIDIA/ROCm Triton, Apple Silicon MLX (`mlx_backend.py`) / MPS, and pure PyTorch CPU fallbacks.

## 4. 4-Tier Cluster KV Fabric & Schema v1

1. **Tier 1 (GPU HBM):** Immutable content-addressed paged KV pools (`BlockManager`).
2. **Tier 2 (Host RAM):** Page-locked `PinnedCPUPool` with async DMA staging.
3. **Tier 3 (Local NVMe):** Model-namespaced `DiskKVCache` with frozen **`SCHEMA_VERSION = "1.0"`**, lazy quantized eviction spill, and LRU disk quotas.
4. **Tier 4 (Cluster Fabric & 100GbE RoCE RDMA):** Pluggable `RemoteKVStore` (`SharedHTTPKVStore`, zero-copy `BinaryStreamKVStore`, `RedisKVStore`, `S3KVStore`) plus **`NCCLRDMAKVStore` & `NIXLRDMAKVStore`** — live-verified over physical 100GbE RoCE (`bnxt_re0`) directly between **NVIDIA H200 NVL → Blackwell RTX PRO 6000** at **`10.437 GB/s` (`83.50 Gbps`, `107×` vs. HTTP, `6.25 ms` for 64 MB, bit-exact)** and traced end-to-end with **OpenTelemetry** (`dag_kv.observability`).
