# Architecture

## 1. Query-Side Adjoint RoPE in $SO(2)$ (Standard GQA & DeepSeek MLA)

Every chunk is prefilled once at canonical offsets $[4, \dots, L_c + 3]$ (behind a shared 4-token canonical attention sink). When chunk $c$ is mounted at global offset $\Delta_b$, its key stays **100% immutable in HBM**:

$$\langle \tilde{q}_{\text{global}}, \mathcal{R}(\Delta_b)\tilde{k}_{\text{canon}} \rangle = \langle \mathcal{R}(-\Delta_b)\tilde{q}_{\text{global}}, \tilde{k}_{\text{canon}} \rangle$$

For **DeepSeek-V2 / V3 / R1 Multi-Head Latent Attention (MLA)**, `triton_adjoint_mla_paged_attention` counter-rotates *only* the small decoupled RoPE query subspace $q_R$ ($d_r = 64$) while leaving absorbed compressed latent KV pools $c_{KV}$ ($d_c = 512$, shared as both $K_{\text{nope}}$ and $V$) completely position-invariant (**152.5× faster** than PyTorch at 4K context on RTX 2080 Ti).

## 2. Exact Layer-1 $Q_1$ LSE Perturbation & Submodular Bridge Repair

Isolated prefill captures true rotated Layer-1 queries $Q_1$ via a lightweight forward pre-hook and stores compact local Log-Sum-Exp scalars $\ell_i^{\text{local}}$. At stitch time, exact RoPE-aligned cross-chunk perturbation weights

$$\alpha_i = \sigma\big(\ell_{i \to \text{prior}} - \ell_i^{\text{local}}\big)$$

rank tokens for 1D NMS submodular or `lse_hybrid` selection (default `4.0%`, optionally pyramid-pruned to `1.5%` at mid-depth) and micro-prefill into request-private **Copy-on-Write (CoW) shadow blocks**.

## 3. Fused Triton Kernels, CUDA Graphs & Multi-GPU Parallelism

- **Decode:** GQA-grouped + Split-KV (FlashDecoding) Triton kernels for `FP16`, `BF16`, `FP8`, `INT8`, `K8V4`, and `INT4 (K8g/V32g)` with 64-bit physical block indexing (`>2 GiB` pools) and static-shape **CUDA Graph replay** (`enable_cuda_graph_decode()`, **2.17× faster** B=1 K8V4 decode at `63.6 tok/s`).
- **Suffix Prefill:** Tiled `BLOCK_M=16` Batched Adjoint Prefill (`triton_adjoint_prefill.py`) with Ada/Hopper (`sm_89+`) native FP8 E4M3 Tensor Core dispatch.
- **Multi-GPU Topologies:** Choose between **In-Process Megatron Tensor Parallelism** (`TensorParallelDAGKVEngine`, sharding both weights and KV heads by `1/TP`) and **Pipeline Sharding with Ping-Pong Overlap** (`ShardedDAGKVEngine`).
- **Cross-Platform Backends:** Automatic dispatch to NVIDIA/ROCm Triton, Apple Silicon MLX (`mlx_backend.py`) / MPS, and pure PyTorch CPU fallbacks.

## 4. 4-Tier Cluster KV Fabric & Schema v1

1. **Tier 1 (GPU HBM):** Immutable content-addressed paged KV pools (`BlockManager`).
2. **Tier 2 (Host RAM):** Page-locked `PinnedCPUPool` with async DMA staging.
3. **Tier 3 (Local NVMe):** Model-namespaced `DiskKVCache` with frozen **`SCHEMA_VERSION = "1.0"`**, lazy quantized eviction spill, and LRU disk quotas.
4. **Tier 4 (Cluster Fabric):** Pluggable `RemoteKVStore` (`SharedHTTPKVStore` + `dag-kv cache-node`, `RedisKVStore`, `S3KVStore`) enabling zero-prefill cross-node sharing, traced end-to-end with **OpenTelemetry** (`dag_kv.observability`).
