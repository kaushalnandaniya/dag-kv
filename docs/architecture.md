# Architecture

## 1. Query-Side Adjoint RoPE in $SO(2)$

Every chunk is prefilled once at canonical offsets $[4, \dots, L_c + 3]$ (behind a shared 4-token canonical attention sink). When chunk $c$ is mounted at global offset $\Delta_b$, its key stays **100% immutable in HBM**:

$$\langle \tilde{q}_{\text{global}}, \mathcal{R}(\Delta_b)\tilde{k}_{\text{canon}} \rangle = \langle \mathcal{R}(-\Delta_b)\tilde{q}_{\text{global}}, \tilde{k}_{\text{canon}} \rangle$$

For **DeepSeek-V2 / V3 / R1 Multi-Head Latent Attention (MLA)**, `adjoint_mla_paged_attention` counter-rotates *only* the small decoupled RoPE query subspace $q_R$ while leaving compressed latent KV $c_{KV}$ completely untouched.

## 2. Exact Layer-1 $Q_1$ LSE Perturbation & Submodular Bridge Repair

Isolated prefill captures true rotated Layer-1 queries $Q_1$ via a lightweight forward pre-hook and stores compact local Log-Sum-Exp scalars $\ell_i^{\text{local}}$. At stitch time, exact RoPE-aligned cross-chunk perturbation weights

$$\alpha_i = \sigma\big(\ell_{i \to \text{prior}} - \ell_i^{\text{local}}\big)$$

rank tokens for 1D NMS submodular selection (`strategy="submodular"`, default `4.0%`, optionally pyramid-pruned to `1.5%` at mid-depth) and micro-prefill into request-private **Copy-on-Write (CoW) shadow blocks**.

## 3. Fused Triton Kernels & Hardware Abstraction Layer

- **Decode:** GQA-grouped + Split-KV (FlashDecoding) Triton kernels for `FP16`, `BF16`, `FP8`, `INT8`, `K8V4`, and `INT4 (K8g/V32g)` with 64-bit physical block indexing (`>2 GiB` pools) and CUDA Graph replay support.
- **Suffix Prefill:** Tiled `BLOCK_M=16` Batched Adjoint Prefill (`triton_adjoint_prefill.py`) for multi-token suffixes and speculative verification.
- **Universal Fallbacks:** Vectorized PyTorch fallbacks (`pytorch_fallbacks.py`) supporting CPU, Apple Silicon MPS, and CPU-offloaded KV pools.
- **3-Tier Persistence:** HBM → `PinnedCPUPool` (Tier-2 Host RAM LRU) → model-namespaced `DiskKVCache` (Tier-3 NVMe safetensors with lazy quantized spill & LRU quotas).
