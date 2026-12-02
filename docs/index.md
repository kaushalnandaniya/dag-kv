# DAG-KV

**Position-Decoupled Graph KV Cache with Query-Side Adjoint RoPE, LSE-Bounded Submodular Bridge Repair, and Fused Quantized Triton Kernels.**

Standard prefix caching (vLLM Automatic Prefix Caching, SGLang RadixAttention) collapses to a **0% cache hit rate** whenever documents, RAG passages, or repository source files are reordered. **DAG-KV** renders physical Key-Value blocks **100% read-only and globally shareable across arbitrary permutations** while cutting decode latency, suffix prefill latency, and KV VRAM footprints dramatically.

## Key Capabilities

- **100% Order-Invariant KV Reuse & Live vLLM Head-to-Head:** Query-Side Adjoint RoPE applies $\mathcal{R}(-\Delta_b)$ to queries in SRAM registers without mutating HBM. Beats live production **vLLM 0.34.0 APC** on **NVIDIA H200 NVL (141 GB)** by **4.77×** (`9.2K`) and **4.00×** (`18.5K`) on `Qwen2.5-14B` (`3/3 EM`), **2.21×** on live IDE edits (`92.7%` AST reuse), and even beats vLLM on `Qwen2.5-3B` `18.5K` same-order prefix hits (`25.0 ms` vs. `32.3 ms`, **1.29×**).
- **Multi-Generation Native FP8, K8V4 & 64K GQA-SplitKV Triton Kernels:** Verified across **Turing RTX 2080 Ti (`sm_75`)**, **Hopper H200 NVL (`sm_90`)**, and **Blackwell RTX PRO 6000 (`sm_120`)** — scales `Qwen2.5-14B` Native FP8 to `36.8K` at **5.15×** (`860.3 ms` vs. `4,432.8 ms` dense; `61.9 ms` / **71.6×** bypass) and completes Blackwell `64K` GQA-SplitKV K8V4 prefill in **`33.27 ms`** (**1.44×** faster than FP16).
- **Prompt-Lookup Speculative Decoding, Batched Ragged Prefill & CUDA Graphs:** Lossless zero-VRAM n-gram speculative decoding reaches **`352.1 tok/s` (`5.04×`, `39/39` accepted)** on H200 `Qwen2.5-14B` and **`104.28 tok/s` (`1.77×`)** on RTX 2080 Ti; batched ragged prefill (`B=8`) runs **4.39×–5.66×** faster; static CUDA Graph decode runs **1.51×–2.17×** faster (`0.000000` diff).
- **Exact Layer-1 $Q_1$ LSE + Submodular Pyramid Bridge Repair:** Repairs only **4.0% → 1.5%** diverse bridge tokens into Copy-on-Write shadow blocks, achieving **100% Exact Match** on multi-hop RAG & RULER multi-needle tasks up to `36.8K`.
- **DeepSeek-V3 Absorbed MLA Decoupled Adjoint RoPE:** Counter-rotates only the small decoupled RoPE slice $q_R$ while leaving compressed latent KV $c_{KV}$ untouched — **152.5×** faster than PyTorch on RTX 2080 Ti and **107.3×** on Blackwell (`2.00 ms` @ `16K`, `8.01 ms` @ `64K`).
- **Multi-Language AST-Delta Caching & 4-Tier Cluster KV Fabric:** Re-prefills only edited functions/classes (**92.7% token reuse**), spills evicted quantized blocks lazily to NVMe (`SCHEMA_VERSION=1.0`), and shares blocks across heterogeneous nodes (live **2-node H200 → Blackwell** transfer at **`99.9 MB/s`** with zero prefill on Node B; **`5.25 GB/s`** dual-GPU P2P).
- **Ecosystem Native:** Zero-fork **vLLM (`vllm.general_plugins` `DAGKVvLLMConnector` + native `DAGKVvLLMAttentionBackend`)**, **Hugging Face**, **LangChain**, **LlamaIndex**, **OpenTelemetry**, **Apple MLX**, and **MCP (`dag-kv mcp`)**.

```bash
pip install dag-kv
dag-kv info
```
