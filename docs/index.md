# DAG-KV

**Position-Decoupled Graph KV Cache with Query-Side Adjoint RoPE, LSE-Bounded Submodular Bridge Repair, and Fused Quantized Triton Kernels.**

Standard prefix caching (vLLM Automatic Prefix Caching, SGLang RadixAttention) collapses to a **0% cache hit rate** whenever documents, RAG passages, or repository source files are reordered. **DAG-KV** renders physical Key-Value blocks **100% read-only and globally shareable across arbitrary permutations** while cutting decode latency, suffix prefill latency, and KV VRAM footprints dramatically.

## Key Capabilities

- **100% Order-Invariant KV Reuse:** Query-Side Adjoint RoPE applies $\mathcal{R}(-\Delta_b)$ to queries in SRAM registers without mutating HBM.
- **GQA-Grouped & Split-KV FlashDecoding + CUDA Graphs:** Up to **4.16× faster 8K `B=1` decode** and **2.17× faster end-to-end `B=1` Qwen2.5-3B K8V4 decode** (`63.6 tok/s` on RTX 2080 Ti) with `0.000000` numerical diff.
- **Tiled Batched Adjoint Prefill & Speculative Verification:** **27×–35× faster** 128-token prompt suffix prefill and native speculative draft verification (`verify_draft_tokens`).
- **Exact Layer-1 $Q_1$ LSE + Submodular Pyramid Bridge Repair:** Repairs only **4.0% → 1.5%** diverse bridge tokens into Copy-on-Write shadow blocks, achieving **100% Exact Match** on multi-hop RAG & RULER multi-needle tasks.
- **DeepSeek MLA Decoupled Adjoint RoPE:** Counter-rotates only the small decoupled RoPE slice $q_R$ while leaving compressed latent KV $c_{KV}$ untouched.
- **Multi-Language AST-Delta Caching & 3-Tier NVMe Persistence:** Re-prefills only edited functions/classes (**78.8% token reuse**) and spills evicted quantized blocks lazily to model-namespaced NVMe storage.
- **Ecosystem Native:** Drop-in integrations for **Hugging Face**, **vLLM (`KVConnector` + `AttentionAdapter`)**, **LangChain**, **LlamaIndex**, and **MCP (`dag-kv mcp`)**.

```bash
pip install dag-kv
dag-kv info
```
