<div align="center">

# DAG-KV

**Position-Decoupled Graph KV Cache for Fast, Order-Invariant LLM Serving**

[![CI](https://github.com/kaushalnandaniya/dag-kv/actions/workflows/ci.yml/badge.svg)](https://github.com/kaushalnandaniya/dag-kv/actions/workflows/ci.yml)
[![Docs](https://github.com/kaushalnandaniya/dag-kv/actions/workflows/docs.yml/badge.svg)](https://kaushalnandaniya.github.io/dag-kv/)
[![PyPI](https://img.shields.io/pypi/v/dag-kv?color=blue)](https://pypi.org/project/dag-kv/)
[![Python](https://img.shields.io/pypi/pyversions/dag-kv)](https://pypi.org/project/dag-kv/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](https://github.com/kaushalnandaniya/dag-kv/blob/main/LICENSE)
[![Paper](https://img.shields.io/badge/Paper-Preprint%20PDF-b31b1b)](https://github.com/kaushalnandaniya/dag-kv/blob/main/paper/dag_kv_arxiv_preprint.pdf)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Live%20Playground-FFD21E)](https://huggingface.co/spaces/kaushalnandaniya/dag-kv)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kaushalnandaniya/dag-kv/blob/main/examples/dag_kv_colab_demo.ipynb)

<p>
  <a href="https://huggingface.co/spaces/kaushalnandaniya/dag-kv"><b>Live Playground</b></a> &nbsp;·&nbsp;
  <a href="https://kaushalnandaniya.github.io/dag-kv/"><b>Docs</b></a> &nbsp;·&nbsp;
  <a href="https://kaushalnandaniya.github.io/dag-kv/quickstart/"><b>Quickstart</b></a> &nbsp;·&nbsp;
  <a href="https://kaushalnandaniya.github.io/dag-kv/benchmarks/"><b>Full Benchmarks</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/kaushalnandaniya/dag-kv/tree/main/examples"><b>Examples</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/kaushalnandaniya/dag-kv/blob/main/paper/dag_kv_arxiv_preprint.pdf"><b>Paper (PDF)</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/kaushalnandaniya/dag-kv/blob/main/CHANGELOG.md"><b>Changelog</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/kaushalnandaniya/dag-kv/blob/main/ROADMAP.md"><b>Roadmap</b></a>
</p>

<img src="https://raw.githubusercontent.com/kaushalnandaniya/dag-kv/main/assets/dag_kv_demo.gif" alt="DAG-KV vs Standard Prefix Caching Demo" width="90%" />

</div>

---

Standard LLM prefix caches (vLLM Automatic Prefix Caching, SGLang RadixAttention) collapse to **0% cache hit rate** whenever retrieved RAG passages are reordered (`[Doc_B, Doc_A]`) or a single function near the top of a file is edited.

**DAG-KV** caches document chunks and AST code symbols in a **100% read-only, zero-copy canonical graph** and applies exact **Query-Side Adjoint RoPE** ($\mathcal{R}(-\Delta_b)$) in Triton SRAM registers alongside **LSE-bounded Sparse Bridge Repair** — delivering **100% cache reuse in any order** across standard GQA Transformers, absorbed DeepSeek MLA, and frontier hybrid Gated-DeltaNet + QSA MoE models (`Qwen4-35B-A3B`).

---

## Quickstart (30 Seconds)

```bash
pip install dag-kv
dag-kv info        # Verify GPU / Apple Silicon / CPU & Triton kernels
```

### 1. Python API (Auto-GPU, Auto-BF16/FP16, Zero-Copy Permuted Reuse)

```python
from dag_kv import DAGKVModelWrapper

# Auto-detects GPU/MPS/CPU, optimal dtype (BF16 on sm_80+, FP16 on sm_75), and engine adapter
dag = DAGKVModelWrapper.from_pretrained("Qwen/Qwen2.5-3B-Instruct", quantization="k8v4")

# Prefill chunks once in isolation into read-only canonical memory
doc_a = dag.prefill_chunk("### FILE: db.py\nPrimary datastore: PostgreSQL 16 on port 5432.\n")
doc_b = dag.prefill_chunk("### FILE: auth.py\nAuth uses RS256 JWT tokens signed by kms-prod-09.\n")

# Query in ANY permutation with 100% KV reuse — zero recomputation of cached chunks
print(dag.generate([doc_b, doc_a], prompt_suffix="\nQuestion: Which database and port are used?\nAnswer:"))
```

Already have a Hugging Face model loaded? Wrap it in one line with `patch_hf_model(model, tokenizer, quantization="k8v4")` (auto-routes GQA Transformers, multi-GPU sharded models, DeepSeek MLA, and `Qwen4-35B-A3B` hybrid DeltaNet + QSA models).

### 2. OpenAI-Compatible Server, MCP Coding Agent & Zero-Fork vLLM / SGLang

```bash
# OpenAI/SSE server with K8V4 quantization, CUDA Graphs & lazy NVMe LRU auto-spill
dag-kv serve --host 0.0.0.0 --port 8000 \
  --model Qwen/Qwen2.5-3B-Instruct \
  --quantization k8v4 --bridge-strategy submodular --cuda-graphs \
  --disk-cache /tmp/dag_kv_cache

# Connect Claude Code / Cursor / Cline over Model Context Protocol (MCP stdio)
dag-kv mcp --model Qwen/Qwen2.5-3B-Instruct --quantization k8v4

# Zero-fork vLLM v1 plugin (auto-registered via vllm.general_plugins)
vllm serve Qwen/Qwen2.5-3B-Instruct \
  --kv-transfer-config '{"kv_connector":"DAGKVConnector","kv_role":"kv_both"}'
```

Optional extras: `pip install "dag-kv[vllm]"` · `"dag-kv[ast]"` · `"dag-kv[cluster]"` · `"dag-kv[observability]"`.

---

## What's New in `v0.10`

- **Frontier Hybrid MoE Support (`Qwen/Qwen4-35B-A3B-FP8`):** `HybridDeltaNetDAGKVEngine` extracts exact WY/UT associative state operators $(M_c, \Delta_c)$ across all 30 Gated-DeltaNet layers ($S_{\text{next}} = M_c S_{\text{prev}} + \Delta_c$), applies Partial Adjoint RoPE + bit-exact QSA indexer re-compression across all 10 sparse-attention layers, and adds Selective Conflict Replay (`2.6%` conflict tokens) — hitting **`24/24 (100%)`** across brutal multimodal chaos permutations and **`13.13×`** TTFT (`2.24×` E2E) on live AST edits on a single H200.
- **Lazy NVMe Auto-Spill & Lossless Protected Reload:** `DiskKVCache(lazy_spill=True)` eliminates hot-prefill disk stalls, transparently spills evicted `K8V4`/`FP8`/`INT4` chunks on LRU eviction, and pins active chunks during cold reload (`0` block leaks under tight-VRAM thrash).
- **Conflict-Aware Temporal Override Resolution:** Domain-agnostic contradiction detection (`detect_conflicting_override_chunks`) + smooth length-scaled structural bridge floor across `DAGKVEngine`, `ShardedDAGKVEngine`, and `DAGKVvLLMConnector`.

See [CHANGELOG.md](https://github.com/kaushalnandaniya/dag-kv/blob/main/CHANGELOG.md) for the complete `v0.4`–`v0.10` release history.

---

## Headline Benchmarks

### 1. Frontier `Qwen4-35B-A3B-FP8` & Brutal Multimodal Stress Suite (NVIDIA H200 NVL, 141 GB)

Tested on a realistic 30-item multimodal corpus: 20 real repo files + 2 service modules + 5 live noisy Whisper GPU ASR voice memos containing contradictory overrides + K8s OOM tracebacks + Slack logs (`~9.3K–9.6K` tokens; [`bench_qwen4_35b_a3b_h200.py`](https://github.com/kaushalnandaniya/dag-kv/blob/main/benchmarks/bench_qwen4_35b_a3b_h200.py)).

| Model (`NVIDIA H200 NVL`) | Engine / Mode | Chaos Permutations (`4` Orders) | Order-1 TTFT vs. Dense | Live AST Edit + Voice #5 | Trial 2 TTFT vs. Dense |
|---|---|---:|---:|---:|---:|
| **`Qwen/Qwen4-35B-A3B-FP8`** | Hybrid 30 GDN + 10 QSA (**Assoc + Selective Replay**) | **`24/24 (100%)`** | **`341.8` vs `1,447.2 ms` (`4.23×`)** | **`4/4` (`0` stale)** | **`108.2` vs `1,420.6 ms` (`13.13×`)** |
| **`Qwen/Qwen4-35B-A3B-FP8`** | Hybrid 30 GDN + 10 QSA (Pure Assoc, `0%` replay) | `14/24` *(6/6 ord. 1 & 4; drops on out-of-order overrides)* | **`110.8` vs `1,447.2 ms` (`13.06×`)** | **`4/4` (`0` stale)** | **`105.4` vs `1,420.6 ms` (`13.48×`)** |
| **`Qwen/Qwen2.5-32B-Instruct`** | Dense 32B GQA (`DAGKVEngine`, `K8V4` + Conflict Bridge) | `20/24 (83.3%)` | **`480.6` vs `2,227.7 ms` (`4.64×`)** | **`4/4` (`0` stale)** | **`298.2` vs `2,099.7 ms` (`7.04×`)** |
| **`Qwen/Qwen2.5-14B-Instruct`** | Dense 14B GQA (`DAGKVEngine`, `K8V4` + Conflict Bridge) | `16/24 (66.7%)` | **`333.9` vs `1,373.9 ms` (`4.11×`)** | `3/4` (`0` stale) | **`233.7` vs `1,287.3 ms` (`5.51×`)** |

*Honest ablation:* Pure associative operator stitching (`0%` chunk recomputation) delivers `13.06×–13.48×` TTFT speedups on clean/in-order contexts, but degrades on adversarial out-of-order overrides (`2/6`, `0/6`). Selective Conflict Replay re-runs only `248` conflicting tokens (`2.6%`) on Trial 1 and `0` tokens on Trial 2, restoring **`100%` accuracy** with **`1.66×–2.24×` faster E2E latency** than Dense.

### 2. Production Serving, LongBench, MLA, `256K` Context Parallel & `100GbE RoCE`

| Evaluation Suite (Verified Live Hardware) | Baseline | **DAG-KV** | Verified Gain / Fidelity |
|---|---|---|---|
| **Live 3-Way H200 (`Qwen2.5-14B`, `9.2K` / `18.5K` Permuted)** | `vLLM 0.34` `487 / 1,169 ms` · `SGLang 1.0` `438 / 1,000 ms` | **`102.1 / 292.2 ms`** (`K8V4`) | **`4.77× / 4.00×` vs vLLM · `4.29× / 3.42×` vs SGLang (`3/3 EM`)** |
| **LongBench Macro Avg (`N=111`, 4 tasks, `Qwen2.5-14B`)** | Dense `410.3 ms` (`43.69`) · CacheBlend-15% `185.7 ms` (`40.36`) | **`88.3 ms` (`40.70`)** | **Beats CacheBlend-15% @ `2.10×` faster (`4.65×` vs Dense)** |
| **Zero-Fork `vLLM` CoW Bridge (`Qwen2.5-3B` / `Llama-3.2-3B`)** | `854–1,580 ms` Dense (`0/3–1/3` @ `0%` bridge) | **`166.5–255.1 ms`** (`~3.9%` CoW) | **`5.11×–6.88×` TTFT · `3/3 (100% EM)`** |
| **Split-KV Triton Absorbed MLA (`DeepSeek-V2-Lite`, 27L, H200)** | `58.2 / 64.1 / 97.2 ms` PyTorch (`4K / 16K / 64K`) | **`3.99 / 11.21 / 41.40 ms`** | **`14.59× / 5.72× / 2.35×` (`8.89×` KV compression)** |
| **Dual-GPU `ContextParallelAdjointEngine` (`256K`, 36L)** | FP16 **OOM** · Single K8V4 `206.4 ms` | **`136.9 ms`** (`1.82 GB/GPU`) | **`1.51×` vs K8V4 · `5.07×` VRAM · `8e-6` diff** |
| **2-Node `100GbE RoCE` Disagg. Serving (H200 → Blackwell)** | `592.3 ms` Blackwell Dense (`18.5K`) | **`98.9 ms` warm / `165.3 ms` cold** | **`5.99×` warm · `10.44 GB/s` raw RDMA (`bnxt_re0`)** |

<div align="center">
  <img src="https://raw.githubusercontent.com/kaushalnandaniya/dag-kv/main/assets/dag_kv_v09_flagship.png" alt="DAG-KV Flagship Benchmarks: Zero-Fork CoW Bridge Repair, 256K Context Parallelism & SGLang Adapter" width="94%" />
</div>

> Full multi-generation tables (`v0.6`–`v0.10`), 16K Poisson QPS curves, Blackwell `sm_120` kernels, and exact reproduction commands live in **[Full Benchmarks Docs](https://kaushalnandaniya.github.io/dag-kv/benchmarks/)** and **[`benchmarks/README.md`](https://github.com/kaushalnandaniya/dag-kv/blob/main/benchmarks/README.md)**.

---

## How It Works

```mermaid
flowchart LR
    A["Documents / AST Symbols / Voice"] --> B["Sink-Canonicalized Isolated Prefill"]
    B --> C[("Read-Only Canonical Pool<br/>FP16 / FP8 / K8V4 / MLA / DeltaNet Ops")]
    C --> D["Dynamic DAG Assembly<br/>(Any Permutation · Block Delta Δ_b)"]
    D --> E["Query-Side Adjoint RoPE / Associative GDN<br/>q_adj = R(-Δ_b)q · S = M_c S + Δ_c"]
    D --> F["LSE Bridge & Conflict Replay<br/>(2.6%–4% Tokens -> CoW Shadow Blocks)"]
    E --> G["Triton GQA / MLA / Hybrid Decode<br/>+ Speculative / CUDA Graphs"]
    F --> G
    C <--> H["4-Tier Fabric: HBM ↔ Pinned RAM ↔ Lazy NVMe ↔ 100GbE RoCE"]
```

1. **Query-Side Adjoint RoPE in $\mathrm{SO}(2)$:** Counter-rotating queries in SRAM registers preserves exact relative positions while keeping cached KV blocks immutable and globally shareable across tenants:
   $$\big\langle \tilde{\mathbf{q}}_{\text{global}},\, \mathcal{R}(\Delta_b)\tilde{\mathbf{k}}_{\text{canon}} \big\rangle = \big\langle \mathcal{R}(-\Delta_b)\tilde{\mathbf{q}}_{\text{global}},\, \tilde{\mathbf{k}}_{\text{canon}} \big\rangle$$
2. **Exact Associative Operators for Hybrid Linear Attention (`Qwen4` / `Qwen3.5`):** Extracts per-chunk WY/UT affine operators $(M_c, \Delta_c)$ for Gated-DeltaNet layers ($S_{\text{after}} = M_c S_{\text{prior}} + \Delta_c$) alongside Partial Adjoint RoPE and bit-exact QSA indexer re-compression.
3. **LSE-Bounded Sparse Bridge & Conflict Repair:** Uses Layer-1 $Q_1$ Log-Sum-Exp perturbation ($\alpha_i = \sigma(\ell_{i\to\text{prior}} - \ell_i^{\text{local}})$) and conflict detection to micro-prefill only `2.6%–4%` boundary/override tokens into request-private Copy-on-Write shadow blocks.

---

## Support Matrix

| Dimension | Supported Targets |
|---|---|
| **Model Families** | **Qwen-4 (`Qwen4-35B-A3B` Hybrid Gated-DeltaNet + QSA MoE)**, Qwen-2 / 2.5 / 3 / 3.5, Llama-2 / 3 / 3.2, DeepSeek-V2 / V3 / R1 (**Absorbed MLA**), Mistral / Mixtral (SWA), Gemma-2 |
| **Hardware & Backends** | NVIDIA CUDA (`sm_75` Turing → `sm_90` Hopper → `sm_120` Blackwell, Triton JIT), AMD ROCm (Triton), Apple Silicon (MLX + MPS), Host CPU (PyTorch fallback) |
| **KV Compression** | `none` (FP16/BF16), Native `fp8` (`sm_89+`), `int8` (`1.97×`), **`k8v4`** (`2.53×`), `int4` (`3.05×`), Native Absorbed MLA (`8.89×`) |
| **Parallelism & Serving** | Single-GPU, `128K–256K+` Ring / Context-Parallel, Megatron `TP=2`, Multi-GPU Pipeline Sharding, CUDA Graph Decode, Speculative Decoding, OpenAI SSE Server |
| **Storage & Fabric** | HBM → `PinnedCPUPool` → Lazy NVMe `DiskKVCache` (`SCHEMA_VERSION=1.0`) → `NCCLRDMAKVStore` (100GbE RoCE/IB), `BinaryStreamKVStore`, `SharedHTTPKVStore`, Redis, S3 |
| **Integrations** | Zero-fork **vLLM v0 & v1 (`DAGKVvLLMConnector`)**, **SGLang Radix/HiCache (`DAGKVSGLangRadixAdapter`)**, **Hugging Face**, **LangChain**, **LlamaIndex**, **MCP (`dag-kv mcp`)**, **Tree-sitter AST**, **OpenTelemetry** |

---

## Development & Testing

```bash
git clone https://github.com/kaushalnandaniya/dag-kv.git
cd dag-kv && pip install -e ".[dev]"
ruff check dag_kv tests
pytest -q tests/                     # Full GPU suite (136+ tests)
CUDA_VISIBLE_DEVICES="" pytest -q    # CPU-only fallback suite (macOS / CI)
```

See [CONTRIBUTING.md](https://github.com/kaushalnandaniya/dag-kv/blob/main/CONTRIBUTING.md), [CODE_OF_CONDUCT.md](https://github.com/kaushalnandaniya/dag-kv/blob/main/CODE_OF_CONDUCT.md), and [SECURITY.md](https://github.com/kaushalnandaniya/dag-kv/blob/main/SECURITY.md).

## Citation & License

```bibtex
@software{nandaniya2026dagkv,
  title   = {{DAG-KV: Position-Decoupled Graph KV Cache with Query-Side Adjoint RoPE and LSE-Bounded Sparse Bridge Repair}},
  author  = {Nandaniya, Kaushal Dineshbhai},
  year    = {2026},
  version = {0.10.1},
  url     = {https://github.com/kaushalnandaniya/dag-kv}
}
```

Released under the [Apache License 2.0](https://github.com/kaushalnandaniya/dag-kv/blob/main/LICENSE).
