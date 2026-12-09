<div align="center">

# DAG-KV

**Position-Decoupled Graph KV Cache for Fast, Order-Invariant LLM Serving**

[![CI](https://github.com/kaushalnandaniya/dag-kv/actions/workflows/ci.yml/badge.svg)](https://github.com/kaushalnandaniya/dag-kv/actions/workflows/ci.yml)
[![Docs](https://github.com/kaushalnandaniya/dag-kv/actions/workflows/docs.yml/badge.svg)](https://kaushalnandaniya.github.io/dag-kv/)
[![PyPI](https://img.shields.io/pypi/v/dag-kv?color=blue)](https://pypi.org/project/dag-kv/)
[![Python](https://img.shields.io/pypi/pyversions/dag-kv)](https://pypi.org/project/dag-kv/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](https://github.com/kaushalnandaniya/dag-kv/blob/main/LICENSE)
[![Paper](https://img.shields.io/badge/Paper-Preprint%20PDF-b31b1b)](https://github.com/kaushalnandaniya/dag-kv/blob/main/paper/dag_kv_arxiv_preprint.pdf)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kaushalnandaniya/dag-kv/blob/main/examples/dag_kv_colab_demo.ipynb)

<p>
  <a href="https://kaushalnandaniya.github.io/dag-kv/"><b>Documentation</b></a> &nbsp;·&nbsp;
  <a href="https://kaushalnandaniya.github.io/dag-kv/quickstart/"><b>Quickstart</b></a> &nbsp;·&nbsp;
  <a href="https://kaushalnandaniya.github.io/dag-kv/benchmarks/"><b>Benchmarks</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/kaushalnandaniya/dag-kv/tree/main/examples"><b>Examples</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/kaushalnandaniya/dag-kv/blob/main/paper/dag_kv_arxiv_preprint.pdf"><b>Paper (PDF)</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/kaushalnandaniya/dag-kv/blob/main/CHANGELOG.md"><b>Changelog</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/kaushalnandaniya/dag-kv/blob/main/ROADMAP.md"><b>Roadmap</b></a>
</p>

<img src="https://raw.githubusercontent.com/kaushalnandaniya/dag-kv/main/assets/dag_kv_demo.gif" alt="DAG-KV vs Standard Prefix Caching Demo" width="90%" />

</div>

---

**DAG-KV** eliminates the **0% prefix cache hit cliff** in RAG pipelines and AI coding assistants. Standard prefix caches (vLLM Automatic Prefix Caching, SGLang RadixAttention) require exact left-to-right token matches from index `0` — reordering retrieved documents (`[Doc_B, Doc_A]`) or editing one function near the top of a file invalidates the entire cached suffix.

DAG-KV stores document and AST-symbol KV blocks in a **100% read-only, zero-copy canonical graph** and applies exact **Query-Side Adjoint RoPE** ($\mathcal{R}(-\Delta_b)$) in SRAM registers alongside **LSE-bounded Submodular Bridge Repair** (`4% → 1.5%`) — achieving **100% cache reuse under arbitrary permutations** across GQA and absorbed DeepSeek MLA architectures.

## Latest News

- **`v0.9.0` Released** ([Changelog](https://github.com/kaushalnandaniya/dag-kv/blob/main/CHANGELOG.md) · [Benchmarks](https://kaushalnandaniya.github.io/dag-kv/benchmarks/)):
  - **Selective Sparse CoW Bridge Repair inside Zero-Fork `DAGKVvLLMConnector`:** Recomputes only `~3.85%–3.99%` boundary/KV-norm/Query-IDF tokens across vLLM RFC `#42082` `4D` KV buffers with piecewise Llama-3 scaled RoPE (`_build_inv_freq`), lifting permuted `Qwen2.5-3B` 8-doc RULER from `0/3 → 3/3 (100% EM)` (`4K`, **`5.13×`** TTFT) and `1/3 → 3/3 (100% EM)` (`6K`, **`6.88×`** TTFT), plus **`3/3 (100% EM)`** at `5.11×–6.19×` on `Llama-3.2-3B`.
  - **128K–256K+ Ring / Context-Parallel Adjoint Attention (`ContextParallelAdjointEngine`):** Dynamic RoPE `eff_bias` (`return_lse=True`) + CUDA-event overlap scales 36-layer `Qwen2.5-3B` up to **`262,144` (`256K`) tokens** across dual `11 GB` RTX 2080 Ti GPUs (`1,818 MB/GPU`, `5.07×` less VRAM than FP16 which OOMs at `>=128K`), delivering **`1.81×` (`128K`: `74.06 ms`)** and **`1.51×` (`256K`: `136.91 ms`)** speedup over single-GPU K8V4 (`max_diff = 8e-6`, `4.06 KB/layer` merge payload).
  - **Zero-Fork SGLang Radix & HiCache Adapter (`DAGKVSGLangRadixAdapter`):** Sub-tree segment matching + GPU `R(-src)`/`R(+dst)` alignment across `MHATokenToKVPool` (`Qwen2.5-7B` 28L: **`32.95 GB/s`** @ `16K`, `26.55 ms`) and DeepSeek `MLATokenToKVPool` (`DeepSeek-V2-Lite` 27L: **`31.74 GB/s`** @ `32K`, `29.90 ms`, `0.0` `c_kv` drift) for `0% → 100%` permuted hit rate.
- **`v0.8.0` Released** ([Changelog](https://github.com/kaushalnandaniya/dag-kv/blob/main/CHANGELOG.md)): Split-KV Triton MLA prefill (`14.59×`–`2.35×` on `DeepSeek-V2-Lite` H200), live zero-fork `vLLM 0.34.0 + DAGKVConnector` (`6.08×`–`18.00×` on 14B), `16K` multi-tenant Poisson QPS (`6.62 req/s`), and live 2-node `100GbE RoCE` disaggregated serving (`39.72 Gbps`, `5.99×` warm).
- **`v0.7.1` Released** ([Changelog](https://github.com/kaushalnandaniya/dag-kv/blob/main/CHANGELOG.md)): PEP 561 `py.typed` typing marker, full PyPI metadata, `CITATION.cff`, dedicated [Benchmarks Docs](https://kaushalnandaniya.github.io/dag-kv/benchmarks/), and Ruff + packaging CI gates.
- **`v0.7.0` Released** ([Release Notes](https://github.com/kaushalnandaniya/dag-kv/blob/main/docs/launch_post.md)): Beats `vLLM 0.34.0` APC (`4.77×`), `SGLang 1.0.0` (`4.29×`), and **CacheBlend-15%** on LongBench `N=111` (`40.70` vs `40.36` @ `2.10×` faster); `Qwen2.5-32B` (`10.03×`); `10.44 GB/s` RoCE RDMA.

---

## Installation

```bash
pip install dag-kv
```

Optional extras:

```bash
pip install "dag-kv[vllm]"           # Zero-fork vLLM v0 & v1 plugin
pip install "dag-kv[ast]"            # Tree-sitter multi-language AST chunking
pip install "dag-kv[cluster]"        # Redis & S3 Tier-4 cluster KV fabric
pip install "dag-kv[observability]"  # OpenTelemetry distributed tracing
```

Verify discovered accelerators, Triton JIT availability, and recommended topology:

```bash
dag-kv info
```

---

## Quickstart

### 1. Drop-In Hugging Face Wrapper (3 Lines)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from dag_kv import patch_hf_model

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")

# Auto-detects GPU/MPS/CPU, Triton kernels, and model adapter (GQA or DeepSeek MLA)
dag_model = patch_hf_model(model, tokenizer, quantization="k8v4", block_size=16)

# Prefill chunks once in isolation into read-only canonical memory
doc_a = dag_model.prefill_chunk("Service A: Uses PostgreSQL 16 on port 5432...")
doc_b = dag_model.prefill_chunk("Service B: JWT auth middleware validates scopes...")

# Query in ANY permutation with 100% zero-copy KV reuse
print(dag_model.generate([doc_b, doc_a], prompt_suffix="Which database does Service A use?"))
```

### 2. OpenAI-Compatible Server, Cluster KV Fabric & MCP

```bash
# Start a shared Tier-4 Cluster KV Cache Node (HTTP/Binary/RDMA/Redis/S3)
dag-kv cache-node --host 0.0.0.0 --port 9100 --cache-dir /var/lib/dagkv-cluster --max-disk-gb 128

# Launch an async OpenAI/SSE server with K8V4 quantization, CUDA Graphs & NVMe spill
dag-kv serve --host 0.0.0.0 --port 8000 \
  --model Qwen/Qwen2.5-7B-Instruct --sharded \
  --quantization k8v4 --bridge-strategy lse_hybrid --cuda-graphs \
  --disk-cache /tmp/dag_kv_cache --remote-cache-url http://127.0.0.1:9100

# Or connect directly to Claude Code / Cursor / Cline over MCP stdio
dag-kv mcp --model Qwen/Qwen2.5-3B-Instruct --quantization k8v4
```

### 3. Zero-Fork vLLM (`v0`/`v1` + CoW Bridge) & SGLang Radix / HiCache Adapters

`dag-kv` auto-registers via the `vllm.general_plugins` entry point (`KVConnectorBase_V1` + `vllm.v1.attention.backend.AttentionBackend` with `enable_bridge_repair=True` for `3/3 (100%)` EM) and provides `DAGKVSGLangRadixAdapter` / `DAGKVSGLangHiCacheStorage` for SGLang MHA & DeepSeek MLA pools, plus `ContextParallelAdjointEngine` for `128K–256K+` multi-GPU scaling. See [Integrations Docs](https://kaushalnandaniya.github.io/dag-kv/integrations/) and [`examples/05_vllm_kv_connector.py`](https://github.com/kaushalnandaniya/dag-kv/blob/main/examples/05_vllm_kv_connector.py).

---

## Headline Benchmarks (`v0.9.0` & `v0.8.0`)

<div align="center">
  <img src="https://raw.githubusercontent.com/kaushalnandaniya/dag-kv/main/assets/dag_kv_v09_flagship.png" alt="DAG-KV v0.9.0 Flagship Benchmarks: Zero-Fork CoW Bridge Repair, 256K Context Parallelism & SGLang Adapter" width="96%" />
</div>

### `v0.9.0` Zero-Fork CoW Bridge, `256K` Context Parallel & SGLang Suites (Dual RTX 2080 Ti)

| `v0.9.0` Capability (`Dual 11 GB RTX 2080 Ti`) | Baseline | **DAG-KV (`v0.9.0`)** | Verified Gain / Fidelity |
|---|---|---|---|
| **Zero-Fork `vLLM` CoW Bridge (`Qwen2.5-3B` `4K`/`6K`)** | `854.0` / `1,351.8 ms` Dense (`0/3`–`1/3` @ `0%` br.) | **`166.5` / `196.6 ms`** (`~3.9%` CoW Bridge) | **`5.13×` / `6.88×` TTFT \| `3/3 (100% EM)`** |
| **Zero-Fork `vLLM` Scaled RoPE (`Llama-3.2-3B` `4K`/`6K`)** | `965.3` / `1,579.5 ms` Dense | **`189.1` / `255.1 ms`** (`~3.9%` CoW Bridge) | **`5.11×` / `6.19×` TTFT \| `3/3 (100% EM)`** |
| **Dual-GPU `ContextParallelAdjointEngine` (`128K` / `256K`, `36L`)** | FP16 **OOM (`>10.75 GB`)** \| Single K8V4 `133.8` / `206.4 ms` | **`74.06` / `136.91 ms`** (`909` / `1,818 MB/GPU`) | **`1.81×` / `1.51×` vs K8V4 \| `5.07×` VRAM \| `8e-6` diff** |
| **Zero-Fork `DAGKVSGLangRadixAdapter` (MHA `16K` / MLA `32K`)** | `0%` Permuted Prefix Hit | **`26.55 ms` (`32.95 GB/s`) / `29.90 ms` (`31.74 GB/s`)** | **`100%` hit \| `0.0` MLA latent `c_kv` drift** |

<div align="center">
  <img src="https://raw.githubusercontent.com/kaushalnandaniya/dag-kv/main/assets/dag_kv_v08_systems.png" alt="DAG-KV v0.8.0 Production Systems Benchmarks on H200 NVL and 2-Node 100GbE RoCE" width="96%" />
</div>

### Production Systems & Serving Benchmarks (`v0.8.0` on NVIDIA H200 NVL & 2-Node `100GbE RoCE`)

| Production Systems Upgrade (`v0.8.0`) | Baseline | **DAG-KV (`v0.8.0`)** | Verified Gain / Fidelity |
|---|---|---|---|
| **Split-KV Triton MLA Prefill (`DeepSeek-V2-Lite`, 27L)** | `58.2 / 64.1 / 97.2 ms` (PyTorch) | **`3.99 / 11.21 / 41.40 ms`** (`4K/16K/64K`) | **`14.59× / 5.72× / 2.35×`** (`max_diff ≤ 1.5e-5`, `8.89×` KV comp) |
| **Live Unpatched `vLLM 0.34.0 + DAGKVConnector` (`14B`)** | `187.2 / 400.4 / 904.7 ms` (APC `0%`) | **`30.77 / 36.72 / 50.27 ms`** (`100%` hit) | **`6.08×` (`4K`) / `10.90×` (`8K`) / `18.00×` (`16K`)** |
| **16K Multi-Tenant QPS (`14B`, `8 QPS` Poisson)** | `21.24 s` vLLM / `22.04 s` SGLang P99 | **`10.23 s` (`K8V4+Bridge`) / `1.06 s` (`vLLM+DAGKV`)** | **`1.84 req/s` (`100%` EM) / `6.62 req/s` (`20.0×` P99)** |
| **2-Node `100GbE RoCE` Disagg. Serving (`18.5K` `K8V4`)** | `592.34 ms` Blackwell Dense | **`98.86 ms` warm / `165.28 ms` cold** | **`5.99×` warm / `3.58×` cold** (`39.72 Gbps` over `bnxt_re0`) |

<div align="center">
  <img src="https://raw.githubusercontent.com/kaushalnandaniya/dag-kv/main/assets/dag_kv_v1_flagship.png" alt="DAG-KV v0.7 Flagship Evaluation on NVIDIA H200 NVL and RTX PRO 6000 Blackwell" width="96%" />
</div>

### Live 3-Way H200 Head-to-Head (`vLLM 0.34.0` vs. `SGLang 1.0.0` vs. `DAG-KV`)

| Workload (NVIDIA H200 NVL 141 GB, `sm_90`) | `vLLM 0.34.0` APC | `SGLang 1.0.0` RadixAttn | **DAG-KV (`K8V4`)** | Speedup vs. vLLM / SGLang |
|---|---:|---:|---:|---|
| `Qwen2.5-3B` — `9.2K` Permuted RULER | 121.89 ms (0%) | 103.26 ms (0%) | **37.36 ms (100%)** | **3.26× / 2.76×** (`3/3 EM`) |
| `Qwen2.5-3B` — `18.5K` Permuted RULER | 298.16 ms (0%) | 263.95 ms (0%) | **99.52 ms (100%)** | **3.00× / 2.65×** (`3/3 EM`) |
| `Qwen2.5-3B` — `18.5K` Same-Order Prefix Hit | 32.28 ms | **24.57 ms** | **25.04 ms (Bypass)** | **1.29× vs vLLM** (within `0.47 ms` of SGLang) |
| `Qwen2.5-14B` — `9.2K` Permuted RULER | 487.09 ms (0%) | 437.92 ms (0%) | **102.06 ms (100%)** | **4.77× / 4.29×** (`3/3 EM`) |
| `Qwen2.5-14B` — `18.5K` Permuted RULER | 1,168.91 ms (0%) | 1,000.38 ms (0%) | **292.18 ms (100%)** | **4.00× / 3.42×** (`3/3 EM`) |
| `Qwen2.5-14B` — Live IDE Edit (`pytorch_fallbacks.py`) | 157.36 ms (miss) | **68.27 ms** | **71.15 ms (AST Delta)** | **2.21× vs vLLM** (`92.7%` AST reuse) |

### LongBench vs. CacheBlend, `Qwen2.5-32B`, Real `DeepSeek-V2-Lite` MLA & `100GbE RoCE RDMA`

| Evaluation Suite (`H200 NVL` & `RTX PRO 6000 Blackwell`) | Baseline | **DAG-KV (`v0.7`)** | Verified Gain / Fidelity |
|---|---:|---:|---|
| **LongBench Macro Avg (`N=111`, 4 tasks, `Qwen2.5-14B`)** | Dense `410.3 ms` (`43.69`) / CB-15% `185.7 ms` (`40.36`) | **`88.3 ms` (`40.70`)** | **Beats CB-15% @ `2.10×` faster / `4.65×` vs Dense** |
| **`Qwen2.5-32B` (64 GB) Permuted `8.4K` / `33.8K` (FP8)** | `1,199.6` / `6,741.3 ms` (Dense) | **`119.6` / `963.7 ms`** | **`10.03×` / `7.00×` faster \| `3/3 EM`** |
| **`Qwen2.5-32B` & `14B` Lossless Speculative Decode** | `37.2` / `69.9 tok/s` | **`242.0` / `352.1 tok/s`** | **`6.50×` (32B) / `5.04×` (14B) \| 100% lossless** |
| **Real `DeepSeek-V2-Lite-Chat` Absorbed MLA (6-Doc / `32K`)** | `1/3 EM` (`0%`) / `1,695.1 ms` | **`3/3 EM` / `199.8 ms`** | **`8.89×` KV compression \| `8.48×` @ `32K`** |
| **2-Node `100GbE RoCE` RDMA: H200 → Blackwell (`bnxt_re0`)** | `99.9 MB/s` (1GbE HTTP) | **`10.44 GB/s` (`83.5 Gbps`)** | **`91.8%` of `ib_write_bw` ceiling (`107×` HTTP, bit-exact)** |
| **Blackwell `sm_120` 64K GQA-SplitKV & DeepSeek MLA** | `47.9 ms` FP16 / `215 ms` PT | **`33.3 ms` K8V4 / `2.00 ms` MLA** | **`1.44×` @ 64K / `107.3×` MLA (`8.01 ms` @ 64K)** |

> See **[Full Multi-Generation Benchmarks](https://kaushalnandaniya.github.io/dag-kv/benchmarks/)** (including RTX 2080 Ti vs. `vLLM 0.6.6`, quantization Pareto, 8K concurrency ceiling, CUDA Graphs, and TP=2) and **[`benchmarks/README.md`](https://github.com/kaushalnandaniya/dag-kv/blob/main/benchmarks/README.md)** for exact reproduction commands.

---

## How It Works

```mermaid
flowchart LR
    A["Documents / AST Symbols"] --> B["Sink-Canonicalized Isolated Prefill"]
    B --> C[("Read-Only Paged Pool<br/>FP16 / FP8 / K8V4 / INT4 / MLA")]
    C --> D["Dynamic DAG Assembly<br/>(Any Permutation · Block Delta Δ_b)"]
    D --> E["Query-Side Adjoint RoPE<br/>q_adj = R(-Δ_b) q in SRAM"]
    D --> F["Layer-1 Q1 LSE + 1D NMS<br/>Bridge Repair (4% → 1.5%)"]
    F --> G["Request-Private CoW Shadow Blocks"]
    E --> H["GQA-SplitKV / MLA Decode<br/>+ Speculative / CUDA Graphs"]
    G --> H
    C <--> I["4-Tier Fabric: HBM ↔ Pinned RAM ↔ NVMe ↔ 100GbE RoCE RDMA"]
```

1. **Query-Side Adjoint RoPE in $\mathrm{SO}(2)$:** Because RoPE matrices satisfy $\mathcal{R}(p + \Delta_b) = \mathcal{R}(\Delta_b)\mathcal{R}(p)$ and $\mathcal{R}(\Delta_b)^T = \mathcal{R}(-\Delta_b)$, counter-rotating queries in Triton SRAM registers preserves exact relative positions while keeping physical KV blocks **100% immutable and globally shareable across concurrent tenants**:
   $$\big\langle \tilde{\mathbf{q}}_{\text{global}},\, \mathcal{R}(\Delta_b)\tilde{\mathbf{k}}_{\text{canon}} \big\rangle = \big\langle \mathcal{R}(-\Delta_b)\tilde{\mathbf{q}}_{\text{global}},\, \tilde{\mathbf{k}}_{\text{canon}} \big\rangle$$
2. **Canonical Attention Sink Isolation:** Every chunk is prefilled behind a shared 4-token canonical sink prefix (`[0..3]`) and sliced to payload offsets `[4..L+3]`, eliminating norm pathologies when relocated to $\Delta_b > 0$.
3. **Exact Layer-1 $Q_1$ LSE + Submodular Pyramid Repair:** Captures local Log-Sum-Exp $\ell_i^{\text{local}}$ during isolated prefill and bounds cross-chunk drift via $\alpha_i = \sigma(\ell_{i\to\text{prior}} - \ell_i^{\text{local}})$, repairing only `4.0% → 1.5%` diverse bridge tokens (or latent-space MLA bridges) into Copy-on-Write shadow blocks.

---

## Support Matrix

| Dimension | Supported Targets |
|---|---|
| **Model Families** | Qwen-2 / 2.5 / 3 (QK-Norm), Llama-2 / 3 / 3.2, DeepSeek-V2 / V3 / R1 (**Absorbed MLA** `DeepSeekMLADAGKVEngine`), Mistral / Mixtral (SWA), Gemma-2 (logit softcapping + alternating SWA) |
| **Hardware & Backends** | NVIDIA CUDA (`sm_75` Turing → `sm_90` Hopper → `sm_120` Blackwell, Triton JIT), AMD ROCm (Triton), Apple Silicon (`mlx_backend.py` + MPS), Host CPU (vectorized PyTorch fallback) |
| **KV Compression** | `none` (FP16/BF16), Native `fp8` (`sm_89+`), `int8` (`1.97×`), **`k8v4`** (`2.53×`, default), `int4` (`3.05×`), Native Absorbed MLA (`8.89×`) |
| **Parallelism & Serving** | Single-GPU, `128K–256K+` Ring / Context-Parallel (`ContextParallelAdjointEngine`), Megatron `TP=2`, Ping-Pong Pipeline, CUDA Graph Decode, Speculative Decoding, OpenAI SSE Server |
| **Storage & Cluster Fabric** | HBM → `PinnedCPUPool` → NVMe `DiskKVCache` (`SCHEMA_VERSION=1.0`) → `NCCLRDMAKVStore` (100GbE RoCE/IB), `BinaryStreamKVStore`, `NIXLRDMAKVStore`, `SharedHTTPKVStore`, Redis, S3 |
| **Ecosystem Integrations** | Zero-fork **vLLM v0 & v1 (`DAGKVvLLMConnector` + CoW Bridge)**, **SGLang Radix/HiCache (`DAGKVSGLangRadixAdapter`)**, **Hugging Face**, **LangChain**, **LlamaIndex**, **MCP (`dag-kv mcp`)**, **Tree-sitter / Python AST**, **OpenTelemetry** |

---

## Development & Testing

```bash
git clone https://github.com/kaushalnandaniya/dag-kv.git
cd dag-kv
pip install -e ".[dev]"
ruff check dag_kv tests
pytest -v tests/                     # Full GPU suite (123 tests)
CUDA_VISIBLE_DEVICES="" pytest -v    # CPU-only fallback suite (macOS / CI)
```

See [CONTRIBUTING.md](https://github.com/kaushalnandaniya/dag-kv/blob/main/CONTRIBUTING.md), [CODE_OF_CONDUCT.md](https://github.com/kaushalnandaniya/dag-kv/blob/main/CODE_OF_CONDUCT.md), and [SECURITY.md](https://github.com/kaushalnandaniya/dag-kv/blob/main/SECURITY.md) for guidelines.

---

## Citation & License

If you use DAG-KV in your research or serving stack, please cite our work (also available via GitHub's **"Cite this repository"** button from [`CITATION.cff`](https://github.com/kaushalnandaniya/dag-kv/blob/main/CITATION.cff)):

```bibtex
@software{nandaniya2026dagkv,
  title   = {{DAG-KV: Position-Decoupled Graph KV Cache with Query-Side Adjoint RoPE and LSE-Bounded Sparse Bridge Repair}},
  author  = {Nandaniya, Kaushal Dineshbhai},
  year    = {2026},
  version = {0.9.0},
  url     = {https://github.com/kaushalnandaniya/dag-kv}
}
```

Released under the [Apache License 2.0](https://github.com/kaushalnandaniya/dag-kv/blob/main/LICENSE).
