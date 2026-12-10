# Multi-Generation Benchmarks

Complete empirical evaluation of **DAG-KV `v0.10`, `v0.9.0` & `v0.8.0`** across **Hopper (NVIDIA H200 NVL 141 GB, `sm_90`)**, **Blackwell (RTX PRO 6000 96 GB, `sm_120`)**, **2-Node 100GbE RoCE RDMA (`bnxt_re0`)**, and **Turing (Dual RTX 2080 Ti 11 GB, `sm_75`)**.

All raw JSON artifacts and reproducible scripts live in [`benchmarks/`](https://github.com/kaushalnandaniya/dag-kv/tree/main/benchmarks) (see [`benchmarks/README.md`](https://github.com/kaushalnandaniya/dag-kv/blob/main/benchmarks/README.md)).

---

## `v0.10` Frontier `Qwen/Qwen4-35B-A3B-FP8` & Brutal Multimodal H200 Stress Suite

Evaluated on a single **NVIDIA H200 NVL (141 GB)** on a 30-item realistic multimodal workspace: 20 real repo files + 2 service modules + 5 live noisy Whisper GPU ASR voice memos containing contradictory overrides + K8s OOM tracebacks + Slack logs (`~9.3K–9.6K` tokens; [`bench_qwen4_35b_a3b_h200.py`](https://github.com/kaushalnandaniya/dag-kv/blob/main/benchmarks/bench_qwen4_35b_a3b_h200.py) & [`bench_brutal_realworld_multimodal.py`](https://github.com/kaushalnandaniya/dag-kv/blob/main/benchmarks/bench_brutal_realworld_multimodal.py)).

### A. `Qwen/Qwen4-35B-A3B-FP8` (30 Gated-DeltaNet + 10 QSA + 20B PLE, `89.02 GB` Peak VRAM)

| Trial / Order (`NVIDIA H200 NVL`) | Tokens | Dense Baseline (TTFT / E2E / Score) | DAG-KV Pure Assoc (`0%` replay) | **DAG-KV Assoc + Selective Replay** |
|---|---:|---|---|---|
| **Order 1 (Interleaved)** | `9,626` | `1,447.2 ms` / `2,787.0 ms` (`6/6`) | `110.8 ms` (`13.06×`), `6/6` | **`341.8 ms` (`4.23×`) / `1,683.5 ms` (`1.66×` E2E), `6/6`** (`248` tok = `2.6%`) |
| **Order 2 (Voice First)** | `9,626` | — | `111.7 ms`, `2/6` | **`315.1 ms` / `1,746.7 ms`, `6/6`** (`248` tok = `2.6%`) |
| **Order 3 (Mid Swap)** | `9,626` | — | `111.1 ms`, `0/6` | **`312.0 ms` / `1,741.9 ms`, `6/6`** (`248` tok = `2.6%`) |
| **Order 4 (Subset + Noise)** | `4,098` | `627.9 ms` / `1,961.1 ms` (`6/6`) | `88.5 ms` (`7.09×`), `6/6` | **`282.9 ms` (`2.22×`) / `1,701.4 ms`, `6/6`** (`248` tok = `6.0%`) |
| **Trial 2 (Live AST Edits + Voice #5)** | `9,383` | `1,420.6 ms` / `2,366.7 ms` (`4/4`, 0 leaks) | **`105.4 ms` (`13.48×`) / `1,055.1 ms`, `4/4`** | **`108.2 ms` (`13.13×`) / `1,057.3 ms` (`2.24×` E2E), `4/4`** (`0` tok replayed) |

### B. Cross-Model Comparison on the Same H200 Multimodal Suite

| Model (`NVIDIA H200 NVL`) | Trial 1 Chaos (`4` Orders) | Order-1 TTFT vs. Dense | Trial 2 (AST Edit + Voice #5) | Trial 2 TTFT vs. Dense |
|---|---:|---:|---:|---:|
| **`Qwen/Qwen4-35B-A3B-FP8`** (Assoc + Selective Replay) | **`24/24 (100%)`** | **`341.8` vs `1,447.2 ms` (`4.23×`)** | **`4/4` (`0` stale)** | **`108.2` vs `1,420.6 ms` (`13.13×`)** |
| **`Qwen/Qwen2.5-32B-Instruct`** (`K8V4` + Conflict Bridge) | `20/24 (83.3%)` | **`480.6` vs `2,227.7 ms` (`4.64×`)** | **`4/4` (`0` stale)** | **`298.2` vs `2,099.7 ms` (`7.04×`)** |
| **`Qwen/Qwen2.5-14B-Instruct`** (`K8V4` + Conflict Bridge) | `16/24 (66.7%)` | **`333.9` vs `1,373.9 ms` (`4.11×`)** | `3/4` (`0` stale) | **`233.7` vs `1,287.3 ms` (`5.51×`)** |

---

## `v0.9.0` Upgrades: Zero-Fork CoW Bridge Repair, `256K` Context Parallel & SGLang Adapter (Dual RTX 2080 Ti)

### A. Selective CoW Bridge Repair inside Zero-Fork `DAGKVvLLMConnector` (`enable_bridge_repair=True`)

| Model & Context | Dense Prefill | Zero-Fork Connector (`0%` Bridge) | **Zero-Fork CoW Bridge (`~3.9%`)** | EM Lift & Speedup |
|---|---:|---:|---:|---|
| `Qwen2.5-3B-Instruct` — `4,096` (`4,197` tok) | `854.03 ms` (`3/3`) | `103.93 ms` (`8.22×`, `0/3 EM`) | **`166.53 ms`** (`3.85%`) | **`0/3 → 3/3 (100% EM)` \| `5.13×`** |
| `Qwen2.5-3B-Instruct` — `6,144` (`6,245` tok) | `1,351.84 ms` (`3/3`) | `107.14 ms` (`12.62×`, `1/3 EM`) | **`196.61 ms`** (`3.99%`) | **`1/3 → 3/3 (100% EM)` \| `6.88×`** |
| `Llama-3.2-3B-Instruct` — `4,096` (`4,197` tok) | `965.31 ms` (`3/3`) | `117.68 ms` (`8.20×`, `3/3 EM`) | **`189.09 ms`** (`3.85%`) | **`3/3 (100% EM)` \| `5.11×`** |
| `Llama-3.2-3B-Instruct` — `6,144` (`6,245` tok) | `1,579.52 ms` (`3/3`) | `156.42 ms` (`10.10×`, `3/3 EM`) | **`255.09 ms`** (`3.99%`) | **`3/3 (100% EM)` \| `6.19×`** |

### B. `16K → 256K` Dual-GPU `ContextParallelAdjointEngine` (36L `Qwen2.5-3B`, `K8V4`)

| Context Length | FP16 (36L) VRAM / Latency | Single-GPU K8V4 VRAM / Latency | **Dual-GPU CP K8V4 / GPU** | Speedup vs K8V4 / VRAM Savings / Diff |
|---|---:|---:|---:|---|
| `16,384` (`16K`) | `576.0 MB` / `19.22 ms` | `227.2 MB` / `19.88 ms` | **`113.6 MB`** / `59.91 ms` | `0.33×` / **`5.07×`** / `3.1e-5` |
| `32,768` (`32K`) | `1,152.0 MB` / `30.48 ms` | `454.5 MB` / `39.82 ms` | **`227.2 MB`** / `59.79 ms` | `0.67×` / **`5.07×`** / `1.5e-5` |
| `65,536` (`64K`) | `2,304.0 MB` / `61.61 ms` | `909.0 MB` / `71.56 ms` | **`454.5 MB`** / **`61.19 ms`** | **`1.17×`** / **`5.07×`** / `1.5e-5` |
| `131,072` (`128K`) | `4,608.0 MB` / **OOM (`>10.75 GB`)** | `1,818.0 MB` / `133.84 ms` | **`909.0 MB`** / **`74.06 ms`** | **`1.81×`** / **`5.07×`** / `1.5e-5` (`4.06 KB/L` LSE) |
| `262,144` (`256K`) | `9,216.0 MB` / **OOM (`>10.75 GB`)** | `3,636.0 MB` / `206.40 ms` | **`1,818.0 MB`** / **`136.91 ms`** | **`1.51×`** / **`5.07×`** / **`8.0e-6`** |

### C. Zero-Fork `DAGKVSGLangRadixAdapter` (`0% → 100%` Permuted Segment Hit)

| Architecture (`SGLang` Pool) | `4K` | `8K` | `16K` | `32K` | Fidelity |
|---|---:|---:|---:|---:|---|
| `Qwen2.5-7B` MHA (`28L`, `MHATokenToKVPool`) | `22.75 ms` (`9.62 GB/s`) | `23.74 ms` (`18.43 GB/s`) | **`26.55 ms` (`32.95 GB/s`)** | — | `100%` permuted hit |
| `DeepSeek-V2-Lite` MLA (`27L`, `MLATokenToKVPool`) | `25.23 ms` (`4.70 GB/s`) | `25.88 ms` (`9.17 GB/s`) | `27.33 ms` (`17.37 GB/s`) | **`29.90 ms` (`31.74 GB/s`)** | `0.0` latent `c_kv` drift |

---

## 0. `v0.8.0` Production Systems Benchmarks (H200 NVL & 2-Node `100GbE RoCE`)

### 0.1 Fused Split-KV Triton Absorbed MLA Prefill (`DeepSeek-V2-Lite`, 27L, `H=16, D_c=512, D_r=64, Q=32`)

| Context (`NVIDIA H200 NVL`) | PyTorch BF16 (27L) | **DAG-KV Split-KV Triton (27L)** | Speedup | Max Abs Diff |
|---|---:|---:|---:|---:|
| `4,096` | 58.21 ms | **3.99 ms** | **14.59×** | `1.5e-5` |
| `8,192` | 59.80 ms | **6.35 ms** | **9.42×** | `8.0e-6` |
| `16,384` | 64.12 ms | **11.21 ms** | **5.72×** | `8.0e-6` |
| `32,768` | 77.61 ms | **21.48 ms** | **3.61×** | `4.0e-6` |
| `65,536` | 97.22 ms | **41.40 ms** | **2.35×** | `4.0e-6` |

### 0.2 Live Zero-Fork `vLLM 0.34.0` v1 Segment Connector (`DAGKVvLLMConnector`)

| Model & Context (`NVIDIA H200 NVL`) | Stock `vLLM 0.34.0` APC (`0%` hit) | **Live `vLLM 0.34.0 + DAGKVConnector` (`100%` hit)** | TTFT Speedup |
|---|---:|---:|---:|
| `Qwen2.5-3B` — `4K` / `8K` / `16K` | 46.57 / 95.08 / 221.93 ms | **19.21 / 21.09 / 25.72 ms** | **2.42× / 4.51× / 8.63×** |
| `Qwen2.5-14B` — `4K` / `8K` / `16K` | 187.23 / 400.36 / 904.68 ms | **30.77 / 36.72 / 50.27 ms** | **6.08× / 10.90× / 18.00×** |

### 0.3 16K Multi-Tenant Poisson Serving QPS (`Qwen2.5-14B-Instruct`, 24 Req/QPS on H200)

| Engine | QPS `1.0` P50 / P99 | QPS `2.0` P50 / P99 | QPS `4.0` P50 / P99 | QPS `8.0` P50 / P99 | Max Req/s | EM |
|---|---:|---:|---:|---:|---:|---:|
| `SGLang 1.0.0 Radix` (`0%` hit) | 2.89 s / 7.49 s | 6.49 s / 15.26 s | 9.49 s / 19.42 s | 11.14 s / 22.04 s | 0.97 req/s | 100.0% |
| `vLLM 0.34.0 APC` (`0%` hit) | 2.61 s / 6.92 s | 6.17 s / 14.41 s | 9.09 s / 18.59 s | 10.70 s / 21.24 s | 1.00 req/s | 100.0% |
| **`DAG-KV K8V4 + Bridge`** (`100%` hit) | **0.89 s / 1.74 s** | **1.44 s / 4.01 s** | **3.35 s / 7.94 s** | **4.77 s / 10.23 s** | **1.84 req/s** | **100.0%** |
| **`vLLM 0.34 + DAGKVConnector`** (`100%` hit, `0%` bridge) | **0.05 s / 0.15 s** | **0.05 s / 0.23 s** | **0.22 s / 0.43 s** | **0.39 s / 1.06 s** | **6.62 req/s** | 4.2–29.2% |

### 0.4 Live 2-Node `100GbE RoCE RDMA` Disaggregated Prefill → Decode (`H200 → Blackwell`)

| Metric (`Qwen2.5-3B-Instruct`, `18.5K` `K8V4`, `bnxt_re0`) | Measured Result | Notes |
|---|---:|---|
| Producer Prefill (`gpunode2` H200 NVL, 8 chunks) | **554.67 ms** | `337.68 MB` quantized `K8V4` + `Q_1`/LSE probes |
| Wire Transfer over `100GbE RoCE` (`bnxt_re0`) | **66.41 ms** | **4.97 GB/s (`39.72 Gbps`)** end-to-end incl. pool reg |
| Blackwell Local Dense Prefill (baseline) | 592.34 ms | Full recomputation on `gpunode1` |
| **Consumer Cold Disagg. (RDMA + Permuted Stitch)** | **165.28 ms** | **3.58× faster**, zero local prefill |
| **Consumer Warm Permuted Stitch (Zero Prefill)** | **98.86 ms** | **5.99× faster** (`2/3` passkey EM) |

---

## 1. Live 3-Way Head-to-Head on NVIDIA H200 NVL (`sm_90`)

Production **`vLLM 0.34.0` APC** vs. **`SGLang 1.0.0` RadixAttention** (FA3 + FlashInfer + Prefill CUDA Graphs) vs. **DAG-KV (`K8V4`, `100%` hit, `3/3` EM)**:

| Model & Workload (NVIDIA H200 NVL `sm_90`) | `vLLM 0.34.0` APC | `SGLang 1.0.0` RadixAttn | **DAG-KV (`K8V4`)** | Speedup vs. vLLM / SGLang |
|---|---:|---:|---:|---|
| `Qwen2.5-3B` — `4.6K` Permuted RULER | 60.81 ms (0%) | 53.87 ms (0%) | **23.70 ms (100%)** | **2.57× / 2.27×** (`3/3 EM`) |
| `Qwen2.5-3B` — `9.2K` Permuted RULER | 121.89 ms (0%) | 103.26 ms (0%) | **37.36 ms (100%)** | **3.26× / 2.76×** (`3/3 EM`) |
| `Qwen2.5-3B` — `18.5K` Permuted RULER | 298.16 ms (0%) | 263.95 ms (0%) | **99.52 ms (100%)** | **3.00× / 2.65×** (`3/3 EM`) |
| `Qwen2.5-3B` — `18.5K` Same-Order Prefix Hit | 32.28 ms | **24.57 ms** | **25.04 ms (Bypass)** | **1.29× vs vLLM** (within `0.47 ms` of SGLang) |
| `Qwen2.5-14B` — `9.2K` Permuted RULER | 487.09 ms (0%) | 437.92 ms (0%) | **102.06 ms (100%)** | **4.77× / 4.29×** (`3/3 EM`) |
| `Qwen2.5-14B` — `18.5K` Permuted RULER | 1,168.91 ms (0%) | 1,000.38 ms (0%) | **292.18 ms (100%)** | **4.00× / 3.42×** (`3/3 EM`) |
| `Qwen2.5-14B` — Live IDE Edit (`pytorch_fallbacks.py`) | 157.36 ms (miss) | **68.27 ms** | **71.15 ms (AST Delta)** | **2.21× vs vLLM** (`92.7%` AST reuse) |

---

## 2. Standardized Real LongBench (`N = 111`, `Qwen2.5-14B`, K8V4) vs. CacheBlend HKVD `15%`

| LongBench Task (`N`, Metric) | Dense Oracle | Isolated `0%` | CacheBlend HKVD `15%` | **DAG-KV `4% → 1.5%`** | Speedup vs. Dense / CB-15% |
|---|---:|---:|---:|---:|---|
| HotpotQA (`28`, F1) | 29.72 (`405.0 ms`) | 35.14 (`40.9 ms`) | 37.86 (`145.7 ms`) | **35.14 (`42.5 ms`)** | **9.52× / 3.42×** |
| 2WikiMultihopQA (`29`, F1) | 58.65 (`370.9 ms`) | 26.77 (`26.4 ms`) | 30.72 (`144.2 ms`) | **30.22 (`43.2 ms`)** | **8.59× / 3.34×** |
| MuSiQue (`24`, F1) | 30.47 (`425.8 ms`) | 38.34 (`28.4 ms`) | 39.74 (`156.6 ms`) | **38.69 (`42.3 ms`)** | **10.06× / 3.70×** |
| RepoBench-P (`30`, Edit-Sim) | 55.90 (`439.3 ms`) | 60.52 (`212.0 ms`) | 53.10 (`296.5 ms`) | **58.74 (`225.0 ms`)** | **1.95× / 1.32×** |
| **Macro Avg (`N = 111`)** | **43.69 (`410.3 ms`)** | **40.19 (`76.9 ms`)** | **40.36 (`185.7 ms`)** | **40.70 (`88.3 ms`)** | **Beats CB-15% @ 2.10× / 4.65× Dense** |

---

## 3. `Qwen2.5-32B`, Real `DeepSeek-V2-Lite` Absorbed MLA, Blackwell `64K` & `100GbE RoCE RDMA`

| Benchmark / Hardware (`H200 NVL` & `RTX PRO 6000 Blackwell`) | Baseline | **DAG-KV (`v0.7.0`)** | Verified Gain / Fidelity |
|---|---:|---:|---|
| H200 `Qwen2.5-32B` (64 GB) `4.3K` / `8.4K` Permuted (FP8) | 576.1 / 1,199.6 ms | **71.1 / 119.6 ms** | **8.11× / 10.03×** (`3/3 EM`) |
| H200 `Qwen2.5-32B` (64 GB) `17.0K` / `33.8K` Permuted (FP8) | 2,705.0 / 6,741.3 ms | **334.4 / 963.7 ms** | **8.09× / 7.00×** (`3/3 EM`) |
| H200 `Qwen2.5-32B` Prompt-Lookup Speculative (48 tok) | 1,289.9 ms (`37.2 tok/s`) | **198.3 ms (`242.0 tok/s`)** | **6.50× faster** (`40` accepted, lossless) |
| H200 Real `DeepSeek-V2-Lite-Chat` Absorbed MLA (6-Doc / `32K`) | `1/3` EM (`0%`) / 1,695.1 ms | **`3/3` EM / 199.8 ms** | **`8.89×` KV compression \| `8.48×` @ `32K`** |
| 2-Node 100GbE RoCE RDMA: H200 → Blackwell (`bnxt_re0`, `64`/`256 MB`) | `99.9 MB/s` (1GbE HTTP) | **`6.25` / `23.96 ms` (`10.44 GB/s`)** | **`83.50 Gbps` (`91.8%` peak, `107×` HTTP, bit-exact)** |
| Live H200 `vLLM 0.34.0` v1 Plugin (`KVConnectorBase_V1` + `v1 Attn`) | vLLM v1 Reference | **`0.0` KV diff / `0.000488` Attn** | **PASSED** (7-method v1 lifecycle) |
| H200 `Qwen2.5-14B` `36.8K` Permuted (Native FP8 `sm_90`) | 4,432.8 ms (Dense HF) | **860.3 ms** (`61.9 ms` bypass) | **5.15× permuted / 71.6× bypass** (`3/3 EM`) |
| H200 `Qwen2.5-14B` Prompt-Lookup Speculative (48 tok) | 762.2 ms (standard) | **151.3 ms (`352.1 tok/s`)** | **5.04× faster** (`39/39` accepted, lossless) |
| H200 Batched Ragged Prefill (`B=8`, 3B / 14B) | 90.7 / 154.5 ms | **16.0 / 35.2 ms** | **5.66× (3B) / 4.39× (14B)** |
| Blackwell RTX PRO 6000 (`sm_120`) 64K GQA-SplitKV (36L) | 47.87 ms (FP16) | **33.27 ms (`K8V4`, Q=32)** | **1.44× faster than FP16 @ 64K** (`41.8 ms` Q=128) |
| DeepSeek-V3 MLA Kernel (`d_c=512, d_r=64`, 16K / 64K) | 209.4 / 215.0 ms (PT 16K) | **2.14 ms (H200) / 2.00 ms (Blackwell)** | **98× (H200) / 107× (Blackwell, `8.01 ms` @ 64K)** |
| Native FP8 Tensor Core Parity (`sm_90` & `sm_120`) | Exact PyTorch Ref | **`max_diff 0.000824` (prefill)** | **`max_diff 0.000031` (decode)** |

---

## 4. Consumer Silicon & Multi-GPU Evaluation (Dual RTX 2080 Ti `sm_75`)

### 4.1 Live Head-to-Head vs. `vLLM 0.6.6.post1` APC (`Qwen2.5-3B-Instruct` FP16)

| Workload (RTX 2080 Ti) | Live `vLLM 0.6.6` APC | **DAG-KV (`K8V4` + CUDA Graphs)** | Measured Advantage |
|---|---:|---:|---|
| Same-Order Prefix Hit (control) | **51.9 ms** | **54.0 ms** (Prefix Bypass) | Within `2.1 ms` of C++ vLLM |
| Permuted RULER `2.7K` Document Cache Hit | 0% | **100%** | **+100 pp cache reuse** |
| Permuted RULER `2.7K` TTFT | 379.4 ms | **93.7 ms** | **4.05× faster \| 3/3 EM** |
| Live IDE Single-Function Edit (`pytorch_fallbacks.py`) | 427.2 ms | **147.7 ms** | **2.89× faster \| 92.7% AST reuse** |

### 4.2 Real-Weight Quantization Pareto (`Qwen2.5-3B` & `Llama-3.2-3B`, 8K KV Pool)

| Model | Quant | KV Pool (8K slots) | Compression | Stitch+Repair | Decode (ms/tok) | Multi-Chunk EM | Mean KL |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B-Instruct | FP16 | 288.0 MiB | 1.00× | 39.8 ms | 29.5 ms | 6/6 (100%) | 0.0308 |
| Qwen2.5-3B-Instruct | INT8 | 146.2 MiB | 1.97× | 49.0 ms | 38.4 ms | 6/6 (100%) | 0.0429 |
| Qwen2.5-3B-Instruct | **K8V4 (g32)** | **113.6 MiB** | **2.53×** | 50.5 ms | 41.6 ms | **6/6 (100%)** | **0.0515** |
| Qwen2.5-3B-Instruct | INT4 (K8g/V32g) | 94.5 MiB | 3.05× | 52.8 ms | 44.0 ms | 6/6 (100%) | 0.8961 |
| Llama-3.2-3B-Instruct | FP16 | 896.0 MiB | 1.00× | 31.2 ms | 29.1 ms | 5/6 (83%) | 0.2052 |
| Llama-3.2-3B-Instruct | **K8V4 (g32)** | **353.5 MiB** | **2.53×** | 133.8 ms | 42.9 ms | **6/6 (100%)** | **0.2090** |
| Llama-3.2-3B-Instruct | INT4 (K8g/V32g) | 294.0 MiB | 3.05× | 158.8 ms | 45.6 ms | 6/6 (100%) | 0.2027 |

### 4.3 Fused Quantize-and-Scatter Crossover & Batched Concurrency Ceiling (28L, 11 GB VRAM)

| Context | Mode | Max Batch | Concurrency | KV Pool | `B=1` Step | Peak KV+Attn tok/s | vs. FP16 |
|---|---|---:|---:|---:|---:|---:|---:|
| 4,096 | FP16 (`none`) | 8 | 1.00× | 3,584 MiB | 18.87 ms | 230.9 tok/s | 1.00× |
| 4,096 | **K8V4 (g32)** | **24** | **3.00×** | 4,242 MiB | 14.87 ms | **400.7 tok/s** | **1.74×** |
| 4,096 | INT4 (K8g/V32g) | 28 | 3.50× | 4,116 MiB | **12.03 ms** | 370.0 tok/s | 1.60× |
| 8,192 | FP16 (`none`) | 4 | 1.00× | 3,584 MiB | 28.96 ms | 90.7 tok/s | 1.00× |
| 8,192 | **K8V4 (g32)** | **12** | **3.00×** | 4,242 MiB | 29.77 ms | **179.2 tok/s** | **1.98×** |

### 4.4 Kernels, CUDA Graphs, TP=2 & Multi-GPU Pipeline (`2× RTX 2080 Ti`)

| Benchmark / Configuration | Baseline | **DAG-KV** | Gain / Fidelity |
|---|---|---|---|
| Prompt-Lookup Speculative Decode (`Qwen2.5-3B`, K8V4) | 873.8 ms | **494.6 ms (`104.3 tok/s`)** | **1.77× faster** (`3.36 tok/step`, lossless) |
| Batched Ragged Suffix Prefill (`B=4`, `Qwen2.5-3B`, K8V4) | 153.2 ms (serial) | **60.4 ms** | **2.54× faster** |
| Static CUDA Graph Decode (`B=1`, `K8V4`) | 34.08 ms (`29.3 tok/s`) | **15.72 ms (`63.6 tok/s`)** | **2.17× faster** (`0.000000` diff) |
| DeepSeek-V3 Absorbed MLA Decode (`4K`, `d_c=512, d_r=64`) | 175.69 ms (PyTorch) | **1.152 ms** (Triton) | **152.5× faster** (`max_diff 1e-6`) |
| 2-GPU Megatron Tensor Parallelism (`cuda:0` + `cuda:1`) | 1× GPU Oracle | **TP=2 (½ KV/GPU)** | `max_diff 4.9e-4` \| `100%` top-1 |
| Dual-GPU `cuda:0 → cuda:1` `NIXLRDMAKVStore` (`59.4 MB`) | Host copy | **11.04 ms (`5.25 GB/s`)** | Direct P2P tensor transfer |
| Async CUDA-Stream NVMe→GPU Prefetch (`72.7 MB`) | 86.32 ms (serial) | **48.36 ms** (overlapped) | **1.79× stream overlap** |
| 8K `B=1` Decode Attention (`FP16` / `K8V4`) | 0.930 / 0.903 ms | **0.223 / 0.255 ms** | **4.16× / 3.55× faster** |
| Suffix Prefill (`Q=128`, `Qwen2.5-3B` / `Llama-3.2-3B`) | 4,764.8 / 3,896.2 ms | **134.7 / 140.6 ms** | **35.38× / 27.71× faster** |
| `Qwen2.5-7B` 4-File Stitch & Ping-Pong Pipeline (`B=4×2`) | 1,441.8 ms / 23.1 tok/s | **309.5 ms / 100.4 tok/s** | **4.66× stitch / 4.35× decode** (`12/12` QA) |
| Multi-User KV VRAM (12 Sessions, `Qwen2.5-7B`) | 2,522.1 MB | **258.2 MB** | **9.8× less VRAM** |
| `ASTDeltaCache` Live IDE Edit (`block_manager.py`) | 1,552.9 ms (full) | **339.9 ms** (delta) | **4.57× faster** (`78.8%` reuse) |
