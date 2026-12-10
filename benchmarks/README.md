# DAG-KV Benchmark & Reproduction Suite

This directory contains all benchmark drivers, figure generators, and verified JSON result artifacts used in the DAG-KV repository and research paper.

## Flagship `v0.10` Suites (Frontier `Qwen4-35B-A3B-FP8` Hybrid MoE & Brutal Multimodal Stress)

| Suite | Script | Verified Artifact(s) |
|---|---|---|
| **`Qwen/Qwen4-35B-A3B-FP8` H200 Brutal Multimodal Suite** (30 Gated-DeltaNet + 10 QSA + 20B PLE, Dense vs Pure Associative vs Selective Conflict Replay across 4 chaos orders + live AST edits & Whisper voice #5) | [`bench_qwen4_35b_a3b_h200.py`](bench_qwen4_35b_a3b_h200.py) | [`h200_qwen4_35b_a3b_results.json`](h200_qwen4_35b_a3b_results.json) |
| **Brutal Real-World Multimodal Stress Suite** (`Qwen2.5-32B`, `Qwen2.5-14B`, `Qwen2.5-7B` sharded, `Qwen2.5-3B`, `Llama-3.2-3B`, live Edge-TTS → Whisper GPU ASR voice memos, AST edits, tight-VRAM LRU NVMe thrash & live `vLLM` CoW Bridge) | [`bench_brutal_realworld_multimodal.py`](bench_brutal_realworld_multimodal.py) | [`h200_brutal_realworld_results.json`](h200_brutal_realworld_results.json), [`brutal_realworld_results.json`](brutal_realworld_results.json) |

## Flagship `v0.9.0` Suites (Zero-Fork CoW Bridge, `256K` Context Parallel & SGLang Adapter)

| Suite | Script | Verified Artifact(s) |
|---|---|---|
| **Selective CoW Bridge Repair in `DAGKVvLLMConnector` (`Qwen2.5-3B` & `Llama-3.2-3B`), `16K→256K` Dual-GPU `ContextParallelAdjointEngine` (`K8V4`), and Zero-Fork `DAGKVSGLangRadixAdapter` (MHA & DeepSeek MLA)** | [`bench_v09_flagship.py`](bench_v09_flagship.py) | [`v09_flagship_results.json`](v09_flagship_results.json) |

## Flagship `v0.8.0` Systems Suites (H200 NVL & 2-Node `100GbE RoCE`)

| Suite | Script | Verified Artifact(s) |
|---|---|---|
| **Fused Split-KV Triton MLA Prefill (`DeepSeek-V2-Lite` 4K–64K)** | [`bench_h200_mla_triton_prefill.py`](bench_h200_mla_triton_prefill.py) | [`h200_mla_triton_prefill_results.json`](h200_mla_triton_prefill_results.json) |
| **Live Zero-Fork `vLLM 0.34.0 + DAGKVConnector` E2E (`4K–16K`)** | [`bench_h200_vllm_v1_live_e2e.py`](bench_h200_vllm_v1_live_e2e.py) | [`h200_vllm_v1_live_e2e_results.json`](h200_vllm_v1_live_e2e_results.json) |
| **16K 4-Way Multi-Tenant Poisson QPS (`vLLM` vs `SGLang` vs `DAG-KV`)** | [`bench_h200_multitenant_qps.py`](bench_h200_multitenant_qps.py) | [`h200_multitenant_qps_results.json`](h200_multitenant_qps_results.json) |
| **2-Node `100GbE RoCE` Disaggregated Prefill→Decode (`DisaggregatedRDMAWorker`)** | [`bench_disagg_roce_14b.py`](bench_disagg_roce_14b.py) | [`multinode_disagg_roce_results.json`](multinode_disagg_roce_results.json) |

## Flagship `v0.7.0` Suites (Hopper H200 / Blackwell / Multi-Node RDMA)

| Suite | Script | Verified Artifact(s) |
|---|---|---|
| **Live 3-Way Head-to-Head (`vLLM 0.34.0` vs. `SGLang 1.0.0` vs. DAG-KV) + `vLLM v1` GPU Verification** | [`bench_h200_vs_vllm.py`](bench_h200_vs_vllm.py), [`bench_h200_sglang_and_vllm_v1.py`](bench_h200_sglang_and_vllm_v1.py) | [`h200_vs_vllm_results.json`](h200_vs_vllm_results.json), [`h200_sglang_results.json`](h200_sglang_results.json), [`h200_vllm_v1_plugin_results.json`](h200_vllm_v1_plugin_results.json) |
| **Standardized Real LongBench (`N=111`) vs. CacheBlend HKVD `15%`** | [`bench_longbench_cacheblend.py`](bench_longbench_cacheblend.py) | [`h200_longbench_cacheblend_results.json`](h200_longbench_cacheblend_results.json) |
| **Real `DeepSeek-V2-Lite-Chat` Absorbed MLA & `Qwen2.5-32B` Scaling** | [`bench_deepseek_mla_and_32b.py`](bench_deepseek_mla_and_32b.py) | [`h200_deepseek_mla_results.json`](h200_deepseek_mla_results.json), [`h200_qwen32b_results.json`](h200_qwen32b_results.json) |
| **Live 2-Node `100GbE RoCE` RDMA (`bnxt_re0`, H200 → Blackwell)** | [`bench_multinode_rdma_100g.py`](bench_multinode_rdma_100g.py) | [`multinode_rdma_100g_results.json`](multinode_rdma_100g_results.json) |
| **Hopper `sm_90` & Blackwell `sm_120` 64K GQA-SplitKV / FP8 / MLA Microbenchmarks** | [`bench_cluster_flagship.py`](bench_cluster_flagship.py), [`bench_cluster_e2e.py`](bench_cluster_e2e.py) | [`h200_kernel_results.json`](h200_kernel_results.json), [`rtx_pro_6000_kernel_results.json`](rtx_pro_6000_kernel_results.json), [`h200_e2e_results.json`](h200_e2e_results.json), [`rtx_pro_6000_e2e_results.json`](rtx_pro_6000_e2e_results.json) |
| **RTX 2080 Ti Live `vLLM 0.6.6` Head-to-Head, Speculative, Quantization Pareto & AST Delta** | [`bench_vs_vllm_apc.py`](bench_vs_vllm_apc.py), [`bench_v061_suite.py`](bench_v061_suite.py), [`pareto_quant_benchmark.py`](pareto_quant_benchmark.py), [`eval_public_benchmarks.py`](eval_public_benchmarks.py) | [`v06_vs_vllm_results.json`](v06_vs_vllm_results.json), [`v061_suite_results.json`](v061_suite_results.json), [`pareto_results.json`](pareto_results.json), [`v04_eval_results.json`](v04_eval_results.json) |

## Quick Reproduction Commands

```bash
# 1. Real DeepSeek-V2-Lite Absorbed MLA + Qwen2.5-32B scaling (single H200 / >=80 GB GPU)
python3 benchmarks/bench_deepseek_mla_and_32b.py

# 2. Standardized LongBench vs CacheBlend-15% (place LongBench *.jsonl under data/longbench/)
python3 benchmarks/bench_longbench_cacheblend.py --data-dir data/longbench --samples-per-task 30

# 3. Live vLLM v1 plugin GPU verification + SGLang RadixAttention comparison
python3 benchmarks/bench_h200_sglang_and_vllm_v1.py --mode vllm_v1
python3 benchmarks/bench_h200_sglang_and_vllm_v1.py --mode sglang

# 4. 2-Node 100GbE RoCE RDMA KV transfer (run rank 0 on producer node, rank 1 on consumer node)
ulimit -l unlimited
NCCL_IB_HCA=bnxt_re0 NCCL_IB_GID_INDEX=0 NCCL_NET_GDR_LEVEL=0 NCCL_DMABUF_ENABLE=0 \
  python3 benchmarks/bench_multinode_rdma_100g.py --mode nccl --rank 0 --master-addr <NODE_A_IP>

# 5. Reproduce v0.10 / v0.9 flagship benchmarks & regenerate publication figures from verified JSON artifacts
python3 benchmarks/bench_qwen4_35b_a3b_h200.py --model-path Qwen/Qwen4-35B-A3B-FP8
python3 benchmarks/bench_brutal_realworld_multimodal.py --mode local
python3 benchmarks/bench_v09_flagship.py
python3 benchmarks/plot_v09_flagship.py
python3 benchmarks/plot_v08_systems.py
python3 benchmarks/plot_v1_flagship.py
python3 benchmarks/plot_cluster_flagship.py
```
