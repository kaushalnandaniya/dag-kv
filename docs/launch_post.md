# DAG-KV v0.9.0: Zero-Fork CoW Bridge Repair (`100%` EM in `vLLM`), `256K` Context Parallelism & Zero-Fork `SGLang` Radix/HiCache Adapter

**DAG-KV `v0.9.0`** is out now — building directly on our `v0.7.0` / `v0.8.0` Hopper H200, Blackwell RTX PRO 6000, and `100GbE RoCE` releases to close three major systems gaps:

1. **Selective Sparse CoW Bridge Repair inside Zero-Fork `DAGKVvLLMConnector`:**
   Previously (`v0.8.0`), zero-fork `vLLM` segment stitching achieved `6.08×–18.00×` TTFT but dropped EM on hard multi-hop permuted prompts when `0%` of boundary/high-norm tokens were refreshed. `DAGKVvLLMConnector(enable_bridge_repair=True)` now repairs only **`~3.85%–3.99%` boundary, KV-norm, and Query-IDF tokens** into request-private Copy-on-Write offsets across `vLLM` RFC `#42082` `4D [B, KVH, BS, 2*D]` KV caches while automatically supporting **Llama-3 piecewise scaled RoPE (`_build_inv_freq`)**.
   - `Qwen2.5-3B-Instruct`: lifts `0/3 → 3/3 (100% EM)` at `4K` (**`5.13×`** TTFT) and `1/3 → 3/3 (100% EM)` at `6K` (**`6.88×`** TTFT).
   - `meta-llama/Llama-3.2-3B-Instruct`: fixes piecewise scaled RoPE to **`3/3 (100% EM)`** at **`5.11×` (`4K`)** and **`6.19×` (`6K`)**.
2. **`128K–256K+` Multi-GPU Ring / Context-Parallel Adjoint Attention (`ContextParallelAdjointEngine`):**
   Extends Triton K8V4 and FP16 adjoint paged kernels with dynamic `max_abs_delta` RoPE `eff_bias`, `return_lse=True`, and CUDA-event stream overlap (`trust_delta_bias=True`). Merging exact online Log-Sum-Exp across shards transfers only **`4.06 KB/layer`**.
   - Scales 36-layer `Qwen2.5-3B` up to **`262,144` (`256K`) tokens** across dual `11 GB` RTX 2080 Ti GPUs (`1,818.0 MB/GPU`, `5.07×` less VRAM than FP16 which OOMs at `>=128K`), achieving **`1.81×` (`128K`: `74.06 ms` vs `133.84 ms`)** and **`1.51×` (`256K`: `136.91 ms` vs `206.40 ms`)** over single-GPU K8V4 with **`8.0e-6` max diff**.
3. **Zero-Fork SGLang RadixAttention & HiCache Permuted Adapter (`DAGKVSGLangRadixAdapter`):**
   Lifts SGLang from `0% → 100%` permuted segment reuse without forking SGLang for both `MHATokenToKVPool` (`Qwen2.5-7B` 28L: `26.55 ms` @ `16K`, **`32.95 GB/s`**) and DeepSeek `MLATokenToKVPool` (`DeepSeek-V2-Lite` 27L: `29.90 ms` @ `32K`, **`31.74 GB/s`**, **`0.0` latent `c_kv` drift**).
4. **Ergonomics & Polish:** Explicit `device=`/`dtype=` kwargs on `patch_hf_model`, Gradio 5/6 compatibility in `demo/app.py`, grouped weekly Dependabot PRs, and refreshed preprints (`paper/dag_kv_arxiv_preprint.pdf`, `paper/dag_kv_paper.pdf`).

---

## Try `v0.9.0` in 30 Seconds

```bash
pip install -U dag-kv
dag-kv info
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from dag_kv import patch_hf_model

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")

dag_model = patch_hf_model(model, tokenizer, quantization="k8v4")
doc_a = dag_model.prefill_chunk("Service A: ...")
doc_b = dag_model.prefill_chunk("Service B: ...")

# 100% KV reuse in ANY order!
print(dag_model.generate([doc_b, doc_a], prompt_suffix="How do A and B interact?"))
```

---

## Carried-Forward H200 / Blackwell Highlights (`v0.7.0–v0.8.0`)

- **Split-KV Triton Absorbed MLA Prefill (`H200`):** **`14.59×` (`4K`) → `5.72×` (`16K`) → `2.35×` (`64K`)** on 27L `DeepSeek-V2-Lite` (`8.89×` native KV compression).
- **Live 3-Way H200 Head-to-Head:** Beats live `vLLM 0.34.0` APC (**`4.77×` / `4.00×`**) and `SGLang 1.0.0` Radix (**`4.29×` / `3.42×`**) on `Qwen2.5-14B` (`3/3 EM`), and beats **CacheBlend-15%** on LongBench (`N=111`, `40.70` vs `40.36` @ **`2.10×` lower TTFT**).
- **`Qwen2.5-32B-Instruct` & `100GbE RoCE` RDMA:** `10.03×` (`8.4K`) / `7.00×` (`33.8K`) in FP8, `242.0 tok/s` lossless spec decode, **`10.44 GB/s` (`83.50 Gbps`)** raw H200 → Blackwell transfer, and **`5.99×` warm / `3.58×` cold** disaggregated serving (`39.72 Gbps`).

Repo: https://github.com/kaushalnandaniya/dag-kv | Paper: `paper/dag_kv_arxiv_preprint.pdf`
