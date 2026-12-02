#!/usr/bin/env python3
"""Generates publication-grade multi-accelerator cluster benchmark figure.

Reads verified JSON results from:
  - benchmarks/h200_vs_vllm_results.json
  - benchmarks/h200_e2e_results.json
  - benchmarks/h200_kernel_results.json
  - benchmarks/rtx_pro_6000_kernel_results.json
  - benchmarks/multinode_h200_to_blackwell_results.json

Outputs:
  - assets/dag_kv_h200_blackwell.png
  - paper/arxiv/figures/dag_kv_h200_blackwell.png
"""

import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main():
    h200_vllm = json.loads((ROOT / "benchmarks" / "h200_vs_vllm_results.json").read_text())
    h200_e2e = json.loads((ROOT / "benchmarks" / "h200_e2e_results.json").read_text())
    h200_kern = json.loads((ROOT / "benchmarks" / "h200_kernel_results.json").read_text())
    blk_kern = json.loads((ROOT / "benchmarks" / "rtx_pro_6000_kernel_results.json").read_text())
    multi = json.loads((ROOT / "benchmarks" / "multinode_h200_to_blackwell_results.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), dpi=200, facecolor="#0F172A")
    for ax in axes.flat:
        ax.set_facecolor("#1E293B")
        ax.tick_params(colors="#E2E8F0", labelsize=9.5)
        for sp in ax.spines.values():
            sp.set_color("#475569")
        ax.grid(axis="y", color="#334155", alpha=0.45, linestyle="--", linewidth=0.7)
        ax.set_axisbelow(True)

    # ------------------------------------------------------------------
    # Panel A: Live Head-to-Head on NVIDIA H200 (vLLM 0.34.0 APC vs DAG-KV)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    m3 = h200_vllm["models"]["Qwen/Qwen2.5-3B-Instruct"]
    m14 = h200_vllm["models"]["Qwen/Qwen2.5-14B-Instruct"]
    labels = ["3B 9.2K\nPermuted", "3B 18.5K\nPermuted", "14B 9.2K\nPermuted", "14B 18.5K\nPermuted", "14B IDE\nEdit"]
    v_vals = [
        m3["vllm_apc"]["by_ctx"]["8192"]["permuted_ttft_ms"],
        m3["vllm_apc"]["by_ctx"]["16384"]["permuted_ttft_ms"],
        m14["vllm_apc"]["by_ctx"]["8192"]["permuted_ttft_ms"],
        m14["vllm_apc"]["by_ctx"]["16384"]["permuted_ttft_ms"],
        m14["vllm_apc"]["ide_edit_ttft_ms"],
    ]
    d_vals = [
        m3["dag_kv"]["by_ctx"]["8192"]["permuted_ttft_ms"],
        m3["dag_kv"]["by_ctx"]["16384"]["permuted_ttft_ms"],
        m14["dag_kv"]["by_ctx"]["8192"]["permuted_ttft_ms"],
        m14["dag_kv"]["by_ctx"]["16384"]["permuted_ttft_ms"],
        m14["dag_kv"]["ide_edit_ttft_ms"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, v_vals, w, label="Live vLLM 0.34.0 APC (0% hit)", color="#EF4444")
    b2 = ax.bar(x + w / 2, d_vals, w, label="DAG-KV K8V4 (100% hit, 3/3 EM)", color="#10B981")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#E2E8F0", fontsize=8.8)
    ax.set_ylabel("TTFT (ms, Lower Better)", color="#E2E8F0", fontweight="bold")
    ax.set_title("A. Live Head-to-Head on NVIDIA H200 (141 GB): vLLM 0.34.0 vs. DAG-KV", color="#F8FAFC", fontweight="bold", fontsize=10.5)
    ax.set_ylim(0, max(v_vals) * 1.24)
    for bv, bd, vv, dv in zip(b1, b2, v_vals, d_vals):
        ax.text(bv.get_x() + bv.get_width() / 2, vv + 18, f"{vv:.0f}", color="#FCA5A5", ha="center", fontsize=8.2, fontweight="bold")
        ax.text(bd.get_x() + bd.get_width() / 2, dv + 18, f"{dv:.0f}\n({vv/dv:.2f}x)", color="#6EE7B7", ha="center", fontsize=8.0, fontweight="bold")
    ax.legend(facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0", fontsize=8.5, loc="upper left")

    # ------------------------------------------------------------------
    # Panel B: Qwen2.5-14B Long-Context Permuted RULER on H200 (4.6K -> 36.8K)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    r14 = h200_e2e["models"]["Qwen/Qwen2.5-14B-Instruct"]["ruler_by_ctx"]
    ctxs = ["4096", "8192", "16384", "32768"]
    x_lbl = ["4.6K", "9.2K", "18.5K", "36.8K"]
    dense_ms = [r14[c]["dense_hf_ttft_ms"] for c in ctxs]
    k8v4_ms = [r14[c]["dag_kv"]["k8v4"]["permuted_ttft_ms"] for c in ctxs]
    fp8_ms = [
        r14["4096"]["dag_kv"]["none"]["permuted_ttft_ms"],  # 4K warm FP16/K8V4 parity
        r14["8192"]["dag_kv"]["fp8"]["permuted_ttft_ms"],
        r14["16384"]["dag_kv"]["fp8"]["permuted_ttft_ms"],
        r14["32768"]["dag_kv"]["fp8"]["permuted_ttft_ms"],
    ]
    bypass_ms = [r14[c]["dag_kv"]["k8v4"]["same_order_bypass_ms"] for c in ctxs]
    xi = np.arange(len(ctxs))
    ax.plot(xi, dense_ms, "o-", color="#EF4444", linewidth=2.4, markersize=7, label="Dense HF Prefill (Oracle)")
    ax.plot(xi, k8v4_ms, "s-", color="#38BDF8", linewidth=2.4, markersize=7, label="DAG-KV Permuted (K8V4, 3/3 EM)")
    ax.plot(xi[1:], fp8_ms[1:], "^--", color="#A855F7", linewidth=2.2, markersize=7, label="DAG-KV Permuted (Native FP8 sm_90, 3/3 EM)")
    ax.plot(xi, bypass_ms, "D-", color="#10B981", linewidth=2.2, markersize=6, label="DAG-KV Same-Order Prefix Bypass")
    ax.set_xticks(xi)
    ax.set_xticklabels(x_lbl, color="#E2E8F0")
    ax.set_xlabel("Context Length (Tokens)", color="#E2E8F0", fontweight="bold")
    ax.set_ylabel("TTFT (ms, Lower Better)", color="#E2E8F0", fontweight="bold")
    ax.set_title("B. Qwen2.5-14B Scaling up to 36.8K Tokens on H200 (All 3/3 EM)", color="#F8FAFC", fontweight="bold", fontsize=10.5)
    ax.annotate(f"4,433 ms", (3, dense_ms[3]), xytext=(2.42, dense_ms[3] - 320), color="#FCA5A5", fontweight="bold", fontsize=8.8)
    ax.annotate(f"860 ms (5.15x)", (3, fp8_ms[3]), xytext=(2.05, fp8_ms[3] + 380), color="#D8B4FE", fontweight="bold", fontsize=8.8, arrowprops=dict(arrowstyle="->", color="#D8B4FE", lw=1.0))
    ax.annotate(f"62 ms (71.6x)", (3, bypass_ms[3]), xytext=(2.12, bypass_ms[3] + 150), color="#6EE7B7", fontweight="bold", fontsize=8.5)
    ax.legend(facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0", fontsize=8.0, loc="upper left")

    # ------------------------------------------------------------------
    # Panel C: 64K GQA-SplitKV Prefill (36L, Q=32) Across Hopper H200 vs Blackwell RTX PRO 6000
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    k_ctxs = ["4096", "8192", "16384", "32768", "65536"]
    k_lbls = ["4K", "8K", "16K", "32K", "64K"]
    h_fp16 = [h200_kern["fp8_and_long_context"]["gqa_prefill_36l_ms"][c]["fp16"]["q32_36l_ms"] for c in k_ctxs]
    h_fp8 = [h200_kern["fp8_and_long_context"]["gqa_prefill_36l_ms"][c]["fp8"]["q32_36l_ms"] for c in k_ctxs]
    h_k8v4 = [h200_kern["fp8_and_long_context"]["gqa_prefill_36l_ms"][c]["k8v4"]["q32_36l_ms"] for c in k_ctxs]
    b_k8v4 = [blk_kern["fp8_and_long_context"]["gqa_prefill_36l_ms"][c]["k8v4"]["q32_36l_ms"] for c in k_ctxs]
    b_fp16 = [blk_kern["fp8_and_long_context"]["gqa_prefill_36l_ms"][c]["fp16"]["q32_36l_ms"] for c in k_ctxs]
    xk = np.arange(len(k_ctxs))
    ax.plot(xk, h_fp16, "o--", color="#F97316", linewidth=2.0, markersize=6, label="H200 NVL (sm_90) FP16")
    ax.plot(xk, h_fp8, "^-", color="#A855F7", linewidth=2.2, markersize=6.5, label="H200 NVL (sm_90) Native FP8")
    ax.plot(xk, h_k8v4, "s-", color="#38BDF8", linewidth=2.2, markersize=6.5, label="H200 NVL (sm_90) K8V4")
    ax.plot(xk, b_fp16, "x--", color="#FACC15", linewidth=1.8, markersize=6.5, label="RTX PRO 6000 Blackwell (sm_120) FP16")
    ax.plot(xk, b_k8v4, "D-", color="#10B981", linewidth=2.5, markersize=7, label="RTX PRO 6000 Blackwell (sm_120) K8V4")
    ax.set_xticks(xk)
    ax.set_xticklabels(k_lbls, color="#E2E8F0")
    ax.set_xlabel("Paged Context Length (Tokens)", color="#E2E8F0", fontweight="bold")
    ax.set_ylabel("36-Layer Attention Latency (ms)", color="#E2E8F0", fontweight="bold")
    ax.set_title("C. 4K -> 64K GQA-SplitKV Prefill: Hopper H200 vs. Blackwell RTX PRO 6000", color="#F8FAFC", fontweight="bold", fontsize=10.5)
    ax.annotate(f"Blackwell K8V4:\n33.3 ms @ 64K!", (4, b_k8v4[-1]), xytext=(2.80, 9.0), color="#6EE7B7", fontweight="bold", fontsize=8.8, arrowprops=dict(arrowstyle="->", color="#6EE7B7", lw=1.2))
    ax.annotate(f"H200 K8V4: 45.8 ms\nH200 FP8: 47.6 ms", (4, h_k8v4[-1]), xytext=(2.15, 45.5), color="#BAE6FD", fontweight="bold", fontsize=8.3, arrowprops=dict(arrowstyle="->", color="#BAE6FD", lw=1.0))
    ax.legend(facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0", fontsize=7.8, loc="upper left")

    # ------------------------------------------------------------------
    # Panel D: DeepSeek-V3 Absorbed MLA (4K -> 64K) + H200/Cluster Highlights
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    spec14 = h200_e2e["models"]["Qwen/Qwen2.5-14B-Instruct"]["speculative"]
    bat3 = h200_e2e["models"]["Qwen/Qwen2.5-3B-Instruct"]["batched_prefill"]["B=8"]
    bat14 = h200_e2e["models"]["Qwen/Qwen2.5-14B-Instruct"]["batched_prefill"]["B=8"]
    mla_h = h200_kern["deepseek_mla_scaling"]["16384"]["speedup_x"]
    mla_b = blk_kern["deepseek_mla_scaling"]["16384"]["speedup_x"]
    cats = [
        "14B Speculative\n(352 tok/s, lossless)",
        "3B Batched\nRagged (B=8)",
        "14B Batched\nRagged (B=8)",
        "14B 9.2K vs\nvLLM 0.34.0",
        "14B 36.8K FP8\nvs Dense HF",
    ]
    gains = [
        spec14["speedup_x"],
        bat3["speedup_x"],
        bat14["speedup_x"],
        m14["comparison"]["8192"]["permuted_speedup_x"],
        r14["32768"]["dag_kv"]["fp8"]["speedup_vs_dense_x"],
    ]
    cols = ["#10B981", "#38BDF8", "#60A5FA", "#A855F7", "#F59E0B"]
    y_pos = np.arange(len(cats))
    bars = ax.barh(y_pos, gains, color=cols, height=0.58)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cats, color="#E2E8F0", fontsize=8.8)
    ax.set_ylim(5.65, -0.55)
    ax.set_xlabel("Verified Speedup (x, Higher Better)", color="#E2E8F0", fontweight="bold")
    ax.set_title("D. Flagship H200 Speedups (Plus 107x MLA & 2-Node Hopper->Blackwell)", color="#F8FAFC", fontweight="bold", fontsize=10.5)
    ax.set_xlim(0, max(gains) * 1.24)
    ax.grid(axis="x", color="#334155", alpha=0.45, linestyle="--", linewidth=0.7)
    ax.grid(axis="y", visible=False)
    for bar, val in zip(bars, gains):
        ax.text(val + 0.12, bar.get_y() + bar.get_height() / 2, f"{val:.2f}x", color="#F8FAFC", va="center", fontweight="bold", fontsize=9.5)
    ax.text(
        0.50, 0.03,
        f"DeepSeek-V3 MLA 16K: {mla_h:.0f}x (H200) / {mla_b:.0f}x (Blackwell, 8.0 ms @ 64K)  |  "
        f"2-Node H200 -> Blackwell Fabric: {multi['remote_hits']}/{multi['num_chunks']} hits @ {multi['effective_network_to_gpu_mb_per_s']:.1f} MB/s (0 prefill)",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5,
        color="#E2E8F0", bbox=dict(boxstyle="round,pad=0.32", facecolor="#0F172A", edgecolor="#475569"),
    )

    fig.suptitle(
        "DAG-KV Multi-Generation Silicon Evaluation: NVIDIA H200 NVL (141 GB, sm_90) & RTX PRO 6000 Blackwell (96 GB, sm_120)",
        color="#F8FAFC", fontsize=13.0, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out1 = ROOT / "assets" / "dag_kv_h200_blackwell.png"
    out2 = ROOT / "paper" / "arxiv" / "figures" / "dag_kv_h200_blackwell.png"
    fig.savefig(str(out1), dpi=200, facecolor="#0F172A")
    plt.close(fig)
    shutil.copy2(out1, out2)
    print(f"Saved flagship cluster figure to {out1} and {out2}")


if __name__ == "__main__":
    main()
