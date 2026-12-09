#!/usr/bin/env python3
"""Generate publication-grade 4-panel DAG-KV v0.9.0 Flagship Figure.

Reads verified Dual RTX 2080 Ti JSON from `benchmarks/v09_flagship_results.json`.

Outputs:
  - `assets/dag_kv_v09_flagship.png`
  - `paper/arxiv/figures/dag_kv_v09_flagship.png`
"""

import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    data = json.loads(Path("benchmarks/v09_flagship_results.json").read_text(encoding="utf-8"))
    sa = data["suite_a_vllm_cow_bridge"]
    sb = data["suite_b_context_parallel_256k"]
    sc = data["suite_c_sglang_radix_adapter"]

    plt.rcParams.update({
        "figure.facecolor": "#0B1120",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#E2E8F0",
        "text.color": "#F8FAFC",
        "xtick.color": "#CBD5E1",
        "ytick.color": "#CBD5E1",
        "grid.color": "#1E293B",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 9.5,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.6), dpi=220)
    fig.patch.set_facecolor("#0B1120")

    # ------------------------------------------------------------------
    # Panel A: Zero-Fork DAGKVvLLMConnector Selective CoW Bridge Repair
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    configs_a = [
        ("Qwen2.5-3B-Instruct", "4096", "Qwen2.5\n4K"),
        ("Qwen2.5-3B-Instruct", "6144", "Qwen2.5\n6K"),
        ("meta-llama/Llama-3.2-3B-Instruct", "4096", "Llama-3.2\n4K"),
        ("meta-llama/Llama-3.2-3B-Instruct", "6144", "Llama-3.2\n6K"),
    ]
    key_map = {
        "Qwen2.5-3B-Instruct": "Qwen/Qwen2.5-3B-Instruct",
        "meta-llama/Llama-3.2-3B-Instruct": "meta-llama/Llama-3.2-3B-Instruct",
    }
    dense_ms, zero_ms, cow_ms = [], [], []
    zero_em, cow_em, cow_sp, cow_pct = [], [], [], []
    for mlabel, ctx, _ in configs_a:
        rec = sa[key_map[mlabel]][ctx]
        dense_ms.append(rec["dense_ttft_ms"])
        zero_ms.append(rec["connector_0pct_ttft_ms"])
        cow_ms.append(rec["connector_cow_bridge_ttft_ms"])
        zero_em.append(rec["connector_0pct_em"])
        cow_em.append(rec["connector_cow_bridge_em"])
        cow_sp.append(rec["connector_cow_bridge_speedup_x"])
        cow_pct.append(rec["repaired_token_pct"])

    xa = np.arange(len(configs_a))
    w = 0.27
    ax.bar(xa - w, dense_ms, w, color="#64748B", label="Dense Prefill (3/3 EM Baseline)")
    ax.bar(xa, zero_ms, w, color="#F59E0B", label="Zero-Fork Connector (0% Bridge)")
    ax.bar(xa + w, cow_ms, w, color="#10B981", label="Zero-Fork CoW Bridge (~3.9% Tokens)")

    ymax_a = max(dense_ms) * 1.25
    for i in range(len(xa)):
        ax.text(xa[i] - w, dense_ms[i] + ymax_a * 0.015, f"{dense_ms[i]:.0f}", ha="center", va="bottom", fontsize=7.6, color="#CBD5E1", fontweight="bold")
        em_col = "#FCA5A5" if zero_em[i] != "3/3" else "#FDE68A"
        ax.text(xa[i], zero_ms[i] + ymax_a * 0.015, f"{zero_ms[i]:.0f}\n({zero_em[i]})", ha="center", va="bottom", fontsize=7.2, color=em_col, fontweight="bold")
        ax.text(
            xa[i] + w + 0.03,
            cow_ms[i] + ymax_a * 0.015,
            f"{cow_ms[i]:.0f}ms\n{cow_sp[i]:.2f}x\n({cow_em[i]} EM)",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#6EE7B7",
            fontweight="bold",
        )

    ax.set_xticks(xa)
    ax.set_xticklabels([c[2] for c in configs_a], fontsize=8.8)
    ax.set_ylabel("Permuted Multi-Doc TTFT (ms, Lower Better)")
    ax.set_ylim(0, ymax_a)
    ax.grid(axis="y", alpha=0.35, linestyle="--")
    ax.set_title("A. Zero-Fork CoW Bridge Repair (RFC #42082, 0/3 -> 3/3 EM)", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=7.9)

    # ------------------------------------------------------------------
    # Panel B: 16K-256K Context-Parallel Adjoint Latency (36 Layers)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ctxs_b = ["16384", "32768", "65536", "131072", "262144"]
    labels_b = ["16K", "32K", "64K", "128K", "256K"]
    xb = np.arange(len(ctxs_b))

    fp16_ms = [sb[c]["fp16_single_gpu_36l_ms"] if isinstance(sb[c]["fp16_single_gpu_36l_ms"], (int, float)) else np.nan for c in ctxs_b]
    k8v4_ms = [sb[c]["k8v4_single_gpu_36l_ms"] for c in ctxs_b]
    cp_ms = [sb[c]["cp_k8v4_36l_ms"] for c in ctxs_b]
    cp_sp = [sb[c]["speedup_cp_vs_single_k8v4_x"] for c in ctxs_b]

    ax.plot(xb[:3], fp16_ms[:3], marker="o", lw=2.2, color="#EF4444", label="Single-GPU FP16 (OOM at >=128K)")
    ax.plot(xb, k8v4_ms, marker="s", lw=2.2, color="#F59E0B", label="Single-GPU K8V4 Adjoint Kernel")
    ax.plot(xb, cp_ms, marker="^", lw=2.6, color="#06B6D4", label="Dual-GPU Ring/CP K8V4 (4.06 KB/L LSE)")

    ymax_b = max(k8v4_ms) * 1.34
    ax.scatter([3, 4], [ymax_b * 0.92, ymax_b * 0.92], marker="x", s=85, color="#EF4444", linewidths=2.2, zorder=5)
    ax.text(3, ymax_b * 0.87, "FP16 OOM (>10.75GB)", ha="center", va="top", fontsize=7.4, color="#FCA5A5", fontweight="bold")
    ax.text(3.86, ymax_b * 0.92, "FP16 OOM\n(>10.75GB)", ha="right", va="center", fontsize=7.4, color="#FCA5A5", fontweight="bold")

    for i in range(len(xb)):
        k8_yoff = -16 if i == 4 else 8
        k8_xoff = 0 if i < 4 else -14
        ax.annotate(f"{k8v4_ms[i]:.0f}", (xb[i], k8v4_ms[i]), xytext=(k8_xoff, k8_yoff), textcoords="offset points", ha="center", fontsize=7.6, color="#FDE68A", fontweight="bold")
        note = f"{cp_ms[i]:.0f}ms\n({cp_sp[i]:.2f}x)" if cp_sp[i] >= 1.0 else f"{cp_ms[i]:.0f}"
        yoff = -24 if i == 0 else (-25 if i >= 2 else 9)
        ax.annotate(note, (xb[i], cp_ms[i]), xytext=(0 if i == 4 else 4, yoff), textcoords="offset points", ha="center", fontsize=7.6, color="#67E8F9", fontweight="bold")

    ax.set_xlim(-0.35, 4.35)

    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=9)
    ax.set_ylabel("36-Layer Attention Kernel Latency (ms)")
    ax.set_ylim(0, ymax_b)
    ax.grid(True, alpha=0.35, linestyle="--")
    ax.set_title("B. Dual-GPU 16K-256K Context-Parallel Adjoint Latency", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=7.9)

    # ------------------------------------------------------------------
    # Panel C: Per-GPU KV Cache Memory Footprint Across 16K-256K
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    fp16_mb = [sb[c]["fp16_36l_kv_mb"] for c in ctxs_b]
    k8v4_mb = [sb[c]["k8v4_single_gpu_36l_kv_mb"] for c in ctxs_b]
    cp_mb = [sb[c]["cp_k8v4_per_gpu_36l_kv_mb"] for c in ctxs_b]

    ax.bar(xb - w, fp16_mb, w, color="#EF4444", label="Single-GPU FP16 KV Footprint (36L)")
    ax.bar(xb, k8v4_mb, w, color="#F59E0B", label="Single-GPU K8V4 Quantized KV")
    ax.bar(xb + w, cp_mb, w, color="#06B6D4", label="Dual-GPU CP K8V4 Per-GPU (5.07x vs FP16)")

    ymax_c = max(fp16_mb) * 1.18
    for i in range(len(xb)):
        lbl_fp = f"{fp16_mb[i]/1024:.1f}GB" if fp16_mb[i] >= 1024 else f"{fp16_mb[i]:.0f}M"
        lbl_cp = f"{cp_mb[i]/1024:.2f}GB" if cp_mb[i] >= 1024 else f"{cp_mb[i]:.0f}M"
        ax.text(xb[i] - w, fp16_mb[i] + ymax_c * 0.015, lbl_fp, ha="center", va="bottom", fontsize=7.4, color="#FCA5A5", fontweight="bold")
        ax.text(xb[i] + w + 0.04, cp_mb[i] + ymax_c * 0.015, lbl_cp, ha="center", va="bottom", fontsize=7.4, color="#67E8F9", fontweight="bold")

    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=9)
    ax.set_ylabel("36-Layer Per-GPU KV Cache Size (MB)")
    ax.set_ylim(0, ymax_c)
    ax.grid(axis="y", alpha=0.35, linestyle="--")
    ax.set_title("C. Per-GPU KV VRAM Scaling (8e-6 Parity @ 256K, 5.07x Savings)", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=7.9)

    # ------------------------------------------------------------------
    # Panel D: Zero-Fork SGLang Radix & HiCache Adapter Bandwidth
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ctxs_d = ["4096", "8192", "16384", "32768"]
    labels_d = ["4K", "8K", "16K", "32K"]
    xd = np.arange(len(ctxs_d))

    mha_bw = [sc["qwen25_7b_mha_28l"].get(c, {}).get("effective_kv_bandwidth_gbps", np.nan) for c in ctxs_d]
    mha_ms = [sc["qwen25_7b_mha_28l"].get(c, {}).get("inject_and_rerotate_ms", np.nan) for c in ctxs_d]
    mla_bw = [sc["deepseek_v2_lite_mla_27l"][c]["effective_kv_bandwidth_gbps"] for c in ctxs_d]
    mla_ms = [sc["deepseek_v2_lite_mla_27l"][c]["inject_and_rerotate_ms"] for c in ctxs_d]

    w_d = 0.34
    ax.bar(xd[:3] - w_d / 2, mha_bw[:3], w_d, color="#10B981", label="Qwen2.5-7B MHA (28L) Inject + Re-Rotate")
    ax.bar(xd + w_d / 2, mla_bw, w_d, color="#8B5CF6", label="DeepSeek-V2-Lite MLA (27L) Zero-Latent Drift")

    ymax_d = max(mha_bw[:3] + mla_bw) * 1.25
    for i in range(len(xd)):
        if i < 3:
            ax.text(xd[i] - w_d / 2, mha_bw[i] + ymax_d * 0.015, f"{mha_bw[i]:.1f}\n({mha_ms[i]:.1f}ms)", ha="center", va="bottom", fontsize=7.5, color="#6EE7B7", fontweight="bold")
        ax.text(xd[i] + w_d / 2 + (0.04 if i < 3 else 0.0), mla_bw[i] + ymax_d * 0.015, f"{mla_bw[i]:.1f}\n({mla_ms[i]:.1f}ms)", ha="center", va="bottom", fontsize=7.5, color="#DDD6FE", fontweight="bold")

    ax.set_xticks(xd)
    ax.set_xticklabels(labels_d, fontsize=9)
    ax.set_ylabel("Effective Pool Inject + RoPE Bandwidth (GB/s)")
    ax.set_ylim(0, ymax_d)
    ax.grid(axis="y", alpha=0.35, linestyle="--")
    ax.set_title("D. Zero-Fork SGLang Radix/HiCache Adapter (100% Permuted Hit)", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=7.9)

    fig.suptitle(
        "DAG-KV v0.9.0 Flagship Benchmarks — Dual NVIDIA RTX 2080 Ti (2x11 GB, Zero-Fork vLLM/SGLang & 256K CP)",
        fontsize=12.6,
        fontweight="bold",
        color="#F8FAFC",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out1 = Path("assets/dag_kv_v09_flagship.png")
    out2 = Path("paper/arxiv/figures/dag_kv_v09_flagship.png")
    out1.parent.mkdir(parents=True, exist_ok=True)
    out2.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out1, dpi=220, facecolor=fig.get_facecolor())
    shutil.copy2(out1, out2)
    print(f"Saved {out1} and {out2}")


if __name__ == "__main__":
    main()
