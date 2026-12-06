#!/usr/bin/env python3
"""Generate publication-grade 4-panel DAG-KV v0.8.0 Systems Flagship Figure.

Reads verified live cluster JSONs from `benchmarks/`:
  - `h200_mla_triton_prefill_results.json`
  - `h200_vllm_v1_live_e2e_results.json`
  - `h200_multitenant_qps_results.json`
  - `multinode_disagg_roce_results.json`

Outputs:
  - `assets/dag_kv_v08_systems.png`
  - `paper/arxiv/figures/dag_kv_v08_systems.png`
"""

import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    mla = _load("benchmarks/h200_mla_triton_prefill_results.json")
    vllm = _load("benchmarks/h200_vllm_v1_live_e2e_results.json")
    qps = _load("benchmarks/h200_multitenant_qps_results.json")
    roce = _load("benchmarks/multinode_disagg_roce_results.json")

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

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.4), dpi=220)
    fig.patch.set_facecolor("#0B1120")

    # ------------------------------------------------------------------
    # Panel A: Fused Split-KV Triton Absorbed MLA Prefill (H200 SM 9.0)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ctxs_a = ["4096", "8192", "16384", "32768", "65536"]
    labels_a = ["4K", "8K", "16K", "32K", "64K"]
    pt_ms = [mla["kernel_microbench"][c]["pytorch_27layer_ms"] for c in ctxs_a]
    tri_ms = [mla["kernel_microbench"][c]["triton_27layer_ms"] for c in ctxs_a]
    sp_a = [mla["kernel_microbench"][c]["speedup_x"] for c in ctxs_a]

    x = np.arange(len(ctxs_a))
    w = 0.36
    ax.bar(x - w / 2, pt_ms, w, color="#64748B", label="PyTorch BF16 (27L Absorbed MLA)")
    ax.bar(x + w / 2, tri_ms, w, color="#06B6D4", label="DAG-KV Split-KV Triton MLA Prefill")
    ymax_a = max(pt_ms) * 1.24
    for i in range(len(x)):
        ax.text(x[i] - w / 2, pt_ms[i] + ymax_a * 0.015, f"{pt_ms[i]:.1f}", ha="center", va="bottom", fontsize=7.8, color="#CBD5E1", fontweight="bold")
        ax.text(x[i] + w / 2 + 0.02, tri_ms[i] + ymax_a * 0.015, f"{tri_ms[i]:.1f}\n({sp_a[i]:.2f}x)", ha="center", va="bottom", fontsize=7.6, color="#67E8F9", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=9)
    ax.set_ylabel("27-Layer Prefill Kernel Latency (ms)")
    ax.set_ylim(0, ymax_a)
    ax.grid(axis="y", alpha=0.35, linestyle="--")
    ax.set_title("A. Split-KV Triton MLA Prefill (DeepSeek-V2-Lite, 8.89x KV Comp)", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel B: Live Unpatched vLLM 0.34.0 + DAGKVConnector (4K-16K)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    m14 = vllm["models"]["Qwen/Qwen2.5-14B-Instruct"]
    m3 = vllm["models"]["Qwen/Qwen2.5-3B-Instruct"]
    labels_b = ["3B\n4K", "3B\n8K", "3B\n16K", "14B\n4K", "14B\n8K", "14B\n16K"]
    ctxs_b = ["4096", "8192", "16384"]
    stock_b = [m3["vllm_stock_apc"][c]["permuted_ttft_ms"] for c in ctxs_b] + [m14["vllm_stock_apc"][c]["permuted_ttft_ms"] for c in ctxs_b]
    conn_b = [m3["vllm_with_dagkv_connector"][c]["permuted_ttft_ms"] for c in ctxs_b] + [m14["vllm_with_dagkv_connector"][c]["permuted_ttft_ms"] for c in ctxs_b]

    xb = np.arange(len(labels_b))
    ax.bar(xb - w / 2, stock_b, w, color="#EF4444", label="Stock vLLM 0.34.0 APC (0% doc hit)")
    ax.bar(xb + w / 2, conn_b, w, color="#10B981", label="Live vLLM 0.34 + DAGKVConnector (100% hit)")
    ymax_b = max(stock_b) * 1.24
    for i in range(len(xb)):
        sp = stock_b[i] / conn_b[i]
        ax.text(xb[i] - w / 2, stock_b[i] + ymax_b * 0.015, f"{stock_b[i]:.0f}", ha="center", va="bottom", fontsize=7.6, color="#FCA5A5", fontweight="bold")
        ax.text(xb[i] + w / 2 + 0.03, conn_b[i] + ymax_b * 0.015, f"{conn_b[i]:.0f}\n({sp:.1f}x)", ha="center", va="bottom", fontsize=7.4, color="#6EE7B7", fontweight="bold")

    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=8.5)
    ax.set_ylabel("Permuted Multi-Doc TTFT (ms, Lower Better)")
    ax.set_ylim(0, ymax_b)
    ax.grid(axis="y", alpha=0.35, linestyle="--")
    ax.set_title("B. Live Zero-Fork vLLM 0.34.0 v1 Engine (R(-src) -> R(+dst) RoPE)", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel C: 16K Multi-Tenant Poisson Serving QPS (Qwen2.5-14B, H200)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    qps_keys = ["1.0", "2.0", "4.0", "8.0"]
    qps_x = [1, 2, 4, 8]
    engs = qps["engines"]

    def _p99_s(ekey):
        return [engs[ekey][qk]["p99_ttft_ms"] / 1000.0 for qk in qps_keys]

    ax.plot(qps_x, _p99_s("sglang_100_radix"), marker="s", lw=2.3, color="#F59E0B", label="SGLang 1.0 Radix (0% hit, 0.97 req/s, 100% EM)")
    ax.plot(qps_x, _p99_s("vllm_034_apc"), marker="o", lw=2.3, color="#EF4444", label="vLLM 0.34 APC (0% hit, 1.00 req/s, 100% EM)")
    ax.plot(qps_x, _p99_s("dagkv_k8v4_standalone"), marker="^", lw=2.6, color="#06B6D4", label="DAG-KV K8V4 + Bridge (100% hit, 1.84 req/s, 100% EM)")
    ax.plot(qps_x, _p99_s("vllm_034_dagkv_connector"), marker="D", lw=2.3, color="#10B981", label="vLLM 0.34 + DAGKVConnector (100% hit, 6.62 req/s, 0% bridge)")

    for qi, qv in enumerate(qps_x):
        if qv in (2, 8):
            y_s = _p99_s("sglang_100_radix")[qi]
            y_v = _p99_s("vllm_034_apc")[qi]
            y_d = _p99_s("dagkv_k8v4_standalone")[qi]
            y_c = _p99_s("vllm_034_dagkv_connector")[qi]
            dx = -16 if qv == 8 else -10
            ax.annotate(f"SGLang {y_s:.1f}s", (qv, y_s), xytext=(dx - 26 if qv == 8 else dx - 16, 10), textcoords="offset points", fontsize=7.4, color="#FCD34D", fontweight="bold")
            ax.annotate(f"vLLM {y_v:.1f}s", (qv, y_v), xytext=(dx - 20 if qv == 8 else dx + 10, -15), textcoords="offset points", fontsize=7.4, color="#FCA5A5", fontweight="bold")
            ax.annotate(f"{y_d:.1f}s", (qv, y_d), xytext=(-14, 7), textcoords="offset points", fontsize=7.6, color="#67E8F9", fontweight="bold")
            ax.annotate(f"{y_c:.2f}s", (qv, y_c), xytext=(-14, 8), textcoords="offset points", fontsize=7.6, color="#6EE7B7", fontweight="bold")

    ax.set_xticks(qps_x)
    ax.set_xticklabels([f"{q} QPS" for q in qps_x], fontsize=9)
    ax.set_ylabel("Tail P99 TTFT Latency (seconds, Lower Better)")
    ax.set_ylim(0, 26.0)
    ax.grid(True, alpha=0.35, linestyle="--")
    ax.set_title("C. 16K Multi-Tenant Poisson Serving (Qwen2.5-14B, 24 Req/QPS)", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=7.4)

    # ------------------------------------------------------------------
    # Panel D: Live 2-Node 100GbE RoCE Disaggregated Prefill->Decode
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    cs = roce["consumer_serving"]
    rd = roce["rdma_transfer"]
    bars_d = [
        ("Blackwell\nDense Prefill\n(No Cache)", cs["blackwell_dense_prefill_ms"], "#EF4444"),
        ("H200 Prefill\n(Producer)\n18.4K Chunks", roce["producer"]["prefill_ms"], "#64748B"),
        ("Cold Disagg.\n100GbE RoCE +\nPerm. Stitch", cs["cold_rdma_plus_stitch_ms"], "#F59E0B"),
        ("Warm Decode\nNode Stitch\n(Zero Prefill)", cs["blackwell_disagg_permuted_ttft_ms"], "#06B6D4"),
        ("100GbE RoCE\nRDMA Transfer\n(337.7 MB)", rd["total_transfer_ms"], "#10B981"),
    ]
    xd = np.arange(len(bars_d))
    vals_d = [b[1] for b in bars_d]
    cols_d = [b[2] for b in bars_d]
    ax.bar(xd, vals_d, width=0.55, color=cols_d)
    ymax_d = max(vals_d) * 1.24
    notes_d = [
        f"{vals_d[0]:.1f} ms\n(Baseline)",
        f"{vals_d[1]:.1f} ms\n(Async Ship)",
        f"{vals_d[2]:.1f} ms\n({cs['cold_disagg_speedup_vs_blackwell_dense_x']:.2f}x)",
        f"{vals_d[3]:.1f} ms\n({cs['warm_speedup_vs_blackwell_dense_x']:.2f}x)",
        f"{vals_d[4]:.1f} ms\n({rd['throughput_gbps']:.1f} Gbps)",
    ]
    for i, (v, note) in enumerate(zip(vals_d, notes_d)):
        ax.text(xd[i], v + ymax_d * 0.015, note, ha="center", va="bottom", fontsize=7.8, color="#F8FAFC", fontweight="bold")

    ax.set_xticks(xd)
    ax.set_xticklabels([b[0] for b in bars_d], fontsize=8.0)
    ax.set_ylabel("Latency Breakdown (ms, Lower Better)")
    ax.set_ylim(0, ymax_d)
    ax.grid(axis="y", alpha=0.35, linestyle="--")
    ax.set_title("D. 2-Node 100GbE RoCE Disaggregated K8V4 (H200 -> Blackwell, 18.5K)", fontsize=10.5, fontweight="bold", pad=10)

    fig.suptitle(
        "DAG-KV v0.8.0 Production Systems Benchmarks — H200 NVL (141 GB) & 2-Node 100GbE RoCE (H200 -> Blackwell)",
        fontsize=13.0,
        fontweight="bold",
        color="#F8FAFC",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out1 = Path("assets/dag_kv_v08_systems.png")
    out2 = Path("paper/arxiv/figures/dag_kv_v08_systems.png")
    out1.parent.mkdir(parents=True, exist_ok=True)
    out2.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out1, dpi=220, facecolor=fig.get_facecolor())
    shutil.copy2(out1, out2)
    print(f"Saved {out1} and {out2}")


if __name__ == "__main__":
    main()
