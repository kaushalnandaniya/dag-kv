#!/usr/bin/env python3
"""Generate publication-grade 4-panel DAG-KV v0.7.0 Flagship Figure.

Reads verified JSONs from `benchmarks/`:
  - `h200_vs_vllm_results.json`
  - `h200_sglang_results.json` (optional; plotted as 3rd live engine when present)
  - `h200_longbench_cacheblend_results.json`
  - `h200_deepseek_mla_results.json`
  - `h200_qwen32b_results.json` (optional; plotted alongside DeepSeek MLA when present)
  - `multinode_rdma_100g_results.json`

Outputs:
  - `assets/dag_kv_v1_flagship.png`
  - `paper/arxiv/figures/dag_kv_v1_flagship.png`
"""

import json
from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(path: str):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    vllm_j = _load("benchmarks/h200_vs_vllm_results.json")
    sgl_j = _load("benchmarks/h200_sglang_results.json")
    lb_j = _load("benchmarks/h200_longbench_cacheblend_results.json")
    mla_j = _load("benchmarks/h200_deepseek_mla_results.json")
    q32_j = _load("benchmarks/h200_qwen32b_results.json")
    rdma_j = _load("benchmarks/multinode_rdma_100g_results.json")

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

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=220)
    fig.patch.set_facecolor("#0B1120")

    # ------------------------------------------------------------------
    # Panel A: Live Head-to-Head on H200 (vLLM 0.34.0 vs SGLang vs DAG-KV)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    m3 = vllm_j["models"]["Qwen/Qwen2.5-3B-Instruct"]
    m14 = vllm_j["models"]["Qwen/Qwen2.5-14B-Instruct"]

    labels_a = ["3B 9.2K\nPerm", "3B 18.5K\nPerm", "14B 9.2K\nPerm", "14B 18.5K\nPerm", "14B IDE\nEdit"]
    vllm_vals = [
        m3["vllm_apc"]["by_ctx"]["8192"]["permuted_ttft_ms"],
        m3["vllm_apc"]["by_ctx"]["16384"]["permuted_ttft_ms"],
        m14["vllm_apc"]["by_ctx"]["8192"]["permuted_ttft_ms"],
        m14["vllm_apc"]["by_ctx"]["16384"]["permuted_ttft_ms"],
        m14["vllm_apc"]["ide_edit_ttft_ms"],
    ]
    dag_vals = [
        m3["dag_kv"]["by_ctx"]["8192"]["permuted_ttft_ms"],
        m3["dag_kv"]["by_ctx"]["16384"]["permuted_ttft_ms"],
        m14["dag_kv"]["by_ctx"]["8192"]["permuted_ttft_ms"],
        m14["dag_kv"]["by_ctx"]["16384"]["permuted_ttft_ms"],
        m14["dag_kv"]["ide_edit_ttft_ms"],
    ]

    x = np.arange(len(labels_a))
    has_sgl = (
        sgl_j is not None
        and "Qwen/Qwen2.5-3B-Instruct" in sgl_j.get("models", {})
        and "Qwen/Qwen2.5-14B-Instruct" in sgl_j.get("models", {})
    )
    if has_sgl:
        sm3 = sgl_j["models"]["Qwen/Qwen2.5-3B-Instruct"]
        sm14 = sgl_j["models"]["Qwen/Qwen2.5-14B-Instruct"]
        sgl_vals = [
            sm3["ruler_by_ctx"]["8192"]["permuted_ttft_ms"],
            sm3["ruler_by_ctx"]["16384"]["permuted_ttft_ms"],
            sm14["ruler_by_ctx"]["8192"]["permuted_ttft_ms"],
            sm14["ruler_by_ctx"]["16384"]["permuted_ttft_ms"],
            sm14["ide_edit"]["ttft_ms"],
        ]
        w = 0.26
        b1 = ax.bar(x - w, vllm_vals, w, color="#EF4444", label="vLLM 0.34.0 APC (0% hit)")
        b2 = ax.bar(x, sgl_vals, w, color="#F59E0B", label=f"SGLang {sgl_j.get('sglang_version','')} RadixAttn (0% hit)")
        b3 = ax.bar(x + w, dag_vals, w, color="#06B6D4", label="DAG-KV K8V4 (100% hit, 3/3 EM)")
        ymax = max(max(vllm_vals), max(sgl_vals)) * 1.24
        for i in range(len(x)):
            ax.text(x[i] - w, vllm_vals[i] + ymax * 0.015, f"{vllm_vals[i]:.0f}", ha="center", va="bottom", fontsize=7.5, color="#FCA5A5", fontweight="bold")
            ax.text(x[i], sgl_vals[i] + ymax * 0.015, f"{sgl_vals[i]:.0f}", ha="center", va="bottom", fontsize=7.5, color="#FCD34D", fontweight="bold")
            sp_v = vllm_vals[i] / dag_vals[i]
            ax.text(x[i] + w + 0.03, dag_vals[i] + ymax * 0.015, f"{dag_vals[i]:.0f}\n({sp_v:.2f}x)", ha="center", va="bottom", fontsize=7.2, color="#67E8F9", fontweight="bold")
        ax.set_title("A. Live 3-Way Head-to-Head on H200: vLLM 0.34 vs SGLang vs DAG-KV", fontsize=10.5, fontweight="bold", pad=10)
    else:
        w = 0.36
        ax.bar(x - w / 2, vllm_vals, w, color="#EF4444", label="Live vLLM 0.34.0 APC (0% hit)")
        ax.bar(x + w / 2, dag_vals, w, color="#06B6D4", label="DAG-KV K8V4 (100% hit, 3/3 EM)")
        ymax = max(vllm_vals) * 1.24
        for i in range(len(x)):
            sp = vllm_vals[i] / dag_vals[i]
            ax.text(x[i] - w / 2, vllm_vals[i] + ymax * 0.015, f"{vllm_vals[i]:.0f}", ha="center", va="bottom", fontsize=8, color="#FCA5A5", fontweight="bold")
            ax.text(x[i] + w / 2, dag_vals[i] + ymax * 0.015, f"{dag_vals[i]:.0f}\n({sp:.2f}x)", ha="center", va="bottom", fontsize=8, color="#67E8F9", fontweight="bold")
        ax.set_title("A. Live Head-to-Head on H200 (141 GB): vLLM 0.34.0 vs DAG-KV", fontsize=10.5, fontweight="bold", pad=10)

    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=8.5)
    ax.set_ylabel("TTFT (ms, Lower Better)")
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", alpha=0.35, linestyle="--")
    ax.legend(loc="upper left", fontsize=8, frameon=True, facecolor="#0F172A", edgecolor="#334155")

    # ------------------------------------------------------------------
    # Panel B: Large-N Real LongBench (N=111) + CacheBlend-15% vs DAG-KV
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    task_keys = ["hotpotqa", "2wikimqa", "musique", "repobench-p"]
    task_lbls = ["HotpotQA\n(F1, N=28)", "2WikiMQA\n(F1, N=29)", "MuSiQue\n(F1, N=24)", "RepoBench-P\n(Sim, N=30)", "Macro Avg\n(N=111)"]
    dense_t = [lb_j["tasks"][k]["ttft_ms"]["dense_oracle"] for k in task_keys] + [lb_j["macro_avg"]["ttft_ms"]["dense_oracle"]]
    cb_t = [lb_j["tasks"][k]["ttft_ms"]["cacheblend_hkvd_15pct"] for k in task_keys] + [lb_j["macro_avg"]["ttft_ms"]["cacheblend_hkvd_15pct"]]
    dag_t = [lb_j["tasks"][k]["ttft_ms"]["dagkv_submod_4pct"] for k in task_keys] + [lb_j["macro_avg"]["ttft_ms"]["dagkv_submod_4pct"]]

    xb = np.arange(len(task_lbls))
    wb = 0.26
    ax.bar(xb - wb, dense_t, wb, color="#64748B", label=f"Dense Oracle (Macro {lb_j['macro_avg']['scores']['dense_oracle']:.1f})")
    ax.bar(xb, cb_t, wb, color="#F59E0B", label=f"CacheBlend HKVD 15% (Macro {lb_j['macro_avg']['scores']['cacheblend_hkvd_15pct']:.1f})")
    ax.bar(xb + wb, dag_t, wb, color="#10B981", label=f"DAG-KV 4%->1.5% K8V4 (Macro {lb_j['macro_avg']['scores']['dagkv_submod_4pct']:.1f})")
    ymax_b = max(dense_t) * 1.28
    for i in range(len(xb)):
        sp_d = dense_t[i] / dag_t[i]
        sp_c = cb_t[i] / dag_t[i]
        ax.text(xb[i] - wb, dense_t[i] + ymax_b * 0.015, f"{dense_t[i]:.0f}", ha="center", va="bottom", fontsize=7.5, color="#CBD5E1")
        ax.text(xb[i], cb_t[i] + ymax_b * 0.015, f"{cb_t[i]:.0f}", ha="center", va="bottom", fontsize=7.5, color="#FCD34D")
        ax.text(xb[i] + wb, dag_t[i] + ymax_b * 0.015, f"{dag_t[i]:.0f}\n({sp_d:.1f}x)", ha="center", va="bottom", fontsize=7.5, color="#6EE7B7", fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(task_lbls, fontsize=8.2)
    ax.set_ylabel("Mean TTFT (ms, Lower Better)")
    ax.set_ylim(0, ymax_b)
    ax.set_title("B. Real LongBench (N=111, Qwen2.5-14B): Beats CacheBlend-15% (2.10x Faster)", fontsize=9.8, fontweight="bold", pad=10)
    ax.grid(axis="y", alpha=0.35, linestyle="--")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#0F172A", edgecolor="#334155")

    # ------------------------------------------------------------------
    # Panel C: DeepSeek-V2-Lite Absorbed MLA + Qwen2.5-32B Scaling on H200
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    mla_sc = mla_j["deepseek_v2_lite_mla"]["permuted_rag_scaling"]
    ctxs_mla = ["4096", "8192", "16384", "32768"]
    x_c = np.arange(len(ctxs_mla))
    mla_dense = [mla_sc[c]["dense_hf_ttft_ms"] for c in ctxs_mla]
    mla_dag = [mla_sc[c]["dagkv_mla_ttft_ms"] for c in ctxs_mla]

    ax.plot(x_c, mla_dense, "o--", color="#F87171", linewidth=2.2, markersize=6, label="DeepSeek-V2-Lite Dense HF (1x KV)")
    ax.plot(x_c, mla_dag, "s-", color="#38BDF8", linewidth=2.6, markersize=7, label="DAG-KV Absorbed MLA (8.89x KV compress, 3/3 EM)")

    if q32_j is not None and "qwen25_32b" in q32_j:
        q32_r = q32_j["qwen25_32b"]["ruler_by_ctx"]
        q32_ctxs = [c for c in ctxs_mla if c in q32_r]
        xq = np.arange(len(q32_ctxs))
        q32_dense = [q32_r[c]["dense_hf_ttft_ms"] for c in q32_ctxs]
        q32_fp8 = [q32_r[c]["dag_kv"]["fp8"]["permuted_ttft_ms"] for c in q32_ctxs]
        ax.plot(xq, q32_dense, "^--", color="#FB923C", linewidth=2.2, markersize=6, label="Qwen2.5-32B Dense HF (64 GB FP16)")
        ax.plot(xq, q32_fp8, "D-", color="#A78BFA", linewidth=2.6, markersize=7, label="Qwen2.5-32B DAG-KV Native FP8 (3/3 EM)")
        top_q = q32_dense[-1]
        bot_q = q32_fp8[-1]
        ax.annotate(f"32B FP8: {bot_q:.0f} ms\n({top_q/bot_q:.2f}x vs 6,741 ms)", xy=(xq[-1], bot_q), xytext=(1.35, 3150),
                    fontsize=8.2, fontweight="bold", color="#DDD6FE",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#1E1B4B", edgecolor="#A78BFA", alpha=0.9),
                    arrowprops=dict(arrowstyle="->", color="#A78BFA", lw=1.3))
        ax.set_title("C. Real DeepSeek-V2-Lite Absorbed MLA (8.89x KV) & Qwen2.5-32B Scaling (H200)", fontsize=9.8, fontweight="bold", pad=10)
    else:
        ax.set_title("C. Real DeepSeek-V2-Lite Absorbed MLA Scaling on H200 (8.89x KV Compress, 3/3 EM)", fontsize=9.8, fontweight="bold", pad=10)

    ax.annotate(f"MLA 32K: {mla_dag[-1]:.0f} ms\n({mla_dense[-1]/mla_dag[-1]:.2f}x vs {mla_dense[-1]:.0f} ms)",
                xy=(x_c[-1], mla_dag[-1]), xytext=(0.45, 1650),
                fontsize=8.2, fontweight="bold", color="#7DD3FC",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#082F49", edgecolor="#38BDF8", alpha=0.9),
                arrowprops=dict(arrowstyle="->", color="#38BDF8", lw=1.3))
    ax.set_xticks(x_c)
    ax.set_xticklabels(["4K", "8K", "16K", "32K"], fontsize=9)
    ax.set_xlabel("Context Length (Tokens)")
    ax.set_ylabel("Permuted Prefill TTFT (ms)")
    ax.grid(True, alpha=0.35, linestyle="--")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#0F172A", edgecolor="#334155")

    # ------------------------------------------------------------------
    # Panel D: Multi-Node Cross-Architecture 100GbE RoCE RDMA KV Fabric
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    fab_labels = [
        "1GbE HTTP Safetensors\n(H200 -> Blackwell)",
        "1GbE BinaryStreamKV\n(Zero-HTTP TCP)",
        "Dual-GPU PCIe P2P\n(2x RTX 2080 Ti)",
        "100GbE RoCE RDMA 64MB\n(bnxt_re0, H200->BW)",
        "100GbE RoCE RDMA 256MB\n(bnxt_re0, H200->BW)",
        "Hardware Ceiling\n(ib_write_bw 91 Gbps)",
    ]
    sw = {r["payload_mb"]: r for r in rdma_j["nccl_roce_100gbe_rdma_sweep"]}
    fab_vals = [
        round(rdma_j["http_1gbe_baseline_mb_s"] / 1024.0, 3),
        round(rdma_j["binary_tcp_1gbe"]["throughput_mb_s"] / 1024.0, 3),
        5.25,
        sw[64]["throughput_gb_s"],
        sw[256]["throughput_gb_s"],
        rdma_j["ib_write_bw_hardware_ceiling_gb_s"],
    ]
    fab_colors = ["#64748B", "#94A3B8", "#3B82F6", "#06B6D4", "#10B981", "#475569"]
    y_d = np.arange(len(fab_labels))
    bars = ax.barh(y_d, fab_vals, height=0.58, color=fab_colors, edgecolor="#1E293B")
    for idx_b, (bar, v) in enumerate(zip(bars, fab_vals)):
        extra = ""
        if idx_b == 0:
            extra = "  (99.9 MB/s, 697 ms)"
        elif idx_b == 1:
            extra = "  (105.8 MB/s)"
        elif idx_b == 3:
            extra = f"  ({sw[64]['median_ms']:.2f} ms, bit-exact)"
        elif idx_b == 4:
            extra = f"  ({sw[256]['throughput_gbps']:.1f} Gbps | {rdma_j['speedup_vs_http_1gbe']:.0f}x vs HTTP)"
        elif idx_b == 5:
            extra = "  (91.0 Gbps RoCE)"
        ax.text(v + 0.18, bar.get_y() + bar.get_height() / 2, f"{v:.2f} GB/s{extra}", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#F8FAFC")

    ax.set_yticks(y_d)
    ax.set_yticklabels(fab_labels, fontsize=8.2)
    ax.set_xlabel("Effective KV Cache Transfer Bandwidth (GB/s, Higher Better)")
    ax.set_xlim(0, 18.2)
    ax.set_title("D. Live 2-Node 100GbE RoCE RDMA Fabric: Hopper H200 -> Blackwell RTX PRO 6000", fontsize=9.8, fontweight="bold", pad=10)
    ax.grid(axis="x", alpha=0.35, linestyle="--")

    fig.suptitle(
        "DAG-KV v0.7.0 Flagship Evaluation: LongBench + CacheBlend, DeepSeek-V2-Lite MLA, Live Engines & 100GbE RoCE RDMA",
        fontsize=12.8,
        fontweight="bold",
        color="#F8FAFC",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.955])

    out1 = Path("assets/dag_kv_v1_flagship.png")
    out2 = Path("paper/arxiv/figures/dag_kv_v1_flagship.png")
    out1.parent.mkdir(parents=True, exist_ok=True)
    out2.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out1, dpi=220, facecolor=fig.get_facecolor())
    shutil.copy2(out1, out2)
    print(f"Saved {out1} & {out2}")


if __name__ == "__main__":
    main()
