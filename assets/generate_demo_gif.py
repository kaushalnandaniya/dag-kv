#!/usr/bin/env python3
"""Generates the animated hero GIF (`assets/dag_kv_demo.gif`) for README.md.

Illustrates side-by-side:
- Standard Prefix Cache (vLLM APC / Radix): reordering chunks collapses hit rate to 0%.
- DAG-KV: Query-Side Adjoint RoPE R(-Delta_b) preserves 100% zero-copy hit rate and
  repairs only 4% submodular Layer-1 LSE bridge tokens into CoW shadow blocks.
"""

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
OUT_GIF = ROOT / "assets" / "dag_kv_demo.gif"


def _draw_box(ax, x, y, w, h, label, sublabel, face, edge, text_color="#F8FAFC"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.005,rounding_size=0.016",
        facecolor=face, edgecolor=edge, linewidth=1.8,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.64, label, color=text_color, fontsize=10.5, fontweight="bold", ha="center", va="center")
    ax.text(x + w / 2, y + h * 0.27, sublabel, color="#CBD5E1", fontsize=8.0, ha="center", va="center")


def render_frame(phase: int, t: float) -> Image.Image:
    """Renders one 1080x580 frame of the animation."""
    fig = plt.figure(figsize=(10.8, 5.8), dpi=100, facecolor="#0F172A")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#0F172A")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header
    ax.text(0.5, 0.945, "DAG-KV: Order-Invariant Zero-Copy KV Cache vs. Standard Prefix Caching",
            color="#F8FAFC", fontsize=15, fontweight="bold", ha="center", va="center")

    phase_titles = {
        0: "Step 1: Warm Cache on [Sys, Doc_A, Doc_B, Doc_C]",
        1: "Step 2: Dynamic RAG / IDE Reorder  ->  [Sys, Doc_C, Doc_A, Doc_B]",
        2: "Step 3: Query-Side Adjoint RoPE R(-Delta) + 4% Submodular LSE Bridge Repair",
    }
    ax.text(0.5, 0.892, phase_titles[phase], color="#38BDF8", fontsize=11.5, fontweight="bold", ha="center", va="center")

    # Panel frames
    for px, title, border in [
        (0.03, "Standard Prefix Cache (vLLM 0.34 / SGLang 1.0)", "#EF4444" if phase >= 1 else "#475569"),
        (0.52, "DAG-KV (Adjoint RoPE + K8V4 / FP8 / MLA)", "#10B981"),
    ]:
        panel = FancyBboxPatch(
            (px, 0.36), 0.45, 0.48,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            facecolor="#1E293B", edgecolor=border, linewidth=1.8,
        )
        ax.add_patch(panel)
        ax.text(px + 0.225, 0.81, title, color="#F8FAFC", fontsize=10.4, fontweight="bold", ha="center", va="center")

    order = ["Sys", "Doc_A", "Doc_B", "Doc_C"] if phase == 0 else ["Sys", "Doc_C", "Doc_A", "Doc_B"]
    deltas = ["0", "0", "0", "0"] if phase == 0 else ["0", "-6K", "+3K", "+3K"]

    # Draw Left Panel (Standard Prefix Cache)
    for i, name in enumerate(order):
        bx = 0.050 + i * 0.104
        is_hit = (phase == 0) or (i == 0)
        face = "#065F46" if is_hit else ("#991B1B" if t > 0.25 or phase == 2 else "#7C2D12")
        edge = "#10B981" if is_hit else "#F87171"
        sub = "HIT" if is_hit else "MISS! O(N²)"
        _draw_box(ax, bx, 0.61, 0.088, 0.145, name, sub, face, edge)

    prefix_hit = 100 if phase == 0 else int(max(0, 100 * (1.0 - min(1.0, t * 1.4)))) if phase == 1 else 0
    vllm_ms = 26 if phase == 0 else int(26 + 461 * min(1.0, t * 1.3)) if phase == 1 else 487
    sg_ms = 21 if phase == 0 else int(21 + 417 * min(1.0, t * 1.3)) if phase == 1 else 438
    ax.text(0.050, 0.52, f"Doc Cache Hit:  {prefix_hit}%", color="#F87171" if prefix_hit < 50 else "#34D399",
            fontsize=11.0, fontweight="bold", va="center")
    ax.text(0.050, 0.44, f"H200 14B (9.2K):  {vllm_ms} ms vLLM | {sg_ms} ms SGLang", color="#E2E8F0", fontsize=9.4, va="center")
    # Hit bar
    ax.add_patch(FancyBboxPatch((0.285, 0.502), 0.165, 0.036, boxstyle="round,pad=0.002", facecolor="#0F172A", edgecolor="#475569"))
    if prefix_hit > 0:
        ax.add_patch(FancyBboxPatch((0.285, 0.502), 0.165 * (prefix_hit / 100.0), 0.036, boxstyle="round,pad=0.002",
                                    facecolor="#10B981" if prefix_hit > 50 else "#EF4444", edgecolor="none"))

    # Draw Right Panel (DAG-KV)
    for i, name in enumerate(order):
        bx = 0.540 + i * 0.104
        sub = "Sink" if i == 0 else (f"R({deltas[i]})" if phase >= 1 else "Canonical")
        _draw_box(ax, bx, 0.61, 0.088, 0.145, name, sub, "#065F46", "#34D399")

    ax.text(0.540, 0.52, "Doc Cache Hit:  100%", color="#34D399", fontsize=11.0, fontweight="bold", va="center")
    dag_txt = "H200 14B (9.2K):  34 ms (Prefix Bypass)" if phase == 0 else "H200 14B (9.2K):  102 ms (4.77x vLLM | 4.29x SGLang)"
    ax.text(0.540, 0.44, dag_txt, color="#38BDF8", fontsize=9.1, fontweight="bold", va="center")
    ax.add_patch(FancyBboxPatch((0.775, 0.502), 0.165, 0.036, boxstyle="round,pad=0.002", facecolor="#10B981", edgecolor="#34D399"))

    # Bottom Panel: Layer-1 LSE alpha_i Bridge Heatmap
    bot = FancyBboxPatch(
        (0.03, 0.05), 0.94, 0.27,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#1E293B", edgecolor="#38BDF8" if phase == 2 else "#334155", linewidth=1.6,
    )
    ax.add_patch(bot)
    ax.text(0.50, 0.286,
            "Layer-1 Q1 LSE Bound alpha_i  |  Gold = 4.0% -> 1.5% Submodular Bridge Tokens -> CoW Shadow Blocks (96%+ Read-Only)",
            color="#F8FAFC", fontsize=8.9, fontweight="bold", ha="center", va="center")

    rng = np.random.RandomState(7)
    n_tok = 72
    alphas = rng.beta(1.5, 5.5, size=n_tok)
    peaks = [0, 8, 22, 24, 37, 48, 56, 67]
    for p in peaks:
        alphas[p] = min(0.95, alphas[p] + 0.55)
    selected = {0, 22, 48, 67}  # NMS-diverse 4% bridge peaks

    reveal = 1.0 if phase == 2 else (0.35 if phase == 1 else 0.15)
    bar_w = 0.88 / n_tok
    for i in range(n_tok):
        val = alphas[i] * (0.25 + 0.75 * reveal * (0.5 + 0.5 * min(1.0, t * 1.5) if phase == 2 else 1.0))
        is_bridge = (phase == 2 and i in selected and t > 0.2)
        col = "#FBBF24" if is_bridge else "#3B82F6"
        bh = max(0.01, val * 0.165)
        ax.add_patch(FancyBboxPatch(
            (0.06 + i * bar_w, 0.08), bar_w * 0.72, bh,
            boxstyle="square,pad=0", facecolor=col, edgecolor="none",
        ))
        if is_bridge:
            ax.text(0.06 + i * bar_w + bar_w * 0.36, 0.08 + bh + 0.015, "CoW",
                    color="#FBBF24", fontsize=7, fontweight="bold", ha="center")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor="#0F172A")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=128)


def main():
    frames = []
    durations = []
    # Phase 0: 8 frames
    for k in range(8):
        frames.append(render_frame(0, k / 7.0))
        durations.append(160)
    # Phase 1: 12 frames (reorder collapse vs 100% hit)
    for k in range(12):
        frames.append(render_frame(1, k / 11.0))
        durations.append(130)
    # Phase 2: 14 frames (LSE bridge repair highlight + hold)
    for k in range(14):
        frames.append(render_frame(2, k / 13.0))
        durations.append(150 if k < 13 else 1200)

    frames[0].save(
        str(OUT_GIF),
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Generated {OUT_GIF} ({OUT_GIF.stat().st_size:,} bytes, {len(frames)} frames)")


if __name__ == "__main__":
    main()
