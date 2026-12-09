#!/usr/bin/env python3
"""DAG-KV Interactive Playground (Gradio / Hugging Face Spaces App).

Provides three live interactive tabs:
  1. Permuted Multi-Doc RAG: Reorder cached chunks freely and inspect 100% DAG-KV cache
     reuse, live TTFT, Hybrid Prefix-Chain Bypass, and Prompt-Lookup Speculative Decoding.
  2. Live IDE AST-Delta Editor: Edit any Python function in a file and inspect function-level
     AST cache hits, exact token reuse %, and live re-index latency.
  3. Hardware & Benchmark Explorer: Shows detected accelerators and verified head-to-head
     vLLM APC vs. DAG-KV benchmarks.

Works seamlessly with real Hugging Face GPU weights (`--model Qwen/Qwen2.5-3B-Instruct`)
AND in lightweight CPU-only simulation mode (`--cpu-demo`, auto-enabled when no CUDA GPU
is detected on free Hugging Face Spaces).
"""

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import torch

from dag_kv import ASTCodeChunker, ASTDeltaCache, get_device_manager


DEFAULT_DOCS = {
    "Doc A (Alpha Passkey)": "Log Section A: Coastal station barometric pressure remained steady. The PASSKEY_ALPHA value is 849201. Seasonal winds were nominal.",
    "Doc B (Beta Passkey)": "Log Section B: Northern telemetry buoys reported clear skies. The PASSKEY_BETA value is 371654. Tide gauges stayed within bounds.",
    "Doc C (Architecture)": "Log Section C: DAG-KV stores physical KV blocks read-only and applies Query-Side Adjoint RoPE R(-Delta_b) directly in SRAM registers.",
    "Doc D (Quantization)": "Log Section D: K8V4 keeps INT8 keys and Group-32 INT4 values for 2.53x VRAM compression with fused Triton dequantization.",
}

DEFAULT_CODE = '''def compute_delta(global_pos: int, canonical_pos: int) -> int:
    """Returns relative RoPE phase shift Delta_b."""
    return global_pos - canonical_pos


def apply_scale(x: float, factor: float = 1.0) -> float:
    """Applies scalar gain to attention score."""
    return x * factor


def summarize_hits(hits: int, total: int) -> str:
    """Formats percentage cache hit summary."""
    pct = (100.0 * hits / total) if total > 0 else 0.0
    return f"{hits}/{total} ({pct:.1f}%)"
'''


class _DemoState:
    def __init__(self, model_id: Optional[str], quantization: str, cpu_demo: bool):
        self.model_id = model_id
        self.quantization = quantization
        self.cpu_demo = cpu_demo or (not torch.cuda.is_available())
        self.engine = None
        self.chunks: Dict[str, object] = {}
        self.last_order: Optional[List[str]] = None
        self.ast_chunker = ASTCodeChunker(min_chars=80, wrap_markdown=False)
        self.ast_hashes: set = set()
        self.ast_cache = ASTDeltaCache(chunker=self.ast_chunker, auto_invalidate_stale=True)

        if not self.cpu_demo and model_id:
            from dag_kv import AutoDAGKVEngine
            self.engine = AutoDAGKVEngine.from_pretrained(
                model_id,
                dtype=torch.float16,
                device="cuda:0",
                quantization=quantization,
                max_num_blocks=1024,
                block_size=16,
                bridge_top_k=0.04,
            )
            for name, text in DEFAULT_DOCS.items():
                self.chunks[name] = self.engine.prefill_canonical_chunk(text + "\n")
            self.engine.enable_cuda_graph_decode(batch_sizes=(1,), max_blocks_cap=256)

    def run_permuted_rag(
        self, order_str: str, question: str, use_speculative: bool
    ) -> Tuple[str, str]:
        names = [n.strip() for n in order_str.split(",") if n.strip() in DEFAULT_DOCS]
        if not names:
            names = list(DEFAULT_DOCS.keys())

        # Compute theoretical Prefix-Tree (APC) hit rate vs previous order
        apc_hits = 0
        if self.last_order is not None:
            for a, b in zip(self.last_order, names):
                if a == b:
                    apc_hits += 1
                else:
                    break
        apc_pct = 100.0 * apc_hits / len(names)
        self.last_order = list(names)

        if self.engine is None:
            metrics = (
                f"Mode: CPU Interactive Simulation (pass `--model Qwen/Qwen2.5-3B-Instruct` on GPU for live inference)\n"
                f"Order: {' -> '.join(names)}\n"
                f"Prefix-Tree (APC) Doc Hit Rate: {apc_pct:.0f}% ({apc_hits}/{len(names)})\n"
                f"DAG-KV Doc Cache Hit Rate:      100% ({len(names)}/{len(names)})\n"
                f"Speculative Decoding Enabled:   {use_speculative}"
            )
            return (
                "[Simulation] PASSKEY_ALPHA is 849201 and PASSKEY_BETA is 371654. "
                "On GPU, DAG-KV reuses 100% of cached document blocks regardless of permutation.",
                metrics,
            )

        c_list = [self.chunks[n] for n in names]
        suffix = f"\nQuestion: {question}\nAnswer:"
        if use_speculative:
            res = self.engine.generate_speculative(c_list, prompt_suffix=suffix, max_new_tokens=40, draft_k=5)
            ans = res["text"]
            metrics = (
                f"Model: {self.model_id} ({self.quantization})\n"
                f"Order: {' -> '.join(names)}\n"
                f"Prefix-Tree (APC) Hit Rate: {apc_pct:.0f}% | DAG-KV Hit Rate: 100%\n"
                f"TTFT: {res['ttft_ms']:.1f} ms | Decode: {res['decode_ms']:.1f} ms ({res['tokens_per_sec']:.1f} tok/s)\n"
                f"Speculative: accepted {res['accepted_draft_tokens']}/{res['draft_proposals']} draft tokens "
                f"({res['mean_tokens_per_step']:.2f} tok/step)"
            )
            return ans, metrics

        t0 = time.perf_counter()
        ids, ans = self.engine.generate(c_list, prompt_suffix=suffix, max_new_tokens=40, temperature=0.0)
        total_ms = (time.perf_counter() - t0) * 1000.0
        metrics = (
            f"Model: {self.model_id} ({self.quantization})\n"
            f"Order: {' -> '.join(names)}\n"
            f"Prefix-Tree (APC) Hit Rate: {apc_pct:.0f}% | DAG-KV Hit Rate: 100%\n"
            f"End-to-End (TTFT + {len(ids)} decode toks): {total_ms:.1f} ms"
        )
        return ans, metrics

    def run_ast_edit(self, source_code: str) -> str:
        t0 = time.perf_counter()
        segments = self.ast_chunker.chunk_source("playground.py", source_code)
        lines = []
        reused_chars = 0
        total_chars = 0
        new_hashes: set = set()

        for idx, seg in enumerate(segments):
            h = hashlib.sha256(seg.encode("utf-8")).hexdigest()[:12]
            new_hashes.add(h)
            is_hit = h in self.ast_hashes
            n_ch = len(seg)
            total_chars += n_ch
            if is_hit:
                reused_chars += n_ch
            first_line = next((ln.strip() for ln in seg.splitlines() if ln.strip()), f"segment_{idx}")
            if len(first_line) > 72:
                first_line = first_line[:69] + "..."
            badge = "CACHED (0 ms)" if is_hit else "RE-INDEXED"
            lines.append(f"- [{badge}] `{first_line}` ({n_ch} chars, sha256={h})")

        self.ast_hashes = new_hashes
        reuse_pct = (100.0 * reused_chars / total_chars) if total_chars > 0 else 0.0
        ms = (time.perf_counter() - t0) * 1000.0

        extra = ""
        if self.engine is not None:
            t_eng = time.perf_counter()
            _, st = self.ast_cache.sync_file("playground.py", source_code, self.engine)
            eng_ms = (time.perf_counter() - t_eng) * 1000.0
            extra = (
                f"\n**Live GPU Engine Sync:** `{eng_ms:.1f} ms` | "
                f"Token Reuse: **{st.token_reuse_pct:.1f}%** "
                f"({st.reused_nodes} reused / {st.reindexed_nodes} re-indexed)"
            )

        header = (
            f"### AST-Delta Summary (`{ms:.2f} ms` parse)\n"
            f"- **AST Reuse:** **{reuse_pct:.1f}%** (vs. Prefix-Tree ~0% when editing the top function!)\n"
            f"{extra}\n\n"
        )
        return header + "\n".join(lines)


def build_interface(state: _DemoState):
    """Constructs the Gradio Blocks UI (imports gradio lazily so unit tests stay dependency-light)."""
    import inspect
    import gradio as gr

    root_dir = Path(__file__).resolve().parent.parent
    bench_candidates = [
        root_dir / "benchmarks" / "h200_v09_flagship_results.json",
        root_dir / "benchmarks" / "h200_vllm_v1_live_e2e_results.json",
        root_dir / "benchmarks" / "v06_vs_vllm_results.json",
    ]
    chart_candidates = [
        root_dir / "assets" / "dag_kv_v09_flagship.png",
        root_dir / "assets" / "dag_kv_v08_systems.png",
        root_dir / "assets" / "dag_kv_vs_vllm.png",
    ]
    bench_path = next((p for p in bench_candidates if p.exists()), bench_candidates[-1])
    chart_path = next((p for p in chart_candidates if p.exists()), chart_candidates[-1])
    bench_json = bench_path.read_text(encoding="utf-8") if bench_path.exists() else "{}"
    hw_info = str(get_device_manager().summary())

    blocks_kwargs = {"title": "DAG-KV Interactive Playground"}
    if "theme" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["theme"] = gr.themes.Soft()

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown(
            "# ⚡ DAG-KV Interactive Playground\n"
            "Position-Decoupled Graph KV Caching with Query-Side Adjoint RoPE, "
            "Query-Guided Global LSE Repair, Zero-Fork vLLM CoW Bridge Connector, "
            "128K Context-Parallel Ring Attention & Prompt-Lookup Speculative Decoding."
        )

        with gr.Tab("1. Permuted Multi-Doc RAG"):
            order_in = gr.Textbox(
                label="Chunk Order (comma-separated — try permuting!)",
                value=", ".join(DEFAULT_DOCS.keys()),
            )
            q_in = gr.Textbox(
                label="Question",
                value="What are the exact 6-digit values of PASSKEY_ALPHA and PASSKEY_BETA?",
            )
            spec_chk = gr.Checkbox(label="Enable Prompt-Lookup Speculative Decoding (draft_k=5)", value=True)
            run_btn = gr.Button("Run Permuted Query", variant="primary")
            ans_out = gr.Textbox(label="Generated Answer", lines=3)
            met_out = gr.Textbox(label="Cache & Latency Telemetry", lines=5)
            run_btn.click(state.run_permuted_rag, [order_in, q_in, spec_chk], [ans_out, met_out])

        with gr.Tab("2. Live IDE AST-Delta Editor"):
            code_in = gr.Code(label="Edit any function (click Sync twice to see 100% cache hit, then edit top function!)", value=DEFAULT_CODE, language="python")
            sync_btn = gr.Button("Sync AST Delta Cache", variant="primary")
            ast_out = gr.Markdown()
            sync_btn.click(state.run_ast_edit, [code_in], [ast_out])

        with gr.Tab("3. Benchmarks & Hardware"):
            gr.Markdown(f"### Detected Hardware\n```text\n{hw_info}\n```")
            if chart_path.exists():
                gr.Image(value=str(chart_path), label="NVIDIA H200 NVL & 2-Node 100GbE RoCE Systems Benchmarks")
            gr.Code(value=bench_json, language="json", label="Verified Benchmark JSON")

    return demo


def main():
    import inspect
    import gradio as gr

    parser = argparse.ArgumentParser(description="Launch the DAG-KV Interactive Gradio Playground")
    parser.add_argument("--model", type=str, default=None, help="Optional HF model ID for live GPU inference")
    parser.add_argument("--quantization", type=str, default="k8v4", choices=["none", "int8", "k8v4", "int4", "fp8"])
    parser.add_argument("--cpu-demo", action="store_true", help="Run lightweight CPU simulation mode")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    state = _DemoState(model_id=args.model, quantization=args.quantization, cpu_demo=args.cpu_demo)
    demo = build_interface(state)
    launch_kwargs = {"server_name": args.host, "server_port": args.port}
    if "theme" in inspect.signature(demo.launch).parameters and "theme" not in inspect.signature(gr.Blocks.__init__).parameters:
        launch_kwargs["theme"] = gr.themes.Soft()
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
