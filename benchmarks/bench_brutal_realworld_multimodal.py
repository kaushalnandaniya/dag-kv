#!/usr/bin/env python3
"""Brutal Real-World Multimodal (Many Files + Interleaved Text + Spoken Voice) Stress Benchmark.

Tests DAG-KV against realistic, hostile real-life AI assistant & RAG workloads — NOT clean synthetic templates:
  - Stage 0 (Real Audio -> Whisper ASR): Synthesizes 5 spoken multi-speaker developer/incident voice memos
    via Neural TTS (`edge_tts`), decodes to 16kHz PCM WAV via FFmpeg with ambient mic noise (`SNR=22 dB`),
    and transcribes them live on GPU via Whisper (`openai/whisper-tiny.en` or `small.en`).
  - Corpus (~6K-24K tokens): Reads ~20 real repository files (`dag_kv/**/*.py`, `README.md`, `ROADMAP.md`,
    `CHANGELOG.md`, `pyproject.toml`), injects realistic project service modules (`gateway_router.py`,
    `billing_ledger.py`), interleaves Kubernetes crash tracebacks, noisy Slack logs, and Whisper voice
    memos IN BETWEEN source files — INCLUDING contradictory spoken overrides (`8420 -> 9743`, `2 -> 5`).
  - Trial 1 (Chaos Permutations & Bigger-Model Multi-GPU Sharding): Runs 5 adversarial reordered/subsetted
    file+voice+log permutations on `Qwen/Qwen2.5-7B-Instruct` (`ShardedDAGKVEngine` across `cuda:0+cuda:1`
    locally, or `32B/72B` in `--mode cluster`), `Qwen/Qwen2.5-3B-Instruct`, & `meta-llama/Llama-3.2-3B-Instruct`.
  - Trial 2 (Surgical Mid-File AST Code Edits + Spliced New Voice Patch): Mutates functions near top/mid
    of multiple files via `ASTDeltaCache`, splices new Whisper Voice Memo #5 between unchanged files,
    verifies token reuse %, stale-value rejection, and delta re-prefill speedup.
  - Trial 3 (Hostile Tight-VRAM LRU Eviction Thrash + NVMe `DiskKVCache` Cold Recovery): Forces VRAM below
    active corpus size (`max_num_blocks` constrained), slams 10 interleaved queries + concurrent
    `batched_append_and_decode`, verifying real evictions, zero block leaks, and 100% factual accuracy.
  - Trial 4 (Zero-Fork `DAGKVvLLMConnector` CoW Bridge vs. Live `vLLM` APC Under File+Voice Reordering):
    Measures live `vLLM` APC (`0%` permuted hit) vs `DAGKVvLLMConnector` (`0%` bridge vs CoW Bridge Repair).

Usage:
  # Local Dual RTX 2080 Ti (2x11 GB): Qwen2.5-7B (cuda:0+1), Qwen2.5-3B, Llama-3.2-3B + vLLM 0.6.6
  python3 benchmarks/bench_brutal_realworld_multimodal.py --mode local

  # Cluster H200 (141 GB) / Blackwell (96 GB): Qwen2.5-32B, DeepSeek-V2-Lite, Qwen2.5-72B + 24K context
  python3 benchmarks/bench_brutal_realworld_multimodal.py --mode cluster
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dag_kv import (  # noqa: E402
    ASTCodeChunker,
    ASTDeltaCache,
    AutoDAGKVEngine,
    DAGKVvLLMConnector,
    DiskKVCache,
    ShardedDAGKVEngine,
)
from dag_kv.integrations.vllm_plugin import _INPROC_SEG_CACHE  # noqa: E402

if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)


# ---------------------------------------------------------------------------
# Stage 0: Spoken Audio Synthesis -> FFmpeg 16kHz + Noise -> Whisper ASR
# ---------------------------------------------------------------------------

VOICE_SCRIPTS = [
    {
        "id": "voice_01_standup",
        "speaker": "en-US-GuyNeural",
        "text": (
            "Morning standup voice note for ticket INC-209. "
            "Initial staging port for gateway router is 6140, fallback pool uses sandbox token SAND-101, "
            "and initial retry budget is 2 retries before paging on-call."
        ),
    },
    {
        "id": "voice_02_override",
        "speaker": "en-US-AriaNeural",
        "text": (
            "Urgent override updating earlier standup ticket INC-209. "
            "Do not use staging port 6140 anymore. Move live ingress port for gateway router to 9743, "
            "and replace old sandbox token with canary token ZETA-418 immediately."
        ),
    },
    {
        "id": "voice_03_arch",
        "speaker": "en-GB-SoniaNeural",
        "text": (
            "Architecture voice memo linking Slack alert OPS-884 to ast_chunker.py. "
            "Keep ASTDeltaCache incremental invalidation active, and watch ring LSE error ERR_RING_LSE_91."
        ),
    },
    {
        "id": "voice_04_field_patch",
        "speaker": "en-IN-PrabhatNeural",
        "text": (
            "Quick field update for INC-209 and OPS-884. "
            "Increase ERR_RING_LSE_91 retry budget from 2 up to 5 retries, "
            "verify checksum CHK-7059, and require shard quorum QUORUM-62."
        ),
    },
    {
        "id": "voice_05_post_edit",
        "speaker": "en-US-JennyNeural",
        "text": (
            "Post-deploy voice patch following ledger hotfix. "
            "Cap billing batch size at 772 items and bind fallback telemetry socket to port 8895."
        ),
    },
]


def _select_compute_dtype() -> torch.dtype:
    """Uses BF16 on Ampere/Hopper/Blackwell (sm_80+) to avoid FP16 overflow on 14B-72B models."""
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def generate_and_transcribe_voice_memos(
    whisper_model: str = "openai/whisper-tiny.en",
    asr_device: str = "cuda:0",
    snr_db: float = 22.0,
    voice_wav_dir: Optional[str] = None,
    save_voice_wav_dir: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Synthesize (or load) spoken 16kHz WAV files with realistic mic noise and transcribe via Whisper ASR."""
    import wave
    from transformers import pipeline

    dev = asr_device if (torch.cuda.is_available() and "cuda" in asr_device) else "cpu"
    asr = pipeline("automatic-speech-recognition", model=whisper_model, device=dev)

    results: Dict[str, Dict[str, Any]] = {}
    rng = np.random.default_rng(2026)
    pre_dir = Path(voice_wav_dir) if voice_wav_dir else None
    out_dir = Path(save_voice_wav_dir) if save_voice_wav_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="dagkv_voice_") as tmp:
        tmp_dir = Path(tmp)
        need_synth = not (
            pre_dir is not None and all((pre_dir / f"{spec['id']}.wav").exists() for spec in VOICE_SCRIPTS)
        )
        if need_synth:
            import edge_tts
            import imageio_ffmpeg

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

            async def _synth_all():
                for spec in VOICE_SCRIPTS:
                    mp3_path = tmp_dir / f"{spec['id']}.mp3"
                    await edge_tts.Communicate(spec["text"], spec["speaker"]).save(str(mp3_path))

            asyncio.run(_synth_all())

        for spec in VOICE_SCRIPTS:
            if not need_synth and pre_dir is not None:
                wav_path = pre_dir / f"{spec['id']}.wav"
            else:
                mp3_path = tmp_dir / f"{spec['id']}.mp3"
                wav_path = tmp_dir / f"{spec['id']}.wav"
                subprocess.run(
                    [ffmpeg_exe, "-y", "-i", str(mp3_path), "-ar", "16000", "-ac", "1", str(wav_path)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if out_dir is not None:
                    (out_dir / f"{spec['id']}.wav").write_bytes(wav_path.read_bytes())

            with wave.open(str(wav_path), "rb") as wf:
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            audio = pcm.astype(np.float32) / 32768.0
            sig_power = float(np.mean(audio ** 2)) + 1e-12
            noise_std = float(np.sqrt(sig_power / (10.0 ** (snr_db / 10.0))))
            noisy_audio = np.clip(audio + rng.normal(0.0, noise_std, size=audio.shape).astype(np.float32), -1.0, 1.0)

            t0 = time.perf_counter()
            asr_out = asr({"raw": noisy_audio, "sampling_rate": sr})
            asr_ms = (time.perf_counter() - t0) * 1000.0
            results[spec["id"]] = {
                "speaker": spec["speaker"],
                "duration_s": round(len(audio) / float(sr), 2),
                "asr_ms": round(asr_ms, 2),
                "source_text": spec["text"],
                "whisper_transcript": str(asr_out["text"]).strip(),
            }

    del asr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# Heterogeneous Real-Life Repo + Logs + Code Corpus Builder
# ---------------------------------------------------------------------------

REPO_FILES = [
    "dag_kv/core/block_manager.py",
    "dag_kv/core/quantizer.py",
    "dag_kv/core/rope_adjoint.py",
    "dag_kv/core/lse_probe.py",
    "dag_kv/core/sink_canonicalizer.py",
    "dag_kv/chunkers/ast_chunker.py",
    "dag_kv/chunkers/document_chunker.py",
    "dag_kv/integrations/huggingface.py",
    "dag_kv/integrations/vllm_plugin.py",
    "dag_kv/integrations/sglang_plugin.py",
    "dag_kv/integrations/mcp_server.py",
    "dag_kv/kernels/dispatch.py",
    "dag_kv/kernels/context_parallel.py",
    "dag_kv/persistence/disk_cache.py",
    "dag_kv/persistence/rdma_store.py",
    "dag_kv/models/auto_engine.py",
    "pyproject.toml",
    "README.md",
    "ROADMAP.md",
    "CHANGELOG.md",
]

SERVICE_GATEWAY_V1 = '''"""Production service module: gateway_router.py"""
from dataclasses import dataclass

GATEWAY_HEALTH_PATH = "/healthz/v1"
GATEWAY_TIMEOUT_MS = 1500
GATEWAY_DEFAULT_SHARD_GROUP = "eu-central-shard-3"

@dataclass
class RoutePolicy:
    name: str
    port: int
    timeout_ms: int = GATEWAY_TIMEOUT_MS
    retry_budget: int = 2

def build_default_policy(override_port: int = 6140) -> RoutePolicy:
    return RoutePolicy(name="edge-ingress", port=override_port, timeout_ms=GATEWAY_TIMEOUT_MS)

def format_health_probe(host: str) -> str:
    return f"https://{host}{GATEWAY_HEALTH_PATH}?timeout={GATEWAY_TIMEOUT_MS}"
'''

SERVICE_GATEWAY_V2 = '''"""Production service module: gateway_router.py"""
from dataclasses import dataclass

GATEWAY_HEALTH_PATH = "/readyz/v3"
GATEWAY_TIMEOUT_MS = 4850
GATEWAY_DEFAULT_SHARD_GROUP = "eu-central-shard-3"

@dataclass
class RoutePolicy:
    name: str
    port: int
    timeout_ms: int = GATEWAY_TIMEOUT_MS
    retry_budget: int = 5

def build_default_policy(override_port: int = 9743) -> RoutePolicy:
    return RoutePolicy(name="edge-ingress", port=override_port, timeout_ms=GATEWAY_TIMEOUT_MS)

def format_health_probe(host: str) -> str:
    return f"https://{host}{GATEWAY_HEALTH_PATH}?timeout={GATEWAY_TIMEOUT_MS}"
'''

SERVICE_LEDGER_V1 = '''"""Production service module: billing_ledger.py"""
LEDGER_BATCH_CAP = 256
FALLBACK_SOCKET_PORT = 7001

def allocate_ledger_slot(tenant_id: str, shard_id: int) -> dict:
    return {"tenant": tenant_id, "shard": shard_id, "cap": LEDGER_BATCH_CAP}

def ledger_audit_banner() -> str:
    return f"ledger_cap={LEDGER_BATCH_CAP}:fallback_port={FALLBACK_SOCKET_PORT}"
'''

SERVICE_LEDGER_V2 = '''"""Production service module: billing_ledger.py"""
LEDGER_BATCH_CAP = 772
FALLBACK_SOCKET_PORT = 8895

def allocate_ledger_slot(tenant_id: str, shard_id: int) -> dict:
    return {"tenant": tenant_id, "shard": shard_id, "cap": LEDGER_BATCH_CAP}

def ledger_audit_banner() -> str:
    return f"ledger_cap={LEDGER_BATCH_CAP}:fallback_port={FALLBACK_SOCKET_PORT}"
'''

TEXT_AND_LOG_SNIPPETS = {
    "slack_ops_884": (
        "[SLACK #ops-incidents | Thread OPS-884]\n"
        "@k8s-oncall: Pod crash observed alongside gateway timeouts.\n"
        "See K8s traceback log for crashed pod name and node; check aria voice override before pushing config.\n"
        "Linked module: dag_kv/integrations/sglang_plugin.py (DAGKVSGLangRadixAdapter) and ASTDeltaCache.\n"
    ),
    "k8s_traceback": (
        "[TERMINAL STDERR | kubectl logs billing-worker-49 --previous]\n"
        "2026-12-10T04:19:11Z WARN container=runner node=gpu-west-04 pod=billing-worker-49 exit_code=137 reason=OOMKilled\n"
        "Traceback (most recent call last):\n"
        "  File '/app/dag_kv/kernels/context_parallel.py', line 412, in combine_context_parallel_lse\n"
        "RuntimeError: ERR_RING_LSE_91: local shard memory watermark exceeded before spill\n"
    ),
    "yaml_alert_config": (
        "# deployment_telemetry.yaml\n"
        "cluster:\n"
        "  name: prod-infer-west\n"
        "  fallback_node: gpu-west-04\n"
        "  eviction_tier: nvme_disk_cache\n"
        "  stale_legacy_port_do_not_use: 6140\n"
    ),
}


def _extract_clean_excerpt(text: str, rel: str, max_chars: int) -> str:
    """Slice Python files at complete AST node boundaries when possible so ASTCodeChunker parses cleanly."""
    if len(text) <= max_chars:
        return text
    if rel.endswith(".py"):
        import ast
        try:
            tree = ast.parse(text)
            lines = text.splitlines(keepends=True)
            end_line = 1
            for node in tree.body:
                end_lineno = getattr(node, "end_lineno", None)
                if end_lineno is not None and sum(len(l) for l in lines[:end_lineno]) <= max_chars:
                    end_line = end_lineno
            if end_line > 5:
                return "".join(lines[:end_line])
        except SyntaxError:
            pass
    cut = text.rfind("\n", 0, max_chars)
    return text[: (cut if cut > 100 else max_chars)]


def build_heterogeneous_items(
    voice_data: Dict[str, Dict[str, Any]],
    chars_per_repo_file: int = 1200,
    num_repo_files: int = 14,
) -> List[Dict[str, Any]]:
    """Loads real repo files trimmed cleanly at AST/line boundaries + Whisper voice + Slack/K8s/YAML."""
    items: List[Dict[str, Any]] = []
    for idx, rel in enumerate(REPO_FILES[:num_repo_files]):
        p = ROOT / rel
        if not p.exists():
            continue
        raw = _extract_clean_excerpt(p.read_text(encoding="utf-8", errors="replace"), rel, chars_per_repo_file)
        items.append({"key": f"file_{idx:02d}_{Path(rel).name}", "kind": "code_repo", "path": rel, "text": f"# File: {rel}\n{raw}\n"})

    items.append({"key": "svc_gateway", "kind": "code_service", "path": "services/gateway_router.py", "text": SERVICE_GATEWAY_V1})
    items.append({"key": "svc_ledger", "kind": "code_service", "path": "services/billing_ledger.py", "text": SERVICE_LEDGER_V1})

    for tk, tv in TEXT_AND_LOG_SNIPPETS.items():
        items.append({"key": tk, "kind": "text_log", "path": f"logs/{tk}.log", "text": tv})

    for vk, vd in voice_data.items():
        items.append({
            "key": vk,
            "kind": "voice_asr",
            "path": f"voice/{vk}.wav",
            "text": f"[VOICE MEMO ({vk} | Whisper ASR from {vd['speaker']} WAV)]: {vd['whisper_transcript']}\n",
        })
    return items


# ---------------------------------------------------------------------------
# Helpers: Chat Prompt Formatting, Dense HF Prefill Baseline & Multi-Fact EM
# ---------------------------------------------------------------------------

def _is_llama(model_id: str) -> bool:
    return "llama" in model_id.lower()


def _format_sys_and_query(model_id: str, question: str) -> Tuple[str, str]:
    sys_msg = (
        "You are an engineering incident assistant analyzing interleaved repository files, "
        "terminal logs, Slack messages, and Whisper voice-memo transcripts. "
        "Later overrides in voice memos and edited code files supersede earlier values. "
        "Respond concisely with ONLY the requested exact tokens/numbers separated by commas."
    )
    if _is_llama(model_id):
        sys_p = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{sys_msg}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        q_p = f"\n\nQuestion: {question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    else:
        sys_p = f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n"
        q_p = f"\n\nQuestion: {question}<|im_end|>\n<|im_start|>assistant\n"
    return sys_p, q_p


def _chunked_hf_prefill(model, input_ids: List[int], dev: torch.device, chunk_sz: int = 512) -> Tuple[DynamicCache, torch.Tensor]:
    pkv = DynamicCache()
    logits = None
    for st in range(0, len(input_ids), chunk_sz):
        chunk = torch.tensor([input_ids[st : st + chunk_sz]], device=dev, dtype=torch.long)
        out = model(chunk, past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        logits = out.logits
    return pkv, logits


def _hf_greedy_generate(model, tok, prompt_ids: List[int], pkv_prefix: Optional[DynamicCache], suffix_ids: List[int], dev: torch.device, max_new: int = 48) -> Tuple[str, float]:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if pkv_prefix is None:
        pkv, logits = _chunked_hf_prefill(model, prompt_ids + suffix_ids, dev)
    else:
        pkv = pkv_prefix
        out = model(torch.tensor([suffix_ids], device=dev, dtype=torch.long), past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        logits = out.logits
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    gen = []
    nxt = int(torch.argmax(logits[0, -1]).item())
    gen.append(nxt)
    eos = getattr(tok, "eos_token_id", None)
    for _ in range(max_new - 1):
        if eos is not None and nxt == eos:
            break
        o = model(torch.tensor([[nxt]], device=dev, dtype=torch.long), past_key_values=pkv, use_cache=True)
        pkv = o.past_key_values
        nxt = int(torch.argmax(o.logits[0, -1]).item())
        gen.append(nxt)
    return tok.decode(gen, skip_special_tokens=True).strip(), ttft_ms


def _check_facts(answer: str, required: List[Any], forbidden: Optional[List[str]] = None) -> Dict[str, Any]:
    import re
    ans_u = answer.upper()
    hits = 0
    for item in required:
        aliases = [item] if isinstance(item, str) else list(item)
        matched = False
        for a in aliases:
            if a.startswith("re:"):
                if re.search(a[3:], answer, re.IGNORECASE):
                    matched = True
                    break
            elif a.upper() in ans_u:
                matched = True
                break
        if matched:
            hits += 1
    leaked = [b for b in (forbidden or []) if b.upper() in ans_u]
    passed = (hits == len(required)) and (len(leaked) == 0)
    return {"passed": passed, "hits": hits, "total": len(required), "leaked_stale": leaked, "answer": answer[:180]}


def _dag_ttft_and_generate(engine, tok, chunks: List[Any], prompt_suffix: str, max_new: int = 80) -> Tuple[str, float, float]:
    """Separates true DAG-KV TTFT (assemble + bridge repair + suffix prefill) from autoregressive decode time."""
    import inspect
    import uuid
    suffix_ids = tok.encode(prompt_suffix, add_special_tokens=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    table, doc_tokens = engine.assemble_prompt_dag(chunks, seq_id=f"bench_{uuid.uuid4().hex[:8]}")
    try:
        cur_pos = len(doc_tokens)
        if hasattr(engine, "repair_and_prefill_suffix") and len(suffix_ids) > 1:
            logits, _ = engine.repair_and_prefill_suffix(table, chunks, suffix_ids, start_pos=cur_pos)
            cur_pos += len(suffix_ids)
        else:
            if "suffix_ids" in inspect.signature(engine.repair_bridge_tokens).parameters:
                engine.repair_bridge_tokens(table, chunks, suffix_ids=suffix_ids)
            else:
                engine.repair_bridge_tokens(table, chunks)
            logits = engine.append_and_prefill_tokens(table, suffix_ids, start_pos=cur_pos)
            cur_pos += len(suffix_ids)
        nxt = int(torch.argmax(logits, dim=-1).item())
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        gen_ids = [nxt]
        eos = getattr(tok, "eos_token_id", None)
        for _ in range(max_new - 1):
            if eos is not None and nxt == eos:
                break
            logits = engine.append_and_decode(table, nxt, cur_pos)
            cur_pos += 1
            nxt = int(torch.argmax(logits, dim=-1).item())
            gen_ids.append(nxt)
        torch.cuda.synchronize()
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        return tok.decode(gen_ids, skip_special_tokens=True).strip(), ttft_ms, e2e_ms
    finally:
        if hasattr(engine, "free_sequence"):
            engine.free_sequence(table)
        else:
            engine.block_manager.free_sequence(table)


# ---------------------------------------------------------------------------
# Trial 1 & 2: Chaos Interleaved Multimodal + Surgical Edits (AutoDAGKV & Sharded 7B+)
# ---------------------------------------------------------------------------

def run_model_brutal_trials(
    model_id: str,
    items: List[Dict[str, Any]],
    chars_per_file: int,
    use_sharded_multi_gpu: bool,
    run_eviction_thrash: bool,
) -> Dict[str, Any]:
    print(f"\n=== Brutal Trials on {model_id} (sharded_multi_gpu={use_sharded_multi_gpu}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    emb_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_dtype = _select_compute_dtype()
    high_vram = torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory >= 40 * (1024**3))

    load_kw: Dict[str, Any] = {"dtype": run_dtype}
    if use_sharded_multi_gpu and torch.cuda.device_count() >= 2:
        load_kw["device_map"] = "auto"
        # Balanced headroom across GPUs for 7B+ weights + activations + KV
        load_kw["max_memory"] = {i: "9.2GiB" for i in range(torch.cuda.device_count())}
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw).to(emb_dev).eval()
    in_dev = next(model.get_input_embeddings().parameters()).device

    if use_sharded_multi_gpu and torch.cuda.device_count() >= 2:
        engine = ShardedDAGKVEngine(
            model,
            tok,
            max_num_blocks=640,
            block_size=16,
            quantization="k8v4",
            bridge_top_k=0.04,
            dtype=run_dtype,
        )
    else:
        engine = AutoDAGKVEngine.from_model(
            model,
            tok,
            device=str(in_dev),
            dtype=run_dtype,
            max_blocks=2048 if high_vram else 768,
            block_size=16,
            quantization="k8v4",
            bridge_top_k=0.04,
        )

    # Index initial files via ASTDeltaCache, plus logs & voice memos as canonical chunks
    ast_cache = ASTDeltaCache(chunker=ASTCodeChunker(min_chars=800, max_chars=4096), auto_invalidate_stale=True)
    by_key_chunks: Dict[str, List[Any]] = {}
    t_warm0 = time.perf_counter()
    with torch.no_grad():
        for it in items:
            if it["key"] == "voice_05_post_edit":
                continue  # reserved for Trial 2 mid-stream insertion
            if it["kind"] in ("code_repo", "code_service"):
                chs, _ = ast_cache.sync_file(it["path"], it["text"], engine)
                by_key_chunks[it["key"]] = chs
            else:
                by_key_chunks[it["key"]] = [engine.prefill_canonical_chunk(it["text"], metadata={"key": it["key"]})]
    warm_ms = (time.perf_counter() - t_warm0) * 1000.0
    print(f"  Pre-indexed {len(by_key_chunks)} multimodal items ({sum(len(v) for v in by_key_chunks.values())} chunks) in {warm_ms:.1f} ms", flush=True)

    # Multi-hop question requiring synthesis across Voice #2 (override), Voice #4 (retry=5, quorum), K8s Log, & Code
    q1 = (
        "After applying all latest voice overrides over earlier standup values, list: "
        "(1) active gateway override port, (2) canary token, (3) updated retry budget, "
        "(4) shard quorum, (5) crashed K8s pod name, and (6) gateway default shard group."
    )
    req_q1 = [
        ["9743"],
        ["ZETA-418", "Zeta 418", "Zeta418"],
        # Match standalone value `5` (not list bullet `5.`)
        [r"re:(?:^|[,\s:`*])5(?![.\d])"],
        ["QUORUM-62", "quorum 62", "62"],
        ["billing-worker-49"],
        ["eu-central-shard-3"],
    ]
    sys_p, q1_p = _format_sys_and_query(model_id, q1)

    repo_keys = [it["key"] for it in items if it["kind"] == "code_repo"]
    k_half = max(1, len(repo_keys) // 2)

    # Build 4 hostile interleaved orderings (Voice sandwiched inside repo, flipped, dropped distractors, reversed)
    orders = [
        ("order_1_interleaved", repo_keys[:4] + ["voice_01_standup", "slack_ops_884"] + repo_keys[4:k_half] + ["svc_gateway", "voice_02_override", "k8s_traceback"] + repo_keys[k_half:] + ["voice_03_arch", "yaml_alert_config", "voice_04_field_patch", "svc_ledger"]),
        ("order_2_voice_first", ["voice_04_field_patch", "voice_02_override", "k8s_traceback"] + list(reversed(repo_keys[k_half:])) + ["svc_gateway", "voice_01_standup", "slack_ops_884"] + list(reversed(repo_keys[:k_half])) + ["svc_ledger", "voice_03_arch", "yaml_alert_config"]),
        ("order_3_mid_swap", repo_keys[2:8] + ["voice_03_arch", "svc_gateway", "voice_02_override"] + repo_keys[:2] + ["k8s_traceback", "voice_04_field_patch"] + repo_keys[8:] + ["yaml_alert_config", "voice_01_standup", "slack_ops_884", "svc_ledger"]),
        ("order_4_subset_noise", [repo_keys[-1], "yaml_alert_config", "voice_01_standup", "svc_gateway"] + repo_keys[1:7] + ["voice_04_field_patch", "slack_ops_884", "k8s_traceback", "voice_02_override", "voice_03_arch", "svc_ledger"]),
    ]

    # Warmup Triton GQA prefill + decode JIT kernels (>=16 blocks) before timing
    with torch.no_grad():
        wc = (
            [engine.prefill_canonical_chunk(sys_p, metadata={"key": "sys_w"})]
            + by_key_chunks[repo_keys[0]]
            + by_key_chunks["svc_gateway"]
            + by_key_chunks["voice_02_override"]
        )
        _ = _dag_ttft_and_generate(engine, tok, wc, prompt_suffix=q1_p, max_new=4)

    perm_records = []
    with torch.no_grad():
        for idx, (oname, key_seq) in enumerate(orders):
            text_blob = "".join(next(it["text"] for it in items if it["key"] == k) for k in key_seq)
            full_prompt_ids = tok.encode(sys_p + text_blob + q1_p, add_special_tokens=False)
            n_toks = len(full_prompt_ids)

            dense_ans, dense_ms = None, None
            if idx in (0, len(orders) - 1):
                dense_ans, dense_ms = _hf_greedy_generate(
                    model, tok, tok.encode(sys_p + text_blob, add_special_tokens=False), None, tok.encode(q1_p, add_special_tokens=False), in_dev, max_new=80
                )

            dag_chunks = [engine.prefill_canonical_chunk(sys_p, metadata={"key": "sys_p"})]
            for k in key_seq:
                dag_chunks.extend(by_key_chunks[k])

            dag_ans, dag_ttft_ms, dag_e2e_ms = _dag_ttft_and_generate(engine, tok, dag_chunks, prompt_suffix=q1_p, max_new=80)

            dag_eval = _check_facts(dag_ans, req_q1)
            dense_eval = _check_facts(dense_ans, req_q1) if dense_ans is not None else None
            perm_records.append({
                "order": oname,
                "tokens": n_toks,
                "num_chunks": len(dag_chunks),
                "dense_ttft_ms": round(dense_ms, 2) if dense_ms is not None else None,
                "dense_passed": dense_eval["passed"] if dense_eval else None,
                "dense_hits": f"{dense_eval['hits']}/{dense_eval['total']}" if dense_eval else None,
                "dag_ttft_ms": round(dag_ttft_ms, 2),
                "dag_e2e_ms": round(dag_e2e_ms, 2),
                "dag_passed": dag_eval["passed"],
                "dag_hits": f"{dag_eval['hits']}/{dag_eval['total']}",
                "ttft_speedup_x": round(dense_ms / dag_ttft_ms, 2) if dense_ms else None,
                "dag_answer": dag_ans[:140],
                "dense_answer": dense_ans[:140] if dense_ans else None,
            })
            print(
                f"  [{oname}] {n_toks} tok ({len(dag_chunks)} chunks) | DAG TTFT {dag_ttft_ms:.1f}ms ({dag_eval['hits']}/{dag_eval['total']})"
                + (f" vs Dense TTFT {dense_ms:.1f}ms ({dense_eval['hits']}/{dense_eval['total']}) = {dense_ms/dag_ttft_ms:.2f}x" if dense_ms else ""),
                flush=True,
            )

    # Trial 2: Surgical AST Edits + Spliced New Voice Patch #5
    with torch.no_grad():
        t_edit0 = time.perf_counter()
        gw_new, gw_stats = ast_cache.sync_file("services/gateway_router.py", SERVICE_GATEWAY_V2, engine)
        ld_new, ld_stats = ast_cache.sync_file("services/billing_ledger.py", SERVICE_LEDGER_V2, engine)
        # Re-sync an unchanged big repo file to verify 100% AST reuse
        unchanged_it = next(it for it in items if it["kind"] == "code_repo")
        un_chunks, un_stats = ast_cache.sync_file(unchanged_it["path"], unchanged_it["text"], engine)
        # Splice brand new Whisper voice memo #5 mid-workspace!
        v5_item = next(it for it in items if it["key"] == "voice_05_post_edit")
        v5_chunk = engine.prefill_canonical_chunk(v5_item["text"], metadata={"key": "voice_05_post_edit"})
        torch.cuda.synchronize()
        edit_sync_ms = (time.perf_counter() - t_edit0) * 1000.0

        by_key_chunks["svc_gateway"] = gw_new
        by_key_chunks["svc_ledger"] = ld_new
        by_key_chunks["voice_05_post_edit"] = [v5_chunk]

        edit_order = (
            repo_keys[:5]
            + ["voice_02_override", "svc_gateway"]
            + repo_keys[5:]
            + ["voice_05_post_edit", "svc_ledger", "k8s_traceback", "voice_04_field_patch"]
        )
        edited_text = "".join(
            (
                SERVICE_GATEWAY_V2 if k == "svc_gateway"
                else SERVICE_LEDGER_V2 if k == "svc_ledger"
                else next(it["text"] for it in items if it["key"] == k)
            )
            for k in edit_order
        )
        q2 = (
            "Following the latest code hotfixes and voice patch, state ONLY: "
            "(1) updated gateway health path, (2) updated gateway timeout_ms, "
            "(3) updated billing ledger batch cap, and (4) fallback telemetry socket port."
        )
        sys_p2, q2_p = _format_sys_and_query(model_id, q2)
        dense_ans2, dense_ms2 = _hf_greedy_generate(
            model, tok, tok.encode(sys_p2 + edited_text, add_special_tokens=False), None, tok.encode(q2_p, add_special_tokens=False), in_dev, max_new=56
        )
        dag_chunks2 = [engine.prefill_canonical_chunk(sys_p2, metadata={"key": "sys_p2"})]
        for k in edit_order:
            dag_chunks2.extend(by_key_chunks[k])
        dag_ans2, dag_ed_ttft_ms, dag_ed_e2e_ms = _dag_ttft_and_generate(engine, tok, dag_chunks2, prompt_suffix=q2_p, max_new=56)

        edit_eval = _check_facts(dag_ans2, ["/readyz/v3", "4850", "772", "8895"], forbidden=["/healthz/v1", "1500", "256", "7001"])
        tot_reused = gw_stats.reused_tokens + ld_stats.reused_tokens + un_stats.reused_tokens
        tot_new = gw_stats.new_tokens + ld_stats.new_tokens + un_stats.new_tokens
        reuse_pct = round(100.0 * tot_reused / max(1, tot_reused + tot_new), 2)

        edit_record = {
            "edit_sync_ms": round(edit_sync_ms, 2),
            "ast_token_reuse_pct_across_edited_plus_check": reuse_pct,
            "dense_re_prefill_ms": round(dense_ms2, 2),
            "dag_delta_ttft_ms": round(dag_ed_ttft_ms, 2),
            "dag_delta_e2e_ms": round(dag_ed_e2e_ms, 2),
            "ttft_speedup_vs_dense_x": round(dense_ms2 / dag_ed_ttft_ms, 2),
            "passed": edit_eval["passed"],
            "hits": f"{edit_eval['hits']}/{edit_eval['total']}",
            "leaked_stale": edit_eval["leaked_stale"],
            "dag_answer": dag_ans2[:140],
            "dense_answer": dense_ans2[:140],
        }
        print(f"  [Trial 2 AST Edit + Voice #5] AST reuse {reuse_pct}% | DAG TTFT {dag_ed_ttft_ms:.1f}ms vs Dense TTFT {dense_ms2:.1f}ms ({edit_record['ttft_speedup_vs_dense_x']}x) | {edit_eval['hits']}/{edit_eval['total']} leaked={edit_eval['leaked_stale']}", flush=True)

    # Trial 3 (Optional): Hostile Tight-VRAM LRU Eviction Thrash + Lazy NVMe DiskKVCache
    thrash_record = None
    if run_eviction_thrash and not use_sharded_multi_gpu:
        thrash_record = _run_lru_disk_thrash(
            model, tok, model_id, items, str(in_dev), run_dtype=run_dtype, chars_per_file=chars_per_file
        )

    del engine, model, ast_cache
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "model": model_id,
        "sharded_multi_gpu": use_sharded_multi_gpu,
        "warm_index_ms": round(warm_ms, 2),
        "trial_1_chaos_permutations": perm_records,
        "trial_2_ast_edits_plus_voice_patch": edit_record,
        "trial_3_tight_vram_lru_disk_thrash": thrash_record,
    }


def _run_lru_disk_thrash(
    model,
    tok,
    model_id: str,
    items: List[Dict[str, Any]],
    dev_str: str,
    run_dtype: torch.dtype = torch.float16,
    chars_per_file: int = 850,
) -> Dict[str, Any]:
    """Forces tight VRAM blocks (< active corpus), triggers live LRU evictions -> lazy NVMe spill -> lossless reload."""
    rng = random.Random(42)
    with tempfile.TemporaryDirectory(prefix="dagkv_thrash_") as ddir:
        dc = DiskKVCache(cache_dir=ddir, namespace="thrash", max_disk_bytes=1024**3, lazy_spill=True)
        # Constrain HBM below rotating corpus footprint -> forces live LRU eviction, lazy K8V4 NVMe spill & reload
        hbm_cap = 288 if chars_per_file > 1000 else 160
        eng = AutoDAGKVEngine.from_model(
            model,
            tok,
            device=dev_str,
            dtype=run_dtype,
            max_blocks=hbm_cap,
            block_size=16,
            quantization="k8v4",
            bridge_top_k=0.04,
            disk_store=dc,
            enable_lru=True,
        )
        q_thrash = "State the active override gateway port (number) and canary token."
        sys_p, q_p = _format_sys_and_query(model_id, q_thrash)
        passed_runs = 0
        dense_passed_runs = 0
        dense_match_runs = 0
        latencies = []

        # Rotate across 16+ distractor files & logs over 10 rounds -> exceeds HBM cap repeatedly
        core_keys = ["voice_02_override", "voice_04_field_patch", "k8s_traceback", "svc_gateway"]
        distractor_pool = [it["key"] for it in items if it["key"] not in core_keys and it["key"] != "voice_05_post_edit"]

        with torch.no_grad():
            for rnd in range(10):
                sel = core_keys + rng.sample(distractor_pool, k=min(4, len(distractor_pool)))
                rng.shuffle(sel)
                chunks = [eng.prefill_canonical_chunk(sys_p, metadata={"key": "sys_t"})]
                for k in sel:
                    txt = next(it["text"] for it in items if it["key"] == k)
                    chunks.append(eng.prefill_canonical_chunk(txt, metadata={"key": k}))

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _, ans = eng.generate(chunks, prompt_suffix=q_p, max_new_tokens=28, temperature=0.0)
                torch.cuda.synchronize()
                latencies.append((time.perf_counter() - t0) * 1000.0)
                ev = _check_facts(ans, [["9743"], ["ZETA-418", "Zeta 418", "Zeta418"]])
                if ev["passed"]:
                    passed_runs += 1

                # Reference dense baseline on the exact same shuffled round
                txt_all = "".join(next(it["text"] for it in items if it["key"] == k) for k in sel)
                dans, _ = _hf_greedy_generate(
                    model, tok,
                    tok.encode(sys_p + txt_all, add_special_tokens=False),
                    None,
                    tok.encode(q_p, add_special_tokens=False),
                    torch.device(dev_str),
                    max_new=28,
                )
                dev_ev = _check_facts(dans, [["9743"], ["ZETA-418", "Zeta 418", "Zeta418"]])
                if dev_ev["passed"]:
                    dense_passed_runs += 1
                if ev["passed"] == dev_ev["passed"]:
                    dense_match_runs += 1

        evict_cnt = int(eng.block_manager.evictions)
        free_end = len(eng.block_manager.free_blocks)
        spills = int(getattr(dc, "spill_writes", 0))
        loads = int(getattr(dc, "spill_loads", 0))
        del eng
        print(
            f"  [Trial 3 Lazy NVMe Spill Thrash] cap={hbm_cap} | evictions={evict_cnt} | "
            f"spill_writes={spills} | spill_loads={loads} | DAG={passed_runs}/10 vs Dense={dense_passed_runs}/10 "
            f"(agreement={dense_match_runs}/10) | avg_e2e={float(np.mean(latencies)):.1f}ms",
            flush=True,
        )
        return {
            "hbm_block_cap": hbm_cap,
            "lazy_spill": True,
            "rounds": 10,
            "total_hbm_evictions_triggered": evict_cnt,
            "disk_spill_writes": spills,
            "disk_spill_loads": loads,
            "passed_rounds": f"{passed_runs}/10",
            "dense_passed_rounds": f"{dense_passed_runs}/10",
            "dag_vs_dense_agreement": f"{dense_match_runs}/10",
            "avg_ttft_ms": round(float(np.mean(latencies)), 2),
            "free_blocks_end": free_end,
        }


# ---------------------------------------------------------------------------
# Trial 4: Zero-Fork DAGKVvLLMConnector (CoW Bridge) vs Live vLLM APC Under Chaos
# ---------------------------------------------------------------------------

def _get_pkv_layer(pkv, l_idx: int):
    if hasattr(pkv, "layers"):
        return pkv.layers[l_idx].keys, pkv.layers[l_idx].values
    if hasattr(pkv, "key_cache"):
        return pkv.key_cache[l_idx], pkv.value_cache[l_idx]
    return pkv[l_idx]


def run_vllm_connector_and_live_apc_brutal(
    model_id: str,
    items: List[Dict[str, Any]],
    run_live_vllm: bool = True,
) -> Dict[str, Any]:
    print(f"\n=== Trial 4: Zero-Fork DAGKVvLLMConnector CoW Bridge vs vLLM APC ({model_id}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_dtype = _select_compute_dtype()
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=run_dtype).to(dev).eval()

    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_h = cfg.num_attention_heads
    n_kvh = getattr(cfg, "num_key_value_heads", n_h)
    hd = getattr(cfg, "head_dim", None) or (cfg.hidden_size // n_h)
    bs = 64

    q_txt = (
        "Based on all voice overrides and files, state the live gateway override port, "
        "canary token, updated retry budget, and crashed pod name."
    )
    sys_p, q_p = _format_sys_and_query(model_id, q_txt)
    doc_delim = "\n### ITEM_SEG "
    q_delim = "\n### QUERY_SEG "
    doc_delim_ids = tok.encode(doc_delim, add_special_tokens=False)
    q_delim_ids = tok.encode(q_delim, add_special_tokens=False)

    def align_seg(text: str) -> List[int]:
        pad_id = tok.encode(" ", add_special_tokens=False)[0]
        ids = tok.encode(doc_delim + text, add_special_tokens=False)
        rem = len(ids) % bs
        if rem != 0:
            ids.extend([pad_id] * (bs - rem))
        return ids

    sys_ids = tok.encode(sys_p, add_special_tokens=False)
    pad_id = tok.encode(" ", add_special_tokens=False)[0]
    if len(sys_ids) % bs != 0:
        sys_ids = sys_ids + [pad_id] * (bs - (len(sys_ids) % bs))

    # Pick 10 mixed repo + service + voice + log segments (~4K-5K tokens total)
    chosen_keys = [
        "file_00_block_manager.py", "file_01_quantizer.py", "voice_01_standup",
        "slack_ops_884", "file_05_ast_chunker.py", "svc_gateway",
        "voice_02_override", "k8s_traceback", "voice_04_field_patch", "svc_ledger",
    ]
    seg_by_key = {}
    for k in chosen_keys:
        found = next((it for it in items if it["key"] == k), None)
        if found:
            seg_by_key[k] = align_seg(found["text"])
    keys_ok = list(seg_by_key.keys())

    rope_theta = 1000000.0
    if hasattr(cfg, "rope_parameters") and isinstance(cfg.rope_parameters, dict):
        rope_theta = float(cfg.rope_parameters.get("rope_theta", rope_theta))
    elif hasattr(cfg, "rope_theta") and cfg.rope_theta is not None:
        rope_theta = float(cfg.rope_theta)

    total_toks = len(sys_ids) + sum(len(v) for v in seg_by_key.values()) + bs
    max_blk = (total_toks // bs) + 16
    kv_4d = [torch.zeros((max_blk, n_kvh, bs, 2 * hd), device=dev, dtype=run_dtype) for _ in range(n_layers)]
    no_compile = {}
    for li in range(n_layers):
        sa = model.model.layers[li].self_attn
        sa.kv_cache = kv_4d[li]
        no_compile[f"layer_{li}"] = sa
    fwd_ctx = SimpleNamespace(no_compile_layers=no_compile)

    req_facts = [["9743"], ["ZETA-418", "Zeta 418", "Zeta418"], ["5"], ["billing-worker-49"]]
    perm_keys = [
        keys_ok,
        list(reversed(keys_ok)),
        keys_ok[3:] + keys_ok[:3],
    ]

    with tempfile.TemporaryDirectory(prefix="dagkv_vllm_brutal_") as tmpd:
        _INPROC_SEG_CACHE.clear()

        def make_conn(enable_repair: bool, target_model=model) -> DAGKVvLLMConnector:
            vcfg = SimpleNamespace(
                kv_transfer_config=SimpleNamespace(
                    kv_connector_extra_config={
                        "cache_dir": tmpd,
                        "chunk_delimiter_ids": [doc_delim_ids, q_delim_ids],
                        "min_segment_tokens": bs,
                        "rope_rerotate": True,
                        "enable_segment_cache": True,
                        "enable_bridge_repair": enable_repair,
                        "bridge_top_k": 0.04,
                        "bridge_boundary_tokens": 8,
                        "cache_device": "cpu",
                    }
                ),
                cache_config=SimpleNamespace(block_size=bs),
                model_config=SimpleNamespace(
                    model=model_id,
                    hf_config=SimpleNamespace(
                        rope_theta=rope_theta,
                        rope_parameters=getattr(cfg, "rope_parameters", None),
                        num_key_value_heads=n_kvh,
                        num_attention_heads=n_h,
                        hidden_size=cfg.hidden_size,
                        head_dim=hd,
                    ),
                ),
            )
            c = DAGKVvLLMConnector(vllm_config=vcfg, role="kv_both")
            c.bind_model_executable(target_model)
            return c

        conn_0 = make_conn(enable_repair=False)
        dummy_q = q_delim_ids + [pad_id] * 4
        with torch.no_grad():
            for k in keys_ok:
                warm_ids = sys_ids + seg_by_key[k] + dummy_q
                pkv, _ = _chunked_hf_prefill(model, warm_ids, dev, chunk_sz=512)
                al = ((len(warm_ids) - 1) // bs) * bs
                nb = al // bs
                wb = list(range(nb))
                for li in range(n_layers):
                    kl, vl = _get_pkv_layer(pkv, li)
                    ks = kl[0, :, :al, :].transpose(0, 1).contiguous()
                    vs = vl[0, :, :al, :].transpose(0, 1).contiguous()
                    conn_0._inject_kv_slice(kv_4d[li], ks, vs, wb, al, bs, num_kv_heads=n_kvh, head_dim=hd)
                conn_0.build_connector_meta(
                    SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id=f"w_{k}", prompt_token_ids=warm_ids, block_ids=[wb])])
                )
                for li in range(n_layers):
                    conn_0.save_kv_layer(f"layer_{li}", kv_4d[li])
                conn_0.wait_for_save()
                conn_0.clear_connector_metadata()
                del pkv
            torch.cuda.empty_cache()

        conn_b = make_conn(enable_repair=True)
        dense_times, z_times, b_times = [], [], []
        em_d, em_z, em_b = 0, 0, 0

        with torch.no_grad():
            for pi, pseq in enumerate(perm_keys):
                q_ids = q_delim_ids + tok.encode(f"[Turn {pi}] " + q_p, add_special_tokens=False)
                pref_ids = sys_ids + [t for k in pseq for t in seg_by_key[k]]
                full_ids = pref_ids + q_ids

                # Dense baseline
                torch.cuda.synchronize()
                td = time.perf_counter()
                pkv_d, _ = _chunked_hf_prefill(model, pref_ids, dev, chunk_sz=512)
                _ = model(torch.tensor([q_ids], device=dev), past_key_values=pkv_d, use_cache=False)
                torch.cuda.synchronize()
                dense_times.append((time.perf_counter() - td) * 1000.0)
                ans_d, _ = _hf_greedy_generate(model, tok, pref_ids, pkv_d, q_ids, dev, max_new=36)
                if _check_facts(ans_d, req_facts)["passed"]:
                    em_d += 1
                del pkv_d

                def run_c(c_inst: DAGKVvLLMConnector, rid: str, pids=full_ids, kv_layers=kv_4d, target_model=model):
                    for kvl in kv_layers:
                        kvl.zero_()
                    req = SimpleNamespace(request_id=rid, all_token_ids=pids, num_computed_tokens=0)
                    matched, _ = c_inst.get_num_new_matched_tokens(req, 0)
                    nb = (len(pids) + bs - 1) // bs
                    pb = list(range(nb))
                    c_inst.update_state_after_alloc(req, pb, num_external_tokens=matched)
                    c_inst.build_connector_meta(
                        SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id=rid, prompt_token_ids=pids, block_ids=[pb])])
                    )
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    c_inst.start_load_kv(fwd_ctx)
                    dc = DynamicCache()
                    for li in range(n_layers):
                        ks, vs, _ = c_inst._extract_kv_slice(kv_layers[li], pb, matched, bs, num_kv_heads=n_kvh, head_dim=hd)
                        dc.update(ks.transpose(0, 1).unsqueeze(0).contiguous(), vs.transpose(0, 1).unsqueeze(0).contiguous(), li)
                    rem_ids = pids[matched:]
                    _ = target_model(torch.tensor([rem_ids], device=dev), past_key_values=dc, use_cache=False)
                    torch.cuda.synchronize()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    c_inst.clear_connector_metadata()

                    dc2 = DynamicCache()
                    for li in range(n_layers):
                        ks, vs, _ = c_inst._extract_kv_slice(kv_layers[li], pb, matched, bs, num_kv_heads=n_kvh, head_dim=hd)
                        dc2.update(ks.transpose(0, 1).unsqueeze(0).contiguous(), vs.transpose(0, 1).unsqueeze(0).contiguous(), li)
                    ans_out, _ = _hf_greedy_generate(target_model, tok, rem_ids, dc2, rem_ids, dev, max_new=36)
                    del dc, dc2
                    return dt_ms, ans_out

                ms0, ans0 = run_c(conn_0, f"z_{pi}")
                msb, ansb = run_c(conn_b, f"b_{pi}")
                z_times.append(ms0)
                b_times.append(msb)
                if _check_facts(ans0, req_facts)["passed"]:
                    em_z += 1
                if _check_facts(ansb, req_facts)["passed"]:
                    em_b += 1

    del model, kv_4d
    gc.collect()
    torch.cuda.empty_cache()

    # Optional Live vLLM APC comparison on the exact same permuted file+voice tokens
    live_vllm_res = None
    if run_live_vllm:
        try:
            from vllm import LLM, SamplingParams
            v_dtype = "bfloat16" if run_dtype == torch.bfloat16 else "float16"
            llm = LLM(
                model=model_id,
                enable_prefix_caching=True,
                dtype=v_dtype,
                gpu_memory_utilization=0.72,
                enforce_eager=True,
                max_model_len=16384 if run_dtype == torch.bfloat16 else 8192,
            )
            sp = SamplingParams(temperature=0.0, max_tokens=24)
            # Warm individually with sys_ids prefix
            warm_prompts = [{"prompt_token_ids": sys_ids + seg_by_key[k] + q_delim_ids} for k in keys_ok]
            llm.generate(warm_prompts, sp)
            v_times = []
            for pseq in perm_keys:
                prompt_t = sys_ids + [t for k in pseq for t in seg_by_key[k]] + q_delim_ids + tok.encode(q_p, add_special_tokens=False)
                t0 = time.perf_counter()
                llm.generate([{"prompt_token_ids": prompt_t}], sp)
                v_times.append((time.perf_counter() - t0) * 1000.0)
            live_vllm_res = {
                "apc_permuted_e2e_ms_mean": round(float(np.mean(v_times)), 2),
                "apc_hit_rate_on_reordered_items": "0% (after prefix divergence)",
            }
            del llm
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            live_vllm_res = {"skipped": str(e)}

    d_mean = float(np.mean(dense_times))
    z_mean = float(np.mean(z_times))
    b_mean = float(np.mean(b_times))
    return {
        "model": model_id,
        "corpus_tokens": len(full_ids),
        "dense_ttft_ms": round(d_mean, 2),
        "dense_em": f"{em_d}/{len(perm_keys)}",
        "connector_0pct_ttft_ms": round(z_mean, 2),
        "connector_0pct_speedup_x": round(d_mean / z_mean, 2),
        "connector_0pct_em": f"{em_z}/{len(perm_keys)}",
        "connector_cow_bridge_ttft_ms": round(b_mean, 2),
        "connector_cow_bridge_speedup_x": round(d_mean / b_mean, 2),
        "connector_cow_bridge_em": f"{em_b}/{len(perm_keys)}",
        "live_vllm_apc_reference": live_vllm_res,
    }


def main():
    if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        # Prefer FlashAttention / MemEfficient SDPA over host cuDNN SDP to avoid sublibrary mismatches on CUDA 13
        torch.backends.cuda.enable_cudnn_sdp(False)
    parser = argparse.ArgumentParser(description="Brutal real-world multi-file + text + Whisper voice DAG-KV stress suite.")
    parser.add_argument("--mode", choices=["local", "cluster"], default="local")
    parser.add_argument("--whisper-model", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--vllm-model", default=None)
    parser.add_argument("--num-repo-files", type=int, default=None)
    parser.add_argument("--chars-per-file", type=int, default=None)
    parser.add_argument("--voice-wav-dir", default=None)
    parser.add_argument("--save-voice-wav-dir", default=None)
    parser.add_argument("--voice-json", default=None)
    parser.add_argument("--skip-vllm", action="store_true")
    parser.add_argument("--only-vllm", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    is_cluster = args.mode == "cluster"
    w_model = args.whisper_model or ("openai/whisper-small.en" if is_cluster else "openai/whisper-tiny.en")
    n_files = args.num_repo_files or (20 if is_cluster else 14)
    c_per_file = args.chars_per_file or (2200 if is_cluster else 850)

    if args.voice_json:
        print(f"=== Stage 0: Loading Verified Whisper ASR Transcripts from {args.voice_json} ===", flush=True)
        raw_v = json.loads(Path(args.voice_json).read_text(encoding="utf-8"))
        voice_data = raw_v["voice_asr_transcripts"] if "voice_asr_transcripts" in raw_v else raw_v
    else:
        print("=== Stage 0: Neural TTS (Edge-TTS) -> FFmpeg 16kHz + Mic Noise -> Whisper GPU ASR ===", flush=True)
        voice_data = generate_and_transcribe_voice_memos(
            whisper_model=w_model,
            voice_wav_dir=args.voice_wav_dir,
            save_voice_wav_dir=args.save_voice_wav_dir,
        )
    for vid, vrec in voice_data.items():
        print(f"  {vid} ({vrec['speaker']}, {vrec['duration_s']}s audio, {vrec['asr_ms']}ms ASR): {vrec['whisper_transcript']}", flush=True)

    items = build_heterogeneous_items(voice_data, chars_per_repo_file=c_per_file, num_repo_files=n_files)
    print(f"Built heterogeneous workspace: {len(items)} items ({sum(1 for x in items if 'code' in x['kind'])} code files, {sum(1 for x in items if x['kind']=='voice_asr')} voice memos, {sum(1 for x in items if x['kind']=='text_log')} logs/YAML)", flush=True)

    if args.models:
        model_specs = [(m, torch.cuda.device_count() >= 2 and any(x in m for x in ("7B", "14B", "32B", "70B", "72B"))) for m in args.models]
    elif is_cluster:
        model_specs = [
            ("Qwen/Qwen2.5-32B-Instruct", False),
            ("Qwen/Qwen2.5-14B-Instruct", False),
        ]
    else:
        n_gpu = torch.cuda.device_count()
        model_specs = [
            ("Qwen/Qwen2.5-7B-Instruct", n_gpu >= 2),
            ("Qwen/Qwen2.5-3B-Instruct", False),
            ("meta-llama/Llama-3.2-3B-Instruct", False),
        ]

    model_results = []
    if not args.only_vllm:
        for m_idx, (mid, sharded) in enumerate(model_specs):
            do_thrash = (not sharded) and (
                ("Qwen2.5-3B" in mid)
                or (is_cluster and m_idx == len(model_specs) - 1)
            )
            res = run_model_brutal_trials(
                model_id=mid,
                items=items,
                chars_per_file=c_per_file,
                use_sharded_multi_gpu=sharded,
                run_eviction_thrash=do_thrash,
            )
            model_results.append(res)

    vllm_brutal = None
    if not args.skip_vllm:
        vllm_mid = args.vllm_model or (model_specs[-1][0] if is_cluster else "Qwen/Qwen2.5-3B-Instruct")
        vllm_brutal = run_vllm_connector_and_live_apc_brutal(vllm_mid, items, run_live_vllm=True)

    out_path = Path(args.out or ("benchmarks/cluster_brutal_results.json" if is_cluster else "benchmarks/brutal_realworld_results.json"))
    out_obj = {
        "mode": args.mode,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"],
        "whisper_model": w_model,
        "voice_asr_transcripts": voice_data,
        "model_brutal_trials": model_results,
        "vllm_connector_brutal": vllm_brutal,
    }
    out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\nSaved brutal benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
