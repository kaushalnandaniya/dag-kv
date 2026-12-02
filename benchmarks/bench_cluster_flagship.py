#!/usr/bin/env python3
"""Flagship Accelerator Kernel Benchmarks (Hopper H200 / Blackwell RTX PRO 6000).

Kernel-level measurements on modern high-VRAM GPUs (sm_90 / sm_120):
  1. Native FP8 E4M3 Tensor Core GQA-SplitKV prefill & FP8 decode parity.
  2. 36-layer GQA-SplitKV adjoint prefill latency from 2K -> 64K context across
     FP16, INT8, K8V4 and native FP8 KV pools.
  3. DeepSeek-V3 absorbed MLA adjoint decode scaling (4K -> 64K) vs. PyTorch.

End-to-end real-weight numbers (vLLM APC head-to-head, speculative decoding,
batched prefill, CUDA graphs) come from `bench_vs_vllm_apc.py` and
`bench_v061_suite.py`, which are run unchanged on the same hardware.
"""

import argparse
import json
from pathlib import Path
import time

import torch

# Guard against PyTorch 2.12+cu130 cuDNN SDPA frontend crash on non-standard shapes
if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)

from dag_kv.kernels.dispatch import adjoint_prefill_attention
from dag_kv.kernels.pytorch_fallbacks import (
    pytorch_adjoint_paged_attention,
    pytorch_sparse_bridge_attention,
)
from dag_kv.kernels.triton_adjoint_paged_attn import triton_adjoint_paged_attention_int8
from dag_kv.kernels.triton_adjoint_prefill import _supports_native_fp8
from dag_kv.kernels.triton_mla_adjoint_attn import triton_adjoint_mla_paged_attention
from dag_kv.models.deepseek_engine import adjoint_mla_paged_attention

ROOT = Path(__file__).resolve().parent.parent


def _bench_cuda_ms(fn, warmup: int = 4, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def bench_native_fp8_and_long_context(dev: torch.device) -> dict:
    """Native FP8 parity + 2K..64K 36-layer GQA-SplitKV prefill scaling."""
    fp8_hw = _supports_native_fp8(dev)
    res = {"native_fp8_hardware": fp8_hw, "parity": {}, "gqa_prefill_36l_ms": {}}

    # 1. Exact Native FP8 parity check
    if fp8_hw:
        torch.manual_seed(0)
        B, H, M, H_kv, D, BS = 1, 16, 64, 2, 128, 16
        nb = 32
        q = torch.randn(B, H, M, D, device=dev, dtype=torch.float16) * 0.5
        kr = torch.randn(nb, H_kv, BS, D, device=dev, dtype=torch.float16) * 0.5
        vr = torch.randn(nb, H_kv, BS, D, device=dev, dtype=torch.float16) * 0.5
        ks = kr.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 448.0
        vs = vr.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 448.0
        k8 = (kr.float() / ks).clamp(-448, 448).to(torch.float8_e4m3fn)
        v8 = (vr.float() / vs).clamp(-448, 448).to(torch.float8_e4m3fn)
        bt = torch.arange(nb, device=dev, dtype=torch.int32).unsqueeze(0)
        ot = torch.zeros_like(bt)
        ot[:, 8:] = 17
        qp = torch.arange(448, 448 + M, device=dev, dtype=torch.int32).unsqueeze(0)
        bst = (torch.arange(nb, device=dev, dtype=torch.int32) * BS).unsqueeze(0)
        vlt = torch.full((1, nb), BS, device=dev, dtype=torch.int32)

        o_tri = adjoint_prefill_attention(
            q=q, q_positions=qp, k_pool=k8, v_pool=v8,
            block_tables=bt, offset_tables=ot, block_start_tables=bst, valid_lens_tables=vlt,
            k_scales=ks.squeeze(-1).half(), v_scales=vs.squeeze(-1).half(), base=1000000.0,
        )
        kd, vd = (k8.float() * ks).half(), (v8.float() * vs).half()
        o_ref = pytorch_sparse_bridge_attention(
            q_bridge=q, bridge_positions=qp, k_pool=kd, v_pool=vd,
            block_tables=bt, offset_tables=ot, block_start_tables=bst, valid_lens_tables=vlt,
            base=1000000.0,
        )
        q_dec = q[:, :, -1:, :].contiguous()
        sl = torch.tensor([512], device=dev, dtype=torch.int32)
        d_tri = triton_adjoint_paged_attention_int8(
            q=q_dec, k_pool=k8, v_pool=v8,
            k_scales=ks.squeeze(-1).half(), v_scales=vs.squeeze(-1).half(),
            block_tables=bt, offset_tables=ot, seq_lens=sl,
            block_start_tables=bst, valid_lens_tables=vlt, base=1000000.0,
        )
        d_ref = pytorch_adjoint_paged_attention(
            q=q_dec, k_pool=kd, v_pool=vd,
            block_tables=bt, offset_tables=ot, seq_lens=sl,
            block_start_tables=bst, valid_lens_tables=vlt, base=1000000.0,
        )
        res["parity"] = {
            "fp8_prefill_max_diff": round((o_tri.float() - o_ref.float()).abs().max().item(), 6),
            "fp8_decode_max_diff": round((d_tri.float() - d_ref.float()).abs().max().item(), 6),
        }

    # 2. Long-context 2K -> 64K GQA-SplitKV prefill scaling (36L Qwen2.5-3B head dims)
    H, H_kv, D, BS = 16, 2, 128, 16
    modes = ["fp16", "int8", "k8v4"] + (["fp8"] if fp8_hw else [])
    for ctx_len in (2048, 4096, 8192, 16384, 32768, 65536):
        n_blk = ctx_len // BS
        bt = torch.arange(n_blk, device=dev, dtype=torch.int32).unsqueeze(0)
        ot = torch.zeros_like(bt)
        ot[:, n_blk // 2 :] = 32
        bst = (torch.arange(n_blk, device=dev, dtype=torch.int32) * BS).unsqueeze(0)
        vlt = torch.full((1, n_blk), BS, device=dev, dtype=torch.int32)
        row = {}
        for mode in modes:
            if mode == "fp16":
                kp = torch.randn(n_blk, H_kv, BS, D, device=dev, dtype=torch.float16) * 0.25
                vp = torch.randn(n_blk, H_kv, BS, D, device=dev, dtype=torch.float16) * 0.25
                ks = vs = None
            elif mode == "fp8":
                kp = (torch.randn(n_blk, H_kv, BS, D, device=dev, dtype=torch.float16) * 4.0).clamp(-448, 448).to(torch.float8_e4m3fn)
                vp = (torch.randn(n_blk, H_kv, BS, D, device=dev, dtype=torch.float16) * 4.0).clamp(-448, 448).to(torch.float8_e4m3fn)
                ks = torch.full((n_blk, H_kv, BS, 1), 0.05, device=dev, dtype=torch.float16)
                vs = torch.full((n_blk, H_kv, BS, 1), 0.05, device=dev, dtype=torch.float16)
            elif mode == "int8":
                kp = torch.randint(-127, 127, (n_blk, H_kv, BS, D), device=dev, dtype=torch.int8)
                vp = torch.randint(-127, 127, (n_blk, H_kv, BS, D), device=dev, dtype=torch.int8)
                ks = torch.full((n_blk, H_kv, BS, 1), 0.05, device=dev, dtype=torch.float16)
                vs = torch.full((n_blk, H_kv, BS, 1), 0.05, device=dev, dtype=torch.float16)
            else:
                kp = torch.randint(-127, 127, (n_blk, H_kv, BS, D), device=dev, dtype=torch.int8)
                vp = torch.randint(0, 255, (n_blk, H_kv, BS, D // 2), device=dev, dtype=torch.uint8)
                ks = torch.full((n_blk, H_kv, BS, 1), 0.05, device=dev, dtype=torch.float16)
                vs = torch.full((n_blk, H_kv, BS, D // 32), 0.05, device=dev, dtype=torch.float16)

            q32 = torch.randn(1, H, 32, D, device=dev, dtype=torch.float16)
            p32 = torch.arange(ctx_len - 32, ctx_len, device=dev, dtype=torch.int32).unsqueeze(0)
            ms32 = _bench_cuda_ms(lambda: adjoint_prefill_attention(
                q=q32, q_positions=p32, k_pool=kp, v_pool=vp,
                block_tables=bt, offset_tables=ot, block_start_tables=bst, valid_lens_tables=vlt,
                k_scales=ks, v_scales=vs, base=1000000.0,
            ))
            q128 = torch.randn(1, H, 128, D, device=dev, dtype=torch.float16)
            p128 = torch.arange(ctx_len - 128, ctx_len, device=dev, dtype=torch.int32).unsqueeze(0)
            ms128 = _bench_cuda_ms(lambda: adjoint_prefill_attention(
                q=q128, q_positions=p128, k_pool=kp, v_pool=vp,
                block_tables=bt, offset_tables=ot, block_start_tables=bst, valid_lens_tables=vlt,
                k_scales=ks, v_scales=vs, base=1000000.0,
            ))
            row[mode] = {
                "q32_36l_ms": round(ms32 * 36, 2),
                "q128_36l_ms": round(ms128 * 36, 2),
            }
            del kp, vp, ks, vs
        res["gqa_prefill_36l_ms"][str(ctx_len)] = row
        print(f"  [GQA-SplitKV ctx={ctx_len}] {row}", flush=True)
    return res


def bench_deepseek_mla_scaling(dev: torch.device) -> dict:
    """DeepSeek-V3 Absorbed MLA Adjoint Decode (d_c=512, d_r=64, H=16, H_kv=1) 4K..64K."""
    out = {}
    H, H_kv, d_c, d_r, BS = 16, 1, 512, 64, 16
    for ctx_len in (4096, 16384, 32768, 65536):
        n_blk = ctx_len // BS
        qn = torch.randn(1, H, 1, d_c, device=dev, dtype=torch.float16) * 0.2
        qr = torch.randn(1, H, 1, d_r, device=dev, dtype=torch.float16) * 0.2
        ckv = torch.randn(n_blk, H_kv, BS, d_c, device=dev, dtype=torch.float16) * 0.2
        kr = torch.randn(n_blk, H_kv, BS, d_r, device=dev, dtype=torch.float16) * 0.2
        bt = torch.arange(n_blk, device=dev, dtype=torch.int32).unsqueeze(0)
        ot = torch.zeros_like(bt)
        ot[:, n_blk // 2 :] = 64
        sl = torch.tensor([ctx_len], device=dev, dtype=torch.int32)
        bst = (torch.arange(n_blk, device=dev, dtype=torch.int32) * BS).unsqueeze(0)
        vlt = torch.full((1, n_blk), BS, device=dev, dtype=torch.int32)

        triton_ms = _bench_cuda_ms(lambda: triton_adjoint_mla_paged_attention(
            qn, qr, ckv, kr, ckv, bt, ot, sl, block_start_tables=bst, valid_lens_tables=vlt,
        ))
        entry = {"triton_mla_ms": round(triton_ms, 4)}
        if ctx_len <= 16384:
            # Verify parity and PyTorch baseline
            o_tri = triton_adjoint_mla_paged_attention(
                qn, qr, ckv, kr, ckv, bt, ot, sl, block_start_tables=bst, valid_lens_tables=vlt,
            )
            pt_ms = _bench_cuda_ms(lambda: adjoint_mla_paged_attention(
                qn, qr, ckv, kr, ckv, bt, ot, sl, block_start_tables=bst, valid_lens_tables=vlt,
                prefer_triton=False,
            ), warmup=2, iters=5)
            o_ref = adjoint_mla_paged_attention(
                qn, qr, ckv, kr, ckv, bt, ot, sl, block_start_tables=bst, valid_lens_tables=vlt,
                prefer_triton=False,
            )
            entry["pytorch_mla_ms"] = round(pt_ms, 2)
            entry["speedup_x"] = round(pt_ms / triton_ms, 1)
            entry["max_diff"] = round((o_tri.float() - o_ref.float()).abs().max().item(), 6)
        out[str(ctx_len)] = entry
        print(f"  [DeepSeek-V3 MLA ctx={ctx_len}] {entry}", flush=True)
        del qn, qr, ckv, kr
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    print(f"=== Flagship Benchmark on {gpu_name} (sm_{cc[0]}{cc[1]}, {vram_gb} GB) ===", flush=True)

    results = {
        "gpu": gpu_name,
        "compute_capability": f"sm_{cc[0]}{cc[1]}",
        "vram_gb": vram_gb,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    results["fp8_and_long_context"] = bench_native_fp8_and_long_context(dev)
    results["deepseek_mla_scaling"] = bench_deepseek_mla_scaling(dev)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved flagship results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
