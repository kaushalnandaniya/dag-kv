#!/usr/bin/env python3
"""Example 02: Live IDE AST-Delta Caching (Re-Prefill Only Modified Functions)."""

import argparse
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from dag_kv import ASTDeltaCache, AutoDAGKVEngine


SAMPLE_CODE = '''
import math

def compute_discount(price: float, tier: str) -> float:
    """Computes customer discount based on membership tier."""
    rates = {"bronze": 0.05, "silver": 0.10, "gold": 0.20}
    return price * (1.0 - rates.get(tier, 0.0))

def calculate_tax(subtotal: float, region: str) -> float:
    """Calculates regional sales tax."""
    tax_map = {"US-CA": 0.0825, "US-NY": 0.08875, "EU-DE": 0.19}
    return round(subtotal * tax_map.get(region, 0.0), 2)

def estimate_shipping(weight_kg: float, express: bool = False) -> float:
    """Estimates shipping cost in USD."""
    base = 4.99 + math.ceil(weight_kg) * 1.50
    return base * 2.0 if express else base

def format_invoice(order_id: str, total: float) -> str:
    """Formats a human-readable invoice summary."""
    return f"Order {order_id}: Total due ${total:.2f}"
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if device.startswith("cuda") and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(0)[0] >= 8
        else (torch.float16 if device.startswith("cuda") else torch.float32)
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dev_map = None if device == "cpu" else device
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map=dev_map)
    if device == "cpu":
        model = model.to("cpu")
    model = model.eval()
    engine = AutoDAGKVEngine.from_model(model, tokenizer, device=device, dtype=dtype, quantization="k8v4")

    delta_cache = ASTDeltaCache(auto_invalidate_stale=True)

    # Initial cold index of the file
    t0 = time.perf_counter()
    chunks_v1, st1 = delta_cache.sync_file("billing.py", SAMPLE_CODE, engine)
    cold_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Cold index: {st1.total_nodes} AST nodes in {cold_ms:.1f} ms")

    # Simulate an engineer editing ONLY `calculate_tax`
    edited_code = SAMPLE_CODE.replace('"EU-DE": 0.19', '"EU-DE": 0.21')
    t1 = time.perf_counter()
    chunks_v2, st2 = delta_cache.sync_file("billing.py", edited_code, engine)
    edit_ms = (time.perf_counter() - t1) * 1000.0

    print(
        f"Live IDE edit: reused {st2.reused_nodes}/{st2.total_nodes} nodes "
        f"({st2.token_reuse_pct:.1f}% tokens reused) in {edit_ms:.1f} ms "
        f"({cold_ms / max(0.1, edit_ms):.2f}x faster!)"
    )

    _, answer = engine.generate(
        chunks_v2,
        prompt_suffix="\nQuestion: What is the updated EU-DE tax rate in billing.py? Answer concisely.\nAnswer:",
        max_new_tokens=32,
    )
    clean_ans = answer.strip().splitlines()[0].strip() if answer.strip() else answer.strip()
    print(f"Model answer: {clean_ans}")


if __name__ == "__main__":
    main()
