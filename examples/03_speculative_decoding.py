#!/usr/bin/env python3
"""Example 03: Speculative Draft Verification Over Shared Read-Only DAG-KV Pools."""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from dag_kv import AutoDAGKVEngine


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
    engine = AutoDAGKVEngine.from_model(model, tokenizer, device=device, dtype=dtype, quantization="none")

    chunk = engine.prefill_canonical_chunk(
        "### FILE: config.yaml\nservice_name: dag-kv-router\nregion: us-west-2\nreplicas: 8\n"
    )
    table, doc_tokens = engine.assemble_prompt_dag([chunk], seq_id="spec_demo")

    suffix_ids = tokenizer.encode("\nThe service_name is ", add_special_tokens=False)
    logits = engine.append_and_prefill_tokens(table, suffix_ids, start_pos=len(doc_tokens))
    cur_pos = len(doc_tokens) + len(suffix_ids)

    first_tok = int(torch.argmax(logits, dim=-1).item())
    # Propose a 4-token draft (in practice produced by a tiny draft model or n-gram lookup)
    draft_ids = tokenizer.encode("-kv-router\n", add_special_tokens=False)[:4]

    accepted, bonus_logits, new_pos = engine.verify_draft_tokens(
        table=table,
        last_accepted_token=first_tok,
        draft_tokens=draft_ids,
        current_pos=cur_pos,
    )
    print("First token:", repr(tokenizer.decode([first_tok])))
    print("Proposed draft:", repr(tokenizer.decode(draft_ids)))
    print("Accepted + bonus tokens:", repr(tokenizer.decode(accepted)), f"| new_pos={new_pos}")
    engine.block_manager.free_sequence(table)


if __name__ == "__main__":
    main()
