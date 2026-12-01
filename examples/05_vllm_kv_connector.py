#!/usr/bin/env python3
"""Example 05: vLLM BlockManager Plugin, KVConnector & Adjoint Attention Adapter."""

import tempfile
import torch
from dag_kv.integrations.vllm import (
    DAGKVvLLMAttentionAdapter,
    DAGKVvLLMBlockManagerPlugin,
    DAGKVvLLMKVConnector,
)
from dag_kv.persistence.disk_cache import DiskKVCache


def main():
    # 1. Content-SHA256 Block Registry + RoPE Delta Mapping
    plugin = DAGKVvLLMBlockManagerPlugin(block_size=16)
    toks_a = list(range(100, 132))
    toks_b = list(range(200, 232))
    hash_a = plugin.hash_tokens(toks_a)
    hash_b = plugin.hash_tokens(toks_b)

    plugin.register_chunk(hash_a, physical_block_ids=[1, 2], num_tokens=len(toks_a))
    plugin.register_chunk(hash_b, physical_block_ids=[3, 4], num_tokens=len(toks_b))

    # Assemble permuted order [B, A] with exact RoPE deltas
    mapping = plugin.assemble_sequence_mapping("req_01", [(hash_b, 32), (hash_a, 32)])
    bt, ot, bs, vl, sl = plugin.build_attention_tensors(["req_01"], device=torch.device("cpu"))
    print("Assembled vLLM blocks:", [(b.physical_block_id, b.delta) for b in mapping])
    print("Block table:", bt.tolist(), "| RoPE deltas:", ot.tolist(), "| Seq len:", sl.tolist())

    # 2. vLLM PagedAttention Adjoint Wrapper (supports vLLM's (num_blocks, block_size, kv_heads, D) layout)
    adapter = DAGKVvLLMAttentionAdapter(plugin=plugin, rope_base=10000.0)
    k_cache = torch.randn(8, 16, 2, 64)
    v_cache = torch.randn(8, 16, 2, 64)
    q = torch.randn(1, 4, 1, 64)
    out = adapter.forward_decode(q, k_cache, v_cache, seq_ids=["req_01"], num_kv_heads=2)
    print("Adjoint decode output shape:", tuple(out.shape))

    # 3. vLLM v1 KVConnector backed by DiskKVCache
    with tempfile.TemporaryDirectory() as tmpdir:
        store = DiskKVCache(cache_dir=tmpdir, namespace="demo_vllm_model")
        connector = DAGKVvLLMKVConnector(plugin=plugin, disk_cache=store, block_size=16)
        matched, hits = connector.get_num_new_matched_tokens([toks_b, toks_a])
        print(f"vLLM KVConnector matched {matched} tokens across reordered chunks: {hits}")

    plugin.release_sequence("req_01")


if __name__ == "__main__":
    main()
