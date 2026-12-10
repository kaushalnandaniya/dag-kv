# Ecosystem Integrations

## Frontier Hybrid Linear + Sparse Attention (`Qwen4-35B-A3B`)

`AutoDAGKVEngine.from_model()` and `DAGKVModelWrapper` automatically route hybrid Gated-DeltaNet + QSA MoE models to `HybridDeltaNetDAGKVEngine`:

```python
from dag_kv import AutoDAGKVEngine

engine = AutoDAGKVEngine.from_model(qwen4_model, qwen4_tokenizer, enable_conflict_replay=True)
chunk_a = engine.prefill_canonical_chunk(file_a_text)
chunk_b = engine.prefill_canonical_chunk(file_b_text)
_, answer = engine.generate([chunk_b, chunk_a], prompt_suffix="\nQuestion: ...\nAnswer:")
```

## Zero-Fork vLLM Plugin (`vllm.general_plugins`)

Installing `dag-kv` automatically registers the `vllm.general_plugins` entry point (`dag_kv.integrations.vllm_plugin:register`). When vLLM boots and runs `vllm.plugins.load_general_plugins()`, `DAGKVvLLMConnector` / `DAGKVConnector` (subclassing `KVConnectorBase_V1` on vLLM `0.8+`/`0.34.0` with full 7-method lifecycle, RFC `#42082` `4D [B, KVH, BS, 2*D]` KV layout support, GPU canonical segment RoPE `R(-src)`/`R(+dst)` alignment, and `KVConnectorBase` on vLLM `0.6.x`) and `DAGKVvLLMAttentionBackend` (`vllm.v1.attention.backend.AttentionBackend`) are auto-registered and live GPU-verified on NVIDIA H200 (`vllm 0.34.0`: `6.08×–18.00×` live E2E TTFT speedup on `Qwen2.5-14B` `4K–16K` permuted multi-doc prompts):

```bash
pip install dag-kv
vllm serve Qwen/Qwen2.5-3B-Instruct \
  --kv-transfer-config '{"kv_connector":"DAGKVConnector","kv_role":"kv_both"}'
```

Programmatic vLLM building blocks (including Selective CoW Bridge Repair `enable_bridge_repair=True`) are also exposed directly:
```python
from dag_kv.integrations.vllm import (
    DAGKVvLLMBlockManagerPlugin,
    DAGKVvLLMAttentionAdapter,
    DAGKVvLLMKVConnector,
)
from dag_kv import DAGKVvLLMConnector

connector = DAGKVvLLMConnector(
    vllm_config=cfg,
    role=role,
    enable_bridge_repair=True,  # lifts permuted 0/3 EM -> 3/3 EM via ~3.9% CoW token updates
)
```

## Zero-Fork SGLang RadixAttention & HiCache Adapter

Reuse permuted MHA (`MHATokenToKVPool`) or DeepSeek MLA (`MLATokenToKVPool`) segments at `100%` hit rate without forking SGLang:

```python
from dag_kv import DAGKVSGLangRadixAdapter, DAGKVSGLangHiCacheStorage

adapter = DAGKVSGLangRadixAdapter.from_model_config(model_config, head_dim=128)
hicache = DAGKVSGLangHiCacheStorage(adapter)
hicache.put_segment(doc_token_ids, kv_pool=sglang_pool, token_slots=src_slots)
match = hicache.get_permuted_segment(doc_token_ids, dst_pool=sglang_pool, dst_slots=dst_slots, dst_offset=dst_offset)
```

## Multi-GPU `128K–256K+` Ring / Context-Parallel Adjoint Attention

```python
from dag_kv import ContextParallelAdjointEngine

cp = ContextParallelAdjointEngine.from_model_config(model_config, shard_devices=["cuda:0", "cuda:1"], quant_mode="k8v4")
out = cp.forward_layer_attention(layer_idx=0, q=q, shard_states=shards, block_tables=tables, block_deltas=deltas, seq_lens=seq_lens)
```

## LangChain

```python
from dag_kv.integrations.langchain import DAGKVLangChainRunnable

chain = DAGKVLangChainRunnable(engine, max_new_tokens=64)
answer = chain.invoke({"documents": retrieved_docs, "question": "Summarize the auth flow."})
```

## LlamaIndex

```python
from dag_kv.integrations.llamaindex import DAGKVResponseSynthesizer

synth = DAGKVResponseSynthesizer(engine)
res = synth.synthesize("What port does Postgres use?", reranked_nodes)
print(res["response"], f"cache_hit_rate={res['cache_hit_rate']:.0%}")
```

## Model Context Protocol (MCP) for Coding Agents

Connect Claude Code, Cursor, or Cline directly to DAG-KV over stdio:

```bash
dag-kv mcp --model Qwen/Qwen2.5-3B-Instruct --quantization k8v4
```

Exposed MCP tools:
- `dagkv_prefill_chunk`
- `dagkv_sync_file_ast`
- `dagkv_invalidate_chunk`
- `dagkv_cache_stats`
- `dagkv_query_dag`
