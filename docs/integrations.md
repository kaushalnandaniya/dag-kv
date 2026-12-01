# Ecosystem Integrations

## vLLM (`KVConnector` & `AttentionAdapter`)

```python
from dag_kv.integrations.vllm import (
    DAGKVvLLMBlockManagerPlugin,
    DAGKVvLLMAttentionAdapter,
    DAGKVvLLMKVConnector,
)
```

- `DAGKVvLLMBlockManagerPlugin`: SHA256 canonical block registry with CoW reference tracking and RoPE delta mapping.
- `DAGKVvLLMAttentionAdapter`: Supports both DAG-KV `(B, KVH, BS, D)` and vLLM `(B, BS, KVH, D)` cache layouts.
- `DAGKVvLLMKVConnector`: vLLM v1 `KVConnectorBase_V1` lifecycle (`get_num_new_matched_tokens`, `update_state_after_alloc`, `start_load_kv`, `save_kv_layer`) backed by `DiskKVCache`.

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
