# Quickstart

## Installation

```bash
pip install dag-kv
dag-kv info        # Verify GPU / Apple Silicon / CPU & Triton kernels
```

## 3-Line Permuted RAG Example

`DAGKVModelWrapper.from_pretrained` automatically routes to CUDA (`BF16` on Ampere/Hopper/Blackwell `sm_80+`, `FP16` on Turing `sm_75`), MPS, or CPU and selects the optimal engine adapter:

```python
from dag_kv import DAGKVModelWrapper

dag = DAGKVModelWrapper.from_pretrained("Qwen/Qwen2.5-3B-Instruct", quantization="k8v4")

# Enable CUDA Graphs for 2.17x faster B=1 decode (optional on CUDA)
dag.engine.enable_cuda_graph_decode(batch_sizes=(1,), max_blocks_cap=256)

chunk_a = dag.prefill_chunk("### FILE: auth.py\nRS256 JWT tokens signed by kms-prod-09.\n")
chunk_b = dag.prefill_chunk("### FILE: db.py\nPostgreSQL 16 on pg-primary.internal:5432.\n")

# Reorder arbitrarily with 100% KV reuse:
print(dag.generate([chunk_b, chunk_a], prompt_suffix="\nQuestion: What DB port is used?\nAnswer:"))
```

## Frontier Hybrid MoE (`Qwen4-35B-A3B`)

`AutoDAGKVEngine.from_model` automatically detects hybrid Gated-DeltaNet + QSA sparse-attention models and dispatches `HybridDeltaNetDAGKVEngine`:

```python
import torch
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration
from dag_kv import AutoDAGKVEngine

model_id = "Qwen/Qwen4-35B-A3B-FP8"
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = Qwen4MoeForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda:0").eval()

engine = AutoDAGKVEngine.from_model(model, tok, enable_conflict_replay=True)
c1 = engine.prefill_canonical_chunk("Service A config: port 6140, retries 2.")
c2 = engine.prefill_canonical_chunk("Override: move port from 6140 to 9743 and retries from 2 to 5.")
_, answer = engine.generate([c2, c1], prompt_suffix="\nQuestion: Active port and retries?\nAnswer:")
print(answer)
```

## Live IDE AST-Delta Caching

```python
from dag_kv import ASTDeltaCache

ast_cache = ASTDeltaCache(auto_invalidate_stale=True)
chunks_v1, st1 = ast_cache.sync_file("service.py", source_v1, dag.engine)
chunks_v2, st2 = ast_cache.sync_file("service.py", source_v2, dag.engine)
print(f"Reused {st2.reused_nodes}/{st2.total_nodes} AST nodes ({st2.token_reuse_pct:.1f}% tokens)")
```
