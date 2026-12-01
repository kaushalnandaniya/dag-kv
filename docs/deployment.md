# Deployment & Telemetry

## CLI Production Server

```bash
dag-kv serve \
  --host 0.0.0.0 --port 8000 \
  --model Qwen/Qwen2.5-7B-Instruct --sharded \
  --quantization k8v4 \
  --bridge-strategy submodular --bridge-top-k 0.04 \
  --cuda-graphs \
  --disk-cache /var/cache/dag_kv --max-disk-gb 32
```

### HTTP Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/v1/chat/completions` | `POST` | OpenAI-compatible chat completion + SSE streaming (`dag_chunks`, `documents`, `### FILE:`, `top_p`, `top_k`, `repetition_penalty`, `stop`) |
| `/v1/models` | `GET` | Loaded model discovery |
| `/v1/cache/prefill` | `POST` | Pre-warm canonical chunks or sync AST-delta files |
| `/v1/cache/invalidate` | `POST` | Evict stale canonical chunks by `chunk_id` |
| `/metrics` | `GET` | Prometheus text exposition telemetry |
| `/health` | `GET` | Readiness probe |

## One-Command Docker Compose + Prometheus + Grafana

```bash
cd deploy
docker compose up -d
```

Import `deploy/grafana_dashboard.json` into Grafana (`http://localhost:3000`, default login `admin / dagkv`) to monitor canonical hit rate, TTFT, TPOT, active decode batch size, free KV blocks, and LRU evictions in real time.
