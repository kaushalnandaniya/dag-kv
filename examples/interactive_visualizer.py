#!/usr/bin/env python3
"""Zero-Dependency Interactive Web Visualizer for DAG-KV.

Launch locally:
    python examples/interactive_visualizer.py --port 8765

Drag/reorder document chunks in your browser to compare:
- Standard Prefix Cache (vLLM APC / Radix) hit rate collapsing to 0% on reorder
- DAG-KV staying at 100% zero-copy hit rate via Query-Side Adjoint RoPE R(-Delta_b)
- Live Layer-1 LSE perturbation scores (alpha_i) and 1D NMS Submodular Bridge selection
"""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import torch
from dag_kv.core.lse_probe import LSEProbe

DOCS = [
    {"id": "auth.py", "tokens": 64, "preview": "RS256 JWT verifier & KMS key rotation"},
    {"id": "db.py", "tokens": 72, "preview": "PostgreSQL 16 pool & migration hooks"},
    {"id": "cache.py", "tokens": 56, "preview": "Redis cluster rate-limiter & TTL policies"},
    {"id": "router.py", "tokens": 68, "preview": "OpenAI SSE streaming & CoW cancellation"},
]
BASELINE_ORDER = [d["id"] for d in DOCS]

# Pre-build deterministic synthetic Layer-1 Q/K tensors for instant zero-GPU interactive probing
torch.manual_seed(42)
_PROBE = LSEProbe(top_k_percent=0.08, strategy="submodular")
_DOC_TENSORS = {}
for d in DOCS:
    L = d["tokens"]
    q = torch.randn(4, L, 32)
    k = torch.randn(4, L, 32)
    mask = torch.triu(torch.full((L, L), float("-inf")), diagonal=1).unsqueeze(0)
    scores = torch.matmul(q, k.transpose(-1, -2)) / (32 ** 0.5)
    lse = torch.logsumexp(scores + mask, dim=-1)
    _DOC_TENSORS[d["id"]] = (q, k, lse)


def _evaluate_order(order: list) -> dict:
    doc_map = {d["id"]: d for d in DOCS}
    valid = [doc_map[i] for i in order if i in doc_map]
    total_tokens = sum(d["tokens"] for d in valid)

    # Compute Standard Prefix Cache hit tokens (longest matching prefix from index 0)
    prefix_hit_tokens = 0
    for idx, d in enumerate(valid):
        if idx < len(BASELINE_ORDER) and d["id"] == BASELINE_ORDER[idx]:
            prefix_hit_tokens += d["tokens"]
        else:
            break

    # Compute exact DAG-KV RoPE deltas and real LSEProbe submodular bridge selection
    chunks_out = []
    cur_pos = 4  # after 4-token canonical sink
    prior_ks = []
    prior_segs = []
    prior_off = 0
    total_repaired = 0

    for idx, d in enumerate(valid):
        delta = cur_pos - 4
        q_t, k_t, lse_t = _DOC_TENSORS[d["id"]]
        alphas = [0.0] * d["tokens"]
        bridge_idx = []
        if prior_ks:
            k_prior = torch.cat(prior_ks, dim=1)
            segs = [(s, e, cur_pos - p_start) for (s, e, p_start) in prior_segs]
            sel = _PROBE.probe_and_select(
                q_probe=q_t, k_prior=k_prior, lse_local=lse_t,
                chunk_global_offset=cur_pos, scale=1.0 / (32 ** 0.5),
                prior_segments=segs,
            )
            alphas = [round(float(x), 3) for x in sel.alpha_scores.tolist()]
            bridge_idx = sel.bridge_indices.tolist()
            total_repaired += len(bridge_idx)

        chunks_out.append({
            "id": d["id"],
            "tokens": d["tokens"],
            "preview": d["preview"],
            "global_start": cur_pos,
            "rope_delta": delta,
            "prefix_hit": idx < len(BASELINE_ORDER) and d["id"] == BASELINE_ORDER[idx] and (idx == 0 or chunks_out[idx - 1]["prefix_hit"]),
            "alphas": alphas,
            "bridge_indices": bridge_idx,
        })
        prior_ks.append(k_t)
        prior_segs.append((prior_off, prior_off + d["tokens"], cur_pos))
        prior_off += d["tokens"]
        cur_pos += d["tokens"]

    return {
        "total_tokens": total_tokens,
        "prefix_hit_pct": round(100.0 * prefix_hit_tokens / max(1, total_tokens), 1),
        "dag_hit_pct": 100.0,
        "repaired_tokens": total_repaired,
        "repaired_pct": round(100.0 * total_repaired / max(1, total_tokens), 1),
        "chunks": chunks_out,
    }


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>DAG-KV Interactive Visualizer</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
  .wrap { max-width: 980px; margin: 0 auto; }
  h1 { color: #f8fafc; margin-bottom: 4px; }
  .sub { color: #94a3b8; margin-bottom: 20px; }
  .controls { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 20px; }
  button { background: #1d4ed8; color: #fff; border: none; border-radius: 8px; padding: 8px 14px; cursor: pointer; font-weight: 600; }
  button.sec { background: #334155; }
  .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 20px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }
  .metric-val { font-size: 28px; font-weight: 700; margin-top: 4px; }
  .red { color: #f87171; } .green { color: #34d399; } .amber { color: #fbbf24; }
  .chunk { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; margin-bottom: 12px; }
  .chunk-hdr { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
  .badge { padding: 3px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; margin-left: 6px; }
  .b-green { background: #064e3b; color: #34d399; }
  .b-red { background: #7f1d1d; color: #fca5a5; }
  .b-blue { background: #1e3a8a; color: #93c5fd; }
  .heat { display: flex; gap: 2px; height: 28px; align-items: flex-end; }
  .bar { flex: 1; border-radius: 2px 2px 0 0; min-height: 2px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>DAG-KV Interactive Visualizer</h1>
  <div class="sub">Reorder chunks to see Standard Prefix Caching collapse while DAG-KV keeps 100% zero-copy KV reuse via R(-&Delta;<sub>b</sub>) and repairs only sparse LSE bridge tokens.</div>
  <div class="controls">
    <button onclick="setOrder(['auth.py','db.py','cache.py','router.py'])">Original Order</button>
    <button onclick="setOrder(['router.py','auth.py','db.py','cache.py'])">Permute: Move router.py First</button>
    <button onclick="setOrder(['cache.py','router.py','db.py','auth.py'])">Reverse / Shuffle</button>
    <button class="sec" onclick="shuffle()">Random Permutation</button>
  </div>
  <div class="metrics">
    <div class="card"><div>Standard Prefix Cache Hit</div><div id="m-prefix" class="metric-val red">-</div></div>
    <div class="card"><div>DAG-KV Zero-Copy Hit</div><div id="m-dag" class="metric-val green">100.0%</div></div>
    <div class="card"><div>Bridge Tokens Repaired (CoW)</div><div id="m-bridge" class="metric-val amber">-</div></div>
  </div>
  <div id="chunks"></div>
</div>
<script>
let currentOrder = ['auth.py','db.py','cache.py','router.py'];
async function setOrder(ord) {
  currentOrder = ord;
  const r = await fetch('/api/eval', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({order:ord})});
  const d = await r.json();
  document.getElementById('m-prefix').textContent = d.prefix_hit_pct + '%';
  document.getElementById('m-prefix').className = 'metric-val ' + (d.prefix_hit_pct < 50 ? 'red' : 'green');
  document.getElementById('m-dag').textContent = d.dag_hit_pct + '%';
  document.getElementById('m-bridge').textContent = d.repaired_tokens + ' (' + d.repaired_pct + '%)';
  const host = document.getElementById('chunks');
  host.innerHTML = '';
  d.chunks.forEach((c, idx) => {
    const bset = new Set(c.bridge_indices);
    const bars = c.alphas.map((a, i) => {
      const h = Math.max(8, Math.round(a * 100));
      const col = bset.has(i) ? '#fbbf24' : '#3b82f6';
      return `<div class="bar" title="tok ${i}: alpha=${a}" style="height:${h}%;background:${col}"></div>`;
    }).join('');
    host.innerHTML += `
      <div class="chunk">
        <div class="chunk-hdr">
          <div><b>#${idx+1} ${c.id}</b> <span style="color:#94a3b8;font-size:13px">(${c.tokens} tok — ${c.preview})</span></div>
          <div>
            <span class="badge ${c.prefix_hit ? 'b-green' : 'b-red'}">Prefix: ${c.prefix_hit ? 'HIT' : 'MISS'}</span>
            <span class="badge b-green">DAG-KV: HIT</span>
            <span class="badge b-blue">R(-&Delta;=${-c.rope_delta})</span>
          </div>
        </div>
        <div style="font-size:12px;color:#94a3b8;margin-bottom:4px">Layer-1 LSE &alpha;<sub>i</sub> perturbation (gold = ${c.bridge_indices.length} submodular bridge tokens repaired into CoW shadow blocks):</div>
        <div class="heat">${bars}</div>
      </div>`;
  });
}
function shuffle() {
  const a = [...currentOrder];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  setOrder(a);
}
setOrder(currentOrder);
</script>
</body>
</html>
"""


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode("utf-8"))

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        res = _evaluate_order(body.get("order", BASELINE_ORDER))
        out = json.dumps(res).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    srv = HTTPServer((args.host, args.port), _Handler)
    print(f"DAG-KV Interactive Visualizer running at http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
