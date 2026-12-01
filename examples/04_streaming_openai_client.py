#!/usr/bin/env python3
"""Example 04: Streaming OpenAI-Compatible Client for `dag-kv serve`.

Start server first:
    dag-kv serve --model Qwen/Qwen2.5-3B-Instruct --quantization k8v4 --port 8000
"""

import argparse
import json
import urllib.request


def _post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    # 1. Pre-warm canonical chunks via `/v1/cache/prefill`
    prefill = _post_json(
        f"{args.base_url}/v1/cache/prefill",
        {
            "chunks": [
                "### FILE: api.py\ndef get_health(): return {'status': 'ok', 'port': 8080}\n",
                "### FILE: metrics.py\nPROMETHEUS_PATH = '/metrics'\n",
            ]
        },
    )
    print("Pre-warmed chunks:", prefill)

    # 2. Stream a completion over reordered `dag_chunks` via SSE
    req = urllib.request.Request(
        f"{args.base_url}/v1/chat/completions",
        data=json.dumps(
            {
                "model": "dag-kv",
                "dag_chunks": [
                    "### FILE: metrics.py\nPROMETHEUS_PATH = '/metrics'\n",
                    "### FILE: api.py\ndef get_health(): return {'status': 'ok', 'port': 8080}\n",
                ],
                "messages": [{"role": "user", "content": "What port does get_health return?"}],
                "max_tokens": 32,
                "temperature": 0.0,
                "stream": True,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    print("Streaming response: ", end="", flush=True)
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                evt = json.loads(line[6:])
                delta = evt["choices"][0]["delta"].get("content", "")
                print(delta, end="", flush=True)
    print("\n")

    # 3. Inspect live Prometheus metrics
    with urllib.request.urlopen(f"{args.base_url}/metrics", timeout=10) as resp:
        metrics_txt = resp.read().decode("utf-8")
        print("--- Prometheus /metrics snippet ---")
        print("\n".join(metrics_txt.splitlines()[:12]))


if __name__ == "__main__":
    main()
