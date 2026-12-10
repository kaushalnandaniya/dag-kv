"""DAG-KV Command Line Interface (CLI).

Commands:
- `dag-kv info`: Inspects hardware topology, VRAM, and recommended configuration.
- `dag-kv serve`: Launches unified OpenAI-compatible async HTTP/SSE server.
"""

import argparse
import asyncio
import torch

from dag_kv.devices.device_manager import get_device_manager


def cmd_info(args):
    """Outputs hardware probe results and optimal topology recommendations."""
    mgr = get_device_manager()
    print("=" * 60)
    print(" DAG-KV Hardware Abstraction Layer (HAL) Report")
    print("=" * 60)
    print(f"CUDA Available:       {torch.cuda.is_available()}")
    print(f"CUDA Device Count:    {mgr.cuda_device_count}")
    print(f"Apple Silicon MPS:    {mgr.has_mps}")
    print(f"Triton JIT Available: {mgr._has_triton}")
    print(f"Primary Compute Dev:  {mgr.primary_device}")
    print("-" * 60)
    print("Discovered Devices:")
    for idx, d in enumerate(mgr.devices):
        cc_str = f"sm_{d.compute_capability[0]}{d.compute_capability[1]}" if d.compute_capability else "N/A"
        print(f" [{idx}] {d.device_type.upper():<4} | {d.name:<32} | Total: {d.total_memory_gb:.2f} GB | Free: {d.free_memory_gb:.2f} GB | CC: {cc_str}")

    print("-" * 60)
    auto_config = mgr.auto_detect_topology()
    print("Recommended Topology:")
    print(f" Mode:         {auto_config.topology.value}")
    print(f" Compute Dev:  {auto_config.device}")
    print(f" KV Device:    {auto_config.kv_device}")
    print(f" Dtype:        {auto_config.dtype}")
    print(f" Block Size:   {auto_config.block_size}")
    print("=" * 60)


def cmd_serve(args):
    """Launches the unified OpenAI-compatible DAG-KV HTTP/SSE server."""
    from dag_kv.models import AutoDAGKVEngine
    from dag_kv.persistence import DiskKVCache
    from dag_kv.serving import AsyncServer, ContinuousBatchingScheduler

    use_persist = getattr(args, "persist", False) or getattr(args, "cache_dir", None) is not None
    max_disk_bytes = int(args.max_disk_gb * (1024 ** 3)) if getattr(args, "max_disk_gb", None) else None

    target_dev = None if args.device == "auto" else args.device
    print(f"Starting DAG-KV Server on {args.host}:{args.port}")
    print(
        f"Model: {args.model} | Device: {args.device} | Sharded: {args.sharded} | "
        f"Quant: {args.quantization} | Bridge: {args.bridge_strategy} ({args.bridge_top_k*100:.1f}%) | "
        f"Max Batch: {args.batch_size}"
    )

    engine = AutoDAGKVEngine.from_pretrained(
        args.model,
        device=target_dev,
        quantization=args.quantization,
        max_num_blocks=args.max_blocks,
        block_size=args.block_size,
        bridge_top_k=args.bridge_top_k,
        bridge_strategy=args.bridge_strategy,
        sharded=args.sharded,
    )

    if getattr(args, "cuda_graphs", False) and hasattr(engine, "enable_cuda_graph_decode"):
        cg_batches = tuple(sorted({1, min(4, args.batch_size)}))
        cg_cap = min(args.max_blocks, 512)
        print(f"Capturing CUDA Graphs for batch sizes {cg_batches} (max_blocks_cap={cg_cap})...")
        engine.enable_cuda_graph_decode(batch_sizes=cg_batches, max_blocks_cap=cg_cap)

    use_remote = any(getattr(args, k, None) for k in ("remote_cache_url", "redis_url", "s3_bucket"))
    if use_persist or use_remote:
        from dag_kv.persistence.remote_store import RedisKVStore, S3KVStore, SharedHTTPKVStore
        ns = engine.get_model_namespace() if hasattr(engine, "get_model_namespace") else "default"
        remote_store = None
        if getattr(args, "remote_cache_url", None):
            remote_store = SharedHTTPKVStore(base_url=args.remote_cache_url, namespace=ns)
        elif getattr(args, "redis_url", None):
            remote_store = RedisKVStore(url=args.redis_url, namespace=ns)
        elif getattr(args, "s3_bucket", None):
            remote_store = S3KVStore(bucket=args.s3_bucket, namespace=ns)
        disk_store = DiskKVCache(
            cache_dir=args.cache_dir,
            namespace=ns,
            max_disk_bytes=max_disk_bytes,
            remote_store=remote_store,
            lazy_spill=True,
        )
        if hasattr(engine, "block_manager") and engine.block_manager is not None:
            engine.block_manager.disk_store = disk_store

    if not getattr(args, "continuous_batching", True):
        from dag_kv.server import DAGKVService, create_http_server
        service = DAGKVService(model_name=args.model, engine=engine)
        httpd = create_http_server(service, host=args.host, port=args.port)
        print(f"DAG-KV Sync HTTP Server listening on http://{args.host}:{args.port}")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server...")
            httpd.shutdown()
        return

    scheduler = ContinuousBatchingScheduler(engine=engine, max_batch_size=args.batch_size)
    server = AsyncServer(scheduler=scheduler, host=args.host, port=args.port, model_id=args.model)

    async def _run():
        await server.start()
        print(f"DAG-KV Continuous Batching Server listening on http://{args.host}:{args.port}")
        try:
            while True:
                await asyncio.sleep(3600)
        except (asyncio.CancelledError, KeyboardInterrupt):
            pass
        finally:
            await server.stop()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        print("\nShutting down server...")


def cmd_cache_node(args):
    """Launches a standalone shared cluster canonical KV cache node daemon."""
    from dag_kv.persistence.remote_store import DAGKVCacheNodeServer

    max_bytes = int(args.max_disk_gb * (1024 ** 3)) if args.max_disk_gb else None
    srv = DAGKVCacheNodeServer(
        host=args.host,
        port=args.port,
        cache_dir=args.cache_dir,
        max_disk_bytes=max_bytes,
        api_key=args.api_key,
    )
    print(f"DAG-KV Cluster Cache Node listening on http://{args.host}:{args.port} (dir={args.cache_dir})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down cache node...")


def cmd_mcp(args):
    """Launches the Model Context Protocol (MCP) JSON-RPC stdio server."""
    import sys
    from dag_kv import __version__
    from dag_kv.integrations.mcp_server import DAGKVMCPServer
    from dag_kv.models import AutoDAGKVEngine

    target_dev = None if args.device == "auto" else args.device
    print(f"[dag-kv mcp] Loading {args.model} on {args.device} (quant={args.quantization})...", file=sys.stderr, flush=True)
    engine = AutoDAGKVEngine.from_pretrained(
        args.model,
        device=target_dev,
        quantization=args.quantization,
        max_num_blocks=args.max_blocks,
        block_size=args.block_size,
        bridge_top_k=args.bridge_top_k,
        bridge_strategy=args.bridge_strategy,
        sharded=args.sharded,
    )
    server = DAGKVMCPServer(engine=engine, server_version=__version__)
    print("[dag-kv mcp] Ready on stdio.", file=sys.stderr, flush=True)
    server.serve_stdio()


def main():
    parser = argparse.ArgumentParser(prog="dag-kv", description="DAG-KV Position-Decoupled KV Cache Inference Engine")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("info", help="Display hardware topology and device discovery")

    p_serve = subparsers.add_parser("serve", help="Run OpenAI-compatible HTTP/SSE inference server")
    p_serve.add_argument("--host", type=str, default="0.0.0.0", help="Host interface to bind")
    p_serve.add_argument("--port", type=int, default=8000, help="Port to bind")
    p_serve.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct", help="HuggingFace model ID")
    p_serve.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cuda:0', 'mps', 'cpu')")
    p_serve.add_argument("--sharded", action="store_true", default=False, help="Enable multi-GPU pipeline sharding")
    p_serve.add_argument(
        "--quantization", type=str, default="none",
        choices=["none", "fp8", "int8", "k8v4", "int4"],
        help="KV cache quantization mode",
    )
    p_serve.add_argument("--max-blocks", type=int, default=2048, help="Maximum physical blocks in KV pool")
    p_serve.add_argument("--block-size", type=int, default=16, help="Tokens per physical block (8, 16, 32, 64)")
    p_serve.add_argument(
        "--bridge-strategy",
        type=str,
        default="submodular",
        choices=["submodular", "lse_hybrid", "greedy", "adaptive"],
        help="Bridge token selection strategy ('submodular'/'lse_hybrid', 'greedy', 'adaptive')",
    )
    p_serve.add_argument("--bridge-top-k", type=float, default=0.04, help="Bridge repair fraction (default 0.04 for submodular NMS)")
    p_serve.add_argument("--continuous-batching", action="store_true", default=True, help="Enable async continuous batching scheduler")
    p_serve.add_argument("--no-continuous-batching", dest="continuous_batching", action="store_false", help="Use synchronous ThreadingHTTPServer")
    p_serve.add_argument("--batch-size", type=int, default=16, help="Max batch size for continuous batching")
    p_serve.add_argument("--cache-dir", "--disk-cache", dest="cache_dir", type=str, default=None, help="NVMe persistent cache directory")
    p_serve.add_argument("--persist", action="store_true", default=False, help="Enable disk KV persistence")
    p_serve.add_argument("--max-disk-gb", type=float, default=None, help="Maximum NVMe disk cache quota in GiB")
    p_serve.add_argument("--remote-cache-url", type=str, default=None, help="Cluster cache node URL (e.g. http://cache-node:9100)")
    p_serve.add_argument("--redis-url", type=str, default=None, help="Redis/Valkey URL for distributed Tier-4 KV fabric")
    p_serve.add_argument("--s3-bucket", type=str, default=None, help="S3/MinIO bucket for distributed Tier-4 KV fabric")
    p_serve.add_argument("--cuda-graphs", action="store_true", default=False, help="Capture CUDA Graphs for low-latency GPU decode")

    p_node = subparsers.add_parser("cache-node", help="Run shared multi-node cluster KV cache daemon")
    p_node.add_argument("--host", type=str, default="0.0.0.0")
    p_node.add_argument("--port", type=int, default=9100)
    p_node.add_argument("--cache-dir", type=str, default="/tmp/dag_kv_cluster_node")
    p_node.add_argument("--max-disk-gb", type=float, default=32.0)
    p_node.add_argument("--api-key", type=str, default=None, help="Optional Bearer token for cluster auth")

    p_mcp = subparsers.add_parser("mcp", help="Run Model Context Protocol (MCP) JSON-RPC stdio server")
    p_mcp.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct", help="HuggingFace model ID")
    p_mcp.add_argument("--device", type=str, default="auto", help="Compute device")
    p_mcp.add_argument("--sharded", action="store_true", default=False, help="Enable multi-GPU pipeline sharding")
    p_mcp.add_argument("--quantization", type=str, default="k8v4", choices=["none", "fp8", "int8", "k8v4", "int4"])
    p_mcp.add_argument("--max-blocks", type=int, default=2048)
    p_mcp.add_argument("--block-size", type=int, default=16)
    p_mcp.add_argument(
        "--bridge-strategy",
        type=str,
        default="submodular",
        choices=["submodular", "lse_hybrid", "greedy", "adaptive"],
    )
    p_mcp.add_argument("--bridge-top-k", type=float, default=0.04)

    args = parser.parse_args()

    if args.command == "info" or args.command is None:
        cmd_info(args)
    elif args.command == "serve":
        cmd_serve(args)
    elif args.command == "cache-node":
        cmd_cache_node(args)
    elif args.command == "mcp":
        cmd_mcp(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
