"""Cluster-Scale Distributed Tier-4 KV Fabric for DAG-KV.

Enables multiple GPU worker nodes / serving replicas to share ONE order-invariant
canonical KV cache pool over the network with a frozen wire schema (`dagkv.v1`):
- `RemoteKVStore`: Abstract base class for remote KV backends
- `DAGKVCacheNodeServer`: Zero-dependency multi-threaded HTTP/1.1 shared cache node
  (`dag-kv cache-node --host 0.0.0.0 --port 9100 --cache-dir ... --max-disk-gb ...`)
- `SharedHTTPKVStore`: Production HTTP/1.1 client for `DAGKVCacheNodeServer`
- `RedisKVStore`: Redis / Valkey cluster backend (lazy `redis` dependency)
- `S3KVStore`: AWS S3 / MinIO / GCS-interoperable object storage backend (lazy `boto3`)
"""

from abc import ABC, abstractmethod
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request


WIRE_SCHEMA_VERSION = "1.0"


class RemoteKVStore(ABC):
    """Abstract interface for cluster-wide shared canonical KV storage."""

    @abstractmethod
    def has_chunk(self, chunk_id: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def put_chunk(self, chunk_id: str, payload: bytes, metadata: Dict[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_chunk(self, chunk_id: str) -> Optional[Tuple[bytes, Dict[str, Any]]]:
        raise NotImplementedError

    @abstractmethod
    def delete_chunk(self, chunk_id: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def list_chunks(self) -> List[str]:
        raise NotImplementedError

    def stats(self) -> Dict[str, Any]:
        return {"backend": self.__class__.__name__, "schema_version": WIRE_SCHEMA_VERSION}


class SharedHTTPKVStore(RemoteKVStore):
    """HTTP/1.1 client connecting a GPU worker node to a `DAGKVCacheNodeServer`."""

    def __init__(
        self,
        base_url: str,
        namespace: str = "default",
        api_key: Optional[str] = None,
        timeout: float = 15.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.namespace = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(namespace)) or "default"
        self.api_key = api_key
        self.timeout = float(timeout)
        self.hits = 0
        self.misses = 0
        self.puts = 0

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        hdrs = {"User-Agent": "dag-kv-cluster-client/1.0"}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def _chunk_url(self, chunk_id: str) -> str:
        safe_cid = urllib.parse.quote(chunk_id, safe="")
        return f"{self.base_url}/v1/kv/{self.namespace}/{safe_cid}"

    def has_chunk(self, chunk_id: str) -> bool:
        req = urllib.request.Request(self._chunk_url(chunk_id), headers=self._headers(), method="HEAD")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.status == 200
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            raise
        except Exception:
            return False

    def put_chunk(self, chunk_id: str, payload: bytes, metadata: Dict[str, Any]) -> None:
        meta_out = dict(metadata)
        meta_out.setdefault("schema_version", WIRE_SCHEMA_VERSION)
        hdrs = self._headers({
            "Content-Type": "application/octet-stream",
            "X-DAGKV-Meta": json.dumps(meta_out, separators=(",", ":")),
        })
        req = urllib.request.Request(self._chunk_url(chunk_id), data=payload, headers=hdrs, method="PUT")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            if resp.status not in (200, 201, 204):
                raise RuntimeError(f"Cache node PUT failed with HTTP {resp.status}")
        self.puts += 1

    def get_chunk(self, chunk_id: str) -> Optional[Tuple[bytes, Dict[str, Any]]]:
        req = urllib.request.Request(self._chunk_url(chunk_id), headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                if resp.status != 200:
                    self.misses += 1
                    return None
                payload = resp.read()
                raw_meta = resp.headers.get("X-DAGKV-Meta", "{}")
                meta = json.loads(raw_meta)
                self.hits += 1
                return payload, meta
        except urllib.error.HTTPError as e:
            if e.code == 404:
                self.misses += 1
                return None
            raise

    def delete_chunk(self, chunk_id: str) -> bool:
        req = urllib.request.Request(self._chunk_url(chunk_id), headers=self._headers(), method="DELETE")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.status in (200, 204)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            raise

    def list_chunks(self) -> List[str]:
        req = urllib.request.Request(
            f"{self.base_url}/v1/kv/{self.namespace}",
            headers=self._headers(),
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return list(data.get("chunks", []))

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": "SharedHTTPKVStore",
            "base_url": self.base_url,
            "namespace": self.namespace,
            "hits": self.hits,
            "misses": self.misses,
            "puts": self.puts,
            "schema_version": WIRE_SCHEMA_VERSION,
        }


class RedisKVStore(RemoteKVStore):
    """Redis / Valkey distributed canonical KV store (requires optional `redis` package)."""

    def __init__(
        self,
        url: str = "redis://127.0.0.1:6379/0",
        namespace: str = "default",
        prefix: str = "dagkv",
        ttl_seconds: Optional[int] = None,
        client: Optional[Any] = None,
    ):
        self.url = url
        self.namespace = namespace
        self.prefix = prefix
        self.ttl_seconds = ttl_seconds
        if client is not None:
            self._client = client
        else:
            import redis  # type: ignore[import-not-found]
            self._client = redis.Redis.from_url(url)

    def _blob_key(self, chunk_id: str) -> str:
        return f"{self.prefix}:{self.namespace}:{chunk_id}:blob"

    def _meta_key(self, chunk_id: str) -> str:
        return f"{self.prefix}:{self.namespace}:{chunk_id}:meta"

    def _index_key(self) -> str:
        return f"{self.prefix}:{self.namespace}:__index__"

    def has_chunk(self, chunk_id: str) -> bool:
        return bool(self._client.exists(self._blob_key(chunk_id)))

    def put_chunk(self, chunk_id: str, payload: bytes, metadata: Dict[str, Any]) -> None:
        meta_out = dict(metadata)
        meta_out.setdefault("schema_version", WIRE_SCHEMA_VERSION)
        meta_bytes = json.dumps(meta_out, separators=(",", ":")).encode("utf-8")
        pipe = self._client.pipeline()
        if self.ttl_seconds:
            pipe.setex(self._blob_key(chunk_id), self.ttl_seconds, payload)
            pipe.setex(self._meta_key(chunk_id), self.ttl_seconds, meta_bytes)
        else:
            pipe.set(self._blob_key(chunk_id), payload)
            pipe.set(self._meta_key(chunk_id), meta_bytes)
        pipe.sadd(self._index_key(), chunk_id)
        pipe.execute()

    def get_chunk(self, chunk_id: str) -> Optional[Tuple[bytes, Dict[str, Any]]]:
        pipe = self._client.pipeline()
        pipe.get(self._blob_key(chunk_id))
        pipe.get(self._meta_key(chunk_id))
        blob, meta_raw = pipe.execute()
        if blob is None:
            return None
        meta = json.loads(meta_raw.decode("utf-8")) if meta_raw else {}
        return bytes(blob), meta

    def delete_chunk(self, chunk_id: str) -> bool:
        pipe = self._client.pipeline()
        pipe.delete(self._blob_key(chunk_id), self._meta_key(chunk_id))
        pipe.srem(self._index_key(), chunk_id)
        deleted, _ = pipe.execute()
        return bool(deleted)

    def list_chunks(self) -> List[str]:
        members = self._client.smembers(self._index_key()) or set()
        return sorted(m.decode("utf-8") if isinstance(m, bytes) else str(m) for m in members)


class S3KVStore(RemoteKVStore):
    """AWS S3 / MinIO / GCS-interoperable object storage backend (requires optional `boto3`)."""

    def __init__(
        self,
        bucket: str,
        namespace: str = "default",
        prefix: str = "dagkv",
        endpoint_url: Optional[str] = None,
        client: Optional[Any] = None,
    ):
        self.bucket = bucket
        self.namespace = namespace
        self.prefix = prefix.strip("/")
        if client is not None:
            self._s3 = client
        else:
            import boto3  # type: ignore[import-not-found]
            self._s3 = boto3.client("s3", endpoint_url=endpoint_url)

    def _blob_key(self, chunk_id: str) -> str:
        return f"{self.prefix}/{self.namespace}/{chunk_id}.safetensors"

    def _meta_key(self, chunk_id: str) -> str:
        return f"{self.prefix}/{self.namespace}/{chunk_id}.meta.json"

    def has_chunk(self, chunk_id: str) -> bool:
        try:
            self._s3.head_object(Bucket=self.bucket, Key=self._blob_key(chunk_id))
            return True
        except Exception:
            return False

    def put_chunk(self, chunk_id: str, payload: bytes, metadata: Dict[str, Any]) -> None:
        meta_out = dict(metadata)
        meta_out.setdefault("schema_version", WIRE_SCHEMA_VERSION)
        self._s3.put_object(Bucket=self.bucket, Key=self._blob_key(chunk_id), Body=payload)
        self._s3.put_object(
            Bucket=self.bucket,
            Key=self._meta_key(chunk_id),
            Body=json.dumps(meta_out, separators=(",", ":")).encode("utf-8"),
            ContentType="application/json",
        )

    def get_chunk(self, chunk_id: str) -> Optional[Tuple[bytes, Dict[str, Any]]]:
        try:
            obj = self._s3.get_object(Bucket=self.bucket, Key=self._blob_key(chunk_id))
            payload = obj["Body"].read()
        except Exception:
            return None
        meta: Dict[str, Any] = {}
        try:
            mobj = self._s3.get_object(Bucket=self.bucket, Key=self._meta_key(chunk_id))
            meta = json.loads(mobj["Body"].read().decode("utf-8"))
        except Exception:
            pass
        return payload, meta

    def delete_chunk(self, chunk_id: str) -> bool:
        existed = self.has_chunk(chunk_id)
        try:
            self._s3.delete_object(Bucket=self.bucket, Key=self._blob_key(chunk_id))
            self._s3.delete_object(Bucket=self.bucket, Key=self._meta_key(chunk_id))
        except Exception:
            return False
        return existed

    def list_chunks(self) -> List[str]:
        pfx = f"{self.prefix}/{self.namespace}/"
        resp = self._s3.list_objects_v2(Bucket=self.bucket, Prefix=pfx)
        out = []
        for item in resp.get("Contents", []):
            key = item["Key"]
            if key.endswith(".safetensors"):
                out.append(key[len(pfx) : -len(".safetensors")])
        return sorted(out)


class _CacheNodeState:
    """Thread-safe NVMe-backed storage state for `DAGKVCacheNodeServer`."""

    def __init__(self, root_dir: str, max_disk_bytes: Optional[int] = None, api_key: Optional[str] = None):
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_disk_bytes = max_disk_bytes
        self.api_key = api_key
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.puts = 0

    def _paths(self, ns: str, cid: str) -> Tuple[Path, Path]:
        safe_ns = "".join(c if c.isalnum() or c in "-_." else "_" for c in ns) or "default"
        safe_cid = "".join(c if c.isalnum() or c in "-_." else "_" for c in cid)
        ns_dir = self.root / safe_ns
        ns_dir.mkdir(parents=True, exist_ok=True)
        return ns_dir / f"{safe_cid}.safetensors", ns_dir / f"{safe_cid}.meta.json"

    def _enforce_quota_unlocked(self) -> None:
        if self.max_disk_bytes is None:
            return
        entries: List[Tuple[float, Path, Path, int]] = []
        total = 0
        for st_file in self.root.rglob("*.safetensors"):
            try:
                st = st_file.stat()
                mf = st_file.with_suffix(".meta.json")
                sz = st.st_size + (mf.stat().st_size if mf.exists() else 0)
                total += sz
                entries.append((st.st_mtime, st_file, mf, sz))
            except OSError:
                continue
        if total <= self.max_disk_bytes:
            return
        entries.sort(key=lambda x: x[0])
        for _, sf, mf, sz in entries:
            if total <= self.max_disk_bytes:
                break
            sf.unlink(missing_ok=True)
            mf.unlink(missing_ok=True)
            total -= sz

    def put(self, ns: str, cid: str, payload: bytes, meta: Dict[str, Any]) -> None:
        with self._lock:
            sf, mf = self._paths(ns, cid)
            tmp_sf = sf.with_suffix(".safetensors.tmp")
            tmp_mf = mf.with_suffix(".meta.json.tmp")
            tmp_sf.write_bytes(payload)
            tmp_mf.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp_sf, sf)
            os.replace(tmp_mf, mf)
            self.puts += 1
            self._enforce_quota_unlocked()

    def get(self, ns: str, cid: str) -> Optional[Tuple[bytes, Dict[str, Any]]]:
        with self._lock:
            sf, mf = self._paths(ns, cid)
            if not sf.exists():
                self.misses += 1
                return None
            os.utime(sf, None)
            payload = sf.read_bytes()
            meta = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
            self.hits += 1
            return payload, meta

    def exists(self, ns: str, cid: str) -> bool:
        sf, _ = self._paths(ns, cid)
        return sf.exists()

    def delete(self, ns: str, cid: str) -> bool:
        with self._lock:
            sf, mf = self._paths(ns, cid)
            existed = sf.exists()
            sf.unlink(missing_ok=True)
            mf.unlink(missing_ok=True)
            return existed

    def list_ns(self, ns: str) -> List[str]:
        safe_ns = "".join(c if c.isalnum() or c in "-_." else "_" for c in ns) or "default"
        ns_dir = self.root / safe_ns
        if not ns_dir.exists():
            return []
        return sorted(p.stem for p in ns_dir.glob("*.safetensors"))

    def stats(self) -> Dict[str, Any]:
        files = list(self.root.rglob("*.safetensors"))
        total_bytes = sum(f.stat().st_size for f in files if f.exists())
        return {
            "status": "ok",
            "schema_version": WIRE_SCHEMA_VERSION,
            "chunks": len(files),
            "bytes_stored": total_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "puts": self.puts,
        }


class DAGKVCacheNodeServer:
    """Standalone Multi-Node Shared Canonical KV Cache Daemon (`dag-kv cache-node`)."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 9100,
        cache_dir: str = "/tmp/dag_kv_cluster_node",
        max_disk_bytes: Optional[int] = None,
        api_key: Optional[str] = None,
    ):
        self.host = host
        self.port = int(port)
        self.state = _CacheNodeState(cache_dir, max_disk_bytes=max_disk_bytes, api_key=api_key)
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def _build_handler(self):
        state = self.state

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def _check_auth(self) -> bool:
                if not state.api_key:
                    return True
                return self.headers.get("Authorization") == f"Bearer {state.api_key}"

            def _parse_kv_path(self) -> Tuple[Optional[str], Optional[str]]:
                parts = [p for p in self.path.split("?", 1)[0].split("/") if p]
                if len(parts) >= 3 and parts[0] == "v1" and parts[1] == "kv":
                    ns = urllib.parse.unquote(parts[2])
                    cid = urllib.parse.unquote(parts[3]) if len(parts) >= 4 else None
                    return ns, cid
                return None, None

            def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_HEAD(self):
                if not self._check_auth():
                    self.send_response(401)
                    self.end_headers()
                    return
                ns, cid = self._parse_kv_path()
                if ns and cid and state.exists(ns, cid):
                    self.send_response(200)
                else:
                    self.send_response(404)
                self.end_headers()

            def do_GET(self):
                if self.path.startswith("/health"):
                    self._send_json(200, {"status": "ok"})
                    return
                if not self._check_auth():
                    self._send_json(401, {"error": "unauthorized"})
                    return
                if self.path.startswith("/v1/stats"):
                    self._send_json(200, state.stats())
                    return
                ns, cid = self._parse_kv_path()
                if ns and cid:
                    res = state.get(ns, cid)
                    if res is None:
                        self._send_json(404, {"error": "not_found"})
                        return
                    payload, meta = res
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("X-DAGKV-Meta", json.dumps(meta, separators=(",", ":")))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if ns and cid is None:
                    self._send_json(200, {"namespace": ns, "chunks": state.list_ns(ns)})
                    return
                self._send_json(404, {"error": "unknown_route"})

            def do_PUT(self):
                if not self._check_auth():
                    self._send_json(401, {"error": "unauthorized"})
                    return
                ns, cid = self._parse_kv_path()
                if not (ns and cid):
                    self._send_json(400, {"error": "missing_namespace_or_chunk_id"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                payload = self.rfile.read(length)
                meta = json.loads(self.headers.get("X-DAGKV-Meta", "{}"))
                state.put(ns, cid, payload, meta)
                self._send_json(201, {"stored": cid, "bytes": len(payload)})

            def do_DELETE(self):
                if not self._check_auth():
                    self._send_json(401, {"error": "unauthorized"})
                    return
                ns, cid = self._parse_kv_path()
                if not (ns and cid):
                    self._send_json(400, {"error": "missing_namespace_or_chunk_id"})
                    return
                deleted = state.delete(ns, cid)
                self._send_json(200 if deleted else 404, {"deleted": deleted})

        return _Handler

    def start_background(self) -> Tuple[str, int]:
        """Starts the cache node in a background daemon thread (returns `(host, bound_port)`)."""
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._build_handler())
        bound_port = int(self._httpd.server_address[1])
        self.port = bound_port
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.host, bound_port

    def serve_forever(self) -> None:
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._build_handler())
        self.port = int(self._httpd.server_address[1])
        try:
            self._httpd.serve_forever()
        finally:
            self._httpd.server_close()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
