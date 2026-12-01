"""LlamaIndex Ecosystem Integration for DAG-KV.

Provides `DAGKVNodeCache` and `DAGKVResponseSynthesizer` supporting LlamaIndex
`NodeWithScore`, `TextNode`, and `BaseNode` objects with 100% order-invariant
KV reuse across rerankers (Cohere, BGE, ColBERT, reciprocal rank fusion).
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

from dag_kv.core.sink_canonicalizer import CanonicalChunk


def _extract_node_content(node: Any) -> Tuple[str, Dict[str, Any]]:
    if isinstance(node, str):
        return node, {}
    # LlamaIndex NodeWithScore wraps `.node`
    inner = getattr(node, "node", node)
    meta = dict(getattr(inner, "metadata", None) or {})
    if hasattr(node, "score") and getattr(node, "score") is not None:
        meta["retrieval_score"] = float(node.score)
    if hasattr(inner, "node_id"):
        meta["node_id"] = str(inner.node_id)
    if hasattr(inner, "get_content") and callable(inner.get_content):
        return str(inner.get_content()), meta
    if hasattr(inner, "text"):
        return str(inner.text), meta
    return str(inner), meta


class DAGKVNodeCache:
    """Caches LlamaIndex retrieved nodes as position-decoupled canonical KV chunks."""

    def __init__(
        self,
        engine: Any,
        node_template: str = "### PASSAGE ({node_id})\n{content}\n",
    ):
        self.engine = engine
        self.node_template = node_template
        self.hits = 0
        self.misses = 0

    def _format_node(self, node: Any) -> Tuple[str, Dict[str, Any]]:
        content, meta = _extract_node_content(node)
        nid = meta.get("node_id") or meta.get("file_name") or "node"
        text = self.node_template.format(node_id=nid, content=content) if "{content}" in self.node_template else content
        return text, meta

    def prefill_nodes(self, nodes: Sequence[Any]) -> List[CanonicalChunk]:
        """Prefills or reuses canonical KV chunks for retrieved LlamaIndex nodes."""
        chunks: List[CanonicalChunk] = []
        cache_dict = getattr(self.engine, "_chunk_cache", {})
        for node in nodes:
            text, meta = self._format_node(node)
            before = len(cache_dict)
            chunk = self.engine.prefill_canonical_chunk(text, metadata=meta)
            if len(cache_dict) == before and chunk.chunk_id in cache_dict:
                self.hits += 1
            else:
                self.misses += 1
            chunks.append(chunk)
        return chunks

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0


class DAGKVResponseSynthesizer:
    """Drop-in LlamaIndex-style response synthesizer powered by DAG-KV."""

    def __init__(
        self,
        engine: Any,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        qa_template: str = "\nQuery: {query_str}\nAnswer:",
    ):
        self.node_cache = DAGKVNodeCache(engine)
        self.engine = engine
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.qa_template = qa_template

    def synthesize(
        self,
        query: Any,
        nodes: Sequence[Any],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Synthesizes an answer over arbitrarily reranked LlamaIndex nodes."""
        query_str = getattr(query, "query_str", str(query))
        chunks = self.node_cache.prefill_nodes(nodes)
        suffix = self.qa_template.format(query_str=query_str)
        gen_tokens, text = self.engine.generate(
            chunks=chunks,
            prompt_suffix=suffix,
            max_new_tokens=max_new_tokens if max_new_tokens is not None else self.max_new_tokens,
            temperature=temperature if temperature is not None else self.temperature,
        )
        return {
            "response": text,
            "num_tokens": len(gen_tokens),
            "source_nodes": list(nodes),
            "cache_hit_rate": self.node_cache.hit_rate,
        }
