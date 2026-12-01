"""LangChain Ecosystem Integration for DAG-KV.

Provides zero-bloat LangChain-compatible document caching and LCEL-style runnable
wrappers that preserve 100% KV cache reuse even when retrievers return documents
in dynamically re-ranked orders. Works cleanly with or without `langchain-core`
installed via duck-typing on `.page_content` / `.metadata`.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from dag_kv.core.sink_canonicalizer import CanonicalChunk


def _extract_doc_text_and_meta(doc: Any) -> Tuple[str, Dict[str, Any]]:
    if isinstance(doc, str):
        return doc, {}
    if hasattr(doc, "page_content"):
        meta = dict(getattr(doc, "metadata", None) or {})
        return str(doc.page_content), meta
    if isinstance(doc, dict) and "page_content" in doc:
        return str(doc["page_content"]), dict(doc.get("metadata") or {})
    return str(doc), {}


class DAGKVDocumentCache:
    """Caches LangChain `Document` objects as position-decoupled canonical KV chunks."""

    def __init__(
        self,
        engine: Any,
        doc_template: str = "### DOCUMENT ({source})\n{content}\n",
    ):
        self.engine = engine
        self.doc_template = doc_template
        self.hits = 0
        self.misses = 0

    def _format_doc(self, doc: Any) -> Tuple[str, Dict[str, Any]]:
        content, meta = _extract_doc_text_and_meta(doc)
        source = meta.get("source") or meta.get("id") or "doc"
        if "{content}" in self.doc_template:
            formatted = self.doc_template.format(source=source, content=content)
        else:
            formatted = content
        return formatted, meta

    def prefill_documents(self, documents: Sequence[Any]) -> List[CanonicalChunk]:
        """Prefills or reuses canonical KV chunks for a sequence of LangChain Documents."""
        chunks: List[CanonicalChunk] = []
        cache_dict = getattr(self.engine, "_chunk_cache", {})
        for doc in documents:
            text, meta = self._format_doc(doc)
            before = len(cache_dict)
            chunk = self.engine.prefill_canonical_chunk(text, metadata=meta)
            if len(cache_dict) == before and chunk.chunk_id in cache_dict:
                self.hits += 1
            else:
                self.misses += 1
            chunks.append(chunk)
        return chunks

    def invalidate_document(self, doc: Any) -> bool:
        """Evicts a stale document from the canonical pool."""
        text, _ = self._format_doc(doc)
        toks = self.engine.tokenizer.encode(text, add_special_tokens=False)
        cid = self.engine.canonicalizer.compute_chunk_hash(toks)
        return bool(self.engine.block_manager.invalidate_chunk(cid))

    def answer(
        self,
        documents: Sequence[Any],
        question: str,
        prompt_template: str = "\nQuestion: {question}\nAnswer:",
        max_new_tokens: int = 64,
        temperature: float = 0.0,
    ) -> str:
        """Answers a question over dynamically ordered LangChain documents with 100% KV reuse."""
        chunks = self.prefill_documents(documents)
        suffix = prompt_template.format(question=question)
        _, text = self.engine.generate(
            chunks=chunks,
            prompt_suffix=suffix,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        return text

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0


class DAGKVLangChainRunnable:
    """LCEL-compatible Runnable (`invoke` / `batch`) for LangChain RAG pipelines.

    Example:
        ```python
        chain = DAGKVLangChainRunnable(engine)
        answer = chain.invoke({"documents": retrieved_docs, "question": "What DB is used?"})
        ```
    """

    def __init__(
        self,
        engine: Any,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        prompt_template: str = "\nQuestion: {question}\nAnswer:",
    ):
        self.cache = DAGKVDocumentCache(engine)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.prompt_template = prompt_template

    def invoke(self, inputs: Dict[str, Any], config: Optional[Dict[str, Any]] = None) -> str:
        docs = inputs.get("documents") or inputs.get("context") or []
        question = inputs.get("question") or inputs.get("input") or ""
        return self.cache.answer(
            documents=docs,
            question=str(question),
            prompt_template=self.prompt_template,
            max_new_tokens=int(inputs.get("max_new_tokens", self.max_new_tokens)),
            temperature=float(inputs.get("temperature", self.temperature)),
        )

    def batch(self, inputs_list: Sequence[Dict[str, Any]], config: Optional[Dict[str, Any]] = None) -> List[str]:
        return [self.invoke(item, config=config) for item in inputs_list]
