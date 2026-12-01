"""Structured Document & RAG Chunkers for DAG-KV."""

import re
from typing import List


class MarkdownChunker:
    """Splits Markdown documents along heading boundaries without breaking fenced code blocks."""

    def __init__(self, min_chars: int = 250, max_chars: int = 4096):
        self.min_chars = min_chars
        self.max_chars = max_chars

    def chunk(self, text: str) -> List[str]:
        lines = text.splitlines(keepends=True)
        if not lines:
            return []

        raw_sections: List[str] = []
        buf: List[str] = []
        in_fence = False

        for line in lines:
            stripped = line.lstrip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                in_fence = not in_fence
            if not in_fence and re.match(r"^#{1,4}\s+", stripped) and buf:
                sec = "".join(buf)
                if sec.strip():
                    raw_sections.append(sec)
                buf = [line]
            else:
                buf.append(line)

        if buf:
            sec = "".join(buf)
            if sec.strip():
                raw_sections.append(sec)

        merged: List[str] = []
        cur = ""
        for sec in raw_sections:
            if len(cur) + len(sec) > self.max_chars and cur:
                merged.append(cur)
                cur = sec
            else:
                cur += sec
                if len(cur) >= self.min_chars:
                    merged.append(cur)
                    cur = ""
        if cur:
            if merged and len(merged[-1]) + len(cur) <= self.max_chars:
                merged[-1] += cur
            else:
                merged.append(cur)
        return merged


class SlidingDocumentChunker:
    """Paragraph-aware document chunker for unstructured RAG corpora."""

    def __init__(self, target_chars: int = 1200, max_chars: int = 2400):
        self.target_chars = target_chars
        self.max_chars = max_chars

    def chunk(self, text: str) -> List[str]:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if not paragraphs:
            return []
        chunks: List[str] = []
        cur = ""
        for para in paragraphs:
            candidate = f"{cur}\n\n{para}" if cur else para
            if len(candidate) > self.max_chars and cur:
                chunks.append(cur + "\n\n")
                cur = para
            else:
                cur = candidate
                if len(cur) >= self.target_chars:
                    chunks.append(cur + "\n\n")
                    cur = ""
        if cur:
            chunks.append(cur + "\n\n")
        return chunks
