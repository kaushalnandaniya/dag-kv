"""AST Function-Level & Multi-Language Symbol Delta Chunker for DAG-KV.

Promotes Improvement 3 (AST Function-Level Git-Diff Delta Caching) from
`benchmarks/bench_ast_delta_cache.py` into a production core module supporting:
- Exact Python AST splitting (`FunctionDef`, `AsyncFunctionDef`, `ClassDef`)
- Multi-language brace/declaration-aware splitting (TypeScript/JS, Rust, Go, C/C++, Java)
- Optional `tree-sitter` backend when installed
- `ASTDeltaCache` for live IDE / LSP incremental re-indexing (90%+ KV reuse on edits).
"""

import ast
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

from dag_kv.core.sink_canonicalizer import CanonicalChunk


_LANG_EXT_MAP = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".kt": "kotlin",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
}

_DECL_PATTERNS = {
    "typescript": re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|interface|type|enum|const\s+\w+\s*=\s*(?:async\s*)?\()"),
    "javascript": re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|const\s+\w+\s*=\s*(?:async\s*)?\()"),
    "rust": re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:fn|struct|enum|trait|impl|mod)\b"),
    "go": re.compile(r"^\s*(?:func|type)\b"),
    "java": re.compile(r"^\s*(?:public|private|protected|static|final|abstract|\s)*(?:class|interface|enum|record|[\w<>[\]]+\s+\w+\s*\()"),
    "kotlin": re.compile(r"^\s*(?:public|private|internal|override|suspend|data|\s)*(?:class|interface|object|fun)\b"),
    "c": re.compile(r"^[A-Za-z_][\w\s\*]+?\s+\**\w+\s*\([^;]*$"),
    "cpp": re.compile(r"^\s*(?:template\s*<[^>]*>\s*)?(?:class|struct|namespace|[\w:<>~]+\s+[\w:~]+\s*\()"),
    "csharp": re.compile(r"^\s*(?:public|private|protected|internal|static|async|virtual|override|\s)*(?:class|struct|interface|record|[\w<>[\]]+\s+\w+\s*\()"),
}


@dataclass
class DeltaSyncStats:
    """Telemetry returned by `ASTDeltaCache.sync_file`."""
    filepath: str
    total_nodes: int
    reused_nodes: int
    reindexed_nodes: int
    reused_tokens: int
    new_tokens: int
    invalidated_nodes: int

    @property
    def token_reuse_pct(self) -> float:
        total = self.reused_tokens + self.new_tokens
        return (self.reused_tokens / float(total) * 100.0) if total > 0 else 100.0


class ASTCodeChunker:
    """Splits source files into symbol-level canonical segments for O(1) edit reuse."""

    def __init__(self, min_chars: int = 350, max_chars: int = 4096, wrap_markdown: bool = True):
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.wrap_markdown = wrap_markdown

    @staticmethod
    def detect_language(filepath: str, language: Optional[str] = None) -> str:
        if language:
            return language.lower()
        ext = Path(filepath).suffix.lower()
        return _LANG_EXT_MAP.get(ext, "text")

    def _merge_small_segments(self, raw_segs: List[str]) -> List[str]:
        merged: List[str] = []
        buf = ""
        for seg in raw_segs:
            if len(buf) + len(seg) > self.max_chars and buf:
                merged.append(buf)
                buf = seg
            else:
                buf += seg
                if len(buf) >= self.min_chars:
                    merged.append(buf)
                    buf = ""
        if buf:
            if merged and len(merged[-1]) + len(buf) <= self.max_chars:
                merged[-1] += buf
            else:
                merged.append(buf)
        return merged

    def _split_python_ast(self, source: str) -> List[str]:
        lines = source.splitlines(keepends=True)
        if not lines:
            return []
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return self._split_by_lines(source)

        split_lines = {0}
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                split_lines.add(max(0, node.lineno - 1))
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        split_lines.add(max(0, item.lineno - 1))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                split_lines.add(max(0, node.lineno - 1))

        ordered = sorted(split_lines)
        ordered.append(len(lines))
        raw = [
            "".join(lines[ordered[i] : ordered[i + 1]])
            for i in range(len(ordered) - 1)
            if "".join(lines[ordered[i] : ordered[i + 1]]).strip()
        ]
        return self._merge_small_segments(raw)

    def _split_brace_language(self, source: str, lang: str) -> List[str]:
        lines = source.splitlines(keepends=True)
        if not lines:
            return []
        pat = _DECL_PATTERNS.get(lang)
        split_lines = {0}
        brace_depth = 0
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if brace_depth <= 1 and pat is not None and pat.match(line):
                split_lines.add(idx)
            # Track brace depth ignoring simple string/comment artifacts
            if not stripped.startswith("//") and not stripped.startswith("*"):
                brace_depth += line.count("{") - line.count("}")
                if brace_depth < 0:
                    brace_depth = 0

        ordered = sorted(split_lines)
        ordered.append(len(lines))
        raw = [
            "".join(lines[ordered[i] : ordered[i + 1]])
            for i in range(len(ordered) - 1)
            if "".join(lines[ordered[i] : ordered[i + 1]]).strip()
        ]
        return self._merge_small_segments(raw)

    def _split_by_lines(self, source: str) -> List[str]:
        lines = source.splitlines(keepends=True)
        if not lines:
            return []
        return self._merge_small_segments(lines)

    @staticmethod
    def has_treesitter() -> bool:
        """Returns True if an optional `tree-sitter` language pack is available."""
        for mod_name in ("tree_sitter_language_pack", "tree_sitter_languages"):
            try:
                __import__(mod_name)
                return True
            except ImportError:
                continue
        return False

    def _try_split_treesitter(self, source: str, lang: str) -> Optional[List[str]]:
        """Uses optional `tree-sitter` exact AST parsing when installed; returns None otherwise."""
        get_parser = None
        for mod_name in ("tree_sitter_language_pack", "tree_sitter_languages"):
            try:
                mod = __import__(mod_name)
                get_parser = getattr(mod, "get_parser", None)
                if callable(get_parser):
                    break
            except ImportError:
                continue
        if get_parser is None:
            return None

        ts_lang_alias = {"csharp": "c_sharp"}.get(lang, lang)
        try:
            parser = get_parser(ts_lang_alias)
            tree = parser.parse(source.encode("utf-8"))
        except Exception:
            return None

        lines = source.splitlines(keepends=True)
        if not lines:
            return []

        split_lines = {0}
        target_types = {
            "function_definition", "function_declaration", "function_item", "method_definition",
            "method_declaration", "class_definition", "class_declaration", "struct_item",
            "impl_item", "trait_item", "enum_item", "interface_declaration", "type_declaration",
            "export_statement", "namespace_definition",
        }
        for child in tree.root_node.children:
            if child.type in target_types:
                split_lines.add(max(0, child.start_point[0]))
            for sub in getattr(child, "children", []):
                if sub.type in target_types:
                    split_lines.add(max(0, sub.start_point[0]))

        if len(split_lines) <= 1:
            return None

        ordered = sorted(split_lines)
        ordered.append(len(lines))
        raw = [
            "".join(lines[ordered[i] : ordered[i + 1]])
            for i in range(len(ordered) - 1)
            if "".join(lines[ordered[i] : ordered[i + 1]]).strip()
        ]
        return self._merge_small_segments(raw)

    def chunk_source(
        self,
        filepath: str,
        source: str,
        language: Optional[str] = None,
    ) -> List[str]:
        """Splits `source` into AST/symbol-aligned canonical text chunks."""
        lang = self.detect_language(filepath, language=language)
        if lang == "python":
            segs = self._split_python_ast(source)
        else:
            ts_segs = self._try_split_treesitter(source, lang)
            if ts_segs is not None:
                segs = ts_segs
            elif lang in _DECL_PATTERNS:
                segs = self._split_brace_language(source, lang)
            else:
                segs = self._split_by_lines(source)

        if not segs:
            return []

        if self.wrap_markdown:
            fence = lang if lang != "text" else ""
            segs[0] = f"### FILE: {filepath}\n```{fence}\n" + segs[0]
            segs[-1] = segs[-1] + "\n```\n\n"
        return segs


class ASTDeltaCache:
    """Maintains function/symbol-granularity canonical KV chunks across live IDE file edits."""

    def __init__(self, chunker: Optional[ASTCodeChunker] = None, auto_invalidate_stale: bool = False):
        self.chunker = chunker or ASTCodeChunker()
        self.auto_invalidate_stale = auto_invalidate_stale
        # filepath -> list of (text_hash, CanonicalChunk)
        self._file_nodes: Dict[str, List[Tuple[str, CanonicalChunk]]] = {}
        # text_hash -> CanonicalChunk
        self._node_pool: Dict[str, CanonicalChunk] = {}

    @staticmethod
    def _hash_segment(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def sync_file(
        self,
        filepath: str,
        source: str,
        engine: Any,
        language: Optional[str] = None,
    ) -> Tuple[List[CanonicalChunk], DeltaSyncStats]:
        """Incrementally indexes or updates a file, prefilling ONLY modified AST nodes."""
        segments = self.chunker.chunk_source(filepath, source, language=language)
        prev_entries = self._file_nodes.get(filepath, [])
        prev_hashes = {h for h, _ in prev_entries}

        active_chunks: List[CanonicalChunk] = []
        new_entries: List[Tuple[str, CanonicalChunk]] = []
        reused_nodes = 0
        reindexed_nodes = 0
        reused_tokens = 0
        new_tokens = 0

        bm = getattr(engine, "block_manager", None)

        for idx, seg in enumerate(segments):
            h = self._hash_segment(seg)
            cached = self._node_pool.get(h)
            still_in_pool = (
                cached is not None
                and (bm is None or cached.chunk_id in bm.canonical_registry)
            )
            if still_in_pool:
                active_chunks.append(cached)
                new_entries.append((h, cached))
                reused_nodes += 1
                reused_tokens += cached.length
            else:
                chunk = engine.prefill_canonical_chunk(
                    seg, metadata={"filepath": filepath, "ast_node_idx": idx}
                )
                self._node_pool[h] = chunk
                active_chunks.append(chunk)
                new_entries.append((h, chunk))
                reindexed_nodes += 1
                new_tokens += chunk.length

        new_hashes = {h for h, _ in new_entries}
        stale_hashes = prev_hashes - new_hashes
        invalidated = 0
        if self.auto_invalidate_stale and stale_hashes:
            for sh in stale_hashes:
                old_c = self._node_pool.get(sh)
                if old_c is not None and hasattr(engine, "invalidate_chunk"):
                    if engine.invalidate_chunk(old_c.chunk_id):
                        self._node_pool.pop(sh, None)
                        invalidated += 1

        self._file_nodes[filepath] = new_entries
        stats = DeltaSyncStats(
            filepath=filepath,
            total_nodes=len(active_chunks),
            reused_nodes=reused_nodes,
            reindexed_nodes=reindexed_nodes,
            reused_tokens=reused_tokens,
            new_tokens=new_tokens,
            invalidated_nodes=invalidated,
        )
        return active_chunks, stats

    def get_file_chunks(self, filepath: str) -> List[CanonicalChunk]:
        return [c for _, c in self._file_nodes.get(filepath, [])]
