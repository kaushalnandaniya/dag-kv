# Contributing to DAG-KV

Thank you for your interest in contributing to **DAG-KV**! We welcome bug reports, kernel optimizations, new model adapters, ecosystem integrations, benchmarks, and documentation improvements from the community.

---

## Development Setup

```bash
git clone https://github.com/kaushalnandaniya/dag-kv.git
cd dag-kv
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Verify your environment, linter, and discovered hardware:
```bash
dag-kv info
ruff check dag_kv tests
pytest -v tests/
```

Optionally install pre-commit hooks to auto-check formatting and linting on commit:
```bash
pip install pre-commit && pre-commit install
```

On CPU-only machines (e.g., macOS / laptops), GPU-specific Triton tests skip automatically:
```bash
CUDA_VISIBLE_DEVICES="" pytest -v tests/
```

---

## Architecture Principles & Invariants

When contributing code, please preserve these core design invariants:

1. **Zero-Copy Read-Only Canonical Pools:** Physical canonical KV blocks in `BlockManager` must never be mutated in-place to adjust RoPE offsets. All position shifts must happen query-side via $\mathcal{R}(-\Delta_b)$ or in request-private Copy-on-Write (CoW) shadow blocks.
2. **Triton + PyTorch Parity:** Every Triton kernel in `dag_kv/kernels/` must have a numerically equivalent fallback in `dag_kv/kernels/pytorch_fallbacks.py` so CPU, Apple Silicon (MPS), and AMD/NVIDIA users stay in lockstep.
3. **64-Bit Pool Indexing:** All Triton pointer arithmetic involving physical block indices must upcast to `tl.int64` to avoid 32-bit overflow on KV pools larger than 2 GiB.
4. **No Memory Leaks / Reference Cycles:** Any callback registered on `BlockManager` or persistent caches must use `weakref` when referencing engine instances so GPU weights are freed immediately when out of scope.
5. **No Hard Dependency Bloat:** Optional ecosystem adapters (`vllm`, `langchain`, `llama-index`, `tree-sitter`) must degrade gracefully with lazy imports when those packages are not installed.

---

## Pull Request Checklist

- [ ] Branch created from `main` using a descriptive name (`feat/...`, `fix/...`, `perf/...`, `docs/...`).
- [ ] Conventional Commit messages (`feat(kernels): ...`, `fix(core): ...`, `docs: ...`).
- [ ] Unit tests added in `tests/` covering both happy paths and edge cases.
- [ ] `ruff check dag_kv tests` passes cleanly.
- [ ] Full relevant test suite passes (`pytest -v tests/`).
- [ ] Public APIs exported cleanly in `dag_kv/__init__.py` (if applicable) and documented in `README.md` / `docs/`.

---

## Community Standards

Please review our [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) and [`SECURITY.md`](SECURITY.md) before opening issues or pull requests.

---

## Great Places to Start

Check our [`ROADMAP.md`](ROADMAP.md) and GitHub issues labeled **`good first issue`**:
- Adding new model adapters under `dag_kv/models/`
- Extending language coverage in `dag_kv/chunkers/ast_chunker.py`
- Adding new GPU architecture benchmarks (RTX 4090, A100, H100, Apple M-series, AMD MI300)
- Building integrations for agent/RAG frameworks and observability tools
