## Summary
Briefly explain the problem solved or feature added.

## Changes
- [ ] Core / Kernels
- [ ] Models / Sharding
- [ ] Chunkers / Persistence
- [ ] Serving / CLI / Integrations
- [ ] Tests / Benchmarks / Docs

## Verification
- [ ] `pytest -v tests/` passes (or CPU matrix `CUDA_VISIBLE_DEVICES="" pytest -v tests/`)
- [ ] Triton / PyTorch parity verified (if touching kernels)
- [ ] No new hard runtime dependencies added without updating `pyproject.toml`
