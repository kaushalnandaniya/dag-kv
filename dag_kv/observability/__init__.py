"""Observability & Distributed Tracing for DAG-KV."""

from .tracing import configure_otel_tracing, get_tracer, is_otel_available, trace_span

__all__ = ["is_otel_available", "get_tracer", "trace_span", "configure_otel_tracing"]
