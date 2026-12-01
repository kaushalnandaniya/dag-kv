"""OpenTelemetry Distributed Tracing Integration for DAG-KV.

Provides zero-overhead span instrumentation across prefill, DAG assembly,
sparse bridge repair, decode batching, and 4-tier Cluster KV Fabric fetches.
Uses `opentelemetry` when installed and degrades seamlessly to a no-op context
manager otherwise.
"""

from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

_HAS_OTEL = False
try:
    from opentelemetry import trace as _otel_trace  # type: ignore[import-not-found]
    _HAS_OTEL = True
except ImportError:
    _otel_trace = None
    _HAS_OTEL = False


def is_otel_available() -> bool:
    """Returns True if `opentelemetry` tracing API is installed."""
    return _HAS_OTEL


class _NoOpSpan:
    def set_attribute(self, key: str, value: Any) -> None:
        return None

    def add_event(self, name: str, attributes: Optional[Dict[str, Any]] = None) -> None:
        return None

    def record_exception(self, exc: BaseException) -> None:
        return None


def get_tracer(name: str = "dag_kv"):
    """Returns an OpenTelemetry Tracer (or None if opentelemetry is absent)."""
    if not _HAS_OTEL:
        return None
    return _otel_trace.get_tracer(name)


@contextmanager
def trace_span(name: str, attributes: Optional[Dict[str, Any]] = None) -> Iterator[Any]:
    """Context manager creating an OpenTelemetry span (or a no-op span if unavailable)."""
    if not _HAS_OTEL:
        yield _NoOpSpan()
        return

    tracer = _otel_trace.get_tracer("dag_kv")
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for k, v in attributes.items():
                if v is not None:
                    span.set_attribute(str(k), v if isinstance(v, (bool, int, float, str)) else str(v))
        yield span


def configure_otel_tracing(
    service_name: str = "dag-kv",
    console_export: bool = False,
) -> bool:
    """Configures a default OpenTelemetry SDK TracerProvider if `opentelemetry-sdk` is installed."""
    if not _HAS_OTEL:
        return False
    try:
        from opentelemetry.sdk.resources import Resource  # type: ignore[import-not-found]
        from opentelemetry.sdk.trace import TracerProvider  # type: ignore[import-not-found]
        from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor  # type: ignore[import-not-found]

        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        if console_export:
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        _otel_trace.set_tracer_provider(provider)
        return True
    except ImportError:
        return False
