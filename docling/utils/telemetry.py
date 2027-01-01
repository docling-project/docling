# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Optional OpenTelemetry tracing of document conversions.

The OpenTelemetry API is an optional dependency (the `otel` extra). When it is
not installed, or when no tracer provider is configured, every helper here is a
no-op and the conversion behaviour is unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Mapping, Optional

try:  # pragma: no cover - import-time guard
    from opentelemetry import trace

    _OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover - import-time guard
    _OTEL_AVAILABLE = False

_TRACER_NAME = "docling"


def otel_available() -> bool:
    """Whether the OpenTelemetry API is installed."""
    return _OTEL_AVAILABLE


@contextmanager
def start_span(
    name: str,
    *,
    attributes: Optional[Mapping[str, Any]] = None,
    context: Any = None,
) -> Iterator[Any]:
    """Start a span and make it the current one.

    Args:
        name: The span name.
        attributes: Attributes to set on the span.
        context: The explicit parent context, for spans that start in another
            thread than their parent. When None, the current context is used.

    Yields:
        The span, or None when the OpenTelemetry API is not installed.
    """
    if not _OTEL_AVAILABLE:
        yield None
        return
    tracer = trace.get_tracer(_TRACER_NAME)
    with tracer.start_as_current_span(
        name, context=context, attributes=dict(attributes or {})
    ) as span:
        yield span


def current_context() -> Any:
    """The context of the current span, to use as a parent in another thread."""
    if not _OTEL_AVAILABLE:
        return None
    return trace.set_span_in_context(trace.get_current_span())


def set_span_attribute(key: str, value: Any) -> None:
    """Set an attribute on the current span; no-op without the OTel API."""
    if not _OTEL_AVAILABLE:
        return
    span = trace.get_current_span()
    if span.is_recording():
        span.set_attribute(key, value)
