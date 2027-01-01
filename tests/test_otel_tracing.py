# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for the optional OpenTelemetry spans of conversions."""

import threading
from io import BytesIO

import pytest

from docling.backend.html_backend import HTMLDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import ConversionResult, InputDocument
from docling.document_converter import DocumentConverter
from docling.utils import telemetry
from docling.utils.profiling import TimeRecorder

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)


@pytest.fixture
def span_exporter(monkeypatch):
    """Collect the spans of the tracer the telemetry helpers use."""
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("docling")
    monkeypatch.setattr(telemetry.trace, "get_tracer", lambda name: tracer)
    return exporter


def test_document_and_stage_spans(span_exporter):
    """The document span holds the conversion attributes and parents each stage."""
    DocumentConverter().convert_string("# Title\n\nSome text.\n", format=InputFormat.MD)

    spans = {span.name: span for span in span_exporter.get_finished_spans()}
    document_span = spans["docling.convert"]
    assert document_span.parent is None
    assert document_span.attributes["docling.input.format"] == "md"
    assert document_span.attributes["docling.pipeline"] == "SimplePipeline"
    assert document_span.attributes["docling.status"] == "success"
    assert document_span.attributes["docling.error_count"] == 0

    stage_spans = [span for name, span in spans.items() if name != "docling.convert"]
    assert stage_spans
    for stage in stage_spans:
        assert stage.parent.span_id == document_span.context.span_id
        assert stage.attributes["docling.scope"] in {"page", "document"}


def _add_stage(conv_res: ConversionResult) -> None:
    with TimeRecorder(conv_res, "ocr"):
        pass


def test_stage_span_in_a_worker_thread_keeps_the_document_parent(span_exporter):
    """A stage span started in another thread attaches to the document span.

    Worker threads do not inherit the OTel context, so the recorder reads it
    from the input document.
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(b"<p>x</p>"),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="t.html",
    )
    conv_res = ConversionResult(input=in_doc)

    with telemetry.start_span("docling.convert"):
        in_doc._otel_context = telemetry.current_context()
        worker = threading.Thread(target=_add_stage, args=(conv_res,))
        worker.start()
        worker.join()

    spans = {span.name: span for span in span_exporter.get_finished_spans()}
    assert spans["ocr"].parent.span_id == spans["docling.convert"].context.span_id


def test_no_spans_without_the_otel_api(monkeypatch, span_exporter):
    monkeypatch.setattr(telemetry, "_OTEL_AVAILABLE", False)

    with telemetry.start_span("test") as span:
        assert span is None
    assert telemetry.current_context() is None
    telemetry.set_span_attribute("key", "value")  # no-op

    assert span_exporter.get_finished_spans() == ()
