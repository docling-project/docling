# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import time
from collections.abc import Iterable
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from docling_core.types.doc import DocItemLabel, DoclingDocument, NodeItem

from docling.backend.abstract_backend import (
    AbstractDocumentBackend,
    DeclarativeDocumentBackend,
)
from docling.backend.noop_backend import NoOpBackend
from docling.datamodel.backend_options import BaseBackendOptions
from docling.datamodel.base_models import (
    ConversionStatus,
    DoclingComponentType,
    ErrorItem,
    FailureCategory,
    InputFormat,
)
from docling.datamodel.document import ConversionResult, InputDocument
from docling.datamodel.pipeline_options import ConvertPipelineOptions, PipelineOptions
from docling.datamodel.progress import EnrichmentProgress, ProgressReporter
from docling.models.base_model import GenericEnrichmentModel
from docling.pipeline.base_pipeline import BasePipeline
from docling.pipeline.simple_pipeline import SimplePipeline
from docling.pipeline.vlm_pipeline import VlmPipeline


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _RecordingEnrichmentModel(GenericEnrichmentModel[NodeItem]):
    def __init__(
        self,
        *,
        elements_batch_size: int = 1,
        clock: _FakeClock | None = None,
        prepare_step_s: float = 0.0,
        call_step_s: float = 0.0,
    ) -> None:
        self.elements_batch_size = elements_batch_size
        self._clock = clock
        self._prepare_step_s = prepare_step_s
        self._call_step_s = call_step_s
        self.calls = 0
        self.batch_calls = 0
        self.processed_items = 0

    def is_processable(self, doc: DoclingDocument, element: NodeItem) -> bool:
        return True

    def prepare_element(
        self, conv_res: ConversionResult, element: NodeItem
    ) -> NodeItem:
        self.calls += 1
        if self._clock is not None and self._prepare_step_s:
            self._clock.advance(self._prepare_step_s)
        return element

    def __call__(
        self, doc: DoclingDocument, element_batch: Iterable[NodeItem]
    ) -> Iterable[NodeItem]:
        items = list(element_batch)
        self.batch_calls += 1
        self.processed_items += len(items)
        if self._clock is not None and self._call_step_s:
            self._clock.advance(self._call_step_s)
        yield from items


class _TimeoutPipeline(BasePipeline):
    def __init__(
        self,
        timed_out: bool,
        *,
        document_timeout: float | None = None,
        num_items: int = 1,
        clock: _FakeClock | None = None,
        build_step_s: float = 0.0,
        enrichment_models: list[GenericEnrichmentModel[Any]] | None = None,
    ) -> None:
        super().__init__(PipelineOptions(document_timeout=document_timeout))
        self.timed_out = timed_out
        self._num_items = num_items
        self._clock = clock
        self._build_step_s = build_step_s
        self.model = _RecordingEnrichmentModel()
        self.enrichment_pipe = (
            enrichment_models if enrichment_models is not None else [self.model]
        )

    def _build_document(self, conv_res: ConversionResult) -> ConversionResult:
        for i in range(self._num_items):
            conv_res.document.add_text(label=DocItemLabel.TEXT, text=f"content {i}")
        if self._clock is not None and self._build_step_s:
            self._clock.advance(self._build_step_s)
        if self.timed_out:
            conv_res.errors.append(
                ErrorItem(
                    component_type=DoclingComponentType.PIPELINE,
                    module_name=self.__class__.__name__,
                    error_message="document timed out",
                    category=FailureCategory.TIMEOUT,
                )
            )
        return conv_res

    def _determine_status(self, conv_res: ConversionResult) -> ConversionStatus:
        if conv_res.errors:
            return ConversionStatus.PARTIAL_SUCCESS
        return ConversionStatus.SUCCESS

    @classmethod
    def get_default_options(cls) -> PipelineOptions:
        return PipelineOptions()

    @classmethod
    def is_backend_supported(cls, backend: AbstractDocumentBackend) -> bool:
        return True


class _FakeDeclarativeBackend(DeclarativeDocumentBackend):
    clock: _FakeClock | None = None
    parse_step_s: float = 0.0
    num_items: int = 3

    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: BytesIO | Path,
        options: BaseBackendOptions = BaseBackendOptions(),
    ) -> None:
        super().__init__(in_doc, path_or_stream, options)

    def is_valid(self) -> bool:
        return True

    @classmethod
    def supports_pagination(cls) -> bool:
        return False

    def unload(self) -> None:
        return None

    @classmethod
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.MD}

    def convert(self) -> DoclingDocument:
        if self.clock is not None and self.parse_step_s:
            self.clock.advance(self.parse_step_s)
        doc = DoclingDocument(name="test")
        for i in range(self.num_items):
            doc.add_text(label=DocItemLabel.TEXT, text=f"item {i}")
        return doc


def _input_document() -> InputDocument:
    return InputDocument(
        path_or_stream=BytesIO(b"test"),
        filename="test.pdf",
        format=InputFormat.PDF,
        backend=NoOpBackend,
    )


def _declarative_input_document(
    backend_cls: type[DeclarativeDocumentBackend],
) -> InputDocument:
    return InputDocument(
        path_or_stream=BytesIO(b"test"),
        filename="test.md",
        format=InputFormat.MD,
        backend=backend_cls,
    )


def _make_simple_pipeline(
    document_timeout: float | None,
    enrichment_models: list[GenericEnrichmentModel[Any]],
) -> SimplePipeline:
    options = ConvertPipelineOptions(
        document_timeout=document_timeout,
        do_picture_classification=False,
        do_picture_description=False,
        do_chart_extraction=False,
    )
    pipeline = SimplePipeline(options)
    pipeline.enrichment_pipe = enrichment_models
    return pipeline


def test_enrichment_is_skipped_after_document_timeout(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(time, "monotonic", clock)
    pipeline = _TimeoutPipeline(
        timed_out=True, document_timeout=5.0, clock=clock, build_step_s=10.0
    )

    result = pipeline.execute(_input_document(), raises_on_error=True)

    assert result.status == ConversionStatus.PARTIAL_SUCCESS
    assert pipeline.model.calls == 0
    assert len(result.errors) == 1
    assert result.errors[0].category == FailureCategory.TIMEOUT


def test_enrichment_still_runs_without_document_timeout():
    pipeline = _TimeoutPipeline(timed_out=False)

    result = pipeline.execute(_input_document(), raises_on_error=True)

    assert result.status == ConversionStatus.SUCCESS
    assert pipeline.model.calls == 1


def test_enrichment_stops_remaining_batches_and_models_when_timeout_exceeded(
    monkeypatch,
):
    clock = _FakeClock()
    monkeypatch.setattr(time, "monotonic", clock)
    first_model = _RecordingEnrichmentModel(
        elements_batch_size=1, clock=clock, call_step_s=4.0
    )
    second_model = _RecordingEnrichmentModel(elements_batch_size=1, clock=clock)
    events: list[EnrichmentProgress] = []
    pipeline = _TimeoutPipeline(
        timed_out=False,
        document_timeout=5.0,
        num_items=3,
        clock=clock,
        build_step_s=2.0,
        enrichment_models=[first_model, second_model],
    )

    result = pipeline.execute(
        _input_document(),
        raises_on_error=True,
        progress=ProgressReporter([events.append]),
    )

    assert result.status == ConversionStatus.PARTIAL_SUCCESS
    assert first_model.calls == 1
    assert first_model.batch_calls == 1
    assert first_model.processed_items == 1
    assert second_model.calls == 0
    assert second_model.batch_calls == 0
    assert len(result.errors) == 1
    assert result.errors[0].category == FailureCategory.TIMEOUT
    assert result.errors[0].component_type == DoclingComponentType.PIPELINE
    # Never report completion for a step aborted by timeout.
    enrichment_events = [ev for ev in events if isinstance(ev, EnrichmentProgress)]
    assert enrichment_events
    assert all(ev.completed_items < ev.total_items for ev in enrichment_events)


def test_enrichment_skips_model_call_when_prepare_element_exceeds_timeout(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(time, "monotonic", clock)
    model = _RecordingEnrichmentModel(
        elements_batch_size=1, clock=clock, prepare_step_s=6.0
    )
    pipeline = _TimeoutPipeline(
        timed_out=False,
        document_timeout=5.0,
        num_items=2,
        clock=clock,
        enrichment_models=[model],
    )

    result = pipeline.execute(_input_document(), raises_on_error=True)

    assert result.status == ConversionStatus.PARTIAL_SUCCESS
    assert model.calls == 1
    assert model.batch_calls == 0
    assert len(result.errors) == 1
    assert result.errors[0].category == FailureCategory.TIMEOUT


def test_enrichment_records_one_timeout_when_partial_batch_is_flushed(
    monkeypatch, caplog
):
    clock = _FakeClock()
    monkeypatch.setattr(time, "monotonic", clock)
    model = _RecordingEnrichmentModel(
        elements_batch_size=2, clock=clock, prepare_step_s=6.0
    )
    pipeline = _TimeoutPipeline(
        timed_out=False,
        document_timeout=5.0,
        num_items=3,
        clock=clock,
        enrichment_models=[model],
    )

    with caplog.at_level("WARNING", logger="docling.pipeline.base_pipeline"):
        result = pipeline.execute(_input_document(), raises_on_error=True)

    # The timeout stops preparation after one element. chunkify() still yields
    # that partial batch, so the batch loop sees the same expired deadline.
    assert result.status == ConversionStatus.PARTIAL_SUCCESS
    assert model.calls == 1
    assert model.batch_calls == 0
    assert [error.category for error in result.errors] == [FailureCategory.TIMEOUT]
    assert len([r for r in caplog.records if "timeout" in r.getMessage()]) == 1


def test_enrichment_completes_within_document_timeout(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(time, "monotonic", clock)
    first_model = _RecordingEnrichmentModel(
        elements_batch_size=1, clock=clock, call_step_s=1.0
    )
    second_model = _RecordingEnrichmentModel(
        elements_batch_size=2, clock=clock, call_step_s=1.0
    )
    pipeline = _TimeoutPipeline(
        timed_out=False,
        document_timeout=10.0,
        num_items=3,
        clock=clock,
        build_step_s=2.0,
        enrichment_models=[first_model, second_model],
    )

    result = pipeline.execute(_input_document(), raises_on_error=True)

    assert result.status == ConversionStatus.SUCCESS
    assert result.errors == []
    assert first_model.processed_items == 3
    assert second_model.processed_items == 3


def test_simple_pipeline_stops_enrichment_on_timeout(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(time, "monotonic", clock)

    class _FastBackend(_FakeDeclarativeBackend):
        pass

    _FastBackend.clock = clock
    _FastBackend.parse_step_s = 1.0
    _FastBackend.num_items = 3

    first_model = _RecordingEnrichmentModel(
        elements_batch_size=1, clock=clock, call_step_s=5.0
    )
    second_model = _RecordingEnrichmentModel(elements_batch_size=1, clock=clock)
    pipeline = _make_simple_pipeline(
        document_timeout=5.0, enrichment_models=[first_model, second_model]
    )

    result = pipeline.execute(
        _declarative_input_document(_FastBackend), raises_on_error=True
    )

    assert result.status == ConversionStatus.PARTIAL_SUCCESS
    assert first_model.batch_calls == 1
    assert first_model.processed_items == 1
    assert second_model.calls == 0
    assert len(result.errors) == 1
    assert result.errors[0].category == FailureCategory.TIMEOUT


def test_simple_pipeline_skips_enrichment_when_parsing_exceeds_timeout(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(time, "monotonic", clock)

    class _SlowBackend(_FakeDeclarativeBackend):
        pass

    _SlowBackend.clock = clock
    _SlowBackend.parse_step_s = 6.0
    _SlowBackend.num_items = 3

    model = _RecordingEnrichmentModel(elements_batch_size=1, clock=clock)
    pipeline = _make_simple_pipeline(document_timeout=5.0, enrichment_models=[model])

    result = pipeline.execute(
        _declarative_input_document(_SlowBackend), raises_on_error=True
    )

    assert result.status == ConversionStatus.PARTIAL_SUCCESS
    assert model.calls == 0
    assert model.batch_calls == 0
    assert len(result.errors) == 1
    assert result.errors[0].category == FailureCategory.TIMEOUT


def test_simple_pipeline_determine_status_returns_partial_success_on_timeout():
    pipeline = _make_simple_pipeline(document_timeout=5.0, enrichment_models=[])
    conv_res = ConversionResult(input=_input_document())
    conv_res.errors.append(
        ErrorItem(
            component_type=DoclingComponentType.PIPELINE,
            module_name=SimplePipeline.__name__,
            error_message="timed out",
            category=FailureCategory.TIMEOUT,
        )
    )

    assert pipeline._determine_status(conv_res) == ConversionStatus.PARTIAL_SUCCESS


def test_deadline_is_isolated_per_conversion(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(time, "monotonic", clock)
    model = _RecordingEnrichmentModel(
        elements_batch_size=1, clock=clock, call_step_s=6.0
    )
    pipeline = _TimeoutPipeline(
        timed_out=False,
        document_timeout=5.0,
        num_items=2,
        clock=clock,
        enrichment_models=[model],
    )

    slow_res = pipeline.execute(_input_document(), raises_on_error=True)
    assert slow_res.status == ConversionStatus.PARTIAL_SUCCESS
    assert model.batch_calls == 1

    model.batch_calls = 0
    model._call_step_s = 1.0
    fast_res = pipeline.execute(_input_document(), raises_on_error=True)
    assert fast_res.status == ConversionStatus.SUCCESS
    assert fast_res.errors == []
    assert model.batch_calls == 2


def test_vlm_document_timed_out_does_not_duplicate_enrichment_timeout():
    pipeline = VlmPipeline.__new__(VlmPipeline)
    pipeline.pipeline_options = SimpleNamespace(document_timeout=5.0)
    conv_res = ConversionResult(input=_input_document())
    conv_res.errors.append(
        ErrorItem(
            component_type=DoclingComponentType.PIPELINE,
            module_name=VlmPipeline.__name__,
            error_message="enrichment timed out",
            category=FailureCategory.TIMEOUT,
        )
    )

    assert (
        pipeline._document_timed_out(
            conv_res=conv_res, elapsed=6.0, processed_pages=1, total_pages=2
        )
        is True
    )
    assert len(conv_res.errors) == 1
    assert conv_res.status == ConversionStatus.PARTIAL_SUCCESS


class _DisabledEnrichmentModel(GenericEnrichmentModel[NodeItem]):
    def is_processable(self, doc: DoclingDocument, element: NodeItem) -> bool:
        return False

    def prepare_element(
        self, conv_res: ConversionResult, element: NodeItem
    ) -> NodeItem | None:
        return None

    def __call__(
        self, doc: DoclingDocument, element_batch: Iterable[NodeItem]
    ) -> Iterable[NodeItem]:
        yield from ()


def test_disabled_enrichment_does_not_false_timeout_after_build(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(time, "monotonic", clock)
    pipeline = _TimeoutPipeline(
        timed_out=False,
        document_timeout=5.0,
        num_items=2,
        clock=clock,
        build_step_s=6.0,
        enrichment_models=[_DisabledEnrichmentModel()],
    )

    result = pipeline.execute(_input_document(), raises_on_error=True)

    assert result.status == ConversionStatus.SUCCESS
    assert result.errors == []
