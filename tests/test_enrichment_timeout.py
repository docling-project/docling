# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from collections.abc import Iterable
from io import BytesIO

from docling_core.types.doc import DoclingDocument, NodeItem

from docling.backend.noop_backend import NoOpBackend
from docling.datamodel.base_models import (
    ConversionStatus,
    DocItemLabel,
    DoclingComponentType,
    ErrorItem,
    FailureCategory,
    InputFormat,
)
from docling.datamodel.document import ConversionResult, InputDocument
from docling.datamodel.pipeline_options import PipelineOptions
from docling.models.base_model import GenericEnrichmentModel
from docling.pipeline.base_pipeline import BasePipeline


class _RecordingEnrichmentModel(GenericEnrichmentModel[NodeItem]):
    def __init__(self):
        self.calls = 0

    def is_processable(self, doc: DoclingDocument, element: NodeItem) -> bool:
        return True

    def prepare_element(
        self, conv_res: ConversionResult, element: NodeItem
    ) -> NodeItem:
        self.calls += 1
        return element

    def __call__(
        self, doc: DoclingDocument, element_batch: Iterable[NodeItem]
    ) -> Iterable[NodeItem]:
        yield from element_batch


class _TimeoutPipeline(BasePipeline):
    def __init__(self, timed_out: bool):
        super().__init__(PipelineOptions())
        self.timed_out = timed_out
        self.model = _RecordingEnrichmentModel()
        self.enrichment_pipe = [self.model]

    def _build_document(self, conv_res: ConversionResult) -> ConversionResult:
        conv_res.document.add_text(label=DocItemLabel.TEXT, text="content")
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
    def is_backend_supported(cls, backend) -> bool:
        return True


def _input_document() -> InputDocument:
    return InputDocument(
        path_or_stream=BytesIO(b"test"),
        filename="test.pdf",
        format=InputFormat.PDF,
        backend=NoOpBackend,
    )


def test_enrichment_is_skipped_after_document_timeout():
    pipeline = _TimeoutPipeline(timed_out=True)

    result = pipeline.execute(_input_document(), raises_on_error=True)

    assert result.status == ConversionStatus.PARTIAL_SUCCESS
    assert pipeline.model.calls == 0


def test_enrichment_still_runs_without_document_timeout():
    pipeline = _TimeoutPipeline(timed_out=False)

    result = pipeline.execute(_input_document(), raises_on_error=True)

    assert result.status == ConversionStatus.SUCCESS
    assert pipeline.model.calls == 1


def test_base_pipeline_timeout_counts_finished_batch(monkeypatch):
    from docling_core.types.doc import Size

    from docling.backend.abstract_backend import PaginatedDocumentBackend
    from docling.datamodel.base_models import Page
    from docling.datamodel.pipeline_options import PaginatedPipelineOptions
    from docling.datamodel.settings import settings
    from docling.pipeline.base_pipeline import PaginatedPipeline

    class _FourPageBackend(PaginatedDocumentBackend):
        def __init__(self, in_doc: InputDocument, path_or_stream: BytesIO):
            super().__init__(in_doc, path_or_stream)

        def is_valid(self) -> bool:
            return True

        def page_count(self) -> int:
            return 4

        @classmethod
        def supported_formats(cls) -> set[InputFormat]:
            return {InputFormat.PDF}

        @classmethod
        def supports_pagination(cls) -> bool:
            return True

        def unload(self):
            return None

    class _SlowBatchPipeline(PaginatedPipeline):
        def initialize_page(self, conv_res: ConversionResult, page: Page) -> Page:
            page.size = Size(width=100, height=100)
            return page

        def _apply_on_pages(
            self, conv_res: ConversionResult, page_batch: Iterable[Page]
        ) -> Iterable[Page]:
            yield from page_batch

        def _assemble_document(self, conv_res: ConversionResult) -> ConversionResult:
            return conv_res

        def _determine_status(self, conv_res: ConversionResult) -> ConversionStatus:
            return (
                ConversionStatus.PARTIAL_SUCCESS
                if conv_res.errors
                else ConversionStatus.SUCCESS
            )

        @classmethod
        def get_default_options(cls) -> PaginatedPipelineOptions:
            return PaginatedPipelineOptions()

        @classmethod
        def is_backend_supported(cls, backend) -> bool:
            return True

    clock = iter([0.0, 2.0])
    monkeypatch.setattr(
        "docling.pipeline.base_pipeline.time.monotonic", lambda: next(clock)
    )
    monkeypatch.setattr(settings.perf, "page_batch_size", 2)

    in_doc = InputDocument(
        path_or_stream=BytesIO(b"test"),
        filename="test.pdf",
        format=InputFormat.PDF,
        backend=_FourPageBackend,
    )
    pipeline = _SlowBatchPipeline(PaginatedPipelineOptions(document_timeout=1.0))

    result = pipeline.execute(in_doc, raises_on_error=True)

    assert result.status == ConversionStatus.PARTIAL_SUCCESS
    assert len(result.errors) == 1
    assert result.errors[0].category == FailureCategory.TIMEOUT
    assert "Processed 2/4 pages." in result.errors[0].error_message
