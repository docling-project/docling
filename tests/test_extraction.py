# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""
Test unit for document extraction functionality.
"""

import os
from pathlib import Path

import pytest
from pydantic import BaseModel, Field

from docling.datamodel.base_models import InputFormat
from docling.document_converter import ConversionError, DocumentConverter
from docling.document_extractor import DocumentExtractor

IS_CI = bool(os.getenv("CI"))


class ExampleTemplate(BaseModel):
    bill_no: str = Field(
        examples=["A123", "5414"]
    )  # provide some examples, but not the actual value of the test sample
    total: float = Field(
        default=10.0, examples=[20.0]
    )  # provide a default value and some examples


@pytest.fixture
def extractor() -> DocumentExtractor:
    """Create a document converter instance for testing."""

    return DocumentExtractor(allowed_formats=[InputFormat.IMAGE, InputFormat.PDF])


@pytest.fixture
def test_file_path() -> Path:
    """Get the path to the test QR bill image."""
    return Path(__file__).parent / "data" / "ocr" / "sources" / "qr_bill_example.jpg"
    # return Path("tests/data/pdf/sources/code_and_formula.pdf")


@pytest.mark.skipif(
    IS_CI, reason="Skipping test in CI because the dataset is too heavy."
)
def test_extraction_with_string_template(
    extractor: DocumentExtractor, test_file_path: Path
) -> None:
    """Test extraction using string template."""
    str_templ = '{"bill_no": "string", "total": "number"}'

    result = extractor.extract(test_file_path, template=str_templ)

    print(result.pages)

    assert result.status is not None
    assert len(result.pages) == 1
    assert result.pages[0].extracted_data["bill_no"] == "3139"
    assert result.pages[0].extracted_data["total"] == 3949.75


@pytest.mark.skipif(
    IS_CI, reason="Skipping test in CI because the dataset is too heavy."
)
def test_extraction_with_dict_template(
    extractor: DocumentExtractor, test_file_path: Path
) -> None:
    """Test extraction using dictionary template."""
    dict_templ = {
        "bill_no": "string",
        "total": "number",
    }

    result = extractor.extract(test_file_path, template=dict_templ)

    assert len(result.pages) == 1
    assert result.pages[0].extracted_data["bill_no"] == "3139"
    assert result.pages[0].extracted_data["total"] == 3949.75


@pytest.mark.skipif(
    IS_CI, reason="Skipping test in CI because the dataset is too heavy."
)
def test_extraction_with_pydantic_instance_template(
    extractor: DocumentExtractor, test_file_path: Path
) -> None:
    """Test extraction using pydantic instance template."""
    pydantic_instance_templ = ExampleTemplate(bill_no="4321")

    result = extractor.extract(test_file_path, template=pydantic_instance_templ)

    assert len(result.pages) == 1
    assert result.pages[0].extracted_data["bill_no"] == "3139"
    assert result.pages[0].extracted_data["total"] == 3949.75


@pytest.mark.skipif(
    IS_CI, reason="Skipping test in CI because the dataset is too heavy."
)
def test_extraction_with_pydantic_class_template(
    extractor: DocumentExtractor, test_file_path: Path
) -> None:
    """Test extraction using pydantic class template."""
    pydantic_class_templ = ExampleTemplate

    result = extractor.extract(test_file_path, template=pydantic_class_templ)

    assert len(result.pages) == 1
    assert result.pages[0].extracted_data["bill_no"] == "3139"
    assert result.pages[0].extracted_data["total"] == 3949.75


def test_extraction_format_not_allowed_is_policy() -> None:
    """A disallowed input format yields a SKIPPED result with a POLICY error."""
    from docling.datamodel.base_models import ConversionStatus, FailureCategory

    # Allow only PDF, then feed the JPEG sample so the format is rejected.
    pdf_only = DocumentExtractor(allowed_formats=[InputFormat.PDF])
    img = Path(__file__).parent / "data" / "ocr" / "sources" / "qr_bill_example.jpg"
    result = pdf_only.extract(
        img, template='{"bill_no": "string"}', raises_on_error=False
    )

    assert result.status == ConversionStatus.SKIPPED
    assert result.errors, "format-not-allowed must produce a non-empty errors list"
    assert result.errors[0].category == FailureCategory.POLICY


def test_extraction_format_not_allowed_with_exception_surfaces_error_details() -> None:
    pdf_only = DocumentExtractor(allowed_formats=[InputFormat.PDF])
    img = Path(__file__).parent / "data" / "ocr" / "sources" / "qr_bill_example.jpg"

    with pytest.raises(
        ConversionError,
        match=r"Extraction failed for: .*qr_bill_example\.jpg with status: skipped\. Errors: File format not allowed: .*qr_bill_example\.jpg",
    ):
        pdf_only.extract(img, template='{"bill_no": "string"}', raises_on_error=True)


def test_threaded_model_stage_failure_records_inference_category() -> None:
    from types import SimpleNamespace

    from docling.datamodel.base_models import (
        DoclingComponentType,
        FailureCategory,
        Page,
    )
    from docling.pipeline.standard_pdf_pipeline import (
        ThreadedItem,
        ThreadedPipelineStage,
    )

    def _raise(_conv_res, _pages):
        raise RuntimeError("ocr failed")

    stage = ThreadedPipelineStage(
        name="ocr",
        model=_raise,
        batch_size=1,
        batch_timeout=0.0,
        queue_max_size=1,
    )
    item = ThreadedItem(
        payload=Page(page_no=1),
        run_id=1,
        page_no=1,
        conv_res=SimpleNamespace(),
    )

    result = stage._process_batch([item])

    assert len(result) == 1
    assert result[0].is_failed
    assert result[0].failure is not None
    assert result[0].failure.component_type == DoclingComponentType.MODEL
    assert result[0].failure.category == FailureCategory.INFERENCE_FAILURE
    assert result[0].failure.page_no == 1


def test_threaded_model_stage_preserves_existing_failed_item_category() -> None:
    from types import SimpleNamespace

    from docling.datamodel.base_models import (
        DoclingComponentType,
        ErrorItem,
        FailureCategory,
        Page,
    )
    from docling.pipeline.standard_pdf_pipeline import (
        ThreadedItem,
        ThreadedPipelineStage,
    )

    def _raise(_conv_res, _pages):
        raise RuntimeError("ocr failed")

    prior_failure = ErrorItem(
        component_type=DoclingComponentType.DOCUMENT_BACKEND,
        module_name="preprocess",
        error_message="Page 1 failed to parse.",
        category=FailureCategory.BACKEND_FAILURE,
        page_no=1,
    )
    stage = ThreadedPipelineStage(
        name="ocr",
        model=_raise,
        batch_size=2,
        batch_timeout=0.0,
        queue_max_size=1,
    )
    already_failed = ThreadedItem(
        payload=Page(page_no=1),
        run_id=1,
        page_no=1,
        conv_res=SimpleNamespace(),
        error=RuntimeError("Page 1 failed to parse."),
        failure=prior_failure,
        is_failed=True,
    )
    valid = ThreadedItem(
        payload=Page(page_no=2),
        run_id=1,
        page_no=2,
        conv_res=SimpleNamespace(),
    )

    result = stage._process_batch([already_failed, valid])

    assert result[0].failure == prior_failure
    assert result[0].error is already_failed.error
    assert result[1].failure is not None
    assert result[1].failure.category == FailureCategory.INFERENCE_FAILURE


def test_threaded_model_stage_isolates_single_failing_page_in_batch() -> None:
    from types import SimpleNamespace

    from docling.datamodel.base_models import (
        DoclingComponentType,
        FailureCategory,
        Page,
    )
    from docling.pipeline.standard_pdf_pipeline import (
        ThreadedItem,
        ThreadedPipelineStage,
    )

    calls: list[list[int]] = []

    def _model(_conv_res, pages):
        calls.append([p.page_no for p in pages])
        for p in pages:
            if p.page_no == 2:
                raise RuntimeError("page 2 inference crashed")
        return pages

    stage = ThreadedPipelineStage(
        name="ocr",
        model=_model,
        batch_size=4,
        batch_timeout=0.0,
        queue_max_size=4,
    )
    conv_res = SimpleNamespace()
    items = [
        ThreadedItem(payload=Page(page_no=n), run_id=1, page_no=n, conv_res=conv_res)
        for n in (1, 2, 3, 4)
    ]

    result = stage._process_batch(items)

    assert calls == [[1, 2, 3, 4], [1], [2], [3], [4]]
    assert [r.page_no for r in result] == [1, 2, 3, 4]
    for idx in (0, 2, 3):
        assert not result[idx].is_failed
        assert result[idx].payload is items[idx].payload
        assert result[idx].error is None
        assert result[idx].failure is None
    assert result[1].is_failed
    assert result[1].failure is not None
    assert result[1].failure.component_type == DoclingComponentType.MODEL
    assert result[1].failure.category == FailureCategory.INFERENCE_FAILURE
    assert result[1].failure.page_no == 2
    assert result[1].failure.error_message == "page 2 inference crashed"


def test_threaded_model_stage_isolates_multiple_failing_pages_in_batch() -> None:
    from types import SimpleNamespace

    from docling.datamodel.base_models import FailureCategory, Page
    from docling.pipeline.standard_pdf_pipeline import (
        ThreadedItem,
        ThreadedPipelineStage,
    )

    def _model(_conv_res, pages):
        for p in pages:
            if p.page_no in (2, 4):
                raise RuntimeError(f"boom on page {p.page_no}")
        return pages

    stage = ThreadedPipelineStage(
        name="layout",
        model=_model,
        batch_size=4,
        batch_timeout=0.0,
        queue_max_size=4,
    )
    conv_res = SimpleNamespace()
    items = [
        ThreadedItem(payload=Page(page_no=n), run_id=1, page_no=n, conv_res=conv_res)
        for n in (1, 2, 3, 4)
    ]

    result = stage._process_batch(items)

    assert [r.page_no for r in result] == [1, 2, 3, 4]
    assert not result[0].is_failed
    assert result[0].payload is items[0].payload
    assert not result[2].is_failed
    assert result[2].payload is items[2].payload

    assert result[1].is_failed
    assert result[1].failure is not None
    assert result[1].failure.category == FailureCategory.INFERENCE_FAILURE
    assert result[1].failure.page_no == 2
    assert result[1].failure.error_message == "boom on page 2"

    assert result[3].is_failed
    assert result[3].failure is not None
    assert result[3].failure.category == FailureCategory.INFERENCE_FAILURE
    assert result[3].failure.page_no == 4
    assert result[3].failure.error_message == "boom on page 4"


def test_threaded_model_stage_single_item_failure_does_not_retry() -> None:
    from types import SimpleNamespace

    from docling.datamodel.base_models import FailureCategory, Page
    from docling.pipeline.standard_pdf_pipeline import (
        ThreadedItem,
        ThreadedPipelineStage,
    )

    call_count = 0

    def _model(_conv_res, _pages):
        nonlocal call_count
        call_count += 1
        raise RuntimeError("single page failed")

    stage = ThreadedPipelineStage(
        name="ocr",
        model=_model,
        batch_size=4,
        batch_timeout=0.0,
        queue_max_size=4,
    )
    item = ThreadedItem(
        payload=Page(page_no=1),
        run_id=1,
        page_no=1,
        conv_res=SimpleNamespace(),
    )

    result = stage._process_batch([item])

    assert call_count == 1
    assert len(result) == 1
    assert result[0].is_failed
    assert result[0].failure is not None
    assert result[0].failure.category == FailureCategory.INFERENCE_FAILURE
    assert result[0].failure.page_no == 1


def test_threaded_model_stage_batch_retry_preserves_existing_failed_item() -> None:
    from types import SimpleNamespace

    from docling.datamodel.base_models import (
        DoclingComponentType,
        ErrorItem,
        FailureCategory,
        Page,
    )
    from docling.pipeline.standard_pdf_pipeline import (
        ThreadedItem,
        ThreadedPipelineStage,
    )

    def _model(_conv_res, pages):
        for p in pages:
            if p.page_no == 3:
                raise RuntimeError("page 3 failed")
        return pages

    prior_failure = ErrorItem(
        component_type=DoclingComponentType.DOCUMENT_BACKEND,
        module_name="preprocess",
        error_message="Page 1 failed to parse.",
        category=FailureCategory.BACKEND_FAILURE,
        page_no=1,
    )
    prior_error = RuntimeError("Page 1 failed to parse.")
    stage = ThreadedPipelineStage(
        name="ocr",
        model=_model,
        batch_size=3,
        batch_timeout=0.0,
        queue_max_size=3,
    )
    conv_res = SimpleNamespace()
    already_failed = ThreadedItem(
        payload=Page(page_no=1),
        run_id=1,
        page_no=1,
        conv_res=conv_res,
        error=prior_error,
        failure=prior_failure,
        is_failed=True,
    )
    healthy = ThreadedItem(
        payload=Page(page_no=2), run_id=1, page_no=2, conv_res=conv_res
    )
    failing = ThreadedItem(
        payload=Page(page_no=3), run_id=1, page_no=3, conv_res=conv_res
    )

    result = stage._process_batch([already_failed, healthy, failing])

    assert [r.page_no for r in result] == [1, 2, 3]
    assert result[0].is_failed
    assert result[0].failure == prior_failure
    assert result[0].error is prior_error

    assert not result[1].is_failed
    assert result[1].payload is healthy.payload
    assert result[1].failure is None

    assert result[2].is_failed
    assert result[2].failure is not None
    assert result[2].failure.category == FailureCategory.INFERENCE_FAILURE
    assert result[2].failure.page_no == 3
    assert result[2].failure.error_message == "page 3 failed"


def test_threaded_model_stage_happy_batch_calls_model_once() -> None:
    from types import SimpleNamespace

    from docling.datamodel.base_models import Page
    from docling.pipeline.standard_pdf_pipeline import (
        ThreadedItem,
        ThreadedPipelineStage,
    )

    calls: list[list[int]] = []

    def _model(_conv_res, pages):
        calls.append([p.page_no for p in pages])
        return pages

    stage = ThreadedPipelineStage(
        name="ocr",
        model=_model,
        batch_size=4,
        batch_timeout=0.0,
        queue_max_size=4,
    )
    conv_res = SimpleNamespace()
    items = [
        ThreadedItem(payload=Page(page_no=n), run_id=1, page_no=n, conv_res=conv_res)
        for n in (1, 2, 3)
    ]

    result = stage._process_batch(items)

    assert calls == [[1, 2, 3]]
    assert [r.page_no for r in result] == [1, 2, 3]
    assert all(not r.is_failed for r in result)


def test_threaded_model_stage_retry_validates_returned_page_count() -> None:
    from types import SimpleNamespace

    from docling.datamodel.base_models import FailureCategory, Page
    from docling.pipeline.standard_pdf_pipeline import (
        ThreadedItem,
        ThreadedPipelineStage,
    )

    def _model(_conv_res, pages):
        return [p for p in pages if p.page_no != 2]

    stage = ThreadedPipelineStage(
        name="ocr",
        model=_model,
        batch_size=3,
        batch_timeout=0.0,
        queue_max_size=3,
    )
    conv_res = SimpleNamespace()
    items = [
        ThreadedItem(payload=Page(page_no=n), run_id=1, page_no=n, conv_res=conv_res)
        for n in (1, 2, 3)
    ]

    result = stage._process_batch(items)

    assert [r.page_no for r in result] == [1, 2, 3]
    assert not result[0].is_failed
    assert result[1].is_failed
    assert result[1].failure is not None
    assert result[1].failure.category == FailureCategory.INFERENCE_FAILURE
    assert result[1].failure.page_no == 2
    assert not result[2].is_failed


def test_threaded_model_stage_stop_during_batch_does_not_retry() -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from docling.datamodel.base_models import FailureCategory, Page
    from docling.pipeline.standard_pdf_pipeline import (
        ThreadedItem,
        ThreadedPipelineStage,
    )

    entered = threading.Event()
    release = threading.Event()
    call_count = 0

    def _blocking_model(_conv_res, pages):
        nonlocal call_count
        call_count += 1
        entered.set()
        assert release.wait(timeout=5.0)
        return pages

    executor = ThreadPoolExecutor(max_workers=1)
    try:
        stage = ThreadedPipelineStage(
            name="ocr",
            model=_blocking_model,
            batch_size=3,
            batch_timeout=0.0,
            queue_max_size=3,
            model_executor=executor,
        )
        stage._running = True
        conv_res = SimpleNamespace()
        items = [
            ThreadedItem(
                payload=Page(page_no=n), run_id=1, page_no=n, conv_res=conv_res
            )
            for n in (1, 2, 3)
        ]

        def _stop_when_entered() -> None:
            assert entered.wait(timeout=5.0)
            stage.stop()

        stopper = threading.Thread(target=_stop_when_entered)
        stopper.start()
        try:
            result = stage._process_batch(items)
        finally:
            stopper.join(timeout=5.0)

        assert call_count == 1
        assert stage.model_call_running is True
        assert [r.page_no for r in result] == [1, 2, 3]
        assert all(r.is_failed for r in result)
        assert all(
            r.failure is not None
            and r.failure.category == FailureCategory.INFERENCE_FAILURE
            for r in result
        )
    finally:
        release.set()
        executor.shutdown(wait=True)


def test_threaded_model_stage_stop_during_retry_breaks_without_submitting_more() -> (
    None
):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from docling.datamodel.base_models import FailureCategory, Page
    from docling.pipeline.standard_pdf_pipeline import (
        ThreadedItem,
        ThreadedPipelineStage,
    )

    entered_retry = threading.Event()
    release = threading.Event()
    calls: list[list[int]] = []

    def _model(_conv_res, pages):
        calls.append([p.page_no for p in pages])
        if len(pages) > 1:
            raise RuntimeError("batch failed")
        entered_retry.set()
        assert release.wait(timeout=5.0)
        return pages

    executor = ThreadPoolExecutor(max_workers=1)
    try:
        stage = ThreadedPipelineStage(
            name="ocr",
            model=_model,
            batch_size=3,
            batch_timeout=0.0,
            queue_max_size=3,
            model_executor=executor,
        )
        stage._running = True
        conv_res = SimpleNamespace()
        items = [
            ThreadedItem(
                payload=Page(page_no=n), run_id=1, page_no=n, conv_res=conv_res
            )
            for n in (1, 2, 3)
        ]

        def _stop_when_retrying() -> None:
            assert entered_retry.wait(timeout=5.0)
            stage.stop()

        stopper = threading.Thread(target=_stop_when_retrying)
        stopper.start()
        try:
            result = stage._process_batch(items)
        finally:
            stopper.join(timeout=5.0)

        assert calls == [[1, 2, 3], [1]]
        assert stage.model_call_running is True
        assert [r.page_no for r in result] == [1, 2, 3]
        assert all(r.is_failed for r in result)
        assert all(
            r.failure is not None
            and r.failure.category == FailureCategory.INFERENCE_FAILURE
            for r in result
        )
    finally:
        release.set()
        executor.shutdown(wait=True)


def test_threaded_model_stage_generator_does_not_rerun_already_yielded_pages() -> None:
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from docling.datamodel.base_models import FailureCategory, Page, Size
    from docling.pipeline.standard_pdf_pipeline import (
        ThreadedItem,
        ThreadedPipelineStage,
    )

    calls: list[list[int]] = []
    invocations: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0}

    def _generator_model(_conv_res, pages):
        calls.append([p.page_no for p in pages])
        for p in pages:
            invocations[p.page_no] += 1
            if p.page_no == 3:
                raise RuntimeError("page 3 generator failed")
            assert p.size is not None
            p.size.width += 1.0
            yield p

    executor = ThreadPoolExecutor(max_workers=1)
    try:
        stage = ThreadedPipelineStage(
            name="ocr",
            model=_generator_model,
            batch_size=4,
            batch_timeout=0.0,
            queue_max_size=4,
            model_executor=executor,
        )
        stage._running = True
        conv_res = SimpleNamespace()
        items = [
            ThreadedItem(
                payload=Page(page_no=n, size=Size(width=0.0, height=1.0)),
                run_id=1,
                page_no=n,
                conv_res=conv_res,
            )
            for n in (1, 2, 3, 4)
        ]

        result = stage._process_batch(items)

        assert calls == [[1, 2, 3, 4], [3], [4]]
        assert invocations == {1: 1, 2: 1, 3: 2, 4: 1}
        assert [r.page_no for r in result] == [1, 2, 3, 4]
        for idx in (0, 1, 3):
            assert not result[idx].is_failed
            assert result[idx].payload is items[idx].payload
            assert result[idx].payload.size is not None
            assert result[idx].payload.size.width == 1.0
            assert result[idx].failure is None
        assert result[2].is_failed
        assert result[2].failure is not None
        assert result[2].failure.category == FailureCategory.INFERENCE_FAILURE
        assert result[2].failure.page_no == 3
        assert result[2].failure.error_message == "page 3 generator failed"
    finally:
        executor.shutdown(wait=True)


def test_threaded_model_stage_generator_teardown_error_falls_back_safely() -> None:
    from types import SimpleNamespace

    from docling.datamodel.base_models import FailureCategory, Page
    from docling.pipeline.standard_pdf_pipeline import (
        ThreadedItem,
        ThreadedPipelineStage,
    )

    calls: list[list[int]] = []

    def _generator_teardown_error(_conv_res, pages):
        calls.append([p.page_no for p in pages])
        yield from pages
        if len(pages) > 1:
            raise RuntimeError("teardown failed after yielding all pages")

    stage = ThreadedPipelineStage(
        name="ocr",
        model=_generator_teardown_error,
        batch_size=3,
        batch_timeout=0.0,
        queue_max_size=3,
    )
    conv_res = SimpleNamespace()
    items = [
        ThreadedItem(payload=Page(page_no=n), run_id=1, page_no=n, conv_res=conv_res)
        for n in (1, 2, 3)
    ]

    result = stage._process_batch(items)

    assert calls == [[1, 2, 3]]
    assert [r.page_no for r in result] == [1, 2, 3]
    assert all(r.is_failed for r in result)
    assert all(
        r.failure is not None
        and r.failure.category == FailureCategory.INFERENCE_FAILURE
        for r in result
    )


def test_standard_pipeline_integrate_preserves_failed_page_category() -> None:
    from types import SimpleNamespace

    from docling.datamodel.base_models import (
        ConversionStatus,
        DoclingComponentType,
        ErrorItem,
        FailureCategory,
        Page,
    )
    from docling.pipeline.standard_pdf_pipeline import (
        ProcessingResult,
        StandardPdfPipeline,
    )

    pipeline = StandardPdfPipeline.__new__(StandardPdfPipeline)
    pipeline.keep_images = False
    pipeline.keep_backend = False
    pipeline.pipeline_options = SimpleNamespace(generate_parsed_pages=False)

    failure = ErrorItem(
        component_type=DoclingComponentType.MODEL,
        module_name="ocr",
        error_message="ocr failed",
        category=FailureCategory.INFERENCE_FAILURE,
        page_no=1,
    )
    conv_res = SimpleNamespace(pages=[Page(page_no=1)], errors=[], status=None)

    pipeline._integrate_results(
        conv_res,
        ProcessingResult(
            failed_pages=[(1, RuntimeError("ocr failed"), failure)],
            total_expected=1,
        ),
    )

    assert conv_res.status == ConversionStatus.FAILURE
    assert conv_res.errors == [failure]


def test_extraction_pipeline_failure_is_categorized() -> None:
    """A failing extraction pipeline records a PIPELINE/UNKNOWN ErrorItem."""
    from docling.backend.image_backend import ImageDocumentBackend
    from docling.datamodel.base_models import (
        ConversionStatus,
        DoclingComponentType,
        FailureCategory,
    )
    from docling.datamodel.extraction import ExtractionResult
    from docling.datamodel.pipeline_options import PipelineOptions
    from docling.pipeline.base_extraction_pipeline import BaseExtractionPipeline

    class _FailingPipeline(BaseExtractionPipeline):
        def _extract_data(self, ext_res, template=None):
            raise RuntimeError("boom")

        def _determine_status(self, ext_res):
            return ConversionStatus.SUCCESS

        @classmethod
        def get_default_options(cls):
            return PipelineOptions()

    img = Path(__file__).parent / "data" / "ocr" / "sources" / "qr_bill_example.jpg"
    from docling.datamodel.document import InputDocument

    input_doc = InputDocument(
        path_or_stream=img,
        format=InputFormat.IMAGE,
        backend=ImageDocumentBackend,
        filename=img.name,
    )

    pipeline = _FailingPipeline(PipelineOptions())
    result: ExtractionResult = pipeline.execute(input_doc, raises_on_error=False)

    assert result.status == ConversionStatus.FAILURE
    assert result.errors
    err = result.errors[0]
    assert err.component_type == DoclingComponentType.PIPELINE
    assert err.category == FailureCategory.UNKNOWN


def test_override_without_backend_inherits_default() -> None:
    from docling.document_extractor import (
        ExtractionFormatOption,
        _get_default_extraction_option,
    )
    from docling.pipeline.extraction_vlm_pipeline import ExtractionVlmPipeline

    opts = ExtractionFormatOption(pipeline_cls=ExtractionVlmPipeline)
    extractor = DocumentExtractor(
        allowed_formats=[InputFormat.DOCX],
        extraction_format_options={InputFormat.DOCX: opts},
    )
    resolved = extractor.extraction_format_to_options[InputFormat.DOCX]
    assert resolved.backend is _get_default_extraction_option(InputFormat.DOCX).backend


def test_default_extractor_enables_only_supported_formats() -> None:
    extractor = DocumentExtractor()

    assert set(extractor.allowed_formats) == {
        InputFormat.IMAGE,
        InputFormat.PDF,
        InputFormat.DOCX,
        InputFormat.HTML,
        InputFormat.MD,
        InputFormat.DCLX,
    }


def test_document_extractor_imports_without_local_model_dependencies() -> None:
    import subprocess
    import sys

    # A meta_path finder that raises ModuleNotFoundError blocks the optional deps
    # cleanly. Planting `sys.modules[name] = None` would leave a None behind that
    # other libraries' `getattr(sys.modules[name], ...)` probes choke on.
    code = """
import sys
from importlib.abc import MetaPathFinder

_BLOCKED = {'torch', 'transformers', 'docling_parse', 'pypdfium2', 'qwen_vl_utils'}

class _Blocker(MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split('.')[0] in _BLOCKED:
            raise ModuleNotFoundError(name)
        return None

sys.meta_path.insert(0, _Blocker())
import docling.document_extractor
"""
    subprocess.run([sys.executable, "-c", code], check=True)
