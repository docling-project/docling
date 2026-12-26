# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for failed page handling in StandardPdfPipeline.

These tests verify that when some PDF pages fail to parse, they are still
added to DoclingDocument.pages to maintain correct page numbering and
ensure page break markers are generated correctly during export.

Related: https://github.com/docling-project/docling-core/pull/466
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Optional

import pytest
from docling_core.types.doc import BoundingBox, Size
from docling_core.types.doc.page import SegmentedPdfPage, TextCell
from PIL import Image

from docling.backend.pdf_backend import PdfPageBackend
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.base_models import (
    ConversionStatus,
    DoclingComponentType,
    FailureCategory,
    InputFormat,
    LayoutPrediction,
    Page,
)
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    ThreadedPdfPipelineOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.models.stages.heading_hierarchy.heading_hierarchy_model import (
    HeadingHierarchyModel,
)
from docling.models.stages.page_assemble.page_assemble_model import (
    PageAssembleModel,
    PageAssembleOptions,
)
from docling.models.stages.page_preprocessing.page_preprocessing_model import (
    PagePreprocessingModel,
    PagePreprocessingOptions,
)
from docling.models.stages.reading_order.readingorder_model import (
    ReadingOrderModel,
    ReadingOrderOptions,
)
from docling.models.stages.script_position.script_position_model import (
    ScriptPositionModel,
)
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline


class _NoOpStageModel:
    def __call__(
        self, conv_res: ConversionResult, page_batch: Iterable[Page]
    ) -> Iterable[Page]:
        yield from page_batch


class _EmptyLayoutModel:
    requires_layout_postprocessing = False

    def __call__(
        self, conv_res: ConversionResult, page_batch: Iterable[Page]
    ) -> Iterable[Page]:
        for page in page_batch:
            page.predictions.layout = LayoutPrediction(clusters=[])
            yield page


class _ModelFreeStandardPdfPipeline(StandardPdfPipeline):
    """StandardPdfPipeline with real preprocessing/assembly and no-op ML stages.

    Exercises the full threaded execution, invalid-page error handling,
    partial-success status calculation, and failed-page placeholder insertion
    deterministically without requiring ML model weights.
    """

    def _init_models(self) -> None:
        self.keep_images = False
        self.keep_backend = False
        self.preprocessing_model = PagePreprocessingModel(
            options=PagePreprocessingOptions(
                images_scale=self.pipeline_options.images_scale,
                skip_cell_extraction=False,
            )
        )
        self.ocr_model = _NoOpStageModel()
        self.layout_model = _EmptyLayoutModel()
        self.layout_postprocessing_model = _NoOpStageModel()
        self.form_field_model = _NoOpStageModel()
        self.table_model = _NoOpStageModel()
        self.assemble_model = PageAssembleModel(options=PageAssembleOptions())
        self.reading_order_model = ReadingOrderModel(
            options=ReadingOrderOptions(use_page_separators=False)
        )
        self.heading_hierarchy_model = HeadingHierarchyModel(
            options=self.pipeline_options.heading_hierarchy_options
        )
        self.script_position_model = ScriptPositionModel(
            options=self.pipeline_options.script_position_options
        )
        self.enrichment_pipe = []


class _InvalidPageBackendProxy(PdfPageBackend):
    """Wraps a real PdfPageBackend and marks it invalid to trigger page failure."""

    def __init__(self, inner: PdfPageBackend, *, fail_size: bool = False) -> None:
        self._inner = inner
        self._fail_size = fail_size

    @property
    def page_no(self) -> int:
        return self._inner.page_no

    def get_text_in_rect(self, bbox: BoundingBox) -> str:
        return self._inner.get_text_in_rect(bbox)

    def get_segmented_page(self) -> Optional[SegmentedPdfPage]:
        return self._inner.get_segmented_page()

    def get_text_cells(self) -> Iterable[TextCell]:
        return self._inner.get_text_cells()

    def get_bitmap_rects(self, scale: float = 1) -> Iterable[BoundingBox]:
        return self._inner.get_bitmap_rects(scale=scale)

    def get_page_image(
        self, scale: float = 1, cropbox: Optional[BoundingBox] = None
    ) -> Image.Image:
        return self._inner.get_page_image(scale=scale, cropbox=cropbox)

    def get_size(self) -> Size:
        if self._fail_size:
            raise RuntimeError(f"Cannot read size for page {self.page_no}")
        return self._inner.get_size()

    def is_valid(self) -> bool:
        return False

    def unload(self) -> None:
        self._inner.unload()


def _make_failing_pdf_backend(
    failing_page_nos: frozenset[int],
    size_failing_page_nos: frozenset[int] = frozenset(),
) -> type[PyPdfiumDocumentBackend]:
    class _PartiallyFailingPdfBackend(PyPdfiumDocumentBackend):
        def load_page(self, page_no: int) -> PdfPageBackend:
            page_backend = super().load_page(page_no)
            # load_page uses 0-based indices while page_backend.page_no is 1-based.
            if page_backend.page_no in failing_page_nos:
                return _InvalidPageBackendProxy(
                    page_backend,
                    fail_size=page_backend.page_no in size_failing_page_nos,
                )
            return page_backend

    return _PartiallyFailingPdfBackend


def _convert_with_failing_pages(
    pdf_path: Path,
    *,
    failing_page_nos: frozenset[int],
    size_failing_page_nos: frozenset[int] = frozenset(),
) -> ConversionResult:
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=_ModelFreeStandardPdfPipeline,
                backend=_make_failing_pdf_backend(
                    failing_page_nos, size_failing_page_nos
                ),
                pipeline_options=ThreadedPdfPipelineOptions(
                    do_ocr=False,
                    do_table_structure=False,
                    use_reading_order_separators=False,
                    ocr_batch_size=1,
                    layout_batch_size=1,
                    table_batch_size=1,
                ),
            )
        }
    )
    return converter.convert(pdf_path, raises_on_error=False)


@pytest.fixture
def normal_4pages_path() -> Path:
    return Path("./tests/data/pdf/sources/normal_4pages.pdf")


def test_normal_pages_all_present(normal_4pages_path: Path) -> None:
    """Test that all pages are present in DoclingDocument.pages for a normal PDF."""
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=StandardPdfPipeline,
                pipeline_options=PdfPipelineOptions(
                    do_ocr=False,
                    do_table_structure=False,
                ),
            )
        }
    )

    result = converter.convert(normal_4pages_path, raises_on_error=False)

    # Document should succeed completely
    assert result.status == ConversionStatus.SUCCESS, (
        f"Expected SUCCESS status, got: {result.status}"
    )

    # Get expected page count from input
    expected_page_count = result.input.page_count

    # DoclingDocument.pages should contain all pages
    assert result.document is not None, "Document should not be None"
    actual_page_count = len(result.document.pages)

    assert actual_page_count == expected_page_count, (
        f"DoclingDocument.pages should contain all {expected_page_count} pages, "
        f"but got {actual_page_count}"
    )

    # Verify all page numbers are present
    expected_page_nos = set(range(1, expected_page_count + 1))
    actual_page_nos = set(result.document.pages.keys())

    assert actual_page_nos == expected_page_nos, (
        f"Missing page numbers in DoclingDocument.pages. "
        f"Expected: {expected_page_nos}, Got: {actual_page_nos}"
    )

    # No errors should be recorded
    assert len(result.errors) == 0, (
        f"No errors should be recorded for normal PDF, but got: {result.errors}"
    )


def test_failed_pages_added_to_document_1page(normal_4pages_path: Path) -> None:
    """Test that a single failed page is added to DoclingDocument.pages."""
    result = _convert_with_failing_pages(
        normal_4pages_path, failing_page_nos=frozenset({2})
    )

    assert result.status == ConversionStatus.PARTIAL_SUCCESS, (
        f"Unexpected status: {result.status}"
    )

    expected_page_count = result.input.page_count
    assert expected_page_count == 4
    assert result.document is not None, "Document should not be None"
    assert len(result.document.pages) == expected_page_count
    assert set(result.document.pages.keys()) == set(range(1, expected_page_count + 1))


def test_failed_pages_added_to_document_2pages(normal_4pages_path: Path) -> None:
    """Test that multiple failed pages are added to DoclingDocument.pages."""
    result = _convert_with_failing_pages(
        normal_4pages_path, failing_page_nos=frozenset({2, 4})
    )

    assert result.status == ConversionStatus.PARTIAL_SUCCESS, (
        f"Unexpected status: {result.status}"
    )

    expected_page_count = result.input.page_count
    assert expected_page_count == 4
    assert result.document is not None, "Document should not be None"
    assert len(result.document.pages) == expected_page_count
    assert set(result.document.pages.keys()) == set(range(1, expected_page_count + 1))


def test_failed_pages_have_size_info(normal_4pages_path: Path) -> None:
    """Test that failed pages keep backend size info or fall back to zero size."""
    result = _convert_with_failing_pages(
        normal_4pages_path,
        failing_page_nos=frozenset({2, 3}),
        size_failing_page_nos=frozenset({3}),
    )

    assert result.status == ConversionStatus.PARTIAL_SUCCESS
    assert result.document is not None, "Document should not be None"

    # Page 2 failed validation after get_size() succeeded: keep real dimensions.
    page_2 = result.document.pages[2]
    assert page_2.size is not None
    assert page_2.size.width > 0
    assert page_2.size.height > 0

    # Page 3 failed get_size() as well: fall back to Size(0.0, 0.0).
    page_3 = result.document.pages[3]
    assert page_3.size == Size(width=0.0, height=0.0)


def test_errors_recorded_for_failed_pages(normal_4pages_path: Path) -> None:
    """Test that structured errors are recorded in conv_res.errors for failed pages."""
    failing_pages = frozenset({2, 4})
    result = _convert_with_failing_pages(
        normal_4pages_path, failing_page_nos=failing_pages
    )

    assert result.status == ConversionStatus.PARTIAL_SUCCESS
    assert len(result.errors) == len(failing_pages)
    assert {error.page_no for error in result.errors} == failing_pages
    for error in result.errors:
        assert error.component_type == DoclingComponentType.DOCUMENT_BACKEND
        assert error.category == FailureCategory.BACKEND_FAILURE
