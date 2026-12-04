# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace

import pytest
from docling_core.types.doc import DocItemLabel

from docling.datamodel.base_models import (
    Cluster,
    ConversionStatus,
    FailureCategory,
    InputFormat,
    LayoutPrediction,
    Page,
)
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.models.stages.reading_order import readingorder_model
from docling.pipeline import standard_pdf_pipeline


class _TextCellLayout:
    requires_layout_postprocessing = False

    def __call__(
        self, conv_res: ConversionResult, pages: Iterable[Page]
    ) -> Iterable[Page]:
        for page in pages:
            page.predictions.layout = LayoutPrediction(
                clusters=[
                    Cluster(
                        id=index,
                        label=DocItemLabel.TEXT,
                        bbox=cell.rect.to_bounding_box(),
                        cells=[cell],
                    )
                    for index, cell in enumerate(page.cells[:2])
                ]
            )
            yield page


@pytest.mark.parametrize(
    ("document_timeout", "separator_timeout", "use_separators", "expected_budget"),
    [
        pytest.param(60.0, 0.0, True, 0.0, id="stage-budget-exhausted"),
        pytest.param(None, 0.0, True, 0.0, id="stage-only-budget-exhausted"),
        pytest.param(60.0, 5.0, True, 5.0, id="stage-budget-shorter"),
        pytest.param(60.0, 120.0, True, 60.0, id="document-budget-shorter"),
        pytest.param(None, 5.0, True, 5.0, id="stage-budget-only"),
        pytest.param(60.0, None, True, 60.0, id="document-budget-only"),
        pytest.param(None, None, True, None, id="unlimited"),
        pytest.param(60.0, 0.0, False, None, id="separators-disabled"),
    ],
)
def test_pdf_reading_order_separator_timeout(
    monkeypatch: pytest.MonkeyPatch,
    document_timeout: float | None,
    separator_timeout: float | None,
    use_separators: bool,
    expected_budget: float | None,
) -> None:
    monkeypatch.setattr(
        standard_pdf_pipeline,
        "get_layout_factory",
        lambda **kwargs: SimpleNamespace(
            create_instance=lambda **kwargs: _TextCellLayout()
        ),
    )
    build_separators = readingorder_model.build_page_separators
    budgets: list[float | None] = []

    def record_separator_budget(**kwargs):
        assert kwargs["shape_lines"] or kwargs["shape_bounding_boxes"]
        budgets.append(kwargs["time_limit_s"])
        return build_separators(**kwargs)

    monkeypatch.setattr(
        readingorder_model, "build_page_separators", record_separator_budget
    )
    options = PdfPipelineOptions(
        document_timeout=document_timeout,
        reading_order_separator_timeout=separator_timeout,
        use_reading_order_separators=use_separators,
        do_ocr=False,
        do_table_structure=False,
    )
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )

    result = converter.convert(
        Path("tests/data/pdf/sources/elsevier-00.pdf"), page_range=(1, 1)
    )

    if expected_budget == 0.0:
        assert result.status == ConversionStatus.PARTIAL_SUCCESS
        assert [(error.module_name, error.category) for error in result.errors] == [
            ("ReadingOrderModel", FailureCategory.TIMEOUT)
        ]
    else:
        assert result.status == ConversionStatus.SUCCESS
        assert result.errors == []
    assert result.document.export_to_text().strip()

    if not use_separators:
        assert budgets == []
    else:
        (budget,) = budgets
        if expected_budget is None:
            assert budget is None
        else:
            assert budget is not None
            if expected_budget == 0.0:
                assert budget <= 0.0
            else:
                assert 0.0 < budget <= expected_budget
