# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
from pathlib import PurePath

import pytest
from docling_core.types.doc import BoundingBox, CoordOrigin, DocItemLabel, Size
from pydantic import ValidationError

from docling.datamodel.base_models import (
    AssembledUnit,
    Cluster,
    FailureCategory,
    InputFormat,
    Page,
    TextElement,
)
from docling.datamodel.document import ConversionResult, InputDocument
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.models.stages.reading_order import readingorder_model as ro_module
from docling.models.stages.reading_order.readingorder_model import (
    ReadingOrderModel,
    ReadingOrderOptions,
)
from docling.pipeline import standard_pdf_pipeline as pdf_pipeline_module
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline

_PAGE_SIZE = Size(width=612.0, height=792.0)


def _conversion_result(
    *,
    pages: list[Page] | None = None,
    elements: list[TextElement] | None = None,
    conversion_deadline: float | None = None,
) -> ConversionResult:
    input_doc = InputDocument.model_construct(
        file=PurePath("sample.pdf"),
        document_hash="0" * 64,
        valid=True,
        format=InputFormat.PDF,
    )
    resolved_pages = pages if pages is not None else [Page(page_no=1, size=_PAGE_SIZE)]
    resolved_elements = elements if elements is not None else []
    conv_res = ConversionResult(
        input=input_doc,
        pages=resolved_pages,
        assembled=AssembledUnit(elements=resolved_elements, body=resolved_elements),
    )
    conv_res._conversion_deadline = conversion_deadline
    return conv_res


def _text_element(
    cid: int, *, left: float, top: float, right: float, bottom: float, text: str
) -> TextElement:
    return TextElement(
        label=DocItemLabel.TEXT,
        id=cid,
        page_no=1,
        text=text,
        cluster=Cluster(
            id=cid,
            label=DocItemLabel.TEXT,
            bbox=BoundingBox(
                l=left, t=top, r=right, b=bottom, coord_origin=CoordOrigin.TOPLEFT
            ),
        ),
    )


def _stub_pipeline(options: PdfPipelineOptions) -> StandardPdfPipeline:
    pipeline = StandardPdfPipeline.__new__(StandardPdfPipeline)
    pipeline.pipeline_options = options
    return pipeline


def test_option_defaults_and_validation() -> None:
    opts = PdfPipelineOptions()
    assert opts.reading_order_separator_timeout is None

    assert (
        PdfPipelineOptions(
            reading_order_separator_timeout=0.5
        ).reading_order_separator_timeout
        == 0.5
    )
    assert (
        PdfPipelineOptions(
            reading_order_separator_timeout=10.0
        ).reading_order_separator_timeout
        == 10.0
    )

    for invalid in (0, 0.0, -1.0, float("nan")):
        with pytest.raises(ValidationError):
            PdfPipelineOptions(reading_order_separator_timeout=invalid)


def test_resolve_budget_both_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pdf_pipeline_module.time, "monotonic", lambda: 100.0)
    pipeline = _stub_pipeline(PdfPipelineOptions())
    conv_res = _conversion_result(conversion_deadline=None)

    assert pipeline._resolve_reading_order_separator_budget(conv_res) == (None, True)


def test_resolve_budget_default_preserves_remaining_document_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pdf_pipeline_module.time, "monotonic", lambda: 100.0)
    pipeline = _stub_pipeline(PdfPipelineOptions(document_timeout=480.0))

    conv_res = _conversion_result(conversion_deadline=125.0)
    assert pipeline._resolve_reading_order_separator_budget(conv_res) == (25.0, True)

    expired = _conversion_result(conversion_deadline=95.0)
    assert pipeline._resolve_reading_order_separator_budget(expired) == (-5.0, True)


def test_resolve_budget_separator_timeout_without_document_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pdf_pipeline_module.time, "monotonic", lambda: 100.0)
    pipeline = _stub_pipeline(PdfPipelineOptions(reading_order_separator_timeout=5.0))
    conv_res = _conversion_result(conversion_deadline=None)

    assert pipeline._resolve_reading_order_separator_budget(conv_res) == (5.0, False)


def test_resolve_budget_both_set_uses_minimum_and_tracks_binding_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pdf_pipeline_module.time, "monotonic", lambda: 100.0)
    pipeline = _stub_pipeline(
        PdfPipelineOptions(
            document_timeout=480.0,
            reading_order_separator_timeout=5.0,
        )
    )

    sep_tighter = _conversion_result(conversion_deadline=580.0)
    assert pipeline._resolve_reading_order_separator_budget(sep_tighter) == (
        5.0,
        False,
    )

    doc_tighter = _conversion_result(conversion_deadline=103.0)
    assert pipeline._resolve_reading_order_separator_budget(doc_tighter) == (
        3.0,
        True,
    )

    tied = _conversion_result(conversion_deadline=105.0)
    assert pipeline._resolve_reading_order_separator_budget(tied) == (5.0, True)

    doc_expired = _conversion_result(conversion_deadline=90.0)
    assert pipeline._resolve_reading_order_separator_budget(doc_expired) == (0.0, True)


def test_assemble_document_wires_effective_budget_to_reading_order_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pdf_pipeline_module.time, "monotonic", lambda: 100.0)
    captured: list[tuple[float | None, bool]] = []

    class _RecordingReadingOrderModel:
        def __call__(
            self,
            conv_res: ConversionResult,
            *,
            time_budget_s: float | None = None,
            record_timeout_error: bool = True,
        ):
            captured.append((time_budget_s, record_timeout_error))
            return conv_res.document

    pipeline = _stub_pipeline(
        PdfPipelineOptions(
            document_timeout=480.0,
            reading_order_separator_timeout=5.0,
            generate_page_images=False,
            generate_picture_images=False,
            generate_table_images=False,
            generate_parsed_pages=False,
        )
    )
    pipeline.reading_order_model = _RecordingReadingOrderModel()  # type: ignore[assignment]
    pipeline.heading_hierarchy_model = lambda conv_res: conv_res.document  # type: ignore[assignment]
    pipeline.script_position_model = lambda conv_res: conv_res.document  # type: ignore[assignment]

    conv_res = _conversion_result(conversion_deadline=580.0)
    pipeline._assemble_document(conv_res)
    doc_tighter = _conversion_result(conversion_deadline=102.0)
    pipeline._assemble_document(doc_tighter)

    assert captured == [(5.0, False), (2.0, True)]


def test_reading_order_per_stage_timeout_falls_back_without_timeout_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    now = 100.0

    def fake_monotonic() -> float:
        return now

    def slow_build_page_separators(**kwargs):
        nonlocal now
        assert kwargs["time_limit_s"] == pytest.approx(2.0)
        # Simulate separator extraction overshooting the 2.0s per-stage budget.
        now = 103.5
        return []

    monkeypatch.setattr(ro_module.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(ro_module, "build_page_separators", slow_build_page_separators)

    captured_separators: list[list] = []
    model = ReadingOrderModel(ReadingOrderOptions(use_page_separators=True))
    orig_predict = model.ro_model.predict_reading_order

    def spy_predict(*, page_elements, page_separators=None):
        captured_separators.append(list(page_separators or []))
        return orig_predict(
            page_elements=page_elements, page_separators=page_separators
        )

    monkeypatch.setattr(model.ro_model, "predict_reading_order", spy_predict)

    elements = [
        _text_element(1, left=40, top=50, right=250, bottom=100, text="top"),
        _text_element(2, left=40, top=120, right=250, bottom=170, text="bottom"),
    ]
    conv_res = _conversion_result(elements=elements)

    with caplog.at_level(logging.WARNING, logger=ro_module.__name__):
        model(conv_res, time_budget_s=2.0, record_timeout_error=False)

    assert captured_separators == [[]]
    assert conv_res.errors == []
    assert not conv_res.has_timeout_errors()
    assert "per-stage time budget" in caplog.text


def test_reading_order_document_timeout_records_error_even_at_zero_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ro_module.time, "monotonic", lambda: 100.0)
    rule = BoundingBox(
        l=40.0, t=400.0, r=560.0, b=400.0, coord_origin=CoordOrigin.BOTTOMLEFT
    )
    page = Page(page_no=1, size=_PAGE_SIZE)
    page._shape_lines = [rule]
    elements = [
        _text_element(1, left=40, top=50, right=560, bottom=150, text="top"),
        _text_element(2, left=40, top=500, right=560, bottom=600, text="bottom"),
    ]
    conv_res = _conversion_result(pages=[page], elements=elements)
    model = ReadingOrderModel(ReadingOrderOptions(use_page_separators=True))

    model(conv_res, time_budget_s=0.0, record_timeout_error=True)

    assert conv_res.has_timeout_errors()
    assert len(conv_res.errors) == 1
    assert conv_res.errors[0].category == FailureCategory.TIMEOUT


def test_reading_order_zero_budget_without_pages_does_not_record_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ro_module.time, "monotonic", lambda: 100.0)
    conv_res = _conversion_result(pages=[], elements=[])
    model = ReadingOrderModel(ReadingOrderOptions(use_page_separators=True))

    model(conv_res, time_budget_s=0.0, record_timeout_error=True)

    assert conv_res.errors == []
    assert not conv_res.has_timeout_errors()


def test_reading_order_within_budget_keeps_separators_without_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(ro_module.time, "monotonic", lambda: 100.0)
    rule = BoundingBox(
        l=40.0, t=400.0, r=560.0, b=400.0, coord_origin=CoordOrigin.BOTTOMLEFT
    )
    page = Page(page_no=1, size=_PAGE_SIZE)
    page._shape_lines = [rule]
    elements = [
        _text_element(1, left=40, top=50, right=560, bottom=150, text="top"),
        _text_element(2, left=40, top=500, right=560, bottom=600, text="bottom"),
    ]
    conv_res = _conversion_result(pages=[page], elements=elements)
    model = ReadingOrderModel(ReadingOrderOptions(use_page_separators=True))

    captured_separators: list[list] = []
    orig_predict = model.ro_model.predict_reading_order

    def spy_predict(*, page_elements, page_separators=None):
        captured_separators.append(list(page_separators or []))
        return orig_predict(
            page_elements=page_elements, page_separators=page_separators
        )

    monkeypatch.setattr(model.ro_model, "predict_reading_order", spy_predict)

    with caplog.at_level(logging.WARNING, logger=ro_module.__name__):
        model(conv_res, time_budget_s=5.0, record_timeout_error=False)

    assert len(captured_separators) == 1
    assert len(captured_separators[0]) == 1
    assert conv_res.errors == []
    assert not conv_res.has_timeout_errors()
    assert caplog.text == ""
