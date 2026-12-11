# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""The form field slot detector: its pre- and post-processing, and where the
form field stage takes a page's fields from. No model is needed."""

import logging
from unittest.mock import MagicMock

import numpy as np
import pytest
from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import BoundingRectangle, PdfWidget
from PIL import Image

from docling.datamodel.base_models import Page, Size
from docling.models.stages.form_field import detector
from docling.models.stages.form_field.detector import (
    FormFieldDetector,
    decode,
    letterbox,
    nms,
    reading_order,
)
from docling.models.stages.form_field.form_field_model import PdfFormFieldModel


def _box(left: float, top: float, right: float, bottom: float) -> BoundingBox:
    return BoundingBox(
        l=left, t=top, r=right, b=bottom, coord_origin=CoordOrigin.TOPLEFT
    )


def _widget(index: int, box: BoundingBox) -> PdfWidget:
    return PdfWidget(
        index=index,
        rect=BoundingRectangle.from_bounding_box(box),
        widget_field_type="/Tx",
    )


def test_letterbox_keeps_aspect_and_pads_to_the_stride() -> None:
    rgb = np.zeros((1584, 1224, 3), dtype=np.uint8)  # a letter page at 2x
    tensor = letterbox(rgb, 1216, 32)
    # 1224 x 1584 scaled by 1216 / 1584: 940 x 1216, padded to 960 x 1216
    assert tensor.shape == (1, 3, 1216, 960)
    assert tensor.dtype == np.float32
    assert tensor[0, :, :, :10].max() == pytest.approx(114 / 255)  # left padding
    assert tensor[0, :, :, 20:900].max() == 0.0  # the black image


def test_nms_drops_overlaps_above_the_threshold() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [20, 0, 30, 10]], np.float32)
    scores = np.array([0.9, 0.8, 0.7], np.float32)
    assert nms(boxes, scores, 0.1).tolist() == [0, 2]


def test_decode_keeps_classes_apart_and_maps_back_to_the_image() -> None:
    # Two equal boxes of different classes survive class-aware NMS; one below
    # the confidence is dropped. Input 64 x 64 for an image of 32 x 32.
    pred = np.zeros((1, 7, 3), np.float32)
    pred[0, :4, 0] = [32, 32, 20, 10]  # cx, cy, w, h
    pred[0, 4, 0] = 0.9  # text box
    pred[0, :4, 1] = [32, 32, 20, 10]
    pred[0, 5, 1] = 0.8  # check box
    pred[0, :4, 2] = [10, 10, 4, 4]
    pred[0, 6, 2] = 0.1  # signature, below 0.25
    boxes, classes, scores = decode(pred, (64, 64), (32, 32), conf=0.25)
    assert classes.tolist() == [0, 1]
    assert scores.tolist() == pytest.approx([0.9, 0.8])
    assert boxes[0].tolist() == pytest.approx([11, 13.5, 21, 18.5])


def test_reading_order_is_rows_then_left_to_right() -> None:
    boxes = [
        _box(300, 100.5, 400, 110),  # same row as the next one (within 1 %)
        _box(10, 100, 100, 110),
        _box(10, 50, 100, 60),
    ]
    assert reading_order(boxes, 600, 800) == [2, 1, 0]


def test_widgets_are_unvalued_in_page_points_and_reading_order(monkeypatch) -> None:
    found = FormFieldDetector.__new__(FormFieldDetector)
    monkeypatch.setattr(
        found,
        "detect",
        lambda rgb: (
            np.array([[400, 200, 600, 220], [20, 100, 200, 120]], np.float32),
            np.array([1, 0]),
            np.array([0.9, 0.8], np.float32),
        ),
        raising=False,
    )
    rgb = np.zeros((1584, 1224, 3), dtype=np.uint8)
    widgets = found.widgets(rgb, 612, 792)
    assert [w.widget_field_type for w in widgets] == ["/Tx", "/Btn"]
    assert [w.index for w in widgets] == [0, 1]
    box = widgets[0].rect.to_bounding_box().to_top_left_origin(792)
    assert box.as_tuple() == pytest.approx((10, 50, 100, 60))
    assert all(w.widget_text is None for w in widgets)


def _page(widgets: list[PdfWidget]) -> Page:
    page = Page(page_no=1, size=Size(width=612, height=792))
    page.parsed_page = MagicMock(widgets=widgets)
    # Page is a pydantic model: the method is replaced on the instance only
    object.__setattr__(
        page, "get_image", MagicMock(return_value=Image.new("RGB", (1224, 1584)))
    )
    return page


def _stage(slot_source: str, monkeypatch) -> tuple[PdfFormFieldModel, MagicMock]:
    fake = MagicMock()
    fake.widgets.return_value = [_widget(0, _box(10, 50, 100, 60))]
    monkeypatch.setattr(PdfFormFieldModel, "_load_detector", lambda self, *a: fake)
    return PdfFormFieldModel(enabled=True, slot_source=slot_source), fake


def test_auto_keeps_acroform_widgets_when_the_page_has_them(monkeypatch) -> None:
    stage, fake = _stage("auto", monkeypatch)
    native = [_widget(0, _box(1, 1, 5, 5))]
    assert stage._page_widgets(_page(native)) is native
    fake.widgets.assert_not_called()


def test_auto_detects_on_a_page_without_widgets(monkeypatch) -> None:
    stage, fake = _stage("auto", monkeypatch)
    page = _page([])
    assert stage._page_widgets(page) == fake.widgets.return_value
    page.get_image.assert_called_once_with(scale=detector.RENDER_SCALE)
    args = fake.widgets.call_args.args
    assert args[0].shape == (1584, 1224, 3) and args[1:] == (612, 792)


def test_detector_mode_detects_also_on_pages_with_widgets(monkeypatch) -> None:
    stage, fake = _stage("detector", monkeypatch)
    assert stage._page_widgets(_page([_widget(0, _box(1, 1, 5, 5))])) == (
        fake.widgets.return_value
    )


def test_acroform_mode_never_loads_the_detector(monkeypatch) -> None:
    def fail(*args):
        raise AssertionError("detector loaded")

    monkeypatch.setattr(PdfFormFieldModel, "_load_detector", fail)
    stage = PdfFormFieldModel(enabled=True, slot_source="acroform")
    assert stage._page_widgets(_page([])) == []


def test_a_missing_model_falls_back_in_auto_and_fails_in_detector(
    monkeypatch, tmp_path, caplog
) -> None:
    caplog.set_level(logging.WARNING)
    stage = PdfFormFieldModel(enabled=True, slot_source="auto", artifacts_path=tmp_path)
    assert stage._detector is None
    assert "Form field detector unavailable" in caplog.text
    with pytest.raises(FileNotFoundError, match="form_field_detector"):
        PdfFormFieldModel(enabled=True, slot_source="detector", artifacts_path=tmp_path)
