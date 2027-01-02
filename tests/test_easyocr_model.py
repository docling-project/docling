# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import math
import sys
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
from docling_core.types.doc import BoundingBox, CoordOrigin, Size
from PIL import Image

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import Page
from docling.datamodel.pipeline_options import EasyOcrOptions, OcrMode
from docling.models.stages.ocr.easyocr_model import EasyOcrModel

TL = CoordOrigin.TOPLEFT


class _FakeReader:
    def __init__(self, results=None):
        self.calls: list[tuple[int, ...]] = []
        self._results = results if results is not None else []

    def readtext(self, im: np.ndarray):
        self.calls.append(tuple(im.shape))
        return list(self._results)


class _FakePageBackend:
    def __init__(self, image_factory):
        self._image_factory = image_factory
        self.get_page_image_calls: list[tuple[float, BoundingBox]] = []

    def is_valid(self) -> bool:
        return True

    def get_visible_text_cells(self):
        return []

    def get_text_cells(self):
        return []

    def get_page_image(self, scale: float = 1.0, cropbox: BoundingBox | None = None):
        assert cropbox is not None
        self.get_page_image_calls.append((scale, cropbox))
        return self._image_factory(scale, cropbox)


def _build_model(
    monkeypatch: pytest.MonkeyPatch,
    *,
    scale: float = 3.0,
    confidence_threshold: float = 0.5,
    mode: OcrMode = OcrMode.FULL_PAGE,
    results=None,
) -> tuple[EasyOcrModel, _FakeReader]:
    fake_reader = _FakeReader(results=results)
    fake_easyocr = SimpleNamespace(Reader=lambda **kwargs: fake_reader)
    monkeypatch.setitem(sys.modules, "easyocr", fake_easyocr)

    options = EasyOcrOptions(
        lang=[],
        scale=scale,
        confidence_threshold=confidence_threshold,
        mode=mode,
    )
    model = EasyOcrModel(
        enabled=True,
        artifacts_path=None,
        options=options,
        accelerator_options=AcceleratorOptions(),
    )
    return model, fake_reader


def _make_page(
    *,
    width: float = 100.0,
    height: float = 100.0,
    image_factory=None,
) -> tuple[Page, _FakePageBackend]:
    if image_factory is None:
        image_factory = lambda scale, cropbox: Image.new(  # noqa: E731
            "RGB",
            (
                max(1, round(cropbox.width * scale)),
                max(1, round(cropbox.height * scale)),
            ),
            "white",
        )
    backend = _FakePageBackend(image_factory)
    page = Page(page_no=0, size=Size(width=width, height=height))
    page._backend = backend
    return page, backend


def _make_conv_res() -> SimpleNamespace:
    return SimpleNamespace(
        timings={},
        confidence=SimpleNamespace(
            pages=defaultdict(lambda: SimpleNamespace(ocr_score=0.0))
        ),
    )


# ---------------------------------------------------------------------------
# V2: Pre-rasterization skip for sub-pixel, zero/negative-area, non-finite,
#     and extreme-aspect-ratio rects before calling get_page_image.
# ---------------------------------------------------------------------------


def test_full_page_subpixel_size_skips_get_page_image(monkeypatch: pytest.MonkeyPatch):
    model, reader = _build_model(monkeypatch, scale=3.0, mode=OcrMode.FULL_PAGE)
    # 0.1 * 3.0 == 0.3 px (< 2 px): pypdfium2 would raise ValueError on resize(0, 30)
    page, backend = _make_page(width=0.1, height=10.0)

    list(model(_make_conv_res(), [page]))  # type: ignore[arg-type]

    assert backend.get_page_image_calls == []
    assert reader.calls == []


@pytest.mark.parametrize(
    "rect",
    [
        pytest.param(
            BoundingBox(l=10.0, t=10.0, r=10.0, b=20.0, coord_origin=TL),
            id="zero-width",
        ),
        pytest.param(
            BoundingBox.model_construct(
                l=20.0, t=10.0, r=10.0, b=20.0, coord_origin=TL
            ),
            id="negative-width",
        ),
        pytest.param(
            BoundingBox(l=10.0, t=10.0, r=10.5, b=20.0, coord_origin=TL),
            id="sub-2px-width-at-scale-3",
        ),
        pytest.param(
            BoundingBox(l=10.0, t=10.0, r=20.0, b=10.65, coord_origin=TL),
            id="sub-2px-height-at-scale-3",
        ),
        pytest.param(
            BoundingBox.model_construct(
                l=math.nan, t=10.0, r=50.0, b=50.0, coord_origin=TL
            ),
            id="nan-coordinate",
        ),
        pytest.param(
            BoundingBox.model_construct(
                l=10.0, t=10.0, r=math.inf, b=50.0, coord_origin=TL
            ),
            id="inf-coordinate",
        ),
        pytest.param(
            BoundingBox(l=0.0, t=0.0, r=1.0, b=3000.0, coord_origin=TL),
            id="extreme-aspect-at-scale-3",
        ),
    ],
)
def test_degenerate_ocr_rect_skips_get_page_image(
    monkeypatch: pytest.MonkeyPatch, rect: BoundingBox
):
    model, reader = _build_model(monkeypatch, scale=3.0)
    monkeypatch.setattr(model, "get_ocr_rects", lambda _page: [rect])
    page, backend = _make_page()

    list(model(_make_conv_res(), [page]))  # type: ignore[arg-type]

    assert backend.get_page_image_calls == []
    assert reader.calls == []


def test_mixed_degenerate_and_valid_rects_processes_only_valid(
    monkeypatch: pytest.MonkeyPatch,
):
    ocr_result = [([[6, 6], [26, 6], [26, 16], [6, 16]], "ok", 0.9)]
    model, reader = _build_model(monkeypatch, scale=2.0, results=ocr_result)
    bad_rect = BoundingBox(l=0.0, t=0.0, r=0.5, b=20.0, coord_origin=TL)
    good_rect = BoundingBox(l=10.0, t=20.0, r=60.0, b=70.0, coord_origin=TL)
    monkeypatch.setattr(model, "get_ocr_rects", lambda _page: [bad_rect, good_rect])
    page, backend = _make_page()

    list(model(_make_conv_res(), [page]))  # type: ignore[arg-type]

    assert backend.get_page_image_calls == [(2.0, good_rect)]
    assert reader.calls == [(100, 100, 3)]
    assert page.parsed_page is not None
    assert [c.text for c in page.parsed_page.textline_cells] == ["ok"]


# ---------------------------------------------------------------------------
# V3: Post-rasterization skip for empty, < 2 px, ndim < 2, or extreme-aspect
#     images before calling reader.readtext.
# ---------------------------------------------------------------------------


class _ArrayLikeImage:
    def __init__(self, arr: np.ndarray):
        self._arr = arr

    def __array__(self, dtype=None, copy=None):
        return self._arr


@pytest.mark.parametrize(
    "image_factory",
    [
        pytest.param(
            lambda _s, _c: _ArrayLikeImage(np.zeros((0, 10, 3), dtype=np.uint8)),
            id="empty-height-0",
        ),
        pytest.param(
            lambda _s, _c: _ArrayLikeImage(np.zeros((10, 0, 3), dtype=np.uint8)),
            id="empty-width-0",
        ),
        pytest.param(
            lambda _s, _c: _ArrayLikeImage(np.zeros((10,), dtype=np.uint8)),
            id="ndim-1",
        ),
        pytest.param(
            lambda _s, _c: Image.new("RGB", (1, 30), "white"),
            id="width-1px",
        ),
        pytest.param(
            lambda _s, _c: Image.new("RGB", (30, 1), "white"),
            id="height-1px",
        ),
        pytest.param(
            lambda _s, _c: Image.new("RGB", (6000, 2), "white"),
            id="extreme-aspect-wide-2x6000",
        ),
        pytest.param(
            lambda _s, _c: Image.new("RGB", (2, 6000), "white"),
            id="extreme-aspect-tall-6000x2",
        ),
    ],
)
def test_degenerate_rasterized_image_skips_readtext(
    monkeypatch: pytest.MonkeyPatch, image_factory
):
    model, reader = _build_model(monkeypatch, scale=3.0)
    # Rect itself is valid (10x10 pt -> 30x30 px at scale=3.0) so it reaches get_page_image.
    valid_rect = BoundingBox(l=0.0, t=0.0, r=10.0, b=10.0, coord_origin=TL)
    monkeypatch.setattr(model, "get_ocr_rects", lambda _page: [valid_rect])
    page, backend = _make_page(image_factory=image_factory)

    list(model(_make_conv_res(), [page]))  # type: ignore[arg-type]

    assert len(backend.get_page_image_calls) == 1
    assert reader.calls == []


# ---------------------------------------------------------------------------
# V4: Valid crops (including boundary sizes) are preserved with exact
#     TextCell coordinates and confidence_threshold filtering.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("width_px", "height_px"),
    [
        pytest.param(2, 2, id="min-2x2"),
        pytest.param(3000, 2, id="boundary-2x3000-truncates-to-1px"),
    ],
)
def test_valid_boundary_images_reach_readtext(
    monkeypatch: pytest.MonkeyPatch, width_px: int, height_px: int
):
    model, reader = _build_model(monkeypatch, scale=1.0)
    rect = BoundingBox(
        l=0.0, t=0.0, r=float(width_px), b=float(height_px), coord_origin=TL
    )
    monkeypatch.setattr(model, "get_ocr_rects", lambda _page: [rect])
    page, backend = _make_page(
        width=float(width_px),
        height=float(height_px),
        image_factory=lambda _s, _c: Image.new("RGB", (width_px, height_px), "white"),
    )

    list(model(_make_conv_res(), [page]))  # type: ignore[arg-type]

    assert len(backend.get_page_image_calls) == 1
    assert reader.calls == [(height_px, width_px, 3)]


def test_valid_crop_emits_scaled_text_cells_and_filters_confidence(
    monkeypatch: pytest.MonkeyPatch,
):
    ocr_results = [
        ([[6, 8], [46, 8], [46, 28], [6, 28]], "kept", 0.5),
        ([[6, 30], [46, 30], [46, 44], [6, 44]], "dropped", 0.49),
    ]
    model, reader = _build_model(
        monkeypatch, scale=2.0, confidence_threshold=0.5, results=ocr_results
    )
    rect = BoundingBox(l=10.0, t=20.0, r=110.0, b=70.0, coord_origin=TL)
    monkeypatch.setattr(model, "get_ocr_rects", lambda _page: [rect])
    page, backend = _make_page(width=200.0, height=200.0)

    list(model(_make_conv_res(), [page]))  # type: ignore[arg-type]

    assert backend.get_page_image_calls == [(2.0, rect)]
    assert reader.calls == [(100, 200, 3)]
    assert page.parsed_page is not None
    cells = page.parsed_page.textline_cells
    assert len(cells) == 1
    cell = cells[0]
    assert cell.text == "kept"
    assert cell.from_ocr is True
    assert cell.confidence == pytest.approx(0.5)
    bbox = cell.rect.to_bounding_box()
    assert (bbox.l, bbox.t, bbox.r, bbox.b) == pytest.approx((13.0, 24.0, 33.0, 34.0))
