# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from collections.abc import Callable

import numpy as np
import pytest
from docling_core.types.doc import BoundingBox
from PIL import Image, ImageDraw

from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter
from docling.models.stages.table_structure.tilt import (
    TiltCorrection,
    estimate_tilt,
    find_tilt_correction,
)

ROWS = [
    ("Desk lamp", "5", "253.06", "1265.30"),
    ("Cleaning visit", "9", "19.50", "175.50"),
    ("Toner cartridge", "4", "222.65", "890.60"),
    ("Office chair", "6", "31.40", "188.40"),
    ("Cable kit", "2", "118.75", "237.50"),
    ("Site inspection", "7", "64.20", "449.40"),
    ("Delivery fee", "3", "12.90", "38.70"),
    ("Printing flyers", "8", "87.15", "697.20"),
]
COLUMNS = (("l", 100), ("r", 660), ("r", 860), ("r", 1090))
ROW_PITCH = 30


def _wide_dense_page(fall: float) -> Image.Image:
    """A wide ruled table with 12 pt between the rows, at 144 dpi."""
    page = Image.new("RGB", (2380, 700), "white")
    draw = ImageDraw.Draw(page)
    draw.text((100, 100), "Demo Vendor LLC", "black", anchor="ls", font_size=32)
    draw.text((2280, 100), "INVOICE", "black", anchor="rs", font_size=32)
    for x in (92, 1100, 1560, 1920, 2288):
        draw.line((x, 243, x, 243 + 24 * (len(ROWS) + 1)), "black", 1)
    for i, row in enumerate([("Item", "Qty", "Price", "Amount"), *ROWS]):
        draw.line((92, 243 + i * 24, 2288, 243 + i * 24), "black", 1)
        for text, (side, x) in zip(
            row, (("l", 100), ("r", 1342), ("r", 1779), ("r", 2280))
        ):
            draw.text((x, 260 + i * 24), text, "black", anchor=f"{side}s", font_size=16)
    bottom = 243 + 24 * (len(ROWS) + 1)
    draw.line((92, bottom, 2288, bottom), "black", 1)
    return page.rotate(-fall, resample=Image.Resampling.BICUBIC, fillcolor="white")


def _table_page(fall: float) -> Image.Image:
    """An A4 page at 144 dpi. The text lines fall to the right by `fall` degrees."""
    page = Image.new("RGB", (1190, 1684), "white")
    draw = ImageDraw.Draw(page)
    # A title and a rule below the header help the layout model to find the table.
    draw.text((100, 100), "Demo Vendor LLC", "black", anchor="ls", font_size=32)
    draw.text((1090, 100), "INVOICE", "black", anchor="rs", font_size=32)
    draw.line((100, 270, 1090, 270), "black", 2)
    for i, row in enumerate([("Item", "Qty", "Price", "Amount"), *ROWS]):
        for text, (side, x) in zip(row, COLUMNS):
            draw.text(
                (x, 260 + i * ROW_PITCH), text, "black", anchor=f"{side}s", font_size=20
            )
    return page.rotate(-fall, resample=Image.Resampling.BICUBIC, fillcolor="white")


@pytest.mark.parametrize("fall", [-3.0, -1.5, 0.0, 1.5, 3.0])
def test_estimate_tilt(fall: float) -> None:
    assert estimate_tilt(np.asarray(_table_page(fall))) == pytest.approx(fall, abs=0.15)


def test_estimate_tilt_of_an_empty_image_is_zero() -> None:
    assert estimate_tilt(np.full((50, 80, 3), 255, dtype=np.uint8)) == 0.0
    assert estimate_tilt(np.zeros((0, 80, 3), dtype=np.uint8)) == 0.0


def test_straight_table_gets_no_correction() -> None:
    page = np.asarray(_table_page(0.0))
    assert find_tilt_correction(page, [80, 230, 1110, 520], text_height=20) is None


def test_a_wide_table_needs_the_correction_at_a_smaller_angle() -> None:
    """At 0.4 degrees a row of 1030 px falls 7 px, and a row of 2220 px falls 15 px."""
    narrow = np.asarray(_table_page(0.4))
    wide = np.asarray(_wide_dense_page(0.4))

    assert find_tilt_correction(narrow, [80, 230, 1110, 520], text_height=22) is None
    tilt = find_tilt_correction(wide, [80, 230, 2300, 480], text_height=22)
    assert tilt is not None
    assert tilt.angle == pytest.approx(0.4, abs=0.15)


def test_correction_makes_a_row_level_and_can_be_reversed() -> None:
    tilt = TiltCorrection(angle=2.0, center_x=0, center_y=0)
    # The point 500 px to the right of the center is 17.5 px lower at 2 degrees.
    amount = BoundingBox(l=490, t=12.5, r=510, b=22.5)

    straight = tilt.straighten(amount)

    assert (straight.t + straight.b) / 2 == pytest.approx(0, abs=0.1)
    assert tilt.restore(straight).as_tuple() == pytest.approx(amount.as_tuple())


@pytest.mark.parametrize(
    ("make_page", "fall"),
    [
        (_table_page, -2.0),
        (_table_page, 2.0),
        (_wide_dense_page, -0.4),
        (_wide_dense_page, 0.4),
    ],
)
def test_tilted_scan_keeps_each_amount_in_its_row(
    tmp_path, make_page: Callable[[float], Image.Image], fall: float
) -> None:
    source = tmp_path / "tilted.pdf"
    make_page(fall).save(source, resolution=144)

    doc = DocumentConverter(allowed_formats=[InputFormat.PDF]).convert(source).document

    assert len(doc.tables) == 1
    amounts = {
        row[0].text.replace(" ", ""): row[-1].text for row in doc.tables[0].data.grid
    }
    for name, _, _, amount in ROWS:
        assert amounts[name.replace(" ", "")] == amount
