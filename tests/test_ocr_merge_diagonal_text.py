# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""A diagonal watermark in the text layer must not displace the OCR text it crosses."""

import pytest
from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import BoundingRectangle, TextCell

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.pipeline_options import TesseractCliOcrOptions
from docling.models.base_ocr_model import _MergeCellsPriority
from docling.models.stages.ocr.tesseract_ocr_cli_model import TesseractOcrCliModel

HEADING = BoundingBox(l=40, t=20, r=260, b=35, coord_origin=CoordOrigin.TOPLEFT)
BODY = BoundingBox(l=40, t=70, r=260, b=80, coord_origin=CoordOrigin.TOPLEFT)
FOOTER = BoundingBox(l=40, t=280, r=260, b=290, coord_origin=CoordOrigin.TOPLEFT)

# Runs at 45 degrees across the page, below the heading and through the body line
WATERMARK = BoundingRectangle(
    r_x0=60,
    r_y0=220,
    r_x1=220,
    r_y1=60,
    r_x2=206,
    r_y2=46,
    r_x3=46,
    r_y3=206,
    coord_origin=CoordOrigin.TOPLEFT,
)


def _cell(text: str, rect: BoundingRectangle, from_ocr: bool) -> TextCell:
    return TextCell(index=0, text=text, orig=text, rect=rect, from_ocr=from_ocr)


# The merge takes another path when the PDF cells outnumber the OCR cells
@pytest.mark.parametrize("footer", [[], ["page 1", "of 2"]])
def test_watermark_only_replaces_its_own_ocr_text(footer: list[str]):
    model = TesseractOcrCliModel(
        enabled=False,
        artifacts_path=None,
        options=TesseractCliOcrOptions(),
        accelerator_options=AcceleratorOptions(),
    )
    heading = BoundingRectangle.from_bounding_box(HEADING)
    body = BoundingRectangle.from_bounding_box(BODY)
    footer_line = BoundingRectangle.from_bounding_box(FOOTER)
    # OCR engines report upright boxes and misread tilted text
    watermark_box = BoundingRectangle.from_bounding_box(WATERMARK.to_bounding_box())

    merged = model._merge_ocr_and_pdf_cells(
        ocr_cells=[
            _cell("heading (OCR)", heading, from_ocr=True),
            _cell("body (OCR)", body, from_ocr=True),
            _cell("DRAFT No.S", watermark_box, from_ocr=True),
        ],
        pdf_cells=[
            _cell("heading (PDF)", heading, from_ocr=False),
            _cell("DRAFT No. 5", WATERMARK, from_ocr=False),
            *(_cell(text, footer_line, from_ocr=False) for text in footer),
        ],
        priority=_MergeCellsPriority.PDF_FIRST,
    )

    assert [c.text for c in merged] == [
        "heading (PDF)",
        "DRAFT No. 5",
        *footer,
        "body (OCR)",
    ]
