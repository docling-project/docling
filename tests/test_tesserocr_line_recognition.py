# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""The tesserocr engine reads every text line it finds.

`TesseractOcrModel` finds the text lines of a page, then reads each line box
on its own. It used to read the box with the page segmentation mode, so
Tesseract segmented the thin strip again as if it were a page. On small,
dense type with bold run-in labels and italic names (a common layout in
taxonomic journals), that returned no text for some lines and dropped the
first words of others. Each
box is now read as a single line.

The fixture (`tests/data/ocr/sources/run_in_labels.png`; regenerate by running
this file as a script) is a synthetic page set in Liberation Serif, 975 px wide
and tagged 300 DPI, so Docling renders it at the 216 DPI it uses for small
scanned pages. Such a page is also classified as a picture by the layout
model, so the test reads the OCR text from `document.texts`, not from the
Markdown export.
"""

import importlib.util
from pathlib import Path

import pytest

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    OcrMode,
    PdfPipelineOptions,
    TesseractOcrOptions,
)
from docling.document_converter import DocumentConverter, ImageFormatOption

pytestmark = pytest.mark.ml_ocr

_FIXTURE = Path("tests/data/ocr/sources/run_in_labels.png")

_LINES = [
    [("b", "Material examined: "), ("r", "CHILE. Valdivia, Isla Teja, 14.V.2003")],
    [
        ("i", "Moreno "),
        ("r", "112/03 (VALD 5531); Niebla, near the old fort, 2.VI.2003"),
    ],
    [("b", "Distribution: "), ("r", "South America (Horak 1980; Garrido & Lopez")],
    [("r", "1995), Australia (Grey 2005; Fuhrer 1985), New Zealand")],
    [
        ("b", "Remarks: "),
        ("i", "Hypholoma australe "),
        ("r", "was described by Horak &"),
    ],
    [("r", "with broadly ellipsoid spores, but the present collections agree")],
    [
        ("r", "Argentina respectively. "),
        ("i", "Hypholoma australe "),
        ("r", "belongs to"),
    ],
    [("b", "Pileus "), ("r", "20-45(-60) mm diam., convex to plane, fleshy;")],
    [("b", "Basidiospores "), ("r", "purplish brown in mass; 6.5-8.5 x 4-5")],
]

_EXPECTED = [
    "Material examined",
    "Distribution:",
    "Remarks:",
    "Argentina respectively",
    "Pileus",
    "Basidiospores",
]


def _generate_fixture() -> None:
    """Regenerate the checked-in fixture. Run this file as a script."""
    from PIL import Image, ImageDraw, ImageFont

    size, width = 21, 975
    fonts = {
        style: ImageFont.truetype(f"LiberationSerif-{name}.ttf", size)
        for style, name in (("r", "Regular"), ("b", "Bold"), ("i", "Italic"))
    }
    line_height = int(size * 1.3)
    img = Image.new("L", (width, line_height * len(_LINES) + 4 * size), 255)
    draw = ImageDraw.Draw(img)
    y = 2 * size
    for line in _LINES:
        x = 2 * size
        for style, text in line:
            draw.text((x, y), text, font=fonts[style], fill=0)
            x += draw.textlength(text, font=fonts[style])
        y += line_height
    img.save(_FIXTURE, dpi=(300, 300))


@pytest.mark.skipif(
    importlib.util.find_spec("tesserocr") is None, reason="needs tesserocr"
)
def test_every_line_is_read() -> None:
    options = PdfPipelineOptions()
    options.do_ocr = True
    options.do_table_structure = False
    options.ocr_options = TesseractOcrOptions(lang=["eng"], mode=OcrMode.FULL_PAGE)
    converter = DocumentConverter(
        format_options={InputFormat.IMAGE: ImageFormatOption(pipeline_options=options)}
    )
    doc = converter.convert(_FIXTURE).document
    text = " ".join(item.text for item in doc.texts)
    missing = [phrase for phrase in _EXPECTED if phrase not in text]
    assert not missing, f"lines not read: {missing}\n{text}"


if __name__ == "__main__":
    _generate_fixture()
