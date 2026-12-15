# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Real Tesseract reads a region that OSD calls turned both ways.

The scoring and choice tests need no Tesseract binary and live in
`test_tesseract_orientation_confidence.py`, which runs in the core lane.
"""

import io
import re
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from docling_core.types.doc import Orientation
from PIL import Image, ImageDraw, ImageFont

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import (
    OcrMode,
    PdfPipelineOptions,
    TesseractCliOcrOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.models.stages.ocr.tesseract_ocr_cli_model import (
    TesseractOcrCliModel,
    _parse_orientation,
)

pytestmark = [
    pytest.mark.ml_ocr,
    pytest.mark.skipif(shutil.which("tesseract") is None, reason="needs tesseract"),
]

_LINES = (
    "Pileus convex, brown, smooth.",
    "Lamellae free, crowded, pink.",
    "Stipe white, with a ring.",
)


def test_real_osd_on_a_turned_page() -> None:
    image = Path("tests/data/ocr/sources/rotated_180_dense_text.png")
    out = subprocess.run(
        ["tesseract", str(image), "stdout", "--psm", "0", "-l", "osd"],
        capture_output=True,
        check=True,
    ).stdout.decode()
    df = pd.read_csv(io.StringIO(out), sep=":", header=None, names=["key", "value"])
    assert _parse_orientation(df) == 180


def _osd_180(model: TesseractOcrCliModel, filename: str) -> pd.DataFrame:
    """OSD's answer for an upright scan it misreads, as the CLI model parses it."""
    text = (
        "Page number: 0\n"
        "Orientation in degrees: 180\n"
        "Rotate: 180\n"
        "Orientation confidence: 0.30\n"
        "Script: Latin\n"
        "Script confidence: 2.00\n"
    )
    return pd.read_csv(io.StringIO(text), sep=":", header=None, names=["key", "value"])


@pytest.mark.parametrize(
    "upright",
    [
        pytest.param(True, id="upright"),
        pytest.param(False, id="turned"),
    ],
)
def test_region_osd_calls_turned_is_read_the_right_way_up(
    tmp_path: Path, upright: bool
) -> None:
    image = Image.new("RGB", (900, 300), "white")
    ImageDraw.Draw(image).multiline_text(
        (40, 40),
        "\n".join(_LINES),
        fill="black",
        font=ImageFont.load_default(size=40),
        spacing=20,
    )
    if not upright:
        image = image.rotate(180)
    source = tmp_path / "page.pdf"
    image.save(source)

    options = PdfPipelineOptions(do_ocr=True, do_table_structure=False)
    options.ocr_options = TesseractCliOcrOptions(lang=["eng"], mode=OcrMode.FULL_PAGE)
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    with patch.object(
        TesseractOcrCliModel, "_perform_osd", autospec=True, side_effect=_osd_180
    ):
        result = converter.convert(source)

    assert result.status == ConversionStatus.SUCCESS
    text = result.document.export_to_text()
    # Layout analysis still sees a turned page upside down, so it may order and
    # split its lines differently; every word must be read the right way up.
    for word in " ".join(_LINES).split():
        assert word in text


def test_blank_page_osd_calls_turned_converts_without_text(tmp_path: Path) -> None:
    source = tmp_path / "blank.pdf"
    Image.new("RGB", (900, 300), "white").save(source)

    options = PdfPipelineOptions(do_ocr=True, do_table_structure=False)
    options.ocr_options = TesseractCliOcrOptions(lang=["eng"], mode=OcrMode.FULL_PAGE)
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    with patch.object(
        TesseractOcrCliModel, "_perform_osd", autospec=True, side_effect=_osd_180
    ):
        result = converter.convert(source)

    assert result.status == ConversionStatus.SUCCESS
    assert result.document.export_to_text().strip() == ""


# The record of the orientation decision, in the converted document.


def _text_page(upright: bool) -> Image.Image:
    image = Image.new("RGB", (900, 300), "white")
    ImageDraw.Draw(image).multiline_text(
        (40, 40),
        "\n".join(_LINES),
        fill="black",
        font=ImageFont.load_default(size=40),
        spacing=20,
    )
    return image if upright else image.rotate(180)


def _convert_with_osd_180(source: Path):
    options = PdfPipelineOptions(do_ocr=True, do_table_structure=False)
    options.ocr_options = TesseractCliOcrOptions(lang=["eng"], mode=OcrMode.FULL_PAGE)
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    with patch.object(
        TesseractOcrCliModel, "_perform_osd", autospec=True, side_effect=_osd_180
    ):
        result = converter.convert(source)
    assert result.status == ConversionStatus.SUCCESS
    return result


_RECORD_XFAIL = pytest.mark.xfail(
    strict=True, reason="OCR orientation record not implemented yet"
)


@_RECORD_XFAIL
@pytest.mark.parametrize(
    "upright, applied, outcome",
    [
        pytest.param(True, Orientation.ROT_0, "upright_won", id="upright"),
        pytest.param(False, Orientation.ROT_180, "turned_won", id="turned"),
    ],
)
def test_converted_document_records_the_decision(
    tmp_path: Path, upright: bool, applied: Orientation, outcome: str
) -> None:
    source = tmp_path / "page.pdf"
    _text_page(upright).save(source)

    result = _convert_with_osd_180(source)

    [page] = result.document.pages.values()
    assert page.ocr_orientation is not None and len(page.ocr_orientation) == 1
    decision = page.ocr_orientation[0]
    assert decision.engine == "tesseract"
    assert re.fullmatch(r"\d+\.\d+(\.\d+)?\S*", decision.engine_version or "")
    assert decision.reported_angle == Orientation.ROT_180
    assert decision.reported_confidence == 0.30
    assert [s.angle for s in decision.scores] == [
        Orientation.ROT_0,
        Orientation.ROT_180,
    ]
    assert decision.applied_angle == applied
    assert decision.outcome == outcome
    # The record survives export and reload.
    exported = result.document.export_to_dict()["pages"]
    assert next(iter(exported.values()))["ocr_orientation"][0]["outcome"] == outcome


@_RECORD_XFAIL
def test_converted_blank_page_records_a_tie(tmp_path: Path) -> None:
    source = tmp_path / "blank.pdf"
    Image.new("RGB", (900, 300), "white").save(source)

    result = _convert_with_osd_180(source)

    [page] = result.document.pages.values()
    assert page.ocr_orientation is not None and len(page.ocr_orientation) == 1
    decision = page.ocr_orientation[0]
    assert [s.score for s in decision.scores] == [0.0, 0.0]
    assert decision.outcome == "tie"
