# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tesseract's orientation result is applied only when it is confident.

On upright scans with little or degraded text, Tesseract's orientation and
script detection (OSD) can report 180 degrees at a confidence near 0. Both
Tesseract engines used to rotate the page on any result, so such a page was
read upside down and came out as garbage. A turned page with a full line of
text scores above 10 (the rotated PNG fixtures here score 10.7-11.1), and the
two-line `ocr_test_rotated_*.pdf` pages score 2.8-3.1 at Docling's render.

The CLI half parses OSD output exactly as `tesseract --psm 0` prints it; the
last test runs the real OSD on a turned fixture.
"""

import io
import shutil

import pandas as pd
import pytest

from docling.datamodel.pipeline_options import (
    TesseractCliOcrOptions,
    TesseractOcrOptions,
)
from docling.models.stages.ocr.tesseract_ocr_cli_model import _parse_orientation
from docling.models.stages.ocr.tesseract_utils import confident_tesseract_orientation

pytestmark = pytest.mark.ml_ocr


def _osd(degrees: int, confidence: float) -> pd.DataFrame:
    """OSD output as `tesseract --psm 0 -l osd` prints it, read like the CLI model."""
    text = (
        "Page number: 0\n"
        f"Orientation in degrees: {degrees}\n"
        f"Rotate: {(360 - degrees) % 360}\n"
        f"Orientation confidence: {confidence:.2f}\n"
        "Script: Latin\n"
        "Script confidence: 2.00\n"
    )
    return pd.read_csv(io.StringIO(text), sep=":", header=None, names=["key", "value"])


def test_default_threshold_is_shared_by_both_engines() -> None:
    cli = TesseractCliOcrOptions().orientation_min_confidence
    assert cli == TesseractOcrOptions().orientation_min_confidence
    assert 1.68 < cli < 2.83


@pytest.mark.parametrize("confidence", [0.30, 1.68])
def test_unsure_180_keeps_an_upright_page(confidence: float) -> None:
    # Confidences measured on upright scanned pages that OSD called 180.
    assert _parse_orientation(_osd(180, confidence), 2.0) == 0
    assert confident_tesseract_orientation("180", confidence, 2.0) == 0


@pytest.mark.parametrize(("degrees", "expected"), [(90, 270), (180, 180), (270, 90)])
def test_confident_result_still_rotates(degrees: int, expected: int) -> None:
    assert _parse_orientation(_osd(degrees, 2.83), 2.0) == expected


def test_threshold_zero_restores_the_old_behaviour() -> None:
    assert _parse_orientation(_osd(180, 0.30), 0.0) == 180


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="needs tesseract")
def test_real_osd_on_a_turned_page_passes_the_default() -> None:
    import subprocess
    from pathlib import Path

    image = Path("tests/data/ocr/sources/rotated_180_dense_text.png")
    out = subprocess.run(
        ["tesseract", str(image), "stdout", "--psm", "0", "-l", "osd"],
        capture_output=True,
        check=True,
    ).stdout.decode()
    df = pd.read_csv(io.StringIO(out), sep=":", header=None, names=["key", "value"])
    default = TesseractCliOcrOptions().orientation_min_confidence
    assert _parse_orientation(df, default) == 180


@pytest.mark.xfail(strict=True, reason="IndexError without a confidence line")
def test_missing_confidence_keeps_the_old_behaviour() -> None:
    # OSD output with no "Orientation confidence" line, as
    # test_tesseract_ocr_cli_dpi.py fakes it, rotates as it did before.
    df = pd.DataFrame({"key": ["Orientation in degrees"], "value": ["90"]})
    assert _parse_orientation(df, 2.0) == 270
