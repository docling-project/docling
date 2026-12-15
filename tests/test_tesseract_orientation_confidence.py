# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""A region that Tesseract's orientation check calls turned is read both ways.

On upright scans with little or degraded text, Tesseract's orientation and
script detection (OSD) can report 180 degrees at a confidence near 0. Both
Tesseract engines used to rotate the region on any result, so such a page was
read upside down and came out as garbage. OSD's confidence is not calibrated
across text density: the two-line `ocr_test_rotated_*.pdf` pages, which are
really turned, score only 2.8-3.1. So no threshold on it separates the two.

Instead, when OSD reports a non-zero angle, the region is read both as it is
and turned, and the reading with more confidently read text is kept. On
upright journal scans that OSD called turned (at confidences from 0.30 to 2.95),
the turned reading scored half the upright one or less.

These tests need no Tesseract binary; `test_tesseract_osd_confidence.py` runs
the real one.
"""

import io

import pandas as pd
import pytest

from docling.datamodel.pipeline_options import (
    TesseractCliOcrOptions,
    TesseractOcrOptions,
)
from docling.models.stages.ocr.tesseract_ocr_cli_model import _parse_orientation
from docling.models.stages.ocr.tesseract_utils import (
    choose_orientation,
    reading_score,
)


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


@pytest.mark.parametrize("options", [TesseractCliOcrOptions, TesseractOcrOptions])
def test_no_confidence_threshold_option(options: type) -> None:
    assert "orientation_min_confidence" not in options.model_fields


@pytest.mark.parametrize(("degrees", "expected"), [(0, 0), (90, 270), (180, 180)])
@pytest.mark.parametrize("confidence", [0.30, 1.68, 10.95])
def test_osd_answer_is_reported_at_any_confidence(
    degrees: int, expected: int, confidence: float
) -> None:
    # Whether to act on it is decided by reading the region both ways.
    assert _parse_orientation(_osd(degrees, confidence)) == expected


def test_missing_confidence_line_is_read_too() -> None:
    # OSD output with no "Orientation confidence" line, as
    # test_tesseract_ocr_cli_dpi.py fakes it.
    df = pd.DataFrame({"key": ["Orientation in degrees"], "value": ["90"]})
    assert _parse_orientation(df) == 270


def test_score_counts_characters_weighted_by_confidence() -> None:
    assert reading_score([("Agaricus", 1.0), ("sp.", 0.5)]) == pytest.approx(9.5)


def test_score_ignores_blanks_and_negative_confidence() -> None:
    # Tesseract's TSV gives -1 for rows that are not words.
    assert reading_score([]) == 0.0
    assert reading_score([("   ", 1.0), ("word", -0.01)]) == 0.0
    assert reading_score([("  ab ", 1.0)]) == pytest.approx(2.0)


def test_upright_reading_wins_when_it_scores_higher() -> None:
    assert choose_orientation(180, upright_score=40.0, turned_score=3.0) == 0


def test_turned_reading_wins_when_it_scores_higher() -> None:
    assert choose_orientation(180, upright_score=3.0, turned_score=40.0) == 180
    assert choose_orientation(270, upright_score=0.0, turned_score=1.0) == 270


@pytest.mark.xfail(strict=True, reason="a tie still keeps OSD's answer")
def test_a_tie_keeps_the_region_as_it_is() -> None:
    # Rotating on a coin flip only transforms the region. Real ties: a region
    # with no text, and a page turned 270 degrees, whose vertical lines
    # Tesseract reads equally well either way (the `*_rotated_270` fixtures
    # score exactly the same both ways).
    assert choose_orientation(90, upright_score=0.0, turned_score=0.0) == 0
    assert choose_orientation(90, upright_score=76.0, turned_score=76.0) == 0


def test_no_reported_turn_means_no_rotation() -> None:
    assert choose_orientation(0, upright_score=0.0, turned_score=50.0) == 0
