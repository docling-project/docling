# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""The record of the orientation chosen for each OCR region.

Pure Python, so it runs in the core lane; the Tesseract models' use of it is
tested in `test_tesseract_ocr_model.py` and `test_tesseract_osd_confidence.py`.
"""

import pytest
from docling_core.types.doc import BoundingBox, Orientation

from docling.models.stages.ocr.tesseract_utils import (
    orientation_decision,
    parse_tesseract_version,
)

pytestmark = pytest.mark.xfail(
    strict=True, reason="OCR orientation record not implemented yet"
)

_REGION = BoundingBox(l=0, t=0, r=612, b=792)


def _decide(
    reported_angle,
    reported_confidence=None,
    upright_score=None,
    turned_score=None,
    applied_angle=0,
):
    return orientation_decision(
        engine="tesserocr",
        engine_version="5.5.4",
        region=_REGION,
        reported_angle=reported_angle,
        reported_confidence=reported_confidence,
        upright_score=upright_score,
        turned_score=turned_score,
        applied_angle=applied_angle,
    )


@pytest.mark.parametrize(
    "text, version",
    [
        pytest.param(
            "tesseract 5.5.4\n leptonica-1.87.0\n  libjpeg 6b", "5.5.4", id="tesserocr"
        ),
        pytest.param("tesseract 5.5.4", "5.5.4", id="cli"),
        pytest.param("tesseract XXX", None, id="cli-fallback"),
        pytest.param("", None, id="empty"),
    ],
)
def test_tesseract_version_is_parsed(text, version):
    assert parse_tesseract_version(text) == version


def test_detection_failed_is_read_once():
    decision = _decide(reported_angle=None)

    assert decision.reported_angle is None
    assert decision.reported_confidence is None
    assert decision.scores == []
    assert decision.applied_angle == Orientation.ROT_0
    assert decision.outcome == "read_once"


def test_reported_upright_is_read_once():
    decision = _decide(reported_angle=0, reported_confidence=12.3)

    assert decision.reported_angle == Orientation.ROT_0
    assert decision.reported_confidence == 12.3
    assert decision.scores == []
    assert decision.outcome == "read_once"


def test_turned_reading_wins():
    decision = _decide(
        reported_angle=180,
        reported_confidence=4.7,
        upright_score=210.0,
        turned_score=930.5,
        applied_angle=180,
    )

    assert (decision.engine, decision.engine_version) == ("tesserocr", "5.5.4")
    assert decision.region == _REGION
    assert decision.reported_angle == Orientation.ROT_180
    assert [(s.angle, s.score) for s in decision.scores] == [
        (Orientation.ROT_0, 210.0),
        (Orientation.ROT_180, 930.5),
    ]
    assert decision.applied_angle == Orientation.ROT_180
    assert decision.outcome == "turned_won"


def test_upright_reading_wins():
    decision = _decide(
        reported_angle=90, upright_score=800.0, turned_score=400.0, applied_angle=0
    )

    assert decision.reported_angle == Orientation.ROT_90
    assert [s.angle for s in decision.scores] == [Orientation.ROT_0, Orientation.ROT_90]
    assert decision.applied_angle == Orientation.ROT_0
    assert decision.outcome == "upright_won"


def test_equal_readings_are_a_tie():
    """As for the 270 degree fixtures: vertical lines read equally well both ways."""
    decision = _decide(
        reported_angle=270, upright_score=400.0, turned_score=400.0, applied_angle=0
    )

    assert decision.reported_angle == Orientation.ROT_270
    assert decision.applied_angle == Orientation.ROT_0
    assert decision.outcome == "tie"
