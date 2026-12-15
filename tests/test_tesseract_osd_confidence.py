# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Real Tesseract OSD on a turned page clears the default confidence threshold.

The parsing and threshold tests need no Tesseract binary and live in
`test_tesseract_orientation_confidence.py`, which runs in the core lane.
"""

import io
import shutil

import pandas as pd
import pytest

from docling.datamodel.pipeline_options import TesseractCliOcrOptions
from docling.models.stages.ocr.tesseract_ocr_cli_model import _parse_orientation

pytestmark = pytest.mark.ml_ocr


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
