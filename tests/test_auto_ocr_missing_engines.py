# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""What the auto engine says when it can find nothing to run.

Every candidate is tried and rejected with a reason, so the warning that closes
the search should carry those reasons instead of pointing at the docs. Before,
only the language-mismatch branch listed them; the far more common "nothing
installed" branch said "Please review the install details" while holding the
same information.
"""

import logging
import sys

import pytest

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.pipeline_options import OcrAutoOptions
from docling.models.stages.ocr.auto_ocr_model import OcrAutoModel

pytestmark = pytest.mark.ml_ocr

_CANDIDATE_MODULES = (
    "ocrmac",
    "nemotron_ocr",
    "onnxruntime",
    "rapidocr",
    "easyocr",
    "torch",
)


def _build_with_nothing_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Construct the auto engine in an environment where every candidate is missing."""
    for module in _CANDIDATE_MODULES:
        monkeypatch.setitem(sys.modules, module, None)
    OcrAutoModel(
        enabled=True,
        artifacts_path=None,
        options=OcrAutoOptions(),
        accelerator_options=AcceleratorOptions(device="cpu", num_threads=4),
    )


def test_warning_names_the_candidates_it_rejected(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        _build_with_nothing_installed(monkeypatch)

    text = "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    )
    assert "No OCR engine found" in text
    # The reasons were already collected; they must reach the user.
    assert "Candidates tried:" in text
    assert "rapidocr" in text
    assert "easyocr" in text
