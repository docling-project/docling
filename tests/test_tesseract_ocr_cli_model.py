# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from docling_core.types.doc import BoundingBox, CoordOrigin
from PIL import Image

from docling.datamodel.base_models import (
    DoclingComponentType,
    ErrorItem,
    FailureCategory,
    Page,
)
from docling.datamodel.pipeline_options import TesseractCliOcrOptions
from docling.models.stages.ocr.tesseract_ocr_cli_model import TesseractOcrCliModel

_MODULE = "docling.models.stages.ocr.tesseract_ocr_cli_model"

_TSV_HEADER = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num"
    "\tleft\ttop\twidth\theight\tconf\ttext"
)


class _FakeCompletedProcess:
    def __init__(self, stdout: bytes) -> None:
        self.stdout = stdout


def _tsv(words: list[str]) -> str:
    """Tesseract's `stdout tsv` output: a page row without text, then one row per word."""
    rows = [_TSV_HEADER, "1\t1\t0\t0\t0\t0\t0\t0\t400\t100\t-1\t"]
    for ix, word in enumerate(words, start=1):
        rows.append(f"5\t1\t1\t1\t1\t{ix}\t{ix * 50}\t10\t40\t12\t90\t{word}")
    return "\n".join(rows) + "\n"


def _make_model(*, auto_script: bool = False) -> TesseractOcrCliModel:
    model = TesseractOcrCliModel.__new__(TesseractOcrCliModel)
    model.enabled = True
    model.scale = 1.0
    model.options = TesseractCliOcrOptions()
    model._safe_tesseract_cmd = "tesseract"
    model._safe_tessdata_path = None
    model._auto_script = auto_script
    model._native_codes = ["eng"]
    return model


def _make_page(page_no: int = 2) -> Page:
    backend = MagicMock()
    backend.is_valid.return_value = True
    backend.get_page_image.return_value = Image.new("RGB", (100, 100), color="white")
    page = Page(page_no=page_no)
    page._backend = backend
    return page


def _make_conv_res() -> MagicMock:
    conv_res = MagicMock()
    conv_res.input.file = Path("scan.pdf")
    conv_res.errors = []
    conv_res.timings = {}
    return conv_res


@pytest.mark.parametrize(
    "words",
    [
        ["Price", "N/A", "NA", "None", "null", "nan"],
        ["007", "2024", "12"],
    ],
    ids=["na-like-words", "numeric-words"],
)
def test_recognized_words_are_kept_verbatim(words: list[str]) -> None:
    model = _make_model()

    with patch(
        f"{_MODULE}.subprocess.run",
        return_value=_FakeCompletedProcess(_tsv(words).encode("utf-8")),
    ):
        df = model._run_tesseract("page.png", osd=None)

    assert list(df["text"]) == words


def test_run_tesseract_captures_stderr() -> None:
    model = _make_model()

    with patch(
        f"{_MODULE}.subprocess.run",
        return_value=_FakeCompletedProcess(_tsv(["ok"]).encode("utf-8")),
    ) as mock_run:
        model._run_tesseract("page.png", osd=None)

    assert mock_run.call_args.kwargs.get("capture_output") is True


def test_ocr_failure_records_error_item_and_logs_page_no(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = _make_model(auto_script=False)
    page = _make_page(page_no=2)
    conv_res = _make_conv_res()
    rect = BoundingBox(l=0, t=0, r=100, b=100, coord_origin=CoordOrigin.TOPLEFT)

    ocr_exc = subprocess.CalledProcessError(
        returncode=1,
        cmd=["tesseract", "page.png", "stdout", "tsv"],
        stderr=b"libpng error: Out of memory\n",
    )

    with (
        patch.object(model, "get_ocr_rects", return_value=[rect]),
        patch.object(model, "_perform_osd", side_effect=ocr_exc),
        patch.object(model, "_run_tesseract", side_effect=ocr_exc),
        patch.object(model, "post_process_cells"),
        caplog.at_level(logging.ERROR, logger=_MODULE),
    ):
        pages = list(model(conv_res, [page]))

    assert pages == [page]
    assert len(conv_res.errors) == 1
    err = conv_res.errors[0]
    assert isinstance(err, ErrorItem)
    assert err.component_type == DoclingComponentType.MODEL
    assert err.module_name == "TesseractOcrCliModel"
    assert err.category == FailureCategory.INFERENCE_FAILURE
    assert err.page_no == 2
    assert "Out of memory" in err.error_message
    assert "page: 2" in caplog.text
    assert "Out of memory" in caplog.text


def test_osd_failure_in_auto_script_records_error_item() -> None:
    model = _make_model(auto_script=True)
    page = _make_page(page_no=3)
    conv_res = _make_conv_res()
    rect = BoundingBox(l=0, t=0, r=100, b=100, coord_origin=CoordOrigin.TOPLEFT)

    osd_exc = subprocess.CalledProcessError(
        returncode=1,
        cmd=["tesseract", "--psm", "0", "-l", "osd", "page.png", "stdout"],
        stderr=b"Error during OSD\n",
    )

    with (
        patch.object(model, "get_ocr_rects", return_value=[rect]),
        patch.object(model, "_perform_osd", side_effect=osd_exc),
        patch.object(model, "_run_tesseract") as mock_run_tess,
        patch.object(model, "post_process_cells"),
    ):
        pages = list(model(conv_res, [page]))

    assert pages == [page]
    mock_run_tess.assert_not_called()
    assert len(conv_res.errors) == 1
    err = conv_res.errors[0]
    assert err.component_type == DoclingComponentType.MODEL
    assert err.module_name == "TesseractOcrCliModel"
    assert err.category == FailureCategory.INFERENCE_FAILURE
    assert err.page_no == 3
    assert "Error during OSD" in err.error_message


def test_osd_failure_non_auto_script_with_successful_ocr_records_no_error() -> None:
    model = _make_model(auto_script=False)
    page = _make_page(page_no=2)
    conv_res = _make_conv_res()
    rect = BoundingBox(l=0, t=0, r=100, b=100, coord_origin=CoordOrigin.TOPLEFT)

    osd_exc = subprocess.CalledProcessError(
        returncode=1,
        cmd=["tesseract", "--psm", "0", "-l", "osd", "page.png", "stdout"],
        stderr=b"OSD failed\n",
    )

    with (
        patch.object(model, "get_ocr_rects", return_value=[rect]),
        patch.object(model, "_perform_osd", side_effect=osd_exc),
        patch(
            f"{_MODULE}.subprocess.run",
            return_value=_FakeCompletedProcess(_tsv(["hello"]).encode("utf-8")),
        ),
        patch.object(model, "post_process_cells"),
    ):
        pages = list(model(conv_res, [page]))

    assert pages == [page]
    assert conv_res.errors == []
