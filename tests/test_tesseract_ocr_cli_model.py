# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import os
import sys
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from docling_core.types.doc import Size
from PIL import Image

from docling.backend.noop_backend import NoOpBackend
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import FailureCategory, InputFormat, Page
from docling.datamodel.document import ConversionResult, InputDocument
from docling.datamodel.pipeline_options import OcrMode, TesseractCliOcrOptions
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


@pytest.mark.parametrize(
    "words",
    [
        ["Price", "N/A", "NA", "None", "null", "nan"],
        ["007", "2024", "12"],
    ],
    ids=["na-like-words", "numeric-words"],
)
def test_recognized_words_are_kept_verbatim(words: list[str]) -> None:
    model = TesseractOcrCliModel.__new__(TesseractOcrCliModel)
    model.options = TesseractCliOcrOptions()
    model._safe_tesseract_cmd = "tesseract"
    model._safe_tessdata_path = None
    model._auto_script = False
    model._native_codes = ["eng"]

    with patch(
        f"{_MODULE}.subprocess.run",
        return_value=_FakeCompletedProcess(_tsv(words).encode("utf-8")),
    ):
        df = model._run_tesseract("page.png", osd=None)

    assert list(df["text"]) == words


# --- a tesseract program that does not answer one of its calls ---------------

_needs_sh = pytest.mark.skipif(
    sys.platform == "win32", reason="the fake tesseract program is a shell script"
)

_FAKE_TESSERACT = """\
#!/bin/sh
case "$*" in
  *"{hangs_on}"*) echo $$ > "{pid_file}"; exec sleep 30 ;;
  --version) echo "tesseract 5.5.0" ;;
  --list-langs) printf 'List of available languages (2):\\neng\\nosd\\n' ;;
  *"--psm 0"*) printf 'Orientation in degrees: 0\\nScript: Latin\\n' ;;
  *) cat "{tsv_file}" ;;
esac
"""


def _fake_tesseract(tmp_path: Path, hangs_on: str) -> tuple[Path, Path]:
    """Return the program and the file that gets the pid of the hanging call."""
    pid_file = tmp_path / "pid"
    tsv_file = tmp_path / "words.tsv"
    tsv_file.write_text(_tsv(["hello"]))
    program = tmp_path / "tesseract"
    program.write_text(
        _FAKE_TESSERACT.format(hangs_on=hangs_on, pid_file=pid_file, tsv_file=tsv_file)
    )
    program.chmod(0o755)
    return program, pid_file


def _build(program: Path, lang: list[str]) -> TesseractOcrCliModel:
    return TesseractOcrCliModel(
        enabled=True,
        artifacts_path=None,
        options=TesseractCliOcrOptions(
            tesseract_cmd=str(program), lang=lang, mode=OcrMode.FULL_PAGE
        ),
        accelerator_options=AcceleratorOptions(),
    )


def _assert_process_is_gone(pid_file: Path) -> None:
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


@_needs_sh
@pytest.mark.parametrize("hangs_on", ["--version", "--list-langs"])
def test_setup_call_that_hangs_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hangs_on: str
) -> None:
    program, pid_file = _fake_tesseract(tmp_path, hangs_on)
    monkeypatch.setattr(f"{_MODULE}.TESSERACT_TIMEOUT_S", 1)

    with pytest.raises(RuntimeError, match=r"Tesseract is not available.*timed out"):
        _build(program, lang=["eng"])

    _assert_process_is_gone(pid_file)


@_needs_sh
@pytest.mark.parametrize(
    ("hangs_on", "lang", "expected_text"),
    [
        pytest.param("stdout tsv", ["eng"], [], id="recognition"),
        pytest.param("--psm 0", ["eng"], ["hello"], id="orientation"),
        pytest.param("--psm 0", [], [], id="script-detection"),
    ],
)
def test_page_call_that_hangs_is_stopped_and_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hangs_on: str,
    lang: list[str],
    expected_text: list[str],
) -> None:
    """The page is kept, and the caller can see that its text may be incomplete."""
    program, pid_file = _fake_tesseract(tmp_path, hangs_on)
    model = _build(program, lang)
    monkeypatch.setattr(f"{_MODULE}.TESSERACT_TIMEOUT_S", 1)
    page = Page(page_no=3, size=Size(width=200, height=100))
    page._backend = Mock()
    page._backend.get_page_image.return_value = Image.new("RGB", (600, 300), "white")
    conv_res = ConversionResult(
        input=InputDocument(
            path_or_stream=BytesIO(b"scan"),
            format=InputFormat.IMAGE,
            backend=NoOpBackend,
            filename="scan.png",
        )
    )

    pages = list(model(conv_res, [page]))

    assert pages == [page]
    assert [cell.text for cell in page.cells] == expected_text
    assert [(e.page_no, e.category) for e in conv_res.errors] == [
        (3, FailureCategory.INFERENCE_FAILURE)
    ]
    assert "time limit of 1s" in conv_res.errors[0].error_message
    _assert_process_is_gone(pid_file)
