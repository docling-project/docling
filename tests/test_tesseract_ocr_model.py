# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import sys
import threading
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from docling.backend.image_backend import ImageDocumentBackend
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import InputFormat, Page
from docling.datamodel.document import ConversionResult, InputDocument
from docling.datamodel.pipeline_options import OcrMode, TesseractOcrOptions
from docling.models.stages.ocr.tesseract_ocr_model import TesseractOcrModel


class _Reader:
    """Keeps its page segmentation mode as a tesserocr reader does."""

    def __init__(self, psm=3, **kwargs):
        self._psm = psm

    def End(self):
        pass

    def GetPageSegMode(self):
        return self._psm

    def SetPageSegMode(self, psm):
        self._psm = psm


class _OcrReader(_Reader):
    """Reads one text line with tesserocr's 0-100 mean confidence."""

    def SetImage(self, image):
        pass

    def DetectOrientationScript(self):
        return {"orient_deg": 0, "orient_conf": 10.0, "script_name": "Latin"}

    def GetComponentImages(self, level, text_only):
        return [(None, {"x": 30, "y": 30, "w": 300, "h": 60}, 0, 0)]

    def SetRectangle(self, left, top, width, height):
        pass

    def GetUTF8Text(self):
        return "Hello world\n"

    def MeanTextConf(self):
        return 42


def _fake_tesserocr(get_languages, reader=_Reader):
    return SimpleNamespace(
        OEM=SimpleNamespace(DEFAULT=0),
        PSM=SimpleNamespace(AUTO=3, OSD_ONLY=0, SINGLE_LINE=7),
        RIL=SimpleNamespace(TEXTLINE=2),
        PyTessBaseAPI=lambda **kwargs: reader(**kwargs),
        get_languages=get_languages,
        tesseract_version=lambda: "test",
    )


def test_language_discovery_uses_configured_tessdata_path(monkeypatch):
    calls = []

    def get_languages(*args, **kwargs):
        calls.append((args, kwargs))
        return "/custom/tessdata", ["eng", "osd"]

    monkeypatch.setitem(sys.modules, "tesserocr", _fake_tesserocr(get_languages))

    model = TesseractOcrModel(
        enabled=True,
        artifacts_path=None,
        options=TesseractOcrOptions(path="/custom/tessdata", lang=["eng"]),
        accelerator_options=AcceleratorOptions(),
    )

    assert calls == [((), {"path": "/custom/tessdata"})]
    del model


def test_language_discovery_without_path_uses_default(monkeypatch):
    calls = []

    def get_languages(*args, **kwargs):
        calls.append((args, kwargs))
        return "/default/tessdata", ["eng", "osd"]

    monkeypatch.setitem(sys.modules, "tesserocr", _fake_tesserocr(get_languages))

    model = TesseractOcrModel(
        enabled=True,
        artifacts_path=None,
        options=TesseractOcrOptions(lang=["eng"]),
        accelerator_options=AcceleratorOptions(),
    )

    assert calls == [((), {})]
    del model


def test_cell_confidence_is_scaled_to_unit_range(monkeypatch, tmp_path):
    monkeypatch.setitem(
        sys.modules,
        "tesserocr",
        _fake_tesserocr(lambda **kwargs: ("/tessdata", ["eng", "osd"]), _OcrReader),
    )
    model = TesseractOcrModel(
        enabled=True,
        artifacts_path=None,
        options=TesseractOcrOptions(lang=["eng"], mode=OcrMode.FULL_PAGE),
        accelerator_options=AcceleratorOptions(),
    )

    image_path = tmp_path / "page.png"
    Image.new("RGB", (200, 100), "white").save(image_path)
    in_doc = InputDocument(
        path_or_stream=image_path,
        format=InputFormat.IMAGE,
        backend=ImageDocumentBackend,
    )
    conv_res = ConversionResult(input=in_doc)
    page_backend = in_doc._backend.load_page(0)
    page = Page(page_no=0, size=page_backend.get_size())
    page._backend = page_backend

    list(model(conv_res, [page]))

    assert page.parsed_page is not None
    cells = page.parsed_page.textline_cells
    assert [cell.confidence for cell in cells] == [pytest.approx(0.42)]
    assert conv_res.confidence.pages[0].ocr_score == pytest.approx(0.42)
    del model


class _LastImageReader(_OcrReader):
    """Like one tesserocr reader: it reads text from the image set last."""

    def SetImage(self, image):
        self._image = image
        # Give a concurrent call time to set its own image.
        time.sleep(0.05)

    def GetUTF8Text(self):
        return f"width {self._image.width}\n"


def _image_page(tmp_path, name, width):
    image_path = tmp_path / f"{name}.png"
    Image.new("RGB", (width, 100), "white").save(image_path)
    in_doc = InputDocument(
        path_or_stream=image_path,
        format=InputFormat.IMAGE,
        backend=ImageDocumentBackend,
    )
    page_backend = in_doc._backend.load_page(0)
    page = Page(page_no=0, size=page_backend.get_size())
    page._backend = page_backend
    return ConversionResult(input=in_doc), page


def test_concurrent_calls_read_their_own_page(monkeypatch, tmp_path):
    # Conversions that run at the same time share one cached pipeline, so they
    # call the same model, and with it the same tesserocr readers.
    monkeypatch.setitem(
        sys.modules,
        "tesserocr",
        _fake_tesserocr(
            lambda **kwargs: ("/tessdata", ["eng", "osd"]), _LastImageReader
        ),
    )
    model = TesseractOcrModel(
        enabled=True,
        artifacts_path=None,
        options=TesseractOcrOptions(lang=["eng"], mode=OcrMode.FULL_PAGE),
        accelerator_options=AcceleratorOptions(),
    )
    inputs = [_image_page(tmp_path, "narrow", 200), _image_page(tmp_path, "wide", 300)]
    start = threading.Barrier(len(inputs))

    def run_ocr(conv_res, page):
        start.wait()
        list(model(conv_res, [page]))

    threads = [threading.Thread(target=run_ocr, args=item) for item in inputs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    texts = [
        [cell.text for cell in page.parsed_page.textline_cells] for _, page in inputs
    ]
    assert texts == [["width 600"], ["width 900"]]


class _ModeRecordingReader(_OcrReader):
    """Records the mode in effect when lines are found and when one is read."""

    events: list[tuple[str, int]] = []

    def GetComponentImages(self, level, text_only):
        self.events.append(("find lines", self._psm))
        return super().GetComponentImages(level, text_only)

    def GetUTF8Text(self):
        self.events.append(("read line", self._psm))
        return super().GetUTF8Text()


@pytest.mark.parametrize(("psm", "page_mode"), [(None, 3), (6, 6)])
def test_lines_are_found_in_page_mode_and_read_as_single_lines(
    monkeypatch, tmp_path, psm, page_mode
):
    # Read in the page mode, a thin line strip is segmented again as if it
    # were a page, which can drop the line or its first words.
    monkeypatch.setitem(
        sys.modules,
        "tesserocr",
        _fake_tesserocr(
            lambda **kwargs: ("/tessdata", ["eng", "osd"]), _ModeRecordingReader
        ),
    )
    monkeypatch.setattr(_ModeRecordingReader, "events", [])
    model = TesseractOcrModel(
        enabled=True,
        artifacts_path=None,
        options=TesseractOcrOptions(lang=["eng"], mode=OcrMode.FULL_PAGE, psm=psm),
        accelerator_options=AcceleratorOptions(),
    )

    # Two pages: the second must find its lines in the page mode again.
    for name in ("first", "second"):
        conv_res, page = _image_page(tmp_path, name, 200)
        list(model(conv_res, [page]))

    assert (
        _ModeRecordingReader.events
        == [
            ("find lines", page_mode),
            ("read line", 7),
        ]
        * 2
    )
    del model
