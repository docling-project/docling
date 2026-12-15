# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import sys
import threading
import time
from types import SimpleNamespace

import pytest
from docling_core.types.doc import BoundingBox, Orientation
from PIL import Image

from docling.backend.image_backend import ImageDocumentBackend
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import InputFormat, Page
from docling.datamodel.document import ConversionResult, InputDocument
from docling.datamodel.pipeline_options import OcrMode, TesseractOcrOptions
from docling.models.stages.ocr.tesseract_ocr_model import TesseractOcrModel


class _Reader:
    def End(self):
        pass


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


def _fake_tesserocr(get_languages, reader=_Reader, version="test"):
    return SimpleNamespace(
        OEM=SimpleNamespace(DEFAULT=0),
        PSM=SimpleNamespace(AUTO=3, OSD_ONLY=0),
        RIL=SimpleNamespace(TEXTLINE=2),
        PyTessBaseAPI=lambda **kwargs: reader(),
        get_languages=get_languages,
        tesseract_version=lambda: version,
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


class _MarkedPageReader(_OcrReader):
    """Reads well only an image whose dark mark is at the top left, as when upright.

    Its orientation check reports `osd_degrees`, as OSD can for an upright scan.
    """

    osd_degrees = 180
    reads: list[str] = []

    def SetImage(self, image):
        self._image = image

    def DetectOrientationScript(self):
        return {
            "orient_deg": self.osd_degrees,
            "orient_conf": 0.30,
            "script_name": "Latin",
        }

    def _upright(self):
        return self._image.convert("L").getpixel((2, 2)) < 128

    def GetComponentImages(self, level, text_only):
        _MarkedPageReader.reads.append("upright" if self._upright() else "turned")
        return super().GetComponentImages(level, text_only)

    def GetUTF8Text(self):
        return "Agaricus campestris\n" if self._upright() else "~:;l1| ,'\n"

    def MeanTextConf(self):
        return 90 if self._upright() else 10


def _marked_page(tmp_path, upright):
    image = Image.new("RGB", (400, 200), "white")
    mark = (0, 0, 40, 40) if upright else (360, 160, 400, 200)
    image.paste((0, 0, 0), mark)
    image_path = tmp_path / ("upright.png" if upright else "turned.png")
    image.save(image_path)
    in_doc = InputDocument(
        path_or_stream=image_path,
        format=InputFormat.IMAGE,
        backend=ImageDocumentBackend,
    )
    page_backend = in_doc._backend.load_page(0)
    page = Page(page_no=0, size=page_backend.get_size())
    page._backend = page_backend
    return ConversionResult(input=in_doc), page


def _marked_reader_model(monkeypatch, osd_degrees):
    monkeypatch.setattr(_MarkedPageReader, "osd_degrees", osd_degrees)
    monkeypatch.setattr(_MarkedPageReader, "reads", [])
    monkeypatch.setitem(
        sys.modules,
        "tesserocr",
        _fake_tesserocr(
            lambda **kwargs: ("/tessdata", ["eng", "osd"]), _MarkedPageReader
        ),
    )
    return TesseractOcrModel(
        enabled=True,
        artifacts_path=None,
        options=TesseractOcrOptions(lang=["eng"], mode=OcrMode.FULL_PAGE),
        accelerator_options=AcceleratorOptions(),
    )


@pytest.mark.parametrize("upright", [True, False], ids=["upright", "turned"])
def test_region_osd_calls_turned_is_read_both_ways(monkeypatch, tmp_path, upright):
    # OSD reports 180 degrees for both pages; only the turned one is.
    model = _marked_reader_model(monkeypatch, osd_degrees=180)
    conv_res, page = _marked_page(tmp_path, upright)

    list(model(conv_res, [page]))

    assert sorted(_MarkedPageReader.reads) == ["turned", "upright"]
    assert [cell.text for cell in page.parsed_page.textline_cells] == [
        "Agaricus campestris"
    ]
    del model


def test_region_osd_calls_upright_is_read_once(monkeypatch, tmp_path):
    model = _marked_reader_model(monkeypatch, osd_degrees=0)
    conv_res, page = _marked_page(tmp_path, upright=True)

    list(model(conv_res, [page]))

    assert _MarkedPageReader.reads == ["upright"]
    assert [cell.text for cell in page.parsed_page.textline_cells] == [
        "Agaricus campestris"
    ]
    del model


class _BlankRegionReader(_MarkedPageReader):
    """A region with no text, such as a figure or a stamp, that OSD calls turned."""

    def GetComponentImages(self, level, text_only):
        _MarkedPageReader.reads.append("blank")
        return []


def test_blank_region_osd_calls_turned_reads_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(_MarkedPageReader, "reads", [])
    monkeypatch.setitem(
        sys.modules,
        "tesserocr",
        _fake_tesserocr(
            lambda **kwargs: ("/tessdata", ["eng", "osd"]), _BlankRegionReader
        ),
    )
    model = TesseractOcrModel(
        enabled=True,
        artifacts_path=None,
        options=TesseractOcrOptions(lang=["eng"], mode=OcrMode.FULL_PAGE),
        accelerator_options=AcceleratorOptions(),
    )
    conv_res, page = _marked_page(tmp_path, upright=True)

    list(model(conv_res, [page]))

    assert _MarkedPageReader.reads == ["blank", "blank"]
    assert page.parsed_page.textline_cells == []
    del model


# The record of each region's orientation decision.

_VERSION_TEXT = "tesseract 5.5.4\n leptonica-1.87.0\n  libjpeg 6b"


def _recording_model(monkeypatch, reader, osd_degrees=180):
    monkeypatch.setattr(_MarkedPageReader, "osd_degrees", osd_degrees)
    monkeypatch.setattr(_MarkedPageReader, "reads", [])
    monkeypatch.setitem(
        sys.modules,
        "tesserocr",
        _fake_tesserocr(
            lambda **kwargs: ("/tessdata", ["eng", "osd"]), reader, _VERSION_TEXT
        ),
    )
    return TesseractOcrModel(
        enabled=True,
        artifacts_path=None,
        options=TesseractOcrOptions(lang=["eng"], mode=OcrMode.FULL_PAGE),
        accelerator_options=AcceleratorOptions(),
    )


def _only_decision(page):
    decisions = page.predictions.ocr_orientation
    assert decisions is not None and len(decisions) == 1
    return decisions[0]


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
def test_region_osd_calls_turned_records_both_readings(
    monkeypatch, tmp_path, upright, applied, outcome
):
    model = _recording_model(monkeypatch, _MarkedPageReader)
    conv_res, page = _marked_page(tmp_path, upright)

    list(model(conv_res, [page]))

    decision = _only_decision(page)
    assert (decision.engine, decision.engine_version) == ("tesserocr", "5.5.4")
    assert decision.region == BoundingBox(
        l=0, t=0, r=page.size.width, b=page.size.height
    )
    assert decision.reported_angle == Orientation.ROT_180
    assert decision.reported_confidence == 0.30
    upright_score, turned_score = (s.score for s in decision.scores)
    assert [s.angle for s in decision.scores] == [
        Orientation.ROT_0,
        Orientation.ROT_180,
    ]
    assert (upright_score > turned_score) == upright
    assert decision.applied_angle == applied
    assert decision.outcome == outcome
    del model


@_RECORD_XFAIL
def test_region_osd_calls_upright_records_one_reading(monkeypatch, tmp_path):
    model = _recording_model(monkeypatch, _MarkedPageReader, osd_degrees=0)
    conv_res, page = _marked_page(tmp_path, upright=True)

    list(model(conv_res, [page]))

    decision = _only_decision(page)
    assert decision.reported_angle == Orientation.ROT_0
    assert decision.scores == []
    assert decision.applied_angle == Orientation.ROT_0
    assert decision.outcome == "read_once"
    del model


@_RECORD_XFAIL
def test_blank_region_osd_calls_turned_records_a_tie(monkeypatch, tmp_path):
    """Neither reading finds text, so neither wins and the region is kept."""
    model = _recording_model(monkeypatch, _BlankRegionReader)
    conv_res, page = _marked_page(tmp_path, upright=True)

    list(model(conv_res, [page]))

    decision = _only_decision(page)
    assert [s.score for s in decision.scores] == [0.0, 0.0]
    assert decision.applied_angle == Orientation.ROT_0
    assert decision.outcome == "tie"
    del model


class _NoOsdReader(_MarkedPageReader):
    """OSD finds too little text to answer, as tesserocr reports with None."""

    def DetectOrientationScript(self):
        return None


@_RECORD_XFAIL
def test_region_osd_fails_records_no_report(monkeypatch, tmp_path):
    model = _recording_model(monkeypatch, _NoOsdReader)
    conv_res, page = _marked_page(tmp_path, upright=True)

    list(model(conv_res, [page]))

    decision = _only_decision(page)
    assert decision.reported_angle is None
    assert decision.reported_confidence is None
    assert decision.scores == []
    assert decision.outcome == "read_once"
    del model
