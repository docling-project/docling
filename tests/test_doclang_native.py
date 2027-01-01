# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from unittest.mock import Mock

import pytest
from docling_core.types.doc import BoundingBox, DoclingDocument, ProvenanceItem, Size
from docling_core.types.doc.page import BoundingRectangle, TextCell
from PIL import Image

from docling.datamodel.base_models import LayoutPrediction, Page
from docling.datamodel.pipeline_options import DocLangOptions, VlmConvertOptions
from docling.datamodel.vlm_prompts import DocLangTask
from docling.models.stages.vlm_convert import doclang_native
from docling.models.stages.vlm_convert.doclang_diagrams import DiagramPage
from docling.models.stages.vlm_convert.doclang_hybrid import (
    _inline_spans,
    _insert_inline,
    _script_spans,
)
from docling.models.stages.vlm_convert.doclang_native import (
    NativeDocLang,
    _recognize_displays,
)
from docling.utils.pdf_char_geometry import PdfChar


@pytest.mark.parametrize("text", ["", "short", "\ufffd" * 200])
def test_unusable_layer_returns_page_to_full_conversion(text):
    page = Page(page_no=1, size=Size(width=100, height=200))
    page._backend = Mock()
    page._backend.get_visible_text_cells.return_value = (
        [Mock(text=text)] if text else []
    )
    primary = Mock()
    pipeline = NativeDocLang(primary, pictures=True)

    assert pipeline.convert(DiagramPage(page, Mock()), LayoutPrediction()) is None
    assert page.assembled is None
    primary.engine.predict_batch.assert_not_called()


def test_plain_prose_bypasses_inline_inference():
    doc = DoclingDocument(name="sample")
    size = Size(width=200, height=200)
    doc.add_page(page_no=1, size=size)
    text = "Only visible PDF text is needed for the abstract."
    doc.add_text(
        label=doclang_native.DocItemLabel.TEXT,
        text=text,
        prov=ProvenanceItem(
            page_no=1,
            bbox=BoundingBox(l=10, r=150, t=20, b=40),
            charspan=(0, len(text)),
        ),
    )
    page = Page(page_no=1, size=size)
    model = Mock()

    assert doclang_native._recognize_inline(page, doc, model, Mock()) == 0
    model.engine.predict_batch.assert_not_called()
    assert doc.export_to_markdown() == text


@pytest.mark.parametrize(
    "options",
    [
        DocLangOptions(native_first=True, hybrid=True),
        DocLangOptions(native_first=True, tasks=[DocLangTask.OCR]),
    ],
)
def test_native_first_requires_an_unfiltered_page(options):
    with pytest.raises(ValueError, match="Native-first"):
        VlmConvertOptions.from_preset("granite_docling_v2_500m", doclang=options)


def test_native_first_rejects_the_larger_preset():
    with pytest.raises(ValueError, match="500M"):
        VlmConvertOptions.from_preset(
            "granite_docling_v2_2b", doclang=DocLangOptions(native_first=True)
        )


def test_simple_scripts_use_the_text_layer_without_inference():
    page = Page(page_no=1, size=Size(width=100, height=200))
    page.parsed_page = Mock()
    page.parsed_page.textline_cells = [
        Mock(text="A variable x1 and a second variable λ.")
    ]
    model = Mock()
    box = BoundingBox(l=0, t=0, r=100, b=200)

    reply = doclang_native._recognize_math_lines(page, [box], model, has_geometry=True)

    assert reply == ""
    model.engine.predict_batch.assert_not_called()


@pytest.mark.parametrize(
    ("script", "base_shift", "digit_shift", "expected"),
    [
        ("-1", 0, 4, "$x^{-1}$"),
        ("+12", 0, 4, "$x^{+12}$"),
        ("-", 0, 4, "x-"),
        ("5", 5, 3, "$x_{5}$"),
        ("7", 5, 5, "x7"),
    ],
)
def test_scripts_use_the_base_character_position(
    script, base_shift, digit_shift, expected
):
    doc = DoclingDocument(name="scripts")
    text = f"Map x{script} on sets"
    item = doc.add_text(
        label=doclang_native.DocItemLabel.TEXT,
        text=text,
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=0, r=100, t=0, b=20), charspan=(0, len(text))
        ),
    )
    geometry = Mock()
    geometry.page.display_size = Size(width=100, height=100)
    geometry.chars = []
    for index, char in enumerate(text):
        digit = 5 <= index < 5 + len(script)
        shift = digit_shift if digit else base_shift if index == 4 else 0
        geometry.chars.append(
            PdfChar(
                text=char,
                left=index * 5,
                right=index * 5 + 5,
                top=94,
                bottom=80,
                baseline=83 + shift,
                size=6 if digit else 8 if shift else 11,
                horizontal=True,
            )
        )
    geometry.indexes_in.return_value = range(len(text))

    spans = _script_spans(item, geometry, [])
    _insert_inline(doc, item, spans)

    assert doc.export_to_markdown() == f"Map {expected} on sets"


def test_set_difference_does_not_escape_inline_delimiter():
    doc = DoclingDocument(name="difference")
    item = doc.add_text(label=doclang_native.DocItemLabel.TEXT, text="A\\\u03b1 and B")
    _insert_inline(doc, item, [(2, 3, r"\alpha")])
    assert doc.export_to_markdown() == r"A\ $\alpha$ and B"


def test_inline_formula_preserves_native_text_offsets():
    text = "The computon λ has x1 and y2."
    reply = (
        r"<doclang><text>The computer <formula>\lambda</formula> has "
        r"<formula>x_{1}</formula> and <formula>y_{3}</formula>.</text></doclang>"
    )
    matches = _inline_spans(text, reply)
    assert [(text[start:end], latex) for start, end, latex in matches] == [
        ("λ", r"\lambda"),
        ("x1", "x_{1}"),
    ]


@pytest.mark.parametrize(
    "first,expected",
    [("x=2", "x=2"), ("x=3", None), (None, None)],
)
def test_display_crop_uses_pdf_evidence(monkeypatch, first, expected):
    doc = DoclingDocument(name="sample")
    size = Size(width=100, height=100)
    doc.add_page(page_no=1, size=size)
    doc.add_formula(
        text="",
        orig="x = 2",
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=10, r=80, t=20, b=40), charspan=(0, 5)
        ),
    )
    page = Page(page_no=1, size=size)
    page._image_cache = {2: Image.new("RGB", (200, 200))}
    page._backend = Mock()
    primary = Mock()
    predictions = Mock(return_value=first)
    monkeypatch.setattr(doclang_native, "_predict_formula", predictions)

    _recognize_displays(
        DiagramPage(page, Mock(input=Mock(_backend=None))), doc, primary, True
    )

    predictions.assert_called_once()
    assert predictions.call_args.args[0] is primary
    if expected is None:
        assert doc.texts == []
        assert [p.prov[0].bbox.as_tuple() for p in doc.pictures] == [(6, 16, 84, 44)]
    else:
        assert [t.text for t in doc.texts] == [expected]
        assert doc.pictures == []


@pytest.mark.parametrize(
    ("has_shapes", "font", "expected"),
    [
        (False, "Times-Italic", r"x_{1}=y_{2}"),
        (True, "Times-Italic", None),
        (None, "Times-Italic", None),
        (False, "UnknownScriptFont", None),
    ],
)
def test_failed_display_retries_only_verified_glyph_rows(
    monkeypatch, has_shapes, font, expected
):
    doc = DoclingDocument(name="display")
    page = Page(page_no=1, size=Size(width=100, height=100))
    doc.add_page(page_no=1, size=page.size)
    text = "x1=y2"
    box = BoundingBox(l=10, t=10, r=40, b=25)
    doc.add_formula(
        text="",
        orig=text,
        prov=ProvenanceItem(page_no=1, bbox=box, charspan=(0, len(text))),
    )
    cell = TextCell(
        index=0,
        text=text,
        orig=text,
        from_ocr=False,
        rect=BoundingRectangle.from_bounding_box(box),
    )
    page.parsed_page = Mock(
        textline_cells=[cell],
        word_cells=[Mock(text=text, rect=cell.rect, font_name=font)],
    )
    page._image_cache = {2: Image.new("RGB", (200, 200))}
    page._backend = Mock()
    page._backend.has_content_in.return_value = has_shapes
    geometry = Mock()
    geometry.page.rotation = 0
    geometry.chars = [
        PdfChar(
            text=char,
            left=10 + index * 5,
            right=15 + index * 5,
            top=90,
            bottom=76 if char.isdigit() else 80,
            baseline=77 if char.isdigit() else 80,
            size=6 if char.isdigit() else 11,
            horizontal=True,
        )
        for index, char in enumerate(text)
    ]
    geometry.indexes_in.return_value = list(range(len(text)))
    monkeypatch.setattr(doclang_native, "_script_geometry", Mock(return_value=geometry))
    monkeypatch.setattr(doclang_native, "_predict_formula", Mock(return_value="x=3"))

    _recognize_displays(
        DiagramPage(page, Mock(input=Mock(_backend=None))), doc, Mock(), True
    )

    if expected:
        assert [item.text for item in doc.texts] == [expected]
        assert doc.pictures == []
    else:
        assert doc.texts == []
        assert len(doc.pictures) == 1
    assert doc.validate_tree(doc.body)
