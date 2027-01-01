# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
from docling_core.types.doc import FormulaItem, SectionHeaderItem
from docling_core.types.doc.document import InlineGroup, TextItem
from docling_core.types.doc.page import BoundingRectangle, TextCell
from PIL import Image

from docling.datamodel.base_models import Page
from docling.datamodel.pipeline_options import VlmConvertOptions
from docling.models.inference_engines.vlm import VlmEngineOutput, VlmEngineType
from docling.models.stages.vlm_convert.doclang_hybrid import (
    _inline_spans,
    _latex_text,
    _malformed_math,
    _reconcile_inline_group,
    promote_doclang_bookmarks,
    reconcile_doclang_page,
)
from docling.models.stages.vlm_convert.vlm_convert_model import VlmConvertModel
from docling.utils.pdf_outline import _PdfOutlineItem


@pytest.mark.parametrize(
    "latex,broken",
    [
        (r"z\right]", True),
        (r"\sqrt{3", True),
        (r"\unrecognizedMacro", True),
        (r"\text{mass_{dry}}", True),
        ("a^{\u0305}", True),
        (r"\left\{z\right.", False),
        (r"x\leftarrow y\rightarrow z", False),
        (r"A\backslash B", False),
        (r"\text{mass}_{\text{dry}}", False),
    ],
)
def test_inline_math_structure(latex, broken):
    assert _malformed_math(latex, _latex_text(latex)) is broken


@pytest.mark.parametrize(
    "source,latex,expected",
    [
        ("abCostnet", r"ab\text{Cost^{net}}", r"ab\text{Cost}^{\text{net}}"),
        ("A f--→ B", r"A\xrightarrow{f}B", r"A\xrightarrow{f}B"),
        ("A g←- B", r"A\overset{g}{\longleftarrow}B", r"A\overset{g}{\longleftarrow}B"),
        ("⃗v=0", r"\vec{v}=0", r"\vec{v}=0"),
    ],
)
def test_inline_script_and_accent_order(source, latex, expected):
    reply = f"<doclang><text><formula>{latex}</formula></text></doclang>"

    assert _inline_spans(source, reply) == [(0, len(source), expected)]


def _reconcile_region(monkeypatch, source, native, reply):
    doc = DocLangDocDeserializer().deserialize_str(source)
    page = Page(page_no=1, size=doc.pages[1].size)
    page._backend = Mock()
    page._backend.get_visible_text_cells.return_value = [
        TextCell(
            index=0,
            text=native,
            orig=native,
            from_ocr=False,
            rect=BoundingRectangle.from_bounding_box(doc.texts[0].prov[0].bbox),
        )
    ]
    monkeypatch.setattr(
        Page, "get_image", lambda *args, **kwargs: Image.new("RGB", (128, 128))
    )
    model = VlmConvertModel.__new__(VlmConvertModel)
    model.options = VlmConvertOptions.from_preset("granite_docling_v2_500m")
    model.engine = Mock(selected_engine_type=VlmEngineType.MLX)
    model.engine.predict_batch.return_value = [VlmEngineOutput(text=reply)]
    reconcile_doclang_page(page, doc, model, Mock(input=Mock(_backend=None)))
    return doc


@pytest.mark.parametrize(
    "retry,expected",
    [
        ("r_{7}", "$r_{7}$"),
        ("r_{3}", "r7"),
        (r"r_{7}\right)", "r7"),
    ],
)
def test_recover_invalid_inline_math_from_visible_symbols(monkeypatch, retry, expected):
    prefix = "The reference radius of the outer ring is "
    source = (
        '<doclang><text><location value="10"/><location value="10"/>'
        '<location value="490"/><location value="50"/>'
        + prefix
        + r"<formula>r_{7}\right)</formula> near <formula>z</formula>."
        "</text></doclang>"
    )
    native = prefix + "r7 near z."
    reply = (
        f"<doclang><text>{prefix}<formula>{retry}</formula> near z.</text></doclang>"
    )

    doc = _reconcile_region(monkeypatch, source, native, reply)

    assert doc.export_to_markdown() == prefix + expected + " near $z$."
    assert doc.texts[0].orig == native
    assert doc.texts[0].prov[0].charspan == (0, 0)


def test_doclang_hybrid_reconciles_only_source_supported_crops(monkeypatch):
    doc = DocLangDocDeserializer().deserialize_str(
        '<doclang><text><location value="10"/><location value="10"/>'
        '<location value="490"/><location value="50"/>'
        "Formally, a computer is a functor from Comp to Set.</text>"
        '<formula><location value="10"/><location value="60"/>'
        '<location value="490"/><location value="90"/>x=0</formula>'
        '<formula><location value="10"/><location value="100"/>'
        '<location value="490"/><location value="130"/>y=0</formula></doclang>'
    )
    cells = []
    for index, (item, native) in enumerate(
        zip(
            doc.texts,
            [
                "Formally, a computon is a functor from Comp to Set.",
                "x=0 with x=1",
                "y=0 with y=1",
            ],
            strict=True,
        )
    ):
        cells.append(
            TextCell(
                index=index,
                text=native,
                orig=native,
                from_ocr=False,
                rect=BoundingRectangle.from_bounding_box(item.prov[0].bbox),
            )
        )
    page = Page(page_no=1, size=doc.pages[1].size)
    page._backend = Mock()
    page._backend.get_visible_text_cells.return_value = cells
    monkeypatch.setattr(
        Page, "get_image", lambda *args, **kwargs: Image.new("RGB", (128, 128))
    )
    engine = Mock()
    engine.selected_engine_type = VlmEngineType.MLX
    engine.predict_batch.return_value = [
        VlmEngineOutput(
            text=r"<doclang><formula>x=0\text{ with }x=1</formula></doclang>"
        ),
        VlmEngineOutput(text=r"<doclang><formula>y=2</formula></doclang>"),
    ]
    model = VlmConvertModel.__new__(VlmConvertModel)
    model.engine = engine
    model.options = VlmConvertOptions.from_preset("granite_docling_v2_500m")

    reconcile_doclang_page(page, doc, model, Mock(input=Mock(_backend=None)))

    assert doc.texts[0].text == cells[0].text
    assert [item.text for item in doc.texts if isinstance(item, FormulaItem)] == [
        r"x=0\text{ with }x=1",
        "y=0",
    ]
    assert doc.texts[1].prov[0].charspan == (0, len(doc.texts[1].text))


def test_doclang_hybrid_promotes_only_numbered_text_matching_bookmark():
    doc = DocLangDocDeserializer().deserialize_str(
        '<doclang><text><location value="10"/><location value="20"/>'
        '<location value="490"/><location value="40"/>'
        "2.1. Formal Definition</text><text>2.2. Unrelated text</text></doclang>"
    )
    top = doc.texts[0].prov[0].bbox.to_top_left_origin(doc.pages[1].size.height).t
    promote_doclang_bookmarks(
        doc, [_PdfOutlineItem(title="Formal Definition", level=1, page_no=1, y_top=top)]
    )

    heading = next(item for item in doc.texts if item.text == "2.1. Formal Definition")
    assert isinstance(heading, SectionHeaderItem)
    assert heading.level == 2
    unrelated = next(item for item in doc.texts if item.text == "2.2. Unrelated text")
    assert not isinstance(unrelated, SectionHeaderItem)


def test_doclang_hybrid_repairs_inline_prose_without_changing_formulas():
    doc = DocLangDocDeserializer().deserialize_str(
        '<doclang><text><location value="10"/><location value="10"/>'
        '<location value="490"/><location value="50"/>'
        "Let <formula>x</formula> be a computer in the category and let "
        "<formula>y</formula> denote the second computon.</text></doclang>"
    )
    group = next(group for group in doc.groups if isinstance(group, InlineGroup))
    host = group.parent.resolve(doc)
    assert isinstance(host, TextItem)

    corrected = _reconcile_inline_group(
        group,
        host,
        "Let x be a computon in the category and let y denote the second computon.",
        doc,
    )

    assert corrected == 1
    assert (
        doc.export_to_markdown()
        == "Let $x$ be a computon in the category and let $y$ denote the second computon."
    )


def test_doclang_hybrid_keeps_unmatched_formula_digits_out_of_prose():
    doc = DocLangDocDeserializer().deserialize_str(
        '<doclang><text><location value="10"/><location value="10"/>'
        '<location value="490"/><location value="50"/>'
        "Let <formula>x</formula> denote the input of a computer in the category."
        "</text></doclang>"
    )
    group = next(group for group in doc.groups if isinstance(group, InlineGroup))
    host = group.parent.resolve(doc)
    assert isinstance(host, TextItem)

    _reconcile_inline_group(
        group, host, "Let x1 denote the input of a computon in the category.", doc
    )

    assert (
        doc.export_to_markdown()
        == "Let $x$ denote the input of a computer in the category."
    )


def test_doclang_hybrid_matches_prose_between_disagreeing_formulas():
    doc = DocLangDocDeserializer().deserialize_str(
        '<doclang><text><location value="10"/><location value="10"/>'
        '<location value="490"/><location value="50"/>'
        "<formula>x</formula> denotes a computer in the category of computons "
        "<formula>y</formula></text></doclang>"
    )
    group = next(group for group in doc.groups if isinstance(group, InlineGroup))
    host = group.parent.resolve(doc)
    assert isinstance(host, TextItem)

    corrected = _reconcile_inline_group(
        group, host, "z denotes a computon in the category of computons w", doc
    )

    assert corrected == 1
    assert (
        doc.export_to_markdown()
        == "$x$ denotes a computon in the category of computons $y$"
    )


@pytest.mark.parametrize("coefficient", [6, 9])
def test_recover_only_complete_source_supported_cases(monkeypatch, coefficient):
    prefix = "The calibration value for the input signal is "
    truncated = prefix + "f(t) = 4 if t=0"
    source = (
        '<doclang><list><ldiv><marker>•</marker></ldiv><location value="10"/>'
        '<location value="10"/><location value="490"/><location value="50"/>'
        + truncated
        + "</list></doclang>"
    )
    native = "• " + prefix + "f(t) = {4 if t=0 6 if t=1"
    formula = (
        r"f(t)=\begin{cases}4&\text{if}t=0\\"
        + str(coefficient)
        + r"&\text{if}t=1\end{cases}"
    )
    reply = f"<doclang><text>{prefix}<formula>{formula}</formula></text></doclang>"

    doc = _reconcile_region(monkeypatch, source, native, reply)

    expected = prefix + "$" + formula + "$" if coefficient == 6 else truncated
    assert doc.export_to_markdown() == "- " + expected
