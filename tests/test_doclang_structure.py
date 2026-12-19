# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ImageRefMode,
    ProvenanceItem,
    Size,
)
from docling_core.types.doc.page import (
    BoundingRectangle,
    PdfCellRenderingMode,
    PdfTextCell,
)

from docling.cli.main import _save_markdown
from docling.datamodel.base_models import InputFormat, Page
from docling.models.stages.vlm_convert.doclang_hybrid import join_doclang_paragraphs
from docling.models.stages.vlm_convert.doclang_structure import (
    _end_mark,
    continue_doclang_notes,
    restore_doclang_structure,
)
from docling.models.stages.vlm_convert.doclang_tables import (
    _cell_label,
    _stacked_symbols,
)


@pytest.mark.parametrize(
    "font,expected",
    [
        ("MSBM10", "\u211a\u207a"),
        ("ABCDEF+MSBM9", "\u211a\u207a"),
        ("Roman-Regular", "Q+"),
    ],
)
def test_double_struck_labels_require_a_math_font(font, expected):
    assert _cell_label([_word("Q+", 0, 0, font=font)]) == expected


def test_stacked_symbols_require_vertical_separation():
    assert _stacked_symbols([_word("k", 0, 10), _word("k", 12, 33)])
    assert not _stacked_symbols([_word("k", 0, 10), _word("k", 12, 10)])
    assert not _stacked_symbols([_word("label", 0, 10), _word("text", 12, 33)])


def _word(text, x, y, width=14, height=10, font="Roman-Regular"):
    return PdfTextCell(
        index=x,
        text=text,
        orig=text,
        font_name=font,
        font_key="F",
        widget=False,
        rendering_mode=PdfCellRenderingMode.FILL_TEXT,
        rect=BoundingRectangle.from_bounding_box(
            BoundingBox(l=x, t=y, r=x + width, b=y + height)
        ),
    )


def _page(words):
    doc = DoclingDocument(name="source")
    size = Size(width=200, height=200)
    doc.add_page(page_no=1, size=size)
    page = Page(page_no=1, size=size)
    page._backend = Mock()
    page._backend.get_segmented_page.return_value = SimpleNamespace(word_cells=words)
    page._backend.get_shape_lines.return_value = []
    return page, doc


def _region(y, n=1):
    return ProvenanceItem(
        page_no=n, bbox=BoundingBox(l=10, r=160, t=y, b=y + 12), charspan=(0, 0)
    )


def test_numbered_statement_is_body_text_only_for_mixed_font():
    page, doc = _page(
        [
            _word("Lemma", 10, 50, font="Roman-Bold"),
            _word("8.", 25, 50, font="Roman-Bold"),
            _word("Two", 40, 50),
        ]
    )
    doc.add_heading(text="Lemma 8. Two points.", level=1, prov=_region(50))
    doc.add_heading(text="Lemma 9. Other", level=1, prov=_region(80))
    restore_doclang_structure(page, doc)
    assert doc.export_to_markdown() == "**Lemma 8.** Two points.\n\n## Lemma 9. Other"
    assert doc.validate_tree(doc.body)


def test_remark_after_list_retains_inline_content():
    page, doc = _page(
        [
            _word("Note", 10, 50, font="Roman-Bold"),
            _word("7.", 25, 50, font="Roman-Bold"),
            _word("Use", 40, 50),
        ]
    )
    group = doc.add_list_group()
    doc.add_list_item(text="Sample", parent=group)
    item = doc.add_list_item(text="", parent=group, prov=_region(50))
    runs = doc.add_inline_group(parent=item)
    doc.add_text(label=DocItemLabel.TEXT, text="Note 7. Use ", parent=runs)
    doc.add_formula(text="z", parent=runs)
    restore_doclang_structure(page, doc)
    assert doc.export_to_markdown() == "- Sample\n\n**Note 7.** Use $z$"
    assert doc.validate_tree(doc.body)


@pytest.mark.parametrize(
    "marker,expected", [("2.", "2. Example"), ("3.", "- 2. Example")]
)
def test_repeated_list_marker_requires_source_match(marker, expected):
    page, doc = _page([_word(marker, 10, 50), _word("Example", 25, 50)])
    group = doc.add_list_group()
    doc.add_list_item(text="2. Example", marker="-", parent=group, prov=_region(50))
    restore_doclang_structure(page, doc)
    assert doc.export_to_markdown() == expected


def test_lettered_subcases_keep_separate_lines(tmp_path):
    doc = DoclingDocument(name="cases")
    group = doc.add_list_group()
    for marker, text in [("(a)", "Left"), ("(b)", "Right")]:
        doc.add_list_item(text=text, marker=marker, enumerated=True, parent=group)
    result = SimpleNamespace(
        document=doc,
        input=SimpleNamespace(format=InputFormat.PDF, file=tmp_path / "missing.pdf"),
    )
    path = tmp_path / "cases.md"
    _save_markdown(result, path, ImageRefMode.EMBEDDED, True)
    assert path.read_text().rstrip() == "(a) Left  \n(b) Right"


def test_bold_exponent_uses_word_geometry():
    page, doc = _page(
        [
            _word("Map", 10, 50, font="Roman-Bold"),
            _word("Fin", 24, 48, height=7, font="Roman-Bold"),
        ]
    )
    doc.add_text(
        label=DocItemLabel.TEXT, text="Map Fin forms a category.", prov=_region(48)
    )
    restore_doclang_structure(page, doc)
    assert (
        doc.export_to_markdown() == r"$\mathbf{Map}^{\mathbf{Fin}}$ forms a category."
    )


def test_raised_word_in_formula_preserves_other_terms():
    page, doc = _page(
        [
            _word("Map", 10, 50, font="Roman-Bold"),
            _word("Fin", 24, 48, height=7, font="Roman-Bold"),
        ]
    )
    item = doc.add_text(label=DocItemLabel.TEXT, text="", prov=_region(48))
    group = doc.add_inline_group(parent=item)
    doc.add_formula(text=r"F:\text{MapFin}\to Y", parent=group)
    restore_doclang_structure(page, doc)
    assert doc.export_to_markdown() == r"$F:\mathbf{Map}^{\mathbf{Fin}}\to Y$"


def test_only_closed_square_is_a_proof_end():
    end = BoundingBox(l=120, r=145, t=50, b=60)
    lines = [BoundingBox(l=x, r=x, t=52, b=59) for x in (169, 176)] + [
        BoundingBox(l=169, r=176, t=y, b=y) for y in (52, 59)
    ]
    assert _end_mark(lines, end, 200)
    assert not _end_mark(lines[:-1], end, 200)
    preceding = BoundingBox(l=120, r=145, t=40, b=50)
    assert not _end_mark(lines, preceding, 200)
    short_word = BoundingBox(l=120, r=145, t=51.5, b=58)
    assert _end_mark(lines, short_word, 200)


@pytest.mark.parametrize("y,joined", [(174, True), (120, False)])
@pytest.mark.parametrize("attached", [False, True])
def test_unmarked_note_continuation_requires_lower_margin(y, joined, attached):
    doc = DoclingDocument(name="footnotes")
    for n in (1, 2):
        doc.add_page(page_no=n, size=Size(width=200, height=200))
    doc.add_text(label=DocItemLabel.FOOTNOTE, text="2 For example", prov=_region(174))
    picture = doc.add_picture(prov=_region(80, 2)) if attached else None
    item = doc.add_text(
        label=DocItemLabel.FOOTNOTE if attached else DocItemLabel.TEXT,
        text="a short note.",
        prov=_region(y, 2),
        parent=picture,
    )
    if picture:
        picture.footnotes.append(item.get_ref())
    continue_doclang_notes(doc)
    join_doclang_paragraphs(doc)
    assert doc.validate_tree(doc.body)
    if picture:
        assert (
            picture.footnotes
            == picture.children
            == ([] if joined else [item.get_ref()])
        )
    assert [t.text for t in doc.texts] == (
        ["2 For example a short note."]
        if joined
        else ["2 For example", "a short note."]
    )
