# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from dataclasses import replace
from unittest.mock import Mock

import pytest
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
)
from docling_core.types.doc.page import BoundingRectangle, TextCell

from docling.datamodel.base_models import Page
from docling.models.stages.script_position.script_position_model import _Page
from docling.models.stages.vlm_convert import doclang_native
from docling.models.stages.vlm_convert.doclang_diagrams import DiagramPage
from docling.models.stages.vlm_convert.doclang_inline import (
    _font_derivation,
    _font_equivalences,
    _glyph_cases,
    _glyph_derivation,
    _glyph_display,
)
from docling.models.stages.vlm_convert.doclang_native import _source_prose
from docling.utils.pdf_char_geometry import PdfChar, PdfPageChars


def _row(
    text: str, subscripts: str = "", *, left: float = 0, baseline: float = 80
) -> tuple[str, list[PdfChar]]:
    chars = []
    for i, char in enumerate(text):
        if char.isspace():
            continue
        sub = char in subscripts
        chars.append(
            PdfChar(
                text=char,
                left=left + i * 5,
                right=left + i * 5 + 5,
                bottom=baseline - 4 if sub else baseline,
                top=baseline + 4 if sub else baseline + 12,
                baseline=baseline - 3 if sub else baseline,
                size=6 if sub else 11,
                horizontal=True,
            )
        )
    return text, chars


def test_glyph_display_keeps_scripts_and_rows():
    assert (
        _glyph_display([_row("x1 = y2", "12"), _row("A1 \u21a0 B2", "12")])
        == r"\begin{gathered}x_{1}=y_{2}\\A_{1}\twoheadrightarrow B_{2}\end{gathered}"
    )


@pytest.mark.parametrize("text", ["a = word", "x = \ufffd", "x = (y", "x = y {", "x y"])
def test_glyph_display_rejects_unverified_structure(text):
    assert _glyph_display([_row(text)]) is None


def test_glyph_display_rejects_incomplete_source():
    text, chars = _row("x1 = y2", "12")
    assert _glyph_display([(text, chars[:-1])]) is None
    assert _glyph_display([(text[:-1], chars)]) is None


def test_glyph_display_rejects_two_baselines():
    text, chars = _row("x1 = y2", "12")
    chars[-2] = replace(chars[-2], baseline=65)
    assert _glyph_display([(text, chars)]) is None


def test_glyph_display_rejects_separated_columns():
    text, chars = _row("x1 = y2", "12")
    chars[-2:] = [
        replace(char, left=char.left + 40, right=char.right + 40) for char in chars[-2:]
    ]
    assert _glyph_display([(text, chars)]) is None


def test_glyph_derivation_recovers_aligned_relations_and_justification():
    rows = [
        [_row("a = b", baseline=90)],
        [
            _row("= c", left=10, baseline=70),
            _row("by lemma x = y", left=45, baseline=70),
        ],
        [_row("= d", left=10, baseline=50)],
    ]
    assert _glyph_derivation(rows) == (
        r"\begin{aligned}a&=b\\&=c&&\text{by lemma }x=y\\&=d\end{aligned}"
    )
    rows[-1] = [_row("= d", left=20, baseline=50)]
    assert _glyph_derivation(rows) is None


def test_glyph_derivation_rejects_annotation_on_different_line():
    rows = [
        [_row("a = b", baseline=90)],
        [
            _row("= c", left=10, baseline=70),
            _row("by lemma x = y", left=45, baseline=50),
        ],
        [_row("= d", left=10, baseline=50)],
    ]
    assert _glyph_derivation(rows) is None


@pytest.fixture
def cases():
    head = _row("\u2022 F(x):A\u2192B is given by F(x) =")
    start = head[1][-1].right + 5
    upper = _row("{x if x \u2208 A", left=start, baseline=90)
    upper[1][0] = replace(upper[1][0], text="(", top=96, bottom=64)
    lower = _row("y otherwise", left=start + 5, baseline=70)
    return [head, upper, lower]


def test_glyph_cases_keeps_font_brace_and_conditions(cases):
    assert _glyph_cases(cases, {"F"}, True) == (
        r"\bullet \mathscr{F}(x):A\to B\text{ is given by }\mathscr{F}(x)="
        r"\begin{cases}x&\text{if}\ x\in A\\y&\text{otherwise}\end{cases}"
    )
    assert _glyph_cases(cases, {"F"}, False) is None


def test_glyph_cases_orders_separate_otherwise_cell_by_position(cases):
    head, upper, lower = cases
    value = ("y", lower[1][:1])
    condition = ("otherwise", lower[1][1:])
    assert _glyph_cases([upper, head, condition, value], {"F"}, True) == (
        r"\bullet \mathscr{F}(x):A\to B\text{ is given by }\mathscr{F}(x)="
        r"\begin{cases}x&\text{if}\ x\in A\\y&\text{otherwise}\end{cases}"
    )


@pytest.mark.parametrize(
    "defect", ["short_brace", "misaligned_condition", "lost_glyph"]
)
def test_glyph_cases_rejects_unverified_geometry(cases, defect):
    if defect == "short_brace":
        cases[1][1][0] = replace(cases[1][1][0], bottom=88)
    elif defect == "misaligned_condition":
        cases[2][1][1:] = [
            replace(char, left=char.left + 10, right=char.right + 10)
            for char in cases[2][1][1:]
        ]
    else:
        cases[2][1].pop()
    assert _glyph_cases(cases, {"F"}, True) is None


def test_glyph_cases_accepts_single_word_connector(cases):
    head, upper, lower = cases
    text = head[0].replace("is given by", "by")
    glyphs = head[1]
    phrase = head[0].index("is given")
    first = len(head[0][:phrase].replace(" ", ""))
    removed = len("isgiven")
    shortened = glyphs[:first] + glyphs[first + removed :]
    shortened = [
        replace(char, left=char.left - 40, right=char.right - 40)
        if i >= first
        else char
        for i, char in enumerate(shortened)
    ]
    upper = (
        upper[0],
        [replace(c, left=c.left - 40, right=c.right - 40) for c in upper[1]],
    )
    lower = (
        lower[0],
        [replace(c, left=c.left - 40, right=c.right - 40) for c in lower[1]],
    )
    assert _glyph_cases([(text, shortened), upper, lower], {"F"}, True) == (
        r"\bullet \mathscr{F}(x):A\to B\text{ by }\mathscr{F}(x)="
        r"\begin{cases}x&\text{if}\ x\in A\\y&\text{otherwise}\end{cases}"
    )


def _font_row(text: str, prose: str = "", *, left: float = 0, baseline: float = 80):
    value, chars = _row(text, "12", left=left, baseline=baseline)
    start = len("".join(text[: text.index(prose)].split())) if prose else len(chars)
    end = start + len("".join(prose.split()))
    return value, [
        replace(
            char,
            font_name=(
                "LMRoman10-Regular"
                if start <= i < end
                else "rsfs10"
                if char.text == "F"
                else "LMMathItalic10-Regular"
            ),
        )
        for i, char in enumerate(chars)
    ]


def test_font_derivation_preserves_scripts_and_prose():
    rows = [
        [_font_row("F1 = x2  by the rule", "by the rule", baseline=90)],
        [_font_row("= y2  since", "since", left=15, baseline=70)],
        [
            _font_row("= z2", left=15, baseline=50),
            _font_row("by the result", "by the result", left=55, baseline=50),
        ],
    ]
    assert _font_derivation(rows) == (
        r"\begin{aligned}\mathscr{F}_{1}&=x_{2}&&\text{by the rule}"
        r"\\&=y_{2}&&\text{since}\\&=z_{2}&&\text{by the result}\end{aligned}"
    )
    rows[2][1] = _font_row("by the result", "by the result", left=55, baseline=55)
    assert _font_derivation(rows) is None
    rows[1] = [("= y2", [])]
    assert _font_derivation(rows) is None


def test_source_prose_has_exact_text_and_mixed_formula():
    text = "( \u21d0= ) This follows from the rule."
    row = _font_row(text, "This follows from the rule.")
    assert _source_prose([[row]]) == (text, [(0, 6, r"(\Longleftarrow )")])
    assert _source_prose([[(text, row[1][:-1])]]) is None


def test_font_equivalences_keeps_both_rows():
    rows = [
        [_font_row("a1\u21d0\u21d2b2\u21d0\u21d2c1", baseline=90)],
        [_font_row("a2\u21d0\u21d2b1\u21d0\u21d2c2", baseline=70)],
    ]
    assert _font_equivalences(rows) == (
        r"\begin{gathered}a_{1}\Longleftrightarrow b_{2}\Longleftrightarrow c_{1}"
        r"\\a_{2}\Longleftrightarrow b_{1}\Longleftrightarrow c_{2}\end{gathered}"
    )


def test_overlapping_derivation_merges_verified_rows_and_annotation(monkeypatch):
    size = Size(width=180, height=200)
    rows = [
        _font_row("F1", left=15, baseline=160),
        _font_row("= x1", left=10, baseline=135),
        _font_row("by the rule", "by the rule", left=60, baseline=135),
        _font_row("= y2", left=10, baseline=110),
        _font_row("by the result", "by the result", left=60, baseline=110),
    ]
    cells = []
    for index, (text, chars) in enumerate(rows):
        box = BoundingBox(
            l=min(c.left for c in chars),
            r=max(c.right for c in chars),
            t=size.height - max(c.top for c in chars),
            b=size.height - min(c.bottom for c in chars),
        )
        cells.append(
            TextCell(
                index=index,
                text=text,
                orig=text,
                from_ocr=False,
                rect=BoundingRectangle.from_bounding_box(box),
            )
        )
    page = Page(page_no=1, size=size)
    page.parsed_page = Mock(textline_cells=cells)
    page._backend = Mock()
    page._backend.has_content_in.return_value = False
    geometry = _Page(
        PdfPageChars(
            chars=[c for _, chars in rows for c in chars],
            rotation=0,
            display_size=size,
            origin=(0, 0),
        )
    )
    monkeypatch.setattr(doclang_native, "_script_geometry", Mock(return_value=geometry))
    doc = DoclingDocument(name="derivation")
    doc.add_page(page_no=1, size=size)

    def prov(left, top, right, bottom):
        return ProvenanceItem(
            page_no=1,
            bbox=BoundingBox(l=left, t=top, r=right, b=bottom),
            charspan=(0, 0),
        )

    doc.add_formula(text="F1", orig="F1", prov=prov(10, 28, 40, 69))
    doc.add_text(
        label=DocItemLabel.TEXT, text="by the rule", prov=prov(60, 53, 115, 65)
    )
    doc.add_formula(text="= x1 = y2", orig="= x1 = y2", prov=prov(10, 53, 130, 94))
    doc.add_text(label=DocItemLabel.TEXT, text="Next paragraph.")
    model = Mock()

    doclang_native._recognize_displays(DiagramPage(page, Mock()), doc, model, True)

    assert [item.text for item, _ in doc.iterate_items()] == [
        r"\begin{aligned}&\phantom{=}\mathscr{F}_{1}\\&=x_{1}&&\text{by the rule}\\&=y_{2}&&\text{by the result}\end{aligned}",
        "Next paragraph.",
    ]
    assert doc.pictures == []
    assert doc.validate_tree(doc.body)
