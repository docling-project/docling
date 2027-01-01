# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from dataclasses import replace

import pytest

from docling.models.stages.vlm_convert.doclang_inline import (
    _glyph_cases,
    _glyph_derivation,
    _glyph_display,
)
from docling.utils.pdf_char_geometry import PdfChar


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
