# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from io import BytesIO

import pytest
from docling_core.types.doc import DoclingDocument

from docling.backend.latex.utils.pifont import DINGBATS
from docling.backend.latex_backend import LatexDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument


def _convert(body: str, preamble: str = "") -> DoclingDocument:
    source = (
        "\\documentclass{article}\n"
        f"{preamble}\n\\begin{{document}}\n{body}\n\\end{{document}}\n"
    ).encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(source),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(source))
    return backend.convert()


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (r"\ding{51} yes", "✓ yes"),
        (r"\ding{55} no", "✗ no"),
        (r"\checkmark{} yes", "✓ yes"),
        (r"\textbf{\ding{72}} star", "★ star"),
        (r"\ding{999} unknown", "999 unknown"),
    ],
)
def test_symbols_in_text(body: str, expected: str):
    assert _convert(body).texts[-1].text == expected


def test_symbols_in_table_cells():
    doc = _convert(
        r"\begin{tabular}{lcc} Ours & \cmark & \checkmark \\ "
        r"Theirs & \xmark & \ding{55} \\ \end{tabular}",
        preamble=(
            r"\newcommand{\cmark}{\ding{51}}"
            "\n"
            r"\newcommand{\xmark}{\textcolor{red}{\ding{55}}}"
        ),
    )

    cells = [cell.text for cell in doc.tables[0].data.table_cells]
    assert cells == ["Ours", "✓", "✓", "Theirs", "✗", "✗"]


def test_document_macro_named_ding_is_kept():
    doc = _convert(r"See \ding{x} now", preamble=r"\newcommand{\ding}[1]{(#1)}")

    assert doc.texts[-1].text == "See (x) now"


@pytest.mark.parametrize(
    ("code", "symbol"),
    [
        ("33", "\N{UPPER BLADE SCISSORS}"),
        ("126", "\N{HEAVY DOUBLE COMMA QUOTATION MARK ORNAMENT}"),
        ("161", "\N{CURVED STEM PARAGRAPH SIGN ORNAMENT}"),
        ("172", "\N{CIRCLED DIGIT ONE}"),
        ("182", "\N{DINGBAT NEGATIVE CIRCLED DIGIT ONE}"),
        ("212", "\N{HEAVY WIDE-HEADED RIGHTWARDS ARROW}"),
        ("213", "\N{RIGHTWARDS ARROW}"),
        ("216", "\N{HEAVY SOUTH EAST ARROW}"),
        ("239", "\N{NOTCHED LOWER RIGHT-SHADOWED WHITE RIGHTWARDS ARROW}"),
        ("241", "\N{NOTCHED UPPER RIGHT-SHADOWED WHITE RIGHTWARDS ARROW}"),
        ("254", "\N{OPEN-OUTLINED RIGHTWARDS ARROW}"),
    ],
)
def test_code_ranges(code: str, symbol: str):
    assert DINGBATS[code] == symbol


def test_code_without_a_symbol():
    assert "240" not in DINGBATS
