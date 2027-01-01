# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from io import BytesIO

import pytest
from docling_core.types.doc import DoclingDocument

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
        (r"Add \sfrac{1}{2} cup", "Add 1/2 cup"),
        (r"Add 2\sfrac{1}{2} cups", "Add 2 1/2 cups"),
        (r"A \nicefrac{3}{4}-inch pipe", "A 3/4-inch pipe"),
        (r"A \sfrac[phv]{3}[/]{4} pipe", "A 3/4 pipe"),
        (r"\textbf{2\sfrac12}", "2 1/2"),
        (r"\section{The \sfrac{1}{2} rule}", "The 1/2 rule"),
    ],
)
def test_text_fraction_keeps_its_slash(body: str, expected: str):
    assert _convert(body).texts[-1].text == expected


def test_text_fraction_in_a_table_cell():
    doc = _convert(
        r"\begin{tabular}{ll}STR & Carry \\ 3 & 4\sfrac{1}{2} \\ 1 & \sfrac{1}{2}"
        r"\end{tabular}"
    )
    assert [cell.text for cell in doc.tables[0].data.table_cells] == [
        "STR",
        "Carry",
        "3",
        "4 1/2",
        "1",
        "1/2",
    ]


@pytest.mark.parametrize(
    ("preamble", "body", "expected"),
    [
        (r"\newcommand{\half}{\sfrac{1}{2}}", r"Add \half{} cup", "Add 1/2 cup"),
        (r"\newcommand{\sfrac}[2]{#1 over #2}", r"\sfrac{1}{2} cup", "1 over 2 cup"),
        (r"\newcommand{\sfrac}{SF}", r"The \sfrac{} team", "The SF team"),
    ],
)
def test_text_fraction_with_document_macros(preamble: str, body: str, expected: str):
    assert _convert(body, preamble).texts[-1].text == expected


def test_fraction_in_a_formula_stays_latex():
    markdown = _convert(r"Let $x = \sfrac{1}{2}$ hold.").export_to_markdown()
    assert r"$x = \sfrac{1}{2}$" in markdown
