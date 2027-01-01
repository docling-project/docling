# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from io import BytesIO

import pytest
from docling_core.types.doc import ContentLayer, DoclingDocument

from docling.backend.latex_backend import LatexDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument


def _convert(body: str) -> DoclingDocument:
    latex_content = (
        rf"\documentclass{{article}}\begin{{document}}{body}\end{{document}}"
    ).encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    return backend.convert()


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (r"Set \lstinline|x = 1| now.", "Set x = 1 now."),
        (r"Set \lstinline[language=C]!x = 1! now.", "Set x = 1 now."),
        (r"Set \lstinline{f({a: 1})} now.", "Set f({a: 1}) now."),
        (r"Set \Verb|x = 1| now.", "Set x = 1 now."),
        (r"Set \Verb*|x = 1| now.", "Set x = 1 now."),
        (r"Set \Verb*[fontsize=\small]|x = 1| now.", "Set x = 1 now."),
        (r"Set \mintinline{python}{x = 1} now.", "Set x = 1 now."),
        (r"Set \mintinline[breaklines]{sh}|x = 1| now.", "Set x = 1 now."),
        # % and $ do not start a comment or a formula in code.
        (r"If \lstinline|x % 2| is 0, stop.", "If x % 2 is 0, stop."),
        (r"Print \lstinline|$HOME| first. Stop.", "Print $HOME first. Stop."),
        (r"Open \lstinline|C:\temp\new| now.", "Open C:\\temp\\new now."),
        # A backslash is part of the code, except in the argument of another macro,
        # where special characters are escaped. pandoc writes all code like this.
        (r"\textbf{Match} \lstinline!a\{3\}! now.", r"Match a\{3\} now."),
        (r"\textbf{Set \lstinline!\{a: 5\%\}! now.}", "Set {a: 5%} now."),
        (r"\textbf{Run \lstinline!C:\\new\_a \&\& b\^2!.}", r"Run C:\new_a && b^2."),
        (
            r"\newcommand{\passthrough}[1]{#1}"
            r"Run \passthrough{\lstinline@echo $HOME \% \_a@}. Stop.",
            r"Run echo $HOME % _a. Stop.",
        ),
        # A renamed macro is replaced in the text, but not in code.
        (
            r"\newcommand{\tbf}{\textbf}"
            r"\lstinline|\tbf{a}| \mintinline{tex}{\tbf} \Verb!\tbf{c}!, \tbf{d}, e.",
            r"\tbf{a} \tbf \tbf{c}, d, e.",
        ),
        # Without an end, the source is read as before.
        ("The \\lstinline|x is open.\n\nNext | one.", "The |x is open. Next | one."),
        (r"The \lstinline macro.", "The macro."),
        (r"The \lstinline|" + "x" * 1000 + "|.", "The |" + "x" * 1000 + "|."),
    ],
)
def test_latex_inline_code_macros_keep_their_code(body: str, expected: str) -> None:
    texts = [
        item.text
        for item in _convert(body).texts
        if item.content_layer == ContentLayer.BODY
    ]
    assert " ".join(texts) == expected


def test_latex_inline_code_in_a_table_cell_can_hold_an_ampersand() -> None:
    table = _convert(
        r"\begin{tabular}{ll}\lstinline|a & b| & and \\ \lstinline|~a| & not"
        r"\end{tabular}"
    ).tables[0]

    assert [[cell.text for cell in row] for row in table.data.grid] == [
        ["a & b", "and"],
        ["~a", "not"],
    ]
