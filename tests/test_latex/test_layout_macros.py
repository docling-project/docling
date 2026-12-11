# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from io import BytesIO

import pytest
from docling_core.types.doc import ContentLayer

from docling.backend.latex_backend import LatexDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument


def _body_texts(document_class: bytes, body: bytes) -> list[str]:
    latex_content = (
        b"\\documentclass{" + document_class + b"}\n"
        b"\\begin{document}\n" + body + b"\n\\end{document}\n"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()
    return [t.text for t in doc.texts if t.content_layer == ContentLayer.BODY]


@pytest.mark.parametrize(
    "macro",
    [
        b"\\pagestyle{empty}",
        b"\\thispagestyle{empty}",
        b"\\pagenumbering{roman}",
        b"\\markboth{Left head}{Right head}",
        b"\\markright{Right head}",
        b"\\lhead{Left head}",
        b"\\chead{Centre head}",
        b"\\rhead{Right head}",
        b"\\lfoot{Left foot}",
        b"\\cfoot{Page foot}",
        b"\\rfoot{Right foot}",
        b"\\lhead[Even head]{Odd head}",
        b"\\addcontentsline{toc}{section}{Preface}",
        b"\\addcontentsline{toc}{chapter}{\\protect\\numberline{}Bibliography}",
        b"\\addtocontents{toc}{\\protect\\newpage}",
        b"\\addtocounter{page}{1}",
        b"\\stepcounter{section}",
        b"\\refstepcounter{section}",
        b"\\enlargethispage{2\\baselineskip}",
        b"\\enlargethispage*{1cm}",
        b"\\linespread{1.5}",
        b"\\addvspace{1cm}",
        b"\\hyphenation{data-base micro-scope}",
        b"\\nocite{knuth84}",
        b"\\pagebreak[4]",
        b"\\nopagebreak[4]",
        b"\\linebreak[4]",
        b"\\nolinebreak[4]",
    ],
)
def test_latex_layout_macro_arguments_are_not_body_text(macro: bytes):
    texts = _body_texts(b"article", b"Before.\n" + macro + b"\nAfter.")

    assert texts == ["Before. After."], f"[{macro.decode()}] got: {texts!r}"


def test_latex_layout_macros_in_a_book():
    texts = _body_texts(
        b"book",
        b"\\thispagestyle{empty}\n"
        b"\\pagenumbering{roman}\n"
        b"Preface text.\n"
        b"\\chapter*{Bibliography}\n"
        b"\\addcontentsline{toc}{chapter}{Bibliography}\n"
        b"\\markboth{Bibliography}{Bibliography}\n"
        b"The references.\\pagebreak[4]",
    )

    assert texts == ["Preface text.", "Bibliography", "The references."]
