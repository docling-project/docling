# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Links in LaTeX: a target that is not valid, and links around code and formulas."""

from io import BytesIO

from docling_core.types.doc import ContentLayer, DocItemLabel

from docling.backend.latex_backend import LatexDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import DoclingDocument, InputDocument


def _convert_latex(latex_content: bytes) -> DoclingDocument:
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    return backend.convert()


def test_latex_href_with_a_bad_target_keeps_the_rest_of_the_document():
    """A target that is not a URL keeps the text of the link, without a target.

    The error must not end the conversion: the heading and the text after the
    link stay, each once and in order.
    """
    doc = _convert_latex(
        rb"""\documentclass{article}
\begin{document}Before \href{https://[bad}{words} after.\section{Next}Tail.\end{document}
"""
    )

    body = [
        (type(item).__name__, item.text, item.hyperlink)
        for item in doc.texts
        if item.content_layer == ContentLayer.BODY
    ]
    assert body == [
        ("TextItem", "Before words after.", None),
        ("SectionHeaderItem", "Next", None),
        ("TextItem", "Tail.", None),
    ]
    assert doc.export_to_markdown() == "Before words after.\n\n## Next\n\nTail."


def test_latex_href_keeps_its_target_on_code_and_formulas():
    """A link around \\texttt or a formula is on the code or formula item."""
    doc = _convert_latex(
        rb"""\documentclass{article}
\begin{document}
See \href{https://example.com/a}{plain}, \href{https://example.com/b}{\texttt{code}} or \href{https://example.com/c}{$x$}.
\end{document}
"""
    )

    runs = [
        (item.label, item.text, str(item.hyperlink) if item.hyperlink else None)
        for item in doc.texts
        if item.content_layer == ContentLayer.BODY
    ]
    assert runs == [
        (DocItemLabel.TEXT, "See ", None),
        (DocItemLabel.TEXT, "plain", "https://example.com/a"),
        (DocItemLabel.TEXT, ", ", None),
        (DocItemLabel.CODE, "code", "https://example.com/b"),
        (DocItemLabel.TEXT, " or ", None),
        (DocItemLabel.FORMULA, "x", "https://example.com/c"),
        (DocItemLabel.TEXT, ".", None),
    ]
    doclang = doc.export_to_doclang()
    for target in ("a", "b", "c"):
        assert f'uri="https://example.com/{target}"' in doclang
