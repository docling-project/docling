# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import re
from io import BytesIO

import pytest
from docling_core.types.doc import ContentLayer, DocItemLabel

from docling.backend.latex_backend import LatexDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.document_converter import DocumentConverter


def test_latex_subparagraph_heading():
    """Test \\paragraph and \\subparagraph emit heading levels 4 and 5"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\paragraph{Para Level}
    Content A.
    \\subparagraph{Subpara Level}
    Content B.
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    headers = [t for t in doc.texts if t.label == DocItemLabel.SECTION_HEADER]
    assert [(h.text, h.level) for h in headers] == [
        ("Para Level", 4),
        ("Subpara Level", 5),
    ]

    md = doc.export_to_markdown()
    assert "Content A" in md
    assert "Content B" in md


def _body_items(latex_content: bytes) -> list[tuple[str, int | None, str]]:
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()
    return [
        (item.label.value, getattr(item, "level", None), item.text)
        for item in doc.texts
        if item.content_layer == ContentLayer.BODY
    ]


def test_latex_paragraph_and_part_starred_and_short_title():
    """Test starred \\paragraph and \\part, and an optional short title, give headings"""
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    \part*{Unnumbered Part}
    \part[Short]{Long Part}
    \paragraph*{Unnumbered Para} Text A.
    \paragraph[Short]{Long Para} Text B.
    \end{document}
    """
    assert _body_items(latex_content) == [
        ("section_header", 1, "Unnumbered Part"),
        ("section_header", 1, "Long Part"),
        ("section_header", 4, "Unnumbered Para"),
        ("text", None, "Text A."),
        ("section_header", 4, "Long Para"),
        ("text", None, "Text B."),
    ]


def test_latex_redefined_paragraph_and_part_keep_their_arguments():
    """Test a document's own \\paragraph and \\part expand with their arguments"""
    latex_content = rb"""
    \documentclass{article}
    \renewcommand{\paragraph}[1]{#1}
    \renewcommand{\part}[1]{Part: #1.}
    \begin{document}
    \paragraph{Keep me} Body.

    \part{Keep me too}
    \end{document}
    """
    assert _body_items(latex_content) == [
        ("text", None, "Keep me Body."),
        ("text", None, "Part: Keep me too."),
    ]


def test_latex_redefined_paragraph_keeps_optional_argument():
    latex_content = rb"""
    \documentclass{article}
    \renewcommand{\paragraph}[2][Default]{#1: #2.}
    \begin{document}
    \paragraph[Custom]{First}

    \paragraph{Second}
    \end{document}
    """
    assert _body_items(latex_content) == [
        ("text", None, "Custom: First."),
        ("text", None, "Default: Second."),
    ]


def test_latex_bibliography():
    """Test bibliography environment parsing"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    Some text.
    \\begin{thebibliography}{9}
    \\bibitem{ref1} Author One, Title One, 2020.
    \\bibitem{ref2} Author Two, Title Two, 2021.
    \\end{thebibliography}
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    md = doc.export_to_markdown()
    assert "References" in md
    items = [item.text for item in doc.texts if item.label == DocItemLabel.LIST_ITEM]
    assert len(items) == 2
    assert items[0].startswith("[ref1] Author One")
    assert items[1].startswith("[ref2] Author Two")
    assert not any(item == "9" for item in items)


def test_latex_layout_assignments_and_bibliography_style_are_not_body_text():
    latex_content = b"""\\documentclass{article}
\\begin{document}
Visible text. \\vfuzz=2pt
\\hfuzz = 1.5pt
\\bibliographystyle{amsplain}
\\begin{thebibliography}{10}
\\bibitem{ref} Author, Title.
\\end{thebibliography}
\\end{document}
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    texts = [item.text for item in doc.texts]
    assert any("Visible text." in text for text in texts)
    assert any("[ref] Author, Title." in text for text in texts)
    assert not any(
        "=2pt" in text or "1.5pt" in text or "amsplain" in text for text in texts
    )


def test_latex_footnote():
    """Test footnote macro parsing"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    Main text\\footnote{This is a footnote}.
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    footnote_items = [t for t in doc.texts if t.label == DocItemLabel.FOOTNOTE]
    assert len(footnote_items) >= 1
    assert "footnote" in footnote_items[0].text


def test_latex_citations():
    """Test cite macros parsing"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    As shown in \\cite{smith2020} and \\citep{jones2021}.
    Also see \\ref{fig:1} and \\eqref{eq:main}.
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    # Citations are now inline with text
    md = doc.export_to_markdown()
    assert "[smith2020]" in md
    assert "[jones2021]" in md
    assert "[fig:1]" in md
    assert "[eq:main]" in md


def test_latex_reference_macros_use_brackets(tmp_path):
    """Reference and citation variants mark the key like \\ref and \\cite."""
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    See \ref{sec:m}, \pageref{sec:m}, \autoref{sec:m}, \cref{sec:m},
    \Cref{sec:m} and \vref{sec:m}.
    As \cite{knuth84}, \citealt{knuth84}, \citeauthor{knuth84} and
    \citeyear{knuth84} show.
    \end{document}
    """
    latex_path = tmp_path / "refs.tex"
    latex_path.write_bytes(latex_content)

    converter = DocumentConverter(allowed_formats=[InputFormat.LATEX])
    doc = converter.convert(latex_path).document

    md = doc.export_to_markdown()
    assert md == (
        "See [sec:m], [sec:m], [sec:m], [sec:m], [sec:m] and [sec:m]. "
        "As [knuth84], [knuth84], [knuth84] and [knuth84] show."
    )


def test_latex_starred_reference_macros_use_labels(tmp_path):
    latex_path = tmp_path / "starred-refs.tex"
    latex_path.write_bytes(
        rb"\documentclass{article}\begin{document}"
        rb"See \pageref*{p:1}, \autoref*{eq:2}, \cref*{sec:a,sec:b}, \Cref*{sec:c}, "
        rb"\vref*{tab:t} and \vref{tab:u}."
        rb"\end{document}"
    )

    converter = DocumentConverter(allowed_formats=[InputFormat.LATEX])
    doc = converter.convert(latex_path).document

    assert doc.export_to_markdown() == (
        "See [p:1], [eq:2], [sec:a,sec:b], [sec:c], [tab:t] and [tab:u]."
    )


def test_latex_reference_variants_in_table_and_nested_text(tmp_path):
    latex_path = tmp_path / "nested-refs.tex"
    latex_path.write_bytes(
        rb"\documentclass{article}\begin{document}"
        rb"See \textbf{\textit{\autoref*{eq:nested}}}."
        rb"\begin{tabular}{ll} \cref{sec:cell} & \citeauthor{author} \\ \end{tabular}"
        rb"\end{document}"
    )

    converter = DocumentConverter(allowed_formats=[InputFormat.LATEX])
    doc = converter.convert(latex_path).document

    assert "[eq:nested]" in doc.export_to_markdown()
    assert len(doc.tables) == 1
    assert [cell.text.strip() for cell in doc.tables[0].data.table_cells] == [
        "[sec:cell]",
        "[author]",
    ]


@pytest.mark.parametrize(
    "macro",
    [
        "citealt",
        "citealp",
        "Citet",
        "parencite",
        "textcite",
        "autocite",
        "footcite",
        "fullcite",
    ],
)
def test_latex_citations_keep_key_and_notes(tmp_path, macro):
    """The notes stay outside the key in body text, headings and table cells."""
    cite = "\\" + macro
    latex_path = tmp_path / "citations.tex"
    latex_path.write_text(
        r"\documentclass{article}\begin{document}"
        rf"\section{{On {cite}[12]{{a}}}}"
        rf"See {cite}{{a}}, {cite}*{{a}}, {cite}[12]{{a}} and {cite}[see][12]{{a,b}}."
        rf"\begin{{tabular}}{{l}} {cite}[see][12]{{a}} \\ \end{{tabular}}"
        r"\end{document}",
        encoding="utf-8",
    )

    converter = DocumentConverter(allowed_formats=[InputFormat.LATEX])
    doc = converter.convert(latex_path).document

    texts = [item.text for item in doc.texts if item.content_layer == ContentLayer.BODY]
    assert texts == ["On [a, 12]", "See [a], [a], [a, 12] and [see a,b, 12]."]
    assert [cell.text for cell in doc.tables[0].data.table_cells] == ["[see a, 12]"]


@pytest.mark.parametrize(
    ("definition", "use", "expected"),
    [
        (r"\newcommand{\supercite}{SC}", r"\supercite", "SC"),
        (r"\newcommand{\textcite}[1]{Author #1}", r"\textcite{k}", "Author k"),
        (r"\newcommand{\cref}[1]{Fig #1}", r"\cref{k}", "Fig k"),
    ],
)
def test_latex_custom_macro_wins_over_citation_command(
    tmp_path, definition, use, expected
):
    latex_path = tmp_path / "custom-citation.tex"
    latex_path.write_text(
        rf"\documentclass{{article}}{definition}\begin{{document}}"
        rf"In {use}. \textbf{{Bold {use}}}."
        rf"\begin{{tabular}}{{l}} Cell {use} \\ \end{{tabular}}"
        r"\end{document}",
        encoding="utf-8",
    )

    converter = DocumentConverter(allowed_formats=[InputFormat.LATEX])
    doc = converter.convert(latex_path).document

    texts = [item.text for item in doc.texts if item.content_layer == ContentLayer.BODY]
    assert texts == [f"In {expected}. Bold {expected}."]
    assert [cell.text for cell in doc.tables[0].data.table_cells] == [
        f"Cell {expected}"
    ]


def test_latex_citet_macro():
    """Test citet macro (textual citation)"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    According to \\citet{author2020}, this is correct.
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    # Citations are now inline with text
    md = doc.export_to_markdown()
    assert "[author2020]" in md
    assert "According to" in md


def test_latex_citet_macro_2():
    """Test citet citation macro - citations inline with text"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\citet{author2022} showed this.
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    # Citations are now inline with text
    md = doc.export_to_markdown()
    assert "[author2022]" in md
    assert "showed this" in md


def test_latex_nested_formatting_macros():
    """Nested formatting macros must be fully unwrapped without leaking raw commands."""
    # Each case is a single-paragraph document so we can assert on the exact text node.
    cases = [
        # (description, latex_body, expected_text)
        (
            "textsc inline stays in paragraph",
            b"\\documentclass{article}\\begin{document}Some \\textsc{small caps} text.\\end{document}",
            "Some small caps text.",
        ),
        (
            "textcolor+textbf inline stays in paragraph",
            b"\\documentclass{article}\\begin{document}Some \\textcolor{blue}{\\textbf{nested bold}} and more.\\end{document}",
            "Some nested bold and more.",
        ),
        (
            "deep nesting textcolor+textbf+textsc inline",
            b"\\documentclass{article}\\begin{document}Text \\textcolor{blue}{\\textbf{\\textsc{inline}}} here.\\end{document}",
            "Text inline here.",
        ),
        (
            "textbf wrapping textsc inline",
            b"\\documentclass{article}\\begin{document}Plain \\textbf{\\textsc{bold sc}} text.\\end{document}",
            "Plain bold sc text.",
        ),
        (
            "color name must not appear in heading",
            b"\\documentclass{article}\\begin{document}\\section{\\textcolor{blue}{\\textbf{\\textsc{[SEP]}}}}\\end{document}",
            "[SEP]",
        ),
    ]

    for description, latex_content, expected in cases:
        in_doc = InputDocument(
            path_or_stream=BytesIO(latex_content),
            format=InputFormat.LATEX,
            backend=LatexDocumentBackend,
            filename="test.tex",
        )
        backend = LatexDocumentBackend(
            in_doc=in_doc, path_or_stream=BytesIO(latex_content)
        )
        doc = backend.convert()

        all_text = " ".join(
            t.text for t in doc.texts if t.content_layer == ContentLayer.BODY
        )
        assert expected in all_text, (
            f"[{description}] expected {expected!r} in output, got: {all_text!r}"
        )

        leaked = re.findall(r"\\[a-zA-Z]+", all_text)
        assert not leaked, f"[{description}] leaked raw LaTeX commands: {leaked}"


def _convert_latex_body(body: bytes, preamble: bytes = b""):
    latex_content = (
        b"\\documentclass{article}\n\\usepackage{makeidx}\n\\makeindex\n"
        + preamble
        + b"\n\\begin{document}\n"
        + body
        + b"\n\\end{document}\n"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    return backend.convert()


@pytest.mark.parametrize(
    ("description", "body", "expected"),
    [
        (
            "paragraph",
            b"Cats\\index{cat} are animals\\index{animal!cat}.",
            ["Cats are animals."],
        ),
        (
            "optional index name",
            b"Knuth\\index[names]{Knuth, Donald} wrote it.",
            ["Knuth wrote it."],
        ),
        (
            "entry with formatting and a cross-reference",
            b"Markup\\index{markup!\\textbf{bold}|see{style}} text.",
            ["Markup text."],
        ),
        (
            "heading",
            b"\\section{Cats\\index{cat}}\nBody.",
            ["Cats", "Body."],
        ),
        (
            "list item",
            b"\\begin{itemize}\\item Cats\\index{cat} purr.\\end{itemize}",
            ["Cats purr."],
        ),
        (
            "caption",
            b"\\begin{figure}\\caption{A cat\\index{cat} photo.}\\end{figure}",
            ["A cat photo."],
        ),
        (
            "formatting macro",
            b"See \\emph{cats\\index{cat}} here.",
            ["See cats here."],
        ),
        (
            "footnote",
            b"Text\\footnote{Note\\index{note} here.} more.",
            ["Text", "Note here.", "more."],
        ),
        (
            "printed index",
            b"Body.\n\\printindex",
            ["Body."],
        ),
    ],
)
def test_latex_index_entries_are_not_body_text(
    description: str, body: bytes, expected: list[str]
):
    doc = _convert_latex_body(body)

    texts = [t.text for t in doc.texts if t.content_layer == ContentLayer.BODY]
    assert texts == expected, f"[{description}] got: {texts!r}"


def test_latex_index_entries_are_not_table_cell_text():
    doc = _convert_latex_body(
        b"\\begin{tabular}{ll}Cat\\index{cat} & Dog\\index{dog}\\\\ \\end{tabular}"
    )

    cells = [cell.text for cell in doc.tables[0].data.table_cells]
    assert cells == ["Cat", "Dog"]


def test_latex_glossary_macros_use_newacronym_entries():
    doc = _convert_latex_body(
        b"The \\gls{pdf} file. Later, \\acrshort{pdf} and \\acrlong{pdf}.",
        preamble=b"\\newacronym{pdf}{PDF}{Portable Document Format}",
    )

    texts = [t.text for t in doc.texts if t.content_layer == ContentLayer.BODY]
    assert texts == [
        "The Portable Document Format (PDF) file. "
        "Later, PDF and Portable Document Format."
    ]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b"\\gls{cat}", "cat"),
        (b"\\glspl{cat}", "cats"),
        (b"\\Gls{cat}", "Cat"),
        (b"\\GLS{cat}", "CAT"),
        (b"\\acrlongpl{pdf}", "Portable Document Formats"),
        (b"\\acrfull{pdf}", "Portable Document Format (PDF)"),
        (b"\\acrfullpl{pdf}", "Portable Document Formats (PDFs)"),
        (b"\\glsentrytext{cat}", "cat"),
        (b"\\glsentrydesc{cat}", "a small animal"),
    ],
)
def test_latex_glossary_macros_use_newglossaryentry_fields(body: bytes, expected: str):
    preamble = (
        b"\\newacronym[longplural={Portable Document Formats},"
        b"shortplural={PDFs}]{pdf}{PDF}{Portable Document Format}\n"
        b"\\newglossaryentry{cat}{name={cat},description={a small animal},"
        b"plural={cats}}"
    )
    doc = _convert_latex_body(body, preamble=preamble)

    texts = [t.text for t in doc.texts if t.content_layer == ContentLayer.BODY]
    assert texts == [expected]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (
            "We reach 79.3.\n\\iffalse\n\\section{Old}\nWe reach 76.1.\n\\fi\nDone.",
            "We reach 79.3. Done.",
        ),
        ("A \\iffalse old \\else new \\fi B", "A new B"),
        ("A \\iffalse x \\ifnum 1=1 y \\else z \\fi w \\fi B", "A B"),
        (
            "\\newif\\ifdraft A \\iffalse x \\ifdraft y \\fi z \\fi B",
            "A B",
        ),
        ("A \\iffalse $x \\iff y$ \\ifthenelse{a}{b}{c} \\fi B", "A B"),
        ("A \\iffalse x % \\fi\ny \\fi B", "A B"),
        ("A\n\n\\noindent\\iffalse x\\fi B", "A\n\nB"),
        (
            "\\newcommand{\\score}{79.3}\n\\iffalse\n\\renewcommand{\\score}{76.1}\n"
            "\\fi\nWe reach \\score.",
            "We reach 79.3.",
        ),
        ("\\newcommand{\\note}[1]{\\iffalse #1 \\fi}A \\note{x}B", "A B"),
    ],
)
def test_latex_iffalse_branch_is_dropped(body, expected):
    assert _convert_latex_body(body.encode()).export_to_markdown() == expected


@pytest.mark.parametrize(
    "body",
    [
        "\\let\\ifdraft\\iffalse A \\ifdraft\\fi B",
        "\\def\\draftfalse{\\let\\ifdraft=\\iffalse}A \\ifdraft\\fi B",
        "% \\iffalse\nA\n% \\fi\nB",
        "A \\iffalse B",
    ],
)
def test_latex_iffalse_that_hides_nothing_is_kept(body):
    assert _convert_latex_body(body.encode()).export_to_markdown() == "A B"


def test_latex_iffalse_in_verbatim_is_kept():
    code = "\\iffalse\nhidden\n\\fi"
    doc = _convert_latex_body(
        f"\\begin{{verbatim}}\n{code}\n\\end{{verbatim}}".encode()
    )

    assert [t.text for t in doc.texts if t.label == DocItemLabel.CODE] == [code]


def test_latex_iffalse_in_table_and_input_file(tmp_path):
    (tmp_path / "rows.tex").write_text(
        "\\begin{tabular}{lc}\nOurs & 79.3 \\\\\n\\iffalse\nOld & 76.1 \\\\\n\\fi\n"
        "Base & 70.2 \\\\\n\\end{tabular}\n"
    )
    main = tmp_path / "main.tex"
    main.write_text(
        "\\documentclass{article}\n\\begin{document}\n\\input{rows}\n\\end{document}\n"
    )
    in_doc = InputDocument(
        path_or_stream=main, format=InputFormat.LATEX, backend=LatexDocumentBackend
    )
    doc = LatexDocumentBackend(in_doc=in_doc, path_or_stream=main).convert()

    assert [[cell.text for cell in row] for row in doc.tables[0].data.grid] == [
        ["Ours", "79.3"],
        ["Base", "70.2"],
    ]
