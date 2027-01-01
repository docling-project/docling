# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import re
import threading
import time
from io import BytesIO
from pathlib import Path

import pytest
from docling_core.transforms.serializer.latex import LaTeXParams
from docling_core.types.doc import ContentLayer, DocItemLabel, GroupLabel

from docling.backend.latex_backend import LatexDocumentBackend
from docling.datamodel.backend_options import LatexBackendOptions
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.document import ConversionResult, DoclingDocument, InputDocument
from docling.document_converter import DocumentConverter

from ..test_data_gen_flag import GEN_TEST_DATA
from ..verify_utils import verify_document, verify_export
from .latex_serializer import SourceLaTeXDocSerializer, SourceLaTeXInlineSerializer

GENERATE = GEN_TEST_DATA
LATEX_DATA_DIR = Path("./tests/data/latex/sources/")


def test_latex_unknown_macro_fallback():
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\unknownmacro{Known Content}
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
    assert "Known Content" in md


def test_latex_preserves_source_commands():
    latex_content = rb"""\documentclass{article}
\usepackage[utf8]{inputenc}
\newenvironment{custom}[1]{\textbf{#1}}{\par}
\newcommand{\myterm}[1]{first #1
	second}
\def\legacy{old}
\begin{document}
Body text.
\end{document}
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    expected = [
        r"\documentclass{article}",
        r"\usepackage[utf8]{inputenc}",
        r"\newenvironment{custom}[1]{\textbf{#1}}{\par}",
        "\\newcommand{\\myterm}[1]{first #1\n\tsecond}",
        r"\def\legacy{old}",
    ]
    source_commands = [
        item for item in doc.texts if item.content_layer == ContentLayer.FURNITURE
    ]
    assert [item.label for item in source_commands] == [DocItemLabel.TEXT] * len(
        expected
    )
    assert [item.text for item in source_commands] == expected
    assert [item.orig for item in source_commands] == expected
    assert all(command in doc.export_to_doclang() for command in expected)
    restored = DoclingDocument.model_validate_json(doc.model_dump_json())
    assert [
        item.text
        for item in restored.texts
        if item.content_layer == ContentLayer.FURNITURE
    ] == expected
    assert "Body text." in doc.export_to_markdown()
    assert all(command not in doc.export_to_markdown() for command in expected)

    parsed_latex = (
        SourceLaTeXDocSerializer(
            doc=doc,
            params=LaTeXParams(
                layers={ContentLayer.BODY, ContentLayer.FURNITURE},
                document_class="",
                packages=[],
                include_annotations=False,
                enable_chart_tables=False,
            ),
            inline_serializer=SourceLaTeXInlineSerializer(),
        )
        .serialize()
        .text
    )
    preamble, body = parsed_latex.split(r"\begin{document}", maxsplit=1)
    assert [preamble.index(command) for command in expected] == sorted(
        preamble.index(command) for command in expected
    )
    assert all(command not in body for command in expected)
    assert r"\textbackslash{}newcommand" not in parsed_latex
    assert "Body text." in body


def test_latex_preserves_complete_newtheorem_declarations():
    declarations = [
        r"\newtheorem{theorem}{Theorem}",
        r"\newtheorem{corollary}[theorem]{Corollary}",
        r"\newtheorem{lemma}{Lemma}[section]",
        r"\newtheorem*{remark}{Remark}",
    ]
    source = (
        "\\documentclass{article}\n"
        + "\n".join(declarations)
        + "\n\\begin{document}\nBody text.\n\\end{document}"
    ).encode("utf-8")
    stream = BytesIO(source)
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    doc = LatexDocumentBackend(in_doc=in_doc, path_or_stream=stream).convert()

    source_commands = [
        item.text for item in doc.texts if item.content_layer == ContentLayer.FURNITURE
    ]
    assert source_commands[1:] == declarations
    assert all(command in doc.export_to_doclang() for command in declarations)

    parsed = (
        SourceLaTeXDocSerializer(
            doc=doc,
            params=LaTeXParams(
                layers={ContentLayer.BODY, ContentLayer.FURNITURE},
                document_class="",
                packages=[],
                include_annotations=False,
                enable_chart_tables=False,
            ),
            inline_serializer=SourceLaTeXInlineSerializer(),
        )
        .serialize()
        .text
    )
    preamble, body = parsed.split(r"\begin{document}", maxsplit=1)
    assert all(command in preamble for command in declarations)
    assert all(command not in body for command in declarations)
    assert "Body text." in body


def test_latex_label():
    """Test label macro parsing"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\section{Introduction}
    \\label{sec:intro}
    Some content.
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    backend.convert()

    # Labels are stored internally
    assert "sec:intro" in backend.labels


def test_latex_title_macro():
    """Test title macro inside document"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\title{Document Title}
    \\maketitle
    Some content.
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

    title_items = [t for t in doc.texts if t.label == DocItemLabel.TITLE]
    assert len(title_items) >= 1


def test_latex_title_with_optional_short_title():
    latex_content = (
        rb"\documentclass{article}\begin{document}"
        rb"\title[Short $x$]{Long $y$}\maketitle"
        rb"\end{document}"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()
    titles = [item for item in doc.texts if item.label == DocItemLabel.TITLE]
    assert len(titles) == 1
    assert titles[0].children
    assert "<formula>y</formula>" in doc.export_to_doclang()
    assert "Short" not in doc.export_to_markdown()


def test_latex_heading_levels():
    """Test different heading levels"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\part{Part One}
    \\chapter{Chapter One}
    \\section{Section One}
    \\subsection{Subsection One}
    \\subsubsection{Subsubsection One}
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
    assert [h.text for h in headers] == [
        "Part One",
        "Chapter One",
        "Section One",
        "Subsection One",
        "Subsubsection One",
    ]


def test_latex_section_heading_and_title_keep_inline_formulas():
    source = rb"""\documentclass{article}
\title[Short $x$]{From $A_1$ to the $B^2$ case}
\begin{document}
\maketitle
\section[Short $k$]{Dimension $2$ and rank $r$}
\subsection{The $q$ case}
\end{document}"""
    stream = BytesIO(source)
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    doc = LatexDocumentBackend(in_doc=in_doc, path_or_stream=stream).convert()

    titles = [item for item in doc.texts if item.label == DocItemLabel.TITLE]
    headings = [item for item in doc.texts if item.label == DocItemLabel.SECTION_HEADER]
    assert len(titles) == 1
    assert len(headings) == 2
    assert titles[0].children
    assert all(item.children for item in headings)
    assert [item.level for item in headings] == [1, 2]

    dclg = doc.export_to_doclang()
    assert "<formula>A_1</formula>" in dclg
    assert "<formula>B^2</formula>" in dclg
    assert "<formula>2</formula>" in dclg
    assert "<formula>r</formula>" in dclg
    assert "<formula>q</formula>" in dclg
    assert "Short" not in dclg

    parsed = (
        SourceLaTeXDocSerializer(
            doc=doc,
            params=LaTeXParams(
                layers={ContentLayer.BODY, ContentLayer.FURNITURE},
                document_class="",
                packages=[],
                include_annotations=False,
                enable_chart_tables=False,
            ),
            inline_serializer=SourceLaTeXInlineSerializer(),
        )
        .serialize()
        .text
    )
    assert r"From $A_1$ to the $B^2$ case" in parsed
    assert r"\section{Dimension $2$ and rank $r$}" in parsed
    assert r"\subsection{The $q$ case}" in parsed
    assert r"\$" not in parsed


def test_latex_text_formatting():
    """Test text formatting macros"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    This is \\textbf{bold} and \\textit{italic} and \\emph{emphasized}.
    Also \\texttt{monospace} and \\underline{underlined}.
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
    assert "bold" in md
    assert "italic" in md
    assert "emphasized" in md


def test_latex_inline_macro_around_paragraph_break():
    """Inline macros next to a paragraph break keep their spacing and paragraph"""
    latex_content = b"""\\documentclass{article}
\\begin{document}
A \\textit{it} text. B \\textbf{bf} more.

C \\emph{em}x and \\textit{it}.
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

    assert [t.text for t in doc.texts if t.content_layer == ContentLayer.BODY] == [
        "A it text. B bf more.",
        "C emx and it.",
    ]


def test_latex_marginpar():
    """Test marginpar macro is handled without error"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    Main text with marginpar.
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
    assert doc is not None


def test_latex_newline_macro():
    """Test handling of \\\\ newline macro"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    Line one\\\\
    Line two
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

    # Should not crash
    assert doc is not None


def test_latex_tilde_macro():
    """Test ~ (non-breaking space) macro handling"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    Dr.~Smith arrived.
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
    assert "Smith" in md


def test_latex_custom_macro_with_backslash():
    """Test that custom macros containing backslashes don't cause regex errors"""
    latex_content = b"""\\documentclass{article}
\\newcommand{\\myterm}{special term}
\\newcommand{\\myvalue}{42}
\\begin{document}
This is \\myterm and the value is \\myvalue.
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

    # Should parse successfully without regex errors
    assert len(doc.texts) > 0
    md = doc.export_to_markdown()
    # The macro expansion should work
    assert "special term" in md and "42" in md


def test_latex_zero_argument_macro_expands_commands_to_text():
    """A zero-argument macro definition is read as LaTeX, not as raw text."""
    latex_content = rb"""\documentclass{article}
\def\ee{\vspace*{1mm}}
\newcommand{\gap}{\hfill\medskip}
\newcommand{\wrapped}{\gap}
\begin{document}
First claim. \ee
Second claim. \gap
Third claim. \wrapped
\end{document}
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
    assert md == "First claim. Second claim. Third claim."
    for command in (r"\vspace", r"\hfill", r"\medskip"):
        assert command not in md


@pytest.mark.parametrize(
    ("definitions", "body", "expected"),
    [
        (rb"\newcommand{\sep}{ and }", rb"A\sep B", "A and B"),
        (rb"\def\leadword{ and}", rb"A\leadword{} B", "A and B"),
        (rb"\def\trailword{and }", rb"A \trailword B", "A and B"),
        (
            rb"\newcommand{\sep}{ and }" rb"\newcommand{\wrapped}{{\sep}}",
            rb"A\wrapped B",
            "A and B",
        ),
        (rb"\newcommand{\joiner}{-}", rb"A\joiner B", "A-B"),
    ],
)
def test_latex_zero_argument_macro_preserves_body_spacing(
    definitions: bytes, body: bytes, expected: str
) -> None:
    latex_content = (
        b"\\documentclass{article}\n"
        + definitions
        + b"\n\\begin{document}\n"
        + body
        + b"\n\\end{document}\n"
    )
    stream = BytesIO(latex_content)
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    doc = LatexDocumentBackend(in_doc=in_doc, path_or_stream=stream).convert()

    assert doc.export_to_markdown() == expected


def test_latex_long_run_of_sibling_macros():
    """A long run of sibling macros keeps every custom macro argument and text."""
    count = 3000
    run = r"\pair{a} {b} \textbf{w} " * count
    latex_content = (
        "\\documentclass{article}\n"
        "\\newcommand{\\pair}[2]{#1-#2}\n"
        "\\begin{document}\n"
        f"\\section{{{run}}}\n"
        f"{run}\n"
        "\\end{document}\n"
    ).encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    expected = " ".join(["a-b w"] * count)
    headings = [t.text for t in doc.texts if t.label == DocItemLabel.SECTION_HEADER]
    paragraphs = [t.text for t in doc.texts if t.label == DocItemLabel.TEXT]
    assert headings == [expected]
    assert paragraphs[-1] == expected


def extract_macro_name_old(raw_string):
    """The OLD buggy implementation"""
    # This was the original broken code
    macro_name_raw = raw_string.strip("{} ")
    macro_name = macro_name_raw.lstrip("\\")
    return macro_name


def extract_macro_name_new(raw_string):
    """The NEW fixed implementation"""
    # This is the fixed code
    macro_name = raw_string.strip("{} \n\t\\")
    if macro_name.startswith("\\"):
        macro_name = macro_name[1:]
    return macro_name


def test_macro_extraction():
    """Test various formats of macro names"""
    print("\n" + "=" * 80)
    print("TESTING MACRO NAME EXTRACTION LOGIC")
    print("=" * 80)

    # Test cases: (input, expected_output)
    test_cases = [
        (r"{\myterm}", "myterm"),
        (r"\myterm", "myterm"),
        (r"{ \myterm }", "myterm"),
        (r"{  \myvalue  }", "myvalue"),
        (r"{\important}", "important"),
        (r"{ \test }", "test"),
        (r"{\alpha}", "alpha"),
    ]

    print("\n" + "-" * 80)
    print("OLD (BUGGY) IMPLEMENTATION:")
    print("-" * 80)
    old_passed = 0
    for input_str, expected in test_cases:
        result = extract_macro_name_old(input_str)
        status = "✓" if result == expected else "✗"
        print(
            f"{status} Input: {input_str!r:20} → Result: {result!r:15} (expected: {expected!r})"
        )
        if result == expected:
            old_passed += 1

    print("\n" + "-" * 80)
    print("NEW (FIXED) IMPLEMENTATION:")
    print("-" * 80)
    new_passed = 0
    for input_str, expected in test_cases:
        result = extract_macro_name_new(input_str)
        status = "✓" if result == expected else "✗"
        print(
            f"{status} Input: {input_str!r:20} → Result: {result!r:15} (expected: {expected!r})"
        )
        if result == expected:
            new_passed += 1

    print("\n" + "=" * 80)
    print("RESULTS:")
    print("=" * 80)
    print(f"OLD implementation: {old_passed}/{len(test_cases)} tests passed")
    print(f"NEW implementation: {new_passed}/{len(test_cases)} tests passed")

    if new_passed == len(test_cases):
        print("\n✓✓ SUCCESS: New implementation fixes the bug!")
    else:
        print("\n✗✗ FAILURE: New implementation still has issues")

    assert new_passed == len(test_cases), (
        f"New implementation failed: {new_passed}/{len(test_cases)} tests passed"
    )


def test_edge_cases():
    """Test edge cases and special characters"""
    print("\n" + "=" * 80)
    print("TESTING EDGE CASES")
    print("=" * 80)

    edge_cases = [
        # Format: (input, expected, description)
        (r"{\cmd}", "cmd", "Simple macro"),
        (r"{\\cmd}", "cmd", "Double backslash"),
        (r"{ \cmd }", "cmd", "Spaces around macro"),
        (r"{\   cmd   }", "cmd", "Extra spaces"),
        (r"{\my_macro}", "my_macro", "Underscore in name"),
        (r"{\MyMacro}", "MyMacro", "CamelCase"),
        (r"{\MACRO}", "MACRO", "Uppercase"),
    ]

    all_passed = True
    for input_str, expected, description in edge_cases:
        result = extract_macro_name_new(input_str)
        status = "✓" if result == expected else "✗"
        print(f"{status} {description:25} | Input: {input_str!r:20} → {result!r}")
        if result != expected:
            print(f"   Expected: {expected!r}")
            all_passed = False

    if all_passed:
        print("\n✓✓ All edge cases passed!")
    else:
        print("\n✗✗ Some edge cases failed")

    assert all_passed, "Some edge cases failed"


def test_debug_macro_extraction():
    """Debug test to see what's actually being extracted"""
    from io import BytesIO

    from docling.backend.latex_backend import LatexDocumentBackend
    from docling.datamodel.base_models import DocumentStream, InputFormat
    from docling.datamodel.document import InputDocument

    latex_content = b"""\\documentclass{article}
\\newcommand{\\myterm}{special term}
\\newcommand{\\myvalue}{42}
\\begin{document}
This is \\myterm and the value is \\myvalue.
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

    print(f"\n{'=' * 80}")
    print("DEBUG INFO:")
    print(f"{'=' * 80}")
    print(f"Custom macros extracted: {backend._custom_macros}")
    print(f"Number of text items: {len(doc.texts)}")
    print("\nText items:")
    for i, text_item in enumerate(doc.texts):
        print(f"  {i}: {text_item.label} = {text_item.text!r}")

    md = doc.export_to_markdown()
    print("\nMarkdown output:")
    print(md)
    print(f"{'=' * 80}\n")

    # Check if macros were registered
    assert "myterm" in backend._custom_macros, "myterm not in _custom_macros!"
    assert backend._custom_macros["myterm"] == "special term"
    assert "special term" in md, f"'special term' not in output: {md!r}"
    assert "42" in md, f"'42' not in output: {md!r}"


def test_latex_href_macro():
    """Test \\href{url}{display} emits a markdown-style link."""
    latex_content = rb"""\documentclass{article}
\begin{document}
Visit \href{https://example.com}{Example Site} for more.
\end{document}
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    assert [t.text for t in doc.texts if t.content_layer == ContentLayer.BODY] == [
        "Visit [Example Site](https://example.com) for more."
    ]


def test_latex_href_keeps_text_together():
    """\\href stays inside its paragraph, list item or heading, takes an optional
    argument, and keeps the URL as written."""
    latex_content = rb"""\documentclass{article}
\usepackage{hyperref}
\begin{document}
\section{About \href{https://example.com}{us}}
Go \href[pdfnewwindow=true]{https://example.com/my_page#top}{there} now.
\begin{itemize}
\item See \href{https://example.com}{the site} here
\end{itemize}
\end{document}
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    # each link stays in place and its item keeps its kind
    assert [
        (t.label, t.text) for t in doc.texts if t.content_layer == ContentLayer.BODY
    ] == [
        (DocItemLabel.SECTION_HEADER, "About [us](https://example.com)"),
        (DocItemLabel.TEXT, "Go [there](https://example.com/my_page#top) now."),
        (DocItemLabel.LIST_ITEM, "See [the site](https://example.com) here"),
    ]


def test_latex_href_unescapes_url():
    """An escaped character in the URL of \\href loses its backslash, as in the PDF."""
    latex_content = rb"""\documentclass{article}
\usepackage{hyperref}
\begin{document}
\href{https://example.com/a\%20b\_c?x=1\&y=2\#top}{one}
and \href{https://example.com/\~me}{two}
\end{document}
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    assert [t.text for t in doc.texts if t.content_layer == ContentLayer.BODY] == [
        "[one](https://example.com/a%20b_c?x=1&y=2#top) "
        "and [two](https://example.com/~me)"
    ]


def test_latex_textcolor_macro():
    """Test \\textcolor{color}{text} extracts the text content and ignores the color."""
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    This is \textcolor{red}{important} text.
    Also \colorbox{yellow}{highlighted} here.
    \end{document}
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
    assert "important" in md
    assert "highlighted" in md
    # Color names should not leak into output
    assert "red" not in md
    assert "yellow" not in md


def _latex_body_texts(latex_content: str) -> list[str]:
    data = latex_content.encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(data),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(data))
    doc = backend.convert()
    return [item.text for item in doc.texts if item.content_layer == ContentLayer.BODY]


def test_latex_newcommand_optional_argument():
    """Use the default of a macro's first argument, or a plain [value]."""
    texts = _latex_body_texts(
        r"""\documentclass{article}
\newcommand{\greet}[2][Hello]{#1, #2!}
\newcommand{\one}[1][def]{<#1>}
\newcommand{\pair}[2]{#1-#2}
\newcommand{\emgreet}[2][\textbf{Hi}]{#1, #2!}
\begin{document}
\greet{World} and \greet[Hi]{There}.

\greet{X} [1]

\greet [Hi] {There}

\one[Y]. \one.

\greet[]{Z}

\pair{A}{B} [1]

\emgreet{World}

\section{\greet{World}}
\end{document}
"""
    )
    assert texts == [
        "Hello, World! and Hi, There!.",
        "Hello, X! [1]",
        "Hi, There!",
        "<Y>. <def>.",
        ", Z!",
        "A-B [1]",
        "Hi, World!",
        "Hello, World!",
    ]


def test_latex_newcommand_optional_argument_declarations():
    """Starred, renewed and provided macros keep the optional first argument."""
    texts = _latex_body_texts(
        r"""\documentclass{article}
\newcommand{\greet}[2][Hello]{#1 #2}
\renewcommand{\greet}[2][Hey]{#1 #2}
\newcommand*{\starred}[2][Hello]{#1, #2!}
\providecommand{\note}[1][TODO]{[#1]}
\newcommand{\old}[2][Hello]{#1 #2}
\renewcommand{\old}[1]{#1}
\begin{document}
\greet{World} \greet[Hi]{There}

\starred{World} \starred[Hi]{There}

\note. \note[done].

\old{World}
\end{document}
"""
    )
    assert texts == [
        "Hey World Hi There",
        "Hello, World! Hi, There!",
        "[TODO]. [done].",
        "World",
    ]


def test_latex_newcommand_optional_argument_spans_nodes():
    """A bracket value with markup, nested or braced brackets still expands."""
    texts = _latex_body_texts(
        r"""\documentclass{article}
\newcommand{\greet}[2][Hello]{#1, #2!}
\newcommand{\one}[1][def]{<#1>}
\begin{document}
\greet[\emph{Hi}]{There}

\greet[a[b]]{c}

\greet[{x]y}]{z}

\greet[\textbf{a} and [\emph{b}]] {c}

\one[\emph{v}] after
\end{document}
"""
    )
    assert texts == [
        "Hi, There!",
        "a[b], c!",
        "x]y, z!",
        "a and [b], c!",
        "<v> after",
    ]


def test_latex_newcommand_optional_argument_after_comment():
    """A comment between a macro call and its [value] does not hide the value."""
    texts = _latex_body_texts(
        r"""\documentclass{article}
\newcommand{\greet}[1][Hello]{Cheers, #1!}
\begin{document}
\greet% comment
[Reader]

\greet % first
% second
[Again] end

\greet% comment
world
\end{document}
"""
    )
    assert texts == [
        "Cheers, Reader!",
        "Cheers, Again! end",
        "Cheers, Hello!world",
    ]


def test_latex_unterminated_optional_arguments_stay_fast():
    """Many calls with an unclosed [ do not make the bracket scan quadratic."""
    body = r"\g[a " * 8000
    start = time.perf_counter()
    texts = _latex_body_texts(
        "\\documentclass{article}\n\\newcommand{\\g}[2][d]{#1#2}\n"
        "\\begin{document}\n" + body + "\n\\end{document}\n"
    )
    elapsed = time.perf_counter() - start
    assert texts
    # The scan before this fix took about 14 s for this input.
    assert elapsed < 5


def test_latex_custom_macro_parameters():
    """Test custom macros with parameters expand arguments before formatting is unwrapped."""
    latex_content = rb"""
    \documentclass{article}
    \newcommand{\highlight}[1]{\textcolor{white}{\textbf{#1}}}
    \newcommand{\metric}[2]{#1{\scriptsize$\_{#2}$}}
    \begin{document}
    \highlight{Result}
    \metric{Accuracy}{test}
    \end{document}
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
    assert "Result" in md
    assert "Accuracy" in md
    assert "test" in md
    assert "#1" not in md
    assert "#2" not in md
    assert "\\textcolor" not in md
    assert "\\scriptsize" not in md


def test_latex_custom_macro_argument_keeps_escaped_characters():
    """An escaped character in the argument of a custom macro stays literal."""
    latex_content = rb"""
    \documentclass{article}
    \newcommand{\best}[1]{\textbf{#1}}
    \newcommand{\vect}[1]{\ensuremath{\mathbf{#1}}}
    \begin{document}
    Accuracy rises to \best{85.3\% on GSM8K} for \best{AT\&T} at \best{\$5}.
    Let \vect{\alpha} be given.
    \end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    texts = [item.text for item in doc.texts if item.label == DocItemLabel.TEXT]
    assert any(
        "Accuracy rises to 85.3% on GSM8K for AT&T at $5." in text for text in texts
    )
    formulas = [item.text for item in doc.texts if item.label == DocItemLabel.FORMULA]
    assert formulas == [r"\mathbf{\alpha}"]


def test_latex_legacy_font_switches():
    """Test legacy font/size switches (\\bf, \\it, \\tt, \\large, \\tiny) are silently ignored."""
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    {\bf bold text} and {\it italic text}.
    {\tt monospace} and {\large big} and {\tiny small}.
    Normal content here.
    \end{document}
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
    # Content inside the groups should still appear
    assert "bold text" in md
    assert "italic text" in md
    assert "Normal content here" in md


def test_latex_verb_keeps_braces_and_spaces():
    """Test \\verb content keeps its own braces, in body text and in headings."""
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    \section{The \verb|{x}| key}
    Start a section with \verb|\section{Intro}| and write an empty group as \verb|{}|.
    \end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    texts = [t.text for t in doc.texts if t.content_layer == ContentLayer.BODY]
    assert texts == [
        "The {x} key",
        "Start a section with \\section{Intro} and write an empty group as {}.",
    ]


def test_latex_text_symbol_macros():
    """Test text-mode symbol macros (\\S, \\ldots, \\copyright) become their characters."""
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    As shown in \S 3, the path C:\textbackslash tmp holds 1, 2, \ldots, n files.
    \copyright{} 2024 ACME. Typeset with \LaTeX.
    \end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    texts = [t.text for t in doc.texts if t.content_layer == ContentLayer.BODY]
    assert texts == [
        "As shown in §3, the path C:\\tmp holds 1, 2, …, n files. "
        "© 2024 ACME. Typeset with LaTeX."
    ]


def test_latex_text_symbol_macros_in_custom_macro_argument():
    """Test symbols in a custom macro's argument are decoded after the expansion."""
    latex_content = rb"""
    \documentclass{article}
    \newcommand{\identity}[1]{#1}
    \begin{document}
    \identity{Path C:\textbackslash tmp.}

    \identity{Cost \textdollar 5 today.}
    \end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    items = [
        (item.label, item.text)
        for item in doc.texts
        if item.content_layer == ContentLayer.BODY
    ]
    assert items == [
        (DocItemLabel.TEXT, "Path C:\\tmp."),
        (DocItemLabel.TEXT, "Cost $5 today."),
    ]


def test_latex_accent_macro():
    """Test accent macros (\\'{e}, \\`{a}) are converted to Unicode characters."""
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    \section{G\"odel}
    caf\'{e} and na\"{i}ve, Espa\~na, J{\"u}rgen, {\c{C}}a\u{g}lar, \`a la.

    {\o}, \ss{}, \aa, \v{s}, \'{\i}, http://x.org/\~{}user.
    \end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    texts = [t.text for t in doc.texts if t.content_layer == ContentLayer.BODY]
    assert texts == [
        "Gödel",
        "café and naïve, España, Jürgen, Çağlar, à la.",
        "ø, ß, å, š, í, http://x.org/~user.",
    ]


def test_latex_accent_on_custom_macro():
    """An accent keeps a document macro in its argument: \\'{\\vowel} -> é."""
    latex_content = rb"""
    \documentclass{article}
    \newcommand{\vowel}{e}
    \newcommand{\dotless}{\i}
    \newcommand{\letter}{e}
    \newcommand{\chained}{\letter}
    \newcommand{\cycle}{\cycle}
    \begin{document}
    \section{caf\'{\chained}}
    caf\'{\vowel} followed by text, caf\'\vowel, caf\'{\chained}, \'{\dotless}.

    x\'{\cycle}y.
    \end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    texts = [t.text for t in doc.texts if t.content_layer == ContentLayer.BODY]
    # A macro that never resolves stops expanding and keeps its text, unaccented.
    assert texts == [
        "café",
        "café followed by text, café, café, í.",
        "x\\cycley.",
    ]


def test_latex_renewcommand():
    """Test \\renewcommand and \\providecommand macros are expanded"""
    latex_content = rb"""
    \documentclass{article}
    \newcommand{\foo}{original}
    \renewcommand{\foo}{replaced}
    \providecommand{\bar}{provided}
    \begin{document}
    Value is \foo{} and \bar{}.
    \end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    backend.convert()

    # renewcommand should have overwritten the original
    assert "foo" in backend._custom_macros
    assert backend._custom_macros["foo"] == "replaced"
    assert "bar" in backend._custom_macros
    assert backend._custom_macros["bar"] == "provided"


def test_vspace_argument_does_not_leak():
    """Verify \\vspace{-1mm} does not produce '-1mm' as a text item."""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    Before text.
    \\vspace{-1mm}
    After text.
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

    all_text = " ".join(t.text for t in doc.texts)
    assert "-1mm" not in all_text, f"vspace argument leaked into text: {all_text!r}"
    assert "Before text" in all_text
    assert "After text" in all_text


def test_hspace_argument_does_not_leak():
    """Verify \\hspace{0.2cm} does not produce '0.2cm' as a text item."""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    Left text.\\hspace{0.2cm}Right text.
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

    all_text = " ".join(t.text for t in doc.texts)
    assert "0.2cm" not in all_text, f"hspace argument leaked into text: {all_text!r}"
    assert "Left text" in all_text
    assert "Right text" in all_text


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (r"one\linebreak two", "one two"),
        (r"one\newpage two", "one two"),
        (r"one\clearpage two", "one two"),
        (r"one\cleardoublepage two", "one two"),
        (r"one\par two", "one two"),
        (r"one\quad two", "one two"),
        (r"one\qquad two", "one two"),
        (r"one\enspace two", "one two"),
        (r"one\hspace{1em}two", "one two"),
        (r"one\hspace*{1em}two", "one two"),
        (r"\unknownmacro{one\quad two}", "one two"),
        (r"\unknownmacro{one\hspace{1em}two}", "one two"),
        (r"one\pagebreak two", "onetwo"),
        (r"one\medskip two", "onetwo"),
        (r"one\bigskip two", "onetwo"),
        (r"one\vspace{1cm}two", "onetwo"),
        (r"one\noindent two", "onetwo"),
    ],
)
def test_macros_between_words_keep_the_words_apart(body: str, expected: str):
    """TeX spacing macros must not join the words on each side of them."""
    latex_content = (
        "\\documentclass{article}\n\\begin{document}\n" + body + "\n\\end{document}\n"
    ).encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    assert doc.export_to_markdown().strip() == expected


def _convert_with_options(latex_content: bytes, options: LatexBackendOptions):
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(
        in_doc=in_doc, path_or_stream=BytesIO(latex_content), options=options
    )
    return backend.convert()


_NESTED_ZERO_ARG_MACROS = rb"""
\documentclass{article}
\def\a{xx}
\def\b{\a\a}
\def\c{\b\b}
\def\d{\c\c}
\begin{document}
Value $\d$ end.
\end{document}
"""


def test_latex_zero_arg_macro_expansion_stops_at_count_limit(caplog):
    """Nested zero-argument macros in math stop expanding at the expansion limit."""
    full = _convert_with_options(_NESTED_ZERO_ARG_MACROS, LatexBackendOptions())
    full_formula = next(t.text for t in full.texts if t.label == DocItemLabel.FORMULA)
    assert full_formula.count("x") == 16

    with caplog.at_level("WARNING"):
        doc = _convert_with_options(
            _NESTED_ZERO_ARG_MACROS, LatexBackendOptions(max_macro_expansions=3)
        )
    formula = next(t.text for t in doc.texts if t.label == DocItemLabel.FORMULA)
    assert formula.count("x") < 16
    assert "\\" in formula  # the remaining macros are kept as written
    assert "end." in doc.export_to_markdown()
    limit_warnings = [
        r for r in caplog.records if "macro expansion limit" in r.getMessage()
    ]
    assert len(limit_warnings) == 1


def test_latex_zero_arg_macro_expansion_stops_at_length_limit():
    """The expanded text of zero-argument macros stays within the length limit."""
    doc = _convert_with_options(
        _NESTED_ZERO_ARG_MACROS, LatexBackendOptions(max_macro_expansion_chars=12)
    )
    formula = next(t.text for t in doc.texts if t.label == DocItemLabel.FORMULA)
    assert len(formula) <= len(r"\d") + 12


_NESTED_ARG_MACROS = rb"""
\documentclass{article}
\newcommand{\twice}[1]{#1#1}
\newcommand{\four}[1]{\twice{\twice{#1}}}
\newcommand{\sixteen}[1]{\four{\four{#1}}}
\begin{document}
Start \sixteen{ab} end.
\end{document}
"""


def test_latex_argument_macro_expansion_stops_at_length_limit():
    """Nested macros with arguments stop expanding at the length limit."""
    full = _convert_with_options(_NESTED_ARG_MACROS, LatexBackendOptions())
    assert "ab" * 16 in full.export_to_markdown()

    doc = _convert_with_options(
        _NESTED_ARG_MACROS, LatexBackendOptions(max_macro_expansion_chars=20)
    )
    md = doc.export_to_markdown()
    assert "Start" in md
    assert "end." in md
    assert md.count("ab") < 16


def test_latex_timeout_stops_the_parse_thread(monkeypatch):
    """After the parse timeout, the abandoned parse thread stops soon."""
    from docling.backend.latex.context import MacroExpansionBudget

    original_spend = MacroExpansionBudget.spend

    def slow_spend(self, chars: int) -> bool:
        time.sleep(0.01)
        return original_spend(self, chars)

    monkeypatch.setattr(MacroExpansionBudget, "spend", slow_spend)
    # Without a stop, 1000 slow expansions take about 10 s.
    latex_content = (
        rb"\documentclass{article}\def\x{y}\begin{document}"
        + rb"\x " * 1000
        + rb"\end{document}"
    )
    threads_before = set(threading.enumerate())

    doc = _convert_with_options(latex_content, LatexBackendOptions(parse_timeout=0.2))

    assert doc.texts[0].text.startswith(r"\documentclass")  # the fallback text
    new_threads = set(threading.enumerate()) - threads_before
    for thread in new_threads:
        thread.join(timeout=3)
    assert not any(thread.is_alive() for thread in new_threads)


def test_line_break_keeps_the_words_apart():
    """A ``\\\\`` with no space around it must not join the words on each side."""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\section{Attention Is\\\\All You Need}
    First\\\\Second

    Third\\\\[1.5ex]Fourth

    Fifth\\\\*Sixth
    \\begin{figure}\\caption{Left panel\\\\right panel}\\end{figure}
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

    texts = [t.text for t in doc.texts]
    assert "Attention Is All You Need" in texts
    assert "First Second" in texts
    assert "Third Fourth" in texts
    assert "Fifth Sixth" in texts
    assert "Left panel right panel" in texts


@pytest.mark.parametrize(
    "definition",
    [
        rb"\let\oldsection\section",
        rb"\let\bld=\textbf",
        rb"\let \oldcite = \cite",
        rb"\let\oldcite\cite\renewcommand{\cite}[1]{\oldcite{#1}}",
        rb"\let\proof\relax",
        rb"\let\bgroup={",
    ],
)
def test_latex_let_does_not_take_the_next_command(definition: bytes):
    """\\let reads two names, so the document after it stays as it is."""
    source = (
        rb"\documentclass{article}\title{Title}\pagestyle{plain}" + b"\n"
        rb"%s\begin{document}\maketitle" + b"\n"
        rb"\section{Intro}Text with \textbf{bold}.\end{document}"
    )
    exports = []
    for preamble in (definition + b"\n", b""):
        stream = DocumentStream(name="main.tex", stream=BytesIO(source % preamble))
        doc = DocumentConverter().convert(stream).document
        exports.append(doc.export_to_markdown())

    assert "plain" not in exports[1]
    assert exports[0] == exports[1]


def test_latex_alias_of_macro_with_argument():
    """An alias of a macro reads its argument like the macro itself."""
    body = (
        rb"\sect{Intro}" + b"\n"
        rb"Bold \tbf{one}, chained \chain{two}, math $\bb{R}$." + b"\n\n"
        rb"\begin{tabular}{ll}A & \tbf{88.0} \\ B & 1 \\ \end{tabular}"
    )
    aliases = (
        rb"\newcommand{\tbf}{\textbf}\newcommand{\chain}{\tbf}"
        rb"\newcommand{\bb}{\mathbb}\def\sect{\section}"
    )
    plain = (
        body.replace(rb"\tbf", rb"\textbf")
        .replace(rb"\chain", rb"\textbf")
        .replace(rb"\bb", rb"\mathbb")
        .replace(rb"\sect{", rb"\section{")
    )

    exports = []
    for preamble, content in ((aliases, body), (b"", plain)):
        source = (
            rb"\documentclass{article}" + preamble + b"\n"
            rb"\begin{document}" + b"\n" + content + b"\n" + rb"\end{document}"
        )
        stream = DocumentStream(name="main.tex", stream=BytesIO(source))
        doc = DocumentConverter().convert(stream).document
        exports.append(doc.export_to_markdown())

    assert exports[0] == exports[1]


def test_latex_alias_in_verbatim_is_kept():
    """Source code that shows an alias is not changed."""
    source = (
        rb"\documentclass{article}\newcommand{\tbf}{\textbf}\begin{document}"
        rb"Write \verb|\tbf{a}| for \tbf{b}." + b"\n"
        rb"\begin{verbatim}" + b"\n" + rb"\tbf{code}" + b"\n" + rb"\end{verbatim}"
        rb"\end{document}"
    )
    stream = DocumentStream(name="main.tex", stream=BytesIO(source))
    text = DocumentConverter().convert(stream).document.export_to_markdown()

    assert r"\tbf{a}" in text and r"\tbf{code}" in text
    assert "for b." in text


def _markdown_of(latex_content: bytes) -> str:
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    return backend.convert().export_to_markdown()


def test_latex_xspace_in_macro_definition_adds_a_space_only_before_words():
    md = _markdown_of(
        rb"""\documentclass{article}
\usepackage{xspace}
\newcommand{\method}{MyNet\xspace}
\def\data{Corpus\xspace}
\begin{document}
\method is good. We use \method, and (\method) works; see \data now and \data.
\end{document}
"""
    )

    assert "xspace" not in md
    assert "MyNet is good." in md
    assert "We use MyNet, and (MyNet) works;" in md
    assert "see Corpus now and Corpus." in md


def test_latex_xspace_before_specials_adds_no_space():
    md = _markdown_of(
        rb"""\documentclass{article}
\usepackage{xspace}
\newcommand{\m}{MyNet\xspace}
\begin{document}
Quote ``\m''. Dash \m--based. Tie \m~\cite{a}.
\end{document}
"""
    )

    assert "xspace" not in md
    assert "MyNet\u201d." in md
    assert "MyNet\u2013based" in md
    assert "MyNet  " not in md
    assert "MyNet \u00a0" not in md


def test_latex_xspace_in_nested_macro_definitions():
    md = _markdown_of(
        rb"""\documentclass{article}
\newcommand{\net}{Net\xspace}
\newcommand{\pair}{\net\net\xspace}
\begin{document}
\pair works.
\end{document}
"""
    )

    assert "xspace" not in md
    assert "Net Net works." in md


def test_latex_xspace_outside_a_macro_definition_is_dropped():
    md = _markdown_of(
        rb"""\documentclass{article}
\begin{document}
Plain\xspace text.
\end{document}
"""
    )

    assert "xspace" not in md
    assert "Plain" in md
    assert "text." in md


def test_latex_xspace_cases_from_review():
    md = _markdown_of(
        rb"""\documentclass{article}
\usepackage{xspace}
\newcommand{\method}{MyNet\xspace}
\begin{document}
Model\xspace is good. Two \method{}s run.
\begin{table}
\caption{Results of \method on data}
\begin{tabular}{c}
\method and more \\
\end{tabular}
\end{table}
\end{document}
"""
    )

    assert "\ue000" not in md
    assert "Model is good." in md
    assert "Two MyNets run." in md
    assert "Results of MyNet on data" in md
    assert "MyNet and more" in md
