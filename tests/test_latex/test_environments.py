# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from io import BytesIO
from pathlib import Path

import pytest
from docling_core.types.doc import (
    CodeItem,
    CodeLanguageLabel,
    ContentLayer,
    DocItemLabel,
    GroupLabel,
)

from docling.backend.latex_backend import LatexDocumentBackend
from docling.datamodel.backend_options import LatexBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import ConversionResult, DoclingDocument, InputDocument
from docling.document_converter import DocumentConverter

from ..test_data_gen_flag import GEN_TEST_DATA
from ..verify_utils import verify_document, verify_export

GENERATE = GEN_TEST_DATA
LATEX_DATA_DIR = Path("./tests/data/latex/sources/")


def test_latex_abstract_environment():
    """Test abstract environment parsing"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\begin{abstract}
    This is the abstract content.
    \\end{abstract}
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
    assert "Abstract" in md
    assert "abstract content" in md


def test_latex_verbatim_environment():
    """Test verbatim code environment"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\begin{verbatim}
    def hello():
        print("world")
    \\end{verbatim}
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

    code_items = [t for t in doc.texts if t.label == DocItemLabel.CODE]
    assert len(code_items) >= 1
    assert "hello" in code_items[0].text or "print" in code_items[0].text


def test_latex_lstlisting_environment():
    """Test lstlisting code environment"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\begin{lstlisting}
    int main() {
        return 0;
    }
    \\end{lstlisting}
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

    code_items = [t for t in doc.texts if t.label == DocItemLabel.CODE]
    assert len(code_items) >= 1


@pytest.mark.parametrize("lead", ["", "   ", "\n   "])
@pytest.mark.parametrize("env_name", ["verbatim", "lstlisting"])
def test_latex_code_environment_keeps_first_line_indentation(env_name, lead):
    """Indentation on the first code line is content, not padding.

    Stripping the whole body removed it from the first line only, so the
    lines no longer lined up and the code's structure changed. Leading lines
    holding only whitespace are still dropped.
    """
    latex_content = (
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        f"\\begin{{{env_name}}}{lead}\n"
        "  key: 1\n"
        "  sub:\n"
        "    x: 2\n"
        f"\\end{{{env_name}}}\n"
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

    code_texts = [t.text for t in doc.texts if t.label == DocItemLabel.CODE]
    assert code_texts == ["  key: 1\n  sub:\n    x: 2"]


@pytest.mark.parametrize(
    "opening",
    [
        "\\begin{minted}{python}",
        "\\begin{minted}[linenos, frame=lines]{python}",
        "\\begin{lstlisting}[language=Python, caption={A [nested] cap}]",
    ],
)
def test_latex_code_environment_skips_its_arguments(opening):
    """Environment arguments are markup, not the first line of the code."""
    env_name = opening[len("\\begin{") : opening.index("}")]
    latex_content = (
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        f"{opening}\n"
        "    x = 1\n"
        f"\\end{{{env_name}}}\n"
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

    code_texts = [t.text for t in doc.texts if t.label == DocItemLabel.CODE]
    assert code_texts == ["    x = 1"]


@pytest.mark.parametrize(
    ("opening", "language"),
    [
        ("\\begin{minted}{python}", CodeLanguageLabel.PYTHON),
        ("\\begin{minted}[linenos]{c++}", CodeLanguageLabel.C_PLUS_PLUS),
        (
            "\\begin{lstlisting}[caption={A, B}, language=Java]",
            CodeLanguageLabel.JAVA,
        ),
        ("\\begin{lstlisting}[language={[Sharp]C}]", CodeLanguageLabel.C_SHARP),
        ("\\begin{lstlisting}[caption=x]", CodeLanguageLabel.UNKNOWN),
        ("\\begin{verbatim}", CodeLanguageLabel.UNKNOWN),
    ],
)
def test_latex_code_environment_keeps_its_language(opening, language):
    """The language that minted or lstlisting declares is the code's language.

    The code alone does not tell its language, as for a Markdown fence.
    """
    env_name = opening[len("\\begin{") : opening.index("}")]
    latex_content = (
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        f"{opening}\n"
        "x = 1\n"
        f"\\end{{{env_name}}}\n"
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

    code_items = [t for t in doc.texts if isinstance(t, CodeItem)]
    assert [(t.text, t.code_language) for t in code_items] == [("x = 1", language)]


def _convert(latex_content):
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    return backend.convert()


@pytest.mark.parametrize(
    "opening",
    [
        "\\begin{lstlisting}",
        "\\begin{lstlisting}[language=bash,caption={array[0]}]",
        "\\begin{minted}{bash}",
    ],
)
@pytest.mark.parametrize(
    "code",
    [
        "$ pip install docling",
        "int main() {",
        "{",
        "a[0] = \\[1",
        "\\section{Title}\n\\begin{itemize}",
        "} elseif {$x} {",
    ],
)
def test_latex_code_environment_does_not_end_the_document(opening, code):
    """Code is not LaTeX: a lone $ or brace in it must not hide what follows."""
    env_name = opening[len("\\begin{") : opening.index("}")]
    latex_content = (
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "Before.\n"
        f"{opening}\n{code}\n\\end{{{env_name}}}\n"
        "\\section{Next}\n"
        "After.\n"
        "\\end{document}\n"
    ).encode()
    doc = _convert(latex_content)

    assert [
        (t.label, t.text) for t in doc.texts if t.content_layer == ContentLayer.BODY
    ] == [
        (DocItemLabel.TEXT, "Before."),
        (DocItemLabel.CODE, code),
        (DocItemLabel.SECTION_HEADER, "Next"),
        (DocItemLabel.TEXT, "After."),
    ]


def test_latex_code_environment_in_table_cell_and_macros():
    """Code stays in its cell, and shortcuts for the begin and end still work."""
    latex_content = rb"""
    \documentclass{article}
    \newcommand{\bcode}{\begin{lstlisting}}
    \newcommand{\ecode}{\end{lstlisting}}
    \begin{document}
    \begin{tabular}{ll}
    Run
    \begin{minted}{bash}
    echo $HOME & wait
    \end{minted}
    & shell \\
    \end{tabular}

    \bcode
    $ ls
    \ecode
    After.
    \end{document}
    """
    doc = _convert(latex_content)

    cells = [cell.text for cell in doc.tables[0].data.table_cells]
    assert cells == ["Run echo $HOME & wait", "shell"]
    body = [t for t in doc.texts if t.content_layer == ContentLayer.BODY]
    assert [(t.label, t.text.strip()) for t in body] == [
        (DocItemLabel.CODE, "$ ls"),
        (DocItemLabel.TEXT, "After."),
    ]


@pytest.mark.parametrize(
    "definition",
    [
        "\\renewenvironment{py}{\\begin{minted}{python}}{\\end{minted}}",
        "\\newenvironment{py}[1][]%\n{\\begin{minted}[#1]{python}}%\n{\\end{minted}}",
        "\\renewenvironment{py}{\\begin{minted}\n[fontsize=\\small]\n{python}}{\\end{minted}}",
        "\\renewenvironment{py}{\\begin{minted}{python}\n}{\\end{minted}}",
        "\\renewenvironment{py}{\n\\begin{minted}{python}\n}{\n\\end{minted}\n}",
        "\\renewenvironment{py}{\n\\begin{minted}{python}\n}{\n\\vspace{1em}\n\\end{minted}\n}",
        "\\DeclareRobustCommand{\\bcode}{\n\\begin{lstlisting}\n}",
        "% before \\begin{document}\n\\renewenvironment{py}{\\begin{minted}{python}}{\\end{minted}}",
    ],
)
def test_latex_code_environment_in_environment_definition(definition):
    """The \\end in a definition does not end code: what follows is kept."""
    latex_content = (
        "\\documentclass{article}\n"
        f"{definition}\n"
        "\\title{Paper}\n"
        "\\newcommand{\\snip}{\\begin{lstlisting}\nx = 1\n\\end{lstlisting}}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "Run \\snip{} now.\n"
        "\\end{document}\n"
    ).encode()
    doc = _convert(latex_content)

    assert [
        (t.label, t.text) for t in doc.texts if t.content_layer == ContentLayer.BODY
    ] == [(DocItemLabel.TITLE, "Paper"), (DocItemLabel.TEXT, "Run x = 1 now.")]


@pytest.mark.parametrize(
    "document",
    ["%s", "\\documentclass{article}\n\\begin{document}\n%s\n\\end{document}\n"],
    ids=["no_document_environment", "in_the_body"],
)
@pytest.mark.parametrize(
    "definition",
    [
        "\\newcommand{\\bcode}{\\begin{lstlisting}}",
        "\\newenvironment{py}{\\begin{minted}{python}}{\\end{minted}}",
        "\\renewenvironment{py}{\n\\begin{minted}{python}\n}{\n\\end{minted}\n}",
    ],
)
def test_latex_code_environment_in_definition_outside_preamble(document, definition):
    """A definition in a chapter file or in the body does not hide what follows."""
    content = (
        f"Before.\n\n{definition}\n\nMiddle.\n\n"
        "\\begin{lstlisting}\n$ ls\n\\end{lstlisting}\n\nAfter."
    )
    doc = _convert((document % content).encode())

    assert [t.text for t in doc.texts if t.content_layer == ContentLayer.BODY] == [
        "Before.",
        "Middle.",
        "$ ls",
        "After.",
    ]


def test_latex_subequations_environment():
    """Test subequations wrapper environment passes through inner equations."""
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    \begin{subequations}
    \begin{align}
    a &= b \\
    c &= d
    \end{align}
    \end{subequations}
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

    formulas = [t for t in doc.texts if t.label == DocItemLabel.FORMULA]
    assert len(formulas) >= 1, "subequations should pass through inner align formula"


def test_latex_theorem_environment():
    """Test theorem/proof/lemma environments emit bold labels + body"""
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    \begin{theorem}
    Every even integer greater than 2 is the sum of two primes.
    \end{theorem}
    \begin{proof}
    Left as an exercise.
    \end{proof}
    \begin{lemma}
    A helper result.
    \end{lemma}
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
    assert "**Theorem.**" in md
    assert "two primes" in md
    assert "*Proof.*" in md
    assert "exercise" in md
    assert "◻" in md
    assert "**Lemma.**" in md


def test_latex_theorem_and_proof_headings_use_formatting():
    """Theorem and proof headings carry formatting instead of Markdown markers."""
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    \begin{theorem}
    Every even integer greater than 2 is the sum of two primes.
    \end{theorem}
    \begin{proof}
    Left as an exercise.
    \end{proof}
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

    headings = [t for t in doc.texts if t.text in {"Theorem.", "Proof."}]
    assert [t.text for t in headings] == ["Theorem.", "Proof."]
    theorem, proof = headings
    assert theorem.formatting is not None
    assert theorem.formatting.bold
    assert proof.formatting is not None
    assert proof.formatting.italic

    html = doc.export_to_html()
    assert "**Theorem.**" not in html
    assert "*Proof.*" not in html


def test_latex_quote_environment():
    """Test quote/quotation environments produce text output"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\begin{quote}
    This is a quoted passage.
    \\end{quote}
    \\begin{quotation}
    This is a longer quotation.
    \\end{quotation}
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
    assert "quoted passage" in md
    assert "longer quotation" in md


@pytest.mark.parametrize(
    "begin",
    [
        r"\begin{minipage}{0.45\textwidth}",
        r"\begin{minipage}[t][3cm][c]{0.45\textwidth}",
        r"\begin{subfigure}[b]{0.3\textwidth}",
        r"\begin{subtable}{0.3\textwidth}",
        r"\begin{wrapfigure}[12]{r}[2pt]{0.5\textwidth}",
        r"\begin{wraptable}{l}{5cm}",
        r"\begin{adjustbox}{width=\textwidth}",
        r"\begin{adjustwidth}{1cm}{2cm}",
        r"\begin{multicols}{2}",
        r"\begin{multicols*}{3}",
        r"\begin{columns}[t]",
        r"\begin{column}{0.5\textwidth}",
        r"\begin{spacing}{1.5}",
        r"\begin{otherlanguage}{french}",
        r"\begin{otherlanguage*}[hyphenrules=french]{french}",
        r"\begin{algorithmic}[1]",
    ],
)
def test_latex_environment_arguments_are_not_text(begin):
    envname = begin.split("{")[1].split("}")[0]
    latex_content = (
        "\\documentclass{article}\n\\begin{document}\n"
        f"{begin}\nBody text.\n\\end{{{envname}}}\n\\end{{document}}\n"
    ).encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    assert doc.export_to_markdown() == "Body text."


def _custom_environment_markdown(definitions: str, body: str) -> str:
    latex_content = (
        "\\documentclass{article}\n"
        f"{definitions}\n\\begin{{document}}\n{body}\n\\end{{document}}\n"
    ).encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    return backend.convert().export_to_markdown()


@pytest.mark.parametrize(
    "definitions, body, expected",
    [
        (
            r"\newenvironment{note}{Note: }{ (end)}",
            r"\begin{note}Body.\end{note}",
            "Note: Body. (end)",
        ),
        (
            r"\newenvironment*{note}{Note: }{}",
            r"\begin{note}Body.\end{note}",
            "Note: Body.",
        ),
        (
            r"\newenvironment{hint}[1]{Hint for #1: }{}",
            r"\begin{hint}{task 2}Body.\end{hint}",
            "Hint for task 2: Body.",
        ),
        (
            r"\newenvironment{hint}[2][task]{#1 #2: }{}",
            r"\begin{hint}{one}A.\end{hint}"
            + "\n\n"
            + r"\begin{hint}[step]{two}B.\end{hint}",
            "task one: A.\n\nstep two: B.",
        ),
        (
            r"\newenvironment{steps}{\begin{enumerate}}{\end{enumerate}}",
            r"\begin{steps}\item Open\item Close\end{steps}",
            "1. Open\n2. Close",
        ),
        (
            "\\newenvironment{inner}{In: }{}\n"
            r"\newenvironment{outer}{\begin{inner}}{\end{inner}}",
            r"\begin{outer}Body.\end{outer}",
            "In: Body.",
        ),
        (
            r"\newenvironment{aside}{\itshape}{}",
            r"\begin{aside}Body.\end{aside}",
            "Body.",
        ),
        (
            r"\newenvironment{steps}{\begin{list}{(\roman{step})}"
            r"{\usecounter{step}\setlength{\itemsep}{0ex}}}{\end{list}}",
            r"\begin{steps}\item Open\item Close\end{steps}",
            "- Open\n- Close",
        ),
        (
            r"\newenvironment{claim}{\refstepcounter{claim}Claim: }{}",
            r"\begin{claim}Body.\end{claim}",
            "Claim: Body.",
        ),
        (
            r"\newenvironment{cases}{\begin{list}{}{}}{\qed \end{list}}",
            r"\begin{proof}\begin{cases}\item Done.\end{cases}\end{proof}",
            "*Proof.*\n\n- Done.\n\n\u25fb",
        ),
        # An argument without braces is one character or one command.
        (
            r"\newenvironment{hint}[1]{Hint #1: }{}",
            r"\begin{hint}2Body.\end{hint}",
            "Hint 2: Body.",
        ),
        (
            r"\newenvironment{hint}[1]{Hint #1: }{}",
            r"\begin{hint}\S Body.\end{hint}",
            "Hint \u00a7: Body.",
        ),
        (
            r"\newenvironment{hint}[1]{Hint #1: }{}",
            "\\begin{hint}% number\n{2}Body.\\end{hint}",
            "Hint 2: Body.",
        ),
        # A use with a missing argument is left alone, together with its end.
        (
            r"\newenvironment{hint}[1]{Hint #1: }{ (end)}",
            r"\begin{hint}\end{hint} After.",
            "After.",
        ),
        # Comments between the parts of a definition are common.
        (
            "\\newenvironment{note}% name\n{Note: }% begin\n{ (end)}",
            r"\begin{note}Body.\end{note}",
            "Note: Body. (end)",
        ),
        (
            "\\newenvironment{hint}% name\n[1]% count\n{Hint #1: }{}",
            r"\begin{hint}{2}Body.\end{hint}",
            "Hint 2: Body.",
        ),
        (
            r"\newenvironment{t}[1][{a]b}]{#1: }{}",
            r"\begin{t}Body.\end{t}",
            "a]b: Body.",
        ),
        (
            "\\newenvironment{a*}{Old: }{}\n\\renewenvironment{a*}{New: }{}",
            r"\begin{a*}Body.\end{a*}",
            "Body.",
        ),
        # Definitions that call each other must not multiply without limit.
        (
            "\\newenvironment{p}{\\begin{q}\\begin{q}}{}\n"
            "\\newenvironment{q}{\\begin{p}\\begin{p}}{}",
            r"\begin{p}Body.",
            "Body.",
        ),
        # An environment that the backend handles keeps its own handling.
        (
            r"\newenvironment{quote}{Quote: }{}",
            r"\begin{quote}Body.\end{quote}",
            "Body.",
        ),
        # A redefined environment keeps the previous behavior.
        (
            "\\newenvironment{note}{Old: }{}\n\\renewenvironment{note}{New: }{}",
            r"\begin{note}Body.\end{note}",
            "Body.",
        ),
        # Layout settings in a definition are not text.
        (
            r"\newenvironment{box}{\begin{tcolorbox}[colback=red!5,title=T]}"
            r"{\end{tcolorbox}}",
            r"\begin{box}Body.\end{box}",
            "Body.",
        ),
        (
            r"\newenvironment{box}{\begin{mdframed}[linewidth=1pt]}{\end{mdframed}}",
            r"\begin{box}Body.\end{box}",
            "Body.",
        ),
        (
            r"\newenvironment{small2}{\fontsize{9}{10}\selectfont}{}",
            r"\begin{small2}Body.\end{small2}",
            "Body.",
        ),
        (
            r"\newenvironment{tight}{\begin{itemize}\itemsep=0pt}{\end{itemize}}",
            r"\begin{tight}\item a\end{tight}",
            "- a",
        ),
        (
            r"\newenvironment{wide}{\par\leftskip=1cm\rightskip 1cm}{\par}",
            r"\begin{wide}Body.\end{wide}",
            "Body.",
        ),
        # A definition that calls itself must not loop.
        (
            r"\newenvironment{loop}{\begin{loop}}{\end{loop}}",
            r"\begin{loop}Body.\end{loop}",
            "Body.",
        ),
    ],
)
def test_latex_custom_environment_is_expanded(definitions, body, expected):
    assert _custom_environment_markdown(definitions, body) == expected


@pytest.mark.parametrize(
    "setting",
    [
        r"\vskip 6pt plus 2pt",
        r"\kern-2pt",
        r"\topskip=0pt",
        r"\textfloatsep 0pt",
        r"\penalty 100",
        r"\widowpenalty=10000",
        r"\looseness=-1",
        r"\hrule height 1pt",
        r"\linespread{1.3}",
        r"\usefont{OT1}{ptm}{m}{n}",
        r"\selectlanguage{english}",
        r"\thispagestyle{empty}",
        r"\setlist[itemize]{nosep}",
        r"\captionsetup{font={small,bf}}",
        r"\addcontentsline{toc}{section}{Notes}",
        r"\pagebreak[2]",
        r"\def\x{1}",
    ],
)
def test_latex_setting_in_a_definition_is_not_text(setting):
    definitions = r"\newenvironment{box}{" + setting + "}{" + setting + "}"

    assert _custom_environment_markdown(definitions, r"\begin{box}Body.\end{box}") == (
        "Body."
    )


@pytest.mark.parametrize(
    ("begin", "expected"),
    [
        (r"\textbf{Tip}\hskip 1em", "Tip Body."),
        (r"\linespread{1.3}[Note] ", "[Note] Body."),
        (r"\raisebox{1ex}{Raised} ", "Raised Body."),
    ],
)
def test_latex_setting_does_not_take_the_text_around_it(begin, expected):
    definitions = r"\newenvironment{box}{" + begin + "}{}"

    assert _custom_environment_markdown(definitions, r"\begin{box}Body.\end{box}") == (
        expected
    )


def test_latex_text_after_a_line_break_is_not_a_setting():
    markdown = _custom_environment_markdown(
        r"\newenvironment{box}{Size\\depth 2cm. }{}", r"\begin{box}Body.\end{box}"
    )

    assert "depth 2cm." in markdown


def test_latex_custom_environment_is_not_expanded_in_verbatim():
    markdown = _custom_environment_markdown(
        r"\newenvironment{note}{Note: }{}",
        "\\begin{verbatim}\n\\begin{note}x\\end{note}\n\\end{verbatim}",
    )

    assert "\\begin{note}x\\end{note}" in markdown
    assert "Note:" not in markdown


def test_custom_environment_code_can_use_a_macro_alias():
    latex_content = (
        rb"\documentclass{article}\newcommand{\tbf}{\textbf}"
        rb"\newenvironment{note}[1]{\tbf{Note #1:} }{}"
        rb"\begin{document}\begin{note}{one}body\end{note}\end{document}"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))

    assert backend.convert().export_to_markdown() == "Note one: body"
