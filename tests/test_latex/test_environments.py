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


def test_latex_algorithmic_environment():
    """Test algorithmic pseudo-code keeps its keywords and line breaks"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\begin{algorithm}[t]
    \\caption{Early stopping}
    \\begin{algorithmic}[1]
    \\Require data $D$
    \\For{$t = 1$ to $T$}
      \\State update $\\theta$
      \\If{$\\ell > \\ell_{best}$}
        \\State \\Return $\\theta$ \\Comment{stop early}
      \\EndIf
    \\EndFor
    \\end{algorithmic}
    \\end{algorithm}
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="algorithm.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    codes = [item for item in doc.texts if isinstance(item, CodeItem)]
    assert len(codes) == 1
    assert codes[0].text == (
        "Require: data $D$\n"
        "for $t = 1$ to $T$ do\n"
        "    update $\\theta$\n"
        "    if $\\ell > \\ell_{best}$ then\n"
        "        return $\\theta$ \u25b7 stop early\n"
        "    end if\n"
        "end for"
    )
    markdown = doc.export_to_markdown()
    # The float position and the line numbering are layout arguments, not text.
    assert "[t]" not in markdown
    assert "[1]" not in markdown


def test_latex_algpseudocode_environment():
    """Test the algpseudocode spelling of the algorithmic commands"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\begin{algorithmic}
    \\State \\textbf{init} $x = 0$
    \\WHILE{$x < 3$}
      \\STATE $x = x + 1$
      \\IF{$x = 2$}
        \\STATE \\RETURN $x$
      \\ELSE
        \\STATE continue
      \\ENDIF
    \\ENDWHILE
    \\end{algorithmic}
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="algorithm.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    codes = [item for item in doc.texts if isinstance(item, CodeItem)]
    assert len(codes) == 1
    assert codes[0].text == (
        "init $x = 0$\n"
        "while $x < 3$ do\n"
        "    $x = x + 1$\n"
        "    if $x = 2$ then\n"
        "        return $x$\n"
        "    else\n"
        "        continue\n"
        "    end if\n"
        "end while"
    )


def test_latex_algorithmic_statement_text_is_kept():
    """Test a statement that starts with a bracket or a brace keeps its text"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\begin{algorithmic}
    \\State [a, b] = f()
    \\State {\\bf Initialize} $x$
    \\end{algorithmic}
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="algorithm.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    codes = [item for item in doc.texts if isinstance(item, CodeItem)]
    assert len(codes) == 1
    # The group prints its content, and \bf sets the weight of that text.
    assert codes[0].text == "[a, b] = f()\nInitialize $x$"


def test_latex_algorithmic_comments_are_dropped():
    """Test LaTeX comments do not reach the pseudo-code"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\begin{algorithmic}
    % \\State old step
    \\State x % note
    \\State y
    \\end{algorithmic}
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="algorithm.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    codes = [item for item in doc.texts if isinstance(item, CodeItem)]
    assert len(codes) == 1
    assert codes[0].text == "x\ny"


def test_latex_algorithmic_prefixed_text_is_kept():
    """Test Require, Ensure and Return keep unbraced text that starts with ["""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\begin{algorithmic}
    \\Require [a] {b}
    \\Ensure {data}
    \\Return [x] + y
    \\end{algorithmic}
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="algorithm.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    codes = [item for item in doc.texts if isinstance(item, CodeItem)]
    assert len(codes) == 1
    # A group prints its content: the braces of ``{b}`` are grouping, not text.
    assert codes[0].text == "Require: [a] b\nEnsure: data\nreturn [x] + y"


def _algorithmic_code(body: str, preamble: str = "") -> str:
    latex_content = (
        "\\documentclass{article}\n" + preamble + "\\begin{document}\n"
        "\\begin{algorithmic}\n" + body + "\n\\end{algorithmic}\n\\end{document}\n"
    ).encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="algorithm.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()
    codes = [item for item in doc.texts if isinstance(item, CodeItem)]
    assert len(codes) == 1
    return codes[0].text


def test_latex_algorithmic_formula_is_one_unit():
    """Test an environment end inside a formula does not end a block"""
    body = "\\State $x = \\begin{cases} 1 & a \\\\ 2 & b \\end{cases}$"
    assert (
        _algorithmic_code(body) == "$x = \\begin{cases} 1 & a \\\\ 2 & b \\end{cases}$"
    )


def test_latex_algorithmic_statement_macros_are_resolved():
    """Test a custom macro, a citation and a colour macro read as text"""
    body = "\\State run \\algo{} with \\cite{k} and \\textcolor{red}{fast}"
    assert (
        _algorithmic_code(body, preamble="\\newcommand{\\algo}{Adam}\n")
        == "run Adam with [k] and fast"
    )


def test_latex_algorithmic_procedure_and_call():
    """Test a procedure prints as a call and a Call reads like a function"""
    body = "\\Procedure{Euclid}{$a,b$}\n\\State \\Call{Test}{$x$}\n\\EndProcedure"
    assert _algorithmic_code(body) == (
        "procedure Euclid($a,b$)\n    Test($x$)\nend procedure"
    )


def test_latex_algorithmic_multiline_braced_comment():
    """Test a braced comment that continues on a second line keeps its text"""
    body = "\\State x\n\\Comment{first line\nsecond line}"
    assert _algorithmic_code(body) == "x \u25b7 first line second line"
