# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Write the flat-structure test document as HTML, LaTeX and DOCX.

The three files hold the same content, so their backends must give the same
`DoclingDocument` and the same DocLang (see AGENTS.md, "Document structure: flat",
and `tests/test_flat_document_structure.py`). The content covers:

- every combination of bold, italic, underline and strikethrough, each on the
  baseline, as subscript and as superscript;
- inline code, inline formulas, external links and links to a section;
- these in text, in headings (three levels), in nested bulleted and numbered
  lists (three levels), and in table cells; and a code block.

Each format uses the different markups that mean the same, for example `<b>` and
`<strong>`, `\\textit` and `\\emph`, `$...$` and `\\(...\\)`, or MathML and
`data-math-tex`. Run from the repository root:

    uv run python tests/generate_flat_document.py
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

ROOT = Path(__file__).resolve().parent / "data"
URL = "https://example.com/"


# --- Content -------------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    """Text with a set of styles: b, i, u, s, and at most one of sub, sup."""

    text: str
    styles: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Code:
    text: str


@dataclass(frozen=True)
class Math:
    tex: str


@dataclass(frozen=True)
class Link:
    text: str
    url: str


@dataclass(frozen=True)
class Ref:
    """A link to a section of the same document, by its anchor."""

    text: str
    anchor: str


Inline = Run | Code | Math | Link | Ref


def r(text: str, *styles: str) -> Run:
    return Run(text, frozenset(styles))


@dataclass
class Heading:
    level: int  # 0: the title
    parts: list[Inline]
    anchor: str | None = None


@dataclass
class Para:
    parts: list[Inline]


@dataclass
class Item:
    parts: list[Inline]
    children: List | None = None


@dataclass
class List:
    ordered: bool
    items: list[Item] = field(default_factory=list)


@dataclass
class Table:
    rows: list[list[list[Inline]]]  # the first row is the header


@dataclass
class CodeBlock:
    language: str
    text: str


Block = Heading | Para | List | Table | CodeBlock

NAMES = {"b": "bold", "i": "italic", "u": "underline", "s": "strike"}


def combinations() -> list[Inline]:
    """One run for each combination of styles, named after its styles."""
    parts: list[Inline] = [r("All combinations: ")]
    first = True
    for flags in product((False, True), repeat=4):
        for script in ("", "sub", "sup"):
            styles = [key for key, on in zip("bius", flags) if on]
            if not styles and not script:
                continue
            name = " ".join(
                [NAMES[key] for key in styles] + ([script] if script else [])
            )
            if not first:
                parts.append(r(", "))
            first = False
            parts.append(r(name, *styles, *([script] if script else [])))
    parts.append(r("."))
    return parts


CONTENT: list[Block] = [
    Heading(0, [r("Flat document")]),
    Heading(1, [r("Formatting")], anchor="formatting"),
    Para(combinations()),
    Para(
        [
            r("Inline: "),
            r("bold", "b"),
            r(" text, code "),
            Code("print(1)"),
            r(", a formula "),
            Math("a+b"),
            r(", an external "),
            Link("link", URL + "docs"),
            r(" and a reference to "),
            Ref("the lists", "lists"),
            r("."),
        ]
    ),
    Heading(
        2,
        [
            r("Heading with "),
            r("bold", "b"),
            r(", "),
            r("italic", "i"),
            r(", "),
            Code("code"),
            r(", "),
            Math("x^{2}"),
            r(" and "),
            Link("a link", URL + "h"),
        ],
    ),
    Heading(
        3,
        [r("Third level with "), r("strike", "s"), r(" and H"), r("2", "sub"), r("O")],
    ),
    Para([r("Text under the third level.")]),
    Heading(1, [r("Lists")], anchor="lists"),
    List(
        False,
        [
            Item(
                [r("Level one with "), r("bold", "b"), r(" and "), Code("code")],
                List(
                    False,
                    [
                        Item(
                            [
                                r("Level two with "),
                                r("italic", "i"),
                                r(" and "),
                                Math("a+b"),
                            ],
                            List(
                                False,
                                [
                                    Item(
                                        [
                                            r("Level three with a "),
                                            Link("link", URL + "l"),
                                            r(" and "),
                                            r("underline", "u"),
                                        ]
                                    )
                                ],
                            ),
                        ),
                        Item([r("Level two again")]),
                    ],
                ),
            ),
            Item([r("Level one again")]),
        ],
    ),
    List(
        True,
        [
            Item(
                [r("First with "), r("strike", "s")],
                List(
                    True,
                    [
                        Item(
                            [r("Nested with x"), r("2", "sup")],
                            List(
                                True,
                                [
                                    Item(
                                        [
                                            r("Third level with "),
                                            Ref("a reference", "formatting"),
                                        ]
                                    )
                                ],
                            ),
                        ),
                        Item([r("Nested second")]),
                    ],
                ),
            ),
            Item([r("Second")]),
        ],
    ),
    Heading(1, [r("Tables")], anchor="tables"),
    Table(
        [
            [[r("Feature")], [r("Example")]],
            [[r("Formatting")], [r("bold", "b"), r(" and "), r("italic", "i")]],
            # Not code alone: a DOCX cell set all in a monospaced font is not code.
            [[r("Code")], [r("call "), Code("x = 1")]],
            [[r("Formula")], [Math("a+b")]],
            [[r("Link")], [Link("link", URL + "t")]],
            [[r("Reference")], [Ref("the code", "code")]],
            [
                [r("Mixed")],
                [
                    r("b", "b"),
                    r(" "),
                    Code("c"),
                    r(" "),
                    Math("d"),
                    r(" "),
                    Link("e", URL + "e"),
                ],
            ],
        ]
    ),
    Heading(1, [r("Code")], anchor="code"),
    Para([r("A code block:")]),
    CodeBlock("python", "def add(a, b):\n    return a + b"),
]


# --- HTML ----------------------------------------------------------------------


def html_run(run: Run, variant: int) -> str:
    text = html.escape(run.text, quote=False)
    tags = {
        "b": ("b", "strong")[variant % 2],
        "i": ("i", "em")[variant % 2],
        "u": ("u", "ins")[variant % 2],
        "s": ("s", "del", "strike")[variant % 3],
        "sub": "sub",
        "sup": "sup",
    }
    # The nesting order changes with the variant; it must not change the result.
    order = sorted(run.styles, reverse=bool(variant % 2))
    for style in order:
        text = f"<{tags[style]}>{text}</{tags[style]}>"
    return text


def html_inline(parts: list[Inline]) -> str:
    out = []
    for index, part in enumerate(parts):
        if isinstance(part, Run):
            out.append(html_run(part, index))
        elif isinstance(part, Code):
            out.append(f"<code>{html.escape(part.text, quote=False)}</code>")
        elif isinstance(part, Math):
            tex = html.escape(part.tex, quote=True)
            if index % 2:
                out.append(f'<span data-math-tex="{tex}">{tex}</span>')
            else:
                out.append(
                    '<math display="inline"><semantics><mrow><mtext>'
                    f"{html.escape(part.tex, quote=False)}</mtext></mrow>"
                    f'<annotation encoding="application/x-tex">{html.escape(part.tex, quote=False)}'
                    "</annotation></semantics></math>"
                )
        elif isinstance(part, Link):
            out.append(
                f'<a href="{html.escape(part.url)}">{html.escape(part.text, quote=False)}</a>'
            )
        else:
            out.append(
                f'<a href="#{part.anchor}">{html.escape(part.text, quote=False)}</a>'
            )
    return "".join(out)


def html_list(lst: List, indent: str) -> list[str]:
    # Without `start`, the HTML backend sets no marker: the browser numbers the items.
    tag, attrs = ("ol", ' start="1"') if lst.ordered else ("ul", "")
    lines = [f"{indent}<{tag}{attrs}>"]
    for item in lst.items:
        if item.children is None:
            lines.append(f"{indent}  <li>{html_inline(item.parts)}</li>")
        else:
            lines.append(f"{indent}  <li>{html_inline(item.parts)}")
            lines += html_list(item.children, indent + "    ")
            lines.append(f"{indent}  </li>")
    lines.append(f"{indent}</{tag}>")
    return lines


def to_html() -> str:
    lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '  <meta charset="utf-8">',
        "</head>",
        "<body>",
    ]
    for block in CONTENT:
        if isinstance(block, Heading):
            anchor = f' id="{block.anchor}"' if block.anchor else ""
            tag = f"h{block.level + 1}"
            lines.append(f"  <{tag}{anchor}>{html_inline(block.parts)}</{tag}>")
        elif isinstance(block, Para):
            # Source line breaks inside a paragraph are spaces.
            lines.append(f"  <p>\n    {html_inline(block.parts)}\n  </p>")
        elif isinstance(block, List):
            lines += html_list(block, "  ")
        elif isinstance(block, Table):
            lines.append("  <table>")
            header, *body = block.rows
            lines.append("    <thead>")
            lines.append(
                "      <tr>"
                + "".join(f"<th>{html_inline(c)}</th>" for c in header)
                + "</tr>"
            )
            lines.append("    </thead>")
            lines.append("    <tbody>")
            for row in body:
                # A paragraph inside a cell is the cell's content.
                cells = "".join(
                    f"<td><p>{html_inline(c)}</p></td>"
                    if i
                    else f"<td>{html_inline(c)}</td>"
                    for i, c in enumerate(row)
                )
                lines.append(f"      <tr>{cells}</tr>")
            lines.append("    </tbody>")
            lines.append("  </table>")
        else:
            code = html.escape(block.text, quote=False)
            lines.append(
                f'  <pre><code class="language-{block.language}">{code}</code></pre>'
            )
    lines += ["</body>", "</html>", ""]
    return "\n".join(lines)


# --- LaTeX ---------------------------------------------------------------------

LATEX_SPECIAL = {
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
}


def tex_escape(text: str) -> str:
    return "".join(LATEX_SPECIAL.get(char, char) for char in text)


def tex_run(run: Run, variant: int) -> str:
    text = tex_escape(run.text)
    macros = {
        "b": "textbf",
        # \emph inside italic would switch back to upright: use it alone only.
        "i": "emph" if run.styles == {"i"} and variant % 2 else "textit",
        "u": "underline",
        "s": "sout",
        "sub": "textsubscript",
        "sup": "textsuperscript",
    }
    for style in sorted(run.styles, reverse=bool(variant % 2)):
        text = f"\\{macros[style]}{{{text}}}"
    return text


def tex_inline(parts: list[Inline]) -> str:
    out = []
    for index, part in enumerate(parts):
        if isinstance(part, Run):
            out.append(tex_run(part, index))
        elif isinstance(part, Code):
            out.append(f"\\texttt{{{tex_escape(part.text)}}}")
        elif isinstance(part, Math):
            out.append(f"${part.tex}$" if index % 2 else f"\\({part.tex}\\)")
        elif isinstance(part, Link):
            out.append(f"\\href{{{part.url}}}{{{tex_escape(part.text)}}}")
        else:
            out.append(f"\\hyperref[{part.anchor}]{{{tex_escape(part.text)}}}")
    return "".join(out)


def tex_list(lst: List, indent: str) -> list[str]:
    env = "enumerate" if lst.ordered else "itemize"
    lines = [f"{indent}\\begin{{{env}}}"]
    for number, item in enumerate(lst.items, 1):
        # An explicit label: LaTeX numbers nested levels as (a) and i. by default.
        label = f"[{number}.]" if lst.ordered else ""
        lines.append(f"{indent}  \\item{label} {tex_inline(item.parts)}")
        if item.children is not None:
            lines += tex_list(item.children, indent + "    ")
    lines.append(f"{indent}\\end{{{env}}}")
    return lines


def to_latex() -> str:
    title = next(b for b in CONTENT if isinstance(b, Heading) and b.level == 0)
    lines = [
        r"\documentclass{article}",
        r"\usepackage[normalem]{ulem}",
        r"\usepackage{listings}",
        r"\usepackage{hyperref}",
        f"\\title{{{tex_inline(title.parts)}}}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
        "",
    ]
    sections = {1: "section", 2: "subsection", 3: "subsubsection"}
    for block in CONTENT:
        if isinstance(block, Heading):
            if block.level == 0:
                continue
            label = f"\\label{{{block.anchor}}}" if block.anchor else ""
            lines += [
                f"\\{sections[block.level]}{{{tex_inline(block.parts)}}}{label}",
                "",
            ]
        elif isinstance(block, Para):
            lines += [tex_inline(block.parts), ""]
        elif isinstance(block, List):
            lines += [*tex_list(block, ""), ""]
        elif isinstance(block, Table):
            lines.append(r"\begin{tabular}{ll}")
            lines.append(r"\hline")
            for index, row in enumerate(block.rows):
                lines.append(" & ".join(tex_inline(cell) for cell in row) + r" \\")
                if index == 0:
                    lines.append(r"\hline")
            lines += [r"\hline", r"\end{tabular}", ""]
        else:
            language = block.language.capitalize()
            lines += [
                f"\\begin{{lstlisting}}[language={language}]",
                block.text,
                r"\end{lstlisting}",
                "",
            ]
    lines += [r"\end{document}", ""]
    return "\n".join(lines)


# --- DOCX ----------------------------------------------------------------------


def _docx_run(paragraph, run: Run) -> None:
    out = paragraph.add_run(run.text)
    out.bold = "b" in run.styles or None
    out.italic = "i" in run.styles or None
    out.underline = "u" in run.styles or None
    out.font.strike = "s" in run.styles or None
    # Both set the one `w:vertAlign`: set only the one in use.
    if "sub" in run.styles:
        out.font.subscript = True
    if "sup" in run.styles:
        out.font.superscript = True


def _docx_hyperlink(
    paragraph, text: str, *, url: str | None = None, anchor: str | None = None
) -> None:
    link = OxmlElement("w:hyperlink")
    if url is not None:
        rel_id = paragraph.part.relate_to(
            url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True
        )
        link.set(qn("r:id"), rel_id)
    else:
        link.set(qn("w:anchor"), anchor)
    run = OxmlElement("w:r")
    text_element = OxmlElement("w:t")
    text_element.text = text
    text_element.set(qn("xml:space"), "preserve")
    run.append(text_element)
    link.append(run)
    paragraph._p.append(link)


def _math_run(text: str):
    run = OxmlElement("m:r")
    math_text = OxmlElement("m:t")
    math_text.text = text
    run.append(math_text)
    return run


def _docx_math(paragraph, tex: str) -> None:
    omath = OxmlElement("m:oMath")
    power = re.fullmatch(r"(\w)\^\{(\w+)\}", tex)
    if power:
        # A real OMML superscript, not TeX text in a math run.
        sup = OxmlElement("m:sSup")
        for name, text in (("m:e", power[1]), ("m:sup", power[2])):
            part = OxmlElement(name)
            part.append(_math_run(text))
            sup.append(part)
        omath.append(sup)
    else:
        omath.append(_math_run(tex))
    paragraph._p.append(omath)


def _docx_inline(paragraph, parts: list[Inline]) -> None:
    for part in parts:
        if isinstance(part, Run):
            _docx_run(paragraph, part)
        elif isinstance(part, Code):
            paragraph.add_run(part.text).font.name = "Courier New"
        elif isinstance(part, Math):
            _docx_math(paragraph, part.tex)
        elif isinstance(part, Link):
            _docx_hyperlink(paragraph, part.text, url=part.url)
        else:
            _docx_hyperlink(paragraph, part.text, anchor=part.anchor)


def _docx_bookmark(paragraph, name: str, number: int) -> None:
    start = OxmlElement("w:bookmarkStart")
    start.set(qn("w:id"), str(number))
    start.set(qn("w:name"), name)
    end = OxmlElement("w:bookmarkEnd")
    end.set(qn("w:id"), str(number))
    paragraph._p.insert(0, start)
    paragraph._p.append(end)


def _docx_list(document, lst: List, depth: int) -> None:
    base = "List Number" if lst.ordered else "List Bullet"
    style = base if depth == 1 else f"{base} {depth}"
    for item in lst.items:
        _docx_inline(document.add_paragraph(style=style), item.parts)
        if item.children is not None:
            _docx_list(document, item.children, depth + 1)


def _docx_table(document, block: Table) -> None:
    table = document.add_table(rows=len(block.rows), cols=len(block.rows[0]))
    table.style = "Table Grid"
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for row, cells in zip(table.rows, block.rows):
        for cell, parts in zip(row.cells, cells):
            _docx_inline(cell.paragraphs[0], parts)


def to_docx(path: Path) -> None:
    document = Document()
    # The default title and heading styles are bold or italic; the other sources
    # have no formatting there.
    for name in ("Title", "Heading 1", "Heading 2", "Heading 3"):
        document.styles[name].font.bold = False
        document.styles[name].font.italic = False
    code_style = document.styles.add_style("Code", WD_STYLE_TYPE.PARAGRAPH)
    code_style.font.name = "Courier New"
    code_style.font.size = Pt(9)

    bookmarks = 0
    for block in CONTENT:
        if isinstance(block, Heading):
            if block.level == 0:
                paragraph = document.add_paragraph(style="Title")
            else:
                paragraph = document.add_heading(level=block.level)
            _docx_inline(paragraph, block.parts)
            if block.anchor:
                bookmarks += 1
                _docx_bookmark(paragraph, block.anchor, bookmarks)
        elif isinstance(block, Para):
            _docx_inline(document.add_paragraph(), block.parts)
        elif isinstance(block, List):
            _docx_list(document, block, 1)
        elif isinstance(block, Table):
            _docx_table(document, block)
        else:
            for line in block.text.split("\n"):
                document.add_paragraph(line, style="Code")
    document.core_properties.title = "Flat document"
    document.save(str(path))


def main() -> None:
    (ROOT / "html" / "sources" / "flat_document.html").write_text(
        to_html(), encoding="utf-8"
    )
    (ROOT / "latex" / "sources" / "flat_document.tex").write_text(
        to_latex(), encoding="utf-8"
    )
    to_docx(ROOT / "docx" / "sources" / "flat_document.docx")


if __name__ == "__main__":
    main()
