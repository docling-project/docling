# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Write the flat-structure test documents in each source format.

One content model gives two documents (see AGENTS.md, "Document structure: flat",
and `tests/test_flat_document_structure.py`):

- `flat_basic`: a title, headings, paragraphs, bold, italic, a link and a list.
  Every format can express it, so every backend must give the same tree and the
  same DocLang.
- `flat_document`: the corner cases. It has every combination of bold, italic,
  underline and strikethrough, each on the baseline, as subscript and as
  superscript; inline code, inline formulas, external links and links to a
  section; these in text, in headings (three levels), in nested bulleted and
  numbered lists (three levels), and in table cells; and a code block.

Some formats cannot express all of `flat_document` (`Format.limits`, for example
underline in Markdown). Some backends lose content that their format can express
(`Format.gaps`). The generator writes `flat_document` without these features
(see `degrade`): then each backend must give the same document as the HTML
backend for the same content. Each gap has its own small test, which is an
expected failure until the backend is fixed.

Each format uses the different markups that mean the same, for example `<b>` and
`<strong>`, `\\textit` and `\\emph`, `$...$` and `\\(...\\)`, or MathML and
`data-math-tex`. XBRL is an inline XBRL report: XHTML with facts, which the
XBRL backend reads with the HTML backend. USPTO is not here: a patent has a
fixed structure (title, abstract, claims and description) and not free content.
Run from the repository root:

    uv run python tests/generate_flat_document.py
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from io import BytesIO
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
    markers: bool = True  # the source writes the numbers of an ordered list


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
            # No spaces: AsciiDoc subscript and superscript text has none.
            name = "-".join(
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


BASIC_LINK = "https://x.org/t"

# Every format can express this document; every backend must give the same tree.
BASIC: list[Block] = [
    Heading(0, [r("Title")]),
    Heading(1, [r("The "), r("Heading", "i")]),
    Para([r("Plain paragraph.")]),
    Para(
        [r("The "), r("scale", "b"), r(" describes "), Link("time", BASIC_LINK), r(".")]
    ),
    List(False, [Item([r("A "), r("bold", "b"), r(" item")])]),
    Heading(2, [r("Sub")]),
    Para([r("Under "), r("sub", "b"), r(".")]),
]


# --- Features ------------------------------------------------------------------

# A feature that a format cannot express, or that its backend loses. The six
# styles have the names of `Run.styles`.
FEATURES = (
    "b",
    "i",
    "u",
    "s",
    "sub",
    "sup",
    "code",  # inline code
    "math",  # inline formula
    "link",  # external link
    "ref",  # link to a section of the document
    "heading_inline",  # formatting, code, formulas and links in a heading
    "item_inline",  # the same in a list item
    "cell_inline",  # the same in a table cell
    "codeblock",
    "marker",  # the numbers of an ordered list, as the source writes them
)


def _title(text: str = "Sample") -> Heading:
    return Heading(0, [r(text)])


def _sample_para(part: Inline) -> list[Block]:
    return [_title(), Para([r("A "), part, r(" here.")])]


# The smallest document that has each feature: a test for each gap.
FEATURE_SAMPLES: dict[str, list[Block]] = {
    **{style: _sample_para(r("styled", style)) for style in NAMES},
    "sub": [_title(), Para([r("H"), r("2", "sub"), r("O here.")])],
    "sup": [_title(), Para([r("x"), r("2", "sup"), r(" here.")])],
    "code": _sample_para(Code("print(1)")),
    "math": _sample_para(Math("a+b")),
    "link": _sample_para(Link("a link", URL + "s")),
    "ref": [
        _title(),
        Heading(1, [r("Target")], anchor="target"),
        Para([r("A "), Ref("reference", "target"), r(" here.")]),
    ],
    "heading_inline": [
        _title(),
        Heading(1, [r("Heading with "), r("bold", "b"), r(" and "), Code("code")]),
        Para([r("Text.")]),
    ],
    "item_inline": [
        _title(),
        List(False, [Item([r("Item with "), r("bold", "b")]), Item([r("Plain")])]),
    ],
    "cell_inline": [
        _title(),
        Table([[[r("A")], [r("B")]], [[r("x")], [r("bold", "b"), r(" and plain")]]]),
    ],
    # DOCX has no code language: its backend detects the language from the code.
    "codeblock": [_title(), CodeBlock("python", "def add(a, b):\n    return a + b")],
    "marker": [_title(), List(True, [Item([r("First")]), Item([r("Second")])])],
}


def _degrade_inline(
    parts: list[Inline], missing: set[str], plain: bool
) -> list[Inline]:
    out: list[Inline] = []
    for part in parts:
        new: Inline
        if isinstance(part, Run):
            new = Run(part.text, frozenset() if plain else part.styles - missing)
        elif isinstance(part, Code):
            new = Run(part.text) if plain or "code" in missing else part
        elif isinstance(part, Math):
            new = Run(part.tex) if plain or "math" in missing else part
        elif isinstance(part, Link):
            new = Run(part.text) if plain or "link" in missing else part
        else:
            new = Run(part.text) if plain or "ref" in missing else part
        last = out[-1] if out else None
        if isinstance(new, Run) and isinstance(last, Run) and last.styles == new.styles:
            out[-1] = Run(last.text + new.text, new.styles)
        else:
            out.append(new)
    return out


def _degrade_list(lst: List, missing: set[str]) -> List:
    plain = "item_inline" in missing
    return List(
        lst.ordered,
        [
            Item(
                _degrade_inline(item.parts, missing, plain),
                None
                if item.children is None
                else _degrade_list(item.children, missing),
            )
            for item in lst.items
        ],
        markers=lst.markers and "marker" not in missing,
    )


def degrade(content: list[Block], missing: set[str]) -> list[Block]:
    """The content without the features in `missing`: the text stays, plain."""
    out: list[Block] = []
    for block in content:
        if isinstance(block, Heading):
            plain = "heading_inline" in missing
            parts = _degrade_inline(block.parts, missing, plain)
            out.append(Heading(block.level, parts, block.anchor))
        elif isinstance(block, Para):
            out.append(Para(_degrade_inline(block.parts, missing, False)))
        elif isinstance(block, List):
            out.append(_degrade_list(block, missing))
        elif isinstance(block, Table):
            plain = "cell_inline" in missing
            rows = [
                [_degrade_inline(cell, missing, plain) for cell in row]
                for row in block.rows
            ]
            out.append(Table(rows))
        elif "codeblock" not in missing:
            out.append(block)
    return out


def _inline_features(parts: list[Inline]) -> set[str]:
    found: set[str] = set()
    for part in parts:
        if isinstance(part, Run):
            found |= part.styles
        elif isinstance(part, Code):
            found.add("code")
        elif isinstance(part, Math):
            found.add("math")
        elif isinstance(part, Link):
            found.add("link")
        else:
            found.add("ref")
    return found


def _rich(parts: list[Inline]) -> bool:
    return any(not isinstance(part, Run) or part.styles for part in parts)


def _list_features(lst: List) -> set[str]:
    found = {"marker"} if lst.ordered and lst.markers else set()
    for item in lst.items:
        found |= _inline_features(item.parts)
        if _rich(item.parts):
            found.add("item_inline")
        if item.children is not None:
            found |= _list_features(item.children)
    return found


def features(content: list[Block]) -> set[str]:
    """The features that the content uses."""
    found: set[str] = set()
    for block in content:
        if isinstance(block, Heading | Para):
            found |= _inline_features(block.parts)
            if isinstance(block, Heading) and _rich(block.parts):
                found.add("heading_inline")
        elif isinstance(block, List):
            found |= _list_features(block)
        elif isinstance(block, Table):
            for row in block.rows:
                for cell in row:
                    found |= _inline_features(cell)
                    if _rich(cell):
                        found.add("cell_inline")
        else:
            found.add("codeblock")
    return found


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
    if lst.ordered:
        tag, attrs = "ol", ' start="1"' if lst.markers else ""
    else:
        tag, attrs = "ul", ""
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


def to_html(content: list[Block]) -> str:
    lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '  <meta charset="utf-8">',
        "</head>",
        "<body>",
    ]
    for block in content:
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


def to_latex(content: list[Block]) -> str:
    title = next(b for b in content if isinstance(b, Heading) and b.level == 0)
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
    for block in content:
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
            # As Pandoc writes inline code: a run in the "Verbatim Char" style.
            paragraph.add_run(part.text, style="Verbatim Char")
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


def to_docx(content: list[Block]) -> bytes:
    document = Document()
    # The default title and heading styles are bold or italic; the other sources
    # have no formatting there.
    for name in ("Title", "Heading 1", "Heading 2", "Heading 3"):
        document.styles[name].font.bold = False
        document.styles[name].font.italic = False
    code_style = document.styles.add_style("Code", WD_STYLE_TYPE.PARAGRAPH)
    code_style.font.name = "Courier New"
    code_style.font.size = Pt(9)
    verbatim = document.styles.add_style("Verbatim Char", WD_STYLE_TYPE.CHARACTER)
    verbatim.font.name = "Courier New"

    bookmarks = 0
    for block in content:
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
    title = next((b for b in content if isinstance(b, Heading) and b.level == 0), None)
    if title is not None:
        document.core_properties.title = "".join(
            part.text if not isinstance(part, Math) else part.tex
            for part in title.parts
        )
    stream = BytesIO()
    document.save(stream)
    return stream.getvalue()


def _no_feature(format_name: str, feature: str) -> ValueError:
    return ValueError(f"{format_name} cannot express {feature}: degrade the content")


# --- Markdown ------------------------------------------------------------------

MD_STYLES = {"b": "**", "i": "_", "s": "~~"}
MD_SPECIAL = re.compile(r"([\\`*_\[\]~|$<>#])")


def md_escape(text: str) -> str:
    return MD_SPECIAL.sub(r"\\\1", text)


def md_inline(parts: list[Inline]) -> str:
    out = []
    for part in parts:
        if isinstance(part, Run):
            text = md_escape(part.text)
            for style in sorted(part.styles):
                if style not in MD_STYLES:
                    raise _no_feature("Markdown", style)
                text = f"{MD_STYLES[style]}{text}{MD_STYLES[style]}"
            out.append(text)
        elif isinstance(part, Code):
            out.append(f"`{part.text}`")
        elif isinstance(part, Math):
            out.append(f"${part.tex}$")
        elif isinstance(part, Link):
            out.append(f"[{md_escape(part.text)}]({part.url})")
        else:
            out.append(f"[{md_escape(part.text)}](#{part.anchor})")
    return "".join(out)


def md_list(lst: List, indent: str) -> list[str]:
    lines = []
    for number, item in enumerate(lst.items, 1):
        marker = f"{number}. " if lst.ordered else "- "
        lines.append(f"{indent}{marker}{md_inline(item.parts)}")
        if item.children is not None:
            lines += md_list(item.children, indent + " " * len(marker))
    return lines


def to_markdown(content: list[Block]) -> str:
    lines: list[str] = []
    for block in content:
        if isinstance(block, Heading):
            lines += [f"{'#' * (block.level + 1)} {md_inline(block.parts)}", ""]
        elif isinstance(block, Para):
            lines += [md_inline(block.parts), ""]
        elif isinstance(block, List):
            lines += [*md_list(block, ""), ""]
        elif isinstance(block, Table):
            header, *body = block.rows
            lines.append("| " + " | ".join(md_inline(c) for c in header) + " |")
            lines.append("|" + "---|" * len(header))
            for row in body:
                lines.append("| " + " | ".join(md_inline(c) for c in row) + " |")
            lines.append("")
        else:
            lines += [f"```{block.language}", block.text, "```", ""]
    return "\n".join(lines)


# --- AsciiDoc ------------------------------------------------------------------


def adoc_run(run: Run) -> str:
    text = run.text
    # The roles are the inner span: a `##` span in another one would end it.
    roles = [
        role
        for key, role in (("u", "underline"), ("s", "line-through"))
        if key in run.styles
    ]
    if roles:
        text = f"[.{'.'.join(roles)}]##{text}##"
    if "sub" in run.styles:
        text = f"~{text}~"
    if "sup" in run.styles:
        text = f"^{text}^"
    if "i" in run.styles:
        text = f"__{text}__"
    if "b" in run.styles:
        text = f"**{text}**"
    return text


def adoc_inline(parts: list[Inline]) -> str:
    out = []
    for part in parts:
        if isinstance(part, Run):
            out.append(adoc_run(part))
        elif isinstance(part, Code):
            out.append(f"``{part.text}``")
        elif isinstance(part, Math):
            out.append(f"latexmath:[{part.tex}]")
        elif isinstance(part, Link):
            out.append(f"{part.url}[{part.text}]")
        else:
            out.append(f"<<{part.anchor},{part.text}>>")
    return "".join(out)


def adoc_list(lst: List, depth: int) -> list[str]:
    lines = []
    for item in lst.items:
        marker = ("." if lst.ordered else "*") * depth
        lines.append(f"{marker} {adoc_inline(item.parts)}")
        if item.children is not None:
            lines += adoc_list(item.children, depth + 1)
    return lines


def to_asciidoc(content: list[Block]) -> str:
    lines: list[str] = []
    for block in content:
        if isinstance(block, Heading):
            if block.anchor:
                lines.append(f"[[{block.anchor}]]")
            lines += [f"{'=' * (block.level + 1)} {adoc_inline(block.parts)}", ""]
        elif isinstance(block, Para):
            lines += [adoc_inline(block.parts), ""]
        elif isinstance(block, List):
            # The style line starts a new list: else a list that follows another
            # list is nested in it.
            style = "[arabic]" if block.ordered else "[disc]"
            lines += [style, *adoc_list(block, 1), ""]
        elif isinstance(block, Table):
            header, *body = block.rows
            lines += ["|===", " ".join(f"|{adoc_inline(c)}" for c in header), ""]
            lines += [" ".join(f"|{adoc_inline(c)}" for c in row) for row in body]
            lines += ["|===", ""]
        else:
            lines += [f"[source,{block.language}]", "----", block.text, "----", ""]
    return "\n".join(lines)


# --- MediaWiki -----------------------------------------------------------------

WIKI_TAGS = {"u": "u", "s": "s", "sub": "sub", "sup": "sup"}


def wiki_run(run: Run, variant: int) -> str:
    text = html.escape(run.text, quote=False)
    for style in sorted(run.styles - {"b", "i"}):
        text = f"<{WIKI_TAGS[style]}>{text}</{WIKI_TAGS[style]}>"
    # Both markups mean the same: apostrophes, or HTML tags.
    if "i" in run.styles:
        text = f"<i>{text}</i>" if variant % 2 else f"''{text}''"
    if "b" in run.styles:
        text = f"<b>{text}</b>" if variant % 2 else f"'''{text}'''"
    return text


def wiki_inline(parts: list[Inline]) -> str:
    out = []
    for index, part in enumerate(parts):
        if isinstance(part, Run):
            out.append(wiki_run(part, index))
        elif isinstance(part, Code):
            out.append(f"<code>{html.escape(part.text, quote=False)}</code>")
        elif isinstance(part, Math):
            out.append(f"<math>{html.escape(part.tex, quote=False)}</math>")
        elif isinstance(part, Link):
            out.append(f"[{part.url} {part.text}]")
        else:
            out.append(f"[[#{part.anchor}|{part.text}]]")
    return "".join(out)


def wiki_list(lst: List, prefix: str) -> list[str]:
    if lst.ordered and lst.markers:
        raise _no_feature("MediaWiki", "marker")
    prefix += "#" if lst.ordered else "*"
    lines = []
    for item in lst.items:
        lines.append(f"{prefix} {wiki_inline(item.parts)}")
        if item.children is not None:
            lines += wiki_list(item.children, prefix)
    return lines


def to_mediawiki(content: list[Block]) -> str:
    lines: list[str] = []
    for block in content:
        if isinstance(block, Heading):
            marks = "=" * (block.level + 1)
            lines += [f"{marks} {wiki_inline(block.parts)} {marks}", ""]
        elif isinstance(block, Para):
            lines += [wiki_inline(block.parts), ""]
        elif isinstance(block, List):
            lines += [*wiki_list(block, ""), ""]
        elif isinstance(block, Table):
            header, *body = block.rows
            lines += ["{|", "! " + " !! ".join(wiki_inline(c) for c in header)]
            for row in body:
                lines += ["|-", "| " + " || ".join(wiki_inline(c) for c in row)]
            lines += ["|}", ""]
        else:
            lines += [
                f'<syntaxhighlight lang="{block.language}">',
                html.escape(block.text, quote=False),
                "</syntaxhighlight>",
                "",
            ]
    return "\n".join(lines)


# --- JATS ----------------------------------------------------------------------

JATS_TAGS = {
    "b": "bold",
    "i": "italic",
    "u": "underline",
    "s": "strike",
    "sub": "sub",
    "sup": "sup",
}


def jats_inline(parts: list[Inline]) -> str:
    out = []
    for part in parts:
        if isinstance(part, Run):
            text = html.escape(part.text, quote=False)
            for style in sorted(part.styles):
                text = f"<{JATS_TAGS[style]}>{text}</{JATS_TAGS[style]}>"
            out.append(text)
        elif isinstance(part, Code):
            out.append(f"<monospace>{html.escape(part.text, quote=False)}</monospace>")
        elif isinstance(part, Math):
            tex = html.escape(part.tex, quote=False)
            out.append(f"<inline-formula><tex-math>{tex}</tex-math></inline-formula>")
        elif isinstance(part, Link):
            url = html.escape(part.url)
            out.append(f'<ext-link xlink:href="{url}">{part.text}</ext-link>')
        else:
            out.append(f'<xref ref-type="sec" rid="{part.anchor}">{part.text}</xref>')
    return "".join(out)


def jats_list(lst: List) -> list[str]:
    kind = "order" if lst.ordered else "bullet"
    lines = [f'<list list-type="{kind}">']
    for number, item in enumerate(lst.items, 1):
        label = f"<label>{number}.</label>" if lst.ordered and lst.markers else ""
        lines.append(f"<list-item>{label}<p>{jats_inline(item.parts)}</p>")
        if item.children is not None:
            lines += jats_list(item.children)
        lines.append("</list-item>")
    lines.append("</list>")
    return lines


def to_jats(content: list[Block]) -> str:
    title = next(b for b in content if isinstance(b, Heading) and b.level == 0)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!DOCTYPE article PUBLIC "-//NLM//DTD JATS (Z39.96) Journal Archiving and'
        ' Interchange DTD v1.3 20210610//EN" "JATS-archivearticle1-3.dtd">',
        '<article xmlns:xlink="http://www.w3.org/1999/xlink"'
        ' xmlns:mml="http://www.w3.org/1998/Math/MathML" article-type="other">',
        "<front><article-meta><title-group><article-title>"
        f"{jats_inline(title.parts)}</article-title></title-group></article-meta></front>",
        "<body>",
    ]
    depth = 0  # the open sections: the level of the last heading
    for block in content:
        if isinstance(block, Heading):
            if block.level == 0:
                continue
            while depth >= block.level:
                lines.append("</sec>")
                depth -= 1
            # A section that the source skips is a section without a title.
            while depth < block.level - 1:
                lines.append("<sec>")
                depth += 1
            anchor = f' id="{block.anchor}"' if block.anchor else ""
            lines.append(f"<sec{anchor}><title>{jats_inline(block.parts)}</title>")
            depth += 1
        elif isinstance(block, Para):
            lines.append(f"<p>{jats_inline(block.parts)}</p>")
        elif isinstance(block, List):
            lines += jats_list(block)
        elif isinstance(block, Table):
            header, *body = block.rows
            lines.append("<table-wrap><table><thead><tr>")
            lines.append("".join(f"<th>{jats_inline(c)}</th>" for c in header))
            lines.append("</tr></thead><tbody>")
            for row in body:
                cells = "".join(f"<td>{jats_inline(c)}</td>" for c in row)
                lines.append(f"<tr>{cells}</tr>")
            lines.append("</tbody></table></table-wrap>")
        else:
            code = html.escape(block.text, quote=False)
            lines.append(f'<code language="{block.language}">{code}</code>')
    lines += ["</sec>"] * depth + ["</body>", "</article>", ""]
    return "\n".join(lines)


# --- ODT -----------------------------------------------------------------------

ODT_PROPERTIES = {
    "b": 'fo:font-weight="bold"',
    "i": 'fo:font-style="italic"',
    "u": 'style:text-underline-style="solid" style:text-underline-width="auto"'
    ' style:text-underline-color="font-color"',
    "s": 'style:text-line-through-style="solid"',
    "sub": 'style:text-position="sub 58%"',
    "sup": 'style:text-position="super 58%"',
}


def _odt_style_name(styles: frozenset[str]) -> str:
    return "T_" + "_".join(sorted(styles))


def odt_inline(parts: list[Inline], used: set[frozenset[str]]) -> str:
    out = []
    for part in parts:
        if isinstance(part, Run):
            text = html.escape(part.text, quote=False)
            if part.styles:
                used.add(part.styles)
                name = _odt_style_name(part.styles)
                text = f'<text:span text:style-name="{name}">{text}</text:span>'
            out.append(text)
        elif isinstance(part, Code | Math):
            raise _no_feature("ODT", "code" if isinstance(part, Code) else "math")
        else:
            url = html.escape(part.url if isinstance(part, Link) else f"#{part.anchor}")
            text = html.escape(part.text, quote=False)
            out.append(
                f'<text:a xlink:type="simple" xlink:href="{url}">{text}</text:a>'
            )
    # Spaces at the ends of a run are text: ODF collapses them without text:s.
    return re.sub(r"(?<= ) ", "<text:s/>", "".join(out))


def odt_list(lst: List, used: set[frozenset[str]]) -> str:
    style = "L_number" if lst.ordered else "L_bullet"
    items = []
    for item in lst.items:
        children = "" if item.children is None else odt_list(item.children, used)
        items.append(
            f"<text:list-item><text:p>{odt_inline(item.parts, used)}</text:p>"
            f"{children}</text:list-item>"
        )
    return f'<text:list text:style-name="{style}">{"".join(items)}</text:list>'


def _odt_list_styles() -> list[str]:
    number = "".join(
        f'<text:list-level-style-number text:level="{level}" style:num-suffix="."'
        ' style:num-format="1"/>'
        for level in range(1, 4)
    )
    bullet = "".join(
        f'<text:list-level-style-bullet text:level="{level}" text:bullet-char="•"/>'
        for level in range(1, 4)
    )
    return [
        f'<text:list-style style:name="L_number">{number}</text:list-style>',
        f'<text:list-style style:name="L_bullet">{bullet}</text:list-style>',
    ]


def to_odt(content: list[Block]) -> bytes:
    from odfdo import Document as OdfDocument, Element

    used: set[frozenset[str]] = set()
    elements: list[str] = []
    for index, block in enumerate(content):
        if isinstance(block, Heading):
            text = odt_inline(block.parts, used)
            if block.anchor:
                text = f'<text:bookmark text:name="{block.anchor}"/>{text}'
            if block.level == 0:
                elements.append(f'<text:p text:style-name="Title">{text}</text:p>')
            else:
                elements.append(
                    f'<text:h text:style-name="Heading_20_{block.level}"'
                    f' text:outline-level="{block.level}">{text}</text:h>'
                )
        elif isinstance(block, Para):
            elements.append(f"<text:p>{odt_inline(block.parts, used)}</text:p>")
        elif isinstance(block, List):
            elements.append(odt_list(block, used))
        elif isinstance(block, Table):
            header, *body = block.rows

            def row(cells: list[list[Inline]]) -> str:
                return (
                    "<table:table-row>"
                    + "".join(
                        '<table:table-cell office:value-type="string">'
                        f"<text:p>{odt_inline(cell, used)}</text:p></table:table-cell>"
                        for cell in cells
                    )
                    + "</table:table-row>"
                )

            elements.append(
                f'<table:table table:name="Table{index}">'
                f'<table:table-column table:number-columns-repeated="{len(header)}"/>'
                f"<table:table-header-rows>{row(header)}</table:table-header-rows>"
                + "".join(row(cells) for cells in body)
                + "</table:table>"
            )
        else:
            raise _no_feature("ODT", "codeblock")

    document = OdfDocument("text")
    document.body.clear()
    for styles in sorted(used, key=sorted):
        properties = " ".join(ODT_PROPERTIES[style] for style in sorted(styles))
        document.insert_style(
            Element.from_tag(
                f'<style:style style:name="{_odt_style_name(styles)}"'
                ' style:family="text">'
                f"<style:text-properties {properties}/></style:style>"
            ),
            automatic=True,
        )
    for list_style in _odt_list_styles():
        document.insert_style(Element.from_tag(list_style), automatic=True)
    for element in elements:
        document.body.append(Element.from_tag(element))
    stream = BytesIO()
    document.save(stream)
    return stream.getvalue()


# --- Inline XBRL ---------------------------------------------------------------

IXBRL_NAMESPACES = (
    'xmlns="http://www.w3.org/1999/xhtml"'
    ' xmlns:ix="http://www.xbrl.org/2013/inlineXBRL"'
    ' xmlns:xbrli="http://www.xbrl.org/2003/instance"'
    ' xmlns:link="http://www.xbrl.org/2003/linkbase"'
    ' xmlns:xlink="http://www.w3.org/1999/xlink"'
    ' xmlns:dei="http://xbrl.sec.gov/dei/2025"'
)

# The facts of the report are in a hidden header, as in a real report.
IXBRL_HEADER = (
    '  <div style="display:none"><ix:header><ix:resources>'
    '<xbrli:context id="c1"><xbrli:entity>'
    '<xbrli:identifier scheme="http://www.sec.gov/CIK">0000000000</xbrli:identifier>'
    "</xbrli:entity><xbrli:period><xbrli:instant>2026-12-31</xbrli:instant>"
    "</xbrli:period></xbrli:context>"
    "</ix:resources></ix:header></div>"
)


def to_ixbrl(content: list[Block]) -> str:
    """An inline XBRL report: XHTML with the title tagged as a fact."""
    body = to_html(content).split("<body>\n", 1)[1].rsplit("</body>", 1)[0]
    # The title is a fact: the tag is transparent for the text.
    body = re.sub(
        r"<h1>(.*?)</h1>",
        r'<h1><ix:nonNumeric name="dei:DocumentType" contextRef="c1">\1'
        r"</ix:nonNumeric></h1>",
        body,
        count=1,
    )
    body = body.replace("<math ", '<math xmlns="http://www.w3.org/1998/Math/MathML" ')
    return "\n".join(
        [
            '<?xml version="1.0" encoding="utf-8"?>',
            f"<html {IXBRL_NAMESPACES}>",
            "<head>",
            '  <meta http-equiv="Content-Type" content="text/html; charset=utf-8"/>',
            "  <title>Report</title>",
            "</head>",
            "<body>",
            IXBRL_HEADER,
            body + "</body>",
            "</html>",
            "",
        ]
    )


# --- Formats -------------------------------------------------------------------


def _text(write: Callable[[list[Block]], str]) -> Callable[[list[Block]], bytes]:
    return lambda content: write(content).encode("utf-8")


@dataclass(frozen=True)
class Format:
    """A source format and what its backend gives for each feature."""

    directory: str  # in tests/data
    suffix: str
    write: Callable[[list[Block]], bytes]
    # The format cannot express these features.
    limits: frozenset[str] = frozenset()
    # The format can express these features, but the backend loses them.
    gaps: Mapping[str, str] = field(default_factory=dict)
    sources: str = "sources"  # the directory of the sources in `directory`

    @property
    def missing(self) -> set[str]:
        return set(self.limits) | set(self.gaps)

    def source(self, name: str) -> Path:
        return ROOT / self.directory / self.sources / f"{name}{self.suffix}"


FORMATS: dict[str, Format] = {
    "html": Format("html", ".html", _text(to_html)),
    "latex": Format("latex", ".tex", _text(to_latex)),
    "docx": Format("docx", ".docx", to_docx),
    "markdown": Format(
        "md",
        ".md",
        _text(to_markdown),
        # CommonMark and GFM have no markup for these.
        limits=frozenset({"u", "sub", "sup"}),
    ),
    "asciidoc": Format(
        "asciidoc",
        ".asciidoc",
        _text(to_asciidoc),
        # A nested ordered list cannot have arabic numbers. A `.` list, like an
        # `<ol>` without `start`, gets no marker.
        limits=frozenset({"marker"}),
    ),
    "mediawiki": Format(
        "mediawiki",
        ".wiki",
        _text(to_mediawiki),
        # A `#` list, like an `<ol>` without `start`, gets no marker.
        limits=frozenset({"marker"}),
    ),
    "jats": Format("jats", ".nxml", _text(to_jats)),
    "xbrl": Format("xbrl", ".htm", _text(to_ixbrl), sources="ixbrl"),
    "odt": Format(
        "odf",
        ".odt",
        to_odt,
        # ODF has no code markup, and a formula is an embedded object.
        limits=frozenset({"code", "math", "codeblock"}),
    ),
}


def main() -> None:
    for fmt in FORMATS.values():
        fmt.source("flat_basic").parent.mkdir(parents=True, exist_ok=True)
        assert not features(BASIC) & fmt.limits, fmt
        fmt.source("flat_basic").write_bytes(fmt.write(BASIC))
        fmt.source("flat_document").write_bytes(
            fmt.write(degrade(CONTENT, fmt.missing))
        )


if __name__ == "__main__":
    main()
