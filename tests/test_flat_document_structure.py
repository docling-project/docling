# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""All backends build the same flat `DoclingDocument` for the same document (see AGENTS.md).

One document, written in each source format: a title, a heading with formatting, a
plain paragraph, a paragraph with formatting and a link, a list, and a subsection.
Each backend must give the same tree, and its DocLang must be the same valid text.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from io import BytesIO
from pathlib import Path

import pytest
from docling_core.transforms.serializer.doclang import (
    DocLangDocSerializer,
    DocLangParams,
)
from docling_core.types.doc import (
    DoclingDocument,
    GroupItem,
    ListGroup,
    ListItem,
    NodeItem,
    SectionHeaderItem,
    TextItem,
    TitleItem,
)
from docling_core.types.doc.document import ContentLayer, InlineGroup

from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.document_converter import DocumentConverter

LINK = "https://x.org/t"

HTML = f"""<html><body>
<h1>Title</h1>
<h2>The <i>Heading</i></h2>
<p>Plain paragraph.</p>
<p>The <b>scale</b> describes <a href="{LINK}">time</a>.</p>
<ul><li>A <b>bold</b> item</li></ul>
<h3>Sub</h3>
<p>Under <b>sub</b>.</p>
</body></html>
"""

MARKDOWN = f"""# Title

## The *Heading*

Plain paragraph.

The **scale** describes [time]({LINK}).

- A **bold** item

### Sub

Under **sub**.
"""

LATEX = rf"""\documentclass{{article}}
\usepackage{{hyperref}}
\title{{Title}}
\begin{{document}}
\maketitle
\section{{The \textit{{Heading}}}}
Plain paragraph.

The \textbf{{scale}} describes \href{{{LINK}}}{{time}}.

\begin{{itemize}}
\item A \textbf{{bold}} item
\end{{itemize}}

\subsection{{Sub}}
Under \textbf{{sub}}.
\end{{document}}
"""

ASCIIDOC = f"""= Title

== The _Heading_

Plain paragraph.

The *scale* describes {LINK}[time].

* A *bold* item

=== Sub

Under *sub*.
"""

MEDIAWIKI = f"""= Title =

== The ''Heading'' ==

Plain paragraph.

The '''scale''' describes [{LINK} time].

* A '''bold''' item

=== Sub ===

Under '''sub'''.
"""


def _docx() -> bytes:
    from docx import Document
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    document = Document()
    # The default heading styles are bold; the other sources have no bold there.
    for style in ("Title", "Heading 1", "Heading 2"):
        document.styles[style].font.bold = False
    document.add_paragraph("Title", style="Title")
    heading = document.add_heading("", level=1)
    heading.add_run("The ")
    heading.add_run("Heading").italic = True
    document.add_paragraph("Plain paragraph.")
    paragraph = document.add_paragraph("The ")
    paragraph.add_run("scale").bold = True
    paragraph.add_run(" describes ")
    link = OxmlElement("w:hyperlink")
    link.set(
        qn("r:id"),
        paragraph.part.relate_to(LINK, RELATIONSHIP_TYPE.HYPERLINK, is_external=True),
    )
    run = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = "time"
    run.append(text)
    link.append(run)
    paragraph._p.append(link)
    paragraph.add_run(".")
    item = document.add_paragraph("A ", style="List Bullet")
    item.add_run("bold").bold = True
    item.add_run(" item")
    document.add_heading("Sub", level=2)
    paragraph = document.add_paragraph("Under ")
    paragraph.add_run("sub").bold = True
    paragraph.add_run(".")
    stream = BytesIO()
    document.save(stream)
    return stream.getvalue()


SOURCES: dict[str, tuple[str, Callable[[], bytes]]] = {
    "html": ("doc.html", lambda: HTML.encode()),
    "markdown": ("doc.md", lambda: MARKDOWN.encode()),
    "latex": ("doc.tex", lambda: LATEX.encode()),
    "asciidoc": ("doc.adoc", lambda: ASCIIDOC.encode()),
    "mediawiki": ("doc.wiki", lambda: MEDIAWIKI.encode()),
    "docx": ("doc.docx", _docx),
}


def _run(text: str, *, bold: bool = False, italic: bool = False, link: bool = False):
    return ("run", text, bold, italic, link)


# The flat structure: headings, paragraphs and lists are siblings. A heading holds
# only its own text; formatted text is in a leading InlineGroup and its text is "".
EXPECTED = [
    ("title", "Title", []),
    (
        "heading 1",
        "",
        [("inline", [_run("The "), _run("Heading", italic=True)])],
    ),
    ("text", "Plain paragraph.", []),
    (
        "inline",
        [
            _run("The "),
            _run("scale", bold=True),
            _run(" describes "),
            _run("time", link=True),
            _run("."),
        ],
    ),
    (
        "list",
        [
            (
                "item",
                "",
                [("inline", [_run("A "), _run("bold", bold=True), _run(" item")])],
            )
        ],
    ),
    ("heading 2", "Sub", []),
    ("inline", [_run("Under "), _run("sub", bold=True), _run(".")]),
]

EXPECTED_DOCLANG = (
    "<doclang>"
    "<heading>Title</heading>"
    '<heading level="2">The <italic>Heading</italic></heading>'
    "<text>Plain paragraph.</text>"
    f'<text>The <bold>scale</bold> describes <text><href uri="{LINK}"/>time</text>.</text>'
    "<list><ldiv/>A <bold>bold</bold> item</list>"
    '<heading level="3">Sub</heading>'
    "<text>Under <bold>sub</bold>.</text>"
    "</doclang>"
)


def _describe(doc: DoclingDocument, node: NodeItem):
    children = [_describe(doc, ref.resolve(doc)) for ref in node.children]
    if isinstance(node, InlineGroup):
        return ("inline", children)
    if isinstance(node, ListGroup):
        return ("list", children)
    if isinstance(node, GroupItem):
        return ("group", children)
    if isinstance(node, TextItem) and isinstance(node.parent.resolve(doc), InlineGroup):
        formatting = node.formatting
        return _run(
            node.text,
            bold=bool(formatting and formatting.bold),
            italic=bool(formatting and formatting.italic),
            link=node.hyperlink is not None and str(node.hyperlink) == LINK,
        )
    if isinstance(node, TitleItem):
        kind = "title"
    elif isinstance(node, SectionHeaderItem):
        kind = f"heading {node.level}"
    elif isinstance(node, ListItem):
        kind = "item"
    else:
        kind = "text"
    return (kind, node.text, children)


def _structure(doc: DoclingDocument) -> list:
    """The content of the body; furniture, such as a LaTeX preamble, is left out."""
    children = (ref.resolve(doc) for ref in doc.body.children)
    return [
        _describe(doc, child)
        for child in children
        if child.content_layer == ContentLayer.BODY
    ]


def _doclang(doc: DoclingDocument) -> str:
    params = DocLangParams(include_version=False, pretty_indentation=None)
    return DocLangDocSerializer(doc=doc, params=params).serialize().text


# Known gaps: these backends do not build the flat structure yet. With strict
# xfail, a fixed backend makes the test fail until its mark is removed.
GAPS = {
    "latex": (
        "The LaTeX backend drops inline formatting and links (one plain text per "
        "paragraph) and puts the title in a group."
    ),
}
CASES = [
    pytest.param(
        source,
        marks=pytest.mark.xfail(reason=GAPS[source], strict=True)
        if source in GAPS
        else (),
    )
    for source in SOURCES
]


@pytest.fixture(scope="module")
def converter() -> DocumentConverter:
    return DocumentConverter()


def _convert(converter: DocumentConverter, source: str) -> DoclingDocument:
    name, content = SOURCES[source]
    stream = DocumentStream(name=name, stream=BytesIO(content()))
    return converter.convert(stream).document


@pytest.mark.parametrize("source", CASES)
def test_backends_build_the_same_flat_document(
    converter: DocumentConverter, source: str
):
    doc = _convert(converter, source)

    assert _structure(doc) == EXPECTED
    # Flattening the result changes nothing: the backend built it flat.
    flattened = copy.deepcopy(doc)
    flattened._flatten()
    assert _structure(flattened) == EXPECTED


@pytest.mark.parametrize("source", CASES)
def test_backends_give_the_same_valid_doclang(
    converter: DocumentConverter, source: str, tmp_path: Path
):
    from doclang import validate

    doc = _convert(converter, source)

    assert _doclang(doc) == EXPECTED_DOCLANG
    path = tmp_path / "doc.dclg.xml"
    path.write_text(
        DocLangDocSerializer(doc=doc, params=DocLangParams(include_namespace=True))
        .serialize()
        .text,
        encoding="utf-8",
    )
    validate(path, xsd_only=True)
