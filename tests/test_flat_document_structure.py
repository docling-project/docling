# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""All backends build the same flat `DoclingDocument` for the same document (see AGENTS.md).

One short document, written in each source format: a title, a heading with formatting,
a plain paragraph, a paragraph with formatting and a link, a list, and a subsection.
Each backend must give the same tree, and its DocLang must be the same valid text.

One long document, `flat_document`, holds the corner cases, in the source data of each
backend (written by `tests/generate_flat_document.py`): every combination of bold,
italic, underline and strikethrough on the baseline, as subscript and as superscript;
inline code, inline formulas, external links and links to a section, in text, in
headings, in nested lists and in table cells; and a code block. Each backend must give
its reference DocLang, and the references of all backends must be the same.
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

from .test_data_gen_flag import GEN_TEST_DATA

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
    """The DocLang of the body, as `_structure`: a LaTeX preamble is furniture."""
    params = DocLangParams(
        include_version=False, pretty_indentation=None, layers={ContentLayer.BODY}
    )
    return DocLangDocSerializer(doc=doc, params=params).serialize().text


CASES = list(SOURCES)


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
    doc = _convert(converter, source)

    assert _doclang(doc) == EXPECTED_DOCLANG
    _validate_doclang(doc, tmp_path)


def _validate_doclang(doc: DoclingDocument, tmp_path: Path) -> None:
    """Check the full DocLang of the document against the DocLang schema."""
    from doclang import validate

    path = tmp_path / "doc.dclg.xml"
    path.write_text(
        DocLangDocSerializer(doc=doc, params=DocLangParams(include_namespace=True))
        .serialize()
        .text,
        encoding="utf-8",
    )
    validate(path, xsd_only=True)


DATA = Path(__file__).parent / "data"

FLAT_DOCUMENTS = {
    "html": DATA / "html" / "sources" / "flat_document.html",
    "latex": DATA / "latex" / "sources" / "flat_document.tex",
    "docx": DATA / "docx" / "sources" / "flat_document.docx",
}


def _flat_reference(source: str) -> Path:
    return DATA / source / "groundtruth" / "flat_document.dclg"


def _body_doclang(doc: DoclingDocument) -> str:
    """The pretty DocLang of the body: furniture, such as a LaTeX preamble, is left out."""
    params = DocLangParams(include_version=False, layers={ContentLayer.BODY})
    return DocLangDocSerializer(doc=doc, params=params).serialize().text + "\n"


@pytest.mark.parametrize("source", list(FLAT_DOCUMENTS))
def test_flat_document_gives_its_reference_doclang(
    converter: DocumentConverter, source: str, tmp_path: Path
):
    doc = converter.convert(FLAT_DOCUMENTS[source]).document
    _validate_doclang(doc, tmp_path)
    doclang = _body_doclang(doc)
    reference = _flat_reference(source)
    if GEN_TEST_DATA:
        reference.write_text(doclang, encoding="utf-8")
    assert doclang == reference.read_text(encoding="utf-8")
    # Flattening the result changes nothing: the backend built it flat.
    flattened = copy.deepcopy(doc)
    flattened._flatten()
    assert _body_doclang(flattened) == doclang


def test_flat_document_references_are_the_same():
    references = {
        source: _flat_reference(source).read_text(encoding="utf-8")
        for source in FLAT_DOCUMENTS
    }
    first = next(iter(references.values()))
    assert {
        source: text == first for source, text in references.items()
    } == dict.fromkeys(references, True)
