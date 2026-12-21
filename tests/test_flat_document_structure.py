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

from collections.abc import Callable
from io import BytesIO
from pathlib import Path

import pytest
from docling_core.transforms.serializer.doclang import (
    DocLangDocSerializer,
    DocLangParams,
)
from docling_core.types.doc import (
    DocItemLabel,
    DoclingDocument,
    GroupItem,
    GroupLabel,
    ListGroup,
    ListItem,
    NodeItem,
    SectionHeaderItem,
    TextItem,
    TitleItem,
)
from docling_core.types.doc.document import ContentLayer, InlineGroup

from docling.backend.abstract_backend import DeclarativeDocumentBackend
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.document import InputDocument, _DocumentConversionInput
from docling.datamodel.pipeline_options import ConvertPipelineOptions
from docling.document_converter import (
    DocumentConverter,
    HTMLFormatOption,
    _get_default_option,
)

from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import flattened_copy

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


_FORMAT_GUESSER = _DocumentConversionInput(path_or_stream_iterator=[])


def _backend_convert(source: Path | DocumentStream) -> DoclingDocument:
    """Convert with the default backend of the format, without the pipeline.

    These tests check that the backend itself builds the flat structure. The
    pipeline does not flatten (see `BasePipeline._structure_document`).
    """
    input_format = _FORMAT_GUESSER._guess_format(source)
    assert input_format is not None, f"no format for {source}"
    option = _get_default_option(input_format)
    if isinstance(source, DocumentStream):
        source.stream.seek(0)
        stream = BytesIO(source.stream.read())
        input_doc = InputDocument(
            path_or_stream=stream,
            format=input_format,
            backend=option.backend,
            backend_options=option.backend_options,
            filename=source.name,
        )
    else:
        input_doc = InputDocument(
            path_or_stream=source,
            format=input_format,
            backend=option.backend,
            backend_options=option.backend_options,
        )
    if not input_doc.valid:
        raise ValueError(f"the input is not valid: {source}")
    backend = input_doc._backend
    assert isinstance(backend, DeclarativeDocumentBackend)
    return backend.convert()


def _assert_flat(doc: DoclingDocument) -> None:
    """Flattening the document changes nothing: the backend built it flat."""
    flattened_copy(doc, doc.name)


def _convert(source: str) -> DoclingDocument:
    name, content = SOURCES[source]
    return _backend_convert(DocumentStream(name=name, stream=BytesIO(content())))


@pytest.mark.parametrize("source", CASES)
def test_backends_build_the_same_flat_document(source: str):
    doc = _convert(source)

    assert _structure(doc) == EXPECTED
    _assert_flat(doc)


@pytest.mark.parametrize("source", CASES)
def test_backends_give_the_same_valid_doclang(source: str, tmp_path: Path):
    doc = _convert(source)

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
def test_flat_document_gives_its_reference_doclang(source: str, tmp_path: Path):
    doc = _backend_convert(FLAT_DOCUMENTS[source])
    _validate_doclang(doc, tmp_path)
    doclang = _body_doclang(doc)
    reference = _flat_reference(source)
    if GEN_TEST_DATA:
        reference.write_text(doclang, encoding="utf-8")
    assert doclang == reference.read_text(encoding="utf-8")
    _assert_flat(doc)


def test_flat_document_references_are_the_same():
    references = {
        source: _flat_reference(source).read_text(encoding="utf-8")
        for source in FLAT_DOCUMENTS
    }
    first = next(iter(references.values()))
    assert {
        source: text == first for source, text in references.items()
    } == dict.fromkeys(references, True)


def _declarative_sources() -> list[Path]:
    """The test sources that a declarative backend converts by default."""
    sources = []
    for path in sorted(DATA.glob("*/**/*")):
        if not path.is_file() or "groundtruth" in path.parts:
            continue
        try:
            input_format = _FORMAT_GUESSER._guess_format(path)
        except Exception:
            continue
        if input_format is not None and issubclass(
            _get_default_option(input_format).backend, DeclarativeDocumentBackend
        ):
            sources.append(path)
    return sources


@pytest.mark.parametrize(
    "path", _declarative_sources(), ids=lambda path: str(path.relative_to(DATA))
)
def test_every_declarative_backend_builds_a_flat_document(path: Path):
    """Each source in the test data gives a flat document, without the pipeline."""
    try:
        doc = _backend_convert(path)
    except ImportError as error:
        pytest.skip(f"optional dependency: {error}")
    except AssertionError:
        raise
    except Exception as error:
        # Not a document on its own, e.g. the layout file of an EBCDIC source.
        pytest.skip(f"not a document on its own: {type(error).__name__}")
    _assert_flat(doc)


@pytest.mark.parametrize("hierarchical", [False, True])
def test_pipeline_option_selects_the_document_structure(hierarchical: bool):
    """`hierarchical_document_structure` gives a tree of sections; else it is flat."""
    options = ConvertPipelineOptions(hierarchical_document_structure=hierarchical)
    converter = DocumentConverter(
        format_options={InputFormat.HTML: HTMLFormatOption(pipeline_options=options)}
    )
    name, content = SOURCES["html"]
    doc = converter.convert(
        DocumentStream(name=name, stream=BytesIO(content()))
    ).document

    expected = _convert("html")
    if hierarchical:
        expected._hierarchize()
    assert doc.export_to_dict() == expected.export_to_dict()
    top = [ref.resolve(doc).label for ref in doc.body.children]
    if hierarchical:
        # The content is under the title.
        assert top == [DocItemLabel.TITLE]
    else:
        assert _structure(doc) == EXPECTED


def test_pipeline_does_not_flatten(monkeypatch: pytest.MonkeyPatch):
    """The backend gives the flat structure; the pipeline does not call `_flatten()`."""

    def fail(self: DoclingDocument) -> None:
        raise AssertionError("the pipeline must not call _flatten()")

    monkeypatch.setattr(DoclingDocument, "_flatten", fail)
    name, content = SOURCES["html"]
    doc = (
        DocumentConverter()
        .convert(DocumentStream(name=name, stream=BytesIO(content())))
        .document
    )
    assert _structure(doc) == EXPECTED


def test_flatten_keeps_the_notes_of_a_heading():
    """A comment on a heading stays on it; the content of the section moves out.

    `DoclingDocument._flatten()` keeps the notes of a heading since
    docling-project/docling-core#1184. Thus `_flatten()` is a no-op for a flat
    document with a comment on a heading (for example from ODT), and the tests
    can check every backend with it.
    """
    doc = DoclingDocument(name="notes")
    heading = doc.add_heading(text="Budget", level=1)
    comment = doc.add_group(
        label=GroupLabel.COMMENT_SECTION,
        parent=heading,
        content_layer=ContentLayer.NOTES,
    )
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="Rename",
        parent=comment,
        content_layer=ContentLayer.NOTES,
    )
    paragraph = doc.add_text(label=DocItemLabel.TEXT, text="Text.", parent=heading)

    doc._flatten()

    assert heading.children == [comment.get_ref()]
    assert comment.parent == heading.get_ref()
    assert paragraph.parent == doc.body.get_ref()
    assert [ref.cref for ref in doc.body.children] == [
        heading.self_ref,
        paragraph.self_ref,
    ]
