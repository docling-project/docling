# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""All backends build the same flat `DoclingDocument` for the same document (see AGENTS.md).

`tests/generate_flat_document.py` writes two documents in each source format, from
one content model:

- `flat_basic`: a title, headings, paragraphs, bold, italic, a link and a list. Each
  backend must give the tree in `EXPECTED` and the DocLang in `EXPECTED_DOCLANG`.
- `flat_document`: the corner cases. Each backend must give its reference DocLang.
  Each backend must also give the same tree and DocLang as the HTML backend for the
  same content: the content without the features that the format cannot express
  (`Format.limits`) or that the backend loses (`Format.gaps`).

Each gap has a small test that is an expected failure (strict): when a backend is
fixed, the test passes, and the gap must be removed from `Format.gaps`.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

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
from docling_core.types.doc.document import (
    ContentLayer,
    Formatting,
    InlineGroup,
    RefItem,
)

from docling.backend.abstract_backend import DeclarativeDocumentBackend
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.document import InputDocument, _DocumentConversionInput
from docling.datamodel.pipeline_options import ConvertPipelineOptions
from docling.document_converter import (
    DocumentConverter,
    HTMLFormatOption,
    _get_default_option,
)

from .generate_flat_document import (
    BASIC,
    BASIC_LINK,
    CONTENT,
    FEATURE_SAMPLES,
    FORMATS,
    Block,
    degrade,
    features,
)
from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import flattened_copy

LINK = BASIC_LINK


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


DATA = Path(__file__).parent / "data"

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


def _convert_content(source: str, content: list[Block]) -> DoclingDocument:
    """Write the content in the format of `source` and convert it."""
    fmt = FORMATS[source]
    stream = BytesIO(fmt.write(content))
    return _backend_convert(DocumentStream(name=f"sample{fmt.suffix}", stream=stream))


def _convert(source: str, name: str = "flat_basic") -> DoclingDocument:
    """Convert a document that `tests/generate_flat_document.py` wrote."""
    return _backend_convert(FORMATS[source].source(name))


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


def _body_doclang(doc: DoclingDocument) -> str:
    """The pretty DocLang of the body: furniture, such as a LaTeX preamble, is left out."""
    params = DocLangParams(include_version=False, layers={ContentLayer.BODY})
    return DocLangDocSerializer(doc=doc, params=params).serialize().text + "\n"


# Fields that are not the content: references, source positions, the source text and
# the names of groups, which each backend chooses.
_NOT_CONTENT = {"self_ref", "parent", "children", "prov", "orig", "name"}


def _tree_value(doc: DoclingDocument, value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == {"cref"}:
            return _tree_item(doc, RefItem(cref=value["cref"]).resolve(doc))
        return {
            key: _tree_value(doc, item)
            for key, item in value.items()
            if key not in _NOT_CONTENT
        }
    if isinstance(value, list):
        return [_tree_value(doc, item) for item in value]
    return value


def _tree_item(doc: DoclingDocument, item: NodeItem) -> dict:
    tree = _tree_value(doc, item.model_dump(mode="json", exclude_none=True))
    # A `Formatting` with no style is the same as no `Formatting`.
    if tree.get("formatting") == Formatting().model_dump(mode="json"):
        del tree["formatting"]
    tree["children"] = [_tree_item(doc, ref.resolve(doc)) for ref in item.children]
    return tree


def _tree(doc: DoclingDocument) -> list[dict]:
    """The full content of the body as nested data, without references.

    DocLang does not show all differences, for example the label `paragraph` and
    `text`, an empty group, or an `InlineGroup` around one run. This does.
    """
    children = (ref.resolve(doc) for ref in doc.body.children)
    return [
        _tree_item(doc, child)
        for child in children
        if child.content_layer == ContentLayer.BODY
    ]


def _cases(used: set[str]) -> list:
    """One case for each format; a format with a gap in `used` is an expected failure."""
    cases = []
    for source in FORMATS:
        gaps = {
            feature: reason
            for feature, reason in FORMATS[source].gaps.items()
            if feature in used
        }
        marks = (
            [
                pytest.mark.xfail(
                    strict=True,
                    reason="backend gap: "
                    + "; ".join(f"{key}: {text}" for key, text in gaps.items()),
                )
            ]
            if gaps
            else []
        )
        cases.append(pytest.param(source, marks=marks, id=source))
    return cases


@pytest.mark.parametrize("source", _cases(features(BASIC)))
def test_backends_build_the_same_flat_document(source: str):
    doc = _convert(source)

    assert _structure(doc) == EXPECTED
    _assert_flat(doc)


@pytest.mark.parametrize("source", _cases(features(BASIC)))
def test_backends_give_the_same_valid_doclang(source: str, tmp_path: Path):
    doc = _convert(source)

    assert _doclang(doc) == EXPECTED_DOCLANG
    _validate_doclang(doc, tmp_path)


@pytest.mark.parametrize(
    ("source", "name"),
    [(source, name) for source in FORMATS for name in ("flat_basic", "flat_document")],
)
def test_flat_sources_are_up_to_date(source: str, name: str):
    """The source files are the output of `tests/generate_flat_document.py`."""
    fmt = FORMATS[source]
    content = BASIC if name == "flat_basic" else degrade(CONTENT, fmt.missing)
    assert _tree(_convert(source, name)) == _tree(_convert_content(source, content))


def _flat_reference(source: str) -> Path:
    return DATA / FORMATS[source].directory / "groundtruth" / "flat_document.dclg"


@pytest.mark.parametrize("source", list(FORMATS))
def test_flat_document_gives_its_reference_doclang(source: str, tmp_path: Path):
    doc = _convert(source, "flat_document")
    _validate_doclang(doc, tmp_path)
    doclang = _body_doclang(doc)
    reference = _flat_reference(source)
    if GEN_TEST_DATA:
        reference.parent.mkdir(parents=True, exist_ok=True)
        reference.write_text(doclang, encoding="utf-8")
    assert doclang == reference.read_text(encoding="utf-8")
    _assert_flat(doc)


@pytest.mark.parametrize("source", [source for source in FORMATS if source != "html"])
def test_flat_document_is_the_same_as_html(source: str):
    """The backend gives what the HTML backend gives for the same content."""
    doc = _convert(source, "flat_document")
    expected = _convert_content("html", degrade(CONTENT, FORMATS[source].missing))

    assert _body_doclang(doc) == _body_doclang(expected)
    assert _tree(doc) == _tree(expected)


def test_flat_document_references_are_the_same():
    """The formats that can express all the content give the same reference."""
    complete = [source for source, fmt in FORMATS.items() if not fmt.missing]
    references = {
        source: _flat_reference(source).read_text(encoding="utf-8")
        for source in complete
    }
    first = references["html"]
    assert {
        source: text == first for source, text in references.items()
    } == dict.fromkeys(references, True)


@pytest.mark.parametrize(
    ("source", "feature"),
    [
        pytest.param(
            source,
            feature,
            marks=pytest.mark.xfail(strict=True, reason=f"backend gap: {reason}"),
            id=f"{source}-{feature}",
        )
        for source, fmt in FORMATS.items()
        for feature, reason in fmt.gaps.items()
    ],
)
def test_backend_gap(source: str, feature: str):
    """A feature that the format can express and that the backend loses.

    When the backend is fixed, this test passes: remove the gap from
    `Format.gaps` in `tests/generate_flat_document.py` and run the generator.
    """
    content = degrade(FEATURE_SAMPLES[feature], set(FORMATS[source].limits))
    doc = _convert_content(source, content)
    expected = _convert_content("html", content)

    assert _body_doclang(doc) == _body_doclang(expected)
    assert _tree(doc) == _tree(expected)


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
    doc = converter.convert(FORMATS["html"].source("flat_basic")).document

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
    doc = DocumentConverter().convert(FORMATS["html"].source("flat_basic")).document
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
