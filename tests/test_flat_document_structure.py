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

The comparison with HTML cannot find an error that the HTML backend has too. Thus
the small documents in `HAND_WRITTEN` have an expected tree that is written by
hand, and each format must give it.
"""

from __future__ import annotations

from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from docling_core.transforms.serializer.doclang import (
    DocLangDocSerializer,
    DocLangParams,
)
from docling_core.types.doc import (
    CodeItem,
    DocItemLabel,
    DoclingDocument,
    FloatingItem,
    FormulaItem,
    GroupItem,
    GroupLabel,
    ListGroup,
    ListItem,
    NodeItem,
    PictureItem,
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
from docling.backend.docx.drawingml.utils import get_libreoffice_cmd
from docling.datamodel.backend_options import (
    BaseBackendOptions,
    EbcdicBackendOptions,
    XBRLBackendOptions,
)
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
    URL,
    Block,
    Code,
    CodeBlock,
    Heading,
    Item,
    Link,
    List,
    Math,
    Para,
    degrade,
    features,
    r,
)
from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import flattened_copy

LINK = BASIC_LINK


def _run(text: str, *, bold: bool = False, italic: bool = False, link: bool = False):
    return ("run", text, bold, italic, link)


# The flat structure: headings, paragraphs and lists are siblings. A heading holds
# only its own text. A leading InlineGroup holds the runs of a mixed heading.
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


def _backend_convert(
    source: Path | DocumentStream,
    backend_options: BaseBackendOptions | None = None,
) -> DoclingDocument:
    """Convert with the default backend of the format, without the pipeline.

    These tests check that the backend itself builds the flat structure. The
    pipeline does not flatten (see `BasePipeline._structure_document`).
    `backend_options` replace the default options of the backend.
    """
    input_format = _FORMAT_GUESSER._guess_format(source)
    assert input_format is not None, f"no format for {source}"
    option = _get_default_option(input_format)
    if backend_options is not None:
        option = option.model_copy(update={"backend_options": backend_options})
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


def _assert_labels(doc: DoclingDocument) -> None:
    """Paragraphs have the label `TEXT`, and each caption has an owner.

    No backend gives `PARAGRAPH`. A `CAPTION` is in the `captions` of a picture,
    table or other floating item; an explicit caption without one gets an empty
    item.
    """
    # Include detached items and picture children that iterate_items skips.
    assert not [t.self_ref for t in doc.texts if t.label == DocItemLabel.PARAGRAPH]
    expected = Counter(t.self_ref for t in doc.texts if t.label == DocItemLabel.CAPTION)
    actual = Counter(
        ref.cref
        for items in (
            doc.pictures,
            doc.tables,
            doc.texts,
            doc.key_value_items,
            doc.form_items,
            doc.tracks,
        )
        for item in items
        if isinstance(item, FloatingItem)
        for ref in item.captions
    )
    assert actual == expected, {
        "missing": expected - actual,
        "extra": actual - expected,
    }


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
    # The flattened copy gives the reference DocLang too.
    assert _body_doclang(flattened_copy(doc, doc.name)) == doclang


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


# Files in the test data that are not a document for a declarative backend, and why.
_NOT_DOCUMENTS = {
    "json_dots": "the JSON output of the dots.ocr model, read by the VLM pipeline",
    "json_paddleocr_vl": "the JSON output of PaddleOCR-VL, read by its pipeline",
    "extraction": "an extraction template, not a document",
}

# Legacy Office files: the backend converts them with LibreOffice first.
_LIBREOFFICE_SUFFIXES = {".doc", ".ppt", ".rtf", ".xls"}


def _is_document(path: Path) -> bool:
    relative = path.relative_to(DATA)
    if relative.parts[0] in _NOT_DOCUMENTS:
        return False
    # The record layout of an EBCDIC file: an option of its conversion.
    return not path.name.endswith(".layout.json")


def _declarative_sources() -> list[Path]:
    """The test sources that a declarative backend converts by default."""
    sources = []
    for path in sorted(DATA.glob("*/**/*")):
        if not path.is_file() or "groundtruth" in path.parts or not _is_document(path):
            continue
        input_format = _FORMAT_GUESSER._guess_format(path)
        if input_format is not None and issubclass(
            _get_default_option(input_format).backend, DeclarativeDocumentBackend
        ):
            sources.append(path)
    return sources


def _source_options(path: Path) -> BaseBackendOptions | None:
    """The options that a source needs, as in the dedicated test of its backend."""
    if path.suffix == ".ebc":
        return EbcdicBackendOptions(layout_file=path.with_suffix(".layout.json"))
    if path.suffix == ".xml" and path.parent == DATA / "xbrl" / "sources":
        # Each XBRL instance has its taxonomy in a directory `<prefix>-taxonomy`.
        taxonomy = next(
            directory
            for directory in path.parent.glob("*-taxonomy")
            if path.name.startswith(directory.name.removesuffix("-taxonomy"))
        )
        return XBRLBackendOptions(enable_local_fetch=True, taxonomy=taxonomy)
    return None


@pytest.mark.parametrize(
    "path", _declarative_sources(), ids=lambda path: str(path.relative_to(DATA))
)
def test_every_declarative_backend_builds_a_flat_document(path: Path):
    """Each source in the test data gives a flat document, without the pipeline.

    An error fails the test, with the path of the source. Only a missing optional
    dependency is a skip.
    """
    if path.suffix in _LIBREOFFICE_SUFFIXES and get_libreoffice_cmd() is None:
        pytest.skip("LibreOffice is not installed")
    try:
        doc = _backend_convert(path, _source_options(path))
    except ImportError as error:
        # Backends chain their installation hint from the missing package.
        # A broken import or missing submodule in an installed package must fail.
        missing = error.__cause__
        if (
            not isinstance(missing, ModuleNotFoundError)
            or not missing.name
            or "." in missing.name
        ):
            raise
        pytest.skip(f"optional dependency is not installed: {error}")
    _assert_flat(doc)
    _assert_labels(doc)


@pytest.mark.parametrize(
    ("content", "owner"),
    [
        ("<pre><code>x = 1</code></pre>", CodeItem),
        ('<video src="duck.webm"></video>', PictureItem),
    ],
    ids=["code", "video"],
)
def test_html_figcaption_belongs_to_a_floating_item(content: str, owner: type):
    """A figure without an image gives its caption to its first floating item.

    A figure with no floating item (here a video) gets an empty picture, just
    before the caption, that owns it.
    """
    html = f"<html><body><figure>{content}<figcaption>Cap</figcaption></figure></body></html>"
    doc = _backend_convert(
        DocumentStream(name="figure.html", stream=BytesIO(html.encode()))
    )
    caption = next(item for item in doc.texts if item.text == "Cap")
    assert caption.label == DocItemLabel.CAPTION
    item = next(
        item
        for item, _ in doc.iterate_items()
        if isinstance(item, FloatingItem) and caption.get_ref() in item.captions
    )
    assert isinstance(item, owner)
    siblings = [ref.cref for ref in doc.body.children]
    assert siblings.index(item.self_ref) + 1 == siblings.index(caption.self_ref)
    assert item.content_layer == caption.content_layer
    _assert_flat(doc)
    _assert_labels(doc)


def _caption_doc(extension: str, source: str) -> DoclingDocument:
    if extension == "tex":
        source = (
            "\\documentclass{article}\n\\begin{document}\n"
            + source
            + "\n\\end{document}"
        )
    elif extension == "html":
        source = f"<html><body>{source}</body></html>"
    doc = _backend_convert(
        DocumentStream(name=f"caption.{extension}", stream=BytesIO(source.encode()))
    )
    _assert_flat(doc)
    _assert_labels(doc)
    return doc


def _captions(doc: DoclingDocument, item: FloatingItem) -> list[str]:
    return [ref.resolve(doc).text for ref in item.captions]


@pytest.mark.parametrize("inner", ['<video src="a.webm"></video>', '<img src="a.png">'])
@pytest.mark.parametrize("first", [True, False])
def test_nested_figure_captions(inner: str, first: bool) -> None:
    child = f"<figure>{inner}<figcaption>Inner</figcaption></figure>"
    caption = "<figcaption>Outer</figcaption>"
    doc = _caption_doc(
        "html",
        "<figure>" + (caption + child if first else child + caption) + "</figure>",
    )
    assert [_captions(doc, p) for p in doc.pictures] == [["Inner"], ["Outer"]]


@pytest.mark.parametrize("media", ['<img src="a.png">', "<video></video>"])
def test_html_caption_runs(media: str) -> None:
    doc = _caption_doc(
        "html",
        f"<figure>{media}<figcaption>A <em>bold</em> caption</figcaption></figure>",
    )
    assert len(doc.pictures[0].captions) == 1
    assert "A <italic>bold</italic> caption" in doc.export_to_doclang()


def test_formatted_code_caption() -> None:
    doc = _caption_doc(
        "html",
        "<figure><pre>a <b>bold</b> bit</pre><figcaption>Code</figcaption></figure>",
    )
    assert not doc.pictures
    code = [i for i in doc.texts if isinstance(i, CodeItem)]
    assert len(code) == 1
    assert "a <bold>bold</bold> bit" in _doclang(doc)
    assert "a **bold** bit" in doc.export_to_markdown()
    assert _captions(doc, code[0]) == ["Code"]
    assert doc.export_to_doclang().count("Code") == 1


def test_latex_mixed_caption_kinds() -> None:
    doc = _caption_doc(
        "tex",
        r"""\begin{minipage}{\linewidth}
\includegraphics{a.png}\captionof{figure}{Photo}
\begin{tabular}{l}Foo\\\end{tabular}\captionof{table}{Results}
\end{minipage}""",
    )
    assert [_captions(doc, p) for p in doc.pictures] == [["Photo"]]
    assert [_captions(doc, t) for t in doc.tables] == [["Results"]]
    assert "<table><caption>Results</caption>" in _doclang(doc)


def test_latex_missing_caption_kind() -> None:
    doc = _caption_doc(
        "tex",
        r"\begin{figure}\includegraphics{image.png}\captionof{table}{Data}\end{figure}",
    )
    assert [_captions(doc, t) for t in doc.tables] == [["Data"]]
    assert not doc.pictures[0].captions


def test_latex_repeated_empty_captions() -> None:
    doc = _caption_doc(
        "tex",
        "".join(
            rf"\captionof{{table}}{{T{i}}}\captionof{{figure}}{{F{i}}}"
            for i in range(100)
        ),
    )
    siblings = [
        item
        for ref in doc.body.children
        if (item := ref.resolve(doc)).content_layer == ContentLayer.BODY
    ]
    assert len(doc.tables) == len(doc.pictures) == 100
    for i, (table, picture) in enumerate(zip(doc.tables, doc.pictures)):
        assert _captions(doc, table) == [f"T{i}"]
        assert _captions(doc, picture) == [f"F{i}"]
        assert [node.self_ref for node in siblings[4 * i : 4 * i + 4]] == [
            table.self_ref,
            table.captions[0].cref,
            picture.self_ref,
            picture.captions[0].cref,
        ]


def test_latex_sibling_caption_scopes() -> None:
    doc = _caption_doc(
        "tex",
        r"""\begin{figure}
\begin{subfigure}{\linewidth}\caption{Empty}\end{subfigure}
\begin{subfigure}{\linewidth}\includegraphics{a.png}\caption{Photo}\end{subfigure}
\caption{Both}\end{figure}""",
    )
    assert sorted(_captions(doc, p) for p in doc.pictures) == [
        ["Empty"],
        ["Photo", "Both"],
    ]


def test_latex_caption_order() -> None:
    doc = _caption_doc(
        "tex",
        r"""\begin{figure}
\includegraphics{a.png}\caption{One}
\includegraphics{b.png}\caption{Two}\end{figure}""",
    )
    assert [_captions(doc, p) for p in doc.pictures] == [["One"], ["Two"]]


def test_latex_shared_caption_stays_with_first_panel() -> None:
    doc = _caption_doc(
        "tex",
        r"\begin{figure}\includegraphics{a.png}\includegraphics{b.png}\caption{Both}\end{figure}",
    )
    assert [_captions(doc, p) for p in doc.pictures] == [["Both"], []]


def test_latex_caption_across_minipages() -> None:
    doc = _caption_doc(
        "tex",
        r"""\begin{figure}
\begin{minipage}{.4\linewidth}\includegraphics{a.png}\end{minipage}
\begin{minipage}{.4\linewidth}\caption{Photo}\end{minipage}\end{figure}""",
    )
    assert [_captions(doc, p) for p in doc.pictures] == [["Photo"]]


def test_latex_minipage_image_without_caption() -> None:
    doc = _caption_doc(
        "tex", r"\begin{minipage}{\linewidth}\includegraphics{a.png}\end{minipage}"
    )
    assert "a.png" in doc.export_to_markdown()


@pytest.mark.parametrize(
    "source",
    [
        r"\captionof{table}[Short]{Results}",
        r"\captionof*{table}{Results}",
        r"\begin{longtable}{l}\caption{Results}\\\end{longtable}",
        r"\begin{table}\begin{minipage}{.5\linewidth}\caption{Results}\end{minipage}\end{table}",
    ],
)
def test_latex_empty_caption_table(source: str) -> None:
    doc = _caption_doc("tex", source)
    assert not doc.pictures
    assert [_captions(doc, t) for t in doc.tables] == [["Results"]]
    assert doc.export_to_markdown() == "Results"


def test_latex_formula_caption() -> None:
    doc = _caption_doc("tex", r"\captionof{table}{$x$}")
    assert "<table><caption><formula>x</formula></caption></table>" in _doclang(doc)


@pytest.mark.parametrize(
    "source",
    [
        "\\begin{lstlisting}[language=Python,caption={A, B}]\nprint(1)\n\\end{lstlisting}",
        "\\begin{figure}\\begin{verbatim}\nprint(1)\n\\end{verbatim}\\caption{A, B}\\end{figure}",
        "\\begin{listing}\\begin{minted}{python}\nprint(1)\n\\end{minted}\\caption{A, B}\\end{listing}",
    ],
)
def test_latex_code_caption(source: str) -> None:
    doc = _caption_doc("tex", source)
    assert not doc.pictures
    assert [_captions(doc, c) for c in doc.texts if isinstance(c, CodeItem)] == [
        ["A, B"]
    ]


def test_asciidoc_empty_table_caption() -> None:
    doc = _caption_doc("adoc", ".Results\n|===\n|===\n\nTail\n")
    assert [_captions(doc, t) for t in doc.tables] == [["Results"]]
    assert doc.export_to_markdown() == "Results\n\nTail"


# --- Small documents with a tree written by hand ---------------------------------
#
# The comparison with HTML cannot find an error that the HTML backend has too.
# These documents have an expected tree that does not come from a backend.


def _shape(doc: DoclingDocument, node: NodeItem) -> tuple:
    """The kind, text, styles, link target and children of a node."""
    children = tuple(_shape(doc, ref.resolve(doc)) for ref in node.children)
    if isinstance(node, InlineGroup):
        return ("inline", children)
    if isinstance(node, ListGroup):
        return ("list", children)
    if isinstance(node, GroupItem):
        return ("group", children)
    if isinstance(node, TitleItem):
        kind = "title"
    elif isinstance(node, SectionHeaderItem):
        kind = f"heading {node.level}"
    elif isinstance(node, ListItem):
        kind = "item"
    elif isinstance(node, CodeItem):
        kind = "code"
    elif isinstance(node, FormulaItem):
        kind = "formula"
    else:
        kind = str(node.label)
    formatting = getattr(node, "formatting", None) or Formatting()
    styles = "".join(
        name
        for name, on in (
            ("b", formatting.bold),
            ("i", formatting.italic),
            ("u", formatting.underline),
            ("s", formatting.strikethrough),
        )
        if on
    )
    if formatting.script != "baseline":
        styles += str(formatting.script)
    link = getattr(node, "hyperlink", None)
    return (kind, node.text, styles, str(link) if link else None, children)


def _shapes(doc: DoclingDocument) -> list[tuple]:
    children = (ref.resolve(doc) for ref in doc.body.children)
    return [
        _shape(doc, child)
        for child in children
        if child.content_layer == ContentLayer.BODY
    ]


def _n(kind: str, text: str = "", styles: str = "", link: str | None = None, *kids):
    return (kind, text, styles, link, tuple(kids))


def _inline(*runs) -> tuple:
    return ("inline", tuple(runs))


# Each document: (content, the expected tree). One run with formatting or a link is
# one item with its formatting and link. A heading or list item with a formula or
# code holds it in a leading InlineGroup (see AGENTS.md).
HAND_WRITTEN: dict[str, tuple[list[Block], list[tuple]]] = {
    "single_runs": (
        [
            Heading(0, [r("Title")]),
            Heading(1, [r("Heading", "i")]),
            Heading(2, [Link("Site", URL)]),
            Para([r("Hello", "b")]),
            Para([Link("Site", URL)]),
            List(False, [Item([r("Test", "i")]), Item([Link("Site", URL)])]),
        ],
        [
            _n("title", "Title"),
            _n("heading 1", "Heading", "i"),
            _n("heading 2", "Site", "", URL),
            _n("text", "Hello", "b"),
            _n("text", "Site", "", URL),
            (
                "list",
                (_n("item", "Test", "i"), _n("item", "Site", "", URL)),
            ),
        ],
    ),
    "sole_formula": (
        [
            Heading(0, [r("Title")]),
            # MediaWiki drops a heading with an empty section: it has a paragraph.
            Heading(1, [Math("x")]),
            Para([r("One.")]),
            List(False, [Item([Math("y")])]),
        ],
        [
            _n("title", "Title"),
            _n("heading 1", "", "", None, _inline(_n("formula", "x"))),
            _n("text", "One."),
            ("list", (_n("item", "", "", None, _inline(_n("formula", "y"))),)),
        ],
    ),
    "formula_title": (
        [Heading(0, [Math("x")]), Para([r("End.")])],
        [
            _n("title", "", "", None, _inline(_n("formula", "x"))),
            _n("text", "End."),
        ],
    ),
    "code_span_then_block": (
        [
            Heading(0, [r("Title")]),
            Para([Code("foo")]),
            CodeBlock("python", "print(1)"),
        ],
        [
            _n("title", "Title"),
            _inline(_n("code", "foo")),
            _n("code", "print(1)"),
        ],
    ),
    "sole_code": (
        [
            Heading(0, [r("Title")]),
            Heading(1, [Code("foo")]),
            Para([r("Two.")]),
            List(False, [Item([Code("bar")])]),
        ],
        [
            _n("title", "Title"),
            _n("heading 1", "", "", None, _inline(_n("code", "foo"))),
            _n("text", "Two."),
            ("list", (_n("item", "", "", None, _inline(_n("code", "bar"))),)),
        ],
    ),
    "single_run_title": (
        [Heading(0, [r("Title", "i")]), Para([r("Body.")])],
        [_n("title", "Title", "i"), _n("text", "Body.")],
    ),
    "rich_title": (
        [Heading(0, [r("The "), r("Title", "b"), r(" end")]), Para([r("Body.")])],
        [
            _n(
                "title",
                "",
                "",
                None,
                _inline(
                    _n("text", "The "), _n("text", "Title", "b"), _n("text", " end")
                ),
            ),
            _n("text", "Body."),
        ],
    ),
    "title_starts_with_markup": (
        [Heading(0, [r("Title", "b"), r(" end")]), Para([r("Body.")])],
        [
            _n(
                "title",
                "",
                "",
                None,
                _inline(_n("text", "Title", "b"), _n("text", " end")),
            ),
            _n("text", "Body."),
        ],
    ),
}


@pytest.mark.parametrize("name", HAND_WRITTEN)
@pytest.mark.parametrize("source", FORMATS)
def test_backend_gives_the_hand_written_tree(source: str, name: str):
    content, expected = HAND_WRITTEN[name]
    limits = features(content) & FORMATS[source].missing
    if limits:
        pytest.skip(f"the format cannot express: {', '.join(sorted(limits))}")
    doc = _convert_content(source, content)

    assert _shapes(doc) == expected
    flat = flattened_copy(doc, doc.name)
    if name == "code_span_then_block":
        for result in (doc, flat):
            assert "<text><code>foo</code></text><code>" in _doclang(result)
            assert "\n\n`foo`\n\n```" in result.export_to_markdown()
    elif name == "formula_title":
        for result in (doc, flat):
            assert "<heading><formula>x</formula></heading>" in _doclang(result)
            assert result.export_to_markdown().startswith("# $x$\n")


@pytest.mark.parametrize("hierarchical", [False, True])
def test_pipeline_option_selects_the_document_structure(hierarchical: bool):
    """`hierarchical_document_structure` gives a tree of sections; else it is flat."""
    options = ConvertPipelineOptions(hierarchical_document_structure=hierarchical)
    converter = DocumentConverter(
        format_options={InputFormat.HTML: HTMLFormatOption(pipeline_options=options)}
    )
    doc = converter.convert(FORMATS["html"].source("flat_basic")).document

    # The option changes the tree, not the content.
    assert _doclang(doc) == EXPECTED_DOCLANG
    top = [ref.resolve(doc) for ref in doc.body.children]
    if not hierarchical:
        assert _structure(doc) == EXPECTED
        return
    # The content is under the title, and each section under its heading.
    assert [item.label for item in top] == [DocItemLabel.TITLE]
    title = top[0]
    kinds = [_shape(doc, ref.resolve(doc))[0] for ref in title.children]
    assert kinds == ["heading 1"]
    heading = title.children[0].resolve(doc)
    under_heading = [ref.resolve(doc) for ref in heading.children]
    # The leading group is the heading text; then the paragraphs and the list.
    assert isinstance(under_heading[0], InlineGroup)
    assert [_shape(doc, item)[0] for item in under_heading[1:]] == [
        "text",
        "text",
        "list",
        "heading 2",
    ]
    # A rich paragraph has an owner, so it is not part of the heading text.
    rich = under_heading[2]
    assert rich.text == ""
    assert [type(ref.resolve(doc)) for ref in rich.children] == [InlineGroup]
    sub = under_heading[4]
    assert [_shape(doc, ref.resolve(doc))[0] for ref in sub.children] == ["text"]


def test_hierarchy_keeps_a_rich_paragraph_out_of_the_heading():
    """With the option, a paragraph after a heading is still a paragraph in DocLang."""
    source = DocumentStream(
        name="sample.html",
        stream=BytesIO(b"<h2>Head</h2><p>Hello <b>world</b>.</p>"),
    )
    bodies = {}
    for hierarchical in (False, True):
        options = ConvertPipelineOptions(hierarchical_document_structure=hierarchical)
        converter = DocumentConverter(
            format_options={
                InputFormat.HTML: HTMLFormatOption(pipeline_options=options)
            }
        )
        source.stream.seek(0)
        doc = converter.convert(source).document
        bodies[hierarchical] = _doclang(doc)
        heading = next(
            item
            for item, _ in doc.iterate_items()
            if isinstance(item, SectionHeaderItem)
        )
        assert heading.text == "Head"
        assert not any(
            isinstance(ref.resolve(doc), InlineGroup) for ref in heading.children
        )

    expected = (
        '<doclang><heading level="2">Head</heading>'
        "<text>Hello <bold>world</bold>.</text></doclang>"
    )
    assert bodies == {False: expected, True: expected}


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


def test_hierarchy_keeps_body_content_out_of_a_furniture_title():
    """The HTML `<title>` is furniture: it is not a section of the body content."""
    options = ConvertPipelineOptions(hierarchical_document_structure=True)
    converter = DocumentConverter(
        format_options={InputFormat.HTML: HTMLFormatOption(pipeline_options=options)}
    )
    doc = converter.convert(DATA / "html" / "sources" / "hyperlink_05.html").document

    title = doc.texts[0]
    assert (title.label, title.content_layer) == (
        DocItemLabel.TITLE,
        ContentLayer.FURNITURE,
    )
    assert title.children == []
    assert [picture.parent.cref for picture in doc.pictures] == ["#/body"] * 3
