# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import os
import re
import threading
import time
import zipfile
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from docling_core.types.doc import (
    CodeItem,
    ContentLayer,
    DocItemLabel,
    Formatting,
    GroupItem,
    ListGroup,
    ListItem,
    PictureClassificationLabel,
    PictureItem,
    TableData,
    TableItem,
)
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Inches
from lxml import etree
from PIL import Image
from pydantic import AnyUrl

import docling.backend.msword_backend as msword_backend_module
from docling.backend.docx.drawingml.utils import get_libreoffice_cmd
from docling.backend.docx.latex.latex_dict import T as OMML_TEXT_MAP
from docling.backend.msword_backend import MsWordDocumentBackend
from docling.backend.utils.archive_limits import ArchiveLimitError, ArchiveLimits
from docling.datamodel.backend_options import MsWordBackendOptions
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.document import (
    ConversionResult,
    DoclingDocument,
    InputDocument,
    SectionHeaderItem,
    TextItem,
)
from docling.document_converter import DocumentConverter, WordFormatOption

from .test_backend_pptx_charts import _save_category_levels
from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import verify_document, verify_export

_log = logging.getLogger(__name__)

GENERATE = GEN_TEST_DATA
IS_CI = bool(os.getenv("CI"))


@pytest.fixture(scope="module")
def docx_paths() -> list[Path]:
    # Define the directory you want to search
    directory = Path("./tests/data/docx/sources/")

    # List all docx files in the directory and its subdirectories
    docx_files = sorted(directory.rglob("*.docx"))

    return docx_files


def get_converter():
    converter = DocumentConverter(allowed_formats=[InputFormat.DOCX])

    return converter


@pytest.fixture(scope="module")
def backend(docx_paths) -> MsWordDocumentBackend:
    docx_path = docx_paths[0]
    in_doc = InputDocument(
        path_or_stream=docx_path,
        format=InputFormat.DOCX,
        backend=MsWordDocumentBackend,
    )
    return in_doc._backend


@pytest.fixture(scope="module")
def documents(docx_paths) -> list[tuple[Path, DoclingDocument]]:
    documents: list[dict[Path, DoclingDocument]] = []

    converter = get_converter()

    for docx_path in docx_paths:
        _log.debug(f"converting {docx_path}")

        gt_path = docx_path.parent.parent / "groundtruth" / docx_path.name

        warning_context = (
            pytest.warns(UserWarning, match="Skipping external image reference")
            if docx_path.name == "docx_external_image.docx"
            else nullcontext()
        )
        with warning_context:
            conv_result: ConversionResult = converter.convert(docx_path)

        doc: DoclingDocument = conv_result.document

        assert doc, f"Failed to convert document from file {gt_path}"
        documents.append((gt_path, doc))

    return documents


def test_e2e_docx_conversions(documents):
    has_libreoffice = False
    try:
        cmd = get_libreoffice_cmd(raise_if_unavailable=True)
        if cmd is not None:
            has_libreoffice = True
    except Exception:
        pass

    for docx_path, doc in documents:
        if (
            not IS_CI
            and not has_libreoffice
            and docx_path.name
            in {"drawingml.docx", "textbox.docx", "test_emf_docx.docx"}
        ):
            print(f"Skipping {docx_path} because no Libreoffice is installed.")
            continue

        pred_md: str = doc.export_to_markdown(compact_tables=True)
        assert verify_export(pred_md, str(docx_path) + ".md", generate=GENERATE), (
            f"export to markdown failed on {docx_path}"
        )

        pred_itxt: str = doc._export_to_indented_text(
            max_text_len=70, explicit_tables=False
        )
        assert verify_export(
            pred_itxt, str(docx_path) + ".itxt", generate=GENERATE, fuzzy=True
        ), f"export to indented-text failed on {docx_path}"

        assert verify_document(
            doc, str(docx_path) + ".json", generate=GENERATE, fuzzy=True
        ), f"DoclingDocument verification failed on {docx_path}"

        if docx_path.name in {"word_tables.docx", "docx_rich_cells.docx"}:
            pred_html: str = doc.export_to_html()
            assert verify_export(
                pred_text=pred_html,
                gtfile=str(docx_path) + ".html",
                generate=GENERATE,
            ), f"export to html failed on {docx_path}"


def test_textbox_extraction(documents):
    name = "textbox.docx"
    doc = next(item[1] for item in documents if item[0].name == name)

    # Verify if a particular textbox content is extracted
    textbox_found = False
    for item in doc.texts:
        if item.text[:30] == """Suggested Reportable Symptoms:""":
            textbox_found = True
    assert textbox_found


def test_heading_levels(documents):
    name = "word_sample.docx"
    doc = next(item[1] for item in documents if item[0].name == name)

    found_lvl_1 = found_lvl_2 = False
    for item, _ in doc.iterate_items():
        if isinstance(item, SectionHeaderItem):
            if item.text == "Let\u2019s swim!":
                found_lvl_1 = True
                assert item.level == 1
            elif item.text == "Let\u2019s eat":
                found_lvl_2 = True
                assert item.level == 2
    assert found_lvl_1 and found_lvl_2


def test_text_after_image_anchors(documents):
    """Test to analyse whether text gets parsed after image anchors."""
    name = "word_image_anchors.docx"
    doc = next(item[1] for item in documents if item[0].name == name)
    texts = {item.text for item, _ in doc.iterate_items() if isinstance(item, TextItem)}
    # Runs keep their own whitespace, so the spaces the source puts between the two runs of a
    # paragraph stay on the left run.
    for expected in (
        "This is test 1   ",
        "0:08\nCorrect, he is not.",
        "This is test 2 ",
        "0:16\nYeah, exactly.",
    ):
        assert expected in texts


def test_text_with_drawingml_without_libreoffice(docx_paths, monkeypatch):
    """Test that text is extracted from paragraphs with DrawingML images even without LibreOffice."""
    monkeypatch.setattr(
        msword_backend_module, "get_docx_to_pdf_converter", lambda: None
    )

    # Use word_image_anchors.docx which contains images with text
    name = "word_image_anchors.docx"
    path = next(item for item in docx_paths if item.name == name)

    converter = get_converter()
    conv_result = converter.convert(path)
    doc = conv_result.document

    text_items = [item for item, _ in doc.iterate_items() if isinstance(item, TextItem)]
    assert len(text_items) > 0, (
        "Expected text items to be extracted even without LibreOffice"
    )

    all_text = " ".join(item.text for item in text_items)
    assert len(all_text) > 0, "Expected non-empty text content"

    assert "This is test 1" in all_text or "This is test 2" in all_text, (
        "Expected text from paragraphs with images to be extracted"
    )


CHART_DOCX = Path("./tests/data/docx/sources/drawingml.docx")

# The line chart embedded in drawingml.docx (word/charts/chart1.xml): categories
# down the first column, one column per series, header row of series names.
EXPECTED_CHART_GRID = [
    ["", "Series 1", "Series 2", "Series 3"],
    ["Category 1", "4.3", "2.4", "2"],
    ["Category 2", "2.5", "4.4", "2"],
    ["Category 3", "3.5", "1.8", "3"],
    ["Category 4", "4.5", "2.8", "5"],
]


def _has_libreoffice() -> bool:
    try:
        return get_libreoffice_cmd(raise_if_unavailable=True) is not None
    except Exception:
        return False


def _chart_converter(render_chart_images: bool) -> DocumentConverter:
    return DocumentConverter(
        allowed_formats=[InputFormat.DOCX],
        format_options={
            InputFormat.DOCX: WordFormatOption(
                backend_options=MsWordBackendOptions(
                    render_chart_images=render_chart_images
                )
            )
        },
    )


def _single_chart_picture(doc: DoclingDocument) -> PictureItem:
    charts = [
        item
        for item, _ in doc.iterate_items()
        if isinstance(item, PictureItem)
        and item.meta is not None
        and item.meta.classification is not None
    ]
    assert len(charts) == 1, f"expected exactly one classified chart, got {len(charts)}"
    return charts[0]


def _grid_from_table_data(table_data) -> list[list[str]]:
    grid = [[""] * table_data.num_cols for _ in range(table_data.num_rows)]
    for cell in table_data.table_cells:
        grid[cell.start_row_offset_idx][cell.start_col_offset_idx] = cell.text
    return grid


def test_chart_classification_and_data_without_libreoffice(monkeypatch):
    """A native Word chart is classified and its data reconstructed without LibreOffice.

    Chart parsing reads the inline cached data in word/charts/chartN.xml, so it
    must not depend on the LibreOffice image-rendering path being available.
    """
    monkeypatch.setattr(
        msword_backend_module, "get_docx_to_pdf_converter", lambda: None
    )

    doc = _chart_converter(render_chart_images=False).convert(CHART_DOCX).document
    chart = _single_chart_picture(doc)

    assert (
        chart.meta.classification.predictions[0].class_name
        == PictureClassificationLabel.LINE_CHART
    )
    # No image is produced on the LibreOffice-free path.
    assert chart.get_image(doc=doc) is None
    assert chart.meta.tabular_chart is not None
    assert _grid_from_table_data(chart.meta.tabular_chart.chart_data) == (
        EXPECTED_CHART_GRID
    )


@pytest.mark.skipif(
    not _has_libreoffice(), reason="LibreOffice is required to render chart images"
)
def test_chart_image_rendering():
    """render_chart_images=True attaches a rendered image while keeping the data."""
    doc = _chart_converter(render_chart_images=True).convert(CHART_DOCX).document
    chart = _single_chart_picture(doc)

    image = chart.get_image(doc=doc)
    assert image is not None, "expected a rendered chart image with render_chart_images"
    # The rendered size depends on the LibreOffice version; only assert it is a
    # plausible, non-degenerate raster rather than an exact size.
    assert image.width > 100 and image.height > 100

    # Rendering must not drop the reconstructed classification and data.
    assert (
        chart.meta.classification.predictions[0].class_name
        == PictureClassificationLabel.LINE_CHART
    )
    assert _grid_from_table_data(chart.meta.tabular_chart.chart_data) == (
        EXPECTED_CHART_GRID
    )


def test_chart_image_opt_out_keeps_no_image():
    """Charts stay image-free under default options (render_chart_images=False)."""
    doc = _chart_converter(render_chart_images=False).convert(CHART_DOCX).document
    chart = _single_chart_picture(doc)

    assert chart.get_image(doc=doc) is None
    assert chart.meta.tabular_chart is not None


def _docx_with_titled_chart_under_a_heading(title: str):
    """Build a copy of CHART_DOCX whose chart has a title and sits under a heading.

    The chart in drawingml.docx carries an empty ``c:title`` placeholder with no
    ``a:t`` runs, so no caption is produced, and it sits at the top level, where
    its parent is the body. Both are needed to observe the caption's parent: a
    title so that a caption exists at all, and a heading so that the expected
    parent is something other than the body.
    """
    import zipfile
    from io import BytesIO

    with zipfile.ZipFile(CHART_DOCX) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}

    chart = entries["word/charts/chart1.xml"].decode("utf-8")
    insert_at = chart.index("</a:p>", chart.index("<c:title>"))
    entries["word/charts/chart1.xml"] = (
        chart[:insert_at] + f"<a:r><a:t>{title}</a:t></a:r>" + chart[insert_at:]
    ).encode("utf-8")

    document = entries["word/document.xml"].decode("utf-8")
    drawing_at = document.index("<w:drawing>", document.index("<w:body>"))
    while "chart" not in document[drawing_at : drawing_at + 600]:
        drawing_at = document.index("<w:drawing>", drawing_at + 1)
    paragraph_at = max(
        m.start() for m in re.finditer(r"<w:p[ >]", document) if m.start() < drawing_at
    )
    heading = (
        '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr>'
        "<w:r><w:t>Revenue section</w:t></w:r></w:p>"
    )
    entries["word/document.xml"] = (
        document[:paragraph_at] + heading + document[paragraph_at:]
    ).encode("utf-8")

    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    buffer.seek(0)
    return buffer


def test_chart_caption_is_parented_to_the_chart_container():
    """A chart caption belongs to whatever holds the chart, not the body root.

    ``add_picture`` only records the caption in the picture's ``captions``
    list; it does not reparent it. Adding the caption without an explicit
    parent therefore left it as a child of ``body``, so a chart nested under a
    heading had its caption surface outside that heading.
    """
    title = "Quarterly Revenue"
    stream = DocumentStream(
        name="chart_with_title.docx",
        stream=_docx_with_titled_chart_under_a_heading(title),
    )
    doc = _chart_converter(render_chart_images=False).convert(stream).document

    picture = _single_chart_picture(doc)
    caption = picture.captions[0].resolve(doc)

    assert caption.text == title
    assert picture.parent.cref != "#/body", (
        "fixture should nest the chart under a heading"
    )
    assert caption.parent.cref == picture.parent.cref, (
        f"caption is parented to {caption.parent.cref}, expected {picture.parent.cref}"
    )
    container = picture.parent.resolve(doc)
    assert caption.self_ref in [child.cref for child in container.children]
    assert caption.self_ref not in [child.cref for child in doc.body.children]


def _docx_with_chart_xml(rewrite) -> BytesIO:
    """Build a copy of CHART_DOCX whose chart part is changed by ``rewrite``."""
    with zipfile.ZipFile(CHART_DOCX) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    chart = entries["word/charts/chart1.xml"].decode("utf-8")
    entries["word/charts/chart1.xml"] = rewrite(chart).encode("utf-8")
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    buffer.seek(0)
    return buffer


def _declare_huge_point_count(chart: str) -> str:
    return re.sub(r'<c:ptCount val="\d+"/>', f'<c:ptCount val="{10**11}"/>', chart)


@pytest.mark.parametrize("literal", [False, True], ids=["cached", "literal"])
def test_chart_text_keeps_numeric_spelling(literal: bool):
    """Text categories, series names and linked titles keep their exact spelling."""
    # On main "1.10" became "1.1" (two categories with one label), "007" became "7".
    categories = ["1.1", "1.10", "007", "02134"]
    names = ["001", "002", "2.50"]

    def rewrite(chart_xml: str) -> str:
        root = etree.fromstring(chart_xml.encode("utf-8"))
        ns = {"c": root.nsmap["c"]}
        c = f"{{{ns['c']}}}"
        for series, name in zip(root.findall(".//c:ser", ns), names):
            tx = series.find("c:tx", ns)
            if literal:
                tx.clear()
                etree.SubElement(tx, f"{c}v").text = name
            else:
                tx.find(".//c:v", ns).text = name
            cat = series.find("c:cat", ns)
            cache = cat.find("c:strRef/c:strCache", ns)
            for point, label in zip(cache.findall("c:pt/c:v", ns), categories):
                point.text = label
            if literal:
                cat.remove(cat.find("c:strRef", ns))
                cache.tag = f"{c}strLit"
                cat.append(cache)
        title = root.find("c:chart/c:title", ns)
        title.clear()
        title.append(
            etree.fromstring(
                f'<c:tx xmlns:c="{ns["c"]}"><c:strRef><c:f>Sheet1!$A$1</c:f>'
                '<c:strCache><c:ptCount val="1"/><c:pt idx="0"><c:v>2025.10</c:v>'
                "</c:pt></c:strCache></c:strRef></c:tx>"
            )
        )
        return etree.tostring(root, encoding="unicode")

    stream = DocumentStream(name="chart.docx", stream=_docx_with_chart_xml(rewrite))
    doc = _chart_converter(render_chart_images=False).convert(stream).document
    chart = _single_chart_picture(doc)

    assert chart.caption_text(doc) == "2025.10"
    # Numeric values are still normalized ("4.3", "2").
    assert _grid_from_table_data(chart.meta.tabular_chart.chart_data) == [
        ["", *names],
        *[[label, *row[1:]] for label, row in zip(categories, EXPECTED_CHART_GRID[1:])],
    ]


def _add_point_at_huge_index(chart: str) -> str:
    far_point = f'<c:pt idx="{10**9}"><c:v>9</c:v></c:pt>'
    return chart.replace('<c:ptCount val="4"/>', '<c:ptCount val="4"/>' + far_point, 1)


@pytest.mark.parametrize(
    "rewrite", [_declare_huge_point_count, _add_point_at_huge_index]
)
def test_chart_table_is_sized_by_the_cached_points(rewrite):
    """The chart table follows the cached points, not the declared indexes.

    Before, a list entry was made for each index up to ``c:ptCount`` or the
    highest ``c:pt@idx``, so a small chart part could use gigabytes of memory.
    Now a large point count adds no rows, and a point at an index past the
    table size limit is dropped.
    """
    stream = DocumentStream(name="chart.docx", stream=_docx_with_chart_xml(rewrite))
    doc = _chart_converter(render_chart_images=False).convert(stream).document

    chart = _single_chart_picture(doc)

    assert chart.meta.tabular_chart is not None
    assert (
        _grid_from_table_data(chart.meta.tabular_chart.chart_data)
        == EXPECTED_CHART_GRID
    )


def test_is_rich_table_cell(docx_paths):
    """Test the function is_rich_table_cell."""

    name = "docx_rich_cells.docx"
    path = next(item for item in docx_paths if item.name == name)

    in_doc = InputDocument(
        path_or_stream=path,
        format=InputFormat.DOCX,
        backend=MsWordDocumentBackend,
        filename=name,
    )
    backend = MsWordDocumentBackend(
        in_doc=in_doc,
        path_or_stream=path,
    )

    gt_cells: list[bool] = [
        *[False, False, True, True, True, True, True, False],  # Table with rich cells
        *[False, False, False, True, True, True],  # Table with nested table
        *[False, False, False, True, True, False],  # Table with pictures
        *[True, True],  # Lists with same numId
        *[True, True],  # Lists with different numIds
        *[True, True, True, True],  # Multiple columns with lists
        *[True, False],  # Mixed content
    ]
    gt_it = iter(gt_cells)

    for idx_t, table in enumerate(backend.docx_obj.tables):
        for idx_r, row in enumerate(table.rows):
            for idx_c, cell in enumerate(row.cells):
                assert next(gt_it) == backend._is_rich_table_cell(cell), (
                    f"Wrong cell type in table {idx_t}, row {idx_r}, col {idx_c} "
                    f"with text: {cell.text}"
                )


def test_add_header_footer(documents):
    """Test the funciton _add_header_footer."""

    name = "unit_test_formatting.docx"
    doc = next(item[1] for item in documents if item[0].name == name)

    headers: list[GroupItem] = []
    footers: list[GroupItem] = []
    for group in doc.groups:
        if not isinstance(group, GroupItem):
            continue
        if group.name == "page header":
            headers.append(group)
        elif group.name == "page footer":
            footers.append(group)

    assert len(headers) == 2, "Expected 2 different headers"
    assert len(footers) == 2, "Expected 2 different footers"

    assert len(headers[0].children) == 1, "First page header should have 1 paragraph"
    assert len(headers[1].children) == 2, "Second page header should have 2 paragraphs"

    assert len(footers[0].children) == 1, "First page footer should have 1 paragraph"
    assert len(footers[1].children) == 4, (
        "Second page footer should have 3 paragraphs and 1 picture"
    )


def _header_footer_texts(doc: DoclingDocument) -> tuple[list[str], list[str]]:
    header_texts = [
        child_ref.resolve(doc).text
        for group in doc.groups
        if group.name == "page header"
        for child_ref in group.children
    ]
    footer_texts = [
        child_ref.resolve(doc).text
        for group in doc.groups
        if group.name == "page footer"
        for child_ref in group.children
    ]
    return header_texts, footer_texts


def test_add_header_footer_distinct_per_section(tmp_path):
    """A section's own (non-inherited) header/footer must not be dropped.

    Regression test: sections after the first used to be skipped entirely unless
    they enabled different_first_page_header_footer, silently discarding that
    section's own distinct header/footer content.
    """
    from docx import Document
    from docx.enum.section import WD_SECTION

    docx_path = tmp_path / "distinct_section_headers.docx"
    d = Document()
    d.sections[0].header.paragraphs[0].text = "SECTION-0 HEADER"
    d.sections[0].footer.paragraphs[0].text = "SECTION-0 FOOTER"

    d.add_paragraph("body text")
    d.add_section(WD_SECTION.NEW_PAGE)
    s1 = d.sections[1]
    s1.header.is_linked_to_previous = False
    s1.footer.is_linked_to_previous = False
    s1.header.paragraphs[0].text = "SECTION-1 HEADER"
    s1.footer.paragraphs[0].text = "SECTION-1 FOOTER"

    d.save(docx_path)

    conv_result = get_converter().convert(docx_path)
    header_texts, footer_texts = _header_footer_texts(conv_result.document)

    assert "SECTION-0 HEADER" in header_texts
    assert "SECTION-1 HEADER" in header_texts, (
        "section 1's own distinct header was dropped"
    )
    assert "SECTION-0 FOOTER" in footer_texts
    assert "SECTION-1 FOOTER" in footer_texts, (
        "section 1's own distinct footer was dropped"
    )


def test_add_header_footer_first_page_and_regular(documents):
    """The regular header/footer (pages after the first) must survive alongside
    the first-page one.

    Regression test: whenever different_first_page_header_footer was set, only the
    first-page header/footer used to be parsed and the regular header/footer used
    on every other page was dropped entirely. Fixture: docx_page_header_footer_first_page.docx
    (named with "page_header_footer", not bare "header", since unit_test_headers.docx
    is actually about paragraph Heading styles rather than page headers).
    """
    name = "docx_page_header_footer_first_page.docx"
    doc = next(item[1] for item in documents if item[0].name == name)
    header_texts, footer_texts = _header_footer_texts(doc)

    assert "FIRST PAGE HEADER (page 1 only)" in header_texts
    assert "REGULAR HEADER (page 2 onward)" in header_texts, (
        "regular header (pages after the first) was dropped when "
        "different_first_page_header_footer is set"
    )
    assert "FIRST PAGE FOOTER (page 1 only)" in footer_texts
    assert "REGULAR FOOTER (page 2 onward)" in footer_texts, (
        "regular footer (pages after the first) was dropped when "
        "different_first_page_header_footer is set"
    )


def test_add_header_footer_even_pages(tmp_path):
    """Even-page headers/footers are extracted when evenAndOddHeaders is enabled.

    Regression test: only the default (odd page) header/footer was visited, so the
    text of the even-page header/footer was silently dropped. When the setting is
    off, the even parts are unused by Word and must not be emitted.
    """
    from docx import Document

    def _build(path, even_and_odd: bool):
        d = Document()
        d.settings.odd_and_even_pages_header_footer = even_and_odd
        s = d.sections[0]
        s.header.paragraphs[0].text = "HEADER_DEFAULT_ODD"
        s.footer.paragraphs[0].text = "FOOTER_DEFAULT_ODD"
        s.even_page_header.paragraphs[0].text = "HEADER_EVEN"
        s.even_page_footer.paragraphs[0].text = "FOOTER_EVEN"
        d.add_paragraph("Body paragraph")
        d.save(path)

    enabled = tmp_path / "even_headers_enabled.docx"
    _build(enabled, True)
    header_texts, footer_texts = _header_footer_texts(
        get_converter().convert(enabled).document
    )
    assert "HEADER_DEFAULT_ODD" in header_texts
    assert "HEADER_EVEN" in header_texts, "even-page header was dropped"
    assert "FOOTER_DEFAULT_ODD" in footer_texts
    assert "FOOTER_EVEN" in footer_texts, "even-page footer was dropped"

    disabled = tmp_path / "even_headers_disabled.docx"
    _build(disabled, False)
    header_texts, footer_texts = _header_footer_texts(
        get_converter().convert(disabled).document
    )
    assert header_texts == ["HEADER_DEFAULT_ODD"]
    assert footer_texts == ["FOOTER_DEFAULT_ODD"]


def test_handle_pictures(documents):
    """Test the function _handle_pictures."""

    name = "docx_grouped_images.docx"
    doc = next(item[1] for item in documents if item[0].name == name)

    assert len(doc.pictures) == 6
    assert isinstance(doc.pictures[0].parent.resolve(doc), GroupItem)
    assert doc.pictures[0].parent == doc.pictures[1].parent
    assert isinstance(doc.pictures[2].parent.resolve(doc), GroupItem)
    assert doc.pictures[2].parent == doc.pictures[3].parent
    assert isinstance(doc.pictures[4].parent.resolve(doc), SectionHeaderItem)
    assert doc.pictures[4].parent == doc.pictures[5].parent


def test_comments_extraction(documents):
    """Test the function _add_comments for extracting Word document comments."""

    name = "docx_comments.docx"
    doc = next(item[1] for item in documents if item[0].name == name)

    # Find comment groups
    comment_groups: list[GroupItem] = []
    for group in doc.groups:
        if not isinstance(group, GroupItem):
            continue
        if group.name.startswith("comment-"):
            comment_groups.append(group)

    assert len(comment_groups) == 3, "Expected 3 comments in the document"

    # Collect all comment text content
    comment_texts = []
    for text_item in doc.texts:
        if hasattr(text_item, "content_layer") and text_item.content_layer == "notes":
            comment_texts.append(text_item.text)

    # Check that author info is included with the expected format
    assert any("author: John Reviewer (JR)" in text for text in comment_texts)
    assert any("author: Jane Editor (JE)" in text for text in comment_texts)

    # Check that comment text is included
    assert any("sample reviewer comment" in text for text in comment_texts)
    assert any(
        "Another comment by a different reviewer" in text for text in comment_texts
    )

    # Check content layer is NOTES
    assert all(group.content_layer == "notes" for group in comment_groups)


@pytest.mark.parametrize(
    "style_label,expected_label,expected_level",
    [
        ("Heading 1", "Heading", 1),
        ("Heading 2", "Heading", 2),
        ("Heading 9", "Heading", 9),
        ("Heading 0", "Heading", 1),  # Custom style - level 0 should be clamped to 1
        ("Heading 111", "Heading", 9),  # Above schema max; clamp to OOXML heading 9
        ("1 Heading", "Heading", 1),  # Number before text
        ("0 Heading", "Heading", 1),  # Zero before text should be clamped to 1
        ("Normal", "Normal", None),  # Non-heading style
        ("Title", "Title", None),  # Non-heading style
        ("CustomStyle", "CustomStyle", None),  # Non-heading style
    ],
)
def test_get_heading_and_level(docx_paths, style_label, expected_label, expected_level):
    """Test _get_heading_and_level handles edge cases like 'Heading 0' correctly."""
    # Create a backend instance using any existing docx file
    docx_path = docx_paths[0]
    in_doc = InputDocument(
        path_or_stream=docx_path,
        format=InputFormat.DOCX,
        backend=MsWordDocumentBackend,
    )
    backend = in_doc._backend

    label, level = backend._get_heading_and_level(style_label)
    assert label == expected_label, (
        f"Expected label '{expected_label}' for '{style_label}', got '{label}'"
    )
    assert level == expected_level, (
        f"Expected level {expected_level} for '{style_label}', got {level}"
    )


def test_heading_style_above_schema_max_converts(tmp_path):
    """A Heading 111 style converts at heading level 9 instead of aborting."""
    document = Document()
    document.styles.add_style("Heading 111", WD_STYLE_TYPE.PARAGRAPH)
    document.add_paragraph("Deep heading", style="Heading 111")
    path = tmp_path / "heading-111.docx"
    document.save(str(path))

    result = DocumentConverter(allowed_formats=[InputFormat.DOCX]).convert(path)
    exported = result.document.export_to_markdown()
    assert "Deep heading" in exported
    headers = [
        item for item in result.document.texts if isinstance(item, SectionHeaderItem)
    ]
    assert len(headers) == 1
    assert headers[0].level == 9
    assert headers[0].text == "Deep heading"


def test_get_outline_level_from_style():
    """Test that _get_outline_level_from_style correctly extracts outlineLvl.

    OOXML outlineLvl is 0-indexed, so the method must return outlineLvl + 1.
    """
    docx_path = Path("./tests/data/docx/sources/word_sample.docx")
    in_doc = InputDocument(
        path_or_stream=docx_path,
        format=InputFormat.DOCX,
        backend=MsWordDocumentBackend,
    )
    backend = in_doc._backend
    paragraphs = Document(docx_path).paragraphs

    h1 = paragraphs[5]
    assert h1.style.name == "Heading 1"
    assert h1.text == "Let\u2019s swim!"
    # outlineLvl=0 → level 1
    assert backend._get_outline_level_from_style(h1.style) == 1

    h2 = paragraphs[15]
    assert h2.style.name == "Heading 2"
    assert h2.text == "Let\u2019s eat"
    # outlineLvl=1 → level 2
    assert backend._get_outline_level_from_style(h2.style) == 2

    non_heading = paragraphs[0]
    assert non_heading.style.name == "Subtitle"
    assert non_heading.text == "Summer activities"
    assert backend._get_outline_level_from_style(non_heading.style) is None


def test_external_image_references():
    """Test that .docx files with external image references convert without crashing."""
    docx_path = Path("./tests/data/docx/sources/docx_external_image.docx")
    assert docx_path.exists(), f"Test file not found: {docx_path}"

    with pytest.warns(UserWarning, match="Skipping external image reference"):
        conv_result = get_converter().convert(docx_path)

    # Text content should still be extracted even though the external image is skipped
    md = conv_result.document.export_to_markdown()
    assert "Test Document with External Image" in md
    assert "text before the image" in md
    assert "after the external image" in md


def test_transitional_docx_skips_strict_normalization(monkeypatch):
    """Transitional files must take the cheap fast path (no full normalization)."""
    import zipfile
    from io import BytesIO

    def _boom(archive):  # pragma: no cover - only runs on regression
        raise AssertionError("Transitional file must not be normalized")

    monkeypatch.setattr(msword_backend_module, "_normalize_strict_ooxml", _boom)

    transitional_path = Path("./tests/data/docx/sources/Transitional.docx")

    with zipfile.ZipFile(transitional_path) as archive:
        assert msword_backend_module._is_strict_ooxml(archive) is False

    # Both the Path and the in-memory stream load paths must stay on the fast path.
    assert MsWordDocumentBackend.load_msword_file(transitional_path, "hash") is not None
    stream = BytesIO(transitional_path.read_bytes())
    assert MsWordDocumentBackend.load_msword_file(stream, "hash") is not None


def test_strict_ooxml_detection_reads_root_rels():
    """Strict is detected from the root relationships part, else treated as plain."""
    import zipfile

    with zipfile.ZipFile(Path("./tests/data/docx/sources/Strict.docx")) as archive:
        assert msword_backend_module._is_strict_ooxml(archive) is True

    # A package without a root relationships part is not classified as Strict.
    empty = _make_strict_zip({}, include_root_rels=False)
    with zipfile.ZipFile(empty) as archive:
        assert msword_backend_module._is_strict_ooxml(archive) is False


@pytest.mark.parametrize(
    ("strict_ns", "expected"),
    [
        (
            "http://purl.oclc.org/ooxml/wordprocessingml/main",
            "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
        ),
        # Override table entry (irregular Strict -> Transitional mapping).
        (
            "http://purl.oclc.org/ooxml/officeDocument/relationships/customXml",
            "http://schemas.openxmlformats.org/officeDocument/2006/customXml",
        ),
        # Single-segment namespace: no path tail after the first segment.
        (
            "http://purl.oclc.org/ooxml/sharedTypes",
            "http://schemas.openxmlformats.org/sharedTypes/2006",
        ),
        # camelCase property namespace hyphenated in Transitional.
        (
            "http://purl.oclc.org/ooxml/extendedProperties",
            "http://schemas.openxmlformats.org/extended-properties/2006",
        ),
    ],
)
def test_strict_ns_to_transitional_mapping(strict_ns, expected):
    """The Strict->Transitional namespace mapping covers regular and irregular forms."""
    assert msword_backend_module._strict_ns_to_transitional(strict_ns) == expected


def _make_strict_zip(extra_members: dict[str, bytes], include_root_rels: bool = True):
    """Build a minimal in-memory package that classifies as Strict OOXML."""
    import zipfile
    from io import BytesIO

    root_rels = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        b'<Relationship Id="rId1" '
        b'Type="http://purl.oclc.org/ooxml/officeDocument/relationships/officeDocument" '
        b'Target="word/document.xml"/></Relationships>'
    )
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        if include_root_rels:
            archive.writestr("_rels/.rels", root_rels)
        for name, content in extra_members.items():
            archive.writestr(name, content)
    buffer.seek(0)
    return buffer


@pytest.mark.parametrize("evil_name", ["../evil.xml", "/etc/passwd", "..\\evil.xml"])
def test_strict_ooxml_rejects_zip_slip(evil_name):
    """A Strict package with a traversal or absolute member name is rejected."""
    import zipfile

    from docling.exceptions import SecurityError

    buffer = _make_strict_zip({evil_name: b"<x/>"})
    with zipfile.ZipFile(buffer) as archive:
        assert msword_backend_module._is_strict_ooxml(archive) is True
        with pytest.raises(SecurityError, match="ZIP slip"):
            msword_backend_module._normalize_strict_ooxml(
                archive, msword_backend_module._DEFAULT_ARCHIVE_LIMITS
            )


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        (ArchiveLimits(4096, 1024, 10), "max_total_bytes"),
        (ArchiveLimits(1024, 1 << 20, 10), "max_file_bytes"),
    ],
)
def test_strict_ooxml_rejects_oversized_package(limits, message):
    """A Strict package exceeding the per-member or total budget is rejected."""
    import zipfile

    buffer = _make_strict_zip({"word/document.xml": b"A" * 4096})
    with zipfile.ZipFile(buffer) as archive:
        with pytest.raises(ArchiveLimitError, match=message):
            msword_backend_module._normalize_strict_ooxml(archive, limits)


def test_load_msword_file_propagates_security_error():
    """A malicious Strict stream surfaces SecurityError instead of a load error."""
    from docling.exceptions import SecurityError

    buffer = _make_strict_zip({"../evil.xml": b"<x/>"})
    with pytest.raises(SecurityError, match="ZIP slip"):
        MsWordDocumentBackend.load_msword_file(buffer, "hash")


def test_inline_sdt_references(tmp_path):
    """Test that inline SDT citation blocks are preserved in DOCX paragraphs."""

    def _append_citation(paragraph, text: str):
        sdt = OxmlElement("w:sdt")
        sdt_pr = OxmlElement("w:sdtPr")
        tag = OxmlElement("w:tag")
        tag.set(qn("w:val"), "MENDELEY_CITATION_v3_test")
        sdt_pr.append(tag)

        sdt_content = OxmlElement("w:sdtContent")
        run = OxmlElement("w:r")
        run_text = OxmlElement("w:t")
        run_text.text = text
        run.append(run_text)
        sdt_content.append(run)

        sdt.append(sdt_pr)
        sdt.append(sdt_content)
        paragraph._p.append(sdt)

    docx_path = tmp_path / "inline_sdt_reference.docx"
    doc = Document()

    first_paragraph = doc.add_paragraph()
    first_paragraph.add_run("Impact ")
    _append_citation(first_paragraph, "(Hagman G 1984)")
    first_paragraph.add_run(". After.")

    second_paragraph = doc.add_paragraph()
    _append_citation(second_paragraph, "(Standalone citation)")

    doc.save(docx_path)

    conv_result = get_converter().convert(docx_path)
    markdown = conv_result.document.export_to_markdown()

    assert "Impact (Hagman G 1984). After." in markdown
    assert "(Standalone citation)" in markdown


def test_block_sdt_tables_are_extracted():
    """Test tables wrapped in block-level SDT content controls."""
    docx_path = Path("./tests/data/docx/sources/docx_rich_tables_01.docx")

    conv_result = get_converter().convert(docx_path)
    doc = conv_result.document

    assert len(doc.tables) == 2
    for table in doc.tables:
        assert table.data.num_rows == 24
        assert table.data.num_cols == 3
        assert [cell.text for cell in table.data.table_cells[:3]] == [
            "Feature",
            "Action Needed",
            "Comment/Links",
        ]

    body_items = [child.resolve(doc) for child in doc.body.children]
    phase_1_idx = next(
        idx
        for idx, item in enumerate(body_items)
        if getattr(item, "text", None) == "Phase 1"
    )
    phase_2_idx = next(
        idx
        for idx, item in enumerate(body_items)
        if getattr(item, "text", None) == "Phase 2"
    )
    table_idxs = [
        idx for idx, item in enumerate(body_items) if isinstance(item, TableItem)
    ]

    assert phase_1_idx < table_idxs[0] < phase_2_idx
    assert phase_2_idx < table_idxs[1]


def test_table_cell_keeps_text_of_wrapped_runs(tmp_path):
    """A table cell keeps the text of runs nested in inline wrappers.

    The wrappers are content controls, simple fields, smart tags and tracked
    insertions. Deleted text stays out, and each paragraph is one line.
    """
    w = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    wrapped_runs = {
        "Name": (
            f"<w:sdt {w}><w:sdtPr/><w:sdtContent>"
            "<w:r><w:t>Jane Doe</w:t></w:r></w:sdtContent></w:sdt>"
        ),
        "Customer": (
            f'<w:fldSimple {w} w:instr=" MERGEFIELD Customer ">'
            "<w:r><w:t>ACME Corp</w:t></w:r></w:fldSimple>"
        ),
        "City": (
            f'<w:smartTag {w} w:uri="urn:schemas-microsoft-com:office:smarttags" '
            'w:element="City"><w:r><w:t>Paris</w:t></w:r></w:smartTag>'
        ),
        "Amount": (
            f'<w:ins {w} w:id="1" w:author="Reviewer">'
            "<w:r><w:t>1200</w:t></w:r></w:ins>"
        ),
        "Removed": (
            f'<w:del {w} w:id="2" w:author="Reviewer">'
            "<w:r><w:delText>Old value</w:delText></w:r></w:del>"
        ),
    }

    document = Document()
    table = document.add_table(rows=len(wrapped_runs) + 1, cols=2)
    for row_idx, (label, wrapped_run) in enumerate(wrapped_runs.items()):
        table.cell(row_idx, 0).text = label
        table.cell(row_idx, 1).paragraphs[0]._p.append(etree.fromstring(wrapped_run))

    last_row = len(wrapped_runs)
    table.cell(last_row, 0).text = "Two paragraphs"
    table.cell(last_row, 1).paragraphs[0].add_run("First")
    table.cell(last_row, 1).add_paragraph()._p.append(
        etree.fromstring(wrapped_runs["Name"])
    )

    doc = _convert_built(document, tmp_path)

    assert [cell.text for cell in doc.tables[0].data.table_cells] == [
        "Name",
        "Jane Doe",
        "Customer",
        "ACME Corp",
        "City",
        "Paris",
        "Amount",
        "1200",
        "Removed",
        "",
        "Two paragraphs",
        "First\nJane Doe",
    ]


def test_table_cell_text_reads_symbols_like_a_paragraph(tmp_path):
    """A table cell reads ``w:sym`` and Symbol font text like a body paragraph."""
    document = Document()
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 1).text = "sym"
    table.cell(1, 1).text = "font"
    sym_paragraph = table.cell(0, 0).paragraphs[0]
    sym_paragraph.add_run("20")
    _append_sym(sym_paragraph, "Symbol", "F0B0")
    table.cell(1, 0).paragraphs[0].add_run("a").font.name = "Symbol"
    document.add_paragraph("20")
    _append_sym(document.paragraphs[-1], "Symbol", "F0B0")

    doc = _convert_built(document, tmp_path)

    cells = [cell.text for cell in doc.tables[0].data.table_cells]
    assert cells[0::2] == ["20\N{DEGREE SIGN}", "\N{GREEK SMALL LETTER ALPHA}"]
    assert doc.texts[0].text == "20\N{DEGREE SIGN}"


def _table_with_grid_before(
    tmp_path,
    *,
    rows,
    cols,
    texts,
    late_row,
    grid_before,
    merge=None,
    filename="grid_before.docx",
):
    """Build a docx table where ``late_row`` starts ``grid_before`` columns late.

    ``texts`` maps ``(row, col)`` grid positions to strings; ``merge`` optionally
    vertically merges ``((r0, c), (r1, c))`` before the leading cells of
    ``late_row`` are dropped to realize the ``w:gridBefore``.
    """

    doc = Document()
    table = doc.add_table(rows=rows, cols=cols)
    table.style = "Table Grid"
    for (r, c), txt in texts.items():
        table.cell(r, c).text = txt
    if merge is not None:
        (r0, c0), (r1, c1) = merge
        table.cell(r0, c0).merge(table.cell(r1, c1))

    tr = table.rows[late_row]._tr
    tr.get_or_add_trPr().append(
        tr.makeelement(qn("w:gridBefore"), {qn("w:val"): str(grid_before)})
    )
    for tc in tr.findall(qn("w:tc"))[:grid_before]:  # drop leading cells
        tr.remove(tc)

    docx_path = tmp_path / filename
    doc.save(docx_path)
    return docx_path


def _convert(docx_path):
    in_doc = InputDocument(
        path_or_stream=docx_path,
        format=InputFormat.DOCX,
        backend=MsWordDocumentBackend,
    )
    return in_doc._backend.convert()


def test_table_row_with_grid_before_is_preserved(tmp_path):
    """A row starting late via ``w:gridBefore`` keeps its cells at the right column.

    The late-starting cell belongs one column to the right, not one row down.
    """
    # 2x2; row 1 starts late (gridBefore=1). Its only remaining cell is B2:
    #   grid col:   0    1
    #   row 0:    [A1] [B1]
    #   row 1:     .   [B2]
    docx_path = _table_with_grid_before(
        tmp_path,
        rows=2,
        cols=2,
        texts={(0, 0): "A1", (0, 1): "B1", (1, 1): "B2"},
        late_row=1,
        grid_before=1,
    )
    doc = _convert(docx_path)

    assert len(doc.tables) == 1
    by_text = {c.text: c for c in doc.tables[0].data.table_cells}

    assert {"A1", "B1", "B2"}.issubset(by_text)
    b1, b2 = by_text["B1"], by_text["B2"]
    assert (b1.start_row_offset_idx, b1.start_col_offset_idx) == (0, 1)
    assert (b2.start_row_offset_idx, b2.start_col_offset_idx) == (1, 1)
    assert b1.column_header and not b2.column_header


@pytest.mark.parametrize("declared_cols", [0, 1, 2], ids=["missing", "one", "two"])
def test_table_with_incomplete_grid(tmp_path: Path, declared_cols: int) -> None:
    source = Document()
    table = source.add_table(rows=1, cols=3)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "Merged"
    table.cell(0, 2).text = "Last"

    grid = table._tbl.tblGrid
    if declared_cols == 0:
        table._tbl.remove(grid)
    else:
        for column in list(grid)[declared_cols:]:
            grid.remove(column)

    path = tmp_path / "incomplete-grid.docx"
    source.save(path)
    doc = _convert(path)

    assert len(doc.tables) == 1
    data = doc.tables[0].data
    assert (data.num_rows, data.num_cols) == (1, 3)
    assert [
        (cell.text, cell.start_col_offset_idx, cell.end_col_offset_idx)
        for cell in data.table_cells
    ] == [("Merged", 0, 2), ("Last", 2, 3)]


def test_table_with_short_grid_and_omitted_trailing_cells(tmp_path: Path) -> None:
    source = Document()
    table = source.add_table(rows=2, cols=3)
    table.cell(0, 0).text = "A1"
    table.cell(1, 0).text = "A2"
    for row in table.rows:
        tr = row._tr
        grid_after = OxmlElement("w:gridAfter")
        grid_after.set(qn("w:val"), "2")
        tr.get_or_add_trPr().append(grid_after)
        for cell in tr.tc_lst[1:]:
            tr.remove(cell)

    grid = table._tbl.tblGrid
    grid.remove(grid[-1])
    path = tmp_path / "short-grid-with-grid-after.docx"
    source.save(path)

    doc = _convert(path)
    assert len(doc.tables) == 1
    data = doc.tables[0].data
    assert (data.num_rows, data.num_cols) == (2, 3)
    assert [
        (cell.text, cell.start_row_offset_idx, cell.start_col_offset_idx)
        for cell in data.table_cells
    ] == [("A1", 0, 0), ("A2", 1, 0)]


def test_vertical_merge_survives_grid_before_row(tmp_path):
    """A vertical merge keeps its row span across a row that starts late.

    The merged cell's continuation sits at the same grid column even though the
    row below it holds fewer cells.
    """
    # 3 cols; grid col 2 is vertically merged across rows 0-1, row 1 starts late:
    #   grid col:   0    1    2
    #   row 0:    [P] [Q] [X]     X = top of a 2-row vertical merge
    #   row 1:     .   .  [X]     gridBefore=2; X continues the merge
    docx_path = _table_with_grid_before(
        tmp_path,
        rows=2,
        cols=3,
        texts={(0, 0): "P", (0, 1): "Q", (0, 2): "X", (1, 0): "a", (1, 1): "b"},
        late_row=1,
        grid_before=2,
        merge=((0, 2), (1, 2)),
        filename="vmerge_grid_before.docx",
    )
    doc = _convert(docx_path)

    cells = doc.tables[0].data.table_cells
    by_pos = {(c.start_row_offset_idx, c.start_col_offset_idx): c for c in cells}

    assert by_pos[(0, 0)].text == "P"
    assert by_pos[(0, 1)].text == "Q"

    merged = by_pos[(0, 2)]
    assert merged.text.startswith("X")
    assert merged.row_span == 2
    assert merged.end_row_offset_idx == 2


def _wrap_cell_in_content_control(table, row: int, col: int) -> None:
    """Move a ``docx.table.Table`` cell under ``w:sdt``/``w:sdtContent``.

    Word produces this shape for date pickers and for cells bound to document
    properties: the ``w:tc`` is no longer a direct child of the ``w:tr``.
    """
    tc = table.cell(row, col)._tc
    tr = tc.getparent()
    position = list(tr).index(tc)
    sdt = tr.makeelement(qn("w:sdt"), {})
    sdt_content = tr.makeelement(qn("w:sdtContent"), {})
    tr.remove(tc)
    sdt_content.append(tc)
    sdt.append(sdt_content)
    tr.insert(position, sdt)


def test_table_cells_inside_a_content_control_keep_their_grid_column(tmp_path):
    """A content-control cell must be parsed, and must not shift the row left.

    Only direct ``w:tc`` children of a ``w:tr`` used to be visited, so a cell
    Word had wrapped in a content control was dropped -- and because the grid
    column advances once per emitted cell, every later cell in the row moved
    into the vacated column and lined up under the wrong header.
    """

    converter = DocumentConverter(allowed_formats=[InputFormat.DOCX])
    header = ["Date", "Version", "Author", "Note"]
    row = ["1.2.2015", "1", "Acme s.r.o.", "Created"]

    def build(wrapped_columns: tuple[int, ...]) -> list[str]:
        doc = Document()
        table = doc.add_table(rows=2, cols=len(header))
        for col, value in enumerate(header):
            table.cell(0, col).text = value
        for col, value in enumerate(row):
            table.cell(1, col).text = value
        for col in wrapped_columns:
            _wrap_cell_in_content_control(table, 1, col)

        path = tmp_path / f"content_control_{'_'.join(map(str, wrapped_columns))}.docx"
        doc.save(str(path))

        data = converter.convert(path).document.tables[0].data
        grid = [""] * data.num_cols
        for cell in data.table_cells or []:
            if cell.start_row_offset_idx == 1:
                grid[cell.start_col_offset_idx] = cell.text or ""
        return grid

    assert build(()) == row
    # A single wrapped cell in the first column: previously dropped, shifting
    # the rest one column left.
    assert build((0,)) == row
    # Only a middle column wrapped: the grid-shift must be caught independently
    # of the first cell being wrapped.
    assert build((2,)) == row
    # Two wrapped cells in the same row, one of them not the first.
    assert build((0, 2)) == row


def _tc(text: str, vmerge: str | None = None) -> str:
    """Return the XML of a ``w:tc`` holding one paragraph with ``text``."""
    merge = f'<w:vMerge w:val="{vmerge}"/>' if vmerge else ""
    return (
        f'<w:tc><w:tcPr><w:tcW w:w="2000" w:type="dxa"/>{merge}</w:tcPr>'
        f'<w:p><w:r><w:t xml:space="preserve">{text}</w:t></w:r></w:p></w:tc>'
    )


def _convert_table_xml(tmp_path: Path, rows_xml: str, grid_cols: int = 2) -> TableData:
    """Convert a ``w:tbl`` built from ``rows_xml`` and return its table data.

    Args:
        tmp_path: Directory for the generated DOCX file.
        rows_xml: The children of ``w:tbl`` that follow ``w:tblGrid``.
        grid_cols: Number of ``w:gridCol`` entries to declare.

    Returns:
        The data of the first table in the converted document.
    """
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    grid = '<w:gridCol w:w="2000"/>' * grid_cols
    tbl = parse_xml(
        f'<w:tbl xmlns:w="{w_ns}">'
        '<w:tblPr><w:tblW w:w="0" w:type="auto"/></w:tblPr>'
        f"<w:tblGrid>{grid}</w:tblGrid>{rows_xml}</w:tbl>"
    )
    doc = Document()
    body = doc.element.body
    body.insert(len(body) - 1, tbl)
    path = tmp_path / "table.docx"
    doc.save(str(path))

    converter = DocumentConverter(allowed_formats=[InputFormat.DOCX])
    return converter.convert(path).document.tables[0].data


def test_table_rows_and_cells_wrapped_in_custom_xml_or_content_control(tmp_path):
    """Wrapped rows and cells are read at their grid position.

    Both ``w:customXml`` and ``w:sdt`` may wrap a row, and ``w:customXml`` may
    wrap a cell (``EG_ContentRowContent`` and ``EG_ContentCellContent``). Row
    order: a plain row, a ``w:customXml`` row, a ``w:sdt`` row, and a plain row
    whose second cell is inside ``w:customXml``.
    """
    data = _convert_table_xml(
        tmp_path,
        f"<w:tr>{_tc('A1')}{_tc('A2')}</w:tr>"
        f'<w:customXml w:element="Tagged"><w:tr>{_tc("B1")}{_tc("B2")}</w:tr></w:customXml>'
        f"<w:sdt><w:sdtPr/><w:sdtContent><w:tr>{_tc('C1')}{_tc('C2')}</w:tr></w:sdtContent></w:sdt>"
        f'<w:tr>{_tc("D1")}<w:customXml w:element="Tagged">{_tc("D2")}</w:customXml></w:tr>',
    )

    assert data.num_rows == 4
    assert data.num_cols == 2
    grid = [[""] * data.num_cols for _ in range(data.num_rows)]
    for cell in data.table_cells or []:
        grid[cell.start_row_offset_idx][cell.start_col_offset_idx] = cell.text or ""
    assert grid == [["A1", "A2"], ["B1", "B2"], ["C1", "C2"], ["D1", "D2"]]


def test_vertical_merge_continues_into_a_wrapped_row(tmp_path):
    """A ``vMerge="continue"`` cell inside a ``w:customXml`` row extends the merge.

    Row order: restart row, wrapped continuation row, plain row.
    """
    data = _convert_table_xml(
        tmp_path,
        f"<w:tr>{_tc('merged', 'restart')}{_tc('A2')}</w:tr>"
        '<w:customXml w:element="Tagged">'
        f"<w:tr>{_tc('', 'continue')}{_tc('B2')}</w:tr>"
        "</w:customXml>"
        f"<w:tr>{_tc('C1')}{_tc('C2')}</w:tr>",
    )

    assert data.num_rows == 3
    merged = next(c for c in data.table_cells if c.text == "merged")
    assert merged.row_span == 2
    assert merged.start_row_offset_idx == 0
    assert merged.end_row_offset_idx == 2
    texts = {c.text for c in data.table_cells}
    assert {"A2", "B2", "C1", "C2"} <= texts


def test_wrapped_row_wider_than_the_declared_grid_widens_the_table(tmp_path):
    """The column count includes a ``w:customXml`` row wider than ``w:tblGrid``.

    The grid declares one column and the plain row uses one, but the wrapped
    row has two cells.
    """
    data = _convert_table_xml(
        tmp_path,
        f"<w:tr>{_tc('A1')}</w:tr>"
        f'<w:customXml w:element="Tagged"><w:tr>{_tc("B1")}{_tc("B2")}</w:tr></w:customXml>',
        grid_cols=1,
    )

    assert (data.num_rows, data.num_cols) == (2, 2)
    positions = {
        c.text: (c.start_row_offset_idx, c.start_col_offset_idx)
        for c in data.table_cells
    }
    assert positions == {"A1": (0, 0), "B1": (1, 0), "B2": (1, 1)}


def test_single_cell_layout_table_wrapped_in_content_control(tmp_path):
    """A one-cell layout table whose only cell is content-control wrapped.

    A ``1x1`` table is treated as furniture and its cell is walked as body
    content. That shortcut used ``table.rows[0].cells[0]``, which walks only
    direct ``w:tc`` children, so when the lone cell is wrapped in a ``w:sdt``
    (the shape Word emits for cover-page and document-property controls) the
    row had no cells, ``cells[0]`` raised ``IndexError``, and the caller's
    ``except`` silently dropped the cell's content.
    """

    converter = DocumentConverter(allowed_formats=[InputFormat.DOCX])
    doc = Document()
    doc.add_paragraph("before")
    table = doc.add_table(rows=1, cols=1)
    table.cell(0, 0).text = "Cover value"
    _wrap_cell_in_content_control(table, 0, 0)
    doc.add_paragraph("after")

    path = tmp_path / "single_cell_content_control.docx"
    doc.save(str(path))

    texts = [
        item.text
        for item, _ in converter.convert(path).document.iterate_items()
        if isinstance(item, TextItem)
    ]
    assert "Cover value" in texts


def test_list_counter_and_enum_marker(docx_paths):
    """Test list counter increment, sub-level reset, marker building, and sequence reset."""
    docx_path = docx_paths[0]
    in_doc = InputDocument(
        path_or_stream=docx_path,
        format=InputFormat.DOCX,
        backend=MsWordDocumentBackend,
    )
    backend = in_doc._backend

    # Basic increment
    assert backend._get_list_counter(1, 0) == 1
    assert backend._get_list_counter(1, 0) == 2
    assert backend._get_list_counter(1, 1) == 1
    assert backend._get_list_counter(1, 1) == 2
    assert backend._get_list_counter(1, 1) == 3

    # Advancing parent level resets sub-levels
    backend._get_list_counter(1, 2)  # (1,2) = 1
    backend._get_list_counter(1, 0)  # (1,0) = 3, resets lvl 1 and 2
    assert backend.list_counters[(1, 1)] == 0
    assert backend.list_counters[(1, 2)] == 0
    assert backend._get_list_counter(1, 1) == 1  # restarts from 1

    # Hierarchical enum markers
    backend.list_counters[(1, 0)] = 2
    backend.list_counters[(1, 1)] = 3
    backend.list_counters[(1, 2)] = 1
    assert backend._build_enum_marker(1, 0) == "2."
    assert backend._build_enum_marker(1, 1) == "2.3."
    assert backend._build_enum_marker(1, 2) == "2.3.1."
    assert backend._build_enum_marker(99, 0) == "1."  # missing counter defaults to 1

    # Reset sequence for a specific numid
    backend._get_list_counter(2, 0)  # (2,0) = 1
    backend._reset_list_counters_for_new_sequence(1)
    assert backend.list_counters[(1, 0)] == 0
    assert backend.list_counters[(1, 1)] == 0
    assert backend.list_counters[(2, 0)] == 1  # unaffected


def test_numbered_heading_syncs_list_counter(docx_paths, monkeypatch):
    """Heading numbering should be available to custom numbering templates."""
    docx_path = docx_paths[0]
    in_doc = InputDocument(
        path_or_stream=docx_path,
        format=InputFormat.DOCX,
        backend=MsWordDocumentBackend,
    )
    backend = in_doc._backend

    doc = DoclingDocument(name="heading-counter-test")
    backend._add_heading(
        doc,
        curr_level=1,
        text="Chapter",
        is_numbered_style=True,
        numid=200,
        ilevel=0,
    )

    assert backend.numbered_headers[1] == 1
    assert backend.list_counters[(200, 0)] == 1

    backend._add_heading(
        doc,
        curr_level=1,
        text="Next chapter",
        is_numbered_style=True,
        numid=200,
        ilevel=0,
    )

    assert backend.numbered_headers[1] == 2
    assert backend.list_counters[(200, 0)] == 2

    # A table-title numbering template can refer to the chapter counter
    # through %1 while using level 6 for its own counter through %7.
    level = OxmlElement("w:lvl")
    level.set(qn("w:ilvl"), "6")

    num_fmt = OxmlElement("w:numFmt")
    num_fmt.set(qn("w:val"), "decimal")
    level.append(num_fmt)

    lvl_text = OxmlElement("w:lvlText")
    lvl_text.set(qn("w:val"), "Tabell %1.%7")
    level.append(lvl_text)

    unrelated_level = OxmlElement("w:lvl")
    unrelated_lvl_text = OxmlElement("w:lvlText")
    unrelated_lvl_text.set(qn("w:val"), "%8")
    unrelated_level.append(unrelated_lvl_text)

    monkeypatch.setattr(
        backend,
        "_get_level_element",
        lambda numid, ilvl: unrelated_level if ilvl == 7 else level,
    )

    backend._get_list_counter(200, 6)
    assert backend._build_enum_marker(200, 6) == "Tabell 2.1"

    # A new chapter should restart dependent caption counters while preserving
    # unrelated deeper counters sharing the same numId.
    backend.list_counters[(200, 7)] = 4
    backend._add_heading(
        doc,
        curr_level=1,
        text="Third chapter",
        is_numbered_style=True,
        numid=200,
        ilevel=0,
    )
    assert backend.list_counters[(200, 7)] == 4

    backend._get_list_counter(200, 6)
    assert backend._build_enum_marker(200, 6) == "Tabell 3.1"


def test_custom_caption_numbering_is_added_to_paragraph_text(docx_paths, monkeypatch):
    """Custom caption numbers should be paragraph text, not list markers."""
    in_doc = InputDocument(
        path_or_stream=docx_paths[0],
        format=InputFormat.DOCX,
        backend=MsWordDocumentBackend,
    )
    backend = in_doc._backend

    level = OxmlElement("w:lvl")
    lvl_text = OxmlElement("w:lvlText")
    lvl_text.set(qn("w:val"), "Tabell %1.%7")
    level.append(lvl_text)

    monkeypatch.setattr(backend, "_get_level_element", lambda numid, ilevel: level)
    monkeypatch.setattr(backend, "_get_list_counter", lambda numid, ilevel: 1)
    monkeypatch.setattr(
        backend, "_build_enum_marker", lambda numid, ilevel: "Tabell 14.1"
    )

    paragraph_elements = [("Saker som kan rettsmekles i tingrettene", None, None)]

    assert backend._apply_caption_numbering(
        paragraph_elements, numid=200, ilevel=6, p_style_id="Caption"
    )
    assert paragraph_elements[0][0] == (
        "Tabell 14.1 Saker som kan rettsmekles i tingrettene"
    )

    # The caller clears numid/ilevel after applying the caption marker.
    assert not backend._should_handle_as_list(None, None, "Caption")


def test_custom_numbering_format_markers(tmp_path):
    """Test that lvlText templates like 'Proposal %1:' produce correct markers.

    Word documents can define custom numbering formats in the lvlText element,
    e.g. 'Proposal %1:' or 'Observation %1:'. The marker should preserve the
    text prefix/suffix and substitute %N with the counter value for level N.
    """

    doc = Document()

    # Add numbering definitions with custom lvlText
    numbering_part = doc.part.numbering_part
    numbering = numbering_part.element

    # Create abstractNum with lvlText="Proposal %1:" at level 0
    abstract_num = OxmlElement("w:abstractNum")
    abstract_num.set(qn("w:abstractNumId"), "100")
    lvl = OxmlElement("w:lvl")
    lvl.set(qn("w:ilvl"), "0")
    start = OxmlElement("w:start")
    start.set(qn("w:val"), "1")
    lvl.append(start)
    numfmt = OxmlElement("w:numFmt")
    numfmt.set(qn("w:val"), "decimal")
    lvl.append(numfmt)
    lvltext = OxmlElement("w:lvlText")
    lvltext.set(qn("w:val"), "Proposal %1:")
    lvl.append(lvltext)
    abstract_num.append(lvl)
    numbering.append(abstract_num)

    # Create num referencing abstractNum 100
    num_elem = OxmlElement("w:num")
    num_elem.set(qn("w:numId"), "200")
    abstract_ref = OxmlElement("w:abstractNumId")
    abstract_ref.set(qn("w:val"), "100")
    num_elem.append(abstract_ref)
    numbering.append(num_elem)

    # Save and load through backend
    docx_path = tmp_path / "custom_numbering.docx"
    doc.save(str(docx_path))
    backend = InputDocument(
        path_or_stream=docx_path,
        format=InputFormat.DOCX,
        backend=MsWordDocumentBackend,
    )._backend

    # Simulate counter state and verify markers
    backend.list_counters[(200, 0)] = 1
    assert backend._build_enum_marker(200, 0) == "Proposal 1:"

    backend.list_counters[(200, 0)] = 3
    assert backend._build_enum_marker(200, 0) == "Proposal 3:"

    # Verify plain numeric markers still work (no text prefix)
    backend.list_counters[(1, 0)] = 5
    assert backend._build_enum_marker(1, 0) == "5."

    # Verify hierarchical markers still work
    backend.list_counters[(1, 0)] = 2
    backend.list_counters[(1, 1)] = 3
    assert backend._build_enum_marker(1, 1) == "2.3."


def test_handle_equations_in_text_returns_original_text_on_mismatch(
    backend, monkeypatch
):
    element = etree.Element("p")
    run = etree.SubElement(element, "r")
    text_elem = etree.SubElement(run, "t")
    text_elem.text = "alpha"
    etree.SubElement(element, "oMath")

    monkeypatch.setattr(msword_backend_module, "oMath2Latex", lambda _: "x")

    text, equations = backend._handle_equations_in_text(element=element, text="beta")

    assert text == "beta"
    assert equations == []


def test_handle_equations_in_text_skips_empty_substrings(backend, monkeypatch):
    equation = backend.equation_bookends.format(EQ="x")

    element = OxmlElement("w:p")
    empty_run = OxmlElement("w:r")
    empty_text = OxmlElement("w:t")
    empty_text.text = ""
    empty_run.append(empty_text)
    element.append(empty_run)
    etree.SubElement(element, qn("m:oMath"))
    tail_run = OxmlElement("w:r")
    tail_text = OxmlElement("w:t")
    tail_text.text = "tail"
    tail_run.append(tail_text)
    element.append(tail_run)

    monkeypatch.setattr(msword_backend_module, "oMath2Latex", lambda _: "x")

    text, equations = backend._handle_equations_in_text(element=element, text="tail")

    assert equations == [equation]
    assert text == f"{equation}tail"


def test_handle_text_elements_returns_empty_refs_when_text_is_none(
    backend, monkeypatch
):
    element = backend.docx_obj.paragraphs[0]._element

    monkeypatch.setattr(
        backend, "_handle_equations_in_text", lambda element, text: (None, [])
    )

    refs = backend._handle_text_elements(element, DoclingDocument(name="test"))

    assert refs == []


def test_handle_text_elements_heading_defaults_to_non_numbered_when_style_missing(
    backend, monkeypatch
):
    captured: dict[str, tuple[int, str, bool]] = {}

    class FakeParagraph:
        def __init__(self, element, docx_obj):
            self.text = "Heading text"
            self.style = SimpleNamespace()
            self._p = etree.Element("p")

    monkeypatch.setattr(msword_backend_module, "Paragraph", FakeParagraph)
    monkeypatch.setattr(backend, "_get_paragraph_elements", lambda paragraph: [])
    monkeypatch.setattr(
        backend, "_get_paragraph_text", lambda paragraph: paragraph.text
    )
    monkeypatch.setattr(
        backend, "_handle_equations_in_text", lambda element, text: (text, [])
    )
    monkeypatch.setattr(backend, "_get_comment_ids_for_element", lambda element: [])
    monkeypatch.setattr(
        backend, "_get_label_and_level", lambda paragraph: ("Heading", 1)
    )
    monkeypatch.setattr(backend, "_get_numId_and_ilvl", lambda paragraph: (None, None))

    def fake_add_heading(
        doc, level, text, is_numbered_style, numid=None, ilevel=None, equations=None
    ):
        captured["heading"] = (level, text, is_numbered_style)
        return []

    monkeypatch.setattr(backend, "_add_heading", fake_add_heading)

    refs = backend._handle_text_elements(object(), DoclingDocument(name="test"))

    assert refs == []
    assert captured["heading"] == (1, "Heading text", False)


def test_handle_text_elements_inline_equations_stop_when_text_is_consumed(
    backend, monkeypatch
):
    equation_one = backend.equation_bookends.format(EQ="a")
    equation_two = backend.equation_bookends.format(EQ="b")

    class FakeParagraph:
        def __init__(self, element, docx_obj):
            self.text = "inline eq"
            self.style = SimpleNamespace()
            self._p = etree.Element("p")

    monkeypatch.setattr(msword_backend_module, "Paragraph", FakeParagraph)
    monkeypatch.setattr(backend, "_get_paragraph_elements", lambda paragraph: [])
    monkeypatch.setattr(
        backend,
        "_handle_equations_in_text",
        lambda element, text: (equation_one, [equation_one, equation_two]),
    )
    monkeypatch.setattr(backend, "_get_comment_ids_for_element", lambda element: [])
    monkeypatch.setattr(
        backend, "_get_label_and_level", lambda paragraph: ("Normal", None)
    )
    monkeypatch.setattr(backend, "_get_numId_and_ilvl", lambda paragraph: (None, None))
    monkeypatch.setattr(backend, "_prev_numid", lambda: None)
    monkeypatch.setattr(backend, "_get_level", lambda: 1)
    backend.parents[0] = None

    refs = backend._handle_text_elements(object(), DoclingDocument(name="test"))

    assert len(refs) == 2


def test_checkbox_detection_and_parsing(documents):
    """Test that checkboxes in DOCX files are correctly detected and parsed."""
    name = "docx_checkboxes.docx"
    doc = next((item[1] for item in documents if item[0].name == name), None)

    if doc is None:
        pytest.skip(f"Test file not found: {name}")

    checkbox_items = [
        item
        for item in doc.texts
        if item.label
        in (DocItemLabel.CHECKBOX_SELECTED, DocItemLabel.CHECKBOX_UNSELECTED)
    ]

    # Verify we have both selected and unselected checkboxes
    assert any(it.label == DocItemLabel.CHECKBOX_SELECTED for it in checkbox_items)
    assert any(it.label == DocItemLabel.CHECKBOX_UNSELECTED for it in checkbox_items)

    checkbox_texts = [item.text for item in checkbox_items]
    assert any("Design" in text for text in checkbox_texts)
    assert any("Implementation" in text for text in checkbox_texts)
    assert any("Documentation" in text for text in checkbox_texts)


def test_checkbox_labels_in_tables(documents):
    """Test that checkboxes in table cells are correctly parsed."""
    name = "docx_checkboxes.docx"
    doc = next((item[1] for item in documents if item[0].name == name), None)

    if doc is None:
        pytest.skip(f"Test file not found: {name}")

    checkbox_items = [
        item
        for item in doc.texts
        if item.label
        in (DocItemLabel.CHECKBOX_SELECTED, DocItemLabel.CHECKBOX_UNSELECTED)
    ]

    food_items = [
        "Orange juice",
        "Tea",
        "Coffee",
        "Milk",
        "Water",
        "Scramble eggs",
        "Porridge",
        "Bread",
        "Croissant",
    ]
    assert any(
        any(food in item.text for food in food_items) for item in checkbox_items
    ), "No checkboxes found in table cells"


def test_checkbox_paragraph_keeps_interior_run_whitespace(tmp_path):
    """Only the leading checkbox symbol and the block edges are stripped."""
    document = Document()
    para = document.add_paragraph()
    sdt = etree.SubElement(para._p, qn("w:sdt"))
    sdt_pr = etree.SubElement(sdt, qn("w:sdtPr"))
    etree.SubElement(
        sdt_pr, "{http://schemas.microsoft.com/office/word/2010/wordml}checkbox"
    )
    para.add_run("☐ Buy ")
    para.add_run("milk").bold = True
    para.add_run(" now ")

    doc = _convert_built(document, tmp_path)

    runs = [
        item for item in doc.texts if item.label == DocItemLabel.CHECKBOX_UNSELECTED
    ]
    assert [run.text for run in runs] == ["Buy ", "milk", " now"]


def test_skip_empty_text_keeps_interior_whitespace_runs(tmp_path):
    """A whitespace-only run between two runs is text; only an all-empty block is skipped."""
    document = Document()
    document.add_paragraph("x")
    path = tmp_path / "case.docx"
    document.save(str(path))
    backend = InputDocument(
        path_or_stream=path, format=InputFormat.DOCX, backend=MsWordDocumentBackend
    )._backend

    doc = DoclingDocument(name="test")
    elements = [
        ("See ", None, None),
        ("docs", None, AnyUrl("https://example.com/")),
        (" ", None, None),
        ("now", Formatting(bold=True), None),
    ]
    backend._add_body_text_items(
        doc=doc, paragraph_elements=elements, checkbox_label=None, skip_empty_text=True
    )
    assert [item.text for item in doc.texts] == ["See ", "docs", " ", "now"]

    empty = DoclingDocument(name="empty")
    refs = backend._add_body_text_items(
        doc=empty,
        paragraph_elements=[("", None, None)],
        checkbox_label=None,
        skip_empty_text=True,
    )
    assert refs == []
    assert empty.texts == []


def test_text_after_drawingml_images(documents):
    """Text in paragraphs containing DrawingML images was being omitted during conversion, both with and without LibreOffice."""
    name = "drawingml.docx"
    entry = next((item for item in documents if item[0].name == name), None)
    if entry is None:
        pytest.skip(f"Test document '{name}' not available")
    _, doc = entry
    text_items = [item for item, _ in doc.iterate_items() if isinstance(item, TextItem)]
    assert len(text_items) > 0, (
        f"No text items found in {name}. "
        "Text after DrawingML images should be preserved even without LibreOffice."
    )


def test_invisible_spacer_logic():
    backend = MsWordDocumentBackend.__new__(MsWordDocumentBackend)

    assert backend._is_invisible_spacer(None) is False
    assert (
        backend._is_invisible_spacer(Image.new("RGB", (4, 4))) is True
    )  # microscopic dot
    assert (
        backend._is_invisible_spacer(Image.new("RGBA", (50, 50), (255, 255, 255, 0)))
        is True
    )  # fully transparent
    assert (
        backend._is_invisible_spacer(Image.new("RGB", (50, 50), (255, 255, 255)))
        is True
    )  # pure white
    assert (
        backend._is_invisible_spacer(Image.new("RGB", (50, 50), (100, 150, 200)))
        is False
    )  # coloured


@pytest.mark.parametrize(
    "address, fragment, expected",
    [
        (
            "https://example.org/guide",
            "installation",
            "https://example.org/guide#installation",
        ),
        ("manual.docx", "Installation", "manual.docx#Installation"),
        (
            "https://example.org/guide#installation",
            "",
            "https://example.org/guide#installation",
        ),
    ],
)
def test_hyperlink_preserves_external_fragment(
    tmp_path: Path, address: str, fragment: str, expected: str
):
    source = Document()
    paragraph = source.add_paragraph()
    rel_id = source.part.relate_to(address, RT.HYPERLINK, is_external=True)
    hyperlink = etree.SubElement(paragraph._p, qn("w:hyperlink"))
    hyperlink.set(qn("r:id"), rel_id)
    hyperlink.set(qn("w:anchor"), fragment)
    run = etree.SubElement(hyperlink, qn("w:r"))
    etree.SubElement(run, qn("w:t")).text = "Install"

    doc = _convert_built(source, tmp_path)

    assert [(item.text, str(item.hyperlink)) for item in doc.texts] == [
        ("Install", expected)
    ]
    assert doc.export_to_markdown() == f"[Install]({expected})"


def test_malformed_hyperlink_does_not_abort_conversion(tmp_path):
    """A single malformed hyperlink address (e.g. containing a space) must not
    raise a pydantic ValidationError that aborts the whole DOCX conversion.

    Regression test: previously ``_get_hyperlink_target`` called
    ``AnyUrl(address)`` unguarded, so any address with a scheme but invalid
    contents crashed the pipeline.
    """

    doc = Document()
    para = doc.add_paragraph("Before link. ")
    # Ordinary real-world URL that happens to contain a space -> AnyUrl rejects it.
    r_id = doc.part.relate_to(
        "http://exa mple.com/bad url", RT.HYPERLINK, is_external=True
    )
    hyperlink = etree.SubElement(para._p, qn("w:hyperlink"))
    hyperlink.set(qn("r:id"), r_id)
    run = etree.SubElement(hyperlink, qn("w:r"))
    etree.SubElement(run, qn("w:t")).text = "click me"
    doc.add_paragraph("After link.")

    docx_path = tmp_path / "malformed_hyperlink.docx"
    doc.save(docx_path)

    in_doc = InputDocument(
        path_or_stream=docx_path,
        format=InputFormat.DOCX,
        backend=MsWordDocumentBackend,
    )
    result = in_doc._backend.convert()

    # Conversion succeeds and the link's visible text is preserved.
    md = result.export_to_markdown()
    assert "click me" in md
    assert "Before link." in md
    assert "After link." in md

    # The broken link target is dropped rather than crashing the run.
    hyperlinks = [
        item.hyperlink
        for item, _ in result.iterate_items()
        if isinstance(item, TextItem) and item.hyperlink is not None
    ]
    assert hyperlinks == []


@pytest.mark.parametrize("wrapper", ["ins", "smartTag", "customXml", "fldSimple"])
def test_hyperlink_keeps_runs_nested_in_a_wrapper(tmp_path, wrapper):
    """Runs inside a hyperlink can sit in the same wrappers as in a paragraph,
    e.g. a tracked insertion made inside the link text. python-docx's
    ``Hyperlink.text`` only joins the direct ``w:r`` children, so the nested
    text used to be dropped.
    """

    doc = Document()
    para = doc.add_paragraph("See ")
    r_id = doc.part.relate_to("https://example.com/", RT.HYPERLINK, is_external=True)
    hyperlink = etree.SubElement(para._p, qn("w:hyperlink"))
    hyperlink.set(qn("r:id"), r_id)
    run = etree.SubElement(hyperlink, qn("w:r"))
    etree.SubElement(run, qn("w:t")).text = "the "
    wrapped = etree.SubElement(hyperlink, qn(f"w:{wrapper}"))
    run = etree.SubElement(wrapped, qn("w:r"))
    etree.SubElement(run, qn("w:t")).text = "docs"

    result = _convert_built(doc, tmp_path)

    links = [
        (item.text, str(item.hyperlink))
        for item, _ in result.iterate_items()
        if isinstance(item, TextItem) and item.hyperlink is not None
    ]
    assert links == [("the docs", "https://example.com/")]


def test_trailing_whitespace_run_keeps_paragraph_formatting(tmp_path):
    """A whitespace-only trailing run must not overwrite the paragraph's formatting.

    Regression test: the final run group was flushed with the format of the last
    run *seen* rather than the format of the run that opened the group. Word
    routinely emits a trailing plain run holding just spaces, which silently
    stripped bold/italic from the whole preceding text.
    """

    doc = Document()

    para = doc.add_paragraph()
    para.add_run("All bold text").bold = True
    para.add_run("   ")

    para = doc.add_paragraph()
    para.add_run("All italic text").italic = True
    para.add_run(" ")

    # A bold whitespace-only run must not make the plain text bold either.
    para = doc.add_paragraph()
    para.add_run("Plain text")
    para.add_run("   ").bold = True

    docx_path = tmp_path / "trailing_whitespace_run.docx"
    doc.save(docx_path)

    doc = _convert(docx_path)
    formatting = {
        item.text: item.formatting
        for item, _ in doc.iterate_items()
        if isinstance(item, TextItem)
    }

    assert formatting["All bold text"].bold is True
    assert formatting["All italic text"].italic is True
    assert formatting["Plain text"].bold is False


def test_cyclic_based_on_chain_does_not_hang(tmp_path):
    """A ``basedOn`` cycle between paragraph styles must not stall the conversion.

    Regression test: the bold lookup in ``_get_format_from_run`` followed
    ``base_style`` links without a depth cap, so a malformed styles.xml in
    which style A is based on B and B on A looped forever.
    """
    doc = Document()
    style_a = doc.styles.add_style("Cycle A", WD_STYLE_TYPE.PARAGRAPH)
    style_b = doc.styles.add_style("Cycle B", WD_STYLE_TYPE.PARAGRAPH)
    style_a.base_style = style_b
    style_b.base_style = style_a
    doc.add_paragraph("Text in a cyclic style", style=style_a)
    docx_path = tmp_path / "cyclic_styles.docx"
    doc.save(docx_path)

    # A bounded join turns a hang into a failure instead of a stuck test run.
    results: list[DoclingDocument] = []
    worker = threading.Thread(
        target=lambda: results.append(_convert(docx_path)), daemon=True
    )
    worker.start()
    worker.join(timeout=30)

    assert not worker.is_alive(), "conversion did not finish: style chain loops"
    assert results, "conversion raised; see the captured thread exception"
    assert [item.text for item in results[0].texts] == ["Text in a cyclic style"]


# ------ Code-block detection tests ------

_CODE_BLOCKS_FIXTURE = Path("./tests/data/docx/sources/docx_code_blocks.docx")


def _convert_built(document, tmp_path) -> DoclingDocument:
    path = tmp_path / "case.docx"
    document.save(str(path))
    return _convert(path)


def _add_mono(document, text: str, font: str = "Consolas"):
    para = document.add_paragraph()
    para.add_run(text).font.name = font


def _add_code_style(document, name: str = "Source Code", font: str | None = None):
    style = document.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    if font is not None:
        style.font.name = font
    return style


def _code_items(doc: DoclingDocument) -> list[CodeItem]:
    return [it for it in doc.texts if isinstance(it, CodeItem)]


def _plain_texts(doc: DoclingDocument) -> set[str]:
    # CodeItem is a TextItem subclass, so it is excluded explicitly rather
    # than relying on isinstance(item, TextItem) alone.
    return {
        item.text
        for item in doc.texts
        if isinstance(item, TextItem) and not isinstance(item, CodeItem)
    }


def test_docx_code_blocks():
    """Integration check against the committed fixture: style-name detection,
    monospaced-font detection, consecutive-paragraph merging, and false-positive
    guards all in one pass.
    """
    doc = _convert(_CODE_BLOCKS_FIXTURE)

    code_items = _code_items(doc)
    assert len(code_items) == 3, (
        "Expected 3 CodeItems: 'Source Code' style, font-only, and the merged "
        "multi-line font-only block"
    )
    assert code_items[0].text == "import sys\nprint(sys.argv)", (
        "Consecutive 'Source Code'-styled paragraphs should merge into one CodeItem"
    )
    assert code_items[1].text == "SELECT * FROM users WHERE active = 1;"
    assert code_items[2].text == (
        "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n"
        "        a, b = b, a + b\n    return a"
    ), "Consecutive monospaced paragraphs should merge with indentation preserved"

    negative_texts = {
        "Call the printf function to print formatted output to standard out.",
        "See the original source for details.",
        "Listing 3.2",
        "This memo is set in a typewriter face for a vintage look and feel throughout.",
    }
    assert negative_texts <= _plain_texts(doc), (
        "Negative cases must remain plain TextItems, not CodeItems"
    )


def test_docx_code_block_merging(tmp_path):
    """Merging, boundary, and list-interaction rules for code blocks."""
    # Interior blank paragraphs are preserved; trailing blanks are dropped.
    d = Document()
    _add_code_style(d)
    for line in ("line1 = 1", "", "line3 = 3", "", ""):
        d.add_paragraph(line, style="Source Code")
    d.add_paragraph("prose follows")
    doc = _convert_built(d, tmp_path)
    assert [c.text for c in _code_items(doc)] == ["line1 = 1\n\nline3 = 3"], (
        "Interior blanks preserved; trailing blanks stripped"
    )

    # An intervening element (picture) breaks the block.
    png = tmp_path / "dot.png"
    Image.new("RGB", (32, 32), (10, 20, 30)).save(str(png))
    d = Document()
    _add_mono(d, "x = 1;")
    d.add_picture(str(png))
    _add_mono(d, "y = 2;")
    doc = _convert_built(d, tmp_path)
    assert [c.text for c in _code_items(doc)] == ["x = 1;", "y = 2;"]

    # A furniture-table cell is a boundary; a flanking blank code paragraph
    # must not "spend" the barrier.
    d = Document()
    _add_code_style(d)
    d.add_paragraph("before = 1;", style="Source Code")
    onecell = d.add_table(rows=1, cols=1)
    onecell.rows[0].cells[0].paragraphs[0].style = "Source Code"
    onecell.rows[0].cells[0].paragraphs[0].add_run("inside = 2;")
    d.add_paragraph("", style="Source Code")
    d.add_paragraph("after = 3;", style="Source Code")
    doc = _convert_built(d, tmp_path)
    assert [c.text for c in _code_items(doc)] == [
        "before = 1;",
        "inside = 2;",
        "after = 3;",
    ]

    # Lists: code after a list must not nest inside the ListGroup, and a
    # resumed list must not fuse the surrounding code blocks.
    d = Document()
    _add_code_style(d)
    d.add_paragraph("bullet one", style="List Bullet")
    d.add_paragraph("bullet two", style="List Bullet")
    d.add_paragraph("code_a = 1;", style="Source Code")
    d.add_paragraph("bullet three", style="List Bullet")
    d.add_paragraph("code_b = 2;", style="Source Code")
    doc = _convert_built(d, tmp_path)
    codes = _code_items(doc)
    assert [c.text for c in codes] == ["code_a = 1;", "code_b = 2;"]
    assert all(type(c.parent.resolve(doc)).__name__ != "ListGroup" for c in codes), (
        "Code blocks must not nest inside a ListGroup"
    )

    # Monospaced list items adjacent to a code block are never absorbed.
    d = Document()
    _add_mono(d, "x = 1;")
    for item_text in ("config.set();", "another();"):
        li = d.add_paragraph(style="List Bullet")
        li.add_run(item_text).font.name = "Consolas"
    doc = _convert_built(d, tmp_path)
    assert [c.text for c in _code_items(doc)] == ["x = 1;"]
    assert {"config.set();", "another();"} <= {it.text for it in doc.texts}


def test_docx_code_detection(tmp_path):
    """Style-name rules, font-fallback detection, and false-positive guards."""

    # Style names that merely contain "code" (substring) must not match.
    d = Document()
    for name in ("Barcode", "Unicode", "Area Code"):
        d.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        d.add_paragraph("Some prose text.", style=name)
    doc = _convert_built(d, tmp_path)
    assert not _code_items(doc), "Substring 'code' style names must not be flagged"

    # Style inheritance: a child of a recognised code style is code.
    d = Document()
    child = d.styles.add_style("Project Listing", WD_STYLE_TYPE.PARAGRAPH)
    child.base_style = _add_code_style(d)
    d.add_paragraph("value = lookup(key);", style="Project Listing")
    doc = _convert_built(d, tmp_path)
    assert len(_code_items(doc)) == 1, "Style inheriting from a code style is code"

    # Monospace font set at style level (run.font.name is None) is detected,
    # including through a base_style chain.
    d = Document()
    mono_base = d.styles.add_style("Mono Base", WD_STYLE_TYPE.PARAGRAPH)
    mono_base.font.name = "Consolas"
    mono_sub = d.styles.add_style("Mono Sub", WD_STYLE_TYPE.PARAGRAPH)
    mono_sub.base_style = mono_base
    for line in ("server {", "  listen 80;", "}"):
        d.add_paragraph(line, style="Mono Sub")
    doc = _convert_built(d, tmp_path)
    assert [c.text for c in _code_items(doc)] == ["server {\n  listen 80;\n}"], (
        "Monospace font inherited via base_style chain must be detected"
    )

    # Document-default font is not code evidence; an explicit run font is.
    d = Document()
    d.styles["Normal"].font.name = "Courier New"
    d.add_paragraph("JOHN (V.O.)")
    d.add_paragraph("Payment terms: net thirty (30) days from receipt of invoice.")
    para = d.add_paragraph()
    para.add_run("total = a + b;").font.name = "Consolas"
    doc = _convert_built(d, tmp_path)
    assert [c.text for c in _code_items(doc)] == ["total = a + b;"], (
        "Document-default font must not count as code evidence"
    )

    # Post-code monospaced prose and isolated indented prose stay text.
    d = Document()
    _add_mono(d, "total = a + b;")
    _add_mono(d, "End of the worked example.")
    d.add_paragraph("An introductory sentence.")
    _add_mono(d, "    an indented monospaced remark")
    doc = _convert_built(d, tmp_path)
    assert [c.text for c in _code_items(doc)] == ["total = a + b;"]
    assert "End of the worked example." in _plain_texts(doc)
    assert "an indented monospaced remark" in _plain_texts(doc)

    # Semicolons, parenthesised prose, and tracked insertions are not code.
    d = Document()
    tw = d.styles.add_style("Typewriter", WD_STYLE_TYPE.PARAGRAPH)
    tw.font.name = "Courier New"
    for clause in (
        "He came; he saw; he conquered the entire realm.",
        "Refer to Section 12(b) and paragraph 3(c) of the Agreement.",
        "Enclosed item(s):",
    ):
        d.add_paragraph(clause, style="Typewriter")
    # A proportional-font tracked insertion (w:ins) breaks the all-monospace check.
    para = d.add_paragraph()
    para.add_run("x = 1;").font.name = "Consolas"
    ins = OxmlElement("w:ins")
    ins.set(qn("w:id"), "1")
    ins.set(qn("w:author"), "Reviewer")
    ins_run = OxmlElement("w:r")
    ins_text = OxmlElement("w:t")
    ins_text.text = "  and a long proportional-font prose insertion"
    ins_text.set(qn("xml:space"), "preserve")
    ins_run.append(ins_text)
    ins.append(ins_run)
    para._p.append(ins)
    doc = _convert_built(d, tmp_path)
    assert not _code_items(doc), (
        "Prose shapes and tracked insertions must not be classified as code"
    )

    # A code-styled table cell yields a CodeItem; an empty one is safe.
    d = Document()
    _add_code_style(d, font="Consolas")
    table = d.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Label"
    code_cell = table.rows[0].cells[1]
    code_cell.paragraphs[0].style = "Source Code"
    code_cell.paragraphs[0].add_run("x = compute(y);")
    doc = _convert_built(d, tmp_path)
    assert len(_code_items(doc)) == 1

    # Header/footer code stays in the furniture layer and is excluded from the
    # body markdown export.
    d = Document()
    _add_code_style(d, font="Consolas")
    d.add_paragraph("a = 1;", style="Source Code")
    header = d.sections[0].header
    header.paragraphs[0].style = d.styles["Source Code"]
    header.paragraphs[0].add_run("hdr_line = 99;")
    doc = _convert_built(d, tmp_path)
    body_codes = [c for c in _code_items(doc) if c.content_layer == ContentLayer.BODY]
    assert [c.text for c in body_codes] == ["a = 1;"]
    assert "hdr_line" not in doc.export_to_markdown()

    # A checkbox carrying a code style must keep its checkbox label.
    document = Document(str(Path("./tests/data/docx/sources/docx_checkboxes.docx")))
    document.styles.add_style("Source Code", WD_STYLE_TYPE.PARAGRAPH)
    next(
        p for p in document.paragraphs if p.text.strip() == "Design"
    ).style = "Source Code"
    doc = _convert_built(document, tmp_path)
    assert not _code_items(doc), "A code-styled checkbox must not become a CodeItem"
    design = next(it for it in doc.texts if it.text == "Design")
    assert str(getattr(design.label, "value", design.label)).startswith("checkbox")


def test_docx_code_call_pattern_is_bounded():
    pattern = MsWordDocumentBackend._CODE_CALL_PATTERN
    assert pattern.search("x = foo(1, 2)") is not None
    assert pattern.search("party(ies)") is None

    # Many unclosed calls in one paragraph must not take quadratic time.
    for unit in ("a(", "a(,"):
        text = unit * (64_000 // len(unit))
        start = time.perf_counter()
        assert pattern.search(text) is None
        assert time.perf_counter() - start < 2.0

    # Argument lists past the bound no longer count as a call.
    assert pattern.search("foo(" + "a" * 300 + ", 1)") is None


# ------ Content control (w:sdt) holding a picture ------


def _move_into_content_control(document, paragraphs) -> None:
    """Wrap the given body paragraphs in a ``w:sdt``, as Word cover pages are."""
    body = document.element.body
    sdt = etree.SubElement(body, qn("w:sdt"))
    etree.SubElement(sdt, qn("w:sdtPr"))
    sdt_content = etree.SubElement(sdt, qn("w:sdtContent"))
    for paragraph in paragraphs:
        body.remove(paragraph._p)
        sdt_content.append(paragraph._p)
    body.remove(sdt)
    body.insert(0, sdt)


# A durable, human-openable copy of the ``build(with_picture=True)`` document
# below, checked in so the exact cover-page shape can be inspected in Word and so
# the end-to-end conversion path is exercised against a real file. Its groundtruth
# lives under tests/data/docx/groundtruth/content_control_with_picture.docx.*.
_CONTENT_CONTROL_PICTURE_FIXTURE = Path(
    "./tests/data/docx/sources/content_control_with_picture.docx"
)


def test_content_control_text_survives_a_picture_in_the_same_control(tmp_path):
    """A picture inside a content control must not swallow the control's text.

    The image branches of the element walk are keyed on descendant XPaths, so a
    ``w:sdt`` holding a picture anywhere inside used to match there and the
    content-control branch was never reached -- the picture was emitted and
    every paragraph in the control was dropped. Word's built-in cover pages are
    exactly this shape, so the document title went missing.
    """
    logo_path = tmp_path / "logo.png"
    Image.new("RGB", (120, 120), (200, 30, 30)).save(str(logo_path))

    def build(with_picture: bool) -> str:
        doc = Document()
        paragraphs = []
        if with_picture:
            picture_paragraph = doc.add_paragraph()
            picture_paragraph.add_run().add_picture(str(logo_path), width=Inches(1.5))
            paragraphs.append(picture_paragraph)
        paragraphs.append(doc.add_paragraph("COVER TITLE INSIDE SDT"))
        _move_into_content_control(doc, paragraphs)
        doc.add_paragraph("BODY TEXT OUTSIDE SDT")
        return _convert_built(doc, tmp_path).export_to_markdown()

    without_picture = build(with_picture=False)
    assert "COVER TITLE INSIDE SDT" in without_picture
    assert "BODY TEXT OUTSIDE SDT" in without_picture

    with_picture = build(with_picture=True)
    assert "COVER TITLE INSIDE SDT" in with_picture
    assert "BODY TEXT OUTSIDE SDT" in with_picture
    # The picture is still emitted, and exactly once.
    assert with_picture.count("<!-- image -->") == 1

    # The same shape, loaded from the checked-in fixture, behaves identically.
    from_file = (
        get_converter()
        .convert(_CONTENT_CONTROL_PICTURE_FIXTURE)
        .document.export_to_markdown()
    )
    assert "COVER TITLE INSIDE SDT" in from_file
    assert "BODY TEXT OUTSIDE SDT" in from_file
    assert from_file.count("<!-- image -->") == 1


def _list_items_in_section(doc, heading_text: str) -> list[ListItem]:
    """Return the ListItems nested under a section header whose text matches."""

    items: list[ListItem] = []
    capturing = False
    for item, _ in doc.iterate_items():
        if isinstance(item, TextItem) and item.label == DocItemLabel.SECTION_HEADER:
            capturing = heading_text in item.text
        elif capturing and isinstance(item, ListItem):
            items.append(item)
    return items


def test_list_returning_to_starting_level_above_zero_keeps_items(documents):
    """A list at levels 1, 2, 1 must not drop the item returning to level 1.

    Regression for #4185: a numbered list that starts at ``w:ilvl`` 1 (never
    touching level 0) used to lose the third item, because the level-1 slot
    between the list base and the level-2 sub-list group was left empty.
    """

    doc = next(item[1] for item in documents if item[0].name == "docx_lists.docx")

    list_items = _list_items_in_section(doc, "List starting above indent level 0")
    # All three items must survive, in order.
    assert [item.text for item in list_items] == ["Item A", "Item B", "Item C"]

    # The item that returns to the starting level must rejoin the starting
    # level's ListGroup (the same one Item A lives in) -- not be dropped.
    group_of_a = list_items[0].parent.resolve(doc)
    group_of_c = list_items[2].parent.resolve(doc)
    assert isinstance(group_of_a, ListGroup)
    assert group_of_c.get_ref() == group_of_a.get_ref()

    # The deeper item must nest inside the same list (as a sub-group of
    # Item A), not become a sibling top-level list -- which is what the bug
    # produced for Item A/Item B.
    group_of_b = list_items[1].parent.resolve(doc)
    assert isinstance(group_of_b, ListGroup)
    assert group_of_b.parent == list_items[0].get_ref()

    # The markdown must reflect a single nested list, not two separate lists.
    markdown = doc.export_to_markdown()
    lines = [line for line in markdown.splitlines() if line.strip()]
    heading_idx = next(
        i
        for i, line in enumerate(lines)
        if "List starting above indent level 0" in line
    )
    # Item B is rendered indented under Item A; Item C returns to the top level.
    assert (
        lines[heading_idx + 1].startswith("- ") and "Item A" in lines[heading_idx + 1]
    )
    assert (
        lines[heading_idx + 2].startswith("    - ")
        and "Item B" in lines[heading_idx + 2]
    )
    assert (
        lines[heading_idx + 3].startswith("- ") and "Item C" in lines[heading_idx + 3]
    )


_VML_NS = "urn:schemas-microsoft-com:vml"


def _anchor_a_vml_textbox_with_a_numbered_item(paragraph, text: str) -> None:
    """Anchor a legacy VML textbox holding one numbered paragraph in ``paragraph``."""

    run = OxmlElement("w:r")
    pict = OxmlElement("w:pict")
    shape = etree.SubElement(pict, f"{{{_VML_NS}}}shape", nsmap={"v": _VML_NS})
    shape.set("style", "width:200pt;height:50pt")
    textbox = etree.SubElement(shape, f"{{{_VML_NS}}}textbox")
    content = OxmlElement("w:txbxContent")

    boxed = OxmlElement("w:p")
    p_pr = OxmlElement("w:pPr")
    num_pr = OxmlElement("w:numPr")
    ilvl = OxmlElement("w:ilvl")
    ilvl.set(qn("w:val"), "0")
    num_id = OxmlElement("w:numId")
    num_id.set(qn("w:val"), "7")
    num_pr.append(ilvl)
    num_pr.append(num_id)
    p_pr.append(num_pr)
    boxed.append(p_pr)

    boxed_run = OxmlElement("w:r")
    boxed_text = OxmlElement("w:t")
    boxed_text.text = text
    boxed_run.append(boxed_text)
    boxed.append(boxed_run)

    content.append(boxed)
    textbox.append(content)
    run.append(pict)
    paragraph._p.append(run)


def test_numbering_inside_a_textbox_does_not_number_its_anchor(tmp_path):
    """A paragraph anchoring a numbered textbox stays body text.

    A floating textbox is stored inside an anchor paragraph, but its contents
    are independent of it: the box can hold a list while the anchor is plain
    prose. Looking for ``w:numPr`` anywhere below the anchor finds the boxed
    item's numbering and marks the anchor itself as a list item.
    """

    document = Document()
    anchor = document.add_paragraph("Anchor paragraph, plain body text.")
    _anchor_a_vml_textbox_with_a_numbered_item(anchor, "Numbered item in the box.")

    doc = _convert_built(document, tmp_path)

    labels = {
        item.text: item.label
        for item, _ in doc.iterate_items()
        if getattr(item, "text", "")
    }
    assert labels["Numbered item in the box."] == DocItemLabel.LIST_ITEM
    assert labels["Anchor paragraph, plain body text."] == DocItemLabel.TEXT


def _anchor_vml_textbox(paragraph, text: str) -> None:
    """Anchor a plain VML textbox holding ``text`` in ``paragraph``."""
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    pict_xml = (
        f'<w:r xmlns:w="{w_ns}" xmlns:v="{_VML_NS}">'
        '<w:pict><v:shape id="s1" style="width:100pt;height:40pt">'
        f"<v:textbox><w:txbxContent><w:p><w:r><w:t>{text}</w:t></w:r></w:p>"
        "</w:txbxContent></v:textbox></v:shape></w:pict></w:r>"
    )
    paragraph._p.append(etree.fromstring(pict_xml))


def _anchor_word_mc_textbox(paragraph, text: str) -> None:
    """Anchor a Word mc:AlternateContent (DrawingML + VML fallback) textbox."""
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    mc_ns = "http://schemas.openxmlformats.org/markup-compatibility/2006"
    wp_ns = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
    a_ns = "http://schemas.openxmlformats.org/drawingml/2006/main"
    wps_ns = "http://schemas.microsoft.com/office/word/2010/wordprocessingShape"
    mc_xml = (
        f'<w:r xmlns:w="{w_ns}" xmlns:v="{_VML_NS}" xmlns:mc="{mc_ns}" '
        f'xmlns:wp="{wp_ns}" xmlns:a="{a_ns}" xmlns:wps="{wps_ns}">'
        '<mc:AlternateContent><mc:Choice Requires="wps">'
        "<w:drawing><wp:anchor><a:graphic>"
        f'<a:graphicData uri="{wps_ns}">'
        f"<wps:wsp><wps:txbx><w:txbxContent><w:p><w:r><w:t>{text}</w:t></w:r></w:p>"
        "</w:txbxContent></wps:txbx></wps:wsp></a:graphicData></a:graphic>"
        "</wp:anchor></w:drawing></mc:Choice><mc:Fallback>"
        '<w:pict><v:shape id="s1"><v:textbox><w:txbxContent>'
        f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"
        "</w:txbxContent></v:textbox></v:shape></w:pict>"
        "</mc:Fallback></mc:AlternateContent></w:r>"
    )
    paragraph._p.append(etree.fromstring(mc_xml))


@pytest.mark.parametrize(
    ("kind", "marker"),
    [
        ("vml_single_para", "MARKA"),
        ("vml_multi_para", "MARKA"),
        ("word_mc_alternate", "MARKW"),
    ],
)
def test_textbox_in_table_cell_is_emitted_once_inside_cell(
    tmp_path, kind: str, marker: str
):
    """A textbox anchored in a table cell must stay inside its cell and not be
    emitted a second time before the table (regression for #4569).
    """
    document = Document()
    document.add_paragraph("debut")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 1).text = "b"
    table.cell(1, 0).text = "c"
    table.cell(1, 1).text = "d"

    cell0 = table.cell(0, 0)
    if kind == "word_mc_alternate":
        _anchor_word_mc_textbox(cell0.paragraphs[0], marker)
    else:
        _anchor_vml_textbox(cell0.paragraphs[0], marker)
        if kind == "vml_multi_para":
            cell0.add_paragraph("")

    document.add_paragraph("fin")

    doc = _convert_built(document, tmp_path)
    md = doc.export_to_markdown()

    assert md.count(marker) == 1
    assert [t.text for t in doc.texts if t.text.strip()] == ["debut", marker, "fin"]
    table_lines = [line for line in md.splitlines() if line.startswith("|")]
    assert any(marker in line and "b" in line for line in table_lines)


def test_textbox_in_single_cell_table_preserves_order_and_is_not_duplicated(tmp_path):
    """A 1x1 layout table unwraps its cell into the body; a textbox anchored in
    a later paragraph of that cell must appear once, after earlier paragraphs.
    """
    document = Document()
    table = document.add_table(rows=1, cols=1)
    cell = table.cell(0, 0)
    cell.paragraphs[0].text = "First paragraph in cell"
    second_para = cell.add_paragraph()
    _anchor_vml_textbox(second_para, "Textbox in second paragraph")

    doc = _convert_built(document, tmp_path)
    texts = [t.text for t in doc.texts if t.text.strip()]
    assert texts == ["First paragraph in cell", "Textbox in second paragraph"]


def test_list_returning_to_starting_level_zero_still_works(documents):
    """Control case: levels 0, 1, 2, 1 must keep working unchanged."""

    doc = next(item[1] for item in documents if item[0].name == "docx_lists.docx")

    list_items = _list_items_in_section(doc, "List starting at indent level 0")
    assert [item.text for item in list_items] == [
        "Item A",
        "Item B",
        "Item C",
        "Item D",
    ]

    # Item D (level 1) rejoins Item B's (level 1) group.
    group_of_b = list_items[1].parent.resolve(doc)
    group_of_d = list_items[3].parent.resolve(doc)
    assert group_of_d.get_ref() == group_of_b.get_ref()


def test_nested_list_items_separated_by_empty_paragraphs_keep_hierarchy(documents):
    """Sub-items separated by empty paragraphs must remain nested under their parent.

    Regression for #4947: intervening empty spacer paragraphs used to reset or flatten
    subsequent sub-items into root list siblings.
    """
    doc = next(item[1] for item in documents if item[0].name == "docx_lists.docx")

    list_items = _list_items_in_section(
        doc, "Test 13: Nested list items separated by empty paragraphs"
    )
    assert [item.text for item in list_items] == [
        "Prepare the site",
        "Clear debris",
        "Level the ground",
        "Install the inverter",
        "Mount the bracket",
    ]

    # Sub-items 1.1 and 1.2 nest under "Prepare the site"
    sub_group_1 = list_items[1].parent.resolve(doc)
    assert list_items[2].parent == sub_group_1.get_ref()
    assert sub_group_1.parent == list_items[0].get_ref()

    # Sub-item 2.1 nests under "Install the inverter"
    sub_group_2 = list_items[4].parent.resolve(doc)
    assert sub_group_2.parent == list_items[3].get_ref()

    # Root items share the top-level list group
    assert list_items[0].parent == list_items[3].parent
    assert sub_group_1.get_ref() != list_items[0].parent
    assert sub_group_2.get_ref() != list_items[3].parent


def _docx_with_fragment_only_rel():
    """Build a minimal DOCX whose ``word/_rels/document.xml.rels`` contains a
    fragment-only ``Target`` (``#bookmark``).

    The standard ``python-docx`` parser tries to resolve every relationship
    target as a zip member and raises ``KeyError`` for such entries.  The
    backend must sanitize the archive before handing it to ``python-docx``.
    """
    import zipfile
    from io import BytesIO

    doc = Document()
    paragraph = doc.add_paragraph("Before ")
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), "rId999")
    run = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = "internal link"
    run.append(text)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)
    paragraph.add_run(" after")

    buf = BytesIO()
    doc.save(buf)
    buf.seek(0)

    with zipfile.ZipFile(buf) as src:
        entries = {name: src.read(name) for name in src.namelist()}

    # Inject a fragment-only relationship into ``word/_rels/document.xml.rels``.
    rels_key = "word/_rels/document.xml.rels"
    rels_xml = entries[rels_key].decode("utf-8")
    fragment_rel = (
        '<Relationship Id="rId999" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" '
        'Target="#_Proc%C3%A9dures_sp%C3%A9ciales"/>'
    )
    rels_xml = rels_xml.replace("</Relationships>", fragment_rel + "</Relationships>")
    entries[rels_key] = rels_xml.encode("utf-8")

    out = BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for name, data in entries.items():
            dst.writestr(name, data)
    out.seek(0)
    return out


def test_fragment_only_rel_does_not_crash_backend():
    """Regression test: a DOCX whose .rels contains a ``Target`` starting with
    ``#`` (internal bookmark anchor) must load successfully.

    Before the fix, ``python-docx`` tried to open the anchor as a zip member
    and raised ``KeyError``, causing the backend to fail the entire document.
    """
    stream = DocumentStream(
        name="fragment_rel.docx",
        stream=_docx_with_fragment_only_rel(),
    )
    converter = DocumentConverter(allowed_formats=[InputFormat.DOCX])
    result = converter.convert(stream, raises_on_error=True)
    text_items = [
        item
        for item, _ in result.document.iterate_items()
        if isinstance(item, TextItem)
    ]
    assert len(text_items) == 1
    assert text_items[0].text == "Before internal link after"
    assert text_items[0].hyperlink is None


@pytest.mark.parametrize("body_style", ["Body Text", None])
def test_list_style_type_does_not_fail_conversion(tmp_path, body_style):
    """A style with the invalid type ``list`` must not fail the conversion.

    python-docx raises ``ValueError`` when it reads that type. Both the default
    style lookup on load and the style of a paragraph without ``w:pStyle``
    read the type of every style.
    """
    document = Document()
    document.add_paragraph("Quarterly results", style="Heading 1")
    document.add_paragraph("Revenue grew 3%.", style=body_style)
    list_style = OxmlElement("w:style")
    list_style.set(qn("w:type"), "list")
    list_style.set(qn("w:styleId"), "OutlineList")
    document.styles.element.append(list_style)

    doc = _convert_built(document, tmp_path)

    assert [item.text for item in doc.texts] == [
        "Quarterly results",
        "Revenue grew 3%.",
    ]


_PLAIN_FOOTNOTE_BODY = (
    "<w:p><w:r><w:t>Smith, J. (2020). Example Study.</w:t></w:r></w:p>"
)


def _docx_with_notes(
    footnote_body: str = _PLAIN_FOOTNOTE_BODY, footnote_rels: str = ""
):
    """Build a minimal DOCX with a real footnote and endnote, each preceded by
    Word's own separator/continuationSeparator placeholders (present in every
    Word-authored document, holding no user content).

    ``python-docx`` has no high-level model for footnotes/endnotes, so the
    ``footnotes.xml``/``endnotes.xml`` parts, their content-type overrides, and
    the document relationships pointing at them are injected directly, the same
    way a real Word-authored DOCX is structured.

    Args:
        footnote_body: The XML of the footnote body. Override it to place the
            footnote text inside markup that ``python-docx`` does not descend
            into.
        footnote_rels: ``Relationship`` elements of the footnotes part.
    """
    import zipfile
    from io import BytesIO

    doc = Document()
    paragraph = doc.add_paragraph("This is a claim that needs support")
    run = paragraph.add_run()
    footnote_ref = OxmlElement("w:footnoteReference")
    footnote_ref.set(qn("w:id"), "2")
    run._r.append(footnote_ref)
    run2 = paragraph.add_run()
    endnote_ref = OxmlElement("w:endnoteReference")
    endnote_ref.set(qn("w:id"), "2")
    run2._r.append(endnote_ref)

    buf = BytesIO()
    doc.save(buf)
    buf.seek(0)

    with zipfile.ZipFile(buf) as src:
        entries = {name: src.read(name) for name in src.namelist()}

    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    r_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    footnotes_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:footnotes xmlns:w="{w_ns}" xmlns:r="{r_ns}">
  <w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:separator/></w:r></w:p></w:footnote>
  <w:footnote w:type="continuationSeparator" w:id="0"><w:p><w:r><w:continuationSeparator/></w:r></w:p></w:footnote>
  <w:footnote w:id="2">{footnote_body}</w:footnote>
</w:footnotes>"""
    endnotes_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:endnotes xmlns:w="{w_ns}">
  <w:endnote w:type="separator" w:id="-1"><w:p><w:r><w:separator/></w:r></w:p></w:endnote>
  <w:endnote w:type="continuationSeparator" w:id="0"><w:p><w:r><w:continuationSeparator/></w:r></w:p></w:endnote>
  <w:endnote w:id="2"><w:p><w:r><w:t>An endnote body.</w:t></w:r></w:p></w:endnote>
</w:endnotes>"""
    entries["word/footnotes.xml"] = footnotes_xml.encode("utf-8")
    entries["word/endnotes.xml"] = endnotes_xml.encode("utf-8")
    if footnote_rels:
        entries["word/_rels/footnotes.xml.rels"] = (
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
            f'relationships">{footnote_rels}</Relationships>'
        ).encode()

    ct_key = "[Content_Types].xml"
    content_types = entries[ct_key].decode("utf-8")
    overrides = (
        '<Override PartName="/word/footnotes.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"/>'
        '<Override PartName="/word/endnotes.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.endnotes+xml"/>'
    )
    content_types = content_types.replace("</Types>", overrides + "</Types>")
    entries[ct_key] = content_types.encode("utf-8")

    rels_key = "word/_rels/document.xml.rels"
    rels_xml = entries[rels_key].decode("utf-8")
    note_rels = (
        '<Relationship Id="rIdFootnotes1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes" '
        'Target="footnotes.xml"/>'
        '<Relationship Id="rIdEndnotes1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/endnotes" '
        'Target="endnotes.xml"/>'
    )
    rels_xml = rels_xml.replace("</Relationships>", note_rels + "</Relationships>")
    entries[rels_key] = rels_xml.encode("utf-8")

    out = BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for name, data in entries.items():
            dst.writestr(name, data)
    out.seek(0)
    return out


def test_footnotes_and_endnotes_are_not_dropped():
    """Footnote/endnote body text must survive conversion.

    Regression test: MsWordDocumentBackend never read the footnotes.xml/
    endnotes.xml OPC parts, so a footnote/endnote reference's body text was
    silently dropped - python-docx's Run.text only concatenates <w:t> nodes,
    and the actual body text lives in a separate part nothing in the backend
    ever opened. Word's own separator/continuationSeparator placeholders
    (present in every Word-authored document) must not leak through as
    empty/placeholder footnote items.
    """
    stream = DocumentStream(name="notes.docx", stream=_docx_with_notes())
    converter = DocumentConverter(allowed_formats=[InputFormat.DOCX])
    result = converter.convert(stream, raises_on_error=True)

    footnote_items = [
        item.text
        for item in result.document.texts
        if item.label == DocItemLabel.FOOTNOTE
    ]
    assert "Smith, J. (2020). Example Study." in footnote_items
    assert "An endnote body." in footnote_items
    assert all(text.strip() for text in footnote_items), (
        "separator/continuationSeparator placeholders must not appear as footnote items"
    )
    assert len(footnote_items) == 2, (
        "expected exactly one real footnote and one real endnote, no placeholders"
    )


def _position_of(value: str, attr: str = "y") -> float | int | None:
    """Read one position attribute back through _get_paragraph_position."""
    from lxml import etree

    from docling.backend.msword_backend import MsWordDocumentBackend

    backend = MsWordDocumentBackend.__new__(MsWordDocumentBackend)
    elem = etree.fromstring(
        f'<p xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
        f' {attr}="{value}"/>'
    )

    return MsWordDocumentBackend._get_paragraph_position(backend, elem)


@pytest.mark.parametrize("attr", ["y", "top", "positionY", "y-position"])
def test_get_paragraph_position_keeps_a_negative_sign(attr: str):
    """A drawing anchored above its reference point has a legal negative offset.

    The position feeds the top-to-bottom sort of floating textbox paragraphs, so
    dropping the sign moves that drawing to the wrong end of the document.
    """
    assert _position_of("-45.5", attr=attr) == -45.5


def test_get_paragraph_position_still_strips_units():
    assert _position_of("45.5pt") == 45.5


@pytest.mark.parametrize(
    ("value", "expected"), [("2e-5", 2.0), ("-2e-5", -2.0), ("1.5e-3in", 1.5)]
)
def test_get_paragraph_position_reads_exponent_notation_as_its_mantissa(
    value: str, expected: float
):
    """A value in exponent notation is read, not dropped and not inflated.

    Deleting every character outside the digits, the period and the minus leaves
    "2-5" for "2e-5", which float() rejects, so the offset was swallowed by the
    except and the drawing fell back to its source line. Deleting the minus too,
    as the code did before this branch, leaves "25": an offset a million times
    too large. Matching the number reads what is written, sign included. Word
    writes these lengths with a unit suffix rather than an exponent, so this is
    about the parser staying honest on input it did not expect.
    """
    assert _position_of(value) == expected


@pytest.mark.parametrize(("value", "expected"), [(".5", 0.5), ("-.5", -0.5)])
def test_get_paragraph_position_keeps_a_decimal_without_its_leading_zero(
    value: str, expected: float
):
    r"""A decimal written as ".5" keeps its magnitude and its sign.

    This one guards the pattern rather than the fix: `-?\d+(?:\.\d+)?` requires a
    digit before the period, so it would match the "5" in ".5" and return 5.0,
    ten times too large and positive for "-.5".
    """
    assert _position_of(value) == expected


def test_get_paragraph_position_falls_through_a_value_with_no_number():
    """An attribute like y="auto" holds no offset, so the next hint decides.

    re.search returns None there, and the source line is the documented last
    resort of this method. A single parsed element is on line 1.
    """
    assert _position_of("auto") == 1


@pytest.mark.parametrize(
    ("note_body", "expected"),
    [
        pytest.param(
            "<w:p><w:ins w:id='10' w:author='A' w:date='2024-01-02T03:04:05Z'>"
            "<w:r><w:t>inserted footnote text</w:t></w:r></w:ins></w:p>",
            "inserted footnote text",
            id="tracked-insertion",
        ),
        pytest.param(
            "<w:p><w:sdt><w:sdtPr/><w:sdtContent>"
            "<w:r><w:t>sdt footnote text</w:t></w:r>"
            "</w:sdtContent></w:sdt></w:p>",
            "sdt footnote text",
            id="content-control",
        ),
        pytest.param(
            "<w:tbl><w:tblPr/><w:tblGrid><w:gridCol w:w='2000'/></w:tblGrid>"
            "<w:tr><w:tc><w:tcPr/><w:p><w:r><w:t>note table cell</w:t></w:r></w:p>"
            "</w:tc></w:tr></w:tbl>",
            "note table cell",
            id="table-body",
        ),
    ],
)
def test_footnote_body_text_is_not_dropped_outside_plain_paragraphs(
    note_body: str, expected: str
):
    """Footnote text must survive when the note body is not a plain paragraph.

    Regression test: the footnote reader only looked at direct ``<w:p>``
    children of the note and read them with ``python-docx``'s
    ``Paragraph.text``, which stops at inline wrappers. A tracked insertion, a
    content control, or a table body therefore dropped the whole note.
    """
    stream = DocumentStream(
        name="notes.docx", stream=_docx_with_notes(footnote_body=note_body)
    )
    result = DocumentConverter(allowed_formats=[InputFormat.DOCX]).convert(
        stream, raises_on_error=True
    )

    footnote_items = [
        item.text
        for item in result.document.texts
        if item.label == DocItemLabel.FOOTNOTE
    ]
    assert expected in footnote_items


def test_hidden_footnote_paragraph_is_left_out():
    """A hidden paragraph in a footnote is left out of the footnote text.

    python-docx loads the footnotes part as a plain part, so this also checks
    that ``w:vanish`` there is found when the body has none.
    """
    note_body = (
        "<w:p><w:r><w:t>Shown note.</w:t></w:r></w:p>"
        "<w:p><w:r><w:rPr><w:vanish/></w:rPr><w:t>Hidden note.</w:t></w:r></w:p>"
    )
    stream = DocumentStream(
        name="notes.docx", stream=_docx_with_notes(footnote_body=note_body)
    )
    result = DocumentConverter(allowed_formats=[InputFormat.DOCX]).convert(
        stream, raises_on_error=True
    )

    footnote_items = [
        item.text
        for item in result.document.texts
        if item.label == DocItemLabel.FOOTNOTE
    ]
    assert footnote_items == ["Shown note.", "An endnote body."]


def test_footnote_hyperlink_keeps_its_target():
    """A hyperlink in a footnote keeps the target from the footnotes part.

    Regression test: note paragraphs were read against the document part's
    relationships and joined into plain text, so the link target was lost.
    """
    note_body = (
        "<w:p><w:r><w:t xml:space='preserve'>See </w:t></w:r>"
        "<w:hyperlink r:id='rIdNote1'><w:r><w:t>the source</w:t></w:r>"
        "</w:hyperlink></w:p><w:p><w:r><w:t>Second line.</w:t></w:r></w:p>"
    )
    note_rels = (
        f'<Relationship Id="rIdNote1" Type="{RT.HYPERLINK}" '
        'Target="https://example.org/note" TargetMode="External"/>'
    )
    stream = DocumentStream(
        name="notes.docx",
        stream=_docx_with_notes(footnote_body=note_body, footnote_rels=note_rels),
    )
    doc = (
        DocumentConverter(allowed_formats=[InputFormat.DOCX])
        .convert(stream, raises_on_error=True)
        .document
    )

    linked = [
        (item.text, str(item.hyperlink))
        for item in doc.texts
        if item.label == DocItemLabel.FOOTNOTE and item.hyperlink is not None
    ]
    assert linked == [("the source", "https://example.org/note")]
    markdown = doc.export_to_markdown(
        included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE}
    )
    assert "See [the source](https://example.org/note) Second line." in markdown


_MC_BODY_BLOCK = """
<mc:AlternateContent
    xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"
    xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"
    xmlns:w16se="http://schemas.microsoft.com/office/word/2015/wordml/symex">
  <mc:Choice Requires="{requires}">
    <w:p><w:r><w:t>CHOICE_BRANCH_ACTIVE</w:t></w:r></w:p>
    <w:p><w:r><w:t>LEGITIMATE_DUPLICATE_PARAGRAPH</w:t></w:r></w:p>
    <w:p><w:r><w:t>LEGITIMATE_DUPLICATE_PARAGRAPH</w:t></w:r></w:p>
  </mc:Choice>
  <mc:Fallback>
    <w:p><w:r><w:t>FALLBACK_LEGACY_BRANCH</w:t></w:r></w:p>
  </mc:Fallback>
</mc:AlternateContent>
"""


def _body_texts_around_alternate_content(tmp_path, requires: str) -> list[str]:
    document = Document()
    document.add_paragraph("Paragraph before AlternateContent")
    block = etree.fromstring(_MC_BODY_BLOCK.format(requires=requires))
    document.element.body.sectPr.addprevious(block)
    document.add_paragraph("Paragraph after AlternateContent")
    doc = _convert_built(document, tmp_path)
    return [item.text for item in doc.texts]


def test_body_level_alternate_content_reads_the_supported_choice(tmp_path):
    """A body-level ``mc:AlternateContent`` must not drop its paragraphs.

    Only the supported ``mc:Choice`` is read, so the legacy ``mc:Fallback``
    text does not appear and identical paragraphs in the Choice both stay.
    """
    texts = _body_texts_around_alternate_content(tmp_path, requires="wps")

    assert texts == [
        "Paragraph before AlternateContent",
        "CHOICE_BRANCH_ACTIVE",
        "LEGITIMATE_DUPLICATE_PARAGRAPH",
        "LEGITIMATE_DUPLICATE_PARAGRAPH",
        "Paragraph after AlternateContent",
    ]


def test_body_level_alternate_content_falls_back_when_choice_is_unsupported(
    tmp_path,
):
    """A Choice that requires an unknown namespace yields to ``mc:Fallback``."""
    texts = _body_texts_around_alternate_content(tmp_path, requires="w16se")

    assert texts == [
        "Paragraph before AlternateContent",
        "FALLBACK_LEGACY_BRANCH",
        "Paragraph after AlternateContent",
    ]


_MC_BODY_TEXTBOX_BLOCK = """
<mc:AlternateContent
    xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"
    xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"
    xmlns:v="urn:schemas-microsoft-com:vml">
  <mc:Choice Requires="wps">
    <w:p><w:r><wps:wsp><wps:txbx><w:txbxContent>
      <w:p><w:r><w:t>TEXTBOX_TEXT</w:t></w:r></w:p>
    </w:txbxContent></wps:txbx></wps:wsp></w:r></w:p>
  </mc:Choice>
  <mc:Fallback>
    <w:p><w:r><w:pict><v:shape><v:textbox><w:txbxContent>
      <w:p><w:r><w:t>TEXTBOX_TEXT</w:t></w:r></w:p>
    </w:txbxContent></v:textbox></v:shape></w:pict></w:r></w:p>
  </mc:Fallback>
</mc:AlternateContent>
"""


def test_body_level_alternate_content_reads_a_text_box_once(tmp_path):
    """A text box inside the chosen branch is read once, not once per detection pass.

    The text-box detection runs over a body child with descendant paths. If it runs on the
    ``mc:AlternateContent`` element and again on the Choice's own paragraph, the same text box is
    emitted twice.
    """
    document = Document()
    document.add_paragraph("before")
    block = etree.fromstring(_MC_BODY_TEXTBOX_BLOCK)
    document.element.body.sectPr.addprevious(block)
    document.add_paragraph("after")

    doc = _convert_built(document, tmp_path)

    texts = [item.text for item in doc.texts]
    # The paragraph that anchors a text box also gives an empty item, as it does outside
    # ``mc:AlternateContent``, so the check is that the text box itself is read once.
    assert texts.count("TEXTBOX_TEXT") == 1, texts
    assert texts[0] == "before"
    assert texts[-1] == "after"


def test_body_level_alternate_content_with_no_usable_branch_adds_nothing(tmp_path):
    """No supported Choice and no Fallback leaves the block out, rather than failing."""
    document = Document()
    document.add_paragraph("Paragraph before AlternateContent")
    block = etree.fromstring(_MC_BODY_BLOCK.format(requires="w16se"))
    mc_ns = "http://schemas.openxmlformats.org/markup-compatibility/2006"
    for fallback in block.findall(f"{{{mc_ns}}}Fallback"):
        block.remove(fallback)
    document.element.body.sectPr.addprevious(block)
    document.add_paragraph("Paragraph after AlternateContent")

    doc = _convert_built(document, tmp_path)

    assert [item.text for item in doc.texts] == [
        "Paragraph before AlternateContent",
        "Paragraph after AlternateContent",
    ]


def test_symbol_font_glyphs(docx_paths):
    """w:sym characters are kept and Symbol font text is mapped to Unicode."""
    name = "docx_symbol_font_glyphs.docx"
    path = next(item for item in docx_paths if item.name == name)
    doc = get_converter().convert(path).document

    # each paragraph is "<label>: <payload> end"
    payloads = {
        label: payload.removesuffix(" end")
        for item, _ in doc.iterate_items()
        if isinstance(item, TextItem)
        for label, payload in [item.text.split(": ", 1)]
    }

    # Symbol font text, stored as the PUA code point or as the plain byte
    assert payloads["T1 Symbol F0B7"] == "\N{BULLET}"
    assert payloads["T5 Symbol PUA greek"] == (
        "\N{GREEK SMALL LETTER ALPHA}\N{GREEK SMALL LETTER BETA}\N{GREEK SMALL LETTER PI}"
    )
    assert payloads["T6 Symbol ASCII greek"] == (
        "\N{GREEK SMALL LETTER ALPHA} \N{GREEK SMALL LETTER BETA} \N{GREEK SMALL LETTER PI}"
    )
    # w:sym is no longer dropped: mapped for Symbol, kept unchanged otherwise
    assert payloads["S2 sym Symbol F061"] == "\N{GREEK SMALL LETTER ALPHA}"
    assert payloads["S1 sym Wingdings F06C"] == "\uf06c"
    assert payloads["S3 sym Wingdings F0E8"] == "\uf0e8"
    # text in other fonts is unchanged
    assert payloads["T2 Wingdings F0A7"] == "\uf0a7"
    assert payloads["C1 Arial"] == "\N{LATIN SMALL LETTER E WITH ACUTE} a b p"


def _append_sym(paragraph, font: str, char: str) -> None:
    """Append a run with a ``w:sym`` element (Insert > Symbol in Word)."""
    run = paragraph.add_run()
    sym = OxmlElement("w:sym")
    sym.set(qn("w:font"), font)
    sym.set(qn("w:char"), char)
    run._r.append(sym)


def test_symbol_only_header_footer_is_kept(tmp_path):
    """A header or footer that holds only w:sym characters is not dropped."""
    docx_path = tmp_path / "symbol_only_header_footer.docx"
    document = Document()
    _append_sym(document.sections[0].header.paragraphs[0], "Symbol", "F0D3")
    _append_sym(document.sections[0].footer.paragraphs[0], "Wingdings", "F0FC")
    document.add_paragraph("body text")
    document.save(docx_path)

    doc = get_converter().convert(docx_path).document
    header_texts, footer_texts = _header_footer_texts(doc)

    assert header_texts == ["\N{COPYRIGHT SIGN}"]
    assert footer_texts == ["\uf0fc"]


def test_sym_with_invalid_char_is_skipped(tmp_path):
    """A w:sym with a missing or invalid w:char is skipped, not an error."""
    docx_path = tmp_path / "invalid_sym.docx"
    document = Document()
    paragraph = document.add_paragraph("a")
    _append_sym(paragraph, "Symbol", "zz")
    paragraph.add_run("b")
    paragraph.add_run()._r.append(OxmlElement("w:sym"))
    paragraph.add_run("c")
    document.save(docx_path)

    doc = get_converter().convert(docx_path).document
    texts = [item.text for item, _ in doc.iterate_items() if isinstance(item, TextItem)]

    assert texts == ["abc"]


def test_equation_next_to_symbol_font_text_is_kept(tmp_path):
    """An inline equation is kept when its paragraph or cell has Symbol text."""
    omath = (
        '<m:oMath xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
        "<m:r><m:t>x=1</m:t></m:r></m:oMath>"
    )
    docx_path = tmp_path / "equation_next_to_symbol.docx"
    document = Document()
    paragraph = document.add_paragraph("sym ")
    _append_sym(paragraph, "Symbol", "F061")
    paragraph._p.append(parse_xml(omath))
    sym_only_paragraph = document.add_paragraph()
    _append_sym(sym_only_paragraph, "Symbol", "F062")
    sym_only_paragraph._p.append(parse_xml(omath))
    table = document.add_table(rows=1, cols=2)
    cell_paragraph = table.cell(0, 0).paragraphs[0]
    cell_paragraph.add_run("a").font.name = "Symbol"
    cell_paragraph._p.append(parse_xml(omath))
    table.cell(0, 1).text = "b"
    document.save(docx_path)

    doc = get_converter().convert(docx_path).document

    texts = [(item.text, item.label) for item in doc.texts]
    assert ("sym \N{GREEK SMALL LETTER ALPHA}", DocItemLabel.TEXT) in texts
    assert ("\N{GREEK SMALL LETTER BETA}", DocItemLabel.TEXT) in texts
    formulas = [text for text, label in texts if label == DocItemLabel.FORMULA]
    assert formulas == ["x=1", "x=1"]
    cell_texts = [cell.text for cell in doc.tables[0].data.table_cells]
    assert cell_texts == ["\N{GREEK SMALL LETTER ALPHA}$x=1$", "b"]


def test_inline_unicode_equation_uses_math_mode(tmp_path: Path) -> None:
    omath = (
        '<m:oMath xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
        "<m:r><m:t>x→0</m:t></m:r></m:oMath>"
    )
    docx_path = tmp_path / "inline_unicode_equation.docx"
    document = Document()
    paragraph = document.add_paragraph("As ")
    paragraph._p.append(parse_xml(omath))
    paragraph.add_run(", the limit exists.")
    document.save(docx_path)

    doc = get_converter().convert(docx_path).document

    formulas = [item.text for item in doc.texts if item.label == DocItemLabel.FORMULA]
    assert formulas == [r"x \rightarrow 0"]
    assert r"As $x \rightarrow 0$, the limit exists." in doc.export_to_markdown()


@pytest.mark.parametrize(
    ("filename", "image_path"),
    [
        ("word_sample.docx", ".//a:blip"),
        ("docx_vml_images.docx", ".//w:pict"),
        ("drawingml.docx", ".//c:chart"),
    ],
)
@pytest.mark.parametrize("content", ["symbol", "equation"])
def test_image_paragraph_keeps_symbols_and_equations(
    tmp_path, filename, image_path, content
):
    """An image does not hide a paragraph whose text uses no ``w:t`` nodes."""
    document = Document(Path("tests/data/docx/sources") / filename)
    paragraph = next(p for p in document.paragraphs if p._p.xpath(image_path))
    # Keep the existing writer's image markup, relationship and package parts.
    for child in list(document.element.body):
        if child is not paragraph._p and child.tag != qn("w:sectPr"):
            document.element.body.remove(child)
    for node in paragraph._p.xpath(".//w:sym | .//m:oMath"):
        node.getparent().remove(node)
    if content == "symbol":
        _append_sym(paragraph, "Symbol", "F061")
        expected = (DocItemLabel.TEXT, "\N{GREEK SMALL LETTER ALPHA}")
    else:
        paragraph._p.append(
            parse_xml(
                '<m:oMath xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
                "<m:r><m:t>x=1</m:t></m:r></m:oMath>"
            )
        )
        expected = (DocItemLabel.FORMULA, "x=1")

    doc = _convert_built(document, tmp_path)

    assert doc.pictures
    assert [(item.label, item.text) for item in doc.texts].count(expected) == 1
    text = next(item for item in doc.texts if (item.label, item.text) == expected)
    assert text.parent.resolve(doc) is doc.body
    items = [item for item, _ in doc.iterate_items()]
    assert items.index(doc.pictures[-1]) < items.index(text)
    assert expected[1] in doc.export_to_markdown()


def test_image_paragraph_does_not_repeat_textbox_equation(tmp_path):
    """A text box's equation belongs to its own paragraph, not its anchor."""
    document = Document("tests/data/docx/sources/word_sample.docx")
    paragraph = next(p for p in document.paragraphs if p._p.xpath(".//a:blip"))
    for child in list(document.element.body):
        if child is not paragraph._p and child.tag != qn("w:sectPr"):
            document.element.body.remove(child)
    paragraph._p.append(
        parse_xml(
            '<w:r xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:v="urn:schemas-microsoft-com:vml" '
            'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
            '<w:pict><v:shape id="TextBox1" style="width:144pt;height:72pt">'
            "<v:textbox><w:txbxContent><w:p>"
            "<m:oMath><m:r><m:t>x=1</m:t></m:r></m:oMath>"
            "</w:p></w:txbxContent></v:textbox></v:shape></w:pict></w:r>"
        )
    )

    doc = _convert_built(document, tmp_path)

    formulas = [item for item in doc.texts if item.label == DocItemLabel.FORMULA]
    assert [item.text for item in formulas] == ["x=1"]
    assert formulas[0].parent.resolve(doc) is not doc.body


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("d", r"\left(x\right)"),
        ("acc", r"\hat{x}"),
        ("bar", r"\overline{x}"),
        ("groupChr", r"\underbrace{x}"),
    ],
)
def test_equation_without_optional_properties_uses_defaults(tmp_path, tag, expected):
    """An OMML element without its optional properties child uses the defaults."""
    omath_para = (
        '<m:oMathPara xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
        f"<m:oMath><m:{tag}><m:e><m:r><m:t>x</m:t></m:r></m:e></m:{tag}></m:oMath>"
        "</m:oMathPara>"
    )
    docx_path = tmp_path / f"equation_without_{tag}_properties.docx"
    document = Document()
    document.add_paragraph()._p.append(parse_xml(omath_para))
    document.save(docx_path)

    doc = get_converter().convert(docx_path).document

    assert [(item.label, item.text) for item in doc.texts] == [
        (DocItemLabel.FORMULA, expected)
    ]


@pytest.mark.parametrize(
    ("properties", "elements", "expected"),
    [
        ("", ["a", "b"], r"\left(a|b\right)"),
        (
            '<m:dPr><m:sepChr m:val=","/></m:dPr>',
            ["x", "y", "z"],
            r"\left(x,y,z\right)",
        ),
        (
            '<m:dPr><m:begChr m:val="{"/><m:endChr m:val="}"/></m:dPr>',
            ["a", "b"],
            r"\left\{a|b\right\}",
        ),
        ('<m:dPr><m:sepChr m:val=""/></m:dPr>', ["a", "b"], r"\left(ab\right)"),
    ],
    ids=["default-separator", "comma-separator", "braces", "empty-separator"],
)
def test_equation_delimiter_keeps_every_element(
    tmp_path, properties, elements, expected
):
    """A delimiter keeps each of its elements, with the separator between them."""
    content = "".join(f"<m:e><m:r><m:t>{text}</m:t></m:r></m:e>" for text in elements)
    omath_para = (
        '<m:oMathPara xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
        f"<m:oMath><m:d>{properties}{content}</m:d></m:oMath>"
        "</m:oMathPara>"
    )
    docx_path = tmp_path / "equation_delimiter.docx"
    document = Document()
    document.add_paragraph()._p.append(parse_xml(omath_para))
    document.save(docx_path)

    doc = get_converter().convert(docx_path).document

    assert [(item.label, item.text) for item in doc.texts] == [
        (DocItemLabel.FORMULA, expected)
    ]


def _convert_omath_xml(
    tmp_path: Path, filename: str, inner_xml: str
) -> DoclingDocument:
    omath_para = (
        '<m:oMathPara xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
        f"<m:oMath>{inner_xml}</m:oMath>"
        "</m:oMathPara>"
    )
    docx_path = tmp_path / filename
    document = Document()
    document.add_paragraph()._p.append(parse_xml(omath_para))
    document.save(docx_path)
    return get_converter().convert(docx_path).document


@pytest.mark.parametrize(
    ("inner_xml", "expected"),
    [
        (
            "<m:sPre>"
            "<m:sub><m:r><m:t>6</m:t></m:r></m:sub>"
            "<m:sup><m:r><m:t>14</m:t></m:r></m:sup>"
            "<m:e><m:r><m:t>C</m:t></m:r></m:e>"
            "</m:sPre>",
            r"{}_{6}^{14}C",
        ),
        (
            "<m:sPre>"
            "<m:sub><m:r><m:t>2</m:t></m:r></m:sub>"
            "<m:sup/>"
            "<m:e><m:r><m:t>F</m:t></m:r></m:e>"
            "</m:sPre>",
            r"{}_{2}F",
        ),
        (
            "<m:sPre>"
            "<m:sub/>"
            "<m:sup><m:r><m:t>14</m:t></m:r></m:sup>"
            "<m:e><m:r><m:t>C</m:t></m:r></m:e>"
            "</m:sPre>",
            r"{}^{14}C",
        ),
        (
            "<m:sPre><m:sub/><m:sup/><m:e><m:r><m:t>C</m:t></m:r></m:e></m:sPre>",
            "C",
        ),
        (
            "<m:sSub>"
            "<m:e><m:sPre><m:sub><m:r><m:t>2</m:t></m:r></m:sub><m:e><m:r><m:t>F</m:t></m:r></m:e></m:sPre></m:e>"
            "<m:sub><m:r><m:t>1</m:t></m:r></m:sub>"
            "</m:sSub>",
            r"{}_{2}F_{1}",
        ),
    ],
    ids=["sub-and-sup", "sub-only", "sup-only", "empty-scripts", "nested-with-ssub"],
)
def test_equation_pre_sub_superscript(tmp_path, inner_xml, expected):
    """OMML <m:sPre> renders pre-subscripts and pre-superscripts."""
    doc = _convert_omath_xml(tmp_path, "equation_spre.docx", inner_xml)
    assert [(item.label, item.text) for item in doc.texts] == [
        (DocItemLabel.FORMULA, expected)
    ]


@pytest.mark.parametrize(
    ("inner_xml", "expected"),
    [
        (
            '<m:groupChr><m:groupChrPr><m:pos m:val="top"/></m:groupChrPr>'
            "<m:e><m:r><m:t>x+y</m:t></m:r></m:e></m:groupChr>",
            r"\overbrace{x+y}",
        ),
        (
            '<m:groupChr><m:groupChrPr><m:pos m:val="bot"/></m:groupChrPr>'
            "<m:e><m:r><m:t>x+y</m:t></m:r></m:e></m:groupChr>",
            r"\underbrace{x+y}",
        ),
        (
            '<m:groupChr><m:groupChrPr><m:chr m:val="&#x2192;"/><m:pos m:val="top"/></m:groupChrPr>'
            "<m:e><m:r><m:t>a+b</m:t></m:r></m:e></m:groupChr>",
            r"\overrightarrow{a+b}",
        ),
        (
            '<m:groupChr><m:groupChrPr><m:chr m:val="&#x2192;"/></m:groupChrPr>'
            "<m:e><m:r><m:t>a+b</m:t></m:r></m:e></m:groupChr>",
            r"\underrightarrow{a+b}",
        ),
        (
            '<m:groupChr><m:groupChrPr><m:chr m:val="&#x2190;"/><m:pos m:val="bot"/></m:groupChrPr>'
            "<m:e><m:r><m:t>a+b</m:t></m:r></m:e></m:groupChr>",
            r"\underleftarrow{a+b}",
        ),
        (
            '<m:groupChr><m:groupChrPr><m:chr m:val="="/><m:pos m:val="top"/></m:groupChrPr>'
            "<m:e><m:r><m:t>a+b</m:t></m:r></m:e></m:groupChr>",
            r"\overset{=}{a+b}",
        ),
        (
            '<m:groupChr><m:groupChrPr><m:chr m:val="="/><m:pos m:val="bot"/></m:groupChrPr>'
            "<m:e><m:r><m:t>a+b</m:t></m:r></m:e></m:groupChr>",
            r"\underset{=}{a+b}",
        ),
        (
            '<m:groupChr><m:groupChrPr><m:chr m:val=""/></m:groupChrPr>'
            "<m:e><m:r><m:t>x</m:t></m:r></m:e></m:groupChr>",
            "x",
        ),
        (
            '<m:groupChr><m:groupChrPr><m:pos m:val="top"/></m:groupChrPr></m:groupChr>',
            r"\overbrace{}",
        ),
    ],
    ids=[
        "top-default-overbrace",
        "bot-default-underbrace",
        "top-right-arrow",
        "default-pos-right-arrow",
        "bot-left-arrow",
        "unmapped-top-overset",
        "unmapped-bot-underset",
        "empty-chr-keeps-base",
        "missing-base-top",
    ],
)
def test_equation_group_char_position_and_symbols(tmp_path, inner_xml, expected):
    """OMML <m:groupChr> respects pos, maps directional arrows, and keeps base on fallbacks."""
    doc = _convert_omath_xml(tmp_path, "equation_groupchr.docx", inner_xml)
    assert [(item.label, item.text) for item in doc.texts] == [
        (DocItemLabel.FORMULA, expected)
    ]


@pytest.mark.parametrize(
    ("inner_xml", "expected"),
    [
        (
            '<m:acc><m:accPr><m:chr m:val="&#x20EE;"/></m:accPr>'
            "<m:e><m:r><m:t>v</m:t></m:r></m:e></m:acc>",
            r"\underleftarrow{v}",
        ),
        (
            '<m:acc><m:accPr><m:chr m:val="^"/></m:accPr>'
            "<m:e><m:r><m:t>x</m:t></m:r></m:e></m:acc>",
            r"\hat{x}",
        ),
        (
            '<m:acc><m:accPr><m:chr m:val="&#x2192;"/></m:accPr>'
            "<m:e><m:r><m:t>v</m:t></m:r></m:e></m:acc>",
            r"\overrightarrow{v}",
        ),
        (
            '<m:acc><m:accPr><m:chr m:val="?"/></m:accPr>'
            "<m:e><m:r><m:t>x</m:t></m:r></m:e></m:acc>",
            r"\overset{?}{x}",
        ),
        (
            '<m:acc><m:accPr><m:chr m:val=""/></m:accPr>'
            "<m:e><m:r><m:t>x</m:t></m:r></m:e></m:acc>",
            "x",
        ),
        (
            "<m:acc><m:accPr/></m:acc>",
            r"\hat{}",
        ),
        (
            '<m:bar><m:barPr><m:pos m:val="unknown"/></m:barPr>'
            "<m:e><m:r><m:t>x</m:t></m:r></m:e></m:bar>",
            r"\overline{x}",
        ),
        (
            "<m:bar><m:barPr/></m:bar>",
            r"\overline{}",
        ),
    ],
    ids=[
        "acc-underleftarrow",
        "acc-ascii-circumflex",
        "acc-right-arrow",
        "acc-unmapped-overset",
        "acc-empty-chr",
        "acc-missing-base",
        "bar-unknown-pos",
        "bar-missing-base",
    ],
)
def test_equation_accent_and_bar_fallbacks(tmp_path, inner_xml, expected):
    """OMML <m:acc> and <m:bar> preserve bases and fall back cleanly."""
    doc = _convert_omath_xml(tmp_path, "equation_acc_bar.docx", inner_xml)
    assert [(item.label, item.text) for item in doc.texts] == [
        (DocItemLabel.FORMULA, expected)
    ]


@pytest.mark.parametrize(
    ("inner_xml", "expected"),
    [
        (
            '<m:d><m:dPr><m:begChr m:val="&#x2193;"/><m:endChr m:val="&#x2193;"/></m:dPr>'
            "<m:e><m:r><m:t>x</m:t></m:r></m:e></m:d>",
            r"\left\downarrow x\right\downarrow",
        ),
        (
            '<m:f><m:fPr><m:type m:val="unknown"/></m:fPr>'
            "<m:num><m:r><m:t>a</m:t></m:r></m:num>"
            "<m:den><m:r><m:t>b</m:t></m:r></m:den></m:f>",
            r"\frac{a}{b}",
        ),
        (
            "<m:f><m:num><m:r><m:t>a</m:t></m:r></m:num></m:f>",
            r"\frac{a}{}",
        ),
        (
            "<m:rad/>",
            r"\sqrt{}",
        ),
        (
            "<m:limUpp><m:e><m:r><m:t>x</m:t></m:r></m:e></m:limUpp>",
            r"\overset{}{x}",
        ),
    ],
    ids=[
        "delimiter-downarrow",
        "fraction-unknown-type",
        "fraction-missing-den",
        "radical-missing-base",
        "limupp-missing-lim",
    ],
)
def test_equation_delimiter_and_fraction_edge_cases(tmp_path, inner_xml, expected):
    """OMML delimiter, fraction, radical, and limit elements handle symbol fixes and missing children."""
    assert OMML_TEXT_MAP["\U0001d6ff"] == "\\delta "
    assert OMML_TEXT_MAP["\U0001d700"] == "\\varepsilon "
    assert OMML_TEXT_MAP["\U0001d707"] == "\\mu "
    assert OMML_TEXT_MAP["\U0001d708"] == "\\nu "
    assert OMML_TEXT_MAP["\U0001d70f"] == "\\tau "
    assert OMML_TEXT_MAP["\U0001d711"] == "\\varphi "
    assert OMML_TEXT_MAP["\U0001d716"] == "\\epsilon "
    assert OMML_TEXT_MAP["\U0001d719"] == "\\phi "

    doc = _convert_omath_xml(tmp_path, "equation_edge.docx", inner_xml)
    assert [(item.label, item.text) for item in doc.texts] == [
        (DocItemLabel.FORMULA, expected)
    ]


@pytest.mark.parametrize(
    ("border_box_xml", "expected"),
    [
        pytest.param(
            "<m:borderBox><m:e><m:r><m:t>E=mc^2</m:t></m:r></m:e></m:borderBox>",
            r"\boxed{E=mc^2}",
            id="default-box",
        ),
        pytest.param(
            '<m:borderBox><m:borderBoxPr><m:hideTop m:val="0"/></m:borderBoxPr>'
            "<m:e><m:f><m:num><m:r><m:t>a</m:t></m:r></m:num>"
            "<m:den><m:r><m:t>b</m:t></m:r></m:den></m:f></m:e></m:borderBox>",
            r"\boxed{\frac{a}{b}}",
            id="nested-fraction",
        ),
        pytest.param(
            '<m:borderBox><m:borderBoxPr><m:hideTop m:val="1"/></m:borderBoxPr>'
            "<m:e><m:r><m:t>x+1</m:t></m:r></m:e></m:borderBox>",
            r"\boxed{x+1}",
            id="partial-hidden-sides",
        ),
        pytest.param(
            "<m:borderBox><m:borderBoxPr>"
            '<m:hideTop m:val="1"/><m:hideBot m:val="1"/>'
            '<m:hideLeft m:val="1"/><m:hideRight m:val="1"/>'
            '<m:strikeBLTR m:val="1"/></m:borderBoxPr>'
            "<m:e><m:r><m:t>x+1</m:t></m:r></m:e></m:borderBox>",
            "x+1",
            id="all-sides-hidden-explicit",
        ),
        pytest.param(
            "<m:borderBox><m:borderBoxPr>"
            "<m:hideTop/><m:hideBot/><m:hideLeft/><m:hideRight/>"
            "</m:borderBoxPr>"
            "<m:e><m:r><m:t>x+1</m:t></m:r></m:e></m:borderBox>",
            "x+1",
            id="all-sides-hidden-implicit-on",
        ),
        pytest.param(
            "<m:r><m:t>a+</m:t></m:r><m:borderBox><m:e/></m:borderBox>",
            "a+",
            id="empty-border-box",
        ),
    ],
)
def test_equation_border_box_preserves_formula(
    tmp_path, border_box_xml: str, expected: str
):
    """A boxed formula keeps its expression as \\boxed{...} unless all sides are hidden."""
    omath_para = (
        '<m:oMathPara xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
        f"<m:oMath>{border_box_xml}</m:oMath>"
        "</m:oMathPara>"
    )
    docx_path = tmp_path / "equation_border_box.docx"
    document = Document()
    document.add_paragraph()._p.append(parse_xml(omath_para))
    document.save(docx_path)

    doc = get_converter().convert(docx_path).document

    assert [(item.label, item.text) for item in doc.texts] == [
        (DocItemLabel.FORMULA, expected)
    ]
    assert expected in doc.export_to_markdown()


def test_inline_border_box_equation_keeps_order_and_export(tmp_path):
    """An inline boxed equation stays in paragraph order instead of vanishing."""
    document = Document()
    paragraph = document.add_paragraph("Result: ")
    paragraph._p.append(
        parse_xml(
            '<m:oMath xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
            "<m:borderBox><m:e><m:r><m:t>x=42</m:t></m:r></m:e></m:borderBox>"
            "</m:oMath>"
        )
    )
    paragraph.add_run(" holds.")

    doc = _convert_built(document, tmp_path)

    assert [(item.label, item.text.strip()) for item in doc.texts] == [
        (DocItemLabel.TEXT, "Result:"),
        (DocItemLabel.FORMULA, r"\boxed{x=42}"),
        (DocItemLabel.TEXT, "holds."),
    ]
    markdown = doc.export_to_markdown()
    assert (
        markdown.index("Result:")
        < markdown.index(r"\boxed{x=42}")
        < markdown.index("holds.")
    )


def test_symbol_font_case_and_whitespace_resilience(tmp_path):
    """Symbol font detection handles case and whitespace variations defensively."""
    docx_path = tmp_path / "symbol_font_casing.docx"
    document = Document()
    p1 = document.add_paragraph()
    r1 = p1.add_run("a")
    r1.font.name = " symbol "
    p2 = document.add_paragraph()
    _append_sym(p2, " SYMBOL ", "F061")
    document.save(docx_path)

    doc = get_converter().convert(docx_path).document
    texts = [item.text for item, _ in doc.iterate_items() if isinstance(item, TextItem)]
    assert texts == ["\N{GREEK SMALL LETTER ALPHA}", "\N{GREEK SMALL LETTER ALPHA}"]


def _docx_with_xml_node(insert):
    """Build a DOCX with a heading, a two-run paragraph and a 1x2 table, then let
    ``insert`` add an XML comment or processing instruction to word/document.xml."""
    import zipfile
    from io import BytesIO

    doc = Document()
    doc.add_heading("Title", 1)
    paragraph = doc.add_paragraph("first run ")
    paragraph.add_run("second run")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "cell A"
    table.cell(0, 1).text = "cell B"
    buf = BytesIO()
    doc.save(buf)
    buf.seek(0)

    out = BytesIO()
    with zipfile.ZipFile(buf) as src, zipfile.ZipFile(out, "w") as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename == "word/document.xml":
                changed = insert(data)
                assert changed != data
                data = changed
            dst.writestr(info, data)
    out.seek(0)
    return out


_COMMENT = b"<!-- Created by docx4j 8.2.8 (Apache licensed) -->"


@pytest.mark.parametrize(
    "insert",
    [
        pytest.param(
            lambda x: x.replace(b"<w:body>", b"<w:body>" + _COMMENT, 1), id="body"
        ),
        pytest.param(
            lambda x: re.sub(rb"(<w:p>|<w:p [^>]*>)", rb"\1" + _COMMENT, x, count=1),
            id="paragraph",
        ),
        pytest.param(lambda x: x.replace(b"<w:r>", b"<w:r>" + _COMMENT, 1), id="run"),
        pytest.param(
            lambda x: x.replace(b"<w:tc>", b"<w:tc>" + _COMMENT, 1), id="table-cell"
        ),
        pytest.param(
            lambda x: re.sub(
                rb"(<w:tr[ >][^>]*>|<w:tr>)", rb"\1" + _COMMENT, x, count=1
            ),
            id="table-row",
        ),
        pytest.param(
            lambda x: x.replace(b"<w:body>", b"<w:body><?producer note?>", 1),
            id="processing-instruction",
        ),
    ],
)
def test_xml_comments_and_processing_instructions_keep_body_text(insert):
    """Regression test: an XML comment or processing instruction in the document
    part (docx4j writes one at the start of the body) used to fail the whole
    conversion with ``ValueError: Invalid input tag``, or drop the text of the
    table it was in."""
    stream = DocumentStream(name="xml_comment.docx", stream=_docx_with_xml_node(insert))
    converter = DocumentConverter(allowed_formats=[InputFormat.DOCX])
    result = converter.convert(stream, raises_on_error=True)
    markdown = result.document.export_to_markdown()
    for text in ("Title", "first run", "second run", "cell A", "cell B"):
        assert text in markdown


def test_xml_comment_text_goes_to_notes():
    """XML comments in the document part are kept in the NOTES layer, out of the
    body; blank comments and processing instructions are dropped."""

    def insert(data):
        data = data.replace(b"<w:body>", b"<w:body>" + _COMMENT + b"<!--   -->", 1)
        # indented, in a paragraph that keeps its whitespace, so the comment has a tail
        data = re.sub(
            rb"<w:p( [^>]*)?>",
            rb'<w:p\1 xml:space="preserve"><!-- indented -->\n  ',
            data,
            count=1,
        )
        data = data.replace(b">first run <", b">first <!-- inline -->run <", 1)
        return data.replace(b"<w:tc>", b"<w:tc><?producer note?>", 1)

    stream = DocumentStream(name="xml_comment.docx", stream=_docx_with_xml_node(insert))
    converter = DocumentConverter(allowed_formats=[InputFormat.DOCX])
    doc = converter.convert(stream, raises_on_error=True).document

    notes = [
        item.text
        for item, _ in doc.iterate_items(included_content_layers={ContentLayer.NOTES})
        if isinstance(item, TextItem)
    ]
    assert notes == ["Created by docx4j 8.2.8 (Apache licensed)", "indented", "inline"]
    markdown = doc.export_to_markdown()
    assert "# Title" in markdown
    assert "first run second run" in markdown
    assert "docx4j" not in markdown
    assert "indented" not in markdown
    assert "inline" not in markdown
    assert "producer" not in markdown


def test_xml_comments_in_footnotes_are_removed():
    """python-docx loads footnotes and endnotes as plain parts, which the backend
    parses itself: their XML comments and processing instructions are removed
    too, and dropped like those of the other parts."""
    body = (
        "<w:p><!-- note --><w:r><w:t>Smith, J. <!-- inline -->(2020).</w:t></w:r>"
        "<?producer note?><w:r><w:t> Example Study.</w:t></w:r></w:p>"
    )
    stream = DocumentStream(name="notes.docx", stream=_docx_with_notes(body))
    converter = DocumentConverter(allowed_formats=[InputFormat.DOCX])
    doc = converter.convert(stream, raises_on_error=True).document

    footnotes = [item.text for item in doc.texts if item.label == DocItemLabel.FOOTNOTE]
    assert footnotes == ["Smith, J. (2020). Example Study.", "An endnote body."]
    assert not [item for item in doc.texts if item.content_layer == ContentLayer.NOTES]


def test_xml_comments_in_charts_are_removed(monkeypatch):
    """python-docx loads a chart as a plain part, which the backend parses itself:
    its XML comments and processing instructions do not stop the chart's
    classification or drop its data."""
    import zipfile
    from io import BytesIO

    monkeypatch.setattr(
        msword_backend_module, "get_docx_to_pdf_converter", lambda: None
    )
    with zipfile.ZipFile(CHART_DOCX) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    chart_xml = entries["word/charts/chart1.xml"]
    for old, new in [
        (b"<c:plotArea>", b"<c:plotArea><!-- x --><?producer note?>"),
        (b"<c:v>4.3</c:v>", b"<c:v>4<!-- x -->.3</c:v>"),
    ]:
        assert chart_xml.count(old) == 1
        chart_xml = chart_xml.replace(old, new)
    entries["word/charts/chart1.xml"] = chart_xml
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    buffer.seek(0)

    stream = DocumentStream(name="chart.docx", stream=buffer)
    doc = _chart_converter(render_chart_images=False).convert(stream).document
    chart = _single_chart_picture(doc)

    assert (
        chart.meta.classification.predictions[0].class_name
        == PictureClassificationLabel.LINE_CHART
    )
    assert _grid_from_table_data(chart.meta.tabular_chart.chart_data) == (
        EXPECTED_CHART_GRID
    )


@pytest.mark.parametrize("depth", [1, 2])
def test_chart_category_levels(tmp_path: Path, depth: int):
    """Word charts keep every level of the same native DrawingML chart."""
    path = tmp_path / "category_levels.pptx"
    _save_category_levels(path, depth)
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("ppt/charts/chart1.xml").decode("utf-8")
    stream = DocumentStream(
        name="category_levels.docx", stream=_docx_with_chart_xml(lambda _: xml)
    )
    doc = _chart_converter(render_chart_images=False).convert(stream).document
    expected = (
        [["", "Sales"], ["North", "10"], ["South", "20"]]
        if depth == 1
        else [
            ["", "", "Sales"],
            ["North", "Retail", "10"],
            ["North", "Online", "20"],
            ["South", "Retail", "30"],
            ["South", "Online", "40"],
        ]
    )
    chart = _single_chart_picture(doc)
    assert _grid_from_table_data(chart.meta.tabular_chart.chart_data) == expected


_DOCX_MAIN_CONTENT_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
)
_ALT_MAIN_CONTENT_TYPES = [
    ("docm", "application/vnd.ms-word.document.macroEnabled.main+xml"),
    (
        "dotx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml",
    ),
    ("dotm", "application/vnd.ms-word.template.macroEnabledTemplate.main+xml"),
]


def _retag_main_part(source: Path, content_type: str) -> BytesIO:
    """Return the package at *source* with its main-part content type rewritten."""
    buffer = BytesIO()
    with (
        zipfile.ZipFile(source) as zin,
        zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zout,
    ):
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "[Content_Types].xml":
                text = data.decode("utf-8")
                assert _DOCX_MAIN_CONTENT_TYPE in text
                data = text.replace(_DOCX_MAIN_CONTENT_TYPE, content_type).encode(
                    "utf-8"
                )
            zout.writestr(info, data)
    buffer.seek(0)
    return buffer


@pytest.mark.parametrize(("suffix", "content_type"), _ALT_MAIN_CONTENT_TYPES)
def test_macro_and_template_packages_load(tmp_path, suffix, content_type):
    """A .docm/.dotx/.dotm is a valid Word package under another content type.

    python-docx only accepts the plain document part, so the backend has to
    rewrite the declaration before handing the package over.
    """
    source = Path("./tests/data/docx/sources/Transitional.docx")
    target = tmp_path / f"retagged.{suffix}"
    target.write_bytes(_retag_main_part(source, content_type).getvalue())

    # The raw loader keeps refusing it: the fix belongs to the backend, not to
    # python-docx, and this asserts the failure mode is the one being handled.
    with pytest.raises(ValueError, match="is not a Word file"):
        Document(str(target))

    loaded = MsWordDocumentBackend.load_msword_file(target, "hash")
    assert loaded is not None
    assert [p.text for p in loaded.paragraphs if p.text] or loaded.tables

    stream = BytesIO(target.read_bytes())
    assert MsWordDocumentBackend.load_msword_file(stream, "hash") is not None


def test_alt_main_part_detection_leaves_plain_docx_alone():
    """A plain .docx must not take the rewrite path."""
    import zipfile

    source = Path("./tests/data/docx/sources/Transitional.docx")
    with zipfile.ZipFile(source) as archive:
        assert (
            msword_backend_module._has_alt_main_part(
                archive, msword_backend_module._DEFAULT_ARCHIVE_LIMITS
            )
            is False
        )

    with zipfile.ZipFile(
        _retag_main_part(source, _ALT_MAIN_CONTENT_TYPES[0][1])
    ) as archive:
        assert (
            msword_backend_module._has_alt_main_part(
                archive, msword_backend_module._DEFAULT_ARCHIVE_LIMITS
            )
            is True
        )
