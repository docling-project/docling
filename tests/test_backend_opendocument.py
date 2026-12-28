# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for the OpenDocument Format (ODF) backends (ODT/ODS/ODP).

This module includes two types of tests:
1. Unit tests with fixtures built on the fly using `odfdo` to keep the suite
   small and make inputs obvious from the code.
2. End-to-end tests using binary ODF files from tests/data/odf/sources/ to verify
   complete conversion workflows including JSON, ITXT, and Markdown exports.
"""

from __future__ import annotations

import base64
import logging
import sys
import zipfile
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pytest
from docling_core.types.doc import (
    ContentLayer,
    DocItemLabel,
    FineRef,
    GroupLabel,
    ImageRefMode,
    InlineGroup,
    PictureClassificationLabel,
    PictureItem,
    RichTableCell,
    Script,
    TableItem,
    TextItem,
)
from PIL import Image

from docling.backend.opendocument_backend import (
    OdpDocumentBackend,
    OdsDocumentBackend,
    OdtDocumentBackend,
)
from docling.datamodel.backend_options import OdsBackendOptions
from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.document import ConversionResult, DoclingDocument, InputDocument
from docling.document_converter import DocumentConverter, OdsFormatOption
from tests.fakes.image_server import PNG_1X1, SERVER_IP, local_server, use_test_network

from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import verify_document, verify_export

pytest.importorskip("odfdo")
from odfdo import (
    Bookmark,
    Cell,
    Document as OdfDocument,
    DrawGroup,
    DrawPage,
    Element,
    Frame,
    Header,
    LineBreak,
    Link,
    List as OdfList,
    ListItem,
    Note,
    Paragraph,
    Row,
    Section,
    Spacer,
    Span,
    Style,
    Table,
)

pytestmark = pytest.mark.cross_platform

_log = logging.getLogger(__name__)

GENERATE = GEN_TEST_DATA


def _build_odt(path: Path) -> Path:
    doc = OdfDocument("text")
    body = doc.body
    body.clear()
    body.append(Header(1, "Title One"))
    body.append(Paragraph("An introductory paragraph."))
    body.append(Header(2, "Subsection"))
    lst = OdfList()
    lst.append(ListItem("First item"))
    lst.append(ListItem("Second item"))
    body.append(lst)
    tbl = Table("Demo", width=2, height=2)
    tbl.set_value("A1", "h1")
    tbl.set_value("B1", "h2")
    tbl.set_value("A2", "v1")
    tbl.set_value("B2", "v2")
    body.append(tbl)
    doc.save(str(path))
    return path


def _build_ods(path: Path) -> Path:
    doc = OdfDocument("spreadsheet")
    body = doc.body
    body.clear()
    sheet1 = Table("Sheet1", width=3, height=2)
    sheet1.set_value("A1", "a")
    sheet1.set_value("B1", "b")
    sheet1.set_value("C1", "c")
    sheet1.set_value("A2", 1)
    sheet1.set_value("B2", 2)
    sheet1.set_value("C2", 3)
    sheet2 = Table("Sheet2", width=2, height=2)
    sheet2.set_value("A1", "x")
    sheet2.set_value("B1", "y")
    body.append(sheet1)
    body.append(sheet2)
    doc.save(str(path))
    return path


def _build_odp(path: Path) -> Path:
    doc = OdfDocument("presentation")
    body = doc.body
    body.clear()
    page1 = DrawPage("page1", name="Slide One")
    page1.append(
        Frame.text_frame(
            ["Headline Slide"], size=("10cm", "2cm"), position=("1cm", "1cm")
        )
    )
    page1.append(
        Frame.text_frame(
            ["First bullet", "Second bullet"],
            size=("10cm", "5cm"),
            position=("1cm", "4cm"),
        )
    )
    body.append(page1)
    page2 = DrawPage("page2", name="Slide Two")
    page2.append(
        Frame.text_frame(
            ["Second Slide Heading"], size=("10cm", "2cm"), position=("1cm", "1cm")
        )
    )
    body.append(page2)
    doc.save(str(path))
    return path


@pytest.fixture(scope="module")
def odt_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build_odt(tmp_path_factory.mktemp("odf") / "demo.odt")


@pytest.fixture(scope="module")
def ods_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build_ods(tmp_path_factory.mktemp("odf") / "demo.ods")


@pytest.fixture(scope="module")
def odp_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build_odp(tmp_path_factory.mktemp("odf") / "demo.odp")


def test_odt_supported_formats():
    assert OdtDocumentBackend.supported_formats() == {InputFormat.ODT}
    assert OdsDocumentBackend.supported_formats() == {InputFormat.ODS}
    assert OdpDocumentBackend.supported_formats() == {InputFormat.ODP}
    assert OdtDocumentBackend.supports_pagination() is False
    assert OdsDocumentBackend.supports_pagination() is True
    assert OdpDocumentBackend.supports_pagination() is True


def test_odt_conversion(odt_path: Path):
    res = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(odt_path)
    doc = res.document

    assert [h.text for h in doc.texts if h.label == "section_header"] == [
        "Title One",
        "Subsection",
    ]
    assert any(t.text == "An introductory paragraph." for t in doc.texts)

    list_items = [t.text for t in doc.texts if t.label == "list_item"]
    assert list_items == ["First item", "Second item"]

    assert len(doc.tables) == 1
    table = doc.tables[0]
    assert table.data.num_rows == 2
    assert table.data.num_cols == 2
    cell_texts = {
        (c.start_row_offset_idx, c.start_col_offset_idx): c.text
        for c in table.data.table_cells
    }
    assert cell_texts == {(0, 0): "h1", (0, 1): "h2", (1, 0): "v1", (1, 1): "v2"}


def test_odt_section_content(tmp_path: Path):
    path = tmp_path / "section.odt"
    source = OdfDocument("text")
    body = source.body
    body.clear()

    section = Section(name="Section1")
    section.append(Header(1, "Heading inside section"))
    section.append(Paragraph("Paragraph inside section."))
    table = Table("Nested", width=2, height=1)
    table.set_value("A1", "left")
    table.set_value("B1", "right")
    section.append(table)
    body.append(section)
    source.save(str(path))

    result = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)

    assert [
        item.text for item in result.document.texts if item.label == "section_header"
    ] == ["Heading inside section"]
    assert any(
        item.text == "Paragraph inside section." for item in result.document.texts
    )
    assert len(result.document.tables) == 1
    assert [cell.text for cell in result.document.tables[0].data.table_cells] == [
        "left",
        "right",
    ]


def test_odt_section_preserves_split_list_continuation(tmp_path: Path):
    path = tmp_path / "section_split_list.odt"
    source = OdfDocument("text")
    body = source.body
    body.clear()

    section = Section(name="Section1")
    first = OdfList()
    first.append(ListItem("Outer"))
    section.append(first)

    continuation = OdfList()
    bridge = ListItem()
    nested = OdfList()
    nested.append(ListItem("Nested"))
    bridge.append(nested)
    continuation.append(bridge)
    section.append(continuation)
    body.append(section)
    source.save(str(path))

    result = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)
    list_items = [
        item
        for item, _level in result.document.iterate_items()
        if isinstance(item, TextItem) and item.label == "list_item"
    ]

    assert [item.text for item in list_items] == ["Outer", "Nested"]
    nested_group = list_items[1].parent.resolve(result.document)
    assert nested_group.parent == list_items[0].get_ref()


def test_odt_hidden_section_goes_to_invisible_layer(tmp_path: Path):
    """A hidden section (``text:display="none"``) is left out of the export.

    Its content, nested sections included, stays available in
    ``ContentLayer.INVISIBLE``, the same as a hidden ODS sheet or ODP slide.
    """
    path = tmp_path / "hidden_section.odt"
    source = OdfDocument("text")
    body = source.body
    body.clear()
    body.append(Paragraph("Question"))
    hidden = Section(name="Answers")
    hidden.set_attribute("text:display", "none")
    hidden.append(Header(1, "Answer key"))
    table = Table("Answers", width=1, height=1)
    table.set_value("A1", "42")
    hidden.append(table)
    nested = Section(name="Notes")
    nested.append(Paragraph("Nested note"))
    hidden.append(nested)
    body.append(hidden)
    shown = Section(name="Shown")
    shown.append(Paragraph("Shown section"))
    body.append(shown)
    source.save(str(path))

    document = (
        DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path).document
    )

    hidden_texts = [
        item.text
        for item, _ in document.iterate_items(
            included_content_layers={ContentLayer.INVISIBLE}
        )
        if isinstance(item, TextItem)
    ]
    assert document.export_to_markdown() == "Question\n\nShown section"
    assert hidden_texts == ["Answer key", "Nested note"]
    assert document.tables[0].content_layer == ContentLayer.INVISIBLE


def test_odt_hidden_text_is_left_out(tmp_path: Path):
    """Text with the Hidden font effect (``text:display="none"``) is left out.

    A hidden paragraph or heading goes to ``ContentLayer.INVISIBLE``. A hidden
    span, and hidden text in a list item or a table cell, is dropped. The
    setting is inherited from a parent style.
    """
    source = OdfDocument("text")
    source.body.clear()
    hidden_char = Style("text", name="Hidden")
    hidden_char.set_properties(area="text", **{"text:display": "none"})
    source.insert_style(hidden_char)
    hidden_run = Style("text", name="T1")
    hidden_run.set_properties(area="text", **{"text:display": "none"})
    source.insert_style(hidden_run, automatic=True)
    inherited_run = Style("text", name="T2", parent_style="Hidden")
    inherited_run.set_properties(area="text", **{"fo:font-weight": "bold"})
    source.insert_style(inherited_run, automatic=True)
    hidden_para = Style("paragraph", name="P1", parent_style="Standard")
    hidden_para.set_properties(area="text", **{"text:display": "none"})
    source.insert_style(hidden_para, automatic=True)

    paragraph = Paragraph("Shown start.")
    paragraph.append(Span(" Hidden run.", style="T1"))
    paragraph.append(Span(" Hidden by parent style.", style="T2"))
    paragraph.append(" Shown end.")
    source.body.append(paragraph)
    source.body.append(Paragraph("Hidden paragraph.", style="P1"))
    heading = Header(1, "Hidden heading")
    heading.set_attribute("text:style-name", "P1")
    source.body.append(heading)
    item_paragraph = Paragraph("Item")
    item_paragraph.append(Span(" hidden", style="T1"))
    item = ListItem()
    item.append(item_paragraph)
    odf_list = OdfList()
    odf_list.append(item)
    source.body.append(odf_list)
    run_cell = Cell()
    cell_paragraph = Paragraph("Shown cell")
    cell_paragraph.append(Span(" hidden", style="T1"))
    run_cell.append(cell_paragraph)
    paragraph_cell = Cell()
    paragraph_cell.append(Paragraph("Shown paragraph"))
    paragraph_cell.append(Paragraph("Hidden cell paragraph", style="P1"))
    row = Row()
    row.append(run_cell)
    row.append(paragraph_cell)
    table = Table("Table1")
    table.append(row)
    source.body.append(table)

    document = _convert_odt_source(source, tmp_path / "hidden_text.odt")

    hidden_texts = [
        item.text
        for item, _ in document.iterate_items(
            included_content_layers={ContentLayer.INVISIBLE}
        )
        if isinstance(item, TextItem)
    ]
    assert hidden_texts == ["Hidden paragraph.", "Hidden heading"]
    assert [cell.text for cell in document.tables[0].data.table_cells] == [
        "Shown cell",
        "Shown paragraph",
    ]
    assert document.export_to_markdown(compact_tables=True) == (
        "Shown start. Shown end.\n\n"
        "- Item\n\n"
        "| Shown cell | Shown paragraph |\n"
        "| - | - |"
    )


def test_ods_conversion(ods_path: Path):
    res = DocumentConverter(allowed_formats=[InputFormat.ODS]).convert(ods_path)
    doc = res.document

    assert len(doc.tables) == 2
    t1, t2 = doc.tables
    assert (t1.data.num_rows, t1.data.num_cols) == (2, 3)
    # Sheet2 only has data in the first row, so it should be trimmed to 1 row
    assert (t2.data.num_rows, t2.data.num_cols) == (1, 2)
    sheet1_cells = {
        (c.start_row_offset_idx, c.start_col_offset_idx): c.text
        for c in t1.data.table_cells
    }
    assert sheet1_cells[(0, 0)] == "a"
    assert sheet1_cells[(1, 2)] == "3"


def test_odp_conversion(odp_path: Path):
    res = DocumentConverter(allowed_formats=[InputFormat.ODP]).convert(odp_path)
    doc = res.document

    titles = [t.text for t in doc.texts if t.label == "title"]
    assert titles == ["Slide One", "Slide Two"]

    # Slide bodies should contribute these text items
    body_texts = {t.text for t in doc.texts if t.label == "text"}
    assert {
        "Headline Slide",
        "First bullet",
        "Second bullet",
        "Second Slide Heading",
    } <= body_texts


def test_ods_page_range(ods_path: Path):
    """page_range selects sheets, keeping their page numbers, as for XLSX."""
    res = DocumentConverter(allowed_formats=[InputFormat.ODS]).convert(
        ods_path, page_range=(2, 2)
    )
    doc = res.document

    assert set(doc.pages) == {2}
    assert [g.name for g in doc.groups] == ["sheet: Sheet2"]
    assert len(doc.tables) == 1


def test_odp_page_range(odp_path: Path):
    """page_range selects slides, as for PPTX."""
    res = DocumentConverter(allowed_formats=[InputFormat.ODP]).convert(
        odp_path, page_range=(2, 2)
    )
    doc = res.document

    texts = {t.text for t in doc.texts}
    assert "Second Slide Heading" in texts
    assert not {"Slide One", "Headline Slide", "First bullet"} & texts


@pytest.mark.parametrize(
    ("input_format", "document_type", "suffix"),
    [
        (InputFormat.ODT, "text", ".odt"),
        (InputFormat.ODP, "presentation", ".odp"),
    ],
)
def test_odf_preserves_text_after_inline_children(
    tmp_path: Path,
    input_format: InputFormat,
    document_type: str,
    suffix: str,
):
    path = tmp_path / f"inline_tail{suffix}"
    doc = OdfDocument(document_type)
    body = doc.body
    body.clear()

    paragraph = Paragraph("Lead")
    span = Span()
    span.append(Spacer())
    span.append("connective prose here")
    paragraph.append(span)
    paragraph.append(Bookmark("inline-marker"))
    paragraph.append(" bookmarked tail")
    paragraph.append(LineBreak())
    paragraph.append("next line")

    if input_format == InputFormat.ODT:
        body.append(paragraph)
    else:
        page = DrawPage("page1", name="Slide One")
        page.append(
            Frame.text_frame(
                paragraph,
                size=("10cm", "5cm"),
                position=("1cm", "1cm"),
            )
        )
        body.append(page)

    doc.save(str(path))

    result = DocumentConverter(allowed_formats=[input_format]).convert(path)
    text_items = [
        item.text for item in result.document.texts if item.label == DocItemLabel.TEXT
    ]

    assert text_items == ["Lead connective prose here bookmarked tail\nnext line"]


def test_ods_merged_cells(tmp_path: Path):
    path = tmp_path / "merged.ods"
    doc = OdfDocument("spreadsheet")
    body = doc.body
    body.clear()
    t = Table("S", width=3, height=3)
    t.set_value("A1", "merged")
    t.set_value("B1", "b")
    t.set_value("C1", "c")
    t.set_value("B2", "d")
    t.set_value("C2", "e")
    t.set_value("A3", "x")
    t.set_value("B3", "y")
    t.set_value("C3", "z")
    t.set_span([0, 0, 0, 1])  # A1 spans two rows
    body.append(t)
    doc.save(str(path))

    res = DocumentConverter(allowed_formats=[InputFormat.ODS]).convert(path)
    table = res.document.tables[0]
    anchor = next(
        c
        for c in table.data.table_cells
        if c.start_row_offset_idx == 0 and c.start_col_offset_idx == 0
    )
    assert anchor.row_span == 2
    assert anchor.col_span == 1
    assert anchor.text == "merged"


def test_ods_typed_cells_keep_their_displayed_text(tmp_path: Path):
    # A typed cell stores its value in office:*-value attributes and the text
    # the spreadsheet displays in text:p. The table shows the displayed text.
    path = tmp_path / "typed_cells.ods"
    doc = OdfDocument("spreadsheet")
    body = doc.body
    body.clear()
    t = Table("S", width=5, height=1)
    t.set_cell("A1", Cell(1 / 3, text="0.33", cell_type="float"))
    percentage = Cell(0.125, cell_type="percentage")
    # odfdo writes its own text for a percentage cell and ignores ``text``.
    percentage.get_element("text:p").text = "12.50%"
    t.set_cell("B1", percentage)
    t.set_cell(
        "C1", Cell(1234.5, text="$1,234.50", cell_type="currency", currency="USD")
    )
    t.set_cell("D1", Cell(True, text="TRUE", cell_type="boolean"))
    t.set_cell("E1", Cell(datetime(2024, 3, 5), text="03/05/24", cell_type="date"))
    body.append(t)
    doc.save(str(path))

    res = DocumentConverter(allowed_formats=[InputFormat.ODS]).convert(path)

    cells = res.document.tables[0].data.table_cells
    assert [c.text for c in cells] == [
        "0.33",
        "12.50%",
        "$1,234.50",
        "TRUE",
        "03/05/24",
    ]


def test_ods_oversized_spans_clamped_to_table_size(tmp_path: Path):
    # Declared spans far beyond the sheet must not size the table: it keeps the
    # shape of its real cells, and the spans stop at its edges.
    path = tmp_path / "oversized_spans.ods"
    doc = OdfDocument("spreadsheet")
    body = doc.body
    body.clear()
    t = Table("S", width=2, height=2)
    t.set_value("A1", "A")
    t.set_value("B1", "B")
    t.set_value("B2", "C")
    t.set_span([0, 0, 0, 1])  # A1 spans two rows, A2 becomes covered
    a1 = t.get_cell("A1")
    a1.set_attribute("table:number-rows-spanned", "100000000")
    t.set_cell("A1", a1)
    b1 = t.get_cell("B1")
    b1.set_attribute("table:number-columns-spanned", "3000000")
    t.set_cell("B1", b1)
    body.append(t)
    doc.save(str(path))

    res = DocumentConverter(allowed_formats=[InputFormat.ODS]).convert(path)

    assert len(res.document.tables) == 1
    data = res.document.tables[0].data
    assert (data.num_rows, data.num_cols) == (2, 2)
    assert [(c.text, c.row_span, c.col_span) for c in data.table_cells] == [
        ("A", 2, 1),
        ("B", 1, 1),
        ("C", 1, 1),
    ]


def test_odt_rich_table_cell_text(tmp_path: Path):
    path = tmp_path / "rich_table.odt"
    doc = OdfDocument("text")
    body = doc.body
    body.clear()

    table = Table("Rich", width=1, height=1)
    cell = table.get_cell("A1")
    cell.append(Paragraph("First paragraph"))
    lst = OdfList()
    lst.append(ListItem("Nested list item"))
    cell.append(lst)
    table.set_cell("A1", cell)
    body.append(table)
    doc.save(str(path))

    res = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)
    result_doc = res.document
    table = result_doc.tables[0]
    cell = table.data.table_cells[0]
    assert isinstance(cell, RichTableCell)
    assert cell.text == "First paragraph\nNested list item"

    group = cell.ref.resolve(result_doc)
    child_texts: list[str] = []
    for item, _level in result_doc.iterate_items(root=group):
        if isinstance(item, TextItem):
            child_texts.append(item.text)
    assert child_texts == ["First paragraph", "Nested list item"]


def test_ods_rich_table_cell_defines_data_bounds(tmp_path: Path):
    path = tmp_path / "rich_table.ods"
    doc = OdfDocument("spreadsheet")
    body = doc.body
    body.clear()

    table = Table("Rich", width=2, height=1)
    cell = table.get_cell("A1")
    cell.append(Paragraph("Rich title"))
    table.set_cell("A1", cell)
    table.set_value("B1", "plain")
    body.append(table)
    doc.save(str(path))

    res = DocumentConverter(allowed_formats=[InputFormat.ODS]).convert(path)
    result_doc = res.document
    table = result_doc.tables[0]
    cell_texts = {
        (c.start_row_offset_idx, c.start_col_offset_idx): c.text
        for c in table.data.table_cells
    }
    rich_cell = cell_texts[(0, 0)]
    assert table.data.num_cols == 2
    assert rich_cell == "Rich title"
    assert isinstance(table.data.table_cells[0], RichTableCell)
    assert cell_texts[(0, 1)] == "plain"


def test_ods_sheet_anchored_picture_is_kept(tmp_path: Path):
    # A picture anchored to the sheet is stored in <table:shapes>, not in a cell
    image_path = tmp_path / "sheet_image.png"
    Image.new("RGB", (2, 2), "red").save(image_path)

    path = tmp_path / "sheet_image.ods"
    doc = OdfDocument("spreadsheet")
    body = doc.body
    body.clear()

    table = Table("Sheet1", width=2, height=2)
    body.append(table)
    cell = table.get_cell("B2")
    cell.append(Frame.image_frame(doc.add_file(str(image_path)), size=("1cm", "1cm")))
    table.set_cell("B2", cell)
    shapes = Element.from_tag("table:shapes")
    shapes.append(
        Frame.image_frame(
            doc.add_file(str(image_path)), size=("1cm", "1cm"), position=("1cm", "1cm")
        )
    )
    table.insert(shapes, position=0)
    doc.save(str(path))

    pictures = DocumentConverter().convert(path).document.pictures
    # One picture from the cell and one from the sheet, neither of them twice
    assert len(pictures) == 2
    assert all(p.image is not None for p in pictures)


def test_ods_sheet_anchored_vector_picture_is_skipped(tmp_path: Path):
    # A vector picture cannot become a bitmap, so it is skipped like a cell picture
    image_path = tmp_path / "sheet_image.svg"
    image_path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="2" height="2">'
        '<rect width="2" height="2" fill="red"/></svg>'
    )

    path = tmp_path / "sheet_image_vector.ods"
    doc = OdfDocument("spreadsheet")
    body = doc.body
    body.clear()

    table = Table("Sheet1", width=1, height=1)
    body.append(table)
    shapes = Element.from_tag("table:shapes")
    shapes.append(
        Frame.image_frame(
            doc.add_file(str(image_path)), size=("1cm", "1cm"), position=("1cm", "1cm")
        )
    )
    table.insert(shapes, position=0)
    doc.save(str(path))

    result = DocumentConverter().convert(path)
    assert result.status == ConversionStatus.SUCCESS
    assert result.document.pictures == []


def test_ods_table_cell_image_creates_rich_cell_picture(tmp_path: Path):
    image_path = tmp_path / "cell_image.png"
    Image.new("RGB", (2, 2), "red").save(image_path)

    path = tmp_path / "image_cell.ods"
    doc = OdfDocument("spreadsheet")
    body = doc.body
    body.clear()

    table = Table("ImageCell", width=1, height=1)
    body.append(table)
    image_ref = doc.add_file(str(image_path))
    frame = Frame.image_frame(image_ref, size=("1cm", "1cm"))
    table.set_cell_image("A1", frame)
    doc.save(str(path))

    res = DocumentConverter(allowed_formats=[InputFormat.ODS]).convert(path)
    result_doc = res.document
    table = result_doc.tables[0]
    cell = table.data.table_cells[0]
    assert isinstance(cell, RichTableCell)

    group = cell.ref.resolve(result_doc)
    child_items = [child.resolve(result_doc) for child in group.children]
    pictures = [item for item in child_items if isinstance(item, PictureItem)]
    assert len(pictures) == 1
    assert pictures[0].image is not None


def _build_ods_with_cell_image_frame(path: Path, frame: Frame) -> Path:
    doc = OdfDocument("spreadsheet")
    body = doc.body
    body.clear()
    table = Table("ImageCell", width=1, height=1)
    row = Row()
    cell = Cell()
    cell.append(frame)
    row.append_cell(cell)
    table.append_row(row)
    body.append(table)
    doc.save(str(path))
    return path


def _rich_cell_pictures(result_doc: DoclingDocument) -> list[PictureItem]:
    table = result_doc.tables[0]
    cell = table.data.table_cells[0]
    assert isinstance(cell, RichTableCell)
    group = cell.ref.resolve(result_doc)
    child_items = [child.resolve(result_doc) for child in group.children]
    return [item for item in child_items if isinstance(item, PictureItem)]


def test_ods_table_cell_data_uri_image_creates_rich_cell_picture(tmp_path: Path):
    data_uri = "data:image/png;base64," + base64.b64encode(PNG_1X1).decode("ascii")
    frame = Frame.image_frame(data_uri, size=("1cm", "1cm"))
    img_el = frame.get_element("draw:image")
    assert img_el is not None
    img_el.set_attribute("draw:mime-type", "image/png")

    path = _build_ods_with_cell_image_frame(tmp_path / "data_uri_cell.ods", frame)

    res = DocumentConverter(allowed_formats=[InputFormat.ODS]).convert(path)
    pictures = _rich_cell_pictures(res.document)
    assert len(pictures) == 1
    assert pictures[0].image is not None


def test_ods_table_cell_remote_image_respects_enable_remote_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    use_test_network(monkeypatch, {"images.test": [SERVER_IP]})
    with local_server() as server:
        server.files = {"/cell.png": PNG_1X1}
        frame = Frame.image_frame(
            server.url("images.test", "/cell.png"), size=("1cm", "1cm")
        )
        path = _build_ods_with_cell_image_frame(tmp_path / "remote_cell.ods", frame)

        blocked = DocumentConverter(
            allowed_formats=[InputFormat.ODS],
            format_options={
                InputFormat.ODS: OdsFormatOption(
                    backend_options=OdsBackendOptions(enable_remote_fetch=False)
                )
            },
        ).convert(path)
        assert server.paths() == []
        assert _rich_cell_pictures(blocked.document) == []

        allowed = DocumentConverter(
            allowed_formats=[InputFormat.ODS],
            format_options={
                InputFormat.ODS: OdsFormatOption(
                    backend_options=OdsBackendOptions(enable_remote_fetch=True)
                )
            },
        ).convert(path)
        assert server.paths() == ["/cell.png"]
        pictures = _rich_cell_pictures(allowed.document)
        assert len(pictures) == 1
        assert pictures[0].image is not None


@pytest.mark.parametrize("kind", ["odt", "odp", "ods"])
def test_cmyk_picture_is_kept(tmp_path: Path, kind: str):
    # PNG can't store CMYK, so the picture must be converted rather than dropped.
    image_path = tmp_path / "cmyk.jpg"
    Image.new("CMYK", (200, 100), (0, 255, 255, 0)).save(image_path, format="JPEG")

    doc = OdfDocument(
        {"odt": "text", "odp": "presentation", "ods": "spreadsheet"}[kind]
    )
    body = doc.body
    body.clear()
    frame = Frame.image_frame(doc.add_file(str(image_path)), size=("2cm", "1cm"))
    if kind == "odt":
        paragraph = Paragraph("")
        paragraph.append(frame)
        body.append(paragraph)
    elif kind == "odp":
        page = DrawPage("page1")
        page.append(frame)
        body.append(page)
    else:
        table = Table("Sheet1", width=1, height=1)
        body.append(table)
        cell = table.get_cell("A1")
        cell.append(frame)
        table.set_cell("A1", cell)
    path = tmp_path / f"cmyk.{kind}"
    doc.save(str(path))

    pictures = DocumentConverter().convert(path).document.pictures
    assert len(pictures) == 1
    image = pictures[0].image
    assert image is not None
    assert image.pil_image is not None
    assert image.pil_image.size == (200, 100)
    assert image.pil_image.convert("RGB").getpixel((0, 0)) == (255, 0, 0)


def test_odt_ordered_nested_list(tmp_path: Path):
    path = tmp_path / "ordered_nested.odt"
    doc = OdfDocument("text")
    body = doc.body
    body.clear()

    style = Style("list", name="Numbered")
    style.set_level_style(1, num_format="1", suffix=".")
    style.set_level_style(2, num_format="1", suffix=")")
    doc.insert_style(style)

    outer = OdfList(style="Numbered")
    first = ListItem()
    first.append(Paragraph("One"))
    nested = OdfList(style="Numbered")
    nested.append(ListItem("Nested one"))
    first.append(nested)
    outer.append(first)
    outer.append(ListItem("Two"))
    body.append(outer)
    doc.save(str(path))

    res = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)
    list_items = [
        item
        for item, _level in res.document.iterate_items()
        if isinstance(item, TextItem) and item.label == "list_item"
    ]

    assert [(item.text, item.enumerated, item.marker) for item in list_items] == [
        ("One", True, "1."),
        ("Nested one", True, "1)"),
        ("Two", True, "2."),
    ]
    nested_group = list_items[1].parent.resolve(res.document)
    assert nested_group.parent == list_items[0].get_ref()


@pytest.mark.parametrize(
    ("attributes", "item_count", "expected_markers"),
    [
        pytest.param(
            {"style:num-format": "a", "style:num-suffix": "."},
            4,
            ["a.", "b.", "c.", "d."],
            id="lower_letter",
        ),
        pytest.param(
            {"style:num-format": "a"},
            4,
            ["a.", "b.", "c.", "d."],
            id="letter_default_suffix",
        ),
        pytest.param(
            {"style:num-format": "a", "style:num-prefix": "("},
            4,
            ["(a", "(b", "(c", "(d"],
            id="prefix_without_suffix",
        ),
        pytest.param(
            {
                "style:num-format": "A",
                "style:num-prefix": "(",
                "style:num-suffix": ")",
            },
            4,
            ["(A)", "(B)", "(C)", "(D)"],
            id="upper_letter_prefix",
        ),
        pytest.param(
            {"style:num-format": "i", "style:num-suffix": "."},
            4,
            ["i.", "ii.", "iii.", "iv."],
            id="lower_roman",
        ),
        pytest.param(
            {"style:num-format": "I", "style:num-suffix": "."},
            4,
            ["I.", "II.", "III.", "IV."],
            id="upper_roman",
        ),
        pytest.param(
            {
                "style:num-format": "i",
                "style:num-suffix": ".",
                "text:start-value": "4",
            },
            4,
            ["iv.", "v.", "vi.", "vii."],
            id="roman_start_value",
        ),
        pytest.param(
            {"style:num-format": "a", "style:num-suffix": "."},
            28,
            [f"{chr(ord('a') + index)}." for index in range(26)] + ["aa.", "ab."],
            id="letters_past_z",
        ),
        pytest.param(
            {
                "style:num-format": "a",
                "style:num-suffix": ".",
                "style:num-letter-sync": "true",
            },
            28,
            [f"{chr(ord('a') + index)}." for index in range(26)] + ["aa.", "bb."],
            id="letters_past_z_letter_sync",
        ),
        pytest.param(
            {"fo:num-format": "A", "style:num-suffix": "."},
            4,
            ["1.", "2.", "3.", "4."],
            id="fo_num_format_ignored",
        ),
        pytest.param(
            {
                "style:num-format": "i",
                "style:num-suffix": ".",
                "text:start-value": "9" * 30,
            },
            2,
            [f"{'9' * 30}.", f"{int('9' * 30) + 1}."],
            id="roman_hostile_start_value",
        ),
    ],
)
def test_odt_list_marker_follows_num_format(
    tmp_path: Path,
    attributes: dict[str, str],
    item_count: int,
    expected_markers: list[str],
):
    path = tmp_path / "list_marker.odt"
    doc = OdfDocument("text")
    doc.body.clear()
    style = Style("list", name="Numbered")
    style.set_level_style(1, num_format="1", suffix=".")
    level_style = style.get_level_style(1)
    level_style.del_attribute("fo:num-format")
    level_style.del_attribute("style:num-suffix")
    for name, value in attributes.items():
        level_style.set_attribute(name, value)
    doc.insert_style(style)

    odf_list = OdfList(style="Numbered")
    for index in range(1, item_count + 1):
        odf_list.append(ListItem(f"item {index}"))
    doc.body.append(odf_list)
    doc.save(str(path))

    result = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)
    list_items = [
        item
        for item, _level in result.document.iterate_items()
        if isinstance(item, TextItem) and item.label == "list_item"
    ]

    assert [(item.text, item.enumerated, item.marker) for item in list_items] == [
        (f"item {index}", True, marker)
        for index, marker in enumerate(expected_markers, start=1)
    ]


def test_odt_text_document_nested_lists():
    path = Path("tests/data/odf/sources/text_document_01.odt")

    res = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)
    list_items = [
        item
        for item, _level in res.document.iterate_items()
        if isinstance(item, TextItem) and item.label == "list_item"
    ]

    assert [(item.text, item.enumerated, item.marker) for item in list_items] == [
        ("numbered list 1", True, "1."),
        ("numbered list 2", True, "2."),
        ("bullet list 2.1", False, ""),
        ("bullet list 2.2", False, ""),
        ("bullet list 2.2.1", False, ""),
        ("bullet list 2.3", False, ""),
        ("numbered list 3", True, "3."),
        ("bullet list 3.0.1", False, ""),
    ]

    item_by_text = {item.text: item for item in list_items}
    parent_group_2_1 = item_by_text["bullet list 2.1"].parent.resolve(res.document)
    parent_group_2_2_1 = item_by_text["bullet list 2.2.1"].parent.resolve(res.document)
    parent_group_3_0_1 = item_by_text["bullet list 3.0.1"].parent.resolve(res.document)

    assert parent_group_2_1.parent == item_by_text["numbered list 2"].get_ref()
    assert parent_group_2_2_1.parent == item_by_text["bullet list 2.2"].get_ref()
    assert parent_group_3_0_1.parent == item_by_text["numbered list 3"].get_ref()


def test_odt_list_item_with_only_an_image_has_no_text(tmp_path: Path):
    """A list item takes its text from the text runs, as a paragraph does. So an
    item with only a footnote, or only an image or a chart with no alt text, gets
    no text. The item keeps its number and its nested list. The footnote body is
    a footnote item. The image and the chart are the ones of text_document_02.odt."""
    source = OdfDocument("tests/data/odf/sources/text_document_02.odt")
    style = Style("list", name="Numbered")
    style.set_level_style(1, num_format="1", suffix=".")
    style.set_level_style(2, num_format="1", suffix=")")
    source.insert_style(style)
    body = source.body
    frames = {frame.name: frame.clone for frame in body.get_frames()}
    body.clear()
    image, chart, footnote = Paragraph(), Paragraph(), Paragraph()
    image.append(frames["Image1"])
    chart.append(frames["Object1"])
    footnote.append(Note(citation="1", body="Note body."))
    nested = OdfList(style="Numbered")
    nested.append(ListItem("Nested one"))
    odf_list = OdfList(style="Numbered")
    for children in [
        [Paragraph("First")],
        [image],
        [chart],
        [footnote],
        [image.clone, nested],
        [Paragraph("Last")],
    ]:
        item = ListItem()
        for child in children:
            item.append(child)
        odf_list.append(item)
    body.append(odf_list)
    path = tmp_path / "list_item_with_only_an_image.odt"
    source.save(str(path))

    document = (
        DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path).document
    )
    list_items = [
        item
        for item, _level in document.iterate_items()
        if isinstance(item, TextItem) and item.label == "list_item"
    ]

    assert [(item.text, item.enumerated, item.marker) for item in list_items] == [
        ("First", True, "1."),
        ("", True, "2."),
        ("", True, "3."),
        ("", True, "4."),
        ("", True, "5."),
        ("Nested one", True, "1)"),
        ("Last", True, "6."),
    ]
    nested_group = list_items[5].parent.resolve(document)
    assert nested_group.parent == list_items[4].get_ref()
    assert [
        item.text for item in document.texts if item.label == DocItemLabel.FOOTNOTE
    ] == ["Note body."]


def test_odt_text_document_title_and_subtitle():
    path = Path("tests/data/odf/sources/text_document_01.odt")

    res = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)

    titles = [item.text for item in res.document.texts if item.label == "title"]
    level_1_headings = [
        item.text
        for item in res.document.texts
        if item.label == "section_header" and item.level == 1
    ]

    assert titles == ["Title"]
    assert level_1_headings == ["Subtitle", "heading level 1.0"]


def test_odt_text_document_text_formatting():
    path = Path("tests/data/odf/sources/text_document_01.odt")

    res = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)
    formatted_by_text = {
        item.text: item.formatting for item in res.document.texts if item.formatting
    }

    assert formatted_by_text["Lorem Ipsum is not simply random text"].bold
    assert formatted_by_text[
        "a Latin professor at Hampden-Sydney College in Virginia"
    ].italic
    assert formatted_by_text[
        "and going through the cites of the word in classical literature"
    ].underline
    assert formatted_by_text["The Extremes of Good and Evil"].strikethrough

    markdown = res.document.export_to_markdown(compact_tables=True)
    assert "**Lorem Ipsum is not simply random text**" in markdown
    assert "*a Latin professor at Hampden-Sydney College in Virginia*" in markdown
    assert "~~The Extremes of Good and Evil~~" in markdown


def test_odt_hyperlink_preserved(tmp_path: Path):
    path = tmp_path / "hyperlink.odt"
    doc = OdfDocument("text")
    body = doc.body
    body.clear()

    paragraph = Paragraph("Watch ")
    paragraph.append(Link(url="https://example.com/talk", text="the example talk"))
    paragraph.append(Span(" for context."))
    body.append(paragraph)
    doc.save(str(path))

    res = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)

    assert [
        (
            item.text,
            str(item.hyperlink) if item.hyperlink is not None else None,
        )
        for item in res.document.texts
    ] == [
        ("Watch ", None),
        ("the example talk", "https://example.com/talk"),
        (" for context.", None),
    ]
    assert res.document.export_to_markdown().strip() == (
        "Watch [the example talk](https://example.com/talk) for context."
    )
    assert "example.com/talk" in res.document.model_dump_json()


def test_odt_footnote_recovered_not_spliced(tmp_path: Path):
    """A footnote's body text must not be spliced into the citing sentence, and
    must not be silently dropped either.

    Regression test: ``_odf_text_runs`` used to have no special case for
    ``text:note``, so it recursed into the note's citation and body exactly like
    any other inline span, concatenating an arbitrary-length footnote body
    straight into the middle of the paragraph that cited it - corrupting the
    reading-order text rather than merely losing content.
    """
    path = tmp_path / "footnote.odt"
    doc = OdfDocument("text")
    body = doc.body
    body.clear()

    paragraph = Paragraph("Sentence before the marker")
    paragraph.append(
        Note(
            citation="1",
            body="This is the footnote body text that should not vanish.",
        )
    )
    paragraph.append(Span(" and sentence after the marker."))
    body.append(paragraph)
    doc.save(str(path))

    res = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)

    body_texts = [
        item.text for item in res.document.texts if item.label != DocItemLabel.FOOTNOTE
    ]
    assert body_texts == [
        "Sentence before the marker and sentence after the marker."
    ], "the footnote body must not be spliced into the citing paragraph"

    footnote_texts = [
        item.text for item in res.document.texts if item.label == DocItemLabel.FOOTNOTE
    ]
    assert footnote_texts == [
        "This is the footnote body text that should not vanish."
    ], "the footnote body must be recovered, not silently dropped"


def test_odt_footnote_in_table_cell_is_not_spliced(tmp_path: Path):
    """A footnote cited in a table cell stays out of the cell text, as it does in
    a paragraph. Its body is a footnote item."""
    path = tmp_path / "table_footnote.odt"
    source = OdfDocument("text")
    body = source.body
    body.clear()
    body.append(
        Element.from_tag(
            '<table:table table:name="T"><table:table-row>'
            "<table:table-cell><text:p>Year</text:p></table:table-cell>"
            "<table:table-cell><text:p>Revenue</text:p></table:table-cell>"
            "</table:table-row><table:table-row>"
            "<table:table-cell><text:p>2024</text:p></table:table-cell>"
            "<table:table-cell><text:p>42 EUR"
            '<text:note text:id="n1" text:note-class="footnote">'
            "<text:note-citation>1</text:note-citation>"
            "<text:note-body><text:p>Audited figures.</text:p></text:note-body>"
            "</text:note></text:p></table:table-cell>"
            "</table:table-row></table:table>"
        )
    )
    source.save(str(path))

    document = (
        DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path).document
    )

    assert [cell.text for cell in document.tables[0].data.table_cells] == [
        "Year",
        "Revenue",
        "2024",
        "42 EUR",
    ]
    assert [
        item.text for item in document.texts if item.label == DocItemLabel.FOOTNOTE
    ] == ["Audited figures."]


def test_odt_annotation_becomes_comment_not_body_text(tmp_path: Path):
    """A comment (office:annotation), as LibreOffice Writer saves it, must not be
    spliced into the paragraph, footnote or table cell that anchors it. A reply
    joins the thread of the comment it answers, also when the reply comes first.
    Each thread is a child of the item made from the paragraph of its first
    comment, or of the root when that paragraph makes no item. A comment on
    text deleted in a tracked change is dropped with that text."""

    def annotation(
        attributes: str,
        author: str,
        initials: str,
        text: str,
        initials_tag: str = "meta:creator-initials",
    ) -> str:
        return (
            f"<office:annotation {attributes}>"
            f"<dc:creator>{author}</dc:creator>"
            "<dc:date>2024-01-15T10:00:00</dc:date>"
            f"<{initials_tag}>{initials}</{initials_tag}>"
            f"<text:p>{text}</text:p></office:annotation>"
        )

    comment = annotation('office:name="c1"', "Ann Reviewer", "AR", "Source?")
    # LibreOffice writes loext:sender-initials when it saves as ODF 1.2.
    reply = annotation(
        'office:name="c2" loext:parent-name="c1"',
        "Bo Writer",
        "BW",
        "Added below.",
        initials_tag="loext:sender-initials",
    )
    cell_comment = annotation('office:name="c3"', "Ann Reviewer", "AR", "Cell remark")
    cell_reply = annotation(
        'office:name="c6" loext:parent-name="c3"', "Bo Writer", "BW", "Fixed."
    )
    deleted_comment = annotation('office:name="c4"', "Bo Writer", "BW", "Gone")
    note_comment = annotation('office:name="c5"', "Ann Reviewer", "AR", "Which year?")
    unnamed = [annotation("", "Cy Editor", "CE", f"Note {n}") for n in (1, 2)]
    # A reply to a reply, saved before the comments it answers, and a second
    # reply saved after them.
    chain = [
        annotation(
            'office:name="d3" loext:parent-name="d2"', "Ann Reviewer", "AR", "Done."
        ),
        annotation(
            'office:name="d2" loext:parent-name="d1"', "Bo Writer", "BW", "Why?"
        ),
        annotation('office:name="d1"', "Ann Reviewer", "AR", "Split this."),
        annotation(
            'office:name="d4" loext:parent-name="d1"', "Cy Editor", "CE", "Agreed."
        ),
    ]
    cycle = [
        annotation('office:name="e1" loext:parent-name="e2"', "Bo Writer", "BW", "A"),
        annotation('office:name="e2" loext:parent-name="e1"', "Bo Writer", "BW", "B"),
    ]
    heading_comment = annotation('office:name="h1"', "Ann Reviewer", "AR", "Rename")
    number_comment = annotation('office:name="t1"', "Bo Writer", "BW", "Check")
    item_comment = annotation('office:name="l1"', "Ann Reviewer", "AR", "Too vague")
    link_comment = annotation('office:name="k1"', "Bo Writer", "BW", "Dead link?")
    empty_comment = annotation('office:name="p1"', "Cy Editor", "CE", "Add text")
    box_comment = annotation('office:name="b1"', "Bo Writer", "BW", "In a box")
    footnote = (
        '<text:note text:id="n1" text:note-class="footnote">'
        "<text:note-citation>1</text:note-citation>"
        f"<text:note-body><text:p>Source: {note_comment}annual report.</text:p>"
        "</text:note-body></text:note>"
    )

    path = tmp_path / "annotation.odt"
    source = OdfDocument("text")
    body = source.body
    body.clear()
    body.append(
        Element.from_tag(
            '<text:tracked-changes><text:changed-region text:id="ct1">'
            f"<text:deletion><text:p>Old{deleted_comment}</text:p></text:deletion>"
            "</text:changed-region></text:tracked-changes>"
        )
    )
    body.append(
        Element.from_tag(
            f'<text:h text:outline-level="1">Budget{heading_comment}</text:h>'
        )
    )
    body.append(
        Element.from_tag(
            f"<text:p>The total is {comment}{reply}42 EUR"
            f'<office:annotation-end office:name="c1"/> this year.{footnote}</text:p>'
        )
    )
    body.append(
        Element.from_tag(
            '<table:table table:name="T"><table:table-row>'
            f"<table:table-cell><text:p>Key{cell_reply}</text:p></table:table-cell>"
            f"<table:table-cell><text:p>Val{cell_comment}</text:p></table:table-cell>"
            '<table:table-cell office:value-type="float" office:value="42">'
            f"<text:p>42{number_comment}</text:p></table:table-cell>"
            "</table:table-row></table:table>"
        )
    )
    body.append(
        Element.from_tag(
            "<text:list><text:list-item>"
            f"<text:p>First item{item_comment}</text:p>"
            "</text:list-item></text:list>"
        )
    )
    body.append(
        Element.from_tag(
            f"<text:p>More{''.join(unnamed + chain + cycle)} text.</text:p>"
        )
    )
    # A hyperlink splits the paragraph into an InlineGroup of runs.
    body.append(
        Element.from_tag(
            '<text:p>Read <text:a xlink:href="https://example.com/">the report'
            f"</text:a>{link_comment}</text:p>"
        )
    )
    body.append(Element.from_tag(f"<text:p>{empty_comment}</text:p>"))
    # The walk skips a text box, so this thread goes to the root at the end.
    body.append(
        Element.from_tag(
            '<draw:frame text:anchor-type="page"><draw:text-box>'
            f"<text:p>Boxed{box_comment}</text:p></draw:text-box></draw:frame>"
        )
    )
    source.save(str(path))

    document = (
        DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path).document
    )

    assert document.export_to_markdown() == (
        "## Budget\n\nThe total is 42 EUR this year.\n\n"
        "| Key   | Val   | 42   |\n|-------|-------|------|\n\n"
        "- First item\n\nMore text.\n\nRead [the report](https://example.com/)"
    )
    assert [
        item.text for item in document.texts if item.label == DocItemLabel.FOOTNOTE
    ] == ["Source: annual report."]
    comment_groups = [
        group for group in document.groups if group.label == GroupLabel.COMMENT_SECTION
    ]
    assert {group.content_layer for group in comment_groups} == {ContentLayer.NOTES}
    threads = [
        [child.resolve(document).text for child in group.children]
        for group in comment_groups
    ]
    assert threads == [
        ["[author: Ann Reviewer (AR), time: 2024-01-15T10:00:00]: Rename"],
        [
            "[author: Ann Reviewer (AR), time: 2024-01-15T10:00:00]: Source?",
            "[author: Bo Writer (BW), time: 2024-01-15T10:00:00]: Added below.",
        ],
        [
            "[author: Ann Reviewer (AR), time: 2024-01-15T10:00:00]: Cell remark",
            "[author: Bo Writer (BW), time: 2024-01-15T10:00:00]: Fixed.",
        ],
        ["[author: Bo Writer (BW), time: 2024-01-15T10:00:00]: Check"],
        ["[author: Ann Reviewer (AR), time: 2024-01-15T10:00:00]: Too vague"],
        ["[author: Cy Editor (CE), time: 2024-01-15T10:00:00]: Note 1"],
        ["[author: Cy Editor (CE), time: 2024-01-15T10:00:00]: Note 2"],
        [
            "[author: Ann Reviewer (AR), time: 2024-01-15T10:00:00]: Split this.",
            "[author: Bo Writer (BW), time: 2024-01-15T10:00:00]: Why?",
            "[author: Ann Reviewer (AR), time: 2024-01-15T10:00:00]: Done.",
            "[author: Cy Editor (CE), time: 2024-01-15T10:00:00]: Agreed.",
        ],
        [
            "[author: Bo Writer (BW), time: 2024-01-15T10:00:00]: A",
            "[author: Bo Writer (BW), time: 2024-01-15T10:00:00]: B",
        ],
        ["[author: Bo Writer (BW), time: 2024-01-15T10:00:00]: Dead link?"],
        ["[author: Cy Editor (CE), time: 2024-01-15T10:00:00]: Add text"],
        ["[author: Ann Reviewer (AR), time: 2024-01-15T10:00:00]: Which year?"],
        ["[author: Bo Writer (BW), time: 2024-01-15T10:00:00]: In a box"],
    ]
    parents = [group.parent.resolve(document) for group in comment_groups]
    assert [
        parent.text if isinstance(parent, TextItem) else parent.self_ref
        for parent in parents
    ] == [
        "Budget",
        "The total is 42 EUR this year.",
        "Val",
        "#/tables/0",
        "First item",
        "More text.",
        "More text.",
        "More text.",
        "More text.",
        "#/groups/12",
        "#/body",
        "Source: annual report.",
        "#/body",
    ]
    assert isinstance(parents[9], InlineGroup)
    # As in the DOCX backend, the annotated item refers to its comment groups.
    for group, parent in zip(comment_groups, parents):
        if isinstance(parent, (TextItem, TableItem)):
            assert FineRef(cref=group.self_ref) in parent.comments


@pytest.mark.parametrize(
    ("kind", "expected_label", "expected_markdown"),
    [
        ("heading", DocItemLabel.SECTION_HEADER, "###"),
        ("title", DocItemLabel.TITLE, "#"),
        ("subtitle", DocItemLabel.SECTION_HEADER, "##"),
    ],
)
def test_odt_preserves_hyperlinks_in_block_text(
    tmp_path: Path,
    kind: str,
    expected_label: DocItemLabel,
    expected_markdown: str,
):
    path = tmp_path / f"linked_{kind}.odt"
    source = OdfDocument("text")
    body = source.body
    body.clear()

    block = Header(2) if kind == "heading" else Paragraph(style=kind.capitalize())
    block.append("Read ")
    block.append(Link(url="#details", text="details"))
    block.append(" now")
    body.append(block)
    source.save(str(path))

    result = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)
    semantic_items = [
        item for item in result.document.texts if item.label == expected_label
    ]

    assert len(semantic_items) == 1
    semantic_item = semantic_items[0]
    assert semantic_item.text == ""
    assert len(semantic_item.children) == 1

    inline_group = semantic_item.children[0].resolve(result.document)
    assert isinstance(inline_group, InlineGroup)
    inline_items = [child.resolve(result.document) for child in inline_group.children]
    assert [
        (
            item.text,
            str(item.hyperlink) if item.hyperlink is not None else None,
        )
        for item in inline_items
    ] == [("Read ", None), ("details", "#details"), (" now", None)]
    assert result.document.export_to_markdown().strip() == (
        f"{expected_markdown} Read [details](#details) now"
    )


def test_odt_preserves_linked_list_item_target(tmp_path: Path):
    path = tmp_path / "linked_list_item.odt"
    source = OdfDocument("text")
    body = source.body
    body.clear()

    paragraph = Paragraph()
    paragraph.append(Link(url="list-target.odt#part", text="linked list item"))
    list_item = ListItem()
    list_item.append(paragraph)
    odf_list = OdfList()
    odf_list.append(list_item)
    body.append(odf_list)
    source.save(str(path))

    result = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)
    list_items = [
        item for item in result.document.texts if item.label == DocItemLabel.LIST_ITEM
    ]

    assert [
        (
            item.text,
            str(item.hyperlink) if item.hyperlink is not None else None,
        )
        for item in list_items
    ] == [("linked list item", "list-target.odt#part")]
    assert result.document.export_to_markdown().strip() == (
        "- [linked list item](list-target.odt#part)"
    )


@pytest.mark.parametrize(
    ("href", "expected_hyperlink", "expected_markdown"),
    [
        ("   ", None, "linked text"),
        ("http://[::1", None, "linked text"),
        ("http://", None, "linked text"),
        ("http:", None, "linked text"),
        ("guide.odt#part", "guide.odt#part", "[linked text](guide.odt#part)"),
        ("#part", "#part", "[linked text](#part)"),
    ],
)
def test_odt_classifies_hyperlink_targets(
    tmp_path: Path,
    href: str,
    expected_hyperlink: str | None,
    expected_markdown: str,
):
    path = tmp_path / "hyperlink_target.odt"
    source = OdfDocument("text")
    body = source.body
    body.clear()

    paragraph = Paragraph()
    paragraph.append(Link(url=href, text="linked text"))
    body.append(paragraph)
    source.save(str(path))

    result = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)

    assert len(result.document.texts) == 1
    text_item = result.document.texts[0]
    assert text_item.text == "linked text"
    assert (
        str(text_item.hyperlink) if text_item.hyperlink is not None else None
    ) == expected_hyperlink
    assert result.document.export_to_markdown().strip() == expected_markdown


def test_odt_link_without_href_does_not_crash(tmp_path: Path):
    path = tmp_path / "link_without_href.odt"
    source = OdfDocument("text")
    body = source.body
    body.clear()

    paragraph = Paragraph("Before ")
    # A text:a element missing xlink:href entirely (malformed/hand-edited
    # markup) - odfdo's own Link always sets the attribute, so build the raw
    # element to exercise the case where the attribute is absent.
    raw_link = Element.from_tag("text:a")
    raw_link.text = "malformed link"
    paragraph.append(raw_link)
    paragraph.append(" after")
    body.append(paragraph)
    source.save(str(path))

    result = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)

    assert [
        (
            item.text,
            str(item.hyperlink) if item.hyperlink is not None else None,
        )
        for item in result.document.texts
    ] == [("Before malformed link after", None)]


def test_odt_empty_heading_produces_no_item(tmp_path: Path):
    path = tmp_path / "empty_heading.odt"
    source = OdfDocument("text")
    body = source.body
    body.clear()

    body.append(Header(2))
    body.append(Paragraph("Real content"))
    source.save(str(path))

    result = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)

    headings = [
        item
        for item in result.document.texts
        if item.label == DocItemLabel.SECTION_HEADER
    ]
    assert headings == []
    assert [item.text for item in result.document.texts] == ["Real content"]


def test_odt_text_document_script_formatting():
    path = Path("tests/data/odf/sources/text_document_01.odt")

    res = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)
    formula_runs = [
        item for item in res.document.texts if item.text in {"X", "2", " + Y", " = Z"}
    ]

    assert [
        (item.text, item.formatting.script if item.formatting else None)
        for item in formula_runs
    ] == [
        ("X", None),
        ("2", Script.SUPER),
        (" + Y", None),
        ("2", Script.SUB),
        (" = Z", None),
    ]


def test_odt_text_document_embedded_chart():
    path = Path("tests/data/odf/sources/text_document_02.odt")

    res = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)
    charts = [
        item
        for item in res.document.pictures
        if isinstance(item, PictureItem)
        and item.meta is not None
        and item.meta.tabular_chart is not None
    ]

    assert len(charts) == 1
    chart = charts[0]
    assert chart.label == "picture"
    assert chart.meta is not None
    assert chart.meta.classification is not None
    assert (
        chart.meta.classification.predictions[0].class_name
        == PictureClassificationLabel.BAR_CHART
    )
    assert chart.meta.tabular_chart is not None

    # This fixture's chart carries no <chart:title>: the title stays unset and
    # no caption is invented for it.
    assert chart.meta.tabular_chart.title is None
    assert not chart.captions

    table_data = chart.meta.tabular_chart.chart_data
    assert table_data.num_rows == 5
    assert table_data.num_cols == 4
    cell_texts = {
        (cell.start_row_offset_idx, cell.start_col_offset_idx): cell.text
        for cell in table_data.table_cells
    }
    assert cell_texts[(0, 1)] == "Column 1"
    assert cell_texts[(1, 0)] == "Row 1"
    assert cell_texts[(1, 1)] == "9.1"
    assert cell_texts[(4, 3)] == "6.2"


def test_odt_embedded_chart_title_is_read(tmp_path: Path):
    """An embedded chart's own chart:title reaches the meta and a caption.

    The PowerPoint backend emits a native chart's title as a text item, but the
    ODF backend read only the chart's local table, so a chart embedded in an ODP
    or ODT lost its title entirely. The title is injected here rather than added
    as a new binary fixture, so the chart keeps the structure the sources already
    exercise.
    """
    source = Path("tests/data/odf/sources/text_document_02.odt")
    path = tmp_path / "chart_with_title.odt"
    with (
        zipfile.ZipFile(source) as src,
        zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as dst,
    ):
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "Object 1/content.xml":
                text = data.decode("utf-8")
                # chart:title is a child of chart:chart, so it goes right after
                # the opening tag.
                start = text.index("<chart:chart")
                end = text.index(">", start) + 1
                text = (
                    text[:end]
                    + "<chart:title><text:p>Chart Title</text:p></chart:title>"
                    + text[end:]
                )
                data = text.encode("utf-8")
            dst.writestr(item, data)

    res = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)
    charts = [
        item
        for item in res.document.pictures
        if item.meta is not None and item.meta.tabular_chart is not None
    ]

    assert len(charts) == 1
    assert charts[0].meta.tabular_chart.title == "Chart Title"

    captions = [
        item for item in res.document.texts if item.label == DocItemLabel.CAPTION
    ]
    assert [item.text for item in captions] == ["Chart Title"]
    assert charts[0].caption_text(res.document) == "Chart Title"


def test_odt_dangling_embedded_object_is_skipped(tmp_path: Path):
    """A draw:object whose part is missing must not abort the conversion."""
    path = tmp_path / "dangling_object.odt"
    source = OdfDocument("text")
    body = source.body
    body.clear()
    body.append(Paragraph("Before the dangling object."))
    frame = Frame(name="dangling", size=("6cm", "4cm"))
    frame.append(Element.from_tag('<draw:object xlink:href="./Object 1"/>'))
    body.append(frame)
    body.append(Paragraph("After the dangling object."))
    source.save(str(path))

    result = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)

    texts = [item.text for item in result.document.texts]
    assert "Before the dangling object." in texts
    assert "After the dangling object." in texts
    assert result.document.pictures == []


def test_odt_text_document_embedded_bitmap_image():
    path = Path("tests/data/odf/sources/text_document_02.odt")

    res = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)
    bitmap_pictures = [
        item
        for item in res.document.pictures
        if isinstance(item, PictureItem)
        and item.image is not None
        and (item.meta is None or item.meta.tabular_chart is None)
    ]

    assert len(bitmap_pictures) == 1


def test_odt_table_cell_image_creates_rich_cell_picture(tmp_path: Path):
    image_path = tmp_path / "cell_image.png"
    Image.new("RGB", (2, 2), "red").save(image_path)

    path = tmp_path / "image_cell.odt"
    doc = OdfDocument("text")
    body = doc.body
    body.clear()

    table = Table("ImageCell", width=1, height=1)
    cell = table.get_cell("A1")
    image_ref = doc.add_file(str(image_path))
    cell.append(Frame.image_frame(image_ref, size=("1cm", "1cm")))
    table.set_cell("A1", cell)
    body.append(table)
    doc.save(str(path))

    res = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)
    table = res.document.tables[0]
    cell = table.data.table_cells[0]
    assert isinstance(cell, RichTableCell)

    group = cell.ref.resolve(res.document)
    child_items = [child.resolve(res.document) for child in group.children]
    pictures = [item for item in child_items if isinstance(item, PictureItem)]
    assert len(pictures) == 1
    assert pictures[0].image is not None


def _rich_cell_descendants(doc: DoclingDocument, cell: RichTableCell):
    group = cell.ref.resolve(doc)
    return [
        item
        for item, _level in doc.iterate_items(root=group)
        if item.get_ref() != group.get_ref()
    ]


def test_odt_text_document_rich_table_cells():
    path = Path("tests/data/odf/sources/text_document_03.odt")

    res = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path)
    rich_cells = [
        cell
        for table in res.document.tables
        for cell in table.data.table_cells
        if isinstance(cell, RichTableCell)
    ]

    list_cell = next(
        cell
        for cell in rich_cells
        if cell.text == "This is a list:\nA First\nA Second\nA Third"
    )
    list_descendants = _rich_cell_descendants(res.document, list_cell)
    assert any(
        isinstance(item, TextItem) and item.text == "This is a list:"
        for item in list_descendants
    )
    assert [
        item.text
        for item in list_descendants
        if getattr(item, "label", None) == "list_item"
    ] == ["A First", "A Second", "A Third"]

    multi_paragraph_cell = next(
        cell
        for cell in rich_cells
        if cell.text == "This is a paragraph\nThis is another paragraph"
    )
    multi_paragraph_texts = [
        item.text
        for item in _rich_cell_descendants(res.document, multi_paragraph_cell)
        if isinstance(item, TextItem)
    ]
    assert multi_paragraph_texts == [
        "This is a paragraph",
        "This is another paragraph",
    ]

    nested_table_cell = next(
        cell for cell in rich_cells if cell.text.startswith("Rich cell\nA nested table")
    )
    assert any(
        isinstance(item, TableItem)
        for item in _rich_cell_descendants(res.document, nested_table_cell)
    )

    picture_cell = next(
        cell for cell in rich_cells if cell.text == "Text and picture\nOwner avatar"
    )
    picture_descendants = _rich_cell_descendants(res.document, picture_cell)
    assert any(
        isinstance(item, TextItem) and item.text == "Text and picture"
        for item in picture_descendants
    )
    assert any(
        isinstance(item, PictureItem) and item.image is not None
        for item in picture_descendants
    )
    assert all("(Pictures/" not in cell.text for cell in rich_cells)


def test_odp_textbox_text_formatting(tmp_path: Path):
    path = tmp_path / "formatted_text.odp"
    doc = OdfDocument("presentation")
    body = doc.body
    body.clear()

    for name, props in {
        "Bold": {"fo:font-weight": "bold"},
        "Italic": {"fo:font-style": "italic"},
        "Underline": {"style:text-underline-style": "solid"},
        "Strike": {"style:text-line-through-style": "solid"},
    }.items():
        style = Style("text", name=name)
        style.set_properties(props)
        doc.insert_style(style)

    paragraph = Paragraph()
    paragraph.append(Span("bold", style="Bold"))
    paragraph.append(Span(" "))
    paragraph.append(Span("italic", style="Italic"))
    paragraph.append(Span(" "))
    paragraph.append(Span("underline", style="Underline"))
    paragraph.append(Span(" "))
    paragraph.append(Span("strike", style="Strike"))

    page = DrawPage("page1", name="Slide One")
    page.append(
        Frame.text_frame(
            paragraph,
            size=("10cm", "5cm"),
            position=("1cm", "1cm"),
        )
    )
    body.append(page)
    doc.save(str(path))

    res = DocumentConverter(allowed_formats=[InputFormat.ODP]).convert(path)
    formatted_by_text = {
        item.text: item.formatting for item in res.document.texts if item.formatting
    }

    assert formatted_by_text["bold"].bold
    assert formatted_by_text["italic"].italic
    assert formatted_by_text["underline"].underline
    assert formatted_by_text["strike"].strikethrough


def test_odp_nested_textbox_list(tmp_path: Path):
    path = tmp_path / "nested_list.odp"
    doc = OdfDocument("presentation")
    body = doc.body
    body.clear()

    page = DrawPage("page1", name="Slide One")
    outer = OdfList()
    first = ListItem()
    first.append(Paragraph("Outer"))
    nested = OdfList()
    nested.append(ListItem("Nested"))
    first.append(nested)
    outer.append(first)
    page.append(
        Frame.text_frame(
            outer,
            size=("10cm", "5cm"),
            position=("1cm", "1cm"),
        )
    )
    body.append(page)
    doc.save(str(path))

    res = DocumentConverter(allowed_formats=[InputFormat.ODP]).convert(path)
    list_items = [
        item
        for item, _level in res.document.iterate_items()
        if isinstance(item, TextItem) and item.label == "list_item"
    ]

    assert [item.text for item in list_items] == ["Outer", "Nested"]
    nested_group = list_items[1].parent.resolve(res.document)
    assert nested_group.parent == list_items[0].get_ref()


def test_odp_grouped_shapes_keep_their_text(tmp_path: Path):
    path = tmp_path / "grouped_shapes.odp"
    doc = OdfDocument("presentation")
    body = doc.body
    body.clear()

    def shape(text: str) -> Element:
        return Element.from_tag(
            '<draw:custom-shape svg:width="6cm" svg:height="2cm">'
            f"<text:p>{text}</text:p>"
            '<draw:enhanced-geometry draw:type="rectangle"/></draw:custom-shape>'
        )

    page = DrawPage("page1", name="Slide One")
    page.append(
        Frame.text_frame("Before", size=("10cm", "2cm"), position=("1cm", "1cm"))
    )
    group = DrawGroup()
    group.append(shape("Grouped shape"))
    group.append(
        Frame.text_frame("Grouped frame", size=("6cm", "2cm"), position=("1cm", "4cm"))
    )
    inner = DrawGroup()
    inner.append(shape("Nested group"))
    group.append(inner)
    page.append(group)
    page.append(shape("After"))
    body.append(page)
    doc.save(str(path))

    res = DocumentConverter(allowed_formats=[InputFormat.ODP]).convert(path)
    texts = [
        item.text
        for item, _level in res.document.iterate_items()
        if isinstance(item, TextItem) and item.label == "text"
    ]

    assert texts == [
        "Before",
        "Grouped shape",
        "Grouped frame",
        "Nested group",
        "After",
    ]


def test_odp_presentation_with_mixed_slide_content():
    path = Path("tests/data/odf/sources/odf_presentation_02.odp")

    res = DocumentConverter(allowed_formats=[InputFormat.ODP]).convert(path)
    doc = res.document

    titles = [item.text for item in doc.texts if item.label == "title"]
    assert titles == [
        "Text",
        "Chart",
        "Table",
        "Photo",
        "Complex list",
        "Table with pictures",
    ]

    assert any(
        isinstance(item, TextItem)
        and item.label == "text"
        and item.text.startswith("Lorem ipsum dolor sit amet")
        for item in doc.texts
    )
    assert any(
        isinstance(item, PictureItem)
        and item.meta is not None
        and item.meta.tabular_chart is not None
        for item in doc.pictures
    )
    slides = {group.name: group for group in doc.groups if group.name is not None}
    assert any(
        isinstance(item, PictureItem) and item.image is not None
        for item, _level in doc.iterate_items(root=slides["slide-3"])
    )
    assert any(
        isinstance(item, PictureItem) and item.image is not None
        for item, _level in doc.iterate_items(root=slides["slide-5"])
    )
    assert any(
        table.data.num_rows == 1
        and table.data.num_cols == 1
        and table.data.table_cells[0].text == ""
        for table in doc.tables
    )


def test_odt_mime_detection_without_extension(odt_path: Path):
    # No filename extension forces the conversion pipeline to detect the format
    # by inspecting the zip contents (mimetype file).
    data = odt_path.read_bytes()
    stream = DocumentStream(name="anonymous_blob", stream=BytesIO(data))
    res = DocumentConverter().convert(stream)
    assert res.input.format == InputFormat.ODT


def test_invalid_odf_document_type(tmp_path: Path, odt_path: Path):
    in_doc = InputDocument(
        path_or_stream=odt_path,
        format=InputFormat.ODS,
        backend=OdsDocumentBackend,
        filename=odt_path.name,
    )
    assert not in_doc.valid


@pytest.fixture(scope="module")
def odf_paths() -> list[Path]:
    """Collect all ODF files from tests/data/odf directory."""
    directory = Path("./tests/data/odf/sources/")

    # List all ODF files (odt, ods, odp) in the directory
    odf_files = sorted(directory.glob("*.od[tsp]"))

    return odf_files


@pytest.fixture(scope="module")
def odf_documents(odf_paths) -> list[tuple[Path, DoclingDocument]]:
    """Convert all ODF files and return documents with their groundtruth paths."""
    documents: list[tuple[Path, DoclingDocument]] = []

    converter = DocumentConverter(
        allowed_formats=[InputFormat.ODT, InputFormat.ODS, InputFormat.ODP]
    )

    for odf_path in odf_paths:
        _log.debug(f"converting {odf_path}")

        gt_path = odf_path.parent.parent / "groundtruth" / odf_path.name

        conv_result: ConversionResult = converter.convert(odf_path)

        doc: DoclingDocument = conv_result.document

        assert doc, f"Failed to convert document from file {odf_path}"
        documents.append((gt_path, doc))

    return documents


def _test_e2e_odf_conversions_impl(odf_documents: list[tuple[Path, DoclingDocument]]):
    """Test end-to-end ODF conversions including JSON, HTML, ITXT, and Markdown exports."""
    for gt_path, doc in odf_documents:
        # Export to Markdown
        pred_md: str = doc.export_to_markdown(compact_tables=True)
        assert verify_export(pred_md, str(gt_path) + ".md", generate=GENERATE), (
            f"export to markdown failed on {gt_path}"
        )

        # Export to indented text
        pred_itxt: str = doc._export_to_indented_text(
            max_text_len=70, explicit_tables=False
        )
        assert verify_export(
            pred_itxt, str(gt_path) + ".itxt", generate=GENERATE, fuzzy=True
        ), f"export to indented-text failed on {gt_path}"

        # Export to HTML
        pred_html: str = doc.export_to_html(image_mode=ImageRefMode.EMBEDDED)
        assert verify_export(pred_html, str(gt_path) + ".html", generate=GENERATE), (
            f"export to html failed on {gt_path}"
        )

        # Verify DoclingDocument JSON
        assert verify_document(
            doc, str(gt_path) + ".json", generate=GENERATE, fuzzy=True
        ), f"DoclingDocument verification failed on {gt_path}"


def test_e2e_odf_conversions(odf_documents):
    """Test end-to-end conversions for all ODF files."""
    _test_e2e_odf_conversions_impl(odf_documents)


def test_ods_singleton_with_formatting_or_link_stays_a_table(tmp_path: Path):
    from docling.datamodel.backend_options import OdsBackendOptions
    from docling.document_converter import OdsFormatOption

    source = OdfDocument("spreadsheet")
    source.body.clear()
    bold_style = Style("text", name="bold_style")
    bold_style.set_properties(area="text", **{"fo:font-weight": "bold"})
    source.insert_style(bold_style, automatic=True)

    bold_paragraph = Paragraph()
    bold_paragraph.append(Span("bold", style="bold_style"))
    link_paragraph = Paragraph()
    link_paragraph.append(Link("https://example.com/", text="site"))
    plain_paragraph = Paragraph()
    plain_paragraph.append(Span("span", style="no_such_style"))

    sheet = Table("Sheet1", width=1, height=7)
    for name, paragraph in (
        ("A1", bold_paragraph),
        ("A3", link_paragraph),
        ("A5", plain_paragraph),
    ):
        cell = Cell()
        cell.set_attribute("office:value-type", "string")
        cell.append(paragraph)
        sheet.set_cell(name, cell)
    sheet.set_value("A7", "value")
    source.body.append(sheet)
    path = tmp_path / "singletons.ods"
    source.save(path)

    converter = DocumentConverter(
        allowed_formats=[InputFormat.ODS],
        format_options={
            InputFormat.ODS: OdsFormatOption(
                backend_options=OdsBackendOptions(treat_singleton_as_text=True)
            )
        },
    )
    document = converter.convert(path).document

    bold, link = (table.data.table_cells[0] for table in document.tables)
    assert isinstance(bold, RichTableCell)
    assert bold.ref.resolve(document).children[0].resolve(document).formatting.bold
    assert isinstance(link, RichTableCell)
    run = link.ref.resolve(document).children[0].resolve(document)
    assert (run.text, str(run.hyperlink)) == ("site", "https://example.com/")
    assert {"span", "value"} <= {item.text for item in document.texts}


def test_ods_treat_singleton_as_text(tmp_path: Path):
    """Test that singleton cells are treated as TextItem when option is enabled.

    When treat_singleton_as_text option is enabled, 1x1 tables should be
    converted to TextItem instead of TableItem.
    """
    from docling.datamodel.backend_options import OdsBackendOptions
    from docling.document_converter import OdsFormatOption

    # Create test ODS with a title (1x1 table) and a data table
    path = tmp_path / "test_singleton.ods"
    doc = OdfDocument("spreadsheet")
    body = doc.body
    body.clear()

    sheet = Table("Sheet1", width=2, height=8)
    # Title in A1 (singleton)
    sheet.set_value("A1", "Number of freshwater ducks per year")

    # Data table starting at A3
    sheet.set_value("A3", "Year")
    sheet.set_value("B3", "Freshwater Ducks")
    sheet.set_value("A4", 2019)
    sheet.set_value("B4", 120)
    sheet.set_value("A5", 2020)
    sheet.set_value("B5", 135)

    body.append(sheet)
    doc.save(str(path))

    # Test with treat_singleton_as_text=True
    options = OdsBackendOptions(treat_singleton_as_text=True)
    format_options = {InputFormat.ODS: OdsFormatOption(backend_options=options)}
    converter = DocumentConverter(
        allowed_formats=[InputFormat.ODS], format_options=format_options
    )

    conv_result: ConversionResult = converter.convert(path)
    result_doc: DoclingDocument = conv_result.document

    # With treat_singleton_as_text=True, the singleton title cell should be a TextItem
    texts = list(result_doc.texts)
    tables = list(result_doc.tables)

    assert len(texts) == 1, f"Should have 1 text item (the title), got {len(texts)}"
    assert len(tables) == 1, f"Should have 1 table, got {len(tables)}"

    # Verify the text item contains the title
    assert texts[0].text == "Number of freshwater ducks per year", (
        f"Text should be 'Number of freshwater ducks per year', got '{texts[0].text}'"
    )

    # Verify table dimensions (should be the data table only)
    table = tables[0]
    assert table.data.num_rows == 3, (
        f"Table should have 3 rows, got {table.data.num_rows}"
    )
    assert table.data.num_cols == 2, (
        f"Table should have 2 columns, got {table.data.num_cols}"
    )


def test_ods_gap_tolerance(tmp_path: Path):
    """Test the effect of gap_tolerance on table detection.

    Verifies:
    1. Tolerance 0 (Default): Gaps cause splits into separate tables.
    2. Tolerance 1: Gaps are bridged, merging tables.
    """
    from docling.datamodel.backend_options import OdsBackendOptions
    from docling.document_converter import OdsFormatOption

    # Create test ODS with data separated by an empty column
    path = tmp_path / "test_gap.ods"
    doc = OdfDocument("spreadsheet")
    body = doc.body
    body.clear()

    sheet = Table("Sheet1", width=4, height=3)
    # Column A has data
    sheet.set_value("A1", "Col A")
    sheet.set_value("A2", "Data 1")
    sheet.set_value("A3", "Data 2")

    # Column B is empty (gap)

    # Column C has data
    sheet.set_value("C1", "Col C")
    sheet.set_value("C2", "Data 3")
    sheet.set_value("C3", "Data 4")

    body.append(sheet)
    doc.save(str(path))

    # Test with gap_tolerance=0 (strict - should split)
    options_strict = OdsBackendOptions(gap_tolerance=0)
    format_options_strict = {
        InputFormat.ODS: OdsFormatOption(backend_options=options_strict)
    }
    converter_strict = DocumentConverter(
        allowed_formats=[InputFormat.ODS], format_options=format_options_strict
    )
    doc_strict = converter_strict.convert(path).document

    # With gap_tolerance=0, should have 2 separate tables
    tables_strict = list(doc_strict.tables)
    assert len(tables_strict) == 2, (
        f"With gap_tolerance=0, should have 2 tables, got {len(tables_strict)}"
    )

    # Test with gap_tolerance=1 (should merge)
    options_merged = OdsBackendOptions(gap_tolerance=1)
    format_options_merged = {
        InputFormat.ODS: OdsFormatOption(backend_options=options_merged)
    }
    converter_merged = DocumentConverter(
        allowed_formats=[InputFormat.ODS], format_options=format_options_merged
    )
    doc_merged = converter_merged.convert(path).document

    # With gap_tolerance=1, should merge into 1 table
    tables_merged = list(doc_merged.tables)
    assert len(tables_merged) == 1, (
        f"With gap_tolerance=1, should have 1 table, got {len(tables_merged)}"
    )

    # Verify the merged table spans from column 0 to column 2 (A to C)
    merged_table = tables_merged[0]
    assert merged_table.prov[0].bbox.l == 0, "Merged table should start at column 0"
    assert merged_table.prov[0].bbox.r == 3, "Merged table should end at column 3"


@pytest.mark.parametrize(
    ("note", "expected_shapes"),
    [
        # The blank merged row A4:C4 only separates the two tables.
        (None, [(3, 3), (2, 3)]),
        # A value in the same row makes A4:C4 part of one table.
        ("note", [(6, 4)]),
    ],
)
def test_ods_blank_merged_separator_row_splits_tables(
    tmp_path: Path, note: str | None, expected_shapes: list[tuple[int, int]]
) -> None:
    """The ODS counterpart of the XLSX regression test for #4965."""
    path = tmp_path / "separator.ods"
    doc = OdfDocument("spreadsheet")
    body = doc.body
    body.clear()
    sheet = Table("Sheet1", width=4, height=6)
    for row_idx, row in enumerate(
        [
            [None, "2025", "2026"],
            ["GDP", 1.5, 2],
            ["CPI", 3.1, 2.9],
            [None, None, None, note],
            [None, "Q1", "Q2"],
            ["Profits", 384, 276.9],
        ]
    ):
        for col_idx, value in enumerate(row):
            if value is not None:
                sheet.set_value((col_idx, row_idx), value)
    sheet.set_span("A4:C4")
    body.append(sheet)
    doc.save(str(path))

    res = DocumentConverter(allowed_formats=[InputFormat.ODS]).convert(path)

    assert [
        (table.data.num_rows, table.data.num_cols) for table in res.document.tables
    ] == expected_shapes


def test_ods_sheet_names_filter(tmp_path: Path):
    """Test that sheet_names option filters sheets correctly."""
    from docling.datamodel.backend_options import OdsBackendOptions
    from docling.document_converter import OdsFormatOption

    # Create test ODS with 3 sheets
    path = tmp_path / "test_sheets.ods"
    doc = OdfDocument("spreadsheet")
    body = doc.body
    body.clear()

    sheet1 = Table("Sheet1", width=2, height=1)
    sheet1.set_value("A1", "Sheet1 Data")

    sheet2 = Table("Sheet2", width=2, height=1)
    sheet2.set_value("A1", "Sheet2 Data")

    sheet3 = Table("Sheet3", width=2, height=1)
    sheet3.set_value("A1", "Sheet3 Data")

    body.append(sheet1)
    body.append(sheet2)
    body.append(sheet3)
    doc.save(str(path))

    # Test 1: Convert all sheets (default)
    converter_all = DocumentConverter(allowed_formats=[InputFormat.ODS])
    doc_all = converter_all.convert(path).document
    assert len(doc_all.pages) == 3, f"Should have 3 pages, got {len(doc_all.pages)}"
    assert len(doc_all.groups) == 3, f"Should have 3 groups, got {len(doc_all.groups)}"

    # Test 2: Convert only Sheet1 and Sheet3
    options_filtered = OdsBackendOptions(sheet_names=["Sheet1", "Sheet3"])
    format_options_filtered = {
        InputFormat.ODS: OdsFormatOption(backend_options=options_filtered)
    }
    converter_filtered = DocumentConverter(
        allowed_formats=[InputFormat.ODS], format_options=format_options_filtered
    )
    doc_filtered = converter_filtered.convert(path).document

    assert len(doc_filtered.pages) == 2, (
        f"Should have 2 pages, got {len(doc_filtered.pages)}"
    )
    assert len(doc_filtered.groups) == 2, (
        f"Should have 2 groups, got {len(doc_filtered.groups)}"
    )

    group_names = [g.name for g in doc_filtered.groups]
    assert "sheet: Sheet1" in group_names, "Sheet1 should be included"
    assert "sheet: Sheet3" in group_names, "Sheet3 should be included"
    assert "sheet: Sheet2" not in group_names, "Sheet2 should be filtered out"

    # Test 3: Convert only Sheet2
    options_single = OdsBackendOptions(sheet_names=["Sheet2"])
    format_options_single = {
        InputFormat.ODS: OdsFormatOption(backend_options=options_single)
    }
    converter_single = DocumentConverter(
        allowed_formats=[InputFormat.ODS], format_options=format_options_single
    )
    doc_single = converter_single.convert(path).document

    assert len(doc_single.pages) == 1, (
        f"Should have 1 page, got {len(doc_single.pages)}"
    )
    assert len(doc_single.groups) == 1, (
        f"Should have 1 group, got {len(doc_single.groups)}"
    )
    assert doc_single.groups[0].name == "sheet: Sheet2", "Should only have Sheet2"


def test_ods_sheet_padded_to_the_full_grid(tmp_path: Path):
    """Test a sheet that LibreOffice padded towards its full grid.

    LibreOffice pads the sheets it writes, for example every sheet that it
    converts from XLSX, with repeated empty cells that only carry a style, up to
    column 16,384. When a column has a style, it also adds empty rows up to row
    1,048,576. The padding holds no content, but the backend expanded each
    repetition when it walked the sheet, so the conversion did not finish.
    """
    path = tmp_path / "padded.ods"
    doc = OdfDocument("spreadsheet")
    body = doc.body
    body.clear()

    sheet = Table("Sheet1")
    for values in (["Name", "Qty"], ["a", 1], ["b", 2]):
        row = Row()
        for value in values:
            row.append_cell(Cell(value))
        row.append_cell(Cell(repeated=16382, style="Default"))
        sheet.append_row(row)
    padding = Row(repeated=1048573)
    padding.append_cell(Cell(repeated=16384, style="Default"))
    sheet.append_row(padding)
    body.append(sheet)
    doc.save(str(path))

    converter = DocumentConverter(allowed_formats=[InputFormat.ODS])
    tables = list(converter.convert(path).document.tables)

    assert len(tables) == 1
    assert [[cell.text for cell in row] for row in tables[0].data.grid] == [
        ["Name", "Qty"],
        ["a", "1"],
        ["b", "2"],
    ]


@pytest.mark.parametrize("axis", ["rows", "columns"])
def test_ods_repeated_content_is_limited(
    tmp_path: Path, axis: str, caplog: pytest.LogCaptureFixture
):
    """Test a sheet that repeats a cell with content ten million times.

    The trailing padding is removed, but a repetition with content is not. The
    backend expanded each copy several times, so a file of less than 1 KB used
    minutes of CPU time and gigabytes of memory. The copies over
    ``max_repeated_cells`` are not converted, and the cells written after the
    repetition are kept.
    """
    from docling.datamodel.backend_options import OdsBackendOptions
    from docling.document_converter import OdsFormatOption

    path = tmp_path / f"repeated_{axis}.ods"
    doc = OdfDocument("spreadsheet")
    doc.body.clear()
    sheet = Table("Sheet1")
    if axis == "rows":
        repeated = Row(repeated=10_000_000)
        repeated.append_cell(Cell("A"))
        sheet.append_row(repeated)
        last = Row()
        last.append_cell(Cell("end"))
        sheet.append_row(last)
    else:
        row = Row()
        row.append_cell(Cell("A", repeated=10_000_000))
        row.append_cell(Cell("end"))
        sheet.append_row(row)
    doc.body.append(sheet)
    doc.save(str(path))

    converter = DocumentConverter(
        allowed_formats=[InputFormat.ODS],
        format_options={
            InputFormat.ODS: OdsFormatOption(
                backend_options=OdsBackendOptions(max_repeated_cells=100)
            )
        },
    )
    with caplog.at_level(logging.WARNING):
        tables = list(converter.convert(path).document.tables)

    assert len(tables) == 1
    cells = [cell.text for row in tables[0].data.grid for cell in row]
    assert cells == ["A"] * 101 + ["end"]
    assert "max_repeated_cells" in caplog.text


@pytest.mark.parametrize("hidden", [False, True], ids=["visible", "hidden"])
def test_ods_offset_table_keeps_unclamped_page_size(hidden: bool):
    """Offset ODS tables preserve their full extent on visible and hidden sheets."""
    ods = OdfDocument("spreadsheet")
    ods.body.clear()

    sheet = Table("Sheet")
    if hidden:
        sheet.set_attribute("table:display", "false")
    sheet.set_value("B2", "a")
    sheet.set_value("C2", "b")
    sheet.set_value("B3", "1")
    sheet.set_value("C3", "2")
    ods.body.append(sheet)

    buf = BytesIO()
    ods.save(buf)
    buf.seek(0)

    converter = DocumentConverter(allowed_formats=[InputFormat.ODS])
    doc = converter.convert(DocumentStream(name="offset.ods", stream=buf)).document

    assert doc.pages[1].size.width == 3.0
    assert doc.pages[1].size.height == 3.0

    reloaded = DoclingDocument.model_validate_json(doc.model_dump_json())
    tables = [
        item
        for item, _ in reloaded.iterate_items(included_content_layers=set(ContentLayer))
        if isinstance(item, TableItem)
    ]
    assert len(tables) == 1
    bbox = tables[0].prov[0].bbox
    assert (bbox.l, bbox.t, bbox.r, bbox.b) == (1.0, 1.0, 3.0, 3.0)


def _build_odt_with_external_image_href(path: Path, href: str) -> Path:
    """Build a minimal ODT whose only draw:image points at *href* (not embedded)."""
    content_xml = (
        '<?xml version="1.0"?>'
        "<office:document-content"
        ' xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"'
        ' xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"'
        ' xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"'
        ' xmlns:xlink="http://www.w3.org/1999/xlink" office:version="1.2">'
        "<office:body><office:text><text:p>"
        f'<draw:frame><draw:image xlink:href="{href}"/></draw:frame>'
        "</text:p></office:text></office:body>"
        "</office:document-content>"
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        zi = zipfile.ZipInfo("mimetype")
        zi.compress_type = zipfile.ZIP_STORED
        z.writestr(zi, "application/vnd.oasis.opendocument.text")
        z.writestr("content.xml", content_xml)
    return path


def test_odt_local_filesystem_path_is_not_read(tmp_path: Path):
    """Crafted ODT with an absolute xlink:href must not read from the local filesystem.

    Regression test for the security advisory: the ODF backend previously fell
    back to Path(image_url).read_bytes() when the part was not found inside the
    archive, allowing arbitrary local-file reads from document-supplied paths.
    """
    canary = tmp_path / "canary.png"
    Image.new("RGB", (4, 4), "blue").save(canary)

    odt_path = tmp_path / "trigger.odt"
    _build_odt_with_external_image_href(odt_path, str(canary))

    files_opened: list[str] = []

    def _audit(event: str, args: tuple) -> None:
        if event == "open":
            files_opened.append(str(args[0]))

    sys.addaudithook(_audit)

    res = DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(odt_path)

    # The canary must not have been opened.
    assert str(canary) not in files_opened, (
        "ODF backend read a local filesystem path supplied via xlink:href"
    )
    # The document converts successfully but contains no picture (no embedded image).
    assert res.document.pictures == [], (
        "No picture should appear when the xlink:href points outside the archive"
    )


def test_odt_extensionless_path_is_not_read(tmp_path: Path):
    """Extension-less absolute paths (e.g. /etc/passwd) must be rejected early.

    _odf_image_can_be_bitmap previously allowed the empty-suffix case, which
    admitted any extension-less system path before the filesystem fallback ran.
    """
    odt_path = tmp_path / "trigger_noext.odt"
    _build_odt_with_external_image_href(odt_path, "/etc/passwd")

    files_opened: list[str] = []

    def _audit(event: str, args: tuple) -> None:
        if event == "open":
            files_opened.append(str(args[0]))

    sys.addaudithook(_audit)

    DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(odt_path)

    assert "/etc/passwd" not in files_opened, (
        "ODF backend attempted to open an extension-less system path"
    )


def test_odp_hidden_slide_goes_to_invisible_layer(tmp_path: Path):
    """A hidden slide (``presentation:visibility="hidden"``) is left out of the export.

    Its content stays available in ``ContentLayer.INVISIBLE``, the same as a
    hidden ODS sheet.
    """
    doc = OdfDocument("presentation")
    body = doc.body
    body.clear()
    hidden_style = Style("drawing-page", name="dp_hidden")
    properties = Element.from_tag("style:drawing-page-properties")
    properties.set_attribute("presentation:visibility", "hidden")
    hidden_style.append(properties)
    doc.insert_style(hidden_style, automatic=True)
    for index, (name, text, style_name) in enumerate(
        [
            ("Visible slide", "Presented text", None),
            ("Hidden slide", "Backup text", "dp_hidden"),
        ]
    ):
        page = DrawPage(f"page{index + 1}", name=name)
        if style_name is not None:
            page.set_attribute("draw:style-name", style_name)
        page.append(
            Frame.text_frame([text], size=("10cm", "2cm"), position=("1cm", "1cm"))
        )
        body.append(page)
    path = tmp_path / "hidden.odp"
    doc.save(str(path))

    document = (
        DocumentConverter(allowed_formats=[InputFormat.ODP]).convert(path).document
    )

    hidden_texts = [
        item.text
        for item, _ in document.iterate_items(
            included_content_layers={ContentLayer.INVISIBLE}
        )
        if isinstance(item, TextItem)
    ]
    assert document.export_to_markdown() == "# Visible slide\n\nPresented text"
    assert hidden_texts == ["Hidden slide", "Backup text"]


def test_odp_speaker_notes_go_to_notes_layer(tmp_path: Path):
    """The speaker notes of a slide (``presentation:notes``) are kept.

    As in the PowerPoint backend, they go under the slide group in
    ``ContentLayer.NOTES``. The slide thumbnail and the slide number and date
    fields of a notes page are not notes.
    """
    field = (
        '<draw:frame presentation:class="{}"><draw:text-box><text:p>{}</text:p>'
        "</draw:text-box></draw:frame>"
    )
    notes_pages = [
        "<presentation:notes>"
        '<draw:page-thumbnail draw:page-number="1" presentation:class="page"/>'
        '<draw:frame presentation:class="notes"><draw:text-box>'
        "<text:p>First note.</text:p>"
        "<text:list><text:list-item><text:p>Point one</text:p></text:list-item>"
        "<text:list-item><text:p>Point two</text:p></text:list-item></text:list>"
        "<text:p>Last note.</text:p>"
        "</draw:text-box></draw:frame>"
        + field.format("page-number", "1")
        + "</presentation:notes>",
        "<presentation:notes>"
        + field.format("page-number", "2")
        + field.format("date-time", "17/10/2026")
        + "</presentation:notes>",
    ]
    doc = OdfDocument("presentation")
    body = doc.body
    body.clear()
    for index, notes in enumerate(notes_pages):
        page = DrawPage(f"page{index + 1}", name=f"Slide {index + 1}")
        page.append(
            Frame.text_frame(
                [f"Slide text {index + 1}"],
                size=("10cm", "2cm"),
                position=("1cm", "1cm"),
            )
        )
        page.append(Element.from_tag(notes))
        body.append(page)
    path = tmp_path / "notes.odp"
    doc.save(str(path))

    document = (
        DocumentConverter(allowed_formats=[InputFormat.ODP]).convert(path).document
    )

    notes_items = [
        item
        for item, _ in document.iterate_items(
            included_content_layers={ContentLayer.NOTES}
        )
        if isinstance(item, TextItem)
    ]
    assert [item.text for item in notes_items] == [
        "First note.",
        "Point one",
        "Point two",
        "Last note.",
    ]
    first_slide = document.groups[0]
    assert all(
        item.parent == first_slide.get_ref()
        or item.parent.resolve(document).parent == first_slide.get_ref()
        for item in notes_items
    )
    assert document.export_to_markdown() == (
        "# Slide 1\n\nSlide text 1\n\n# Slide 2\n\nSlide text 2"
    )


def _odt_master(source: OdfDocument, name: str) -> Element:
    masters = source.styles.get_element("office:master-styles")
    assert masters is not None
    for master in masters.children:
        if master.get_attribute("style:name") == name:
            return master
    master = Element.from_tag(f'<style:master-page style:name="{name}"/>')
    masters.append(master)
    return master


def _convert_odt_source(source: OdfDocument, path: Path) -> DoclingDocument:
    source.save(str(path))
    return DocumentConverter(allowed_formats=[InputFormat.ODT]).convert(path).document


def test_odt_header_footer_structure_and_body(tmp_path: Path):
    source = OdfDocument("text")
    source.body.clear()
    source.body.append(Header(1, "Body heading"))
    source.body.append(Paragraph("Body paragraph."))
    baseline = _convert_odt_source(source, tmp_path / "baseline.odt")
    master = _odt_master(source, "Standard")
    header = Element.from_tag(
        '<style:header><text:h text:outline-level="2">Header heading</text:h>'
        '<text:p>Header text<office:annotation office:name="comment">'
        "<dc:creator>Header reviewer</dc:creator><dc:date>2026-01-01</dc:date>"
        "<text:p>Header note</text:p></office:annotation>.</text:p>"
        "<text:list><text:list-item><text:p>Header list</text:p>"
        "</text:list-item></text:list></style:header>"
    )
    table = Table("HeaderTable", width=1, height=1)
    table.set_value("A1", "Header cell")
    header.append(table)
    image_path = tmp_path / "header.png"
    Image.new("RGB", (2, 2), "red").save(image_path)
    header.append(
        Frame.image_frame(source.add_file(str(image_path)), size=("1cm", "1cm"))
    )
    master.append(header)
    master.append(
        Element.from_tag("<style:footer><text:p>Footer text</text:p></style:footer>")
    )
    document = _convert_odt_source(source, tmp_path / "furniture.odt")

    assert document.export_to_markdown() == baseline.export_to_markdown()
    furniture = [
        group
        for group in document.groups
        if group.content_layer == ContentLayer.FURNITURE
    ]
    assert [group.name for group in furniture if group.label == GroupLabel.SECTION] == [
        "page header",
        "page footer",
    ]
    header_group = furniture[0]
    assert header_group.parent.cref == document.body.self_ref
    assert [
        item.text
        for item in document.texts
        if item.content_layer == ContentLayer.FURNITURE
    ] == ["Header heading", "Header text.", "Header list", "Footer text"]
    assert len(document.tables) == 1
    assert document.tables[0].content_layer == ContentLayer.FURNITURE
    assert document.tables[0].data.table_cells[0].text == "Header cell"
    assert len(document.pictures) == 1
    assert document.pictures[0].content_layer == ContentLayer.FURNITURE
    paragraph = next(item for item in document.texts if item.text == "Header text.")
    assert paragraph.parent.resolve(document) == header_group
    assert len(paragraph.comments) == 1
    assert [
        child.resolve(document).text
        for child in paragraph.comments[0].resolve(document).children
    ] == ["[author: Header reviewer, time: 2026-01-01]: Header note"]


@pytest.mark.parametrize(
    "variant",
    ["header", "header-left", "header-first", "footer", "footer-left", "footer-first"],
)
@pytest.mark.parametrize("display", [None, "true", "false", "0"])
def test_odt_header_footer_variants(tmp_path: Path, variant: str, display: str | None):
    source = OdfDocument("text")
    source.body.clear()
    source.body.append(Paragraph("Body"))
    attribute = f' style:display="{display}"' if display is not None else ""
    _odt_master(source, "Standard").append(
        Element.from_tag(
            f"<style:{variant}{attribute}><text:p>{variant}</text:p></style:{variant}>"
        )
    )
    _odt_master(source, "Unused").append(
        Element.from_tag("<style:header><text:p>Unused header</text:p></style:header>")
    )
    document = _convert_odt_source(source, tmp_path / "variants.odt")
    assert [
        item.text
        for item in document.texts
        if item.content_layer == ContentLayer.FURNITURE
    ] == ([] if display in ("false", "0") else [variant])


@pytest.mark.parametrize("explicit_first", [False, True])
def test_odt_master_references_and_next_cycle(tmp_path: Path, explicit_first: bool):
    source = OdfDocument("text")
    source.body.clear()
    source.body.append(
        Element.from_tag('<text:p text:style-name="Child">First</text:p>')
        if explicit_first
        else Paragraph("First")
    )
    source.body.append(
        Element.from_tag('<text:p text:style-name="Child">Second</text:p>')
    )
    source.body.append(
        Element.from_tag('<text:p text:style-name="Child">Repeated</text:p>')
    )
    source.body.append(
        Element.from_tag(
            '<table:table table:name="BodyTable" table:style-name="TablePage"><table:table-row><table:table-cell><text:p text:style-name="Ignored">Cell</text:p></table:table-cell></table:table-row></table:table>'
        )
    )
    automatic = source.content.get_element("office:automatic-styles")
    assert automatic is not None
    for xml in (
        '<style:style style:name="Child" style:family="paragraph" style:parent-style-name="Parent"/>',
        '<style:style style:name="Parent" style:family="paragraph" style:master-page-name="Custom"/>',
        '<style:style style:name="Ignored" style:family="paragraph" style:master-page-name="Unused"/>',
        '<style:style style:name="TablePage" style:family="table" style:master-page-name="TableMaster"/>',
    ):
        target = (
            source.styles.get_element("office:styles")
            if 'style:name="Parent"' in xml
            else automatic
        )
        assert target is not None
        target.append(Element.from_tag(xml))
    for name in ("Standard", "Custom", "TableMaster", "Next", "Unused"):
        _odt_master(source, name).append(
            Element.from_tag(f"<style:header><text:p>{name}</text:p></style:header>")
        )
    _odt_master(source, "Custom").set_attribute("style:next-style-name", "Next")
    _odt_master(source, "Next").set_attribute("style:next-style-name", "Custom")
    document = _convert_odt_source(source, tmp_path / "masters.odt")
    expected = ([] if explicit_first else ["Standard"]) + [
        "Custom",
        "TableMaster",
        "Next",
    ]
    assert [
        item.text
        for item in document.texts
        if item.content_layer == ContentLayer.FURNITURE
    ] == expected


def test_odt_first_master_fallback_and_empty_header(tmp_path: Path):
    source = OdfDocument("text")
    source.body.clear()
    source.body.append(Paragraph("Body"))
    master = _odt_master(source, "Standard")
    master.set_attribute("style:name", "FirstDeclared")
    master.append(Element.from_tag("<style:header><text:p/></style:header>"))
    master.append(
        Element.from_tag(
            "<style:footer><text:p>Fallback footer</text:p></style:footer>"
        )
    )
    document = _convert_odt_source(source, tmp_path / "fallback.odt")
    assert [
        group.name
        for group in document.groups
        if group.content_layer == ContentLayer.FURNITURE
    ] == ["page footer"]
    assert [
        item.text
        for item in document.texts
        if item.content_layer == ContentLayer.FURNITURE
    ] == ["Fallback footer"]


def test_odt_master_variant_order_and_shared_text(tmp_path: Path):
    source = OdfDocument("text")
    source.body.clear()
    master = _odt_master(source, "Standard")
    # XML storage order does not define extraction order. Equal definitions stay distinct.
    variants = [
        "footer-first",
        "footer-left",
        "footer",
        "header-first",
        "header-left",
        "header",
    ]
    for variant in variants:
        master.append(
            Element.from_tag(
                f"<style:{variant}><text:p>Same text</text:p></style:{variant}>"
            )
        )
    document = _convert_odt_source(source, tmp_path / "ordered.odt")
    assert [group.name for group in document.groups] == ["page header"] * 3 + [
        "page footer"
    ] * 3
    assert [item.text for item in document.texts] == ["Same text"] * 6


def test_odt_table_cell_is_rich_only_when_more_than_plain_text(tmp_path: Path):
    source = OdfDocument("text")
    source.body.clear()
    sub_style = Style("text", name="sub_style")
    sub_style.set_properties(area="text", **{"style:text-position": "sub 58%"})
    source.insert_style(sub_style, automatic=True)
    italic_style = Style("text", name="italic_style")
    italic_style.set_properties(area="text", **{"fo:font-style": "italic"})
    source.insert_style(italic_style, automatic=True)
    script_paragraph = Paragraph()
    script_paragraph.append("H")
    script_paragraph.append(Span("2", style="sub_style"))
    script_paragraph.append("O")
    italic_paragraph = Paragraph()
    italic_paragraph.append(Span("word", style="italic_style"))
    link_paragraph = Paragraph()
    link_paragraph.append(Link("https://example.com/", text="site"))
    plain_paragraph = Paragraph()
    plain_paragraph.append(Span("word", style="no_such_style"))
    row = Row()
    for paragraph in (
        script_paragraph,
        italic_paragraph,
        link_paragraph,
        plain_paragraph,
    ):
        cell = Cell()
        # A typed cell has a value, so only its runs can make it rich.
        cell.set_attribute("office:value-type", "string")
        cell.append(paragraph)
        row.append(cell)
    table = Table("Table1")
    table.append(row)
    source.body.append(table)

    document = _convert_odt_source(source, tmp_path / "table_sub.odt")

    rich, italic, link, plain = document.tables[0].data.table_cells
    assert not isinstance(plain, RichTableCell)
    assert plain.text == "word"
    assert isinstance(italic, RichTableCell)
    assert italic.ref.resolve(document).children[0].resolve(document).formatting.italic
    assert isinstance(link, RichTableCell)
    assert (
        str(link.ref.resolve(document).children[0].resolve(document).hyperlink)
        == "https://example.com/"
    )
    assert isinstance(rich, RichTableCell)
    inline = rich.ref.resolve(document).children[0].resolve(document)
    assert inline.label == GroupLabel.INLINE
    runs = [child.resolve(document) for child in inline.children]
    assert [run.text for run in runs] == ["H", "2", "O"]
    assert runs[1].formatting.script == Script.SUB
    assert "H<sub>2</sub>O" in document.export_to_html()


def test_odp_slides_have_pages_and_provenance(tmp_path: Path):
    """Each ODP slide creates a page sized from its master page layout.

    Positioned shapes carry their box in points with TOPLEFT origin, unpositioned
    shapes and synthetic slide titles fall back to the full slide, and speaker
    notes get an empty box on their slide.
    """
    cm_to_pt = 72.0 / 2.54
    image_path = tmp_path / "dot.png"
    Image.new("RGB", (2, 2), "red").save(image_path)

    deck = OdfDocument("presentation")
    deck.body.clear()

    page1 = DrawPage("page1", name="Slide 1", master_page="presentation")
    page1.append(
        Frame.text_frame(
            "Title 1",
            size=("20cm", "3cm"),
            position=("2cm", "2cm"),
            presentation_class="title",
        )
    )
    body_frame = Frame(size=("20cm", "6cm"), position=("2cm", "6cm"))
    textbox = Element.from_tag("<draw:text-box/>")
    textbox.append(Paragraph("Body 1"))
    bullets = OdfList()
    bullets.append(ListItem("Bullet 1"))
    textbox.append(bullets)
    body_frame.append(textbox)
    page1.append(body_frame)
    page1.append(
        Frame.image_frame(
            deck.add_file(str(image_path)),
            size=("4cm", "3cm"),
            position=("1cm", "13cm"),
        )
    )
    table_frame = Frame(size=("10cm", "4cm"), position=("6cm", "13cm"))
    tbl = Table("SlideTable", width=2, height=1)
    tbl.set_value("A1", "c1")
    tbl.set_value("B1", "c2")
    table_frame.append(tbl)
    page1.append(table_frame)
    deck.body.append(page1)

    page2 = DrawPage("page2", name="Slide 2", master_page="presentation")
    unpositioned = Element.from_tag(
        '<draw:frame svg:width="5cm" svg:height="2cm">'
        "<draw:text-box><text:p>Unpositioned text</text:p></draw:text-box>"
        "</draw:frame>"
    )
    page2.append(unpositioned)
    page2.append(
        Element.from_tag(
            "<presentation:notes>"
            '<draw:frame presentation:class="notes"><draw:text-box>'
            "<text:p>Speaker note 2</text:p>"
            "</draw:text-box></draw:frame>"
            "</presentation:notes>"
        )
    )
    deck.body.append(page2)

    path = tmp_path / "pages_prov.odp"
    deck.save(str(path))

    doc = DocumentConverter(allowed_formats=[InputFormat.ODP]).convert(path).document

    expected_w = 28.0 * cm_to_pt
    expected_h = 21.0 * cm_to_pt
    assert doc.num_pages() == 2
    assert sorted(doc.pages) == [1, 2]
    for page_no in (1, 2):
        assert doc.pages[page_no].size.width == pytest.approx(expected_w, rel=1e-4)
        assert doc.pages[page_no].size.height == pytest.approx(expected_h, rel=1e-4)

    by_text = {t.text: t for t in doc.texts}
    title1_prov = by_text["Title 1"].prov[0]
    assert title1_prov.page_no == 1
    assert title1_prov.charspan == (0, len("Title 1"))
    assert title1_prov.bbox.coord_origin.value == "TOPLEFT"
    assert title1_prov.bbox.as_tuple() == pytest.approx(
        (2 * cm_to_pt, 2 * cm_to_pt, 22 * cm_to_pt, 5 * cm_to_pt), rel=1e-4
    )

    body1_prov = by_text["Body 1"].prov[0]
    assert body1_prov.page_no == 1
    assert body1_prov.bbox.as_tuple() == pytest.approx(
        (2 * cm_to_pt, 6 * cm_to_pt, 22 * cm_to_pt, 12 * cm_to_pt), rel=1e-4
    )

    bullet1_prov = by_text["Bullet 1"].prov[0]
    assert bullet1_prov.page_no == 1
    assert bullet1_prov.bbox.as_tuple() == pytest.approx(
        (2 * cm_to_pt, 6 * cm_to_pt, 22 * cm_to_pt, 12 * cm_to_pt), rel=1e-4
    )

    pic_prov = doc.pictures[0].prov[0]
    assert pic_prov.page_no == 1
    assert pic_prov.charspan == (0, 0)
    assert pic_prov.bbox.as_tuple() == pytest.approx(
        (1 * cm_to_pt, 13 * cm_to_pt, 5 * cm_to_pt, 16 * cm_to_pt), rel=1e-4
    )

    table_prov = doc.tables[0].prov[0]
    assert table_prov.page_no == 1
    assert table_prov.charspan == (0, 0)
    assert table_prov.bbox.as_tuple() == pytest.approx(
        (6 * cm_to_pt, 13 * cm_to_pt, 16 * cm_to_pt, 17 * cm_to_pt), rel=1e-4
    )

    # Synthetic slide title and unpositioned shape fall back to the whole slide.
    for text in ("Slide 2", "Unpositioned text"):
        prov = by_text[text].prov[0]
        assert prov.page_no == 2
        assert prov.charspan == (0, len(text))
        assert prov.bbox.as_tuple() == pytest.approx(
            (0.0, 0.0, expected_w, expected_h), rel=1e-4
        )

    note_item = next(t for t in doc.texts if t.content_layer == ContentLayer.NOTES)
    assert note_item.text == "Speaker note 2"
    note_prov = note_item.prov[0]
    assert note_prov.page_no == 2
    assert note_prov.charspan == (0, len("Speaker note 2"))
    assert note_prov.bbox.as_tuple() == (0.0, 0.0, 0.0, 0.0)

    md_p1 = doc.export_to_markdown(page_no=1)
    md_p2 = doc.export_to_markdown(page_no=2)
    assert "Title 1" in md_p1 and "Unpositioned text" not in md_p1
    assert "Unpositioned text" in md_p2 and "Title 1" not in md_p2

    doctags = doc.export_to_doctags()
    assert "<page_break>" in doctags


def test_odp_page_range_keeps_slide_page_numbers(odp_path: Path):
    """page_range selects slides while keeping their 1-based page numbers."""
    doc = (
        DocumentConverter(allowed_formats=[InputFormat.ODP])
        .convert(odp_path, page_range=(2, 2))
        .document
    )

    assert set(doc.pages) == {2}
    assert all(p.page_no == 2 for item in doc.texts for p in item.prov)
    assert all(item.prov for item in doc.texts)


def test_odp_master_page_layouts_and_unit_conversions(tmp_path: Path):
    """Slides resolve sizes from their own master page layout across ODF units."""
    deck = OdfDocument("presentation")
    deck.body.clear()

    auto_styles = deck.styles.get_element("office:automatic-styles")
    master_styles = deck.styles.get_element("office:master-styles")
    auto_styles.append(
        Element.from_tag(
            '<style:page-layout style:name="PL_IN">'
            '<style:page-layout-properties fo:page-width="10in" fo:page-height="5in"/>'
            "</style:page-layout>"
        )
    )
    auto_styles.append(
        Element.from_tag(
            '<style:page-layout style:name="PL_MM">'
            '<style:page-layout-properties fo:page-width="254mm" fo:page-height="127mm"/>'
            "</style:page-layout>"
        )
    )
    master_styles.append(
        Element.from_tag(
            '<style:master-page style:name="MasterIn" style:page-layout-name="PL_IN"/>'
        )
    )
    master_styles.append(
        Element.from_tag(
            '<style:master-page style:name="MasterMm" style:page-layout-name="PL_MM"/>'
        )
    )

    slide1 = DrawPage("s1", name="Inch", master_page="MasterIn")
    slide1.append(
        Frame.text_frame(
            "In pt",
            size=("144pt", "72pt"),
            position=("36pt", "1pc"),
            presentation_class="title",
        )
    )
    slide2 = DrawPage("s2", name="Mm", master_page="MasterMm")
    slide2.append(
        Frame.text_frame(
            "In px",
            size=("96px", "48px"),
            position=("0", "96px"),
            presentation_class="title",
        )
    )
    deck.body.append(slide1)
    deck.body.append(slide2)

    path = tmp_path / "units.odp"
    deck.save(str(path))
    doc = DocumentConverter(allowed_formats=[InputFormat.ODP]).convert(path).document

    assert doc.pages[1].size.width == pytest.approx(720.0)
    assert doc.pages[1].size.height == pytest.approx(360.0)
    assert doc.pages[2].size.width == pytest.approx(720.0)
    assert doc.pages[2].size.height == pytest.approx(360.0)

    by_text = {t.text: t for t in doc.texts}
    assert by_text["In pt"].prov[0].bbox.as_tuple() == pytest.approx(
        (36.0, 12.0, 180.0, 84.0)
    )
    assert by_text["In px"].prov[0].bbox.as_tuple() == pytest.approx(
        (0.0, 72.0, 72.0, 108.0)
    )


def test_odp_missing_styles_xml_and_hostile_dimensions_fall_back_safely(tmp_path: Path):
    """Missing styles.xml and malformed/extreme lengths fall back safely."""
    deck = OdfDocument("presentation")
    deck.body.clear()
    auto_styles = deck.styles.get_element("office:automatic-styles")
    master_styles = deck.styles.get_element("office:master-styles")
    auto_styles.append(
        Element.from_tag(
            '<style:page-layout style:name="PL_BAD">'
            '<style:page-layout-properties fo:page-width="1e308cm" fo:page-height="nan"/>'
            "</style:page-layout>"
        )
    )
    master_styles.append(
        Element.from_tag(
            '<style:master-page style:name="BadMaster" style:page-layout-name="PL_BAD"/>'
        )
    )
    slide = DrawPage("s1", name="Hostile", master_page="BadMaster")
    slide.append(
        Frame.text_frame(
            "Bad pos",
            size=("-5cm", "2cm"),
            position=("inf pt", "1cm"),
            presentation_class="title",
        )
    )
    slide.append(
        Frame.text_frame(
            "Good pos",
            size=("100pt", "50pt"),
            position=("10pt", "20pt"),
        )
    )
    deck.body.append(slide)
    hostile_path = tmp_path / "hostile.odp"
    deck.save(str(hostile_path))

    hostile_doc = (
        DocumentConverter(allowed_formats=[InputFormat.ODP])
        .convert(hostile_path)
        .document
    )
    assert hostile_doc.num_pages() == 1
    assert hostile_doc.pages[1].size.width == 0.0
    assert hostile_doc.pages[1].size.height == 0.0
    hostile_texts = {t.text: t for t in hostile_doc.texts}
    assert hostile_texts["Bad pos"].prov[0].bbox.as_tuple() == (0.0, 0.0, 0.0, 0.0)
    assert hostile_texts["Good pos"].prov[0].bbox.as_tuple() == pytest.approx(
        (10.0, 20.0, 110.0, 70.0)
    )

    no_styles_path = tmp_path / "no_styles.odp"
    with (
        zipfile.ZipFile(hostile_path, "r") as zin,
        zipfile.ZipFile(no_styles_path, "w") as zout,
    ):
        for info in zin.infolist():
            if info.filename != "styles.xml":
                zout.writestr(info, zin.read(info.filename))

    no_styles_doc = (
        DocumentConverter(allowed_formats=[InputFormat.ODP])
        .convert(no_styles_path)
        .document
    )
    assert no_styles_doc.num_pages() == 1
    assert no_styles_doc.pages[1].size.width == 0.0
    assert no_styles_doc.pages[1].size.height == 0.0


def test_odp_media_track_without_preview_has_provenance(tmp_path: Path):
    """A media-only frame still receives slide provenance on its track item."""
    cm_to_pt = 72.0 / 2.54
    deck = OdfDocument("presentation")
    deck.body.clear()
    slide = DrawPage("page1", name="Media", master_page="presentation")
    frame = Frame(size=("4cm", "2cm"), position=("3cm", "5cm"))
    frame.append(
        Element.from_tag(
            '<draw:plugin xlink:href="../sounds/tone.mp3" xlink:type="simple"'
            ' xlink:show="embed" xlink:actuate="onLoad"'
            ' draw:mime-type="application/vnd.sun.star.media"/>'
        )
    )
    slide.append(frame)
    deck.body.append(slide)
    path = tmp_path / "track_prov.odp"
    deck.save(str(path))

    doc = DocumentConverter(allowed_formats=[InputFormat.ODP]).convert(path).document
    assert len(doc.tracks) == 1
    prov = doc.tracks[0].prov[0]
    assert prov.page_no == 1
    assert prov.charspan == (0, 0)
    assert prov.bbox.as_tuple() == pytest.approx(
        (3 * cm_to_pt, 5 * cm_to_pt, 7 * cm_to_pt, 7 * cm_to_pt), rel=1e-4
    )
