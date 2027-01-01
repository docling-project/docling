# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import base64
import os
import random
import threading
import time
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path, PurePath
from unittest.mock import Mock, mock_open, patch
from urllib.parse import quote

import pytest
import requests
from bs4 import BeautifulSoup
from docling_core.types.doc import (
    CodeItem,
    DocItemLabel,
    GroupLabel,
    ImageRefMode,
    PictureItem,
    RichTableCell,
)
from docling_core.types.doc.document import ContentLayer
from docling_core.utils.settings import settings
from PIL import Image
from pydantic import AnyUrl, ValidationError

from docling.backend.html_backend import (
    _BR_SENTINEL,
    HTMLDocumentBackend,
    _warn_headers_without_origin,
)
from docling.backend.utils.image_resource_loader import (
    validate_url_safety as _validate_url_safety,
)
from docling.datamodel.backend_options import HTMLBackendOptions
from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.document import (
    ConversionResult,
    DoclingDocument,
    InputDocument,
    SectionHeaderItem,
)
from docling.document_converter import DocumentConverter, HTMLFormatOption
from docling.exceptions import OperationNotAllowed
from tests.fakes.image_server import PNG_1X1, SERVER_IP, local_server, use_test_network

from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import verify_document, verify_export

GENERATE = GEN_TEST_DATA


def _create_html_converter(backend_options):
    """Helper to create DocumentConverter with HTML format options."""
    return DocumentConverter(
        allowed_formats=[InputFormat.HTML],
        format_options={
            InputFormat.HTML: HTMLFormatOption(backend_options=backend_options)
        },
    )


def _convert_html(raw_html: bytes) -> DoclingDocument:
    """Helper to convert an HTML byte string with the HTML backend."""
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(raw_html))
    return backend.convert()


def test_html_math_span_uses_tex_attribute():
    doc = _convert_html(
        b'<p>Before <span data-math-tex="E=mc^2">E = mc<sup>2</sup></span> after.</p>'
        b'<p><span data-math-tex="">Visible text.</span></p>'
    )

    (formula,) = [item for item in doc.texts if item.label == DocItemLabel.FORMULA]
    assert formula.text == "E=mc^2"
    assert doc.export_to_markdown() == "Before $E=mc^2$ after.\n\nVisible text."


def test_html_list_figure_keeps_caption_with_its_picture():
    doc = _convert_html(
        b'<ul><li>item <figure><img src="test.png"><figcaption>cap</figcaption>'
        b"</figure></li></ul>"
    )

    (item,) = [item for item in doc.texts if item.label == DocItemLabel.LIST_ITEM]
    (picture,) = doc.pictures
    (caption,) = [item for item in doc.texts if item.label == DocItemLabel.CAPTION]
    assert item.text == "item"
    assert picture.parent == item.get_ref()
    assert caption.text == "cap"
    assert picture.captions == [caption.get_ref()]


def test_html_backend_options():
    options = HTMLBackendOptions()
    assert options.kind == "html"
    assert not options.fetch_images
    assert options.source_uri is None

    url = "http://example.com"
    source_location = AnyUrl(url=url)
    options = HTMLBackendOptions(source_uri=source_location)
    assert options.source_uri == source_location

    source_location = PurePath("/local/path/to/file.html")
    options = HTMLBackendOptions(source_uri=source_location)
    assert options.source_uri == source_location

    with pytest.raises(ValidationError, match="Input is not a valid path"):
        HTMLBackendOptions(source_uri=12345)


def test_resolve_relative_path():
    html_path = Path("./tests/data/html/sources/example_01.html")
    in_doc = InputDocument(
        path_or_stream=html_path,
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    html_doc = HTMLDocumentBackend(path_or_stream=html_path, in_doc=in_doc)
    html_doc.base_path = "/local/path/to/file.html"

    relative_path = "subdir/another.html"
    expected_abs_loc = "/local/path/to/subdir/another.html"
    assert html_doc._resolve_relative_path(relative_path) == expected_abs_loc

    absolute_path = "/absolute/path/to/file.html"
    with pytest.raises(
        ValueError, match="Absolute paths are not allowed with local base_path"
    ):
        html_doc._resolve_relative_path(absolute_path)

    html_doc.base_path = "http://my_host.com"
    protocol_relative_url = "//example.com/file.html"
    expected_abs_loc = "https://example.com/file.html"
    assert html_doc._resolve_relative_path(protocol_relative_url) == expected_abs_loc

    html_doc.base_path = "http://example.com"
    remote_relative_path = "subdir/file.html"
    expected_abs_loc = "http://example.com/subdir/file.html"
    assert html_doc._resolve_relative_path(remote_relative_path) == expected_abs_loc

    html_doc.base_path = "http://example.com"
    remote_relative_path = "https://my_host.com/my_page.html"
    expected_abs_loc = "https://my_host.com/my_page.html"
    assert html_doc._resolve_relative_path(remote_relative_path) == expected_abs_loc

    html_doc.base_path = "http://example.com"
    remote_relative_path = "/static/images/my_image.png"
    expected_abs_loc = "http://example.com/static/images/my_image.png"
    assert html_doc._resolve_relative_path(remote_relative_path) == expected_abs_loc

    # when base_path is None, paths pass through unchanged
    # (validation happens in _load_image_data for actual file access)
    html_doc.base_path = None

    # Paths pass through _resolve_relative_path unchanged
    assert html_doc._resolve_relative_path("subdir/file.html") == "subdir/file.html"

    # Remote URLs also pass through
    remote_url = "https://example.com/file.html"
    assert html_doc._resolve_relative_path(remote_url) == remote_url

    # Fragment-only hrefs must pass through unchanged
    html_doc.base_path = "/local/path/to/file.html"
    assert html_doc._resolve_relative_path("#section1") == "#section1"
    assert html_doc._resolve_relative_path("#") == "#"

    html_doc.base_path = "http://example.com/page.html"
    assert html_doc._resolve_relative_path("#section1") == "#section1"

    html_doc.base_path = None
    assert html_doc._resolve_relative_path("#section1") == "#section1"


def test_heading_levels():
    in_path = Path("tests/data/html/sources/wiki_duck.html")
    in_doc = InputDocument(
        path_or_stream=in_path,
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
    )
    backend = HTMLDocumentBackend(
        in_doc=in_doc,
        path_or_stream=in_path,
    )
    doc = backend.convert()

    found_lvl_1 = found_lvl_2 = False
    for item, _ in doc.iterate_items():
        if isinstance(item, SectionHeaderItem):
            if item.text == "Etymology":
                found_lvl_1 = True
                # h2 becomes level 1 because of h1 as title
                assert item.level == 1
            elif item.text == "Feeding":
                found_lvl_2 = True
                # h3 becomes level 2 because of h1 as title
                assert item.level == 2
    assert found_lvl_1 and found_lvl_2


@pytest.mark.parametrize(
    ("heading", "bold", "hyperlink"),
    [
        # Formatting or a link on one word does not apply to the whole heading
        ("<h2>Section <strong>bold</strong> heading</h2>", False, None),
        ("<h2><a href='https://example.com/'>Docs</a> and more</h2>", False, None),
        # Formatting or a link on all of the text is kept
        ("<h2><strong>All</strong> <strong>bold</strong></h2>", True, None),
        (
            "<h2><a href='https://example.com/'>Docs</a></h2>",
            False,
            "https://example.com/",
        ),
    ],
)
def test_heading_keeps_only_formatting_of_all_its_text(
    heading: str, bold: bool, hyperlink: str | None
):
    html = f"<html><body>{heading}<p>text</p></body></html>".encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    doc = in_doc._backend.convert()
    headers = [item for item in doc.texts if isinstance(item, SectionHeaderItem)]
    assert len(headers) == 1
    header = headers[0]
    assert bool(header.formatting and header.formatting.bold) is bold
    assert (str(header.hyperlink) if header.hyperlink else None) == hyperlink


def test_caption_with_partial_link_has_no_hyperlink():
    html = (
        b"<html><body><figure><img src='a.png' alt=''>"
        b"<figcaption>Female mallard in <a href='/wiki/Cornwall'>Cornwall</a>,"
        b" England</figcaption></figure></body></html>"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    doc = in_doc._backend.convert()
    captions = [item for item in doc.texts if item.label == DocItemLabel.CAPTION]
    assert len(captions) == 1
    assert captions[0].text.startswith("Female mallard in Cornwall")
    assert captions[0].hyperlink is None


def test_malformed_link_keeps_text_without_hyperlink():
    """A malformed URL gives no hyperlink, and the next link is not affected."""
    doc = _convert_html(
        b'<html><body><p><a href="https://api.example.com:{port}/v1">API</a>'
        b' and <a href="https://example.com/ok">ok</a></p></body></html>'
    )

    links = [(item.text, item.hyperlink) for item in doc.texts if item.text.strip()]
    assert links == [("API and ", None), ("ok", AnyUrl("https://example.com/ok"))]


def test_table_header_rowspan_without_body_does_not_crash():
    # A table whose only row is a `th` with rowspan (no body rows to span into)
    # used to raise IndexError: get_html_table_row_col counts no rows for an
    # all-header-rowspan row, so the grid was empty and the cell-placement read
    # went out of bounds. It should not crash and should keep the cell.
    src = b"<table><tr><th rowspan='2'>h</th></tr></table>"
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="t.html",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(src)).convert()

    assert len(doc.tables) == 1
    assert [cell.text for cell in doc.tables[0].data.table_cells] == ["h"]


def test_table_zero_span_defaults_to_one():
    # `colspan="0"` and `rowspan="0"` pass the numeric guard in _get_cell_spans,
    # so the span reaches the grid as 0 and the cell covers no grid position at
    # all: its text drops out of the table and the cells after it shift into the
    # place it should have taken.
    src = b'<table><tr><td colspan="0">A</td><td>B</td></tr></table>'
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="t.html",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(src)).convert()

    assert len(doc.tables) == 1
    assert doc.tables[0].data.num_cols == 2
    assert [[cell.text for cell in row] for row in doc.tables[0].data.grid] == [
        ["A", "B"]
    ]

    src = (
        b'<table><tr><td rowspan="0">A</td><td>B</td></tr>'
        b"<tr><td>C</td><td>D</td></tr></table>"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="t.html",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(src)).convert()

    assert len(doc.tables) == 1
    assert [[cell.text for cell in row] for row in doc.tables[0].data.grid] == [
        ["A", "B"],
        ["C", "D"],
    ]


def test_table_cell_text_separates_inline_text_from_block():
    # Inline text directly inside a <td> followed by a <p> used to be
    # concatenated without a separator in TableCell.text ("Kingdomof Norway").
    src = b"<table><tr><td>For the Kingdom<p>of Norway</p></td></tr></table>"
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="t.html",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(src)).convert()

    assert len(doc.tables) == 1
    cells = doc.tables[0].data.table_cells
    assert [cell.text.strip() for cell in cells] == ["For the Kingdom of Norway"]

    # A block tag at the start of a cell gets no leading separator, and inline
    # text that already ends with whitespace is not given a doubled one.
    assert (
        HTMLDocumentBackend.get_text(
            BeautifulSoup("<td><p>lead</p></td>", "html.parser").find("td")
        )
        == "lead  "
    )
    assert (
        HTMLDocumentBackend.get_text(
            BeautifulSoup("<td>trail <p>block</p></td>", "html.parser").find("td")
        )
        == "trail block  "
    )


def test_table_cell_text_skips_html_comments():
    # Comments in a cell, such as the placeholders that Vue renders or the
    # conditional comments of Outlook, used to be included in TableCell.text.
    src = (
        b"<table><tr><th>Plan</th><th>Price</th></tr>"
        b"<tr><td><span>Basic</span><!--v-if--></td>"
        b"<td><!--[--><span>$10</span><!--]--></td></tr>"
        b"<tr><td>Pro <!-- TODO: confirm --></td>"
        b"<td>Configure<!--[if gte vml 1]><v:shape/><![endif]--></td></tr></table>"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="t.html",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(src)).convert()

    assert len(doc.tables) == 1
    cells = doc.tables[0].data.table_cells
    assert [cell.text.strip() for cell in cells] == [
        "Plan",
        "Price",
        "Basic",
        "$10",
        "Pro",
        "Configure",
    ]


def test_table_cell_keeps_image_next_to_plain_text():
    # A cell with one plain text run was parsed as a plain TableCell, so an image
    # in the same cell was dropped. With a link, formatting or a second text run
    # in the cell, the image was kept.
    src = (
        b"<table>"
        b"<tr><td><p>Chart</p><img src='chart.png'></td><td>A</td></tr>"
        b"<tr><td><ul><li><img src='icon.png'></li><li>Item</li></ul></td>"
        b"<td>B</td></tr>"
        b"</table>"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="t.html",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(src)).convert()

    assert len(doc.tables) == 1
    cells = doc.tables[0].data.table_cells
    assert [cell.text.strip() for cell in cells] == ["Chart", "A", "Item", "B"]
    assert len(doc.pictures) == 2
    for picture, cell in zip(doc.pictures, (cells[0], cells[2])):
        # The picture is part of the content of its cell
        assert isinstance(cell, RichTableCell)
        ancestor = picture.parent
        while ancestor is not None and ancestor != cell.ref:
            ancestor = ancestor.resolve(doc).parent
        assert ancestor == cell.ref


@pytest.mark.parametrize(
    "huge", ["100000000", "9" * 5000], ids=["large", "long-digit-string"]
)
def test_table_oversized_spans_clamped_to_table_size(huge: str):
    # Declared spans far beyond the table must not size the grid: the table
    # keeps the shape of its real cells, and the spans stop at its edges.
    src = (
        f'<table><tr><td rowspan="{huge}">A</td><td colspan="{huge}">B</td></tr>'
        "<tr><td>C</td></tr></table>"
    ).encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="t.html",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(src)).convert()

    assert len(doc.tables) == 1
    data = doc.tables[0].data
    assert (data.num_rows, data.num_cols) == (2, 2)
    assert [(c.text, c.row_span, c.col_span) for c in data.table_cells] == [
        ("A", 2, 1),
        ("B", 1, 1),
        ("C", 1, 1),
    ]
    assert [[cell.text for cell in row] for row in data.grid] == [
        ["A", "B"],
        ["A", "C"],
    ]


def test_table_rowspan_shifts_later_cells_into_the_table():
    # A cell goes in the first column of its row that no earlier cell still
    # covers, so a rowspan pushes the cells of the rows it reaches to the
    # right: here "North" holds column 0 of all three rows, so Q1 lands in
    # column 1 and 10 in column 2, and the table is three columns wide. The
    # width used to be the colspan sum of the widest row (two), which put 10
    # and 20 past the last column: they were dropped from the grid and from
    # the exported markdown.
    src = (
        b'<table><tr><td rowspan="3">North</td></tr>'
        b"<tr><td>Q1</td><td>10</td></tr>"
        b"<tr><td>Q2</td><td>20</td></tr></table>"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="t.html",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(src)).convert()

    assert len(doc.tables) == 1
    data = doc.tables[0].data
    assert (data.num_rows, data.num_cols) == (3, 3)
    assert [[cell.text if cell else "" for cell in row] for row in data.grid] == [
        ["North", "", ""],
        ["North", "Q1", "10"],
        ["North", "Q2", "20"],
    ]
    assert "10" in doc.export_to_markdown()


@pytest.mark.parametrize(
    ("html", "expected_grid"),
    [
        pytest.param(
            b'<table><tr><td rowspan="2">a</td><td rowspan="2">b</td></tr>'
            b"<tr></tr>"
            b"<tr><td>c</td><td>d</td></tr></table>",
            [["a", "b"], ["a", "b"], ["c", "d"]],
            id="full-rowspan-covers-the-row",
        ),
        pytest.param(
            b"<table><tr></tr>"
            b"<tr><td>a</td><td>b</td></tr>"
            b"<tr></tr>"
            b"<tr><td>c</td><td>d</td></tr>"
            b"<tr></tr></table>",
            [["a", "b"], ["c", "d"]],
            id="uncovered-rows-add-nothing",
        ),
        pytest.param(
            b'<table><tr><td rowspan="2">a</td><td>b</td></tr>'
            b"<tr></tr>"
            b"<tr><td>c</td><td>d</td></tr></table>",
            [["a", "b"], ["a", ""], ["c", "d"]],
            id="partial-rowspan-covers-the-row",
        ),
        pytest.param(
            b'<table><tr><th rowspan="2">A</th><th rowspan="2">B</th></tr>'
            b"<tr></tr>"
            b"<tr><td>c</td><td>d</td></tr></table>",
            [["A", "B"], ["c", "d"]],
            id="th-header-rowspan-covers-the-row",
        ),
        pytest.param(
            b'<table><tr><td rowspan="3">a</td></tr>'
            b"<tr></tr>"
            b'<tr><th rowspan="2">C</th></tr>'
            b"<tr><td>c</td></tr></table>",
            [["a", "", ""], ["a", "", ""], ["a", "C", "c"]],
            id="th-row-header-after-the-row",
        ),
    ],
)
def test_table_row_without_cells(html: bytes, expected_grid: list[list[str]]):
    """Count a row without cells only when a rowspan covers it.

    A row without cells that a rowspan covers is a row of the table, so the rows
    after it keep their place. A row without cells that no rowspan covers holds
    no content and adds no row. An all-`<th>` header row is read as the column
    header, and the grid still has room for every data row. A row of `<th>`
    cells that all span several rows is a row header that shares its grid row
    with the next data row, and the grid is wide enough for the cells of both.

    Args:
        html: The HTML source of the table.
        expected_grid: The text expected in each slot of the grid.
    """
    doc = _convert_html(html)

    assert len(doc.tables) == 1
    data = doc.tables[0].data
    assert (data.num_rows, data.num_cols) == (len(expected_grid), len(expected_grid[0]))
    assert [[cell.text for cell in row] for row in data.grid] == expected_grid
    markdown = doc.export_to_markdown()
    for text in {text for row in expected_grid for text in row if text}:
        assert text in markdown


def test_table_rows_without_cells_stay_proportional_to_the_rows_with_cells():
    """Keep the grid proportional to the cells, not to the rows without them.

    A rowspan covers every `<tr>` without cells after it. A table keeps at most
    as many rows without cells as it has rows with cells, so one wide row and
    many empty `<tr>` elements cannot make the grid grow with the product of
    the two.
    """
    num_cells = 1000
    row = '<tr><td rowspan="65534">a</td>' + "<td>x</td>" * (num_cells - 1) + "</tr>"
    doc = _convert_html(f"<table>{row}{'<tr></tr>' * 2000}</table>".encode())

    data = doc.tables[0].data
    assert (data.num_rows, data.num_cols) == (2, num_cells)
    assert len(data.table_cells) == num_cells
    assert "a" in doc.export_to_markdown()


def test_table_ending_with_a_row_header_row_keeps_its_cells():
    """Give the grid a row for the row headers that follow the last data row."""
    doc = _convert_html(
        b'<table><tr><td>a</td></tr><tr><th rowspan="2">x</th></tr></table>'
    )

    data = doc.tables[0].data
    assert [[cell.text for cell in row] for row in data.grid] == [["a"], ["x"]]
    assert "x" in doc.export_to_markdown()


@pytest.mark.parametrize(
    ("html", "expected_grid"),
    [
        pytest.param(
            b'<table><tr><td rowspan="2">t1</td></tr>'
            b'<tr><th rowspan="2">t3</th></tr>'
            b'<tr><td rowspan="2">t4</td><td rowspan="3">t5</td></tr>'
            b'<tr><td rowspan="3">t8</td><td>t9</td><td rowspan="2">t10</td></tr>'
            b"</table>",
            [
                ["t1", "", "", "", ""],
                ["t1", "t3", "t4", "t5", ""],
                ["t8", "t9", "t4", "t5", "t10"],
            ],
            id="row-header-shifts-the-cells-of-later-rows",
        ),
        pytest.param(
            b'<table><tr><td rowspan="2">x4</td></tr>'
            b'<tr><th rowspan="3">x5</th></tr>'
            b'<tr><td>x6</td><th rowspan="3">x7</th></tr>'
            b'<tr><th rowspan="2">x9</th><td rowspan="3">x10</td><td>x11</td></tr>'
            b"</table>",
            [
                ["x4", "", "", "", ""],
                ["x4", "x5", "x6", "x7", ""],
                ["x9", "x5", "x10", "x7", "x11"],
            ],
            id="rowspans-cover-the-columns-past-the-declared-width",
        ),
    ],
)
def test_table_width_keeps_cells_shifted_past_the_declared_width(
    html: bytes, expected_grid: list[list[str]]
):
    """Keep the cells that rowspans shift past the width the rows declare.

    A cell that starts past the declared width still covers the columns below
    it, so it shifts the cells of the rows it reaches. The table is wide enough
    for all of them, and no cell starts outside the grid.

    Args:
        html: The HTML source of the table.
        expected_grid: The text expected in each slot of the grid.
    """
    doc = _convert_html(html)

    data = doc.tables[0].data
    assert [[cell.text for cell in row] for row in data.grid] == expected_grid
    assert all(cell.start_col_offset_idx < data.num_cols for cell in data.table_cells)
    markdown = doc.export_to_markdown()
    for text in {text for row in expected_grid for text in row if text}:
        assert text in markdown


def test_table_width_keeps_a_cell_that_starts_past_the_declared_width():
    """Keep a cell that starts after the columns the rows declare.

    The widest row of this table declares seven columns, but the rowspans of
    the rows above push the last cells of the third row to column fourteen. The
    grid has room for them, so no text is lost.
    """
    doc = _convert_html(
        b'<table><tr><td colspan="3" rowspan="4">c4</td></tr>'
        b"<tr></tr>"
        b'<tr><td colspan="3" rowspan="6">c9</td>'
        b'<td colspan="4" rowspan="4">c10</td></tr>'
        b'<tr><td colspan="4" rowspan="2">c15</td><td>c16</td></tr></table>'
    )

    data = doc.tables[0].data
    assert (data.num_rows, data.num_cols) == (4, 15)
    assert [cell.text for cell in data.grid[3]] == (
        ["c4"] * 3 + ["c9"] * 3 + ["c10"] * 4 + ["c15"] * 4 + ["c16"]
    )
    assert all(cell.start_col_offset_idx < data.num_cols for cell in data.table_cells)
    assert "c16" in doc.export_to_markdown()


def test_table_width_stays_within_the_grid_cell_limit():
    """Keep a table with large declared spans within the grid cell limit.

    Every row declares the widest colspan and rowspans over the whole table, so
    each row shifts the next one sideways. The width stops at the number of
    columns that keeps the grid within the cell limit, so the table cannot grow
    with the product of the declared spans and the rows they reach.
    """
    num_rows, cells_per_row = 100, 51
    row = '<tr><td colspan="1000" rowspan="65534">a</td>' + (
        '<td rowspan="65534">b</td>' * (cells_per_row - 1)
    )
    doc = _convert_html(f"<table>{row * num_rows}</table>".encode())

    data = doc.tables[0].data
    assert data.num_rows == num_rows
    assert data.num_rows * data.num_cols <= settings.max_table_cells


@pytest.mark.parametrize(
    ("html", "expected_grid"),
    [
        pytest.param(
            b'<table><tr><th rowspan="3">x1</th></tr>'
            b'<tr><th rowspan="3">x2</th></tr>'
            b'<tr><td rowspan="2">x3</td></tr></table>',
            [["x1", "", ""], ["x1", "x2", "x3"]],
            id="data-cell-rowspan-reaches-a-row-header",
        ),
        pytest.param(
            b'<table><tr><td rowspan="2">x1</td></tr>'
            b'<tr><th rowspan="3" colspan="2">x2</th></tr>'
            b'<tr><th rowspan="3" colspan="2">x3</th></tr></table>',
            [["x1", ""], ["x1", "x2"], ["x3", "x2"]],
            id="row-headers-with-colspan-share-a-column",
        ),
    ],
)
def test_table_cells_do_not_cover_the_slots_of_other_cells(
    html: bytes, expected_grid: list[list[str]]
):
    """Give each slot of the grid to one cell, so that no text is hidden.

    The row headers share their grid rows with the data rows after them, so the
    declared rowspan of a cell can reach a slot that another cell holds. The
    spans of the recorded cell stop before such a slot.

    Args:
        html: The HTML source of the table.
        expected_grid: The text expected in each slot of the grid.
    """
    doc = _convert_html(html)

    data = doc.tables[0].data
    slots = [
        (row, col)
        for cell in data.table_cells
        for row in range(cell.start_row_offset_idx, cell.end_row_offset_idx)
        for col in range(cell.start_col_offset_idx, cell.end_col_offset_idx)
    ]
    assert len(slots) == len(set(slots))
    assert [[cell.text for cell in row] for row in data.grid] == expected_grid
    markdown = doc.export_to_markdown()
    for text in {text for row in expected_grid for text in row if text}:
        assert text in markdown


def _random_table_html(rng: random.Random) -> tuple[bytes, set[str]]:
    """Build a small table with random spans, and the text of each of its cells.

    The table mixes data rows, row headers that span several rows, cells with
    rowspan and colspan, and rows without cells.

    Args:
        rng: The random generator, so that a failure can be reproduced.

    Returns:
        The HTML source of the table, and the text of each cell of the source.
    """
    parts = ["<table>"]
    texts: set[str] = set()
    counter = 0
    for _ in range(rng.randint(1, 6)):
        if rng.random() < 0.2:
            parts.append("<tr></tr>")
            continue
        cells: list[str] = []
        is_row_header = rng.random() < 0.3
        for _ in range(rng.randint(1, 2) if is_row_header else rng.randint(1, 4)):
            counter += 1
            text = f"{'h' if is_row_header else 'c'}{counter}"
            texts.add(text)
            name = "th" if is_row_header or rng.random() < 0.2 else "td"
            attributes = ""
            if is_row_header:
                attributes += f' rowspan="{rng.randint(2, 4)}"'
            else:
                if rng.random() < 0.4:
                    attributes += f' rowspan="{rng.randint(2, 4)}"'
                if rng.random() < 0.4:
                    attributes += f' colspan="{rng.randint(2, 3)}"'
            if is_row_header and rng.random() < 0.3:
                attributes += f' colspan="{rng.randint(2, 3)}"'
            cells.append(f"<{name}{attributes}>{text}</{name}>")
        parts.append("<tr>" + "".join(cells) + "</tr>")
    parts.append("</table>")
    return "".join(parts).encode(), texts


def test_random_tables_keep_every_cell_in_the_grid():
    """Keep every cell of a random table on a slot of its own inside the grid.

    Whatever the spans and the rows without cells declare, the grid holds the
    text of every cell of the source, no cell record reaches past the grid, and
    no two cells hold the same slot. Otherwise the export hides text.
    """
    rng = random.Random(20241202)
    for _ in range(150):
        html, source_texts = _random_table_html(rng)
        data = _convert_html(html).tables[0].data

        grid_texts = {cell.text for row in data.grid for cell in row if cell.text}
        assert source_texts <= grid_texts, html

        slots: set[tuple[int, int]] = set()
        for cell in data.table_cells:
            assert 0 <= cell.start_row_offset_idx < cell.end_row_offset_idx, html
            assert 0 <= cell.start_col_offset_idx < cell.end_col_offset_idx, html
            assert cell.end_row_offset_idx <= data.num_rows, html
            assert cell.end_col_offset_idx <= data.num_cols, html
            for row in range(cell.start_row_offset_idx, cell.end_row_offset_idx):
                for col in range(cell.start_col_offset_idx, cell.end_col_offset_idx):
                    assert (row, col) not in slots, html
                    slots.add((row, col))


def test_table_row_header_rowspan_keeps_the_row_cells():
    # The row-header form of the same shift: the spanning "<th>2025</th>" row
    # holds column 0, so the cells of the data rows start in column 1 and the
    # table needs a column the header row does not declare.
    src = (
        b"<table>"
        b"<tr><th>Month</th><th>Revenue</th></tr>"
        b'<tr><th rowspan="2">2025</th></tr>'
        b"<tr><td>January</td><td>$134</td></tr>"
        b"<tr><td>February</td><td>$150</td></tr>"
        b"</table>"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="t.html",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(src)).convert()

    assert len(doc.tables) == 1
    data = doc.tables[0].data
    assert [cell.text for cell in data.table_cells] == [
        "Month",
        "Revenue",
        "2025",
        "January",
        "$134",
        "February",
        "$150",
    ]
    grid_texts = [cell.text for row in data.grid for cell in row if cell.text]
    assert grid_texts == [cell.text for cell in data.table_cells]
    assert "$134" in doc.export_to_markdown()


# The "two headers" table of the W3C WAI tables tutorial: an empty corner cell,
# a header row of days and a header column of times.
_SCOPE_HEAD_ROW = (
    b'<tr><td></td><th scope="col">Monday</th><th scope="col">Tuesday</th></tr>'
)
_SCOPE_BODY_ROWS = (
    b'<tr><th scope="row">09:00 - 11:00</th><td>Closed</td><td>Open</td></tr>'
    b'<tr><th scope="row">11:00 - 13:00</th><td>Open</td><td>Closed</td></tr>'
)


@pytest.mark.parametrize(
    "body",
    [
        _SCOPE_HEAD_ROW + _SCOPE_BODY_ROWS,
        b"<thead>"
        + _SCOPE_HEAD_ROW
        + b"</thead><tbody>"
        + _SCOPE_BODY_ROWS
        + b"</tbody>",
        (_SCOPE_HEAD_ROW + _SCOPE_BODY_ROWS)
        .replace(b'"col"', b'"COLGROUP"')
        .replace(b'"row"', b'"RowGroup"'),
        (_SCOPE_HEAD_ROW + _SCOPE_BODY_ROWS).replace(b">Monday<", b"><b>Monday</b><"),
    ],
    ids=["scope", "scope_in_thead", "group_scope_any_case", "rich_header_cell"],
)
def test_table_th_scope_sets_the_header_flags(body):
    """The scope attribute of a <th> names the cells that it is a header for
    (HTML Standard, the th element). It was ignored: the empty <td> corner
    cell made Monday and Tuesday row headers, so the dataframe export had no
    column names and kept the days as its first data row.
    """
    doc = _convert_html(b"<table>" + body + b"</table>")

    table = doc.tables[0]
    cells = {cell.text: cell for cell in table.data.table_cells}
    for day in ("Monday", "Tuesday"):
        assert (cells[day].column_header, cells[day].row_header) == (True, False)
    for slot in ("09:00 - 11:00", "11:00 - 13:00"):
        assert (cells[slot].column_header, cells[slot].row_header) == (False, True)
    if b"<b>" in body:
        # The rich cell path sets the same flags.
        assert isinstance(cells["Monday"], RichTableCell)
    else:
        df = table.export_to_dataframe(doc=doc)
        assert list(df.columns) == ["", "Monday", "Tuesday"]
        assert df.iloc[0].tolist() == ["09:00 - 11:00", "Closed", "Open"]


def test_table_th_without_scope_keeps_the_row_based_flags():
    # Without scope, a <th> in a row of only <th> cells is a column header and
    # a <th> in a row that has a <td> is a row header, as before.
    doc = _convert_html(
        b"<table><tr><th>Day</th><th>Hours</th></tr>"
        b"<tr><th>Monday</th><td>09:00 - 17:00</td></tr></table>"
    )

    flags = {
        cell.text: (cell.column_header, cell.row_header)
        for cell in doc.tables[0].data.table_cells
    }
    assert flags == {
        "Day": (True, False),
        "Hours": (True, False),
        "Monday": (False, True),
        "09:00 - 17:00": (False, False),
    }


_THEAD = b"<thead><tr><th>Item</th><th>Amount</th></tr></thead>"
_TFOOT = b"<tfoot><tr><td>Total</td><td>10</td></tr></tfoot>"


@pytest.mark.parametrize(
    "body,expected_grid",
    [
        (
            _THEAD + b"<tbody><tr><td>Widgets</td><td>10</td></tr></tbody>" + _TFOOT,
            [["Item", "Amount"], ["Widgets", "10"], ["Total", "10"]],
        ),
        # HTML 4 placed tfoot before tbody; the table model still ends with it.
        (
            _THEAD + _TFOOT + b"<tbody><tr><td>Widgets</td><td>10</td></tr></tbody>",
            [["Item", "Amount"], ["Widgets", "10"], ["Total", "10"]],
        ),
        (
            b"<tbody><tr><td>Widgets</td><td>4</td></tr></tbody>"
            + _TFOOT
            + b"<tbody><tr><td>Gadgets</td><td>6</td></tr></tbody>",
            [["Widgets", "4"], ["Gadgets", "6"], ["Total", "10"]],
        ),
        (
            _THEAD
            + b'<tfoot><tr><td rowspan="2">Total</td><td>10</td></tr></tfoot>'
            + b"<tbody><tr><td>Widgets</td><td>10</td></tr></tbody>",
            [["Item", "Amount"], ["Widgets", "10"], ["Total", "10"]],
        ),
    ],
    ids=["tfoot_last", "tfoot_first", "tfoot_between", "tfoot_first_rowspan"],
)
def test_table_tfoot_rows_are_kept(body, expected_grid):
    """Regression: <tfoot> is a standard table section, but only thead/tbody
    were unwrapped before scanning rows. Footer totals then stayed nested
    inside <tfoot> and were dropped from the grid. Wherever the tfoot sits in
    the source, its rows come last in the table model.
    """
    src = b"<table>" + body + b"</table>"
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="t.html",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(src)).convert()

    assert len(doc.tables) == 1
    assert doc.tables[0].data.num_rows == 3
    grid = [[cell.text for cell in row] for row in doc.tables[0].data.grid]
    assert grid == expected_grid
    if b"rowspan=" in body:
        total = next(c for c in doc.tables[0].data.table_cells if c.text == "Total")
        assert total.end_row_offset_idx - total.start_row_offset_idx == 1


def test_table_inside_figure_is_parsed():
    """Regression: LaTeXML wraps tables in <figure class="ltx_table">."""
    html = (
        b"<html><body>"
        b'<figure class="ltx_table">'
        b"<table>"
        b"<tr><th>A</th><th>B</th></tr>"
        b"<tr><td>1</td><td>2</td></tr>"
        b"</table>"
        b"<figcaption>Table 1: demo caption.</figcaption>"
        b"</figure>"
        b"</body></html>"
    )

    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html))
    doc = backend.convert()

    assert len(doc.tables) == 1
    assert doc.tables[0].data.num_rows == 2
    assert doc.tables[0].data.num_cols == 2
    assert [cell.text for cell in doc.tables[0].data.table_cells] == [
        "A",
        "B",
        "1",
        "2",
    ]

    # Assert caption is linked to the table
    assert len(doc.tables[0].captions) == 1
    cap_ref = doc.tables[0].captions[0]
    cap_item = cap_ref.resolve(doc)
    assert cap_item.text == "Table 1: demo caption."
    assert cap_item.label == DocItemLabel.CAPTION


def test_table_caption_is_parsed():
    """Regression: <caption> is the element HTML defines for table captions."""
    html = (
        b"<html><body>"
        b"<table>"
        b"<caption>Table 1: sales by region</caption>"
        b"<tr><th>A</th><th>B</th></tr>"
        b"<tr><td>1</td><td>2</td></tr>"
        b"</table>"
        b"</body></html>"
    )

    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html)).convert()

    assert len(doc.tables) == 1
    assert [cell.text for cell in doc.tables[0].data.table_cells] == [
        "A",
        "B",
        "1",
        "2",
    ]

    assert len(doc.tables[0].captions) == 1
    cap_item = doc.tables[0].captions[0].resolve(doc)
    assert cap_item.text == "Table 1: sales by region"
    assert cap_item.label == DocItemLabel.CAPTION
    assert "Table 1: sales by region" in doc.export_to_markdown()


def test_empty_table_caption_is_skipped():
    """A whitespace-only <caption> should not produce a caption item."""
    html = b"<html><body><table><caption>  </caption><tr><td>1</td></tr></table></body></html>"

    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html)).convert()

    assert len(doc.tables) == 1
    assert doc.tables[0].captions == []
    assert doc.texts == []


def test_image_inside_figure_is_parsed():
    """Regular HTML figures with images should still be parsed."""
    html = (
        b"<html><body>"
        b"<figure>"
        b'<img src="x.png" alt="alt"/>'
        b"<figcaption>cap</figcaption>"
        b"</figure>"
        b"</body></html>"
    )

    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html))
    doc = backend.convert()

    assert len(doc.pictures) == 1

    # Assert caption is linked to the picture and no duplicates exist
    assert len(doc.pictures[0].captions) == 1
    cap_ref = doc.pictures[0].captions[0]
    cap_item = cap_ref.resolve(doc)
    assert cap_item.text == "cap"

    # Ensure exactly one caption item was emitted and linked to the picture
    caption_items = [t for t in doc.texts if t.label == DocItemLabel.CAPTION]
    assert len(caption_items) == 1
    assert caption_items[0].text == "cap"


def test_table_and_image_inside_figure_are_parsed():
    """A figure containing both an image and a table should preserve both."""
    html = (
        b"<html><body>"
        b"<figure>"
        b'<img src="a.png" alt="alt"/>'
        b"<table>"
        b"<tr><td>x</td></tr>"
        b"</table>"
        b"<figcaption>cap</figcaption>"
        b"</figure>"
        b"</body></html>"
    )

    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html))
    doc = backend.convert()

    assert len(doc.pictures) == 1
    assert len(doc.tables) == 1

    assert doc.tables[0].data.num_rows == 1
    assert doc.tables[0].data.num_cols == 1
    assert [cell.text for cell in doc.tables[0].data.table_cells] == ["x"]

    # The image should claim the figcaption
    assert len(doc.pictures[0].captions) == 1
    assert doc.pictures[0].captions[0].resolve(doc).text == "cap"

    # The table should NOT have the caption
    assert len(doc.tables[0].captions) == 0


@pytest.mark.parametrize(
    "figure",
    [
        '<figure><img src="x.png" alt="x"><figcaption>Caption text</figcaption></figure>',
        '<img src="x.png" alt="Caption text">',
    ],
)
def test_image_caption_stays_in_the_section_of_its_image(figure: str):
    html = (
        f"<html><body><h1>One</h1>{figure}<p>Para one.</p>"
        "<h1>Two</h1><p>Para two.</p></body></html>"
    ).encode()
    doc = _convert_html(html)

    picture = doc.pictures[0]
    section = picture.parent.resolve(doc)
    assert section.text == "One"
    # The caption is a child of its picture, so it stays in section "One"
    caption = picture.captions[0].resolve(doc)
    assert caption.text == "Caption text"
    assert [child.cref for child in picture.children] == [caption.self_ref]
    para = next(t for t in doc.texts if t.text == "Para one.")
    assert [child.cref for child in section.children] == [
        picture.self_ref,
        para.self_ref,
    ]
    assert [child.resolve(doc).label for child in doc.body.children] == [
        DocItemLabel.TITLE,
        DocItemLabel.TITLE,
    ]


@pytest.mark.parametrize(
    ("figure", "expected"),
    [
        ("<figure>Quote text<figcaption>cap</figcaption></figure>", ["Quote text"]),
        # The boundary space stays on the plain neighbours, outside the code run.
        ("<figure>one <code>two</code> three</figure>", ["one ", "two", " three"]),
        ("<figure><em>one</em> two</figure>", ["one ", "two"]),
        ('<figure><img src="x.png"/>after</figure>', ["after"]),
    ],
)
def test_text_directly_inside_figure_is_kept(figure: str, expected: list[str]):
    html = f"<html><body><h1>Title</h1>{figure}</body></html>".encode()

    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html))
    doc = backend.convert()

    body_texts = [t.text for t in doc.texts if t.label != DocItemLabel.CAPTION]
    assert body_texts == ["Title", *expected]
    # The <figcaption> is still emitted once, as a caption
    assert [t.text for t in doc.texts if t.label == DocItemLabel.CAPTION] == (
        ["cap"] if "figcaption" in figure else []
    )


@pytest.mark.parametrize(
    "figure",
    [
        '<figure><img src="a.png"/><img src="b.png"/><figcaption>cap</figcaption></figure>',
        '<figure><img src="a.png"/><figcaption>cap</figcaption></figure>',
        '<figure><img src="a.png" style="display:none"/><img src="b.png"/><figcaption>cap</figcaption></figure>',
        '<figure><img src="a.png" aria-hidden="true"/><img src="b.png"/><figcaption>cap</figcaption></figure>',
        '<figure><figcaption><img src="icon.png"/>cap</figcaption><img src="b.png"/></figure>',
        '<figure><p><img src="a.png"/><img src="b.png"/></p><figcaption>cap</figcaption></figure>',
    ],
)
def test_figure_keeps_one_caption(figure: str):
    html = f"<html><body><h1>Title</h1>{figure}</body></html>".encode()

    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html))
    doc = backend.convert()

    assert [t.text for t in doc.texts if t.label == DocItemLabel.CAPTION] == ["cap"]


def test_figure_later_image_falls_back_to_its_alt_text():
    html = (
        b"<html><body><h1>Title</h1>"
        b'<figure><img src="a.png" alt="panel A"/><img src="b.png" alt="panel B"/>'
        b"<figcaption>cap</figcaption></figure></body></html>"
    )

    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html))
    doc = backend.convert()

    assert [t.text for t in doc.texts if t.label == DocItemLabel.CAPTION] == [
        "cap",
        "panel B",
    ]
    assert [c.resolve(doc).text for c in doc.pictures[0].captions] == ["cap"]


def test_figure_caption_claim_is_reset_between_conversions():
    # A backend can convert more than once. Every run must claim the figure
    # captions again, because the claimed figure identities are per-run state.
    html = (
        b"<html><body><h1>Title</h1>"
        b'<figure><img src="a.png" alt="first"/><img src="b.png" alt="second"/>'
        b"<figcaption>one</figcaption></figure>"
        b'<figure><img src="c.png" alt="third"/><figcaption>two</figcaption></figure>'
        b"</body></html>"
    )

    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html))

    runs: list[list[str]] = []
    for _ in range(2):
        doc = backend.convert()
        runs.append([picture.caption_text(doc) for picture in doc.pictures])

    assert runs == [["one", "second", "two"], ["one", "second", "two"]]


def test_ordered_lists():
    test_set: list[tuple[bytes, str]] = []

    test_set.append(
        (
            b"<html><body><ol><li>1st item</li><li>2nd item</li></ol></body></html>",
            "1. 1st item\n2. 2nd item",
        )
    )
    test_set.append(
        (
            b'<html><body><ol start="1"><li>1st item</li><li>2nd item</li></ol></body></html>',
            "1. 1st item\n2. 2nd item",
        )
    )
    test_set.append(
        (
            b'<html><body><ol start="2"><li>1st item</li><li>2nd item</li></ol></body></html>',
            "2. 1st item\n3. 2nd item",
        )
    )
    test_set.append(
        (
            b'<html><body><ol start="0"><li>1st item</li><li>2nd item</li></ol></body></html>',
            "0. 1st item\n1. 2nd item",
        )
    )
    test_set.append(
        (
            b'<html><body><ol start="-5"><li>1st item</li><li>2nd item</li></ol></body></html>',
            "1. 1st item\n2. 2nd item",
        )
    )
    test_set.append(
        (
            b'<html><body><ol start="foo"><li>1st item</li><li>2nd item</li></ol></body></html>',
            "1. 1st item\n2. 2nd item",
        )
    )
    # A start that is not an HTML integer (superscript two, Roman numeral eight,
    # Arabic-Indic three, fullwidth nine, empty) or that exceeds the 32-bit range
    # is ignored, as in browsers. None of these values fails the conversion.
    for invalid in [
        "\u00b2",
        "\u2167",
        "\u0663",
        "\uff19",
        "",
        "2147483648",
        "9" * 4300,
    ]:
        test_set.append(
            (
                f'<html><body><ol start="{invalid}"><li>1st item</li><li>2nd item</li></ol></body></html>'.encode(),
                "1. 1st item\n2. 2nd item",
            )
        )
    # The HTML rules for parsing integers accept leading whitespace, a plus sign
    # and leading zeros, and they ignore the text after the digits.
    for valid, number in [
        (" 3", 3),
        ("+3", 3),
        ("007", 7),
        ("3 ", 3),
        ("3.5", 3),
        ("3abc", 3),
        ("2147483647", 2147483647),
    ]:
        test_set.append(
            (
                f'<html><body><ol start="{valid}"><li>1st item</li><li>2nd item</li></ol></body></html>'.encode(),
                f"{number}. 1st item\n{number + 1}. 2nd item",
            )
        )

    for idx, pair in enumerate(test_set):
        in_doc = InputDocument(
            path_or_stream=BytesIO(pair[0]),
            format=InputFormat.HTML,
            backend=HTMLDocumentBackend,
            filename="test",
        )
        backend = HTMLDocumentBackend(
            in_doc=in_doc,
            path_or_stream=BytesIO(pair[0]),
        )
        doc: DoclingDocument = backend.convert()
        assert doc
        assert doc.export_to_markdown() == pair[1], f"Error in case {idx}"


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        # A CSS string sets the marker the browser renders for the item
        (
            "<li style=\"list-style-type: '3. ';\">three</li>"
            "<li style='list-style-type: \"4. \"'>four</li>",
            "3. three\n4. four",
        ),
        # Keyword values keep the computed number
        (
            '<li style="list-style-type: none;">one</li>'
            '<li style="list-style-type: lower-alpha">two</li>',
            "1. one\n2. two",
        ),
    ],
)
def test_ordered_list_item_marker_from_list_style_string(items: str, expected: str):
    html = f"<html><body><ol>{items}</ol></body></html>".encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    doc = in_doc._backend.convert()
    assert doc.export_to_markdown() == expected


@pytest.mark.parametrize(
    ("item", "expected"),
    [
        # Text in inline or block tags is visible: the item is not a wrapper
        ('<li style="list-style-type: none"><strong>Bold</strong></li>', "- **Bold**"),
        ('<li style="list-style-type: none"><p>Para</p></li>', "- Para"),
        (
            '<li style="list-style-type: none"><span>Hello</span>'
            "<ul><li>sub</li></ul></li>",
            "- Hello\n    - sub",
        ),
        # Without visible text, the item only wraps a nested list
        (
            '<li style="list-style-type: none"><ul><li>sub</li></ul></li>',
            "- sub",
        ),
        (
            '<li style="list-style-type: none"><ol><li>a</li><li>b</li></ol></li>',
            "1. a\n2. b",
        ),
    ],
)
def test_list_style_none_item_keeps_formatted_text(item: str, expected: str):
    html = f"<html><body><ul>{item}</ul></body></html>".encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    doc = in_doc._backend.convert()
    assert doc.export_to_markdown() == expected


def test_list_item_markers_survive_html_export_round_trip():
    # Docling's HTML export writes the original list item markers as a CSS
    # string list-style-type. Converting that HTML again must keep them.
    src = DoclingDocument(name="src")
    group = src.add_list_group(name="list")
    for marker, text in [("3.", "three"), ("4.", "four")]:
        src.add_list_item(text=text, enumerated=True, marker=marker, parent=group)

    html = src.export_to_html().encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="round_trip.html",
    )
    doc = in_doc._backend.convert()
    items = [item for item in doc.texts if item.label == DocItemLabel.LIST_ITEM]
    assert [(item.marker, item.text) for item in items] == [
        ("3.", "three"),
        ("4.", "four"),
    ]


@pytest.mark.parametrize(
    "html,expected",
    [
        pytest.param(
            "<ul><li>alpha<li>beta<li>gamma</ul>",
            "- alpha\n- beta\n- gamma",
            id="ul",
        ),
        pytest.param("<ol><li>one<li>two</ol>", "1. one\n2. two", id="ol"),
        pytest.param(
            "<ul><li>a<li>b</li><li>c</li></ul>",
            "- a\n- b\n- c",
            id="first-li-unclosed",
        ),
        pytest.param(
            "<ul><li>a<ul><li>b<li>c</ul><li>d</ul>",
            "- a\n    - b\n    - c\n- d",
            id="nested-list",
        ),
        pytest.param(
            "<ul><li>a<p>para<li>b</ul>", "- a para\n- b", id="li-after-open-p"
        ),
        pytest.param(
            "<dl><dt>A<dd>B<dt>C<dd>D</dl>",
            "- **A**\n    - B\n- **C**\n    - D",
            id="dl",
        ),
        pytest.param(
            "<table><tr><td>a<td>b<tr><td>c<td>d</table>",
            "| a   | b   |\n|-----|-----|\n| c   | d   |",
            id="table",
        ),
        pytest.param(
            "<table><tr><th>H1<th>H2<tr><td>1<td>2</table>",
            "|   H1 |   H2 |\n|------|------|\n|    1 |    2 |",
            id="table-header",
        ),
        pytest.param(
            "<table><tbody><tr><td>1<td>2<tr><td>3<td>4</tbody></table>",
            "|   1 |   2 |\n|-----|-----|\n|   3 |   4 |",
            id="table-tbody",
        ),
        pytest.param(
            "<table><tr><td>a</td><td>b</td><tr><td>c</td><td>d</td></tr></table>",
            "| a   | b   |\n|-----|-----|\n| c   | d   |",
            id="first-tr-unclosed",
        ),
        pytest.param(
            "<table><tr><td>x<table><tr><td>i<td>j</table><td>y</table>",
            "| x  i j   | y   |\n|----------|-----|",
            id="nested-table",
        ),
    ],
)
def test_omitted_end_tags(html: str, expected: str):
    """Optional end tags (li, dt, dd, td, th, tr) close like in a browser."""
    src = f"<html><body>{html}</body></html>".encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(src)).convert()
    assert doc.export_to_markdown() == expected


@pytest.mark.parametrize(
    ("sections", "expected"),
    [
        (("thead", "tbody"), [["Heading"], ["Body"]]),
        (("THEAD", "TBODY"), [["Heading"], ["Body"]]),
        (("tbody", "tbody"), [["Body"], ["Body"]]),
        (("tbody", "tfoot"), [["Body"], ["Total"]]),
    ],
    ids=["head-to-body", "uppercase", "adjacent-bodies", "body-to-foot"],
)
def test_table_omitted_row_group_end_tags(
    sections: tuple[str, str], expected: list[list[str]]
) -> None:
    rows = {
        "thead": "<tr><th>Heading",
        "tbody": "<tr><td>Body",
        "tfoot": "<tr><td>Total",
    }
    first, second = sections
    start = f"<table><{first}>{rows[first.lower()]}"
    rest = f"<{second}>{rows[second.lower()]}</table>"
    converter = DocumentConverter(allowed_formats=[InputFormat.HTML])

    for html in (start + f"</{first}>" + rest, start + rest):
        doc = converter.convert(
            DocumentStream(name="table.html", stream=BytesIO(html.encode()))
        ).document
        (table,) = doc.tables
        assert [[cell.text for cell in row] for row in table.data.grid] == expected


@pytest.mark.parametrize(
    "group", ["", "<thead>", "<tbody>", "<tfoot>"], ids=["row", "head", "body", "foot"]
)
def test_table_omitted_colgroup_end_tag(group: str) -> None:
    doc = _convert_html(f"<table><colgroup><col>{group}<tr><td>A</table>".encode())

    (table,) = doc.tables
    assert [[cell.text for cell in row] for row in table.data.grid] == [["A"]]


def test_table_omitted_colgroup_end_tag_before_colgroup() -> None:
    html = b"<table><colgroup><col><colgroup><col></colgroup><tr><td>A</table>"
    backend = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="table.html",
    )._backend
    assert isinstance(backend, HTMLDocumentBackend)
    doc = backend.convert()

    assert [[cell.text for cell in row] for row in doc.tables[0].data.grid] == [["A"]]
    assert backend.soup is not None
    assert len(backend.soup.select("table > colgroup")) == 2


def test_table_omitted_row_group_end_tags_keep_nested_table() -> None:
    html = (
        b"<table><tbody><tr><td>Outer"
        b"<table><thead><tr><th>Inner<tbody><tr><td>Value</table>"
        b"<tr><td>Tail</table>"
    )
    doc = _convert_html(html)
    outer, inner = doc.tables
    assert [[cell.text for cell in row] for row in inner.data.grid] == [
        ["Inner"],
        ["Value"],
    ]
    assert outer.data.grid[1][0].text == "Tail"


def test_orig_keeps_source_text():
    """Regression for #4423: `text` is sanitized, `orig` keeps the source text."""
    html = (
        "<html><body>"
        "<p>See §§ 3\u20135 and \u201cquoted\u201d text \u2026 it\u2019s kept.</p>"
        "<ul><li>Item 3\u20135 with <b>bold</b> \u201ctext\u201d</li></ul>"
        "</body></html>"
    ).encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html))
    doc: DoclingDocument = backend.convert()
    items = {item.text: item for item in doc.texts if item.text}

    paragraph = items['See §§ 3-5 and "quoted" text ... it\'s kept.']
    assert (
        paragraph.orig
        == "See §§ 3\u20135 and \u201cquoted\u201d text \u2026 it\u2019s kept."
    )
    assert items["Item 3-5 with "].orig == "Item 3\u20135 with "
    assert items['"text"'].orig == "\u201ctext\u201d"


def test_nested_table_in_list_item():
    """Regression for #3508: a <table> nested inside an <ol>/<li> must be parsed
    as a table instead of being flattened into the list item's text.

    Previously the nested table was recursed into as flow content, so its cells
    collapsed into the list item text and the cells' inner <ul> items were hoisted
    into the ordered list (breaking the numbering).
    """
    html = (
        b"<html><body><ol>"
        b"<li>First step.</li>"
        b"<li>Second step:"
        b"<table><thead><tr><th>Name</th><th>Desc</th></tr></thead>"
        b"<tbody><tr><td>Type</td>"
        b"<td>Fault type.<ul><li>Alpha</li><li>Beta</li></ul></td></tr>"
        b"</tbody></table></li>"
        b"<li>Third step.</li>"
        b"</ol></body></html>"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html))
    doc: DoclingDocument = backend.convert()
    assert doc

    # The nested table must be parsed as a table (was 0 before the fix).
    assert len(doc.tables) == 1
    assert doc.tables[0].data.num_rows == 2
    assert doc.tables[0].data.num_cols == 2

    md = doc.export_to_markdown()
    # Ordered-list numbering stays 1..3; the cell's inner <ul> is not hoisted.
    assert "1. First step." in md
    assert "2. Second step" in md
    assert "3. Third step." in md
    # Cell text lives in the table, not duplicated into the list item text.
    assert md.count("Fault type.") == 1


def test_list_non_li_children():
    """Regression for #4424: children of <ul>/<ol> other than <li> are kept in
    document order. They are invalid HTML, but common in CMS output.

    Previously <p> and <table> children were dropped, and a <ol> child was added
    directly to the parent list group, which broke the numbering.
    """
    html = (
        b"<html><body><ol>"
        b"<p>Intro.</p>"
        b"<li>First.</li>"
        b"<p>About the first.</p>"
        b"<li>Second.</li><br>"
        b"<ol><li>Nested.</li></ol>"
        b"<table><tbody><tr><td>A</td><td>B</td></tr></tbody></table>"
        b"<li>Third.</li>"
        b"</ol></body></html>"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html))
    doc: DoclingDocument = backend.convert()
    texts = {item.text: item for item in doc.texts}

    # Content before the first <li> precedes the list. Any other content closes
    # the list and is emitted at the parent level, like in the DOCX backend. A
    # <br> adds nothing and does not close the list.
    assert [child.resolve(doc).label for child in doc.body.children] == [
        DocItemLabel.TEXT,
        GroupLabel.LIST,
        DocItemLabel.TEXT,
        GroupLabel.LIST,
        DocItemLabel.TABLE,
        GroupLabel.LIST,
    ]
    # A nested list stays a sub-list of the preceding list item.
    nested_list = texts["Nested."].parent.resolve(doc)
    assert nested_list.parent.cref == texts["Second."].self_ref
    # The list items that follow an interruption continue the numbering.
    assert "3. Third." in doc.export_to_markdown()


def test_list_non_li_children_stay_in_table_cell():
    """#4424: the content emitted around a split list stays in its table cell."""
    html = (
        b"<html><body><table><tbody><tr>"
        b"<td><ul><li>First.</li><p>Between.</p><li>Second.</li></ul></td>"
        b"</tr></tbody></table><p>After.</p></body></html>"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html))
    doc: DoclingDocument = backend.convert()
    texts = {item.text: item for item in doc.texts}

    cell_group = texts["Between."].parent.resolve(doc)
    assert cell_group.parent.cref == doc.tables[0].self_ref
    assert [child.resolve(doc).label for child in cell_group.children] == [
        GroupLabel.LIST,
        DocItemLabel.TEXT,
        GroupLabel.LIST,
    ]
    assert texts["After."].parent.resolve(doc) == doc.body


def test_list_item_without_text():
    """Regression for #4462: a <li> without text keeps its table or image.

    Previously no list item was created for it, so its content was dropped and the
    following items were numbered as if it did not exist.
    """
    html = (
        b"<html><body><ol>"
        b"<li><table><tbody><tr><td>A</td><td>B</td></tr></tbody></table></li>"
        b"<li><div><img src='chart.png'></div></li>"
        b"<li>Third.</li>"
        b"</ol></body></html>"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html))
    doc: DoclingDocument = backend.convert()
    list_items = [item for item in doc.texts if item.label == DocItemLabel.LIST_ITEM]

    assert [item.text for item in list_items] == ["", "", "Third."]
    assert doc.tables[0].parent.cref == list_items[0].self_ref
    assert doc.pictures[0].parent.cref == list_items[1].self_ref
    assert "3. Third." in doc.export_to_markdown()


@pytest.mark.parametrize(
    "inner",
    [
        # table as a direct child of <li>
        b"<li>Step:<table><tbody><tr><td>A</td><td>B</td></tr></tbody></table></li>",
        # table wrapped in a <div> inside <li> (reaches the table branch via the
        # generic else-recursion path)
        b"<li>Step:<div><table><tbody><tr><td>A</td><td>B</td></tr></tbody>"
        b"</table></div></li>",
    ],
)
def test_nested_table_in_list_item_wrappers(inner):
    """#3508: the nested table is parsed regardless of an intermediate wrapper."""
    html = b"<html><body><ol>" + inner + b"</ol></body></html>"
    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html))
    doc = backend.convert()
    assert len(doc.tables) == 1


def test_nested_table_in_description_list_item():
    """#3508: same fix applies to a <table> nested in a <dl>/<dd>."""
    html = (
        b"<html><body><dl><dt>Term</dt>"
        b"<dd>Def:<table><tbody><tr><td>A</td><td>B</td></tr></tbody></table></dd>"
        b"</dl></body></html>"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html))
    doc = backend.convert()
    assert len(doc.tables) == 1


def test_description_lists():
    """Test that HTML description lists (<dl>, <dt>, <dd>) are properly parsed."""
    test_set: list[tuple[bytes, str]] = []

    # Simple description list
    test_set.append(
        (
            b"<html><body><dl><dt>Coffee</dt><dd>Black hot drink</dd><dt>Milk</dt><dd>White cold drink</dd></dl></body></html>",
            "- **Coffee**\n    - Black hot drink\n- **Milk**\n    - White cold drink",
        )
    )

    # Description list with multiple descriptions per term
    test_set.append(
        (
            b"<html><body><dl><dt>Python</dt><dd>A high-level programming language</dd><dd>Known for simplicity</dd></dl></body></html>",
            "- **Python**\n    - A high-level programming language\n    - Known for simplicity",
        )
    )

    # Description list with formatting in terms
    test_set.append(
        (
            b"<html><body><dl><dt><strong>HTML</strong></dt><dd>HyperText Markup Language</dd></dl></body></html>",
            "- **HTML**\n    - HyperText Markup Language",
        )
    )

    # Edge case: Empty description list
    test_set.append(
        (
            b"<html><body><dl></dl></body></html>",
            "",
        )
    )

    # Edge case: Description list with dd without dt (discouraged but valid HTML)
    test_set.append(
        (
            b"<html><body><dl><dd>Orphan description 1</dd><dd>Orphan description 2</dd></dl></body></html>",
            "- Orphan description 1\n- Orphan description 2",
        )
    )

    # Description list with each dt/dd group wrapped in a div (allowed by the HTML spec)
    test_set.append(
        (
            b"<html><body><dl><div><dt>Weight</dt><dd>1.2 kg</dd></div><div><dt>Color</dt><dd>Black</dd><dd>White</dd></div></dl></body></html>",
            "- **Weight**\n    - 1.2 kg\n- **Color**\n    - Black\n    - White",
        )
    )

    # Groups wrapped in several nested divs (accordion markup, #4570)
    test_set.append(
        (
            b"<html><body><dl><div><div><div><dt>Q?</dt><dd><p>Answer</p></dd></div></div></div></dl></body></html>",
            "- **Q?**\n    - Answer",
        )
    )

    # A heading inside the list is list text, not the first heading that ends
    # the furniture, so the list must stay in the body (#4570)
    test_set.append(
        (
            b"<html><body><dl><h6>Group</h6><dt>Q?</dt><dd><p>Answer</p></dd></dl></body></html>",
            "- **Q?**\n    - Answer",
        )
    )
    test_set.append(
        (
            b"<html><body><dl><dt><button><span></span><h3>Q?</h3></button></dt><dd><p>Answer</p></dd></dl></body></html>",
            "- **Q?**\n    - Answer",
        )
    )

    for idx, pair in enumerate(test_set):
        in_doc = InputDocument(
            path_or_stream=BytesIO(pair[0]),
            format=InputFormat.HTML,
            backend=HTMLDocumentBackend,
            filename="test",
        )
        backend = HTMLDocumentBackend(
            in_doc=in_doc,
            path_or_stream=BytesIO(pair[0]),
        )
        doc: DoclingDocument = backend.convert()
        assert doc
        markdown_output = doc.export_to_markdown()
        assert markdown_output == pair[1], (
            f"Error in case {idx}: expected '{pair[1]}', got '{markdown_output}'"
        )


def test_heading_inside_list_keeps_content_in_body():
    """Headings inside <ul>/<ol> items or a <dl> become list item text, so they
    must not put the whole page in the furniture layer (#4570)."""
    for html in (
        b"<html><body><p>intro</p><ul><li><h3>Step</h3><p>Do it</p></li></ul><p>after</p></body></html>",
        b"<html><body><p>intro</p><dl><dt>Q</dt><dd><h3>H</h3><p>A</p></dd></dl><p>after</p></body></html>",
    ):
        in_doc = InputDocument(
            path_or_stream=BytesIO(html),
            format=InputFormat.HTML,
            backend=HTMLDocumentBackend,
            filename="test",
        )
        doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html)).convert()
        assert doc.texts
        assert all(t.content_layer == ContentLayer.BODY for t in doc.texts)


@pytest.mark.parametrize(
    "heading",
    [
        '<h1 style="display: none">Hidden</h1>',
        '<h2 style="visibility: hidden">Hidden</h2>',
        '<h3 aria-hidden="true">Hidden</h3>',
        '<div style="display: none"><h1>Hidden</h1></div>',
        '<section aria-hidden="true"><div><h2>Hidden</h2></div></section>',
    ],
)
def test_hidden_heading_does_not_hide_visible_body(heading: str):
    doc = _convert_html(
        f"<html><body><p>Before.</p>{heading}<p>After.</p></body></html>".encode()
    )

    assert [(item.text, item.content_layer) for item in doc.texts] == [
        ("Before.", ContentLayer.BODY),
        ("After.", ContentLayer.BODY),
    ]
    assert doc.export_to_markdown() == "Before.\n\nAfter."


def test_hidden_body_keeps_furniture_before_first_heading():
    """The walk does not check <body> itself, so neither does the heading search."""
    doc = _convert_html(
        b'<html><body aria-hidden="true"><p>Nav</p><h1>Title</h1><p>Text</p>'
        b"</body></html>"
    )

    assert [(item.text, item.content_layer) for item in doc.texts] == [
        ("Nav", ContentLayer.FURNITURE),
        ("Title", ContentLayer.BODY),
        ("Text", ContentLayer.BODY),
    ]


def test_heading_as_list_child_ends_furniture():
    """A heading that is a direct child of <ul> (or in a <div> there) or in a
    <menu> item is emitted as a heading, so the body starts there."""
    for html in (
        b"<html><body><div>nav junk</div><ul><h2>X</h2><li>a</li></ul></body></html>",
        b"<html><body><div>nav junk</div><ul><div><h2>X</h2><p>para</p></div><li>a</li></ul></body></html>",
        b"<html><body><div>nav junk</div><menu><li><h2>X</h2></li></menu></body></html>",
    ):
        in_doc = InputDocument(
            path_or_stream=BytesIO(html),
            format=InputFormat.HTML,
            backend=HTMLDocumentBackend,
            filename="test",
        )
        doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html)).convert()
        layers = {t.text: t.content_layer for t in doc.texts}
        assert layers["nav junk"] == ContentLayer.FURNITURE
        assert layers["X"] == ContentLayer.BODY


@pytest.mark.parametrize(
    "inert",
    [
        "<script>INERTTEXT</script>",
        "<style>INERTTEXT</style>",
        "<noscript>INERTTEXT</noscript>",
        "<template>INERTTEXT</template>",
        "<template><template>INERTTEXT</template></template>",
        "<template><template><template>INERTTEXT</template></template></template>",
        "<noscript><script>INERTTEXT</script></noscript>",
        '<template id="tpl"><p>INERTTEXT</p><img src="inert.png"/></template>',
        '<template shadowrootmode="">INERTTEXT</template>',
        '<template shadowrootmode="foo">INERTTEXT</template>',
        '<template shadowroot="open">INERTTEXT</template>',
    ],
)
def test_inert_tag_content_is_not_extracted(inert: str):
    # None of these tags renders its content: <script>/<style> hold metadata,
    # <noscript> only applies when scripting is disabled, a <template>'s content
    # is an inert fragment until a script clones it, and a shadow root is
    # attached only for the values open and closed of shadowrootmode. The old
    # shadowroot attribute is inert in current browsers.
    doc = _convert_html(f"<html><body><p>visible</p>{inert}</body></html>".encode())
    assert [text.text for text in doc.texts] == ["visible"]
    assert not doc.pictures


@pytest.mark.parametrize(
    "html",
    [
        "<ul><li>visible</li><template><li>INERTTEXT</li></template></ul>",
        "<ul><li>visible<template><p>INERTTEXT</p></template></li></ul>",
    ],
)
def test_inert_tag_inside_list_is_not_extracted(html: str):
    # A template also ends up nested in structured content, where its removal
    # interacts with the list builder.
    doc = _convert_html(f"<html><body>{html}</body></html>".encode())
    assert [text.text for text in doc.texts] == ["visible"]


def test_inert_tag_inside_table_cell_is_not_extracted():
    html = (
        "<table><tbody><tr><td>visible<template><p>INERTTEXT</p>"
        "</template></td></tr></tbody></table>"
    )
    doc = _convert_html(f"<html><body>{html}</body></html>".encode())
    assert len(doc.tables) == 1
    markdown = doc.export_to_markdown()
    assert "visible" in markdown
    assert "INERTTEXT" not in markdown


def test_row_template_in_table_body_is_not_extracted():
    # A template often holds a row template inside a tbody, as a sibling of the
    # rows. Its removal must not add a row to the table.
    html = (
        "<table><tbody><tr><td>visible</td></tr>"
        "<template><tr><td>INERTTEXT</td></tr></template></tbody></table>"
    )
    doc = _convert_html(f"<html><body>{html}</body></html>".encode())
    assert len(doc.tables) == 1
    assert doc.tables[0].data.num_rows == 1
    markdown = doc.export_to_markdown()
    assert "visible" in markdown
    assert "INERTTEXT" not in markdown


@pytest.mark.parametrize(
    "template",
    [
        '<template shadowrootmode="open"><p>SHADOW</p></template>',
        '<template shadowrootmode="closed"><p>SHADOW</p></template>',
        '<template shadowrootmode="OPEN"><p>SHADOW</p></template>',
    ],
)
def test_declarative_shadow_root_template_is_kept(template: str):
    # A template that declares a shadow root is not inert: the parser attaches
    # its content to the host element, and browsers render it.
    raw_html = f"<html><body><div>{template}</div><p>after</p></body></html>".encode()
    doc = _convert_html(raw_html)
    assert [text.text for text in doc.texts] == ["SHADOW", "after"]


def test_inert_template_inside_shadow_root_template_is_not_extracted():
    # A kept shadow-root template can hold an inert template. The removal loop
    # still reaches the nested template.
    html = (
        '<div><template shadowrootmode="open"><p>SHADOW</p>'
        "<template><p>INERTTEXT</p></template></template></div><p>after</p>"
    )
    doc = _convert_html(f"<html><body>{html}</body></html>".encode())
    assert [text.text for text in doc.texts] == ["SHADOW", "after"]


def test_unicode_characters():
    raw_html = "<html><body><h1>Hello World!</h1></body></html>".encode()  # noqa: RUF001
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(
        in_doc=in_doc,
        path_or_stream=BytesIO(raw_html),
    )
    doc: DoclingDocument = backend.convert()
    assert doc.texts[0].text == "Hello World!"


def test_extract_parent_hyperlinks():
    html_path = Path("./tests/data/html/sources/hyperlink_04.html")
    in_doc = InputDocument(
        path_or_stream=html_path,
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(
        in_doc=in_doc,
        path_or_stream=html_path,
    )
    div_tag = backend.soup.find("div")
    a_tag = backend.soup.find("a")
    annotated_text_list = backend._extract_text_and_hyperlink_recursively(
        div_tag, find_parent_annotation=True
    )
    assert str(annotated_text_list[0].hyperlink) == a_tag.get("href")


def test_code_language_hint_prefers_prefixed_class():
    # A language- class wins over a bare class even when the bare class is itself
    # a known language token, so a highlighter's real hint is not outranked by an
    # unrelated utility class that happens to look like a language.
    soup = BeautifulSoup(
        '<pre class="bash"><code class="language-python">x = 1</code></pre>',
        "html.parser",
    )
    assert HTMLDocumentBackend._code_language_hint(soup.pre) == "language-python"

    plain = BeautifulSoup("<pre><code>x = 1</code></pre>", "html.parser")
    assert HTMLDocumentBackend._code_language_hint(plain.pre) is None


@pytest.mark.parametrize(
    ("pre_html", "expected"),
    [
        (
            "<pre><code>\n    if ok:\n        run()\n\n</code></pre>",
            "    if ok:\n        run()",
        ),
        (
            '<pre><span class="k">def</span> <span class="nf">f</span><span class="p">():</span>\n    <span class="k">return</span> <span class="mi">1</span>\n</pre>',
            "def f():\n    return 1",
        ),
        (
            "<pre><code>line one</code>\n<code>line two</code>\n<code>line three</code></pre>",
            "line one\nline two\nline three",
        ),
        ("<pre><code>x = 'a  b'</code> <code>y</code></pre>", "x = 'a  b' y"),
        ("<pre>first<br>second</pre>", "first\nsecond"),
        (
            "<pre>def f():<br>    if ok:<br>        run()</pre>",
            "def f():\n    if ok:\n        run()",
        ),
        ("<pre>before<!-- hidden -->after</pre>", "beforeafter"),
        ("<pre>before<?hidden instruction?>after</pre>", "beforeafter"),
        ("<pre>before<!DOCTYPE hidden>after</pre>", "beforeafter"),
        ("<pre>before<![CDATA[hidden]]>after</pre>", "beforeafter"),
        ("<pre>before<script>hidden()</script>after</pre>", "beforeafter"),
    ],
)
def test_preformatted_blocks_preserve_inline_whitespace(pre_html: str, expected: str):
    raw_html = f"<html><body>{pre_html}</body></html>".encode()
    doc = _convert_html(raw_html)

    code_items = [item for item in doc.texts if isinstance(item, CodeItem)]
    assert [item.text for item in code_items] == [expected]


def test_preformatted_hyperlinks_keep_run_whitespace():
    raw_html = b"<html><body><pre>See <a href='https://example.com/docs'>the docs</a> first</pre></body></html>"
    doc = _convert_html(raw_html)

    code_items = [item for item in doc.texts if isinstance(item, CodeItem)]
    assert [item.text for item in code_items] == ["See ", "the docs", " first"]
    assert str(code_items[1].hyperlink) == "https://example.com/docs"


def test_preformatted_inherited_hyperlink_is_kept():
    doc = _convert_html(
        b"<html><body><a href='https://example.com/docs'><pre>read()</pre></a></body></html>"
    )

    code_items = [item for item in doc.texts if isinstance(item, CodeItem)]
    assert [item.text for item in code_items] == ["read()"]
    assert str(code_items[0].hyperlink) == "https://example.com/docs"


def test_preformatted_styles_keep_run_whitespace():
    doc = _convert_html(
        b"<html><body><pre>before <b>bold</b> after</pre></body></html>"
    )

    code_items = [item for item in doc.texts if isinstance(item, CodeItem)]
    assert [item.text for item in code_items] == ["before ", "bold", " after"]
    assert code_items[0].formatting is None
    assert code_items[1].formatting.bold
    assert code_items[2].formatting is None


def test_empty_preformatted_block_emits_no_code_item():
    doc = _convert_html(b"<html><body><pre>\n\n</pre></body></html>")

    assert not any(isinstance(item, CodeItem) for item in doc.texts)


@pytest.fixture(scope="module")
def html_paths() -> list[Path]:
    # Define the directory you want to search
    directory = Path("./tests/data/html/sources/")

    # List all HTML files in the directory and its subdirectories
    html_files = sorted(directory.rglob("*.html"))

    return html_files


def get_converter():
    converter = DocumentConverter(allowed_formats=[InputFormat.HTML])

    return converter


def test_e2e_html_conversions(html_paths):
    converter = get_converter()

    for html_path in html_paths:
        gt_path = html_path.parent.parent / "groundtruth" / html_path.name

        conv_result: ConversionResult = converter.convert(html_path)

        doc: DoclingDocument = conv_result.document

        pred_md: str = doc.export_to_markdown(compact_tables=True)

        # Verify no sentinel characters leak into markdown output
        assert _BR_SENTINEL not in pred_md, (
            f"Sentinel character found in markdown output for {html_path.name}"
        )

        assert verify_export(pred_md, str(gt_path) + ".md", generate=GENERATE), (
            "export to md"
        )

        pred_itxt: str = doc._export_to_indented_text(
            max_text_len=70, explicit_tables=False
        )
        assert verify_export(pred_itxt, str(gt_path) + ".itxt", generate=GENERATE), (
            "export to indented-text"
        )

        assert verify_document(doc, str(gt_path) + ".json", GENERATE)


@patch("docling.backend.utils.image_resource_loader.open", new_callable=mock_open)
def test_e2e_html_conversion_with_images(mock_local, monkeypatch):
    source = "tests/data/html/sources/example_01.html"
    image_path = "tests/data/html/sources/example_image_01.png"
    with open(image_path, "rb") as f:
        img_bytes = f.read()

    # fetching image locally
    mock_local.return_value.__enter__.return_value = BytesIO(img_bytes)
    backend_options = HTMLBackendOptions(
        enable_local_fetch=True, fetch_images=True, source_uri=source
    )
    converter = DocumentConverter(
        allowed_formats=[InputFormat.HTML],
        format_options={
            InputFormat.HTML: HTMLFormatOption(backend_options=backend_options)
        },
    )
    res_local = converter.convert(source)
    mock_local.assert_called_once()
    assert res_local.document
    num_pic: int = 0
    for element, _ in res_local.document.iterate_items():
        if isinstance(element, PictureItem):
            assert element.image
            num_pic += 1
    assert num_pic == 1, "No embedded picture was found in the converted file"

    # fetching image remotely from a local server
    use_test_network(monkeypatch, {"images.test": [SERVER_IP]})
    with local_server() as server:
        server.files = {"/example_image_01.png": img_bytes}
        backend_options = HTMLBackendOptions(
            enable_remote_fetch=True,
            fetch_images=True,
            source_uri=server.url("images.test", "/example_01.html"),
        )
        converter = DocumentConverter(
            allowed_formats=[InputFormat.HTML],
            format_options={
                InputFormat.HTML: HTMLFormatOption(backend_options=backend_options)
            },
        )
        res_remote = converter.convert(source)
        assert server.paths() == ["/example_image_01.png"]
    assert res_remote.document
    num_pic = 0
    for element, _ in res_remote.document.iterate_items():
        if isinstance(element, PictureItem):
            assert element.image
            assert element.image.mimetype == "image/png"
            num_pic += 1
    assert num_pic == 1, "No embedded picture was found in the converted file"

    # both methods should generate the same DoclingDocument
    assert res_remote.document == res_local.document

    # checking exported formats
    gt_path = "tests/data/html/groundtruth/" + str(Path(source).stem) + "_images.html"
    pred_md: str = res_local.document.export_to_markdown(compact_tables=True)
    assert verify_export(pred_md, gt_path + ".md", generate=GENERATE)
    assert verify_document(res_local.document, gt_path + ".json", GENERATE)


def test_local_file_uri_source_resolves_images(tmp_path: Path):
    """A file URI source must resolve relative HTML images locally."""
    image_path = tmp_path / "figure.png"
    image_path.write_bytes(PNG_1X1)
    html_path = tmp_path / "doc.html"
    html_path.write_text('<img src="figure.png">', encoding="utf-8")

    converter = DocumentConverter(
        allowed_formats=[InputFormat.HTML],
        format_options={
            InputFormat.HTML: HTMLFormatOption(
                backend_options=HTMLBackendOptions(
                    fetch_images=True,
                    enable_local_fetch=True,
                    source_uri=html_path.as_uri(),
                )
            )
        },
    )

    doc = converter.convert(html_path).document

    pictures = [
        item for item, _ in doc.iterate_items() if isinstance(item, PictureItem)
    ]
    assert len(pictures) == 1
    assert pictures[0].get_image(doc) is not None


@pytest.mark.parametrize(
    ("filename", "file_uri"),
    [
        ("figure one.png", False),
        ("图 片.png", True),
        ("figure%20one.png", False),
        ("figure#one.png", True),
    ],
)
def test_percent_escaped_local_image(tmp_path: Path, filename: str, file_uri: bool):
    Image.new("RGB", (7, 5), (0, 255, 0)).save(tmp_path / filename)
    source = tmp_path / "page.html"
    source.write_text(
        f'<p>Before.</p><img src="{quote(filename)}?v=1#preview" alt="Green figure">'
        "<p>After.</p>",
        encoding="utf-8",
    )
    converter = _create_html_converter(
        HTMLBackendOptions(
            fetch_images=True,
            enable_local_fetch=True,
            source_uri=source.as_uri() if file_uri else source,
        )
    )

    doc = converter.convert(source).document

    assert len(doc.pictures) == 1
    image = doc.pictures[0].get_image(doc)
    assert image is not None and image.size == (7, 5)
    assert image.getpixel((0, 0)) == (0, 255, 0)
    assert [item.text for item in doc.texts] == ["Before.", "Green figure", "After."]
    markdown = doc.export_to_markdown(image_mode=ImageRefMode.EMBEDDED)
    assert markdown.index("Before.") < markdown.index("data:image/png;base64,")
    assert markdown.index("data:image/png;base64,") < markdown.index("After.")


@pytest.mark.parametrize("src", ["%2e%2e/outside.png", "%2F%2Fimages.test/outside.png"])
def test_percent_escaped_local_image_keeps_confinement(tmp_path: Path, src: str):
    directory = tmp_path / "article"
    directory.mkdir()
    Image.new("RGB", (7, 5)).save(tmp_path / "outside.png")
    source = directory / "page.html"
    source.write_text(f'<p>Before.</p><img src="{src}"><p>After.</p>', encoding="utf-8")
    converter = _create_html_converter(
        HTMLBackendOptions(
            fetch_images=True, enable_local_fetch=True, source_uri=source
        )
    )

    with pytest.warns(
        UserWarning, match="Path traversal blocked|Absolute paths are not allowed"
    ):
        doc = converter.convert(source).document

    assert len(doc.pictures) == 1 and doc.pictures[0].image is None
    assert [item.text for item in doc.texts] == ["Before.", "After."]


@pytest.mark.parametrize(
    ("fetch_images", "enable_local_fetch"), [(False, True), (True, False)]
)
def test_percent_escaped_local_image_fetch_disabled(
    tmp_path: Path, fetch_images: bool, enable_local_fetch: bool
):
    Image.new("RGB", (7, 5)).save(tmp_path / "figure one.png")
    source = tmp_path / "page.html"
    source.write_text('<img src="figure%20one.png">', encoding="utf-8")
    converter = _create_html_converter(
        HTMLBackendOptions(
            fetch_images=fetch_images,
            enable_local_fetch=enable_local_fetch,
            source_uri=source,
        )
    )

    with (
        pytest.warns(UserWarning, match="enable_local_fetch")
        if fetch_images
        else nullcontext()
    ):
        doc = converter.convert(source).document

    assert len(doc.pictures) == 1 and doc.pictures[0].image is None


@pytest.mark.parametrize("absolute_url", [False, True])
def test_percent_escaped_remote_image_keeps_url(
    monkeypatch, tmp_path: Path, absolute_url: bool
):
    use_test_network(monkeypatch, {"images.test": [SERVER_IP]})
    with local_server() as server:
        server.files = {"/figure%20one.png": PNG_1X1}
        src = "figure%20one.png?key=a%20b"
        base = server.url("images.test", "/page.html")
        if absolute_url:
            src = server.url("images.test", "/" + src)
            base = tmp_path / "page.html"
        converter = _create_html_converter(
            HTMLBackendOptions(
                fetch_images=True, enable_remote_fetch=True, source_uri=base
            )
        )
        doc = converter.convert(
            DocumentStream(
                name="page.html", stream=BytesIO(f'<img src="{src}">'.encode())
            )
        ).document

        assert len(doc.pictures) == 1 and doc.pictures[0].image is not None
        assert [request.path for request in server.requests] == [
            "/figure%20one.png?key=a%20b"
        ]


def test_cmyk_picture_is_kept(tmp_path: Path):
    # Images in modes that cannot be written as PNG (e.g. CMYK) must still
    # make it through the conversion as normalized RGB pictures.
    buffer = BytesIO()
    Image.new("CMYK", (200, 100), (0, 255, 255, 0)).save(buffer, format="JPEG")
    (tmp_path / "cmyk.jpg").write_bytes(buffer.getvalue())

    source = tmp_path / "cmyk.html"
    source.write_text('<html><body><img src="cmyk.jpg"></body></html>')

    backend_options = HTMLBackendOptions(
        enable_local_fetch=True, fetch_images=True, source_uri=str(source)
    )
    converter = DocumentConverter(
        allowed_formats=[InputFormat.HTML],
        format_options={
            InputFormat.HTML: HTMLFormatOption(backend_options=backend_options)
        },
    )
    result = converter.convert(source)

    assert result.status == ConversionStatus.SUCCESS
    num_pic = 0
    for element, _ in result.document.iterate_items():
        if isinstance(element, PictureItem):
            assert element.image
            image = element.image.pil_image
            assert image is not None
            assert image.size == (200, 100)
            assert image.convert("RGB").getpixel((0, 0)) == (255, 0, 0)
            num_pic += 1
    assert num_pic == 1, "The CMYK picture was not kept in the converted file"


def test_html_furniture():
    raw_html = (
        b"<html><body><p>Initial content with some <strong>bold text</strong></p>"
        b"<h1>Main Heading</h1>"
        b"<p>Some Content</p>"
        b"<footer><p>Some Footer Content</p></footer></body></html"
    )

    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(
        in_doc=in_doc,
        path_or_stream=BytesIO(raw_html),
    )
    doc: DoclingDocument = backend.convert()
    md_body = doc.export_to_markdown()
    assert md_body == "# Main Heading\n\nSome Content"
    md_all = doc.export_to_markdown(
        included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE}
    )
    assert md_all == (
        "Initial content with some **bold text**\n\n# Main Heading\n\nSome Content\n\n"
        "Some Footer Content"
    )


def test_fetch_remote_images(monkeypatch):
    source = "./tests/data/html/sources/example_01.html"

    # no image fetching: the image_fetch flag is False
    converter = _create_html_converter(
        HTMLBackendOptions(fetch_images=False, source_uri="http://example.com")
    )
    with patch(
        "docling.backend.utils.image_resource_loader._open_direct"
    ) as mocked_open_direct:
        res = converter.convert(source)
        mocked_open_direct.assert_not_called()
    assert res.document

    # no image fetching: the source location is False and enable_local_fetch is False
    converter = _create_html_converter(HTMLBackendOptions(fetch_images=True))
    with (
        patch(
            "docling.backend.utils.image_resource_loader._open_direct"
        ) as mocked_open_direct,
        pytest.warns(
            match="Fetching local resources is only allowed when set explicitly"
        ),
    ):
        res = converter.convert(source)
        mocked_open_direct.assert_not_called()
    assert res.document

    # no image fetching: the enable_remote_fetch is False
    converter = _create_html_converter(
        HTMLBackendOptions(fetch_images=True, source_uri="http://example.com")
    )
    with (
        patch(
            "docling.backend.utils.image_resource_loader._open_direct"
        ) as mocked_open_direct,
        pytest.warns(
            match="Fetching remote resources is only allowed when set explicitly"
        ),
    ):
        res = converter.convert(source)
        mocked_open_direct.assert_not_called()
    assert res.document

    # image fetching: all conditions apply, source location is remote
    use_test_network(monkeypatch, {"images.test": [SERVER_IP]})
    with local_server() as server:
        server.files = {"/example_image_01.png": b"not an image"}
        converter = _create_html_converter(
            HTMLBackendOptions(
                enable_remote_fetch=True,
                fetch_images=True,
                source_uri=server.url("images.test", "/"),
            )
        )
        with pytest.warns(UserWarning, match="Could not process an image"):
            res = converter.convert(source)
        assert server.paths() == ["/example_image_01.png"]
    assert res.document

    # image fetching: all conditions apply, local fetching allowed
    converter = _create_html_converter(
        HTMLBackendOptions(
            enable_local_fetch=True, fetch_images=True, source_uri=source
        )
    )
    with (
        patch("docling.backend.utils.image_resource_loader.open") as mocked_open,
        pytest.warns(match="a bytes-like object is required"),
    ):
        res = converter.convert(source)
        expected_path = os.path.abspath("tests/data/html/sources/example_image_01.png")
        mocked_open.assert_called_once_with(expected_path, "rb")
        assert res.document


def test_fetch_remote_images_with_custom_headers(monkeypatch):
    """Custom headers go to the source origin, or to the allowed origins if set."""
    custom_headers = {"Authorization": "Bearer test-token", "X-API-Key": "test-api-key"}
    # Sensitive headers are not exposed in the string representation.
    repr_str = repr(HTMLBackendOptions(headers=custom_headers))
    assert "test-token" not in repr_str and "headers=" not in repr_str

    use_test_network(monkeypatch, {"images.test": [SERVER_IP]})
    source = "./tests/data/html/sources/example_01.html"
    with local_server() as server:
        server.files = {"/example_image_01.png": PNG_1X1}
        source_uri = server.url("images.test", "/example_01.html")

        # Default: headers are sent to the source document's origin.
        _create_html_converter(
            HTMLBackendOptions(
                enable_remote_fetch=True,
                fetch_images=True,
                source_uri=source_uri,
                headers=custom_headers,
            )
        ).convert(source)
        # An explicit allowlist replaces the source origin.
        _create_html_converter(
            HTMLBackendOptions(
                enable_remote_fetch=True,
                fetch_images=True,
                source_uri=source_uri,
                headers=custom_headers,
                headers_allowed_origins=["https://cdn.example.com"],
            )
        ).convert(source)

    first, second = server.requests
    assert first.headers["Authorization"] == "Bearer test-token"
    assert first.headers["X-API-Key"] == "test-api-key"
    assert "Authorization" not in second.headers
    assert "X-API-Key" not in second.headers


def test_headers_without_allowed_origin_log_a_warning(caplog):
    """Headers configured for a local source with no allowlist are reported once."""
    _warn_headers_without_origin.cache_clear()
    with caplog.at_level("WARNING", logger="docling.backend.html_backend"):
        for _ in range(2):
            _make_html_backend(
                HTMLBackendOptions(enable_remote_fetch=True, headers={"X-Key": "k"})
            )
    messages = [r.getMessage() for r in caplog.records]
    assert sum("headers_allowed_origins" in m for m in messages) == 1


def test_headers_allowed_origins_must_be_http_urls():
    with pytest.raises(ValidationError, match="Invalid origin"):
        HTMLBackendOptions(headers_allowed_origins=["cdn.example.com"])


def test_is_rich_table_cell(html_paths):
    """Test the function is_rich_table_cell."""

    name = "html_rich_table_cells.html"
    path = next(item for item in html_paths if item.name == name)

    in_doc = InputDocument(
        path_or_stream=path,
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename=name,
    )
    backend = HTMLDocumentBackend(
        in_doc=in_doc,
        path_or_stream=path,
    )

    gt_cells: dict[int, list[bool]] = {}
    # table: Basic duck facts
    gt_cells[0] = [
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        True,
        True,
    ]
    # table: Duck family tree
    gt_cells[1] = [False, False, True, False, True, False, True, False]
    # table: Duck-related actions
    gt_cells[2] = [False, True, True, True, False, True, True]
    # table: nested table
    gt_cells[3] = [False, False, False, False, False, False]
    # table: Famous Ducks with Images
    gt_cells[4] = [
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        True,
        False,
        False,
        True,
        False,
        False,
        False,
    ]

    for idx_t, table in enumerate(backend.soup.find_all("table")):
        gt_it = iter(gt_cells[idx_t])
        num_cells = 0
        containers = table.find_all(["thead", "tbody"], recursive=False)
        for part in containers:
            for idx_r, row in enumerate(part.find_all("tr", recursive=False)):
                cells = row.find_all(["td", "th"], recursive=False)
                if not cells:
                    continue
                for idx_c, cell in enumerate(cells):
                    assert next(gt_it) == backend._is_rich_table_cell(cell), (
                        f"Wrong cell type in table {idx_t}, row {idx_r}, col {idx_c} "
                        f"with text: {cell.text}"
                    )
                    num_cells += 1
        assert num_cells == len(gt_cells[idx_t]), (
            f"Cell number does not match in table {idx_t}"
        )


def test_table_row_section_flag_from_tr_and_td_class():
    raw_html = b"""
    <html>
      <body>
        <table>
          <tr><th>Key</th><th>Value</th></tr>
          <tr class="row_section">
            <td>Section From TR</td>
            <td><a href="https://example.com">Rich Section From TR</a></td>
          </tr>
          <tr>
            <td class="row_section">Section From TD</td>
            <td>Normal Cell</td>
          </tr>
        </table>
      </body>
    </html>
    """

    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test_row_section.html",
    )
    backend = HTMLDocumentBackend(
        in_doc=in_doc,
        path_or_stream=BytesIO(raw_html),
    )
    doc: DoclingDocument = backend.convert()

    cells = doc.tables[0].data.table_cells
    cells_by_text = {cell.text: cell for cell in cells}

    assert cells_by_text["Section From TR"].row_section is True
    assert cells_by_text["Section From TD"].row_section is True
    assert cells_by_text["Normal Cell"].row_section is False

    rich_section_cell = cells_by_text["Rich Section From TR"]
    assert isinstance(rich_section_cell, RichTableCell)
    assert rich_section_cell.row_section is True


data_fix_par = [
    (
        "<p>Text<h2>Heading</h2>More text</p>",
        "<p>Text</p><h2>Heading</h2><p>More text</p>",
    ),
    (
        "<html><body><p>Some text<h2>A heading</h2>More text</p></body></html>",
        "<html><body><p>Some text</p><h2>A heading</h2><p>More text</p></body></html>",
    ),
    (
        "<p>Some text<h2>A heading</h2><i>Italics</i></p>",
        "<p>Some text</p><h2>A heading</h2><p><i>Italics</i></p>",
    ),
    (
        "<p>Some text<p>Another paragraph</p>More text</p>",
        "<p>Some text</p><p>Another paragraph</p><p>More text</p>",
    ),
    (
        "<p><table><tr><th>Name</th><th>Age</th></tr><tr><td>Alice</td><td>29</td></tr>"
        "<tr><td>Bob</td><td>34</td></tr></table></p>",
        "<table><tr><th>Name</th><th>Age</th></tr><tr><td>Alice</td><td>29</td></tr>"
        "<tr><td>Bob</td><td>34</td></tr></table>",
    ),
    # An earlier empty <p> equals the emptied <p> by content; the text must stay in place.
    (
        "<p></p><p>ONE</p><p>TWO</p><p>THREE<p>FOUR",
        "<p></p><p>ONE</p><p>TWO</p><p>THREE</p><p>FOUR</p>",
    ),
]


@pytest.mark.parametrize("html,expected", data_fix_par)
def test_fix_invalid_paragraph_structure(html, expected):
    """Test the function _fix_invalid_paragraph_structure."""

    soup = BeautifulSoup(html, "html.parser")
    HTMLDocumentBackend._fix_invalid_paragraph_structure(soup)
    assert str(soup) == expected


def test_e2e_inline_group_in_table_cell(html_paths):
    """Regression: InlineGroup in table cell must not cause content duplication."""
    name = "html_inline_group_in_table_cell.html"
    path = next(item for item in html_paths if item.name == name)

    converter = DocumentConverter()
    result = converter.convert(path)
    assert result.document is not None

    md = result.document.export_to_markdown()
    assert isinstance(md, str)
    assert len(md) > 0

    assert "Page A" in md
    assert "Page B" in md
    assert md.count("Page A") == 1
    assert md.count("Page B") == 1


def _build_large_rich_table_html(
    num_tables: int = 10, rows_per_table: int = 20
) -> bytes:
    """Build a synthetic HTML page with many tables whose cells have multiple hyperlinks."""
    parts = ["<html><body>"]
    for t in range(num_tables):
        parts.append(
            f"<h2>Table {t}</h2><table><thead><tr><th>Name</th><th>Links</th></tr></thead><tbody>"
        )
        for r in range(rows_per_table):
            cell_a = (
                f"<td><p>"
                f'<a href="https://example.com/{t}-{r}-0">Link {t}-{r}-0</a>, '
                f'<a href="https://example.com/{t}-{r}-1">Link {t}-{r}-1</a>, '
                f'<a href="https://example.com/{t}-{r}-2">Link {t}-{r}-2</a>'
                f"</p></td>"
            )
            cell_b = (
                f"<td><p>"
                f'<a href="https://example.com/b-{t}-{r}-0">B-Link {t}-{r}-0</a> and '
                f'<a href="https://example.com/b-{t}-{r}-1">B-Link {t}-{r}-1</a>'
                f"</p></td>"
            )
            parts.append(f"<tr>{cell_a}{cell_b}</tr>")
        parts.append("</tbody></table>")
    parts.append("</body></html>")
    return "\n".join(parts).encode()


def test_e2e_rich_table_oom_regression():
    """Regression: orphaned InlineGroups must not cause OOM on pages with many rich cells."""
    num_tables, rows_per_table = 30, 20
    html_bytes = _build_large_rich_table_html(
        num_tables=num_tables, rows_per_table=rows_per_table
    )

    in_doc = InputDocument(
        path_or_stream=BytesIO(html_bytes),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="rich_table_oom_test.html",
    )
    backend = HTMLDocumentBackend(
        in_doc=in_doc,
        path_or_stream=BytesIO(html_bytes),
    )
    doc: DoclingDocument = backend.convert()

    assert doc is not None, "Conversion returned None"

    result: list[str] = []

    def _run() -> None:
        result.append(doc.export_to_markdown())

    t = threading.Thread(target=_run, daemon=True)
    t0 = time.monotonic()
    t.start()
    t.join(timeout=15.0)
    elapsed = time.monotonic() - t0

    assert not t.is_alive(), (
        f"export_to_markdown() hung after {elapsed:.1f}s on rich table cells."
    )
    assert result, "export_to_markdown() produced no output"
    md = result[0]
    assert isinstance(md, str) and len(md) > 0

    max_expected_chars = num_tables * rows_per_table * 2 * 128 * 3
    assert len(md) <= max_expected_chars, (
        f"Markdown output is suspiciously large ({len(md):,} chars > {max_expected_chars:,})."
    )


def _build_nested_clade_html(depth: int) -> bytes:
    """Build nested-table HTML with one <img> per level, mirroring Wikipedia cladograms."""

    def _inner(lvl: int) -> str:
        img = f'<img src="level_{lvl}.png" width="16" height="16">'
        if lvl == depth - 1:
            return f"<table><tr><td>{img}</td></tr></table>"
        return f"<table><tr><td>{img}</td><td>{_inner(lvl + 1)}</td></tr></table>"

    return f"<html><body><h2>Cladogram</h2>{_inner(0)}</body></html>".encode()


def test_nested_table_images_no_quadratic_pictures():
    """Regression: nested tables must produce exactly one PictureItem per <img>."""
    DEPTH = 15

    html_bytes = _build_nested_clade_html(DEPTH)

    from bs4 import BeautifulSoup as _BS

    soup = _BS(html_bytes, "html.parser")
    num_img_tags = len(soup.find_all("img"))
    assert num_img_tags == DEPTH, "fixture sanity check"

    in_doc = InputDocument(
        path_or_stream=BytesIO(html_bytes),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="nested_clade_imgs.html",
    )
    backend = HTMLDocumentBackend(
        in_doc=in_doc,
        path_or_stream=BytesIO(html_bytes),
    )
    doc: DoclingDocument = backend.convert()

    num_pictures = sum(
        1 for item, _ in doc.iterate_items() if isinstance(item, PictureItem)
    )

    assert num_pictures == DEPTH, (
        f"Expected {DEPTH} PictureItems (one per <img>), got {num_pictures}."
    )

    t0 = time.time()
    md = doc.export_to_markdown()
    elapsed = time.time() - t0

    assert isinstance(md, str) and len(md) > 0
    assert elapsed < 5.0, f"export_to_markdown() took {elapsed:.2f}s; should be < 5s"


def test_validate_url_safety_rejects_private_ips():
    """Test that private and restricted IP addresses are rejected."""
    with pytest.raises(ValueError, match="Access to restricted IP address"):
        _validate_url_safety("http://127.0.0.1/file")

    with pytest.raises(ValueError, match="Access to restricted IP address"):
        _validate_url_safety("http://10.0.0.1/file")

    with pytest.raises(ValueError, match="Access to restricted IP address"):
        _validate_url_safety("http://192.168.1.1/file")

    with pytest.raises(ValueError, match="Access to restricted IP address"):
        _validate_url_safety("http://172.16.0.1/file")

    with pytest.raises(ValueError, match="Access to restricted IP address"):
        _validate_url_safety("http://169.254.169.254/metadata")


def test_load_image_data_enforces_size_limit(monkeypatch):
    """Test that image downloads are capped at the size limit."""
    use_test_network(monkeypatch, {"images.test": [SERVER_IP]})
    backend = _make_html_backend(
        HTMLBackendOptions(enable_remote_fetch=True, max_remote_image_bytes=16)
    )
    with local_server() as server:
        with pytest.raises(ValueError, match="Resource size exceeds limit"):
            backend._load_image_data(server.url("images.test", "/img.png"))


def test_load_image_data_enforces_data_uri_size_limit():
    """Test that base64 data URIs are capped at the size limit."""
    html_path = Path("./tests/data/html/sources/example_01.html")
    in_doc = InputDocument(
        path_or_stream=html_path,
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(
        in_doc=in_doc,
        path_or_stream=html_path,
        options=HTMLBackendOptions(),
    )

    oversized_data = b"x" * (21 * 1024 * 1024)
    encoded = base64.b64encode(oversized_data).decode()
    data_uri = f"data:image/png;base64,{encoded}"

    with pytest.raises(ValueError, match="exceeds size limit"):
        backend._load_image_data(data_uri)


def test_image_over_pixel_limit_is_skipped():
    def png_data_uri(width: int, height: int) -> str:
        buffer = BytesIO()
        Image.new("RGB", (width, height), (255, 0, 0)).save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    html = (
        "<html><body><p>Before.</p>"
        f'<img src="{png_data_uri(8, 8)}"><img src="{png_data_uri(7, 5)}">'
        "<p>After.</p></body></html>"
    )
    converter = _create_html_converter(
        HTMLBackendOptions(fetch_images=True, max_image_pixels=63)
    )
    with pytest.warns(UserWarning, match="exceeds the limit of 63 pixels"):
        result = converter.convert(
            DocumentStream(name="test.html", stream=BytesIO(html.encode()))
        )
    doc = result.document

    assert result.status == ConversionStatus.SUCCESS
    assert len(doc.pictures) == 2
    assert doc.pictures[0].image is None
    assert doc.pictures[1].get_image(doc).size == (7, 5)
    assert [text.text for text in doc.texts] == ["Before.", "After."]


def test_anchor_fragment_links_with_source_uri():
    """Fragment-only hrefs must not be mangled when source_uri is set."""
    html_path = Path("tests/data/html/sources/hyperlink_06.html")
    in_doc = InputDocument(
        path_or_stream=html_path,
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    backend = HTMLDocumentBackend(
        in_doc=in_doc,
        path_or_stream=html_path,
        options=HTMLBackendOptions(source_uri=PurePath(str(html_path.resolve()))),
    )
    doc = backend.convert()
    md = doc.export_to_markdown()

    # Fragment links preserved
    assert "[Section 2](#section-2)" in md
    assert "[top link](#)" in md
    # External links still work (regression check)
    assert (
        "[Example](https://example.com)" in md
        or "[Example](https://example.com/)" in md
    )


def test_path_traversal_blocked_in_resolve_relative_path():
    """Test that path traversal attempts are blocked."""
    html_path = Path("./tests/data/html/sources/example_01.html")
    options = HTMLBackendOptions(enable_local_fetch=True, fetch_images=True)
    in_doc = InputDocument(
        path_or_stream=html_path,
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    html_doc = HTMLDocumentBackend(
        path_or_stream=html_path, in_doc=in_doc, options=options
    )
    html_doc.base_path = "/tmp/docs/report.html"

    # Path traversal with ../ blocked
    with pytest.raises(ValueError, match="Path traversal blocked"):
        html_doc._resolve_relative_path("../../../../../../../etc/something")

    with pytest.raises(ValueError, match="Path traversal blocked"):
        html_doc._resolve_relative_path("subdir/../../../../../../etc/something")

    # Valid relative paths work
    result = html_doc._resolve_relative_path("images/photo.png")
    assert "/tmp/docs/images/photo.png" in result
    assert "etc" not in result

    # Absolute paths blocked with local base_path
    with pytest.raises(
        ValueError, match="Absolute paths are not allowed with local base_path"
    ):
        html_doc._resolve_relative_path("/absolute/path/to/file.html")

    # file:// URIs blocked
    with pytest.raises(
        ValueError, match="Absolute paths are not allowed with local base_path"
    ):
        html_doc._resolve_relative_path("file:///etc/something")

    # Windows absolute paths blocked with local base_path (forward slashes)
    with pytest.raises(
        ValueError, match="Absolute paths are not allowed with local base_path"
    ):
        html_doc._resolve_relative_path("C:/Windows/System32/config/sam")

    with pytest.raises(
        ValueError, match="Absolute paths are not allowed with local base_path"
    ):
        html_doc._resolve_relative_path("D:/sensitive/data.txt")

    # Windows absolute paths with backslashes (native Windows separator)
    with pytest.raises(
        ValueError, match="Absolute paths are not allowed with local base_path"
    ):
        html_doc._resolve_relative_path(r"C:\Windows\System32\config\sam")

    with pytest.raises(
        ValueError, match="Absolute paths are not allowed with local base_path"
    ):
        html_doc._resolve_relative_path(r"D:\Users\Foo\Documents\something.txt")

    # Hypothetical single-letter URI schemes (c://, z://) should be rejected as URIs
    with pytest.raises(ValueError, match="Invalid base_path format"):
        html_doc.base_path = "c://example.com/path"
        html_doc._resolve_relative_path("image.png")

    # Reset base_path for remaining tests
    html_doc.base_path = "/tmp/docs/report.html"

    # Filesystem access blocked when base_path is None
    html_doc.base_path = None

    # Paths pass through unchanged for hyperlinks
    assert (
        html_doc._resolve_relative_path("../../../etc/something")
        == "../../../etc/something"
    )
    assert html_doc._resolve_relative_path("/etc/something") == "/etc/something"
    assert html_doc._resolve_relative_path("image.png") == "image.png"

    # But file access is blocked
    with pytest.raises(
        OperationNotAllowed, match="Local file access requires base_path"
    ):
        html_doc._load_image_data("../../../etc/something")

    with pytest.raises(
        OperationNotAllowed, match="Local file access requires base_path"
    ):
        html_doc._load_image_data("/etc/something")

    with pytest.raises(
        OperationNotAllowed, match="Local file access requires base_path"
    ):
        html_doc._load_image_data("image.png")


def _make_html_backend(options=None):
    html_path = Path("./tests/data/html/sources/example_01.html")
    in_doc = InputDocument(
        path_or_stream=html_path,
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    return HTMLDocumentBackend(
        in_doc=in_doc,
        path_or_stream=html_path,
        options=options or HTMLBackendOptions(),
    )


def test_browser_request_block_reason_policy():
    """Render-mode request filtering: scheme allow-list plus remote-fetch gating."""
    backend = _make_html_backend(HTMLBackendOptions(enable_remote_fetch=False))
    source_file_url = Path(backend.path_or_stream).resolve().as_uri()

    # data: remains allow-listed, and the source document itself must remain renderable
    assert (
        backend._get_browser_request_block_reason("data:image/png;base64,AAAA") is None
    )
    assert backend._get_browser_request_block_reason(source_file_url) is None
    reason = backend._get_browser_request_block_reason("file:///tmp/page.html")
    assert reason is not None and "local fetch is disabled" in reason

    # remote requests are blocked while remote fetch is disabled
    reason = backend._get_browser_request_block_reason("http://example.com/img.png")
    assert reason is not None and "remote fetch is disabled" in reason

    # a non-remote, non-allowlisted scheme is refused
    assert "is not allowed" in (
        backend._get_browser_request_block_reason("gopher://example.com/x") or ""
    )

    # remote requests are permitted once remote fetch is enabled
    backend = _make_html_backend(HTMLBackendOptions(enable_remote_fetch=True))
    assert (
        backend._get_browser_request_block_reason("http://example.com/img.png") is None
    )


def _require_chromium() -> None:
    sync_api = pytest.importorskip("playwright.sync_api")
    try:
        with sync_api.sync_playwright() as playwright:
            playwright.chromium.launch(headless=True).close()
    except Exception as exc:
        pytest.skip(f"Chromium is not available: {exc}")


def _make_stream_backend(src: bytes, name: str) -> HTMLDocumentBackend:
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename=name,
    )
    return HTMLDocumentBackend(
        in_doc=in_doc,
        path_or_stream=BytesIO(src),
        options=HTMLBackendOptions(render_page=True),
    )


def test_browser_render_decodes_stream_with_declared_encoding():
    """A rendered stream keeps the text of a non-UTF-8 document.

    A stream reaches Chromium through `page.set_content`, so the bytes are
    decoded here instead of by the browser honouring `<meta charset>` the way
    a `page.goto` on a path does. Decoding as UTF-8 garbled every non-ASCII
    character of a legacy encoded document while the conversion still
    reported success.
    """
    text = "Привет, мир"
    src = (
        '<html><head><meta charset="windows-1251"></head>'
        f"<body><p>{text}</p></body></html>"
    ).encode("cp1251")

    backend = _make_stream_backend(src, "page.html")

    rendered = backend._get_render_html_text()
    assert text in rendered
    assert BeautifulSoup(rendered, "html.parser").get_text() == text


def test_browser_render_decodes_utf8_stream_unchanged():
    """A UTF-8 document without a charset declaration still decodes as UTF-8."""
    text = "café"
    src = f"<html><body><p>{text}</p></body></html>".encode()

    rendered = _make_stream_backend(src, "page.html")._get_render_html_text()

    assert BeautifulSoup(rendered, "html.parser").get_text() == text


def test_browser_render_fetches_remote_resources_through_image_loader(
    tmp_path, monkeypatch
):
    """Rendered pages get remote resources from the validated fetch path.

    An allowed image is served, while an image that redirects to a non-public
    address is refused before the redirect target is requested.
    """
    _require_chromium()
    use_test_network(monkeypatch, {})
    with local_server() as server:
        server.files["/secret.png"] = PNG_1X1
        allowed = server.url(SERVER_IP, "/img.png")
        redirected = server.url(
            SERVER_IP,
            "/redirect?to=" + quote(server.url("localhost", "/secret.png"), safe=""),
        )
        html_path = tmp_path / "page.html"
        html_path.write_text(
            f'<html><body><img src="{allowed}"><img src="{redirected}"></body></html>'
        )
        in_doc = InputDocument(
            path_or_stream=html_path,
            format=InputFormat.HTML,
            backend=HTMLDocumentBackend,
            filename="page.html",
        )
        backend = HTMLDocumentBackend(
            in_doc=in_doc,
            path_or_stream=html_path,
            options=HTMLBackendOptions(render_page=True, enable_remote_fetch=True),
        )
        with pytest.warns(UserWarning, match="restricted IP address"):
            backend.convert()

    paths = server.paths()
    assert "/img.png" in paths
    assert "/redirect" in paths
    assert "/secret.png" not in paths


def test_browser_request_block_reason_local_fetch_confined_to_source_directory():
    html_path = Path("./tests/data/html/sources/example_01.html").resolve()
    backend = _make_html_backend(
        HTMLBackendOptions(enable_local_fetch=True, source_uri=html_path)
    )

    allowed_file_url = (html_path.parent / "example_image_01.png").resolve().as_uri()
    assert backend._get_browser_request_block_reason(allowed_file_url) is None

    blocked_file_url = (html_path.parent.parent.parent / "README.md").resolve().as_uri()
    reason = backend._get_browser_request_block_reason(blocked_file_url)
    assert reason is not None and "source document directory" in reason


def test_coerce_base_url():
    backend = _make_html_backend()

    # Remote and file:// URLs are passed through unchanged (RFC 3986 case-insensitive schemes)
    assert (
        backend._coerce_base_url("http://example.com/a.html")
        == "http://example.com/a.html"
    )
    assert (
        backend._coerce_base_url("HTTPS://example.com/a.html")
        == "HTTPS://example.com/a.html"
    )
    assert backend._coerce_base_url("file:///tmp/a.html") == "file:///tmp/a.html"
    assert backend._coerce_base_url("FILE:///tmp/a.html") == "FILE:///tmp/a.html"

    # A local filesystem path is normalized to a file URI
    assert backend._coerce_base_url(
        "tests/data/html/sources/example_01.html"
    ).startswith("file://")


def test_valid_local_paths_still_work():
    """Test that valid paths within the base directory still work."""
    html_path = Path("./tests/data/html/sources/example_01.html").resolve()
    options = HTMLBackendOptions(enable_local_fetch=True, fetch_images=True)
    in_doc = InputDocument(
        path_or_stream=html_path,
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    html_doc = HTMLDocumentBackend(
        path_or_stream=html_path, in_doc=in_doc, options=options
    )
    html_doc.base_path = str(html_path)

    resolved = html_doc._resolve_relative_path("example_image_01.png")
    assert "tests/data/html" in resolved
    assert "example_image_01.png" in resolved


def test_link_and_image_outside_base_directory_keep_conversion(tmp_path: Path):
    """A link or an image that points outside the base directory is not loaded.

    Site-root ("/about") and parent ("../index.html") locations are common in
    saved web pages. With local fetch on, they must not fail the conversion
    of the whole document.
    """
    html_path = tmp_path / "site" / "page.html"
    html_path.parent.mkdir()
    html_path.write_text(
        "<html><body>"
        '<p>Go <a href="/about">about</a> or <a href="../index.html">home</a>.</p>'
        '<img src="../logo.png" alt="logo">'
        '<img src="/img/banner.png" alt="banner">'
        "<p>End</p>"
        "</body></html>",
        encoding="utf-8",
    )
    converter = DocumentConverter(
        format_options={
            InputFormat.HTML: HTMLFormatOption(
                backend_options=HTMLBackendOptions(
                    enable_local_fetch=True, fetch_images=True
                )
            )
        }
    )

    with pytest.warns(UserWarning, match="Could not process an image"):
        result = converter.convert(html_path)

    assert result.status == ConversionStatus.SUCCESS
    doc = result.document
    assert doc.texts[-1].text == "End"
    links = {t.text: t.hyperlink for t in doc.texts if t.hyperlink is not None}
    assert Path(str(links["about "])).as_posix() == "/about"
    assert Path(str(links["home"])).as_posix() == "../index.html"
    assert len(doc.pictures) == 2
    assert all(pic.image is None for pic in doc.pictures)


def test_html_newline_handling():
    """Test that HTML newlines are handled correctly per HTML spec.

    This test verifies:
    1. Newlines in HTML source within <p> tags are collapsed to spaces (HTML spec)
    2. Explicit <br> tags create line breaks
    3. <pre> blocks preserve newlines
    """
    converter = get_converter()

    # Paragraph newlines should be collapsed
    html_paragraph = """<!DOCTYPE html>
<html>
<body>
<p>
This document provides information about data processing that
can be performed using the application programming interface
(<a title="API">API</a>). This is a web-based service.
</p>
</body>
</html>"""

    result = converter.convert_string(html_paragraph, InputFormat.HTML)
    markdown = result.document.export_to_markdown()

    assert "data processing that can be performed" in markdown, (
        "Text should be continuous in markdown"
    )
    assert "\n\ncan be performed" not in markdown, (
        "Source newlines should not create paragraph breaks"
    )

    # Test 2: Single <br> tags should create line breaks within same paragraph
    html_single_br = """<!DOCTYPE html>
<html>
<body>
<p>foo<br>bar</p>
</body>
</html>"""

    result = converter.convert_string(html_single_br, InputFormat.HTML)
    markdown = result.document.export_to_markdown()

    # Single <br> should result in one paragraph with newline
    assert "foo\nbar" in markdown or "foo  \nbar" in markdown, (
        "Single <br> should create line break within same paragraph"
    )
    # Should NOT create separate paragraphs
    assert "\n\nbar" not in markdown, (
        "Single <br> should not create separate paragraphs"
    )

    # Test 3: Multiple consecutive <br> tags should create separate paragraphs
    html_double_br = """<!DOCTYPE html>
<html>
<body>
<p>foo<br><br>bar</p>
</body>
</html>"""

    result = converter.convert_string(html_double_br, InputFormat.HTML)
    markdown = result.document.export_to_markdown()

    # Double <br> should create separate paragraphs
    paragraphs = [p.strip() for p in markdown.split("\n\n") if p.strip()]
    assert len(paragraphs) >= 2, (
        f"Expected at least 2 paragraphs from double <br>, got {len(paragraphs)}"
    )
    assert any("foo" in p for p in paragraphs), "First paragraph should contain 'foo'"
    assert any("bar" in p for p in paragraphs), "Second paragraph should contain 'bar'"

    # <pre> blocks should preserve newlines
    html_pre = """<!DOCTYPE html>
<html>
<body>
<pre>
Line 1
Line 2
Line 3
</pre>
</body>
</html>"""

    result = converter.convert_string(html_pre, InputFormat.HTML)
    markdown = result.document.export_to_markdown()

    assert "Line 1" in markdown
    assert "Line 2" in markdown
    assert "Line 3" in markdown

    # Verify behavior applies to other tags (address, summary, td)
    html_other_tags = """<!DOCTYPE html>
<html>
<body>
<address>Street 1<br>City</address>
<details><summary>Title<br>Subtitle</summary></details>
<table>
<tr><td>Cell 1<br>Line 2</td></tr>
<tr><td>Cell A<br><br>Cell B</td></tr>
</table>
</body>
</html>"""

    result = converter.convert_string(html_other_tags, InputFormat.HTML)
    markdown = result.document.export_to_markdown()
    doc = result.document

    assert "Street 1\nCity" in markdown or "Street 1  \nCity" in markdown, (
        "Single <br> in <address> should create line break within same item"
    )

    assert "Title\nSubtitle" in markdown or "Title  \nSubtitle" in markdown, (
        "Single <br> in <summary> should create line break within same item"
    )

    table_found = False
    if doc.tables:
        cells = doc.tables[0].data.table_cells
        for cell in cells:
            if cell.text and "Cell 1" in cell.text:
                assert "\n" in cell.text, (
                    f"Single <br> in <td> should create newline in cell text. Got: {cell.text!r}"
                )
                table_found = True
                break

    assert table_found, "Should have found table with Cell 1"

    # Pre-existing sentinel characters should be cleaned up
    html_with_sentinel = f"""<!DOCTYPE html>
<html>
<body>
<p>
Text with pre-existing sentinel{_BR_SENTINEL}character should be cleaned.
</p>
</body>
</html>"""

    result = converter.convert_string(html_with_sentinel, InputFormat.HTML)
    markdown = result.document.export_to_markdown()

    assert _BR_SENTINEL not in markdown, (
        "Pre-existing sentinel characters should be cleaned up"
    )
    assert "sentinelcharacter" in markdown or "sentinel character" in markdown, (
        "Text should still be present after sentinel cleanup"
    )


def test_html_line_break_outside_paragraphs():
    # A <br> outside a paragraph or a table cell, e.g. in a heading or a list
    # item, is a line break, as in a paragraph. The text of a checkbox stays on
    # one line. A <br> between two inline runs is a "\n" run of its own: runs are
    # joined with "", so dropping it would merge the words.
    src = (
        b"<html><body>"
        b"<h1>Title<br>line</h1>"
        b"<h2>Heading<br>line</h2>"
        b"<ul><li>Item<br>line</li><li><b>Bold</b><br><i>italic</i></li></ul>"
        b"<dl><dt>Term<br>line</dt><dd>Definition<br>line</dd></dl>"
        b"<table><caption>Caption<br>line</caption>"
        b"<tr><td>A</td><td>B</td></tr></table>"
        b"<figure><img src='a.png'><figcaption>Figure<br>line</figcaption></figure>"
        b"<pre>Code<br>line</pre>"
        b"<pre><b>bold</b><br><i>code</i></pre>"
        b"<ul><li><input type='checkbox' checked>Task<br>line</li></ul>"
        b"</body></html>"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="t.html",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(src)).convert()

    assert [item.text for item in doc.texts] == [
        "Title\nline",
        "Heading\nline",
        "Item\nline",
        "",  # the list item with formatting: its text is in the three runs below
        "Bold",
        "\n",
        "italic",
        "Term\nline",
        "Definition\nline",
        "Caption\nline",
        "Figure\nline",
        "Code\nline",
        "bold",
        "\n",
        "code",
        "Task line",
    ]
    assert not any(_BR_SENTINEL in item.orig for item in doc.texts)
    markdown = doc.export_to_markdown()
    assert "## Heading line" in markdown
    assert "- **Bold**  \n*italic*\n" in markdown
    assert "**`bold`**  \n*`code`*" in markdown


def test_block_child_of_list_item_is_a_word_boundary():
    # The list item text and its block child are separate words; source whitespace stays single.
    src = (
        b"<html><body><ul>"
        b"<li>Intro<p>more <b>x</b> y</p></li>"
        b"<li><b>A</b> b<div>c <i>d</i></div>tail</li>"
        b"<li>e <p>f</p> g</li>"
        b"</ul></body></html>"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="t.html",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(src)).convert()

    assert doc.export_to_markdown() == (
        "- Intro more **x** y\n- **A** b c *d* tail\n- e f g"
    )


def test_html_line_break_at_list_item_edge_is_trimmed():
    # A <br> at the start or end of a list item is a block edge, not a line break.
    src = (
        b"<html><body><ul>"
        b"<li><br><b>Bold</b> <i>italic</i><br></li>"
        b"<li>plain <b>Bold</b><br>tail<br></li>"
        b"</ul></body></html>"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="t.html",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(src)).convert()

    assert [item.text for item in doc.texts] == [
        "",
        "Bold ",
        "italic",
        "",
        "plain ",
        "Bold",
        "\ntail",
    ]
    assert doc.export_to_markdown() == "- **Bold** *italic*\n- plain **Bold**  \ntail"


def test_html_caption_collapses_whitespace_across_runs():
    # Caption runs are joined faithfully, so boundary whitespace from several runs must
    # collapse to one space first, as in a paragraph.
    src = (
        b"<html><body>"
        b"<table><caption>A <b> table </b> caption</caption><tr><td>x</td></tr></table>"
        b"<figure><table><tr><td>y</td></tr></table>"
        b"<figcaption>A <b> figure </b> caption</figcaption></figure>"
        b"</body></html>"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="t.html",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(src)).convert()

    captions = [item.text for item in doc.texts if item.label == DocItemLabel.CAPTION]
    assert captions == ["A table caption", "A figure caption"]


def test_gfm_task_list_renders_checkbox_with_text():
    # <li><input type=checkbox>text</li> is the canonical GFM task list. The
    # text belongs to the checkbox item; it used to become a separate list
    # item, pushing the checkbox onto its own bullet *after* the text.
    html = (
        "<ul><li><input type='checkbox' checked>done</li>"
        "<li><input type='checkbox'>todo</li></ul>"
    )
    stream = BytesIO(html.encode("utf-8"))
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="tasks.html",
    )
    doc = in_doc._backend.convert()

    markdown = doc.export_to_markdown()
    assert markdown == "- [x] done\n- [ ] todo"


def test_task_list_item_keeps_nested_content_list_item():
    # An <li> holding a checkbox plus real block content still gets its list
    # item; only the pure checkbox+text form is consumed by the checkbox.
    html = (
        "<ul><li><input type='checkbox' checked>done<p>details paragraph</p></li></ul>"
    )
    stream = BytesIO(html.encode("utf-8"))
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="tasks_nested.html",
    )
    doc = in_doc._backend.convert()

    markdown = doc.export_to_markdown()
    assert "done" in markdown
    assert "details paragraph" in markdown
    # the checkbox must not be rendered as an empty extra bullet
    assert "- [x] \n" not in markdown and "- [x] \r" not in markdown


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # An empty formatted element between two words is one boundary, not three spaces.
        (b"<p>a <strong> </strong> b</p>", "a b"),
        # No whitespace at the boundary in the source: none in the output.
        (b"<p>Water is H<sub>2</sub>O here.</p>", "Water is H2O here."),
        # Whitespace after the closing tag is significant and must survive.
        (b"<p>x<sup>2</sup> + y<sup>3</sup> ok</p>", "x2 + y3 ok"),
        # Whitespace inside a formatted run belongs outside the emphasis markers.
        (b"<p><strong>bold </strong>tail</p>", "**bold** tail"),
        # Runs of whitespace collapse (HTML spec) but the boundary is kept.
        (b"<p>a  \n  <em>b</em>   c</p>", "a *b* c"),
        # The block edge is trimmed exactly once.
        (b"<p>   padded   </p>", "padded"),
    ],
)
def test_inline_whitespace_boundaries(body, expected):
    """Inline runs carry their own whitespace; nothing is invented or lost at a boundary."""
    html = b"<html><body>" + body + b"</body></html>"
    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html)).convert()
    assert doc.export_to_markdown() == expected


def test_single_char_spans_do_not_compact_across_a_boundary():
    """The single-char compactor must not glue words that a space separates.

    Rendered span soup emits one span per character; compacting them is what turns
    `<span>H</span><span>i</span>` into `Hi`. A span carrying edge whitespace is a word
    boundary, so it must stop the run.
    """
    html = (
        b"<html><body><p>"
        b"<span>H</span><span>i</span><span> </span><span>t</span><span>o</span>"
        b"</p></body></html>"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html)).convert()
    assert doc.export_to_markdown() == "Hi to"


def test_inline_quotation_gets_its_quotation_marks():
    # A browser shows the quotation marks of <q> from its default style sheet
    # (open-quote and close-quote), so they are not in the markup. A nested <q>
    # gets single quotation marks.
    html = (
        b"<html><body>"
        b"<h2>The <q>best</q> part</h2>"
        b"<p>She said <q>stop</q> and left.</p>"
        b"<p><q>He wrote <q>no</q> twice</q></p>"
        b"<ul><li><b>Note:</b> <q>maybe</q></li></ul>"
        b"<table><tr><td><q>cell</q></td></tr></table>"
        b"</body></html>"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html)).convert()

    assert doc.export_to_markdown() == (
        '## The "best" part\n\n'
        'She said "stop" and left.\n\n'
        "\"He wrote 'no' twice\"\n\n"
        '- **Note:** "maybe"\n\n'
        '| "cell"   |\n'
        "|----------|"
    )
    assert "She said “stop” and left." in [t.orig for t in doc.texts]


def test_inline_quotation_marks_follow_the_language():
    # The default style sheet uses `quotes: auto`, so the marks come from the
    # language of the element. The nearest `lang` attribute applies, and an
    # unknown language gets English marks.
    html = (
        '<html lang="de"><body>'
        "<p>Er sagte <q>Hallo <q>du</q></q>.</p>"
        '<p lang="fr-CA">Il a dit <q>salut</q>.</p>'
        '<p lang="ja"><q>はい</q></p>'
        '<p lang="xx"><q>unknown</q></p>'
        "</body></html>"
    ).encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(html),
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
        filename="test",
    )
    doc = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(html)).convert()

    assert [t.orig for t in doc.texts] == [
        "Er sagte „Hallo ‚du‘“.",  # noqa: RUF001
        "Il a dit «salut».",
        "「はい」",
        "“unknown”",
    ]


@pytest.mark.parametrize(
    "details",
    [
        "<details><summary>Show example</summary><p>Run it twice</p></details>",
        "<details><summary>Show example</summary><h5>Run it twice</h5></details>",
    ],
    ids=["paragraph", "heading"],
)
def test_details_in_table_cell_stays_in_the_cell(details: str):
    # The content of a <details> in a table cell belongs to that cell. It was
    # left under the body, so it came out again after the table, and the cell
    # text ran its parts together.
    html = (
        "<html><body><h1>Title</h1><table>"
        "<tr><th>Option</th><th>Notes</th></tr>"
        f"<tr><td>retry</td><td>{details}</td></tr>"
        "</table><p>After the table</p></body></html>"
    ).encode()
    doc = _convert_html(html)

    assert len(doc.tables) == 1
    cell = next(
        c
        for c in doc.tables[0].data.table_cells
        if c.start_row_offset_idx == 1 and c.start_col_offset_idx == 1
    )
    assert isinstance(cell, RichTableCell)
    for text in ("Show example", "Run it twice"):
        item = next(t for t in doc.texts if t.text == text)
        ancestor = item.parent
        while ancestor is not None and ancestor != cell.ref:
            ancestor = ancestor.resolve(doc).parent
        assert ancestor == cell.ref, f"{text!r} is not inside its table cell"

    markdown = doc.export_to_markdown()
    assert markdown.count("Run it twice") == 1
    assert "exampleRun" not in markdown
    assert markdown.rstrip().endswith("After the table")


@pytest.mark.parametrize(
    ("cell_html", "expected_child_labels", "expected_captions", "expected_hyperlink"),
    [
        (
            '<td><p><img src="chart.png" alt="Sales chart"></p></td>',
            [DocItemLabel.PICTURE],
            ["Sales chart"],
            None,
        ),
        (
            '<td><p>Logo: <img src="logo.png" alt="Acme"></p></td>',
            [DocItemLabel.TEXT, DocItemLabel.PICTURE],
            ["Acme"],
            None,
        ),
        (
            '<td><p><img src="a.png" alt="First"><img src="b.png" alt="Second"></p></td>',
            [DocItemLabel.PICTURE, DocItemLabel.PICTURE],
            ["First", "Second"],
            None,
        ),
        (
            '<td><p><a href="https://example.com/chart"><img src="chart.png" alt="Chart link"></a></p></td>',
            [DocItemLabel.PICTURE],
            ["Chart link"],
            "https://example.com/chart",
        ),
        (
            '<td><p><strong>Bold</strong> label <img src="badge.png" alt="Badge"></p></td>',
            [GroupLabel.INLINE, DocItemLabel.PICTURE],
            ["Badge"],
            None,
        ),
        (
            '<td><address>HQ <img src="map.png" alt="Office map"></address></td>',
            [DocItemLabel.TEXT, DocItemLabel.PICTURE],
            ["Office map"],
            None,
        ),
        (
            '<td><summary><img src="icon.png" alt="Summary icon"></summary></td>',
            [DocItemLabel.PICTURE],
            ["Summary icon"],
            None,
        ),
        (
            '<td><figure><p><img src="fig.png" alt="Alt"></p>'
            "<figcaption>Figure caption</figcaption></figure></td>",
            [DocItemLabel.PICTURE],
            ["Figure caption"],
            None,
        ),
    ],
    ids=[
        "p-image-only",
        "p-text-and-image",
        "p-multiple-images",
        "p-linked-image",
        "p-formatted-text-and-image",
        "address-image",
        "standalone-summary-image",
        "figure-paragraph-image",
    ],
)
def test_table_cell_keeps_images_inside_paragraph_blocks(
    cell_html: str,
    expected_child_labels: list[DocItemLabel | GroupLabel],
    expected_captions: list[str],
    expected_hyperlink: str | None,
):
    html = (
        "<html><body><h1>Title</h1><table>"
        "<tr><th>Item</th><th>Preview</th></tr>"
        f"<tr><td>Row</td>{cell_html}</tr>"
        "</table><p>After the table</p></body></html>"
    ).encode()
    doc = _convert_html(html)

    assert len(doc.tables) == 1
    cell = next(
        c
        for c in doc.tables[0].data.table_cells
        if c.start_row_offset_idx == 1 and c.start_col_offset_idx == 1
    )
    assert isinstance(cell, RichTableCell)

    cell_group = cell.ref.resolve(doc)
    assert [
        child.resolve(doc).label for child in cell_group.children
    ] == expected_child_labels

    assert len(doc.pictures) == len(expected_captions)
    captions = [t for t in doc.texts if t.label == DocItemLabel.CAPTION]
    assert [c.text for c in captions] == expected_captions
    for picture, caption in zip(doc.pictures, captions):
        assert picture.parent == cell.ref
        assert picture.captions == [caption.get_ref()]
        assert caption.parent == picture.get_ref()
        assert (
            str(caption.hyperlink) if caption.hyperlink else None
        ) == expected_hyperlink

    title = next(t for t in doc.texts if t.label == DocItemLabel.TITLE)
    after = next(t for t in doc.texts if t.text == "After the table")
    assert [child.cref for child in doc.body.children] == [title.self_ref]
    assert [child.cref for child in title.children] == [
        doc.tables[0].self_ref,
        after.self_ref,
    ]

    markdown = doc.export_to_markdown()
    blocks = markdown.rstrip().split("\n\n")
    assert blocks[0] == "# Title"
    assert blocks[-1] == "After the table"
    assert len(blocks) == 3
    assert blocks[1].splitlines()[-1].startswith("|")


def test_table_header_cell_and_body_parent_keep_paragraph_image():
    html = (
        b"<html><body><table>"
        b'<tr><th><p><img src="header.png" alt="Header icon"></p></th></tr>'
        b'<tr><td><p><img src="body.png" alt="Body chart"></p></td></tr>'
        b"</table><p>After the table</p></body></html>"
    )
    doc = _convert_html(html)

    assert len(doc.tables) == 1
    header_cell, body_cell = doc.tables[0].data.table_cells
    assert header_cell.column_header is True
    assert body_cell.column_header is False
    assert isinstance(header_cell, RichTableCell)
    assert isinstance(body_cell, RichTableCell)

    assert len(doc.pictures) == 2
    captions = [t for t in doc.texts if t.label == DocItemLabel.CAPTION]
    assert [c.text for c in captions] == ["Header icon", "Body chart"]
    for cell, picture, caption in zip((header_cell, body_cell), doc.pictures, captions):
        assert picture.parent == cell.ref
        assert picture.captions == [caption.get_ref()]
        assert caption.parent == picture.get_ref()

    after = next(t for t in doc.texts if t.text == "After the table")
    assert [child.cref for child in doc.body.children] == [
        doc.tables[0].self_ref,
        after.self_ref,
    ]

    blocks = doc.export_to_markdown().rstrip().split("\n\n")
    assert len(blocks) == 2
    assert blocks[0].splitlines()[-1].startswith("|")
    assert blocks[-1] == "After the table"


def test_table_cell_details_summary_image_stays_in_details_group():
    html = (
        b"<html><body><table>"
        b"<tr><th>Option</th><th>Notes</th></tr>"
        b'<tr><td>retry</td><td><details><summary><img src="icon.png" alt="Icon"> More</summary>'
        b'<p><img src="detail.png" alt="Detail"></p></details></td></tr>'
        b"</table><p>After the table</p></body></html>"
    )
    doc = _convert_html(html)

    assert len(doc.tables) == 1
    cell = next(
        c
        for c in doc.tables[0].data.table_cells
        if c.start_row_offset_idx == 1 and c.start_col_offset_idx == 1
    )
    assert isinstance(cell, RichTableCell)

    cell_group = cell.ref.resolve(doc)
    assert len(cell_group.children) == 1
    details_group = cell_group.children[0].resolve(doc)
    assert details_group.label == GroupLabel.SECTION
    assert details_group.name == "details"
    assert details_group.parent == cell.ref

    assert len(doc.pictures) == 2
    captions = [t for t in doc.texts if t.label == DocItemLabel.CAPTION]
    assert [c.text for c in captions] == ["Icon", "Detail"]
    for picture, caption in zip(doc.pictures, captions):
        assert picture.parent == details_group.get_ref()
        assert picture.captions == [caption.get_ref()]
        assert caption.parent == picture.get_ref()

    after = next(t for t in doc.texts if t.text == "After the table")
    assert [child.cref for child in doc.body.children] == [
        doc.tables[0].self_ref,
        after.self_ref,
    ]


def test_paragraph_images_outside_table_unchanged():
    html = (
        b"<html><body><h1>Title</h1>"
        b'<p>Intro <img src="a.png" alt="Img A"></p>'
        b'<p><img src="b.png" alt="Img B"></p>'
        b'<figure><p><img src="c.png" alt="Img C"></p>'
        b"<figcaption>Fig C</figcaption></figure>"
        b"</body></html>"
    )
    doc = _convert_html(html)

    title = next(t for t in doc.texts if t.label == DocItemLabel.TITLE)
    intro = next(t for t in doc.texts if t.text == "Intro")
    assert len(doc.pictures) == 3
    assert [child.cref for child in doc.body.children] == [title.self_ref]
    assert [child.cref for child in title.children] == [
        intro.self_ref,
        *(pic.self_ref for pic in doc.pictures),
    ]
    assert [child.resolve(doc).label for child in title.children] == [
        DocItemLabel.TEXT,
        DocItemLabel.PICTURE,
        DocItemLabel.PICTURE,
        DocItemLabel.PICTURE,
    ]
    assert intro.parent == title.get_ref()

    captions = [t for t in doc.texts if t.label == DocItemLabel.CAPTION]
    assert [c.text for c in captions] == ["Img A", "Img B", "Fig C"]
    for picture, caption in zip(doc.pictures, captions):
        assert picture.parent == title.get_ref()
        assert picture.captions == [caption.get_ref()]
        assert caption.parent == picture.get_ref()
