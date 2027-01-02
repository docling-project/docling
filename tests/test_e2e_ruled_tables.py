# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Small tables with a rule round every cell, converted with `use_ruled_table_grids`.

Fixture: three A4 pages written by WeasyPrint from HTML tables with
`border-collapse: collapse` and a 1px border on every cell, the header row
shaded. Page 1 has a heading and a sentence above a 5x5 table; pages 2 and 3
have a 4x5 table, two 3x2 tables side by side, a one-column list and a 3x2
table with its headers in the first column, at 10pt and 11pt.

Without the option the layout model takes the heading into the table on page
1, reads the tables of page 2 as loose text, and the tables of page 3 as one
picture. With it, the tables of pages 2 and 3 are found from the rules before
table structure, so the table structure model reads them, header cells
included, and reading order sees the two tables side by side as tables.
"""

from pathlib import Path

import pytest
from docling_core.types.doc.document import (
    DoclingDocument,
    PictureItem,
    TableItem,
    TextItem,
)

from docling.datamodel.accelerator_options import AcceleratorDevice
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

pytestmark = pytest.mark.ml_pdf_model

FIXTURE = Path("./tests/data/pdf/fixtures/small_ruled_tables.pdf")

WORDS = [
    ["Branch", "Q1", "Q2", "Q3", "Note"],
    ["Central", "apple", "pear", "", "open"],
    ["North", "plum", "", "fig", "closed"],
    ["South", "", "lime", "kiwi", "open"],
    ["West", "peach", "grape", "melon", ""],
]
TEAMS = [
    ["Team", "Mon", "Tue", "Wed", "Thu"],
    ["Red", "desk", "lab", "", "desk"],
    ["Blue", "lab", "desk", "field", "lab"],
    ["Green", "field", "lab", "desk", "desk"],
]
OPEN = [["Day", "Open"], ["Mon", "9"], ["Tue", "10"]]
CLOSE = [["Day", "Close"], ["Mon", "17"], ["Tue", "18"]]
PERSON = [["Name", "Ada"], ["Role", "Lead"], ["Site", "North"]]


@pytest.fixture(scope="module")
def document() -> DoclingDocument:
    options = PdfPipelineOptions(do_ocr=False, use_ruled_table_grids=True)
    options.accelerator_options.device = AcceleratorDevice.CPU
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    return converter.convert(FIXTURE).document


def _grids(document: DoclingDocument, page_no: int) -> list[list[list[str]]]:
    return [
        [[cell.text for cell in row] for row in item.data.grid]
        for item, _ in document.iterate_items()
        if isinstance(item, TableItem) and item.prov[0].page_no == page_no
    ]


def test_the_table_on_page_1_leaves_the_heading_and_text_around_it(document):
    assert _grids(document, 1) == [WORDS]
    texts = [
        item.text
        for item, _ in document.iterate_items()
        if isinstance(item, TextItem) and item.prov[0].page_no == 1
    ]
    assert texts == [
        "Page heading 1",
        "Text above the table on page 1.",
        "Text below the table on page 1.",
    ]


@pytest.mark.parametrize("page_no", [2, 3])
def test_every_ruled_table_of_pages_2_and_3_is_read_cell_for_cell(document, page_no):
    # A single column of boxes is not read as a table: the list stays text.
    # The two tables side by side are read one after the other.
    assert _grids(document, page_no) == [TEAMS, OPEN, CLOSE, PERSON]


@pytest.mark.parametrize("page_no", [2, 3])
def test_a_table_found_from_the_rules_has_the_header_cells_the_model_reads(
    document, page_no
):
    [teams] = [
        item
        for item, _ in document.iterate_items()
        if isinstance(item, TableItem)
        and item.prov[0].page_no == page_no
        and item.data.num_cols == 5
    ]
    assert [cell.column_header for cell in teams.data.grid[0]] == [True] * 5


def test_no_picture_is_left_over_the_tables(document):
    assert not any(
        isinstance(item, PictureItem) for item, _ in document.iterate_items()
    )
