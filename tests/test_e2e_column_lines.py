# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Two columns of short lines that the layout model reads as one region.

Fixture: three Letter pages, written by hand with the standard Helvetica
fonts. Each page is written row by row (the left line of a row, then the
right line), as a form or a table writer does:

1. two columns of six short sentences under the headings "The river" and
   "The town", and a note in a box under them;
2. label/value rows ("Name:", "Jane Doe"), with no heading;
3. two address blocks under the headings "From" and "To".

The layout model gives one section header over both headings and one text
region over both columns of page 1, so the page read across the gutter:
"The river The town", then "ALPHA one ... BRAVO one ... ALPHA two ...".
Pages 2 and 3 have the same shape, but their lines are not sentences, and
reading them across is right.
"""

from pathlib import Path

import pytest
from docling_core.types.doc import ContentLayer, DoclingDocument, TextItem

from docling.datamodel.accelerator_options import AcceleratorDevice
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

pytestmark = pytest.mark.ml_pdf_model

FIXTURE = Path("./tests/data/pdf/fixtures/two_column_lines.pdf")


@pytest.fixture(scope="module")
def document() -> DoclingDocument:
    options = PdfPipelineOptions(do_ocr=False, do_table_structure=False)
    options.accelerator_options.device = AcceleratorDevice.CPU
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    return converter.convert(FIXTURE).document


def _body(document: DoclingDocument, page_no: int) -> list[tuple[str, str]]:
    return [
        (item.label.value, item.text)
        for item, _ in document.iterate_items(
            page_no=page_no, included_content_layers={ContentLayer.BODY}
        )
        if isinstance(item, TextItem)
    ]


def test_each_column_is_read_under_its_own_heading(document: DoclingDocument) -> None:
    assert _body(document, 1) == [
        ("section_header", "The river"),
        (
            "text",
            "ALPHA one is by the water. ALPHA two has a small boat. ALPHA three "
            "sees the bridge. ALPHA four hears the birds. ALPHA five walks the "
            "bank. ALPHA six finds a stone.",
        ),
        ("section_header", "The town"),
        (
            "text",
            "BRAVO one is in the square. BRAVO two has a red door. BRAVO three "
            "sees the market. BRAVO four hears the bells. BRAVO five walks the "
            "lane. BRAVO six finds a coin.",
        ),
        ("text", "Note: the guide is a draft and may change before print."),
    ]


def test_label_value_rows_and_address_blocks_are_still_read_across(
    document: DoclingDocument,
) -> None:
    assert _body(document, 2) == [
        (
            "text",
            "Name: Jane Doe Phone: 555 0100 Email: jane@example.org Street: 12 "
            "Mill Lane Town: Riverside Post code: RV1 2AB",
        )
    ]
    assert _body(document, 3) == [
        ("section_header", "From To"),
        (
            "text",
            "Jane Doe Town Council 12 Mill Lane 1 Market Square Riverside "
            "Riverside RV1 2AB RV1 1AA",
        ),
    ]
