# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Without cell matching, the cells of a PDF table keep their text.

With ``do_cell_matching=False``, TableFormer gives the cell boxes and the text
is read back into them. On this page, docling-parse joins a row of numbers
into one text line that covers several cells, so a lookup by text line leaves
the number cells empty.
"""

from pathlib import Path

import pytest
from docling_core.types.doc import TableItem

from docling.datamodel.accelerator_options import AcceleratorDevice
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

pytestmark = pytest.mark.ml_pdf_model

PDF_PATH = Path("tests/data/pdf/sources/2305.03393v1-pg9.pdf")


def _cell_texts(do_cell_matching: bool) -> list[list[str]]:
    options = PdfPipelineOptions(do_ocr=False)
    options.table_structure_options.do_cell_matching = do_cell_matching
    options.accelerator_options.device = AcceleratorDevice.CPU
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    doc = converter.convert(PDF_PATH).document
    tables = [item for item, _ in doc.iterate_items() if isinstance(item, TableItem)]
    assert len(tables) == 1
    return [[cell.text for cell in row] for row in tables[0].data.grid]


def test_pdf_table_without_cell_matching_keeps_cell_text() -> None:
    matched = _cell_texts(do_cell_matching=True)
    unmatched = _cell_texts(do_cell_matching=False)

    assert all(text for row in matched for text in row)
    assert unmatched == matched
