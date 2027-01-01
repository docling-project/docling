# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Without cell matching, the cells of a table in an image keep their text.

An image has no text layer, and ImageDocumentBackend gives no text for a
rectangle. With ``do_cell_matching=False``, the cell text must come from the
OCR text of the table.
"""

from pathlib import Path

import pypdfium2 as pdfium
import pytest
from docling_core.types.doc import TableItem

from docling.datamodel.accelerator_options import AcceleratorDevice
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling.document_converter import DocumentConverter, ImageFormatOption

pytestmark = pytest.mark.ml_ocr

PDF_PATH = Path("tests/data/pdf/sources/2305.03393v1-pg9.pdf")


@pytest.fixture(scope="module")
def page_image(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("no_cell_matching") / "2305.03393v1-pg9.png"
    pdf = pdfium.PdfDocument(PDF_PATH)
    try:
        pdf[0].render(scale=2.0).to_pil().convert("RGB").save(path)
    finally:
        pdf.close()
    return path


def _cell_texts(image: Path, do_cell_matching: bool) -> list[list[str]]:
    options = PdfPipelineOptions(do_ocr=True, ocr_options=RapidOcrOptions())
    options.table_structure_options.do_cell_matching = do_cell_matching
    options.accelerator_options.device = AcceleratorDevice.CPU
    converter = DocumentConverter(
        format_options={InputFormat.IMAGE: ImageFormatOption(pipeline_options=options)}
    )
    doc = converter.convert(image).document
    tables = [item for item, _ in doc.iterate_items() if isinstance(item, TableItem)]
    assert len(tables) == 1
    return [[cell.text for cell in row] for row in tables[0].data.grid]


def test_image_table_without_cell_matching_keeps_cell_text(page_image: Path) -> None:
    matched = _cell_texts(page_image, do_cell_matching=True)
    unmatched = _cell_texts(page_image, do_cell_matching=False)

    assert all(text for row in matched for text in row)
    assert unmatched == matched
