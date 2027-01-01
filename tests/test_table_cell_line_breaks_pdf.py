# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""End-to-end check of `keep_cell_line_breaks` on the form block of issue #5171."""

from pathlib import Path

import pytest

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableStructureOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption

pytestmark = pytest.mark.ml_pdf_model

STACKED_OPTIONS_PDF = Path("tests/data/pdf/fixtures/table_stacked_options.pdf")


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        pytest.param(TableStructureOptions(), "Expedited Overnight", id="v1-default"),
        pytest.param(
            TableStructureOptions(keep_cell_line_breaks=True),
            "Expedited\nOvernight",
            id="v1-line-breaks",
        ),
    ],
)
def test_stacked_options_in_a_pdf_table(
    options: TableStructureOptions, expected: str
) -> None:
    pipeline_options = PdfPipelineOptions(
        do_ocr=False,
        table_structure_options=options,
        accelerator_options=AcceleratorOptions(device=AcceleratorDevice.CPU),
    )
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )

    document = converter.convert(STACKED_OPTIONS_PDF).document

    (table,) = document.tables
    texts = [cell.text for cell in table.data.table_cells]
    assert expected in texts
    # Words on the same line are still joined with a space.
    assert "Recipient Name/Company Name" in texts
    assert "Expedited Overnight" in table.export_to_markdown(document)
