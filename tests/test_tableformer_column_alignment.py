# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableStructureOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

pytestmark = pytest.mark.ml_pdf_model


@pytest.mark.parametrize("do_cell_matching", [True, False])
def test_tableformer_aligns_table_columns(do_cell_matching: bool) -> None:
    options = PdfPipelineOptions(
        do_ocr=False,
        do_table_structure=True,
        accelerator_options=AcceleratorOptions(device=AcceleratorDevice.CPU),
        table_structure_options=TableStructureOptions(
            do_cell_matching=do_cell_matching
        ),
    )
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    pdf_path = Path("tests/data/pdf/fixtures/table_example_page_13.pdf")
    (table,) = converter.convert(pdf_path).document.tables
    assert (table.data.num_rows, table.data.num_cols) == (7, 4)

    grid = table.data.grid
    assert [" ".join(cell.text.split()) for cell in grid[0]] == [
        "",
        "Green / full compatibility",
        "Yellow / limited compatibility",
        "Red / not compatible",
    ]
    assert grid[1][0].col_span == 4
    label, green, yellow, red = [" ".join(cell.text.split()) for cell in grid[-1]]
    assert label == "Sealing adhesives"
    assert green.startswith("Alkali/water-washable or releasable adhesive")
    assert yellow.startswith("Delaminable adhesive")
    assert red == "Polyurethane based adhesives Adhesives that contain BPA"
