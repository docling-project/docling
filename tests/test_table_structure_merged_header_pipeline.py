# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest
from docling_core.types.doc import DoclingDocument

from docling.datamodel.accelerator_options import AcceleratorDevice
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

pytestmark = pytest.mark.ml_pdf_model


def _wide_table_pdf(empty_column: bool) -> bytes:
    # Eight ruled columns. The second header spans columns 1 to 4 (zero-based).
    lines = [f"20 {y} m 628 {y} l S" for y in range(500, 379, -24)]
    for col in range(9):
        x = 20 + 76 * col
        top = 476 if col in (2, 3, 4) else 500
        lines.append(f"{x} {top} m {x} 380 l S")
    for col in (0, 1, 5, 6, 7):
        text = "Measurements" if col == 1 else f"Header {col}"
        x = 206 if col == 1 else 35 + 76 * col
        lines.append(f"BT /Bold 11 Tf {x} 484 Td ({text}) Tj ET")
    for row in range(1, 5):
        for col in range(8):
            if not empty_column or col != 3:
                lines.append(
                    f"BT /Normal 10 Tf {49 + 76 * col} {484 - 24 * row} Td "
                    f"({row * 100 + col}) Tj ET"
                )
    stream = ("\n".join(lines) + "\n").encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 648 560] "
        b"/Resources << /Font << /Normal 5 0 R /Bold 6 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n" % number + obj + b"\nendobj\n"
    startxref = len(pdf)
    pdf += b"xref\n0 7\n0000000000 65535 f \n"
    pdf += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    pdf += b"trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % startxref
    return bytes(pdf)


@pytest.fixture(scope="module")
def converter() -> DocumentConverter:
    options = PdfPipelineOptions(do_ocr=False)
    options.accelerator_options.device = AcceleratorDevice.CPU
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


@pytest.mark.parametrize(
    "empty_column", [pytest.param(True, id="empty"), pytest.param(False, id="filled")]
)
def test_wide_table_keeps_columns_under_merged_header(
    converter: DocumentConverter, tmp_path: Path, empty_column: bool
) -> None:
    pdf = tmp_path / "wide-table.pdf"
    pdf.write_bytes(_wide_table_pdf(empty_column))
    doc = converter.convert(pdf).document
    # Exercise the serialized document as well as the PDF-to-table pipeline.
    doc = DoclingDocument.model_validate_json(doc.model_dump_json())
    (table,) = doc.tables
    assert (table.data.num_rows, table.data.num_cols) == (5, 8)
    assert [
        (cell.text, cell.start_col_offset_idx, cell.col_span)
        for cell in table.data.grid[0]
        if cell.column_header
    ] == [
        ("Header 0", 0, 1),
        *(("Measurements", 1, 4),) * 4,
        ("Header 5", 5, 1),
        ("Header 6", 6, 1),
        ("Header 7", 7, 1),
    ]
    assert [cell.text for cell in table.data.grid[1]] == [
        "100",
        "101",
        "102",
        "" if empty_column else "103",
        "104",
        "105",
        "106",
        "107",
    ]
