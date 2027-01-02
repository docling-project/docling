# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Hostile table span clamping tests for MsWordDocumentBackend."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from docling.backend.msword_backend import MsWordDocumentBackend
from docling.backend.utils.table_spans import MAX_COLSPAN
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument


def _convert_docx(path: Path):
    in_doc = InputDocument(
        path_or_stream=path,
        format=InputFormat.DOCX,
        backend=MsWordDocumentBackend,
    )
    return in_doc._backend.convert()


def test_hostile_grid_span_is_clamped(tmp_path: Path) -> None:
    """A huge declared w:gridSpan must be clamped instead of blowing up TableData."""
    source = Document()
    table = source.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Header"
    table.cell(1, 0).text = "Left"
    table.cell(1, 1).text = "Right"

    # Drop the second cell of row 0 and declare an excessive gridSpan on the first.
    row0_tr = table.rows[0]._tr
    row0_tr.remove(row0_tr.tc_lst[1])
    grid_span = OxmlElement("w:gridSpan")
    grid_span.set(qn("w:val"), "500000")
    row0_tr.tc_lst[0].get_or_add_tcPr().append(grid_span)

    docx_path = tmp_path / "hostile_grid_span.docx"
    source.save(docx_path)

    doc = _convert_docx(docx_path)
    assert len(doc.tables) == 1
    data = doc.tables[0].data
    assert data.num_rows == 2
    assert data.num_cols == MAX_COLSPAN
    assert all(cell.col_span <= MAX_COLSPAN for cell in data.table_cells)
    assert all(cell.end_col_offset_idx <= data.num_cols for cell in data.table_cells)
    assert {cell.text for cell in data.table_cells} == {"Header", "Left", "Right"}


def test_hostile_grid_before_and_after_are_clamped(tmp_path: Path) -> None:
    """Huge declared w:gridBefore and w:gridAfter offsets must be bounded."""
    source = Document()
    table = source.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "A1"
    table.cell(0, 1).text = "B1"
    table.cell(1, 0).text = "A2"
    table.cell(1, 1).text = "B2"

    grid_before = OxmlElement("w:gridBefore")
    grid_before.set(qn("w:val"), "500000")
    table.rows[1]._tr.get_or_add_trPr().append(grid_before)

    grid_after = OxmlElement("w:gridAfter")
    grid_after.set(qn("w:val"), "500000")
    table.rows[0]._tr.get_or_add_trPr().append(grid_after)

    docx_path = tmp_path / "hostile_grid_offsets.docx"
    source.save(docx_path)

    doc = _convert_docx(docx_path)
    assert len(doc.tables) == 1
    data = doc.tables[0].data
    assert data.num_rows == 2
    assert data.num_cols == MAX_COLSPAN
    assert all(cell.end_col_offset_idx <= data.num_cols for cell in data.table_cells)
    # Row 0 cells fit inside the bounded grid; row 1 cells start at MAX_COLSPAN and are dropped.
    assert {cell.text for cell in data.table_cells} == {"A1", "B1"}


def test_cumulative_row_grid_spans_are_capped(tmp_path: Path) -> None:
    """Multiple cells each declaring MAX_COLSPAN must not multiply row width."""
    source = Document()
    table = source.add_table(rows=2, cols=5)
    for col_idx in range(5):
        table.cell(0, col_idx).text = f"H{col_idx}"
        table.cell(1, col_idx).text = f"V{col_idx}"
    for tc in table.rows[0]._tr.tc_lst:
        grid_span = OxmlElement("w:gridSpan")
        grid_span.set(qn("w:val"), str(MAX_COLSPAN))
        tc.get_or_add_tcPr().append(grid_span)

    docx_path = tmp_path / "cumulative_grid_spans.docx"
    source.save(docx_path)

    doc = _convert_docx(docx_path)
    assert len(doc.tables) == 1
    data = doc.tables[0].data
    assert data.num_rows == 2
    assert data.num_cols == MAX_COLSPAN
    assert all(cell.end_col_offset_idx <= data.num_cols for cell in data.table_cells)
    # H0 fills all MAX_COLSPAN columns so H1..H4 start past the table bound and are dropped,
    # while all cells in row 1 remain intact.
    assert {cell.text for cell in data.table_cells} == {
        "H0",
        "V0",
        "V1",
        "V2",
        "V3",
        "V4",
    }


def test_hostile_tbl_grid_col_count_is_clamped(tmp_path: Path) -> None:
    """Excessive w:gridCol elements in w:tblGrid must not blow up table width."""
    source = Document()
    table = source.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "A1"
    table.cell(0, 1).text = "B1"
    table.cell(1, 0).text = "A2"
    table.cell(1, 1).text = "B2"

    tbl_grid = table._tbl.tblGrid
    for _ in range(MAX_COLSPAN + 500):
        tbl_grid.append(OxmlElement("w:gridCol"))

    docx_path = tmp_path / "hostile_tbl_grid.docx"
    source.save(docx_path)

    doc = _convert_docx(docx_path)
    assert len(doc.tables) == 1
    data = doc.tables[0].data
    assert data.num_rows == 2
    assert data.num_cols == MAX_COLSPAN
    assert all(cell.end_col_offset_idx <= data.num_cols for cell in data.table_cells)
    assert {cell.text for cell in data.table_cells} == {"A1", "B1", "A2", "B2"}
