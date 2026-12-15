# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for the cell spans of PowerPoint tables."""

from pathlib import Path

import pytest
from docling_core.types.doc import RichTableCell, TextItem
from pptx import Presentation
from pptx.util import Inches
from pydantic import AnyUrl

from .test_backend_pptx import get_converter


def test_pptx_table_merged_cells_keep_their_spans(tmp_path: Path):
    """Merged cells give their spans; the cells they cover give no own cell."""
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    table = slide.shapes.add_table(3, 3, 0, 0, Inches(6), Inches(3)).table
    table.cell(0, 0).merge(table.cell(0, 1))
    table.cell(1, 1).merge(table.cell(2, 2))
    for row in range(3):
        for col in range(3):
            if not table.cell(row, col).is_spanned:
                table.cell(row, col).text = f"{row}{col}"
    pptx_path = tmp_path / "merged.pptx"
    prs.save(pptx_path)

    data = get_converter().convert(pptx_path).document.tables[0].data

    assert (data.num_rows, data.num_cols) == (3, 3)
    grid = [[cell.text for cell in row] for row in data.grid]
    assert grid == [
        ["00", "00", "02"],
        ["10", "11", "11"],
        ["20", "11", "11"],
    ]
    spans = {cell.text: (cell.row_span, cell.col_span) for cell in data.table_cells}
    assert spans["00"] == (1, 2)
    assert spans["11"] == (2, 2)


@pytest.mark.parametrize(
    ("grid_span", "row_span", "expected"),
    [
        pytest.param("1000000000", "1", (1, 3), id="wide"),
        pytest.param("1" + "0" * 5000, "2147483647", (2, 3), id="huge"),
        pytest.param("two", "1.5", (1, 1), id="non-integer"),
        pytest.param("0", "-4", (1, 1), id="below-one"),
    ],
)
def test_pptx_table_declared_spans_are_clamped(
    tmp_path: Path, grid_span: str, row_span: str, expected: tuple[int, int]
):
    """A declared span stays within the table and a non-integer one gives 1."""
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    table = slide.shapes.add_table(2, 3, 0, 0, Inches(6), Inches(2)).table
    table.cell(0, 0).text = "spanning"
    table.cell(1, 2).text = "last"
    tc = table.cell(0, 0)._tc
    tc.set("gridSpan", grid_span)
    tc.set("rowSpan", row_span)
    pptx_path = tmp_path / "spans.pptx"
    prs.save(pptx_path)

    data = get_converter().convert(pptx_path).document.tables[0].data

    assert (data.num_rows, data.num_cols) == (2, 3)
    cell = next(c for c in data.table_cells if c.text == "spanning")
    assert (cell.row_span, cell.col_span) == expected
    assert cell.end_row_offset_idx == expected[0]
    assert cell.end_col_offset_idx == expected[1]


def test_pptx_table_cells_keep_hyperlink_and_run_formatting(tmp_path: Path):
    """A table cell with links or formatted runs is a RichTableCell.

    Plain cells stay TableCell. The cell text remains the plain rendition, while
    the referenced group holds the runs with their links and formatting.
    """
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    table = slide.shapes.add_table(2, 2, 0, 0, Inches(6), Inches(2)).table
    table.cell(0, 0).text = "Asset"
    link_paragraph = table.cell(0, 1).text_frame.paragraphs[0]
    link_paragraph.add_run().text = "Open "
    link_run = link_paragraph.add_run()
    link_run.text = "Pitch Deck"
    link_run.hyperlink.address = "https://example.com/pitch-deck"

    bold_paragraph = table.cell(1, 0).text_frame.paragraphs[0]
    bold_run = bold_paragraph.add_run()
    bold_run.text = "Bold"
    bold_run.font.bold = True
    table.cell(1, 1).text = "Plain"

    pptx_path = tmp_path / "rich_cells.pptx"
    prs.save(pptx_path)

    doc = get_converter().convert(pptx_path).document
    table_item = doc.tables[0]
    cells = {
        (cell.start_row_offset_idx, cell.start_col_offset_idx): cell
        for cell in table_item.data.table_cells
    }

    assert not isinstance(cells[(0, 0)], RichTableCell)
    assert not isinstance(cells[(1, 1)], RichTableCell)

    link_cell = cells[(0, 1)]
    assert isinstance(link_cell, RichTableCell)
    assert link_cell.text == "Open Pitch Deck"
    link_group = link_cell.ref.resolve(doc)
    assert link_group.parent.cref == table_item.self_ref
    link_runs = [
        (item.text, item.hyperlink)
        for item, _ in doc.iterate_items(root=link_group)
        if isinstance(item, TextItem) and item.text
    ]
    assert link_runs == [
        ("Open ", None),
        ("Pitch Deck", AnyUrl("https://example.com/pitch-deck")),
    ]

    bold_cell = cells[(1, 0)]
    assert isinstance(bold_cell, RichTableCell)
    assert bold_cell.text == "Bold"
    bold_group = bold_cell.ref.resolve(doc)
    (bold_item,) = [
        item
        for item, _ in doc.iterate_items(root=bold_group)
        if isinstance(item, TextItem) and item.text
    ]
    assert bold_item.formatting is not None
    assert bold_item.formatting.bold is True

    markdown = doc.export_to_markdown()
    assert "[Pitch Deck](https://example.com/pitch-deck)" in markdown
    assert "**Bold**" in markdown
