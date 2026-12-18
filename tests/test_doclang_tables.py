# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ImageRefMode,
    ProvenanceItem,
    RichTableCell,
    Size,
    TableData,
)
from docling_core.types.doc.page import BoundingRectangle, TextCell
from PIL import Image, ImageDraw

from docling.cli.main import _save_markdown
from docling.datamodel.base_models import InputFormat, Page
from docling.models.stages.vlm_convert.doclang_tables import (
    _grid,
    restore_table_diagrams,
)


def _rules():
    return [BoundingBox(l=0, t=y, r=100, b=y) for y in (0, 20, 60)] + [
        BoundingBox(l=40, t=40, r=100, b=40),
        BoundingBox(l=0, t=0, r=0, b=60),
        BoundingBox(l=40, t=0, r=40, b=60),
        BoundingBox(l=70, t=0, r=70, b=40),
        BoundingBox(l=100, t=0, r=100, b=60),
    ]


def test_ruled_table_uses_intersections_for_merged_cells():
    grid = _grid(_rules(), BoundingBox(l=0, t=0, r=100, b=60))

    assert (grid.num_rows, grid.num_cols) == (3, 3)
    assert len(grid.table_cells) == 7
    assert grid.grid[1][0].row_span == 2
    assert grid.grid[2][0].bbox.as_tuple() == (0, 20, 40, 60)
    assert grid.grid[2][1].col_span == 2
    assert grid.grid[2][2].bbox.as_tuple() == (40, 40, 100, 60)


def test_incomplete_outer_border_leaves_recognition_intact():
    assert _grid(_rules()[:-1], BoundingBox(l=0, t=0, r=100, b=60)) is None


@pytest.fixture
def diagram_page():
    size = Size(width=100, height=100)
    page = Page(page_no=1, size=size)
    doc = DoclingDocument(name="cells")
    doc.add_page(page_no=1, size=size)
    table = doc.add_table(
        data=TableData(num_rows=1, num_cols=1),
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=0, t=0, r=100, b=60), charspan=(0, 0)
        ),
    )
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Table of ports")
    table.captions.append(caption.get_ref())
    backend = Mock()
    page._backend = backend
    backend.get_shape_lines.return_value = _rules()
    backend.get_segmented_page.return_value = SimpleNamespace(
        word_cells=[
            TextCell(
                index=0,
                text="A&B",
                orig="A&B",
                from_ocr=False,
                rect=BoundingRectangle.from_bounding_box(
                    BoundingBox(l=6, t=5, r=31, b=15)
                ),
            ),
            TextCell(
                index=1,
                text="Data",
                orig="Data",
                from_ocr=False,
                rect=BoundingRectangle.from_bounding_box(
                    BoundingBox(l=6, t=28, r=31, b=36)
                ),
            ),
        ]
    )
    backend.has_content_in.side_effect = lambda *, bbox: bbox.l > 40 and bbox.t < 80
    image = Image.new("RGB", (300, 300), "white")
    ImageDraw.Draw(image).line((139, 90, 190, 90), fill="black", width=3)
    page._image_cache = {3: image}
    return page, doc


def test_embedded_diagrams_keep_native_labels_and_spans(diagram_page, tmp_path):
    page, doc = diagram_page
    restore_table_diagrams(page, doc, 10000)
    table = doc.tables[0]
    result = SimpleNamespace(
        document=doc,
        input=SimpleNamespace(format=InputFormat.PDF, file=tmp_path / "missing.pdf"),
    )
    filename = tmp_path / "table.md"
    _save_markdown(result, filename, ImageRefMode.EMBEDDED, True)
    markdown = filename.read_text()
    cell = table.data.grid[1][1]

    assert table.data.grid[0][0].text == "A&B"
    assert table.data.grid[1][0].text == "Data"
    assert isinstance(cell, RichTableCell)
    assert cell.ref.resolve(doc).image.dpi == 216
    assert len(doc.pictures) == 1
    assert doc.validate_tree(doc.body)
    assert markdown.count("Table of ports") == 1
    assert markdown.count('<img src="data:image/png;base64,') == 1
    assert '<td rowspan="2">Data</td>' in markdown
    assert '<td colspan="2"></td>' in markdown
    assert "<th>A&amp;B</th>" in markdown


def test_table_crop_respects_pixel_budget(diagram_page):
    page, doc = diagram_page
    with pytest.raises(ValueError, match="pixels"):
        restore_table_diagrams(page, doc, 10)
    assert doc.pictures == []
    assert doc.tables[0].data.num_rows == 1


def test_ordinary_table_keeps_original_data(diagram_page):
    page, doc = diagram_page
    page._backend.has_content_in.side_effect = None
    page._backend.has_content_in.return_value = False
    original = doc.model_dump()
    restore_table_diagrams(page, doc, 10000)
    assert doc.model_dump() == original
