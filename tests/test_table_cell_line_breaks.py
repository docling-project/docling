# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Text lines stacked in one table cell can keep their line breaks (issue #5171)."""

import pytest
from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import BoundingRectangle, TextCell

from docling.datamodel.pipeline_options import (
    TableStructureOptions,
    TableStructureV2Options,
)
from docling.models.base_table_model import join_text_cells_by_line
from docling.models.stages.table_structure.table_structure_model_v2 import (
    TableStructureModelV2,
)


def _cell(text: str, left: float, top: float, right: float, bottom: float) -> TextCell:
    return TextCell(
        rect=BoundingRectangle.from_bounding_box(
            BoundingBox(l=left, t=top, r=right, b=bottom)
        ),
        text=text,
        orig=text,
        from_ocr=False,
    )


def _cell_reading_up(
    text: str, left: float, top: float, right: float, bottom: float
) -> TextCell:
    """A cell rotated by 90 degrees: its baseline runs up along the right edge."""
    cell = _cell(text, left, top, right, bottom)
    cell.rect = BoundingRectangle(
        r_x0=right,
        r_y0=bottom,
        r_x1=right,
        r_y1=top,
        r_x2=left,
        r_y2=top,
        r_x3=left,
        r_y3=bottom,
        coord_origin=CoordOrigin.TOPLEFT,
    )
    return cell


@pytest.mark.parametrize(
    ("cells", "expected"),
    [
        pytest.param([], "", id="empty"),
        pytest.param(
            [_cell("Expedited", 10, 10, 60, 20), _cell("Overnight", 10, 30, 60, 40)],
            "Expedited\nOvernight",
            id="stacked",
        ),
        pytest.param(
            [_cell("Expedited", 10, 10, 60, 20), _cell("Overnight", 65, 10, 110, 20)],
            "Expedited Overnight",
            id="same-line",
        ),
        pytest.param(
            [
                _cell("Ship", 10, 10, 30, 20),
                _cell("Date", 35, 10, 60, 20),
                _cell("(local", 10, 21, 40, 31),
                _cell("time)", 45, 21, 70, 31),
            ],
            "Ship Date\n(local time)",
            id="words-on-two-lines",
        ),
        pytest.param(
            [
                _cell("10", 10, 10, 30, 22),
                _cell("3", 31, 7, 35, 13),
                _cell("m", 36, 10, 45, 22),
            ],
            "10 3 m",
            id="superscript",
        ),
        pytest.param(
            [
                _cell("Total", 10, 10, 60, 20),
                _cell("  ", 10, 20, 60, 30),
                _cell("net", 65, 10, 80, 20),
            ],
            "Total net",
            id="blank-cell",
        ),
        pytest.param(
            [
                _cell_reading_up("Ship", 10, 60, 20, 90),
                _cell_reading_up("Date", 10, 20, 20, 55),
                _cell_reading_up("(local)", 25, 40, 35, 90),
            ],
            "Ship Date\n(local)",
            id="rotated",
        ),
    ],
)
def test_join_text_cells_by_line(cells: list[TextCell], expected: str) -> None:
    assert join_text_cells_by_line(cells) == expected


@pytest.mark.parametrize(
    ("keep_line_breaks", "expected"),
    [(False, "Expedited Overnight"), (True, "Expedited\nOvernight")],
)
def test_v2_match_texts_line_breaks(keep_line_breaks: bool, expected: str) -> None:
    model = object.__new__(TableStructureModelV2)
    cells = [_cell("Expedited", 10, 10, 60, 20), _cell("Overnight", 10, 30, 60, 40)]

    assert model._match_texts(
        [BoundingBox(l=0, t=0, r=100, b=50)],
        cells,
        textcell_overlap=0.3,
        keep_line_breaks=keep_line_breaks,
    ) == [expected]


@pytest.mark.parametrize(
    "options", [TableStructureOptions(), TableStructureV2Options()]
)
def test_line_breaks_are_off_by_default(options) -> None:
    assert options.keep_cell_line_breaks is False
