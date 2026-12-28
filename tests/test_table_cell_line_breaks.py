# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Text lines stacked in one table cell can keep their line breaks (issue #5171)."""

import copy
from pathlib import Path
from typing import Any

import pytest
from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import BoundingRectangle, TextCell

from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import ConversionResult, InputDocument, _DummyBackend
from docling.datamodel.pipeline_options import (
    TableStructureOptions,
    TableStructureV2Options,
)
from docling.models.base_table_model import join_text_cells_by_line
from docling.models.stages.table_structure.table_structure_model import (
    TableStructureModel,
)
from docling.models.stages.table_structure.table_structure_model_v2 import (
    TableStructureModelV2,
)
from tests.test_table_structure_degenerate import (
    _stage_page,
    _table_cluster,
    _text_cell,
    _v2_model,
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


# One table row: two stacked lines in the first cell, one line in the second.
STACKED_CELLS = [
    _text_cell(0, BoundingBox(l=110, t=110, r=240, b=130), "Expedited"),
    _text_cell(1, BoundingBox(l=110, t=135, r=240, b=155), "Overnight"),
    _text_cell(2, BoundingBox(l=260, t=110, r=390, b=130), "Ground"),
]
# Token ids of each predicted cell, in column order.
STACKED_GRID = [[0, 1], [2]]


@pytest.fixture
def conv_res(tmp_path: Path) -> ConversionResult:
    pdf_path = tmp_path / "input.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")
    return ConversionResult(
        input=InputDocument(
            path_or_stream=pdf_path, format=InputFormat.PDF, backend=_DummyBackend
        )
    )


class _MatchingPredictor:
    """Stand in for TFPredictor.multi_table_predict with cell matching.

    Like TFPredictor, it copies the tokens, converts each box to a list, and
    builds `text_cell_bboxes` from the copies. `shifted` names a token whose
    box moves a little, so that it no longer matches its source text cell.
    """

    def __init__(self, shifted: int | None = None):
        self.shifted = shifted

    def multi_table_predict(self, page_input, table_bboxes, do_matching=True):
        tokens = copy.deepcopy(page_input["tokens"])
        for token in tokens:
            bbox = token["bbox"]
            token["bbox"] = [bbox["l"], bbox["t"], bbox["r"], bbox["b"]]
        if self.shifted is not None:
            tokens[self.shifted]["bbox"][0] += 1e-6
        return [
            {
                "tf_responses": [
                    self._response(col, [tokens[i] for i in ids])
                    for col, ids in enumerate(STACKED_GRID)
                ],
                "predict_details": {
                    "num_rows": 1,
                    "num_cols": len(STACKED_GRID),
                    "prediction": {"rs_seq": ["fcel"] * len(STACKED_GRID) + ["nl"]},
                },
            }
            for _ in table_bboxes
        ]

    @staticmethod
    def _response(col: int, tokens: list[dict[str, Any]]) -> dict[str, Any]:
        boxes = [token["bbox"] for token in tokens]
        return {
            "bbox": {
                "l": min(box[0] for box in boxes),
                "t": min(box[1] for box in boxes),
                "r": max(box[2] for box in boxes),
                "b": max(box[3] for box in boxes),
                "token": " ".join(token["text"] for token in tokens),
            },
            "text_cell_bboxes": [
                {**dict(zip("ltrb", token["bbox"])), "token": token["text"]}
                for token in tokens
            ],
            "row_span": 1,
            "col_span": 1,
            "start_row_offset_idx": 0,
            "end_row_offset_idx": 1,
            "start_col_offset_idx": col,
            "end_col_offset_idx": col + 1,
            "column_header": False,
            "row_header": False,
            "row_section": False,
        }


def _v1_model(keep_line_breaks: bool, shifted: int | None) -> TableStructureModel:
    model = object.__new__(TableStructureModel)
    model.enabled = True
    model.do_cell_matching = True
    model.keep_cell_line_breaks = keep_line_breaks
    model.scale = 2.0
    model.tm_config = {"predict": {"max_steps": 1024}}
    model.tf_predictor = _MatchingPredictor(shifted)  # type: ignore[assignment]
    return model


@pytest.mark.parametrize(
    ("keep_line_breaks", "shifted", "expected"),
    [
        pytest.param(False, None, "Expedited Overnight", id="off"),
        pytest.param(True, None, "Expedited\nOvernight", id="on"),
        # A token box that does not match falls back to the joined text.
        pytest.param(True, 1, "Expedited Overnight", id="token-not-found"),
    ],
)
def test_v1_predict_tables_line_breaks(
    conv_res, keep_line_breaks: bool, shifted: int | None, expected: str
) -> None:
    model = _v1_model(keep_line_breaks, shifted)
    table = _table_cluster(cells=STACKED_CELLS)
    page = _stage_page(table, model.scale, cells=STACKED_CELLS)

    (prediction,) = model.predict_tables(conv_res, [page])

    texts = [cell.text for cell in prediction.table_map[table.id].table_cells]
    assert texts == [expected, "Ground"]


@pytest.mark.parametrize(
    ("keep_line_breaks", "expected"),
    [(False, "Expedited Overnight"), (True, "Expedited\nOvernight")],
)
def test_v2_predict_tables_line_breaks(
    conv_res, keep_line_breaks: bool, expected: str
) -> None:
    # Boxes of the two cells, normalized to the table box.
    model = _v2_model(
        ["fcel", "fcel", "nl"], [[0.02, 0.04, 0.48, 0.3], [0.52, 0.04, 0.98, 0.3]]
    )
    model.keep_cell_line_breaks = keep_line_breaks
    table = _table_cluster(cells=STACKED_CELLS)
    page = _stage_page(table, model.scale, cells=STACKED_CELLS)

    (prediction,) = model.predict_tables(conv_res, [page])

    texts = [cell.text for cell in prediction.table_map[table.id].table_cells]
    assert texts == [expected, "Ground"]
