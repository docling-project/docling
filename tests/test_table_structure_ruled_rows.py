# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from io import BytesIO
from unittest.mock import Mock

import pytest
from docling_core.types.doc import BoundingBox, DocItemLabel, Size, TableCell
from docling_core.types.doc.page import BoundingRectangle, TextCell
from PIL import Image

from docling.backend.pdf_backend import PdfPageBackend
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import Cluster, InputFormat, LayoutPrediction, Page
from docling.datamodel.document import ConversionResult, InputDocument, _DummyBackend
from docling.datamodel.pipeline_options import TableFormerMode, TableStructureOptions
from docling.models.stages.table_structure.ruled_rows import repair_split_final_row
from docling.models.stages.table_structure.table_structure_model import (
    TableStructureModel,
)


def _cell(row: int, col: int, text: str, left: float, top: float) -> TableCell:
    return TableCell(
        bbox=BoundingBox(l=left, t=top, r=left + 30, b=top + 8),
        start_row_offset_idx=row,
        end_row_offset_idx=row + 1,
        start_col_offset_idx=col,
        end_col_offset_idx=col + 1,
        text=text,
        row_header=col == 0 and row != 2,
    )


def _table() -> tuple[list[TableCell], list[str]]:
    cells = [
        _cell(0, 0, "Opening", 2, 6),
        _cell(0, 1, "期初", 52, 6),
        _cell(0, 2, "12,400", 106, 6),
        _cell(0, 3, "10", 156, 6),
        _cell(1, 0, "Closing", 2, 23),
        _cell(1, 1, "於2025年", 52, 23),
        _cell(2, 0, "12月31日", 53, 37),
        _cell(2, 2, "10,500", 106, 37),
        _cell(2, 3, "8", 156, 37),
    ]
    tags = "rhed fcel fcel fcel nl rhed fcel ecel ecel nl ecel fcel fcel fcel nl"
    return cells, tags.split()


def _segmented_rule(y: float) -> list[BoundingBox]:
    return [BoundingBox(l=x, t=y, r=x + 50, b=y) for x in range(0, 200, 50)]


def test_complete_rows_do_not_request_page_rules() -> None:
    cells, tags = _table()
    tags[5:10] = "rhed fcel fcel fcel nl".split()

    def get_rules() -> list[BoundingBox]:
        pytest.fail("TableFormer already predicted a complete row")

    assert (
        repair_split_final_row(
            cells=cells,
            tags=tags,
            num_rows=3,
            num_cols=4,
            get_rules=get_rules,
            table_box=BoundingBox(l=0, t=0, r=200, b=49),
        )
        is None
    )


def test_wrapped_final_row_preserves_labels_amounts_and_boxes() -> None:
    cells, tags = _table()
    result = repair_split_final_row(
        cells=cells,
        tags=tags,
        num_rows=3,
        num_cols=4,
        get_rules=lambda: [*_segmented_rule(18), *_segmented_rule(48)],
        table_box=BoundingBox(l=0, t=0, r=200, b=49),
    )

    assert result is not None
    merged, new_tags = result
    assert new_tags == "rhed fcel fcel fcel nl rhed fcel fcel fcel nl".split()
    assert merged[:5] == cells[:5]
    assert [
        (cell.start_row_offset_idx, cell.start_col_offset_idx) for cell in merged[4:]
    ] == [(1, 0), (1, 1), (1, 2), (1, 3)]
    assert [cell.text for cell in merged[4:]] == [
        "Closing",
        "於2025年12月31日",
        "10,500",
        "8",
    ]
    assert merged[5].bbox == BoundingBox(l=52, t=23, r=83, b=45)
    assert [cell.bbox for cell in merged[6:]] == [cell.bbox for cell in cells[7:]]
    assert cells[6].start_row_offset_idx == 2


@pytest.mark.parametrize("cached_geometry", [False, True])
def test_fast_table_stage_repairs_a_row_with_or_without_cached_rules(
    cached_geometry: bool,
) -> None:
    cells, tags = _table()
    table = Cluster(
        id=0,
        label=DocItemLabel.TABLE,
        bbox=BoundingBox(l=0, t=0, r=200, b=49),
        cells=[
            TextCell(
                index=index,
                rect=BoundingRectangle.from_bounding_box(cell.bbox),
                text=cell.text,
                orig=cell.text,
                from_ocr=False,
            )
            for index, cell in enumerate(cells)
            if cell.bbox is not None
        ],
    )
    rules = [*_segmented_rule(18), *_segmented_rule(48)]
    backend = Mock(spec=PdfPageBackend)
    backend.is_valid.return_value = True
    backend.get_shape_lines.return_value = rules
    page = Page(page_no=1, size=Size(width=200, height=50))
    page._backend = backend
    page.predictions.layout = LayoutPrediction(clusters=[table])
    page._image_cache[2.0] = Image.new("RGB", (400, 100), "white")
    if cached_geometry:
        page._shape_lines = rules

    result = ConversionResult(
        input=InputDocument(
            path_or_stream=BytesIO(b"%PDF-1.4"),
            filename="ruled.pdf",
            format=InputFormat.PDF,
            backend=_DummyBackend,
        )
    )
    model = TableStructureModel(
        enabled=False,
        artifacts_path=None,
        options=TableStructureOptions(mode=TableFormerMode.FAST),
        accelerator_options=AcceleratorOptions(),
    )
    model.scale = 2.0
    model.tm_config = {"predict": {"max_steps": 1024}}
    model.tf_predictor = Mock()
    model.tf_predictor.multi_table_predict.return_value = [
        {
            "tf_responses": [
                cell.model_copy(update={"bbox": cell.bbox.scaled(2.0)}).model_dump()
                for cell in cells
                if cell.bbox is not None
            ],
            "predict_details": {
                "num_rows": 3,
                "num_cols": 4,
                "prediction": {"rs_seq": tags},
            },
        }
    ]

    (prediction,) = model.predict_tables(result, [page])

    predicted = prediction.table_map[table.id]
    assert (predicted.num_rows, predicted.num_cols) == (2, 4)
    assert [
        (cell.start_col_offset_idx, cell.text)
        for cell in predicted.table_cells
        if cell.start_row_offset_idx == 1
    ] == [(0, "Closing"), (1, "於2025年12月31日"), (2, "10,500"), (3, "8")]
    if cached_geometry:
        backend.get_shape_lines.assert_not_called()
    else:
        backend.get_shape_lines.assert_called_once_with(horizontal=True, vertical=False)


@pytest.mark.parametrize(
    "geometry", ["divider", "wide_rules", "unruled", "different_label"]
)
def test_incomplete_evidence_leaves_rows_alone(geometry: str) -> None:
    cells, tags = _table()
    rules = [*_segmented_rule(18), *_segmented_rule(48)]
    if geometry == "divider":
        rules.extend(_segmented_rule(34))
    elif geometry == "wide_rules":
        rules = [BoundingBox(l=0, t=y, r=200, b=y) for y in (18, 48)]
    elif geometry == "unruled":
        rules = []
    else:
        cells[6] = _cell(2, 0, "Adjustments", 2, 37)

    assert (
        repair_split_final_row(
            cells=cells,
            tags=tags,
            num_rows=3,
            num_cols=4,
            get_rules=lambda: rules,
            table_box=BoundingBox(l=0, t=0, r=200, b=49),
        )
        is None
    )
