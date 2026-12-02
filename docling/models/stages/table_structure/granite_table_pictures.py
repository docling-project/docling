# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Recover pictures in the blank cells of located, headered DocLang tables."""

from collections import defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING

from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    PictureItem,
    RichTableCell,
    Size,
    TableCell,
    TableItem,
)
from PIL import Image

from docling.datamodel.base_models import Cluster
from docling.datamodel.spatial import BoundingBoxSpatialIndex

if TYPE_CHECKING:
    from docling.models.stages.table_structure.table_structure_model_v2 import (
        TableStructureModelV2,
    )


def _empty(cell: TableCell) -> bool:
    return (
        not isinstance(cell, RichTableCell)
        and not cell.text.strip()
        and not (cell.column_header or cell.row_header or cell.row_section)
    )


def _bounds(item: TableItem | PictureItem, doc: DoclingDocument) -> BoundingBox:
    prov = item.prov[0]
    return prov.bbox.to_top_left_origin(doc.pages[prov.page_no].size.height)


def _candidate(table: TableItem, doc: DoclingDocument) -> bool:
    cells = table.data.table_cells
    return (
        len(table.prov) == 1
        and table.parent == doc.body.get_ref()
        and any(c.column_header for c in cells)
        and any(_empty(c) for c in cells)
    )


def _free_picture(pic: PictureItem, doc: DoclingDocument) -> bool:
    return (
        len(pic.prov) == 1
        and pic.parent == doc.body.get_ref()
        and not (pic.captions or pic.footnotes or pic.references)
    )


def _ground_cells(
    table: TableItem,
    bounds: BoundingBox,
    image: Image.Image,
    size: Size,
    model: "TableStructureModelV2",
) -> None:
    cells = table.data.table_cells
    if all(c.bbox is not None for c in cells):
        return
    pixels = bounds.scale_to_size(size, Size(width=image.width, height=image.height))
    left, top, right, bottom = pixels.as_tuple()
    crop = (
        max(0, round(left)),
        max(0, round(top)),
        min(image.width, round(right)),
        min(image.height, round(bottom)),
    )
    if crop[0] >= crop[2] or crop[1] >= crop[3]:
        return
    actual_bounds = BoundingBox.from_tuple(
        crop, origin=bounds.coord_origin
    ).scale_to_size(Size(width=image.width, height=image.height), size)
    prediction = model.predict_table_crop(
        table_image=image.crop(crop),
        table_cluster=Cluster(id=0, label=DocItemLabel.TABLE, bbox=actual_bounds),
        page_no=table.prov[0].page_no,
    )
    if (prediction.num_rows, prediction.num_cols) != (
        table.data.num_rows,
        table.data.num_cols,
    ):
        return

    def span(cell: TableCell) -> tuple[int, int, int, int]:
        return (
            cell.start_row_offset_idx,
            cell.end_row_offset_idx,
            cell.start_col_offset_idx,
            cell.end_col_offset_idx,
        )

    boxes = {span(c): c.bbox for c in prediction.table_cells}
    if boxes.keys() == {span(c) for c in cells}:
        for cell in cells:
            if cell.bbox is None:
                cell.bbox = boxes[span(cell)]


class _PictureCells:
    """Index the candidates once per page. Cell predictions can overlap across columns."""

    def __init__(self, doc: DoclingDocument, tables: list[TableItem]):
        self.table_index = BoundingBoxSpatialIndex()
        self.tables = tables
        self.table_boxes = [_bounds(t, doc) for t in tables]
        self.index = BoundingBoxSpatialIndex()
        self.slots: list[tuple[TableItem, int, BoundingBox, float]] = []
        self.empty: set[int] = set()
        for n, table in enumerate(tables):
            self.table_index.insert(n, self.table_boxes[n])
            if not _candidate(table, doc) or any(
                c.col_span != 1 or c.row_span != 1 or c.bbox is None
                for c in table.data.table_cells
            ):
                continue
            height = doc.pages[table.prov[0].page_no].size.height
            headers: dict[int, list[float]] = defaultdict(list)
            for cell in table.data.table_cells:
                if cell.column_header and cell.col_span == 1 and cell.bbox is not None:
                    headers[cell.start_col_offset_idx].append(
                        (cell.bbox.l + cell.bbox.r) / 2
                    )
            if len(headers) != table.data.num_cols or any(
                len(xs) != 1 or not 0 <= col < table.data.num_cols
                for col, xs in headers.items()
            ):
                continue
            for idx, cell in enumerate(table.data.table_cells):
                if cell.column_header or cell.bbox is None:
                    continue
                slot = len(self.slots)
                box = cell.bbox.to_top_left_origin(height)
                self.index.insert(slot, box)
                self.slots.append(
                    (table, idx, box, headers[cell.start_col_offset_idx][0])
                )
                if _empty(cell):
                    self.empty.add(slot)

    def containing_tables(self, picture: BoundingBox) -> list[int]:
        return [
            n
            for n in self.table_index.intersection(picture)
            if picture.intersection_over_self(self.table_boxes[n]) >= 0.8
        ]

    def match(self, picture: BoundingBox) -> int | None:
        containing = self.containing_tables(picture)
        if len(containing) != 1:
            return None
        matches = []
        for slot in self.index.intersection(picture):
            table, _, cell_box, header_x = self.slots[slot]
            if (
                table is self.tables[containing[0]]
                and picture.l <= header_x <= picture.r
                and picture.intersection_over_self(cell_box) >= 0.8
            ):
                matches.append(slot)
        if len(matches) == 1 and matches[0] in self.empty:
            return matches[0]
        return None


def prepare_table_pictures(
    doc: DoclingDocument,
    image: Image.Image,
    model: "TableStructureModelV2",
    predict_layout: Callable[[], DoclingDocument],
) -> None:
    located = [t for t in doc.tables if len(t.prov) == 1]
    tables = [t for t in located if _candidate(t, doc)]
    if not tables:
        return
    for table in tables:
        _ground_cells(
            table,
            _bounds(table, doc),
            image,
            doc.pages[table.prov[0].page_no].size,
            model,
        )

    cells = _PictureCells(doc, located)
    present = [_bounds(p, doc) for p in doc.pictures if len(p.prov) == 1]
    assigned = {
        cells.match(_bounds(p, doc)) for p in doc.pictures if _free_picture(p, doc)
    }
    blank_count = sum(_empty(c) for t in tables for c in t.data.table_cells)
    if len(cells.empty) == blank_count and cells.empty.issubset(assigned):
        return
    layout = predict_layout()
    target_refs = {t.self_ref for t in tables}
    picture_index = BoundingBoxSpatialIndex()
    for i, existing in enumerate(present):
        picture_index.insert(i, existing)
    for pic in layout.pictures:
        if not _free_picture(pic, layout):
            continue
        box = _bounds(pic, layout)
        if any(
            located[n].self_ref in target_refs for n in cells.containing_tables(box)
        ) and not any(
            box.intersection_over_union(present[n]) >= 0.5
            for n in picture_index.intersection(box)
        ):
            doc.add_node_items(node_items=[pic], doc=layout)
            picture_index.insert(len(present), box)
            present.append(box)


def attach_table_pictures(doc: DoclingDocument) -> None:
    """Assign final document references after the page documents have been joined."""
    tables_by_page: dict[int, list[TableItem]] = defaultdict(list)
    for table in doc.tables:
        if len(table.prov) == 1:
            tables_by_page[table.prov[0].page_no].append(table)
    indices = {n: _PictureCells(doc, tables) for n, tables in tables_by_page.items()}
    moved = set()
    for pic in doc.pictures:
        if not _free_picture(pic, doc):
            continue
        index = indices.get(pic.prov[0].page_no)
        if index is None or (slot := index.match(_bounds(pic, doc))) is None:
            continue
        table, i, _, _ = index.slots[slot]
        cell = table.data.table_cells[i]
        if isinstance(cell, RichTableCell):
            group = cell.ref.resolve(doc)
        else:
            group = doc.add_group(
                parent=table,
                name=f"rich_cell_group_{table.self_ref.rsplit('/', 1)[-1]}_{cell.start_col_offset_idx}_{cell.start_row_offset_idx}",
            )
            table.data.table_cells[i] = RichTableCell(
                **cell.model_dump(), ref=group.get_ref()
            )
        pic.parent = group.get_ref()
        group.children.append(pic.get_ref())
        moved.add(pic.self_ref)
    if moved:
        doc.body.children = [ref for ref in doc.body.children if ref.cref not in moved]
