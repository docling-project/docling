# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Recover pictures in the blank cells of located DocLang tables."""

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


def _caption(cell: TableCell) -> bool:
    """A short label printed with a drawing, such as "Diastereomer 1"."""
    text = cell.text.strip()
    return (
        not isinstance(cell, RichTableCell)
        and not (cell.column_header or cell.row_header or cell.row_section)
        and 0 < len(text) <= 40
        and len(text.split()) <= 4
        and any(ch.isalpha() for ch in text)
    )


def _cell_regions(table: TableItem, height: float) -> dict[int, BoundingBox]:
    """Each boxed cell's region: its row band by its column band.

    TableFormer V2 boxes are tight around a cell's content, so a drawing that
    fills its cell can stick out of the box. The row band spans every box of
    the row and the column band every box of the column.
    """
    rows: dict[int, list[BoundingBox]] = defaultdict(list)
    cols: dict[int, list[BoundingBox]] = defaultdict(list)
    boxes: dict[int, BoundingBox] = {}
    for idx, cell in enumerate(table.data.table_cells):
        if cell.bbox is None:
            continue
        box = cell.bbox.to_top_left_origin(height)
        boxes[idx] = box
        rows[cell.start_row_offset_idx].append(box)
        cols[cell.start_col_offset_idx].append(box)
    regions = {}
    for idx, box in boxes.items():
        cell = table.data.table_cells[idx]
        row, col = rows[cell.start_row_offset_idx], cols[cell.start_col_offset_idx]
        regions[idx] = BoundingBox(
            l=min(b.l for b in col),
            t=min(b.t for b in row),
            r=max(b.r for b in col),
            b=max(b.b for b in row),
            coord_origin=box.coord_origin,
        )
    return regions


def _bounds(item: TableItem | PictureItem, doc: DoclingDocument) -> BoundingBox:
    prov = item.prov[0]
    return prov.bbox.to_top_left_origin(doc.pages[prov.page_no].size.height)


def _candidate(table: TableItem, doc: DoclingDocument) -> bool:
    """A located table with a blank cell. Its column headers may be on an earlier page."""
    return (
        len(table.prov) == 1
        and table.parent == doc.body.get_ref()
        and any(_empty(c) for c in table.data.table_cells)
    )


def _header_centres(table: TableItem) -> list[float] | None:
    """The x centre of each column's single header cell, or None."""
    headers: dict[int, list[float]] = defaultdict(list)
    for cell in table.data.table_cells:
        if cell.column_header and cell.col_span == 1 and cell.bbox is not None:
            headers[cell.start_col_offset_idx].append((cell.bbox.l + cell.bbox.r) / 2)
    if len(headers) != table.data.num_cols or any(
        len(xs) != 1 or not 0 <= col < table.data.num_cols
        for col, xs in headers.items()
    ):
        return None
    return [headers[col][0] for col in range(table.data.num_cols)]


def _band_centres(table: TableItem) -> list[float] | None:
    """The x centre of each column's band of boxed body cells, or None.

    Granite often marks a header row whose cells TableFormer V2 gives no box, and
    a table without a header row has no header centres at all. The column's own
    cells then place it: the band spans every boxed body cell of the column.
    """
    bands: dict[int, list[BoundingBox]] = defaultdict(list)
    for cell in table.data.table_cells:
        if (
            cell.bbox is not None
            and not cell.column_header
            and not isinstance(cell, RichTableCell)
        ):
            bands[cell.start_col_offset_idx].append(cell.bbox)
    if any(not bands[col] for col in range(table.data.num_cols)):
        return None
    return [
        (min(b.l for b in bands[col]) + max(b.r for b in bands[col])) / 2
        for col in range(table.data.num_cols)
    ]


def _fits_columns(table: TableItem, centres: list[float]) -> bool:
    """Each inherited header centre lies inside the cells of its own column here."""
    for col, x in enumerate(centres):
        boxes = [
            c.bbox
            for c in table.data.table_cells
            if c.start_col_offset_idx == col and c.bbox is not None
        ]
        if not boxes or not min(b.l for b in boxes) <= x <= max(b.r for b in boxes):
            return False
    return True


def _continued_headers(
    doc: DoclingDocument, tables: list[TableItem]
) -> dict[str, list[float]]:
    """Header centres for tables that continue a table from the previous page.

    A table that a page break splits often repeats no header row. Such a table
    takes the column header positions of the table it continues: the last table on
    the previous page, with the same number of columns. Chains of pages continue.
    """
    inherited: dict[str, list[float]] = {}
    previous: tuple[int, int, list[float]] | None = None
    first_on_page: set[str] = set()
    seen_pages: set[int] = set()
    ordered = sorted(tables, key=lambda t: (t.prov[0].page_no, _bounds(t, doc).t))
    for table in ordered:
        page_no = table.prov[0].page_no
        if page_no not in seen_pages:
            seen_pages.add(page_no)
            first_on_page.add(table.self_ref)
    for table in ordered:
        page_no = table.prov[0].page_no
        own = _header_centres(table)
        if own is not None:
            previous = (page_no, table.data.num_cols, own)
            continue
        if (
            previous is not None
            and table.self_ref in first_on_page
            and previous[0] == page_no - 1
            and previous[1] == table.data.num_cols
            and not any(c.column_header for c in table.data.table_cells)
            and _fits_columns(table, previous[2])
        ):
            inherited[table.self_ref] = previous[2]
            previous = (page_no, table.data.num_cols, previous[2])
        else:
            previous = None
    return inherited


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
    if prediction.num_cols != table.data.num_cols:
        return
    rows = _row_map(table, prediction.num_rows)
    if rows is None:
        return

    def span(cell: TableCell, row: int) -> tuple[int, int, int, int]:
        return (
            row,
            row + cell.row_span,
            cell.start_col_offset_idx,
            cell.end_col_offset_idx,
        )

    boxes = {span(c, c.start_row_offset_idx): c.bbox for c in prediction.table_cells}
    mapped = [
        (cell, span(cell, rows[cell.start_row_offset_idx]))
        for cell in cells
        if cell.start_row_offset_idx in rows
    ]
    if boxes.keys() == {key for _, key in mapped}:
        for cell, key in mapped:
            if cell.bbox is None:
                cell.bbox = boxes[key]


def _row_map(table: TableItem, predicted_rows: int) -> dict[int, int] | None:
    """Map Granite's rows onto TableFormer V2's rows, or None.

    The grids agree, or TableFormer V2 misses overflow rows: the first body rows,
    each with text in at most one cell, which hold the end of a row from the
    previous page. Those rows get no cell box, so no picture can land in them.
    """
    extra = table.data.num_rows - predicted_rows
    if extra == 0:
        return {row: row for row in range(table.data.num_rows)}
    if extra < 0:
        return None
    header_rows = {
        c.start_row_offset_idx for c in table.data.table_cells if c.column_header
    }
    body = [row for row in range(table.data.num_rows) if row not in header_rows]
    dropped = set(body[:extra])
    if len(dropped) != extra or header_rows != set(range(len(header_rows))):
        return None
    for row in dropped:
        cells = [c for c in table.data.table_cells if c.start_row_offset_idx == row]
        if (
            any(c.row_span != 1 for c in cells)
            or sum(bool(c.text.strip()) for c in cells) > 1
        ):
            return None
    kept = [row for row in range(table.data.num_rows) if row not in dropped]
    return {row: index for index, row in enumerate(kept)}


class _PictureCells:
    """Index the candidates once per page. Cell predictions can overlap across columns."""

    def __init__(
        self,
        doc: DoclingDocument,
        tables: list[TableItem],
        inherited: dict[str, list[float]] | None = None,
    ):
        self.table_index = BoundingBoxSpatialIndex()
        self.tables = tables
        self.table_boxes = [_bounds(t, doc) for t in tables]
        self.index = BoundingBoxSpatialIndex()
        self.slots: list[tuple[TableItem, int, BoundingBox, float]] = []
        self.empty: set[int] = set()
        for n, table in enumerate(tables):
            self.table_index.insert(n, self.table_boxes[n])
            if (
                not _candidate(table, doc)
                or any(
                    c.col_span != 1 or c.row_span != 1 for c in table.data.table_cells
                )
                or not any(c.bbox is not None for c in table.data.table_cells)
            ):
                continue
            height = doc.pages[table.prov[0].page_no].size.height
            centres = (
                _header_centres(table)
                or (inherited or {}).get(table.self_ref)
                or _band_centres(table)
            )
            if centres is None:
                continue
            regions = _cell_regions(table, height)
            for idx, cell in enumerate(table.data.table_cells):
                if cell.column_header or idx not in regions:
                    continue
                slot = len(self.slots)
                box = regions[idx]
                self.index.insert(slot, box)
                self.slots.append((table, idx, box, centres[cell.start_col_offset_idx]))
                if _empty(cell) or _caption(cell):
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
    inherited = _continued_headers(
        doc, [t for tables in tables_by_page.values() for t in tables]
    )
    indices = {
        n: _PictureCells(doc, tables, inherited) for n, tables in tables_by_page.items()
    }
    moved = set()
    for pic in doc.pictures:
        if not _free_picture(pic, doc):
            continue
        index = indices.get(pic.prov[0].page_no)
        if index is None or (slot := index.match(_bounds(pic, doc))) is None:
            continue
        table, i, _, _ = index.slots[slot]
        cell = table.data.table_cells[i]
        caption = None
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
            caption = cell.text.strip() or None
        pic.parent = group.get_ref()
        group.children.append(pic.get_ref())
        if caption is not None:
            # The cell's printed label stays in the cell, after its drawing.
            doc.add_text(label=DocItemLabel.TEXT, text=caption, parent=group)
        moved.add(pic.self_ref)
    if moved:
        doc.body.children = [ref for ref in doc.body.children if ref.cref not in moved]
