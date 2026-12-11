# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Granite table pictures across page breaks and over TableFormer V2 overflow rows.

A compound table that continues on the next page repeats no header row, and its
first row can hold only the end of the previous compound's text. These documents
are built by hand with the cell boxes TableFormer V2 would give.
"""

from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DoclingDocument,
    ProvenanceItem,
    RichTableCell,
    Size,
    TableCell,
    TableData,
    TableItem,
)

from docling.datamodel.base_models import Table
from docling.models.stages.table_structure.granite_table_pictures import (
    _continued_headers,
    _ground_cells,
    attach_table_pictures,
)

_COLUMNS = [(50, 150), (150, 350), (350, 550)]  # "#", "Structure", "IUPAC"


def _box(left: float, top: float, right: float, bottom: float) -> BoundingBox:
    return BoundingBox(
        l=left, t=top, r=right, b=bottom, coord_origin=CoordOrigin.TOPLEFT
    )


def _cell(row: int, col: int, text: str, top: float, bottom: float, header=False):
    left, right = _COLUMNS[col]
    return TableCell(
        text=text,
        bbox=_box(left, top, right, bottom),
        start_row_offset_idx=row,
        end_row_offset_idx=row + 1,
        start_col_offset_idx=col,
        end_col_offset_idx=col + 1,
        column_header=header,
    )


def _add_page(doc: DoclingDocument, page_no: int, rows, *, header: bool) -> None:
    """One table per page; rows are (label, iupac, top, bottom); one drawing per row."""
    doc.add_page(page_no=page_no, size=Size(width=600, height=800))
    cells = []
    first = 0
    if header:
        cells += [
            _cell(0, c, t, 100, 150, header=True)
            for c, t in enumerate(["#", "Structure", "IUPAC"])
        ]
        first = 1
    for i, (label, iupac, top, bottom) in enumerate(rows):
        row = first + i
        cells += [
            _cell(row, 0, label, top, bottom),
            _cell(row, 1, "", top, bottom),
            _cell(row, 2, iupac, top, bottom),
        ]
    top = 100 if header else rows[0][2]
    doc.add_table(
        data=TableData(num_rows=first + len(rows), num_cols=3, table_cells=cells),
        prov=ProvenanceItem(
            page_no=page_no, bbox=_box(50, top, 550, rows[-1][3]), charspan=(0, 0)
        ),
    )
    for label, _, row_top, row_bottom in rows:
        if label:
            doc.add_picture(
                prov=ProvenanceItem(
                    page_no=page_no,
                    bbox=_box(170, row_top + 10, 330, row_bottom - 10),
                    charspan=(0, 0),
                )
            )


def _owners(doc: DoclingDocument) -> list[tuple[int, str]]:
    owners = []
    for table in doc.tables:
        for cell in table.data.table_cells:
            if isinstance(cell, RichTableCell):
                label = table.data.grid[cell.start_row_offset_idx][0].text
                owners.append((table.prov[0].page_no, label))
    return sorted(owners)


def _two_pages(*, second_page_no: int = 2, columns: int = 3) -> DoclingDocument:
    doc = DoclingDocument(name="continued")
    _add_page(doc, 1, [("1-4", "a", 150, 400), ("1-5", "b", 400, 650)], header=True)
    _add_page(
        doc,
        second_page_no,
        [("1-6", "c", 80, 330), ("1-7", "d", 330, 580)],
        header=False,
    )
    if columns != 3:
        table = doc.tables[1]
        table.data.table_cells = [
            c for c in table.data.table_cells if c.start_col_offset_idx < columns
        ]
        table.data.num_cols = columns
    return doc


def test_a_continued_table_takes_the_headers_of_the_previous_page() -> None:
    doc = _two_pages()
    attach_table_pictures(doc)
    assert _owners(doc) == [(1, "1-4"), (1, "1-5"), (2, "1-6"), (2, "1-7")]
    assert all(p.parent != doc.body.get_ref() for p in doc.pictures)


def _one_page(structure_text: str, structure_box) -> DoclingDocument:
    """Two compound rows; the first Structure cell has the given text and box."""
    doc = DoclingDocument(name="one")
    _add_page(doc, 1, [("9-6", "a", 150, 400), ("9-7", "b", 400, 650)], header=True)
    cell = doc.tables[0].data.grid[1][1]
    cell.text = structure_text
    cell.bbox = structure_box
    return doc


def test_a_drawing_with_a_printed_label_joins_its_cell() -> None:
    doc = _one_page("Diastereomer 1", _box(150, 150, 350, 400))
    attach_table_pictures(doc)
    assert _owners(doc) == [(1, "9-6"), (1, "9-7")]
    cell = doc.tables[0].data.grid[1][1]
    texts = [
        ref.resolve(doc).text
        for ref in cell.ref.resolve(doc).children
        if ref.cref.startswith("#/texts/")
    ]
    assert texts == ["Diastereomer 1"]


def test_a_cell_with_a_value_is_no_drawing_cell() -> None:
    doc = _one_page(
        "5-ethynyl-6-fluoro-4-{8-fluoro-2-[(1-yl]methoxy}", _box(150, 150, 350, 400)
    )
    attach_table_pictures(doc)
    assert _owners(doc) == [(1, "9-7")]


def test_a_tight_cell_box_still_holds_the_drawing_of_its_row() -> None:
    """TableFormer V2 boxes hug the content; the row and column bands do not."""
    doc = _one_page("", _box(170, 200, 330, 260))
    attach_table_pictures(doc)
    assert _owners(doc) == [(1, "9-6"), (1, "9-7")]


def test_a_headerless_table_two_pages_later_is_not_a_continuation() -> None:
    doc = _two_pages(second_page_no=3)
    assert _continued_headers(doc, list(doc.tables)) == {}


def test_a_headerless_table_with_other_columns_is_not_a_continuation() -> None:
    doc = _two_pages(columns=2)
    assert _continued_headers(doc, list(doc.tables)) == {}


def test_a_headerless_table_places_its_drawings_by_its_own_columns() -> None:
    """No header row and no table to continue: the column bands place the drawings."""
    doc = _two_pages(second_page_no=3)
    attach_table_pictures(doc)
    assert _owners(doc) == [(1, "1-4"), (1, "1-5"), (3, "1-6"), (3, "1-7")]


def test_header_cells_without_a_box_leave_the_column_bands() -> None:
    """Granite marks a header row that TableFormer V2 gave no cell boxes."""
    doc = _two_pages()
    for cell in doc.tables[0].data.table_cells:
        if cell.column_header:
            cell.bbox = None
    attach_table_pictures(doc)
    assert _owners(doc) == [(1, "1-4"), (1, "1-5"), (2, "1-6"), (2, "1-7")]


def test_a_drawing_across_two_columns_joins_no_cell() -> None:
    """Without header centres the column band still keeps a wide drawing out."""
    doc = _two_pages(second_page_no=3)
    doc.pictures[2].prov[0].bbox = _box(60, 90, 540, 320)
    attach_table_pictures(doc)
    assert (3, "1-6") not in _owners(doc)


class _Model:
    """TableFormer V2 that sees the header and two compound rows, not the overflow row."""

    def predict_table_crop(self, *, table_image, table_cluster, page_no):
        rows = [(100, 150), (150, 400), (400, 650)]
        cells = [
            TableCell(
                text="",
                bbox=_box(left, top, right, bottom),
                start_row_offset_idx=r,
                end_row_offset_idx=r + 1,
                start_col_offset_idx=c,
                end_col_offset_idx=c + 1,
                column_header=r == 0,
            )
            for r, (top, bottom) in enumerate(rows)
            for c, (left, right) in enumerate(_COLUMNS)
        ]
        return Table(
            id=0,
            label=table_cluster.label,
            cluster=table_cluster,
            page_no=page_no,
            num_rows=3,
            num_cols=3,
            table_cells=cells,
            otsl_seq=[],
        )


def _granite_table(overflow: list[str]) -> TableItem:
    """Granite's table: header, one overflow row, two compound rows; no cell boxes."""
    texts = [["#", "Structure", "IUPAC"], overflow, ["1-4", "", "a"], ["1-5", "", "b"]]
    cells = [
        TableCell(
            text=text,
            start_row_offset_idx=r,
            end_row_offset_idx=r + 1,
            start_col_offset_idx=c,
            end_col_offset_idx=c + 1,
            column_header=r == 0,
        )
        for r, row in enumerate(texts)
        for c, text in enumerate(row)
    ]
    doc = DoclingDocument(name="overflow")
    doc.add_page(page_no=1, size=Size(width=600, height=800))
    return doc.add_table(
        data=TableData(num_rows=4, num_cols=3, table_cells=cells),
        prov=ProvenanceItem(page_no=1, bbox=_box(50, 100, 550, 650), charspan=(0, 0)),
    )


def _ground(table: TableItem) -> None:
    from PIL import Image

    _ground_cells(
        table,
        _box(50, 100, 550, 650),
        Image.new("RGB", (600, 800), "white"),
        Size(width=600, height=800),
        _Model(),
    )


def test_an_overflow_row_that_tableformer_misses_gets_no_cell_box() -> None:
    table = _granite_table(["", "", "end of the previous NMR"])
    _ground(table)
    boxed = {
        (c.start_row_offset_idx, c.start_col_offset_idx): c.bbox
        for c in table.data.table_cells
    }
    assert all(boxed[(1, col)] is None for col in range(3))
    assert boxed[(2, 1)] == _box(150, 150, 350, 400)
    assert boxed[(3, 1)] == _box(150, 400, 350, 650)


def test_a_full_extra_row_is_no_overflow_row() -> None:
    table = _granite_table(["1-3", "", "z"])
    _ground(table)
    assert all(c.bbox is None for c in table.data.table_cells)
