# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for the merged cells of Pages, Numbers and Keynote tables.

Test Data Attribution
---------------------
``numbers_merged_cells.numbers`` and ``numbers_merged_cells_region_map.numbers``
are ``test-9.numbers`` and ``issue-18.numbers`` from the numbers-parser test
corpus, licensed under the MIT License (Copyright 2021 Jon Connell), and
``numbers_cell_pictures_styled.numbers`` is its ``test-styles.numbers``. Between
them they store their merges in each form a 2013+ document uses: as two cell
references, in a region map, and as a colon tract. The text of a merged cell in
the first two names the range it covers, such as ``XXX_4_2__4_5`` or ``B3:D3``.

See https://github.com/masaccio/numbers-parser (``tests/data``).

The other fixtures come from the Apache Tika test corpus, licensed under the
Apache License 2.0. No public Pages or Keynote document with a merged cell was
found. The three apps share their table archives, so :func:`_with_table_of` puts
the tables of a Numbers document, byte for byte, where the Pages and the Keynote
fixture hold a table of their own.

``numbers_iwork09.numbers`` pins how iWork '09 writes a cell merged across
columns. No document with a cell merged across rows was found, so
``sf:row-span`` is taken from libetonyek, the iWork import filter of LibreOffice.
"""

import zipfile
from pathlib import Path

import defusedxml.ElementTree as ET
import pytest
from docling_core.types.doc import TableItem

from docling.backend.iwork.archives import (
    RICH_TEXT_STORAGE,
    TST_DATA_LIST,
    TST_TABLE_MODEL,
    TST_TABULAR_INFO,
    TST_TEXT_REF,
    TST_TILE,
)
from docling.backend.iwork.iwa import IWAObject, iter_objects
from docling.backend.iwork.legacy import (
    SF_ATTR_COL_SPAN,
    SF_ATTR_NUMCOLS,
    SF_ATTR_ROW_SPAN,
    SF_DATASOURCE,
    SF_GRID,
    SPANNED_CELL,
)
from docling.backend.iwork.merges import TST_MERGE_REGION_MAP, Merge, merge_spans
from docling.document_converter import DocumentConverter

NUMBERS = Path("./tests/data/numbers/sources")
NUMBERS_2013 = NUMBERS / "numbers_2013.numbers"
NUMBERS_IWORK09 = NUMBERS / "numbers_iwork09.numbers"
CELL_REFERENCES = NUMBERS / "numbers_merged_cells.numbers"
REGION_MAP = NUMBERS / "numbers_merged_cells_region_map.numbers"
COLON_TRACTS = NUMBERS / "numbers_cell_pictures_styled.numbers"

PAGES_2013 = Path("./tests/data/pages/sources/pages_2013.pages")
PAGES_IWORK09 = Path("./tests/data/pages/sources/pages_iwork09.pages")
KEYNOTE_2013 = Path("./tests/data/keynote/sources/keynote_2013.key")
KEYNOTE_IWORK09 = Path("./tests/data/keynote/sources/keynote_iwork09.key")

TABLE_ARCHIVES = {
    TST_TABLE_MODEL,
    TST_TILE,
    TST_DATA_LIST,
    TST_MERGE_REGION_MAP,
    TST_TEXT_REF,
    RICH_TEXT_STORAGE,
}

Spans = dict[tuple[int, int], tuple[int, int, str]]

CELL_REFERENCE_SPANS: list[Spans] = [
    {
        (1, 0): (1, 2, "XXX_1_1__1_2"),
        (3, 2): (1, 3, "XXX_3_3__3_5"),
        (4, 1): (1, 4, "XXX_4_2__4_5"),
        (5, 1): (3, 1, "XXX_5_2__XXX_7_2"),
        (6, 3): (2, 2, "XXX_6_4__XXX_7_5"),
    },
    {
        (0, 0): (1, 2, "XXX_1_1__1_2"),
        (3, 1): (2, 2, "XXX_4_2__XXX_5_3"),
    },
]

REGION_MAP_SPANS: list[Spans] = [{(2, 1): (1, 3, "B3:D3")}]


def _tables(source: Path) -> list[TableItem]:
    return DocumentConverter().convert(source).document.tables


def _spans(table: TableItem) -> Spans:
    return {
        (cell.start_row_offset_idx, cell.start_col_offset_idx): (
            cell.end_row_offset_idx - cell.start_row_offset_idx,
            cell.end_col_offset_idx - cell.start_col_offset_idx,
            cell.text,
        )
        for cell in table.data.table_cells
        if cell.row_span > 1 or cell.col_span > 1
    }


def _texts(table: TableItem) -> dict[tuple[int, int], str]:
    return {
        (cell.start_row_offset_idx, cell.start_col_offset_idx): cell.text
        for cell in table.data.table_cells
        if cell.text
    }


@pytest.mark.parametrize(
    ("source", "expected"),
    [(CELL_REFERENCES, CELL_REFERENCE_SPANS), (REGION_MAP, REGION_MAP_SPANS)],
    ids=["cell references", "region map"],
)
def test_a_merged_cell_covers_the_range_its_text_names(
    source: Path, expected: list[Spans]
):
    assert [_spans(table) for table in _tables(source)] == expected


def test_merges_stored_as_colon_tracts_are_read():
    """A colon tract leaves out the end of a range of one row or column, which the
    merges here that are one column wide show."""
    sizes = [
        {anchor: (rows, cols) for anchor, (rows, cols, _) in _spans(table).items()}
        for table in _tables(COLON_TRACTS)
    ]

    assert [table for table in sizes if table] == [
        {(1, 6): (3, 1)},
        {(1, 6): (5, 1), (3, 3): (2, 2), (9, 5): (4, 3), (13, 2): (2, 3)},
    ]


@pytest.mark.parametrize(
    "source", [NUMBERS_2013, NUMBERS_IWORK09], ids=["iwa", "iwork09"]
)
def test_a_merged_cell_that_holds_nothing_still_shapes_the_grid(source: Path):
    register = _tables(source)[1]

    assert _spans(register) == {(0, 0): (1, 2, "")}
    assert register.data.grid[0][1].col_span == 2


def _varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _iwa(objects: list[IWAObject]) -> bytes:
    """Write objects out as an ``.iwa`` member, in Snappy literals of 60 bytes."""
    stream = b""
    for obj in objects:
        message = b"\x08" + _varint(obj.message_type)
        message += b"\x18" + _varint(len(obj.payload))
        info = b"\x08" + _varint(obj.identifier)
        info += b"\x12" + _varint(len(message)) + message
        stream += _varint(len(info)) + info + obj.payload

    member = b""
    for start in range(0, len(stream), 60_000):
        chunk = stream[start : start + 60_000]
        block = _varint(len(chunk))
        for at in range(0, len(chunk), 60):
            literal = chunk[at : at + 60]
            block += bytes([(len(literal) - 1) << 2]) + literal
        member += b"\x00" + len(block).to_bytes(3, "little") + block
    return member


def _archived(path: Path) -> list[IWAObject]:
    with zipfile.ZipFile(path) as archive:
        return [
            obj
            for name in archive.namelist()
            if name.endswith(".iwa")
            for obj in iter_objects(archive.read(name))
        ]


def _with_table_of(donor: Path, host: Path, target: Path) -> Path:
    """Replace the one table of a document with the first table of another.

    The frame of the table in ``host`` keeps its identifier and takes the payload
    of the frame in ``donor``. Everything that payload leads to is copied as it
    is, in a member that is read after the others.
    """
    table = [obj for obj in _archived(donor) if obj.message_type in TABLE_ARCHIVES]
    drawn = [obj for obj in _archived(donor) if obj.message_type == TST_TABULAR_INFO]
    (frame,) = (obj for obj in _archived(host) if obj.message_type == TST_TABULAR_INFO)
    assert not {obj.identifier for obj in table} & {
        obj.identifier for obj in _archived(host)
    }

    with zipfile.ZipFile(host) as source, zipfile.ZipFile(target, "w") as out:
        for info in source.infolist():
            out.writestr(info.filename, source.read(info))
        out.writestr(
            "Index/Table.iwa", _iwa([*table, frame._replace(payload=drawn[0].payload)])
        )
    return target


@pytest.mark.parametrize("host", [PAGES_2013, KEYNOTE_2013], ids=["pages", "keynote"])
@pytest.mark.parametrize(
    ("donor", "expected"),
    [(CELL_REFERENCES, CELL_REFERENCE_SPANS[0]), (REGION_MAP, REGION_MAP_SPANS[0])],
    ids=["cell references", "region map"],
)
def test_pages_and_keynote_read_the_merges_of_the_shared_table(
    tmp_path: Path, host: Path, donor: Path, expected: Spans
):
    built = _with_table_of(donor, host, tmp_path / host.name)
    (table,) = _tables(built)

    assert _spans(table) == expected
    assert _texts(table) == next(
        texts
        for texts in map(_texts, _tables(donor))
        if next(iter(expected.values()))[2] in texts.values()
    )


def _with_legacy_merge(source: Path, target: Path) -> Path:
    """Merge rows 2 and 3 of columns 1 and 2 in the first table of a document.

    Every table used here stores all of its cells, so the cells sit in row-major
    order. The covered ones become the placeholders iWork '09 leaves behind.
    """
    with zipfile.ZipFile(source) as archive, zipfile.ZipFile(target, "w") as out:
        for info in archive.infolist():
            data = archive.read(info)
            if info.filename in ("index.xml", "index.apxl"):
                root = ET.fromstring(data)
                grid = next(root.iter(SF_GRID))
                cells = list(next(grid.iter(SF_DATASOURCE)))
                width = int(grid.get(SF_ATTR_NUMCOLS, "0"))
                cells[width].set(SF_ATTR_ROW_SPAN, "2")
                cells[width].set(SF_ATTR_COL_SPAN, "2")
                for covered in (width + 1, 2 * width, 2 * width + 1):
                    cells[covered].tag = SPANNED_CELL
                    for child in list(cells[covered]):
                        cells[covered].remove(child)
                data = ET.tostring(root)
            out.writestr(info.filename, data)
    return target


@pytest.mark.parametrize(
    "source",
    [PAGES_IWORK09, KEYNOTE_IWORK09, NUMBERS_IWORK09],
    ids=["pages", "keynote", "numbers"],
)
def test_iwork09_cells_merge_across_rows_and_columns(tmp_path: Path, source: Path):
    """The cells around a merge stay where they were, which shows that a placeholder
    takes up one place and the merged cell does not move what follows it."""
    before = _texts(_tables(source)[0])
    table = _tables(_with_legacy_merge(source, tmp_path / source.name))[0]

    assert _spans(table) == {(1, 0): (2, 2, before[1, 0])}
    assert _texts(table) == {
        place: text
        for place, text in before.items()
        if place not in {(1, 1), (2, 0), (2, 1)}
    }


def test_declared_merges_are_held_to_the_table():
    """A small document can declare merges far larger than its table, or one over the
    whole table for every cell. Filling the grid must not cost more than the table."""
    assert merge_spans([Merge(1, 1, 10**9, 10**9)], 3, 3) == {(1, 1): (2, 2)}
    assert merge_spans([Merge(3, 0, 2, 2), Merge(0, -1, 2, 2)], 3, 3) == {}

    spans = merge_spans(
        (Merge(row, col, 100, 100) for row in range(100) for col in range(100)),
        100,
        100,
    )
    assert sum(rows * cols for rows, cols in spans.values()) <= 100 * 100
