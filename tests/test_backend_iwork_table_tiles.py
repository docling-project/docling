# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for the iWork tables that are stored in more than one tile.

Test Data Attribution
---------------------
``numbers_tall_table.numbers`` is ``test-3.numbers`` from the numbers-parser
test corpus, licensed under the MIT License (Copyright 2021 Jon Connell). It is
Numbers output with a table of 600 rows, which Numbers stores in three tiles.

See https://github.com/masaccio/numbers-parser (``tests/data``).
"""

import zipfile
from pathlib import Path

import pytest

from docling.backend.iwork.archives import (
    STORE_TILES_FIELD,
    TST_TABLE_MODEL,
    TST_TILE,
    iwa_placements,
    iwa_table,
)
from docling.backend.iwork.iwa import IWAObject, iter_objects
from docling.backend.iwork_backend import IWorkNumbersDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument

NUMBERS_TALL_TABLE = Path("./tests/data/numbers/sources/numbers_tall_table.numbers")

_TALL_TABLE_ROWS = [f"ROW{number}" for number in range(1, 601)]


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        low, value = value & 0x7F, value >> 7
        out.append(low | 0x80 if value else low)
        if not value:
            return bytes(out)


def _field(number: int, value: int | bytes) -> bytes:
    """Encode one protobuf field, as a varint or as length-delimited bytes."""
    if isinstance(value, int):
        return _varint(number << 3) + _varint(value)
    return _varint(number << 3 | 2) + _varint(len(value)) + value


def test_a_table_taller_than_one_tile_keeps_every_row():
    """Each tile numbers its rows from zero. If a tile's index is read as its first
    row, the tiles land on top of each other and only the last write to a position
    survives, so everything past the first tile is lost.
    """
    in_doc = InputDocument(
        path_or_stream=NUMBERS_TALL_TABLE,
        format=InputFormat.IWORK_NUMBERS,
        backend=IWorkNumbersDocumentBackend,
    )
    backend = in_doc._backend
    assert isinstance(backend, IWorkNumbersDocumentBackend)
    table = backend.convert().tables[0]

    assert [row[0].text for row in table.data.grid] == _TALL_TABLE_ROWS


def test_the_table_reader_of_pages_and_keynote_keeps_every_row():
    """Pages and Keynote read their tables through ``iwa_table``, not the Numbers
    reader, and it takes the position of a cell from the same tile walk.
    """
    with zipfile.ZipFile(NUMBERS_TALL_TABLE) as archive:
        objects = {
            obj.identifier: obj
            for info in archive.infolist()
            if info.filename.endswith(".iwa")
            for obj in iter_objects(archive.read(info))
        }
    tables = [
        iwa_table(model, objects)
        for model in objects.values()
        if model.message_type == TST_TABLE_MODEL
    ]
    tall = next(table for table in tables if table and table.num_rows > 1)

    assert [row[0].text for row in tall.grid] == _TALL_TABLE_ROWS


def _tile_with_rows(*row_indices: int) -> bytes:
    """A ``TST.Tile`` that stores one cell in each of the rows named."""
    return b"".join(
        _field(
            5,
            _field(1, index)
            + _field(6, bytes(16))
            + _field(7, (0).to_bytes(2, "little")),
        )
        for index in row_indices
    )


def _tile_entry(index: int, identifier: int) -> bytes:
    return _field(1, _field(1, index) + _field(2, _field(1, identifier)))


@pytest.mark.parametrize(
    ("tile_size", "second_tile_starts_at"),
    [(None, 256), (4, 4)],
    ids=["size not stated", "size stated"],
)
def test_a_tile_starts_at_its_index_times_the_tile_size(
    tile_size: int | None, second_tile_starts_at: int
):
    """A tile leaves out a row that stores nothing, as the first one here does. So
    the rows of the tiles before a tile do not say where it starts. Its index does.
    """
    declared = b"" if tile_size is None else _field(2, tile_size)
    store: dict[int, list[int | bytes]] = {
        STORE_TILES_FIELD: [_tile_entry(0, 1) + _tile_entry(1, 2) + declared]
    }
    objects = {
        1: IWAObject(1, TST_TILE, _tile_with_rows(0, 2)),
        2: IWAObject(2, TST_TILE, _tile_with_rows(0, 1)),
    }

    assert [placed.row for placed in iwa_placements(store, objects)] == [
        0,
        2,
        second_tile_starts_at,
        second_tile_starts_at + 1,
    ]
