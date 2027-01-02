# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for how the iWork readers look up the run tables of a text storage.

The storages are built here, because what matters is the size of their tables and
the exact character each entry begins at, which no fixture pins down.
"""

import zipfile
from collections.abc import Sequence
from io import BytesIO

import pytest
from docling_core.types.doc import Formatting

from docling.backend.iwork.archives import (
    IWAReader,
    iwa_object_runs,
    iwa_storage_runs,
)
from docling.backend.iwork.content import (
    ListStyle,
    Paragraph,
    Picture,
    Run,
    StorageRuns,
    runs_for,
    split_paragraphs,
)
from docling.backend.iwork.iwa import IWAObject, read_fields

BOLD = Formatting(bold=True)
ITALIC = Formatting(italic=True)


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


def _run_table(entries: list[tuple[int, int | None]]) -> bytes:
    """Encode a ``TSWP.ObjectAttributeTable``: character indices and object ids."""
    return b"".join(
        _field(
            1,
            _field(1, index)
            + (_field(2, _field(1, target)) if target is not None else b""),
        )
        for index, target in entries
    )


class _CountingTable(Sequence):
    """A run table that counts how many of its entries are read."""

    def __init__(self, entries: list) -> None:
        self._entries = entries
        self.reads = 0

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, index):
        found = self._entries[index]
        self.reads += len(found) if isinstance(index, slice) else 1
        return found


def _entries_read(lines: int) -> int:
    """Split a storage with two style runs per line, and count the entries read."""
    line = "plain bold"
    starts = [number * (len(line) + 1) for number in range(lines)]
    runs = StorageRuns(
        styles=_CountingTable([(start, "Body") for start in starts]),
        characters=_CountingTable(
            [run for start in starts for run in ((start, None), (start + 6, BOLD))]
        ),
        lists=_CountingTable([(start, ListStyle((2,), ("•",))) for start in starts]),
        depths=_CountingTable([(start, 0) for start in starts]),
        links=_CountingTable([(start, None) for start in starts]),
    )

    paragraphs = split_paragraphs("\n".join([line] * lines), runs)

    assert len(paragraphs) == lines
    assert all(
        paragraph.runs == (Run("plain ", None), Run("bold", BOLD))
        for paragraph in paragraphs
    )
    return sum(table.reads for table in runs)


def test_splitting_a_storage_does_not_scan_its_run_tables_for_every_line():
    """Twice the text must not read four times the entries."""
    assert _entries_read(800) < 3 * _entries_read(400)


@pytest.mark.parametrize(
    ("characters", "expected"),
    [
        ([], [Run("second", None)]),
        ([(6, BOLD)], [Run("second", BOLD)]),
        ([(5, BOLD), (6, None)], [Run("second", None)]),
        ([(0, BOLD), (9, None)], [Run("sec", BOLD), Run("ond", None)]),
        ([(0, BOLD), (11, None)], [Run("secon", BOLD), Run("d", None)]),
        ([(0, BOLD), (12, None)], [Run("second", BOLD)]),
        ([(13, BOLD)], [Run("second", None)]),
        ([(6, BOLD), (6, ITALIC)], [Run("second", ITALIC)]),
    ],
)
def test_a_line_is_cut_only_at_the_boundaries_inside_it(characters, expected):
    """The line ``second`` covers characters 6 to 11 of ``first\\nsecond\\nthird``."""
    runs = StorageRuns(characters=characters)

    assert list(runs_for("second", 6, runs)) == expected


@pytest.mark.parametrize(
    ("index", "line"), [(0, 0), (5, 0), (6, 1), (12, 1), (13, 2), (17, 2), (18, 2)]
)
def test_an_anchor_belongs_to_the_line_whose_characters_hold_it(index: int, line: int):
    """A newline belongs to the line it ends, and the end of the text to the last."""
    lines = ["first", "second", "third"]
    storage = IWAObject(
        1,
        2001,
        _field(3, "\n".join(lines).encode())
        + _field(9, _run_table([(index, 2)]))
        + _field(23, _run_table([(index, 3)])),
    )
    image = IWAObject(2, 3005, b"")

    with zipfile.ZipFile(BytesIO(), "w") as archive:
        blocks = IWAReader(archive, {1: storage, 2: image}).storage_blocks(storage)

    assert [block.text for block in blocks if isinstance(block, Paragraph)] == lines
    assert [type(block) for block in blocks].index(Picture) == line + 1
    assert [block.anchors for block in blocks if isinstance(block, Paragraph)] == [
        ("3",) if number == line else () for number in range(len(lines))
    ]


def test_a_style_is_decoded_once_however_many_runs_name_it():
    styles = {
        10: IWAObject(10, 2021, b"bold"),
        11: IWAObject(11, 2021, b"plain"),
        12: IWAObject(12, 9999, b"not a character style"),
    }
    targets = [10, 11, 12, None, 99] * 3
    table = _field(8, _run_table(list(enumerate(targets))))
    decoded: list[bytes] = []

    def decode(payload: bytes) -> str | None:
        decoded.append(payload)
        return "bold" if payload == b"bold" else None

    runs = iwa_object_runs(read_fields(table), 8, styles, 2021, decode)

    assert runs == list(enumerate(["bold", None, None, None, None] * 3))
    assert decoded == [b"bold", b"plain"]


def test_run_tables_stored_out_of_order_are_still_found():
    """The lookups search, so a table has to be sorted whatever the file holds."""
    link = IWAObject(20, 2032, _field(2, b"https://example.com"))
    storage = _field(11, _run_table([(6, 20), (12, None), (0, None)]))

    runs = iwa_storage_runs(read_fields(storage), {20: link})

    assert runs.links == [(0, None), (6, "https://example.com"), (12, None)]
    assert [
        paragraph.runs for paragraph in split_paragraphs("first\nsecond\nthird", runs)
    ] == [
        (Run("first", None),),
        (Run("second", None, "https://example.com"),),
        (Run("third", None),),
    ]
