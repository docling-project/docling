# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for the low-level decoding of iWork 2013+ documents.

pyarrow decompresses the Snappy blocks when it is installed, and Docling's own
decoder does it otherwise. The tests that take the ``snappy_decoder`` fixture run
with both.
"""

import tracemalloc
from decimal import Decimal
from pathlib import Path

import pytest

from docling.backend.iwork import archives, cells, iwa
from docling.backend.iwork.iwa import IWAObject, decompress_snappy_block, read_fields
from docling.backend.iwork_backend import (
    IWorkKeynoteDocumentBackend,
    IWorkNumbersDocumentBackend,
    IWorkPagesDocumentBackend,
)
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.exceptions import DocumentLoadError

DATA = Path("tests/data")

needs_pyarrow = pytest.mark.skipif(
    iwa._SNAPPY_CODEC is None, reason="pyarrow with Snappy is not installed"
)


@pytest.fixture(params=["python", pytest.param("pyarrow", marks=needs_pyarrow)])
def snappy_decoder(request, monkeypatch) -> str:
    """Decompress with Docling's own decoder, and then with pyarrow."""
    if request.param == "python":
        monkeypatch.setattr(iwa, "_SNAPPY_CODEC", None)
    return request.param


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


def _literal(data: bytes, extra: int = 0) -> bytes:
    """Encode a Snappy literal, with its length in ``extra`` bytes after the tag."""
    if not extra:
        return bytes([(len(data) - 1) << 2]) + data
    return bytes([(59 + extra) << 2]) + (len(data) - 1).to_bytes(extra, "little") + data


def _copy(offset: int, length: int, width: int = 2) -> bytes:
    """Encode a Snappy copy, with its offset in ``width`` bytes."""
    if width == 1:
        tag = 0b01 | (length - 4) << 2 | offset >> 8 << 5
        return bytes([tag, offset & 0xFF])
    kind = 0b10 if width == 2 else 0b11
    return bytes([kind | (length - 1) << 2]) + offset.to_bytes(width, "little")


LONG = bytes(range(256)) * 2


@pytest.mark.parametrize(
    "elements, expected",
    [
        (_literal(b"a" * 60), b"a" * 60),
        (_literal(b"a" * 61, extra=1), b"a" * 61),
        (_literal(LONG, extra=2), LONG),
        (_literal(b"abc", extra=3), b"abc"),
        (_literal(b"abc", extra=4), b"abc"),
        (_literal(b"abcd") + _copy(4, 4, width=1), b"abcd" * 2),
        (_literal(LONG, extra=2) + _copy(300, 11, width=1), LONG + LONG[212:223]),
        (_literal(LONG, extra=2) + _copy(512, 64), LONG + LONG[:64]),
        (_literal(b"abcd") + _copy(3, 2, width=4), b"abcdbc"),
        (_literal(b"abc") + _copy(1, 5), b"abc" + b"c" * 5),
        (_literal(b"abc") + _copy(3, 7), b"abcabcabca"),
        (_literal(b"abc") + _copy(3, 6), b"abcabcabc"),
        (_literal(b"abc") + _copy(2, 3), b"abcbcb"),
        (b"", b""),
    ],
    ids=[
        "longest literal in the tag",
        "literal length in 1 byte",
        "literal length in 2 bytes",
        "literal length in 3 bytes",
        "literal length in 4 bytes",
        "copy with a 1-byte offset",
        "copy with an offset over 255 in 1 byte",
        "longest copy with a 2-byte offset",
        "copy with a 4-byte offset",
        "overlapping copy of 1 byte",
        "overlapping copy that ends inside a repeat",
        "overlapping copy that ends with a repeat",
        "overlapping copy that repeats once and a half",
        "empty block",
    ],
)
def test_every_snappy_element_is_decoded(
    snappy_decoder: str, elements: bytes, expected: bytes
):
    assert decompress_snappy_block(_varint(len(expected)) + elements) == expected


@pytest.mark.parametrize(
    "block, message",
    [
        (b"\x80", "Truncated varint"),
        (_varint(5) + b"\xf0", "Truncated Snappy literal length"),
        (_varint(5) + _literal(b"hello")[:-1], "Truncated Snappy literal."),
        (_varint(9) + _literal(b"hello") + b"\x01", "Truncated Snappy copy offset"),
        (_varint(9) + _literal(b"hello") + b"\x0e\x01", "Truncated Snappy copy offset"),
        (
            _varint(9) + _literal(b"hello") + b"\x0f\x01\x00\x00",
            "Truncated Snappy copy offset",
        ),
        (_varint(9) + _literal(b"hello") + _copy(6, 4), "outside the output window"),
        (_varint(9) + _literal(b"hello") + _copy(0, 4), "outside the output window"),
        (_varint(4) + _literal(b"hello"), "more than the 4 bytes it declared"),
        (
            _varint(7) + _literal(b"hello") + _copy(5, 4),
            "more than the 7 bytes it declared",
        ),
        (_varint(6) + _literal(b"hello"), "decoded to 5 bytes, expected 6"),
    ],
)
def test_a_malformed_snappy_block_gives_the_same_error_with_both_decoders(
    snappy_decoder: str, block: bytes, message: str
):
    """pyarrow does not say what is wrong with a block, so the reason has to come
    from Docling's own decoder in both cases."""
    with pytest.raises(DocumentLoadError, match=message):
        decompress_snappy_block(block)


def test_a_tiny_block_cannot_make_the_decoder_allocate_the_size_it_declares(
    snappy_decoder: str,
):
    """pyarrow allocates the declared size before it reads any element, so a block of
    a few bytes that declares 200 MB must not get that far."""
    block = _varint(200 * 1024 * 1024) + _literal(b"hello")

    tracemalloc.start()
    try:
        with pytest.raises(DocumentLoadError, match="decoded to 5 bytes"):
            decompress_snappy_block(block)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 1024 * 1024


@needs_pyarrow
def test_pyarrow_decodes_the_most_compressed_block_there_is(monkeypatch):
    """The limit on the declared size must let every well-formed block through, up to
    one that is almost all three-byte copies of 64 bytes."""

    def refuse(block: bytes, pos: int, expected: int) -> bytes:
        raise AssertionError("The block went to the Python decoder.")

    monkeypatch.setattr(iwa, "_decode_snappy_elements", refuse)
    block = _varint(1 + 64 * 50_000) + _literal(b"a") + _copy(1, 64) * 50_000

    assert decompress_snappy_block(block) == b"a" * (1 + 64 * 50_000)


def test_a_message_is_decoded_whatever_the_length_of_its_varints():
    message = (
        _field(1, 127)
        + _field(1, 128)
        + _field(15, 2**63)
        + _field(16, b"short")
        + _field(2047, b"x" * 200)
        + _field(3, b"")
        + _varint(4 << 3 | 5)
        + b"\x01\x02\x03\x04"
        + _varint(500 << 3 | 1)
        + b"\x01\x02\x03\x04\x05\x06\x07\x08"
        + _field(1, 0)
    )

    assert read_fields(message) == {
        1: [127, 128, 0],
        15: [2**63],
        16: [b"short"],
        2047: [b"x" * 200],
        3: [b""],
        4: [b"\x01\x02\x03\x04"],
        500: [b"\x01\x02\x03\x04\x05\x06\x07\x08"],
    }


@pytest.mark.parametrize(
    "message, reason",
    [
        (b"\x88", "Truncated varint"),
        (b"\x08", "Truncated varint"),
        (b"\x08\x80", "Truncated varint"),
        (b"\x12", "Truncated varint"),
        (b"\x12\x80", "Truncated varint"),
        (b"\x08" + b"\xff" * 11, "Overlong varint"),
        (b"\x12\x04abc", "Truncated length-delimited"),
        (b"\x12\x80\x01abc", "Truncated length-delimited"),
        (b"\x0b", "Unsupported protobuf wire type 3"),
        (b"\x0c", "Unsupported protobuf wire type 4"),
    ],
)
def test_a_malformed_message_is_refused(message: bytes, reason: str):
    with pytest.raises(DocumentLoadError, match=reason):
        read_fields(message)


def _tile(offsets: bytes, wide: bool = False) -> IWAObject:
    """Build a tile with one row, whose cells begin at ``offsets``."""
    if wide:
        row = (
            _field(archives.ROW_WIDE_STORAGE_FIELD, b"cells")
            + _field(archives.ROW_WIDE_OFFSETS_FIELD, offsets)
            + _field(archives.ROW_WIDE_OFFSETS_FLAG, 1)
        )
    else:
        row = _field(archives.ROW_STORAGE_FIELD, b"cells") + _field(
            archives.ROW_OFFSETS_FIELD, offsets
        )
    row = _field(archives.ROW_INDEX_FIELD, 2) + row
    return IWAObject(1, cells.TST_TILE, _field(archives.TILE_ROWS_FIELD, row))


def _offsets(*values: int) -> bytes:
    return b"".join(value.to_bytes(2, "little", signed=True) for value in values)


@pytest.mark.parametrize(
    "offsets, placed",
    [
        (_offsets(0, 12, 24), [(0, 0), (1, 12), (2, 24)]),
        (_offsets(-1, 0, -1, 12, -1, -1), [(1, 0), (3, 12)]),
        (_offsets(0, -238, 255), [(0, 0), (2, 255)]),
        (_offsets(0, 12, -238), [(0, 0), (1, 12)]),
        (_offsets(0, 12) + b"\x07", [(0, 0), (1, 12)]),
        (_offsets(0, 12) + b"\xff", [(0, 0), (1, 12)]),
        (_offsets(*[-1] * 256), []),
        (b"", []),
    ],
    ids=[
        "every column holds a cell",
        "empty columns between and after the cells",
        "low byte of 0xff in the last column",
        "negative offset that is not -1 in the last column",
        "odd byte after the offsets",
        "odd byte of 0xff after the offsets",
        "empty row",
        "no offsets",
    ],
)
def test_cells_are_placed_in_the_column_of_their_offset(
    offsets: bytes, placed: list[tuple[int, int]]
):
    found = list(archives.iwa_tile_placements(_tile(offsets), first_row=256))

    assert [(cell.col, cell.start) for cell in found] == placed
    assert {cell.row for cell in found} <= {258}


def test_wide_offsets_count_in_steps_of_four_bytes():
    found = archives.iwa_tile_placements(_tile(_offsets(0, -1, 9), True), first_row=0)

    assert [(cell.col, cell.start) for cell in found] == [(0, 0), (2, 36)]


VALUES = cells.CellValues(strings={7: "plain"}, rich_text={7: "rich"})
SECONDS = b"\x00\x00\x00\x00\x00\x00\x04\x40"
HALF = b"\x00\x00\x00\x00\x00\x00\xe0\x3f"
DECIMAL_4_2 = (42).to_bytes(14, "little") + b"\x3e\x30"
KEY = b"\x07\x00\x00\x00"
SKIPPED = b"\xee\xee\xee\xee"


@pytest.mark.parametrize(
    "flags, body, expected",
    [
        (0x1, DECIMAL_4_2, cells.Cell(2, number=Decimal("4.2"))),
        (0x3, DECIMAL_4_2 + HALF, cells.Cell(2, number=0.5)),
        (0x7, DECIMAL_4_2 + HALF + SECONDS, cells.Cell(2, number=2.5)),
        (0x5, DECIMAL_4_2 + SECONDS, cells.Cell(2, number=2.5)),
        (0x8, KEY, cells.Cell(2, text="plain")),
        (0x18, SKIPPED + KEY, cells.Cell(2, text="rich")),
        (0x18, KEY + SKIPPED, cells.Cell(2)),
        (0x28, KEY + b"\x05\x00\x00\x00", cells.Cell(2, text="plain", style=5)),
        (
            0x810C0 | 0x1,
            DECIMAL_4_2 + SKIPPED * 3 + b"\x09\x00\x00\x00",
            cells.Cell(2, number=Decimal("4.2"), comment=9),
        ),
        (0xFFF00000 | 0x8, KEY, cells.Cell(2, text="plain")),
    ],
    ids=[
        "decimal",
        "double after a decimal",
        "seconds after a double",
        "seconds after a decimal",
        "string",
        "rich text after a string",
        "unknown rich text after a string",
        "style after a string",
        "comment after values that are stepped over",
        "flags after the comment",
    ],
)
def test_the_flags_of_a_cell_say_where_its_values_are(
    flags: int, body: bytes, expected: cells.Cell
):
    """A cell begins anywhere in its row, and a cell that is cut short is not read."""
    header = bytes([cells.CELL_VERSION_CURRENT, 2]) + bytes(6)
    cell = header + flags.to_bytes(4, "little") + body

    assert cells.iwa_cell(cell, 0, VALUES) == expected
    assert cells.iwa_cell(b"\x00" * 5 + cell + SKIPPED, 5, VALUES) == expected
    assert cells.iwa_cell(cell[:-1], 0, VALUES) is None


@needs_pyarrow
@pytest.mark.parametrize(
    "source, input_format, backend",
    [
        (
            "pages/sources/pages_2013.pages",
            InputFormat.IWORK_PAGES,
            IWorkPagesDocumentBackend,
        ),
        (
            "numbers/sources/numbers_2013.numbers",
            InputFormat.IWORK_NUMBERS,
            IWorkNumbersDocumentBackend,
        ),
        (
            "keynote/sources/keynote_2018.key",
            InputFormat.IWORK_KEYNOTE,
            IWorkKeynoteDocumentBackend,
        ),
    ],
)
def test_a_document_is_the_same_with_and_without_pyarrow(
    monkeypatch, source, input_format, backend
):
    def convert() -> dict:
        path = DATA / source
        document = InputDocument(
            path_or_stream=path, format=input_format, backend=backend
        )
        return backend(document, path).convert().export_to_dict()

    with_pyarrow = convert()
    monkeypatch.setattr(iwa, "_SNAPPY_CODEC", None)

    assert convert() == with_pyarrow
