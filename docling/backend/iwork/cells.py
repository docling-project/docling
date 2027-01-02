# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Reader for one packed cell of a ``TST`` table.

A table does not store its cells as messages. Each row of a tile carries them
packed into one buffer, and a cell inside it is a short header, a bitmask saying
which fields follow, and then those fields — so a cell has to be unpacked by
hand rather than walked like the rest of the object graph.

Apple has written two layouts of it, and both are still in circulation:

* **Version 5**, written since the 2017 release that changed how numbers are
  stored, describes itself: the bitmask says which of a fixed list of fields the
  cell carries, and they follow in that order. A numeric cell holds an IEEE
  754-2008 decimal128, which is why a spreadsheet no longer rounds 0.1 the way
  binary floating point would.
* **Version 4**, written before it, does not describe itself and is not written
  down anywhere. See :data:`CELL_FLAGS_OFFSET_LEGACY` for how it is read, and for
  the checks that make a misreading fail rather than return nonsense.

A document saved by a recent release carries both, and blanks out the version 4
copy it leaves behind for older ones, so the version 5 buffer wins wherever it is
there.
"""

import struct
from decimal import Decimal
from functools import lru_cache
from typing import NamedTuple

from docling.backend.iwork.content import (
    format_bool,
    format_date,
    format_duration,
    format_number,
)


class CellValues(NamedTuple):
    """A table's shared value lists, keyed as its cells reference them.

    Cells reference their contents by key rather than holding them, so two cells
    with the same text share one entry.
    """

    strings: dict[int, str] = {}
    rich_text: dict[int, str] = {}


class Cell(NamedTuple):
    """One packed cell, decoded into whichever pieces it turned out to carry.

    A cell holds at most one of these: text from one of the shared value lists,
    or a number. What the number *means* is the type's business — a date and a
    duration are both spans of seconds, and a boolean is a number that is either
    positive or not — so it is left as read and named by ``type``.

    ``style`` is the key of the cell's own style in the table's style list, which
    is where an image that fills the cell is named. ``comment`` is the key of the
    comment on the cell in the table's comment list. Both are read only from a
    version 5 cell, because where a version 4 cell keeps them is not known.
    """

    type: int
    text: str | None = None
    number: Decimal | float | None = None
    style: int | None = None
    comment: int | None = None


class CellLayout(NamedTuple):
    """Where a version 5 cell keeps its values, counted from the start of the cell.

    An offset is None when the cell does not carry that value. ``size`` covers the
    header and every value, including those this reader steps over.

    ``double`` is where a double or a span of seconds is. A cell that carries one of
    them next to a decimal shows that one, and a cell that carries both a rich text
    and a string shows the rich text.
    """

    size: int
    decimal: int | None
    double: int | None
    string: int | None
    rich_text: int | None
    style: int | None
    comment: int | None


TST_TABLE_INFO = 6000
"""Message type of ``TST.TableInfoArchive``, one table placed in a document."""

TST_TABLE_MODEL = 6001
"""Message type of ``TST.TableModelArchive``, the table itself."""

TST_TILE = 6002
"""Message type of ``TST.Tile``, which lays a table's cells out into rows."""

TST_DATA_LIST = 6005
"""Message type of ``TST.TableDataList``, a table's shared value table.

Cells reference their contents by key rather than holding them, so two cells
with the same text share a single entry.
"""

TABLE_ROWS_FIELD = 6

TABLE_COLS_FIELD = 7

TABLE_HEADER_ROWS_FIELD = 9

TABLE_DATA_STORE_FIELD = 4
"""Fields of ``TST.TableModelArchive``: geometry, header rows, and data store."""

STORE_TILES_FIELD = 3
CELL_VERSION_LEGACY = 4

CELL_VERSION_CURRENT = 5
"""Storage versions of a packed cell, in byte 0."""

CELL_TYPE_EMPTY = 0

CELL_TYPE_NUMBER = 2

CELL_TYPE_TEXT = 3

CELL_TYPE_DATE = 5

CELL_TYPE_BOOL = 6

CELL_TYPE_DURATION = 7

CELL_TYPE_RICH_TEXT = 9

CELL_TYPE_CURRENCY = 10
"""Value types of a packed cell, in byte 1.

Anything not named here is left undecoded rather than guessed at from bytes
whose meaning has not been established against a real document.
"""

CELL_NUMERIC_TYPES = frozenset(
    {
        CELL_TYPE_NUMBER,
        CELL_TYPE_DATE,
        CELL_TYPE_BOOL,
        CELL_TYPE_DURATION,
        CELL_TYPE_CURRENCY,
    }
)
"""Types whose cell carries a number rather than only identifiers."""


CELL_FLAGS_OFFSET_LEGACY = 4
"""Where a version 4 cell keeps the bitmask of the fields it carries.

Apple never published this layout and it does not describe itself, so it is read
the way a genuine document writes it: one four-byte identifier per set bit, a
single IEEE double in front of the last identifier when the cell's type carries a
value, and the key of a text cell's string *as* that last identifier. The length
that implies is checked against the bytes actually present, so a cell that does
not fit the layout yields nothing rather than misread bytes.
"""

CELL_VALUE_WIDTH = 8

CELL_IDENTIFIER_WIDTH = 4
"""Widths of the two things a version 4 cell appends after its header."""


CELL_FLAGS_OFFSET = 8

CELL_VALUES_OFFSET = 12
"""Where a version 5 cell keeps its flags, and where its values begin.

The flags say which values are present; each one that is takes a fixed width,
so the position of any of them depends on all the ones before it.
"""

CELL_FLAG_STRING = 0x8

CELL_FLAG_RICH_TEXT = 0x10

CELL_FLAG_DECIMAL = 0x1

CELL_FLAG_DOUBLE = 0x2

CELL_FLAG_SECONDS = 0x4

CELL_FLAG_CELL_STYLE = 0x20

CELL_FLAG_COMMENT = 0x80000

CELL_VALUE_WIDTHS = (
    (CELL_FLAG_DECIMAL, 16),
    (CELL_FLAG_DOUBLE, 8),
    (CELL_FLAG_SECONDS, 8),
    *((1 << bit, 4) for bit in range(3, CELL_FLAG_COMMENT.bit_length())),
)
"""The values a version 5 cell may hold, in the order they are laid out.

A decimal, a double and a span of seconds come first. Every flag after them, up
to and including the comment, is a four-byte key into one of the table's lists:
the string and the rich text a cell may reference, the cell's own style, then
its text style, two conditional styles, its formula, control, formula error and
suggestion, six formats, and last its comment. Only the string, rich text,
style and comment keys are wanted, but the ones between them are stepped over to
find the comment. Nothing after the comment is wanted, so the walk stops there.
"""

DECIMAL128_BIAS = 6176
"""Amount subtracted from a decimal128's stored exponent to get the real one."""

DECIMAL128_COEFFICIENT_MASK = (1 << 113) - 1
"""The low bits of a decimal128 that hold its coefficient."""


def iwa_cell_text(storage: bytes, start: int, values: CellValues) -> str | None:
    """Read what one packed cell shows, or None when it shows nothing.

    Args:
        storage: The row's packed cell buffer.
        start: Where in the buffer this cell begins.
        values: The table's shared value lists.

    Returns:
        The cell's value as text, or None for an empty cell.
    """
    return render(iwa_cell(storage, start, values))


def render(decoded: Cell | None) -> str | None:
    """Turn a decoded cell into the text the document shows in it.

    Args:
        decoded: The cell as the table layer read it.

    Returns:
        The text, or None for an empty cell or a value type this reader has not
        been shown how to render.
    """
    if decoded is None or decoded.type == CELL_TYPE_EMPTY:
        return None
    if decoded.type in (CELL_TYPE_TEXT, CELL_TYPE_RICH_TEXT):
        return decoded.text
    if decoded.number is None:
        return None
    if decoded.type in (CELL_TYPE_NUMBER, CELL_TYPE_CURRENCY):
        return format_number(decoded.number)
    if decoded.type == CELL_TYPE_DATE:
        return format_date(decoded.number)
    if decoded.type == CELL_TYPE_DURATION:
        return format_duration(decoded.number)
    if decoded.type == CELL_TYPE_BOOL:
        return format_bool(decoded.number)
    return None


def iwa_cell(storage: bytes, start: int, values: CellValues) -> Cell | None:
    """Decode one packed cell, in either of the two layouts Apple has written.

    Args:
        storage: The row's packed cell buffer.
        start: Where in the buffer this cell begins.
        values: The table's shared value lists.

    Returns:
        The cell, or None when the bytes there do not describe one this reader
        recognises.
    """
    if start < 0 or start + CELL_VALUES_OFFSET > len(storage):
        return None

    version = storage[start]
    if version == CELL_VERSION_LEGACY:
        return iwa_legacy_cell(storage, start, values)
    if version == CELL_VERSION_CURRENT:
        return iwa_current_cell(storage, start, values)
    return None


def iwa_legacy_cell(storage: bytes, start: int, values: CellValues) -> Cell | None:
    """Decode a version 4 cell, whose layout has to be inferred from its bitmask.

    See :data:`CELL_FLAGS_OFFSET_LEGACY` for the layout and why it is checked
    rather than trusted.
    """
    cell_type = storage[start + 1]
    flags = read_uint32(storage, start + CELL_FLAGS_OFFSET_LEGACY)
    identifiers = bin(flags).count("1")
    if not identifiers:
        return None

    numeric = cell_type in CELL_NUMERIC_TYPES
    length = (
        CELL_VALUES_OFFSET
        + CELL_IDENTIFIER_WIDTH * identifiers
        + (CELL_VALUE_WIDTH if numeric else 0)
    )
    if start + length > len(storage):
        return None

    last = start + length - CELL_IDENTIFIER_WIDTH
    if numeric:
        return Cell(cell_type, number=read_double(storage, last - CELL_VALUE_WIDTH))
    if cell_type != CELL_TYPE_TEXT:
        return None

    # A key that names nothing in the table means the layout was read wrong, so
    # the cell yields nothing rather than an entry that happens to exist.
    text = values.strings.get(read_uint32(storage, last))
    return None if text is None else Cell(cell_type, text=text)


def iwa_current_cell(storage: bytes, start: int, values: CellValues) -> Cell | None:
    """Decode a version 5 cell, whose bitmask says which fields follow."""
    layout = cell_layout(read_uint32(storage, start + CELL_FLAGS_OFFSET))
    if start + layout.size > len(storage):
        return None

    number: Decimal | float | None = None
    if layout.double is not None:
        number = read_double(storage, start + layout.double)
    elif layout.decimal is not None:
        number = read_decimal128(storage, start + layout.decimal)

    text = None
    if layout.rich_text is not None:
        text = values.rich_text.get(read_uint32(storage, start + layout.rich_text))
    elif layout.string is not None:
        text = values.strings.get(read_uint32(storage, start + layout.string))

    style = comment = None
    if layout.style is not None:
        style = read_uint32(storage, start + layout.style)
    if layout.comment is not None:
        comment = read_uint32(storage, start + layout.comment)
    return Cell(storage[start + 1], text, number, style, comment)


@lru_cache(maxsize=1024)
def cell_layout(flags: int) -> CellLayout:
    """Work out where a version 5 cell with these flags keeps its values.

    The cells of a table share a handful of flag combinations, so the layout of each
    one is kept instead of being worked out again for every cell.

    Args:
        flags: The cell's bitmask.

    Returns:
        The offsets of the values this reader wants, and the size of the cell.
    """
    offsets: dict[int, int] = {}
    size = CELL_VALUES_OFFSET
    for flag, width in CELL_VALUE_WIDTHS:
        if flags & flag:
            offsets[flag] = size
            size += width
    return CellLayout(
        size=size,
        decimal=offsets.get(CELL_FLAG_DECIMAL),
        double=offsets.get(CELL_FLAG_SECONDS, offsets.get(CELL_FLAG_DOUBLE)),
        string=offsets.get(CELL_FLAG_STRING),
        rich_text=offsets.get(CELL_FLAG_RICH_TEXT),
        style=offsets.get(CELL_FLAG_CELL_STYLE),
        comment=offsets.get(CELL_FLAG_COMMENT),
    )


def read_double(buffer: bytes, at: int) -> float | None:
    """Read one little-endian IEEE double out of a packed cell buffer."""
    field = buffer[at : at + CELL_VALUE_WIDTH]
    if len(field) != CELL_VALUE_WIDTH:
        return None
    return float(struct.unpack("<d", field)[0])


def read_decimal128(buffer: bytes, at: int) -> Decimal | None:
    """Read one IEEE 754-2008 decimal128 in its binary integer encoding.

    Numbers has stored numeric cells this way since 2017, which is why a
    spreadsheet no longer rounds 0.1 the way binary floating point would. The
    encoding is a sign bit, a biased fourteen-bit exponent and a coefficient; the
    combination values that mean an infinity or a NaN are rejected rather than
    rendered.

    Args:
        buffer: The row's packed cell buffer.
        at: Where in the buffer the value begins.

    Returns:
        The value, or None when the bytes do not encode a finite number.
    """
    field = buffer[at : at + 16]
    if len(field) != 16 or field[15] & 0x78 == 0x78:
        return None

    exponent = (((field[15] & 0x7F) << 7) | (field[14] >> 1)) - DECIMAL128_BIAS
    coefficient = int.from_bytes(field, "little") & DECIMAL128_COEFFICIENT_MASK
    if field[15] & 0x80:
        coefficient = -coefficient
    # Scaling decodes an implied decimal point rather than an arithmetic result.
    # Decimal.scaleb() rounds to the caller's context precision, which keeps 28
    # digits, and a decimal128 holds 34.
    return Decimal(f"{coefficient}e{exponent}")


def read_uint32(buffer: bytes, at: int) -> int:
    """Read a little-endian 32-bit value out of a packed cell buffer."""
    return int.from_bytes(buffer[at : at + 4], "little")
