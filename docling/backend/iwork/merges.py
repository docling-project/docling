# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Reader for the merged cells of an iWork table.

A table stores what a merged cell shows on the cell at its top left. The merge
itself is stored apart from the cells, and Pages, Numbers and Keynote store it
the same way, on the table model they share. Two places hold it:

* **The formula store of the merge owner.** Each merge is a formula over the
  range it covers. Documents from 2013 write the range as two cell references
  joined by a colon, and later ones write it as one colon tract.
* **The merge region map of the data store**, a list of packed ranges. Some
  documents hold their merges only here.

The calculation engine repeats the ranges of the formula store as dependencies.
That is a copy, so it is not read.

In an iWork '09 document a merged cell says how far it reaches itself, which
:mod:`docling.backend.iwork.legacy` reads. Both generations hold their merges to
the size of the table with :func:`merge_spans`.
"""

from collections.abc import Iterable, Iterator
from typing import NamedTuple

from docling.backend.iwork.iwa import FieldMap, IWAObject, safe_fields
from docling.backend.utils.table_spans import clamp_span

MODEL_MERGE_OWNER_FIELD = 47
MERGE_OWNER_STORE_FIELD = 2
STORE_FORMULA_PAIRS_FIELD = 3
PAIR_FORMULA_FIELD = 2
FORMULA_NODES_FIELD = 1
NODE_ARRAY_NODE_FIELD = 1

NODE_TYPE_FIELD = 1
NODE_COLUMN_FIELD = 26
NODE_ROW_FIELD = 27
NODE_COLON_TRACT_FIELD = 40

CELL_REFERENCE_NODE = 36
COLON_TRACT_NODE = 67

COORDINATE_VALUE_FIELD = 1
COORDINATE_ABSOLUTE_FIELD = 2

TRACT_COLUMNS_FIELD = 3
TRACT_ROWS_FIELD = 4
RANGE_BEGIN_FIELD = 1
RANGE_END_FIELD = 2

DATA_STORE_REGION_MAP_FIELD = 13
REFERENCE_IDENTIFIER_FIELD = 1
TST_MERGE_REGION_MAP = 6144
REGION_MAP_RANGES_FIELD = 1
RANGE_ORIGIN_FIELD = 1
RANGE_SIZE_FIELD = 2
PACKED_DATA_FIELD = 1


class Merge(NamedTuple):
    """One merged cell: its top left corner, and the rows and columns it covers."""

    row: int
    col: int
    row_span: int
    col_span: int


def iwa_merges(
    model: FieldMap, store: FieldMap, objects: dict[int, IWAObject]
) -> list[Merge]:
    """Read the merged cells of one ``TST.TableModelArchive``.

    Args:
        model: The decoded fields of the table model.
        store: The decoded fields of its data store.
        objects: Every object in the document, keyed by identifier.

    Returns:
        The merges as the document declares them, not yet held to the table.
    """
    return list(_formula_merges(model)) or list(_region_merges(store, objects))


def merge_spans(
    merges: Iterable[Merge], num_rows: int, num_cols: int
) -> dict[tuple[int, int], tuple[int, int]]:
    """Hold the declared merges of a table to the size of that table.

    Merges do not overlap, so together they cover at most the whole table. A
    document that declares more than that is damaged or hostile, and the merges
    past that limit are left out, which keeps the work of filling the grid
    proportional to the table.

    Args:
        merges: The merges the document declares.
        num_rows: How many rows the table has.
        num_cols: How many columns the table has.

    Returns:
        The row span and the column span of each merged cell, by its row and
        column.
    """
    spans: dict[tuple[int, int], tuple[int, int]] = {}
    remaining = num_rows * num_cols
    for merge in merges:
        if not (0 <= merge.row < num_rows and 0 <= merge.col < num_cols):
            continue
        row_span = clamp_span(merge.row_span, num_rows - merge.row)
        col_span = clamp_span(merge.col_span, num_cols - merge.col)
        covered = row_span * col_span
        anchor = (merge.row, merge.col)
        if covered == 1 or covered > remaining or anchor in spans:
            continue
        remaining -= covered
        spans[anchor] = (row_span, col_span)
    return spans


def _formula_merges(model: FieldMap) -> Iterator[Merge]:
    """Read the merges the table keeps as formulas."""
    store = _nested(_nested(model, MODEL_MERGE_OWNER_FIELD), MERGE_OWNER_STORE_FIELD)
    for pair in _messages(store, STORE_FORMULA_PAIRS_FIELD):
        formula = _nested(pair, PAIR_FORMULA_FIELD)
        nodes = _messages(_nested(formula, FORMULA_NODES_FIELD), NODE_ARRAY_NODE_FIELD)
        merge = _formula_merge(nodes)
        if merge is not None:
            yield merge


def _formula_merge(nodes: list[FieldMap]) -> Merge | None:
    """Read the range one merge formula covers, in either of its two forms."""
    kinds = [_integer(node, NODE_TYPE_FIELD) for node in nodes[:2]]
    if kinds[:1] == [COLON_TRACT_NODE]:
        tract = _nested(nodes[0], NODE_COLON_TRACT_FIELD)
        rows = _tract_range(tract, TRACT_ROWS_FIELD)
        cols = _tract_range(tract, TRACT_COLUMNS_FIELD)
    elif kinds == [CELL_REFERENCE_NODE, CELL_REFERENCE_NODE]:
        rows = _reference_range(nodes, NODE_ROW_FIELD)
        cols = _reference_range(nodes, NODE_COLUMN_FIELD)
    else:
        return None
    if rows is None or cols is None:
        return None
    return Merge(rows[0], cols[0], rows[1] - rows[0] + 1, cols[1] - cols[0] + 1)


def _tract_range(tract: FieldMap, field: int) -> tuple[int, int] | None:
    """Read one range of a colon tract, which leaves out an end equal to its start."""
    span = _nested(tract, field)
    begin = _integer(span, RANGE_BEGIN_FIELD)
    end = _integer(span, RANGE_END_FIELD)
    if begin is None:
        return None
    return begin, begin if end is None else end


def _reference_range(nodes: list[FieldMap], field: int) -> tuple[int, int] | None:
    """Read the rows or the columns between two absolute cell references."""
    ends: list[int] = []
    for node in nodes[:2]:
        coordinate = _nested(node, field)
        value = _integer(coordinate, COORDINATE_VALUE_FIELD)
        if value is None or not _integer(coordinate, COORDINATE_ABSOLUTE_FIELD):
            return None
        ends.append((value >> 1) ^ -(value & 1))
    return ends[0], ends[1]


def _region_merges(store: FieldMap, objects: dict[int, IWAObject]) -> Iterator[Merge]:
    """Read the merges the table keeps in its merge region map."""
    reference = _nested(store, DATA_STORE_REGION_MAP_FIELD)
    target = _integer(reference, REFERENCE_IDENTIFIER_FIELD)
    region_map = objects.get(target) if target is not None else None
    if region_map is None or region_map.message_type != TST_MERGE_REGION_MAP:
        return
    for region in _messages(safe_fields(region_map.payload), REGION_MAP_RANGES_FIELD):
        origin = _packed_pair(region, RANGE_ORIGIN_FIELD)
        size = _packed_pair(region, RANGE_SIZE_FIELD)
        if origin is not None and size is not None:
            yield Merge(*origin, *size)


def _packed_pair(region: FieldMap, field: int) -> tuple[int, int] | None:
    """Unpack rows from the low half of a 32-bit value and columns from the high."""
    packed = _nested(region, field).get(PACKED_DATA_FIELD, [None])[0]
    if not isinstance(packed, bytes) or len(packed) != 4:
        return None
    value = int.from_bytes(packed, "little")
    return value & 0xFFFF, value >> 16


def _messages(fields: FieldMap, field: int) -> list[FieldMap]:
    """Decode every message a repeated field holds."""
    return [
        safe_fields(value)
        for value in fields.get(field, [])
        if isinstance(value, bytes)
    ]


def _nested(fields: FieldMap, field: int) -> FieldMap:
    """Decode the message a field holds, which is empty when there is none."""
    value = fields.get(field, [None])[0]
    return safe_fields(value) if isinstance(value, bytes) else {}


def _integer(fields: FieldMap, field: int) -> int | None:
    """Read an integer field, or None when the message leaves it out."""
    value = fields.get(field, [None])[0]
    return value if isinstance(value, int) else None
