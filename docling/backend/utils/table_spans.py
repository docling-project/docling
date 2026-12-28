# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Helpers to keep declared table cell spans within the actual table size.

Declared ``rowspan`` / ``colspan`` values can be far larger than the table they
belong to. Clamping them keeps the table grid, and the work spent filling it,
proportional to the cells that are really present.
"""

from collections.abc import Iterable, Sequence

# Upper bounds from the HTML table model
# (https://html.spec.whatwg.org/multipage/tables.html#attr-tdth-colspan).
MAX_COLSPAN = 1000
MAX_ROWSPAN = 65534


def clamp_span(span: int, limit: int) -> int:
    """Clamp a declared span to the range ``[1, limit]``."""
    return max(1, min(span, limit))


def declared_table_width(row_cell_spans: Sequence[Sequence[tuple[int, int]]]) -> int:
    """Return the width the rows declare, ignoring what a rowspan shifts.

    The declared width is the widest row, summing its colspans. Columns to the
    right of the last column in which some cell starts hold no cell of their
    own, so the width stops there, the same way browsers collapse such columns.
    """
    width = 0
    last_start = -1
    for cells in row_cell_spans:
        col = 0
        for col_span, _ in cells:
            last_start = max(last_start, col)
            col += col_span
        width = max(width, col)
    return min(width, last_start + 1)


def _last_start_column(rows: Sequence[Sequence[tuple[int, int]]], width: int) -> int:
    """Return the last column in which a cell starts, for a table of ``width``.

    A cell covers the columns it holds up to the current table width, which
    grows when a cell starts beyond it, the same way the grid trims a colspan
    that sticks out of the table.
    """
    # Last row, exclusive, that the cells placed so far cover the column in.
    covered_until: dict[int, int] = {}
    last_start = -1
    for row_idx, cells in enumerate(rows):
        col = 0
        for col_span, row_span in cells:
            while covered_until.get(col, 0) > row_idx:
                col += 1
            last_start = max(last_start, col)
            reach = min(col + col_span, max(width, last_start + 1))
            for c in range(col, reach):
                covered_until[c] = max(covered_until.get(c, 0), row_idx + row_span)
            col += col_span
    return last_start


def table_width(
    row_cell_spans: Iterable[Sequence[tuple[int, int]]],
    max_width: int | None = None,
) -> int:
    """Return the number of columns of a table, given the spans of each row.

    Each row is a sequence of ``(col_span, row_span)`` pairs in document order.
    A cell goes in the first column of its row that no earlier cell still
    covers, so a cell whose rowspan reaches into a later row shifts the cells of
    that row to the right, and the table is wide enough to keep them: without
    that, the shifted cells start at or past the table's last column and the
    grid drops them.

    A cell covers the columns it holds inside the table, the same way the grid
    trims a colspan that sticks out of it. The width is the smallest one, from
    the declared width up, in which no cell starts past the last column. A
    declared span that is already wider than the table cannot push the rows
    below it sideways.

    Args:
        row_cell_spans: The ``(col_span, row_span)`` pairs of each row.
        max_width: The widest grid to return, when the caller knows a limit. A
            table that needs more columns than this is trimmed to it and the
            cells past it are lost, so pass a limit only to keep a table with
            very large declared spans within the grid the caller allocates.
            Without it, the width is at most the declared width plus the number
            of cells plus the widest colspan.

    Returns:
        The number of columns of the table.
    """
    rows = list(row_cell_spans)
    declared = declared_table_width(rows)
    if max_width is None:
        widest_span = max(
            (col_span for cells in rows for col_span, _ in cells), default=0
        )
        limit = declared + sum(len(cells) for cells in rows) + widest_span
    else:
        limit = max(max_width, 1)
    width = min(declared, limit)
    while True:
        needed = min(max(width, _last_start_column(rows, width) + 1), limit)
        if needed == width:
            return width
        width = needed
