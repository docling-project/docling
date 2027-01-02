# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Find tables without rules in clusters that the layout model labeled as text.

The layout model scores a table without any rule or shading below the table
threshold and covers it with one text cluster instead, so all its rows run
together in one paragraph. The words still line up: white gutters run down
through all the lines. Running text has no such gutters, as its word gaps are
narrow and fall at a different place on each line.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from statistics import median

from docling_core.types.doc import BoundingBox
from docling_core.types.doc.page import TextCell

from docling.datamodel.spatial import ordered_bounds

# A table needs two gutters. One gutter is also what a numbered list or a
# key-value block looks like.
MIN_COLUMNS = 3
# Lines that fill at least MIN_COLUMNS columns.
MIN_FULL_LINES = 4
# The other lines are wrapped cell text.
MIN_FULL_LINE_SHARE = 0.5
# In units of the line height. A word gap is about a quarter of it.
MIN_GUTTER_WIDTH = 1.0
# Share of the lines that may run across a gutter, e.g. a long cell text.
MAX_CROSSING_SHARE = 0.05
# Share of numbers that makes a column numeric.
MIN_NUMERIC_SHARE = 0.6
# In units of the line height: the least gap between two header labels. It is
# smaller than a gutter, as a label can be wider than the cells below it.
MIN_HEADER_GAP = 0.5
# In units of the line pitch: how far a header may be from its table.
MAX_HEADER_DISTANCE = 2.5

Span = tuple[float, float]


@dataclass(frozen=True)
class _Word:
    left: float
    top: float
    right: float
    bottom: float
    numeric: bool


@dataclass(frozen=True)
class AlignedColumns:
    """The columns of a text block whose lines share their gutters."""

    columns: tuple[Span, ...]
    line_pitch: float
    bbox: BoundingBox

    def is_header_distance(self, bottom: float) -> bool:
        """Whether a block that ends at `bottom` is right above the table."""
        distance = self.bbox.t - bottom
        return -self.line_pitch / 2 <= distance <= MAX_HEADER_DISTANCE * self.line_pitch

    def fits_header(self, cells: Iterable[TextCell]) -> bool:
        """Whether `cells` are one or two lines set in these columns."""
        lines = _group_lines(_to_words(cells))
        if not 0 < len(lines) <= 2:
            return False

        words = [word for line in lines for word in line]
        if not self.is_header_distance(max(word.bottom for word in words)):
            return False

        filled = set()
        for line in lines:
            previous: tuple[_Word, int] | None = None
            for word in sorted(line, key=lambda w: w.left):
                hits = [
                    i
                    for i, (left, right) in enumerate(self.columns)
                    if word.left < right and word.right > left
                ]
                if len(hits) != 1:
                    return False
                if previous is not None and previous[1] != hits[0]:
                    # Two labels, not two words of one sentence.
                    gap = word.left - previous[0].right
                    if gap < MIN_HEADER_GAP * (word.bottom - word.top):
                        return False
                previous = (word, hits[0])
                filled.add(hits[0])
        return len(filled) >= MIN_COLUMNS


def find_aligned_columns(cells: Iterable[TextCell]) -> AlignedColumns | None:
    """The columns of `cells`, or None if they are not the lines of a table.

    `cells` are the words of one cluster, with a top-left origin. Lines of text
    work too, if the backend splits them at the gutters.
    """
    words = _to_words(cells)
    if len(words) < MIN_COLUMNS * MIN_FULL_LINES:
        return None

    lines = _group_lines(words)
    if len(lines) < MIN_FULL_LINES:
        return None

    line_height = median(word.bottom - word.top for word in words)
    columns = _split_at_gutters(lines, MIN_GUTTER_WIDTH * line_height)
    if len(columns) < MIN_COLUMNS:
        return None

    full_lines = []
    for line in lines:
        filled: dict[int, list[_Word]] = {}
        for word in line:
            filled.setdefault(_column_of(word, columns), []).append(word)
        if len(filled) >= MIN_COLUMNS:
            full_lines.append(filled)
    if len(full_lines) < max(MIN_FULL_LINES, MIN_FULL_LINE_SHARE * len(lines)):
        return None

    if not _has_numeric_column(full_lines, len(columns)):
        return None

    tops = [min(word.top for word in line) for line in lines]
    return AlignedColumns(
        columns=tuple(columns),
        line_pitch=median(b - a for a, b in pairwise(tops)),
        bbox=BoundingBox(
            l=min(word.left for word in words),
            t=min(word.top for word in words),
            r=max(word.right for word in words),
            b=max(word.bottom for word in words),
        ),
    )


def _to_words(cells: Iterable[TextCell]) -> list[_Word]:
    words = []
    for cell in cells:
        text = cell.text.strip()
        left, top, right, bottom = ordered_bounds(cell.rect.to_bounding_box())
        if not text or left >= right or top >= bottom:
            continue
        digits = sum(char.isdigit() for char in text)
        words.append(_Word(left, top, right, bottom, digits * 2 >= len(text)))
    return words


def _group_lines(words: Sequence[_Word]) -> list[list[_Word]]:
    """Group words whose vertical centers fall in the same line, top to bottom."""
    lines: list[list[_Word]] = []
    line_bottom = float("-inf")
    for word in sorted(words, key=lambda w: w.top + w.bottom):
        if (word.top + word.bottom) / 2 < line_bottom:
            lines[-1].append(word)
        else:
            lines.append([word])
            line_bottom = word.bottom
    return lines


def _split_at_gutters(lines: Sequence[Sequence[_Word]], min_width: float) -> list[Span]:
    """Split the width of the block where (almost) no line has a word."""
    max_crossing = int(MAX_CROSSING_SHARE * len(lines))

    edges: list[tuple[float, int]] = []
    for line in lines:
        # Join the words of a line that overlap, so that a line counts once.
        end = float("-inf")
        for word in sorted(line, key=lambda w: w.left):
            if word.right <= end:
                continue
            edges += [(max(word.left, end), 1), (word.right, -1)]
            end = word.right
    edges.sort()

    columns: list[Span] = []
    covering = 0
    column_start: float | None = None
    column_end = edges[0][0]
    for x, change in edges:
        was_filled = covering > max_crossing
        covering += change
        is_filled = covering > max_crossing
        if is_filled and not was_filled:
            if column_start is not None and x - column_end >= min_width:
                columns.append((column_start, column_end))
                column_start = None
            if column_start is None:
                column_start = x
        elif was_filled and not is_filled:
            column_end = x
    if column_start is not None:
        columns.append((column_start, column_end))
    return columns


def _column_of(word: _Word, columns: Sequence[Span]) -> int:
    center = (word.left + word.right) / 2
    return min(
        range(len(columns)),
        key=lambda i: max(columns[i][0] - center, center - columns[i][1], 0.0),
    )


def _has_numeric_column(
    full_lines: Sequence[dict[int, list[_Word]]], num_columns: int
) -> bool:
    """Whether numbers fill a column other than the first.

    Names set side by side, such as the author block of a paper, line up as
    well. Numbers in the first column can be the markers of a list.
    """
    for column in range(1, num_columns):
        filled = [line[column] for line in full_lines if column in line]
        numeric = sum(any(word.numeric for word in words) for words in filled)
        if len(filled) >= MIN_FULL_LINES and (
            numeric >= MIN_NUMERIC_SHARE * len(filled)
        ):
            return True
    return False
