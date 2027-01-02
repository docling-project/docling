# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""The cells of a table, read from the rules drawn on a page.

In a born-digital PDF the rules of a fully ruled table are drawn as stroked
lines or as thin filled rectangles. They say where the table is and what its
rows, columns and merged cells are. All boxes here are in page points with a
top-left origin.

1. Rules: a thin horizontal or vertical box is a rule (`rule_of`). Rules on
   one line that touch are one rule (`join_rules`): generators draw a table's
   borders cell by cell.
2. Grids (`find_grids`): rules that touch, with a closed rectangular outline,
   where every stretch of rule between two crossings is drawn in full or not
   at all. A stretch that is not drawn joins the two places it would part
   into one cell (a span), which must be a rectangle. Anything else (an open
   side, a rule that ends inside a cell) is not a grid.
3. A grid that is a table by itself (`table_from_grid`): at least two rows,
   two columns and four cells; no word lies across a rule; every row and
   every column holds a word, and at least half of the cells do; no cell holds
   more than `MAX_CELL_LINES` lines. A boxed paragraph, a page frame, a row of
   form boxes, crop marks and a chart's gridlines fail one of these. Nor is a
   grid whose cell a filled band parts in two (`divided_by_fill`).
4. A predicted table against its grid (`compare`).

The page is not trusted input. The functions that test rules or words against
each other count those tests on a `WorkBudget` before they make them.
"""

from __future__ import annotations

import itertools
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Literal, NamedTuple

Rect = tuple[float, float, float, float]  # left, top, right, bottom

# A box thinner than this is a rule; a filled box thicker than this is shading.
MAX_RULE_THICKNESS = 3.0
# Shorter marks are ticks and dots, not borders.
MIN_RULE_LENGTH = 4.0
# Rules this close are on one line, an end this close reaches a crossing, and a
# rule this close covers a stretch (a border stops half its width short).
JOIN = 1.5
# Rules closer together than this are a double rule, which is left to the model.
MIN_CELL_SIDE = 4.0
# A word may overhang its cell by this many points to the left or right, and by
# this share of its height above or below: glyph boxes are taller than the ink.
WORD_OVERHANG_X = 1.5
WORD_OVERHANG_Y = 0.35
# Boxes that hold paragraphs are a page laid out in boxes, not a table.
MAX_CELL_LINES = 3
# At least this share of a grid's cells hold a word.
MIN_FILLED_SHARE = 0.5
# A grid of more places (rows times columns) is not read.
MAX_GRID_PLACES = 5_000


class WorkLimitExceeded(Exception):
    """A page needs more work than its `WorkBudget` allows."""


class WorkBudget:
    """The work allowed for one page, counted before it is done."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.used = 0

    def spend(self, steps: int) -> None:
        """Count `steps` that are about to be made; raise when they pass the limit."""
        self.used += steps
        if self.used > self.limit:
            raise WorkLimitExceeded(f"more than {self.limit:,} steps")


class Rule(NamedTuple):
    """A rule: horizontal at y `at` from x `start` to `end`, or vertical the other way."""

    horizontal: bool
    at: float
    start: float
    end: float


class Word(NamedTuple):
    text: str
    box: Rect


class GridCell(NamedTuple):
    row: int
    col: int
    row_span: int
    col_span: int
    rect: Rect


@dataclass(frozen=True)
class RuledGrid:
    """A closed grid of rules: the positions of its lines and its cells in row order."""

    xs: tuple[float, ...]  # vertical lines, left to right
    ys: tuple[float, ...]  # horizontal lines, top to bottom
    cells: tuple[GridCell, ...]

    @property
    def num_rows(self) -> int:
        return len(self.ys) - 1

    @property
    def num_cols(self) -> int:
        return len(self.xs) - 1

    @property
    def rect(self) -> Rect:
        return (self.xs[0], self.ys[0], self.xs[-1], self.ys[-1])

    @cached_property
    def _by_place(self) -> dict[tuple[int, int], GridCell]:
        return {
            (row, col): cell
            for cell in self.cells
            for row in range(cell.row, cell.row + cell.row_span)
            for col in range(cell.col, cell.col + cell.col_span)
        }

    def cell_at(self, x: float, y: float) -> GridCell | None:
        """The cell that holds a point; None outside the grid.

        A point on a rule belongs to the cell above it, or to its left.
        """
        if not (self.xs[0] <= x <= self.xs[-1] and self.ys[0] <= y <= self.ys[-1]):
            return None
        col = max(bisect_left(self.xs, x) - 1, 0)
        row = max(bisect_left(self.ys, y) - 1, 0)
        return self._by_place.get((row, col))

    def cell_of_place(self, row: int, col: int) -> GridCell:
        return self._by_place[(row, col)]


class FilledCell(NamedTuple):
    """A cell of a grid with the text of its words."""

    cell: GridCell
    text: str
    box: Rect  # the union of its words; the cell's rectangle when it holds none
    words: int


class TableCellBox(NamedTuple):
    """A cell of a predicted table: its place, its box (None when it has none) and its text."""

    row: int
    col: int
    row_span: int
    col_span: int
    box: Rect | None
    text: str


Relation = Literal["agrees", "finer", "beyond", "differs"]


class Comparison(NamedTuple):
    relation: Relation
    reason: str = ""


def centre(box: Rect) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def contains(rect: Rect, x: float, y: float) -> bool:
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


# --- 1. rules ----------------------------------------------------------------


def rule_of(box: Rect) -> Rule | None:
    """The rule a thin box draws (a stroked segment or a thin filled rectangle), or None."""
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    if height <= MAX_RULE_THICKNESS and width >= MIN_RULE_LENGTH and width > height:
        return Rule(True, (top + bottom) / 2, left, right)
    if width <= MAX_RULE_THICKNESS and height >= MIN_RULE_LENGTH and height > width:
        return Rule(False, (left + right) / 2, top, bottom)
    return None


def join_rules(rules: Iterable[Rule]) -> list[Rule]:
    """Rules on one line that touch or overlap, as one rule each."""
    joined: list[Rule] = []
    ordered = sorted(rules, key=lambda rule: (rule.horizontal, rule.at, rule.start))
    for horizontal, same_way in itertools.groupby(
        ordered, key=lambda rule: rule.horizontal
    ):
        lines: list[list[Rule]] = []
        for rule in same_way:
            if lines and rule.at - lines[-1][0].at <= JOIN:
                lines[-1].append(rule)
            else:
                lines.append([rule])
        for line in lines:
            at = sum(rule.at for rule in line) / len(line)
            line.sort(key=lambda rule: rule.start)
            start, end = line[0].start, line[0].end
            for rule in line[1:]:
                if rule.start > end + JOIN:
                    joined.append(Rule(horizontal, at, start, end))
                    start = rule.start
                end = max(end, rule.end)
            joined.append(Rule(horizontal, at, start, end))
    return joined


_LineIndex = dict[tuple[bool, int], list[Rule]]


def line_index(rules: Iterable[Rule]) -> _LineIndex:
    """Rules by direction and position, so that the rules near a line are found without a scan."""
    index: _LineIndex = {}
    for rule in rules:
        index.setdefault((rule.horizontal, int(rule.at // JOIN)), []).append(rule)
    return index


def is_cell_shading(fill: Rect, index: _LineIndex, budget: WorkBudget) -> bool:
    """Whether a filled box has a rule along each of its four sides: a cell's background."""
    left, top, right, bottom = fill
    for horizontal, at, start, end in (
        (True, top, left, right),
        (True, bottom, left, right),
        (False, left, top, bottom),
        (False, right, top, bottom),
    ):
        slot = int(at // JOIN)
        near = [
            rule
            for key in (slot - 1, slot, slot + 1)
            for rule in index.get((horizontal, key), ())
        ]
        budget.spend(len(near))
        reach = sum(
            max(min(rule.end, end) - max(rule.start, start), 0.0)
            for rule in near
            if abs(rule.at - at) <= JOIN
        )
        if reach < 0.8 * (end - start):
            return False
    return True


# --- 2. grids ----------------------------------------------------------------


def _groups(rules: Sequence[Rule], budget: WorkBudget) -> list[list[Rule]]:
    """The rules in groups that touch, each of at least four rules.

    A horizontal rule touches a vertical one when each reaches the other's line.
    Only the vertical rules between a horizontal rule's ends are tried, found by
    their position, and they are counted before they are tried.
    """
    parent = list(range(len(rules)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    verticals = sorted(
        (i for i, rule in enumerate(rules) if not rule.horizontal),
        key=lambda i: rules[i].at,
    )
    positions = [rules[i].at for i in verticals]
    for i, across in enumerate(rules):
        if not across.horizontal:
            continue
        first = bisect_left(positions, across.start - JOIN)
        last = bisect_right(positions, across.end + JOIN)
        budget.spend(last - first)
        for j in verticals[first:last]:
            if rules[j].start - JOIN <= across.at <= rules[j].end + JOIN:
                parent[find(i)] = find(j)
    groups: dict[int, list[Rule]] = {}
    for i, rule in enumerate(rules):
        groups.setdefault(find(i), []).append(rule)
    return [group for group in groups.values() if len(group) >= 4]


def _lines(rules: Iterable[Rule]) -> tuple[list[float], list[list[Rule]]]:
    """Rules closer than `JOIN` as one line each, in order: the positions and the rules."""
    lines: list[list[Rule]] = []
    for rule in sorted(rules, key=lambda rule: rule.at):
        if lines and rule.at - lines[-1][-1].at <= JOIN:
            lines[-1].append(rule)
        else:
            lines.append([rule])
    return [sum(rule.at for rule in line) / len(line) for line in lines], lines


def _covered(rules: Sequence[Rule], start: float, end: float) -> bool | None:
    """Whether a line's rules run the whole stretch: True, False (none of it) or None (part)."""
    reach = 0.0
    for rule in rules:
        if rule.start <= start + JOIN and rule.end >= end - JOIN:
            return True
        reach = max(reach, min(rule.end, end) - max(rule.start, start))
    return None if reach > JOIN else False


def _grid_of(group: Sequence[Rule], budget: WorkBudget) -> RuledGrid | None:
    """The grid one group of touching rules draws, or None when it is not one."""
    ys, across = _lines(rule for rule in group if rule.horizontal)
    xs, down = _lines(rule for rule in group if not rule.horizontal)
    rows, cols = len(ys) - 1, len(xs) - 1
    if rows < 2 or cols < 2 or rows * cols > MAX_GRID_PLACES:
        return None
    if min(b - a for a, b in itertools.pairwise(xs)) < MIN_CELL_SIDE:
        return None
    if min(b - a for a, b in itertools.pairwise(ys)) < MIN_CELL_SIDE:
        return None
    for rule in group:  # a rule that reaches outside the outline: more than a grid
        low, high = (xs[0], xs[-1]) if rule.horizontal else (ys[0], ys[-1])
        if rule.start < low - JOIN or rule.end > high + JOIN:
            return None
    parent = list(range(rows * cols))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Each stretch is tried against the rules of its own line, counted first.
    for horizontal, lines, spans, other in (
        (True, across, xs, ys),
        (False, down, ys, xs),
    ):
        for line_no, rules in enumerate(lines):
            for step in range(len(spans) - 1):
                budget.spend(len(rules))
                drawn = _covered(rules, spans[step], spans[step + 1])
                if drawn is None:
                    return None  # a rule that ends inside a cell
                if line_no in (0, len(other) - 1):
                    if not drawn:
                        return None  # the outline is open
                elif not drawn:
                    if horizontal:  # the cells above and below are one
                        a, b = (line_no - 1) * cols + step, line_no * cols + step
                    else:  # the cells left and right are one
                        a, b = step * cols + line_no - 1, step * cols + line_no
                    parent[find(a)] = find(b)
    places: dict[int, list[tuple[int, int]]] = {}
    for row in range(rows):
        for col in range(cols):
            places.setdefault(find(row * cols + col), []).append((row, col))
    cells: list[GridCell] = []
    for members in places.values():
        top = min(row for row, _ in members)
        left = min(col for _, col in members)
        row_span = max(row for row, _ in members) - top + 1
        col_span = max(col for _, col in members) - left + 1
        if row_span * col_span != len(members):
            return None  # a cell that is not a rectangle
        rect = (xs[left], ys[top], xs[left + col_span], ys[top + row_span])
        cells.append(GridCell(top, left, row_span, col_span, rect))
    cells.sort(key=lambda cell: (cell.row, cell.col))
    return RuledGrid(tuple(xs), tuple(ys), tuple(cells))


def find_grids(rules: Sequence[Rule], budget: WorkBudget) -> list[RuledGrid]:
    """The closed grids that joined rules draw, top to bottom."""
    grids = [
        grid
        for group in _groups(rules, budget)
        if (grid := _grid_of(group, budget)) is not None
    ]
    return sorted(grids, key=lambda grid: (grid.ys[0], grid.xs[0]))


# --- 3. a grid that is a table by itself -------------------------------------


def _overhangs(box: Rect, rect: Rect) -> bool:
    """Whether a word's box lies across a rule of its cell."""
    slack = WORD_OVERHANG_Y * (box[3] - box[1])
    return (
        box[0] < rect[0] - WORD_OVERHANG_X
        or box[2] > rect[2] + WORD_OVERHANG_X
        or box[1] < rect[1] - slack
        or box[3] > rect[3] + slack
    )


def inside(box: Rect, rect: Rect) -> bool:
    """Whether a box lies inside a rectangle, with the overhang a word may have."""
    return not _overhangs(box, rect)


def divided_by_fill(grid: RuledGrid, fills: Sequence[Rect], budget: WorkBudget) -> bool:
    """Whether a filled band parts a cell of the grid where no rule is drawn.

    A header band in a dark colour over a row in another parts two rows by
    colour alone, and the grid would read them as one. A band runs across the
    whole width of the cell and ends at least `MIN_CELL_SIDE` inside it; a
    mark or a highlight in a cell does not.
    """
    budget.spend(2 * len(fills))
    for fill in fills:
        x = (fill[0] + fill[2]) / 2
        for y in (fill[1], fill[3]):
            cell = grid.cell_at(x, y)
            if cell is None:
                continue
            left, top, right, bottom = cell.rect
            if (
                fill[0] <= left + JOIN
                and fill[2] >= right - JOIN
                and top + MIN_CELL_SIDE <= y <= bottom - MIN_CELL_SIDE
            ):
                return True
    return False


def _text_lines(words: Sequence[Word]) -> list[list[Word]]:
    """Words in lines, top to bottom, each line left to right."""
    lines: list[list[Word]] = []
    for word in sorted(words, key=lambda word: (centre(word.box)[1], word.box[0])):
        if (
            lines
            and lines[-1][-1].box[1] <= centre(word.box)[1] <= lines[-1][-1].box[3]
        ):
            lines[-1].append(word)
        else:
            lines.append([word])
    return [sorted(line, key=lambda word: word.box[0]) for line in lines]


def table_from_grid(grid: RuledGrid, words: Iterable[Word]) -> list[FilledCell] | str:
    """The grid's cells with their text, or why the grid is not a table by itself.

    One cell per cell of the grid, empty ones included, in row order.
    """
    if len(grid.cells) < 4:
        return "fewer than four cells"
    held: dict[tuple[int, int], list[Word]] = {
        (cell.row, cell.col): [] for cell in grid.cells
    }
    for word in words:
        x, y = centre(word.box)
        if not word.text.strip() or not contains(grid.rect, x, y):
            continue
        cell = grid.cell_at(x, y)
        if cell is None:
            return "a word on a rule"
        if _overhangs(word.box, cell.rect):
            return f"the word {word.text[:20]!r} lies across a rule"
        held[(cell.row, cell.col)].append(word)
    filled: list[FilledCell] = []
    rows_with_text: set[int] = set()
    cols_with_text: set[int] = set()
    for cell in grid.cells:
        mine = held[(cell.row, cell.col)]
        if not mine:
            filled.append(FilledCell(cell, "", cell.rect, 0))
            continue
        lines = _text_lines(mine)
        if len(lines) > MAX_CELL_LINES:
            return f"a cell of more than {MAX_CELL_LINES} lines"
        rows_with_text.update(range(cell.row, cell.row + cell.row_span))
        cols_with_text.update(range(cell.col, cell.col + cell.col_span))
        box = (
            min(word.box[0] for word in mine),
            min(word.box[1] for word in mine),
            max(word.box[2] for word in mine),
            max(word.box[3] for word in mine),
        )
        text = " ".join(word.text.strip() for line in lines for word in line)
        filled.append(FilledCell(cell, text, box, len(mine)))
    if len(rows_with_text) < grid.num_rows or len(cols_with_text) < grid.num_cols:
        return "a row or a column with no word"
    if sum(1 for cell in filled if cell.words) < MIN_FILLED_SHARE * len(filled):
        return "fewer than half of the cells hold a word"
    return filled


# --- 4. a predicted table against its grid -----------------------------------


def compare(
    grid: RuledGrid, filled: Sequence[FilledCell], table: Sequence[TableCellBox]
) -> Comparison:
    """How a predicted table stands to the grid drawn under it.

    It agrees when it has the grid's rows and columns and each cell with text
    lies in its own place of the grid. It is finer when its cells all lie in
    the grid and a place holds two or more (rules round groups of rows only).
    It reaches beyond the grid when a cell lies outside it (a header row drawn
    without rules, or a heading the table took in: the rules do not say
    which). Anything else differs. `filled` is `table_from_grid` of the grid.
    """
    placed = [cell for cell in table if cell.text.strip() and cell.box is not None]
    if not placed:
        return Comparison("differs", "the table has no cell with text and a box")
    holders: dict[tuple[int, int], list[TableCellBox]] = {}
    for cell in placed:
        assert cell.box is not None
        x, y = centre(cell.box)
        if not contains(grid.rect, x, y):
            return Comparison(
                "beyond", f"its cell {cell.text[:30]!r} lies outside the grid"
            )
        place = grid.cell_at(x, y)
        if place is None or _overhangs(cell.box, place.rect):
            return Comparison(
                "differs", f"its cell {cell.text[:30]!r} lies across a rule"
            )
        holders.setdefault((place.row, place.col), []).append(cell)
    for drawn in filled:
        if drawn.words and (drawn.cell.row, drawn.cell.col) not in holders:
            return Comparison(
                "differs", f"the words {drawn.text[:30]!r} are in no cell"
            )
    if any(len(cells) > 1 for cells in holders.values()):
        return Comparison("finer")
    num_rows = max(cell.row + cell.row_span for cell in table)
    num_cols = max(cell.col + cell.col_span for cell in table)
    if (num_rows, num_cols) != (grid.num_rows, grid.num_cols):
        return Comparison(
            "differs",
            f"it has {num_rows} rows and {num_cols} columns, the grid "
            f"{grid.num_rows} and {grid.num_cols}",
        )
    for (row, col), cells in holders.items():
        if (cells[0].row, cells[0].col) != (row, col):
            return Comparison(
                "differs", f"its cell {cells[0].text[:30]!r} is not in its grid place"
            )
    return Comparison("agrees")
