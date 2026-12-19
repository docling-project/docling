# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Grids read from drawn rules (`docling.models.stages.ruled_tables.grid`).

The rules of a born-digital table say what its cells are. These tests hold the
reader to that, and to saying nothing about anything that is not a closed grid
with words in its cells: a boxed paragraph, a row of form boxes, a page frame,
a chart's axes and gridlines, crop marks.
"""

import pytest

from docling.models.stages.ruled_tables.grid import (
    MAX_GRID_PLACES,
    FilledCell,
    Rule,
    RuledGrid,
    TableCellBox,
    Word,
    WorkBudget,
    WorkLimitExceeded,
    compare,
    divided_by_fill,
    find_grids,
    is_cell_shading,
    join_rules,
    line_index,
    rule_of,
    table_from_grid,
)

XS = [60.0, 120.0, 180.0, 240.0]
YS = [100.0, 120.0, 140.0, 160.0]
TEXTS = [["Branch", "Q1", "Q2"], ["North", "plum", ""], ["South", "", "lime"]]


def cell_rules(
    xs: list[float],
    ys: list[float],
    skip: frozenset[tuple[str, int, int]] = frozenset(),
) -> list[Rule]:
    """A grid's borders drawn cell by cell, as generators draw them.

    `skip` leaves out stretches: ("h", i, j) is rule `ys[i]` over column j,
    ("v", i, j) is rule `xs[i]` beside row j.
    """
    rules = [
        Rule(True, y, xs[col], xs[col + 1])
        for row, y in enumerate(ys)
        for col in range(len(xs) - 1)
        if ("h", row, col) not in skip
    ]
    rules += [
        Rule(False, x, ys[row], ys[row + 1])
        for col, x in enumerate(xs)
        for row in range(len(ys) - 1)
        if ("v", col, row) not in skip
    ]
    return rules


def words_at(xs: list[float], ys: list[float], texts: list[list[str]]) -> list[Word]:
    """One word set inside each named cell; an empty string leaves the cell empty."""
    return [
        Word(
            text, (xs[col] + 4, ys[row] + 5, xs[col] + 4 + 6 * len(text), ys[row] + 15)
        )
        for row, line in enumerate(texts)
        for col, text in enumerate(line)
        if text
    ]


def grids_of(rules: list[Rule]) -> list[RuledGrid]:
    return find_grids(join_rules(rules), WorkBudget(1_000_000))


def the_grid(rules: list[Rule]) -> RuledGrid:
    (grid,) = grids_of(rules)
    return grid


def test_thin_boxes_are_rules_and_other_boxes_are_not() -> None:
    assert rule_of((10, 50, 110, 50)) == Rule(True, 50, 10, 110)  # stroked
    assert rule_of((10, 50, 11, 150)) == Rule(False, 10.5, 50, 150)  # thin fill
    assert rule_of((10, 50, 110, 70)) is None  # shading
    assert rule_of((10, 50, 12, 51)) is None  # a dot


def test_cell_by_cell_borders_make_one_grid() -> None:
    grid = the_grid(cell_rules(XS, YS))
    assert (grid.num_rows, grid.num_cols, len(grid.cells)) == (3, 3, 9)
    assert grid.rect == (60, 100, 240, 160)
    # Long rules and borders that stop half a line short of a corner read the same.
    long_rules = [Rule(True, y, XS[0], XS[-1]) for y in YS]
    long_rules += [Rule(False, x, YS[0] + 0.5, YS[-1] - 0.5) for x in XS]
    assert the_grid(long_rules) == grid


def test_a_missing_stretch_joins_two_places_into_one_cell() -> None:
    grid = the_grid(cell_rules(XS, YS, frozenset({("v", 1, 0)})))
    assert (grid.cells[0].row_span, grid.cells[0].col_span) == (1, 2)
    assert len(grid.cells) == 8


@pytest.mark.parametrize(
    "skip",
    [
        # Two missing stretches round one corner make an L-shaped cell.
        frozenset({("v", 1, 0), ("h", 1, 1)}),
        frozenset({("h", 0, 1)}),  # an open side
    ],
)
def test_a_cell_that_is_no_rectangle_or_an_open_side_is_no_grid(
    skip: frozenset[tuple[str, int, int]],
) -> None:
    assert grids_of(cell_rules(XS, YS, skip)) == []


def test_a_rule_that_ends_inside_a_cell_is_no_grid() -> None:
    rules = [*cell_rules(XS, YS), Rule(True, 130, 60, 90)]
    assert grids_of(rules) == []


def test_frames_boxes_and_chart_axes_are_no_grid() -> None:
    frame = cell_rules([20, 580], [20, 780])  # a page frame or a boxed paragraph
    row = cell_rules([60, 120, 180], [100, 120])  # a single ruled row
    boxes = cell_rules([60, 80], [100, 120]) + cell_rules([90, 110], [100, 120])
    axes = [Rule(True, 300, 50, 400), Rule(False, 50, 100, 300)]
    axes += [
        Rule(True, y, 50, 400) for y in (150, 200, 250)
    ]  # gridlines, no right side
    for rules in (frame, row, boxes, axes):
        assert grids_of(rules) == []


def test_two_tables_side_by_side_are_two_grids() -> None:
    grids = grids_of(cell_rules(XS, YS) + cell_rules([300, 360, 420], YS))
    assert [grid.num_cols for grid in grids] == [3, 2]


def test_the_cells_hold_their_words_and_empty_cells_stay() -> None:
    filled = table_from_grid(the_grid(cell_rules(XS, YS)), words_at(XS, YS, TEXTS))
    assert not isinstance(filled, str)
    assert [cell.text for cell in filled] == [text for line in TEXTS for text in line]


def test_a_cell_reads_line_by_line() -> None:
    words = [
        *words_at(XS, YS, TEXTS)[1:],
        Word("New", (64, 101, 82, 109)),
        Word("York", (84, 101, 108, 109)),
        Word("City", (64, 110, 88, 118)),
    ]
    filled = table_from_grid(the_grid(cell_rules(XS, YS)), words)
    assert not isinstance(filled, str)
    assert filled[0].text == "New York City"


def test_a_word_across_a_rule_means_the_rules_are_no_cell_borders() -> None:
    words = [*words_at(XS, YS, TEXTS), Word("across", (100, 105, 140, 115))]
    result = table_from_grid(the_grid(cell_rules(XS, YS)), words)
    assert isinstance(result, str) and "lies across a rule" in result


def test_a_form_of_blank_boxes_is_not_a_table() -> None:
    result = table_from_grid(the_grid(cell_rules(XS, YS)), words_at(XS, YS, [["Name"]]))
    assert result == "a row or a column with no word"


def test_a_grid_of_mostly_empty_cells_is_not_a_table() -> None:
    xs, ys = [60.0, 120.0, 180.0, 240.0, 300.0], [100.0, 120.0, 140.0, 160.0, 180.0]
    diagonal = [
        ["a", "", "", ""],
        ["", "b", "", ""],
        ["", "", "c", ""],
        ["", "", "", "d"],
    ]
    result = table_from_grid(the_grid(cell_rules(xs, ys)), words_at(xs, ys, diagonal))
    assert result == "fewer than half of the cells hold a word"


def test_boxes_that_hold_paragraphs_are_not_a_table() -> None:
    ys = [100.0, 200.0, 300.0]
    words = [Word(f"w{n}", (64, 102 + 12 * n, 90, 110 + 12 * n)) for n in range(5)]
    words += words_at(XS, ys, [["", "b", "c"], ["d", "e", "f"]])
    result = table_from_grid(the_grid(cell_rules(XS, ys)), words)
    assert isinstance(result, str) and "lines" in result


def test_shading_is_a_filled_box_with_a_rule_along_each_side() -> None:
    index = line_index(join_rules(cell_rules(XS, YS)))
    assert is_cell_shading((60, 100, 240, 120), index, WorkBudget(1_000))
    assert not is_cell_shading((70, 105, 100, 115), index, WorkBudget(1_000))


def test_a_filled_band_that_parts_a_cell_makes_the_grid_no_table() -> None:
    # The first row is ruled as one: a dark band over its top half and a pale
    # one under it part it in two by colour alone.
    grid = the_grid(cell_rules(XS, [100.0, 140.0, 160.0, 180.0]))
    shading = [(60.0, 140.0, 120.0, 160.0), (120.0, 140.0, 180.0, 160.0)]
    assert not divided_by_fill(grid, shading, WorkBudget(1_000))
    bands = [(60.0, 100.0, 240.0, 120.0), (60.0, 120.0, 240.0, 140.0)]
    assert divided_by_fill(grid, bands, WorkBudget(1_000))
    # A highlighted word, or a mark as tall as its row, does not run across
    # the cell's width.
    marks = [(64.0, 104.0, 90.0, 114.0), (70.0, 140.5, 85.0, 159.5)]
    assert not divided_by_fill(grid, marks, WorkBudget(1_000))


@pytest.fixture
def grid_and_cells() -> tuple[RuledGrid, list[FilledCell]]:
    grid = the_grid(cell_rules(XS, YS))
    filled = table_from_grid(grid, words_at(XS, YS, TEXTS))
    assert not isinstance(filled, str)
    return grid, filled


def as_predicted(filled: list[FilledCell]) -> list[TableCellBox]:
    return [
        TableCellBox(c.cell.row, c.cell.col, 1, 1, c.box, c.text)
        for c in filled
        if c.words
    ]


def test_a_table_read_right_agrees(
    grid_and_cells: tuple[RuledGrid, list[FilledCell]],
) -> None:
    grid, filled = grid_and_cells
    assert compare(grid, filled, as_predicted(filled)).relation == "agrees"


def test_a_table_with_a_cell_above_the_grid_reaches_beyond_it(
    grid_and_cells: tuple[RuledGrid, list[FilledCell]],
) -> None:
    grid, filled = grid_and_cells
    heading = TableCellBox(0, 0, 1, 3, (60, 70, 160, 85), "Page heading")
    shifted = [cell._replace(row=cell.row + 1) for cell in as_predicted(filled)]
    assert compare(grid, filled, [heading, *shifted]).relation == "beyond"


def test_tables_that_split_or_join_the_drawn_cells_differ_or_are_finer(
    grid_and_cells: tuple[RuledGrid, list[FilledCell]],
) -> None:
    grid, filled = grid_and_cells
    cells = as_predicted(filled)
    extra_column = [*cells, TableCellBox(0, 3, 1, 1, None, "")]
    assert compare(grid, filled, extra_column).relation == "differs"
    joined = [
        TableCellBox(0, 0, 1, 1, (64, 105, 160, 115), "Branch Q1"),
        *(cell for cell in cells if cell.text not in ("Branch", "Q1")),
    ]
    assert compare(grid, filled, joined).relation == "differs"
    missing_row = [cell for cell in cells if cell.row != 2]
    assert compare(grid, filled, missing_row).relation == "differs"
    # Two predicted rows in one drawn row: rules round groups of rows only.
    split = [cell._replace(row=cell.row * 2) for cell in cells]
    split.append(TableCellBox(1, 0, 1, 1, (64, 112, 80, 118), "x"))
    assert compare(grid, filled, split).relation == "finer"


# --- limits: a page is not trusted -------------------------------------------


def test_crossing_rules_are_counted_before_they_are_tried() -> None:
    # A page hatched with 300 by 300 rules: 90,000 crossings to try.
    hatch = [Rule(True, 10.0 + 2 * n, 0, 700) for n in range(300)]
    hatch += [Rule(False, 10.0 + 2 * n, 0, 700) for n in range(300)]
    with pytest.raises(WorkLimitExceeded):
        find_grids(hatch, WorkBudget(50_000))


def test_a_grid_of_too_many_places_is_not_read() -> None:
    side = int(MAX_GRID_PLACES**0.5) + 1
    steps = [10.0 * n for n in range(side + 1)]
    rules = [Rule(True, y, steps[0], steps[-1]) for y in steps]
    rules += [Rule(False, x, steps[0], steps[-1]) for x in steps]
    assert find_grids(rules, WorkBudget(10**9)) == []
