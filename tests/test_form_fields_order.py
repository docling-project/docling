# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import random
from itertools import combinations_with_replacement

from docling_core.types.doc import BoundingBox, CoordOrigin

from docling.utils.form_fields import reading_order, text_slots


def _box(
    left: float,
    top: float,
    right: float,
    bottom: float,
    *,
    coord_origin: CoordOrigin = CoordOrigin.TOPLEFT,
) -> BoundingBox:
    return BoundingBox(l=left, t=top, r=right, b=bottom, coord_origin=coord_origin)


def test_reading_order_reads_lines_left_to_right_and_columns_top_down() -> None:
    name, date = _box(10, 10, 40, 20), _box(50, 10, 90, 20)
    below = _box(10, 30, 40, 40)
    other_column = _box(60, 30, 90, 40)
    assert reading_order(name, date) == -1
    assert reading_order(date, name) == 1
    assert reading_order(name, below) == -1
    assert reading_order(name, other_column) == 0


def test_reading_order_zero_height_box_does_not_match_disjoint_rows() -> None:
    # A zero-height box (e.g. a degenerate widget/line bbox) at y=10 must not be
    # treated as sharing a line with boxes far below it.
    zero_height_top = _box(20, 10, 50, 10)
    below_same_col = _box(0, 100, 50, 120)
    below_other_col = _box(200, 100, 250, 120)

    assert reading_order(zero_height_top, below_same_col) == -1
    assert reading_order(below_same_col, zero_height_top) == 1
    assert reading_order(zero_height_top, below_other_col) == 0
    assert reading_order(below_other_col, zero_height_top) == 0

    # Same check in BOTTOMLEFT coordinates (larger y is higher on the page).
    zero_height_top_bl = _box(20, 120, 50, 120, coord_origin=CoordOrigin.BOTTOMLEFT)
    below_same_col_bl = _box(0, 30, 50, 10, coord_origin=CoordOrigin.BOTTOMLEFT)
    assert reading_order(zero_height_top_bl, below_same_col_bl) == -1
    assert reading_order(below_same_col_bl, zero_height_top_bl) == 1


def test_text_between_two_fields_goes_between_them() -> None:
    # Name: [___] / Please write in capitals. / Date: [___]
    name, note, date = _box(10, 10, 90, 20), _box(10, 30, 90, 40), _box(10, 50, 90, 60)
    assert text_slots([note], [name, date]) == [1]


def test_text_slots_with_zero_height_field_keeps_vertical_order() -> None:
    # Zero-height field at the top-right of the column, note below it, date at bottom.
    name = _box(50, 10, 90, 10)
    note = _box(10, 30, 90, 40)
    date = _box(10, 50, 90, 60)
    assert text_slots([note], [name, date]) == [1]


def test_text_slots_match_exhaustive_search() -> None:
    rng = random.Random(4496)

    def box() -> BoundingBox:
        left, top = rng.uniform(0, 80), rng.uniform(0, 80)
        return _box(left, top, left + rng.uniform(2, 40), top + rng.uniform(2, 15))

    for _ in range(400):
        texts = [box() for _ in range(rng.randint(0, 5))]
        fields = [box() for _ in range(rng.randint(0, 5))]

        def cost(slots: tuple[int, ...]) -> int:
            return sum(
                (order < 0 and k < slot) or (order > 0 and k >= slot)
                for text, slot in zip(texts, slots)
                for k, field in enumerate(fields)
                for order in [reading_order(text, field)]
            )

        options = list(
            combinations_with_replacement(range(len(fields) + 1), len(texts))
        )
        least = min(cost(o) for o in options)
        # Ties: the latest slots, compared from the last text backwards.
        expected = max((o for o in options if cost(o) == least), key=lambda o: o[::-1])
        assert tuple(text_slots(texts, fields)) == expected
