# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Restore logical reading order of bidirectional text extracted from PDFs."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence

_RTL_BIDI_CLASSES = frozenset({"R", "AL"})
_NUMBER_BIDI_CLASSES = frozenset({"EN", "AN"})


def contains_rtl_text(text: str) -> bool:
    """Tell whether text contains a right-to-left character."""
    return any(unicodedata.bidirectional(ch) in _RTL_BIDI_CLASSES for ch in text)


def is_mixed_bidi_text(text: str) -> bool:
    """Tell whether text combines right-to-left letters with LTR letters or numbers."""
    has_rtl = False
    has_other = False
    for ch in text:
        bidi = unicodedata.bidirectional(ch)
        if bidi in _RTL_BIDI_CLASSES:
            has_rtl = True
        elif bidi == "L" or bidi in _NUMBER_BIDI_CLASSES:
            has_other = True
        if has_rtl and has_other:
            return True
    return False


def _cell_class(text: str) -> str | None:
    """Return the first strong or numeric bidi class of a cell's text."""
    for ch in text:
        bidi = unicodedata.bidirectional(ch)
        if bidi in _RTL_BIDI_CLASSES:
            return "R"
        if bidi == "L":
            return "L"
        if bidi in _NUMBER_BIDI_CLASSES:
            return "N"
    return None


def _strong_counts(parts: Sequence[str]) -> tuple[int, int]:
    rtl = 0
    ltr = 0
    for part in parts:
        for ch in part:
            bidi = unicodedata.bidirectional(ch)
            if bidi in _RTL_BIDI_CLASSES:
                rtl += 1
            elif bidi == "L":
                ltr += 1
    return ltr, rtl


def choose_base_direction(
    parts: Sequence[str], *, left_gap: float, right_gap: float, tolerance: float
) -> str:
    """Choose the paragraph direction of a visual line.

    Line alignment against the page margins is the most reliable signal available
    from the extracted cells. Centered or full-width lines fall back to the script
    that dominates their strong characters.
    """
    if left_gap + tolerance < right_gap:
        return "L"
    if right_gap + tolerance < left_gap:
        return "R"
    ltr, rtl = _strong_counts(parts)
    return "R" if rtl > ltr else "L"


def reorder_visual_text(parts: Sequence[str], base_direction: str) -> str:
    """Invert Unicode bidi reordering for visual-order text cells.

    ``parts`` are the text cells of one line in visual left-to-right order.
    Applying the bidi reordering step with each cell's resolved embedding level
    again turns the visual sequence back into logical reading order.
    """
    if not parts:
        return ""
    if base_direction not in ("L", "R"):
        raise ValueError(f"base_direction must be 'L' or 'R', got {base_direction!r}")

    cell_classes = [_cell_class(part) for part in parts]
    influences = [
        "R" if cell_class in ("R", "N") else cell_class for cell_class in cell_classes
    ]

    left_neighbor: list[str | None] = []
    last: str | None = None
    for influence in influences:
        left_neighbor.append(last)
        if influence is not None:
            last = influence

    right_neighbor: list[str | None] = [None] * len(parts)
    last = None
    for index in range(len(parts) - 1, -1, -1):
        right_neighbor[index] = last
        if influences[index] is not None:
            last = influences[index]

    levels: list[int] = []
    for cell_class, left, right in zip(
        cell_classes, left_neighbor, right_neighbor, strict=True
    ):
        if cell_class in ("R", "L"):
            resolved = cell_class
        elif left is not None and left == right:
            resolved = left
        else:
            resolved = base_direction

        if base_direction == "L":
            if cell_class == "R":
                level = 1
            elif cell_class == "N":
                level = 2
            elif cell_class == "L":
                level = 0
            else:
                level = 0 if resolved == "L" else 1
        else:
            if cell_class == "R":
                level = 1
            elif cell_class in ("L", "N"):
                level = 2
            else:
                level = 2 if resolved == "L" else 1
        levels.append(level)

    order = list(range(len(parts)))
    max_level = max(levels, default=0)
    for level in range(max_level, 0, -1):
        index = 0
        while index < len(order):
            if levels[order[index]] >= level:
                end = index + 1
                while end < len(order) and levels[order[end]] >= level:
                    end += 1
                order[index:end] = reversed(order[index:end])
                index = end
            else:
                index += 1

    return "".join(parts[index] for index in order)
