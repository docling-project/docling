# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Printed words of a page, for key texts finer than the layout's text lines.

A key is often a part of a text line: two keys on one line
("Name ____ Date of birth ____"), or a key glued to the fill run that
marks its blank ("Address:______"). The words of the parsed page, with their
fill runs marked, let the classifier propose such keys.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# Characters of fill runs: underscores, dot leaders and ellipses.
FILL_CHARS = "_.…·‥"
_RUN = re.compile(f"[{re.escape(FILL_CHARS)}]+")

# (left, top, right, bottom), top-left origin.
Box = tuple[float, float, float, float]


def _is_fill_run(run: str) -> bool:
    return (
        run.count("_") >= 3
        or len(run) >= 4
        or run.count("…") >= 2
        or run.count("‥") >= 2
    )


def fill_runs(text: str) -> list[tuple[int, int]]:
    """Start and end of every fill run in a word."""
    return [m.span() for m in _RUN.finditer(text) if _is_fill_run(m.group())]


def trim(text: str, box: Box) -> tuple[str, Box] | None:
    """A word without its fill runs, or None when only fill is left.

    The box keeps the horizontal share of the kept characters; fonts are close
    to monospace at the scale of one word. A word without fill comes back
    unchanged.
    """
    runs = fill_runs(text)
    if not runs:
        return text, box
    segments, start = [], 0
    for a, b in runs:
        segments.append((start, a))
        start = b
    segments.append((start, len(text)))
    kept = [(a, b) for a, b in segments if any(c.isalnum() for c in text[a:b])]
    if not kept:
        return None
    first, last = kept[0][0], kept[-1][1]
    while first < last and text[first].isspace():
        first += 1
    n = len(text)
    left, top, right, bottom = box
    width = right - left
    trimmed = " ".join(text[a:b].strip() for a, b in kept if text[a:b].strip())
    return trimmed, (
        round(left + width * first / n, 3),
        top,
        round(left + width * last / n, 3),
        bottom,
    )


@dataclass(frozen=True)
class Word:
    """One printed word: its key text and box, without fill runs."""

    text: str
    box: Box
    raw: Box  # The whole word, fill included.
    fill: bool  # Only a fill run: it bridges gaps but is never key text.
    trimmed: bool  # A fill run was cut off the word.
    line: int | None  # Index of the first text line holding the word.


@dataclass
class PageText:
    words: list[Word]
    lines: list[list[int]]  # Word indices of each text line, in page order.
    h: float  # Median word height.
    centres: np.ndarray  # Centre of each word's whole box, one row per word.


def page_text(words: Sequence[tuple[str, Box, bool]], lines: Sequence[Box]) -> PageText:
    """Printed words and text lines of a page.

    ``words`` are (text, box, painted) per word cell, in the parser's order;
    a painted word is a widget's own appearance (a prefilled value or a check
    mark) and is left out. ``lines`` are the text line boxes: a line holds the
    words whose centre it contains and that no earlier line holds, and lines
    that hold none are dropped.
    """
    kept = [
        (text, box)
        for text, box, painted in words
        if not painted and text.strip() and box[2] > box[0] and box[3] > box[1]
    ]
    members = _line_members([box for _, box in kept], lines)
    line_of = {i: k for k, ids in enumerate(members) for i in ids}
    out = []
    for i, (text, box) in enumerate(kept):
        cut = trim(text, box)
        if cut is None:
            out.append(Word(text, box, box, True, False, line_of.get(i)))
        else:
            out.append(Word(cut[0], cut[1], box, False, cut[0] != text, line_of.get(i)))
    heights = sorted(box[3] - box[1] for _, box in kept)
    h = heights[len(heights) // 2] if heights else 10.0
    centres = np.array(
        [((w.raw[0] + w.raw[2]) / 2, (w.raw[1] + w.raw[3]) / 2) for w in out],
        dtype=np.float64,
    ).reshape(-1, 2)
    return PageText(out, members, h, centres)


def _line_members(boxes: Sequence[Box], lines: Sequence[Box]) -> list[list[int]]:
    """Per text line, the indices of the boxes whose centre it contains, ascending.

    A box belongs to the first line that contains it, so overlapping lines
    (text printed many times at one place) do not multiply the words. Lines
    that contain none are left out. The centres are sorted by height once, so
    each line only looks at the centres within its own top and bottom.
    """
    if not boxes:
        return []
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    order = np.argsort(cy, kind="stable")
    ys, xs = cy[order], cx[order]
    taken = np.zeros(len(b), dtype=bool)
    out = []
    for line in lines:
        lo = np.searchsorted(ys, line[1], side="left")
        hi = np.searchsorted(ys, line[3], side="right")
        ids = order[lo:hi]
        inside = (xs[lo:hi] >= line[0]) & (xs[lo:hi] <= line[2]) & ~taken[ids]
        if inside.any():
            taken[ids[inside]] = True
            out.append(np.sort(ids[inside]).tolist())
    return out
