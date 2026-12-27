# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tell the emphasized opening of a paragraph from a section heading.

Some documents set the first sentence of a paragraph in bold or in color. The layout model
often labels the lines of that sentence as a section header, and the rest of the paragraph as
text. The box of the header then ends at a line end, not where the emphasis ends.

The emphasis cannot decide this, because a heading has the same look, and because many PDF
fonts do not name their weight. The line breaks can: a heading ends where its author ended it,
but a line of a paragraph ends only where the next word does not fit. The functions below
therefore read the header and the text as one paragraph only when all of this is true:

1. The text continues the header on the page: same left edge, same text size, and the same
   line pitch as inside the text.
2. The line break between them is a wrap: the first word of the text does not fit in the space
   that is left on the last line of the header.
3. The words read on: the header ends a sentence, or the text starts in lower case.

Each test is conservative. A paragraph that stays split keeps the output of the layout model,
but a heading that is merged into its text is lost from the document structure.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from itertools import pairwise
from statistics import median

from docling_core.types.doc import BoundingBox, DocItemLabel
from docling_core.types.doc.page import TextCell, TextDirection

from docling.datamodel.base_models import Cluster

# Largest difference of the line heights, relative to the height of the text lines.
_HEIGHT_TOLERANCE = 0.15
# Largest difference of the line pitch, relative to the pitch inside the text. The usual extra
# space between two paragraphs, or below a heading, is larger.
_PITCH_TOLERANCE = 0.15
# Largest offset of a line edge, relative to the line height.
_EDGE_TOLERANCE = 0.5
# Smallest shared height of two cells on one line, relative to the lower cell.
_SAME_LINE_OVERLAP = 0.5
# Smallest line count of the text. The column edge and the line pitch are read from it.
_MIN_TEXT_LINES = 2

# A full stop ends a sentence. "?" and ":" also end many headings, so they do not count.
_SENTENCE_END = re.compile(r"[.。．][\"'”’»)\]]*$")  # noqa: RUF001
# "3 ", "2.1 ", "4) ", "(a) ", "B. ", "IV. ", "§ 5": a numbered heading or clause.
_NUMBERING = re.compile(
    r"(?:\d+(?:\.\d+)*[.)]?|\(\w{1,4}\)|[A-Za-z][.)]|[IVXLC]+\.|§)\s"
)


class _Line:
    """The text cells on one visual line."""

    def __init__(self, cell: TextCell, bbox: BoundingBox) -> None:
        self.parts = [(bbox.l, cell.text.strip())]
        self.l, self.t, self.r, self.b = bbox.l, bbox.t, bbox.r, bbox.b

    @property
    def height(self) -> float:
        return self.b - self.t

    @property
    def center(self) -> float:
        return (self.t + self.b) / 2

    @property
    def text(self) -> str:
        return " ".join(text for _, text in sorted(self.parts))

    def holds(self, bbox: BoundingBox) -> bool:
        shared = min(self.b, bbox.b) - max(self.t, bbox.t)
        return shared > _SAME_LINE_OVERLAP * min(self.height, bbox.b - bbox.t)

    def add(self, cell: TextCell, bbox: BoundingBox) -> None:
        self.parts.append((bbox.l, cell.text.strip()))
        self.l, self.t = min(self.l, bbox.l), min(self.t, bbox.t)
        self.r, self.b = max(self.r, bbox.r), max(self.b, bbox.b)


def _read_lines(cells: Sequence[TextCell]) -> list[_Line]:
    """Group cells into lines, top to bottom.

    Returns no lines for text that is not horizontal and left to right, because the line-end
    test does not apply to it.
    """
    boxes: list[tuple[BoundingBox, TextCell]] = []
    for cell in cells:
        if not cell.text.strip():
            continue
        rect = cell.rect
        if (
            cell.text_direction == TextDirection.RIGHT_TO_LEFT
            or abs(rect.r_y1 - rect.r_y0) > abs(rect.r_x1 - rect.r_x0) * 0.05
            or rect.r_x1 <= rect.r_x0
        ):
            return []
        boxes.append((rect.to_bounding_box(), cell))

    lines: list[_Line] = []
    for bbox, cell in sorted(boxes, key=lambda item: item[0].t + item[0].b):
        if lines and lines[-1].holds(bbox):
            lines[-1].add(cell, bbox)
        else:
            lines.append(_Line(cell, bbox))
    return lines


def _next_word_fits(line: _Line, following: _Line, column_right: float) -> bool:
    """Whether the first word of ``following`` fits at the end of ``line``."""
    text = following.text
    word = text.split(maxsplit=1)[0]
    if unicodedata.east_asian_width(word[0]) in "WF":
        # Chinese and Japanese text wraps between characters and has no spaces.
        needed = 1
    else:
        needed = len(word) + 1
    char_width = (following.r - following.l) / len(text)
    return line.r + needed * char_width <= column_right


def _reads_on(header: list[_Line], text: list[_Line]) -> bool:
    """Whether the words of ``text`` continue the words of ``header``."""
    if _NUMBERING.match(header[0].text):
        return False
    return (
        _SENTENCE_END.search(header[-1].text) is not None or text[0].text[0].islower()
    )


def is_paragraph_lead_in(header: Cluster, text: Cluster) -> bool:
    """Whether ``header`` holds the first lines of the paragraph in ``text``.

    Args:
        header: A cluster labelled as a section header, with its cells.
        text: A text cluster on the same page, with its cells.
    """
    # Cheap test first: most pairs on a page are far apart.
    gap = text.bbox.t - header.bbox.b
    if abs(gap) > header.bbox.height or text.bbox.b <= header.bbox.b:
        return False

    header_lines = _read_lines(header.cells)
    text_lines = _read_lines(text.cells)
    if not header_lines or len(text_lines) < _MIN_TEXT_LINES:
        return False
    last, first = header_lines[-1], text_lines[0]

    height = median(line.height for line in text_lines)
    pitch = median(below.center - above.center for above, below in pairwise(text_lines))
    tolerance = _EDGE_TOLERANCE * height
    column_right = max(line.r for line in header_lines + text_lines)
    continues_on_page = (
        abs(median(line.height for line in header_lines) - height)
        <= _HEIGHT_TOLERANCE * height
        and abs(first.center - last.center - pitch) <= _PITCH_TOLERANCE * pitch
        and abs(last.l - min(line.l for line in text_lines)) <= tolerance
        and abs(last.l - first.l) <= tolerance
    )
    return (
        continues_on_page
        and not _next_word_fits(last, first, column_right)
        # A heading that is wider than its text would make the test above trivial.
        and not _next_word_fits(first, text_lines[1], column_right)
        and _reads_on(header_lines, text_lines)
    )


def merge_paragraph_lead_ins(clusters: list[Cluster]) -> list[Cluster]:
    """Merge section headers that are the first lines of a paragraph into its text cluster.

    The text cluster keeps its id, label and confidence. The other clusters, and their order,
    do not change.
    """
    texts = [c for c in clusters if c.label == DocItemLabel.TEXT and c.cells]
    headers = [c for c in clusters if c.label == DocItemLabel.SECTION_HEADER]
    merged_ids: set[int] = set()

    # Bottom to top, so that a lead-in split over two headers is merged completely.
    for header in sorted(headers, key=lambda c: c.bbox.t, reverse=True):
        for text in texts:
            if is_paragraph_lead_in(header, text):
                text.cells = header.cells + text.cells
                text.bbox = BoundingBox.enclosing_bbox([header.bbox, text.bbox])
                merged_ids.add(header.id)
                break

    return [c for c in clusters if c.id not in merged_ids]
