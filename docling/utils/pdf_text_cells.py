# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Split PDF text-line cells where their font style changes.

Docling-parse reports a visual line as one text cell even when the line mixes
font styles, for example a bold sentence followed by regular body text on the
same line. The parser's word cells keep the font of each word, so this module
uses them to divide such a line cell at style-run boundaries. Layout clusters
can then take only the runs that belong to their region.
"""

from __future__ import annotations

from collections.abc import Sequence

from docling_core.types.doc import BoundingBox
from docling_core.types.doc.page import (
    BoundingRectangle,
    PdfTextCell,
    TextCell,
)

from docling.datamodel.spatial import BoundingBoxSpatialIndex, has_positive_area

StyleKey = tuple[str, int, int, int, int]


def _style_key(cell: TextCell) -> StyleKey | None:
    if not isinstance(cell, PdfTextCell):
        return None
    return (
        cell.font_name,
        cell.rgba.r,
        cell.rgba.g,
        cell.rgba.b,
        cell.rgba.a,
    )


def _word_spans(
    text: str, words: list[TextCell]
) -> list[tuple[int, int, TextCell]] | None:
    spans: list[tuple[int, int, TextCell]] = []
    cursor = 0
    for word in words:
        position = text.find(word.text, cursor)
        if position < 0 or text[cursor:position].strip():
            return None
        end = position + len(word.text)
        spans.append((position, end, word))
        cursor = end
    if text[cursor:].strip():
        return None
    return spans


def find_style_splits(
    cells: Sequence[TextCell],
    word_cells: Sequence[TextCell],
) -> dict[int, list[TextCell]]:
    """Find layout-only style fragments keyed by the source line position."""
    words = [
        word
        for word in word_cells
        if isinstance(word, PdfTextCell)
        and word.text.strip()
        and has_positive_area(word.rect.to_bounding_box())
    ]
    if not words or not any(isinstance(cell, PdfTextCell) for cell in cells):
        return {}

    word_index = BoundingBoxSpatialIndex()
    words_by_id: dict[int, TextCell] = {}
    for item_id, word in enumerate(words):
        word_index.insert(item_id, word.rect.to_bounding_box())
        words_by_id[item_id] = word

    result: dict[int, list[TextCell]] = {}
    for position, cell in enumerate(cells):
        if not isinstance(cell, PdfTextCell):
            continue
        cell_bbox = cell.rect.to_bounding_box()
        if not has_positive_area(cell_bbox):
            continue

        candidates = [
            words_by_id[item_id]
            for item_id in word_index.intersection(cell_bbox)
            if words_by_id[item_id]
            .rect.to_bounding_box()
            .intersection_over_self(cell_bbox)
            > 0.5
        ]
        candidates.sort(key=lambda word: word.index)
        if len(candidates) < 2:
            continue

        spans = _word_spans(cell.text, candidates)
        if spans is None:
            continue

        groups: list[list[tuple[int, int, TextCell]]] = []
        for span in spans:
            if not groups:
                groups.append([span])
                continue
            previous = groups[-1][-1]
            style = _style_key(span[2])
            previous_style = _style_key(previous[2])
            separator = cell.text[previous[1] : span[0]]
            if style != previous_style and any(char.isspace() for char in separator):
                groups.append([span])
            else:
                groups[-1].append(span)

        if len(groups) == 1:
            continue

        fragments: list[TextCell] = []
        for group in groups:
            fragment_text = cell.text[group[0][0] : group[-1][1]]
            boxes = [word.rect.to_bounding_box() for _, _, word in group]
            if not fragment_text.strip() or not all(
                has_positive_area(box) for box in boxes
            ):
                fragments = []
                break
            try:
                fragment_bbox = BoundingBox.enclosing_bbox(boxes)
            except ValueError:
                fragments = []
                break
            first_word = group[0][2]
            assert isinstance(first_word, PdfTextCell)
            fragments.append(
                cell.model_copy(
                    update={
                        "rect": BoundingRectangle.from_bounding_box(fragment_bbox),
                        "text": fragment_text,
                        "orig": fragment_text,
                        "font_name": first_word.font_name,
                        "font_key": first_word.font_key,
                        "rgba": first_word.rgba,
                    }
                )
            )
        if fragments:
            result[position] = fragments

    return result
