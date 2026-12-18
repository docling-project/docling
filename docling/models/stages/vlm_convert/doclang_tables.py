# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import math
import re
import unicodedata
from collections import defaultdict
from itertools import pairwise
from typing import cast

from docling_core.types.doc import (
    BoundingBox,
    DoclingDocument,
    ImageRef,
    PictureItem,
    ProvenanceItem,
    RichTableCell,
    TableCell,
    TableData,
    TableItem,
)
from docling_core.types.doc.page import PdfTextCell, TextCell
from docling_core.utils.settings import settings

from docling.datamodel.base_models import Page
from docling.datamodel.spatial import BoundingBoxSpatialIndex
from docling.models.base_ocr_model import is_invisible
from docling.models.stages.vlm_convert.doclang_pictures import _PICTURE_SCALE, _capture
from docling.utils.image_utils import check_image_pixels
from docling.utils.text_normalization import cell_text_lines, normalize_extracted_text
from docling.utils.text_quality import is_broken_text_layer

_log = logging.getLogger(__name__)
_Rules = dict[float, list[tuple[float, float]]]


def _rules(lines: list[BoundingBox], box: BoundingBox, *, vertical: bool) -> _Rules:
    # A DocLang location is quantized to the page grid. Recover the actual border positions.
    rules: _Rules = defaultdict(list)
    for line in lines:
        if (
            line.l < box.l - 4
            or line.r > box.r + 4
            or line.t < box.t - 4
            or line.b > box.b + 4
        ):
            continue
        if vertical and line.height >= 3:
            rules[round(line.l, 1)].append((line.t, line.b))
        elif not vertical and line.width >= 3:
            rules[round(line.t, 1)].append((line.l, line.r))
    for segments in rules.values():
        segments.sort()
    return rules


def _covers(segments: list[tuple[float, float]], start: float, end: float) -> bool:
    cursor = start
    for left, right in segments:
        if left > cursor + 1:
            break
        cursor = max(cursor, right)
        if cursor >= end - 1:
            return True
    return False


def _grid(lines: list[BoundingBox], box: BoundingBox) -> TableData | None:
    horizontal = _rules(lines, box, vertical=False)
    vertical = _rules(lines, box, vertical=True)
    rows = sorted(
        y
        for y, segments in horizontal.items()
        if sum(right - left for left, right in segments) >= box.width * 0.5
    )
    if len(rows) < 3 or abs(rows[0] - box.t) > 4 or abs(rows[-1] - box.b) > 4:
        return None
    # Use the header to distinguish column rules from long strokes inside diagrams.
    cols = sorted(
        x for x, segments in vertical.items() if _covers(segments, rows[0], rows[1])
    )
    if len(cols) < 3 or abs(cols[0] - box.l) > 4 or abs(cols[-1] - box.r) > 4:
        return None
    if (len(rows) - 1) * (len(cols) - 1) > settings.max_table_cells:
        return None
    if any(b - a < 3 for axis in (rows, cols) for a, b in pairwise(axis)):
        return None
    cells: list[TableCell] = []
    previous: dict[tuple[int, int], TableCell] = {}
    for i, (top, bottom) in enumerate(pairwise(rows)):
        edges = [j for j, x in enumerate(cols) if _covers(vertical[x], top, bottom)]
        if not edges or edges[0] != 0 or edges[-1] != len(cols) - 1:
            return None
        current = {}
        for start, end in pairwise(edges):
            left, right = cols[start], cols[end]
            key = (start, end)
            if _covers(horizontal[top], left, right):
                cell = TableCell(
                    start_row_offset_idx=i,
                    end_row_offset_idx=i + 1,
                    start_col_offset_idx=start,
                    end_col_offset_idx=end,
                    col_span=end - start,
                    column_header=i == 0,
                    text="",
                    bbox=BoundingBox(l=left, t=top, r=right, b=bottom),
                )
                cells.append(cell)
            else:
                if key not in previous or any(
                    min(right, stop) - max(left, begin) > 1
                    for begin, stop in horizontal[top]
                ):
                    return None
                cell = previous[key]
                assert cell.bbox is not None
                cell.bbox.b = bottom
                cell.row_span += 1
                cell.end_row_offset_idx = i + 1
            current[key] = cell
        previous = current
    if not _covers(horizontal[rows[-1]], cols[0], cols[-1]):
        return None
    return TableData(num_rows=len(rows) - 1, num_cols=len(cols) - 1, table_cells=cells)


def _stacked_symbols(words: list[TextCell]) -> bool:
    if len(words) < 2 or not all(len(w.text.strip()) == 1 for w in words):
        return False
    boxes = [word.rect.to_bounding_box() for word in words]
    return max(box.t for box in boxes) - min(box.t for box in boxes) > max(
        box.height for box in boxes
    )


def _cell_label(words: list[TextCell]) -> str:
    text = normalize_extracted_text(" ".join(cell_text_lines(words)))
    if (
        len(words) == 1
        and isinstance(words[0], PdfTextCell)
        and re.search(r"(?:^|[+/])MSBM\d+$", words[0].font_name)
        and re.fullmatch(r"[A-Z][+-]?", text)
    ):
        prefix = "" if text[0] in "CHNPQRZ" else "MATHEMATICAL "
        letter = unicodedata.lookup(prefix + "DOUBLE-STRUCK CAPITAL " + text[0])
        return letter + text[1:].translate(str.maketrans("+-", "\u207a\u207b"))
    return text


def _reconstruct(
    page: Page,
    doc: DoclingDocument,
    table: TableItem,
    lines: list[BoundingBox],
    max_pixels: int,
) -> None:
    assert page.size is not None and page._backend is not None
    if len(table.prov) != 1:
        return
    box = table.prov[0].bbox.to_top_left_origin(page.size.height)
    grid = _grid(lines, box)
    if grid is None:
        return
    parsed = page._backend.get_segmented_page()
    if parsed is None or not parsed.word_cells:
        return
    words = parsed.word_cells
    locations = BoundingBoxSpatialIndex()
    for i, word in enumerate(words):
        if word.text.strip() and not is_invisible(word):
            locations.insert(
                i, word.rect.to_bounding_box().to_top_left_origin(page.size.height)
            )
    images: dict[int, ImageRef] = {}
    for index, cell in enumerate(grid.table_cells):
        assert cell.bbox is not None
        bounds = cell.bbox
        selected = [
            words[i]
            for i in sorted(locations.intersection(bounds))
            if words[i]
            .rect.to_bounding_box()
            .to_top_left_origin(page.size.height)
            .intersection_over_self(bounds)
            > 0.75
        ]
        cell.text = _cell_label(selected)
        # Inset the probe and crop so grid lines alone never count as graphics.
        interior = BoundingBox(
            l=bounds.l + 0.8, t=bounds.t + 0.8, r=bounds.r - 0.8, b=bounds.b - 0.8
        )
        if not _stacked_symbols(selected) and not page._backend.has_content_in(
            bbox=interior.to_bottom_left_origin(page.size.height)
        ):
            continue
        check_image_pixels(
            (
                math.ceil(interior.width * _PICTURE_SCALE),
                math.ceil(interior.height * _PICTURE_SCALE),
            ),
            max_pixels,
        )
        image = _capture(page, interior)
        if image is None or image.pil_image is None:
            return
        low, high = cast(tuple[int, int], image.pil_image.convert("L").getextrema())
        if high - low >= 24:
            images[index] = image
    labels = " ".join(
        cell.text for i, cell in enumerate(grid.table_cells) if i not in images
    )
    if not images or not labels.strip() or is_broken_text_layer(labels):
        return
    old_groups = [
        c.ref.resolve(doc)
        for c in table.data.table_cells
        if isinstance(c, RichTableCell)
    ]
    if any(group.parent != table.get_ref() for group in old_groups):
        return
    table.data = grid
    if old_groups:
        doc.delete_items(node_items=old_groups)
    for index, image in images.items():
        cell = grid.table_cells[index]
        assert cell.bbox is not None
        picture = doc.add_picture(
            image=image,
            parent=table,
            prov=ProvenanceItem(
                page_no=table.prov[0].page_no, bbox=cell.bbox, charspan=(0, 0)
            ),
        )
        grid.table_cells[index] = RichTableCell(
            **cell.model_dump(), ref=picture.get_ref()
        )
    _log.info(
        "Page %s: reconstructed %sx%s table with %s diagram cells",
        page.page_no,
        grid.num_rows,
        grid.num_cols,
        len(images),
    )


def relink_table_diagrams(document: DoclingDocument) -> None:
    for table in document.tables:
        pictures = [
            picture
            for child in table.children
            if isinstance(picture := child.resolve(document), PictureItem)
            and len(picture.prov) == 1
        ]
        if not pictures:
            continue
        by_box = {pic.prov[0].bbox.as_tuple(): pic for pic in pictures}
        cells = [
            cell for cell in table.data.table_cells if isinstance(cell, RichTableCell)
        ]
        if len(by_box) != len(pictures) or len(cells) != len(pictures):
            continue
        # Concatenation can reuse a page-local picture ID while renumbering the next cell.
        if {cell.bbox.as_tuple() for cell in cells if cell.bbox} == by_box.keys():
            for cell in cells:
                assert cell.bbox is not None
                cell.ref = by_box[cell.bbox.as_tuple()].get_ref()


def restore_table_diagrams(
    page: Page, document: DoclingDocument, max_pixels: int
) -> None:
    if not document.tables or page._backend is None or page.size is None:
        return
    lines = page._backend.get_shape_lines()
    if lines:
        for table in document.tables:
            _reconstruct(page, document, table, lines, max_pixels)
