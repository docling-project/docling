# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import ctypes
import logging
import math
import random
from bisect import bisect_left, bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Union

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from docling_core.types.doc import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.page import (
    BoundingRectangle,
    PdfPageBoundaryType,
    PdfPageGeometry,
    SegmentedPdfPage,
    TextCell,
)
from PIL import Image, ImageDraw
from pypdfium2 import PdfTextPage
from pypdfium2._helpers.misc import PdfiumError
from rtree import index

from docling.backend.managed_pdfium_backend import (
    ManagedPdfiumDocumentBackend,
    ManagedPdfiumPageBackend,
)
from docling.backend.pdf_backend import (
    MAX_SHAPE_PRIMITIVES,
    MAX_SHAPE_VERTICES,
    PdfShapePrimitive,
    build_shape_primitive,
    rect_to_display_frame,
)
from docling.datamodel.backend_options import PdfBackendOptions
from docling.exceptions import DocumentLoadError
from docling.utils.locks import pypdfium2_lock
from docling.utils.pdf_outline import _PdfOutlineItem, extract_outline_from_pdfium


def _merge_overlapping_boxes(
    boxes: List[BoundingBox], tolerance: float
) -> List[BoundingBox]:
    """Merge boxes that overlap (within ``tolerance``) into their connected components.

    All boxes must share the top-left origin. An R-tree keeps this near-linear: pages of
    vector art routinely carry thousands of path objects.
    """
    if not boxes:
        return []

    def _query(bbox: BoundingBox) -> tuple[float, float, float, float]:
        return (
            bbox.l - tolerance,
            bbox.t - tolerance,
            bbox.r + tolerance,
            bbox.b + tolerance,
        )

    prop = index.Property()
    prop.dimension = 2
    tree = index.Index(properties=prop)
    for i, bbox in enumerate(boxes):
        tree.insert(i, (bbox.l, bbox.t, bbox.r, bbox.b))

    merged: List[BoundingBox] = []
    visited: set[int] = set()
    for start in range(len(boxes)):
        if start in visited:
            continue

        visited.add(start)
        stack = [start]
        left, top, right, bottom = (
            boxes[start].l,
            boxes[start].t,
            boxes[start].r,
            boxes[start].b,
        )
        while stack:
            current = boxes[stack.pop()]
            left = min(left, current.l)
            top = min(top, current.t)
            right = max(right, current.r)
            bottom = max(bottom, current.b)
            for neighbor in tree.intersection(_query(current)):
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)

        merged.append(
            BoundingBox(
                l=left, t=top, r=right, b=bottom, coord_origin=CoordOrigin.TOPLEFT
            )
        )

    return merged


def get_pdf_page_geometry(
    ppage: pdfium.PdfPage,
    angle: float = 0.0,
    boundary_type: PdfPageBoundaryType = PdfPageBoundaryType.CROP_BOX,
) -> PdfPageGeometry:
    """
    Create PdfPageGeometry from a pypdfium2 PdfPage object.

    Args:
        ppage: pypdfium2 PdfPage object
        angle: Page rotation angle in degrees (default: 0.0)
        boundary_type: The boundary type for the page (default: CROP_BOX)

    Returns:
        PdfPageGeometry with all the different bounding boxes properly set
    """
    with pypdfium2_lock:
        # Get the main bounding box (intersection of crop_box and media_box)
        bbox_tuple = ppage.get_bbox()
        bbox = BoundingBox.from_tuple(bbox_tuple, CoordOrigin.BOTTOMLEFT)

        # Get all the different page boxes from pypdfium2
        media_box_tuple = ppage.get_mediabox()
        crop_box_tuple = ppage.get_cropbox()
        art_box_tuple = ppage.get_artbox()
        bleed_box_tuple = ppage.get_bleedbox()
        trim_box_tuple = ppage.get_trimbox()

        # Convert to BoundingBox objects using existing from_tuple method
        # pypdfium2 returns (x0, y0, x1, y1) in PDF coordinate system (bottom-left origin)
        # Use bbox as fallback when specific box types are not defined
        media_bbox = (
            BoundingBox.from_tuple(media_box_tuple, CoordOrigin.BOTTOMLEFT)
            if media_box_tuple
            else bbox
        )
        crop_bbox = (
            BoundingBox.from_tuple(crop_box_tuple, CoordOrigin.BOTTOMLEFT)
            if crop_box_tuple
            else bbox
        )
        art_bbox = (
            BoundingBox.from_tuple(art_box_tuple, CoordOrigin.BOTTOMLEFT)
            if art_box_tuple
            else bbox
        )
        bleed_bbox = (
            BoundingBox.from_tuple(bleed_box_tuple, CoordOrigin.BOTTOMLEFT)
            if bleed_box_tuple
            else bbox
        )
        trim_bbox = (
            BoundingBox.from_tuple(trim_box_tuple, CoordOrigin.BOTTOMLEFT)
            if trim_box_tuple
            else bbox
        )

        return PdfPageGeometry(
            angle=angle,
            rect=BoundingRectangle.from_bounding_box(bbox),
            boundary_type=boundary_type,
            art_bbox=art_bbox,
            bleed_bbox=bleed_bbox,
            crop_bbox=crop_bbox,
            media_bbox=media_bbox,
            trim_bbox=trim_bbox,
        )


_rect_to_display_frame = rect_to_display_frame


def _rect_to_pdf_frame(
    rect: tuple[float, float, float, float],
    rotation: int,
    page_size: Size,
    origin: tuple[float, float],
) -> tuple[float, float, float, float]:
    """Map a rect from the rotated display frame back to the unrotated frame.

    Inverse of :func:`_rect_to_display_frame`, needed whenever coordinates are
    handed back to PDFium (e.g. ``PdfTextPage.get_text_bounded()``), which only
    understands the unrotated frame.

    Args:
        rect: ``(x0, y0, x1, y1)`` in the display frame, bottom-left origin.
        rotation: page rotation in degrees (``PdfPage.get_rotation()``).
        page_size: page size in the display frame (``get_size()``).
        origin: lower-left corner of the visible page box in the unrotated
            frame (``PdfPage.get_bbox()[:2]``).

    Returns:
        ``(x0, y0, x1, y1)`` in the unrotated frame, bottom-left origin.
    """
    x0, y0, x1, y1 = rect
    if rotation == 90:
        x0, y0, x1, y1 = (page_size.height - y1, x0, page_size.height - y0, x1)
    elif rotation == 180:
        x0, y0, x1, y1 = (
            page_size.width - x1,
            page_size.height - y1,
            page_size.width - x0,
            page_size.height - y0,
        )
    elif rotation == 270:
        x0, y0, x1, y1 = (y0, page_size.width - x1, y1, page_size.width - x0)
    ox, oy = origin
    return (x0 + ox, y0 + oy, x1 + ox, y1 + oy)


if TYPE_CHECKING:
    from docling.datamodel.document import InputDocument

# PDFium has no character for a hyphen that ends a line: FPDFText_GetUnicode
# returns STX (U+0002) and FPDFText_GetText returns U+FFFE. The glyph on the page
# is the hyphen, so the text shows it, as the docling-parse backend does.
_LINE_FINAL_HYPHEN_TEXT = {0x02: "-", 0xFFFE: "-"}
_LINE_FINAL_HYPHEN_UNITS = {code: ord("-") for code in _LINE_FINAL_HYPHEN_TEXT}

_log = logging.getLogger(__name__)


# Resolve pypdfium2 major version
# pypdfium2 5.x renamed PdfObject.get_pos() -> get_bounds()
_PYPDFIUM2_MAJOR_VERSION = int(version("pypdfium2").split(".")[0])

# PDF 32000 text rendering modes that paint no ink, matching the filter docling-parse
# applies natively when answering content-intersection queries.
_INVISIBLE_TEXT_RENDER_MODES = frozenset(
    {pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE, pdfium_c.FPDF_TEXTRENDERMODE_CLIP}
)


@dataclass(frozen=True)
class _PageChars:
    """The characters of a PDFium text page, to select them by area.

    ``PdfTextPage.get_text_bounded()`` selects every character whose box touches
    the query rect. In tightly set lines the boxes of neighbouring lines overlap:
    descenders (g, j, p, y, ą, ę) reach down into the next line and accents on
    capitals (Ó, Ś, Ć, Ź) reach up into the previous one. A query for one line then
    also returns these letters of its neighbours. ``text_in_rect`` selects a
    character only when the centre of its box lies in the rect, and builds the
    text with the same spacing and line-break rules as PDFium.

    Attributes:
        units: UTF-16 code unit of each character, by PDFium character index,
            with a line-final hyphen restored from U+0002 or U+FFFE.
        baselines: y of each character's origin, by PDFium character index.
        centres: ``(y, x, index)`` of the box centre of each character whose box
            is not empty, sorted by y.
        centre_ys: The y of each entry in ``centres``, for bisection.
    """

    units: list[int]
    baselines: list[float]
    centres: list[tuple[float, float, int]]
    centre_ys: list[float]

    @classmethod
    def from_text_page(cls, text_page: PdfTextPage) -> "_PageChars":
        """Read every character of ``text_page``. The caller holds the PDFium lock."""
        units: list[int] = []
        baselines: list[float] = []
        centres: list[tuple[float, float, int]] = []
        origin_x = ctypes.c_double()
        origin_y = ctypes.c_double()
        for char_index in range(text_page.count_chars()):
            unit = pdfium_c.FPDFText_GetUnicode(text_page.raw, char_index)
            units.append(_LINE_FINAL_HYPHEN_UNITS.get(unit, unit))
            pdfium_c.FPDFText_GetCharOrigin(
                text_page.raw, char_index, origin_x, origin_y
            )
            baselines.append(origin_y.value)
            left, bottom, right, top = text_page.get_charbox(char_index)
            # PDFium never selects a character with an empty box (e.g. a
            # generated line break), so it gets no centre here.
            if right > left and top > bottom:
                centres.append(((bottom + top) / 2, (left + right) / 2, char_index))
        centres.sort()
        return cls(
            units=units,
            baselines=baselines,
            centres=centres,
            centre_ys=[y for y, _, _ in centres],
        )

    def text_in_rect(self, rect: tuple[float, float, float, float]) -> str:
        """Text of the characters whose box centre lies in ``rect``.

        Args:
            rect: ``(left, bottom, right, top)`` in the unrotated PDF frame, as
                ``PdfTextPage.get_text_bounded()`` takes it.

        Returns:
            The text in character order. As in ``FPDFText_GetBoundedText``, a
            space that directly follows a selected character is kept, and CRLF
            separates selected characters on different baselines.
        """
        left, bottom, right, top = rect
        candidates = self.centres[
            bisect_left(self.centre_ys, bottom) : bisect_right(self.centre_ys, top)
        ]
        selected = {char_index for _, x, char_index in candidates if left <= x <= right}
        if not selected:
            return ""

        first = min(selected)
        pieces: list[str] = []
        kept_previous = False
        # PDFium walks the page from its first character: the characters before
        # `first` are not selected, so they request a line break.
        line_break = first > 0
        line_y = 0.0
        for char_index in range(first, min(max(selected) + 2, len(self.units))):
            unit = self.units[char_index]
            if char_index in selected:
                if (
                    line_break
                    and not kept_previous
                    and self.baselines[char_index] != line_y
                ):
                    line_y = self.baselines[char_index]
                    if pieces:
                        pieces.append("\r\n")
                kept_previous = True
                line_break = False
                if unit:
                    pieces.append(chr(unit))
            elif unit == ord(" "):
                if kept_previous:
                    pieces.append(" ")
                    kept_previous = False
                    line_break = False
            else:
                kept_previous = False
                line_break = True
        # A character outside the BMP arrives as two surrogate code units.
        return (
            "".join(pieces)
            .encode("utf-16-le", "surrogatepass")
            .decode("utf-16-le", "ignore")
        )


class PyPdfiumPageBackend(ManagedPdfiumPageBackend):
    def __init__(
        self,
        pdfium_doc: pdfium.PdfDocument,
        document_hash: str,
        page_no: int,
    ):
        super().__init__()
        self._page_no = page_no
        # Note: lock applied by the caller
        self.valid = True  # No better way to tell from pypdfium.
        self._ppage: pdfium.PdfPage | None = None
        try:
            self._ppage = pdfium_doc[page_no]
        except PdfiumError:
            _log.info(
                f"An exception occurred when loading page {page_no} of document {document_hash}.",
                exc_info=True,
            )
            self.valid = False
        self.text_page: Optional[PdfTextPage] = None
        self._seg_page: Optional[SegmentedPdfPage] = None
        # Page-object bboxes keyed by FPDF_PAGEOBJ_* type. Each type's list is built
        # on its first request by ``_get_object_bucket`` and then shared by every
        # object-rect query, so a caller that only asks for images never pays for
        # the text or path objects.
        self._object_index: dict[int, List[tuple[BoundingBox, bool]]] = {}

    def is_valid(self) -> bool:
        return self.valid

    @property
    def page_no(self) -> int:
        return self._page_no + 1

    def _require_page(self) -> pdfium.PdfPage:
        assert self._ppage is not None, "Page backend was unloaded."
        return self._ppage

    def _compute_text_cells(self) -> List[TextCell]:
        """Compute text cells from pypdfium."""
        with pypdfium2_lock:
            page = self._require_page()
            if not self.text_page:
                self.text_page = page.get_textpage()
            rotation = page.get_rotation()
            origin = page.get_bbox()[:2]

        cells = []
        cell_counter = 0

        page_size = self.get_size()

        with pypdfium2_lock:
            chars = _PageChars.from_text_page(self.text_page)
            for i in range(self.text_page.count_rects()):
                rect = self.text_page.get_rect(i)
                text_piece = chars.text_in_rect(rect)
                # `rect` is in the unrotated frame, `page_size` in the rotated
                # display frame: bring the rect over before converting origin.
                x0, y0, x1, y1 = _rect_to_display_frame(
                    rect, rotation, page_size, origin
                )
                cells.append(
                    TextCell(
                        index=cell_counter,
                        text=text_piece,
                        orig=text_piece,
                        from_ocr=False,
                        rect=BoundingRectangle.from_bounding_box(
                            BoundingBox(
                                l=x0,
                                b=y0,
                                r=x1,
                                t=y1,
                                coord_origin=CoordOrigin.BOTTOMLEFT,
                            )
                        ).to_top_left_origin(page_size.height),
                    )
                )
                cell_counter += 1

        # PyPdfium2 produces very fragmented cells, with sub-word level boundaries, in many PDFs.
        # The cell merging code below is to clean this up.
        def merge_horizontal_cells(
            cells: List[TextCell],
            horizontal_threshold_factor: float = 1.0,
            vertical_threshold_factor: float = 0.5,
        ) -> List[TextCell]:
            if not cells:
                return []

            def group_rows(cells: List[TextCell]) -> List[List[TextCell]]:
                rows = []
                current_row = [cells[0]]
                row_top = cells[0].rect.to_bounding_box().t
                row_bottom = cells[0].rect.to_bounding_box().b
                row_height = cells[0].rect.to_bounding_box().height

                for cell in cells[1:]:
                    vertical_threshold = row_height * vertical_threshold_factor
                    bbox = cell.rect.to_bounding_box()
                    if (
                        abs(bbox.t - row_top) <= vertical_threshold
                        and abs(bbox.b - row_bottom) <= vertical_threshold
                    ) or (
                        # PDFium boxes a punctuation run tightly on the baseline,
                        # so its edges miss the row's, though it sits inside it.
                        # Words beside a taller cell (rotated label, drop cap) sit
                        # inside it too, so only runs without letters or digits.
                        bbox.t >= row_top
                        and bbox.b <= row_bottom
                        and not any(ch.isalnum() for ch in cell.text)
                    ):
                        current_row.append(cell)
                        row_top = min(row_top, cell.rect.to_bounding_box().t)
                        row_bottom = max(row_bottom, cell.rect.to_bounding_box().b)
                        row_height = row_bottom - row_top
                    else:
                        rows.append(current_row)
                        current_row = [cell]
                        row_top = cell.rect.to_bounding_box().t
                        row_bottom = cell.rect.to_bounding_box().b
                        row_height = cell.rect.to_bounding_box().height

                if current_row:
                    rows.append(current_row)

                return rows

            def merge_row(row: List[TextCell]) -> List[TextCell]:
                merged = []
                current_group = [row[0]]

                for cell in row[1:]:
                    prev_cell = current_group[-1]
                    prev_bbox = prev_cell.rect.to_bounding_box()
                    bbox = cell.rect.to_bounding_box()
                    avg_height = (prev_cell.rect.height + bbox.height) / 2
                    # Gap on either side: a run set left of the previous one
                    # (right-to-left text) must not merge across a wide gap.
                    gap = max(bbox.l - prev_bbox.r, prev_bbox.l - bbox.r)
                    if gap <= avg_height * horizontal_threshold_factor:
                        current_group.append(cell)
                    else:
                        merged.append(merge_group(current_group))
                        current_group = [cell]

                if current_group:
                    merged.append(merge_group(current_group))

                return merged

            def merge_group(group: List[TextCell]) -> TextCell:
                if len(group) == 1:
                    return group[0]

                merged_bbox = BoundingBox(
                    l=min(cell.rect.to_bounding_box().l for cell in group),
                    t=min(cell.rect.to_bounding_box().t for cell in group),
                    r=max(cell.rect.to_bounding_box().r for cell in group),
                    b=max(cell.rect.to_bounding_box().b for cell in group),
                )

                bbox = merged_bbox.to_bottom_left_origin(page_size.height)
                # Cells are stored in the display frame; PDFium only understands
                # the unrotated one, so undo the rotation before querying it.
                pdf_rect = _rect_to_pdf_frame(
                    bbox.as_tuple(), rotation, page_size, origin
                )
                merged_text = chars.text_in_rect(pdf_rect)

                return TextCell(
                    index=group[0].index,
                    text=merged_text,
                    orig=merged_text,
                    rect=BoundingRectangle.from_bounding_box(merged_bbox),
                    from_ocr=False,
                )

            rows = group_rows(cells)
            merged_cells = [cell for row in rows for cell in merge_row(row)]

            for i, cell in enumerate(merged_cells, 1):
                cell.index = i

            return merged_cells

        return merge_horizontal_cells(cells)

    def _get_object_bucket(self, obj_type: int) -> List[tuple[BoundingBox, bool]]:
        """Return the bbox list for the page objects of ``obj_type``, building it once.

        Each list holds ``(bbox, invisible_text)`` pairs, where ``bbox`` is already in
        the rotated display frame with a top-left origin and ``invisible_text`` flags
        text objects drawn in a no-ink rendering mode. Only the requested type is
        walked, so the cost and retained memory of a page scale with the object types
        a caller actually asks for. Because page rotation and size are fixed for a
        loaded page, a list is valid for the page's whole lifetime; the memo is cleared
        in ``_close_native_page``.

        ``pypdfium2_lock`` is not reentrant, so ``get_size`` (which takes the lock
        itself) runs before the block. The memo is re-checked and written inside the
        block, so concurrent callers sharing a page backend build each list once.
        Callers iterate the returned list with the lock released.

        Args:
            obj_type: an ``FPDF_PAGEOBJ_*`` constant.

        Returns:
            The cached ``(bbox, invisible_text)`` list for ``obj_type``.
        """
        bucket = self._object_index.get(obj_type)
        if bucket is not None:
            return bucket

        page_size = self.get_size()  # acquires the lock; must be outside the block

        with pypdfium2_lock:
            bucket = self._object_index.get(obj_type)
            if bucket is not None:
                return bucket

            bucket = []
            page = self._require_page()
            rotation = page.get_rotation()
            origin = page.get_bbox()[:2]
            for obj in page.get_objects(filter=[obj_type]):
                invisible = (
                    obj_type == pdfium_c.FPDF_PAGEOBJ_TEXT
                    and pdfium_c.FPDFTextObj_GetTextRenderMode(obj.raw)
                    in _INVISIBLE_TEXT_RENDER_MODES
                )

                if _PYPDFIUM2_MAJOR_VERSION >= 5:
                    pos = obj.get_bounds()  # pypdfium2 >= 5.x
                else:
                    pos = obj.get_pos()  # pypdfium2 <= 4.x
                pos = _rect_to_display_frame(pos, rotation, page_size, origin)

                bbox = BoundingBox.from_tuple(
                    pos, origin=CoordOrigin.BOTTOMLEFT
                ).to_top_left_origin(page_height=page_size.height)
                bucket.append((bbox, invisible))

            self._object_index[obj_type] = bucket

        return bucket

    def _object_rects(
        self, obj_type: int, *, skip_invisible_text: bool = False
    ) -> Iterable[BoundingBox]:
        """Yield the bboxes of the page objects of ``obj_type``, in top-left origin.

        Served from the per-type list kept by ``_get_object_bucket``, so repeated
        calls do not re-walk the page. With ``skip_invisible_text``, text objects
        drawn in a rendering mode that paints no ink are left out, matching what
        docling-parse does natively.
        """
        for bbox, invisible in self._get_object_bucket(obj_type):
            if skip_invisible_text and invisible:
                continue
            yield bbox

    def get_bitmap_rects(self, scale: float = 1) -> Iterable[BoundingBox]:
        AREA_THRESHOLD = 0  # 32 * 32

        for cropbox in self._object_rects(pdfium_c.FPDF_PAGEOBJ_IMAGE):
            if cropbox.area() > AREA_THRESHOLD:
                yield cropbox.scaled(scale=scale)

    def get_embedded_image(
        self, bbox: BoundingBox, *, overlap_threshold: float = 0.8
    ) -> Image.Image | None:
        page_size = self.get_size()
        probe = bbox.to_top_left_origin(page_height=page_size.height)

        with pypdfium2_lock:
            page = self._require_page()
            image_objects = []
            for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]):
                obj_bbox = BoundingBox.from_tuple(
                    _rect_to_display_frame(
                        obj.get_bounds(),
                        page.get_rotation(),
                        page_size,
                        page.get_bbox()[:2],
                    ),
                    origin=CoordOrigin.BOTTOMLEFT,
                ).to_top_left_origin(page_height=page_size.height)
                image_objects.append((obj_bbox, obj))

            candidates = [
                (obj_bbox, obj)
                for obj_bbox, obj in image_objects
                if probe.intersection_over_self(obj_bbox) >= overlap_threshold
                and obj_bbox.intersection_over_self(probe) >= overlap_threshold
            ]
            if len(candidates) != 1:
                return None

            candidate_bbox, image_object = candidates[0]
            # Reject any overlapping page object that could alter the image.
            for obj in page.get_objects():
                obj_bbox = BoundingBox.from_tuple(
                    _rect_to_display_frame(
                        obj.get_bounds(),
                        page.get_rotation(),
                        page_size,
                        page.get_bbox()[:2],
                    ),
                    origin=CoordOrigin.BOTTOMLEFT,
                ).to_top_left_origin(page_height=page_size.height)
                if max(candidate_bbox.l, obj_bbox.l) < min(
                    candidate_bbox.r, obj_bbox.r
                ) and max(candidate_bbox.t, obj_bbox.t) < min(
                    candidate_bbox.b, obj_bbox.b
                ):
                    if (
                        obj.type != pdfium_c.FPDF_PAGEOBJ_IMAGE
                        or obj.get_bounds() != image_object.get_bounds()
                    ):
                        return None

            bitmap = image_object.get_bitmap(render=True, scale_to_original=True)
            try:
                image = bitmap.to_pil().copy()
            finally:
                bitmap.close()

        return image

    def has_content_in(
        self,
        *,
        bbox: BoundingBox,
        chars: bool = False,
        shapes: bool = True,
        bitmaps: bool = True,
    ) -> Optional[bool]:
        """Best-effort content-intersection test built from page-object bboxes.

        pypdfium2 exposes no clip state, so this approximates the docling-parse query: an
        object counts as intersecting when its bounding box does, even if the object is
        clipped away or fully transparent. Text rendering mode is the one visibility signal
        it does expose, and invisible text is skipped just like docling-parse does.
        """
        if not self.valid:
            return False

        page_size = self.get_size()
        probe = bbox.to_top_left_origin(page_height=page_size.height)

        obj_types = []
        if shapes:
            obj_types.append(pdfium_c.FPDF_PAGEOBJ_PATH)
        if bitmaps:
            obj_types.append(pdfium_c.FPDF_PAGEOBJ_IMAGE)
        if chars:
            obj_types.append(pdfium_c.FPDF_PAGEOBJ_TEXT)

        for obj_type in obj_types:
            for rect in self._object_rects(obj_type, skip_invisible_text=True):
                # Plain overlap, so that degenerate (zero-area) rules still count.
                if (
                    rect.l <= probe.r
                    and probe.l <= rect.r
                    and rect.t <= probe.b
                    and probe.t <= rect.b
                ):
                    return True

        return False

    def get_connected_shape_bounding_boxes(
        self, *, tolerance: float = 0.0
    ) -> Optional[List[BoundingBox]]:
        """Best-effort connected shape regions, merged from path-object bboxes.

        Unlike the docling-parse implementation this sees neither clip state nor stroke
        width, so the regions are the union of raw path bounding boxes.
        """
        if not self.valid:
            return []

        return _merge_overlapping_boxes(
            list(self._object_rects(pdfium_c.FPDF_PAGEOBJ_PATH)), tolerance
        )

    def get_shape_primitives(self) -> Optional[list[PdfShapePrimitive]]:
        """Extract per-subpath geometry and paint summaries from PDFium path objects."""
        if not self.valid:
            return []

        page_size = self.get_size()
        primitives: list[PdfShapePrimitive] = []
        vertex_count = 0

        fill_mode = ctypes.c_int()
        stroke_flag = ctypes.c_int()
        stroke_width = ctypes.c_float()
        fr, fg, fb, fa = (
            ctypes.c_uint(),
            ctypes.c_uint(),
            ctypes.c_uint(),
            ctypes.c_uint(),
        )
        sr, sg, sb, sa = (
            ctypes.c_uint(),
            ctypes.c_uint(),
            ctypes.c_uint(),
            ctypes.c_uint(),
        )
        matrix = pdfium_c.FS_MATRIX()
        px, py = ctypes.c_float(), ctypes.c_float()

        with pypdfium2_lock:
            page = self._require_page()
            obj_count = pdfium_c.FPDFPage_CountObjects(page.raw)
            if obj_count > MAX_SHAPE_PRIMITIVES:
                path_count = 0
                for i in range(obj_count):
                    if (
                        pdfium_c.FPDFPageObj_GetType(
                            pdfium_c.FPDFPage_GetObject(page.raw, i)
                        )
                        == pdfium_c.FPDF_PAGEOBJ_PATH
                    ):
                        path_count += 1
                        if path_count > MAX_SHAPE_PRIMITIVES:
                            return None
            rotation = page.get_rotation()
            origin = page.get_bbox()[:2]

            for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_PATH]):
                pdfium_c.FPDFPath_GetDrawMode(obj.raw, fill_mode, stroke_flag)
                has_fill = fill_mode.value != pdfium_c.FPDF_FILLMODE_NONE
                has_stroke = bool(stroke_flag.value)
                if not has_fill and not has_stroke:
                    continue

                fill_rgb = (0, 0, 0)
                if has_fill:
                    if pdfium_c.FPDFPageObj_GetFillColor(obj.raw, fr, fg, fb, fa):
                        has_fill = fa.value > 0
                        fill_rgb = (int(fr.value), int(fg.value), int(fb.value))

                has_matrix = bool(pdfium_c.FPDFPageObj_GetMatrix(obj.raw, matrix))
                effective_lw = 0.0
                if has_stroke:
                    if pdfium_c.FPDFPageObj_GetStrokeColor(obj.raw, sr, sg, sb, sa):
                        has_stroke = sa.value > 0
                if has_stroke:
                    pdfium_c.FPDFPageObj_GetStrokeWidth(obj.raw, stroke_width)
                    scale = (
                        max(
                            math.hypot(matrix.a, matrix.b),
                            math.hypot(matrix.c, matrix.d),
                        )
                        if has_matrix
                        else 1.0
                    )
                    effective_lw = stroke_width.value * scale

                if not has_fill and not has_stroke:
                    continue

                n_segs = pdfium_c.FPDFPath_CountSegments(obj.raw)
                if n_segs <= 0:
                    continue
                vertex_count += n_segs
                if vertex_count > MAX_SHAPE_VERTICES:
                    return None

                subpaths: list[tuple[list[tuple[float, float]], bool, bool]] = []
                cur_pts: list[tuple[float, float]] = []
                cur_closed = False
                cur_curve = False

                for seg_idx in range(n_segs):
                    seg = pdfium_c.FPDFPath_GetPathSegment(obj.raw, seg_idx)
                    seg_type = pdfium_c.FPDFPathSegment_GetType(seg)
                    pdfium_c.FPDFPathSegment_GetPoint(seg, px, py)
                    x, y = float(px.value), float(py.value)
                    if has_matrix:
                        x, y = (
                            matrix.a * x + matrix.c * y + matrix.e,
                            matrix.b * x + matrix.d * y + matrix.f,
                        )
                    is_close = bool(pdfium_c.FPDFPathSegment_GetClose(seg))

                    if seg_type == pdfium_c.FPDF_SEGMENT_MOVETO:
                        if cur_pts:
                            subpaths.append((cur_pts, cur_closed, cur_curve))
                        cur_pts = [(x, y)]
                        cur_closed = is_close
                        cur_curve = False
                    elif seg_type == pdfium_c.FPDF_SEGMENT_LINETO:
                        cur_pts.append((x, y))
                        if is_close:
                            cur_closed = True
                    elif seg_type == pdfium_c.FPDF_SEGMENT_BEZIERTO:
                        cur_pts.append((x, y))
                        cur_curve = True
                        if is_close:
                            cur_closed = True
                    else:
                        cur_pts.append((x, y))
                        cur_curve = True

                if cur_pts:
                    subpaths.append((cur_pts, cur_closed, cur_curve))

                if len(primitives) + len(subpaths) > MAX_SHAPE_PRIMITIVES:
                    return None

                raw_bounds: tuple[float, float, float, float] | None = None
                if len(subpaths) == 1 and subpaths[0][2]:
                    if _PYPDFIUM2_MAJOR_VERSION >= 5:
                        raw_bounds = obj.get_bounds()
                    else:
                        raw_bounds = obj.get_pos()

                for pts, closed, has_curve in subpaths:
                    prim = build_shape_primitive(
                        pts,
                        closed=closed,
                        has_curve=has_curve,
                        filled=has_fill,
                        stroked=has_stroke,
                        fill_rgb=fill_rgb,
                        line_width=effective_lw,
                        rotation=rotation,
                        page_size=page_size,
                        origin=origin,
                        raw_bounds=raw_bounds,
                    )
                    if prim is not None:
                        primitives.append(prim)

        return primitives

    def get_text_in_rect(self, bbox: BoundingBox) -> str:
        with pypdfium2_lock:
            page = self._require_page()
            if not self.text_page:
                self.text_page = page.get_textpage()
            rotation = page.get_rotation()
            origin = page.get_bbox()[:2]

        page_size = self.get_size()

        if bbox.coord_origin != CoordOrigin.BOTTOMLEFT:
            bbox = bbox.to_bottom_left_origin(page_size.height)

        # `bbox` is expressed in the rotated display frame, PDFium expects the
        # unrotated one.
        pdf_rect = _rect_to_pdf_frame(bbox.as_tuple(), rotation, page_size, origin)

        with pypdfium2_lock:
            text_piece = self.text_page.get_text_bounded(*pdf_rect)

        return text_piece.translate(_LINE_FINAL_HYPHEN_TEXT)

    def get_segmented_page(self) -> Optional[SegmentedPdfPage]:
        if not self.valid:
            return None

        # Cached like the docling-parse backends do: rebuilding meant re-running
        # the whole text extraction, and callers reach for this once per table.
        if self._seg_page is None:
            text_cells = self._compute_text_cells()

            # Get the PDF page geometry from pypdfium2
            dimension = get_pdf_page_geometry(self._require_page())

            # Create SegmentedPdfPage
            self._seg_page = SegmentedPdfPage(
                dimension=dimension,
                textline_cells=text_cells,
                char_cells=[],
                word_cells=[],
                has_textlines=len(text_cells) > 0,
                has_words=False,
                has_chars=False,
            )
        return self._seg_page

    def get_text_cells(self) -> Iterable[TextCell]:
        return self._compute_text_cells()

    def get_page_image(
        self, scale: float = 1, cropbox: Optional[BoundingBox] = None
    ) -> Image.Image:
        page_size = self.get_size()

        if not cropbox:
            cropbox = BoundingBox(
                l=0,
                r=page_size.width,
                t=0,
                b=page_size.height,
                coord_origin=CoordOrigin.TOPLEFT,
            )
            padbox = BoundingBox(
                l=0, r=0, t=0, b=0, coord_origin=CoordOrigin.BOTTOMLEFT
            )
        else:
            padbox = cropbox.to_bottom_left_origin(page_size.height).model_copy()
            padbox.r = page_size.width - padbox.r
            padbox.t = page_size.height - padbox.t

        with pypdfium2_lock:
            bitmap = self._require_page().render(
                scale=scale * 1.5,
                rotation=0,  # no additional rotation
                crop=padbox.as_tuple(),
            )
            image = bitmap.to_pil().copy()
            bitmap.close()
        # We resize the image from 1.5x the given scale to make it sharper.
        image = image.resize(
            size=(round(cropbox.width * scale), round(cropbox.height * scale))
        )

        return image

    def get_size(self) -> Size:
        with pypdfium2_lock:
            page = self._require_page()
            return Size(width=page.get_width(), height=page.get_height())

    def _close_native_page(self) -> None:
        with pypdfium2_lock:
            if self.text_page is not None:
                self.text_page.close()
            if self._ppage is not None:
                self._ppage.close()

        self.text_page = None
        self._ppage = None
        self._seg_page = None
        self._object_index = {}


class PyPdfiumDocumentBackend(ManagedPdfiumDocumentBackend):
    def __init__(
        self,
        in_doc: "InputDocument",
        path_or_stream: Union[BytesIO, Path],
        options: Optional[PdfBackendOptions] = None,
    ):
        if options is None:
            options = PdfBackendOptions()
        super().__init__(in_doc, path_or_stream, options)

        password = (
            self.options.password.get_secret_value() if self.options.password else None
        )
        try:
            with pypdfium2_lock:
                self._pdoc = pdfium.PdfDocument(self.path_or_stream, password=password)
        except PdfiumError as e:
            raise DocumentLoadError(
                f"pypdfium could not load document with hash {self.document_hash}"
            ) from e

    def page_count(self) -> int:
        with pypdfium2_lock:
            return len(self._pdoc)

    def load_page(self, page_no: int) -> PyPdfiumPageBackend:
        with pypdfium2_lock:
            return PyPdfiumPageBackend(self._pdoc, self.document_hash, page_no)

    def is_valid(self) -> bool:
        return self.page_count() > 0

    def get_document_outline(self) -> list[_PdfOutlineItem]:
        """Extract the PDF outline from the pypdfium2 document (title, depth, page, position)."""
        if self._pdoc is None:
            return []
        return extract_outline_from_pdfium(self._pdoc)

    def _close_native_document(self) -> None:
        with pypdfium2_lock:
            if self._pdoc is not None:
                self._pdoc.close()
                self._pdoc = None
