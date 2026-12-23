# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import ClassVar, Optional, Set, Union

from docling_core.types.doc import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.page import SegmentedPdfPage, TextCell
from PIL import Image

from docling.backend.abstract_backend import PaginatedDocumentBackend
from docling.datamodel.backend_options import PdfBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.utils.pdf_outline import _PdfOutlineItem

_AXIS_ALIGN_TOL = 1e-2
# Hard safety limits when inspecting raw vector subpaths on untrusted PDFs.
# Exceeding them returns `None` so callers fall back to connected shape boxes.
MAX_SHAPE_PRIMITIVES = 50_000
MAX_SHAPE_VERTICES = 200_000


@dataclass(frozen=True)
class PdfShapePrimitive:
    """Geometry and paint summary of a single PDF path subpath.

    Attributes:
        bbox: Painted bounds of the subpath in display space, top-left origin.
        is_closed_axis_rect: True when the subpath consists strictly of straight
            axis-aligned segments forming a single closed rectangle (no curves,
            no diagonals).
        is_axis_line: True when the subpath is a single straight horizontal or
            vertical line segment (no curves, no diagonals).
        filled: True when the path is painted with a non-zero-alpha fill.
        stroked: True when the path is painted with a non-zero-alpha stroke.
        fill_rgb: ``(r, g, b)`` fill color in 0..255 when ``filled`` is True.
        line_width: Effective stroke width in display points (0.0 when unstroked).
    """

    bbox: BoundingBox
    is_closed_axis_rect: bool
    is_axis_line: bool
    filled: bool
    stroked: bool
    fill_rgb: tuple[int, int, int] = (0, 0, 0)
    line_width: float = 0.0


def rect_to_display_frame(
    rect: tuple[float, float, float, float],
    rotation: int,
    page_size: Size,
    origin: tuple[float, float],
) -> tuple[float, float, float, float]:
    """Map a rect from the page's unrotated frame to its rotated display frame.

    Args:
        rect: ``(x0, y0, x1, y1)`` in the unrotated frame, bottom-left origin.
        rotation: page rotation in degrees (multiple of 90).
        page_size: page size in the display frame.
        origin: lower-left corner of the visible page box in the unrotated frame.

    Returns:
        ``(x0, y0, x1, y1)`` in the display frame, bottom-left origin.
    """
    x0, y0, x1, y1 = rect
    ox, oy = origin
    x0, y0, x1, y1 = x0 - ox, y0 - oy, x1 - ox, y1 - oy
    if rotation == 90:
        return (y0, page_size.height - x1, y1, page_size.height - x0)
    elif rotation == 180:
        return (
            page_size.width - x1,
            page_size.height - y1,
            page_size.width - x0,
            page_size.height - y0,
        )
    elif rotation == 270:
        return (page_size.width - y1, x0, page_size.width - y0, x1)
    return (x0, y0, x1, y1)


def _dedupe_consecutive_points(
    points: list[tuple[float, float]], tol: float = _AXIS_ALIGN_TOL
) -> list[tuple[float, float]]:
    if not points:
        return []
    deduped = [points[0]]
    for x, y in points[1:]:
        px, py = deduped[-1]
        if abs(x - px) > tol or abs(y - py) > tol:
            deduped.append((x, y))
    return deduped


def _distinct_coords(values: Iterable[float], tol: float = _AXIS_ALIGN_TOL) -> int:
    sorted_vals = sorted(values)
    if not sorted_vals:
        return 0
    count = 1
    prev = sorted_vals[0]
    for v in sorted_vals[1:]:
        if v - prev > tol:
            count += 1
            prev = v
    return count


def classify_subpath_points(
    points: list[tuple[float, float]],
    *,
    closed: bool,
    has_curve: bool,
) -> tuple[bool, bool]:
    """Return ``(is_closed_axis_rect, is_axis_line)`` for one subpath's vertices."""
    if has_curve or len(points) < 2:
        return False, False

    pts = _dedupe_consecutive_points(points)
    if len(pts) < 2:
        return False, False

    if len(pts) == 2:
        dx = abs(pts[1][0] - pts[0][0])
        dy = abs(pts[1][1] - pts[0][1])
        is_line = (dx <= _AXIS_ALIGN_TOL and dy > _AXIS_ALIGN_TOL) or (
            dy <= _AXIS_ALIGN_TOL and dx > _AXIS_ALIGN_TOL
        )
        return False, is_line

    # A degenerate zero-height or zero-width rectangle (e.g. `50 100 200 0 re S`)
    # folds onto a single horizontal or vertical segment.
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    dx_span = max(xs) - min(xs)
    dy_span = max(ys) - min(ys)
    if (dx_span <= _AXIS_ALIGN_TOL and dy_span > _AXIS_ALIGN_TOL) or (
        dy_span <= _AXIS_ALIGN_TOL and dx_span > _AXIS_ALIGN_TOL
    ):
        return False, True

    starts_equals_end = (
        abs(pts[-1][0] - pts[0][0]) <= _AXIS_ALIGN_TOL
        and abs(pts[-1][1] - pts[0][1]) <= _AXIS_ALIGN_TOL
    )
    if not (closed or starts_equals_end):
        return False, False

    ring = pts[:-1] if starts_equals_end else pts
    if len(ring) != 4:
        return False, False

    for i in range(4):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % 4]
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        if not (
            (dx <= _AXIS_ALIGN_TOL and dy > _AXIS_ALIGN_TOL)
            or (dy <= _AXIS_ALIGN_TOL and dx > _AXIS_ALIGN_TOL)
        ):
            return False, False

    is_rect = (
        _distinct_coords(p[0] for p in ring) == 2
        and _distinct_coords(p[1] for p in ring) == 2
    )
    return is_rect, False


def build_shape_primitive(
    points: list[tuple[float, float]],
    *,
    closed: bool,
    has_curve: bool,
    filled: bool,
    stroked: bool,
    fill_rgb: tuple[int, int, int],
    line_width: float,
    rotation: int,
    page_size: Size,
    origin: tuple[float, float],
    raw_bounds: tuple[float, float, float, float] | None = None,
) -> Optional[PdfShapePrimitive]:
    """Build a display-space :class:`PdfShapePrimitive` from a subpath's vertices."""
    if not points and raw_bounds is None:
        return None

    safe_lw = (
        line_width
        if (stroked and math.isfinite(line_width) and line_width > 0)
        else 0.0
    )
    if raw_bounds is not None:
        min_x, min_y, max_x, max_y = raw_bounds
    else:
        half_lw = safe_lw / 2.0
        min_x = min(p[0] for p in points) - half_lw
        max_x = max(p[0] for p in points) + half_lw
        min_y = min(p[1] for p in points) - half_lw
        max_y = max(p[1] for p in points) + half_lw

    if not all(math.isfinite(v) for v in (min_x, min_y, max_x, max_y)):
        return None

    display_rect = rect_to_display_frame(
        (min_x, min_y, max_x, max_y), rotation, page_size, origin
    )
    bbox = BoundingBox.from_tuple(
        display_rect, origin=CoordOrigin.BOTTOMLEFT
    ).to_top_left_origin(page_height=page_size.height)
    is_rect, is_line = classify_subpath_points(
        points, closed=closed, has_curve=has_curve
    )
    return PdfShapePrimitive(
        bbox=bbox,
        is_closed_axis_rect=is_rect,
        is_axis_line=is_line,
        filled=filled,
        stroked=stroked,
        fill_rgb=fill_rgb,
        line_width=safe_lw,
    )


class PdfPageBackend(ABC):
    @property
    @abstractmethod
    def page_no(self) -> int:
        pass

    @abstractmethod
    def get_text_in_rect(self, bbox: BoundingBox) -> str:
        pass

    @abstractmethod
    def get_segmented_page(self) -> Optional[SegmentedPdfPage]:
        pass

    @abstractmethod
    def get_text_cells(self) -> Iterable[TextCell]:
        pass

    def get_visible_text_cells(self) -> Optional[list[TextCell]]:
        """Return the subset of `get_text_cells()` that actually paints ink on the page.

        Text drawn in a rendering mode that paints nothing (PDF 32000 modes 3 and 7) is left out
        `None` means this backend cannot tell visible from invisible text at all
        """
        return None

    @abstractmethod
    def get_bitmap_rects(self, scale: float = 1) -> Iterable[BoundingBox]:
        """Return bitmap bounds in 72-DPI document coordinates, scaled by ``scale``."""

    def get_embedded_image(
        self, bbox: BoundingBox, *, overlap_threshold: float = 0.8
    ) -> Optional[Image.Image]:
        """Return a directly extracted image when ``bbox`` contains one safe image."""
        return None

    def has_content_in(
        self,
        *,
        bbox: BoundingBox,
        chars: bool = False,
        shapes: bool = True,
        bitmaps: bool = True,
    ) -> Optional[bool]:
        """`True` if any visible element of an enabled category overlaps bbox, else `False`

        `None` means this backend cannot answer the query at all, as distinct from `False`, which
        means it looked and found no intersecting content.
        """
        return None

    def get_shape_lines(
        self,
        *,
        horizontal: bool = True,
        vertical: bool = True,
        tolerance: float = 1e-3,
    ) -> Optional[list[BoundingBox]]:
        """Return the visible horizontal and/or vertical stroked shape segments.

        Boxes use top-left origin.
        Segments are returned as degenerate (zero-height or zero-width) boxes with top-left
        origin. `None` means this backend cannot answer the query at all
        """
        return None

    def get_connected_shape_bounding_boxes(
        self, *, tolerance: float = 0.0
    ) -> Optional[list[BoundingBox]]:
        """Return the bboxes of visible shapes merged by overlapping bboxes.

        Boxes use top-left origin. `None` means this backend cannot answer the query at
        all, as distinct from an empty list, which means it looked and found no shapes.
        """
        return None

    def get_thin_shape_boxes(
        self, *, max_thickness: float
    ) -> Optional[list[BoundingBox]]:
        """Return the boxes of painted shapes no thicker than `max_thickness`.

        Rules drawn as thin filled rectangles, which `get_shape_lines` (strokes
        only) misses. Boxes use top-left origin. `None` means this backend cannot
        answer the query at all.
        """
        return None

    def get_shape_primitives(self) -> Optional[list[PdfShapePrimitive]]:
        """Return per-subpath geometry and paint summaries for visible page shapes.

        Boxes use top-left origin in display space. `None` means this backend
        cannot expose per-subpath details (or exceeded safety limits), as
        distinct from an empty list, which means the page has no shapes.
        """
        return None

    @abstractmethod
    def get_page_image(
        self, scale: float = 1, cropbox: Optional[BoundingBox] = None
    ) -> Image.Image:
        """Render a logical page region at ``scale`` pixels per document point."""

    @abstractmethod
    def get_size(self) -> Size:
        """Return the page size in 72-DPI document points."""

    @abstractmethod
    def is_valid(self) -> bool:
        pass

    def get_error_message(self) -> str:
        """Why this page is not valid, when the backend knows.

        Returns an empty string by default, and for a page that parsed fine.
        """
        return ""

    @abstractmethod
    def unload(self):
        pass


class PdfDocumentBackend(PaginatedDocumentBackend):
    supports_random_page_access: ClassVar[bool] = True

    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: Union[BytesIO, Path],
        options: Optional[PdfBackendOptions] = None,
    ):
        if options is None:
            options = PdfBackendOptions()
        super().__init__(in_doc, path_or_stream, options)
        self.options: PdfBackendOptions

        if self.input_format not in self.supported_formats():
            raise RuntimeError(
                f"Incompatible file format {self.input_format} was passed to a PdfDocumentBackend. Valid format are {','.join(self.supported_formats())}."
            )

    @abstractmethod
    def load_page(self, page_no: int) -> PdfPageBackend:
        pass

    @abstractmethod
    def page_count(self) -> int:
        pass

    def iter_pages(self) -> Iterator[PdfPageBackend]:
        for page_index in range(self.page_count()):
            yield self.load_page(page_index)

    def cancel(self) -> None:
        """Request cancellation of pending page work without waiting for it."""

    def get_document_outline(self) -> list[_PdfOutlineItem]:
        """Return the PDF bookmark / table-of-contents outline.

        A flat, document-ordered list where each entry carries its own depth (``level``). The
        default returns an empty list; PDFium-backed backends override this with the real
        outline. Backends without an embedded outline (e.g. OCR/image) keep the default.
        """
        return []

    @classmethod
    def supported_formats(cls) -> Set[InputFormat]:
        return {InputFormat.PDF}

    @classmethod
    def supports_pagination(cls) -> bool:
        return True


def iter_pdf_page_backends(
    backend: PdfDocumentBackend, page_nos: Iterable[int]
) -> Iterator[PdfPageBackend]:
    """Yield requested page backends, identified by absolute one-based page number.

    The caller owns each yielded backend. Unrequested pages and a yielded page
    abandoned by closing the iterator are unloaded here.
    """
    if backend.supports_random_page_access:
        for page_no in page_nos:
            page_backend = backend.load_page(page_no - 1)
            try:
                yield page_backend
            except GeneratorExit:
                page_backend.unload()
                raise
        return

    remaining_page_nos = set(page_nos)
    if not remaining_page_nos:
        return
    for page_backend in backend.iter_pages():
        if page_backend.page_no not in remaining_page_nos:
            page_backend.unload()
            continue

        remaining_page_nos.remove(page_backend.page_no)
        try:
            yield page_backend
        except GeneratorExit:
            page_backend.unload()
            raise
        if not remaining_page_nos:
            return
