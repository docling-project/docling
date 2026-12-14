# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""PDF backend on docling-pdf, the successor of docling-parse.

The text cells stay in docling-pdf's native columns. A page's cell lists are
`TextCellSequence`s over those columns, so a cell becomes a `PdfTextCell` only
when Docling reads it: all line cells, few word cells.
"""

from __future__ import annotations

import copy
import logging
import sys
from collections.abc import Iterable, Iterator
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union, cast

import numpy as np
from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    ImageRef,
    ImageRefMode,
    Size,
)
from docling_core.types.doc.page import (
    BitmapResource,
    BoundingRectangle,
    PdfCellRenderingMode,
    PdfHyperlink,
    PdfPageBoundaryType,
    PdfPageGeometry,
    PdfTextCell,
    PdfWidget,
    SegmentedPdfPage,
    TextCell,
    TextCellSequence,
    TextDirection,
)
from PIL import Image

from docling.backend.docling_parse_backend import _visible_text_cells
from docling.backend.pdf_backend import PdfDocumentBackend, PdfPageBackend
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.backend_options import (
    PdfBackendOptions,
    ThreadedDoclingParseBackendOptions,
)
from docling.exceptions import DocumentLoadError
from docling.utils.pdf_outline import _PdfOutlineItem

try:
    import docling_pdf as dp
except ImportError as e:  # pragma: no cover - import-time guard
    raise ImportError(
        "The 'docling-pdf' package is required to parse PDF files with this "
        "backend. Install it with `pip install 'docling-slim[format-pdf-docling-pdf]'` "
        "(Python 3.11 or later)."
    ) from e

if TYPE_CHECKING:
    from docling.datamodel.document import InputDocument

_log = logging.getLogger(__name__)

dp.set_log_level(dp.LogLevel.fatal)


class _CellTableSequence(TextCellSequence):
    """The cells of one docling-pdf cell table, each built on first access.

    The columns stay in the native table: read-only memoryviews, which keep the
    table alive after its page is closed. Cell `i` becomes a validated
    `PdfTextCell` in the top-left frame when it is first read, and is cached.
    Two threads that build the same cell at once each get an equal instance.
    """

    __slots__ = ("_cells", "_columns", "_page_height", "_table")

    def __init__(self, table: dp.CellTable, page_height: float):
        self._table = table
        self._page_height = page_height
        self._columns: Optional[tuple[Any, ...]] = None
        self._cells: list[Optional[PdfTextCell]] = [None] * len(table)

    def __len__(self) -> int:
        return len(self._cells)

    def __getitem__(self, index):  # type: ignore[override]
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        cell = self._cells[index]
        if cell is None:
            index %= len(self._cells)
            cell = self._cells[index] = self._build(index)
        return cell

    def _build(self, i: int) -> PdfTextCell:
        if self._columns is None:
            t = self._table
            self._columns = (
                t.r_x0,
                t.r_y0,
                t.r_x1,
                t.r_y1,
                t.r_x2,
                t.r_y2,
                t.r_x3,
                t.r_y3,
                t.text(),
                t.font_key(),
                t.font_name(),
                t.rendering_mode,
                t.left_to_right,
                t.widget,
            )
        x0, y0, x1, y1, x2, y2, x3, y3, text, font_key, font_name, mode, ltr, widget = (
            self._columns
        )
        h = self._page_height
        return PdfTextCell(
            rect=BoundingRectangle(
                r_x0=x0[i],
                r_y0=h - y0[i],
                r_x1=x1[i],
                r_y1=h - y1[i],
                r_x2=x2[i],
                r_y2=h - y2[i],
                r_x3=x3[i],
                r_y3=h - y3[i],
                coord_origin=CoordOrigin.TOPLEFT,
            ),
            text=text[i],
            orig=text[i],
            text_direction=(
                TextDirection.LEFT_TO_RIGHT if ltr[i] else TextDirection.RIGHT_TO_LEFT
            ),
            index=i,
            rendering_mode=PdfCellRenderingMode(mode[i]),
            widget=bool(widget[i]),
            font_key=font_key[i],
            font_name=font_name[i],
        )

    def indices_in_bbox(self, bbox: BoundingBox, page_height: float) -> list[int]:
        """Pre-filter on the table's axis boxes (bottom-left page frame).

        The slack keeps cells that touch `bbox` only after the rounding of the
        top-left flip; `get_cells_in_bbox` applies the exact test afterwards.
        """
        b = bbox.to_bottom_left_origin(page_height)
        eps = 1e-6 * max(page_height, 1.0)
        t = self._table
        x0, y0, x1, y1 = (np.asarray(c) for c in (t.x0, t.y0, t.x1, t.y1))
        hits = (x0 < b.r + eps) & (x1 > b.l - eps) & (y0 < b.t + eps) & (y1 > b.b - eps)
        return np.flatnonzero(hits).tolist()

    def __deepcopy__(self, memo: dict[int, Any]) -> _CellTableSequence:
        # Memoryviews cannot be copied; the columns are read-only, so share them.
        new = _CellTableSequence(self._table, self._page_height)
        new._columns = self._columns
        new._cells = copy.deepcopy(self._cells, memo)
        return new

    def __reduce__(self):
        # Native tables cannot be pickled: a pickled page holds plain cell lists.
        return (list, (list(self),))


def _quad(x0: float, y0: float, x1: float, y1: float) -> BoundingRectangle:
    """Axis box as a bottom-left quad, as docling-parse gives bitmaps, widgets and links."""
    return BoundingRectangle(
        r_x0=x0, r_y0=y0, r_x1=x1, r_y1=y0, r_x2=x1, r_y2=y1, r_x3=x0, r_y3=y1
    )


def _bbox(r: dp.Rect) -> BoundingBox:
    return BoundingBox(
        l=r.x0, b=r.y0, r=r.x1, t=r.y1, coord_origin=CoordOrigin.BOTTOMLEFT
    )


def _decoded_image(page: dp.Page, row: int) -> Optional[Image.Image]:
    """IMAGES row `row` decoded, or None where docling-parse gives no image.

    docling-parse opens each bitmap with Pillow, which refuses one above twice
    `Image.MAX_IMAGE_PIXELS`; the same limit is checked here before decoding.
    """
    placement = page.images()[row]
    limit = Image.MAX_IMAGE_PIXELS
    pixels = max(1, placement.image_width) * max(1, placement.image_height)
    if limit is not None and pixels > 2 * limit:
        _log.debug("Bitmap of %d pixels is over the limit, not decoded", pixels)
        return None
    try:
        return cast(Image.Image, page.decoded_image(row).to_pil())
    except (dp.DamagedError, dp.UnsupportedError) as e:
        _log.debug("Failed to decode bitmap: %s", e)
        return None


def _bitmap_resource(
    page: dp.Page, index: int, row: int, box: tuple[float, ...], width_px: int
) -> BitmapResource:
    """A bitmap resource with its decoded image, as docling-parse fills it."""
    try:
        pil = _decoded_image(page, row)
        if pil is None:
            return BitmapResource(index=index, rect=_quad(*box))
        if pil.mode != "RGBA":
            pil = pil.convert("RGBA")
        bbox_width = abs(box[2] - box[0])
        dpi = (
            round(width_px * 72.0 / bbox_width)
            if bbox_width > 0 and width_px > 0
            else 72
        )
        return BitmapResource(
            index=index,
            rect=_quad(*box),
            image=ImageRef.from_pil(pil, dpi=dpi),
            mode=ImageRefMode.EMBEDDED,
        )
    except Exception:
        _log.debug(
            "Failed to extract image data for bitmap, falling back to placeholder"
        )
        return BitmapResource(index=index, rect=_quad(*box))


def _build_segmented_page(
    page: dp.Page, keep_char_cells: bool, keep_image_bytes: bool
) -> tuple[SegmentedPdfPage, list[int]]:
    """Build the page model and the IMAGES row of each bitmap resource.

    With `keep_image_bytes`, each bitmap resource also carries its decoded image.
    """
    g = page.geometry
    crop = g.crop
    dimension = PdfPageGeometry(
        angle=0.0,
        boundary_type=PdfPageBoundaryType.CROP_BOX,
        rect=_quad(crop.x0, crop.y0, crop.x1, crop.y1),
        art_bbox=_bbox(g.art),
        media_bbox=_bbox(g.media),
        trim_bbox=_bbox(g.trim),
        crop_bbox=_bbox(crop),
        bleed_bbox=_bbox(g.bleed),
    )

    # Only visible placements, at their visible box when they have one.
    im = page.images()
    full = zip(im.x0, im.y0, im.x1, im.y1)
    visible = zip(im.visible_x0, im.visible_y0, im.visible_x1, im.visible_y1)
    bitmaps: list[BitmapResource] = []
    rows: list[int] = []
    for row, (is_vis, has_vis, fb, vb, width_px) in enumerate(
        zip(im.is_visible, im.has_visible_bbox, full, visible, im.image_width)
    ):
        if is_vis:
            box = vb if has_vis else fb
            bitmaps.append(
                _bitmap_resource(page, len(bitmaps), row, box, width_px)
                if keep_image_bytes
                else BitmapResource(index=len(bitmaps), rect=_quad(*box))
            )
            rows.append(row)

    w = page.widgets()
    widgets = [
        PdfWidget(
            index=i,
            rect=_quad(*box),
            widget_text=text or None,
            widget_description=description or None,
            widget_field_name=name or None,
            widget_field_type=field_type or None,
            widget_field_flags=flags,
            widget_appearance_state=state or None,
        )
        for i, (box, text, description, name, field_type, flags, state) in enumerate(
            zip(
                zip(w.x0, w.y0, w.x1, w.y1),
                w.text(),
                w.description(),
                w.field_name(),
                w.field_type(),
                w.field_flags,
                w.appearance_state(),
            )
        )
    ]

    hl = page.hyperlinks()
    links = [
        PdfHyperlink(index=i, rect=_quad(*box), uri=uri or None)
        for i, (box, uri) in enumerate(zip(zip(hl.x0, hl.y0, hl.x1, hl.y1), hl.uri()))
    ]

    h = g.height
    words = _CellTableSequence(page.cells(dp.CellKind.word_cells), h)
    lines = _CellTableSequence(page.cells(dp.CellKind.line_cells), h)
    chars: Union[_CellTableSequence, list[TextCell]] = (
        _CellTableSequence(page.cells(dp.CellKind.char_cells), h)
        if keep_char_cells
        else []
    )
    segmented_page = SegmentedPdfPage(
        dimension=dimension,
        char_cells=chars,
        word_cells=words,
        textline_cells=lines,
        has_chars=len(chars) > 0,
        has_words=len(words) > 0,
        has_lines=len(lines) > 0,
        bitmap_resources=bitmaps,
        shapes=[],
        widgets=widgets,
        hyperlinks=links,
    )
    return segmented_page, rows


class DoclingPdfPageBackend(PdfPageBackend):
    def __init__(
        self,
        result: dp.PageResult,
        *,
        rendered: bool,
        keep_char_cells: bool,
        keep_image_bytes: bool,
    ):
        self._result = result
        self._page: Optional[dp.Page] = result.page if result else None
        self._rendered = rendered
        self._keep_char_cells = keep_char_cells
        self._keep_image_bytes = keep_image_bytes
        self._seg_page: Optional[SegmentedPdfPage] = None
        self._bitmap_rows: list[int] = []
        self._size = (
            Size(width=self._page.geometry.width, height=self._page.geometry.height)
            if self._page is not None
            else Size(width=0, height=0)
        )

    @property
    def page_no(self) -> int:
        return self._result.page_number

    def is_valid(self) -> bool:
        return self._page is not None

    def get_error_message(self) -> str:
        return str(self._result.error) if self._result.error is not None else ""

    def get_size(self) -> Size:
        return self._size

    def get_segmented_page(self) -> Optional[SegmentedPdfPage]:
        if self._page is None:
            return None
        if self._seg_page is None:
            self._seg_page, self._bitmap_rows = _build_segmented_page(
                self._page, self._keep_char_cells, self._keep_image_bytes
            )
        return self._seg_page

    def get_text_in_rect(self, bbox: BoundingBox) -> str:
        segmented_page = self.get_segmented_page()
        if segmented_page is None:
            return ""
        return " ".join(
            cell.text
            for cell in segmented_page.textline_cells
            if cell.rect.to_bounding_box().intersection_over_self(bbox) > 0.5
        )

    def get_text_cells(self) -> Iterable[TextCell]:
        segmented_page = self.get_segmented_page()
        if segmented_page is None:
            return []
        return segmented_page.textline_cells

    def get_visible_text_cells(self) -> Optional[list[TextCell]]:
        segmented_page = self.get_segmented_page()
        if segmented_page is None:
            return []
        return _visible_text_cells(segmented_page.textline_cells)

    def get_bitmap_rects(self, scale: float = 1) -> Iterable[BoundingBox]:
        segmented_page = self.get_segmented_page()
        if segmented_page is None:
            return []
        page_height = self._size.height
        cropboxes: list[BoundingBox] = []
        for resource in segmented_page.bitmap_resources:
            cropbox = resource.rect.to_bounding_box().to_top_left_origin(page_height)
            if cropbox.area() > 0:
                cropboxes.append(cropbox.scaled(scale=scale))
        return cropboxes

    def get_embedded_image(
        self, bbox: BoundingBox, *, overlap_threshold: float = 0.8
    ) -> Image.Image | None:
        segmented_page = self.get_segmented_page()
        # Decoding needs a renderable page or the image bytes.
        if self._page is None or segmented_page is None:
            return None
        if not (self._rendered or self._keep_image_bytes):
            return None

        page_height = self._size.height
        probe = bbox.to_top_left_origin(page_height)
        boxes = [
            r.rect.to_bounding_box().to_top_left_origin(page_height)
            for r in segmented_page.bitmap_resources
        ]
        candidates = [
            i
            for i, b in enumerate(boxes)
            if probe.intersection_over_self(b) >= overlap_threshold
            and b.intersection_over_self(probe) >= overlap_threshold
        ]
        if len(candidates) != 1:
            return None

        i = candidates[0]
        rb = boxes[i]
        # Reject text and vector content painted over the candidate image.
        if self.has_content_in(
            bbox=segmented_page.bitmap_resources[i].rect.to_bounding_box(),
            chars=True,
            shapes=True,
            bitmaps=False,
        ):
            return None
        for j, ob in enumerate(boxes):
            # A second overlapping bitmap makes the native image ambiguous.
            if (
                j != i
                and max(rb.l, ob.l) < min(rb.r, ob.r)
                and max(rb.t, ob.t) < min(rb.b, ob.b)
            ):
                return None

        return _decoded_image(self._page, self._bitmap_rows[i])

    def _rect(self, bbox: BoundingBox) -> dp.Rect:
        """`bbox` in docling-pdf's page frame (bottom-left origin)."""
        b = bbox.to_bottom_left_origin(self._size.height)
        return dp.Rect(b.l, b.b, b.r, b.t)

    def has_content_in(
        self,
        *,
        bbox: BoundingBox,
        chars: bool = False,
        shapes: bool = True,
        bitmaps: bool = True,
    ) -> Optional[bool]:
        if self._page is None:
            return False
        mask = dp.ContentMask(0)
        if chars:
            mask |= dp.ContentMask.chars
        if shapes:
            mask |= dp.ContentMask.shapes
        if bitmaps:
            mask |= dp.ContentMask.bitmaps
        if not mask:
            return False
        return self._page.intersects(self._rect(bbox), mask)

    def _top_left_boxes(self, x0, y0, x1, y1) -> list[BoundingBox]:
        h = self._size.height
        return [
            BoundingBox(l=a, t=h - d, r=c, b=h - b, coord_origin=CoordOrigin.TOPLEFT)
            for a, b, c, d in zip(x0, y0, x1, y1)
        ]

    def get_shape_lines(
        self,
        *,
        horizontal: bool = True,
        vertical: bool = True,
        tolerance: float = 1e-3,
    ) -> Optional[list[BoundingBox]]:
        if self._page is None:
            return []
        t = self._page.shape_lines(horizontal, vertical, tolerance)
        return self._top_left_boxes(t.x0, t.y0, t.x1, t.y1)

    def get_connected_shape_bounding_boxes(
        self, *, tolerance: float = 0.0
    ) -> Optional[list[BoundingBox]]:
        if self._page is None:
            return []
        t = self._page.connected_shape_bounds(tolerance)
        return self._top_left_boxes(t.x0, t.y0, t.x1, t.y1)

    def get_thin_shape_boxes(
        self, *, max_thickness: float
    ) -> Optional[list[BoundingBox]]:
        if self._page is None:
            return []
        s = self._page.shapes()
        return [
            box
            for box in self._top_left_boxes(s.x0, s.y0, s.x1, s.y1)
            if min(box.width, box.height) <= max_thickness
        ]

    def get_page_image(
        self, scale: float = 1, cropbox: Optional[BoundingBox] = None
    ) -> Image.Image:
        if not self._rendered or self._page is None:
            raise RuntimeError(
                "This backend was configured with render_pages=False, so page "
                f"{self.page_no} was parsed but never rendered and no page image exists."
            )
        if cropbox is None:
            image = self._page.render(scale)
        else:
            image = self._page.crop(self._rect(cropbox), scale)
        # to_pil() maps the RGBA pixels without a copy; Docling's page images are RGB.
        return cast(Image.Image, image.to_pil()).convert("RGB")

    def unload(self) -> None:
        if self._page is not None:
            self._page.close()
            self._page = None


class DoclingPdfDocumentBackend(PdfDocumentBackend):
    """PDF backend on docling-pdf's threaded parser.

    It reads `ThreadedDoclingParseBackendOptions` (or `DoclingPdfBackendOptions`)
    like the docling-parse backend: `parser_threads`, `max_concurrent_results`,
    `render_pages`, `render_scale`, `release_native_memory_every_n_pages`,
    `password`, `do_char_normalization` and `include_bitmap_images`.
    `enforce_same_font` is accepted and has no effect, as was already the case
    with docling-parse. With `include_bitmap_images`, the bitmap resources of a
    page carry their decoded images, as with docling-parse; `get_embedded_image`
    decodes on request either way.
    """

    supports_random_page_access = False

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
        self._closed = False
        self._run: Optional[dp.Run] = None

        threaded_options = (
            self.options
            if isinstance(self.options, ThreadedDoclingParseBackendOptions)
            else ThreadedDoclingParseBackendOptions()
        )
        self._render_pages = threaded_options.render_pages
        self._keep_char_cells = self.options._materialize_char_cells
        self._keep_image_bytes = self.options.include_bitmap_images
        password = (
            self.options.password.get_secret_value() if self.options.password else None
        )
        self.parser = dp.Parser(
            threads=threaded_options.parser_threads or AcceleratorOptions().num_threads,
            max_pending_results=threaded_options.max_concurrent_results or 32,
            release_native_memory_every_n_pages=(
                threaded_options.release_native_memory_every_n_pages
            ),
        )
        try:
            if isinstance(path_or_stream, BytesIO):
                source = dp.Source.from_bytes(path_or_stream.getvalue(), password)
            else:
                source = dp.Source.from_file(path_or_stream, password)
            self.doc = self.parser.load(source)
        except dp.Error as e:
            self.parser.close()
            raise DocumentLoadError(
                f"docling-pdf could not load document {self.document_hash}: {e}"
            ) from e

        start, end = in_doc.limits.page_range
        # Page images render eagerly in the parser workers, at render_scale.
        self._request = dp.PageRequest.range(
            self.doc,
            max(1, start),
            min(end, sys.maxsize),
            self._render_pages,
            keep_char_cells=self._keep_char_cells,
            keep_image_bytes=self._keep_image_bytes,
            char_normalization=self.options.do_char_normalization,
            eager=(
                dp.RenderConfig(scale=threaded_options.render_scale)
                if self._render_pages
                else None
            ),
        )

    def is_valid(self) -> bool:
        return not self._closed and self.page_count() > 0

    def page_count(self) -> int:
        return self.parser.page_count(self.doc)

    def get_document_outline(self) -> list[_PdfOutlineItem]:
        """Flatten the PDF outline; `y_top` is in the top-left frame."""
        outline = self.parser.document_info(self.doc).outline()
        items: list[_PdfOutlineItem] = []
        for title, level, has_page, page, has_point, y, page_height in zip(
            outline.title(),
            outline.level,
            outline.has_page,
            outline.page,
            outline.has_point,
            outline.y,
            outline.page_height,
        ):
            title = title.strip()
            if title:
                items.append(
                    _PdfOutlineItem(
                        title=title,
                        level=level,
                        page_no=page if has_page else None,
                        y_top=page_height - y if has_page and has_point else None,
                    )
                )
        return items

    def load_page(self, page_no: int) -> PdfPageBackend:
        raise NotImplementedError(
            "DoclingPdfDocumentBackend only supports iter_pages()."
        )

    def iter_pages(self) -> Iterator[DoclingPdfPageBackend]:
        if self._closed:
            return
        self._run = self.parser.run([self._request])
        for result in self._run:
            if self._closed:
                return
            yield DoclingPdfPageBackend(
                result,
                rendered=self._render_pages,
                keep_char_cells=self._keep_char_cells,
                keep_image_bytes=self._keep_image_bytes,
            )

    def cancel(self) -> None:
        if self._run is not None:
            self._run.cancel()

    def unload(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            # The parser refuses to unload a document while a run is open.
            if self._run is not None:
                self._run.cancel()
                self._run.close()
            try:
                self.parser.unload(self.doc)
            except dp.Error:
                pass  # pages Docling still holds stay valid; close() frees the rest
            self.parser.close()
        finally:
            super().unload()
