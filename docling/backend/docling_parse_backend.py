# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math
import sys
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

import numpy as np
from docling_core.types.doc import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.page import (
    PdfCellRenderingMode,
    PdfTextCell,
    SegmentedPdfPage,
    TextCell,
)
from PIL import Image

from docling.backend.pdf_backend import (
    MAX_SHAPE_PRIMITIVES,
    MAX_SHAPE_VERTICES,
    PdfDocumentBackend,
    PdfPageBackend,
    PdfShapePrimitive,
    build_shape_primitive,
)
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.backend_options import (
    PdfBackendOptions,
    ThreadedDoclingParseBackendOptions,
)
from docling.exceptions import DocumentLoadError
from docling.utils.pdf_outline import (
    _PdfOutlineItem,
    extract_outline_from_docling_parse,
)

# docling-parse is installed by the `format-pdf-docling` extra, but
# DocumentConverter imports every backend eagerly, so a module-level import here
# breaks `import docling` on installs that omit the extra - the slim packages in
# particular. Guard it like the email, opendocument, and xbrl backends do, and
# surface the failure only when this backend is actually used.
# See https://github.com/docling-project/docling/issues/3613.
_DOCLING_PARSE_AVAILABLE: bool = False
_DOCLING_PARSE_IMPORT_ERROR: ImportError | None = None
try:  # pragma: no cover - import-time guard
    from docling_parse.pdf_parser import (
        ContentConfig,
        ContentLevel,
        DecodeConfig,
        DoclingThreadedPdfParser,
        PageParseResult,
        RenderConfig,
        ThreadedPdfParserConfig,
    )

    _DOCLING_PARSE_AVAILABLE = True
except ImportError as e:  # pragma: no cover - import-time guard
    _DOCLING_PARSE_IMPORT_ERROR = e

_INSTALL_HINT = (
    "The 'docling-parse' package is required to parse PDF files with this "
    "backend. Install it with `pip install 'docling-slim[format-pdf-docling]'`."
)

if TYPE_CHECKING:
    from docling.datamodel.document import InputDocument

# PDF 32000 text rendering modes that paint no ink. docling-parse applies the same filter
# natively when answering `intersects_with()`, so the cell-level view has to match it.
_INVISIBLE_RENDERING_MODES = frozenset(
    {PdfCellRenderingMode.INVISIBLE, PdfCellRenderingMode.ONLY_CLIPPING}
)


# Every RGB channel at or above this value counts as white paper.
_WHITE_MIN_CHANNEL = 240
# A white fill hides a pattern when at least this share of its pixels is unexplained
# ink. Stray ink stays below 0.006 on the test fixtures; a 25% pattern reports 0.23.
_MIN_PATTERN_INK_SHARE = 0.02
# What PDFium reports for a tiling pattern fill.
_PATTERN_FILL_RGB = (191, 191, 191)
# Bound pixel work in _recolor_pattern_fills relative to page area (highest
# ratio across tests/data is 5.61), with a hard cap on oversized pages.
_MAX_PATTERN_RECOLOR_AREA_MULTIPLIER = 16.0
_MAX_PATTERN_RECOLOR_PIXELS = 32_000_000


def _visible_text_cells(cells: Iterable[TextCell]) -> list[TextCell]:
    """Keep only the cells that paint ink on the page"""
    return [
        cell
        for cell in cells
        if not isinstance(cell, PdfTextCell)
        or cell.rendering_mode not in _INVISIBLE_RENDERING_MODES
    ]


def _make_docling_parse_decode_config(
    *,
    enforce_same_font: bool = True,
    do_char_normalization: bool = True,
    release_native_memory_every_n_pages: int | None = None,
) -> DecodeConfig:
    config = DecodeConfig(
        enforce_same_font=enforce_same_font,
        do_char_normalization=do_char_normalization,
    )

    if release_native_memory_every_n_pages is not None:
        config.release_native_memory_every_n_pages = release_native_memory_every_n_pages

    return config


def _make_docling_parse_page_content_config(
    *,
    create_words: bool,
    create_textlines: bool,
    materialize_char_cells: bool = False,
    compute_shapes: bool = True,
    include_bitmap_bytes: bool = False,
) -> ContentConfig:
    compute = ContentLevel.COMPUTE
    materialize = ContentLevel.COMPUTE_AND_MATERIALIZE
    skip = ContentLevel.SKIP

    return ContentConfig(
        char_cells_content_level=(
            materialize
            if materialize_char_cells
            else compute
            if (create_words or create_textlines)
            else skip
        ),
        word_cells_content_level=materialize if create_words else skip,
        line_cells_content_level=materialize if create_textlines else skip,
        # The threaded parser renders the page image from this same decode, so
        # shapes must be computed there or the render loses all vector content.
        shapes_content_level=compute if compute_shapes else skip,
        bitmaps_content_level=materialize,
        # Decoding the bitmap bytes is only needed when the embedded images are
        # consumed as such; OCR gets by with the bitmap rectangles alone.
        include_bitmap_bytes=include_bitmap_bytes,
    )


class ThreadedDoclingParsePageBackend(PdfPageBackend):
    def __init__(self, result: PageParseResult, rendered: bool = True):
        self._result = result
        self._rendered = rendered
        self._seg_page: Optional[SegmentedPdfPage] = None

    @property
    def page_no(self) -> int:
        return self._result.page_number

    def is_valid(self) -> bool:
        return self._result.success

    def get_error_message(self) -> str:
        return self._result.error_message

    def get_text_in_rect(self, bbox: BoundingBox) -> str:
        segmented_page = self.get_segmented_page()
        if segmented_page is None:
            return ""

        text_piece = ""
        for cell in segmented_page.textline_cells:
            cell_bbox = cell.rect.to_bounding_box()
            overlap_frac = cell_bbox.intersection_over_self(bbox)
            if overlap_frac > 0.5:
                if text_piece:
                    text_piece += " "
                text_piece += cell.text

        return text_piece

    def get_segmented_page(self) -> Optional[SegmentedPdfPage]:
        if not self.is_valid():
            return None
        if self._seg_page is None:
            seg_page = self._result.get_page()
            page_height = seg_page.dimension.height
            for tc in (
                *seg_page.textline_cells,
                *seg_page.char_cells,
                *seg_page.word_cells,
            ):
                tc.to_top_left_origin(page_height)
                # docling-parse emits U+0000 for a glyph it cannot map to Unicode.
                # U+FFFD keeps the loss visible and counted by is_broken_text_layer,
                # and does not truncate text in C-string based storage.
                tc.text = tc.text.replace("\x00", "\ufffd")
                tc.orig = tc.orig.replace("\x00", "\ufffd")
            self._seg_page = seg_page
        return self._seg_page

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

        page_height = self.get_size().height
        cropboxes: list[BoundingBox] = []
        for image_resource in segmented_page.bitmap_resources:
            cropbox = image_resource.rect.to_bounding_box().to_top_left_origin(
                page_height
            )
            if cropbox.area() > 0:
                cropboxes.append(cropbox.scaled(scale=scale))
        return cropboxes

    def get_embedded_image(
        self, bbox: BoundingBox, *, overlap_threshold: float = 0.8
    ) -> Image.Image | None:
        segmented_page = self.get_segmented_page()
        if segmented_page is None:
            return None

        page_height = self.get_size().height
        probe = bbox.to_top_left_origin(page_height)
        resources = [
            (
                resource,
                resource.rect.to_bounding_box().to_top_left_origin(page_height),
            )
            for resource in segmented_page.bitmap_resources
        ]
        candidates = [
            (resource, resource_bbox)
            for resource, resource_bbox in resources
            if probe.intersection_over_self(resource_bbox) >= overlap_threshold
            and resource_bbox.intersection_over_self(probe) >= overlap_threshold
        ]
        if len(candidates) != 1:
            return None

        resource, resource_bbox = candidates[0]
        # Reject text and vector content painted over the candidate image.
        if self._result.intersects_with(
            bbox=resource.rect.to_bounding_box(),
            chars=True,
            shapes=True,
            bitmaps=False,
        ):
            return None
        for other_resource, other_bbox in resources:
            if other_resource is resource:
                continue
            # A second overlapping bitmap makes the native image ambiguous.
            if max(resource_bbox.l, other_bbox.l) < min(
                resource_bbox.r, other_bbox.r
            ) and max(resource_bbox.t, other_bbox.t) < min(
                resource_bbox.b, other_bbox.b
            ):
                return None

        image_ref = resource.image
        if image_ref is None or image_ref.pil_image is None:
            return None
        return image_ref.pil_image.copy()

    def has_content_in(
        self,
        *,
        bbox: BoundingBox,
        chars: bool = False,
        shapes: bool = True,
        bitmaps: bool = True,
    ) -> Optional[bool]:
        if not self.is_valid():
            return False
        return self._result.intersects_with(
            bbox=bbox, chars=chars, shapes=shapes, bitmaps=bitmaps
        )

    def get_shape_lines(
        self,
        *,
        horizontal: bool = True,
        vertical: bool = True,
        tolerance: float = 1e-3,
    ) -> Optional[list[BoundingBox]]:
        if not self.is_valid():
            return []

        page_height = self.get_size().height
        return [
            bbox.to_top_left_origin(page_height)
            for bbox in self._result.get_shape_lines(
                horizontal=horizontal, vertical=vertical, tolerance=tolerance
            )
        ]

    def get_connected_shape_bounding_boxes(
        self, *, tolerance: float = 0.0
    ) -> Optional[list[BoundingBox]]:
        if not self.is_valid():
            return []

        page_height = self.get_size().height
        return [
            bbox.to_top_left_origin(page_height)
            for bbox in self._result.get_connected_shape_bounding_boxes(
                tolerance=tolerance
            )
        ]

    def get_thin_shape_boxes(
        self, *, max_thickness: float
    ) -> Optional[list[BoundingBox]]:
        if not self.is_valid():
            return []

        page_height = self.get_size().height
        boxes = []
        # docling-parse exposes the individual painted paths only through its
        # page decoder; get_connected_shape_bounding_boxes merges them first.
        for shape in self._result._require_page_decoder().get_page_shapes():
            xs, ys = list(shape.get_x()), list(shape.get_y())
            if not xs or not ys:
                continue
            box = BoundingBox(
                l=min(xs),
                b=min(ys),
                r=max(xs),
                t=max(ys),
                coord_origin=CoordOrigin.BOTTOMLEFT,
            )
            if min(box.width, box.height) <= max_thickness:
                boxes.append(box.to_top_left_origin(page_height))
        return boxes

    def get_shape_primitives(self) -> Optional[list[PdfShapePrimitive]]:
        """Extract per-subpath geometry and paint summaries from docling-parse."""
        if not self.is_valid():
            return []

        decoder = self._result._require_page_decoder()
        shapes = decoder.get_page_shapes()
        if len(shapes) > MAX_SHAPE_PRIMITIVES:
            return None
        # Each cubic Bezier expands from 3 control points in render instructions
        # to 7 sampled points in PdfShape (<= 3x vertices even when closed).
        max_shape_points = 3 * MAX_SHAPE_VERTICES
        shape_points = 0
        for shape in shapes:
            shape_points += len(shape)
            if shape_points > max_shape_points:
                return None

        render_data = decoder.export_render_instructions_json()
        size_info = render_data.get("size_instruction") or {}
        rotation = int(size_info.get("angle", 0)) % 360
        crop_bbox = size_info.get("crop_bbox")
        if isinstance(crop_bbox, list) and len(crop_bbox) >= 2:
            origin = (float(crop_bbox[0]), float(crop_bbox[1]))
        else:
            origin = (0.0, 0.0)
        page_size = self.get_size()

        primitives: list[PdfShapePrimitive] = []
        vertex_count = 0
        has_shading = False

        for ins in render_data.get("instructions") or ():
            ins_type = ins.get("type")
            if ins_type == "shading":
                has_shading = True
                continue
            if ins_type != "shape":
                continue

            paint_mode = ins.get("paint_mode")
            raw_stroke_alpha = ins.get("stroke_alpha")
            raw_fill_alpha = ins.get("fill_alpha")
            stroke_alpha = 1.0 if raw_stroke_alpha is None else float(raw_stroke_alpha)
            fill_alpha = 1.0 if raw_fill_alpha is None else float(raw_fill_alpha)
            # docling-parse paint modes: 0 = stroke, 1 = fill, 2 = fill + stroke.
            stroked = paint_mode in (0, 2) and stroke_alpha > 0.0
            filled = paint_mode in (1, 2) and fill_alpha > 0.0
            if not filled and not stroked:
                continue

            raw_rgb = ins.get("rgb_filling")
            if isinstance(raw_rgb, list) and len(raw_rgb) >= 3:
                fill_rgb = (int(raw_rgb[0]), int(raw_rgb[1]), int(raw_rgb[2]))
            else:
                fill_rgb = (0, 0, 0)
            raw_lw = ins.get("line_width")
            line_width = (0.0 if raw_lw is None else float(raw_lw)) if stroked else 0.0

            for sp in ins.get("subpaths") or ():
                if len(primitives) >= MAX_SHAPE_PRIMITIVES:
                    return None
                px = sp.get("px") or ()
                py = sp.get("py") or ()
                ops = sp.get("ops") or ()
                vertex_count += len(px) + 1
                if vertex_count > MAX_SHAPE_VERTICES:
                    return None

                raw_x0 = sp.get("x0")
                raw_y0 = sp.get("y0")
                points: list[tuple[float, float]] = [
                    (
                        0.0 if raw_x0 is None else float(raw_x0),
                        0.0 if raw_y0 is None else float(raw_y0),
                    )
                ]
                has_curve = False
                pt_idx = 0
                n_pts = min(len(px), len(py))
                for op in ops:
                    if op == 0:
                        if pt_idx >= n_pts:
                            has_curve = True
                            break
                        points.append((float(px[pt_idx]), float(py[pt_idx])))
                        pt_idx += 1
                    elif op == 1:
                        has_curve = True
                        if pt_idx + 3 > n_pts:
                            break
                        for k in range(3):
                            points.append(
                                (float(px[pt_idx + k]), float(py[pt_idx + k]))
                            )
                        pt_idx += 3
                    else:
                        has_curve = True
                        break

                # docling-parse closing types: 1 = open, 2 = closed.
                closed = sp.get("closing_type") == 2
                prim = build_shape_primitive(
                    points,
                    closed=closed,
                    has_curve=has_curve,
                    filled=filled,
                    stroked=stroked,
                    fill_rgb=fill_rgb,
                    line_width=line_width,
                    rotation=rotation,
                    page_size=page_size,
                    origin=origin,
                )
                if prim is not None:
                    primitives.append(prim)

        return self._recolor_pattern_fills(primitives, has_shading=has_shading)

    def _recolor_pattern_fills(
        self, primitives: list[PdfShapePrimitive], *, has_shading: bool = False
    ) -> Optional[list[PdfShapePrimitive]]:
        """Give white-filled rects that are really painted with a pattern a gray fill.

        docling-parse reports a tiling pattern with whatever fill color was set before
        it, and has no flag for it. The page render shows whether a "white" rect
        contains ink that no text, bitmap or other shape explains.

        Returns ``None`` when the estimated pixel work exceeds the safety budget so
        callers fall back to connected shape boxes instead of hiding patterns.
        """

        def is_white_rect(prim: PdfShapePrimitive) -> bool:
            return (
                prim.is_closed_axis_rect
                and prim.filled
                and min(prim.fill_rgb) >= _WHITE_MIN_CHANNEL
            )

        if (
            has_shading
            or not self._rendered
            or not any(is_white_rect(p) for p in primitives)
        ):
            return primitives

        page_size = self.get_size()
        page_w, page_h = page_size.width, page_size.height
        remaining = min(
            _MAX_PATTERN_RECOLOR_AREA_MULTIPLIER * max(page_w * page_h, 1.0),
            _MAX_PATTERN_RECOLOR_PIXELS,
        )

        def clipped_area(left: float, top: float, right: float, bottom: float) -> float:
            cw = max(0.0, min(right, page_w) - max(left, 0.0))
            ch = max(0.0, min(bottom, page_h) - max(top, 0.0))
            return cw * ch

        # Check worst-case primitive pixel work before reading the rendered image.
        for prim in primitives:
            box, lw = prim.bbox, prim.line_width
            if is_white_rect(prim):
                cost = 2.0 * clipped_area(box.l - 1, box.t - 1, box.r + 1, box.b + 1)
            elif prim.filled or not prim.is_closed_axis_rect:
                cost = clipped_area(box.l - 1, box.t - 1, box.r + 1, box.b + 1)
            elif prim.stroked:
                cost = (
                    clipped_area(box.l - 1, box.t - 1, box.r + 1, box.t + lw + 1)
                    + clipped_area(box.l - 1, box.b - lw - 1, box.r + 1, box.b + 1)
                    + clipped_area(box.l - 1, box.t - 1, box.l + lw + 1, box.b + 1)
                    + clipped_area(box.r - lw - 1, box.t - 1, box.r + 1, box.b + 1)
                )
            else:
                cost = 0.0
            remaining -= cost
            if remaining < 0:
                return None

        pixels = np.asarray(self.get_page_image(scale=1))
        ink = (pixels < _WHITE_MIN_CHANNEL).any(axis=2)

        def clear(left: float, top: float, right: float, bottom: float) -> None:
            # One extra pixel on each side for antialiasing.
            ink[
                max(math.floor(top) - 1, 0) : max(math.ceil(bottom) + 1, 0),
                max(math.floor(left) - 1, 0) : max(math.ceil(right) + 1, 0),
            ] = False

        text_boxes = [
            cell.rect.to_bounding_box().to_top_left_origin(page_h)
            for cell in self.get_visible_text_cells() or ()
        ]
        for box in (*text_boxes, *self.get_bitmap_rects()):
            remaining -= clipped_area(box.l - 1, box.t - 1, box.r + 1, box.b + 1)
            if remaining < 0:
                return None
            clear(box.l, box.t, box.r, box.b)
        for prim in primitives:
            box, lw = prim.bbox, prim.line_width
            if not is_white_rect(prim) and (
                prim.filled or not prim.is_closed_axis_rect
            ):
                clear(box.l, box.t, box.r, box.b)
            elif prim.stroked:  # a hollow frame only inks its outline
                clear(box.l, box.t, box.r, box.t + lw)
                clear(box.l, box.b - lw, box.r, box.b)
                clear(box.l, box.t, box.l + lw, box.b)
                clear(box.r - lw, box.t, box.r, box.b)

        def has_pattern(prim: PdfShapePrimitive) -> bool:
            box, inset = prim.bbox, prim.line_width + 1
            interior = ink[
                max(math.ceil(box.t + inset), 0) : max(math.floor(box.b - inset), 0),
                max(math.ceil(box.l + inset), 0) : max(math.floor(box.r - inset), 0),
            ]
            return bool(interior.size) and interior.mean() >= _MIN_PATTERN_INK_SHARE

        # Test inner rects first and clear detected patterns so a pattern inside
        # a full-page white background does not recolor the whole page.
        result = list(primitives)
        for i in sorted(
            (idx for idx, p in enumerate(primitives) if is_white_rect(p)),
            key=lambda idx: primitives[idx].bbox.area(),
        ):
            prim = result[i]
            if has_pattern(prim):
                result[i] = replace(prim, fill_rgb=_PATTERN_FILL_RGB)
                box = prim.bbox
                clear(box.l, box.t, box.r, box.b)
        return result

    def get_page_image(
        self, scale: float = 1, cropbox: Optional[BoundingBox] = None
    ) -> Image.Image:
        if not self._rendered:
            raise RuntimeError(
                "This backend was configured with render_pages=False, so page "
                f"{self.page_no} was parsed but never rendered and no page image exists."
            )
        return self._result.get_image(scale=scale, cropbox=cropbox).convert("RGB")

    def get_size(self) -> Size:
        return Size(width=self._result.page_width, height=self._result.page_height)

    def unload(self) -> None:
        return None


class ThreadedDoclingParseDocumentBackend(PdfDocumentBackend):
    supports_random_page_access = False

    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: Union[BytesIO, Path],
        options: Optional[PdfBackendOptions] = None,
    ):
        if not _DOCLING_PARSE_AVAILABLE:
            raise ImportError(_INSTALL_HINT) from _DOCLING_PARSE_IMPORT_ERROR

        if options is None:
            options = PdfBackendOptions()
        super().__init__(in_doc, path_or_stream, options)
        self.options: PdfBackendOptions
        self._closed = False

        password = (
            self.options.password.get_secret_value() if self.options.password else None
        )
        threaded_options = (
            self.options
            if isinstance(self.options, ThreadedDoclingParseBackendOptions)
            else ThreadedDoclingParseBackendOptions()
        )
        parser_threads = (
            threaded_options.parser_threads
            if threaded_options.parser_threads is not None
            else AcceleratorOptions().num_threads
        )
        self._render_pages = threaded_options.render_pages
        render_config: RenderConfig | None = None
        if self._render_pages:
            render_config = RenderConfig()
            render_config.scale = threaded_options.render_scale
        decode_config = _make_docling_parse_decode_config(
            enforce_same_font=self.options.enforce_same_font,
            do_char_normalization=self.options.do_char_normalization,
            release_native_memory_every_n_pages=(
                threaded_options.release_native_memory_every_n_pages
            ),
        )
        content_config = _make_docling_parse_page_content_config(
            create_words=True,
            create_textlines=True,
            materialize_char_cells=self.options._materialize_char_cells,
            # Shapes only matter for the render; skip them when nothing is rendered.
            compute_shapes=self._render_pages,
            include_bitmap_bytes=self.options.include_bitmap_images,
        )

        parser_config = ThreadedPdfParserConfig(
            loglevel="fatal",
            threads=parser_threads,
            render_config=render_config,
            page_content_config=content_config,
        )
        if threaded_options.max_concurrent_results is not None:
            parser_config.max_concurrent_results = (
                threaded_options.max_concurrent_results
            )
        self.parser = DoclingThreadedPdfParser(
            parser_config=parser_config,
            decode_config=decode_config,
        )
        try:
            # The threaded parser derives its document key by hashing from the current
            # stream offset, so the stream has to be rewound for that key to cover the
            # whole document.
            if isinstance(self.path_or_stream, BytesIO):
                self.path_or_stream.seek(0)
            # The native binding only accepts int64 values, so clamp the range in
            # case the limits were built without validation.
            start, end = in_doc.limits.page_range
            self.doc_key = self.parser.load(
                self.path_or_stream,
                password=password,
                page_range=(min(start, sys.maxsize), min(end, sys.maxsize)),
            )
        except (RuntimeError, ValueError) as e:
            # The threaded parser surfaces native parse failures on unreadable bytes
            # as RuntimeError or ValueError. Tag both as load failures.
            detail = str(e).strip()
            if detail:
                raise DocumentLoadError(
                    f"docling-parse could not load document {self.document_hash}: {detail}"
                ) from e
            raise DocumentLoadError(
                f"docling-parse could not load document {self.document_hash}."
            ) from e

    def is_valid(self) -> bool:
        return not self._closed and self.page_count() > 0

    def page_count(self) -> int:
        return self.parser.page_count(self.doc_key)

    def get_document_outline(self) -> list[_PdfOutlineItem]:
        """Extract the outline from the threaded parser's document annotations."""
        annotations = self.parser.get_annotations(self.doc_key)
        toc = annotations.table_of_contents if annotations is not None else None
        return extract_outline_from_docling_parse(toc)

    def load_page(self, page_no: int) -> PdfPageBackend:
        raise NotImplementedError(
            "ThreadedDoclingParseDocumentBackend only supports iter_pages()."
        )

    def iter_pages(self) -> Iterator[ThreadedDoclingParsePageBackend]:
        if self._closed:
            return
        for result in self.parser.iterate_results():
            if self._closed:
                return
            yield ThreadedDoclingParsePageBackend(result, rendered=self._render_pages)

    def cancel(self) -> None:
        self.parser.cancel(self.doc_key)

    def unload(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.cancel()
            self.parser.unload(self.doc_key)
        finally:
            super().unload()


class DoclingParseDocumentBackend(ThreadedDoclingParseDocumentBackend):
    """Deprecated alias for :class:`ThreadedDoclingParseDocumentBackend`."""

    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: Union[BytesIO, Path],
        options: Optional[PdfBackendOptions] = None,
    ):
        warnings.warn(
            "DoclingParseDocumentBackend is deprecated; use "
            "ThreadedDoclingParseDocumentBackend instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(in_doc, path_or_stream, options)
