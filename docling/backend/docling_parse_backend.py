# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import sys
import warnings
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

from docling_core.types.doc import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.page import (
    PdfCellRenderingMode,
    PdfTextCell,
    SegmentedPdfPage,
    TextCell,
)
from PIL import Image

from docling.backend.pdf_backend import PdfDocumentBackend, PdfPageBackend
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.backend_options import (
    PdfBackendOptions,
    ThreadedDoclingParseBackendOptions,
)
from docling.exceptions import DocumentLoadError
from docling.utils.bidi_text import (
    choose_base_direction,
    is_mixed_bidi_text,
    reorder_visual_text,
)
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


def _normalize_page_cells(seg_page: SegmentedPdfPage) -> None:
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


def _repair_bidi_page(seg_page: SegmentedPdfPage) -> None:
    """Restore logical order in lines whose mixed bidi runs docling-parse reversed."""
    if not seg_page.char_cells or not seg_page.textline_cells:
        return
    if not any(is_mixed_bidi_text(line.text) for line in seg_page.textline_cells):
        return

    page_width = seg_page.dimension.width
    char_entries = []
    for cell in seg_page.char_cells:
        bbox = cell.rect.to_bounding_box()
        char_entries.append(((bbox.t + bbox.b) / 2, (bbox.l + bbox.r) / 2, cell, bbox))
    char_entries.sort(key=lambda entry: (entry[0], entry[1]))
    char_ys = [entry[0] for entry in char_entries]

    word_entries = []
    for cell in seg_page.word_cells:
        bbox = cell.rect.to_bounding_box()
        word_entries.append(((bbox.t + bbox.b) / 2, (bbox.l + bbox.r) / 2, cell, bbox))
    word_entries.sort(key=lambda entry: (entry[0], entry[1]))
    word_ys = [entry[0] for entry in word_entries]

    for line in seg_page.textline_cells:
        if not is_mixed_bidi_text(line.text):
            continue
        line_bbox = line.rect.to_bounding_box()
        if line_bbox.width <= 0 or line_bbox.height > line_bbox.width:
            continue
        line_height = max(line_bbox.height, 1.0)
        tolerance = max(0.5, 0.1 * line_height)

        first = bisect_left(char_ys, line_bbox.t - tolerance)
        last = bisect_right(char_ys, line_bbox.b + tolerance)
        line_chars = [
            entry
            for entry in char_entries[first:last]
            if line_bbox.l - tolerance <= entry[1] <= line_bbox.r + tolerance
        ]
        if not line_chars:
            continue
        line_chars.sort(key=lambda entry: (entry[1], entry[0]))

        first = bisect_left(word_ys, line_bbox.t - tolerance)
        last = bisect_right(word_ys, line_bbox.b + tolerance)
        line_words = [
            entry
            for entry in word_entries[first:last]
            if line_bbox.l - tolerance <= entry[1] <= line_bbox.r + tolerance
        ]
        line_words.sort(key=lambda entry: (entry[3].l, entry[3].t))

        parts: list[str] = []
        word_parts: list[list[str]] = [[] for _ in line_words]
        previous_text: str | None = None
        previous_word: int | None = None
        word_index = 0
        for center_y, center_x, cell, _ in line_chars:
            while (
                word_index < len(line_words)
                and line_words[word_index][3].r < center_x - tolerance
            ):
                word_index += 1
            matched_word: int | None = None
            candidate = word_index
            while candidate < len(line_words):
                word_bbox = line_words[candidate][3]
                if word_bbox.l > center_x + tolerance:
                    break
                if (
                    word_bbox.l - tolerance <= center_x <= word_bbox.r + tolerance
                    and word_bbox.t - tolerance <= center_y <= word_bbox.b + tolerance
                ):
                    matched_word = candidate
                    break
                candidate += 1

            if (
                previous_text is not None
                and not previous_text.isspace()
                and not cell.text.isspace()
                and previous_word is not None
                and matched_word is not None
                and previous_word != matched_word
            ):
                parts.append(" ")
            parts.append(cell.text)
            if matched_word is not None:
                word_parts[matched_word].append(cell.text)
            previous_text = cell.text
            previous_word = matched_word

        base_direction = choose_base_direction(
            parts,
            left_gap=line_bbox.l,
            right_gap=page_width - line_bbox.r,
            tolerance=max(1.0, 0.25 * line_height),
        )
        repaired = reorder_visual_text(parts, base_direction).strip()
        if repaired:
            line.text = repaired
            line.orig = repaired

        for index, pieces in enumerate(word_parts):
            if not pieces:
                continue
            word_cell = line_words[index][2]
            repaired_word = reorder_visual_text(pieces, base_direction).strip()
            if repaired_word:
                word_cell.text = repaired_word
                word_cell.orig = repaired_word


class ThreadedDoclingParsePageBackend(PdfPageBackend):
    def __init__(
        self,
        result: PageParseResult,
        rendered: bool = True,
        content_config: ContentConfig | None = None,
    ):
        self._result = result
        self._rendered = rendered
        self._content_config = content_config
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
            _normalize_page_cells(seg_page)
            if (
                any(is_mixed_bidi_text(cell.text) for cell in seg_page.textline_cells)
                and not seg_page.char_cells
            ):
                if self._content_config is not None:
                    char_config = self._content_config.model_copy(
                        update={
                            "char_cells_content_level": (
                                ContentLevel.COMPUTE_AND_MATERIALIZE
                            )
                        }
                    )
                    rich_page = self._result.get_page(content_config=char_config)
                    if rich_page is not seg_page:
                        _normalize_page_cells(rich_page)
                    seg_page = rich_page
            _repair_bidi_page(seg_page)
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

        self._content_config = content_config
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
            yield ThreadedDoclingParsePageBackend(
                result,
                rendered=self._render_pages,
                content_config=self._content_config,
            )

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
