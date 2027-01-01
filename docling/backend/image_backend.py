# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import math
import threading
from collections.abc import Iterable
from io import BytesIO
from pathlib import Path
from typing import SupportsFloat

from docling_core.types.doc import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.page import (
    BoundingRectangle,
    PdfPageBoundaryType,
    PdfPageGeometry,
    SegmentedPdfPage,
    TextCell,
)
from PIL import Image, ImageOps

from docling.backend.abstract_backend import AbstractDocumentBackend
from docling.backend.pdf_backend import PdfDocumentBackend, PdfPageBackend
from docling.datamodel.backend_options import PdfBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.exceptions import DocumentLoadError
from docling.utils.image_utils import (
    IMAGE_INPUT_FORMATS,
    check_image_pixels,
    open_image,
    to_rgb,
)

_log = logging.getLogger(__name__)

_POINTS_PER_INCH = 72.0
_DEFAULT_DPI = (_POINTS_PER_INCH, _POINTS_PER_INCH)
_JPEG_END_OF_IMAGE = b"\xff\xd9"


def _validate_dpi(dpi: tuple[SupportsFloat, SupportsFloat]) -> tuple[float, float]:
    if not isinstance(dpi, tuple) or len(dpi) != 2:
        raise ValueError(f"Invalid image DPI metadata: {dpi!r}")

    try:
        dpi_x, dpi_y = float(dpi[0]), float(dpi[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid image DPI metadata: {dpi!r}") from exc

    if not math.isfinite(dpi_x) or not math.isfinite(dpi_y):
        raise ValueError(f"Invalid image DPI metadata: {dpi!r}")
    if dpi_x <= 0 or dpi_y <= 0:
        raise ValueError(f"Invalid image DPI metadata: {dpi!r}")

    return dpi_x, dpi_y


def _get_frame_dpi(image: Image.Image) -> tuple[float, float]:
    dpi = image.info.get("dpi")
    # (1, 1) and (0, 0) carry no resolution: some writers store (1, 1) as a
    # placeholder, and a PNG pHYs chunk with zero pixels per unit reads as (0, 0).
    return _validate_dpi(_DEFAULT_DPI if dpi in (None, (1, 1), (0, 0)) else dpi)


def _oriented_frame(image: Image.Image) -> tuple[Image.Image, tuple[float, float]]:
    """Apply the EXIF orientation to a frame and return it with its DPI axes.

    A camera stores the sensor readout and an orientation tag rather than
    rotated pixels, so a portrait photo reaches OCR and layout on its side
    unless the tag is honoured. ``exif_transpose`` swaps width and height for
    the quarter-turn orientations but leaves ``info["dpi"]`` alone, so the axes
    are swapped here whenever it actually rotated the frame.
    """
    dpi_x, dpi_y = _get_frame_dpi(image)
    oriented = ImageOps.exif_transpose(image)
    if oriented.size != image.size:
        dpi_x, dpi_y = dpi_y, dpi_x
    return oriented, (dpi_x, dpi_y)


class _ImagePageBackend(PdfPageBackend):
    def __init__(
        self, image: Image.Image, page_no: int, dpi: tuple[float, float]
    ) -> None:
        self._image: Image.Image | None = image
        self._page_no = page_no
        self._dpi = dpi
        self.valid: bool = self._image is not None

    @property
    def page_no(self) -> int:
        return self._page_no + 1

    def is_valid(self) -> bool:
        return self.valid

    def get_text_in_rect(self, bbox: BoundingBox) -> str:
        # No text extraction from raw images without OCR
        return ""

    def get_segmented_page(self) -> SegmentedPdfPage:
        # Return empty segmented page with proper dimensions for raw images
        assert self._image is not None
        page_size = self.get_size()
        bbox = BoundingBox(
            l=0.0,
            t=0.0,
            r=float(page_size.width),
            b=float(page_size.height),
            coord_origin=CoordOrigin.BOTTOMLEFT,
        )
        dimension = PdfPageGeometry(
            angle=0.0,
            rect=BoundingRectangle.from_bounding_box(bbox),
            boundary_type=PdfPageBoundaryType.CROP_BOX,
            art_bbox=bbox,
            bleed_bbox=bbox,
            crop_bbox=bbox,
            media_bbox=bbox,
            trim_bbox=bbox,
        )
        return SegmentedPdfPage(
            dimension=dimension,
            char_cells=[],
            word_cells=[],
            textline_cells=[],
            has_chars=False,
            has_words=False,
            has_lines=False,
        )

    def get_text_cells(self) -> Iterable[TextCell]:
        # No text cells on raw images
        return []

    def get_bitmap_rects(self, scale: float = 1) -> Iterable[BoundingBox]:
        # For raw images, the entire page is a bitmap
        assert self._image is not None
        page_size = self.get_size()
        full_page_bbox = BoundingBox(
            l=0.0,
            t=0.0,
            r=float(page_size.width),
            b=float(page_size.height),
            coord_origin=CoordOrigin.TOPLEFT,
        )
        if scale != 1:
            full_page_bbox = full_page_bbox.scaled(scale=scale)
        yield full_page_bbox

    def get_page_image(
        self, scale: float = 1, cropbox: BoundingBox | None = None
    ) -> Image.Image:
        assert self._image is not None
        page_size = self.get_size()

        if cropbox is None:
            left, top, right, bottom = 0.0, 0.0, page_size.width, page_size.height
        else:
            if cropbox.coord_origin != CoordOrigin.TOPLEFT:
                cropbox = cropbox.to_top_left_origin(page_size.height)
            left, top, right, bottom = cropbox.as_tuple()
            left = min(max(0.0, left), page_size.width)
            top = min(max(0.0, top), page_size.height)
            right = min(max(0.0, right), page_size.width)
            bottom = min(max(0.0, bottom), page_size.height)

        target_size = (
            max(1, round((right - left) * scale)),
            max(1, round((bottom - top) * scale)),
        )
        source_box = (
            left * self._dpi[0] / _POINTS_PER_INCH,
            top * self._dpi[1] / _POINTS_PER_INCH,
            right * self._dpi[0] / _POINTS_PER_INCH,
            bottom * self._dpi[1] / _POINTS_PER_INCH,
        )
        if target_size == self._image.size and source_box == (
            0.0,
            0.0,
            float(self._image.width),
            float(self._image.height),
        ):
            return self._image

        return self._image.resize(
            target_size,
            resample=Image.Resampling.LANCZOS,
            box=source_box,
        )

    def get_size(self) -> Size:
        assert self._image is not None
        return Size(
            width=self._image.width * _POINTS_PER_INCH / self._dpi[0],
            height=self._image.height * _POINTS_PER_INCH / self._dpi[1],
        )

    def unload(self):
        # Help GC and free memory
        self._image = None


class ImageDocumentBackend(PdfDocumentBackend):
    """Image-native backend that bypasses pypdfium2.

    Notes:
        - Subclasses PdfDocumentBackend to satisfy pipeline type checks.
        - Intentionally avoids calling PdfDocumentBackend.__init__ to skip
          the image→PDF conversion and any pypdfium2 usage.
        - Reads only the frame count when opened, so the page limits are
          checked before any pixel data is decoded. Each page decodes its
          frame on ``load_page`` into a separate Image object, which keeps
          pages thread-safe when they process in parallel.
    """

    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: BytesIO | Path,
        options: PdfBackendOptions | None = None,
    ) -> None:
        if options is None:
            options = PdfBackendOptions()
        # Bypass PdfDocumentBackend.__init__ to avoid image→PDF conversion
        AbstractDocumentBackend.__init__(self, in_doc, path_or_stream, options)
        self.options: PdfBackendOptions = options

        if self.input_format not in {InputFormat.IMAGE}:
            raise RuntimeError(
                f"Incompatible file format {self.input_format} was passed to ImageDocumentBackend."
            )

        # The source stays open until unload(); the lock serializes the seeks
        # on it, because pages can load from several threads.
        self._lock = threading.Lock()
        self._source: Image.Image | None = None
        self._frame_count = 0
        try:
            self._source = open_image(self.path_or_stream, IMAGE_INPUT_FORMATS)
            # Multi-frame formats: TIFF, GIF, ICO, animated WEBP/PNG. Other
            # formats have no n_frames attribute and hold one frame.
            self._frame_count = getattr(self._source, "n_frames", 1)
            # The first frame is the current one after open (and after
            # n_frames, which seeks back): reject a bad first frame here,
            # without decoding it.
            check_image_pixels(self._source.size, self.options.max_image_pixels)
            _get_frame_dpi(self._source)
        except Exception as e:
            self._close_source()
            raise DocumentLoadError(
                f"Could not load image for document {self.file}: {e}"
            ) from e

    def _close_source(self) -> None:
        if self._source is not None:
            self._source.close()
        self._source = None
        self._frame_count = 0

    def is_valid(self) -> bool:
        return self._frame_count > 0

    def page_count(self) -> int:
        return self._frame_count

    def load_page(self, page_no: int) -> _ImagePageBackend:
        if not (0 <= page_no < self._frame_count):
            raise IndexError(f"Page index out of range: {page_no}")
        with self._lock:
            assert self._source is not None
            if self._source.tell() != page_no:
                self._source.seek(page_no)
            # Frames of a multi-page TIFF have their own size, so each one is
            # checked before it is decoded.
            check_image_pixels(self._source.size, self.options.max_image_pixels)
            try:
                frame, dpi = _oriented_frame(self._source)
            except OSError as e:
                # MPO is a JPEG file that holds several pictures.
                if self._source.format not in ("JPEG", "MPO"):
                    raise
                frame, dpi = self._decode_truncated_jpeg(page_no)
                _log.warning(
                    "Page %d of %s is an incomplete JPEG, its missing part is blank: %s",
                    page_no + 1,
                    self.file,
                    e,
                )
            image = to_rgb(frame)
        return _ImagePageBackend(image, page_no, dpi)

    def _decode_truncated_jpeg(
        self, page_no: int
    ) -> tuple[Image.Image, tuple[float, float]]:
        """Decode the part of a frame that is present in a cut-off JPEG file.

        Pillow does the same when ``ImageFile.LOAD_TRUNCATED_IMAGES`` is set, but
        that flag applies to all images of the process.

        Raises:
            OSError: The file has no frame that can be decoded.
        """
        assert self.path_or_stream is not None
        if isinstance(self.path_or_stream, BytesIO):
            data = self.path_or_stream.getvalue()
        else:
            data = self.path_or_stream.read_bytes()
        with open_image(data + _JPEG_END_OF_IMAGE, IMAGE_INPUT_FORMATS) as source:
            source.seek(page_no)
            return _oriented_frame(source)

    @classmethod
    def supported_formats(cls) -> set[InputFormat]:
        # Only IMAGE here; PDF handling remains in PDF-oriented backends
        return {InputFormat.IMAGE}

    @classmethod
    def supports_pagination(cls) -> bool:
        return True

    def unload(self):
        with self._lock:
            self._close_source()
        super().unload()
