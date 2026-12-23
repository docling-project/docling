# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import copy
import logging
from abc import abstractmethod
from collections.abc import Iterable
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from docling_core.types.doc import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.page import (
    BoundingRectangle,
    PdfCellRenderingMode,
    PdfPageGeometry,
    PdfTextCell,
    SegmentedPdfPage,
    TextCell,
)
from PIL import Image, ImageDraw

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import Page
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import OcrMode, OcrOptions
from docling.datamodel.settings import settings
from docling.datamodel.spatial import BoundingBoxSpatialIndex
from docling.exceptions import OcrLanguageNotSupportedError
from docling.models.base_model import BaseModelWithOptions, BasePageModel
from docling.utils.ocr_language import (
    OcrLanguage,
    OcrLanguageResolver,
    OcrLanguageSupport,
)

if TYPE_CHECKING:
    from docling.backend.pdf_backend import PdfShapePrimitive

_log = logging.getLogger(__name__)

_SCIPY_IMPORT_ERROR: ImportError | None = None
try:  # pragma: no cover - import-time guard
    from scipy.ndimage import binary_dilation, find_objects, label
except ImportError as e:  # pragma: no cover - import-time guard
    _SCIPY_IMPORT_ERROR = e

_INSTALL_HINT = (
    "The 'scipy' package is required for OCR bitmap-area detection. "
    "Install it with `pip install 'docling-slim[convert-core]'`."
)


def _empty_segmented_page(page: Page) -> SegmentedPdfPage:
    """A minimal SegmentedPdfPage for pages whose native parse was skipped
    (PagePreprocessingOptions.skip_cell_extraction), sized from the page."""
    width, height = page.size.width, page.size.height
    # CoordOrigin.BOTTOMLEFT by convention: a real backend produces the
    # segmented page in bottom-left coordinates.
    rect = BoundingRectangle(
        r_x0=0,  # lower-left
        r_y0=0,
        r_x1=width,  # lower-right
        r_y1=0,
        r_x2=width,  # upper-right
        r_y2=height,
        r_x3=0,  # upper-left
        r_y3=height,
        coord_origin=CoordOrigin.BOTTOMLEFT,
    )
    bbox = BoundingBox(l=0, t=height, r=width, b=0, coord_origin=CoordOrigin.BOTTOMLEFT)
    # NOTE: angle is hardcoded to 0.0 rather than reflecting the page's true
    # rotation. No PdfPageBackend currently exposes rotation (or the individual
    # crop/media/art/bleed/trim boxes) without triggering content decoding --
    # the very work skip_cell_extraction exists to avoid. Left for future work:
    # add a cheap PdfPageBackend.get_page_geometry() primitive (pypdfium2:
    # ppage.get_rotation() plus the existing get_pdf_page_geometry() helper;
    # docling-parse sync/threaded: page_decoder.get_page_dimension()) and
    # source the dimension from it here.
    return SegmentedPdfPage(
        dimension=PdfPageGeometry(
            angle=0.0,
            rect=rect,
            boundary_type="crop_box",
            art_bbox=bbox,
            bleed_bbox=bbox,
            crop_bbox=bbox,
            media_bbox=bbox,
            trim_bbox=bbox,
        ),
        char_cells=[],
        word_cells=[],
        textline_cells=[],
    )


try:
    import cv2

    CV2_INSTALLED = True
except ImportError:
    CV2_INSTALLED = False


class _MergeCellsPriority(str, Enum):
    # Take the OCR cells ONLY if they do not overlap with any PDF cell
    PDF_FIRST = "pdf_cells_first"

    # Take the PDF cells ONLY if they do not overlap with any OCR cell
    OCR_FIRST = "ocr_cells_first"


# PDF 32000 text rendering modes that paint no ink
_INVISIBLE_RENDERING_MODES = frozenset(
    {PdfCellRenderingMode.INVISIBLE, PdfCellRenderingMode.ONLY_CLIPPING}
)


# Flag to control if the OCR cells post-processing will use all PDF cells or only the visible ones
_PDF_CELLS_POST_PROCESSING_SEGREGATION = True


def segregate_by_visibility(
    cells: Iterable[TextCell],
) -> tuple[list[TextCell], list[TextCell]]:
    """Split cells into (visible, invisible), preserving the order within each group.

    Cells carrying no rendering mode (plain `TextCell`, e.g. OCR output) count as visible,
    as does `UNKNOWN` (-1): no `Tr` operator means the PDF default mode 0 (fill).
    """
    visible: list[TextCell] = []
    invisible: list[TextCell] = []
    for cell in cells:
        if is_invisible(cell):
            invisible.append(cell)
        else:
            visible.append(cell)
    return visible, invisible


def is_invisible(cell: TextCell) -> bool:
    """Whether a PDF cell is drawn with a text rendering mode that paints no ink."""
    return (
        isinstance(cell, PdfTextCell)
        and cell.rendering_mode in _INVISIBLE_RENDERING_MODES
    )


def _ocr_full_page(options: OcrOptions, page: Page) -> bool:
    """Whether a page is OCR'd in full and its PDF cells dropped.

    True in `OcrMode.FULL_PAGE`, and, with `replace_broken_text_layer`, for a page
    whose text layer page preprocessing found broken.
    """
    if options.mode == OcrMode.FULL_PAGE:
        return True
    return options.replace_broken_text_layer and page._broken_text_layer


class BaseOcrModel(BasePageModel, BaseModelWithOptions):
    r"""
    Base class for all OCR models.
    It offers common OCR functionalities
    """

    DEFAULT_DILATION_SIZE = 20

    # A rule, an underline or a table border is at least this many times longer than it
    # is thick; anything stubbier may be part of an outlined glyph. Measured on the test
    # fixtures: a 0.8pt rule reports 145:1 stroked and 287:1 filled (pypdfium2 inflates
    # the stroke to 2pt thick), while vector letterforms report 1.3:1 to 6:1 whether
    # drawn filled or stroked, and a rule merged with the glyph it crosses reports 2.6:1.
    RULE_LIKE_ASPECT_RATIO = 12.0
    # A shape no thicker than this many text lines is a band -- a highlight, a table
    # stripe, a filled cell -- and any text on it accounts for it.
    THIN_SHAPE_LINE_HEIGHTS = 2.0
    # A thicker shape is accounted for only when text covers this share of its area.
    TEXT_BACKED_MIN_COVERAGE = 0.1
    # Hollow decorative frames (empty checkboxes, form field boxes, stroked table cells):
    # stroke-only or near-white-filled closed axis-aligned rectangles with thin strokes.
    MAX_FRAME_STROKE_WIDTH = 2.0
    # Every RGB channel at or above this value counts as white / near-white page fill.
    WHITE_FILL_MIN_CHANNEL = 240
    # Thin axis-aligned lines or filled border strips (and Word's hairline corner joints)
    # that assemble into table grids. Kept below 2.0pt so stroked glyphs like the 2pt
    # "HI" fixture stay suspicious.
    MAX_BORDER_THICKNESS = 1.5
    # A connected cluster of thin border pieces counts as a rule/table grid when it
    # contains at least one axis-aligned rule of at least this length (in points).
    MIN_RULE_LENGTH = 36.0
    # Tolerance when connecting adjacent thin border pieces into a table grid.
    BORDER_CONNECT_TOLERANCE = 0.5

    # Whether the engine can run several languages at once
    multiple_languages: ClassVar[bool] = False

    def __init__(
        self,
        *,
        enabled: bool,
        artifacts_path: Path | None,
        options: OcrOptions,
        accelerator_options: AcceleratorOptions,
    ):
        self.enabled = enabled
        self.options = options

        # Translate options.lang into a list of OcrLanguage
        self.languages: list[OcrLanguage] = (
            OcrLanguageResolver.canonicalize_ocr_languages(options.lang)
            if options.canonicalize_lang
            else []
        )

    @property
    def _engine_name(self) -> str:
        """Human-readable engine name for coverage errors."""
        return type(self).__name__.removesuffix("Model")

    def supported_ocr_languages(self) -> OcrLanguageSupport:
        """The languages this OCR engine supports, segregated in BCP47 and native"""
        return OcrLanguageSupport()

    def map_ocr_language(self, language: OcrLanguage) -> str | list[str]:
        """Map one canonical tag onto this engine's native code(s).

        A list covers an engine that answers one request with several codes;
        most engines return a single code.

        Raises:
            OcrLanguageNotSupportedError: The engine has no model for it.
        """
        if language.is_passthrough():
            raise OcrLanguageNotSupportedError(
                self._engine_name,
                language.tag(),
                supported=self.supported_ocr_languages(),
                detail="This engine needs a BCP-47 tag behind the `iso:` prefix.",
            )
        return language.bcp47_language

    def resolve_ocr_languages(self) -> list[str]:
        """Turn the canonical request into the native codes to hand the engine.

        An empty request stays empty: `lang=[]` means "the engine's own default",
        and each engine decides what that is when it reads the result.

        Applies the two uniform policies: too many languages for the engine are
        dropped with a warning (list order is preference order), and a language
        with no model is an error, never a silent substitution.
        """
        languages = list(self.languages)
        if not self.multiple_languages and len(languages) > 1:
            _log.warning(
                "%s handles one OCR language at a time. Using %s and ignoring %s; "
                "the order of `lang` is the order of preference.",
                self._engine_name,
                [languages[0].tag()],
                [lang.tag() for lang in languages[1:]],
            )
            languages = languages[:1]

        codes: list[str] = []
        for language in languages:
            mapped = self.map_ocr_language(language)
            codes.extend([mapped] if isinstance(mapped, str) else mapped)
        return list(dict.fromkeys(codes))

    def get_ocr_rects(self, page: Page) -> list[BoundingBox]:
        r"""
        Produce the input rects for the OCR according to the logic for each OcrMode
        """
        assert page.size is not None

        # Compute the OCR rects according to the mode
        ocr_rects: list[BoundingBox]

        if _ocr_full_page(self.options, page):
            if self.options.mode != OcrMode.FULL_PAGE:
                _log.info(
                    "Page %s: the text layer is broken;"
                    " replacing it with full-page OCR",
                    page.page_no,
                )
            # A big bbox covering the entire page
            ocr_rects = [
                BoundingBox(
                    l=0,
                    t=0,
                    r=page.size.width,
                    b=page.size.height,
                    coord_origin=CoordOrigin.TOPLEFT,
                )
            ]
        # Both DEFAULT and PDF_AWARE_LAYOUT_REGIONS make OCR input as layout detections eliminated by PDF cells
        elif (
            self.options.mode == OcrMode.DEFAULT
            or self.options.mode == OcrMode.PDF_AWARE_LAYOUT_REGIONS
        ):
            ocr_rects = self._find_pdf_aware_layout_ocr_rects(page)
        elif self.options.mode == OcrMode.LAYOUT_REGIONS:
            ocr_rects = self._find_layout_ocr_rects(page)
        return ocr_rects

    def _find_layout_ocr_rects(self, page: Page) -> list[BoundingBox]:
        r"""
        1. Collect the bboxes of all layout clusters.
        2. Deduplicate the candidate ocr_rects.
        """
        if page.predictions.layout is None:
            return []

        # Use every layout detection bbox as an initial ocr_rect
        ocr_rects = [c.bbox for c in page.predictions.layout.clusters]

        # Deduplicate the ocr_rects
        _, ocr_rects = self._deduplicate_rects(
            page.size, ocr_rects, dilation_size=BaseOcrModel.DEFAULT_DILATION_SIZE
        )
        return ocr_rects

    @staticmethod
    def _boxes_touch(a: BoundingBox, b: BoundingBox) -> bool:
        """Inclusive overlap test, so a zero-thickness shape segment still matches.

        `BoundingBox.overlaps` is strict and reports False for a degenerate box even
        against itself, which is precisely what a connected shape box is for a rule.
        Both boxes must share the top-left origin the shape queries document.
        """
        return a.l <= b.r and b.l <= a.r and a.t <= b.b and b.t <= a.b

    @staticmethod
    def _text_geometry(
        page: Page,
    ) -> tuple[list[BoundingBox], BoundingBoxSpatialIndex]:
        """The page's visible text cell boxes, top-left origin, with a spatial index."""
        assert page._backend is not None
        assert page.size is not None
        cells = page._backend.get_visible_text_cells()
        if cells is None:
            cells = page._backend.get_text_cells()
        boxes = [
            cell.rect.to_bounding_box().to_top_left_origin(page.size.height)
            for cell in cells
        ]
        index = BoundingBoxSpatialIndex()
        for i, box in enumerate(boxes):
            index.insert(i, box)
        return boxes, index

    @classmethod
    def _text_accounts_for(
        cls,
        probe: BoundingBox,
        text_boxes: list[BoundingBox],
        text_index: BoundingBoxSpatialIndex,
    ) -> bool:
        """Whether the text cells under `probe` explain the shape it was cut from.

        A band no thicker than a couple of text lines -- a highlight, a table
        stripe, a filled cell -- is explained by any text on it. A thicker shape
        is explained only when text covers a fair share of its area: a chart box
        with one native caption in a corner is not, and the labels drawn as paths
        inside it still need OCR.
        """
        under = [
            (box, area)
            for box in (text_boxes[i] for i in text_index.intersection(probe))
            if (area := box.intersection_area_with(probe)) > 0
        ]
        if not under:
            return False
        heights = sorted(box.height for box, _ in under)
        line_height = heights[len(heights) // 2]
        if min(probe.width, probe.height) <= cls.THIN_SHAPE_LINE_HEIGHTS * line_height:
            return True
        covered = sum(area for _, area in under)
        return covered / probe.area() >= cls.TEXT_BACKED_MIN_COVERAGE

    @staticmethod
    def _clip_box(box: BoundingBox, clip: BoundingBox) -> BoundingBox:
        """The part of `box` inside `clip`, for two boxes that `_boxes_touch`.

        Unlike `BoundingBox.get_intersection_bbox`, a degenerate result is kept
        rather than turned into `None`, so a shape that merely touches the clip
        edge yields a zero-thickness box that `_is_rule_like` then dismisses.
        """
        return BoundingBox(
            l=max(box.l, clip.l),
            t=max(box.t, clip.t),
            r=min(box.r, clip.r),
            b=min(box.b, clip.b),
            coord_origin=box.coord_origin,
        )

    @classmethod
    def _is_rule_like(cls, bbox: BoundingBox) -> bool:
        """Whether a shape is a rule, an underline or a table border.

        Decided on the shape's extent alone. A backend's stroked-segment report
        (`get_shape_lines`) cannot stand in for this: it misses rules drawn as
        filled rectangles, and it reports letterforms drawn as stroked segments
        exactly as it reports a rule.
        """
        thickness = min(bbox.width, bbox.height)
        if thickness <= 0:
            return True  # a degenerate segment is a line by construction
        return max(bbox.width, bbox.height) / thickness >= cls.RULE_LIKE_ASPECT_RATIO

    @classmethod
    def _is_near_white(cls, rgb: tuple[int, int, int]) -> bool:
        return (
            rgb[0] >= cls.WHITE_FILL_MIN_CHANNEL
            and rgb[1] >= cls.WHITE_FILL_MIN_CHANNEL
            and rgb[2] >= cls.WHITE_FILL_MIN_CHANNEL
        )

    @classmethod
    def _is_hollow_or_blank_rect(cls, prim: "PdfShapePrimitive") -> bool:
        """Whether a subpath is a hollow or white-filled axis-aligned frame.

        Matches empty checkboxes (`re S`), white-filled input field boxes (`1 1 1 rg
        ... re B`), stroked table cells, and blank white cell backgrounds, while
        rejecting dark/colored fills, solid-looking thick strokes, curves, diagonals,
        and non-rectangular paths.
        """
        if not prim.is_closed_axis_rect:
            return False
        if prim.stroked:
            min_side = min(prim.bbox.width, prim.bbox.height)
            if (
                prim.line_width > cls.MAX_FRAME_STROKE_WIDTH
                or min_side <= 3.0 * prim.line_width
            ):
                return False
        if prim.filled and not cls._is_near_white(prim.fill_rgb):
            return False
        return True

    @classmethod
    def _is_thin_border_piece(cls, prim: "PdfShapePrimitive") -> bool:
        """Whether a subpath is a thin axis-aligned border line or filled strip."""
        if prim.is_axis_line and not prim.filled and prim.stroked:
            return prim.line_width <= cls.MAX_BORDER_THICKNESS
        if prim.is_closed_axis_rect and (prim.filled or prim.stroked):
            if prim.stroked and prim.line_width > cls.MAX_BORDER_THICKNESS:
                return False
            return min(prim.bbox.width, prim.bbox.height) <= cls.MAX_BORDER_THICKNESS
        return False

    @classmethod
    def _is_four_stroke_rect(
        cls,
        members: list["PdfShapePrimitive"],
        comp_bbox: BoundingBox,
    ) -> bool:
        """Whether 4 thin axis-aligned line segments form one hollow rectangle."""
        if len(members) != 4:
            return False
        if not all(m.is_axis_line and not m.filled and m.stroked for m in members):
            return False
        w, h = comp_bbox.width, comp_bbox.height
        max_lw = max(m.line_width for m in members)
        if min(w, h) <= 3.0 * max_lw:
            return False
        tol = cls.MAX_BORDER_THICKNESS + 1e-2
        has_top = has_bottom = has_left = has_right = False
        for m in members:
            b = m.bbox
            if b.width >= 0.8 * w and b.height <= tol:
                if abs(b.t - comp_bbox.t) <= tol:
                    has_top = True
                elif abs(b.b - comp_bbox.b) <= tol:
                    has_bottom = True
            elif b.height >= 0.8 * h and b.width <= tol:
                if abs(b.l - comp_bbox.l) <= tol:
                    has_left = True
                elif abs(b.r - comp_bbox.r) <= tol:
                    has_right = True
        return has_top and has_bottom and has_left and has_right

    @staticmethod
    def _connected_components(
        boxes: list[BoundingBox], tolerance: float = 0.0
    ) -> list[tuple[BoundingBox, list[int]]]:
        """Group overlapping boxes (within `tolerance`) into connected components.

        A box leaves the pool as soon as its component is known, so a pile of boxes that
        all overlap is not compared pair by pair.
        """
        if not boxes:
            return []
        coords = np.array([box.as_tuple() for box in boxes], dtype=float)
        low = np.minimum(coords[:, :2], coords[:, 2:])
        high = np.maximum(coords[:, :2], coords[:, 2:])

        # Sort along the axis the boxes are spread over, so that each box is compared
        # only with those that start before it ends.
        axis = int(np.ptp(low[:, 1]) > np.ptp(low[:, 0]))
        order = np.argsort(low[:, axis], kind="stable")
        low, high = low[order], high[order]
        starts, ends = low[:, axis], high[:, axis]
        cross_starts, cross_ends = low[:, 1 - axis], high[:, 1 - axis]
        limits = np.searchsorted(starts, ends + tolerance, side="right")

        found: list[list[int]] = []
        pool = np.arange(len(boxes))  # sorted; everything before `head` is assigned
        head = 0
        while head < len(pool):
            members = [int(pool[head])]
            head += 1
            for i in members:  # grows while the component does
                stop = head + int(np.searchsorted(pool[head:], limits[i]))
                near = pool[head:stop]
                hit = (
                    (ends[near] >= starts[i] - tolerance)
                    & (cross_starts[near] <= cross_ends[i] + tolerance)
                    & (cross_ends[near] >= cross_starts[i] - tolerance)
                )
                if hit.any():
                    members.extend(near[hit].tolist())
                    rest = near[~hit]
                    head = stop - len(rest)
                    pool[head:stop] = rest
            found.append(sorted(order[members].tolist()))

        components: list[tuple[BoundingBox, list[int]]] = []
        for ids in sorted(found):
            left, top = coords[ids, :2].min(axis=0).tolist()
            right, bottom = coords[ids, 2:].max(axis=0).tolist()
            components.append(
                (
                    BoundingBox(
                        l=left,
                        t=top,
                        r=right,
                        b=bottom,
                        coord_origin=boxes[ids[0]].coord_origin,
                    ),
                    ids,
                )
            )
        return components

    @classmethod
    def _glyphs_on_rules(cls, runs: list[BoundingBox]) -> list[BoundingBox]:
        """Thin-stroked glyphs among collinear border runs that include a long rule.

        Look for joined short strokes with a free end, or stems joined by a
        short crossbar. Table cell borders end on other borders. Comb ticks meet
        their baseline only at their ends.
        """
        tol = cls.BORDER_CONNECT_TOLERANCE
        index = BoundingBoxSpatialIndex()
        for i, run in enumerate(runs):
            index.insert(i, run)

        def ends_of(run: BoundingBox) -> Iterable[BoundingBox]:
            reach = cls.MAX_BORDER_THICKNESS
            left, top, right, bottom = run.l, run.t, run.r, run.b
            if run.width >= run.height:
                ends = [
                    (left - tol, top - tol, left + reach, bottom + tol),
                    (right - reach, top - tol, right + tol, bottom + tol),
                ]
            else:
                ends = [
                    (left - tol, top - tol, right + tol, top + reach),
                    (left - tol, bottom - reach, right + tol, bottom + tol),
                ]
            for end in ends:
                yield BoundingBox.from_tuple(end, origin=run.coord_origin)

        longest = max(max(run.width, run.height) for run in runs)
        is_glyph_run = [
            max(run.width, run.height) > cls.MAX_BORDER_THICKNESS for run in runs
        ]
        # Free-ended runs. Keep the longest runs as rules when an open table
        # leaves their ends exposed, unless a run meets only one short bar no
        # less than a quarter of its length (a standalone tall H).
        free: set[int] = set()
        for i, run in enumerate(runs):
            if not is_glyph_run[i]:
                continue
            if not any(
                all(j == i for j in index.intersection(end)) for end in ends_of(run)
            ):
                continue
            if max(run.width, run.height) < longest - tol:
                free.add(i)
                continue
            # Too long for any short bar, so do not look up all that crosses it.
            if max(run.width, run.height) >= 4.0 * cls.MIN_RULE_LENGTH:
                continue
            expanded = BoundingBox(
                l=run.l - tol,
                t=run.t - tol,
                r=run.r + tol,
                b=run.b + tol,
                coord_origin=run.coord_origin,
            )
            neighbors = [j for j in index.intersection(expanded) if j != i]
            if len(neighbors) == 1:
                bar = runs[neighbors[0]]
                bar_len = max(bar.width, bar.height)
                if (
                    bar_len < cls.MIN_RULE_LENGTH
                    and max(run.width, run.height) <= 4.0 * bar_len
                ):
                    free.add(i)

        if not free:
            return []

        def stem_at(bar: BoundingBox, end: BoundingBox) -> int | None:
            # A stem extends past the crossbar, unlike a tick on a baseline.
            for j in index.intersection(end):
                if j not in free:
                    continue
                stem = runs[j]
                if bar.width >= bar.height:
                    if stem.t < bar.t - tol and stem.b > bar.b + tol:
                        return j
                elif stem.l < bar.l - tol and stem.r > bar.r + tol:
                    return j
            return None

        stroke_ids: set[int] = set()
        for i, bar in enumerate(runs):
            if not is_glyph_run[i] or max(bar.width, bar.height) >= cls.MIN_RULE_LENGTH:
                continue
            stroke_ids.add(i)
            first, last = ends_of(bar)
            a = stem_at(bar, first)
            if a is not None:
                b = stem_at(bar, last)
                if b is not None and a != b:
                    stroke_ids.update((a, b))

        candidates = sorted(stroke_ids)
        return [
            glyph
            for glyph, members in cls._connected_components(
                [runs[i] for i in candidates], tolerance=tol
            )
            if len(members) > 1 and any(candidates[m] in free for m in members)
        ]

    @classmethod
    def _filter_ocr_relevant_shapes(
        cls, primitives: list["PdfShapePrimitive"]
    ) -> list[BoundingBox]:
        """Drop hollow frames and thin table-grid borders, then merge the rest."""
        suspicious: list[BoundingBox] = []
        border_candidates: list[PdfShapePrimitive] = []

        for prim in primitives:
            if not prim.filled and not prim.stroked:
                continue
            if cls._is_hollow_or_blank_rect(prim):
                continue
            if cls._is_thin_border_piece(prim):
                border_candidates.append(prim)
            else:
                suspicious.append(prim.bbox)

        if border_candidates:
            border_boxes = [p.bbox for p in border_candidates]
            for comp_bbox, member_ids in cls._connected_components(
                border_boxes, tolerance=cls.BORDER_CONNECT_TOLERANCE
            ):
                members = [border_candidates[i] for i in member_ids]
                member_boxes = [m.bbox for m in members]
                # Join collinear pieces first: a border is often drawn cell by cell.
                runs = [
                    run
                    for group in (
                        [b for b in member_boxes if b.width >= b.height],
                        [b for b in member_boxes if b.height >= b.width],
                    )
                    for run, _ in cls._connected_components(
                        group, tolerance=cls.BORDER_CONNECT_TOLERANCE
                    )
                ]
                has_long_rule = any(
                    max(run.width, run.height) >= cls.MIN_RULE_LENGTH
                    and cls._is_rule_like(run)
                    for run in runs
                )
                if has_long_rule:
                    suspicious.extend(cls._glyphs_on_rules(runs))
                    continue
                if cls._is_four_stroke_rect(members, comp_bbox):
                    continue
                suspicious.append(comp_bbox)

        return [
            comp_bbox
            for comp_bbox, _ in cls._connected_components(suspicious, tolerance=0.0)
        ]

    @classmethod
    def _has_unexplained_shape(
        cls,
        shape_boxes: list[BoundingBox],
        cluster_bbox: BoundingBox,
        page: Page,
        text_geometry: list[tuple[list[BoundingBox], BoundingBoxSpatialIndex]],
    ) -> bool:
        """Whether any shape in `shape_boxes` leaves unexplained ink inside `cluster_bbox`."""
        for shape in shape_boxes:
            if not cls._boxes_touch(shape, cluster_bbox):
                continue
            if cls._is_rule_like(shape):
                continue
            # Judge only the part of the shape that lies inside the cluster. A
            # connected shape can reach far beyond it -- an outlined glyph fused
            # with a page-wide fill, say -- and text under the fill elsewhere on
            # the page says nothing about the glyph. A sliver of a neighbouring
            # fill that just crosses the cluster edge is treated like a rule.
            probe = cls._clip_box(shape, cluster_bbox)
            if cls._is_rule_like(probe):
                continue
            if not text_geometry:
                text_geometry.append(cls._text_geometry(page))
            text_boxes, text_index = text_geometry[0]
            if not cls._text_accounts_for(probe, text_boxes, text_index):
                return True
        return False

    def _find_pdf_aware_layout_ocr_rects(self, page: Page) -> list[BoundingBox]:
        r"""
        Compute the OCR rects from the layout clusters of a programmatic PDF.

        1. Start from the layout clusters.
        2. Keep the clusters that need OCR:
           - Clusters overlapping a bitmap (their text may be rasterised).
           - Clusters without any visible programmatic text (their text may be
             vector-outlined, or the region may be empty).
           - Clusters whose text layer does not account for every shape in them,
             i.e. a shape that is neither a stroked segment nor sitting behind text.
           A shape alone does not force OCR: rules, underlines and table borders
           routinely cross clusters of perfectly good programmatic text, and OCR-ing
           those is both slow and lossier than the text layer (#4174, #4139). But
           the converse is just as lossy -- a glyph drawn as a filled path is absent
           from the text layer, so a cluster mixing one with real text still needs
           OCR (#4209). A shape counts as a rule when its extent says so: long and
           thin. That holds whether the rule was stroked or filled, and it does not
           mistake letterforms for rules the way a stroked-segment report does.
           Whether text accounts for a shape is judged on the part of the shape
           inside the cluster only: a connected shape may extend well past the
           cluster, and text under it elsewhere cannot account for what is here.
           Any text on a band no thicker than a couple of lines accounts for it;
           a thicker shape needs text over a fair share of its area, since one
           native caption inside a chart says nothing about the labels drawn as
           paths in it.
        3. Deduplicate the remaining cluster bboxes.
        """
        if page.predictions.layout is None:
            return []
        if page._backend is None:
            return self._find_layout_ocr_rects(page)

        assert page.size is not None
        backend = page._backend

        # Probe the backend to decide if `has_content_in()` is available or indexing is needed
        page_bbox = BoundingBox(
            l=0,
            t=0,
            r=page.size.width,
            b=page.size.height,
            coord_origin=CoordOrigin.TOPLEFT,
        )
        use_backend_queries = backend.has_content_in(bbox=page_bbox) is not None

        # Text cell geometry, read at most once. The spatial-index path needs it for
        # every cluster; the native-query path only for clusters that carry both text
        # and shapes, so it is read lazily there.
        text_boxes: list[BoundingBox] | None = None
        text_index: BoundingBoxSpatialIndex | None = None
        non_text_index: BoundingBoxSpatialIndex | None = None
        if not use_backend_queries:
            text_boxes, text_index = self._text_geometry(page)

            # Index for the bitmaps. Shapes are deliberately left out (see docstring).
            non_text_index = BoundingBoxSpatialIndex()
            for i, bbox in enumerate(backend.get_bitmap_rects()):
                non_text_index.insert(i, bbox)

        # Page shape geometry, read at most once and only if some cluster turns out to
        # carry both text and shapes. Reading it is costly on chart-heavy pages, and
        # the overwhelming majority of text clusters never need it.
        shape_boxes: list[BoundingBox] | None = None
        # Per-subpath refined shapes, read at most once and only when a connected
        # shape box would otherwise send a text-bearing cluster to OCR.
        refined_loaded = False
        refined_shape_boxes: list[BoundingBox] | None = None
        text_geometry: list[tuple[list[BoundingBox], BoundingBoxSpatialIndex]] = (
            [(text_boxes, text_index)]
            if text_boxes is not None and text_index is not None
            else []
        )

        # Collect the non-eliminated cluster bboxes
        ocr_rects: list[BoundingBox] = []
        for cluster in page.predictions.layout.clusters:
            cluster_bbox = cluster.bbox

            if use_backend_queries:
                has_bitmap = backend.has_content_in(
                    bbox=cluster_bbox, chars=False, shapes=False, bitmaps=True
                )
            else:
                assert non_text_index is not None
                has_bitmap = any(
                    True for _ in non_text_index.intersection(cluster_bbox)
                )

            if has_bitmap:
                ocr_rects.append(cluster_bbox)
                continue

            # Of the rest, only the clusters without any programmatic text need OCR.
            if use_backend_queries:
                has_text = backend.has_content_in(
                    bbox=cluster_bbox, chars=True, shapes=False, bitmaps=False
                )
            else:
                assert text_index is not None
                has_text = any(True for _ in text_index.intersection(cluster_bbox))

            if not has_text:
                ocr_rects.append(cluster_bbox)
                continue

            # The cluster carries programmatic text, but that text layer need not
            # account for all of it: glyphs drawn as filled paths are invisible to it.
            # A shape is accounted for when it is a rule, a hollow frame, a thin table
            # border grid, or sits behind text. Anything else may be an outlined glyph,
            # so the cluster still needs OCR.
            if (
                backend.has_content_in(
                    bbox=cluster_bbox, chars=False, shapes=True, bitmaps=False
                )
                is False
            ):
                continue  # no shapes here, so the text layer accounts for everything

            if shape_boxes is None:
                shape_boxes = backend.get_connected_shape_bounding_boxes() or []

            if not self._has_unexplained_shape(
                shape_boxes, cluster_bbox, page, text_geometry
            ):
                continue

            if not refined_loaded:
                refined_loaded = True
                primitives = backend.get_shape_primitives()
                if primitives is not None:
                    refined_shape_boxes = self._filter_ocr_relevant_shapes(primitives)

            if refined_shape_boxes is None:
                ocr_rects.append(cluster_bbox)
            elif self._has_unexplained_shape(
                refined_shape_boxes, cluster_bbox, page, text_geometry
            ):
                ocr_rects.append(cluster_bbox)

        # Deduplicate the surviving cluster bboxes.
        _, ocr_rects = self._deduplicate_rects(
            page.size, ocr_rects, dilation_size=BaseOcrModel.DEFAULT_DILATION_SIZE
        )

        return ocr_rects

    def _deduplicate_rects(
        self, size: Size, rects: Iterable[BoundingBox], dilation_size=0
    ) -> tuple[float, list[BoundingBox]]:
        r"""
        Deduplicate the given rects and compute the coverage ratio defined as sum(rects)/image_size

        1. Rasterize the rects into a blank binary black-white image.
           - The background is black and the rects are white.
        2. Optionally apply a small binary dilation on the rects.
        3. Identify the bounding boxes around the "white" regions of the binary image.
        4. Compute the coverage as the ratio of white pixels in the image to the page area.
        5. Return the coverage and the discovered bboxes.
        """
        image = Image.new(
            "1", (round(size.width), round(size.height))
        )  # '1' mode is binary

        # Draw all bitmap rects into a binary image
        draw = ImageDraw.Draw(image)
        for rect in rects:
            x0, y0, x1, y1 = rect.as_tuple()
            x0, y0, x1, y1 = round(x0), round(y0), round(x1), round(y1)
            draw.rectangle([(x0, y0), (x1, y1)], fill=1)

        np_image = np.array(image)

        if _SCIPY_IMPORT_ERROR is not None:
            raise ImportError(_INSTALL_HINT) from _SCIPY_IMPORT_ERROR

        if dilation_size > 0:
            # Grow the rects by dilation_size / 2 pixels in all directions.
            kernel = np.ones((dilation_size, dilation_size), dtype=np.uint8)
            if CV2_INSTALLED:
                np_image = cv2.dilate(
                    (np_image > 0).astype(np.uint8), kernel, iterations=1
                )
            else:
                np_image = binary_dilation(np_image > 0, structure=kernel)

        # Find the connected components
        labeled_image, _ = label(np_image > 0)  # Label white regions

        # Find enclosing bounding boxes for each connected component.
        slices = find_objects(labeled_image)
        bounding_boxes = [
            BoundingBox(
                l=slc[1].start,
                t=slc[0].start,
                r=slc[1].stop - 1,
                b=slc[0].stop - 1,
                coord_origin=CoordOrigin.TOPLEFT,
            )
            for slc in slices
        ]

        # A component can lie inside the enclosing box of another one, e.g. a block
        # framed on three sides by other clusters. OCR-ing both boxes would read the
        # enclosed content twice, so keep only the boxes no other box contains.
        bounding_boxes = self._drop_contained_rects(bounding_boxes)

        # Compute area fraction on page covered by bitmaps
        area_frac = np.sum(np_image > 0) / (size.width * size.height)
        return (area_frac, bounding_boxes)  # fraction covered  # boxes

    @staticmethod
    def _drop_contained_rects(rects: list[BoundingBox]) -> list[BoundingBox]:
        """Remove every rect that lies fully inside another rect of the list.

        Rects are visited from the largest to the smallest, so a rect is compared
        only with the rects already kept. A rect inside a dropped rect is also
        inside the rect that dropped it. The kept rects stay in the input order.
        """
        order = sorted(range(len(rects)), key=lambda i: rects[i].area(), reverse=True)
        kept: list[int] = []
        for i in order:
            box = rects[i]
            if not any(
                rects[k].l <= box.l
                and rects[k].t <= box.t
                and box.r <= rects[k].r
                and box.b <= rects[k].b
                for k in kept
            ):
                kept.append(i)
        return [rects[i] for i in sorted(kept)]

    def post_process_cells(
        self,
        ocr_cells: list[TextCell],
        page: Page,
        conv_res: ConversionResult,
        priority: _MergeCellsPriority | None = None,
    ) -> None:
        r"""
        Post-process the OCR cells and update the page object according to the algorithm:

        - If FULL_PAGE, or with `replace_broken_text_layer` the page's text layer is
          broken (`is_broken_text_layer`):
          Any existing PDF cells are ignored and only the OCR cells are used.
          A page replaced for `replace_broken_text_layer` keeps its invisible cells.
        - If LAYOUT_REGIONS or PDF_AWARE_LAYOUT_REGIONS and the priority parameter is None,
          the priority is auto-selected based on the OcrMode:
              - OCR_FIRST when LAYOUT_REGIONS
              - PDF_FIRST when PDF_AWARE_LAYOUT_REGIONS
          Check the comments on _MergeCellsPriority for the semantic of each priority value
        """
        # Get existing cells from the read-only property
        existing_cells = page.cells

        # Combine existing and OCR cells with overlap filtering
        full_page = _ocr_full_page(self.options, page)
        # A replaced broken text layer keeps its invisible cells, as in the merge
        keep_invisible = full_page and self.options.mode != OcrMode.FULL_PAGE
        if full_page:
            final_cells = ocr_cells
            if keep_invisible:
                _, invisible_cells = segregate_by_visibility(existing_cells)
                final_cells = self._merge_cells_by_priority(
                    final_cells, invisible_cells
                )
        else:
            if priority is None:
                priority = (
                    _MergeCellsPriority.OCR_FIRST
                    if self.options.mode == OcrMode.LAYOUT_REGIONS
                    else _MergeCellsPriority.PDF_FIRST
                )
            final_cells = self._merge_ocr_and_pdf_cells(
                ocr_cells,
                existing_cells,
                priority,
                segregate_pdf_cells=_PDF_CELLS_POST_PROCESSING_SEGREGATION,
            )

        # Re-index in-place
        for i, cell in enumerate(final_cells):
            cell.index = i

        if page.parsed_page is None:
            # No native parse ran (e.g. skip_cell_extraction): create an empty
            # SegmentedPdfPage so the OCR output has somewhere to live.
            page.parsed_page = _empty_segmented_page(page)

        # Update parsed_page.textline_cells directly
        page.parsed_page.textline_cells = final_cells
        page.parsed_page.has_lines = len(final_cells) > 0

        # In OcrMode.FULL_PAGE, PDF-extracted word/char cells are unreliable. Keep only OCR cells
        if full_page:
            page.parsed_page.word_cells = [
                c
                for c in page.parsed_page.word_cells
                if c.from_ocr or (keep_invisible and is_invisible(c))
            ]
            page.parsed_page.char_cells = [
                c
                for c in page.parsed_page.char_cells
                if c.from_ocr or (keep_invisible and is_invisible(c))
            ]
            page.parsed_page.has_words = len(page.parsed_page.word_cells) > 0
            page.parsed_page.has_chars = len(page.parsed_page.char_cells) > 0

        ocr_confidences = [c.confidence for c in final_cells if c.from_ocr]
        if ocr_confidences:
            conv_res.confidence.pages[page.page_no].ocr_score = float(
                np.mean(ocr_confidences)
            )

    def _merge_ocr_and_pdf_cells(
        self,
        ocr_cells: list[TextCell],
        pdf_cells: list[TextCell],
        priority: _MergeCellsPriority,
        segregate_pdf_cells: bool = True,
    ) -> list[TextCell]:
        r"""
        Merge PDF and OCR cells, resolving overlaps according to `priority`.

        When `segregate_pdf_cells` is True, the OCR cells are merged only with the visible PDF
        cells and the invisible ones are put back afterwards. Otherwise, the OCR cells are merged
        with all the PDF cells indiscriminately.
        """
        visible_cells: list[TextCell]
        invisible_cells: list[TextCell]
        if segregate_pdf_cells:
            visible_cells, invisible_cells = segregate_by_visibility(pdf_cells)
        else:
            visible_cells, invisible_cells = list(pdf_cells), []

        # The prioritized cells are always kept
        # the secondary cells are added only where they don't overlap a prioritized cell.
        if priority == _MergeCellsPriority.PDF_FIRST:
            prioritized_cells, secondary_cells = visible_cells, ocr_cells
        else:
            prioritized_cells, secondary_cells = ocr_cells, visible_cells

        merged_cells = self._merge_cells_by_priority(prioritized_cells, secondary_cells)

        # Put the invisible cells back
        if invisible_cells:
            merged_cells = self._merge_cells_by_priority(merged_cells, invisible_cells)

        return merged_cells

    def _merge_cells_by_priority(
        self,
        prioritized_cells: list[TextCell],
        secondary_cells: list[TextCell],
    ) -> list[TextCell]:
        r"""
        Keep every prioritized cell, plus the secondary cells that overlap none of them.
        """
        idx = BoundingBoxSpatialIndex()

        # The R-tree bbox intersection is a weak criterion but it works.
        merged_cells = list(prioritized_cells)

        if len(prioritized_cells) <= len(secondary_cells):
            # Index the (smaller) prioritized cells; keep each secondary cell that
            # doesn't overlap any of them.
            for i, cell in enumerate(prioritized_cells):
                idx.insert(i, cell.rect.to_bounding_box())
            for cell in secondary_cells:
                overlaps = any(
                    True for _ in idx.intersection(cell.rect.to_bounding_box())
                )
                if not overlaps:
                    merged_cells.append(cell)
        else:
            # Index the (smaller) secondary cells; drop the ones overlapping any
            # prioritized cell and keep the rest.
            for i, cell in enumerate(secondary_cells):
                idx.insert(i, cell.rect.to_bounding_box())
            overlapping_ids: set[int] = set()
            for cell in prioritized_cells:
                overlapping_ids.update(idx.intersection(cell.rect.to_bounding_box()))
            merged_cells.extend(
                cell
                for i, cell in enumerate(secondary_cells)
                if i not in overlapping_ids
            )

        return merged_cells

    def draw_ocr_rects_and_cells(self, conv_res, page, ocr_rects, show: bool = False):
        r"""
        - OCR input rects: Yellow panes
        - OCR detected text: Magenta bboxes
        - PDF text: Gray bboxes
        """
        image = copy.deepcopy(page.image)
        scale_x = image.width / page.size.width
        scale_y = image.height / page.size.height

        draw = ImageDraw.Draw(image, "RGBA")

        # Draw OCR rectangles as yellow filled rect
        for rect in ocr_rects:
            x0, y0, x1, y1 = rect.as_tuple()
            y0 *= scale_y
            y1 *= scale_y
            x0 *= scale_x
            x1 *= scale_x

            shade_color = (255, 255, 0, 40)  # transparent yellow
            draw.rectangle([(x0, y0), (x1, y1)], fill=shade_color, outline=None)

        # Draw OCR and programmatic cells
        for tc in page.cells:
            x0, y0, x1, y1 = tc.rect.to_bounding_box().as_tuple()
            y0 *= scale_y
            y1 *= scale_y
            x0 *= scale_x
            x1 *= scale_x

            if y1 <= y0:
                y1, y0 = y0, y1

            color = "magenta" if tc.from_ocr else "gray"

            draw.rectangle([(x0, y0), (x1, y1)], outline=color)

        if show:
            image.show()
        else:
            out_path: Path = (
                Path(settings.debug.debug_output_path)
                / f"debug_{conv_res.input.file.stem}"
            )
            out_path.mkdir(parents=True, exist_ok=True)

            out_file = out_path / f"ocr_page_{page.page_no:05}.png"
            image.save(str(out_file), format="png")

    @abstractmethod
    def __call__(
        self, conv_res: ConversionResult, page_batch: Iterable[Page]
    ) -> Iterable[Page]:
        pass

    @classmethod
    @abstractmethod
    def get_options_type(cls) -> type[OcrOptions]:
        pass
