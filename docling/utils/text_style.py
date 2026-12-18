# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Read bold, italic and underline text from the text layer of a PDF page with PDFium.

- Bold: the font name (``Arial,Bold``, ``Times-BoldItalic``), or fill-and-stroke rendering
  (render mode 2), which word processors use for synthetic bold.
- Italic: the font name, the font's italic flag or italic angle, or a sheared text matrix
  (synthetic italic).
- Underline: a PDF has no underlined text, only a thin path drawn under the words. A path
  counts as an underline when it sits just under the baseline, is thin for the font size,
  starts and ends on glyph edges, and is not part of a table grid.

PDFium's font weight is not used: many PDFs report the same weight for every face.

Units: tight character boxes, the character origin as the baseline, and the font size scaled
by the vertical scale of the text matrix. Underline geometry stays in PDFium's page space;
the display frame is only used to find the characters inside an item's box.
"""

from __future__ import annotations

import bisect
import ctypes
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from docling_core.types.doc import Size

from docling.utils.font_style import parse_font_style
from docling.utils.locks import pypdfium2_lock
from docling.utils.pdf_char_geometry import PdfPageChars
from docling.utils.script_position import align_chars

if TYPE_CHECKING:
    import pypdfium2 as pdfium

# Underline: a path at most this tall (points) and at least this wide is a candidate line.
UNDERLINE_MAX_HEIGHT = 3.0
UNDERLINE_MIN_WIDTH = 2.0
# Top of the line under the baseline, in font sizes. Strikethrough sits above the baseline
# and table row rules about 1.2 font sizes below it.
UNDERLINE_GAP = (0.0, 0.3)
# Line thickness, in font sizes.
UNDERLINE_MAX_THICKNESS = 0.12
# The line starts on a glyph's left edge and ends near a glyph's right edge (an underlined
# trailing space runs past it), in font sizes. Or both ends sit within START of either edge
# of a glyph (underlined leading spaces, monospace trailing spaces).
UNDERLINE_MAX_START = 0.22
UNDERLINE_MAX_END = 0.6
# A vertical rule (at most this wide, points) at either end of a line (within this, points)
# boxes it: the line is a table grid line.
VERTICAL_RULE_MAX_WIDTH = 3.0
BOXED_TOLERANCE = 1.5
# Pages with more thin paths than this (hatching, chart grids) get no underlines: the
# underline test is not worth its cost there.
MAX_THIN_PATHS = 5000
# Character checks the underline test may make on one page. Real pages need a few thousand;
# a page that needs more (many lines under a dense band of text) gets no underlines.
MAX_UNDERLINE_CHECKS = 200_000
# A line must cover this share of a character's width.
MIN_UNDERLINE_OVERLAP = 0.8
# Characters whose baselines differ by less than this share of the size share a line.
SAME_LINE = 0.3
# Shear of the text matrix (share of its vertical scale) that marks synthetic italic.
ITALIC_SHEAR = 0.05
BOLD_WEIGHT = 600

_FLAG_ITALIC = 1 << 6
_RENDER_FILL_STROKE = 2
# PDF 32000 text rendering modes that paint no ink: invisible (3) and clipping only (7).
_INVISIBLE_RENDER_MODES = frozenset({3, 7})
# Baseline slope (share of the horizontal scale) beyond which text is not horizontal.
_MAX_BASELINE_SLOPE = 0.01


class TextStyle(NamedTuple):
    bold: bool = False
    italic: bool = False
    underline: bool = False


PLAIN = TextStyle()


@dataclass(slots=True)
class StyledChar:
    """One visible horizontal character, in PDFium's unrotated page space (bottom-left)."""

    text: str
    left: float
    right: float
    bottom: float
    top: float
    baseline: float
    size: float
    bold: bool
    italic: bool
    underline: bool = False

    @property
    def style(self) -> TextStyle:
        return TextStyle(self.bold, self.italic, self.underline)


# A path's horizontal and vertical extent: (x0, x1, bottom, top).
Extent = tuple[float, float, float, float]


@dataclass
class StyledPage:
    """The styled characters of a page, with their boxes in Docling's page frame."""

    chars: list[StyledChar]
    # Display-frame (bottom-left origin) box of each character.
    boxes: list[tuple[float, float, float, float]]


@dataclass(frozen=True)
class StyledRun:
    """A slice of an item's text with one style."""

    text: str
    style: TextStyle
    # (position in ``text``, index in the item's characters) of each matched character.
    chars: tuple[tuple[int, int], ...]


def read_styled_page(
    pdf: pdfium.PdfDocument,
    page_index: int,
    tables: Sequence[tuple[float, float, float, float]] = (),
) -> StyledPage:
    """Return the styled characters of a page (0-based).

    ``tables`` are boxes (l, b, r, t) in the display frame, bottom-left origin: a line
    inside one is a table rule, never an underline.
    """
    import pypdfium2.raw as pdfium_c

    with pypdfium2_lock:
        page = pdf[page_index]
        try:
            width, height = page.get_size()
            rotation = page.get_rotation()
            left_x, bottom_y = page.get_bbox()[:2]
            text_page = page.get_textpage()
            try:
                chars = _read_chars(text_page.raw, pdfium_c)
            finally:
                text_page.close()
            lines, verticals = _thin_paths(page.raw, pdfium_c)
        finally:
            page.close()

    frame = PdfPageChars(
        chars=[],
        rotation=rotation,
        display_size=Size(width=width, height=height),
        origin=(left_x, bottom_y),
    )
    display = frame.to_display_frame

    def in_table(box: tuple[float, float, float, float]) -> bool:
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in tables)

    if len(lines) + len(verticals) > MAX_THIN_PATHS:
        lines = []
    lines = [ln for ln in lines if not in_table(display((ln[0], ln[2], ln[1], ln[3])))]
    mark_underlines(chars, lines, verticals)
    return StyledPage(
        chars, [display((c.left, c.bottom, c.right, c.top)) for c in chars]
    )


def _font_style(font, text_page, index: int, pdfium_c) -> tuple[bool, bool]:
    """Bold and italic from the font: its name, then its italic flag and angle."""
    length = pdfium_c.FPDFFont_GetBaseFontName(font, None, 0)
    buffer = ctypes.create_string_buffer(length)
    pdfium_c.FPDFFont_GetBaseFontName(font, buffer, length)
    style = parse_font_style(buffer.value.decode("latin-1"))
    flags, angle = ctypes.c_int(), ctypes.c_int()
    pdfium_c.FPDFText_GetFontInfo(text_page, index, None, 0, flags)
    pdfium_c.FPDFFont_GetItalicAngle(font, angle)
    italic = style.italic or bool(flags.value & _FLAG_ITALIC) or angle.value != 0
    return style.weight >= BOLD_WEIGHT, italic


def _read_chars(text_page, pdfium_c) -> list[StyledChar]:
    left, right, bottom, top = (ctypes.c_double() for _ in range(4))
    origin_x, origin_y = ctypes.c_double(), ctypes.c_double()
    matrix = pdfium_c.FS_MATRIX()
    fonts: dict[int | None, tuple[bool, bool]] = {}
    chars: list[StyledChar] = []
    for index in range(pdfium_c.FPDFText_CountChars(text_page)):
        code = pdfium_c.FPDFText_GetUnicode(text_page, index)
        if (
            code <= 0
            or chr(code).isspace()
            or pdfium_c.FPDFText_IsGenerated(text_page, index) == 1
        ):
            continue
        text_object = pdfium_c.FPDFText_GetTextObject(text_page, index)
        if not text_object:
            continue
        mode = pdfium_c.FPDFTextObj_GetTextRenderMode(text_object)
        if mode in _INVISIBLE_RENDER_MODES or not (
            pdfium_c.FPDFText_GetCharBox(text_page, index, left, right, bottom, top)
            and pdfium_c.FPDFText_GetCharOrigin(text_page, index, origin_x, origin_y)
            and pdfium_c.FPDFText_GetMatrix(text_page, index, matrix)
        ):
            continue
        # Horizontal from the matrix's baseline direction, not PDFium's character angle,
        # which also turns with shear and would drop synthetic italic.
        if matrix.a <= 0 or abs(matrix.b) > _MAX_BASELINE_SLOPE * matrix.a:
            continue
        size = (
            pdfium_c.FPDFText_GetFontSize(text_page, index)
            * abs(matrix.a * matrix.d - matrix.b * matrix.c)
            / (math.hypot(matrix.a, matrix.b) or 1)
        )
        if size <= 0:
            continue
        font = pdfium_c.FPDFTextObj_GetFont(text_object)
        key = ctypes.cast(font, ctypes.c_void_p).value
        if key not in fonts:
            fonts[key] = _font_style(font, text_page, index, pdfium_c)
        bold, italic = fonts[key]
        sheared = bool(matrix.d) and abs(matrix.c) > ITALIC_SHEAR * abs(matrix.d)
        chars.append(
            StyledChar(
                text=chr(code),
                left=left.value,
                right=right.value,
                bottom=bottom.value,
                top=top.value,
                baseline=origin_y.value,
                size=size,
                bold=bold or mode == _RENDER_FILL_STROKE,
                italic=italic or sheared,
            )
        )
    return chars


def _thin_paths(page, pdfium_c) -> tuple[list[Extent], list[Extent]]:
    """The thin horizontal and vertical paths drawn directly on the page."""
    x0, y0, x1, y1 = (ctypes.c_float() for _ in range(4))
    horizontal: list[Extent] = []
    vertical: list[Extent] = []
    # Paths inside form XObjects are not read: placing them needs the form's matrix, and a
    # misplaced rule would be a false underline.
    for index in range(pdfium_c.FPDFPage_CountObjects(page)):
        path = pdfium_c.FPDFPage_GetObject(page, index)
        if pdfium_c.FPDFPageObj_GetType(path) != pdfium_c.FPDF_PAGEOBJ_PATH:
            continue
        if not pdfium_c.FPDFPageObj_GetBounds(path, x0, y0, x1, y1):
            continue
        width, height = x1.value - x0.value, y1.value - y0.value
        if height <= UNDERLINE_MAX_HEIGHT and width >= UNDERLINE_MIN_WIDTH:
            horizontal.append((x0.value, x1.value, y0.value, y1.value))
        elif width <= VERTICAL_RULE_MAX_WIDTH and height >= UNDERLINE_MAX_HEIGHT:
            vertical.append((x0.value, x1.value, y0.value, y1.value))
    return horizontal, vertical


def mark_underlines(
    chars: list[StyledChar], lines: list[Extent], verticals: list[Extent]
) -> None:
    """Set ``underline`` on each character that one of ``lines`` underlines."""
    if not chars:
        return
    by_baseline = sorted(chars, key=lambda c: c.baseline)
    baselines = [c.baseline for c in by_baseline]
    min_size = min(c.size for c in chars)
    max_size = max(c.size for c in chars)
    by_left = sorted(verticals, key=lambda v: v[0])
    lefts = [v[0] for v in by_left]
    by_right = sorted(verticals, key=lambda v: v[1])
    rights = [v[1] for v in by_right]
    budget = MAX_UNDERLINE_CHECKS
    for x0, x1, bottom, top in lines:
        if _is_boxed(x0, lefts, by_left, (bottom + top) / 2) or _is_boxed(
            x1, rights, by_right, (bottom + top) / 2
        ):
            continue
        rows: dict[float, bool] = {}
        # Only characters whose baseline is close above the line can pass.
        lo = bisect.bisect_left(baselines, top + UNDERLINE_GAP[0] * min_size)
        hi = bisect.bisect_right(baselines, top + UNDERLINE_GAP[1] * max_size)
        budget -= hi - lo
        if budget < 0:
            _clear_underlines(chars)
            return
        for char in by_baseline[lo:hi]:
            width = char.right - char.left
            overlap = min(x1, char.right) - max(x0, char.left)
            if (
                char.underline
                or width <= 0
                or overlap < MIN_UNDERLINE_OVERLAP * width
                or not (
                    UNDERLINE_GAP[0]
                    <= (char.baseline - top) / char.size
                    <= UNDERLINE_GAP[1]
                )
                or (top - bottom) / char.size > UNDERLINE_MAX_THICKNESS
            ):
                continue
            if char.baseline not in rows:
                tolerance = SAME_LINE * char.size
                row = by_baseline[
                    bisect.bisect_right(baselines, char.baseline - tolerance) : (
                        bisect.bisect_left(baselines, char.baseline + tolerance)
                    )
                ]
                budget -= len(row)
                if budget < 0:
                    _clear_underlines(chars)
                    return
                rows[char.baseline] = _ends_on_glyphs(x0, x1, char.size, row)
            char.underline = rows[char.baseline]


def _clear_underlines(chars: list[StyledChar]) -> None:
    for char in chars:
        char.underline = False


def _is_boxed(x: float, edges: list[float], verticals: list[Extent], y: float) -> bool:
    """Tell whether a vertical rule with an edge (sorted in ``edges``) near ``x`` spans
    height ``y``."""
    lo = bisect.bisect_left(edges, x - BOXED_TOLERANCE)
    hi = bisect.bisect_right(edges, x + BOXED_TOLERANCE)
    return any(v[2] - 1 <= y <= v[3] + 1 for v in verticals[lo:hi])


def _ends_on_glyphs(x0: float, x1: float, size: float, row: list[StyledChar]) -> bool:
    start = min(abs(x0 - c.left) for c in row) / size
    end = min(abs(x1 - c.right) for c in row) / size
    start_any = min(min(abs(x0 - c.left), abs(x0 - c.right)) for c in row) / size
    end_any = min(min(abs(x1 - c.right), abs(x1 - c.left)) for c in row) / size
    return (start <= UNDERLINE_MAX_START and end <= UNDERLINE_MAX_END) or (
        start_any <= UNDERLINE_MAX_START and end_any <= UNDERLINE_MAX_START
    )


def style_runs(text: str, chars: Sequence[StyledChar]) -> list[StyledRun] | None:
    """Split ``text`` into runs of one style each.

    Returns None when no character is styled, or when a non-space character of ``text``
    has no PDF character. Runs are slices of ``text``, so they always join back to it.
    Whitespace takes a style only when the characters on both sides have it.
    """
    mapping = align_chars(text, chars)
    solid = [i for i, ch in enumerate(text) if not ch.isspace()]
    if mapping is None or any(i not in mapping for i in solid):
        return None
    styles = [PLAIN] * len(text)
    for i in solid:
        styles[i] = chars[mapping[i]].style
    if all(style == PLAIN for style in styles):
        return None
    for left, right in itertools.pairwise(solid):
        if styles[left] == styles[right]:
            for i in range(left + 1, right):
                styles[i] = styles[left]

    runs: list[StyledRun] = []
    start = 0
    for style, group in itertools.groupby(range(len(text)), key=styles.__getitem__):
        end = start + len(list(group))
        matched = tuple(
            (i - start, mapping[i]) for i in range(start, end) if i in mapping
        )
        runs.append(StyledRun(text[start:end], style, matched))
        start = end
    return runs
