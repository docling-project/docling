# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Character-level normalization applied to text extracted from documents."""

import re
import unicodedata
from collections.abc import Iterable
from itertools import pairwise
from statistics import median

from docling_core.types.doc import BoundingBox
from docling_core.types.doc.page import TextCell

# Typographic characters replaced by plain equivalents.
_TYPOGRAPHIC_MAP: dict[str, str] = {
    "⁄": "/",  # noqa: RUF001
    "’": "'",  # noqa: RUF001
    "‘": "'",  # noqa: RUF001
    "“": '"',
    "”": '"',
    "•": "·",
}

# Ligature normalization map.
# Covers the Unicode Alphabetic Presentation Forms block (U+FB00-U+FB06),
# the Latin capital/small ligature IJ (U+0132/U+0133), and the Private-Use
# Area character U+F0A0 (emitted by some PDF fonts as a spurious glyph).
_LIGATURE_MAP: dict[str, str] = {
    "ﬀ": "ff",  # ﬀ Latin small ligature ff
    "ﬁ": "fi",  # ﬁ Latin small ligature fi
    "ﬂ": "fl",  # ﬂ Latin small ligature fl
    "ﬃ": "ffi",  # ﬃ Latin small ligature ffi
    "ﬄ": "ffl",  # ﬄ Latin small ligature ffl
    "ﬅ": "st",  # ﬅ Latin small ligature long s t
    "ﬆ": "st",  # ﬆ Latin small ligature st
    "Ĳ": "IJ",  # Ĳ Latin capital ligature IJ (used in Dutch)
    "ĳ": "ij",  # ĳ Latin small ligature ij (used in Dutch)
    "": "",  # Private-use glyph emitted by some PDF fonts; discard
}
# Matches any ligature character in the map, optionally followed by a spurious
# space before a word character (to absorb spaces inserted by PDF parsers
# between a ligature glyph and the rest of the word, e.g. "ﬁ eld" → "field").
# Note: U+0132/U+0133 and U+F0A0 are listed as alternates (not a range) to
# avoid an invalid descending range with U+FB06.
_LIGATURE_RE = re.compile(r"([ﬀ-ﬆ]|Ĳ|ĳ|)( (?=\w))?")

# Arabic Presentation Forms-A (U+FB50-U+FDFF) and Forms-B (U+FE70-U+FEFF).
# Some PDF fonts encode Arabic with these compatibility codepoints, which carry
# one codepoint per contextual letter shape (initial/medial/final/isolated)
# instead of the canonical letter. Text stored that way is not searchable or
# comparable against normally-encoded Arabic, since a shaped codepoint never
# matches its U+0600 block equivalent.
_ARABIC_PRESENTATION_RE = re.compile("[ﭐ-﷿ﹰ-﻿]+")


def cell_text_lines(cells: Iterable[TextCell]) -> list[str]:
    """Return the stripped, non-empty texts of the cells.

    Some PDF fonts emit STX (U+0002) for the hyphen glyph; it is restored to "-".
    """
    return [
        cell.text.replace("\x02", "-").strip()
        for cell in cells
        if len(cell.text.strip()) > 0
    ]


# Upper bound on reconstructed indentation / inter-fragment spacing in code
# text, so degenerate cell geometry cannot produce unbounded whitespace.
_MAX_CODE_SPACES = 80

_LEADING_WHITESPACE_RE = re.compile(r"^[ \t]*")


def assemble_code_text(cells: Iterable[TextCell]) -> str:
    """Assemble the text of a code cluster, preserving its line structure.

    Unlike prose, code and verbatim text must not be joined into a single
    paragraph: line breaks and indentation carry meaning (a ``#`` comment
    would otherwise swallow the rest of the block). Each cell is one visual
    line, except that consecutive cells whose vertical extents overlap are
    fragments of the same line (e.g. syntax-highlighted spans) and are joined
    left to right with spacing estimated from the gap between them.

    Indentation is recovered from the cell geometry -- the horizontal offset
    from the cluster's left edge, in units of the median character width --
    combined with any leading whitespace the extraction kept in the cell
    text itself, whichever is larger. A blank line is reinserted where the
    vertical gap between two lines is large enough to hold one.
    """
    # (stripped text, explicit indent, bbox) per non-empty cell, in the
    # order given (cells arrive sorted by source/parser index).
    entries = []
    for cell in cells:
        raw = cell.text.replace("\x02", "-")
        stripped = raw.strip()
        if not stripped:
            continue
        explicit_indent = len(_LEADING_WHITESPACE_RE.match(raw).group(0).expandtabs(4))
        entries.append((stripped, explicit_indent, cell.rect.to_bounding_box()))

    if not entries:
        return ""

    char_widths = [
        (bbox.r - bbox.l) / len(text) for text, _, bbox in entries if bbox.r > bbox.l
    ]
    char_width = median(char_widths) if char_widths else 0.0
    min_left = min(bbox.l for _, _, bbox in entries)
    heights = [abs(bbox.b - bbox.t) for _, _, bbox in entries if bbox.b != bbox.t]
    median_height = median(heights) if heights else 0.0

    def _indent(explicit: int, left: float) -> int:
        geometric = round((left - min_left) / char_width) if char_width > 0 else 0
        return min(max(explicit, geometric, 0), _MAX_CODE_SPACES)

    # Group consecutive cells into visual lines by vertical overlap.
    lines: list[list[tuple[str, int, BoundingBox]]] = []
    for entry in entries:
        if lines:
            prev_bbox = lines[-1][-1][2]
            bbox = entry[2]
            lo = max(min(prev_bbox.t, prev_bbox.b), min(bbox.t, bbox.b))
            hi = min(max(prev_bbox.t, prev_bbox.b), max(bbox.t, bbox.b))
            smaller_height = min(abs(prev_bbox.b - prev_bbox.t), abs(bbox.b - bbox.t))
            if smaller_height > 0 and hi - lo >= 0.5 * smaller_height:
                lines[-1].append(entry)
                continue
        lines.append([entry])

    rendered: list[str] = []
    prev_line_bbox = None
    for line in lines:
        line = sorted(line, key=lambda entry: entry[2].l)
        if prev_line_bbox is not None and median_height > 0:
            # Distance between the two lines' vertical extents; a gap that
            # could hold another line of text marks a blank line.
            gap = max(
                min(prev_line_bbox.t, prev_line_bbox.b),
                min(line[0][2].t, line[0][2].b),
            ) - min(
                max(prev_line_bbox.t, prev_line_bbox.b),
                max(line[0][2].t, line[0][2].b),
            )
            if gap > median_height:
                rendered.append("")

        text = " " * _indent(line[0][1], line[0][2].l) + line[0][0]
        for prev_entry, entry in pairwise(line):
            gap = entry[2].l - prev_entry[2].r
            if char_width > 0:
                spaces = min(max(round(gap / char_width), 0), _MAX_CODE_SPACES)
            else:
                spaces = 1 if gap > 0 else 0
            text += " " * spaces + entry[0]
        rendered.append(text)
        prev_line_bbox = line[0][2]

    return normalize_extracted_text("\n".join(rendered))


def normalize_arabic_presentation_forms(text: str) -> str:
    """Fold Arabic presentation forms back to canonical Arabic letters.

    NFKC is applied per matched run rather than to the whole string, so it can
    never rewrite other scripts: a global NFKC would also fold superscripts,
    subscripts and full-width forms (e.g. "x²" -> "x2").
    """
    return _ARABIC_PRESENTATION_RE.sub(
        lambda m: unicodedata.normalize("NFKC", m.group(0)), text
    )


def normalize_extracted_text(text: str) -> str:
    """Apply all character-level normalization to text extracted from a page.

    Typographic characters are replaced by plain equivalents, ligatures are
    expanded, and Arabic presentation forms are folded to canonical letters.
    """
    for raw, clean in _TYPOGRAPHIC_MAP.items():
        text = text.replace(raw, clean)
    # For the traditional fb00-fb06 ligatures (e.g. ﬁ, ﬂ), any spurious space
    # inserted by the PDF parser between the glyph and the rest of the word is
    # absorbed (e.g. "ﬁ eld" → "field").
    # For U+0132/U+0133 (Dutch IJ/ij) and U+F0A0 (PUA discard glyph), any
    # captured trailing space is re-emitted so that real word boundaries are
    # preserved (e.g. "Ĳ is" → "IJ is", "hello\uf0a0 world" → "hello world").
    text = _LIGATURE_RE.sub(
        lambda m: (
            _LIGATURE_MAP[m.group(1)]
            + ("" if "\ufb00" <= m.group(1) <= "\ufb06" else (m.group(2) or ""))
        ),
        text,
    )
    return normalize_arabic_presentation_forms(text)
