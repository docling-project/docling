# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Utilities for parsing dots.ocr / dots.mocr JSON layout format.

dots.ocr (3B, Qwen2.5-VL based) and dots.mocr produce a JSON array of
layout elements::

    [{"bbox": [x1, y1, x2, y2], "category": "Label", "text": "content"}, ...]

Bboxes are pixel coordinates relative to the model input resolution.
If ``model_image_size`` is provided the coords are rescaled to the
original page coordinate space.

11 categories: Caption, Footnote, Formula, List-item, Page-footer,
Page-header, Picture, Section-header, Table, Text, Title.

Tables arrive as HTML ``<table>``; formulas as LaTeX; Pictures have no
``text`` field.  The model sometimes truncates output, so the parser
is tolerant of malformed JSON.
"""

from __future__ import annotations

import json
import logging
import re
from bisect import bisect_left, bisect_right
from typing import Optional

from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
    ImageRef,
    NodeItem,
    ProvenanceItem,
    Size,
    TableData,
)
from PIL import Image as PILImage

from docling.utils.chandra_utils import _add_html_fragment, _add_html_table
from docling.utils.code_language import detect_code_language
from docling.utils.markdown_math import (
    _LiteralCodeScanner,
    _MathScanner,
    create_markdown_parser,
)
from docling.utils.vlm_utils import (
    link_adjacent_captions,
    normalize_section_header_levels,
    parse_markdown_heading,
)

_log = logging.getLogger(__name__)

_FENCED_CODE_PATTERN = re.compile(
    r"^```(?P<hint>[^`\r\n]*)\r?\n(?P<text>.*?)(?:\r?\n)?```[ \t]*$",
    re.DOTALL,
)
_HTML_TAG_PATTERN = re.compile(
    r"</?(?:a|b|br|code|del|div|em|i|math|p|s|span|strong|sub|sup|table|tbody|td|tfoot|th|thead|tr|u)(?=[\s/>])",
    re.IGNORECASE,
)
_BACKTICK_RUN_RE = re.compile(r"`+")
_ESCAPE_CHAR_RE = re.compile(r"\\([*_])")


class _BacktickCodeScanner:
    """Cursor-based matcher for backtick inline code spans in O(n log n) time."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._runs: list[tuple[int, int]] | None = None
        self._run_starts: list[int] = []
        self._runs_by_len: dict[int, list[int]] = {}

    def find_next(self, start: int = 0) -> tuple[int, int] | None:
        """Return the first closed backtick code span at or after ``start``."""
        if "`" not in self._text:
            return None
        if self._runs is None:
            self._runs = []
            for match in _BACKTICK_RUN_RE.finditer(self._text):
                pos = match.start()
                length = match.end() - pos
                self._runs.append((pos, length))
                self._run_starts.append(pos)
                self._runs_by_len.setdefault(length, []).append(pos)
        idx = bisect_left(self._run_starts, start)
        while idx < len(self._runs):
            pos, length = self._runs[idx]
            positions = self._runs_by_len[length]
            close_idx = bisect_right(positions, pos)
            if close_idx < len(positions):
                return (pos, positions[close_idx] + length)
            idx += 1
        return None


def _unescape_markdown_literals(text: str) -> str:
    r"""Turn the Markdown escapes `\*` and `\_` into literal characters.

    Resolves literal math, ``<code>``, backtick, and escape spans left to right
    from the current cursor without backtracking across unclosed delimiters.
    """
    if "\\" not in text:
        return text

    math_scanner = _MathScanner(text)
    code_scanner = _LiteralCodeScanner(text)
    tick_scanner = _BacktickCodeScanner(text)
    escape_matches = [
        (m.start(), m.end(), m.group(1)) for m in _ESCAPE_CHAR_RE.finditer(text)
    ]
    escape_starts = [s for s, _e, _r in escape_matches]

    next_math: tuple[int, int] | None = None
    next_code: tuple[int, int] | None = None
    next_tick: tuple[int, int] | None = None
    next_escape: tuple[int, int, str] | None = None
    math_done = False
    code_done = False
    tick_done = False
    escape_done = False

    parts: list[str] = []
    cursor = 0
    while True:
        if not math_done and (next_math is None or next_math[0] < cursor):
            found = math_scanner.find_next(cursor)
            if found is None:
                math_done = True
                next_math = None
            else:
                next_math = found.span()
        if not code_done and (next_code is None or next_code[0] < cursor):
            next_code = code_scanner.find_next(cursor)
            if next_code is None:
                code_done = True
        if not tick_done and (next_tick is None or next_tick[0] < cursor):
            next_tick = tick_scanner.find_next(cursor)
            if next_tick is None:
                tick_done = True
        if not escape_done and (next_escape is None or next_escape[0] < cursor):
            idx = bisect_left(escape_starts, cursor)
            if idx >= len(escape_matches):
                escape_done = True
                next_escape = None
            else:
                next_escape = escape_matches[idx]

        candidates: list[tuple[int, int, int, str | None]] = []
        if next_math is not None:
            candidates.append((next_math[0], 0, next_math[1], None))
        if next_code is not None:
            candidates.append((next_code[0], 1, next_code[1], None))
        if next_tick is not None:
            candidates.append((next_tick[0], 2, next_tick[1], None))
        if next_escape is not None:
            candidates.append((next_escape[0], 3, next_escape[1], next_escape[2]))
        if not candidates:
            break

        start, _priority, end, replacement = min(candidates)
        if replacement is not None:
            parts.append(text[cursor:start])
            parts.append(replacement)
        else:
            parts.append(text[cursor:end])
        cursor = end

    if not parts:
        return text
    parts.append(text[cursor:])
    return "".join(parts)


def _markdown_inline_html(text: str) -> str:
    """Render Markdown emphasis as inline HTML; unescape other text."""
    html_text = text
    if any(token in text for token in ("*", "_", "$", r"\(", r"\[", "`")):
        rendered = create_markdown_parser(inline_only=True).convert(text)
        if re.search(r"<(?:strong|em|math)\b", rendered):
            # Keep soft and hard line breaks as <br>.
            html_text = re.sub(r"(?:<br />)?\n", "<br>", rendered.strip())
        else:
            html_text = _unescape_markdown_literals(text)
    return html_text


def _add_inline_text(
    doc: DoclingDocument,
    text: str,
    *,
    label: DocItemLabel,
    prov: ProvenanceItem | None = None,
    parent: NodeItem | None = None,
) -> bool:
    """Map Markdown emphasis and inline HTML through the rich HTML builder."""
    html_text = _markdown_inline_html(text)
    if not _HTML_TAG_PATTERN.search(html_text):
        return False
    if parent is None:
        parent = doc.add_text(label=label, text="", orig=text, prov=prov)
        label = DocItemLabel.TEXT
        prov = None
    return _add_html_fragment(doc, html_text, label=label, prov=prov, parent=parent)


# Mapping from dots.ocr/dots.mocr category strings to DocItemLabel.
_LABEL_MAP: dict[str, DocItemLabel] = {
    "Text": DocItemLabel.TEXT,
    "Title": DocItemLabel.TITLE,
    "Section-header": DocItemLabel.SECTION_HEADER,
    "Table": DocItemLabel.TABLE,
    "Picture": DocItemLabel.PICTURE,
    "Caption": DocItemLabel.CAPTION,
    "Footnote": DocItemLabel.FOOTNOTE,
    "Page-header": DocItemLabel.PAGE_HEADER,
    "Page-footer": DocItemLabel.PAGE_FOOTER,
    "List-item": DocItemLabel.LIST_ITEM,
    "Formula": DocItemLabel.FORMULA,
}


def _clean_json(raw: str) -> str:
    """Best-effort cleanup of potentially truncated JSON arrays.

    1. Strip leading text before the first ``[``.
    2. If the array does not end with ``]``, find the last ``}`` and append ``]``.
    3. Return ``"[]"`` if no valid JSON structure found.
    """
    idx = raw.find("[")
    if idx == -1:
        return "[]"
    raw = raw[idx:]

    stripped = raw.rstrip()
    if not stripped.endswith("]"):
        last_brace = stripped.rfind("}")
        if last_brace == -1:
            return "[]"
        raw = stripped[: last_brace + 1] + "]"

    return raw


def parse_dots_json(
    content: str,
    original_page_size: Size,
    page_no: int,
    filename: str = "file",
    page_image: PILImage.Image | None = None,
    model_image_size: Size | None = None,
    *,
    normalize_heading_levels: bool = True,
) -> DoclingDocument:
    """Parse dots.ocr / dots.mocr JSON output into a DoclingDocument.

    Args:
        content: Raw JSON string (array of element dicts).
        original_page_size: Physical page dimensions (points).
        page_no: Page number (1-based).
        filename: Source filename.
        page_image: Optional PIL image of the page.
        model_image_size: If provided, bbox pixel coords are rescaled from
            this resolution to *original_page_size*.
        normalize_heading_levels: If False, keep raw heading depths for a later
            document-wide :func:`normalize_section_header_levels`.

    Returns:
        DoclingDocument populated with parsed elements.
    """
    origin = DocumentOrigin(
        filename=filename,
        mimetype="application/json",
        binary_hash=0,
    )
    doc = DoclingDocument(name=filename.rsplit(".", 1)[0], origin=origin)

    pg_width = original_page_size.width
    pg_height = original_page_size.height

    # Compute rescaling factors
    if model_image_size is not None:
        scale_x = pg_width / model_image_size.width
        scale_y = pg_height / model_image_size.height
    else:
        # No rescaling — assume pixel coords already match page coords
        scale_x = 1.0
        scale_y = 1.0

    image_dpi = 72
    if page_image is not None:
        image_dpi = int(72 * page_image.width / pg_width)

    doc.add_page(
        page_no=page_no,
        size=Size(width=pg_width, height=pg_height),
        image=ImageRef.from_pil(image=page_image, dpi=image_dpi)
        if page_image
        else None,
    )

    if not content or not content.strip():
        return doc

    cleaned = _clean_json(content)
    try:
        elements = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        _log.warning("Failed to parse dots JSON after cleanup: %s", exc)
        return doc

    if not isinstance(elements, list):
        _log.warning("Expected JSON array, got %s", type(elements).__name__)
        return doc

    current_list_group = None
    block_starts: list[int] = []
    caption_owners: dict[int, set[DocItemLabel]] = {}
    for index, elem in enumerate(elements):
        block_starts.append(len(doc.body.children))
        if not isinstance(elem, dict):
            continue

        category = elem.get("category", "")
        if category == "Caption":
            caption_owners[index] = {
                DocItemLabel.TABLE,
                DocItemLabel.PICTURE,
                DocItemLabel.CODE,
            }
        raw_bbox = elem.get("bbox")
        text = elem.get("text", "")

        if not raw_bbox or not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
            continue

        try:
            x1, y1, x2, y2 = (float(v) for v in raw_bbox)
        except (ValueError, TypeError):
            continue

        bbox = BoundingBox(
            l=x1 * scale_x,
            t=y1 * scale_y,
            r=x2 * scale_x,
            b=y2 * scale_y,
            coord_origin=CoordOrigin.TOPLEFT,
        )
        prov = ProvenanceItem(page_no=page_no, bbox=bbox, charspan=[0, 0])

        doc_label = _LABEL_MAP.get(category, DocItemLabel.TEXT)

        if category == "Table":
            current_list_group = None
            try:
                table = _add_html_table(doc, text, prov)
            except ValueError as exc:
                # Like the Chandra mapper: drop the grid, keep the page.
                _log.warning("dots table is too large to map: %s", exc)
                table = None
            if table is None:
                _log.warning("Invalid dots HTML table; preserving an empty table")
                doc.add_table(data=TableData(num_rows=0, num_cols=0), prov=prov)
        elif category == "Picture":
            current_list_group = None
            doc.add_picture(prov=prov)
        elif category == "Title":
            current_list_group = None
            clean_text, _ = parse_markdown_heading(text)
            item = doc.add_title(text="", orig=text, prov=prov)
            if not _add_inline_text(
                doc, clean_text, label=DocItemLabel.TEXT, parent=item
            ):
                item.text = _unescape_markdown_literals(clean_text)
        elif category == "Section-header":
            current_list_group = None
            clean_text, markdown_level = parse_markdown_heading(text)
            item = doc.add_heading(
                text="",
                orig=text,
                # Raw markup depth, normalized per document later.
                level=markdown_level if markdown_level is not None else 2,
                prov=prov,
            )
            if not _add_inline_text(
                doc, clean_text, label=DocItemLabel.TEXT, parent=item
            ):
                item.text = _unescape_markdown_literals(clean_text)
        elif category == "List-item":
            if current_list_group is None:
                current_list_group = doc.add_list_group()
            item = doc.add_list_item(
                text="", orig=text, parent=current_list_group, prov=prov
            )
            if not _add_inline_text(doc, text, label=DocItemLabel.TEXT, parent=item):
                item.text = _unescape_markdown_literals(text)
        else:
            current_list_group = None
            code = _FENCED_CODE_PATTERN.fullmatch(text)
            if code is not None:
                code_text = code.group("text")
                doc.add_code(
                    text=code_text,
                    orig=text,
                    prov=prov,
                    code_language=detect_code_language(
                        code_text, hint=code.group("hint").strip() or None
                    ),
                )
            elif category == "Formula":
                doc.add_text(label=doc_label, text=text, prov=prov)
            elif not _add_inline_text(doc, text, label=doc_label, prov=prov):
                doc.add_text(
                    label=doc_label,
                    text=_unescape_markdown_literals(text),
                    orig=text,
                    prov=prov,
                )

    link_adjacent_captions(doc, block_starts, caption_owners)
    if normalize_heading_levels:
        normalize_section_header_levels(doc)
    return doc
