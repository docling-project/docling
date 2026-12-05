# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import re
import unicodedata
from base64 import b64encode
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from io import BytesIO
from math import ceil, isfinite
from typing import TYPE_CHECKING

from PIL import ImageDraw

from docling.utils.locks import pypdfium2_lock
from docling.utils.pdf_char_geometry import open_pdf, read_page_chars
from web.semantic import Chunk, Sentence

if TYPE_CHECKING:
    from pypdfium2 import PdfDocument

MAX_LAYOUT_PAGES = 30
MAX_LAYOUT_GLYPHS = 350_000
MAX_LAYOUT_BYTES = 24 * 1024 * 1024
MAX_PAGE_PIXELS = 4_000_000
MAX_ALIGNMENT_GAP = 4_096
PAGE_SCALE = 1.6
COLORS = ((32, 79, 159), (0, 99, 86), (142, 71, 26))
MARKDOWN_CELL = re.compile(r"(?<!\\)\|")
MARKDOWN_BOLD = re.compile(r"\*\*(.*?)\*\*")


class LayoutError(ValueError):
    """A reliable preview could not be generated from the rendered Word pages."""


@dataclass(frozen=True)
class Bounds:
    left: float
    top: float
    right: float
    bottom: float

    def union(self, other: "Bounds") -> "Bounds":
        return Bounds(
            min(self.left, other.left),
            min(self.top, other.top),
            max(self.right, other.right),
            max(self.bottom, other.bottom),
        )


@dataclass(frozen=True)
class ChunkLine:
    chunk: int
    bounds: Bounds


@dataclass(frozen=True)
class PagePreview:
    page: int
    width: int
    height: int
    image: str
    chunks: tuple[int, ...]
    line_boxes: tuple[ChunkLine, ...] = ()


@dataclass(frozen=True)
class Glyph:
    page: int
    line: int
    bounds: Bounds


def _normalize(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFKC", text)
        if not char.isspace() and char not in "\u00ad\u200b\ufeff"
    )


def _table_text(markdown: str) -> str:
    cells = []
    for row in markdown.splitlines():
        columns = MARKDOWN_CELL.split(row.strip().strip("|"))
        if columns and all(re.fullmatch(r"[\s:-]+", cell) for cell in columns):
            continue
        cells.extend(
            MARKDOWN_BOLD.sub(r"\1", cell).replace(r"\|", "|") for cell in columns
        )
    return "".join(cells)


def _read_layout(pdf: "PdfDocument", *, visual_order: bool) -> tuple[str, list[Glyph]]:
    all_text: list[str] = []
    glyphs: list[Glyph] = []
    character_count = 0
    for page_index in range(len(pdf)):
        with (
            pypdfium2_lock,
            closing(pdf[page_index]) as page,
            closing(page.get_textpage()) as text_page,
        ):
            width, height = page.get_size()
            if (
                not all(isfinite(size) and size > 0 for size in (width, height))
                or ceil(width * PAGE_SCALE) * ceil(height * PAGE_SCALE)
                > MAX_PAGE_PIXELS
            ):
                raise LayoutError("Word 页面尺寸超出原版式预览的处理范围。")
            character_count += text_page.count_chars()
        if character_count > MAX_LAYOUT_GLYPHS:
            raise LayoutError("Word 页面字符过多。无法生成原版式预览。")

        geometry = read_page_chars(pdf, page_index)
        baseline = float("inf")
        rows: list[list[tuple[int, Bounds, str]]] = []
        # PDFs can store a line in separate font runs outside visual order.
        for index, char in sorted(
            enumerate(geometry.chars), key=lambda item: -item[1].baseline
        ):
            if (
                not char.horizontal
                or char.right <= char.left
                or char.top <= char.bottom
            ):
                continue
            text = _normalize(char.text)
            if not text:
                continue
            if abs(char.baseline - baseline) > 3:
                rows.append([])
                baseline = char.baseline
            left, bottom, right, top = geometry.to_display_frame(
                (char.left, char.bottom, char.right, char.top)
            )
            bounds = Bounds(left, height - top, right, height - bottom)
            rows[-1].append((index, bounds, text))
        positioned = []
        for line, row in enumerate(rows):
            for index, bounds, text in sorted(row, key=lambda item: item[1].left):
                positioned.append((index, text, Glyph(page_index, line, bounds)))
        if not visual_order:
            # Content order can keep wrapped table cells together.
            positioned.sort(key=lambda item: item[0])
        for _, text, glyph in positioned:
            all_text.append(text)
            glyphs.extend([glyph] * len(text))
    return "".join(all_text), glyphs


def _locate_chunks(
    text: str, glyphs: list[Glyph], sentences: list[Sentence], chunks: list[Chunk]
) -> dict[int, dict[int, dict[int, Bounds]]]:
    pages: dict[int, dict[int, dict[int, Bounds]]] = defaultdict(dict)
    cursor = 0
    for chunk in chunks:
        entries = sentences[chunk.start - 1 : chunk.end]
        source = _normalize(
            _table_text(chunk.text) if entries[0].standalone else chunk.text
        )
        start = (
            text.find(source, cursor, cursor + MAX_ALIGNMENT_GAP + len(source))
            if source
            else -1
        )

        if start >= 0:
            cursor = start + len(source)
            covered = glyphs[start:cursor]
        else:
            covered = []
            for entry in entries:
                part = _normalize(
                    _table_text(entry.text) if entry.standalone else entry.text
                )
                start = (
                    text.find(part, cursor, cursor + MAX_ALIGNMENT_GAP + len(part))
                    if part
                    else -1
                )
                if start < 0:
                    raise LayoutError(
                        f"无法在渲染页面上定位分片 {chunk.id}。请检查 Word 字体是否可用。"
                    )
                cursor = start + len(part)
                covered.extend(glyphs[start:cursor])

        for glyph in covered:
            rows = pages[glyph.page].setdefault(chunk.id, {})
            previous = rows.get(glyph.line)
            rows[glyph.line] = (
                previous.union(glyph.bounds) if previous else glyph.bounds
            )
    return pages


def _draw_frames(
    draw: ImageDraw.ImageDraw, frames: dict[int, dict[int, Bounds]], width: int
) -> None:
    line_counts: dict[int, int] = defaultdict(int)
    for rows in frames.values():
        for line in rows:
            line_counts[line] += 1

    for chunk_id, rows in frames.items():
        order = sorted(rows)
        boxes = [rows[line] for line in order]
        left = min(box.left for box in boxes) - 3
        right = max(box.right for box in boxes) + 3
        top = min(box.top for box in boxes) - 1
        bottom = max(box.bottom for box in boxes) + 1
        color = COLORS[(chunk_id - 1) % len(COLORS)]
        shared = [line_counts[line] > 1 for line in order]

        if any(shared):
            left_edge: list[tuple[float, float]] = []
            right_edge: list[tuple[float, float]] = []
            for index, box in enumerate(boxes):
                upper = top if index == 0 else (boxes[index - 1].bottom + box.top) / 2
                lower = (
                    bottom
                    if index + 1 == len(boxes)
                    else (box.bottom + boxes[index + 1].top) / 2
                )
                x0 = box.left if shared[index] else left
                x1 = box.right if shared[index] else right
                left_edge.extend([(x0, upper), (x0, lower)])
                right_edge.extend([(x1, upper), (x1, lower)])
            points = left_edge + list(reversed(right_edge))
        else:
            points = [(left, top), (left, bottom), (right, bottom), (right, top)]

        draw.line(
            [
                (round(x * PAGE_SCALE), round(y * PAGE_SCALE))
                for x, y in (*points, points[0])
            ],
            fill=color,
            width=2,
        )
        label = str(chunk_id)
        label_width = draw.textlength(label)
        label_x = left * PAGE_SCALE - label_width - 8
        if shared[0] and boxes[0].left > left + 12:
            label_x = right * PAGE_SCALE + 7
        label_x = max(1, min(label_x, width - label_width - 2))
        draw.text((label_x, max(0, top * PAGE_SCALE + 2)), label, fill=color)


def preview_pdf(
    pdf_data: bytes,
    sentences: list[Sentence],
    chunks: list[Chunk],
    *,
    interactive: bool = False,
) -> list[PagePreview]:
    """Render Word pages with drawn frames or interactive line coordinates."""
    with open_pdf(BytesIO(pdf_data)) as pdf:
        if len(pdf) > MAX_LAYOUT_PAGES:
            raise LayoutError(f"原版式预览最多支持 {MAX_LAYOUT_PAGES} 页。")
        if not len(pdf):
            raise LayoutError("未生成可预览的 Word 页面。")
        text, glyphs = _read_layout(pdf, visual_order=True)
        try:
            frames = _locate_chunks(text, glyphs, sentences, chunks)
        except LayoutError:
            text, glyphs = _read_layout(pdf, visual_order=False)
            frames = _locate_chunks(text, glyphs, sentences, chunks)
        previews: list[PagePreview] = []
        total_bytes = 0
        for index in range(len(pdf)):
            with (
                pypdfium2_lock,
                closing(pdf[index]) as page,
                closing(page.render(scale=PAGE_SCALE)) as bitmap,
            ):
                image = bitmap.to_pil().convert("RGB")
            with image, BytesIO() as buffer:
                page_frames = frames.get(index, {})
                line_boxes: tuple[ChunkLine, ...] = ()
                if interactive:
                    line_boxes = tuple(
                        ChunkLine(
                            chunk,
                            Bounds(
                                max(0, box.left * PAGE_SCALE),
                                max(0, box.top * PAGE_SCALE),
                                min(image.width, box.right * PAGE_SCALE),
                                min(image.height, box.bottom * PAGE_SCALE),
                            ),
                        )
                        for chunk, rows in page_frames.items()
                        for _, box in sorted(rows.items())
                    )
                else:
                    _draw_frames(ImageDraw.Draw(image), page_frames, image.width)
                image.save(buffer, format="PNG")
                total_bytes += buffer.tell()
                if total_bytes > MAX_LAYOUT_BYTES:
                    raise LayoutError("原版式预览图片超过 24 MB。")
                previews.append(
                    PagePreview(
                        index + 1,
                        image.width,
                        image.height,
                        b64encode(buffer.getbuffer()).decode("ascii"),
                        tuple(page_frames),
                        line_boxes,
                    )
                )
        return previews
