# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import re

from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    FormulaItem,
    ListItem,
    ProvenanceItem,
    TextItem,
)
from docling_core.types.doc.document import InlineGroup, NodeItem, Script

from docling.datamodel.backend_options import PdfBackendOptions
from docling.datamodel.base_models import Page
from docling.datamodel.document import ConversionResult
from docling.datamodel.spatial import BoundingBoxSpatialIndex
from docling.models.stages.script_position.script_position_model import _Page
from docling.models.stages.vlm_convert.doclang_pictures import _capture, _padded_box
from docling.utils.locks import pypdfium2_lock
from docling.utils.pdf_char_geometry import (
    open_pdf,
    pypdfium2_available,
    read_page_chars,
)
from docling.utils.script_position import script_positions

_log = logging.getLogger(__name__)


def _arrow(line: BoundingBox, heads: list[BoundingBox]) -> str | None:
    horizontal = line.width > line.height
    start, end = (line.l, line.r) if horizontal else (line.t, line.b)
    counts = [0, 0]
    for head in heads:
        if horizontal:
            if (
                abs((head.t + head.b) / 2 - line.t) > head.height * 0.2
                or head.height <= head.width
            ):
                continue
            center = (head.l + head.r) / 2
        else:
            if (
                abs((head.l + head.r) / 2 - line.l) > head.width * 0.2
                or head.width <= head.height
            ):
                continue
            center = (head.t + head.b) / 2
        for i, endpoint in enumerate((start, end)):
            if abs(center - endpoint) <= 3:
                counts[i] += 1
    if bool(counts[0]) == bool(counts[1]):
        return None
    if horizontal:
        if max(counts) == 2:
            return r"\twoheadleftarrow" if counts[0] else r"\twoheadrightarrow"
        if max(counts) == 1:
            return r"\longleftarrow" if counts[0] else r"\longrightarrow"
    elif max(counts) == 1:
        if counts[1] and any(
            abs(head.l - line.l) < 0.5
            and head.t < line.t < head.b
            and head.width > head.height
            and head.width < 4
            for head in heads
        ):
            return r"\mathrlap{\kern.25em\overset{\scriptscriptstyle\frown}{\phantom{X}}}\Big\downarrow"
        return r"\Big\uparrow" if counts[0] else r"\Big\downarrow"
    return None


def _array(
    vertical: list[BoundingBox],
    horizontal: list[BoundingBox],
    heads: list[BoundingBox],
    labels: list[tuple[float, float, str]],
) -> str | None:
    y1, y2 = min(line.t for line in horizontal), max(line.t for line in horizontal)
    if y2 - y1 < 10 or any(
        min(abs(line.t - y1), abs(line.t - y2)) > 2 for line in horizontal
    ):
        return None
    columns = sorted(vertical, key=lambda line: line.l)
    top, middle, bottom = [], [], []
    remaining = labels.copy()

    def take(
        x: float, y: float, dx: float, dy: float
    ) -> tuple[float, float, str] | None:
        found = [p for p in remaining if abs(p[0] - x) <= dx and abs(p[1] - y) <= dy]
        if len(found) != 1:
            return None
        remaining.remove(found[0])
        return found[0]

    edges = horizontal.copy()
    for i, line in enumerate(columns):
        if not y1 < line.t < line.b < y2:
            return None
        x = line.l
        up = take(x, y1, 6, 5)
        down = take(x, y2, 6, 5)
        label = take(x, (line.t + line.b) / 2, 14, 5)
        arrow = _arrow(line, heads)
        if not up or not down or not label or not arrow:
            return None
        top.append(up[2])
        bottom.append(down[2])
        if label[0] < x:
            middle.append(rf"\mathllap{{\scriptstyle {label[2]}}}{arrow}")
        else:
            middle.append(rf"{arrow}\mathrlap{{\scriptstyle {label[2]}}}")
        if i + 1 == len(columns):
            break
        next_x = columns[i + 1].l
        between = sorted(
            [e for e in edges if x < e.l < e.r < next_x], key=lambda e: e.t
        )
        if not between:
            top.append(r"\quad")
            bottom.append("")
        elif len(between) == 2 and between[1].t - between[0].t > 5:
            for edge, row, command in zip(
                between, (top, bottom), ("overset", "underset"), strict=True
            ):
                text = take((edge.l + edge.r) / 2, edge.t, 5, 9)
                arrow = _arrow(edge, heads)
                if not text or not arrow:
                    return None
                row.append(rf"\{command}{{{text[2]}}}{{{arrow}}}")
                edges.remove(edge)
        else:
            return None
        middle.append("")
    if edges or remaining:
        return None
    rows = r" \\ ".join(" & ".join(row) for row in (top, middle, bottom))
    return r"\begin{array}{" + "c" * len(top) + "}" + rows + r"\end{array}"


def _diagram_lines(
    lines: list[BoundingBox], box: BoundingBox
) -> tuple[list[BoundingBox], list[BoundingBox], int]:
    inside = [
        line
        for line in lines
        if box.l <= line.l <= line.r <= box.r and box.t <= line.t <= line.b <= box.b
    ]
    vertical = [line for line in inside if line.height > 6 and line.width < 1]
    horizontal = [line for line in inside if line.width > 6 and line.height < 1]
    return vertical, horizontal, len(inside)


def diagram_latex(page: Page, box: BoundingBox, result: ConversionResult) -> str | None:
    backend = result.input._backend
    if page._backend is None or backend is None or not pypdfium2_available():
        return None
    lines = page._backend.get_shape_lines()
    if not lines:
        return None
    vertical, horizontal, count = _diagram_lines(lines, box)
    if not 2 <= len(vertical) <= 32 or not 2 <= len(horizontal) <= 2 * (
        len(vertical) - 1
    ):
        return None
    parsed = page._backend.get_segmented_page()
    if parsed is None:
        return None
    password = (
        backend.options.password
        if isinstance(backend.options, PdfBackendOptions)
        else None
    )
    try:
        import pypdfium2.raw as raw

        with open_pdf(
            backend.path_or_stream, password.get_secret_value() if password else None
        ) as pdf:
            geometry = _Page(read_page_chars(pdf, page.page_no - 1))
            if geometry.page.rotation:
                return None
            height = geometry.page.display_size.height
            heads = []
            with pypdfium2_lock:
                p = pdf[page.page_no - 1]
                try:
                    for path in p.get_objects(filter=[raw.FPDF_PAGEOBJ_PATH]):
                        left, bottom, right, top = geometry.page.to_display_frame(
                            path.get_bounds()
                        )
                        if (
                            box.l <= left
                            and right <= box.r
                            and box.t <= height - top
                            and height - bottom <= box.b
                            and min(right - left, top - bottom) > 1
                            and max(right - left, top - bottom) >= 10
                        ):
                            return None
                        if (
                            box.l <= left
                            and right <= box.r
                            and box.t <= height - top
                            and height - bottom <= box.b
                            and 1 < min(right - left, top - bottom)
                            and max(right - left, top - bottom) < 10
                        ):
                            heads.append(
                                BoundingBox(
                                    l=left, t=height - top, r=right, b=height - bottom
                                )
                            )
                            if len(heads) > 2 * count:
                                return None
                finally:
                    p.close()
    except Exception as exc:
        _log.debug("Diagram geometry unavailable: %s", exc)
        return None
    labels = []
    for word in parsed.word_cells:
        bounds = word.rect.to_bounding_box().to_top_left_origin(height)
        if bounds.intersection_over_self(box) < 0.8:
            continue
        if not re.fullmatch(
            r"[A-Za-z\u0391-\u03a9\u03b1-\u03c9][A-Za-z\u0391-\u03a9\u03b1-\u03c90-9]*",
            word.text,
        ):
            return None
        chars = [
            geometry.chars[j]
            for j in geometry.indexes_in(bounds.to_bottom_left_origin(height))
            if geometry.chars[j].text.strip()
        ]
        if "".join(c.text for c in chars) != word.text:
            return None
        text = word.text
        if len(text) > 1:
            roles = script_positions(chars)
            if set(roles[1:]) != {Script.SUB}:
                return None
            text = text[0] + "_{" + text[1:] + "}"
        labels.append(((bounds.l + bounds.r) / 2, (bounds.t + bounds.b) / 2, text))
    return _array(vertical, horizontal, heads, labels)


def _missing_arrows(text: str, lines: list[BoundingBox], box: BoundingBox) -> bool:
    vertical, horizontal, _ = _diagram_lines(lines, box)
    if len(horizontal) < 2:
        return False
    # Parallel arrows between the same two objects can also occur on a single row.
    if len(vertical) < 2 and not (
        "arrow" in text
        and len({(line.l, line.r) for line in horizontal}) < len(horizontal)
    ):
        return False
    vertical_arrows = re.findall(r"\\(?:up|down)arrow|[↑↓]", text)
    horizontal_arrows = re.findall(
        r"\\(?:x|long|twohead)?(?:left|right|leftright)arrow|[→←↔]", text
    )
    return len(vertical_arrows) < len(vertical) or len(horizontal_arrows) < len(
        horizontal
    )


def _lost_steps(item: TextItem, cells: list[tuple[BoundingBox, str]]) -> bool:
    rows: list[tuple[BoundingBox, str]] = []
    for bounds, text in sorted(cells, key=lambda c: (c[0].t, c[0].l)):
        if not rows or bounds.t >= rows[-1][0].b:
            rows.append((bounds, text))
        elif bounds.l < rows[-1][0].l:
            rows[-1] = (bounds, text)
    if len(rows) < 3 or any(
        not text.startswith(("=", "⊆", "≤", "≥", "≡", "⇒"))
        or abs(bounds.l - rows[1][0].l) > 2
        for bounds, text in rows[1:]
    ):
        return False
    if not isinstance(item, FormulaItem):
        if item.text and sorted(item.text.split()) == sorted(
            word for _, text in cells for word in text.split()
        ):
            return False
        return "=" in rows[0][1] and not re.match(r"[A-Za-z]{3,}\s", rows[0][1])
    if item.text.count(r"\\") + 1 < len(rows):
        return True
    annotations = re.findall(r"\\text\{([^{}]*)\}", item.text)
    if not annotations:
        return False
    native = re.findall(r"[A-Za-z]{3,}", " ".join(text for _, text in cells))
    return bool(native) and native != re.findall(r"[A-Za-z]{3,}", " ".join(annotations))


def _space_cases(item: FormulaItem, cells: list[tuple[BoundingBox, str]]) -> None:
    phrases: dict[str, str] = {}
    for _, text in cells:
        words: list[str] = []
        for word in [*text.split(), ""]:
            if len(word) >= 2 and word.isascii() and word.isalpha():
                words.append(word)
            elif words:
                phrases["".join(words)] = " ".join(words)
                words.clear()

    def spaced(match: re.Match[str]) -> str:
        phrase = phrases.get(match[1])
        if not phrase:
            return match[0]
        left = (
            r"\ " if match.start() and item.text[match.start() - 1] not in " &{" else ""
        )
        right = ""
        if match.end() < len(item.text) and not item.text.startswith(
            (" ", r"\ ", r"\\", r"\end"), match.end()
        ):
            right = r"\ "
        return left + r"\text{" + phrase + "}" + right

    corrected = re.sub(r"\\text\{([a-zA-Z]+)\}", spaced, item.text)
    if item.text != corrected:
        item.text = item.orig = corrected
        if item.prov:
            item.prov[0].charspan = (0, len(corrected))


def preserve_unverified_displays(
    page: Page, document: DoclingDocument, max_pixels: int
) -> None:
    if page._backend is None or page.size is None:
        return
    locations = BoundingBoxSpatialIndex()
    source: list[tuple[BoundingBox, str]] = []
    for cell in page._backend.get_visible_text_cells() or []:
        bounds = cell.rect.to_bounding_box().to_top_left_origin(page.size.height)
        if cell.text.strip() and bounds.area() > 0:
            locations.insert(len(source), bounds)
            source.append((bounds, cell.text.strip()))
    lines = page._backend.get_shape_lines() or []
    replaced: list[NodeItem] = []
    for item in document.texts:
        if len(item.prov) != 1 or item.label not in {
            DocItemLabel.TEXT,
            DocItemLabel.FORMULA,
            DocItemLabel.LIST_ITEM,
        }:
            continue
        if not isinstance(item, ListItem) and item.parent != document.body.get_ref():
            continue
        if len(item.children) > 1:
            continue
        group = item.children[0].resolve(document) if item.children else None
        if group is not None and not isinstance(group, InlineGroup):
            continue
        box = item.prov[0].bbox.to_top_left_origin(page.size.height)
        cells = [
            source[i]
            for i in sorted(locations.intersection(box))
            if source[i][0].intersection_over_self(box) >= 0.5
        ]
        if not cells:
            continue
        if isinstance(item, ListItem):
            if isinstance(group, InlineGroup):
                for child in group.children:
                    run = child.resolve(document)
                    if isinstance(run, FormulaItem) and r"\begin{cases}" in run.text:
                        _space_cases(run, cells)
            continue
        if isinstance(item, FormulaItem) and r"\begin{cases}" in item.text:
            _space_cases(item, cells)
            continue
        if isinstance(group, InlineGroup) and any(
            isinstance(run := child.resolve(document), FormulaItem)
            and r"\\" in run.text
            for child in group.children
        ):
            continue
        diagram_loss = False
        if isinstance(item, FormulaItem):
            diagram_loss = _missing_arrows(item.text, lines, box)
            if (
                not diagram_loss
                and "arrow" in item.text
                and r"\begin{array}" not in item.text
            ):
                shapes = page._backend.get_connected_shape_bounding_boxes() or []
                diagram_loss = any(
                    min(s.width, s.height) >= 10 and s.intersection_over_self(box) > 0.9
                    for s in shapes
                )
        if not diagram_loss and not _lost_steps(item, cells):
            continue
        # Include labels and justifications extending outside the predicted display.
        crop = _padded_box(page, [box, *(bounds for bounds, _ in cells)])
        image = _capture(page, crop, max_pixels=max_pixels)
        if image is not None:
            document.insert_picture(
                sibling=item,
                image=image,
                prov=ProvenanceItem(
                    page_no=item.prov[0].page_no, bbox=crop, charspan=(0, 0)
                ),
            )
            replaced.append(item)
    if replaced:
        document.delete_items(node_items=replaced)
