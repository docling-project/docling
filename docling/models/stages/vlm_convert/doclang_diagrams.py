# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import re
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise

from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    FormulaItem,
    ListItem,
    PictureItem,
    ProvenanceItem,
    TextItem,
)
from docling_core.types.doc.document import InlineGroup, NodeItem

from docling.datamodel.backend_options import PdfBackendOptions
from docling.datamodel.base_models import Page
from docling.datamodel.document import ConversionResult
from docling.datamodel.spatial import BoundingBoxSpatialIndex
from docling.models.stages.script_position.script_position_model import _Page
from docling.models.stages.vlm_convert.doclang_inline import _math_font
from docling.models.stages.vlm_convert.doclang_pictures import (
    _can_reframe,
    _capture,
    _padded_box,
)
from docling.utils.locks import pypdfium2_lock
from docling.utils.pdf_char_geometry import (
    PdfChar,
    open_pdf,
    pypdfium2_available,
    read_page_chars,
)

_log = logging.getLogger(__name__)
_MAX_PAGE_PATHS = 4096


def _arrow(line: BoundingBox, heads: list[BoundingBox]) -> str | None:
    horizontal = line.width > line.height
    start, end = (line.l, line.r) if horizontal else (line.t, line.b)
    matches: list[list[BoundingBox]] = [[], []]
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
                matches[i].append(head)
    if bool(matches[0]) == bool(matches[1]):
        return None
    found = matches[0] or matches[1]
    if horizontal:
        if len(found) == 2:
            arrow = r"\twoheadleftarrow" if matches[0] else r"\twoheadrightarrow"
        elif len(found) == 1:
            arrow = r"\longleftarrow" if matches[0] else r"\longrightarrow"
        else:
            return None
    elif len(found) == 1:
        hooks = [
            head
            for head in heads
            if head not in found
            and abs(head.l - line.l) < 0.5
            and head.t < line.t < head.b
            and head.width > head.height
            and head.width < 4
        ]
        arrow = r"\Big\uparrow" if matches[0] else r"\Big\downarrow"
        if matches[1] and len(hooks) == 1:
            arrow = r"\overset{\kern.4em\scriptscriptstyle\frown}{" + arrow + "}"
            found.extend(hooks)
    else:
        return None
    for head in found:
        heads.remove(head)
    return arrow


def _array(
    vertical: list[BoundingBox],
    horizontal: list[BoundingBox],
    heads: list[BoundingBox],
    labels: list[tuple[float, float, str]],
) -> str | None:
    # A pair of nearby horizontal shafts belongs to the same node row.
    levels: list[list[float]] = []
    for y in sorted(line.t for line in horizontal):
        if not levels or y - levels[-1][0] > 5:
            levels.append([])
        levels[-1].append(y)
    rows = [sum(level) / len(level) for level in levels]
    if any(b - a < 16 for a, b in pairwise(rows)):
        return None
    nodes: list[tuple[int, float, str]] = []
    edge_labels: dict[int, tuple[float, float, str]] = {}
    shafts = horizontal + vertical
    for x, y, text in labels:
        matches = [i for i, row in enumerate(rows) if abs(y - row) <= 5]
        if len(matches) == 1 and not any(
            abs(line.t - rows[matches[0]]) <= 5 and line.l < x < line.r
            for line in horizontal
        ):
            nodes.append((matches[0], x, text))
            continue
        candidates = [
            (abs(y - line.t), i)
            for i, line in enumerate(horizontal)
            if abs(x - (line.l + line.r) / 2) <= 6 and 2 < abs(y - line.t) <= 10
        ] + [
            (abs(x - line.l), i + len(horizontal))
            for i, line in enumerate(vertical)
            if abs(y - (line.t + line.b) / 2) <= 5 and 2 < abs(x - line.l) <= 30
        ]
        candidates.sort()
        if not candidates or (
            len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 1
        ):
            return None
        index = candidates[0][1]
        if index in edge_labels:
            return None
        edge_labels[index] = (x, y, text)
    if edge_labels and len(edge_labels) != len(shafts):
        return None

    columns: list[list[float]] = []
    for x in sorted(x for _, x, _ in nodes):
        if not columns or x - columns[-1][0] > 6:
            columns.append([])
        columns[-1].append(x)
    if not 2 <= len(columns) <= 32 or len(rows) > 16:
        return None
    xs = [sum(col) / len(col) for col in columns]
    grid = [[""] * (2 * len(xs) - 1) for _ in range(2 * len(rows) - 1)]
    for row, x, text in nodes:
        col = min(range(len(xs)), key=lambda i: abs(xs[i] - x))
        if grid[2 * row][2 * col]:
            return None
        grid[2 * row][2 * col] = text

    heads = heads.copy()
    horizontal_edges: dict[tuple[int, int], list[tuple[float, str]]] = {}
    used_nodes: set[tuple[int, int]] = set()
    for index, line in enumerate(shafts):
        arrow = _arrow(line, heads)
        if arrow is None:
            return None
        label = edge_labels.get(index)
        if index < len(horizontal):
            row = min(range(len(rows)), key=lambda i: abs(rows[i] - line.t))
            left = [i for i, x in enumerate(xs) if x < line.l and grid[2 * row][2 * i]]
            right = [i for i, x in enumerate(xs) if x > line.r and grid[2 * row][2 * i]]
            if not left or not right:
                return None
            a, b = left[-1], right[0]
            if b != a + 1 or line.l - xs[a] > 35 or xs[b] - line.r > 35:
                return None
            used_nodes.update(((row, a), (row, b)))
            if label:
                command = "overset" if label[1] < line.t else "underset"
                arrow = rf"\{command}{{{label[2]}}}{{{arrow}}}"
            horizontal_edges.setdefault((row, a), []).append((line.t, arrow))
        else:
            cols = [i for i, x in enumerate(xs) if abs(x - line.l) <= 6]
            above = [i for i, y in enumerate(rows) if y < line.t]
            below = [i for i, y in enumerate(rows) if y > line.b]
            if len(cols) != 1 or not above or not below:
                return None
            col, a, b = cols[0], above[-1], below[0]
            if (
                b != a + 1
                or not grid[2 * a][2 * col]
                or not grid[2 * b][2 * col]
                or grid[2 * a + 1][2 * col]
                or line.t - rows[a] > 16
                or rows[b] - line.b > 16
            ):
                return None
            used_nodes.update(((a, col), (b, col)))
            if label:
                text = rf"{{\scriptstyle {label[2]}}}"
                phantom = rf"\hphantom{text}"
                arrow = (
                    text + arrow + phantom
                    if label[0] < line.l
                    else phantom + arrow + text
                )
            grid[2 * a + 1][2 * col] = arrow
    if heads or len(used_nodes) != len(nodes):
        return None
    for (row, col), edges in horizontal_edges.items():
        edges.sort()
        if len(edges) == 1:
            arrow = edges[0][1]
        elif len(edges) == 2 and 2 < edges[1][0] - edges[0][0] <= 5:
            arrow = (
                r"\begin{array}{c}"
                + edges[0][1]
                + r"\\[-1em]"
                + edges[1][1]
                + r"\end{array}"
            )
        else:
            return None
        grid[2 * row][2 * col + 1] = arrow
    for col in range(len(xs) - 1):
        if not any(row[2 * col + 1] for row in grid):
            grid[0][2 * col + 1] = r"\quad"
    body = r" \\ ".join(" & ".join(row) for row in grid)
    return r"\begin{array}{" + "c" * len(grid[0]) + "}" + body + r"\end{array}"


def _diagram_text(chars: list[PdfChar]) -> str | None:
    if not chars:
        return None
    size = max(char.size for char in chars)
    baseline = next(char.baseline for char in chars if char.size == size)
    out: list[str] = []
    scripts: dict[str, list[PdfChar]] = {}
    vector = False
    parentheses = 0

    def flush() -> bool:
        for role, run in scripts.items():
            text = _diagram_text(run)
            if text is None:
                return False
            out.append(role + "{" + text + "}")
        scripts.clear()
        return True

    for char in chars:
        if size * 0.85 >= char.size and abs(char.baseline - baseline) >= 0.4:
            if not out or vector:
                return None
            role = "^" if char.baseline > baseline else "_"
            scripts.setdefault(role, []).append(char)
            continue
        if abs(char.baseline - baseline) > 1.5 and char.text != "\u20d7":
            return None
        if not flush():
            return None
        if char.text == "\u20d7" and not vector:
            vector = True
            continue
        text = {
            "⊵": r"\unrhd ",
            "◦": r"\circ ",
            "⊕": r"\oplus ",
            "∅": r"\varnothing ",
        }.get(char.text, char.text)
        if text == char.text and not re.fullmatch(
            r"[A-Za-z0-9\u0391-\u03a9\u03b1-\u03c9()]", text
        ):
            return None
        font = _math_font(char)
        if char.text.isalpha() and font in {"mathcal", "mathscr"}:
            if not re.fullmatch(r"[A-Z]", char.text):
                return None
            text = rf"\{font}{{{text}}}"
        if char.text == "(":
            parentheses += 1
        elif char.text == ")":
            parentheses -= 1
            if parentheses < 0:
                return None
        if vector:
            if not char.text.isalpha():
                return None
            text = r"\vec{" + text + "}"
            vector = False
        out.append(text)
    if vector or parentheses or not flush():
        return None
    return "".join(out)


def _diagram_labels(
    geometry: _Page, box: BoundingBox, height: float, native: str
) -> list[tuple[float, float, str]] | None:
    chars = [
        geometry.chars[i]
        for i in geometry.indexes_in(box.to_bottom_left_origin(height))
        if geometry.chars[i].text.strip()
    ]
    if (
        not chars
        or len(chars) > 256
        or any(not c.horizontal or c.size <= 0 for c in chars)
    ):
        return None
    if Counter("".join(c.text for c in chars)) != Counter(native):
        return None
    groups: list[list[PdfChar]] = []
    for char in chars:
        adjacent = [
            group
            for group in groups
            if any(
                max(0, char.left - peer.right, peer.left - char.right)
                <= 0.4 * max(char.size, peer.size)
                and abs(char.baseline - peer.baseline)
                <= 0.65 * max(char.size, peer.size)
                for peer in group
            )
        ]
        if len(adjacent) > 1:
            return None
        if adjacent:
            adjacent[0].append(char)
        else:
            groups.append([char])
    labels = []
    for group in groups:
        text = _diagram_text(group)
        if text is None:
            return None
        largest = max(group, key=lambda c: c.size)
        x = (min(c.left for c in group) + max(c.right for c in group)) / 2
        y = height - largest.baseline - largest.size / 4
        labels.append((x, y, text))
    return labels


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


@dataclass
class DiagramPage:
    page: Page
    result: ConversionResult

    @cached_property
    def _geometry(
        self,
    ) -> tuple[_Page, list[BoundingBox], BoundingBoxSpatialIndex] | None:
        backend = self.result.input._backend
        if backend is None or not pypdfium2_available():
            return None
        password = (
            backend.options.password
            if isinstance(backend.options, PdfBackendOptions)
            else None
        )
        try:
            import pypdfium2.raw as raw

            with open_pdf(
                backend.path_or_stream,
                password.get_secret_value() if password else None,
            ) as pdf:
                geometry = _Page(read_page_chars(pdf, self.page.page_no - 1))
                if geometry.page.rotation:
                    return None
                height = geometry.page.display_size.height
                paths: list[BoundingBox] = []
                index = BoundingBoxSpatialIndex()
                with pypdfium2_lock:
                    p = pdf[self.page.page_no - 1]
                    try:
                        for path in p.get_objects(filter=[raw.FPDF_PAGEOBJ_PATH]):
                            if len(paths) >= _MAX_PAGE_PATHS:
                                return None
                            left, bottom, right, top = geometry.page.to_display_frame(
                                path.get_bounds()
                            )
                            bounds = BoundingBox(
                                l=left, t=height - top, r=right, b=height - bottom
                            )
                            index.insert(len(paths), bounds)
                            paths.append(bounds)
                    finally:
                        p.close()
                return geometry, paths, index
        except Exception as exc:
            _log.debug("Diagram geometry unavailable: %s", exc)
            return None

    def latex(self, box: BoundingBox) -> str | None:
        backend = self.page._backend
        if backend is None or self.result.input._backend is None:
            return None
        lines = backend.get_shape_lines()
        if not lines:
            return None
        vertical, horizontal, count = _diagram_lines(lines, box)
        if len(vertical) > 32 or not 2 <= len(horizontal) <= 64:
            return None
        if count != len(vertical) + len(horizontal) or any(
            bitmap.overlaps(box) for bitmap in backend.get_bitmap_rects()
        ):
            return None
        parsed = backend.get_segmented_page()
        if parsed is None or self._geometry is None:
            return None
        geometry, paths, index = self._geometry
        height = geometry.page.display_size.height
        heads: list[BoundingBox] = []
        shafts = vertical + horizontal
        for i in index.intersection(box):
            bounds = paths[i]
            if not bounds.overlaps(box):
                continue
            if not (
                box.l <= bounds.l <= bounds.r <= box.r
                and box.t <= bounds.t <= bounds.b <= box.b
            ):
                return None
            if (
                1 < min(bounds.width, bounds.height)
                and max(bounds.width, bounds.height) < 10
            ):
                heads.append(bounds)
                if len(heads) > 2 * count:
                    return None
                continue
            candidates = [
                line
                for line in shafts
                if all(
                    abs(a - b) <= 1
                    for a, b in zip(line.as_tuple(), bounds.as_tuple(), strict=True)
                )
            ]
            if len(candidates) != 1:
                return None
            shafts.remove(candidates[0])
        if shafts:
            return None
        native = []
        for word in parsed.word_cells:
            bounds = word.rect.to_bounding_box().to_top_left_origin(height)
            if not bounds.overlaps(box):
                continue
            if bounds.intersection_over_self(box) < 0.99:
                return None
            native.append("".join(word.text.split()))
        labels = _diagram_labels(geometry, box, height, "".join(native))
        if labels is None:
            return None
        return _array(vertical, horizontal, heads, labels)


def recover_picture_diagrams(diagrams: DiagramPage, document: DoclingDocument) -> None:
    page = diagrams.page
    if page.size is None:
        return
    for picture in list(document.pictures):
        if (
            picture.parent != document.body.get_ref()
            or len(picture.prov) != 1
            or not _can_reframe(picture)
        ):
            continue
        prov = picture.prov[0]
        box = prov.bbox.to_top_left_origin(page.size.height)
        captions: list[TextItem] = []
        formulas: list[FormulaItem] = []
        crop = box
        for ref in picture.children:
            child = ref.resolve(document)
            if (
                not isinstance(child, (TextItem, PictureItem))
                or len(child.prov) != 1
                or child.prov[0].page_no != prov.page_no
            ):
                break
            child_box = child.prov[0].bbox.to_top_left_origin(page.size.height)
            if ref in picture.captions:
                if child.label != DocItemLabel.CAPTION or child_box.overlaps(box):
                    break
                captions.append(child)
            elif isinstance(child, FormulaItem) and not child.children:
                if child_box.intersection_over_self(box) < 0.99:
                    break
                formulas.append(child)
            elif isinstance(child, PictureItem):
                if (
                    child.children
                    or child.captions
                    or not _can_reframe(child)
                    or child_box.l < box.l - 3
                    or child_box.r > box.r + 3
                    or child_box.t < box.t - 3
                    or child_box.b > box.b + 3
                ):
                    break
                crop = BoundingBox(
                    l=min(crop.l, child_box.l),
                    t=min(crop.t, child_box.t),
                    r=max(crop.r, child_box.r),
                    b=max(crop.b, child_box.b),
                )
            elif not _diagram_child(page, document, child, box):
                break
        else:
            if len(formulas) > 1 or len(captions) != len(picture.captions):
                continue
            latex = diagrams.latex(crop)
            if latex is None:
                continue
            # Keep the original caption subtrees, including their inline math.
            formula_prov = prov.model_copy(
                update={
                    "bbox": prov.bbox if crop == box else crop,
                    "charspan": (0, len(latex)),
                }
            )
            formula = document.insert_formula(
                sibling=picture,
                text=latex,
                prov=formula_prov,
                content_layer=picture.content_layer,
            )
            before, after = [], []
            for caption in captions:
                ref = caption.get_ref()
                picture.children.remove(ref)
                picture.captions.remove(ref)
                caption.parent = document.body.get_ref()
                caption_box = caption.prov[0].bbox.to_top_left_origin(page.size.height)
                (before if caption_box.b <= box.t else after).append(ref)
            index = document.body.children.index(formula.get_ref())
            document.body.children[index : index + 1] = [
                *before,
                formula.get_ref(),
                *after,
            ]
            document.delete_items(node_items=[picture])


def _diagram_child(
    page: Page, document: DoclingDocument, child: TextItem, box: BoundingBox
) -> bool:
    if (
        page._backend is None
        or page.size is None
        or child.label != DocItemLabel.TEXT
        or child.meta is not None
        or not child.orig
    ):
        return False
    child_box = child.prov[0].bbox.to_top_left_origin(page.size.height)
    if child_box.intersection_over_self(box) < 0.99:
        return False
    if child.children:
        if len(child.children) != 1:
            return False
        group = child.children[0].resolve(document)
        if not isinstance(group, InlineGroup) or len(group.children) != 1:
            return False
        formula = group.children[0].resolve(document)
        if not isinstance(formula, FormulaItem) or formula.children or formula.prov:
            return False
    elif child.text != child.orig:
        return False
    parsed = page._backend.get_segmented_page()
    if parsed is None:
        return False
    native = "".join(
        word.text
        for word in parsed.word_cells
        if word.rect.to_bounding_box()
        .to_top_left_origin(page.size.height)
        .intersection_over_self(child_box)
        >= 0.95
    )
    return "".join(native.split()) == "".join(child.orig.split())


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
