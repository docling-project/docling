# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import math
import re
from itertools import pairwise

from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ImageRef,
    PictureItem,
    ProvenanceItem,
    TableItem,
    TextItem,
)
from docling_core.types.doc.page import TextCell

from docling.datamodel.backend_options import DEFAULT_MAX_IMAGE_PIXELS
from docling.datamodel.base_models import LayoutPrediction, Page
from docling.utils.image_utils import check_image_pixels

_log = logging.getLogger(__name__)
_SUBFIGURE = re.compile(r"^\s*\(([a-z])\)\s+")
_FIGURE = re.compile(r"^\s*Fig(?:ure|\.)?\s+\d+[.:\s]", re.IGNORECASE)
_PICTURE_SCALE = 3.0


def _picture_box(picture: PictureItem, page: Page) -> BoundingBox:
    assert page.size is not None
    return picture.prov[0].bbox.to_top_left_origin(page.size.height)


def _capture(
    page: Page,
    box: BoundingBox,
    *,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    exclude: BoundingBox | None = None,
) -> ImageRef | None:
    check_image_pixels(
        (math.ceil(box.width * _PICTURE_SCALE), math.ceil(box.height * _PICTURE_SCALE)),
        max_pixels,
    )
    image = page.get_image(scale=_PICTURE_SCALE, cropbox=box)
    if image is None:
        return None
    if exclude is not None:
        top = max(0, math.floor((exclude.t - box.t - 1) * _PICTURE_SCALE))
        right = math.ceil((exclude.r - box.l + 1) * _PICTURE_SCALE)
        bottom = math.ceil((exclude.b - box.t + 1) * _PICTURE_SCALE)
        image.paste("white", (0, top, right, bottom))
    return ImageRef.from_pil(image, dpi=int(72 * _PICTURE_SCALE))


def _padded_box(page: Page, boxes: list[BoundingBox]) -> BoundingBox:
    assert page.size is not None
    new_box = BoundingBox.enclosing_bbox(boxes)
    return BoundingBox(
        l=max(0, new_box.l - 2),
        t=max(0, new_box.t - 2),
        r=min(page.size.width, new_box.r + 2),
        b=min(page.size.height, new_box.b + 2),
        coord_origin=new_box.coord_origin,
    )


def _expand_picture(
    page: Page, picture: PictureItem, box: BoundingBox, max_pixels: int
) -> bool:
    new_box = _padded_box(page, [_picture_box(picture, page), box])
    image = _capture(page, new_box, max_pixels=max_pixels)
    if image is None:
        return False
    picture.prov[0].bbox = new_box
    picture.image = image
    return True


def _subfigure_cells(
    cells: list[TextCell], box: BoundingBox
) -> list[tuple[str, BoundingBox]]:
    matches = []
    for cell in cells:
        label = _SUBFIGURE.match(cell.text)
        cell_box = cell.rect.to_bounding_box()
        if label and cell_box.intersection_over_self(box) >= 0.9:
            matches.append((label[1], cell_box))
    return matches


def _can_reframe(item: PictureItem | TableItem) -> bool:
    if (
        item.references
        or item.footnotes
        or item.annotations
        or item.comments
        or item.source
    ):
        return False
    return item.meta is None or not (
        set(item.meta.model_dump(exclude_defaults=True, exclude_none=True))
        - {"classification"}
    )


def _restore_panel_rows(
    page: Page,
    document: DoclingDocument,
    cells: list[TextCell],
    shapes: list[BoundingBox],
    max_pixels: int,
) -> None:
    assert page.size is not None
    labels = _subfigure_cells(
        cells, BoundingBox(l=0, t=0, r=page.size.width, b=page.size.height)
    )
    rows: list[list[tuple[str, BoundingBox]]] = []
    for label in sorted(labels, key=lambda item: item[1].t):
        if not rows or label[1].t - rows[-1][0][1].t > 2:
            rows.append([])
        rows[-1].append(label)
    headings = [c.rect.to_bounding_box() for c in cells if _FIGURE.match(c.text)]
    for row in rows:
        row.sort(key=lambda item: item[1].l)
        if len(row) < 2 or any(
            ord(letter) != ord("a") + i for i, (letter, _) in enumerate(row)
        ):
            continue
        top = min(b.t for _, b in row)
        bottom = max(b.b for _, b in row)
        end = min((h.t for h in headings if h.t > bottom), default=math.inf)
        if end - top > 8 * (bottom - top):
            continue
        centers = [(b.l + b.r) / 2 for _, b in row]
        parts: list[PictureItem | TableItem] = []
        boxes = []
        for item in [*document.pictures, *document.tables]:
            if item.parent != document.body.get_ref() or len(item.prov) != 1:
                continue
            box = item.prov[0].bbox.to_top_left_origin(page.size.height)
            if (
                box.t < top
                and top - 20 <= box.b < end
                and any(box.l <= x <= box.r for x in centers)
            ):
                parts.append(item)
                boxes.append(box)
        if not parts or not all(_can_reframe(p) for p in parts):
            continue
        if any(
            isinstance(p, TableItem)
            and (len(parts) > 1 or p.children or p.data.num_cols >= len(row))
            for p in parts
        ):
            continue
        if any(not any(b.l <= x <= b.r for b in boxes) for x in centers):
            continue
        first_top = min(b.t for b in boxes)
        # Separate marks above each label distinguish panels from a table grid.
        if any(
            not any(
                s.t >= first_top - 2
                and s.b <= top
                and s.l <= x + 5
                and s.r >= x - 5
                and not (s.l <= centers[0] and s.r >= centers[-1])
                for s in shapes
            )
            for x in centers
        ):
            continue
        region = BoundingBox.enclosing_bbox([*boxes, *(b for _, b in row)])

        legend = BoundingBox(l=region.l - 6, t=top - 2, r=region.r + 6, b=end)
        boxes.extend(b for c in cells if _inside(b := c.rect.to_bounding_box(), legend))
        boxes.extend(s for s in shapes if _inside(s, legend))
        box = _padded_box(page, boxes)
        image = _capture(page, box, max_pixels=max_pixels)
        if image is None:
            continue
        _merge_panel_row(document, parts, box, image, legend, page.size.height)


def _inside(box: BoundingBox, region: BoundingBox) -> bool:
    return (
        region.t <= box.t
        and box.b < region.b
        and region.l <= box.l
        and box.r <= region.r
    )


def _merge_panel_row(
    document: DoclingDocument,
    parts: list[PictureItem | TableItem],
    box: BoundingBox,
    image: ImageRef,
    legend: BoundingBox,
    page_height: float,
) -> None:
    first = parts[0]
    if isinstance(first, TableItem):
        picture = document.insert_picture(
            sibling=first, content_layer=first.content_layer, prov=first.prov[0]
        )
    else:
        picture = first
    picture.image = image
    picture.prov[0].bbox = box
    captions = [ref for part in parts for ref in part.captions]
    picture.captions = []
    for ref in captions:
        caption = ref.resolve(document)
        if not (
            isinstance(caption, TextItem)
            and len(caption.prov) == 1
            and _inside(caption.prov[0].bbox.to_top_left_origin(page_height), legend)
        ):
            picture.captions.append(ref)
    for part in parts:
        if part is picture:
            continue
        for ref in part.children:
            ref.resolve(document).parent = picture.get_ref()
            picture.children.append(ref)
        part.children.clear()
    # Keep the text available to structured consumers. The crop already shows it.
    siblings = []
    for ref in document.body.children:
        text = ref.resolve(document)
        if (
            isinstance(text, TextItem)
            and text.label in (DocItemLabel.TEXT, DocItemLabel.CAPTION)
            and len(text.prov) == 1
            and _inside(text.prov[0].bbox.to_top_left_origin(page_height), legend)
        ):
            text.parent = picture.get_ref()
            picture.children.append(ref)
        else:
            siblings.append(ref)
    document.body.children = siblings
    redundant = [p for p in parts if p is not picture]
    if redundant:
        document.delete_items(node_items=[*redundant])


def _fit_panel_labels(
    page: Page,
    document: DoclingDocument,
    pictures: list[PictureItem],
    shapes: list[BoundingBox],
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
) -> None:
    assert page.size is not None
    labels = [
        (item.parent.cref, item.prov[0].bbox.to_top_left_origin(page.size.height))
        for item in document.texts
        if item.parent and len(item.prov) == 1 and _SUBFIGURE.match(item.orig)
    ]
    for picture in pictures:
        box = _picture_box(picture, page)
        edges = []
        for parent, label in labels:
            if not (
                label.t < box.b < label.b
                and box.l - 1 <= label.l
                and label.r <= box.r + 1
            ):
                continue
            # Labels rendered separately belong below the crop. Picture children are visible only in the crop.
            edges.append(
                min(page.size.height, label.b + 1)
                if parent == picture.self_ref
                else label.t - 1
            )
        if not edges or min(edges) <= box.t or min(edges) < box.b < max(edges):
            continue
        bottom = min(edges) if max(edges) < box.b else max(edges)
        if any(
            s.l < box.r and s.r > box.l and s.t < box.b and s.b > bottom for s in shapes
        ):
            continue
        fitted = box.model_copy(update={"b": bottom})
        image = _capture(page, fitted, max_pixels=max_pixels)
        if image is not None:
            picture.prov[0].bbox = fitted
            picture.image = image


def _expand_layout_regions(
    page: Page,
    pictures: list[PictureItem],
    prediction: LayoutPrediction,
    shapes: list[BoundingBox],
    cells: list[TextCell],
    max_pixels: int,
) -> int:
    corrected = 0
    for region in prediction.clusters:
        if region.label != DocItemLabel.PICTURE or region.confidence < 0.85:
            continue
        box = region.bbox
        existing = [(p, _picture_box(p, page)) for p in pictures]
        contained = [
            (p, b) for p, b in existing if b.intersection_over_self(box) >= 0.8
        ]
        if not contained:
            continue
        missing = [
            s
            for s in shapes
            if s.area() > 1
            and s.intersection_over_self(box) >= 0.8
            and max((s.intersection_over_self(b) for _, b in existing), default=0) < 0.5
        ]
        if sum(s.area() for s in missing) < 25:
            continue
        if len(contained) == 1:
            picture, _ = contained[0]
            corrected += int(_expand_picture(page, picture, box, max_pixels))
            continue
        for picture, picture_box in contained:
            if len(_subfigure_cells(cells, picture_box)) != 1:
                continue
            adjacent = [
                s
                for s in missing
                if picture_box.l <= (s.l + s.r) / 2 <= picture_box.r
                and 0 <= picture_box.t - s.b <= 20
            ]
            if adjacent:
                corrected += int(
                    _expand_picture(
                        page, picture, BoundingBox.enclosing_bbox(adjacent), max_pixels
                    )
                )
    return corrected


def _split_vertical_panels(
    page: Page,
    document: DoclingDocument,
    picture: PictureItem,
    shapes: list[BoundingBox],
    cells: list[TextCell],
    max_pixels: int,
) -> int:
    if picture.children or not _can_reframe(picture):
        return 0
    box = _picture_box(picture, page)
    labels = sorted(_subfigure_cells(cells, box), key=lambda label: label[1].t)
    if len(labels) < 2 or [label for label, _ in labels] != [
        chr(ord("a") + i) for i in range(len(labels))
    ]:
        return 0
    if any(second.t - first.b < 20 for (_, first), (_, second) in pairwise(labels)):
        return 0
    cuts = [box.t, *(label.b for _, label in labels[:-1]), box.b]
    visible_shapes = [
        s for s in shapes if s.area() > 1 and s.intersection_over_self(box) >= 0.8
    ]
    if any(s.t < cut < s.b for cut in cuts[1:-1] for s in visible_shapes):
        return 0
    panels = [
        BoundingBox(l=box.l, t=top, r=box.r, b=bottom, coord_origin=box.coord_origin)
        for top, bottom in pairwise(cuts)
    ]
    if any(
        not any(s.intersection_over_self(panel) >= 0.8 for s in visible_shapes)
        for panel in panels
    ):
        return 0
    images = [_capture(page, panel, max_pixels=max_pixels) for panel in panels]
    if any(image is None for image in images):
        return 0
    captions = list(picture.captions)
    picture.captions.clear()
    picture.prov[0].bbox = panels[0]
    picture.image = images[0]
    previous = picture
    for panel, image in zip(panels[1:], images[1:], strict=True):
        previous = document.insert_picture(
            sibling=previous,
            image=image,
            prov=ProvenanceItem(
                page_no=picture.prov[0].page_no, bbox=panel, charspan=(0, 0)
            ),
            content_layer=picture.content_layer,
        )
    previous.captions = captions
    return len(panels) - 1


def _touches_edge(box: BoundingBox, part: BoundingBox) -> bool:
    return (
        -0.75
        <= max(box.l - part.l, part.r - box.r, box.t - part.t, part.b - box.b)
        <= 8
    )


def _preceding_line(
    document: DoclingDocument,
    page: Page,
    box: BoundingBox,
    cells: list[BoundingBox],
    shapes: list[BoundingBox],
) -> BoundingBox | None:
    assert page.size is not None
    assert page._backend is not None
    # A paragraph can end beside the taller panel of a figure. A rectangular
    # crop then contains its last words even when the figure bounds are exact.
    for line in cells:
        if not (
            line.l < box.l - 8
            and box.l < line.r < box.l + box.width / 2
            and box.t < line.b <= box.t + line.height + 4
        ):
            continue
        if not any(
            line.r + 1 < s.l < box.r and s.t <= line.b and s.b > box.t for s in shapes
        ):
            continue
        if any(
            s.l <= line.r + 1 and s.r >= box.l and s.b >= box.t and s.t <= line.b + 1
            for s in [*shapes, *cells, *page._backend.get_bitmap_rects()]
            if s is not line
        ):
            continue
        for item in document.texts:
            if (
                item.parent != document.body.get_ref()
                or item.label != DocItemLabel.TEXT
                or len(item.prov) != 1
            ):
                continue
            paragraph = item.prov[0].bbox.to_top_left_origin(page.size.height)
            if (
                paragraph.t < line.t - line.height
                and abs(paragraph.b - line.b) <= line.height / 2
                and line.intersection_over_self(paragraph) >= 0.9
            ):
                return line
    return None


def reconcile_doclang_pictures(
    page: Page,
    document: DoclingDocument,
    prediction: LayoutPrediction,
    *,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
) -> None:
    if page._backend is None or page.size is None:
        return
    shapes = page._backend.get_connected_shape_bounding_boxes() or []
    cells = page._backend.get_visible_text_cells() or []
    _restore_panel_rows(page, document, cells, shapes, max_pixels)
    pictures = [
        p for p in document.pictures if len(p.prov) == 1 and p.image is not None
    ]
    expanded = _expand_layout_regions(
        page, pictures, prediction, shapes, cells, max_pixels
    )
    text_boxes = [c.rect.to_bounding_box() for c in cells]
    originals = [_picture_box(p, page) for p in pictures]
    for picture, box in zip(pictures, originals, strict=True):
        clipped = [
            b
            for b in shapes
            if b.area() >= 20
            and b.intersection_over_self(box) >= 0.45
            and _touches_edge(box, b)
        ]
        clipped.extend(
            b
            for b in text_boxes
            if b.intersection_over_self(box) >= 0.7 and _touches_edge(box, b)
        )
        fitted = _padded_box(page, [box, *clipped]) if clipped else box
        if clipped:
            # Adjacent vertical panels share a cut. Keep the other panel's label out.
            if any(
                other.b == box.t and other.l < box.r and other.r > box.l
                for other in originals
            ):
                fitted.t = box.t
            if any(
                other.t == box.b and other.l < box.r and other.r > box.l
                for other in originals
            ):
                fitted.b = box.b
        exclude = _preceding_line(document, page, fitted, text_boxes, shapes)
        if fitted != box or exclude is not None:
            image = _capture(page, fitted, max_pixels=max_pixels, exclude=exclude)
            if image is not None:
                picture.prov[0].bbox = fitted
                picture.image = image
                expanded += 1
    if page.assembled is not None:
        _fit_panel_labels(page, document, pictures, shapes, max_pixels)
    split = sum(
        _split_vertical_panels(page, document, picture, shapes, cells, max_pixels)
        for picture in pictures
    )
    if expanded or split:
        _log.info(
            "Page %s: expanded %s picture crops and recovered %s additional subfigure images",
            page.page_no,
            expanded,
            split,
        )
