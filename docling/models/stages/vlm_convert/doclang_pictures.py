# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import re
from itertools import pairwise

from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ImageRef,
    PictureItem,
    ProvenanceItem,
)
from docling_core.types.doc.page import TextCell

from docling.datamodel.base_models import LayoutPrediction, Page

_log = logging.getLogger(__name__)
_SUBFIGURE = re.compile(r"^\s*\(([a-z])\)\s+")
_PICTURE_SCALE = 3.0


def _picture_box(picture: PictureItem, page: Page) -> BoundingBox:
    assert page.size is not None
    return picture.prov[0].bbox.to_top_left_origin(page.size.height)


def _capture(page: Page, box: BoundingBox) -> ImageRef | None:
    image = page.get_image(scale=_PICTURE_SCALE, cropbox=box)
    return (
        ImageRef.from_pil(image, dpi=int(72 * _PICTURE_SCALE))
        if image is not None
        else None
    )


def _expand_picture(page: Page, picture: PictureItem, box: BoundingBox) -> bool:
    assert page.size is not None
    new_box = BoundingBox.enclosing_bbox([_picture_box(picture, page), box])
    new_box = BoundingBox(
        l=max(0, new_box.l - 2),
        t=max(0, new_box.t - 2),
        r=min(page.size.width, new_box.r + 2),
        b=min(page.size.height, new_box.b + 2),
        coord_origin=new_box.coord_origin,
    )
    image = _capture(page, new_box)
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


def _fit_panel_labels(
    page: Page,
    document: DoclingDocument,
    pictures: list[PictureItem],
    shapes: list[BoundingBox],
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
        image = _capture(page, fitted)
        if image is not None:
            picture.prov[0].bbox = fitted
            picture.image = image


def _expand_layout_regions(
    page: Page,
    pictures: list[PictureItem],
    prediction: LayoutPrediction,
    shapes: list[BoundingBox],
    cells: list[TextCell],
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
            corrected += int(_expand_picture(page, picture, box))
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
                    _expand_picture(page, picture, BoundingBox.enclosing_bbox(adjacent))
                )
    return corrected


def _split_vertical_panels(
    page: Page,
    document: DoclingDocument,
    picture: PictureItem,
    shapes: list[BoundingBox],
    cells: list[TextCell],
) -> int:
    if (
        picture.children
        or picture.references
        or picture.footnotes
        or picture.annotations
        or picture.comments
        or picture.source
    ):
        return 0
    if picture.meta is not None and set(
        picture.meta.model_dump(exclude_defaults=True, exclude_none=True)
    ) - {"classification"}:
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
    images = [_capture(page, panel) for panel in panels]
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


def reconcile_doclang_pictures(
    page: Page, document: DoclingDocument, prediction: LayoutPrediction
) -> None:
    if page._backend is None or page.size is None:
        return
    shapes = page._backend.get_connected_shape_bounding_boxes() or []
    cells = page._backend.get_visible_text_cells() or []
    pictures = [
        p for p in document.pictures if len(p.prov) == 1 and p.image is not None
    ]
    expanded = _expand_layout_regions(page, pictures, prediction, shapes, cells)
    if page.assembled is not None:
        _fit_panel_labels(page, document, pictures, shapes)
    split = sum(
        _split_vertical_panels(page, document, picture, shapes, cells)
        for picture in pictures
    )
    if expanded or split:
        _log.info(
            "Page %s: expanded %s picture crops and recovered %s additional subfigure images",
            page.page_no,
            expanded,
            split,
        )
