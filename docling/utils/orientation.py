# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from typing import Optional, Tuple

from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import BoundingRectangle

CLIPPED_ORIENTATIONS = [0, 90, 180, 270]


def _rotate_point(
    x: float, y: float, angle: int, im_size: Tuple[int, int]
) -> Tuple[float, float]:
    im_w, im_h = im_size
    if angle == 0:
        return (x, y)
    if angle == 90:
        return (y, im_w - x)
    if angle == 180:
        return (im_w - x, im_h - y)
    if angle == 270:
        return (im_h - y, x)
    msg = (
        f"invalid orientation {angle}, expected values in:"
        f" {sorted(CLIPPED_ORIENTATIONS)}"
    )
    raise ValueError(msg)


def rotate_bounding_rectangle(
    rect: BoundingRectangle, angle: int, im_size: Tuple[int, int]
) -> BoundingRectangle:
    """Rotate a bounding rectangle from an oriented OCR crop back to page coordinates."""
    rect = rect.to_top_left_origin(im_size[1])
    angle = angle % 360
    if angle == 0:
        return rect
    r_x0, r_y0 = _rotate_point(rect.r_x0, rect.r_y0, angle, im_size)
    r_x1, r_y1 = _rotate_point(rect.r_x1, rect.r_y1, angle, im_size)
    r_x2, r_y2 = _rotate_point(rect.r_x2, rect.r_y2, angle, im_size)
    r_x3, r_y3 = _rotate_point(rect.r_x3, rect.r_y3, angle, im_size)
    return BoundingRectangle(
        r_x0=r_x0,
        r_y0=r_y0,
        r_x1=r_x1,
        r_y1=r_y1,
        r_x2=r_x2,
        r_y2=r_y2,
        r_x3=r_x3,
        r_y3=r_y3,
        coord_origin=CoordOrigin.TOPLEFT,
    )


def rotate_bounding_box(
    bbox: BoundingBox, angle: int, im_size: Tuple[int, int]
) -> BoundingRectangle:
    # The box is left top width height in TOPLEFT coordinates
    # Bounding rectangle start with r_0 at the bottom left whatever the
    # coordinate system. Then other corners are found rotating counterclockwise
    bbox = bbox.to_top_left_origin(im_size[1])
    return rotate_bounding_rectangle(
        BoundingRectangle.from_bounding_box(bbox), angle=angle, im_size=im_size
    )


def ocr_box_to_bounding_rectangle(
    bbox: BoundingBox | BoundingRectangle,
    *,
    original_offset: Optional[BoundingBox] = None,
    scale: float,
    orientation: int,
    im_size: Tuple[int, int],
) -> BoundingRectangle:
    # box is in TOPLEFT pixel coordinates of the (possibly oriented) OCR crop
    rect = (
        rotate_bounding_rectangle(bbox, angle=orientation, im_size=im_size)
        if isinstance(bbox, BoundingRectangle)
        else rotate_bounding_box(bbox, angle=orientation, im_size=im_size)
    )
    rect = BoundingRectangle(
        r_x0=rect.r_x0 / scale,
        r_y0=rect.r_y0 / scale,
        r_x1=rect.r_x1 / scale,
        r_y1=rect.r_y1 / scale,
        r_x2=rect.r_x2 / scale,
        r_y2=rect.r_y2 / scale,
        r_x3=rect.r_x3 / scale,
        r_y3=rect.r_y3 / scale,
        coord_origin=CoordOrigin.TOPLEFT,
    )
    if original_offset is not None:
        if original_offset.coord_origin is not CoordOrigin.TOPLEFT:
            msg = f"expected coordinate origin to be {CoordOrigin.TOPLEFT.value}"
            raise ValueError(msg)
        rect.r_x0 += original_offset.l
        rect.r_x1 += original_offset.l
        rect.r_x2 += original_offset.l
        rect.r_x3 += original_offset.l
        rect.r_y0 += original_offset.t
        rect.r_y1 += original_offset.t
        rect.r_y2 += original_offset.t
        rect.r_y3 += original_offset.t
    return rect
