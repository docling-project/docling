# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from typing import Tuple

import pytest
from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import BoundingRectangle

from docling.utils.orientation import (
    ocr_box_to_bounding_rectangle,
    rotate_bounding_box,
    rotate_bounding_rectangle,
)

IM_SIZE = (4, 5)
BBOX = BoundingBox(l=1, t=3, r=3, b=4, coord_origin=CoordOrigin.TOPLEFT)
RECT = BoundingRectangle(
    r_x0=1,
    r_y0=4,
    r_x1=3,
    r_y1=4,
    r_x2=3,
    r_y2=3,
    r_x3=1,
    r_y3=3,
    coord_origin=CoordOrigin.TOPLEFT,
)
RECT_90 = BoundingRectangle(
    r_x0=4,
    r_y0=3,
    r_x1=4,
    r_y1=1,
    r_x2=3,
    r_y2=1,
    r_x3=3,
    r_y3=3,
    coord_origin=CoordOrigin.TOPLEFT,
)
RECT_180 = BoundingRectangle(
    r_x0=3,
    r_y0=1,
    r_x1=1,
    r_y1=1,
    r_x2=1,
    r_y2=2,
    r_x3=3,
    r_y3=2,
    coord_origin=CoordOrigin.TOPLEFT,
)
RECT_270 = BoundingRectangle(
    r_x0=1,
    r_y0=1,
    r_x1=1,
    r_y1=3,
    r_x2=2,
    r_y2=3,
    r_x3=2,
    r_y3=1,
    coord_origin=CoordOrigin.TOPLEFT,
)


@pytest.mark.parametrize(
    ["bbox", "im_size", "angle", "expected_rectangle"],
    [
        # (BBOX, IM_SIZE, 0, RECT),
        # (BBOX, IM_SIZE, 90, RECT_90),
        (BBOX, IM_SIZE, 180, RECT_180),
        # (BBOX, IM_SIZE, 270, RECT_270),
        # (BBOX, IM_SIZE, 360, RECT),
        # (BBOX, IM_SIZE, -90, RECT_270),
        (BBOX, IM_SIZE, -180, RECT_180),
        # (BBOX, IM_SIZE, -270, RECT_90),
    ],
)
def test_rotate_bounding_box(
    bbox: BoundingBox,
    im_size: Tuple[int, int],
    angle: int,
    expected_rectangle: BoundingRectangle,
):
    rotated = rotate_bounding_box(bbox, angle, im_size)

    assert rotated == expected_rectangle
    expected_angle_360 = angle % 360
    assert rotated.angle_360 == expected_angle_360


@pytest.mark.parametrize(
    ["angle", "expected_rectangle"],
    [
        (0, RECT),
        (90, RECT_90),
        (180, RECT_180),
        (270, RECT_270),
        (360, RECT),
        (-90, RECT_270),
        (-180, RECT_180),
        (-270, RECT_90),
    ],
)
def test_rotate_bounding_rectangle_axis_aligned(
    angle: int, expected_rectangle: BoundingRectangle
):
    rotated = rotate_bounding_rectangle(RECT, angle, IM_SIZE)

    assert rotated == expected_rectangle
    assert rotated.angle_360 == angle % 360


@pytest.mark.parametrize("orientation", [0, 90, 180, 270])
def test_rotate_bounding_rectangle_preserves_slanted_angle_and_size(orientation: int):
    # Slanted rectangle climbing at +20 deg in a 612x792 TOPLEFT crop.
    slanted = BoundingRectangle(
        r_x0=163.0,
        r_y0=658.0,
        r_x1=380.0,
        r_y1=581.0,
        r_x2=374.0,
        r_y2=563.0,
        r_x3=157.0,
        r_y3=641.0,
        coord_origin=CoordOrigin.TOPLEFT,
    )
    rotated = rotate_bounding_rectangle(slanted, orientation, (612, 792))

    assert rotated.angle_360 == (20 + orientation) % 360
    assert rotated.width == pytest.approx(slanted.width)
    assert rotated.height == pytest.approx(slanted.height)


def test_ocr_box_to_bounding_rectangle_preserves_slanted_rectangle():
    slanted = BoundingRectangle(
        r_x0=163.0,
        r_y0=658.0,
        r_x1=380.0,
        r_y1=581.0,
        r_x2=374.0,
        r_y2=563.0,
        r_x3=157.0,
        r_y3=641.0,
        coord_origin=CoordOrigin.TOPLEFT,
    )
    offset = BoundingBox(
        l=10.0, t=20.0, r=400.0, b=500.0, coord_origin=CoordOrigin.TOPLEFT
    )
    mapped = ocr_box_to_bounding_rectangle(
        slanted,
        original_offset=offset,
        scale=2.0,
        orientation=90,
        im_size=(600, 800),
    )

    assert mapped.coord_origin == CoordOrigin.TOPLEFT
    assert mapped.angle_360 == 110
    assert mapped.width == pytest.approx(slanted.width / 2.0)
    assert mapped.height == pytest.approx(slanted.height / 2.0)
    # Corner r_0=(163, 658) rotated 90 deg in (600, 800) -> (658, 600 - 163) = (658, 437),
    # scaled by 1/2 -> (329, 218.5), shifted by (10, 20) -> (339, 238.5).
    assert (mapped.r_x0, mapped.r_y0) == (pytest.approx(339.0), pytest.approx(238.5))


def test_rotate_bounding_rectangle_rejects_invalid_orientation():
    with pytest.raises(ValueError, match="invalid orientation 45"):
        rotate_bounding_rectangle(RECT, 45, IM_SIZE)
