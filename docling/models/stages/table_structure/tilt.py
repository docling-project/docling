# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Correct a small tilt of a scanned table before structure prediction.

TableFormer predicts rows as horizontal bands, and each word goes to the band
that it overlaps. On a page that was scanned at a small angle, the right end of
a row is higher or lower than its left end. When this difference is near the row
pitch, the words at the right go to the adjacent row.
"""

import math
from dataclasses import dataclass

import numpy as np
from docling_core.types.doc import BoundingBox
from PIL import Image

# How far a row falls from one side of the table to the other, in text heights.
# The table structure is reliable below this limit, so the page stays as it is.
# An angle alone is not a limit: the same angle moves a wide row further.
MIN_ROW_FALL = 0.4
# A larger angle is not a scan tilt. The orientation step handles sideways pages.
MAX_TILT_DEGREES = 5.0
_STEP_DEGREES = 0.1
# Limits the work on a large table. The estimate needs only a sample of the ink.
_MAX_INK_PIXELS = 200_000
# How much sharper the text lines must be at the angle than without rotation.
_MIN_SHARPNESS_GAIN = 1.1


def estimate_tilt(image: np.ndarray) -> float:
    """Return the angle in degrees by which the text lines of an image fall.

    A positive angle means that the right end of a line is lower than its left
    end. The estimate moves the dark pixels along each candidate angle and adds
    them up per row. The rows are sharpest at the angle of the text lines.

    Returns 0.0 when the image has too little ink, or no angle is clearly better
    than no rotation.
    """
    gray = image.mean(axis=2) if image.ndim == 3 else image.astype(np.float64)
    if gray.size == 0:
        return 0.0
    paper, darkest = np.percentile(gray, 90), float(gray.min())
    if paper - darkest < 50:
        return 0.0
    ys, xs = np.nonzero(gray < (paper + darkest) / 2)
    if len(ys) < 100:
        return 0.0
    if len(ys) > _MAX_INK_PIXELS:
        # A fixed stride through the row-major pixels keeps every text line.
        stride = len(ys) // _MAX_INK_PIXELS + 1
        ys, xs = ys[::stride], xs[::stride]

    centered_x = xs - gray.shape[1] / 2
    pad = math.ceil(gray.shape[1] / 2 * math.tan(math.radians(MAX_TILT_DEGREES))) + 1
    steps = round(MAX_TILT_DEGREES / _STEP_DEGREES)
    n_rows = gray.shape[0] + 2 * pad + 1

    def sharpness(angle: float) -> float:
        rows = np.rint(ys - centered_x * math.tan(math.radians(angle))) + pad
        profile = np.bincount(rows.astype(np.int64), minlength=n_rows)
        return float(np.square(np.diff(profile.astype(np.float64))).sum())

    angles = [step * _STEP_DEGREES for step in range(-steps, steps + 1)]
    scores = [sharpness(angle) for angle in angles]
    best = int(np.argmax(scores))
    if scores[best] < _MIN_SHARPNESS_GAIN * scores[steps]:
        return 0.0
    return angles[best]


@dataclass(frozen=True)
class TiltCorrection:
    """A rotation about a point that makes tilted text lines horizontal."""

    angle: float
    center_x: float
    center_y: float

    def _rotated(self, bbox: BoundingBox, angle: float) -> BoundingBox:
        """Turn the center of a box about the point. The box keeps its size."""
        dx = (bbox.l + bbox.r) / 2 - self.center_x
        dy = (bbox.t + bbox.b) / 2 - self.center_y
        cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        shift_x = dx * cos + dy * sin - dx
        shift_y = dy * cos - dx * sin - dy
        return bbox.model_copy(
            update={
                "l": bbox.l + shift_x,
                "r": bbox.r + shift_x,
                "t": bbox.t + shift_y,
                "b": bbox.b + shift_y,
            }
        )

    def straighten(self, bbox: BoundingBox) -> BoundingBox:
        """Map a box of the tilted page to the straight page."""
        return self._rotated(bbox, self.angle)

    def restore(self, bbox: BoundingBox) -> BoundingBox:
        """Map a box of the straight page back to the tilted page."""
        return self._rotated(bbox, -self.angle)

    def straighten_image(self, image: Image.Image) -> Image.Image:
        """Turn the page image. The size and the scale stay the same."""
        return image.rotate(
            self.angle,
            resample=Image.Resampling.BICUBIC,
            center=(self.center_x, self.center_y),
            fillcolor="white",
        )


def find_tilt_correction(
    page_image: np.ndarray, table_box: list[float], text_height: float
) -> TiltCorrection | None:
    """Return the correction for a table, or None when the rows are level enough.

    Args:
        page_image: The page as an array of rows, columns and channels.
        table_box: Left, top, right and bottom of the table in image pixels.
        text_height: The usual height of a text box of the table in image pixels.
    """
    left, top, right, bottom = table_box
    crop = page_image[
        max(0, round(top)) : max(0, round(bottom)),
        max(0, round(left)) : max(0, round(right)),
    ]
    angle = estimate_tilt(crop)
    row_fall = (right - left) * math.tan(math.radians(abs(angle)))
    if angle == 0 or row_fall < MIN_ROW_FALL * text_height:
        return None
    return TiltCorrection(angle, (left + right) / 2, (top + bottom) / 2)
