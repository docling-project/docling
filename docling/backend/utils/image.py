# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import math
from io import BytesIO
from typing import TYPE_CHECKING

from PIL import Image, ImageCms

if TYPE_CHECKING:
    from lxml import etree

_PNG_MODES = frozenset({"1", "L", "LA", "I;16", "I;16B", "P", "RGB", "RGBA"})

_SRC_RECT_TAG = "{http://schemas.openxmlformats.org/drawingml/2006/main}srcRect"
# ST_Percentage counts thousandths of a percent: 100000 is the whole picture.
_SRC_RECT_WHOLE = 100_000


def normalize_image_for_png(image: Image.Image) -> Image.Image:
    """Convert unsupported image modes for PNG serialization.

    Keep PNG-compatible images unchanged, including their transparency. Convert
    integer images to PNG's 16-bit range and PA images to RGBA to preserve
    per-pixel alpha. For other unsupported modes,
    use the embedded ICC profile or Pillow's default RGB conversion if the
    profile is absent or unusable.
    Image decoding and default conversion errors are left to the caller.
    """
    if image.mode in _PNG_MODES:
        return image

    if image.mode == "I":
        # Pillow 13 requires an explicit conversion to PNG's 16-bit range.
        return image.convert("I;16")

    if image.mode == "PA":
        return image.convert("RGBA")

    profile = image.info.get("icc_profile")
    if profile:
        try:
            return ImageCms.profileToProfile(
                image,
                ImageCms.ImageCmsProfile(BytesIO(profile)),
                ImageCms.createProfile("sRGB"),
                outputMode="RGB",
            )
        except (ImageCms.PyCMSError, OSError, ValueError):
            # A bad or incompatible profile must not cause a valid image to be lost.
            pass

    return image.convert("RGB")


def _src_rect_fraction(value: str | None) -> float:
    """Return a ``srcRect`` edge offset as a fraction of the picture size.

    Transitional OOXML writes the offset in thousandths of a percent
    (``"25000"``), strict OOXML as a percentage (``"25%"``). A missing or
    unreadable offset counts as no crop. A negative offset moves the edge
    outside the picture and so removes nothing; it also counts as zero.
    """
    if not value:
        return 0.0
    try:
        if value.endswith("%"):
            fraction = float(value[:-1]) / 100
        else:
            fraction = int(value) / _SRC_RECT_WHOLE
    except ValueError:
        return 0.0
    if not math.isfinite(fraction):
        return 0.0
    return max(0.0, fraction)


def crop_to_src_rect(
    image: Image.Image, blip_fill: "etree._Element | None"
) -> Image.Image:
    """Crop a picture as its DrawingML ``blipFill`` declares.

    Word, PowerPoint and Excel keep the whole picture in the package when the
    user crops it, and record the crop in ``a:srcRect`` next to the ``a:blip``.
    Each attribute (``l``, ``t``, ``r``, ``b``) is the part of the picture
    removed from that edge. Without this crop the exported picture shows
    content the author cut away.

    Args:
        image: The decoded picture, as stored in the package.
        blip_fill: The ``blipFill`` element that holds the picture's
            ``a:blip``, or None.

    Returns:
        The visible part of the picture. The image is returned unchanged when
        there is no crop, or when the crop leaves no pixels.
    """
    if blip_fill is None:
        return image
    src_rect = blip_fill.find(_SRC_RECT_TAG)
    if src_rect is None:
        return image
    left, top, right, bottom = (
        _src_rect_fraction(src_rect.get(edge)) for edge in ("l", "t", "r", "b")
    )
    width, height = image.size
    box = (
        round(width * left),
        round(height * top),
        round(width * (1 - right)),
        round(height * (1 - bottom)),
    )
    if box == (0, 0, width, height) or box[0] >= box[2] or box[1] >= box[3]:
        return image
    return image.crop(box)
