# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for pictures cropped in Word and PowerPoint (``a:srcRect``)."""

from io import BytesIO
from pathlib import Path

import pytest
from docx import Document
from docx.shared import Inches
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from pptx.util import Inches as PptxInches

from docling.backend.utils.image import crop_to_src_rect
from docling.document_converter import DocumentConverter

_RED = (220, 0, 0)
_GREEN = (0, 200, 0)
_BLUE = (0, 0, 220)
_YELLOW = (230, 230, 0)

# Keep the top-right quadrant only: remove the left half and the bottom half.
_TOP_RIGHT_CROP = {"l": "50000", "b": "50000"}


def _quadrant_png() -> bytes:
    """Return a 400x200 PNG with a different colour in each quadrant."""
    image = Image.new("RGB", (400, 200))
    image.paste(_RED, (0, 0, 200, 100))
    image.paste(_GREEN, (200, 0, 400, 100))
    image.paste(_BLUE, (0, 100, 200, 200))
    image.paste(_YELLOW, (200, 100, 400, 200))
    png = BytesIO()
    image.save(png, format="PNG")
    return png.getvalue()


def _add_src_rect(blip_fill: etree._Element, crop: dict[str, str]) -> None:
    """Insert an ``a:srcRect`` right after the ``a:blip``, as Office writes it."""
    src_rect = etree.Element(qn("a:srcRect"), crop)
    blip_fill.find(qn("a:blip")).addnext(src_rect)


def _docx_with_cropped_picture(path: Path) -> None:
    document = Document()
    document.add_paragraph("A cropped picture follows.")
    document.add_picture(BytesIO(_quadrant_png()), width=Inches(2))
    _add_src_rect(document.element.body.xpath(".//pic:blipFill")[0], _TOP_RIGHT_CROP)
    document.save(path)


def _pptx_with_cropped_picture(path: Path) -> None:
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    picture = slide.shapes.add_picture(
        BytesIO(_quadrant_png()), PptxInches(1), PptxInches(1), width=PptxInches(2)
    )
    _add_src_rect(picture._element.find(qn("p:blipFill")), _TOP_RIGHT_CROP)
    deck.save(path)


def _pptx_with_cropped_picture_fill(path: Path) -> None:
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, PptxInches(1), PptxInches(1), PptxInches(2), PptxInches(1)
    )
    _, r_id = shape.part.get_or_add_image_part(BytesIO(_quadrant_png()))
    blip_fill = etree.Element(qn("a:blipFill"))
    etree.SubElement(blip_fill, qn("a:blip")).set(qn("r:embed"), r_id)
    etree.SubElement(etree.SubElement(blip_fill, qn("a:stretch")), qn("a:fillRect"))
    _add_src_rect(blip_fill, _TOP_RIGHT_CROP)
    shape._element.spPr.find(qn("a:prstGeom")).addnext(blip_fill)
    deck.save(path)


@pytest.mark.parametrize(
    ("name", "build"),
    [
        ("picture.docx", _docx_with_cropped_picture),
        ("picture.pptx", _pptx_with_cropped_picture),
        ("picture_fill.pptx", _pptx_with_cropped_picture_fill),
    ],
)
def test_cropped_picture_exports_only_the_visible_part(
    tmp_path: Path, name: str, build
) -> None:
    """The exported picture is the cropped area, not the whole stored image."""
    path = tmp_path / name
    build(path)

    doc = DocumentConverter().convert(path).document

    assert len(doc.pictures) == 1
    image = doc.pictures[0].get_image(doc)
    assert image is not None
    image = image.convert("RGB")
    assert image.size == (200, 100)
    assert image.getcolors() == [(200 * 100, _GREEN)]


def _blip_fill(crop: dict[str, str]) -> etree._Element:
    blip_fill = etree.Element(qn("a:blipFill"))
    etree.SubElement(blip_fill, qn("a:blip"))
    _add_src_rect(blip_fill, crop)
    return blip_fill


@pytest.mark.parametrize(
    ("crop", "expected_size"),
    [
        # PowerPoint writes an empty srcRect for pictures that are not cropped.
        ({}, (400, 200)),
        # Strict OOXML writes the offsets as percentages.
        ({"l": "50%", "b": "50%"}, (200, 100)),
        # A negative offset places the picture inside a larger frame: the
        # whole picture stays visible on that side.
        ({"l": "-20000", "t": "-20000", "r": "50000"}, (200, 200)),
        # A crop that removes everything is invalid: keep the picture.
        ({"l": "60000", "r": "60000"}, (400, 200)),
        # Unreadable and infinite offsets are ignored.
        ({"l": "abc", "r": "inf%"}, (400, 200)),
    ],
)
def test_crop_to_src_rect_edge_cases(
    crop: dict[str, str], expected_size: tuple[int, int]
) -> None:
    image = Image.open(BytesIO(_quadrant_png()))

    assert crop_to_src_rect(image, _blip_fill(crop)).size == expected_size


def test_crop_to_src_rect_without_crop() -> None:
    """Pictures without a blipFill or without a srcRect are returned as they are."""
    image = Image.open(BytesIO(_quadrant_png()))
    blip_fill = etree.Element(qn("a:blipFill"))
    etree.SubElement(blip_fill, qn("a:blip"))

    assert crop_to_src_rect(image, None) is image
    assert crop_to_src_rect(image, blip_fill) is image
