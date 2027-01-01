# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for picture images in per-page VLM finalization.

Text responses (e.g. Markdown) have no positions, so ``_convert_text_page``
gives every item a zero-size box. With ``generate_picture_images`` on,
finalization must keep such a picture without an image instead of failing
on the empty crop.

Related: https://github.com/docling-project/docling/issues/6393
"""

from unittest.mock import MagicMock

import pytest
from docling_core.types.doc import DoclingDocument, ProvenanceItem
from docling_core.types.doc.base import BoundingBox, Size
from PIL import Image as PILImage

from docling.datamodel.base_models import Page
from docling.pipeline.vlm_pipeline import VlmPipeline

pytestmark = pytest.mark.ml_vlm


@pytest.fixture
def pipeline() -> VlmPipeline:
    """VlmPipeline instance without running __init__ (no model download)."""
    pipe = VlmPipeline.__new__(VlmPipeline)
    pipe.force_backend_text = False
    pipe.pipeline_options = MagicMock()
    pipe.pipeline_options.images_scale = 1.0
    pipe.pipeline_options.generate_page_images = False
    pipe.pipeline_options.generate_picture_images = True
    return pipe


def _make_page() -> Page:
    page = Page(page_no=1)
    page.size = Size(width=100, height=100)
    page._image_cache = {1.0: PILImage.new("RGB", (100, 100), "white")}
    return page


def test_zero_size_picture_box_keeps_picture_without_image(
    pipeline: VlmPipeline,
) -> None:
    document = DoclingDocument(name="page")
    picture = document.add_picture(
        prov=ProvenanceItem(
            page_no=1,
            bbox=BoundingBox(t=0.0, b=0.0, l=0.0, r=0.0),
            charspan=(0, 0),
        )
    )

    pipeline._finalize_page_output(document, _make_page())

    assert picture.image is None


def test_positioned_picture_still_gets_cropped_image(
    pipeline: VlmPipeline,
) -> None:
    document = DoclingDocument(name="page")
    picture = document.add_picture(
        prov=ProvenanceItem(
            page_no=1,
            bbox=BoundingBox(t=20.0, b=80.0, l=10.0, r=60.0),
            charspan=(0, 0),
        )
    )

    pipeline._finalize_page_output(document, _make_page())

    assert picture.image is not None
    assert picture.image.size == Size(width=50.0, height=60.0)
