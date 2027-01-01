# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from unittest.mock import Mock

import pytest
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ImageRef,
    ProvenanceItem,
    Size,
)
from docling_core.types.doc.page import BoundingRectangle, TextCell
from PIL import Image

from docling.datamodel.base_models import Cluster, LayoutPrediction, Page
from docling.models.stages.vlm_convert.doclang_pictures import (
    reconcile_doclang_pictures,
)


@pytest.mark.parametrize("inside,bottom", [(True, 56), (False, 44)])
def test_panel_edge_preserves_complete_label(inside, bottom):
    doc = DoclingDocument(name="panels")
    size = Size(width=100, height=100)
    doc.add_page(page_no=1, size=size)
    picture = doc.add_picture(
        image=ImageRef.from_pil(Image.new("RGB", (90, 45)), dpi=72),
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=5, t=5, r=95, b=50), charspan=(0, 0)
        ),
    )
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="(b) Panel",
        parent=picture if inside else None,
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=20, t=45, r=80, b=55), charspan=(0, 9)
        ),
    )
    page = Page(page_no=1, size=size)
    page._backend = Mock()
    page._image_cache = {3.0: Image.new("RGB", (300, 300))}

    page._backend.get_connected_shape_bounding_boxes.return_value = []
    page._backend.get_visible_text_cells.return_value = []

    reconcile_doclang_pictures(page, doc, LayoutPrediction())

    assert picture.prov[0].bbox.as_tuple() == (5, 5, 95, bottom)
    assert picture.image.pil_image.size == (270, 3 * (bottom - 5))


@pytest.mark.parametrize("uncovered", [True, False])
def test_doclang_picture_expands_only_with_uncovered_vector_evidence(
    monkeypatch, uncovered
):
    doc = DoclingDocument(name="example")
    doc.add_page(page_no=1, size=Size(width=100, height=100))
    old_box = BoundingBox(l=10, t=10, r=45, b=50)
    image = ImageRef.from_pil(Image.new("RGB", (10, 10)), dpi=144)
    picture = doc.add_picture(
        image=image, prov=ProvenanceItem(page_no=1, bbox=old_box, charspan=(0, 0))
    )
    page = Page(page_no=1, size=Size(width=100, height=100))
    page._backend = Mock()
    page._backend.get_visible_text_cells.return_value = []
    page._backend.get_connected_shape_bounding_boxes.return_value = [
        BoundingBox(l=55, t=15, r=85, b=40)
        if uncovered
        else BoundingBox(l=15, t=15, r=35, b=40)
    ]
    monkeypatch.setattr(
        Page, "get_image", lambda *args, **kwargs: Image.new("RGB", (100, 100))
    )
    prediction = LayoutPrediction(
        clusters=[
            Cluster(
                id=1,
                label=DocItemLabel.PICTURE,
                confidence=0.98,
                bbox=BoundingBox(l=10, t=10, r=90, b=50),
            )
        ]
    )

    reconcile_doclang_pictures(page, doc, prediction)

    assert len(doc.pictures) == 1
    assert picture.prov[0].bbox == (
        BoundingBox(l=8, t=8, r=92, b=52) if uncovered else old_box
    )
    assert picture.image.dpi == (216 if uncovered else 144)


def test_doclang_picture_splits_vertical_panels_and_preserves_shared_caption(
    monkeypatch,
):
    doc = DoclingDocument(name="example")
    doc.add_page(page_no=1, size=Size(width=100, height=200))
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Figure 1: Two panels.")
    pic = doc.add_picture(
        image=ImageRef.from_pil(Image.new("RGB", (10, 10)), dpi=144),
        caption=caption,
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=10, t=10, r=90, b=160), charspan=(0, 0)
        ),
    )
    page = Page(page_no=1, size=Size(width=100, height=200))
    page._backend = Mock()
    page._backend.get_connected_shape_bounding_boxes.return_value = [
        BoundingBox(l=20, t=20, r=80, b=60),
        BoundingBox(l=20, t=90, r=80, b=140),
    ]
    page._backend.get_visible_text_cells.return_value = [
        TextCell(
            index=index,
            text=text,
            orig=text,
            from_ocr=False,
            rect=BoundingRectangle.from_bounding_box(box),
        )
        for index, (text, box) in enumerate(
            [
                ("(a) First", BoundingBox(l=40, t=65, r=70, b=75)),
                ("(b) Second", BoundingBox(l=30, t=145, r=70, b=155)),
            ]
        )
    ]
    monkeypatch.setattr(
        Page, "get_image", lambda *args, **kwargs: Image.new("RGB", (100, 100))
    )

    reconcile_doclang_pictures(page, doc, LayoutPrediction())

    assert len(doc.pictures) == 2
    assert [p.prov[0].bbox.as_tuple() for p in doc.pictures] == [
        (10, 10, 90, 75),
        (10, 75, 90, 160),
    ]
    assert not pic.captions
    assert [ref.resolve(doc).text for ref in doc.pictures[1].captions] == [
        "Figure 1: Two panels."
    ]
