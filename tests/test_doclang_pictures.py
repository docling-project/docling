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
    TableData,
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


@pytest.mark.parametrize("top,expected", [(16, (8, 14, 92, 82)), (4, (10, 20, 90, 80))])
def test_picture_finishes_a_clipped_stroke_without_a_layout_match(top, expected):
    doc = DoclingDocument(name="lines")
    doc.add_page(page_no=1, size=Size(width=100, height=100))
    picture = doc.add_picture(
        image=ImageRef.from_pil(Image.new("RGB", (80, 60)), dpi=72),
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=10, t=20, r=90, b=80), charspan=(0, 0)
        ),
    )
    page = Page(page_no=1, size=doc.pages[1].size)
    page._backend = Mock()
    page._backend.get_visible_text_cells.return_value = []
    page._backend.get_connected_shape_bounding_boxes.return_value = [
        BoundingBox(l=30, t=top, r=65, b=47)
    ]
    page._image_cache = {3: Image.new("RGB", (300, 300))}
    reconcile_doclang_pictures(page, doc, LayoutPrediction())
    assert picture.prov[0].bbox.as_tuple() == expected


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


@pytest.fixture
def panel_row():
    doc = DoclingDocument(name="panels")
    size = Size(width=100, height=100)
    doc.add_page(page_no=1, size=size)
    page = Page(page_no=1, size=size)
    page._backend = Mock()
    page._image_cache = {3: Image.new("RGB", (300, 300), "white")}
    page._backend.get_connected_shape_bounding_boxes.return_value = [
        BoundingBox(l=15, t=15, r=35, b=40),
        BoundingBox(l=65, t=15, r=85, b=40),
        BoundingBox(l=30, t=66, r=33, b=69),
    ]
    labels = [
        ("(a) Left", BoundingBox(l=10, t=50, r=40, b=58)),
        ("(b) Right", BoundingBox(l=60, t=50, r=90, b=58)),
        ("Legend", BoundingBox(l=35, t=64, r=70, b=71)),
        ("Figure 1: Both panels.", BoundingBox(l=10, t=80, r=90, b=88)),
    ]
    page._backend.get_visible_text_cells.return_value = [
        TextCell(
            index=i,
            text=text,
            orig=text,
            from_ocr=False,
            rect=BoundingRectangle.from_bounding_box(box),
        )
        for i, (text, box) in enumerate(labels)
    ]
    return doc, page, labels


def test_panel_row_keeps_legend_and_subcaptions_inside_shared_picture(panel_row):
    doc, page, labels = panel_row
    for i, left in enumerate((10, 60)):
        text, box = labels[i]
        caption = doc.add_text(
            label=DocItemLabel.CAPTION,
            text=text,
            prov=ProvenanceItem(page_no=1, bbox=box, charspan=(0, len(text))),
        )
        panel = doc.add_picture(
            caption=caption,
            image=ImageRef.from_pil(Image.new("RGB", (30, 35)), dpi=72),
            prov=ProvenanceItem(
                page_no=1,
                bbox=BoundingBox(l=left, t=10, r=left + 30, b=45),
                charspan=(0, 0),
            ),
        )
        doc.add_text(label=DocItemLabel.TEXT, text=str(i), parent=panel)
    for text, box in labels[2:]:
        doc.add_text(
            label=DocItemLabel.TEXT,
            text=text,
            prov=ProvenanceItem(page_no=1, bbox=box, charspan=(0, len(text))),
        )

    reconcile_doclang_pictures(page, doc, LayoutPrediction())

    assert doc.validate_tree(root=doc.body)
    assert len(doc.pictures) == 1
    picture = doc.pictures[0]
    assert picture.prov[0].bbox.as_tuple() == (8, 8, 92, 73)
    assert picture.image.pil_image.size == (252, 195)
    assert picture.captions == []
    assert [ref.resolve(doc).text for ref in picture.children] == [
        "0",
        "1",
        "(a) Left",
        "(b) Right",
        "Legend",
    ]
    assert doc.export_to_markdown() == "<!-- image -->\n\nFigure 1: Both panels."


@pytest.mark.parametrize(
    "columns,shapes,replace", [(1, True, True), (2, True, False), (1, False, False)]
)
def test_recover_misclassified_panel_table_only_with_missing_columns_and_drawings(
    panel_row, columns, shapes, replace
):
    doc, page, labels = panel_row
    if not shapes:
        page._backend.get_connected_shape_bounding_boxes.return_value = []
    table = doc.add_table(
        data=TableData(num_rows=2, num_cols=columns),
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=10, t=10, r=90, b=58), charspan=(0, 0)
        ),
    )
    text, box = labels[-1]
    caption = doc.add_text(
        label=DocItemLabel.CAPTION,
        text=text,
        prov=ProvenanceItem(page_no=1, bbox=box, charspan=(0, len(text))),
    )
    table.captions.append(caption.get_ref())

    reconcile_doclang_pictures(page, doc, LayoutPrediction())

    assert doc.validate_tree(root=doc.body)
    if replace:
        assert doc.tables == []
        assert len(doc.pictures) == 1
        assert doc.pictures[0].captions == [caption.get_ref()]
        assert doc.pictures[0].prov[0].bbox.as_tuple() == (8, 8, 92, 73)
    else:
        assert doc.tables == [table]
        assert doc.pictures == []


def test_panel_row_checks_combined_crop_before_rendering(panel_row):
    doc, page, _ = panel_row
    doc.add_picture(
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=10, t=10, r=90, b=58), charspan=(0, 0)
        )
    )
    page._image_cache.clear()

    with pytest.raises(ValueError, match="252x195 pixels exceeds"):
        reconcile_doclang_pictures(page, doc, LayoutPrediction(), max_pixels=1000)

    page._backend.get_page_image.assert_not_called()


@pytest.mark.parametrize("overlap", [None, "shape", "bitmap"])
def test_figure_excludes_prior_prose_only_from_an_empty_corner(overlap):
    doc = DoclingDocument(name="uneven panels")
    doc.add_page(page_no=1, size=Size(width=100, height=100))
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="Paragraph ends here.",
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=5, t=2, r=95, b=30), charspan=(0, 20)
        ),
    )
    picture = doc.add_picture(
        image=ImageRef.from_pil(Image.new("RGB", (65, 60)), dpi=72),
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=25, t=20, r=90, b=80), charspan=(0, 0)
        ),
    )
    page = Page(page_no=1, size=doc.pages[1].size)
    page._backend = Mock()
    page._image_cache = {3: Image.new("RGB", (300, 300), "black")}
    page._backend.get_connected_shape_bounding_boxes.return_value = [
        BoundingBox(l=60, t=22, r=87, b=70)
    ]
    corner = BoundingBox(l=30, t=22, r=36, b=28)
    if overlap == "shape":
        page._backend.get_connected_shape_bounding_boxes.return_value.append(corner)
    page._backend.get_bitmap_rects.return_value = (
        [corner] if overlap == "bitmap" else []
    )
    page._backend.get_visible_text_cells.return_value = [
        TextCell(
            index=0,
            text="ends here.",
            orig="ends here.",
            from_ocr=False,
            rect=BoundingRectangle.from_bounding_box(
                BoundingBox(l=5, t=20, r=40, b=30)
            ),
        )
    ]

    reconcile_doclang_pictures(page, doc, LayoutPrediction())

    assert picture.image.pil_image.getpixel((20, 20)) == (
        (0, 0, 0) if overlap else (255, 255, 255)
    )
    assert picture.image.pil_image.getpixel((50, 20)) == (0, 0, 0)
    assert picture.image.pil_image.getpixel((20, 40)) == (0, 0, 0)


def test_label_expansion_stops_at_shared_panel_boundary():
    doc = DoclingDocument(name="adjacent panels")
    doc.add_page(page_no=1, size=Size(width=100, height=100))
    for top in (10, 50):
        doc.add_picture(
            image=ImageRef.from_pil(Image.new("RGB", (60, 40)), dpi=72),
            prov=ProvenanceItem(
                page_no=1,
                bbox=BoundingBox(l=20, t=top, r=80, b=top + 40),
                charspan=(0, 0),
            ),
        )
    page = Page(page_no=1, size=doc.pages[1].size)
    page._backend = Mock()
    page._image_cache = {3: Image.new("RGB", (300, 300), "white")}
    page._backend.get_connected_shape_bounding_boxes.return_value = []
    page._backend.get_visible_text_cells.return_value = [
        TextCell(
            index=i,
            text=text,
            orig=text,
            from_ocr=False,
            rect=BoundingRectangle.from_bounding_box(box),
        )
        for i, (text, box) in enumerate(
            [
                ("(a) First", BoundingBox(l=18, t=42, r=45, b=50)),
                ("(b) Second", BoundingBox(l=55, t=80, r=83, b=87)),
            ]
        )
    ]

    reconcile_doclang_pictures(page, doc, LayoutPrediction())

    assert [p.prov[0].bbox.as_tuple() for p in doc.pictures] == [
        (16, 8, 82, 50),
        (18, 50, 85, 92),
    ]
