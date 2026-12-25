# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from unittest.mock import Mock

import pytest
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
)
from docling_core.types.doc.page import BoundingRectangle, TextCell
from PIL import Image

from docling.datamodel.base_models import Page
from docling.models.stages.vlm_convert.doclang_diagrams import (
    preserve_unverified_displays,
)


@pytest.fixture
def display():
    page = Page(page_no=5, size=Size(width=100, height=100))
    page._backend = Mock()
    page._backend.get_shape_lines.return_value = []
    page._backend.get_connected_shape_bounding_boxes.return_value = []
    page._image_cache = {3: Image.new("RGB", (300, 300))}
    doc = DoclingDocument(name="proof")
    doc.add_page(page_no=1, size=page.size)
    prov = ProvenanceItem(
        page_no=1, bbox=BoundingBox(l=10, t=10, r=80, b=50), charspan=(0, 0)
    )
    return page, doc, prov


def _cells(*rows):
    return [
        TextCell(
            index=i,
            text=text,
            orig=text,
            from_ocr=False,
            rect=BoundingRectangle.from_bounding_box(
                BoundingBox(l=left, t=top, r=right, b=top + 8)
            ),
        )
        for i, (text, left, top, right) in enumerate(rows)
    ]


@pytest.mark.parametrize("parallel", [True, False])
def test_only_missing_diagram_edges_trigger_a_crop(display, parallel):
    page, doc, prov = display
    page._backend.get_visible_text_cells.return_value = _cells(
        ("X", 10, 12, 16), ("Y", 70, 12, 76)
    )
    lines = [BoundingBox(l=20, t=y, r=60, b=y) for y in (16, 44)]
    complete = r"\begin{array}{ccc}X & \longrightarrow & Y \\ "
    if not parallel:
        lines.extend(BoundingBox(l=x, t=22, r=x, b=38) for x in (13, 73))
        complete += r"\Big\downarrow & & \Big\downarrow \\ "
    complete += r"A & \twoheadrightarrow & B\end{array}"
    page._backend.get_shape_lines.return_value = lines
    doc.add_formula(text=complete, prov=prov)
    doc.add_formula(text=r"X\longrightarrow Y", prov=prov)
    doc.add_text(label=DocItemLabel.TEXT, text="Conclusion")

    preserve_unverified_displays(page, doc, max_pixels=40000)

    assert [item.text for item in doc.texts] == [complete, "Conclusion"]
    (picture,) = doc.pictures
    assert doc.body.children[1] == picture.get_ref()
    assert picture.prov == [
        ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=8, t=8, r=82, b=52), charspan=(0, 0)
        )
    ]
    assert picture.image.dpi == 216
    assert picture.image.pil_image.size == (222, 132)
    assert doc.validate_tree(doc.body)


@pytest.mark.parametrize("first,expected", [("f(x) = a", 1), ("Given x = a", 0)])
def test_only_aligned_derivations_replace_prose(display, first, expected):
    page, doc, prov = display
    page._backend.get_visible_text_cells.return_value = _cells(
        (first, 10, 10, 64),
        ("= b", 30, 25, 48),
        ("by definition", 52, 25, 86),
        ("= c", 30, 40, 56),
        ("Next paragraph", 10, 54, 80),
    )
    text = doc.add_text(label=DocItemLabel.TEXT, text="", prov=prov)
    group = doc.add_inline_group(parent=text)
    doc.add_formula(text=first, parent=group)

    preserve_unverified_displays(page, doc, max_pixels=40000)

    assert len(doc.pictures) == expected
    if expected:
        assert doc.pictures[0].prov[0].bbox.as_tuple() == (8, 8, 88, 52)
        assert doc.groups == doc.texts == []
    else:
        assert doc.export_to_markdown() == f"${first}$"
    assert doc.validate_tree(doc.body)


@pytest.mark.parametrize(
    "steps,expected",
    [
        (r"a&=b\\&=d", 1),
        (r"a&=b\\&=c\text{bythelemma}\\&=d", 1),
        (r"a&=b\\&=c\text{by the lemma}\\&=d", 0),
    ],
)
def test_derivation_checks_rows_and_justifications(display, steps, expected):
    page, doc, prov = display
    page._backend.get_visible_text_cells.return_value = _cells(
        ("a = b", 10, 10, 45), ("= c by the lemma", 30, 25, 80), ("= d", 30, 40, 45)
    )
    formula = doc.add_formula(
        text=r"\begin{aligned}" + steps + r"\end{aligned}", prov=prov
    )

    preserve_unverified_displays(page, doc, max_pixels=40000)

    assert len(doc.pictures) == expected
    assert doc.texts == ([] if expected else [formula])


@pytest.mark.parametrize("inline", [False, True])
def test_case_spacing_requires_pdf_words_and_keeps_math_editable(display, inline):
    page, doc, prov = display
    page._backend.get_visible_text_cells.return_value = _cells(
        ("x if p for some q", 10, 10, 80), ("y if r", 10, 35, 72)
    )
    original = r"\begin{cases}x&\text{if}p\text{forsome}q\\y&\text{if}\ r\text{onlyif}s\end{cases}"
    if inline:
        item = doc.add_list_item(text="", prov=prov, parent=doc.add_list_group())
        formula = doc.add_formula(
            text=original, parent=doc.add_inline_group(parent=item)
        )
    else:
        formula = doc.add_formula(text=original, prov=prov)

    preserve_unverified_displays(page, doc, max_pixels=40000)

    expected = r"\begin{cases}x&\text{if}\ p\ \text{for some}\ q\\y&\text{if}\ r\text{onlyif}s\end{cases}"
    assert formula.text == formula.orig == expected
    assert prov.charspan == (0, 0 if inline else len(expected))
    assert doc.pictures == []


def test_unexplained_diagonal_keeps_the_source_drawing(display):
    page, doc, prov = display
    page._backend.get_visible_text_cells.return_value = _cells(
        ("A", 11, 10, 19), ("B", 64, 36, 77)
    )
    page._backend.get_connected_shape_bounding_boxes.return_value = [
        BoundingBox(l=22, r=65, t=19, b=39)
    ]
    doc.add_formula(text=r"A\longrightarrow B", prov=prov)
    preserve_unverified_displays(page, doc, max_pixels=40000)
    assert doc.texts == []
    assert len(doc.pictures) == 1


def test_complete_plain_derivation_stays_searchable(display):
    page, doc, prov = display
    page._backend.get_visible_text_cells.return_value = _cells(
        ("f(x) = a", 10, 10, 64), ("= c", 30, 40, 56), ("= b", 30, 25, 48)
    )
    item = doc.add_text(label=DocItemLabel.TEXT, text="f(x) = a\n= b\n= c", prov=prov)
    preserve_unverified_displays(page, doc, max_pixels=40000)
    assert doc.texts == [item]
    assert doc.pictures == []


def test_pixel_limit_applies_before_rendering(display):
    page, doc, prov = display
    page._image_cache.clear()
    page._backend.get_visible_text_cells.return_value = _cells(
        ("x = a", 10, 10, 62), ("= b", 30, 25, 48), ("= c", 30, 40, 56)
    )
    formula = doc.add_formula(text="x=a", prov=prov)

    with pytest.raises(ValueError, match="exceeds the limit"):
        preserve_unverified_displays(page, doc, max_pixels=222 * 132 - 1)

    page._backend.get_page_image.assert_not_called()
    assert doc.texts == [formula]
