# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for the runs, links and formatting of PowerPoint speaker notes."""

from pathlib import Path

from docling_core.types.doc import ContentLayer, DoclingDocument, GroupLabel
from pptx import Presentation
from pydantic import AnyUrl

from .test_backend_pptx import get_converter


def _convert_notes(tmp_path: Path, build) -> tuple[DoclingDocument, list]:
    """Save a one-slide deck whose notes `build` fills, and convert it.

    Returns:
        The document and its items in the notes layer, in document order.
    """
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    build(slide.notes_slide.notes_text_frame)
    pptx_path = tmp_path / "notes.pptx"
    prs.save(pptx_path)

    doc = get_converter().convert(pptx_path).document
    notes = [item for item in doc.texts if item.content_layer == ContentLayer.NOTES]
    return doc, notes


def test_pptx_notes_keep_a_link_on_part_of_a_paragraph(tmp_path: Path):
    """A link on one run of a notes paragraph is kept, in an inline group."""

    def build(text_frame):
        paragraph = text_frame.paragraphs[0]
        paragraph.add_run().text = "See the "
        link = paragraph.add_run()
        link.text = "Reference Guide"
        link.hyperlink.address = "https://example.com/reference-guide"

    doc, notes = _convert_notes(tmp_path, build)

    assert [(item.text, item.hyperlink) for item in notes] == [
        ("See the ", None),
        ("Reference Guide", AnyUrl("https://example.com/reference-guide")),
    ]
    group = notes[0].parent.resolve(doc)
    assert group.label == GroupLabel.INLINE
    assert group.content_layer == ContentLayer.NOTES
    assert notes[1].parent == notes[0].parent


def test_pptx_notes_keep_the_link_of_a_fully_linked_paragraph(tmp_path: Path):
    """A notes paragraph with one linked run gives one item with the link."""

    def build(text_frame):
        link = text_frame.paragraphs[0].add_run()
        link.text = "Reference Guide"
        link.hyperlink.address = "https://example.com/reference-guide"

    _, notes = _convert_notes(tmp_path, build)

    assert [(item.text, item.hyperlink) for item in notes] == [
        ("Reference Guide", AnyUrl("https://example.com/reference-guide"))
    ]


def test_pptx_notes_keep_run_formatting(tmp_path: Path):
    """Bold and italic runs in notes keep their formatting."""

    def build(text_frame):
        paragraph = text_frame.paragraphs[0]
        bold = paragraph.add_run()
        bold.text = "Important:"
        bold.font.bold = True
        paragraph.add_run().text = " check the "
        italic = paragraph.add_run()
        italic.text = "appendix"
        italic.font.italic = True

    _, notes = _convert_notes(tmp_path, build)

    assert [
        (item.text, item.formatting.bold, item.formatting.italic) for item in notes
    ] == [
        ("Important:", True, False),
        (" check the ", False, False),
        ("appendix", False, True),
    ]


def test_pptx_plain_notes_give_one_item_per_paragraph(tmp_path: Path):
    """Plain notes give one text item per non-empty paragraph, under the slide."""

    def build(text_frame):
        text_frame.text = "First line of notes.\n\nSecond line of notes."

    doc, notes = _convert_notes(tmp_path, build)

    assert [(item.text, item.hyperlink) for item in notes] == [
        ("First line of notes.", None),
        ("Second line of notes.", None),
    ]
    assert all(item.parent.resolve(doc).label == GroupLabel.CHAPTER for item in notes)
