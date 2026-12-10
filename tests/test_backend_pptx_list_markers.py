# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for the markers of auto-numbered PowerPoint list items."""

from pathlib import Path

import pytest
from docling_core.types.doc import ListItem
from pptx import Presentation
from pptx.oxml.ns import qn
from pptx.util import Inches

from .test_backend_pptx import get_converter


def _save_numbered_deck(
    pptx_path: Path, lists: list[tuple[dict[str, str], list[str]]]
) -> None:
    """Save one slide with a text box per list, numbered with ``a:buAutoNum``."""
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    for top, (attrs, texts) in enumerate(lists, start=1):
        box = slide.shapes.add_textbox(Inches(1), Inches(top), Inches(4), Inches(1))
        box.text_frame.text = texts[0]
        for text in texts[1:]:
            box.text_frame.add_paragraph().text = text
        for paragraph in box.text_frame.paragraphs:
            paragraph._p.get_or_add_pPr().append(
                paragraph._p.makeelement(qn("a:buAutoNum"), attrs)
            )
    prs.save(pptx_path)


def test_pptx_numbered_list_marker_follows_auto_number_type(tmp_path: Path):
    """A numbered item gets the marker of its ``a:buAutoNum/@type`` scheme.

    PowerPoint shows these lists as "a. b. c.", "I. II." or "(C) (D)", but every
    item used to get a decimal number and a period. Arabic schemes such as
    ``arabicParenR`` keep the decimal marker, as numbered DOCX lists do.
    """
    pptx_path = tmp_path / "auto_number_types.pptx"
    _save_numbered_deck(
        pptx_path,
        [
            ({"type": "alphaLcPeriod"}, ["Plan", "Build", "Test"]),
            ({"type": "romanUcPeriod"}, ["Scope", "Risks", "Costs", "Staff"]),
            ({"type": "arabicParenR"}, ["Draft", "Review"]),
            ({"type": "alphaUcParenBoth", "startAt": "3"}, ["Annex", "Index"]),
        ],
    )

    doc = get_converter().convert(pptx_path).document

    assert [
        (item.marker, item.text) for item in doc.texts if isinstance(item, ListItem)
    ] == [
        ("a.", "Plan"),
        ("b.", "Build"),
        ("c.", "Test"),
        ("I.", "Scope"),
        ("II.", "Risks"),
        ("III.", "Costs"),
        ("IV.", "Staff"),
        ("1.", "Draft"),
        ("2.", "Review"),
        ("(C)", "Annex"),
        ("(D)", "Index"),
    ]
    assert doc.export_to_markdown() == (
        "- a. Plan\n- b. Build\n- c. Test\n\n"
        "- I. Scope\n- II. Risks\n- III. Costs\n- IV. Staff\n\n"
        "1. Draft\n2. Review\n\n"
        "- (C) Annex\n- (D) Index"
    )


@pytest.mark.parametrize("start_at", ["0", "32768", "2000000000"])
def test_pptx_numbered_list_ignores_out_of_range_start_at(
    tmp_path: Path, start_at: str
):
    """A ``startAt`` outside 1 to 32767 is invalid, so the list starts at 1.

    Used as is, 2000000000 would build letter markers of about 77 million
    characters.
    """
    pptx_path = tmp_path / "out_of_range_start_at.pptx"
    _save_numbered_deck(
        pptx_path,
        [({"type": "alphaLcPeriod", "startAt": start_at}, ["Plan", "Build"])],
    )

    doc = get_converter().convert(pptx_path).document

    assert [
        (item.marker, item.text) for item in doc.texts if isinstance(item, ListItem)
    ] == [("a.", "Plan"), ("b.", "Build")]


def test_pptx_numbered_list_skips_empty_paragraphs(tmp_path: Path):
    """An empty paragraph in a numbered list gets no number and is not counted.

    PowerPoint shows "1. Plan", a blank line, "2. Build" and "3. Ship" for this
    list. The empty paragraph used to become an empty item "2.", so the items
    after it were numbered one too high.
    """
    pptx_path = tmp_path / "empty_paragraph.pptx"
    _save_numbered_deck(
        pptx_path, [({"type": "arabicPeriod"}, ["Plan", "", "Build", "Ship"])]
    )

    doc = get_converter().convert(pptx_path).document

    assert [
        (item.marker, item.text) for item in doc.texts if isinstance(item, ListItem)
    ] == [("1.", "Plan"), ("2.", "Build"), ("3.", "Ship")]
    assert doc.export_to_markdown() == "1. Plan\n2. Build\n3. Ship"


def test_pptx_numbered_list_marker_follows_layout_auto_number_type(tmp_path: Path):
    """A scheme that the slide layout sets applies like one on the paragraph."""
    prs = Presentation()
    layout = prs.slide_layouts[1]
    layout_style = layout.placeholders[1]._element.find(".//" + qn("a:lstStyle"))
    assert layout_style is not None
    level = layout_style.makeelement(qn("a:lvl1pPr"))
    level.append(level.makeelement(qn("a:buAutoNum"), {"type": "romanLcParenR"}))
    layout_style.append(level)
    slide = prs.slides.add_slide(layout)
    slide.shapes.title.text = "Steps"
    body = slide.placeholders[1].text_frame
    body.text = "Prepare"
    body.add_paragraph().text = "Ship"
    pptx_path = tmp_path / "layout_auto_number.pptx"
    prs.save(pptx_path)

    doc = get_converter().convert(pptx_path).document

    assert doc.export_to_markdown() == "# Steps\n\n- i) Prepare\n- ii) Ship"


def test_pptx_list_groups_follow_marker_changes(tmp_path: Path) -> None:
    """Marker changes split lists at their own level and reset numbering."""
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    frame = slide.shapes.add_textbox(
        Inches(1), Inches(1), Inches(4), Inches(4)
    ).text_frame
    paragraphs = [
        ("First", 0, "buAutoNum", {"type": "arabicPeriod"}),
        ("Nested bullet", 1, "buChar", {"char": "•"}),
        ("Nested one", 1, "buAutoNum", {"type": "arabicPeriod"}),
        ("Nested two", 1, "buAutoNum", {"type": "arabicPeriod"}),
        ("Reminder", 0, "buChar", {"char": "•"}),
        ("Note", 0, "buChar", {"char": "\u2013"}),
        ("Restart", 0, "buAutoNum", {"type": "arabicPeriod"}),
        ("Deep bullet", 2, "buChar", {"char": "•"}),
        ("Continue", 0, "buAutoNum", {"type": "arabicPeriod"}),
        ("Appendix", 0, "buAutoNum", {"type": "alphaLcPeriod", "startAt": "3"}),
        ("Index", 0, "buAutoNum", {"type": "alphaLcPeriod"}),
    ]
    for i, (text, level, tag, attrs) in enumerate(paragraphs):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.text = text
        paragraph.level = level
        p_pr = paragraph._p.get_or_add_pPr()
        p_pr.append(p_pr.makeelement(qn(f"a:{tag}"), attrs))
    pptx_path = tmp_path / "mixed_list_markers.pptx"
    prs.save(pptx_path)

    doc = get_converter().convert(pptx_path).document

    assert doc.export_to_markdown() == (
        "1. First\n"
        "    - Nested bullet\n"
        "    1. Nested one\n"
        "    2. Nested two\n\n"
        "- Reminder\n"
        "- Note\n\n"
        "1. Restart\n"
        "    - Deep bullet\n"
        "2. Continue\n\n"
        "- c. Appendix\n"
        "- d. Index"
    )
    items = {item.text: item for item in doc.texts if isinstance(item, ListItem)}
    nested_bullets = items["Nested bullet"].parent.resolve(doc)
    nested_numbers = items["Nested one"].parent.resolve(doc)
    assert nested_bullets.self_ref != nested_numbers.self_ref
    assert nested_bullets.parent == nested_numbers.parent == items["First"].get_ref()
    assert items["Reminder"].parent == items["Note"].parent
