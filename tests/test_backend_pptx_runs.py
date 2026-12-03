# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest
from docling_core.types.doc import DocItemLabel
from pptx import Presentation
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Inches

from docling.backend.mspowerpoint_backend import MsPowerpointDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter


def get_converter() -> DocumentConverter:
    return DocumentConverter(allowed_formats=[InputFormat.PPTX])


def test_pptx_preserves_run_level_formatting_and_hyperlinks(tmp_path: Path):
    """Each run in a paragraph keeps its own formatting and hyperlink."""

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(0), Inches(0), Inches(4), Inches(1))
    p = box.text_frame.paragraphs[0]

    bold_run = p.add_run()
    bold_run.text = "Bold"
    bold_run.font.bold = True

    plain_run = p.add_run()
    plain_run.text = " plain "

    link_run = p.add_run()
    link_run.text = "link"
    link_run.hyperlink.address = "https://example.com/docs"

    pptx_path = tmp_path / "mixed_runs.pptx"
    prs.save(pptx_path)

    doc = get_converter().convert(pptx_path).document

    texts = [t for t in doc.texts if t.text]
    assert [t.text for t in texts] == ["Bold", " plain ", "link"]

    assert texts[0].formatting is not None
    assert texts[0].formatting.bold is True
    assert texts[0].hyperlink is None

    assert texts[1].formatting is not None
    assert texts[1].formatting.bold is False
    assert texts[1].hyperlink is None

    assert texts[2].formatting is not None
    assert texts[2].formatting.bold is False
    assert texts[2].hyperlink is not None
    assert str(texts[2].hyperlink) == "https://example.com/docs"


@pytest.mark.parametrize("listed", [False, True])
def test_pptx_runs_keep_whitespace_and_trim_only_the_block_edges(
    tmp_path: Path, listed: bool
):
    """Serializers join the runs of a block verbatim, so each run keeps its own spaces.

    A whitespace-only run between two runs is kept. Only the outer edges of the
    block are trimmed, so the exported text has one space on each side of a link.
    """

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(0), Inches(0), Inches(4), Inches(1))
    p = box.text_frame.paragraphs[0]
    if listed:
        p._p.get_or_add_pPr().append(p._p.makeelement(qn("a:buChar"), {"char": "-"}))

    # (text, bold, link); the first and last runs are whitespace-only
    for text, bold, link in [
        (" ", True, None),
        ("  Intro ", False, None),
        ("docs", False, "https://example.com/docs"),
        (" ", False, None),
        ("bold", True, None),
        (" tail  ", False, None),
        (" ", True, None),
    ]:
        run = p.add_run()
        run.text = text
        run.font.bold = bold
        if link:
            run.hyperlink.address = link

    pptx_path = tmp_path / "run_whitespace.pptx"
    prs.save(pptx_path)

    doc = get_converter().convert(pptx_path).document

    texts = [t for t in doc.texts if t.text]
    assert [t.text for t in texts] == ["Intro ", "docs", " ", "bold", " tail"]
    assert doc.export_to_markdown().strip() == (
        ("- " if listed else "")
        + "Intro [docs](https://example.com/docs) **bold** tail"
    )


@pytest.mark.parametrize("malformation", ["dangling", "empty_rid", "no_rid"])
def test_pptx_malformed_run_hyperlink_is_dropped(tmp_path: Path, malformation: str):
    """A run whose hyperlink relationship cannot be resolved keeps its text."""

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(0), Inches(0), Inches(4), Inches(1))
    p = box.text_frame.paragraphs[0]

    broken_run = p.add_run()
    broken_run.text = "broken"
    broken_run.font.bold = True
    broken_run.hyperlink.address = "https://example.com/broken"

    p.add_run().text = " and "

    valid_run = p.add_run()
    valid_run.text = "valid"
    valid_run.hyperlink.address = "https://example.com/valid"

    hlink_click = broken_run._r.rPr.hlinkClick
    if malformation == "dangling":
        slide.part.rels.pop(hlink_click.rId)
    elif malformation == "empty_rid":
        hlink_click.set(qn("r:id"), "")
    else:
        del hlink_click.attrib[qn("r:id")]

    pptx_path = tmp_path / "malformed_hyperlink.pptx"
    prs.save(pptx_path)

    doc = get_converter().convert(pptx_path).document

    texts = [t for t in doc.texts if t.text]
    assert [t.text for t in texts] == ["broken", " and ", "valid"]
    assert texts[0].formatting is not None
    assert texts[0].formatting.bold is True
    assert texts[0].hyperlink is None
    assert texts[1].hyperlink is None
    assert str(texts[2].hyperlink) == "https://example.com/valid"


def test_pptx_paragraph_mark_hyperlink_is_dropped(tmp_path: Path):
    """A link on the paragraph-end mark has no text carrier and is dropped.

    The mark is not visible, so the text item keeps no target. A run-level link
    in the same text box is still kept.
    """

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(0), Inches(0), Inches(6), Inches(1))

    marked = box.text_frame.paragraphs[0]
    marked.add_run().text = "Trial planning"
    end_rPr = marked._p.get_or_add_endParaRPr()
    hlink_click = end_rPr.makeelement(qn("a:hlinkClick"), {})
    hlink_click.set(
        qn("r:id"),
        slide.part.relate_to(
            "https://example.com/mark", RT.HYPERLINK, is_external=True
        ),
    )
    end_rPr.append(hlink_click)

    linked_run = box.text_frame.add_paragraph().add_run()
    linked_run.text = "the docs"
    linked_run.hyperlink.address = "https://example.com/docs"

    pptx_path = tmp_path / "paragraph_mark_link.pptx"
    prs.save(pptx_path)

    # The saved file must keep the mark link, or this test proves nothing.
    saved = Presentation(pptx_path)
    saved_paragraph = saved.slides[0].shapes[0].text_frame.paragraphs[0]._p
    mark = saved_paragraph.find(qn("a:endParaRPr"))
    assert mark is not None
    assert mark.find(qn("a:hlinkClick")) is not None

    doc = get_converter().convert(pptx_path).document

    texts = [t for t in doc.texts if t.text]
    assert [t.text for t in texts] == ["Trial planning", "the docs"]
    assert texts[0].hyperlink is None
    assert str(texts[1].hyperlink) == "https://example.com/docs"
    markdown = doc.export_to_markdown()
    assert "example.com/mark" not in markdown
    assert "[the docs](https://example.com/docs)" in markdown


def test_pptx_title_run_hyperlink_is_kept(tmp_path: Path):
    """A title is one item and keeps a link that all its runs share.

    A title whose runs carry different links keeps its text and no target.
    """

    prs = Presentation()
    linked_slide = prs.slides.add_slide(prs.slide_layouts[5])
    linked_run = linked_slide.shapes.title.text_frame.paragraphs[0].add_run()
    linked_run.text = "Docling"
    linked_run.hyperlink.address = "https://example.com/docling"

    mixed_slide = prs.slides.add_slide(prs.slide_layouts[5])
    mixed_paragraph = mixed_slide.shapes.title.text_frame.paragraphs[0]
    mixed_run = mixed_paragraph.add_run()
    mixed_run.text = "Two "
    mixed_run.hyperlink.address = "https://example.com/part"
    mixed_paragraph.add_run().text = "runs"

    pptx_path = tmp_path / "title_link.pptx"
    prs.save(pptx_path)

    doc = get_converter().convert(pptx_path).document

    titles = [t for t in doc.texts if t.label == DocItemLabel.TITLE]
    assert [t.text for t in titles] == ["Docling", "Two runs"]
    assert str(titles[0].hyperlink) == "https://example.com/docling"
    assert titles[1].hyperlink is None
    markdown = doc.export_to_markdown()
    assert "# [Docling](https://example.com/docling)" in markdown
    assert "# Two runs" in markdown


def test_pptx_run_slide_jump_action_is_not_a_hyperlink(tmp_path: Path):
    """A run that jumps to another slide keeps its text but has no link.

    The relationship target of such an action is a part name (`slide2.xml`),
    which is not something a reader can follow. A run-level link to a URL in the
    same text box is still kept.
    """

    prs = Presentation()
    first = prs.slides.add_slide(prs.slide_layouts[6])
    second = prs.slides.add_slide(prs.slide_layouts[6])
    box = first.shapes.add_textbox(Inches(0), Inches(0), Inches(6), Inches(1))

    jump_run = box.text_frame.paragraphs[0].add_run()
    jump_run.text = "See slide 2"
    rId = first.part.relate_to(second.part, RT.SLIDE)
    rPr = jump_run._r.get_or_add_rPr()
    hlink_click = rPr.makeelement(
        qn("a:hlinkClick"), {"action": "ppaction://hlinksldjump"}
    )
    hlink_click.set(qn("r:id"), rId)
    rPr.append(hlink_click)

    link_run = box.text_frame.add_paragraph().add_run()
    link_run.text = "the docs"
    link_run.hyperlink.address = "https://example.com/docs"

    pptx_path = tmp_path / "run_slide_jump.pptx"
    prs.save(pptx_path)

    doc = get_converter().convert(pptx_path).document

    texts = [t for t in doc.texts if t.text]
    assert [t.text for t in texts] == ["See slide 2", "the docs"]
    assert texts[0].hyperlink is None
    assert str(texts[1].hyperlink) == "https://example.com/docs"
    markdown = doc.export_to_markdown()
    assert "slide2.xml" not in markdown
    assert "[the docs](https://example.com/docs)" in markdown


def test_pptx_paragraph_runs_are_read_once(tmp_path: Path, monkeypatch):
    """Each paragraph is split into runs once, including in whitespace-only shapes."""

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    for text in ["first", "   "]:
        box = slide.shapes.add_textbox(Inches(0), Inches(0), Inches(4), Inches(1))
        box.text_frame.text = text
    pptx_path = tmp_path / "paragraph_runs.pptx"
    prs.save(pptx_path)

    calls: list[str] = []
    iter_runs = MsPowerpointDocumentBackend._iter_paragraph_runs

    def spy(self, paragraph):
        calls.append(paragraph.text)
        return iter_runs(self, paragraph)

    monkeypatch.setattr(MsPowerpointDocumentBackend, "_iter_paragraph_runs", spy)

    get_converter().convert(pptx_path)

    assert sorted(calls) == ["   ", "first"]
