# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest
from docling_core.types.doc import DocItemLabel, Script
from pptx import Presentation
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Inches

from docling.datamodel.document import DoclingDocument

from .test_backend_pptx import get_converter


def _convert(prs, path: Path) -> DoclingDocument:
    prs.save(path)
    return get_converter().convert(path).document


def _text_frame(prs):
    """Add a text box on a blank slide and return its slide and text frame."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(0), Inches(0), Inches(6), Inches(1))
    return slide, box.text_frame


def _add_runs(paragraph, runs: list[tuple[str, bool, str | None]]) -> None:
    """Add (text, bold, link) runs to a paragraph."""
    for text, bold, link in runs:
        run = paragraph.add_run()
        run.text = text
        run.font.bold = bold
        if link:
            run.hyperlink.address = link


def _add_hlink_click(element, r_id: str, action: str | None = None) -> None:
    """Add the `a:hlinkClick` that a click action stores with its relationship."""
    click = element.makeelement(
        qn("a:hlinkClick"), {"action": action} if action else {}
    )
    click.set(qn("r:id"), r_id)
    element.append(click)


def _runs(doc: DoclingDocument) -> list[tuple[str, bool | None, str | None]]:
    """Return (text, bold, link) of each text item that has text."""
    return [
        (
            item.text,
            None if item.formatting is None else item.formatting.bold,
            None if item.hyperlink is None else str(item.hyperlink),
        )
        for item in doc.texts
        if item.text
    ]


def test_pptx_preserves_run_level_formatting_and_hyperlinks(tmp_path: Path):
    """Each run in a paragraph keeps its own formatting and hyperlink."""

    prs = Presentation()
    _, frame = _text_frame(prs)
    _add_runs(
        frame.paragraphs[0],
        [
            ("Bold", True, None),
            (" plain ", False, None),
            ("link", False, "https://example.com/docs"),
        ],
    )

    doc = _convert(prs, tmp_path / "mixed_runs.pptx")

    assert _runs(doc) == [
        ("Bold", True, None),
        (" plain ", False, None),
        ("link", False, "https://example.com/docs"),
    ]


@pytest.mark.parametrize(
    ("attributes", "strikethrough", "script"),
    [
        ({"strike": "sngStrike"}, True, Script.BASELINE),
        ({"strike": "dblStrike"}, True, Script.BASELINE),
        ({"baseline": "30000"}, False, Script.SUPER),
        ({"baseline": "-25000"}, False, Script.SUB),
        ({"baseline": "30%"}, False, Script.SUPER),
        ({"strike": "sngStrike", "baseline": "30000"}, True, Script.SUPER),
        ({"strike": "noStrike", "baseline": "0"}, False, Script.BASELINE),
        ({"baseline": "invalid"}, False, Script.BASELINE),
    ],
)
def test_pptx_run_strikethrough_and_script(
    tmp_path: Path, attributes: dict[str, str], strikethrough: bool, script: Script
):
    """A run keeps the strikethrough and the script position that it sets itself."""

    prs = Presentation()
    _, frame = _text_frame(prs)
    # The bold run stays separate from the plain one in every case.
    _add_runs(frame.paragraphs[0], [("plain ", False, None), ("styled", True, None)])
    r_pr = frame.paragraphs[0].runs[1]._r.get_or_add_rPr()
    for name, value in attributes.items():
        r_pr.set(name, value)

    doc = _convert(prs, tmp_path / "strike_and_script.pptx")

    formats = {item.text: item.formatting for item in doc.texts if item.text}
    assert list(formats) == ["plain ", "styled"]
    assert not formats["plain "].strikethrough
    assert formats["plain "].script == Script.BASELINE
    assert formats["styled"].strikethrough == strikethrough
    assert formats["styled"].script == script


@pytest.mark.parametrize("listed", [False, True])
def test_pptx_runs_keep_whitespace_and_trim_only_the_block_edges(
    tmp_path: Path, listed: bool
):
    """Serializers join the runs of a block verbatim, so each run keeps its own spaces.

    A whitespace-only run between two runs is kept. Only the outer edges of the
    block are trimmed, so the exported text has one space on each side of a link.
    """

    prs = Presentation()
    _, frame = _text_frame(prs)
    paragraph = frame.paragraphs[0]
    if listed:
        pPr = paragraph._p.get_or_add_pPr()
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "-"}))

    # The first and last runs are whitespace-only.
    _add_runs(
        paragraph,
        [
            (" ", True, None),
            ("  Intro ", False, None),
            ("docs", False, "https://example.com/docs"),
            (" ", False, None),
            ("bold", True, None),
            (" tail  ", False, None),
            (" ", True, None),
        ],
    )

    doc = _convert(prs, tmp_path / "run_whitespace.pptx")

    assert [text for text, _, _ in _runs(doc)] == [
        "Intro ",
        "docs",
        " ",
        "bold",
        " tail",
    ]
    assert doc.export_to_markdown().strip() == (
        ("- " if listed else "")
        + "Intro [docs](https://example.com/docs) **bold** tail"
    )


@pytest.mark.parametrize("malformation", ["dangling", "empty_rid", "no_rid"])
def test_pptx_malformed_run_hyperlink_is_dropped(tmp_path: Path, malformation: str):
    """A run whose hyperlink relationship cannot be resolved keeps its text."""

    prs = Presentation()
    slide, frame = _text_frame(prs)
    paragraph = frame.paragraphs[0]
    _add_runs(
        paragraph,
        [
            ("broken", True, "https://example.com/broken"),
            (" and ", False, None),
            ("valid", False, "https://example.com/valid"),
        ],
    )

    hlink_click = paragraph.runs[0]._r.rPr.hlinkClick
    if malformation == "dangling":
        slide.part.rels.pop(hlink_click.rId)
    elif malformation == "empty_rid":
        hlink_click.set(qn("r:id"), "")
    else:
        del hlink_click.attrib[qn("r:id")]

    doc = _convert(prs, tmp_path / "malformed_hyperlink.pptx")

    assert _runs(doc) == [
        ("broken", True, None),
        (" and ", False, None),
        ("valid", False, "https://example.com/valid"),
    ]


def test_pptx_paragraph_mark_hyperlink_is_dropped(tmp_path: Path):
    """A link on the paragraph-end mark has no text carrier and is dropped.

    The mark is not visible, so the text item keeps no target. A run-level link
    in the same text box is still kept.
    """

    prs = Presentation()
    slide, frame = _text_frame(prs)
    marked = frame.paragraphs[0]
    marked.add_run().text = "Trial planning"
    r_id = slide.part.relate_to(
        "https://example.com/mark", RT.HYPERLINK, is_external=True
    )
    _add_hlink_click(marked._p.get_or_add_endParaRPr(), r_id)
    _add_runs(frame.add_paragraph(), [("the docs", False, "https://example.com/docs")])

    path = tmp_path / "paragraph_mark_link.pptx"
    prs.save(path)

    # The saved file must keep the mark link, or this test proves nothing.
    saved = Presentation(path)
    saved_paragraph = saved.slides[0].shapes[0].text_frame.paragraphs[0]._p
    mark = saved_paragraph.find(qn("a:endParaRPr"))
    assert mark is not None
    assert mark.find(qn("a:hlinkClick")) is not None

    doc = get_converter().convert(path).document

    assert _runs(doc) == [
        ("Trial planning", False, None),
        ("the docs", False, "https://example.com/docs"),
    ]
    markdown = doc.export_to_markdown()
    assert "example.com/mark" not in markdown
    assert "[the docs](https://example.com/docs)" in markdown


@pytest.mark.parametrize(
    ("runs", "text", "link", "heading"),
    [
        (
            [("Docling", False, "https://example.com/docling")],
            "Docling",
            "https://example.com/docling",
            "# [Docling](https://example.com/docling)",
        ),
        (
            [("Two ", False, "https://example.com/part"), ("runs", False, None)],
            "Two runs",
            None,
            "# Two runs",
        ),
    ],
)
def test_pptx_title_run_hyperlink(
    tmp_path: Path,
    runs: list[tuple[str, bool, str | None]],
    text: str,
    link: str | None,
    heading: str,
):
    """A title stays one item, keeps the shared link and no run formatting."""

    prs = Presentation()
    title = prs.slides.add_slide(prs.slide_layouts[5]).shapes.title
    _add_runs(title.text_frame.paragraphs[0], runs)

    doc = _convert(prs, tmp_path / "title_link.pptx")

    assert [item.label for item in doc.texts] == [DocItemLabel.TITLE]
    assert _runs(doc) == [(text, None, link)]
    assert heading in doc.export_to_markdown()


def test_pptx_run_slide_jump_action_is_not_a_hyperlink(tmp_path: Path):
    """A run that jumps to another slide keeps its text but has no link.

    The relationship target of such an action is a part name (`slide2.xml`),
    which is not something a reader can follow. A run-level link to a URL in the
    same text box is still kept.
    """

    prs = Presentation()
    first, frame = _text_frame(prs)
    second = prs.slides.add_slide(prs.slide_layouts[6])
    jump_run = frame.paragraphs[0].add_run()
    jump_run.text = "See slide 2"
    r_id = first.part.relate_to(second.part, RT.SLIDE)
    _add_hlink_click(jump_run._r.get_or_add_rPr(), r_id, "ppaction://hlinksldjump")
    _add_runs(frame.add_paragraph(), [("the docs", False, "https://example.com/docs")])

    doc = _convert(prs, tmp_path / "run_slide_jump.pptx")

    assert _runs(doc) == [
        ("See slide 2", False, None),
        ("the docs", False, "https://example.com/docs"),
    ]
    markdown = doc.export_to_markdown()
    assert "slide2.xml" not in markdown
    assert "[the docs](https://example.com/docs)" in markdown
