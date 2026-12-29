# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest
from docling_core.types.doc import DocItemLabel
from docling_core.types.doc.document import Formatting, Script
from pptx import Presentation
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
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


def _format_runs(doc: DoclingDocument) -> list[tuple[str, Formatting | None]]:
    return [
        (item.text, item.formatting)
        for item in doc.texts
        if item.label != DocItemLabel.PAGE_HEADER
    ]


@pytest.mark.parametrize(
    ("strike", "expected_strike"),
    [
        (None, False),
        ("noStrike", False),
        ("sngStrike", True),
        ("dblStrike", True),
    ],
)
def test_pptx_run_strikethrough(
    tmp_path: Path, strike: str | None, expected_strike: bool
):
    """Run-level OOXML ``strike`` values map to ``Formatting.strikethrough``."""

    prs = Presentation()
    _slide, frame = _text_frame(prs)
    paragraph = frame.paragraphs[0]
    lead = paragraph.add_run()
    lead.text = "keep "
    target = paragraph.add_run()
    target.text = "struck"
    if strike is not None:
        target._r.get_or_add_rPr().set("strike", strike)

    doc = _convert(prs, tmp_path / f"strike_{strike or 'none'}.pptx")

    expected_fmt = Formatting(strikethrough=expected_strike)
    if expected_strike:
        assert _format_runs(doc) == [
            ("keep ", Formatting()),
            ("struck", expected_fmt),
        ]
        assert "~~struck~~" in doc.export_to_markdown()
        assert "<del>struck</del>" in doc.export_to_html()
    else:
        assert _format_runs(doc) == [("keep struck", Formatting())]


@pytest.mark.parametrize(
    ("baseline", "expected_script"),
    [
        (None, Script.BASELINE),
        ("0", Script.BASELINE),
        ("0%", Script.BASELINE),
        ("not-a-number", Script.BASELINE),
        ("NaN", Script.BASELINE),
        ("30000", Script.SUPER),
        ("30%", Script.SUPER),
        ("-25000", Script.SUB),
        ("-25%", Script.SUB),
    ],
)
def test_pptx_run_superscript_and_subscript(
    tmp_path: Path, baseline: str | None, expected_script: Script
):
    """Run-level OOXML ``baseline`` values map to ``Formatting.script``."""

    prs = Presentation()
    _slide, frame = _text_frame(prs)
    paragraph = frame.paragraphs[0]
    h_run = paragraph.add_run()
    h_run.text = "H"
    mid_run = paragraph.add_run()
    mid_run.text = "2"
    if baseline is not None:
        mid_run._r.get_or_add_rPr().set("baseline", baseline)
    o_run = paragraph.add_run()
    o_run.text = "O"

    safe_name = (baseline or "none").replace("%", "pct")
    doc = _convert(prs, tmp_path / f"baseline_{safe_name}.pptx")

    if expected_script is Script.BASELINE:
        assert _format_runs(doc) == [("H2O", Formatting())]
    else:
        assert _format_runs(doc) == [
            ("H", Formatting()),
            ("2", Formatting(script=expected_script)),
            ("O", Formatting()),
        ]
        html = doc.export_to_html()
        tag = "sup" if expected_script is Script.SUPER else "sub"
        assert f"<{tag}>2</{tag}>" in html


def test_pptx_run_does_not_inherit_paragraph_or_layout_defaults(tmp_path: Path):
    """Runs keep explicit formatting defaults instead of inheriting paragraph or layout defaults."""

    prs = Presentation()
    slide, frame = _text_frame(prs)
    layout_lst_style = slide.slide_layout.placeholders[1]._element.txBody.find(
        qn("a:lstStyle")
    )
    if layout_lst_style is not None:
        layout_lst_style.append(
            parse_xml(
                f"<a:lvl1pPr {nsdecls('a')}>"
                '<a:defRPr strike="sngStrike" baseline="30000"/>'
                "</a:lvl1pPr>"
            )
        )

    paragraph = frame.paragraphs[0]
    p_def_rpr = paragraph._p.get_or_add_pPr().get_or_add_defRPr()
    p_def_rpr.set("strike", "dblStrike")
    p_def_rpr.set("baseline", "-25000")

    run = paragraph.add_run()
    run.text = "plain"

    doc = _convert(prs, tmp_path / "defaults_not_inherited.pptx")

    assert _format_runs(doc) == [("plain", Formatting())]
