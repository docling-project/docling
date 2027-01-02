# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for the counters behind Word heading numbers.

Word keeps one counter for each numbering instance (``w:numId``) and level
(``w:ilvl``), not one for each heading level (ECMA-376 Part 1, 17.9). Headings
and list paragraphs of the same instance move the same counters.

Each test builds a small Word file with python-docx and expects the numbers
that Word shows.
"""

from dataclasses import dataclass, field

from docx import Document
from docx.document import Document as DocxDocument
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn

from .test_backend_msword_heading_numbers import _heading_texts
from .test_backend_msword_lists import _convert_docx


@dataclass
class _Level:
    lvl_text: str
    start: int = 1
    num_fmt: str = "decimal"
    lvl_restart: int | None = None


@dataclass
class _Num:
    num_id: int
    abstract_id: int
    start_overrides: dict[int, int] = field(default_factory=dict)


def _add_numbering(
    document: DocxDocument,
    abstracts: dict[int, list[_Level]],
    nums: list[_Num],
) -> None:
    """Add numbering definitions and instances to the numbering part."""
    numbering = document.part.numbering_part.element
    first_num = numbering.find(qn("w:num"))
    for abstract_id, levels in abstracts.items():
        level_xml = "".join(
            f'<w:lvl w:ilvl="{ilvl}"><w:start w:val="{level.start}"/>'
            f'<w:numFmt w:val="{level.num_fmt}"/>'
            + (
                ""
                if level.lvl_restart is None
                else f'<w:lvlRestart w:val="{level.lvl_restart}"/>'
            )
            + f'<w:lvlText w:val="{level.lvl_text}"/></w:lvl>'
            for ilvl, level in enumerate(levels)
        )
        # All w:abstractNum elements come before the first w:num.
        first_num.addprevious(
            parse_xml(
                f'<w:abstractNum {nsdecls("w")} w:abstractNumId="{abstract_id}">'
                f"{level_xml}</w:abstractNum>"
            )
        )
    for num in nums:
        overrides = "".join(
            f'<w:lvlOverride w:ilvl="{ilvl}">'
            f'<w:startOverride w:val="{start}"/></w:lvlOverride>'
            for ilvl, start in num.start_overrides.items()
        )
        numbering.append(
            parse_xml(
                f'<w:num {nsdecls("w")} w:numId="{num.num_id}">'
                f'<w:abstractNumId w:val="{num.abstract_id}"/>{overrides}</w:num>'
            )
        )


def _number_heading_style(
    document: DocxDocument, heading_level: int, num_id: int, ilvl: int
) -> None:
    """Give the style ``Heading N`` a numbering instance and level."""
    style = document.styles[f"Heading {heading_level}"]
    num_pr = style.element.get_or_add_pPr().get_or_add_numPr()
    num_pr.get_or_add_ilvl().val = ilvl
    num_pr.get_or_add_numId().val = num_id


def _add_paragraph(
    document: DocxDocument,
    text: str,
    heading_level: int = 0,
    num_pr: tuple[int, int] | None = None,
) -> None:
    """Add a heading (level above 0) or a body paragraph.

    ``num_pr`` is a direct ``(w:numId, w:ilvl)`` of the paragraph.
    """
    if heading_level:
        paragraph = document.add_heading(text, level=heading_level)
    else:
        paragraph = document.add_paragraph(text, style="List Paragraph")
    if num_pr is not None:
        num_id, ilvl = num_pr
        paragraph_num_pr = paragraph._p.get_or_add_pPr().get_or_add_numPr()
        paragraph_num_pr.get_or_add_ilvl().val = ilvl
        paragraph_num_pr.get_or_add_numId().val = num_id


_DECIMAL_LEVELS = [_Level("%1"), _Level("%1.%2"), _Level("%1.%2.%3")]


def test_heading_shows_the_start_values_of_unused_upper_levels(tmp_path):
    """Levels without a paragraph show their start value.

    The top heading switches its numbering off with ``w:numId`` 0. No
    paragraph uses levels 0 and 1, so the headings of level 2 show the start
    values 4 and 3 of these levels.
    """
    document = Document()
    _add_numbering(
        document,
        {90: [_Level("%1", start=4), _Level("%1.%2", start=3), _Level("%1.%2.%3")]},
        [_Num(91, 90)],
    )
    _number_heading_style(document, 1, 91, 0)
    _add_paragraph(document, "Deck orders", 1, num_pr=(0, 0))
    _add_paragraph(document, "Mooring", 3, num_pr=(91, 2))
    _add_paragraph(document, "Anchoring", 3, num_pr=(91, 2))

    doc = _convert_docx(document, tmp_path)

    assert _heading_texts(doc) == [
        "Deck orders",
        "4.3.1 Mooring",
        "4.3.2 Anchoring",
    ]


def test_heading_counters_belong_to_the_numbering_instance(tmp_path):
    """Each numbering instance counts on its own, not each heading level."""
    document = Document()
    _add_numbering(
        document,
        {90: _DECIMAL_LEVELS, 92: _DECIMAL_LEVELS},
        [_Num(91, 90), _Num(93, 92)],
    )
    _add_paragraph(document, "Vessel", 1, num_pr=(91, 0))
    _add_paragraph(document, "Scope", 2, num_pr=(91, 1))
    _add_paragraph(document, "Office", 1, num_pr=(93, 0))
    _add_paragraph(document, "Contacts", 2, num_pr=(93, 1))
    _add_paragraph(document, "Records", 2, num_pr=(91, 1))

    doc = _convert_docx(document, tmp_path)

    assert _heading_texts(doc) == [
        "1 Vessel",
        "1.1 Scope",
        "1 Office",
        "1.1 Contacts",
        "1.2 Records",
    ]


def test_list_paragraphs_move_the_counter_of_a_heading(tmp_path):
    """A list paragraph of the same instance moves the counter of its level.

    Three list paragraphs use level 0, one of them empty, so the next heading
    of level 1 is under 3.
    """
    document = Document()
    _add_numbering(document, {90: _DECIMAL_LEVELS}, [_Num(91, 90)])
    _add_paragraph(document, "Fire drill", num_pr=(91, 0))
    _add_paragraph(document, "", num_pr=(91, 0))
    _add_paragraph(document, "Boat drill", num_pr=(91, 0))
    _add_paragraph(document, "Introduction", 2, num_pr=(91, 1))
    _add_paragraph(document, "Scope", 2, num_pr=(91, 1))

    doc = _convert_docx(document, tmp_path)

    assert _heading_texts(doc) == ["3.1 Introduction", "3.2 Scope"]


def test_heading_uses_the_start_override_of_the_instance(tmp_path):
    """A ``w:startOverride`` of the instance replaces the start of the level."""
    document = Document()
    _add_numbering(
        document,
        {90: _DECIMAL_LEVELS},
        [_Num(91, 90, start_overrides={0: 7})],
    )
    _number_heading_style(document, 1, 91, 0)
    _number_heading_style(document, 2, 91, 1)
    _add_paragraph(document, "Annex", 1)
    _add_paragraph(document, "Forms", 2)
    _add_paragraph(document, "Second annex", 1)

    doc = _convert_docx(document, tmp_path)

    assert _heading_texts(doc) == ["7 Annex", "7.1 Forms", "8 Second annex"]


def test_deeper_level_restarts_at_its_start_value(tmp_path):
    """A higher level restarts a deeper level at its start value, not at 1."""
    document = Document()
    _add_numbering(
        document,
        {90: [_Level("%1"), _Level("%1.%2", start=0)]},
        [_Num(91, 90)],
    )
    _number_heading_style(document, 1, 91, 0)
    _number_heading_style(document, 2, 91, 1)
    for text, level in [
        ("Deck", 1),
        ("General", 2),
        ("Mooring", 2),
        ("Engine", 1),
        ("General", 2),
    ]:
        _add_paragraph(document, text, level)

    doc = _convert_docx(document, tmp_path)

    assert _heading_texts(doc) == [
        "1 Deck",
        "1.0 General",
        "1.1 Mooring",
        "2 Engine",
        "2.0 General",
    ]


def test_level_restart_decides_when_a_level_starts_again(tmp_path):
    """``w:lvlRestart`` names the level after which a level restarts.

    Level 2 restarts only after level 0, so a heading of level 1 does not
    restart it. With the value 0 the level never restarts.
    """
    document = Document()
    _add_numbering(
        document,
        {
            90: [_Level("%1"), _Level("%1.%2"), _Level("%1.%2.%3", lvl_restart=1)],
            92: [_Level("%1"), _Level("%1.%2"), _Level("%1.%2.%3", lvl_restart=0)],
        },
        [_Num(91, 90), _Num(93, 92)],
    )
    headings = [
        ("Deck", 0),
        ("Mooring", 1),
        ("Lines", 2),
        ("Anchoring", 1),
        ("Chains", 2),
        ("Engine", 0),
        ("Fuel", 2),
    ]
    for num_id in (91, 93):
        for text, ilvl in headings:
            _add_paragraph(document, text, ilvl + 1, num_pr=(num_id, ilvl))

    doc = _convert_docx(document, tmp_path)

    assert _heading_texts(doc) == [
        # Level 2 restarts after level 0 only.
        "1 Deck",
        "1.1 Mooring",
        "1.1.1 Lines",
        "1.2 Anchoring",
        "1.2.2 Chains",
        "2 Engine",
        "2.1.1 Fuel",
        # Level 2 never restarts.
        "1 Deck",
        "1.1 Mooring",
        "1.1.1 Lines",
        "1.2 Anchoring",
        "1.2.2 Chains",
        "2 Engine",
        "2.1.3 Fuel",
    ]


def test_heading_with_num_id_zero_has_no_number(tmp_path):
    """``w:numId`` 0 on the paragraph removes the numbering of its style.

    The heading shows no number and does not move the counter.
    """
    document = Document()
    _add_numbering(document, {90: _DECIMAL_LEVELS}, [_Num(91, 90)])
    _number_heading_style(document, 1, 91, 0)
    _add_paragraph(document, "Deck", 1)
    _add_paragraph(document, "Revision history", 1, num_pr=(0, 0))
    _add_paragraph(document, "Engine", 1)

    doc = _convert_docx(document, tmp_path)

    assert _heading_texts(doc) == ["1 Deck", "Revision history", "2 Engine"]


def test_heading_number_follows_the_numbering_level_not_the_outline_level(
    tmp_path,
):
    """The number comes from ``w:ilvl``, which can differ from the heading level.

    ``Heading 1`` uses level 2 and ``Heading 2`` uses level 3. Levels 0 and 1
    have no paragraph, so they show their start values.
    """
    document = Document()
    _add_numbering(
        document,
        {90: [*_DECIMAL_LEVELS, _Level("%1.%2.%3.%4")]},
        [_Num(91, 90)],
    )
    _number_heading_style(document, 1, 91, 2)
    _number_heading_style(document, 2, 91, 3)
    for text, level in [("Purpose", 1), ("Duties", 1), ("Master", 2)]:
        _add_paragraph(document, text, level)

    doc = _convert_docx(document, tmp_path)

    assert _heading_texts(doc) == ["1.1.1 Purpose", "1.1.2 Duties", "1.1.2.1 Master"]


def test_skipped_level_counts_as_used(tmp_path):
    """A skipped level shows its start value and counts as used.

    ``Wires`` uses level 2 directly after level 0, so level 1 shows 1. The
    next heading of level 1 is therefore 1.2.
    """
    document = Document()
    _add_numbering(document, {90: _DECIMAL_LEVELS}, [_Num(91, 90)])
    for ilvl in range(3):
        _number_heading_style(document, ilvl + 1, 91, ilvl)
    for text, level in [("Deck", 1), ("Wires", 3), ("Mooring", 2), ("Ropes", 3)]:
        _add_paragraph(document, text, level)

    doc = _convert_docx(document, tmp_path)

    assert _heading_texts(doc) == [
        "1 Deck",
        "1.1.1 Wires",
        "1.2 Mooring",
        "1.2.1 Ropes",
    ]


def test_large_level_value_in_the_file_is_limited(tmp_path):
    """A ``w:ilvl`` far above level 8 does not make the counter loop over it."""
    document = Document()
    _add_numbering(document, {90: _DECIMAL_LEVELS}, [_Num(91, 90)])
    _add_paragraph(document, "Deck", 1, num_pr=(91, 0))
    _add_paragraph(document, "Mooring", 2, num_pr=(91, 10**9))

    doc = _convert_docx(document, tmp_path)

    assert _heading_texts(doc) == ["1 Deck", "Mooring"]
