# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for the ``w:lvlOverride`` of Word numbering instances.

Kept separate from ``test_backend_msword_lists.py`` so that file stays under the
repository's per-file line limit.
"""

import pytest
from docling_core.types.doc import DoclingDocument, ListItem
from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn

from .test_backend_msword_lists import _convert_docx


def _numbering_instances_docx(
    level_overrides: dict[int, str | None],
    paragraphs: list[tuple[str, int | None]],
    start: str | None = "1",
):
    """Build a document whose numbering instances share one abstract definition.

    The abstract numbering definition has one level: decimal, ``%1.``, with
    ``w:start`` set to ``start`` (omitted when ``start`` is ``None``).
    ``level_overrides`` maps the numId of each numbering instance to the content
    of its ``w:lvlOverride`` for level 0, or to ``None`` for no override.
    ``paragraphs`` are ``(text, numId)`` pairs at level 0. A numId of ``None``
    gives a paragraph without numbering.
    """
    document = Document()
    numbering = document.part.numbering_part.element
    start_element = f'<w:start w:val="{start}"/>' if start is not None else ""
    # All w:abstractNum elements come before the first w:num.
    numbering.find(qn("w:num")).addprevious(
        parse_xml(
            f'<w:abstractNum {nsdecls("w")} w:abstractNumId="90">'
            f'<w:lvl w:ilvl="0">{start_element}<w:numFmt w:val="decimal"/>'
            '<w:lvlText w:val="%1."/></w:lvl></w:abstractNum>'
        )
    )
    for num_id, level_override in level_overrides.items():
        num = parse_xml(
            f'<w:num {nsdecls("w")} w:numId="{num_id}">'
            '<w:abstractNumId w:val="90"/></w:num>'
        )
        if level_override is not None:
            num.append(
                parse_xml(
                    f'<w:lvlOverride {nsdecls("w")} w:ilvl="0">'
                    f"{level_override}</w:lvlOverride>"
                )
            )
        numbering.append(num)
    for text, num_id in paragraphs:
        paragraph = document.add_paragraph(text)
        if num_id is not None:
            num_pr = paragraph._p.get_or_add_pPr().get_or_add_numPr()
            num_pr.get_or_add_ilvl().val = 0
            num_pr.get_or_add_numId().val = num_id
    return document


def _list_markers(doc: DoclingDocument) -> list[tuple[str, str]]:
    return [
        (item.text, item.marker)
        for item, _ in doc.iterate_items()
        if isinstance(item, ListItem)
    ]


_LETTERED_LEVEL = (
    '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="lowerLetter"/>'
    '<w:lvlText w:val="%1)"/></w:lvl>'
)


def test_start_override_sets_the_start_of_a_numbering_instance(tmp_path):
    """A w:startOverride sets the number at which a numbering instance starts.

    Instances 91 and 92 use the same abstract numbering definition. Instance
    92 starts level 0 at 5 (ECMA-376 Part 1, 17.9.27). The value applies when
    the instance starts. After other content, the instance continues its count.
    """
    document = _numbering_instances_docx(
        {91: None, 92: '<w:startOverride w:val="5"/>'},
        [
            ("alpha", 91),
            ("beta", 91),
            ("The list starts again at 5:", None),
            ("epsilon", 92),
            ("zeta", 92),
            ("A note between two items.", None),
            ("eta", 92),
        ],
    )

    doc = _convert_docx(document, tmp_path)

    assert _list_markers(doc) == [
        ("alpha", "1."),
        ("beta", "2."),
        ("epsilon", "5."),
        ("zeta", "6."),
        ("eta", "7."),
    ]
    assert doc.export_to_markdown() == (
        "1. alpha\n"
        "2. beta\n"
        "\n"
        "The list starts again at 5:\n"
        "\n"
        "5. epsilon\n"
        "6. zeta\n"
        "\n"
        "A note between two items.\n"
        "\n"
        "7. eta"
    )


def test_level_override_replaces_the_abstract_level(tmp_path):
    """A w:lvl in a w:lvlOverride replaces the level of the abstract definition.

    Instances 93 and 94 replace the decimal ``%1.`` level with a lettered
    ``%1)`` level (ECMA-376 Part 1, 17.9.9). Instance 94 also has a
    w:startOverride, which has priority over the w:start of its w:lvl.
    """
    document = _numbering_instances_docx(
        {93: _LETTERED_LEVEL, 94: f'<w:startOverride w:val="3"/>{_LETTERED_LEVEL}'},
        [
            ("apple", 93),
            ("banana", 93),
            ("More fruit:", None),
            ("cherry", 94),
            ("date", 94),
        ],
    )

    doc = _convert_docx(document, tmp_path)

    assert _list_markers(doc) == [
        ("apple", "a)"),
        ("banana", "b)"),
        ("cherry", "c)"),
        ("date", "d)"),
    ]
    assert doc.export_to_markdown() == (
        "- a) apple\n- b) banana\n\nMore fruit:\n\n- c) cherry\n- d) date"
    )


@pytest.mark.parametrize(
    "start_override",
    [
        '<w:startOverride w:val=""/>',
        '<w:startOverride w:val="five"/>',
        '<w:startOverride w:val="-1"/>',
        '<w:startOverride w:val="32768"/>',
        '<w:startOverride w:val="1000000000000000000000000000000"/>',
        "<w:startOverride/>",
    ],
)
def test_invalid_start_override_keeps_the_start_of_the_level(tmp_path, start_override):
    """A w:startOverride without a usable value is ignored.

    The level's own w:start applies. A large value would otherwise build very long
    letter or Roman markers, or fail the conversion.
    """
    document = _numbering_instances_docx(
        {95: f"{start_override}{_LETTERED_LEVEL}"},
        [("apple", 95), ("banana", 95)],
    )

    doc = _convert_docx(document, tmp_path)

    assert _list_markers(doc) == [("apple", "a)"), ("banana", "b)")]


def test_level_without_start_starts_at_zero(tmp_path):
    """A level without w:start starts at 0 (ECMA-376 Part 1, 17.9.25).

    Instance 96 uses the abstract level as defined, without ``w:start``, so
    its items are numbered 0 and 1, as in Word and LibreOffice. A
    ``w:startOverride`` still takes priority for instance 97.
    """
    document = _numbering_instances_docx(
        {96: None, 97: '<w:startOverride w:val="5"/>'},
        [
            ("zero", 96),
            ("one", 96),
            ("five", 97),
            ("six", 97),
        ],
        start=None,
    )

    doc = _convert_docx(document, tmp_path)

    assert _list_markers(doc) == [
        ("zero", "0."),
        ("one", "1."),
        ("five", "5."),
        ("six", "6."),
    ]


def test_nested_level_without_start_restarts_at_zero(tmp_path):
    """A nested level without w:start restarts at 0 under each parent item.

    Level 0 starts at 1 and level 1 omits w:start, so the child items under
    both parent items are numbered 0 and 1 (ECMA-376 Part 1, 17.9.25),
    not 1 and 2 after the first parent advances.
    """
    document = Document()
    numbering = document.part.numbering_part.element
    numbering.find(qn("w:num")).addprevious(
        parse_xml(
            f'<w:abstractNum {nsdecls("w")} w:abstractNumId="91">'
            '<w:lvl w:ilvl="0"><w:start w:val="1"/>'
            '<w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/></w:lvl>'
            '<w:lvl w:ilvl="1">'
            '<w:numFmt w:val="decimal"/><w:lvlText w:val="%2."/></w:lvl>'
            "</w:abstractNum>"
        )
    )
    num = parse_xml(
        f'<w:num {nsdecls("w")} w:numId="98">'
        '<w:abstractNumId w:val="91"/></w:num>'
    )
    numbering.append(num)
    for text, ilvl in [
        ("parent one", 0),
        ("child zero", 1),
        ("child one", 1),
        ("parent two", 0),
        ("child zero again", 1),
        ("child one again", 1),
    ]:
        paragraph = document.add_paragraph(text)
        num_pr = paragraph._p.get_or_add_pPr().get_or_add_numPr()
        num_pr.get_or_add_ilvl().val = ilvl
        num_pr.get_or_add_numId().val = 98

    doc = _convert_docx(document, tmp_path)

    assert _list_markers(doc) == [
        ("parent one", "1."),
        ("child zero", "0."),
        ("child one", "1."),
        ("parent two", "2."),
        ("child zero again", "0."),
        ("child one again", "1."),
    ]
