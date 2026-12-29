# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for section-header level inference in the PDF/image pipeline."""

from types import SimpleNamespace
from unicodedata import normalize

import pytest
from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
)
from docling_core.types.doc.document import SectionHeaderItem
from docling_core.types.doc.page import (
    BoundingRectangle,
    PdfCellRenderingMode,
    PdfPageBoundaryType,
    PdfPageGeometry,
    PdfTextCell,
    SegmentedPdfPage,
)
from pydantic import ValidationError

from docling.datamodel.base_models import Cluster, LayoutPrediction, Page
from docling.datamodel.pipeline_options import HeadingHierarchyOptions
from docling.models.stages.heading_hierarchy.heading_hierarchy_model import (
    HeadingHierarchyModel,
    _infer_from_numbering,
    _match_score,
    _parse_marker,
    _strip_marker,
)
from docling.models.stages.heading_hierarchy.numbering_lexicon import KeywordLexicon
from docling.utils.pdf_outline import _PdfOutlineItem


def _lexicon(options: HeadingHierarchyOptions) -> KeywordLexicon:
    return KeywordLexicon(options.numbering_keywords, options.numbering_number_words)


def _levels(texts: list[str], **opts) -> dict[int, int]:
    headings = [SimpleNamespace(text=t) for t in texts]
    options = HeadingHierarchyOptions(**opts)
    return _infer_from_numbering(headings, options, _lexicon(options))


def test_roman_sections_outrank_arabic_subsections():
    # The headline bug: Roman parts and Arabic subsections must not collapse to one level.
    levels = _levels(
        [
            "I. Introduction",
            "1. Background",
            "2. Motivation",
            "II. Methodology",
            "1. Data Collection",
        ]
    )
    assert levels == {0: 1, 1: 2, 2: 2, 3: 1, 4: 2}


def test_legal_numbering_stack():
    # PART -> 1. -> 1.1 -> (a)/(b) -> (i)/(ii) yields five descending levels.
    levels = _levels(
        [
            "PART I",
            "1. Definitions",
            "1.1 Interpretation",
            "(a) First",
            "(b) Second",
            "(i) Sub-first",
            "(ii) Sub-second",
        ]
    )
    assert levels == {0: 1, 1: 2, 2: 3, 3: 4, 4: 4, 5: 5, 6: 5}


def test_levels_are_relative_to_schemes_present():
    # A document that starts at "1." is not forced to start at depth 2.
    assert _levels(["1. A", "1.1 B", "1.1.1 C"]) == {0: 1, 1: 2, 2: 3}


def test_dotted_decimal_depth():
    # Explicit separators and dotted forms do not need sequence evidence.
    assert _levels(["1. A", "1.2 B", "1.2.3 C"]) == {0: 1, 1: 2, 2: 3}


@pytest.mark.parametrize("separator", [" ", "   ", "\t", "\u00a0", "\u2003"])
def test_bare_arabic_chapters_outrank_dotted_sections(separator):
    texts = [
        f"1{separator}INTRODUCTION",
        "1.1 Background",
        "1.1.1 Earlier work",
        "Context",
        f"2{separator}REQUIREMENTS",
        "2.1 Functional requirements",
        "2.1.1 Interfaces",
        f"3{separator}CONCLUSION",
        "3.1 Summary",
    ]
    assert _levels(texts) == {0: 1, 1: 2, 2: 3, 4: 1, 5: 2, 6: 3, 7: 1, 8: 2}


@pytest.mark.parametrize(
    "texts",
    [
        ["1 Introduction", "2 Methods", "3 Results"],
        ["1. Introduction", "2 Methods", "3) Results"],
        ["1 Introduction", "2) Methods", "3 Results"],
    ],
)
def test_bare_arabic_sequence_without_dotted_sections(texts):
    assert _levels(texts) == {0: 1, 1: 1, 2: 1}


@pytest.mark.parametrize(
    "texts",
    [
        ["2024 Annual report", "2025 Annual report", "2026 Annual report"],
        ["10 ways to improve", "100 kg capacity"],
        ["1 possible explanation"],
        ["1 possibility", "3 alternatives"],
        ["2 alternatives", "1 possibility"],
        ["1", "2"],
        ["1Introduction", "2Methods"],
    ],
)
def test_bare_numbers_without_chapter_sequence_are_ignored(texts):
    assert _levels(texts) == {}


def test_bare_arabic_sequence_does_not_claim_unrelated_numbers():
    assert _levels(
        [
            "2024 Annual report",
            "1 Introduction",
            "2 Methods",
            "100 kg capacity",
            "101 kg capacity",
        ]
    ) == {1: 1, 2: 1}


def test_bare_arabic_sequence_can_restart_under_parts():
    assert _levels(
        ["PART I", "1 Introduction", "2 Methods", "PART II", "1 Results", "2 Summary"]
    ) == {0: 1, 1: 2, 2: 2, 3: 1, 4: 2, 5: 2}


def test_bare_arabic_chapters_respect_custom_scheme_order():
    assert _levels(
        ["I. Introduction", "1 Background", "1.1 Details", "2 Methods"],
        numbering_schemes=["arabic", "roman_u"],
    ) == {0: 3, 1: 1, 2: 2, 3: 1}


def test_a_very_long_arabic_number_does_not_stop_the_numbering_pass():
    # int() refuses more than 4300 digits, which used to raise out of the bare-number check.
    levels = _levels(["1. Introduction", "1" * 5000 + ". Overflow", "2. End"])

    assert levels == {0: 1, 1: 1, 2: 1}


def test_unnumbered_headings_have_no_numbering_level():
    levels = _levels(["Introduction", "1. Scope", "Summary"])
    assert levels == {1: 1}  # only the numbered heading gets a level


def test_ambiguous_single_letter_resolves_roman_in_roman_context():
    markers = [_parse_marker(t) for t in ["I. A", "II. B", "III. C"]]
    assert [m.family for m in markers] == ["roman_u", "roman_u", "roman_u"]


def test_ambiguous_single_letter_resolves_alpha_in_alpha_context():
    # A. B. C. -> alpha (B is not a Roman numeral, so it anchors the family; C is ambiguous).
    markers = [_parse_marker(t) for t in ["A. A", "B. B", "C. C"]]
    families = [m.family for m in markers]
    levels = _levels(["A. A", "B. B", "C. C"])
    assert families[0] == "alpha_u" and families[1] == "alpha_u"
    assert levels == {0: 1, 1: 1, 2: 1}  # same scheme -> same level


def test_keyword_part_and_article():
    assert _parse_marker("PART I").family == "part"
    assert _parse_marker("Article 1 - Scope").family == "article"
    assert _parse_marker("Section 2").family == "article"
    assert _parse_marker("§ 1.2 Liability").family == "article"
    assert _parse_marker("Part One.").family == "part"
    assert _parse_marker("CHAPTER ONE").family == "chapter"
    assert _parse_marker("ARTICLE FIRST").family == "article"
    assert _parse_marker("Rule 12(b) Motions").family == "article"
    assert _parse_marker("Appendix A1").family == "article"
    assert _parse_marker("APPENDIX").family == "article"
    assert _parse_marker("Annex: Glossary").family == "article"
    assert _parse_marker("Appendix \u2013 Data Tables").family == "article"


def test_keyword_followed_by_a_word_is_not_a_marker():
    """A keyword used as an ordinary word must not outrank the real numbering."""
    assert _parse_marker("Rule Definition") is None
    assert _parse_marker("Part-Year Method") is None
    assert _parse_marker("Title Insurance") is None
    assert _parse_marker("Book Review") is None
    assert _parse_marker("Chapter Summary") is None
    assert _parse_marker("Section Overview") is None
    assert _parse_marker("Schedule of Fees") is None

    levels = _levels(["1. Overview", "Rule Definition", "2. Rules", "2.1 Syntax"])
    assert levels == {0: 1, 2: 1, 3: 2}


def test_keyword_division_and_subdivision():
    assert _parse_marker("DIVISION I").family == "division"
    assert _parse_marker("DIVISION A").family == "division"
    assert _parse_marker("Division 1").family == "division"
    assert _parse_marker("Division 1 Offences and Penalties").family == "division"
    assert _parse_marker("SUBDIVISION A").family == "subdivision"
    assert _parse_marker("Subdivision a").family == "subdivision"
    # Enumerators may be terminated by separator punctuation, not only whitespace.
    assert _parse_marker("Division I, General").family == "division"
    assert _parse_marker("Division A; Scope").family == "division"

    # Division/subdivision outrank article subsections in the default order.
    levels = _levels(["Division 1 General", "Article 3 Powers"])
    assert levels == {0: 1, 1: 2}

    # Stripping the leading marker stays in sync for bookmark matching.
    assert _strip_marker("Division I Powers").strip() == "Powers"


def test_chapter_outranks_division_in_default_order():
    # In codes that use both (e.g. Australian Commonwealth acts), a Chapter contains
    # Divisions, so chapter must rank above division/subdivision in the default order.
    levels = _levels(["Chapter 1 A", "Division 1 B", "Subdivision A C"])
    assert levels == {0: 1, 1: 2, 2: 3}


def test_statute_citation_is_not_a_chapter():
    # Statute citations are not chapters; numbered, Roman and lettered chapters still match.
    assert _parse_marker("Chapter A-15") is None
    assert _parse_marker("Chapter B-9") is None
    assert _parse_marker("Chapter P-6.5") is None
    assert _parse_marker("Chapter 1").family == "chapter"
    assert _parse_marker("Chapter 2D").family == "chapter"
    assert _parse_marker("Chapter I").family == "chapter"
    assert _parse_marker("Chapter A").family == "chapter"
    assert _parse_marker("Chapter 1-A").family == "chapter"

    # A citation alone adds no level: Divisions stay directly under the Part.
    levels = _levels(["Part 1 X", "Chapter A-15", "Division 1 Y"])
    assert levels == {0: 1, 2: 2}


def test_non_marker_text_is_ignored():
    assert _parse_marker("Summary") is None
    assert _parse_marker("Introduction to the topic") is None
    assert _parse_marker("ABSTRACT") is None
    assert _parse_marker("Division of Property") is None
    assert _parse_marker("Division of weeks of benefits") is None
    assert _parse_marker("Division du cong\u00e9") is None
    assert _parse_marker("Subdivision of land") is None
    assert _parse_marker("Division Civil Remedies") is None
    assert _parse_marker("Division d'appel") is None
    assert _parse_marker("Division l'emploi") is None
    assert _parse_marker("Division s'applique") is None
    assert _parse_marker("Division d\u2019appel") is None
    assert _parse_marker("2024 Annual Financial Report") is None
    assert _parse_marker("2024-2025 Budget") is None
    assert _parse_marker("2024\u201325 Outlook") is None
    assert _parse_marker("10-K Filing") is None
    assert _parse_marker("3-D Printing") is None
    assert _parse_marker("1-Year Results") is None
    assert _parse_marker("3:00 PM Session") is None
    assert _parse_marker("2:1 Aspect Ratio") is None
    assert _parse_marker("K-means Clustering") is None
    assert _parse_marker("T-cell Biology") is None
    assert _parse_marker("E-commerce") is None
    assert _parse_marker("Y-axis") is None
    assert _parse_marker("X-ray Imaging") is None
    assert _parse_marker("1.5-fold increase") is None


def test_numbering_delimiter_variants():
    # Supports colon, dash, brackets, and parenthesized Arabic numerals.
    assert _parse_marker("1 - Scope").family == "arabic"
    assert _parse_marker("1: Scope").family == "arabic"
    assert _parse_marker("1] Scope").family == "arabic"
    assert _parse_marker("(1) Scope").family == "arabic"
    assert _parse_marker("1.1: Details").family == "dotted"
    assert _parse_marker("1.1: Details").depth == 2
    assert _parse_marker("1.1 - Details").family == "dotted"
    assert _parse_marker("(1.1) Details").family == "dotted"
    assert _parse_marker("A - Appendix").family == "alpha_u"
    assert _parse_marker("A: Appendix").family == "alpha_u"
    assert _parse_marker("A.1 Proofs").family == "alpha_u"
    assert _parse_marker("I.1 Scope").family == "roman_u"

    # Preserves correct hierarchical depth when dotted headings use colons
    levels = _levels(["1. Introduction", "1.1: Background", "1.1.1: Details"])
    assert levels == {0: 1, 1: 2, 2: 3}

    # Stripping leading markers stays in sync for brackets, colons, and dashes
    assert _strip_marker("1] Scope").strip() == "Scope"
    assert _strip_marker("(1) Scope").strip() == "Scope"
    assert _strip_marker("1 - Scope").strip() == "Scope"
    assert _strip_marker("1: Scope").strip() == "Scope"
    assert _strip_marker("1.1: Details").strip() == "Details"
    assert _strip_marker("A - Appendix").strip() == "Appendix"


def test_custom_numbering_scheme_order():
    # Override so Arabic outranks Roman.
    levels = _levels(
        ["I. A", "1. B"],
        numbering_schemes=["arabic", "roman_u"],
    )
    assert levels == {0: 2, 1: 1}


def test_omitted_scheme_family_ranks_lowest():
    # A custom order that omits "division": the heading still parses (family "division")
    # but, absent from the order, it ranks below any listed family instead of above it.
    levels = _levels(
        ["Division 1 Offences", "1. Scope"],
        numbering_schemes=["arabic", "roman_u"],
    )
    assert levels == {0: 2, 1: 1}


def test_keywords_of_another_language():
    """Headings that differ only in the language of their keywords get the same levels."""
    expected = {0: 1, 1: 2, 2: 2, 3: 1, 4: 2, 5: 2}
    english = [
        "Chapter 1",
        "Article 1",
        "Article 2",
        "Chapter 2",
        "Article 3",
        "Article 4",
    ]
    polish = ["Rozdział 1", "Art. 1", "Art. 2", "Rozdział 2", "Art. 3", "Art. 4"]

    assert _levels(english) == expected
    assert _levels(polish) == {}
    keywords = {"chapter": ["rozdział"], "article": ["art.", "artykuł"]}
    assert _levels(polish, numbering_keywords=keywords) == expected

    doc = DoclingDocument(name="t")
    for text in polish:
        doc.add_heading(text=text)
    options = HeadingHierarchyOptions(use_style=False, numbering_keywords=keywords)
    HeadingHierarchyModel(options=options).assign_heading_levels(doc)
    assert [heading.level for heading in doc.texts] == [1, 2, 2, 1, 2, 2]


def test_added_keywords_follow_the_rules_of_the_built_in_ones():
    lexicon = _lexicon(
        HeadingHierarchyOptions(
            numbering_keywords={
                "chapter": ["rozdział", "capítulo"],
                "article": ["art.", "załącznik"],
                "division": ["oddział"],
            }
        )
    )

    def family(text: str) -> str | None:
        marker = _parse_marker(text, lexicon)
        return None if marker is None else marker.family

    assert family("ROZDZIAŁ I") == "chapter"
    assert family("Capi\u0301tulo II") == "chapter"  # accent as a combining character
    assert family("Art. 5") == "article"
    assert family("Art.5") == "article"
    assert family("Załącznik") == "article"
    assert family("Załącznik: wzór wniosku") == "article"
    assert family("Oddział 2") == "division"
    assert family("Chapter 1") == "chapter"

    # The added words are ordinary words too.
    assert family("Art. Deco influences") is None
    assert family("Rozdział ogólny") is None
    assert family("Rozdziały 1") is None
    # A word in "division" needs an enumerator, as "Division" does.
    assert family("Oddział") is None
    assert family("Oddział Kardiologii") is None

    # Bookmark matching strips the added markers as well.
    assert _strip_marker("Rozdział 1 Przepisy ogólne", lexicon) == "Przepisy ogólne"
    assert _match_score("Rozdział 1 Cel", "Cel") < 0.8
    assert _match_score("Rozdział 1 Cel", "Cel", lexicon) == pytest.approx(1.0)


def test_decomposed_keyword_marker_strips_like_composed():
    """A keyword written with a combining accent (NFD) strips like its NFC twin.

    The lexicon pattern is compiled from NFC spellings, so the bookmark path
    must normalize before matching the prefix; otherwise the same heading
    matches a child bookmark in one normalization form and not the other.
    """
    lexicon = _lexicon(
        HeadingHierarchyOptions(numbering_keywords={"chapter": ["étage"]})
    )
    for form in ("NFC", "NFD"):
        heading = normalize(form, "Étage II Tax")
        assert lexicon.strip_marker(heading) == "Tax"
        assert _match_score(heading, "Tax", lexicon) == pytest.approx(1.0)
    # A marker-free heading compares equal across normalization forms too.
    assert _match_score(
        normalize("NFC", "Café"), normalize("NFD", "Café")
    ) == pytest.approx(1.0)


def test_new_keyword_families_take_their_place_from_numbering_schemes():
    # A Polish code has more keyword levels than the five built-in families.
    levels = _levels(
        [
            "Tytuł I",
            "Dział I",
            "Rozdział 1",
            "Oddział 1",
            "Art. 1",
            "Art. 2",
            "Dział II",
        ],
        numbering_keywords={
            "tytul": ["tytuł"],
            "dzial": ["dział"],
            "rozdzial": ["rozdział"],
            "oddzial": ["oddział"],
            "article": ["art."],
        },
        numbering_schemes=["tytul", "dzial", "rozdzial", "oddzial", "article"],
    )
    assert levels == {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 5, 6: 2}


def test_keyword_option_moves_a_built_in_word():
    # In EU acts a Section holds Articles, but "section" is built into the article family.
    texts = ["Section 1", "Article 1", "Article 2", "Section 2"]
    assert _levels(texts) == {0: 1, 1: 1, 2: 1, 3: 1}

    levels = _levels(
        texts,
        numbering_keywords={"section": ["section"]},
        numbering_schemes=["part", "chapter", "section", "article"],
    )
    assert levels == {0: 1, 1: 2, 2: 2, 3: 1}


def test_number_words_of_another_language():
    texts = ["DZIAŁ PIERWSZY", "1. Zakres", "DZIAŁ DRUGI"]
    keywords = {"part": ["dział"]}
    assert _levels(texts, numbering_keywords=keywords) == {1: 1}

    levels = _levels(
        texts,
        numbering_keywords=keywords,
        numbering_number_words=["pierwszy", "drugi"],
    )
    assert levels == {0: 1, 1: 2, 2: 1}


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"numbering_keywords": {"tytul": ["tytuł"]}}, "numbering_schemes"),
        ({"numbering_keywords": {"arabic": ["nr"]}}, "numeral scheme"),
        ({"numbering_keywords": {"chapter": [" "]}}, "empty word"),
        (
            {"numbering_keywords": {"part": ["Dział"], "chapter": ["DZIAŁ"]}},
            "in the families",
        ),
        ({"numbering_number_words": [""]}, "empty word"),
    ],
)
def test_keyword_options_are_validated(options, message):
    with pytest.raises(ValidationError, match=message):
        HeadingHierarchyOptions(**options)


def test_max_level_clamping_on_document():
    doc = DoclingDocument(name="t")
    for text in ["1. A", "1.1 B", "1.1.1 C", "1.1.1.1 D"]:
        doc.add_heading(text=text)
    model = HeadingHierarchyModel(
        options=HeadingHierarchyOptions(use_style=False, max_level=2)
    )
    model.assign_heading_levels(doc)
    assert [h.level for h in doc.texts] == [1, 2, 2, 2]


def test_assign_updates_document_levels_and_markdown():
    doc = DoclingDocument(name="t")
    for text in ["I. Introduction", "1. Background", "2. Motivation", "II. Methods"]:
        doc.add_heading(text=text)

    model = HeadingHierarchyModel(options=HeadingHierarchyOptions(use_style=False))
    model.assign_heading_levels(doc)

    assert [h.level for h in doc.texts] == [1, 2, 2, 1]
    md = doc.export_to_markdown()
    assert "# I. Introduction" in md
    assert "## 1. Background" in md
    assert "# II. Methods" in md


def _bbox(left, top, right, bottom):
    return BoundingBox(
        l=left, t=top, r=right, b=bottom, coord_origin=CoordOrigin.TOPLEFT
    )


def _cell(text, left, top, right, bottom, font_name="Helvetica"):
    return PdfTextCell(
        index=0,
        rect=BoundingRectangle.from_bounding_box(_bbox(left, top, right, bottom)),
        text=text,
        orig=text,
        rendering_mode=PdfCellRenderingMode.FILL_TEXT,
        widget=False,
        font_key="F1",
        font_name=font_name,
    )


def _segmented_page(cells, width=600, height=800):
    full = _bbox(0, 0, width, height)
    geometry = PdfPageGeometry(
        angle=0,
        boundary_type=PdfPageBoundaryType.CROP_BOX,
        rect=BoundingRectangle.from_bounding_box(full),
        art_bbox=full,
        bleed_bbox=full,
        crop_bbox=full,
        media_bbox=full,
        trim_bbox=full,
    )
    return SegmentedPdfPage(
        dimension=geometry,
        textline_cells=cells,
        char_cells=[],
        word_cells=[],
        has_chars=False,
        has_words=False,
        has_lines=True,
    )


def test_bare_chapters_and_style_fallback_preserve_hierarchy():
    # Reproduce #4175 at the hierarchy stage, without PDF layout-model inference.
    rows = [
        ("1 INTRODUCTION", 20),
        ("1.1 Background", 16),
        ("1.1.1 Earlier work", 13),
        ("Context", 11),
        ("1.2 Objectives", 16),
        ("2 REQUIREMENTS", 20),
        ("2.1 Functional requirements", 16),
        ("2.1.1 Interfaces", 13),
        ("Assumptions", 11),
        ("2.2 Non-functional requirements", 16),
        ("Constraints", 11),
        ("3 CONCLUSION", 20),
        ("3.1 Summary", 16),
    ]
    doc = DoclingDocument(name="bare-chapters")
    cells = []
    for i, (text, size) in enumerate(rows):
        top = 40 * i
        doc.add_heading(
            text=text,
            prov=ProvenanceItem(
                page_no=1,
                charspan=(0, len(text)),
                bbox=_bbox(100, top, 500, top + size),
            ),
        )
        cells.append(_cell(text, 100, top, 500, top + size))

    HeadingHierarchyModel(
        options=HeadingHierarchyOptions(enabled=True)
    ).assign_heading_levels(doc, parsed_pages={1: _segmented_page(cells)})

    # "Constraints" sits directly below "2.2", so it is one level deeper than "2.2", not two.
    assert [heading.level for heading in doc.texts] == [
        1,
        2,
        3,
        4,
        2,
        1,
        2,
        3,
        4,
        2,
        3,
        1,
        2,
    ]
    markdown = doc.export_to_markdown()
    assert "# 1 INTRODUCTION\n" in markdown
    assert "## 1.1 Background\n" in markdown
    assert "### 1.1.1 Earlier work\n" in markdown
    assert "#### Context\n" in markdown


def test_style_fallback_assigns_levels_by_font_size():
    # No numbering -> fall back to font size: the larger heading becomes the higher level.
    doc = DoclingDocument(name="t")
    doc.add_heading(
        text="Overview",
        prov=ProvenanceItem(
            page_no=1,
            charspan=(0, 8),
            bbox=_bbox(100, 50, 300, 70),  # height 20
        ),
    )
    doc.add_heading(
        text="Details",
        prov=ProvenanceItem(
            page_no=1,
            charspan=(0, 7),
            bbox=_bbox(100, 88, 300, 100),  # height 12
        ),
    )
    page = _segmented_page(
        [_cell("Overview", 100, 50, 300, 70), _cell("Details", 100, 88, 300, 100)]
    )

    model = HeadingHierarchyModel(
        options=HeadingHierarchyOptions(use_numbering=False, use_style=True)
    )
    model.assign_heading_levels(doc, parsed_pages={1: page})

    assert [h.level for h in doc.texts] == [1, 2]


def _style_levels(rows, **opts) -> list[int]:
    """Level of each heading, from ``(text, top, bottom, font name)`` rows on a single page.

    Each row becomes both a heading and the parsed cell it was extracted from, so the cell height
    (``bottom - top``) acts as the font size and the font name carries weight and slant.
    """
    doc = DoclingDocument(name="t")
    cells = []
    for text, top, bottom, font_name in rows:
        doc.add_heading(
            text=text,
            prov=ProvenanceItem(
                page_no=1, charspan=(0, len(text)), bbox=_bbox(100, top, 300, bottom)
            ),
        )
        cells.append(_cell(text, 100, top, 300, bottom, font_name=font_name))

    model = HeadingHierarchyModel(
        options=HeadingHierarchyOptions(use_numbering=False, use_style=True, **opts)
    )
    model.assign_heading_levels(doc, parsed_pages={1: _segmented_page(cells)})
    return [heading.level for heading in doc.texts]


def test_close_font_sizes_are_one_level():
    # Heading size is measured from the cells, so the same font measures taller on a heading that
    # has descenders ("Securing and protecting" vs "Contents" in redp5110_sampled.pdf). Splitting
    # on that difference invents a level and leaves each level holding a single heading.
    levels = _style_levels(
        [
            ("Securing and protecting data", 50, 74, "/Helvetica-Bold"),  # height 24
            ("Contents", 100, 123, "/Helvetica-Bold"),  # height 23
            ("1.1 Security fundamentals", 150, 162, "/Helvetica-Bold"),  # height 12
        ]
    )

    assert levels == [1, 1, 2]


def test_style_size_tolerance_zero_keeps_every_size_apart():
    rows = [
        ("Securing and protecting data", 50, 74, "/Helvetica-Bold"),
        ("Contents", 100, 123, "/Helvetica-Bold"),
    ]

    assert _style_levels(rows, style_size_tolerance=0.0) == [1, 2]


def test_weight_separates_headings_inside_one_size_cluster():
    # Once near-identical sizes share a level, weight and slant are what tell them apart.
    levels = _style_levels(
        [
            ("Securing and protecting data", 50, 74, "/Helvetica-Bold"),  # height 24
            ("DB2 for i Center of Excellence", 100, 123, "/Times-Italic"),  # height 23
        ]
    )

    assert levels == [1, 2]


def test_style_ranks_bold_above_regular_at_the_same_size():
    # The case font size alone cannot separate: a section head set in the body size, distinguished
    # only by its weight (as in tests/data/pdf/sources/redp5110_sampled.pdf).
    levels = _style_levels(
        [
            ("Notices", 50, 62, "/Helvetica-Bold"),
            ("Trademarks", 80, 92, "/Helvetica"),
        ]
    )

    assert levels == [1, 2]


def test_uniform_weight_adds_no_levels():
    # A signal that does not vary must not split anything: three bold headings at two sizes still
    # produce the two levels that font size alone would.
    levels = _style_levels(
        [
            ("Preface", 50, 72, "/Helvetica-Bold"),
            ("Authors", 100, 112, "/Helvetica-Bold"),
            ("Comments", 130, 142, "/Helvetica-Bold"),
        ]
    )

    assert levels == [1, 2, 2]


def test_style_ranks_weight_then_slant():
    # At one size: bold is the most prominent, italic the least (italic sits lighter on the page
    # than upright text, so italic subheads rank below plain ones).
    levels = _style_levels(
        [
            ("Scope", 50, 62, "/Helvetica-Bold"),
            ("Definitions", 80, 92, "/Helvetica"),
            ("Remarks", 110, 122, "/Helvetica-Oblique"),
        ]
    )

    assert levels == [1, 2, 3]


def test_all_caps_outranks_mixed_case():
    levels = _style_levels(
        [
            ("OVERVIEW", 50, 62, "/Helvetica-Bold"),
            ("Details", 80, 92, "/Helvetica-Bold"),
        ]
    )

    assert levels == [1, 2]


def test_weight_is_voted_across_the_cells_of_a_heading():
    # A heading can mix fonts -- a regular numbering marker in front of a bold title. The bold
    # title carries more characters, so the heading counts as bold and outranks the plain one.
    doc = DoclingDocument(name="t")
    for text, top in [("1.1 Scope", 50), ("Definitions", 80)]:
        doc.add_heading(
            text=text,
            prov=ProvenanceItem(
                page_no=1, charspan=(0, len(text)), bbox=_bbox(100, top, 300, top + 12)
            ),
        )
    page = _segmented_page(
        [
            _cell("1.1", 100, 50, 124, 62, font_name="/Helvetica"),
            _cell("Scope", 128, 50, 300, 62, font_name="/Helvetica-Bold"),
            _cell("Definitions", 100, 80, 300, 92, font_name="/Helvetica"),
        ]
    )

    model = HeadingHierarchyModel(
        options=HeadingHierarchyOptions(use_numbering=False, use_style=True)
    )
    model.assign_heading_levels(doc, parsed_pages={1: page})

    assert [heading.level for heading in doc.texts] == [1, 2]


def test_use_font_style_false_ranks_by_size_only():
    rows = [
        ("Notices", 50, 62, "/Helvetica-Bold"),
        ("Trademarks", 80, 92, "/Helvetica"),
    ]

    assert _style_levels(rows, use_font_style=False) == [1, 1]


def test_font_names_without_styling_rank_by_size_only():
    # Some PDFs report a resource key instead of a font name; those headings must fall back to
    # font size rather than being split apart.
    levels = _style_levels(
        [
            ("Overview", 50, 70, "/F1"),
            ("Details", 88, 100, "/F2"),
            ("Remarks", 120, 132, "/F3"),
        ]
    )

    assert levels == [1, 2, 2]


def _numbered_and_styled_levels(rows, outline=None, **opts) -> list[int]:
    """Level of each heading from ``(text, height)`` rows, with numbering and style both on."""
    doc = DoclingDocument(name="t")
    cells = []
    for i, (text, height) in enumerate(rows):
        top = 40 * i
        doc.add_heading(
            text=text,
            prov=ProvenanceItem(
                page_no=1,
                charspan=(0, len(text)),
                bbox=_bbox(100, top, 500, top + height),
            ),
        )
        cells.append(_cell(text, 100, top, 500, top + height))

    HeadingHierarchyModel(
        options=HeadingHierarchyOptions(enabled=True, **opts)
    ).assign_heading_levels(
        doc, parsed_pages={1: _segmented_page(cells)}, outline=outline
    )
    return [heading.level for heading in doc.texts]


def test_unnumbered_heading_styled_between_two_numbering_levels_gets_a_level_between():
    # The example of #5790: the title of a sub-document whose numbering restarts. Style alone
    # ranks it 3rd, the same value as the numbering level of the Arabic sections, so it used to
    # become their sibling instead of their parent. It belongs to "II. General Terms", so it
    # sits between that heading and the restarted sections.
    levels = _numbered_and_styled_levels(
        [
            ("PART 2", 24),
            ("II. General Terms", 18),
            ("12. Governing Law", 12),
            ("Supplementary Terms for Product X", 15),
            ("1. Scope", 12),
            ("2. Exclusions", 12),
            ("3. Claims", 12),
        ]
    )

    assert levels == [1, 2, 3, 3, 4, 4, 4]


def test_unnumbered_headings_take_the_level_of_numbered_headings_in_their_style():
    # "References" has the style of the numbered sections, so it is their peer and not a child
    # of "2. Results". The title is more prominent than every numbered heading and takes the
    # top level, so the numbered headings keep their levels. "Notation" is less prominent than
    # every numbered heading and goes one level below "References".
    levels = _numbered_and_styled_levels(
        [
            ("A Study of Heading Levels", 24),
            ("1. Introduction", 16),
            ("1.1 Background", 12),
            ("2. Results", 16),
            ("References", 16),
            ("Notation", 10),
        ]
    )

    assert levels == [1, 1, 2, 1, 1, 2]


def test_unnumbered_heading_with_the_style_of_the_top_level_does_not_shift_numbering():
    # With uniform styling the unnumbered heading is a peer of the top numbering level. Placing
    # it above would make every numbered section a child of "Recitals".
    levels = _numbered_and_styled_levels(
        [
            ("Recitals", 12),
            ("1. Definitions", 12),
            ("1.1 Scope", 12),
            ("2. Term", 12),
        ]
    )

    assert levels == [1, 1, 2, 1]


def test_one_numbered_heading_does_not_set_the_scale_for_the_unnumbered_ones():
    # "U.S." reads as the alpha marker "U.". If that one heading anchored the scale, every more
    # prominent heading would collapse onto its level and the style hierarchy would be lost.
    levels = _numbered_and_styled_levels(
        [
            ("Who Must File", 20),
            ("Filing Requirements", 16),
            ("U.S. Citizens Living Abroad", 12),
            ("Deceased Persons", 12),
        ]
    )

    assert [levels[0], levels[1], levels[3]] == [1, 2, 3]


_LETTERED_SECTIONS_FIRST = [
    "part",
    "chapter",
    "division",
    "subdivision",
    "article",
    "alpha_u",
    "roman_u",
    "arabic",
    "alpha_l",
    "roman_l",
]


@pytest.mark.parametrize("schemes", [None, _LETTERED_SECTIONS_FIRST])
@pytest.mark.parametrize("sections", [("Section 1", "Section 2"), ("§ 1", "§ 2")])
def test_scheme_order_follows_how_the_document_nests_its_numbering(schemes, sections):
    # #6182: "Section 1" and "Section 2" sit between "A." and "B.", so the lettered headings
    # contain them, although the configured order puts keyword sections above letters.
    levels = _levels(
        ["A. General Information", *sections, "B. Contract Basis"],
        numbering_schemes=schemes,
    )

    assert levels == {0: 1, 1: 2, 2: 2, 3: 1}


def test_scheme_order_without_nesting_evidence_is_the_configured_order():
    levels = _levels(["A. Scope", "B. Terms", "Section 1", "Section 2"])

    assert levels == {0: 2, 1: 2, 2: 1, 3: 1}


def test_chapters_that_contain_parts_rank_above_them():
    # Some codes put lettered parts inside chapters, against the default order.
    levels = _levels(["Chapter 1", "Part A", "Part B", "Chapter 2", "Part A"])

    assert levels == {0: 1, 1: 2, 2: 2, 3: 1, 4: 2}


_CHAPTER_LIST = [
    ("Chapter 2: System Architecture", 8),
    ("Chapter 3: Functional Specifications", 8),
    ("Chapter 4: Additional Information", 8),
]


def test_small_list_of_chapters_ranks_below_the_sections():
    # The example of #5918. The chapters are the entries of a list in the text size. When they
    # rank above the sections, every unnumbered heading is more prominent than the top level,
    # so they all collapse onto it.
    levels = _numbered_and_styled_levels(
        [
            *_CHAPTER_LIST,
            ("1. Introduction", 24),
            ("1.1 Purpose", 18),
            ("1.2 Scope", 18),
            ("2. Architecture", 24),
            ("General overview", 24),
            ("Design goals", 21),
            ("Conventions", 18),
            ("Remarks", 12),
            ("Advanced usage", 8),
        ]
    )

    assert levels == [1, 1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 3]


@pytest.mark.parametrize("deepest", [18, 8, 6])
def test_small_list_of_chapters_ranks_below_sections_of_any_depth(deepest):
    # Only the top sections have to be larger than the list. "1.1.1" can be as small as the
    # list, or smaller.
    levels = _numbered_and_styled_levels(
        [
            ("Document structure", 24),
            *_CHAPTER_LIST,
            ("1. Introduction", 24),
            ("1.1 Purpose", 18),
            ("1.1.1 Readers", deepest),
            ("2. System Architecture", 24),
            ("2.1 Parts", 18),
            ("4. Additional Information", 24),
            ("4.1 Contacts", 18),
            ("General overview", 24),
            ("Details", 18),
        ]
    )

    assert levels == [1, 2, 2, 2, 1, 2, 3, 1, 2, 1, 2, 1, 2]


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param(
            [
                ("Chapter 1", 28),
                ("Chapter 2", 28),
                ("1. Definitions", 24),
                ("1.1 Terms", 18),
                ("2. Fees", 24),
            ],
            [1, 1, 2, 3, 2],
            id="larger than the sections",
        ),
        pytest.param(
            [
                ("Chapter 1", 10),
                ("Chapter 2", 10),
                ("2.1 Parts", 18),
                ("2.2 Modes", 18),
            ],
            [1, 1, 2, 2],
            id="the sections continue its number",
        ),
        pytest.param(
            [
                ("Chapter One", 10),
                ("Chapter Two", 10),
                ("2.1 Parts", 18),
                ("2.2 Modes", 18),
            ],
            [1, 1, 2, 2],
            id="the sections may continue its number word",
        ),
        pytest.param(
            [
                ("SECTION A", 10),
                ("Solicitation", 16),
                ("SECTION B", 10),
                ("Supplies", 16),
                ("1. Scope", 14),
                ("1.1 Items", 12),
                ("2. Price", 14),
            ],
            [1, 1, 1, 1, 2, 3, 2],
            id="a larger title after each label",
        ),
        pytest.param(
            [
                ("1. Scope", 20),
                ("1.1 Terms", 16),
                ("2. Fees", 20),
                ("Appendix A", 12),
                ("Appendix B", 12),
            ],
            [1, 2, 1, 1, 1],
            id="after the sections",
        ),
    ],
)
def test_keyword_headings_that_are_not_a_list_keep_their_rank(rows, expected):
    assert _numbered_and_styled_levels(rows) == expected


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param(
            [
                ("Master Agreement", 30),
                ("PART I", 18),
                ("1. Definitions", 24),
                ("1.1 Terms", 12),
                ("PART II", 18),
                ("2. Fees", 24),
                ("Late payment", 21),
                ("Closing remarks", 24),
            ],
            [1, 1, 2, 3, 1, 2, 3, 2],
            id="part labels",
        ),
        pytest.param(
            [
                ("Chapter 1", 10),
                ("1.1 Purpose", 18),
                ("Chapter 2", 10),
                ("2.1 Parts", 18),
                ("Notes", 18),
            ],
            [1, 2, 1, 2, 2],
            id="chapter labels",
        ),
        pytest.param(
            [
                ("PART I", 10),
                ("Chapter 1", 10),
                ("1. Purpose", 18),
                ("Chapter 2", 10),
                ("2. Parts", 18),
                ("PART II", 10),
                ("Chapter 3", 10),
                ("3. Modes", 18),
                ("Notes", 18),
            ],
            [1, 2, 3, 2, 3, 1, 2, 3, 3],
            id="part and chapter labels",
        ),
    ],
)
def test_heading_in_the_style_of_the_sections_under_small_labels_joins_them(
    rows, expected
):
    # The labels are printed smaller than the sections that they hold. A heading that is more
    # prominent than the labels is not above them when it looks like the sections.
    assert _numbered_and_styled_levels(rows) == expected


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param(
            [
                ("1. Scope", 20),
                ("1.1 Terms", 16),
                ("2. Fees", 20),
                ("Appendix A", 12),
                ("Appendix B", 12),
                ("Acknowledgements", 20),
            ],
            [1, 2, 1, 1, 1, 1],
            id="no sections between the labels",
        ),
        pytest.param(
            [
                ("PART I", 10),
                ("1. Scope", 20),
                ("1.1 Terms", 16),
                ("2. Fees", 20),
                ("Acknowledgements", 20),
            ],
            [1, 2, 3, 2, 1],
            id="a single label",
        ),
    ],
)
def test_heading_stays_at_the_top_without_sections_between_two_small_labels(
    rows, expected
):
    assert _numbered_and_styled_levels(rows) == expected


_ISSUE_6182_ROWS = [
    ("Customer Information", 32),
    ("A. General Information", 24),
    ("Section 1", 16),
    ("Section 2", 16),
    ("B. Contract Basis", 24),
    ("General Terms and Conditions", 20),
    ("1 Scope of cover", 12),
    ("1.1 Insured property", 12),
    ("2 Insured costs", 12),
]


def test_multi_part_contract_keeps_the_style_order():
    # The example of #6182. The sections nest in "A.", and "General Terms and Conditions" is
    # styled between "B." and the sections, so it holds the Arabic clauses inside "B.". A single
    # heading above every numbered heading looks the same as a cover title, so it stays a peer.
    levels = _numbered_and_styled_levels(
        _ISSUE_6182_ROWS, numbering_schemes=_LETTERED_SECTIONS_FIRST
    )

    assert levels == [1, 1, 2, 2, 1, 2, 3, 4, 3]


def test_heading_under_which_the_top_numbering_restarts_starts_a_part():
    # A second heading in the style of "Customer Information" restarts the lettering, so that
    # style marks parts, and each part holds its lettered sections.
    levels = _numbered_and_styled_levels(
        [
            *_ISSUE_6182_ROWS,
            ("Policy Wording", 32),
            ("A. Definitions", 24),
            ("B. Claims", 24),
        ]
    )

    assert levels == [1, 2, 3, 3, 2, 3, 4, 5, 4, 1, 2, 2]


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (
            [
                *_ISSUE_6182_ROWS,
                ("Policy Wording", 32),
                ("C. Definitions", 24),
                ("D. Claims", 24),
            ],
            [1, 2, 3, 3, 2, 3, 4, 5, 4, 1, 2, 2],
        ),
        (
            [
                ("General Provisions", 24),
                ("1. Scope", 16),
                ("1.1 Terms", 12),
                ("2. Fees", 16),
                ("Special Provisions", 24),
                ("3. Liability", 16),
                ("4. Termination", 16),
            ],
            [1, 2, 3, 2, 1, 2, 2],
        ),
    ],
)
def test_headings_that_each_open_a_top_level_section_start_parts(rows, expected):
    # The numbering continues from one part to the next, so no restart marks the parts. Each
    # heading of the part style opens a top-level section, so the style still marks parts.
    assert _numbered_and_styled_levels(rows) == expected


def test_a_style_that_does_not_always_open_a_top_level_section_does_not_mark_parts():
    # A running title before two sections and a closing heading share the large style. The
    # closing heading opens no section, so the style does not mark parts, and the running
    # title does not take the sections that continue after it.
    levels = _numbered_and_styled_levels(
        [
            ("Annual Report", 24),
            ("1. Overview", 16),
            ("2. Finance", 16),
            ("Annual Report", 24),
            ("3. Outlook", 16),
            ("Contact", 24),
        ]
    )

    assert levels == [1, 1, 1, 1, 1, 1]


@pytest.mark.parametrize(
    "rows",
    [
        [
            ("1 Introduction", 24),
            ("1.1 Background", 14),
            ("Figure 3: Results by year", 18),
            ("1.2 Scope", 14),
            ("2 Method", 24),
        ],
        [
            ("1 Introduction", 24),
            ("Figure 3: Results by year", 18),
            ("1.1 Background", 14),
            ("1.2 Scope", 14),
            ("2 Method", 24),
        ],
    ],
)
def test_unnumbered_heading_inside_a_numbered_run_does_not_take_its_sections(rows):
    # Styled between the chapters and the sections, the stray heading would hold "1.2" (or
    # "1.1"), although their numbers make them sections of "1 Introduction".
    levels = _numbered_and_styled_levels(rows)

    assert levels == [1, 2, 2, 2, 1]


def test_front_matter_before_the_first_chapter_stays_a_peer_of_the_title():
    # "Contents" is styled between the chapters and the sections, but no numbered chapter comes
    # before it, so it does not get a level of its own below the title.
    levels = _numbered_and_styled_levels(
        [
            ("Row and Column Access Control", 32),
            ("Contents", 20),
            ("Chapter 1. Securing data", 24),
            ("1.1 Security fundamentals", 14),
            ("Chapter 2. Roles", 24),
            ("2.1 Roles", 14),
        ]
    )

    assert levels == [1, 1, 1, 2, 1, 2]


def test_list_entries_read_as_top_numbering_do_not_turn_chapters_into_parts():
    # The "1.", "2." entries restart under each unnumbered chapter, but they are styled smaller
    # than the "1.1" sections. Numbering and style disagree, so the restart does not mark parts.
    levels = _numbered_and_styled_levels(
        [
            ("Introduction", 24),
            ("1.1 Imports", 16),
            ("1. Precision", 10),
            ("2. Header line", 10),
            ("1.2 Export", 16),
            ("Spreadsheets", 24),
            ("1. Header", 10),
            ("2. Quoting", 10),
            ("2.1 Variations", 16),
        ]
    )

    assert levels == [1, 2, 1, 1, 2, 1, 1, 1, 2]


def test_with_bookmarks_the_other_headings_stay_on_the_numbering_scale():
    # Bookmark levels follow the outline, not the merged heading tree, so the headings around
    # them keep the numbering levels: "Notation" stays below the deepest numbered level.
    rows = [
        ("1. Introduction", 16),
        ("1.1 Background", 12),
        ("2. Results", 16),
        ("Notation", 10),
    ]
    outline = [_PdfOutlineItem(title="Introduction", level=0, page_no=1)]

    assert _numbered_and_styled_levels(rows)[3] == 2
    assert _numbered_and_styled_levels(rows, outline=outline)[3] == 3


def test_numbered_heading_after_a_skipped_level_goes_one_level_below_its_parent():
    # "2.1.1" follows "2." directly, so it is two levels deeper on the numbering scale. The
    # depth in the merged heading tree skips no level. It is not used without style data, or
    # when bookmarks set the scale.
    rows = [
        ("1. Introduction", 24),
        ("1.1 Purpose", 18),
        ("1.1.1 Readers", 14),
        ("2. Method", 24),
        ("2.1.1 Sampling", 14),
    ]
    outline = [_PdfOutlineItem(title="Introduction", level=0, page_no=1)]

    assert _numbered_and_styled_levels(rows) == [1, 2, 3, 1, 2]
    assert _numbered_and_styled_levels(rows, use_style=False) == [1, 2, 3, 1, 3]
    assert _numbered_and_styled_levels(rows, outline=outline) == [1, 2, 3, 1, 3]


def test_very_long_numbers_are_not_read_as_section_numbers():
    levels = _levels(["1. Introduction", "1.1" + "9" * 5000 + " Overflow", "2. End"])

    assert levels == {0: 1, 1: 2, 2: 1}


def test_appendix_sections_do_not_continue_the_previous_appendix():
    # "B.1" is the first section of appendix B, not the next letter after "A.2", so the
    # unnumbered "B Training" stays a peer of "A Model".
    levels = _numbered_and_styled_levels(
        [
            ("1 Introduction", 24),
            ("1.1 Background", 14),
            ("2 Conclusion", 24),
            ("A Model", 24),
            ("A.1 Encoder", 14),
            ("A.2 Decoder", 14),
            ("B Training", 24),
            ("B.1 Setup", 14),
        ]
    )

    assert levels == [1, 2, 1, 1, 2, 2, 1, 2]


def _finished_page(cells, clusters) -> Page:
    page = Page(page_no=1, parsed_page=_segmented_page(cells))
    page.predictions.layout = LayoutPrediction(
        clusters=[
            Cluster(id=i, label=label, bbox=_bbox(*box))
            for i, (label, box) in enumerate(clusters)
        ]
    )
    return page


def test_retain_parsed_lines_keeps_only_heading_and_list_item_lines():
    page = _finished_page(
        [
            _cell("1. Overview", 100, 50, 300, 70, font_name="Helvetica-Bold"),
            _cell("Body text that the style signal never reads.", 100, 80, 500, 92),
            _cell("(a) a list item", 120, 100, 300, 112),
        ],
        [
            (DocItemLabel.SECTION_HEADER, (100, 50, 300, 70)),
            (DocItemLabel.TEXT, (100, 80, 500, 92)),
            (DocItemLabel.LIST_ITEM, (120, 100, 300, 112)),
        ],
    )
    model = HeadingHierarchyModel(options=HeadingHierarchyOptions(enabled=True))

    retained = model.retain_parsed_lines(page)

    assert retained is not None
    assert [cell.text for cell in retained.textline_cells] == [
        "1. Overview",
        "(a) a list item",
    ]
    assert retained.textline_cells[0].font_name == "Helvetica-Bold"
    assert retained.dimension == page.parsed_page.dimension
    assert retained.word_cells == []


@pytest.mark.parametrize(
    "options",
    [
        HeadingHierarchyOptions(enabled=False),
        HeadingHierarchyOptions(enabled=True, use_style=False),
    ],
)
def test_retain_parsed_lines_keeps_nothing_without_the_style_signal(options):
    page = _finished_page(
        [_cell("1. Overview", 100, 50, 300, 70)],
        [(DocItemLabel.SECTION_HEADER, (100, 50, 300, 70))],
    )

    assert HeadingHierarchyModel(options=options).retain_parsed_lines(page) is None
