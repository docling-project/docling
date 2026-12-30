# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for how the PDF heading levels from numbering and visual style are merged."""

import pytest

from docling.utils.pdf_outline import _PdfOutlineItem

from .test_heading_hierarchy import _levels, _numbered_and_styled_levels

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
