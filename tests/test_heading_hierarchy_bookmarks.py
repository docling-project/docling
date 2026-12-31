# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for PDF-bookmark / ToC heading inference and list-item promotion."""

from pathlib import Path
from types import SimpleNamespace
from unicodedata import normalize

import pytest
from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    GroupLabel,
    ProvenanceItem,
    Size,
)
from docling_core.types.doc.document import ListItem, SectionHeaderItem, TextItem
from docling_core.types.doc.page import TextCell

from docling.backend.docling_parse_backend import (
    ThreadedDoclingParseDocumentBackend,
)
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.base_models import Cluster, InputFormat, LayoutPrediction, Page
from docling.datamodel.document import InputDocument
from docling.datamodel.pipeline_options import HeadingHierarchyOptions
from docling.models.stages.heading_hierarchy.heading_hierarchy_model import (
    HeadingHierarchyModel,
    _match_score,
)
from docling.utils.pdf_outline import (
    _PdfOutlineItem,
    extract_outline_from_pdfium,
)
from tests.test_heading_hierarchy import _cell, _segmented_page

SAMPLE_PDF = Path("./tests/data/pdf/fixtures/bookmark_sample.pdf")


def _bbox(top: float) -> BoundingBox:
    return BoundingBox(
        l=100, t=top, r=300, b=top + 15, coord_origin=CoordOrigin.TOPLEFT
    )


def _prov(page_no: int, text: str, top: float) -> ProvenanceItem:
    return ProvenanceItem(page_no=page_no, charspan=(0, len(text)), bbox=_bbox(top))


def _model(**opts) -> HeadingHierarchyModel:
    base = dict(enabled=True, use_style=False)
    base.update(opts)
    return HeadingHierarchyModel(options=HeadingHierarchyOptions(**base))


# --------------------------------------------------------------------------- matching


def test_match_score_exact_and_marker_stripped():
    # Bookmark titles routinely drop the on-page numbering marker.
    assert _match_score("1.1 Definitions", "Definitions") == pytest.approx(1.0)
    assert _match_score("PART I Introduction", "Introduction") >= 0.9


def test_match_score_truncated_containment():
    # Bookmarks are frequently truncated relative to the on-page heading.
    assert (
        _match_score(
            "Representations and Warranties of the Seller",
            "Representations and Warranties",
        )
        >= 0.9
    )


def test_match_score_rejects_unrelated():
    # Unrelated titles must score below the default match threshold (so they are ignored).
    threshold = HeadingHierarchyOptions().bookmark_match_threshold
    assert _match_score("Termination", "Definitions") < threshold
    assert _match_score("Governing Law", "Schedule of Assets") < threshold


# ----------------------------------------------------------------------- inference


def test_bookmark_promotes_listitem_and_sets_levels():
    # A heading mis-classified as a list-item ("Definitions") must be promoted and nested
    # under its parent section, exactly the case the layout model gets wrong.
    doc = DoclingDocument(name="t")
    doc.add_page(page_no=1, size=Size(width=600, height=800))
    doc.add_page(page_no=2, size=Size(width=600, height=800))
    doc.add_heading(
        text="PART I Introduction", prov=_prov(1, "PART I Introduction", 50)
    )
    group = doc.add_list_group(name="list")
    doc.add_list_item(
        text="Definitions", parent=group, prov=_prov(1, "Definitions", 120)
    )
    doc.add_heading(text="Conclusion", prov=_prov(2, "Conclusion", 50))

    outline = [
        _PdfOutlineItem(title="Introduction", level=0, page_no=1),
        _PdfOutlineItem(title="Definitions", level=1, page_no=1),
        _PdfOutlineItem(title="Conclusion", level=0, page_no=2),
    ]
    _model().assign_heading_levels(doc, outline=outline)

    headings = {h.text: h.level for h in doc.texts if isinstance(h, SectionHeaderItem)}
    assert headings == {
        "PART I Introduction": 1,
        "Definitions": 2,  # promoted list-item, nested one level deeper
        "Conclusion": 1,
    }
    # the original list-item is gone, replaced by the heading
    assert not any(
        isinstance(i, ListItem) and i.text == "Definitions" for i in doc.texts
    )


def _list_doc(texts: list[str]) -> DoclingDocument:
    """A page with a heading, one list group holding ``texts``, and a body paragraph."""
    doc = DoclingDocument(name="t")
    doc.add_page(page_no=1, size=Size(width=600, height=800))
    doc.add_heading(text="Report", level=1, prov=_prov(1, "Report", 40))
    group = doc.add_list_group()
    for n, text in enumerate(texts):
        doc.add_list_item(text=text, parent=group, prov=_prov(1, text, 100 + 30 * n))
    doc.add_text(
        label=DocItemLabel.TEXT, text="Body text.", prov=_prov(1, "Body text.", 400)
    )
    return doc


def _outline_for(*titles: str) -> list[_PdfOutlineItem]:
    outline = [_PdfOutlineItem(title="Report", level=0, page_no=1)]
    outline += [_PdfOutlineItem(title=t, level=1, page_no=1) for t in titles]
    return outline


def _shape(doc: DoclingDocument) -> list[tuple[str, str, list[str]]]:
    """Return ``(label, text, parent-chain labels)`` for every item, in reading order."""
    shape = []
    for item, _ in doc.iterate_items(with_groups=True):
        chain = []
        parent = item.parent.resolve(doc) if item.parent else None
        while parent is not None:
            chain.append(parent.label.value)
            parent = parent.parent.resolve(doc) if parent.parent else None
        text = item.text if isinstance(item, TextItem) else ""
        shape.append((item.label.value, text, chain))
    return shape


def _assert_tree_is_consistent(doc: DoclingDocument) -> None:
    for node in [doc.body, *doc.groups, *doc.texts]:
        for child_ref in node.children:
            assert child_ref.resolve(doc).parent == node.get_ref()
    for group in doc.groups:
        assert group.children, f"empty group {group.self_ref}"
    # the tree must survive a serialization round trip
    assert DoclingDocument.model_validate(doc.model_dump()) == doc


def test_promoted_list_item_in_the_middle_splits_the_list():
    # The heading leaves the list group: the list ends before it, and the items after it
    # start a new list group (issue: a heading must not be a child of a list).
    doc = _list_doc(["1. Scope", "2. Definitions", "3. Duties", "4. Term"])
    _model().assign_heading_levels(doc, outline=_outline_for("Definitions"))

    assert _shape(doc) == [
        ("unspecified", "", []),
        ("section_header", "Report", ["unspecified"]),
        ("list", "", ["unspecified"]),
        ("list_item", "1. Scope", ["list", "unspecified"]),
        ("section_header", "2. Definitions", ["unspecified"]),
        ("list", "", ["unspecified"]),
        ("list_item", "3. Duties", ["list", "unspecified"]),
        ("list_item", "4. Term", ["list", "unspecified"]),
        ("text", "Body text.", ["unspecified"]),
    ]
    assert [h.level for h in doc.texts if isinstance(h, SectionHeaderItem)] == [1, 2]
    assert doc.export_to_markdown().splitlines() == [
        "## Report",
        "",
        "- 1. Scope",
        "",
        "### 2. Definitions",
        "",
        "- 3. Duties",
        "- 4. Term",
        "",
        "Body text.",
    ]
    _assert_tree_is_consistent(doc)


@pytest.mark.parametrize(
    ("items", "titles", "expected"),
    [
        # first item: no list before the heading, the rest follow it in a new list
        (
            ["1. Scope", "2. Duties"],
            ["Scope"],
            [("h", "1. Scope"), ("list", ""), ("li", "2. Duties")],
        ),
        # last item: no list after the heading
        (
            ["1. Scope", "2. Duties"],
            ["Duties"],
            [("list", ""), ("li", "1. Scope"), ("h", "2. Duties")],
        ),
        # only item: no list is left
        (["1. Only"], ["Only"], [("h", "1. Only")]),
        # every item: no list is left
        (
            ["1. Scope", "2. Duties"],
            ["Scope", "Duties"],
            [("h", "1. Scope"), ("h", "2. Duties")],
        ),
        # several promoted items: each ends the list, the items between them form lists
        (
            ["1. Scope", "2. Terms", "3. Duties", "4. Law", "5. Term"],
            ["Scope", "Duties"],
            [
                ("h", "1. Scope"),
                ("list", ""),
                ("li", "2. Terms"),
                ("h", "3. Duties"),
                ("list", ""),
                ("li", "4. Law"),
                ("li", "5. Term"),
            ],
        ),
    ],
)
def test_promoted_list_item_at_the_edges_leaves_no_empty_list(items, titles, expected):
    doc = _list_doc(items)
    _model().assign_heading_levels(doc, outline=_outline_for(*titles))

    short = {"section_header": "h", "list": "list", "list_item": "li"}
    # skip the document root, the "Report" heading and the trailing body text
    got = [(short[label], text) for label, text, _ in _shape(doc)[2:-1]]
    assert got == expected
    for item in doc.texts:
        if isinstance(item, SectionHeaderItem):
            assert item.parent == doc.body.get_ref()
    _assert_tree_is_consistent(doc)


def test_promoted_list_items_stay_in_their_container():
    # As in PDF output: the list sits in a form area, and the number is in the marker.
    doc = DoclingDocument(name="t")
    area = doc.add_group(label=GroupLabel.FORM_AREA)
    group = doc.add_list_group(name="list", parent=area)
    for n, text in enumerate(["Scope", "Duties", "Term"], start=1):
        doc.add_list_item(text, enumerated=True, marker=f"{n}.", parent=group)
    loose = ListItem(self_ref="#", text="Notices", orig="Notices")
    doc.append_child_item(child=loose, parent=area)  # not in a list group
    _model().assign_heading_levels(doc, outline=_outline_for("Duties", "Notices"))

    before, duties, after, notices = (ref.resolve(doc) for ref in area.children)
    assert isinstance(duties, SectionHeaderItem)
    assert duties.text == "2. Duties"
    assert isinstance(notices, SectionHeaderItem)
    assert notices.text == "Notices"
    assert before.name == after.name == "list"
    kept = [part.children[0].resolve(doc) for part in (before, after)]
    assert [(i.marker, i.text) for i in kept] == [("1.", "Scope"), ("3.", "Term")]
    _assert_tree_is_consistent(doc)


def test_bookmark_overrides_numbering():
    # Numbering alone would set "1. Scope" to level 1 and leave "Preamble" unlevelled;
    # a confident bookmark match is authoritative and wins.
    doc = DoclingDocument(name="t")
    doc.add_page(page_no=1, size=Size(width=600, height=800))
    doc.add_heading(text="Preamble", prov=_prov(1, "Preamble", 40))
    doc.add_heading(text="1. Scope", prov=_prov(1, "1. Scope", 120))

    outline = [
        _PdfOutlineItem(title="Preamble", level=0, page_no=1),
        _PdfOutlineItem(title="Scope", level=1, page_no=1),
    ]
    _model().assign_heading_levels(doc, outline=outline)

    assert {h.text: h.level for h in doc.texts} == {"Preamble": 1, "1. Scope": 2}


def test_unmatched_bookmark_falls_back_to_numbering():
    # A noisy/partial outline that matches nothing must not degrade the numbering result.
    doc = DoclingDocument(name="t")
    doc.add_page(page_no=1, size=Size(width=600, height=800))
    doc.add_heading(text="1. Scope", prov=_prov(1, "1. Scope", 40))
    doc.add_heading(text="1.1 Definitions", prov=_prov(1, "1.1 Definitions", 120))

    outline = [_PdfOutlineItem(title="Totally Unrelated Bookmark", level=0, page_no=1)]
    _model().assign_heading_levels(doc, outline=outline)

    assert [h.level for h in doc.texts] == [1, 2]  # numbering still applies


def test_wrong_page_bookmark_does_not_match():
    # Same title but a different target page must not be matched.
    doc = DoclingDocument(name="t")
    doc.add_page(page_no=1, size=Size(width=600, height=800))
    doc.add_page(page_no=2, size=Size(width=600, height=800))
    doc.add_heading(text="Scope", prov=_prov(1, "Scope", 40))

    outline = [_PdfOutlineItem(title="Scope", level=0, page_no=2)]
    _model().assign_heading_levels(doc, outline=outline)

    # No numbering, no style, no matched bookmark -> level unchanged.
    assert [h.level for h in doc.texts] == [1]


@pytest.mark.parametrize("form", ["NFC", "NFD"])
def test_bookmark_levels_ignore_unicode_normalization(form):
    # A bookmark that omits a configured numbering keyword must nest the same
    # way whether the PDF encodes the accented keyword composed (NFC) or
    # decomposed (NFD); the original heading text is preserved either way.
    options = HeadingHierarchyOptions(
        enabled=True,
        use_bookmarks=True,
        use_style=False,
        use_numbering=False,
        numbering_keywords={"chapter": ["étage"]},
    )
    doc = DoclingDocument(name="t")
    doc.add_page(page_no=1, size=Size(width=600, height=800))
    heading = normalize(form, "Étage II Tax")
    doc.add_heading(text="Preamble", prov=_prov(1, "Preamble", 40))
    doc.add_heading(text=heading, prov=_prov(1, heading, 120))

    outline = [
        _PdfOutlineItem(title="Preamble", level=0, page_no=1),
        _PdfOutlineItem(title="Tax", level=1, page_no=1),
    ]
    HeadingHierarchyModel(options=options).assign_heading_levels(doc, outline=outline)

    assert [item.level for item in doc.texts] == [1, 2]
    assert doc.texts[1].text == heading


def test_use_bookmarks_false_ignores_outline():
    doc = DoclingDocument(name="t")
    doc.add_page(page_no=1, size=Size(width=600, height=800))
    doc.add_heading(text="Alpha", prov=_prov(1, "Alpha", 40))
    doc.add_heading(text="Beta", prov=_prov(1, "Beta", 120))

    outline = [
        _PdfOutlineItem(title="Alpha", level=0, page_no=1),
        _PdfOutlineItem(title="Beta", level=1, page_no=1),
    ]
    model = _model(use_numbering=False, use_bookmarks=False)
    model.assign_heading_levels(doc, outline=outline)

    assert [h.level for h in doc.texts] == [1, 1]  # outline ignored, nothing applies


# ---------------------------------------------------------------------- demotion

_BODY = (
    "Body text of the section. It is long enough to set the body size of the page, "
    "so that the headings stand out against it. " * 2
)


def _paged_doc(rows) -> tuple[DoclingDocument, dict]:
    """A one-page document and its parsed page, from ``(text, height, font name)`` rows.

    Rows are stacked down the page in reading order. A row whose text is ``_BODY`` becomes a text
    item, any other row a section header; the cell height acts as the font size.
    """
    doc = DoclingDocument(name="t")
    doc.add_page(page_no=1, size=Size(width=600, height=800))
    cells = []
    top = 20
    for text, height, font_name in rows:
        prov = ProvenanceItem(
            page_no=1,
            charspan=(0, len(text)),
            bbox=BoundingBox(
                l=50, t=top, r=550, b=top + height, coord_origin=CoordOrigin.TOPLEFT
            ),
        )
        if text == _BODY:
            doc.add_text(label=DocItemLabel.TEXT, text=text, prov=prov)
        else:
            doc.add_heading(text=text, prov=prov)
        cells.append(_cell(text, 50, top, 550, top + height, font_name=font_name))
        top += height + 4
    return doc, {1: _segmented_page(cells)}


def _section(text: str) -> tuple[str, int, str]:
    return (text, 14, "/Times-Bold")


def _subsection(text: str) -> tuple[str, int, str]:
    return (text, 12, "/Times-Bold")


def _bold_run_in(text: str) -> tuple[str, int, str]:
    # A heading set in the body size, distinguished only by its weight.
    return (text, 10, "/Times-Bold")


_PARA = (_BODY, 10, "/Times-Roman")
# A running header that the layout model mis-labelled as a section header.
_RUNNING_HEADER = ("Proceedings of the Workshop", 10, "/Times-Roman")


def _outline(*entries: tuple[str, int]) -> list[_PdfOutlineItem]:
    return [
        _PdfOutlineItem(title=title, level=level, page_no=1) for title, level in entries
    ]


def _headings(doc: DoclingDocument) -> dict[str, int]:
    return {
        item.text: item.level
        for item in doc.texts
        if isinstance(item, SectionHeaderItem)
    }


def test_complete_bookmarks_demote_unmatched_heading():
    doc, pages = _paged_doc(
        [
            _section("1 Introduction"),
            _PARA,
            _subsection("1.1 Background"),
            _PARA,
            _RUNNING_HEADER,
            _PARA,
            _section("2 Method"),
            _PARA,
        ]
    )
    outline = _outline(("Introduction", 0), ("Background", 1), ("Method", 0))
    prov = next(item.prov for item in doc.texts if item.text == _RUNNING_HEADER[0])

    _model(demote_unmatched_headings=True).assign_heading_levels(
        doc, parsed_pages=pages, outline=outline
    )

    assert _headings(doc) == {"1 Introduction": 1, "1.1 Background": 2, "2 Method": 1}
    demoted = next(item for item in doc.texts if item.text == _RUNNING_HEADER[0])
    assert type(demoted) is TextItem and demoted.label == DocItemLabel.TEXT
    assert demoted.prov == prov
    # The demoted item keeps its place in reading order.
    markdown = doc.export_to_markdown()
    assert "\n\nProceedings of the Workshop\n\n" in markdown
    assert markdown.index("## 1.1 Background") < markdown.index("Proceedings")
    assert markdown.index("Proceedings") < markdown.index("# 2 Method")


def test_standard_headings_are_never_demoted():
    # Abstract, Acknowledgements and References are rarely bookmarked; they stay headings even
    # when they share a style, while the unmatched running header is demoted.
    doc, pages = _paged_doc(
        [
            _bold_run_in("Abstract"),
            _PARA,
            _section("1 Introduction"),
            _PARA,
            _subsection("1.1 Background"),
            _PARA,
            _subsection("1.2 Related work"),
            _PARA,
            _RUNNING_HEADER,
            _section("2 Method"),
            _PARA,
            _subsection("2.1 Setup"),
            _PARA,
            _section("Acknowledgements"),
            _PARA,
            _section("References"),
            _PARA,
        ]
    )
    outline = _outline(
        ("Introduction", 0),
        ("Background", 1),
        ("Related work", 1),
        ("Method", 0),
        ("Setup", 1),
    )

    _model(demote_unmatched_headings=True).assign_heading_levels(
        doc, parsed_pages=pages, outline=outline
    )

    headings = _headings(doc)
    assert {"Abstract", "Acknowledgements", "References"} <= set(headings)
    assert _RUNNING_HEADER[0] not in headings
    assert len(headings) == 8


def test_letter_spaced_standard_heading_is_kept():
    # Some publishers set "Abstract" with letter spacing; it is still a standard heading.
    doc, pages = _paged_doc(
        [
            _bold_run_in("A B S T R A C T"),
            _PARA,
            _section("1 Introduction"),
            _PARA,
            _subsection("1.1 Background"),
            _PARA,
            _RUNNING_HEADER,
            _section("2 Method"),
            _PARA,
        ]
    )
    outline = _outline(("Introduction", 0), ("Background", 1), ("Method", 0))

    _model(demote_unmatched_headings=True).assign_heading_levels(
        doc, parsed_pages=pages, outline=outline
    )

    headings = _headings(doc)
    assert "A B S T R A C T" in headings
    assert _RUNNING_HEADER[0] not in headings


def test_demotion_reads_the_configured_keywords():
    # "Unit" is a configured keyword marker. The bookmark matcher strips "Unit 1" to match
    # "Introduction"; the demotion strips "Unit 3" the same way, so "Unit 3 References" is the
    # standard heading "References" and is kept.
    doc, pages = _paged_doc(
        [
            _section("Unit 1 Introduction"),
            _PARA,
            _subsection("1.1 Background"),
            _PARA,
            _RUNNING_HEADER,
            _section("Unit 2 Method"),
            _PARA,
            _section("Unit 3 References"),
            _PARA,
        ]
    )
    outline = _outline(("Introduction", 0), ("Background", 1), ("Method", 0))

    _model(
        demote_unmatched_headings=True, numbering_keywords={"chapter": ["unit"]}
    ).assign_heading_levels(doc, parsed_pages=pages, outline=outline)

    headings = _headings(doc)
    assert "Unit 3 References" in headings
    assert _RUNNING_HEADER[0] not in headings


def test_heading_with_the_number_of_an_unmatched_bookmark_is_kept():
    # The bookmark of section 2 carries unresolved LaTeX references, so its title matches no
    # heading. The printed heading with the same number stays a heading. A false header whose
    # number belongs to an already matched heading is still demoted.
    false_header = ("1 Proceedings of the Workshop", 10, "/Times-Roman")
    doc, pages = _paged_doc(
        [
            _section("1 Introduction"),
            _PARA,
            _subsection("1.1 Background"),
            _PARA,
            false_header,
            _PARA,
            _section("2 Proofs of Lemma 1.1 and Lemma 1.2"),
            _PARA,
        ]
    )
    outline = _outline(
        ("1 Introduction", 0),
        ("1.1 Background", 1),
        ("2 Proofs of thm:mainEXP and thm:mainPOLY", 0),
    )

    _model(demote_unmatched_headings=True).assign_heading_levels(
        doc, parsed_pages=pages, outline=outline
    )

    headings = _headings(doc)
    assert "2 Proofs of Lemma 1.1 and Lemma 1.2" in headings
    assert false_header[0] not in headings


def test_top_level_only_bookmarks_demote_nothing():
    # An outline that lists only the top level does not cover the subsections it omits.
    doc, pages = _paged_doc(
        [
            _section("Introduction"),
            _PARA,
            _subsection("Background"),
            _PARA,
            _RUNNING_HEADER,
            _section("Method"),
            _PARA,
        ]
    )
    outline = _outline(("Introduction", 0), ("Method", 0))

    _model(demote_unmatched_headings=True).assign_heading_levels(
        doc, parsed_pages=pages, outline=outline
    )

    assert set(_headings(doc)) == {
        "Introduction",
        "Background",
        _RUNNING_HEADER[0],
        "Method",
    }


@pytest.mark.parametrize(
    "deepest",
    [
        # Numbered: a dotted heading that matches no bookmark proves the outline is partial.
        [_bold_run_in("2.1.1 Data collection")],
        # Unnumbered: two unmatched headings in one heading-like style form a missing level.
        [_bold_run_in("Data collection"), _PARA, _bold_run_in("Data cleaning")],
        # The same in a face whose name carries no readable weight (the TeX bold font).
        [
            ("Data collection", 10, "/CMBX10"),
            _PARA,
            ("Data cleaning", 10, "/CMBX10"),
        ],
    ],
    ids=["numbered", "unnumbered", "unnamed-bold-face"],
)
def test_outline_missing_its_deepest_level_demotes_nothing(deepest):
    doc, pages = _paged_doc(
        [
            _section("1 Introduction"),
            _PARA,
            _subsection("1.1 Background"),
            _PARA,
            _section("2 Method"),
            _PARA,
            _subsection("2.1 Setup"),
            _PARA,
            *deepest,
            _PARA,
        ]
    )
    outline = _outline(
        ("Introduction", 0), ("Background", 1), ("Method", 0), ("Setup", 1)
    )

    _model(demote_unmatched_headings=True).assign_heading_levels(
        doc, parsed_pages=pages, outline=outline
    )

    assert len(_headings(doc)) == 4 + sum(row is not _PARA for row in deepest)
    assert not any(type(item) is TextItem and item.text != _BODY for item in doc.texts)


def test_missing_level_without_font_names_demotes_nothing():
    # OCR text and the pypdfium2 backend carry no font names, so a bold level is not visible.
    doc, pages = _paged_doc(
        [
            _section("1 Introduction"),
            _PARA,
            _subsection("1.1 Background"),
            _PARA,
            _section("2 Method"),
            _PARA,
            _subsection("2.1 Setup"),
            _PARA,
            _bold_run_in("Data collection"),
            _PARA,
            _bold_run_in("Data cleaning"),
            _PARA,
        ]
    )
    pages[1].textline_cells = [
        TextCell(
            index=cell.index,
            rect=cell.rect,
            text=cell.text,
            orig=cell.orig,
            from_ocr=False,
        )
        for cell in pages[1].textline_cells
    ]
    outline = _outline(
        ("Introduction", 0), ("Background", 1), ("Method", 0), ("Setup", 1)
    )

    _model(demote_unmatched_headings=True).assign_heading_levels(
        doc, parsed_pages=pages, outline=outline
    )

    assert len(_headings(doc)) == 6


def test_heading_listed_on_another_page_is_kept():
    # The bookmark of "Discussion" points to the next page, so it matches no heading.
    doc, pages = _paged_doc(
        [
            _section("Introduction"),
            _PARA,
            _subsection("Background"),
            _PARA,
            _RUNNING_HEADER,
            _section("Method"),
            _PARA,
            _section("Discussion"),
            _PARA,
        ]
    )
    outline = [
        *_outline(("Introduction", 0), ("Background", 1), ("Method", 0)),
        _PdfOutlineItem(title="Discussion", level=0, page_no=2),
    ]

    _model(demote_unmatched_headings=True).assign_heading_levels(
        doc, parsed_pages=pages, outline=outline
    )

    assert set(_headings(doc)) == {
        "Introduction",
        "Background",
        "Method",
        "Discussion",
    }


def test_outline_matching_under_half_of_the_headings_demotes_nothing():
    # An outline that matches only a minority of the detected headings is too sparse to trust.
    doc, pages = _paged_doc(
        [
            _section("1 Introduction"),
            _PARA,
            _subsection("1.1 Background"),
            _PARA,
            ("Draft version", 10, "/Times-Roman"),
            _PARA,
            _RUNNING_HEADER,
            _PARA,
            ("Preprint under review", 10, "/Times-Roman"),
            _PARA,
        ]
    )
    outline = _outline(("Introduction", 0), ("Background", 1))

    _model(demote_unmatched_headings=True).assign_heading_levels(
        doc, parsed_pages=pages, outline=outline
    )

    assert len(_headings(doc)) == 5


@pytest.mark.parametrize(
    ("demote", "with_pages"),
    [(False, True), (True, False)],
    ids=["option-off", "no-parsed-pages"],
)
def test_demotion_needs_the_option_and_parsed_pages(demote, with_pages):
    doc, pages = _paged_doc(
        [
            _section("1 Introduction"),
            _PARA,
            _subsection("1.1 Background"),
            _PARA,
            _RUNNING_HEADER,
            _section("2 Method"),
            _PARA,
        ]
    )
    outline = _outline(("Introduction", 0), ("Background", 1), ("Method", 0))

    _model(demote_unmatched_headings=demote).assign_heading_levels(
        doc, parsed_pages=pages if with_pages else None, outline=outline
    )

    assert _RUNNING_HEADER[0] in _headings(doc)


def test_call_collects_parsed_pages_for_demotion():
    # The style fallback is off, yet the demotion still needs the parsed pages of the result.
    doc, pages = _paged_doc(
        [
            _section("1 Introduction"),
            _PARA,
            _subsection("1.1 Background"),
            _PARA,
            _RUNNING_HEADER,
            _section("2 Method"),
            _PARA,
        ]
    )
    conv_res = SimpleNamespace(
        document=doc,
        pages=[SimpleNamespace(page_no=1, parsed_page=pages[1])],
        _pdf_outline=_outline(("Introduction", 0), ("Background", 1), ("Method", 0)),
    )

    out = _model(demote_unmatched_headings=True)(conv_res)

    assert set(_headings(out)) == {"1 Introduction", "1.1 Background", "2 Method"}


@pytest.mark.parametrize("use_style", [True, False], ids=["style-on", "style-off"])
def test_demotion_works_on_the_lines_the_pipeline_retains(use_style):
    # Without generate_parsed_pages=True, the stage sees only what retain_parsed_lines keeps.
    # The style check compares the headings with the body text: with the heading lines alone,
    # the bold headings would set the body face, and the two unmatched lines in the real body
    # face would look like a missing outline level.
    doc, pages = _paged_doc(
        [
            _section("1 Introduction"),
            _PARA,
            _subsection("1.1 Background"),
            _PARA,
            _RUNNING_HEADER,
            _PARA,
            _section("2 Method"),
            _PARA,
            _subsection("2.1 Setup"),
            _PARA,
            ("Draft version", 10, "/Times-Roman"),
            _PARA,
            _section("3 Results"),
            _PARA,
        ]
    )
    page = Page(page_no=1, parsed_page=pages[1])
    page.predictions.layout = LayoutPrediction(
        clusters=[
            Cluster(id=i, label=item.label, bbox=item.prov[0].bbox)
            for i, item in enumerate(doc.texts)
        ]
    )
    model = _model(use_style=use_style, demote_unmatched_headings=True)
    conv_res = SimpleNamespace(
        document=doc,
        pages=[SimpleNamespace(page_no=1, parsed_page=model.retain_parsed_lines(page))],
        _pdf_outline=_outline(
            ("Introduction", 0),
            ("Background", 1),
            ("Method", 0),
            ("Setup", 1),
            ("Results", 0),
        ),
    )

    out = model(conv_res)

    assert set(_headings(out)) == {
        "1 Introduction",
        "1.1 Background",
        "2 Method",
        "2.1 Setup",
        "3 Results",
    }


# ----------------------------------------------------------------------- extraction


def test_extract_outline_from_generated_pdf(tmp_path):
    reportlab_canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    import pypdfium2 as pdfium
    from reportlab.lib.pagesizes import letter

    path = tmp_path / "outlined.pdf"
    c = reportlab_canvas.Canvas(str(path), pagesize=letter)
    for key, title, level, page_text in [
        ("p1", "Chapter 1", 0, "Chapter 1"),
        ("p2", "Section 1.1", 1, "Section 1.1"),
        ("p3", "Chapter 2", 0, "Chapter 2"),
    ]:
        c.bookmarkPage(key)
        c.addOutlineEntry(title, key, level=level)
        c.drawString(72, 720, page_text)
        c.showPage()
    c.save()

    pdoc = pdfium.PdfDocument(str(path))
    items = [(i.title, i.level, i.page_no) for i in extract_outline_from_pdfium(pdoc)]

    assert items == [
        ("Chapter 1", 0, 1),
        ("Section 1.1", 1, 2),
        ("Chapter 2", 0, 3),
    ]


# ------------------------------------------------------------------------- wiring


def test_call_reads_outline_from_conversion_result():
    # __call__ must pull the outline off ConversionResult._pdf_outline, honor use_bookmarks, and
    # reset the transient outline to None once consumed.
    doc = DoclingDocument(name="t")
    doc.add_page(page_no=1, size=Size(width=600, height=800))
    doc.add_heading(text="Alpha", prov=_prov(1, "Alpha", 40))
    doc.add_heading(text="Beta", prov=_prov(1, "Beta", 120))
    conv_res = SimpleNamespace(
        document=doc,
        pages=[],
        _pdf_outline=[
            _PdfOutlineItem(title="Alpha", level=0, page_no=1),
            _PdfOutlineItem(title="Beta", level=1, page_no=1),
        ],
    )

    model = HeadingHierarchyModel(
        options=HeadingHierarchyOptions(
            enabled=True, use_numbering=False, use_style=False
        )
    )
    out = model(conv_res)
    assert [h.level for h in out.texts] == [
        1,
        2,
    ]  # hierarchy comes solely from bookmarks
    assert conv_res._pdf_outline is None  # released after consumption


# --------------------------------------------------------------------- real PDF


# Expected outline tree shared by both backend extractors (pypdfium2 adds page/position).
EXPECTED_OUTLINE = [
    ("PART I - DEFINITIONS", 0),
    ("1. Interpretation", 1),
    ("2. Construction of Terms", 1),
    ("PART II - OBLIGATIONS", 0),
    ("3. Payment Terms", 1),
    ("3.1 Payment Schedule", 2),
    ("4. Termination", 1),
    ("PART III - MISCELLANEOUS", 0),
]


def test_pypdfium_backend_outline_from_sample_pdf():
    # pypdfium2 backend: rich extraction with title, depth, target page and vertical position.
    in_doc = InputDocument(
        path_or_stream=SAMPLE_PDF,
        format=InputFormat.PDF,
        backend=PyPdfiumDocumentBackend,
    )
    outline = in_doc._backend.get_document_outline()

    assert [(o.title, o.level) for o in outline] == EXPECTED_OUTLINE
    assert [o.page_no for o in outline] == [1, 1, 1, 2, 2, 2, 3, 3]
    # XYZ destinations carry a vertical target, captured as a top-left-origin y_top.
    assert all(o.y_top is not None and o.y_top > 0 for o in outline)


def test_docling_parse_native_outline_from_sample_pdf():
    in_doc = InputDocument(
        path_or_stream=SAMPLE_PDF,
        format=InputFormat.PDF,
        backend=ThreadedDoclingParseDocumentBackend,
    )
    try:
        outline = in_doc._backend.get_document_outline()
    finally:
        in_doc._backend.unload()

    assert [(o.title, o.level) for o in outline] == EXPECTED_OUTLINE
    assert [o.page_no for o in outline] == [1, 1, 1, 2, 2, 2, 3, 3]
    assert all(o.y_top is not None and o.y_top > 0 for o in outline)


def test_outline_empty_for_pdf_without_bookmarks(tmp_path):
    # Regression: docling-parse's get_table_of_contents() returns None for PDFs with no
    # outline; the native flattener must return [] rather than crashing on None.children.
    reportlab_canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    import pypdfium2 as pdfium

    path = tmp_path / "no_outline.pdf"
    c = reportlab_canvas.Canvas(str(path))
    c.drawString(72, 720, "No bookmarks here")
    c.showPage()
    c.save()

    pdoc = pdfium.PdfDocument(str(path))
    assert extract_outline_from_pdfium(pdoc) == []

    in_doc = InputDocument(
        path_or_stream=path,
        format=InputFormat.PDF,
        backend=ThreadedDoclingParseDocumentBackend,
    )
    try:
        assert in_doc._backend.get_document_outline() == []
    finally:
        in_doc._backend.unload()


def _pdf_with_outline_dests(path: Path, dests: list[tuple[str, int, str]]) -> None:
    """Write a two-page, 600x800 PDF whose outline entries use the given raw destinations."""
    first, last = 5, 4 + len(dests)
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R /Outlines 3 0 R >>",
        b"<< /Type /Pages /Kids [4 0 R %d 0 R] /Count 2 >>" % (last + 1),
        b"<< /Type /Outlines /First %d 0 R /Last %d 0 R /Count %d >>"
        % (first, last, len(dests)),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] >>",
    ]
    for i, (title, page_obj, view) in enumerate(dests):
        num = first + i
        links = (b" /Prev %d 0 R" % (num - 1) if num > first else b"") + (
            b" /Next %d 0 R" % (num + 1) if num < last else b""
        )
        objs.append(
            b"<< /Title (%s) /Parent 3 0 R%s /Dest [%d 0 R %s] >>"
            % (title.encode(), links, page_obj, view.encode())
        )
    objs.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] >>")

    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for num, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (num, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objs) + 1,
        xref,
    )
    path.write_bytes(bytes(out))


@pytest.mark.parametrize(
    "backend", [PyPdfiumDocumentBackend, ThreadedDoclingParseDocumentBackend]
)
def test_outline_xyz_destination_with_null_top_has_no_position(tmp_path, backend):
    # ``[page /XYZ left null zoom]`` keeps the current top, so the bookmark has no
    # vertical target. pypdfium2 reports the null as 0, which used to become the
    # bottom of the page (y_top == page height).
    path = tmp_path / "null_top.pdf"
    second_page = 5 + 2
    _pdf_with_outline_dests(
        path,
        [
            ("Explicit top", 4, "/XYZ 0 700 0"),
            ("Null top", second_page, "/XYZ null null null"),
        ],
    )
    in_doc = InputDocument(path_or_stream=path, format=InputFormat.PDF, backend=backend)
    try:
        outline = in_doc._backend.get_document_outline()
    finally:
        in_doc._backend.unload()

    assert [(o.title, o.page_no, o.y_top) for o in outline] == [
        ("Explicit top", 1, pytest.approx(100.0)),
        ("Null top", 2, None),
    ]


@pytest.mark.parametrize(
    "backend", [PyPdfiumDocumentBackend, ThreadedDoclingParseDocumentBackend]
)
@pytest.mark.parametrize(
    ("view", "y_top"),
    [
        ("/XYZ 72 700", pytest.approx(100.0)),  # the zoom is left out
        ("/XYZ 0 0 0", pytest.approx(800.0)),  # an explicit 0 is a position
        ("/XYZ 0 null 0", None),
        ("/FitH null", None),
        ("/FitBH null", None),
    ],
)
def test_outline_destination_top(tmp_path, backend, view, y_top):
    path = tmp_path / "destination.pdf"
    _pdf_with_outline_dests(path, [("Target", 4, view)])
    in_doc = InputDocument(path_or_stream=path, format=InputFormat.PDF, backend=backend)
    try:
        [item] = in_doc._backend.get_document_outline()
    finally:
        in_doc._backend.unload()

    assert (item.page_no, item.y_top) == (1, y_top)
