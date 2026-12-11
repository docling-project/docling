# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for links inside a Word document (``TextItem.targets``).

A cross-reference (``REF``, ``PAGEREF``), a ``HYPERLINK \\l`` field and a
``w:hyperlink`` with only a ``w:anchor`` point at a bookmark. The text that links
gets a target to the item that holds the bookmark, with the range of the link
text. Such a link does not split the text into runs.
"""

import time
from pathlib import Path

import pytest
from docling_core.types.doc import (
    ContentLayer,
    DocItemLabel,
    Formatting,
    InlineGroup,
    ListItem,
    RichTableCell,
    SectionHeaderItem,
    TableItem,
    TextItem,
)
from docling_core.types.doc.document import FineRef
from docx import Document
from docx.document import Document as DocxDocument
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.text.paragraph import Paragraph
from pydantic import AnyUrl

from docling.backend.msword_backend import MsWordDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import DoclingDocument, InputDocument

from .test_backend_msword import _docx_with_notes

_W = nsdecls("w")
_NAMESPACES = (
    f"{nsdecls('w', 'r')} "
    'xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml"'
)


def _convert(document: DocxDocument, tmp_path: Path) -> DoclingDocument:
    path = tmp_path / "targets.docx"
    document.save(str(path))
    in_doc = InputDocument(
        path_or_stream=path, format=InputFormat.DOCX, backend=MsWordDocumentBackend
    )
    return in_doc._backend.convert()


def _texts(doc: DoclingDocument) -> dict[str, TextItem]:
    """Return the text items by their text; the tests use each text once."""
    return {item.text: item for item in doc.texts}


def _linked(item: TextItem) -> list[tuple[str, str]]:
    """Return the link text and the target reference of each target of ``item``."""
    return [
        (
            item.text if ref.range is None else item.text[slice(*ref.range)],
            ref.cref,
        )
        for ref in item.targets
    ]


def _bookmark_start(name: str, bookmark_id: int = 0) -> str:
    return f'<w:bookmarkStart {_W} w:id="{bookmark_id}" w:name="{name}"/>'


def _add_bookmarked_run(
    paragraph: Paragraph, name: str, text: str, bookmark_id: int = 0
) -> None:
    """Add a run with ``text`` inside the bookmark ``name``."""
    paragraph._p.append(parse_xml(_bookmark_start(name, bookmark_id)))
    paragraph.add_run(text)
    paragraph._p.append(parse_xml(f'<w:bookmarkEnd {_W} w:id="{bookmark_id}"/>'))


def _complex_field(instruction_parts: list[str], result_xml: str) -> str:
    """Return the runs of a complex field: begin, instruction, separate, result, end."""
    instruction = "".join(
        f'<w:r><w:instrText xml:space="preserve">{part}</w:instrText></w:r>'
        for part in instruction_parts
    )
    return (
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        f"{instruction}"
        '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        f"{result_xml}"
        '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
    )


def _append_xml(paragraph: Paragraph, runs_xml: str) -> None:
    """Append the elements in ``runs_xml`` to the paragraph."""
    wrapper = parse_xml(f"<w:p {_NAMESPACES}>{runs_xml}</w:p>")
    for child in list(wrapper):
        paragraph._p.append(child)


def _text_run(text: str, properties: str = "") -> str:
    run_properties = f"<w:rPr>{properties}</w:rPr>" if properties else ""
    return f'<w:r>{run_properties}<w:t xml:space="preserve">{text}</w:t></w:r>'


def _anchor_link(bookmark: str, runs_xml: str) -> str:
    """Return a hyperlink to a bookmark of the document: an anchor, no relationship."""
    return f'<w:hyperlink w:anchor="{bookmark}">{runs_xml}</w:hyperlink>'


def _add_scope_heading(document: DocxDocument, name: str = "_Ref1") -> None:
    _add_bookmarked_run(document.add_heading("", 1), name, "Scope")


def test_ref_field_and_anchor_hyperlink_point_at_the_bookmarked_heading(tmp_path: Path):
    """The reproduction of docling-core#998: both kinds of link in one paragraph."""
    document = Document()
    _add_scope_heading(document)
    paragraph = document.add_paragraph("See ")
    _append_xml(paragraph, _complex_field([" REF _Ref1 \\h "], _text_run("Scope")))
    paragraph.add_run(" and ")
    _append_xml(paragraph, _anchor_link("_Ref1", _text_run("this section")))
    paragraph.add_run(".")

    doc = _convert(document, tmp_path)

    heading, citing = doc.texts
    assert isinstance(heading, SectionHeaderItem)
    assert heading.text == "Scope"
    assert heading.targets == []
    assert citing.text == "See Scope and this section."
    assert citing.hyperlink is None
    assert citing.targets == [
        FineRef(cref=heading.self_ref, range=(4, 9)),
        FineRef(cref=heading.self_ref, range=(14, 26)),
    ]
    assert _linked(citing) == [
        ("Scope", heading.self_ref),
        ("this section", heading.self_ref),
    ]
    assert not any(isinstance(group, InlineGroup) for group in doc.groups)
    assert doc.export_to_markdown() == "## Scope\n\nSee Scope and this section."


def test_link_before_its_bookmark_is_resolved(tmp_path: Path):
    """A link can precede its bookmark, as a table of contents does."""
    document = Document()
    paragraph = document.add_paragraph("Start at ")
    _append_xml(paragraph, _anchor_link("_Ref1", _text_run("the scope")))
    document.add_paragraph("Some text between the two.")
    _add_scope_heading(document)

    doc = _convert(document, tmp_path)

    texts = _texts(doc)
    citing = texts["Start at the scope"]
    assert citing.targets == [FineRef(cref=texts["Scope"].self_ref, range=(9, 18))]
    assert _linked(citing) == [("the scope", texts["Scope"].self_ref)]


@pytest.mark.parametrize(
    "field_xml",
    [
        pytest.param(
            f'<w:fldSimple w:instr=" REF _Ref1 \\h ">{_text_run("Scope")}</w:fldSimple>',
            id="simple-ref",
        ),
        pytest.param(
            _complex_field([" REF _Ref1 \\h \\* MERGEFORMAT "], _text_run("Scope")),
            id="ref-with-format-switch",
        ),
        pytest.param(
            _complex_field([" PAGEREF _Ref1 \\h "], _text_run("Scope")),
            id="pageref",
        ),
        pytest.param(
            _complex_field([' HYPERLINK \\l "_Ref1" '], _text_run("Scope")),
            id="hyperlink-to-bookmark",
        ),
        pytest.param(
            _complex_field([" HYPER", 'LINK  \\l "_R', 'ef1" '], _text_run("Scope")),
            id="instruction-in-several-runs",
        ),
        pytest.param(
            _complex_field(
                [" REF _Ref1 \\h "],
                f"{_text_run('Sc')}{_text_run('o')}{_text_run('pe')}",
            ),
            id="result-in-several-runs",
        ),
    ],
)
def test_field_result_points_at_the_bookmark(field_xml: str, tmp_path: Path):
    document = Document()
    _add_bookmarked_run(document.add_heading("", 1), "_Ref1", "Chapter one")
    paragraph = document.add_paragraph("See ")
    _append_xml(paragraph, field_xml)
    paragraph.add_run(".")

    doc = _convert(document, tmp_path)

    heading, citing = doc.texts
    assert heading.text == "Chapter one"
    assert citing.text == "See Scope."
    assert citing.hyperlink is None
    assert citing.targets == [FineRef(cref=heading.self_ref, range=(4, 9))]
    assert _linked(citing) == [("Scope", heading.self_ref)]


@pytest.mark.parametrize(
    "field_xml",
    [
        pytest.param(
            _complex_field([" NOTEREF _Ref1 \\h "], _text_run("Scope")),
            id="noteref",
        ),
        pytest.param(
            _complex_field(
                [' HYPERLINK "https://example.com/" \\l "_Ref1" '], _text_run("Scope")
            ),
            id="hyperlink-field-with-address",
        ),
        pytest.param(
            _complex_field([" REF _Missing \\h "], _text_run("Scope")),
            id="ref-without-bookmark",
        ),
        pytest.param(
            _anchor_link("_Missing", _text_run("Scope")),
            id="anchor-without-bookmark",
        ),
    ],
)
def test_text_without_a_bookmark_to_point_at_stays_plain(
    field_xml: str, tmp_path: Path
):
    """No bookmark of the document to point at: the text stays, with no link data."""
    document = Document()
    _add_bookmarked_run(document.add_heading("", 1), "_Ref1", "Chapter one")
    paragraph = document.add_paragraph("See ")
    _append_xml(paragraph, field_xml)
    paragraph.add_run(".")

    doc = _convert(document, tmp_path)

    assert [item.text for item in doc.texts] == ["Chapter one", "See Scope."]
    assert all(item.targets == [] and item.hyperlink is None for item in doc.texts)


def test_link_in_bold_text_does_not_split_the_bold_run(tmp_path: Path):
    """A link has no Markdown form, so a split would only repeat the bold markers."""
    document = Document()
    _add_bookmarked_run(document.add_heading("", 1), "_Term", "Secondary user")
    paragraph = document.add_paragraph()
    paragraph.add_run("Note: See ").bold = True
    _append_xml(paragraph, _anchor_link("_Term", _text_run("secondary user", "<w:b/>")))
    paragraph.add_run(".").bold = True

    doc = _convert(document, tmp_path)

    heading, citing = doc.texts
    assert citing.text == "Note: See secondary user."
    assert citing.formatting == Formatting(bold=True)
    assert citing.targets == [FineRef(cref=heading.self_ref, range=(10, 24))]
    assert _linked(citing) == [("secondary user", heading.self_ref)]
    assert doc.export_to_markdown().endswith("\n\n**Note: See secondary user.**")


def test_link_with_its_own_format_is_its_own_run(tmp_path: Path):
    """The format splits the text, as it does with no link; the run is the link."""
    document = Document()
    _add_scope_heading(document)
    paragraph = document.add_paragraph("See ")
    underlined = _text_run("Scope", '<w:u w:val="single"/>')
    _append_xml(paragraph, _anchor_link("_Ref1", underlined))
    paragraph.add_run(".")

    doc = _convert(document, tmp_path)

    (group,) = [group for group in doc.groups if isinstance(group, InlineGroup)]
    runs = [ref.resolve(doc) for ref in group.children]
    assert [run.text for run in runs] == ["See ", "Scope", "."]
    assert runs[1].formatting == Formatting(underline=True)
    heading = doc.texts[0]
    assert [run.targets for run in runs] == [[], [FineRef(cref=heading.self_ref)], []]


def test_field_result_in_two_formats_gives_a_target_for_each_run(tmp_path: Path):
    """Targets belong to text items, so a link over two runs is on both of them."""
    document = Document()
    _add_scope_heading(document)
    paragraph = document.add_paragraph("See ")
    result = f"{_text_run('Section', '<w:b/>')}{_text_run(' 4')}"
    _append_xml(paragraph, _complex_field([" REF _Ref1 \\r \\h "], result))
    paragraph.add_run(" first.")

    doc = _convert(document, tmp_path)

    heading = doc.texts[0]
    (group,) = [group for group in doc.groups if isinstance(group, InlineGroup)]
    runs = [ref.resolve(doc) for ref in group.children]
    assert [run.text for run in runs] == ["See ", "Section", " 4 first."]
    assert [_linked(run) for run in runs] == [
        [],
        [("Section", heading.self_ref)],
        [(" 4", heading.self_ref)],
    ]
    assert runs[1].targets == [FineRef(cref=heading.self_ref)]
    assert runs[2].targets == [FineRef(cref=heading.self_ref, range=(0, 2))]


def test_external_and_internal_link_in_one_paragraph(tmp_path: Path):
    """The external link is its own run, as before; the internal one is a range."""
    document = Document()
    _add_scope_heading(document)
    paragraph = document.add_paragraph("Read ")
    rel_id = document.part.relate_to(
        "https://example.com/page", RT.HYPERLINK, is_external=True
    )
    _append_xml(
        paragraph, f'<w:hyperlink r:id="{rel_id}">{_text_run("the page")}</w:hyperlink>'
    )
    paragraph.add_run(" and see ")
    _append_xml(paragraph, _anchor_link("_Ref1", _text_run("Scope")))
    paragraph.add_run(".")

    doc = _convert(document, tmp_path)

    heading = doc.texts[0]
    (group,) = [group for group in doc.groups if isinstance(group, InlineGroup)]
    runs = [ref.resolve(doc) for ref in group.children]
    assert [run.text for run in runs] == ["Read ", "the page", " and see Scope."]
    assert [run.hyperlink for run in runs] == [
        None,
        AnyUrl("https://example.com/page"),
        None,
    ]
    assert [run.targets for run in runs] == [
        [],
        [],
        [FineRef(cref=heading.self_ref, range=(9, 14))],
    ]
    assert _linked(runs[2]) == [("Scope", heading.self_ref)]


def test_trimmed_whitespace_before_a_link_moves_its_range(tmp_path: Path):
    """The edges of a paragraph are trimmed; the range still covers the link text."""
    document = Document()
    _add_scope_heading(document)
    paragraph = document.add_paragraph("  ")
    _append_xml(paragraph, _anchor_link("_Ref1", _text_run(" Scope")))
    paragraph.add_run(" is next.  ")

    doc = _convert(document, tmp_path)

    heading, citing = doc.texts
    assert citing.text == "Scope is next."
    assert citing.targets == [FineRef(cref=heading.self_ref, range=(0, 5))]
    assert _linked(citing) == [("Scope", heading.self_ref)]


def test_checkbox_symbol_before_a_link_moves_its_range(tmp_path: Path):
    """The checkbox symbol is removed from the text of a checkbox paragraph."""
    document = Document()
    _add_scope_heading(document)
    paragraph = document.add_paragraph()
    _append_xml(
        paragraph,
        '<w:sdt><w:sdtPr><w14:checkbox><w14:checked w14:val="0"/></w14:checkbox>'
        f"</w:sdtPr><w:sdtContent>{_text_run('☐')}</w:sdtContent></w:sdt>"
        f"{_text_run(' Read ')}{_anchor_link('_Ref1', _text_run('Scope'))}",
    )

    doc = _convert(document, tmp_path)

    heading, citing = doc.texts
    assert citing.label == DocItemLabel.CHECKBOX_UNSELECTED
    assert citing.text == "Read Scope"
    assert citing.targets == [FineRef(cref=heading.self_ref, range=(5, 10))]
    assert _linked(citing) == [("Scope", heading.self_ref)]


def _toc_entry(form: str, bookmark: str, title: str, page: int) -> str:
    """Return a table of contents entry, as Word or as older producers write it."""
    page_number = _complex_field([f" PAGEREF {bookmark} \\h "], _text_run(str(page)))
    content = f"{_text_run(title)}<w:r><w:tab/></w:r>{page_number}"
    if form == "hyperlink-element":
        return (
            f'<w:hyperlink w:anchor="{bookmark}" w:history="1">{content}</w:hyperlink>'
        )
    return _complex_field([f' HYPERLINK \\l "{bookmark}" '], content)


@pytest.mark.parametrize("form", ["hyperlink-element", "hyperlink-field"])
def test_table_of_contents_entry_has_one_target(form: str, tmp_path: Path):
    """An entry holds a nested ``PAGEREF`` field, inside a ``TOC`` field over all entries.

    The ``TOC`` field begins in the first entry and ends in a paragraph after the
    last one. Each entry is one text with one target, not one for the entry and
    one for its page number.
    """
    document = Document()
    first = document.add_paragraph()
    _append_xml(
        first,
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        '<w:r><w:instrText xml:space="preserve"> TOC \\o "1-3" \\h \\z \\u </w:instrText></w:r>'
        '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        + _toc_entry(form, "_Toc1", "Scope", 1),
    )
    _append_xml(document.add_paragraph(), _toc_entry(form, "_Toc2", "Terms", 2))
    _append_xml(document.add_paragraph(), '<w:r><w:fldChar w:fldCharType="end"/></w:r>')
    document.add_paragraph("Text after the table of contents.")
    _add_bookmarked_run(document.add_heading("", 1), "_Toc1", "Scope", 1)
    document.add_paragraph("The scope text.")
    _add_bookmarked_run(document.add_heading("", 1), "_Toc2", "Terms", 2)

    doc = _convert(document, tmp_path)

    texts = _texts(doc)
    assert texts["Scope\t1"].targets == [FineRef(cref=texts["Scope"].self_ref)]
    assert texts["Terms\t2"].targets == [FineRef(cref=texts["Terms"].self_ref)]
    assert isinstance(texts["Scope"], SectionHeaderItem)
    assert isinstance(texts["Terms"], SectionHeaderItem)
    linking = [item.text for item in doc.texts if item.targets]
    assert linking == ["Scope\t1", "Terms\t2"]
    assert not any(isinstance(group, InlineGroup) for group in doc.groups)


def test_external_hyperlink_with_fragment_keeps_its_address(tmp_path: Path):
    """A hyperlink with a relationship is a destination outside the document.

    Its ``w:anchor`` is the fragment of the address, also when the document has
    a bookmark of that name.
    """
    document = Document()
    _add_scope_heading(document, name="scope")
    paragraph = document.add_paragraph("Read ")
    rel_id = document.part.relate_to(
        "https://example.com/page", RT.HYPERLINK, is_external=True
    )
    _append_xml(
        paragraph,
        f'<w:hyperlink r:id="{rel_id}" w:anchor="scope">{_text_run("the page")}</w:hyperlink>',
    )
    paragraph.add_run(".")

    doc = _convert(document, tmp_path)

    link = _texts(doc)["the page"]
    assert link.hyperlink == AnyUrl("https://example.com/page#scope")
    assert link.targets == []


def test_bookmark_between_paragraphs_belongs_to_the_next_paragraph(tmp_path: Path):
    document = Document()
    paragraph = document.add_paragraph("Go to ")
    _append_xml(paragraph, _anchor_link("_Next", _text_run("the end")))
    document.add_paragraph("A paragraph before the bookmark.")
    last = document.add_paragraph("The paragraph after the bookmark.")
    last._p.addprevious(parse_xml(_bookmark_start("_Next")))

    doc = _convert(document, tmp_path)

    texts = _texts(doc)
    target = texts["The paragraph after the bookmark."]
    assert _linked(texts["Go to the end"]) == [("the end", target.self_ref)]


def test_links_and_bookmarks_in_list_items(tmp_path: Path):
    """A list item is the target, also when its runs are in an inline group."""
    document = Document()
    first = document.add_paragraph(style="List Bullet")
    first.add_run("First").bold = True
    _add_bookmarked_run(first, "_Item1", " item")
    second = document.add_paragraph("Same as ", style="List Bullet")
    _append_xml(second, _anchor_link("_Item1", _text_run("the first")))
    second.add_run(" item.")
    third = document.add_paragraph(style="List Bullet")
    _append_xml(third, _complex_field([" REF _Item1 \\h "], _text_run("First item")))

    doc = _convert(document, tmp_path)

    items = [item for item in doc.texts if isinstance(item, ListItem)]
    assert len(items) == 3
    # The runs of the first item have two formats, so they are in an inline group.
    assert items[0].text == ""
    assert isinstance(items[0].children[0].resolve(doc), InlineGroup)
    # A link in the middle of the second item does not split it.
    assert items[1].text == "Same as the first item."
    assert items[1].children == []
    assert items[1].targets == [FineRef(cref=items[0].self_ref, range=(8, 17))]
    assert _linked(items[1]) == [("the first", items[0].self_ref)]
    # The third item is the link text and nothing else.
    assert items[2].text == "First item"
    assert items[2].targets == [FineRef(cref=items[0].self_ref)]


def test_link_in_heading_has_the_range_of_its_text(tmp_path: Path):
    document = Document()
    _add_scope_heading(document)
    heading = document.add_heading("More on ", 2)
    _append_xml(heading, _complex_field([" REF _Ref1 \\h "], _text_run("Scope")))
    heading.add_run(" here")

    doc = _convert(document, tmp_path)

    texts = _texts(doc)
    citing = texts["More on Scope here"]
    assert isinstance(citing, SectionHeaderItem)
    assert citing.targets == [FineRef(cref=texts["Scope"].self_ref, range=(8, 13))]
    assert _linked(citing) == [("Scope", texts["Scope"].self_ref)]


def test_bookmark_in_paragraph_of_runs_points_at_the_inline_group(tmp_path: Path):
    document = Document()
    target = document.add_paragraph("A ")
    target.add_run("bold").bold = True
    _add_bookmarked_run(target, "_Para", " statement.")
    paragraph = document.add_paragraph("See ")
    _append_xml(paragraph, _anchor_link("_Para", _text_run("above")))

    doc = _convert(document, tmp_path)

    texts = _texts(doc)
    group = texts["bold"].parent.resolve(doc)
    assert isinstance(group, InlineGroup)
    assert [ref.resolve(doc).text for ref in group.children] == [
        "A ",
        "bold",
        " statement.",
    ]
    assert _linked(texts["See above"]) == [("above", group.self_ref)]


def test_bookmark_in_plain_table_cell_points_at_the_table(tmp_path: Path):
    """The text of a plain cell is not an item, so the table is the target."""
    document = Document()
    paragraph = document.add_paragraph("See ")
    _append_xml(paragraph, _anchor_link("_Cell", _text_run("the total")))
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Item"
    table.cell(0, 1).text = "Cost"
    table.cell(1, 0).text = "Total"
    _add_bookmarked_run(table.cell(1, 1).paragraphs[0], "_Cell", "42")

    doc = _convert(document, tmp_path)

    (table_item,) = doc.tables
    assert isinstance(table_item, TableItem)
    assert [cell.text for cell in table_item.data.table_cells][-1] == "42"
    assert _linked(_texts(doc)["See the total"]) == [("the total", table_item.self_ref)]


def test_link_to_a_bookmark_of_its_own_paragraph_is_dropped(tmp_path: Path):
    document = Document()
    paragraph = document.add_paragraph()
    _add_bookmarked_run(paragraph, "_Term", "A term")
    paragraph.add_run(" is defined here; ")
    _append_xml(paragraph, _anchor_link("_Term", _text_run("the term")))
    paragraph.add_run(" is used here.")

    doc = _convert(document, tmp_path)

    assert [item.text for item in doc.texts] == [
        "A term is defined here; the term is used here."
    ]
    assert doc.texts[0].targets == []


def test_link_in_footer_points_at_a_body_bookmark(tmp_path: Path):
    """A footer is another part of the package; its links can cite the body."""
    document = Document()
    _add_scope_heading(document)
    document.add_paragraph("The scope text.")
    footer = document.sections[0].footer.paragraphs[0]
    footer.add_run("Back to ")
    _append_xml(footer, _complex_field([" REF _Ref1 \\h "], _text_run("the scope")))

    doc = _convert(document, tmp_path)

    texts = _texts(doc)
    citing = texts["Back to the scope"]
    assert citing.content_layer == ContentLayer.FURNITURE
    assert _linked(citing) == [("the scope", texts["Scope"].self_ref)]


def _convert_notes(footnote_body: str, footnote_rels: str = "") -> DoclingDocument:
    stream = _docx_with_notes(
        footnote_body=footnote_body,
        footnote_rels=footnote_rels,
        body_bookmark="_Claim",
    )
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.DOCX,
        backend=MsWordDocumentBackend,
        filename="notes.docx",
    )
    return in_doc._backend.convert()


def test_links_in_second_paragraph_of_a_footnote(tmp_path: Path):
    """The paragraphs of a note are joined by a space, which moves the ranges.

    A note is read from its own part; its links can cite the body.
    """
    note_body = (
        "<w:p><w:r><w:t>First line.</w:t></w:r></w:p>"
        "<w:p><w:r><w:t xml:space='preserve'>See </w:t></w:r>"
        "<w:hyperlink w:anchor='_Claim'><w:r><w:t>the claim</w:t></w:r></w:hyperlink>"
        "<w:r><w:t xml:space='preserve'> or </w:t></w:r>"
        f"{_complex_field([' REF _Claim '], _text_run('the text'))}</w:p>"
    )

    doc = _convert_notes(note_body)

    texts = _texts(doc)
    claim = texts["This is a claim that needs support"]
    note = texts["First line. See the claim or the text"]
    assert note.label == DocItemLabel.FOOTNOTE
    assert note.content_layer == ContentLayer.FURNITURE
    assert note.targets == [
        FineRef(cref=claim.self_ref, range=(16, 25)),
        FineRef(cref=claim.self_ref, range=(29, 37)),
    ]
    assert _linked(note) == [
        ("the claim", claim.self_ref),
        ("the text", claim.self_ref),
    ]


def test_link_in_footnote_with_an_external_hyperlink(tmp_path: Path):
    """An external hyperlink makes the note a group of runs.

    The first run of the second paragraph starts with the joining space.
    """
    note_body = (
        "<w:p><w:r><w:t xml:space='preserve'>From </w:t></w:r>"
        "<w:hyperlink r:id='rIdNote1'><w:r><w:t>the source</w:t></w:r></w:hyperlink>"
        "</w:p><w:p><w:r><w:t xml:space='preserve'>See </w:t></w:r>"
        "<w:hyperlink w:anchor='_Claim'><w:r><w:t>the claim</w:t></w:r></w:hyperlink>"
        "<w:r><w:t>.</w:t></w:r></w:p>"
    )
    note_rels = (
        f'<Relationship Id="rIdNote1" Type="{RT.HYPERLINK}" '
        'Target="https://example.org/note" TargetMode="External"/>'
    )

    doc = _convert_notes(note_body, note_rels)

    texts = _texts(doc)
    claim = texts["This is a claim that needs support"]
    assert texts["the source"].hyperlink == AnyUrl("https://example.org/note")
    citing = texts[" See the claim."]
    assert citing.label == DocItemLabel.FOOTNOTE
    assert citing.targets == [FineRef(cref=claim.self_ref, range=(5, 14))]
    assert _linked(citing) == [("the claim", claim.self_ref)]


# Links in table cells. The text of a plain cell is not an item, so a cell with
# a link to a bookmark is read as a rich cell: its text item holds the target.


def _add_link_table(document: DocxDocument, cell_xml: str) -> None:
    """Add a table whose last cell holds ``cell_xml``; the other cells are plain."""
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Item"
    table.cell(0, 1).text = "Where"
    table.cell(1, 0).text = "Terms"
    _append_xml(table.cell(1, 1).paragraphs[0], cell_xml)


@pytest.mark.parametrize(
    ("cell_xml", "cell_text", "link_range"),
    [
        pytest.param(
            f"{_text_run('See ')}{_anchor_link('_Ref1', _text_run('Section 2'))}",
            "See Section 2",
            (4, 13),
            id="anchor-hyperlink",
        ),
        pytest.param(
            _complex_field([" REF _Ref1 \\h "], _text_run("Section 2")),
            "Section 2",
            None,
            id="field-is-the-whole-cell",
        ),
    ],
)
def test_link_in_plain_table_cell_makes_the_cell_rich(
    cell_xml: str, cell_text: str, link_range: tuple[int, int] | None, tmp_path: Path
):
    document = Document()
    _add_bookmarked_run(document.add_heading("", 1), "_Ref1", "Section 2")
    _add_link_table(document, cell_xml)

    doc = _convert(document, tmp_path)

    heading = doc.texts[0]
    assert isinstance(heading, SectionHeaderItem)
    (table_item,) = doc.tables
    cells = table_item.data.table_cells
    assert [cell.text for cell in cells] == ["Item", "Where", "Terms", cell_text]
    assert [isinstance(cell, RichTableCell) for cell in cells] == [
        False,
        False,
        False,
        True,
    ]
    (citing,) = [
        item for item, _level in doc.iterate_items(root=cells[3].ref.resolve(doc))
    ]
    assert citing.text == cell_text
    assert citing.targets == [FineRef(cref=heading.self_ref, range=link_range)]
    assert _linked(citing) == [("Section 2", heading.self_ref)]
    assert [item.text for item in doc.texts] == ["Section 2", cell_text]


@pytest.mark.parametrize(
    "cell_xml",
    [
        pytest.param(
            f"{_text_run('See ')}{_anchor_link('_Missing', _text_run('Section 2'))}",
            id="anchor-without-bookmark",
        ),
        pytest.param(
            _bookmark_start("_Cell", 5)
            + _text_run("Total; see ")
            + _anchor_link("_Cell", _text_run("this cell")),
            id="bookmark-in-the-same-paragraph",
        ),
        pytest.param(
            _complex_field([" NOTEREF _Ref1 \\h "], _text_run("Section 2")),
            id="noteref",
        ),
    ],
)
def test_table_cell_without_a_link_to_another_paragraph_stays_plain(
    cell_xml: str, tmp_path: Path
):
    document = Document()
    _add_bookmarked_run(document.add_heading("", 1), "_Ref1", "Section 2")
    _add_link_table(document, cell_xml)

    doc = _convert(document, tmp_path)

    (table_item,) = doc.tables
    assert not any(
        isinstance(cell, RichTableCell) for cell in table_item.data.table_cells
    )
    assert [item.text for item in doc.texts] == ["Section 2"]


def test_bookmark_in_rich_table_cell_points_at_the_text_of_the_cell(tmp_path: Path):
    """A cell with formatted text has a text item, a closer target than the table."""
    document = Document()
    paragraph = document.add_paragraph("See ")
    _append_xml(paragraph, _anchor_link("_Cell", _text_run("the total")))
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Item"
    table.cell(0, 1).text = "Cost"
    table.cell(1, 0).text = "Total"
    total = table.cell(1, 1).paragraphs[0]
    _add_bookmarked_run(total, "_Cell", "42")
    total.runs[0].bold = True

    doc = _convert(document, tmp_path)

    texts = _texts(doc)
    (table_item,) = doc.tables
    assert isinstance(table_item.data.table_cells[3], RichTableCell)
    assert texts["42"].formatting == Formatting(bold=True)
    assert _linked(texts["See the total"]) == [("the total", texts["42"].self_ref)]


# Cost of the scans on a crafted part


def test_link_scans_are_linear_in_a_crafted_part(tmp_path: Path):
    """Many bookmarks outside a paragraph, and many fields that do not end, must
    not take quadratic time: a DOCX file can come from an unknown source.
    """
    document = Document()
    _add_scope_heading(document)
    path = tmp_path / "scan.docx"
    document.save(str(path))
    in_doc = InputDocument(
        path_or_stream=path, format=InputFormat.DOCX, backend=MsWordDocumentBackend
    )
    backend = in_doc._backend
    backend._scan_internal_links(backend.docx_obj)
    count = 20_000

    # No paragraph follows the bookmarks, so each search would go to the end.
    loose_bookmarks = parse_xml(
        f"<w:body {_W}>"
        + "".join(
            f'<w:bookmarkStart w:id="{index}" w:name="loose{index}"/>'
            for index in range(count)
        )
        + "".join(f'<w:bookmarkEnd w:id="{index}"/>' for index in range(count))
        + "</w:body>"
    )
    start = time.perf_counter()
    backend._scan_bookmarks(loose_bookmarks)
    assert time.perf_counter() - start < 2.0
    assert set(backend._bookmark_paragraphs) == {"_Ref1"}

    open_fields = parse_xml(
        f"<w:p {_W}>"
        + '<w:r><w:fldChar w:fldCharType="begin"/></w:r>' * count
        + _text_run("x") * count
        + "</w:p>"
    )
    start = time.perf_counter()
    backend._scan_field_links(open_fields)
    assert time.perf_counter() - start < 2.0
    assert backend._field_links == {}
