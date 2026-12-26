# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for Word heading detection via ``w:outlineLvl``.

The level can be carried by the paragraph's style or set directly on the
paragraph itself; both are covered here.

Kept separate from ``test_backend_msword.py`` so that file stays under the
repository's per-file line limit.
"""

from pathlib import Path

import pytest
from docling_core.types.doc import ListItem, SectionHeaderItem
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from docling.chunking import HierarchicalChunker
from docling.datamodel.backend_options import MsWordBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, WordFormatOption


def _set_outline_level(style, outline_lvl: int):
    """Pin an explicit ``w:outlineLvl`` onto an existing paragraph style."""
    lvl = OxmlElement("w:outlineLvl")
    lvl.set(qn("w:val"), str(outline_lvl))
    style.element.get_or_add_pPr().append(lvl)
    return style


def _set_paragraph_outline_level(paragraph, outline_lvl: int):
    """Pin an explicit ``w:outlineLvl`` directly onto an existing paragraph."""
    lvl = OxmlElement("w:outlineLvl")
    lvl.set(qn("w:val"), str(outline_lvl))
    paragraph._p.get_or_add_pPr().append(lvl)
    return paragraph


def _add_decimal_numbering(doc, num_id: int):
    """Add a one-level decimal numbering definition and return its numId."""
    numbering = doc.part.numbering_part.element

    abstract = OxmlElement("w:abstractNum")
    abstract.set(qn("w:abstractNumId"), str(num_id))
    lvl = OxmlElement("w:lvl")
    lvl.set(qn("w:ilvl"), "0")
    for tag, val in (("w:start", "1"), ("w:numFmt", "decimal"), ("w:lvlText", "%1")):
        el = OxmlElement(tag)
        el.set(qn("w:val"), val)
        lvl.append(el)
    abstract.append(lvl)
    numbering.insert(0, abstract)

    num = OxmlElement("w:num")
    num.set(qn("w:numId"), str(num_id))
    ref = OxmlElement("w:abstractNumId")
    ref.set(qn("w:val"), str(num_id))
    num.append(ref)
    numbering.append(num)
    return num_id


def _set_paragraph_numbering(paragraph, num_id: int, ilvl: int = 0):
    """Pin ``w:numPr`` directly onto a paragraph."""
    pPr = paragraph._p.get_or_add_pPr()
    numPr = OxmlElement("w:numPr")
    ilvl_el = OxmlElement("w:ilvl")
    ilvl_el.set(qn("w:val"), str(ilvl))
    numPr.append(ilvl_el)
    num_el = OxmlElement("w:numId")
    num_el.set(qn("w:val"), str(num_id))
    numPr.append(num_el)
    pPr.append(numPr)


def _add_style_with_outline_level(doc, style_id: str, name: str, outline_lvl: int):
    """Register a paragraph style carrying an explicit ``w:outlineLvl``."""
    style = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    style.element.set(qn("w:styleId"), style_id)
    return _set_outline_level(style, outline_lvl)


def _markdown(doc, tmp_path, name: str) -> str:
    docx_path = tmp_path / f"{name}.docx"
    doc.save(str(docx_path))
    converter = DocumentConverter(allowed_formats=[InputFormat.DOCX])
    return converter.convert(docx_path).document.export_to_markdown()


def test_localized_heading_styles_are_detected_via_outline_level(tmp_path):
    """A heading style named in another language must still parse as a heading.

    LibreOffice writes the *localized* style id and name when it converts a
    legacy ``.doc`` (a Czech document arrives as ``w:styleId="Nadpis1"`` with
    ``w:name w:val="Nadpis [1]"`` and no ``basedOn``), but it always records the
    level in ``w:outlineLvl``. Detection used to key solely off the substring
    "heading", so every heading in such a document was emitted as body text and
    the whole section hierarchy was lost.
    """

    def build(localized: bool) -> str:
        doc = Document()
        if localized:
            first = _add_style_with_outline_level(doc, "Nadpis1", "Nadpis [1]", 0)
            second = _add_style_with_outline_level(doc, "Nadpis2", "Nadpis [2]", 1)
        else:
            first = doc.styles["Heading 1"]
            second = doc.styles["Heading 2"]

        doc.add_paragraph("Uvod do problematiky").style = first
        doc.add_paragraph("Body text under the first heading.")
        doc.add_paragraph("Podrobnosti").style = second
        doc.add_paragraph("More body text.")

        name = "localized" if localized else "english"
        return _markdown(doc, tmp_path, name)

    localized = build(localized=True)

    # Naming the styles in Czech may not change the structure of the output.
    assert localized == build(localized=False)

    lines = [line for line in localized.splitlines() if line.strip()]
    assert lines == [
        "## Uvod do problematiky",
        "Body text under the first heading.",
        "### Podrobnosti",
        "More body text.",
    ]


def test_body_text_outline_level_is_not_promoted_to_a_heading(tmp_path):
    """``w:outlineLvl`` 9 means "body text" and must not create a heading.

    Only 0-8 denote heading levels 1-9 in OOXML, so a style pinned to 9 has to
    keep flowing through the regular text path.
    """
    doc = Document()
    style = _add_style_with_outline_level(doc, "BodyPinned", "Body Pinned", 9)
    doc.add_paragraph("Not a heading at all").style = style

    markdown = _markdown(doc, tmp_path, "body_level")

    assert "Not a heading at all" in markdown
    assert "#" not in markdown


def test_title_style_is_not_reclassified_as_a_heading(tmp_path):
    """A ``Title`` style keeps its own branch even when it carries an outline level.

    Word's built-in ``Title`` style defines no ``w:outlineLvl``, but a document
    may still pin one onto it; that must not turn the title into a heading.
    """

    def build(pinned: bool) -> str:
        doc = Document()
        if pinned:
            _set_outline_level(doc.styles["Title"], 0)
        doc.add_paragraph("The document title").style = doc.styles["Title"]
        doc.add_paragraph("Body text.")
        return _markdown(doc, tmp_path, "title_pinned" if pinned else "title_plain")

    assert build(pinned=True) == build(pinned=False)


def test_heading_style_with_the_body_text_sentinel_falls_back_to_its_name(tmp_path):
    """``w:outlineLvl`` 9 does not yield a level-10 heading on a heading style.

    The sentinel is outside the 1-9 range, so the level has to keep coming from
    the style name.
    """

    def build(pinned: bool) -> str:
        doc = Document()
        style = doc.styles.add_style("Custom Heading 3", WD_STYLE_TYPE.PARAGRAPH)
        style.element.set(qn("w:styleId"), "Heading3Alt")
        if pinned:
            _set_outline_level(style, 9)
        doc.add_paragraph("Section title").style = style
        return _markdown(doc, tmp_path, "sentinel" if pinned else "unpinned")

    pinned = build(pinned=True)
    assert pinned == build(pinned=False)
    assert pinned.strip().startswith("#")


@pytest.fixture()
def mixed_heading_docx(tmp_path):
    """A document mixing name-based and outline-level-only heading styles.

    Contains:
    - A paragraph using the built-in ``Heading 1`` style (name-based detection).
    - Two paragraphs using a custom ``Level3`` style that carries ``w:outlineLvl``
      but has no 'heading' substring in its name (outline-level-only detection):
      a short clause label and a long clause body.
    - A plain body paragraph with no special style.
    """
    doc = Document()

    doc.add_paragraph("Chapter One").style = doc.styles["Heading 1"]

    level3 = doc.styles.add_style("Level3", WD_STYLE_TYPE.PARAGRAPH)
    _set_outline_level(level3, 2)
    doc.add_paragraph("1.1 Definitions", style="Level3")
    doc.add_paragraph(
        '"Work" means any result of the Supplier\'s activity created in the performance of the '
        "Modifications under this Agreement which meets the criteria of a work protected by the "
        "Copyright Act, including all documentation and source code relating to it.",
        style="Level3",
    )

    doc.add_paragraph("Plain body paragraph.")

    docx_path = tmp_path / "mixed_headings.docx"
    doc.save(str(docx_path))
    return docx_path


def _convert_with_option(docx_path, *, use_outline_level: bool) -> str:
    converter = DocumentConverter(
        allowed_formats=[InputFormat.DOCX],
        format_options={
            InputFormat.DOCX: WordFormatOption(
                backend_options=MsWordBackendOptions(
                    use_outline_level_for_headings=use_outline_level
                )
            )
        },
    )
    return converter.convert(docx_path).document.export_to_markdown()


def test_use_outline_level_for_headings_enabled_promotes_outline_paragraphs(
    mixed_heading_docx,
):
    """`use_outline_level_for_headings=True` promotes outline-only styles to headings.

    With the default setting, paragraphs whose style carries `w:outlineLvl` but
    no 'heading' name signal are also classified as headings. This is the
    documented known limitation for documents that use the outline level only
    for TOC participation.
    """
    md = _convert_with_option(mixed_heading_docx, use_outline_level=True)

    # Name-based heading still detected.
    assert "## Chapter One" in md
    # Outline-level-only paragraphs are promoted to headings.
    assert "### 1.1 Definitions" in md
    assert '### "Work" means' in md


def test_use_outline_level_for_headings_disabled_suppresses_localized_headings(
    tmp_path,
):
    """`use_outline_level_for_headings=False` turns localized headings into plain text.

    Localized heading styles (e.g. Czech `Nadpis1` from LibreOffice) have no
    'heading' substring in their name and rely entirely on `w:outlineLvl` for
    detection. Disabling the option suppresses that promotion, so the paragraphs
    are emitted as plain text rather than headings.
    """
    doc = Document()
    nadpis1 = _add_style_with_outline_level(doc, "Nadpis1", "Nadpis [1]", 0)
    doc.add_paragraph("Uvod do problematiky").style = nadpis1
    doc.add_paragraph("Body text under the heading.")

    docx_path = tmp_path / "localized_off.docx"
    doc.save(str(docx_path))

    md = _convert_with_option(docx_path, use_outline_level=False)

    assert "#" not in md
    assert "Uvod do problematiky" in md
    assert "Body text under the heading." in md


def test_use_outline_level_for_headings_disabled_keeps_body_prose_as_text(
    mixed_heading_docx,
):
    """`use_outline_level_for_headings=False` keeps outline-only paragraphs as text.

    Disabling the fallback suppresses heading promotion for styles that carry
    `w:outlineLvl` without a name-based signal, while name-based heading
    detection (e.g. the built-in ``Heading 1``) continues to work normally.
    """
    md = _convert_with_option(mixed_heading_docx, use_outline_level=False)

    # Name-based heading is unaffected by disabling the fallback.
    assert "## Chapter One" in md
    # Outline-level-only paragraphs remain as plain text.
    assert "### 1.1 Definitions" not in md
    assert "1.1 Definitions" in md
    assert '### "Work" means' not in md
    assert '"Work" means' in md
    assert "Plain body paragraph." in md


def test_outline_level_on_the_paragraph_is_detected_without_a_heading_style(tmp_path):
    doc = Document()
    para = doc.add_paragraph("Larger channel bandwidth")
    _set_paragraph_outline_level(para, 1)
    doc.add_paragraph("Body text.")

    markdown = _markdown(doc, tmp_path, "paragraph_level")

    lines = [line for line in markdown.splitlines() if line.strip()]
    assert lines == ["### Larger channel bandwidth", "Body text."]


def test_numbered_paragraph_with_outline_level_is_a_heading_not_a_list_item(tmp_path):
    """The #3312 shape: ``w:numPr`` and ``w:outlineLvl`` on a paragraph with no style.

    Without the paragraph-level outline level the label is not ``Heading``, so
    the numbering sends the paragraph to the list branch.
    """
    doc = Document()
    num_id = _add_decimal_numbering(doc, 90)
    for text in ("Introduction", "Discussion"):
        para = doc.add_paragraph(text)
        _set_paragraph_numbering(para, num_id)
        _set_paragraph_outline_level(para, 0)
        doc.add_paragraph("Body text.")

    markdown = _markdown(doc, tmp_path, "numbered_paragraph_level")

    lines = [line for line in markdown.splitlines() if line.strip()]
    assert lines == [
        "## 1 Introduction",
        "Body text.",
        "## 2 Discussion",
        "Body text.",
    ]


def test_empty_headings_preserve_parent_chunk_headings_and_list(tmp_path: Path):
    """Empty headings emit no header and keep parent, chunk headings, and list."""
    doc = Document()
    doc.add_heading("Introduction", level=1)
    doc.add_heading("", level=2)
    doc.add_heading("   ", level=2)
    doc.add_paragraph("Body text.")
    doc.add_paragraph("Item 1", style="List Bullet")
    doc.add_heading("", level=2)
    doc.add_paragraph("Item 2", style="List Bullet")

    docx_path = tmp_path / "empty_headings.docx"
    doc.save(str(docx_path))

    converter = DocumentConverter(allowed_formats=[InputFormat.DOCX])
    converted = converter.convert(docx_path).document
    headers = [item for item in converted.texts if isinstance(item, SectionHeaderItem)]
    assert [h.text for h in headers] == ["Introduction"]

    body = next(item for item in converted.texts if item.text == "Body text.")
    assert body.parent is not None
    assert body.parent.resolve(converted).text == "Introduction"

    chunks = list(HierarchicalChunker().chunk(converted))
    assert chunks
    assert all(c.meta.headings == ["Introduction"] for c in chunks)

    list_items = [item for item in converted.texts if isinstance(item, ListItem)]
    assert [li.text for li in list_items] == ["Item 1", "Item 2"]
    assert list_items[0].parent is not None
    assert list_items[0].parent == list_items[1].parent


def test_empty_numbered_headings_do_not_advance_numbering(tmp_path: Path):
    """Empty numbered headings do not advance heading counters."""
    doc = Document()
    num_id = _add_decimal_numbering(doc, 90)
    for text in ("First", "", "   ", "Second"):
        p = doc.add_heading(text, level=1)
        _set_paragraph_numbering(p, num_id)

    docx_path = tmp_path / "empty_numbered_headings.docx"
    doc.save(str(docx_path))

    converter = DocumentConverter(allowed_formats=[InputFormat.DOCX])
    converted = converter.convert(docx_path).document
    headers = [item for item in converted.texts if isinstance(item, SectionHeaderItem)]
    assert [h.text for h in headers] == ["1 First", "2 Second"]


def test_libreoffice_title_and_subtitle_with_generic_heading_base(tmp_path: Path):
    """LibreOffice derives both styles from a level-less Heading style."""
    doc = Document()
    base = doc.styles.add_style("Heading", WD_STYLE_TYPE.PARAGRAPH)
    for style in ("Title", "Subtitle"):
        doc.styles[style].base_style = base
        doc.add_paragraph(f"Document {style}", style=style)
    section = doc.styles.add_style("Section", WD_STYLE_TYPE.PARAGRAPH)
    section.base_style = doc.styles["Heading 1"]
    doc.add_paragraph("First section", style=section)
    path = tmp_path / "generic-heading.docx"
    doc.save(str(path))
    result = (
        DocumentConverter(allowed_formats=[InputFormat.DOCX]).convert(path).document
    )

    assert [item.label.value for item in result.texts] == [
        "title",
        "text",
        "section_header",
    ]
    assert result.export_to_markdown().splitlines() == [
        "# Document Title",
        "",
        "Document Subtitle",
        "",
        "## First section",
    ]


@pytest.mark.parametrize("style_id", ["Heading", "SectionBase"])
def test_heading_level_from_base_style_name(tmp_path: Path, style_id: str):
    """A base style's name can supply the level when its ID does not."""
    doc = Document()
    doc.styles["Heading 2"].delete()
    base = doc.styles.add_style("Heading 2", WD_STYLE_TYPE.PARAGRAPH)
    base.element.set(qn("w:styleId"), style_id)
    section = doc.styles.add_style("Section", WD_STYLE_TYPE.PARAGRAPH)
    section.base_style = base
    doc.add_paragraph("Subsection", style=section)

    assert _markdown(doc, tmp_path, "base_name").strip() == "### Subsection"
