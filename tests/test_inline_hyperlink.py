# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for keeping the links of single words in documents converted from PDF."""

from pathlib import Path

import pypdfium2 as pdfium
import pytest
from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
)
from docling_core.types.doc.document import InlineGroup
from pydantic import AnyUrl

from docling.backend.docling_parse_backend import ThreadedDoclingParseDocumentBackend
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    InlineHyperlinkOptions,
    PdfPipelineOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.models.stages.inline_hyperlink.inline_hyperlink_model import (
    InlineHyperlinkModel,
    LinkedPage,
    _LinkedPageCache,
)
from docling.utils import pdf_char_geometry
from docling.utils.pdf_char_geometry import (
    PdfChar,
    PdfLink,
    PdfPageChars,
    open_pdf,
    read_page_chars,
    read_page_links,
)

DEMO, DECK, BLOG = (f"https://example.com/{n}" for n in ("demo", "deck", "blog"))
_LINE = (700, "Resources: Demo, Pitch Deck, Blog")
_LINKS = [
    ("[113 698 146 712]", DEMO),
    ("[153 698 211 712]", DECK),
    ("[218 698 244 712]", BLOG),
]


def _write_pdf(
    path: Path,
    lines: list[tuple[int, str]],
    links: list[tuple[str, str]],
    page: str = "/MediaBox [0 0 612 792]",
) -> Path:
    """Write a page of 12 pt Helvetica lines and links, as (/Rect and more, URI)."""
    text = " ".join(f"1 0 0 1 50 {y} Tm ({line}) Tj" for y, line in lines)
    stream = f"BT /F1 12 Tf {text} ET"
    annots = " ".join(f"{6 + i} 0 R" for i in range(len(links)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R {page} /Contents 4 0 R /Annots [{annots}] "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        *(
            f"<< /Type /Annot /Subtype /Link /Rect {rect} "
            f"/A << /S /URI /URI ({uri}) >> >>"
            for rect, uri in links
        ),
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    path.write_bytes(out)
    return path


def _document(text: str, *, list_item: bool = False, hyperlink=None) -> DoclingDocument:
    """A document with one text item, whose box holds everything on the test pages."""
    document = DoclingDocument(name="test")
    document.add_page(page_no=1, size=Size(width=612, height=792))
    prov = ProvenanceItem(
        page_no=1,
        charspan=(0, len(text)),
        bbox=BoundingBox(l=0, b=0, r=800, t=900, coord_origin=CoordOrigin.BOTTOMLEFT),
    )
    if list_item:
        document.add_list_item(
            text, prov=prov, parent=document.add_list_group(), hyperlink=hyperlink
        )
    else:
        document.add_text(DocItemLabel.TEXT, text, prov=prov, hyperlink=hyperlink)
    return document


def _apply(document: DoclingDocument, pdf_path: Path) -> DoclingDocument:
    model = InlineHyperlinkModel(InlineHyperlinkOptions(enabled=True))
    with open_pdf(pdf_path) as pdf:
        page = LinkedPage(read_page_chars(pdf, 0), read_page_links(pdf, 0))
        model.link_items(document, lambda page_no: page, lambda page_no: True)
    return document


def test_keeps_every_link_of_a_paragraph_on_its_own_words(tmp_path):
    pdf = _write_pdf(tmp_path / "a.pdf", [_LINE], _LINKS)
    document = _apply(_document(_LINE[1]), pdf)

    assert document.export_to_markdown() == (
        f"Resources: [Demo]({DEMO}), [Pitch Deck]({DECK}), [Blog]({BLOG})"
    )
    # Each run is located by its own characters.
    demo = next(t for t in document.texts if t.text == "Demo")
    assert demo.prov[0].bbox.l == pytest.approx(113, abs=2)
    assert demo.prov[0].bbox.r == pytest.approx(146, abs=2)


def test_link_over_most_of_a_paragraph_does_not_claim_the_rest(tmp_path):
    line = (700, "The full documentation is online, see also Blog")
    links = [("[50 698 218 712]", DEMO)]
    pdf = _write_pdf(tmp_path / "a.pdf", [line], links)
    # Page assembly gives the paragraph a link that covers at least half of it.
    document = _apply(_document(line[1], hyperlink=AnyUrl(DEMO)), pdf)

    assert document.export_to_markdown() == (
        f"[The full documentation is online]({DEMO}), see also Blog"
    )


def test_fully_linked_paragraph_stays_one_item(tmp_path):
    pdf = _write_pdf(tmp_path / "a.pdf", [_LINE], [("[45 695 300 715]", DEMO)])
    document = _apply(_document(_LINE[1]), pdf)

    assert [(t.text, str(t.hyperlink)) for t in document.texts] == [(_LINE[1], DEMO)]
    assert not document.groups


def test_wrapped_link_uses_its_quads_not_the_box_around_them(tmp_path):
    lines = [(700, "Please read the user"), (685, "guide before you start")]
    quads = "/QuadPoints [135 712 165 712 135 698 165 698 50 697 82 697 50 683 82 683]"
    pdf = _write_pdf(tmp_path / "a.pdf", lines, [(f"[50 683 165 712] {quads}", DEMO)])
    document = _apply(_document("Please read the user guide before you start"), pdf)

    assert document.export_to_markdown() == (
        f"Please read the [user guide]({DEMO}) before you start"
    )


def test_list_item_keeps_its_place(tmp_path):
    pdf = _write_pdf(tmp_path / "a.pdf", [_LINE], _LINKS[:1])
    document = _apply(_document(_LINE[1], list_item=True), pdf)

    assert document.export_to_markdown() == (
        f"- Resources: [Demo]({DEMO}), Pitch Deck, Blog"
    )


def test_links_part_of_a_text_without_spaces():
    text = "詳見使用手冊說明"
    chars = [
        PdfChar(
            text=ch,
            left=50 + 12 * i,
            bottom=698,
            right=62 + 12 * i,
            top=710,
            baseline=700,
            size=12,
            horizontal=True,
        )
        for i, ch in enumerate(text)
    ]
    size = Size(width=612, height=792)
    page = LinkedPage(
        PdfPageChars(chars=chars, rotation=0, display_size=size, origin=(0, 0)),
        [PdfLink(uri=DEMO, boxes=((74, 696, 122, 712),))],
    )
    document = _document(text)
    InlineHyperlinkModel(InlineHyperlinkOptions(enabled=True)).link_items(
        document, lambda page_no: page, lambda page_no: True
    )

    assert document.export_to_markdown() == f"詳見[使用手冊]({DEMO})說明"


def test_links_are_matched_on_a_rotated_page(tmp_path):
    page = "/MediaBox [0 0 612 792] /Rotate 90"
    pdf = _write_pdf(tmp_path / "a.pdf", [_LINE], _LINKS[:1], page)
    document = _apply(_document(_LINE[1]), pdf)

    assert document.export_to_markdown() == (
        f"Resources: [Demo]({DEMO}), Pitch Deck, Blog"
    )


def test_link_is_kept_when_its_text_cannot_be_matched(tmp_path):
    """PDFium lists the lines of a rotated page last to first, so one is not matched."""
    lines = [
        _LINE,
        *((700 - 14 * i, "Plain words fill this line " * 2) for i in (1, 2, 3, 4, 5)),
    ]
    page = "/MediaBox [0 0 612 792] /Rotate 90"
    pdf = _write_pdf(tmp_path / "a.pdf", lines, _LINKS[:1], page)
    text = " ".join(line.strip() for _, line in lines)
    document = _apply(_document(text, hyperlink=AnyUrl(BLOG)), pdf)

    assert [(t.text, str(t.hyperlink)) for t in document.texts] == [(text, BLOG)]


def test_link_boxes_of_a_page_are_limited(tmp_path, monkeypatch):
    """A small file can repeat links and quads, and each box is tested on all characters."""
    monkeypatch.setattr(pdf_char_geometry, "MAX_PAGE_LINK_BOXES", 3)
    quad = "50 712 80 712 50 698 80 698 "
    link = (f"[50 698 80 712] /QuadPoints [{quad * 2}]", DEMO)
    pdf_path = _write_pdf(tmp_path / "a.pdf", [_LINE], [link] * 3)

    with open_pdf(pdf_path) as pdf:
        assert [len(link.boxes) for link in read_page_links(pdf, 0)] == [2, 1]


def test_link_with_a_very_long_uri_is_ignored(tmp_path):
    """Annotations can share one long URI, and each would keep a copy of it."""
    links = [("[50 698 80 712]", DEMO + "a" * 2048), _LINKS[1]]
    pdf_path = _write_pdf(tmp_path / "a.pdf", [_LINE], links)

    with open_pdf(pdf_path) as pdf:
        assert [link.uri for link in read_page_links(pdf, 0)] == [DECK]


def test_run_after_a_page_break_is_located_on_its_own_page(tmp_path):
    """The second page has no links, but its characters locate the text after the break."""
    first, second = "Read the manual before you start any work here, then", "follow it"
    pages = [
        _write_pdf(tmp_path / "a.pdf", [(700, first)], [("[102 698 141 712]", DEMO)]),
        _write_pdf(tmp_path / "b.pdf", [(700, second)], []),
    ]
    joined = pdfium.PdfDocument.new()
    for page in pages:
        joined.import_pages(pdfium.PdfDocument(page))
    joined.save(tmp_path / "joined.pdf")

    document = _document(f"{first} {second}")
    document.add_page(page_no=2, size=Size(width=612, height=792))
    prov = document.texts[0].prov
    prov.append(prov[0].model_copy(update={"page_no": 2}))
    with open_pdf(tmp_path / "joined.pdf") as pdf:
        cache = _LinkedPageCache(pdf)
        model = InlineHyperlinkModel(InlineHyperlinkOptions(enabled=True))
        model.link_items(document, cache.get, cache.has_links)

    last = document.texts[-1]
    assert last.text.endswith("then follow it")
    assert [p.page_no for p in last.prov] == [1, 2]


def test_text_without_links_is_unchanged(tmp_path):
    pdf = _write_pdf(tmp_path / "a.pdf", [_LINE], [("[50 100 90 120]", DEMO)])
    document = _document(_LINE[1])
    before = document.export_to_dict()

    assert _apply(document, pdf).export_to_dict() == before


@pytest.mark.ml_pdf_model
@pytest.mark.parametrize(
    "backend", [ThreadedDoclingParseDocumentBackend, PyPdfiumDocumentBackend]
)
@pytest.mark.parametrize(
    "page",
    [
        pytest.param("/MediaBox [0 0 612 792]", id="plain"),
        pytest.param("/MediaBox [0 0 700 900] /CropBox [40 60 652 852]", id="cropped"),
    ],
)
def test_pipeline_keeps_inline_links_when_enabled(tmp_path, backend, page):
    pdf = _write_pdf(tmp_path / "a.pdf", [_LINE], _LINKS, page)

    def convert(enabled: bool) -> DoclingDocument:
        options = PdfPipelineOptions(do_ocr=False, do_table_structure=False)
        options.inline_hyperlink_options = InlineHyperlinkOptions(enabled=enabled)
        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=options, backend=backend
                )
            }
        )
        return converter.convert(pdf).document

    linked = convert(enabled=True)
    assert [str(t.hyperlink) for t in linked.texts if t.hyperlink] == [DEMO, DECK, BLOG]
    assert not any(isinstance(g, InlineGroup) for g in convert(enabled=False).groups)
