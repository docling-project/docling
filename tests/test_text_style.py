# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for finding bold, italic and underlined text in the PDF text layer."""

from io import BytesIO

import pytest
from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
)
from docling_core.types.doc.document import Formatting, Script

from docling.datamodel.pipeline_options import TextStyleOptions
from docling.models.stages.text_style.text_style_model import (
    TextStyleModel,
    _PageCache,
    _table_boxes,
)
from docling.utils.pdf_char_geometry import open_pdf
from docling.utils.text_style import (
    MAX_THIN_PATHS,
    MAX_UNDERLINE_CHECKS,
    StyledChar,
    mark_underlines,
    read_styled_page,
    style_runs,
)

pytest.importorskip("pypdfium2")


def _char(text: str, left: float, bold: bool = False) -> StyledChar:
    return StyledChar(text, left, left + 5, 98, 107, 100, 10, bold, False)


def _word(x: float = 100.0) -> list[StyledChar]:
    return [_char(c, x + 5 * i) for i, c in enumerate("word")]


# (x0, x1, bottom, top) of a 0.7 pt line under a word at baseline 100.
_UNDER = (100.0, 120.0, 98.3, 99.0)


def test_underline_under_the_word():
    chars = _word()
    mark_underlines(chars, [_UNDER], [])
    assert all(c.underline for c in chars)


@pytest.mark.parametrize(
    "line, verticals",
    [
        pytest.param((100.0, 120.0, 102.0, 102.7), [], id="strikethrough"),
        pytest.param((100.0, 120.0, 87.3, 88.0), [], id="row-rule-below"),
        pytest.param((100.0, 120.0, 97.0, 99.0), [], id="too-thick"),
        pytest.param((90.0, 130.0, 98.3, 99.0), [], id="ends-off-glyphs"),
        pytest.param(_UNDER, [(99.5, 100.5, 90.0, 110.0)], id="table-grid"),
    ],
)
def test_not_an_underline(line, verticals):
    chars = _word()
    mark_underlines(chars, [line], verticals)
    assert not any(c.underline for c in chars)


def test_underline_covers_only_the_words_above_it():
    chars = _word() + _word(140.0)
    mark_underlines(chars, [_UNDER], [])
    assert [c.underline for c in chars] == [True] * 4 + [False] * 4


def test_runs_are_slices_of_the_text():
    chars = [_char(c, 100 + 5 * i, bold=i >= 3) for i, c in enumerate("abcdef")]
    runs = style_runs("abc def", chars)
    assert runs is not None
    assert [(r.text, r.style.bold) for r in runs] == [("abc ", False), ("def", True)]
    assert "".join(r.text for r in runs) == "abc def"


def test_no_runs_without_styles_or_when_text_does_not_match():
    plain = [_char(c, 100 + 5 * i) for i, c in enumerate("abc")]
    bold = [_char(c, 100 + 5 * i, bold=True) for i, c in enumerate("abc")]
    assert style_runs("abc", plain) is None
    assert style_runs("abx", bold) is None


# ---------------------------------------------------------------- on a PDF

_FONTS = {"F1": "Helvetica", "F2": "Helvetica-Bold", "F3": "Helvetica-Oblique"}


def _pdf(content: bytes) -> bytes:
    """A one-page PDF with the three base fonts of ``_FONTS``."""
    fonts = b" ".join(
        b"/%s %d 0 R" % (key.encode(), 5 + n) for n, key in enumerate(_FONTS)
    )
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << " + fonts + b" >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        *(
            b"<< /Type /Font /Subtype /Type1 /BaseFont /%s >>" % base.encode()
            for base in _FONTS.values()
        ),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def _line(y: float, *parts: tuple[str, bytes]) -> bytes:
    """One text line at x 72: each part is (font key, text) shown in turn."""
    shows = b" ".join(b"/%s 12 Tf (%s) Tj" % (k.encode(), t) for k, t in parts)
    return b"BT 72 %d Td %s ET\n" % (y, shows)


def _doc(texts: list[tuple[str, float]], list_item: bool = False) -> DoclingDocument:
    """A document with one text item per (text, baseline) whose box covers its line."""
    doc = DoclingDocument(name="t")
    doc.add_page(page_no=1, size=Size(width=612, height=792))
    for text, y in texts:
        prov = ProvenanceItem(
            page_no=1,
            bbox=BoundingBox(
                l=70, t=y + 11, r=540, b=y - 4, coord_origin=CoordOrigin.BOTTOMLEFT
            ),
            charspan=(0, len(text)),
        )
        if list_item:
            doc.add_list_item(text=text, prov=prov, parent=doc.add_list_group())
        else:
            doc.add_text(label=DocItemLabel.TEXT, text=text, prov=prov)
    return doc


def _style(doc: DoclingDocument, data: bytes) -> int:
    model = TextStyleModel(TextStyleOptions(enabled=True))
    with open_pdf(BytesIO(data)) as pdf:
        rewrites = model.find_styles(doc, _PageCache(pdf, _table_boxes(doc)).get)
    model.apply_styles(doc, rewrites)
    return len(rewrites)


def _runs(doc: DoclingDocument, item) -> list[tuple[str, bool, bool, bool]]:
    out = []
    for ref in item.children[0].resolve(doc).children:
        run = ref.resolve(doc)
        f = run.formatting
        out.append(
            (
                run.text,
                bool(f and f.bold),
                bool(f and f.italic),
                bool(f and f.underline),
            )
        )
    return out


def test_bold_italic_and_underline_runs():
    content = _line(
        700,
        ("F1", b"Take the "),
        ("F2", b"dose"),
        ("F1", b" "),
        ("F3", b"with"),
        ("F1", b" food."),
    )
    # Draw the underline from the real glyph boxes of "food".
    with open_pdf(BytesIO(_pdf(content))) as pdf:
        page = read_styled_page(pdf, 0)
    k = "".join(c.text for c in page.chars).index("food")
    food = page.chars[k : k + 4]
    x0, x1 = min(c.left for c in food), max(c.right for c in food)
    data = _pdf(content + b"%.2f 698.6 %.2f 0.6 re f\n" % (x0, x1 - x0))

    doc = _doc([("Take the dose with food.", 700)])
    assert _style(doc, data) == 1
    item = doc.texts[0]
    assert item.text == ""
    assert _runs(doc, item) == [
        ("Take the ", False, False, False),
        ("dose", True, False, False),
        (" ", False, False, False),
        ("with", False, True, False),
        (" ", False, False, False),
        ("food", False, False, True),
        (".", False, False, False),
    ]
    assert "Take the **dose** *with* food." in doc.export_to_markdown()
    assert (
        "Take the <strong>dose</strong> <em>with</em> <u>food</u>."
        in doc.export_to_html()
    )


def test_synthetic_bold_and_italic():
    # Fill and stroke (render mode 2) is synthetic bold; a sheared matrix synthetic italic.
    content = (
        b"BT 72 700 Td /F1 12 Tf (Plain ) Tj 2 Tr (heavy) Tj 0 Tr ET\n"
        b"BT 1 0 0.33 1 72 680 Tm /F1 12 Tf (slanted) Tj ET\n"
    )
    doc = _doc([("Plain heavy", 700), ("slanted", 680)])
    assert _style(doc, _pdf(content)) == 2
    assert _runs(doc, doc.texts[0]) == [
        ("Plain ", False, False, False),
        ("heavy", True, False, False),
    ]
    assert _runs(doc, doc.texts[1]) == [("slanted", False, True, False)]


def test_list_item_keeps_its_place():
    doc = _doc([("Warning: do not crush.", 700)], list_item=True)
    data = _pdf(_line(700, ("F2", b"Warning:"), ("F1", b" do not crush.")))
    assert _style(doc, data) == 1
    item = doc.texts[0]
    assert item.label == DocItemLabel.LIST_ITEM
    assert _runs(doc, item)[0] == ("Warning:", True, False, False)


@pytest.mark.parametrize(
    "font, text",
    [
        pytest.param("F2", "Take the dose with water.", id="text-does-not-match"),
        pytest.param("F1", "Take the dose with food.", id="all-plain"),
    ],
)
def test_left_plain(font, text):
    data = _pdf(_line(700, (font, b"Take the dose with food.")))
    doc = _doc([(text, 700)])
    assert _style(doc, data) == 0
    assert doc.texts[0].text == text


def test_invisible_text_is_skipped():
    # An OCR layer (render mode 3) has no visible glyphs.
    data = _pdf(b"BT 3 Tr 72 700 Td /F2 12 Tf (hidden bold) Tj ET\n")
    doc = _doc([("hidden bold", 700)])
    assert _style(doc, data) == 0


def test_script_run_is_split_in_place():
    data = _pdf(_line(700, ("F1", b"Dose "), ("F2", b"10 mg"), ("F1", b" daily")))
    doc = _doc([("", 700)])
    item = doc.texts[0]
    group = doc.add_inline_group(parent=item)
    run = doc.add_text(
        label=DocItemLabel.TEXT,
        text="Dose 10 mg daily",
        prov=item.prov[0],
        parent=group,
        formatting=Formatting(script=Script.SUPER),
    )
    assert _style(doc, data) == 1
    pieces = [ref.resolve(doc) for ref in group.children]
    assert [p.text for p in pieces] == ["Dose ", "10 mg", " daily"]
    assert [p.formatting.bold for p in pieces] == [False, True, False]
    assert all(p.formatting.script == Script.SUPER for p in pieces)
    assert pieces[0] is run


def test_run_in_a_heading_group_is_left_alone():
    data = _pdf(_line(700, ("F2", b"Dosage")))
    doc = DoclingDocument(name="t")
    doc.add_page(page_no=1, size=Size(width=612, height=792))
    prov = ProvenanceItem(
        page_no=1,
        bbox=BoundingBox(
            l=70, t=711, r=540, b=696, coord_origin=CoordOrigin.BOTTOMLEFT
        ),
        charspan=(0, 6),
    )
    heading = doc.add_heading(text="", prov=prov)
    group = doc.add_inline_group(parent=heading)
    doc.add_text(label=DocItemLabel.TEXT, text="Dosage", prov=prov, parent=group)
    assert _style(doc, data) == 0


def test_table_rule_under_text_is_not_an_underline():
    content = _line(700, ("F1", b"Dose"), ("F2", b" daily"))
    with open_pdf(BytesIO(_pdf(content))) as pdf:
        page = read_styled_page(pdf, 0)
    x0, x1 = min(c.left for c in page.chars), max(c.right for c in page.chars)
    data = _pdf(content + b"%.2f 698.6 %.2f 0.6 re f\n" % (x0, x1 - x0))
    table = (60.0, 690.0, 560.0, 720.0)
    with open_pdf(BytesIO(data)) as pdf:
        assert all(c.underline for c in read_styled_page(pdf, 0).chars)
        assert not any(c.underline for c in read_styled_page(pdf, 0, [table]).chars)


def test_page_with_too_many_thin_paths_gets_no_underlines():
    """Hatching or a chart grid of thousands of hairlines must not cost lines x rules."""
    content = _line(700, ("F1", b"Dose"))
    with open_pdf(BytesIO(_pdf(content))) as pdf:
        page = read_styled_page(pdf, 0)
    x0, x1 = min(c.left for c in page.chars), max(c.right for c in page.chars)
    content += b"%.2f 698.6 %.2f 0.6 re f\n" % (x0, x1 - x0)
    with open_pdf(BytesIO(_pdf(content))) as pdf:
        assert all(c.underline for c in read_styled_page(pdf, 0).chars)

    hatch = b"".join(
        b"%d %d 4 0.2 re f\n" % (10 + 5 * (k % 100), 50 + k // 100)
        for k in range(MAX_THIN_PATHS)
    )
    with open_pdf(BytesIO(_pdf(content + hatch))) as pdf:
        assert not any(c.underline for c in read_styled_page(pdf, 0).chars)


def test_lines_under_a_dense_band_of_text_get_no_underlines():
    """Many lines under thousands of characters on one baseline must not cost
    lines x characters: past the budget the page gets no underlines."""
    chars = [_char("x", 100 + 5 * k) for k in range(4)]
    chars += [_char("y", 1000 + 0.01 * k) for k in range(MAX_UNDERLINE_CHECKS // 50)]
    lines = [_UNDER] * 60
    mark_underlines(chars, lines, [])
    assert not any(c.underline for c in chars)
    mark_underlines(chars[:4], lines, [])
    assert all(c.underline for c in chars[:4])


def test_disabled_does_nothing():
    assert TextStyleOptions().enabled is False
