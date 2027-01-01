# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    FormulaItem,
    ImageRef,
    ProvenanceItem,
    Size,
)
from docling_core.types.doc.page import BoundingRectangle, TextCell
from PIL import Image

from docling.backend.docling_parse_backend import ThreadedDoclingParseDocumentBackend
from docling.backend.pdf_backend import iter_pdf_page_backends
from docling.datamodel.base_models import InputFormat, Page
from docling.datamodel.document import ConversionResult, InputDocument
from docling.models.stages.vlm_convert.doclang_diagrams import (
    DiagramPage,
    _array,
    _diagram_text,
    preserve_unverified_displays,
    recover_picture_diagrams,
)
from docling.utils.pdf_char_geometry import PdfChar, read_page_chars


@pytest.fixture
def display():
    page = Page(page_no=5, size=Size(width=100, height=100))
    page._backend = Mock()
    page._backend.get_shape_lines.return_value = []
    page._backend.get_connected_shape_bounding_boxes.return_value = []
    page._image_cache = {3: Image.new("RGB", (300, 300))}
    doc = DoclingDocument(name="proof")
    doc.add_page(page_no=1, size=page.size)
    prov = ProvenanceItem(
        page_no=1, bbox=BoundingBox(l=10, t=10, r=80, b=50), charspan=(0, 0)
    )
    return page, doc, prov


def _cells(*rows):
    return [
        TextCell(
            index=i,
            text=text,
            orig=text,
            from_ocr=False,
            rect=BoundingRectangle.from_bounding_box(
                BoundingBox(l=left, t=top, r=right, b=top + 8)
            ),
        )
        for i, (text, left, top, right) in enumerate(rows)
    ]


@pytest.mark.parametrize("parallel", [True, False])
def test_only_missing_diagram_edges_trigger_a_crop(display, parallel):
    page, doc, prov = display
    page._backend.get_visible_text_cells.return_value = _cells(
        ("X", 10, 12, 16), ("Y", 70, 12, 76)
    )
    lines = [BoundingBox(l=20, t=y, r=60, b=y) for y in (16, 44)]
    complete = r"\begin{array}{ccc}X & \longrightarrow & Y \\ "
    if not parallel:
        lines.extend(BoundingBox(l=x, t=22, r=x, b=38) for x in (13, 73))
        complete += r"\Big\downarrow & & \Big\downarrow \\ "
    complete += r"A & \twoheadrightarrow & B\end{array}"
    page._backend.get_shape_lines.return_value = lines
    doc.add_formula(text=complete, prov=prov)
    doc.add_formula(text=r"X\longrightarrow Y", prov=prov)
    doc.add_text(label=DocItemLabel.TEXT, text="Conclusion")

    preserve_unverified_displays(page, doc, max_pixels=40000)

    assert [item.text for item in doc.texts] == [complete, "Conclusion"]
    (picture,) = doc.pictures
    assert doc.body.children[1] == picture.get_ref()
    assert picture.prov == [
        ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=8, t=8, r=82, b=52), charspan=(0, 0)
        )
    ]
    assert picture.image.dpi == 216
    assert picture.image.pil_image.size == (222, 132)
    assert doc.validate_tree(doc.body)


@pytest.mark.parametrize("first,expected", [("f(x) = a", 1), ("Given x = a", 0)])
def test_only_aligned_derivations_replace_prose(display, first, expected):
    page, doc, prov = display
    page._backend.get_visible_text_cells.return_value = _cells(
        (first, 10, 10, 64),
        ("= b", 30, 25, 48),
        ("by definition", 52, 25, 86),
        ("= c", 30, 40, 56),
        ("Next paragraph", 10, 54, 80),
    )
    text = doc.add_text(label=DocItemLabel.TEXT, text="", prov=prov)
    group = doc.add_inline_group(parent=text)
    doc.add_formula(text=first, parent=group)

    preserve_unverified_displays(page, doc, max_pixels=40000)

    assert len(doc.pictures) == expected
    if expected:
        assert doc.pictures[0].prov[0].bbox.as_tuple() == (8, 8, 88, 52)
        assert doc.groups == doc.texts == []
    else:
        assert doc.export_to_markdown() == f"${first}$"
    assert doc.validate_tree(doc.body)


@pytest.mark.parametrize(
    "steps,expected",
    [
        (r"a&=b\\&=d", 1),
        (r"a&=b\\&=c\text{bythelemma}\\&=d", 1),
        (r"a&=b\\&=c\text{by the lemma}\\&=d", 0),
    ],
)
def test_derivation_checks_rows_and_justifications(display, steps, expected):
    page, doc, prov = display
    page._backend.get_visible_text_cells.return_value = _cells(
        ("a = b", 10, 10, 45), ("= c by the lemma", 30, 25, 80), ("= d", 30, 40, 45)
    )
    formula = doc.add_formula(
        text=r"\begin{aligned}" + steps + r"\end{aligned}", prov=prov
    )

    preserve_unverified_displays(page, doc, max_pixels=40000)

    assert len(doc.pictures) == expected
    assert doc.texts == ([] if expected else [formula])


@pytest.mark.parametrize("inline", [False, True])
def test_case_spacing_requires_pdf_words_and_keeps_math_editable(display, inline):
    page, doc, prov = display
    page._backend.get_visible_text_cells.return_value = _cells(
        ("x if p for some q", 10, 10, 80), ("y if r", 10, 35, 72)
    )
    original = r"\begin{cases}x&\text{if}p\text{forsome}q\\y&\text{if}\ r\text{onlyif}s\end{cases}"
    if inline:
        item = doc.add_list_item(text="", prov=prov, parent=doc.add_list_group())
        formula = doc.add_formula(
            text=original, parent=doc.add_inline_group(parent=item)
        )
    else:
        formula = doc.add_formula(text=original, prov=prov)

    preserve_unverified_displays(page, doc, max_pixels=40000)

    expected = r"\begin{cases}x&\text{if}\ p\ \text{for some}\ q\\y&\text{if}\ r\text{onlyif}s\end{cases}"
    assert formula.text == formula.orig == expected
    assert prov.charspan == (0, 0 if inline else len(expected))
    assert doc.pictures == []


def test_unexplained_diagonal_keeps_the_source_drawing(display):
    page, doc, prov = display
    page._backend.get_visible_text_cells.return_value = _cells(
        ("A", 11, 10, 19), ("B", 64, 36, 77)
    )
    page._backend.get_connected_shape_bounding_boxes.return_value = [
        BoundingBox(l=22, r=65, t=19, b=39)
    ]
    doc.add_formula(text=r"A\longrightarrow B", prov=prov)
    preserve_unverified_displays(page, doc, max_pixels=40000)
    assert doc.texts == []
    assert len(doc.pictures) == 1


def test_complete_plain_derivation_stays_searchable(display):
    page, doc, prov = display
    page._backend.get_visible_text_cells.return_value = _cells(
        ("f(x) = a", 10, 10, 64), ("= c", 30, 40, 56), ("= b", 30, 25, 48)
    )
    item = doc.add_text(label=DocItemLabel.TEXT, text="f(x) = a\n= b\n= c", prov=prov)
    preserve_unverified_displays(page, doc, max_pixels=40000)
    assert doc.texts == [item]
    assert doc.pictures == []


def test_pixel_limit_applies_before_rendering(display):
    page, doc, prov = display
    page._image_cache.clear()
    page._backend.get_visible_text_cells.return_value = _cells(
        ("x = a", 10, 10, 62), ("= b", 30, 25, 48), ("= c", 30, 40, 56)
    )
    formula = doc.add_formula(text="x=a", prov=prov)

    with pytest.raises(ValueError, match="exceeds the limit"):
        preserve_unverified_displays(page, doc, max_pixels=222 * 132 - 1)

    page._backend.get_page_image.assert_not_called()
    assert doc.texts == [formula]


def _write_square_pdf(path: Path, defect: str) -> None:
    nodes = [("A", 36, 125), ("B", 106, 125), ("C", 36, 65), ("D", 106, 65)]
    labels = [("f", 74, 134), ("g", 74, 60), ("h", 26, 96), ("k", 118, 96)]
    if defect == "missing_label":
        labels.pop()
    ops = [f"BT /F1 10 Tf {x} {y} Td ({text}) Tj ET" for text, x, y in nodes + labels]
    ops += [
        "0.5 w",
        "55 129 m 95 129 l S",
        "92 132 m 95 129 l 92 126 l S",
        "90.5 132 m 93.5 129 l 90.5 126 l S",
        "55 69 m 95 69 l S",
        "58 72 m 55 69 l 58 66 l S",
        "40 115 m 40 83 l S",
        "37 86 m 40 83 l 43 86 l S",
        "110 83 m 110 115 l S",
        "107 112 m 110 115 l 113 112 l S",
    ]
    if defect == "diagonal":
        ops.append("55 115 m 95 83 l S")
    elif defect == "parallel":
        ops.append("55 120 m 95 120 l S")
    elif defect == "unexplained_head":
        ops.append("68 91 m 71 94 l 68 97 l S")
    elif defect == "ambiguous_head":
        ops.append("58 132 m 55 129 l 58 126 l S")
    elif defect == "path_limit":
        ops.extend(["150 140 m 160 140 l S"] * 4096)
    elif defect == "crosses_crop":
        ops.append("125 95 m 155 115 l S")
    stream = "\n".join(ops).encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 180 180] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 180 180] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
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
    path.write_bytes(out)


@pytest.mark.parametrize(
    "case",
    [
        "caption_only",
        "formula_child",
        "native_child",
        "nested_picture",
        "expanded_picture",
        "outside_picture",
        "unmatched_child",
        "missing_label",
        "diagonal",
        "parallel",
        "unexplained_head",
        "ambiguous_head",
        "crosses_crop",
        "path_limit",
        "clipped",
        "extra_child",
    ],
)
def test_picture_recovery_requires_complete_pdf_geometry(tmp_path, case):
    pdf = tmp_path / "square.pdf"
    _write_square_pdf(pdf, case)
    source = InputDocument(
        path_or_stream=pdf,
        format=InputFormat.PDF,
        backend=ThreadedDoclingParseDocumentBackend,
    )
    result = ConversionResult(input=source)
    doc = DoclingDocument(name="diagram")
    size = Size(width=180, height=180)
    doc.add_page(page_no=1, size=size)
    before = doc.add_text(label=DocItemLabel.TEXT, text="Before")
    box = BoundingBox(l=20, t=30, r=111 if case == "clipped" else 135, b=125)
    picture = doc.add_picture(
        prov=ProvenanceItem(page_no=1, bbox=box, charspan=(0, 0)),
        image=ImageRef.from_pil(Image.new("RGB", (300, 300)), dpi=216),
    )
    caption = doc.add_text(
        label=DocItemLabel.CAPTION,
        text="",
        orig="Figure: map f.",
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=30, t=135, r=125, b=145), charspan=(0, 0)
        ),
        parent=picture,
    )
    picture.captions.append(caption.get_ref())
    group = doc.add_inline_group(parent=caption)
    doc.add_text(label=DocItemLabel.TEXT, text="Figure: map ", parent=group)
    doc.add_formula(text="f", parent=group)
    doc.add_text(label=DocItemLabel.TEXT, text=".", parent=group)
    if case == "formula_child":
        doc.add_formula(
            text=r"A\to B",
            parent=picture,
            prov=picture.prov[0].model_copy(update={"charspan": (0, 6)}),
        )
    elif case in {"native_child", "unmatched_child"}:
        doc.add_text(
            label=DocItemLabel.TEXT,
            text="A" if case == "native_child" else "B",
            prov=ProvenanceItem(
                page_no=1, bbox=BoundingBox(l=35, t=45, r=44, b=57), charspan=(0, 1)
            ),
            parent=picture,
        )
    elif case == "nested_picture":
        doc.add_picture(
            parent=picture,
            prov=picture.prov[0],
            image=picture.image,
        )
    elif case in {"expanded_picture", "outside_picture"}:
        child_box = BoundingBox(
            l=18 if case == "expanded_picture" else 15, t=29, r=136, b=127
        )
        doc.add_picture(
            parent=picture,
            prov=ProvenanceItem(page_no=1, bbox=child_box, charspan=(0, 0)),
        )
    elif case == "extra_child":
        doc.add_text(label=DocItemLabel.TEXT, text="Other content", parent=picture)
    after = doc.add_text(label=DocItemLabel.TEXT, text="After")
    original = doc.model_dump()
    try:
        for backend in iter_pdf_page_backends(source._backend, [2]):
            page = Page(page_no=2, size=size, parsed_page=backend.get_segmented_page())
            page._backend = backend
            try:
                recover_picture_diagrams(DiagramPage(page, result), doc)
            finally:
                backend.unload()
    finally:
        source._backend.unload()
    assert doc.validate_tree(doc.body)
    if case in {
        "caption_only",
        "formula_child",
        "native_child",
        "nested_picture",
        "expanded_picture",
    }:
        expected = (
            r"\begin{array}{ccc}A & \overset{f}{\twoheadrightarrow} & B \\ "
            r"{\scriptstyle h}\Big\downarrow\hphantom{\scriptstyle h} &  & "
            r"\hphantom{\scriptstyle k}\Big\uparrow{\scriptstyle k} \\ "
            r"C & \underset{g}{\longleftarrow} & D\end{array}"
        )
        assert doc.pictures == []
        recovered = doc.body.children[1].resolve(doc)
        assert isinstance(recovered, FormulaItem)
        assert recovered.text == recovered.orig == expected
        assert recovered.prov == [
            ProvenanceItem(
                page_no=1,
                bbox=child_box if case == "expanded_picture" else box,
                charspan=(0, len(expected)),
            )
        ]
        assert doc.body.children == [
            before.get_ref(),
            recovered.get_ref(),
            caption.get_ref(),
            after.get_ref(),
        ]
        assert doc.export_to_markdown() == (
            "Before\n\n$$" + expected + "$$\n\nFigure: map $f$.\n\nAfter"
        )
    else:
        assert doc.model_dump() == original


def test_parallel_edges_keep_separate_arrows_and_labels():
    horizontal = [BoundingBox(l=20, t=y, r=50, b=y) for y in (18, 22)]
    heads = [
        BoundingBox(l=48, t=15, r=52, b=21),
        BoundingBox(l=18, t=19, r=22, b=25),
    ]
    labels = [(10, 20, "A"), (60, 20, "B"), (35, 11, "f"), (35, 29, "g")]
    assert _array([], horizontal, heads, labels) == (
        r"\begin{array}{ccc}A & \begin{array}{c}\overset{f}{\longrightarrow}"
        r"\\[-1em]\underset{g}{\longleftarrow}\end{array} & B\end{array}"
    )
    assert _array([], horizontal, heads, labels[:-1]) is None
    assert _array([], horizontal, heads, [*labels, (35, 12, "h")]) is None
    assert _array([], horizontal, heads[:-1], labels) is None


def test_sparse_grid_keeps_unlabelled_directions():
    horizontal = [
        BoundingBox(l=70, t=10, r=100, b=10),
        BoundingBox(l=20, t=50, r=50, b=50),
        BoundingBox(l=70, t=90, r=100, b=90),
    ]
    vertical = [
        BoundingBox(l=60, t=20, r=60, b=40),
        BoundingBox(l=60, t=60, r=60, b=80),
        BoundingBox(l=110, t=20, r=110, b=80),
    ]
    heads = [
        BoundingBox(l=98, t=7, r=102, b=13),
        BoundingBox(l=18, t=47, r=22, b=53),
        BoundingBox(l=98, t=87, r=102, b=93),
        BoundingBox(l=57, t=38, r=63, b=42),
        BoundingBox(l=57, t=58, r=63, b=62),
        BoundingBox(l=107, t=78, r=113, b=82),
    ]
    labels = [
        (60, 10, "A"),
        (110, 10, "B"),
        (10, 50, "C"),
        (60, 50, "D"),
        (60, 90, "E"),
        (110, 90, "F"),
    ]
    # A long vertical shaft skipping a row is unsupported.
    assert _array(vertical, horizontal, heads, labels) is None
    assert _array(vertical[:-1], horizontal, heads[:-1], labels) == (
        r"\begin{array}{ccccc} &  & A & \longrightarrow & B \\ "
        r" &  & \Big\downarrow &  &  \\ C & \longleftarrow & D &  &  \\ "
        r" &  & \Big\uparrow &  &  \\  &  & E & \longrightarrow & F\end{array}"
    )


@pytest.mark.parametrize(
    "glyphs,expected",
    [
        ([("x", 10, 10), ("i", 8, 8), ("2", 8, 14)], r"x_{i}^{2}"),
        (
            [("A", 10, 10), ("⊵", 10, 10), ("r", 8, 8), ("1", 6, 7), ("B", 10, 10)],
            r"A\unrhd _{r_{1}}B",
        ),
        ([("\u20d7", 10, 10), ("v", 10, 10)], r"\vec{v}"),
        ([("x", 10, 10), ("@", 10, 10)], None),
    ],
)
def test_diagram_glyphs_preserve_scripts_and_symbols(glyphs, expected):
    chars = [
        PdfChar(
            text, i * 5, baseline - 2, i * 5 + 5, baseline + size, baseline, size, True
        )
        for i, (text, size, baseline) in enumerate(glyphs)
    ]
    assert _diagram_text(chars) == expected


@pytest.mark.parametrize(
    "font,expected",
    [
        ("LMMathSymbols10-Regular", r"\mathcal{Q}_{j}"),
        ("CMSY10", r"\mathcal{Q}_{j}"),
        ("ABCDEF+RSFS10", r"\mathscr{Q}_{j}"),
        ("LMMathItalic10-Regular", r"Q_{j}"),
    ],
)
def test_diagram_preserves_calligraphic_font_and_index(font, expected):
    chars = [
        PdfChar("Q", 10, 10, 16, 20, 12, 10, True, font),
        PdfChar("j", 16, 9, 19, 15, 10, 7, True, "LMMathItalic7-Regular"),
    ]
    assert _diagram_text(chars) == expected


@pytest.mark.parametrize(
    "label,expected",
    [
        ("(β)", r"\mathscr{F}(β)_{n}"),
        ("(δ", None),
        (")δ(", None),
        ("δ)", None),
        ("(δ@)", None),
    ],
)
def test_diagram_preserves_balanced_parenthesized_labels(label, expected):
    chars = [PdfChar("F", 10, 10, 15, 20, 12, 10, True, "RSFS10")]
    chars.extend(
        PdfChar(text, 15 + i * 5, 10, 20 + i * 5, 20, 12, 10, True)
        for i, text in enumerate(label)
    )
    right = chars[-1].right
    chars.append(PdfChar("n", right, 9, right + 3, 15, 10, 7, True))
    assert _diagram_text(chars) == expected


@pytest.mark.parametrize("letter", ["q", "Ω"])
@pytest.mark.parametrize("font", ["LMMathSymbols10-Regular", "RSFS10"])
def test_diagram_rejects_unsupported_calligraphic_letters(font, letter):
    char = PdfChar(letter, 10, 10, 15, 20, 12, 10, True, font)
    assert _diagram_text([char]) is None


def test_two_picture_candidates_read_page_once(tmp_path):
    pdf = tmp_path / "candidates.pdf"
    _write_square_pdf(pdf, "caption_only")
    source = InputDocument(
        path_or_stream=pdf,
        format=InputFormat.PDF,
        backend=ThreadedDoclingParseDocumentBackend,
    )
    result = ConversionResult(input=source)
    doc = DoclingDocument(name="candidates")
    size = Size(width=180, height=180)
    doc.add_page(page_no=1, size=size)
    for right in (111, 135):
        box = BoundingBox(l=20, t=30, r=right, b=125)
        doc.add_picture(prov=ProvenanceItem(page_no=1, bbox=box, charspan=(0, 0)))
    try:
        for backend in iter_pdf_page_backends(source._backend, [2]):
            page = Page(page_no=2, size=size, parsed_page=backend.get_segmented_page())
            page._backend = backend
            try:
                with patch(
                    "docling.models.stages.vlm_convert.doclang_diagrams.read_page_chars",
                    wraps=read_page_chars,
                ) as read:
                    recover_picture_diagrams(DiagramPage(page, result), doc)
            finally:
                backend.unload()
    finally:
        source._backend.unload()
    assert [pic.prov[0].bbox.r for pic in doc.pictures] == [111]
    assert isinstance(doc.body.children[1].resolve(doc), FormulaItem)
    assert read.call_count == 1
