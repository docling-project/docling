# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    FormulaItem,
    ProvenanceItem,
    SectionHeaderItem,
    Size,
)
from docling_core.types.doc.document import InlineGroup, Script, TextItem
from docling_core.types.doc.page import BoundingRectangle, TextCell
from PIL import Image

from docling.datamodel.base_models import Page
from docling.datamodel.pipeline_options import VlmConvertOptions
from docling.models.inference_engines.vlm import VlmEngineOutput, VlmEngineType
from docling.models.stages.vlm_convert.doclang_diagrams import DiagramPage, _array
from docling.models.stages.vlm_convert.doclang_hybrid import (
    _complete_case,
    _font_math_spans,
    _inline_spans,
    _latex_text,
    _piecewise_spans,
    _reconcile_inline_group,
    _reconcile_words,
    _restore_mapping_scripts,
    _source_set,
    _trusted_glyph_text,
    join_doclang_paragraphs,
    promote_doclang_bookmarks,
    reconcile_doclang_page,
)
from docling.models.stages.vlm_convert.doclang_inline import (
    _glyph_roles,
    _malformed_math,
    _math_fragments,
)
from docling.models.stages.vlm_convert.vlm_convert_model import VlmConvertModel
from docling.utils.pdf_char_geometry import PdfChar
from docling.utils.pdf_outline import _PdfOutlineItem


@pytest.mark.parametrize("last,complete", [("z2 if y=2", True), ("x2 if y=2", False)])
def test_partial_case_requires_a_matching_adjacent_row(last, complete):
    doc = DoclingDocument(name="case")
    group = doc.add_inline_group()
    first = r"f(y)=\{z_{1}\text{if}y=1"
    formula = doc.add_formula(text=first, parent=group)
    lines = []
    for index, value in enumerate(["{z1 if y=1", last]):
        bounds = BoundingBox(l=20, t=20 + 12 * index, r=65, b=30 + 12 * index)
        lines.append(
            TextCell(
                text=value,
                orig=value,
                index=index,
                from_ocr=False,
                rect=BoundingRectangle.from_bounding_box(bounds),
            )
        )
    _complete_case(group, doc, lines, BoundingBox(l=0, t=10, r=80, b=40))
    assert formula.text == (
        r"f(y)=\begin{cases}z_{1}\ \text{if}\ y=1\\z_{2}\ \text{if}\ y=2\end{cases}"
        if complete
        else first
    )


def test_native_mixed_expression_preserves_prose_boundaries():
    text = "Take x3 ∈ Y and find the value."
    roles = [Script.BASELINE] * len(text)
    roles[6] = Script.SUB
    assert _math_fragments(text, roles) == [(5, 11, "x_{3}∈Y")]


def test_missing_case_rows_require_native_conditions():
    text = "g(z) = {9 if z=0 4 otherwise"
    roles = [Script.BASELINE] * len(text)
    lines = ["g(z) = ", "{9 if z=0 ", "4 ", "otherwise"]
    assert _piecewise_spans(text, roles, lines) == [
        (
            7,
            len(text),
            r"\begin{cases}9&\text{if}\ z=0\\4&\text{otherwise}\ \end{cases}",
        )
    ]
    assert _piecewise_spans(text, roles, lines[:-1]) == []
    assert _piecewise_spans(text, roles, [*lines[:2], "5 otherwise"]) == []


def test_prose_repair_needs_matching_neighbors():
    doc = DoclingDocument(name="reading")
    group = doc.add_inline_group()
    text = doc.add_text(
        label=DocItemLabel.TEXT, text="The reaction rate remains stable.", parent=group
    )
    assert _reconcile_words([text], "The reaction ratio remains stable.") == 1
    assert text.text == text.orig == "The reaction ratio remains stable."
    assert _reconcile_words([text], "The response rate stays stable.") == 0
    assert text.text == "The reaction ratio remains stable."


def test_final_word_with_math_needs_matching_context():
    doc = DocLangDocDeserializer().deserialize_str(
        '<doclang><text><location value="10"/><location value="10"/>'
        '<location value="490"/><location value="50"/>'
        "The operator acts on the input vector x.</text></doclang>"
    )
    item = doc.texts[0]
    assert _reconcile_words([item], "The operator acts on the output sector x.") == 0
    source = "The operator acts on the input vectors x."
    assert _reconcile_words([item], source) == 1
    assert item.text == item.orig == source
    assert item.prov[0].charspan == (0, len(source))


def test_unresolved_glyphs_require_matching_source_prose():
    original = "The next connector is x glyph[unknown] y."
    assert _trusted_glyph_text(original, "The next connector is x < y.")
    assert not _trusted_glyph_text(original, "The last connector is x < y.")
    assert not _trusted_glyph_text(original, original)


def test_set_operator_must_match_pdf_symbols_and_surrounding_text():
    doc = DoclingDocument(name="set")
    original = r"\{x\in A|f(x)\neq\cos(y)\}"
    formula = doc.add_formula(text=original)
    source = "consider{x∈A|f(x)≠g(y)}below"
    roles = [Script.BASELINE] * len(source)
    _source_set(formula, "consider", "elsewhere", source, roles)
    assert formula.text == original
    _source_set(formula, "consider", "below", source, roles)
    assert formula.text == r"\{x∈A|f(x)≠g(y)\}"


def test_diagram_preserves_edge_labels_and_direction():
    vertical = [BoundingBox(l=x, r=x, t=20, b=40) for x in (10, 60)]
    horizontal = [BoundingBox(l=20, r=50, t=y, b=y) for y in (10, 50)]
    heads = [
        BoundingBox(l=7, r=13, t=38, b=42),
        BoundingBox(l=57, r=63, t=18, b=22),
        BoundingBox(l=48, r=52, t=7, b=13),
        BoundingBox(l=46, r=50, t=7, b=13),
        BoundingBox(l=18, r=22, t=47, b=53),
    ]
    labels = [
        (10, 10, "A"),
        (60, 10, "B"),
        (10, 50, "C"),
        (60, 50, "D"),
        (35, 4, "f"),
        (35, 55, "g"),
        (6, 30, "u"),
        (66, 30, "v"),
    ]
    assert _array(vertical, horizontal, heads, labels) == (
        r"\begin{array}{ccc}A & \overset{f}{\twoheadrightarrow} & B \\ "
        r"{\scriptstyle u}\Big\downarrow\hphantom{\scriptstyle u} &  & "
        r"\hphantom{\scriptstyle v}\Big\uparrow{\scriptstyle v} \\ "
        r"C & \underset{g}{\longleftarrow} & D\end{array}"
    )
    assert _array(vertical, horizontal, heads[:-1], labels) is None
    assert _array(vertical, horizontal, heads, labels[:-1]) is None
    hooked = _array(
        vertical, horizontal, [*heads, BoundingBox(l=9.8, r=12, t=19, b=20.5)], labels
    )
    assert hooked.count(r"\frown") == 1
    assert hooked.count(r"\Big\downarrow") == 1


@pytest.mark.parametrize("lowered", [True, False])
def test_missing_indices_require_lowered_glyphs(lowered):
    doc = DoclingDocument(name="map")
    group = doc.add_inline_group()
    original = r"f_{Y}:X\rightarrow Z_{4}"
    formula = doc.add_formula(text=original, parent=group)
    native = "fX:X3\u2192Z4"
    geometry = Mock()
    geometry.page.display_size = Size(width=90, height=100)
    geometry.chars = []
    for i, letter in enumerate(native):
        small = lowered and i in {1, 4, 7}
        geometry.chars.append(
            PdfChar(
                text=letter,
                left=i * 5,
                right=i * 5 + 5,
                top=94,
                bottom=80,
                baseline=80 if small else 83,
                size=7 if small else 11,
                horizontal=True,
            )
        )
    geometry.indexes_in.return_value = range(len(native))
    _restore_mapping_scripts(
        doc, group, BoundingBox(l=0, r=90, t=0, b=20), native, geometry
    )
    expected = r"f_{X}:X_{3}\rightarrow Z_{4}" if lowered else original
    assert formula.text == formula.orig == expected


def test_note_continues_separately_from_body_text():
    doc = DoclingDocument(name="notes")
    for page in (1, 2, 3):
        doc.add_page(page_no=page, size=Size(width=100, height=100))
    for num, y, kind, text in [
        (1, 85, DocItemLabel.FOOTNOTE, "3 Values below"),
        (2, 70, DocItemLabel.TEXT, "The instrument records"),
        (2, 85, DocItemLabel.FOOTNOTE, "the threshold."),
        (3, 5, DocItemLabel.TEXT, "15 points per cycle."),
        (3, 85, DocItemLabel.FOOTNOTE, "4 A new note."),
    ]:
        doc.add_text(
            label=kind,
            text=text,
            prov=ProvenanceItem(
                page_no=num,
                bbox=BoundingBox(l=10, t=y, r=90, b=y + 10),
                charspan=(0, len(text)),
            ),
        )
    join_doclang_paragraphs(doc)
    assert [t.text for t in doc.texts] == [
        "3 Values below the threshold.",
        "The instrument records 15 points per cycle.",
        "4 A new note.",
    ]


def test_pdf_fonts_and_arrow_glyphs_select_inline_math():
    words = [
        Mock(text=w, font_name=font)
        for w, font in [
            ("Z", "MathItalic"),
            ("maps", "Roman"),
            ("Left", "Roman-Bold"),
            ("\u2192", "MathSymbols"),
            ("Right", "Roman-Bold"),
        ]
    ]
    line = "Z maps Left \u2192 Right"
    assert _font_math_spans(line, words, list_start=True) == [
        (0, 1, "Z"),
        (7, 19, r"\mathbf{Left}\to\mathbf{Right}"),
    ]
    words[0].font_name = words[2].font_name = "Roman-Regular"
    assert _font_math_spans(line, words, list_start=True) == []
    reply = r"<doclang><text>Use <formula>F(x)\to G(y)</formula>.</text></doclang>"
    assert _inline_spans("Use F(x) \u21a0 G(y).", reply) == [
        (4, 15, r"F(x)\twoheadrightarrow G(y)")
    ]


@pytest.mark.parametrize("inline", [True, False])
def test_page_continuation_preserves_inline_math_and_provenance(inline):
    doc = DoclingDocument(name="fragments")
    for page in (1, 2):
        doc.add_page(page_no=page, size=Size(width=100, height=100))
    left = doc.add_text(
        label=DocItemLabel.TEXT,
        text="The mean of",
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=10, r=90, t=75, b=90), charspan=(0, 11)
        ),
    )
    right = doc.add_text(
        label=DocItemLabel.TEXT,
        text="" if inline else "these values.",
        prov=ProvenanceItem(
            page_no=2,
            bbox=BoundingBox(l=10, r=90, t=8, b=25),
            charspan=(0, 0 if inline else 13),
        ),
    )
    if inline:
        group = doc.add_inline_group(parent=right)
        doc.add_text(label=DocItemLabel.TEXT, text="these values is ", parent=group)
        doc.add_formula(text="m", parent=group)
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="Next paragraph.",
        prov=ProvenanceItem(
            page_no=2, bbox=BoundingBox(l=10, r=90, t=28, b=45), charspan=(0, 15)
        ),
    )
    join_doclang_paragraphs(doc)
    expected = (
        "The mean of these values is $m$" if inline else "The mean of these values."
    )
    assert doc.export_to_markdown() == expected + "\n\nNext paragraph."
    assert [p.page_no for p in left.prov] == [1, 2]
    assert doc.validate_tree(doc.body)


@pytest.mark.parametrize(
    "latex,broken",
    [
        (r"z\right]", True),
        (r"\sqrt{3", True),
        (r"\unrecognizedMacro", True),
        (r"\text{mass_{dry}}", True),
        ("a^{\u0305}", True),
        (r"\left\{z\right.", False),
        (r"x\leftarrow y\rightarrow z", False),
        (r"A\backslash B", False),
        (r"\text{mass}_{\text{dry}}", False),
    ],
)
def test_inline_math_structure(latex, broken):
    assert _malformed_math(latex, _latex_text(latex)) is broken


@pytest.mark.parametrize(
    "source,latex,expected",
    [
        ("abCostnet", r"ab\text{Cost^{net}}", r"ab\text{Cost}^{\text{net}}"),
        ("A f--→ B", r"A\xrightarrow{f}B", r"A\xrightarrow{f}B"),
        ("A g←- B", r"A\overset{g}{\longleftarrow}B", r"A\overset{g}{\longleftarrow}B"),
        ("⃗v=0", r"\vec{v}=0", r"\vec{v}=0"),
    ],
)
def test_inline_script_and_accent_order(source, latex, expected):
    reply = f"<doclang><text><formula>{latex}</formula></text></doclang>"

    assert _inline_spans(source, reply) == [(0, len(source), expected)]


def _reconcile_region(monkeypatch, source, native, reply):
    doc = DocLangDocDeserializer().deserialize_str(source)
    page = Page(page_no=1, size=doc.pages[1].size)
    page._backend = Mock()
    page._backend.get_visible_text_cells.return_value = [
        TextCell(
            index=0,
            text=native,
            orig=native,
            from_ocr=False,
            rect=BoundingRectangle.from_bounding_box(doc.texts[0].prov[0].bbox),
        )
    ]
    monkeypatch.setattr(
        Page, "get_image", lambda *args, **kwargs: Image.new("RGB", (128, 128))
    )
    model = VlmConvertModel.__new__(VlmConvertModel)
    model.options = VlmConvertOptions.from_preset("granite_docling_v2_500m")
    model.engine = Mock(selected_engine_type=VlmEngineType.MLX)
    model.engine.predict_batch.return_value = [VlmEngineOutput(text=reply)]
    reconcile_doclang_page(
        DiagramPage(page, Mock(input=Mock(_backend=None))), doc, model
    )
    return doc


@pytest.mark.parametrize(
    "retry,expected",
    [
        ("r_{7}", "$r_{7}$"),
        ("r_{3}", "r7"),
        (r"r_{7}\right)", "r7"),
    ],
)
def test_recover_invalid_inline_math_from_visible_symbols(monkeypatch, retry, expected):
    prefix = "The reference radius of the outer ring is "
    source = (
        '<doclang><text><location value="10"/><location value="10"/>'
        '<location value="490"/><location value="50"/>'
        + prefix
        + r"<formula>r_{7}\right)</formula> near <formula>z</formula>."
        "</text></doclang>"
    )
    native = prefix + "r7 near z."
    reply = (
        f"<doclang><text>{prefix}<formula>{retry}</formula> near z.</text></doclang>"
    )

    doc = _reconcile_region(monkeypatch, source, native, reply)

    assert doc.export_to_markdown() == prefix + expected + " near $z$."
    assert doc.texts[0].orig == native
    assert doc.texts[0].prov[0].charspan == (0, 0)


@pytest.mark.parametrize(
    "retry,expected",
    [
        ("", r"$r_{7}=5\right)$ near $z$."),
        ("<text>ring is <formula>r_{7}=5</formula> near</text>", "$r_{7}=5$ near y."),
    ],
)
def test_partial_retry_requires_source_evidence(monkeypatch, retry, expected):
    prefix = "The reference radius of the outer ring is "
    source = (
        '<doclang><text><location value="10"/><location value="10"/>'
        '<location value="490"/><location value="50"/>'
        + prefix
        + r"<formula>r_{7}=5\right)</formula> near <formula>z</formula>."
        "</text></doclang>"
    )
    doc = _reconcile_region(
        monkeypatch, source, prefix + "r7=5 near y.", f"<doclang>{retry}</doclang>"
    )
    assert doc.export_to_markdown() == prefix + expected


def test_failed_retry_preserves_existing_formula(monkeypatch):
    source = (
        '<doclang><text><location value="10"/><location value="10"/>'
        '<location value="490"/><location value="50"/>'
        r"The area equals <formula>\frac{a}{b}</formula> in square units.</text></doclang>"
    )
    doc = _reconcile_region(
        monkeypatch,
        source,
        "The area equals additional terms from the neighboring region in square units.",
        "<doclang></doclang>",
    )
    assert doc.export_to_markdown() == r"The area equals $\frac{a}{b}$ in square units."


def test_doclang_hybrid_reconciles_only_source_supported_crops(monkeypatch):
    doc = DocLangDocDeserializer().deserialize_str(
        '<doclang><text><location value="10"/><location value="10"/>'
        '<location value="490"/><location value="50"/>'
        "Formally, a computer is a functor from Comp to Set.</text>"
        '<formula><location value="10"/><location value="60"/>'
        '<location value="490"/><location value="90"/>x=0</formula>'
        '<formula><location value="10"/><location value="100"/>'
        '<location value="490"/><location value="130"/>y=0</formula></doclang>'
    )
    cells = []
    for index, (item, native) in enumerate(
        zip(
            doc.texts,
            [
                "Formally, a computon is a functor from Comp to Set.",
                "x=0 with x=1",
                "y=0 with y=1",
            ],
            strict=True,
        )
    ):
        cells.append(
            TextCell(
                index=index,
                text=native,
                orig=native,
                from_ocr=False,
                rect=BoundingRectangle.from_bounding_box(item.prov[0].bbox),
            )
        )
    page = Page(page_no=1, size=doc.pages[1].size)
    page._backend = Mock()
    page._backend.get_visible_text_cells.return_value = cells
    monkeypatch.setattr(
        Page, "get_image", lambda *args, **kwargs: Image.new("RGB", (128, 128))
    )
    engine = Mock()
    engine.selected_engine_type = VlmEngineType.MLX
    engine.predict_batch.return_value = [
        VlmEngineOutput(
            text=r"<doclang><formula>x=0\text{ with }x=1</formula></doclang>"
        ),
        VlmEngineOutput(text=r"<doclang><formula>y=2</formula></doclang>"),
    ]
    model = VlmConvertModel.__new__(VlmConvertModel)
    model.engine = engine
    model.options = VlmConvertOptions.from_preset("granite_docling_v2_500m")

    reconcile_doclang_page(
        DiagramPage(page, Mock(input=Mock(_backend=None))), doc, model
    )

    assert doc.texts[0].text == cells[0].text
    assert [item.text for item in doc.texts if isinstance(item, FormulaItem)] == [
        r"x=0\text{ with }x=1",
        "y=0",
    ]
    assert doc.texts[1].prov[0].charspan == (0, len(doc.texts[1].text))


def test_doclang_hybrid_promotes_only_numbered_text_matching_bookmark():
    doc = DocLangDocDeserializer().deserialize_str(
        '<doclang><text><location value="10"/><location value="20"/>'
        '<location value="490"/><location value="40"/>'
        "2.1. Formal Definition</text><text>2.2. Unrelated text</text></doclang>"
    )
    top = doc.texts[0].prov[0].bbox.to_top_left_origin(doc.pages[1].size.height).t
    promote_doclang_bookmarks(
        doc, [_PdfOutlineItem(title="Formal Definition", level=1, page_no=1, y_top=top)]
    )

    heading = next(item for item in doc.texts if item.text == "2.1. Formal Definition")
    assert isinstance(heading, SectionHeaderItem)
    assert heading.level == 2
    unrelated = next(item for item in doc.texts if item.text == "2.2. Unrelated text")
    assert not isinstance(unrelated, SectionHeaderItem)


def test_doclang_hybrid_repairs_inline_prose_without_changing_formulas():
    doc = DocLangDocDeserializer().deserialize_str(
        '<doclang><text><location value="10"/><location value="10"/>'
        '<location value="490"/><location value="50"/>'
        "Let <formula>x</formula> be a computer in the category and let "
        "<formula>y</formula> denote the second computon.</text></doclang>"
    )
    group = next(group for group in doc.groups if isinstance(group, InlineGroup))
    host = group.parent.resolve(doc)
    assert isinstance(host, TextItem)

    corrected = _reconcile_inline_group(
        group,
        host,
        "Let x be a computon in the category and let y denote the second computon.",
        doc,
    )

    assert corrected == 1
    assert (
        doc.export_to_markdown()
        == "Let $x$ be a computon in the category and let $y$ denote the second computon."
    )


def test_doclang_hybrid_keeps_unmatched_formula_digits_out_of_prose():
    doc = DocLangDocDeserializer().deserialize_str(
        '<doclang><text><location value="10"/><location value="10"/>'
        '<location value="490"/><location value="50"/>'
        "Let <formula>x</formula> denote the input of a computer in the category."
        "</text></doclang>"
    )
    group = next(group for group in doc.groups if isinstance(group, InlineGroup))
    host = group.parent.resolve(doc)
    assert isinstance(host, TextItem)

    _reconcile_inline_group(
        group, host, "Let x1 denote the input of a computon in the category.", doc
    )

    assert (
        doc.export_to_markdown()
        == "Let $x$ denote the input of a computer in the category."
    )


def test_doclang_hybrid_matches_prose_between_disagreeing_formulas():
    doc = DocLangDocDeserializer().deserialize_str(
        '<doclang><text><location value="10"/><location value="10"/>'
        '<location value="490"/><location value="50"/>'
        "<formula>x</formula> denotes a computer in the category of computons "
        "<formula>y</formula></text></doclang>"
    )
    group = next(group for group in doc.groups if isinstance(group, InlineGroup))
    host = group.parent.resolve(doc)
    assert isinstance(host, TextItem)

    corrected = _reconcile_inline_group(
        group, host, "z denotes a computon in the category of computons w", doc
    )

    assert corrected == 1
    assert (
        doc.export_to_markdown()
        == "$x$ denotes a computon in the category of computons $y$"
    )


@pytest.mark.parametrize("coefficient", [6, 9])
def test_recover_only_complete_source_supported_cases(monkeypatch, coefficient):
    prefix = "The calibration value for the input signal is "
    truncated = prefix + "f(t) = 4 if t=0"
    source = (
        '<doclang><list><ldiv><marker>•</marker></ldiv><location value="10"/>'
        '<location value="10"/><location value="490"/><location value="50"/>'
        + truncated
        + "</list></doclang>"
    )
    native = "• " + prefix + "f(t) = {4 if t=0 6 if t=1"
    formula = (
        r"f(t)=\begin{cases}4&\text{if}t=0\\"
        + str(coefficient)
        + r"&\text{if}t=1\end{cases}"
    )
    reply = f"<doclang><text>{prefix}<formula>{formula}</formula></text></doclang>"

    doc = _reconcile_region(monkeypatch, source, native, reply)

    expected = prefix + "$" + formula + "$" if coefficient == 6 else truncated
    assert doc.export_to_markdown() == "- " + expected


@pytest.mark.parametrize(
    "page,expected",
    [(1, "- The next sum is\n\npositive."), (2, "- The next sum is positive.")],
)
def test_join_list_item_only_across_page_break(page, expected):
    doc = DoclingDocument(name="continuation")
    for number in (1, 2):
        doc.add_page(page_no=number, size=Size(width=100, height=100))
    group = doc.add_list_group()
    item = doc.add_list_item(
        text="The next sum is",
        parent=group,
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=12, r=90, t=80, b=90), charspan=(0, 15)
        ),
    )
    top = 91 if page == 1 else 5
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="positive.",
        prov=ProvenanceItem(
            page_no=page,
            bbox=BoundingBox(l=12, r=90, t=top, b=top + 8),
            charspan=(0, 9),
        ),
    )
    join_doclang_paragraphs(doc)
    assert doc.export_to_markdown() == expected
    assert [p.page_no for p in item.prov] == list(range(1, page + 1))
    assert doc.validate_tree(doc.body)


@pytest.mark.parametrize(
    "text,levels,expected",
    [
        ("λ-2", "0+-", "λ^{-}_{2}"),
        ("P +", "00+", "P^{+}"),
        ("M = Mf", "00000-", "M=M_{f}"),
        ("f ↾E(I)", "000----", r"f\upharpoonright _{E(I)}"),
        ("λ1 ▷θ2 λ2", "0-00-s00-", r"λ_{1}\triangleright _{θ_{2}}λ_{2}"),
        ("f ↾(x)-1", "000---tt", r"f\upharpoonright _{(x)^{-1}}"),
    ],
)
def test_script_roles_from_pdf_positions(text, levels, expected):
    chars = []
    for i, (letter, level) in enumerate(
        zip(text + " end", levels + "0000", strict=True)
    ):
        size, shift = {
            "0": (11, 0),
            "-": (8, -2),
            "+": (8, 4),
            "s": (6, -3),
            "t": (6, 0),
        }[level]
        left = i * 5 if text != "λ-2" or i != 2 else 5
        chars.append(
            PdfChar(
                text=letter,
                left=left,
                right=left + 5,
                top=94,
                bottom=79,
                baseline=83 + shift,
                size=size,
                horizontal=True,
            )
        )
    roles = _glyph_roles(text, chars, {i: i for i in range(len(text))})
    assert _math_fragments(text, roles) == [(0, len(text), expected)]
