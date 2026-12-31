# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from io import BytesIO

import pytest
from docling_core.types.doc import DocItemLabel, DoclingDocument, ListItem
from lxml import etree
from pptx import Presentation
from pptx.util import Inches

from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.document_converter import DocumentConverter

_NAMESPACES = (
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:a14="http://schemas.microsoft.com/office/drawing/2010/main" '
    'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
    'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'
)
_EQUATION = "<a14:m><m:oMath><m:r><m:t>E=mc^2</m:t></m:r></m:oMath></a14:m>"


def _convert_paragraph(xml: str, *, title: bool = False) -> DoclingDocument:
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[0 if title else 6])
    shape = (
        slide.shapes.title
        if title
        else slide.shapes.add_textbox(Inches(1), Inches(1), Inches(5), Inches(2))
    )
    paragraph = shape.text_frame.paragraphs[0]._element
    paragraph.getparent().replace(
        paragraph, etree.fromstring(f"<a:p {_NAMESPACES}>{xml}</a:p>")
    )
    stream = BytesIO()
    presentation.save(stream)
    stream.seek(0)
    return (
        DocumentConverter(allowed_formats=[InputFormat.PPTX])
        .convert(DocumentStream(name="equations.pptx", stream=stream))
        .document
    )


@pytest.mark.parametrize("wrapped", [False, True])
def test_equation_only_shape_is_converted_once(wrapped: bool) -> None:
    xml = _EQUATION
    if wrapped:
        xml = (
            '<mc:AlternateContent><mc:Choice Requires="a14">'
            f"{xml}</mc:Choice><mc:Fallback>"
            "<a:r><a:t>Fallback equation</a:t></a:r>"
            "</mc:Fallback></mc:AlternateContent>"
        )

    doc = _convert_paragraph(xml)

    assert [(item.label, item.text) for item in doc.texts] == [
        (DocItemLabel.FORMULA, "E=mc^2")
    ]
    assert "E=mc^2" in doc.export_to_markdown()
    assert "Fallback" not in doc.export_to_markdown()
    assert doc.texts[0].prov[0].page_no == 1


@pytest.mark.parametrize("listed", [False, True])
def test_inline_equation_preserves_text_order_and_list_parent(listed: bool) -> None:
    properties = '<a:pPr><a:buChar char="•"/></a:pPr>' if listed else ""
    doc = _convert_paragraph(
        properties
        + "<a:r><a:t>Energy is </a:t></a:r>"
        + _EQUATION
        + "<a:r><a:t> in this model.</a:t></a:r>"
    )

    formulas = [item for item in doc.texts if item.label == DocItemLabel.FORMULA]
    assert [item.text for item in formulas] == ["E=mc^2"]
    markdown = doc.export_to_markdown()
    assert markdown.index("Energy") < markdown.index("E=mc^2") < markdown.index("model")
    if listed:
        assert any(isinstance(item, ListItem) for item in doc.texts)
        assert markdown.startswith("- ")


def test_unsupported_compatibility_choice_uses_fallback_text() -> None:
    doc = _convert_paragraph(
        '<mc:AlternateContent xmlns:future="https://example.com/unsupported">'
        '<mc:Choice Requires="future">'
        + _EQUATION
        + "</mc:Choice><mc:Fallback><a:r><a:t>Fallback text</a:t></a:r>"
        "</mc:Fallback></mc:AlternateContent>"
    )
    assert [item.text for item in doc.texts] == ["Fallback text"]


def test_fraction_uses_the_shared_omml_converter() -> None:
    doc = _convert_paragraph(
        "<a14:m><m:oMathPara><m:oMath><m:f>"
        "<m:num><m:r><m:t>a</m:t></m:r></m:num>"
        "<m:den><m:r><m:t>b</m:t></m:r></m:den>"
        "</m:f></m:oMath></m:oMathPara></a14:m>"
    )
    assert [(item.label, item.text) for item in doc.texts] == [
        (DocItemLabel.FORMULA, r"\frac{a}{b}")
    ]


def test_inline_equation_retains_the_title_label() -> None:
    doc = _convert_paragraph("<a:r><a:t>Energy </a:t></a:r>" + _EQUATION, title=True)
    title = next(item for item in doc.texts if item.label == DocItemLabel.TITLE)
    assert title.children
    assert "Energy" in doc.export_to_markdown()
    assert "E=mc^2" in doc.export_to_markdown()


def _equation(text: str) -> str:
    return f"<a14:m><m:oMath><m:r><m:t>{text}</m:t></m:r></m:oMath></a14:m>"


@pytest.mark.parametrize("listed", [False, True])
def test_whitespace_between_inline_equations_is_kept(listed: bool) -> None:
    """Only the block edges are trimmed; the space between two formulas is text."""
    properties = '<a:pPr><a:buChar char="•"/></a:pPr>' if listed else ""
    doc = _convert_paragraph(
        properties
        + "<a:r><a:t> Let </a:t></a:r>"
        + _equation("a")
        + "<a:r><a:t> </a:t></a:r>"
        + _equation("b")
        + "<a:r><a:t> hold. </a:t></a:r>"
    )

    runs = [
        item.text
        for item in doc.texts
        if item.label in (DocItemLabel.TEXT, DocItemLabel.FORMULA)
    ]
    assert runs == ["Let ", "a", " ", "b", " hold."]
    assert ("- " if listed else "") + "Let $a$ $b$ hold." in doc.export_to_markdown()


@pytest.mark.parametrize(
    ("omml_text", "expected_formula"),
    [
        ("x\u2208\u211d", r"x \in  \mathbb{R}"),
        ("\U0001d42f", r"\mathbf{v}"),
        ("\u221a2", r"\sqrt{} 2"),
        ("\u2102", r"\mathbb{C}"),
        ("\u2112", r"\mathscr{L}"),
    ],
)
def test_omml_unicode_macros_preserve_balanced_braces(
    omml_text: str, expected_formula: str
) -> None:
    doc = _convert_paragraph(_equation(omml_text))
    formulas = [item.text for item in doc.texts if item.label == DocItemLabel.FORMULA]
    assert len(formulas) == 1
    assert formulas[0].strip() == expected_formula
    assert formulas[0].count("{") == formulas[0].count("}")


@pytest.mark.parametrize(
    ("omml_text", "expected"),
    [
        pytest.param("x→0", r"x \rightarrow 0", id="right-arrow"),
        pytest.param("a←b↑c↓d", r"a \leftarrow b \uparrow c \downarrow d", id="arrows"),
        pytest.param("¬p", r"\neg p", id="negation"),
        pytest.param("a·b÷c", r"a \cdot b \div c", id="operators"),
        pytest.param("5µm", r"5 \mu m", id="micro"),
        pytest.param("x¹+y²+z³", r"x^{1}+y^{2}+z^{3}", id="superscripts"),
        pytest.param("A={1,2}", r"A=\{1,2\}", id="literal-braces"),
        pytest.param("{\u211d}", r"\{ \mathbb{R} \}", id="literal-and-macro-braces"),
        pytest.param("¼+½+¾", r"\frac{1}{4}+\frac{1}{2}+\frac{3}{4}", id="fractions"),
        pytest.param("37 ℃", r"37 {}^{\circ}\mathrm{C}", id="celsius"),
        pytest.param("1\u20442", "1/2", id="fraction-slash"),
        pytest.param(
            "•+◦+◯+℧", r"\bullet + \circ + \bigcirc + \mho", id="math-symbols"
        ),
        pytest.param("§+¶+¥", r"\S + \P + \yen", id="other-symbols"),
        pytest.param("a\u2013b\u00d7c^2", r"a-b\times c^2", id="existing-math"),
        pytest.param("𝜆+𝛿=𝜋", r"\lambda + \delta = \pi", id="italic-greek"),
        pytest.param(
            "𝛥+𝛺+𝜕", r"\Delta + \Omega + \partial", id="italic-greek-capitals"
        ),
        pytest.param(
            "𝜀+𝜖+𝜑+𝜙",
            r"\varepsilon + \epsilon + \varphi + \phi",
            id="italic-greek-variants",
        ),
        pytest.param("™", r"\text{ \texttrademark }", id="text-fallback"),
    ],
)
def test_omml_unicode_symbols_use_math_mode(omml_text: str, expected: str) -> None:
    doc = _convert_paragraph(_equation(omml_text))

    assert [(item.label, item.text) for item in doc.texts] == [
        (DocItemLabel.FORMULA, expected)
    ]
    assert expected in doc.export_to_markdown()


@pytest.mark.parametrize(
    ("border_box_xml", "expected"),
    [
        pytest.param(
            "<m:borderBox><m:e><m:r><m:t>E=mc^2</m:t></m:r></m:e></m:borderBox>",
            r"\boxed{E=mc^2}",
            id="boxed",
        ),
        pytest.param(
            "<m:borderBox><m:borderBoxPr>"
            '<m:hideTop m:val="1"/><m:hideBot m:val="1"/>'
            '<m:hideLeft m:val="1"/><m:hideRight m:val="1"/>'
            "</m:borderBoxPr>"
            "<m:e><m:r><m:t>x+1</m:t></m:r></m:e></m:borderBox>",
            "x+1",
            id="hidden-sides",
        ),
    ],
)
def test_border_box_equation_uses_shared_omml_converter(
    border_box_xml: str, expected: str
) -> None:
    doc = _convert_paragraph(f"<a14:m><m:oMath>{border_box_xml}</m:oMath></a14:m>")

    assert [(item.label, item.text) for item in doc.texts] == [
        (DocItemLabel.FORMULA, expected)
    ]
    assert expected in doc.export_to_markdown()


@pytest.mark.parametrize(
    ("omml_text", "expected"),
    [
        pytest.param("если x>0", "если x > 0", id="cyrillic"),
        pytest.param("größe", "größe", id="german"),
        pytest.param("fűtés", "fűtés", id="hungarian"),
        pytest.param("1.54 Å", "1.54 Å", id="angstrom"),
        pytest.param("ƒ(x)", "ƒ(x)", id="florin"),
        pytest.param("Ώρα", r"Ώ \rho  \alpha", id="greek-accented-capital"),
        pytest.param(
            "ɛ+\u03d2+ΐ",
            r"\varepsilon + \Upsilon + \acute{\ddot{\iota}}",
            id="math-letters",
        ),
        pytest.param("\u0391+ﬁ", "A + fi", id="plain-replacements"),
    ],
)
def test_omml_letters_never_use_text_mode_macros(omml_text: str, expected: str) -> None:
    doc = _convert_paragraph(_equation(omml_text))

    assert [(item.label, item.text) for item in doc.texts] == [
        (DocItemLabel.FORMULA, expected)
    ]
    assert expected in doc.export_to_markdown()
