# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for the answers of legacy form fields in Word documents.

Word writes these fields with Developer > Legacy Tools > Legacy Forms. The state
of a check box and the choice of a drop-down are in ``w:ffData``, not in a run.
"""

from io import BytesIO

import pytest
from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from PIL import Image

from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter

_COUNTRIES = (
    '<w:listEntry w:val="Brazil"/><w:listEntry w:val="Kenya"/>'
    '<w:listEntry w:val="Pakistan"/>'
)


def _add_form_field(paragraph, instruction: str, settings: str) -> None:
    """Append a legacy form field with the run layout that Word writes."""
    for content in (
        '<w:fldChar w:fldCharType="begin"><w:ffData><w:name w:val="Field"/>'
        f"<w:enabled/>{settings}</w:ffData></w:fldChar>",
        f'<w:instrText xml:space="preserve"> {instruction} </w:instrText>',
        '<w:fldChar w:fldCharType="separate"/>',
        '<w:fldChar w:fldCharType="end"/>',
    ):
        paragraph._p.append(parse_xml(f"<w:r {nsdecls('w')}>{content}</w:r>"))


def _add_checkbox(paragraph, state: str) -> None:
    _add_form_field(
        paragraph, "FORMCHECKBOX", f"<w:checkBox><w:sizeAuto/>{state}</w:checkBox>"
    )


def _add_dropdown(paragraph, choice: str) -> None:
    _add_form_field(
        paragraph, "FORMDROPDOWN", f"<w:ddList>{choice}{_COUNTRIES}</w:ddList>"
    )


def _convert(document, tmp_path):
    docx_path = tmp_path / "form.docx"
    document.save(docx_path)
    converter = DocumentConverter(allowed_formats=[InputFormat.DOCX])
    return converter.convert(docx_path).document


def test_form_field_answers_are_kept_in_place(tmp_path):
    """The answers stay where Word shows them, in body text and in table cells."""
    document = Document()
    answers = document.add_paragraph("Smoker: ")
    _add_checkbox(answers, '<w:default w:val="0"/><w:checked/>')
    answers.add_run(" yes ")
    _add_checkbox(answers, '<w:default w:val="0"/>')
    answers.add_run(" no")

    # A form field can be the only content of a paragraph.
    _add_dropdown(document.add_paragraph(), '<w:result w:val="2"/>')

    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Country"
    _add_dropdown(table.cell(0, 1).paragraphs[0], '<w:result w:val="1"/>')

    doc = _convert(document, tmp_path)

    assert [item.text for item in doc.texts] == ["Smoker: ☒ yes ☐ no", "Pakistan"]
    assert [cell.text for cell in doc.tables[0].data.table_cells] == [
        "Country",
        "Kenya",
    ]


def test_form_field_next_to_a_picture_is_kept(tmp_path):
    """The text of a paragraph with a picture is read when it has a form field."""
    picture = BytesIO()
    Image.new("RGB", (20, 20), "red").save(picture, "PNG")
    document = Document()
    paragraph = document.add_paragraph()
    paragraph.add_run().add_picture(picture)
    _add_dropdown(paragraph, '<w:result w:val="2"/>')

    doc = _convert(document, tmp_path)

    assert len(doc.pictures) == 1
    assert [item.text for item in doc.texts] == ["Pakistan"]


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ('<w:default w:val="1"/>', "☒"),
        ('<w:default w:val="1"/><w:checked w:val="0"/>', "☐"),
        ("", "☐"),
    ],
)
def test_form_checkbox_state_falls_back_to_the_default(tmp_path, state, expected):
    """``w:checked`` wins over ``w:default``."""
    document = Document()
    _add_checkbox(document.add_paragraph("Agree "), state)

    assert _convert(document, tmp_path).texts[0].text == f"Agree {expected}"


@pytest.mark.parametrize(
    ("choice", "expected"),
    [
        ("", "Country: Brazil"),
        ('<w:default w:val="1"/>', "Country: Kenya"),
        ('<w:result w:val="0"/><w:default w:val="1"/>', "Country: Brazil"),
        ('<w:result w:val="99999999999"/>', "Country:"),
        ('<w:result w:val="-1"/>', "Country:"),
        ('<w:result w:val="x"/>', "Country:"),
    ],
)
def test_form_dropdown_choice(tmp_path, choice, expected):
    """The result wins over the default, and an invalid index is ignored."""
    document = Document()
    _add_dropdown(document.add_paragraph("Country: "), choice)

    assert _convert(document, tmp_path).texts[0].text == expected
