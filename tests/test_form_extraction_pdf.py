# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Form field extraction in a full PDF conversion.

Runs the layout model, so it is in the PDF model lane. The tests that need no
model are in test_form_extraction.py.
"""

import json
from pathlib import Path

import pytest
from docling_core.types.doc import DocItemLabel
from docling_core.types.doc.items.form import FieldValueItem

from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.models.stages.form_field.form_field_model import PdfFormFieldModel
from tests.test_form_extraction import _regions

pytestmark = pytest.mark.ml_pdf_model

FORM_PDF = Path("tests/data/pdf/sources/acroform_sample.pdf")
EXPECTED_NAMES = [
    "applicant_name",
    "agree_terms",
    "newsletter",
    "mail_optin",
]


def _convert(*, extract_form_fields: bool) -> ConversionResult:
    options = PdfPipelineOptions(
        do_ocr=False,
        do_table_structure=False,
        extract_form_fields=extract_form_fields,
    )
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=options),
        }
    ).convert(FORM_PDF)


def test_pipeline_materializes_format_neutral_fields() -> None:
    result = _convert(extract_form_fields=True)

    assert result.pages[0].assembled is not None
    # The layout detector merges the three checkbox lines and the note below
    # them into one text cluster, but each checkbox has its own key printed
    # beside it: they are options,
    # not blanks of one sentence, so each keeps its own key. The text field
    # binds its detached "Full name:" key. All four land in the page-wide
    # region; the keys leave the merged paragraph, and its last line, which
    # keys nothing, stays in the body.
    assert [source for source, _ in _regions(result.pages[0])] == [None]
    assert len(result.document.field_regions) == 1
    items = result.document.field_items
    keys = [
        next(
            (
                child.resolve(result.document).text
                for child in item.children
                if child.resolve(result.document).label == DocItemLabel.FIELD_KEY
            ),
            "",
        )
        for item in items
    ]
    assert keys == [
        "Full name:",
        "I agree to the terms",
        "Subscribe to newsletter",
        "Monthly mail digest",
    ]
    # Two of the widgets have a tooltip: it describes the field, and the printed
    # text stays the key.
    assert [item.description for item in items] == [
        "Full legal name",
        "I agree to the terms",
        None,
        None,
    ]
    assert "Full legal name" not in {item.text for item in result.document.texts}

    values = [
        item for item in result.document.texts if isinstance(item, FieldValueItem)
    ]
    # Checkbox values carry no text; their state rides on a nested CHECKBOX_* child.
    assert [value.text for value in values] == ["Ada Lovelace", "", "", ""]
    checkbox_labels = [
        [
            child.resolve(result.document).label
            for child in value.children
            if child.resolve(result.document).label
            in {DocItemLabel.CHECKBOX_SELECTED, DocItemLabel.CHECKBOX_UNSELECTED}
        ]
        for value in values
    ]
    assert checkbox_labels == [
        [],
        [DocItemLabel.CHECKBOX_SELECTED],
        [DocItemLabel.CHECKBOX_UNSELECTED],
        [DocItemLabel.CHECKBOX_SELECTED],
    ]
    assert [value.orig for value in values] == [
        "Ada Lovelace",
        "/Yes",
        "/Off",
        "/On",
    ]
    assert all(value.kind == "fillable" for value in values)
    assert not any(
        name in {item.text for item in result.document.texts} for name in EXPECTED_NAMES
    )
    body = [
        item.text
        for item in result.document.texts
        if item.label in {DocItemLabel.TEXT, DocItemLabel.PARAGRAPH}
    ]
    assert body == ["See example.org for details"]
    serialized = json.dumps(result.document.export_to_dict())
    assert "widget_field_name" not in serialized
    assert "widget_appearance_state" not in serialized

    disabled = _convert(extract_form_fields=False)
    assert _regions(disabled.pages[0]) == []
    assert disabled.document.field_regions == []
    assert disabled.document.field_items == []
    # The hosting paragraph is not dropped -- it is reinterpreted as a field_item
    # at materialization. The only cluster extraction removes is the "Full name:"
    # key promoted out of the body to become the text field's bound key.
    enabled_clusters = result.pages[0].predictions.layout.clusters
    disabled_clusters = disabled.pages[0].predictions.layout.clusters
    enabled_ids = {cluster.id for cluster in enabled_clusters}
    dropped = [
        PdfFormFieldModel._cluster_text(cluster)
        for cluster in disabled_clusters
        if cluster.id not in enabled_ids
    ]
    assert dropped == ["Fullname:"]
