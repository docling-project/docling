# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""The published form field classifier model, in a full PDF conversion.

Downloads the model and runs the layout model, so it is in the PDF model lane.
The tests that need no model are in test_form_field_classifier.py.
"""

import logging
from pathlib import Path

import pytest
from docling_core.types.doc import DocItemLabel

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.models.stages.form_field import form_field_model
from docling.models.stages.form_field.keying.classifier import STATUS

pytestmark = pytest.mark.ml_pdf_model


def test_the_published_model_keys_a_real_form(monkeypatch, caplog) -> None:
    # Downloads the published trees (pinned revision) from Hugging Face. Both
    # keyings give these keys, so the test also checks the classifier ran.
    statuses = []
    original = form_field_model.classify

    def recorded(*args, **kwargs):
        assignment = original(*args, **kwargs)
        statuses.append(assignment.solver_status)
        return assignment

    monkeypatch.setattr(form_field_model, "classify", recorded)
    caplog.set_level(logging.WARNING)
    options = PdfPipelineOptions(
        do_ocr=False,
        do_table_structure=False,
        extract_form_fields=True,
        form_field_keying="classifier",
    )
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    document = converter.convert(
        Path("tests/data/pdf/sources/acroform_sample.pdf")
    ).document
    keys = [
        item.text
        for item, _ in document.iterate_items()
        if item.label == DocItemLabel.FIELD_KEY
    ]
    assert keys == [
        "Full name:",
        "I agree to the terms",
        "Subscribe to newsletter",
        "Monthly mail digest",
    ]
    assert statuses == [STATUS]
    assert "keyed geometrically" not in caplog.text
