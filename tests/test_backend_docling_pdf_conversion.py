# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest

from docling.backend.docling_parse_backend import ThreadedDoclingParseDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

pytestmark = pytest.mark.ml_pdf_model

dpdf_backend = pytest.importorskip("docling.backend.docling_pdf_backend")
DoclingPdfDocumentBackend = dpdf_backend.DoclingPdfDocumentBackend


@pytest.mark.parametrize(
    "pdf_doc",
    [
        Path("./tests/data/pdf/sources/2206.01062.pdf"),
        Path("./tests/data/pdf/sources/redp5110_sampled.pdf"),
    ],
    ids=lambda p: p.name,
)
def test_conversion_matches_docling_parse(pdf_doc):
    def convert(backend):
        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    backend=backend, pipeline_options=PdfPipelineOptions(do_ocr=False)
                )
            }
        )
        return converter.convert(pdf_doc).document

    ours = convert(DoclingPdfDocumentBackend)
    theirs = convert(ThreadedDoclingParseDocumentBackend)
    assert ours.export_to_markdown() == theirs.export_to_markdown()
