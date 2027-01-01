# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""One conversion gives the document with and without table structure (issue #5437).

The reference is always a separate conversion with ``do_table_structure=False``.
"""

import sys
from pathlib import Path

import pytest
from docling_core.types.doc import DoclingDocument, PictureItem
from docling_core.types.doc.document import PictureMeta, SummaryMetaField

from docling.datamodel.accelerator_options import AcceleratorDevice
from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.models.stages.layout.layout_object_detection_model import (
    LayoutObjectDetectionModel,
)
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline

PDF_DIR = Path("tests/data/pdf/sources")
TABLE_PAGE = PDF_DIR / "2305.03393v1-pg9.pdf"


def _convert(
    path: Path, page_range: tuple[int, int] = (1, sys.maxsize), **options
) -> ConversionResult:
    # The layout boxes change by about 1e-4 points with the pages in a batch, and
    # the batches depend on timing. One page per batch makes conversions comparable.
    pipeline_options = PdfPipelineOptions(do_ocr=False, layout_batch_size=1, **options)
    pipeline_options.accelerator_options.device = AcceleratorDevice.CPU
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )
    result = converter.convert(path, page_range=page_range)
    assert result.status == ConversionStatus.SUCCESS
    return result


def _assert_same_document(
    actual: DoclingDocument | None, expected: DoclingDocument
) -> None:
    assert actual is not None
    assert actual.export_to_markdown() == expected.export_to_markdown()
    assert actual.export_to_dict() == expected.export_to_dict()


@pytest.mark.ml_pdf_model
@pytest.mark.parametrize(
    ("path", "options"),
    [
        # Two-column pages with captioned tables, pictures and lists.
        (PDF_DIR / "2206.01062.pdf", {"page_range": (4, 7)}),
        (
            TABLE_PAGE,
            {
                "generate_page_images": True,
                "generate_picture_images": True,
                "heading_hierarchy_options": {"enabled": True},
                "script_position_options": {"enabled": True},
            },
        ),
    ],
    ids=["paper", "images-headings-scripts"],
)
def test_same_as_conversion_without_table_structure(path, options, monkeypatch):
    layout_pages: list[int] = []
    predict_layout = LayoutObjectDetectionModel.predict_layout

    def counting_predict_layout(self, conv_res, pages):
        pages = list(pages)
        layout_pages.extend(page.page_no for page in pages)
        return predict_layout(self, conv_res, pages)

    monkeypatch.setattr(
        LayoutObjectDetectionModel, "predict_layout", counting_predict_layout
    )
    result = _convert(path, generate_document_without_table_structure=True, **options)
    assert sorted(layout_pages) == [page.page_no for page in result.pages]

    structured = _convert(path, **options)
    assert structured.document_without_table_structure is None
    _assert_same_document(result.document, structured.document)

    unstructured = _convert(path, do_table_structure=False, **options)
    _assert_same_document(
        result.document_without_table_structure, unstructured.document
    )
    assert any(table.data.num_rows > 1 for table in result.document.tables)
    assert result.document.export_to_markdown() != (
        unstructured.document.export_to_markdown()
    )


@pytest.mark.ml_pdf_model
def test_discarded_structure_does_not_change_the_second_document(monkeypatch):
    """A discarded structure adds a text child to the table cluster of the page."""
    from docling_ibm_models.tableformer.data_management.tf_predictor import (
        TFPredictor,
    )

    from docling.models.stages.layout.layout_postprocessing_model import (
        LayoutPostprocessingModel,
    )

    def runaway_predict(self, page_input, table_bboxes, do_matching=True):
        return [
            {
                "tf_responses": [],
                "predict_details": {
                    "num_rows": 1,
                    "num_cols": 6,
                    "prediction": {"rs_seq": ["ecel"] * 1023},
                },
            }
            for _ in table_bboxes
        ]

    postprocess = LayoutPostprocessingModel.__call__

    def without_table_children(self, conv_res, page_batch):
        # Leave the table text without a cluster, so that the table stage adds one.
        for page in postprocess(self, conv_res, page_batch):
            for cluster in page.predictions.layout.clusters:
                if cluster.label == "table":
                    cluster.children = []
            yield page

    monkeypatch.setattr(TFPredictor, "multi_table_predict", runaway_predict)
    monkeypatch.setattr(LayoutPostprocessingModel, "__call__", without_table_children)

    result = _convert(TABLE_PAGE, generate_document_without_table_structure=True)
    unstructured = _convert(TABLE_PAGE, do_table_structure=False)

    # The table stage kept the text in one rich cell; without it there is no cell.
    assert result.document.tables[0].data.num_rows == 1
    assert unstructured.document.tables[0].data.num_rows == 0
    _assert_same_document(
        result.document_without_table_structure, unstructured.document
    )


@pytest.mark.ml_pdf_model
def test_enrichment_runs_on_both_documents(monkeypatch):
    class _Describe:
        """Stands in for an enrichment model that writes on each picture."""

        elements_batch_size = 1
        progress_step = None

        def prepare_element(self, conv_res, element):
            return element if isinstance(element, PictureItem) else None

        def __call__(self, doc, element_batch):
            for element in element_batch:
                element.meta = PictureMeta(summary=SummaryMetaField(text="described"))
                yield element

    init_models = StandardPdfPipeline._init_models

    def init_with_enrichment(self):
        init_models(self)
        self.enrichment_pipe = [_Describe()]

    monkeypatch.setattr(StandardPdfPipeline, "_init_models", init_with_enrichment)
    result = _convert(
        PDF_DIR / "picture_classification.pdf",
        generate_document_without_table_structure=True,
    )

    assert result.document_without_table_structure is not None
    for document in (result.document, result.document_without_table_structure):
        assert document.pictures
        assert all(picture.meta.summary.text for picture in document.pictures)


@pytest.mark.ml_pdf_model
def test_no_second_document_when_table_structure_is_off():
    result = _convert(
        TABLE_PAGE,
        do_table_structure=False,
        generate_document_without_table_structure=True,
    )
    assert result.document_without_table_structure is None


def test_form_fields_are_refused():
    options = PdfPipelineOptions(
        generate_document_without_table_structure=True, extract_form_fields=True
    )
    with pytest.raises(ValueError, match="extract_form_fields"):
        StandardPdfPipeline(options)
