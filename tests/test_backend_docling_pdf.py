# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import copy
import pickle
from pathlib import Path

import numpy as np
import pytest
from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import SegmentedPdfPage, TextCellUnit

from docling.backend.docling_parse_backend import ThreadedDoclingParseDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.datamodel.pipeline_options import (
    NativePdfPipelineOptions,
    PdfPipelineOptions,
)
from docling.datamodel.settings import DEFAULT_PAGE_RANGE, DocumentLimits, PageRange
from docling.document_converter import (
    DocumentConverter,
    NativePdfFormatOption,
    PdfFormatOption,
)

dpdf_backend = pytest.importorskip("docling.backend.docling_pdf_backend")
DoclingPdfDocumentBackend = dpdf_backend.DoclingPdfDocumentBackend

_DOCLAYNET = Path("./tests/data/pdf/sources/2206.01062.pdf")
_PARITY_PDFS = [
    Path("./tests/data/pdf/sources/2206.01062.pdf"),
    Path("./tests/data/pdf/sources/redp5110_sampled.pdf"),
    Path("./tests/data/pdf/sources/code_and_formula.pdf"),
    Path("./tests/data/pdf/sources/acroform_sample.pdf"),
]


def _get_backend(
    pdf_doc,
    backend=DoclingPdfDocumentBackend,
    page_range: PageRange = DEFAULT_PAGE_RANGE,
):
    in_doc = InputDocument(
        path_or_stream=pdf_doc,
        format=InputFormat.PDF,
        backend=backend,
        limits=DocumentLimits(page_range=page_range),
    )
    return in_doc._backend


def _pages(pdf_doc, backend) -> tuple[dict[int, SegmentedPdfPage], list]:
    doc_backend = _get_backend(pdf_doc, backend)
    pages = {}
    try:
        outline = doc_backend.get_document_outline()
        for page_backend in doc_backend.iter_pages():
            pages[page_backend.page_no] = page_backend.get_segmented_page()
            page_backend.unload()
    finally:
        doc_backend.unload()
    return pages, outline


def test_get_text_from_rect():
    doc_backend = _get_backend(_DOCLAYNET, page_range=(1, 1))
    page_backend = next(doc_backend.iter_pages())
    assert page_backend.page_no == 1

    textpiece = page_backend.get_text_in_rect(
        bbox=BoundingBox(l=102, t=77, r=511, b=124)
    )
    assert (
        textpiece.strip()
        == "DocLayNet: A Large Human-Annotated Dataset for Document-Layout Analysis"
    )

    page_backend.unload()
    doc_backend.unload()


def test_iter_pages_yields_each_requested_page_once():
    doc_backend = _get_backend(_DOCLAYNET, page_range=(2, 4))
    assert doc_backend.page_count() == 9
    page_numbers = []
    try:
        for page_backend in doc_backend.iter_pages():
            page_numbers.append(page_backend.page_no)
            page_backend.unload()
    finally:
        doc_backend.unload()
    assert sorted(page_numbers) == [2, 3, 4]


@pytest.mark.parametrize("pdf_doc", _PARITY_PDFS, ids=lambda p: p.name)
def test_cells_match_docling_parse(pdf_doc):
    """Cells, bitmaps, widgets, links and the outline equal docling-parse's."""
    ours, our_outline = _pages(pdf_doc, DoclingPdfDocumentBackend)
    theirs, their_outline = _pages(pdf_doc, ThreadedDoclingParseDocumentBackend)
    assert our_outline == their_outline
    assert ours.keys() == theirs.keys()
    fields = {
        "textline_cells",
        "word_cells",
        "bitmap_resources",
        "widgets",
        "hyperlinks",
    }
    for page_no, page in ours.items():
        # The dump runs after the page and the parser were unloaded.
        assert page.model_dump(mode="json", include=fields) == theirs[
            page_no
        ].model_dump(mode="json", include=fields), f"page {page_no}"


def test_lazy_cells_behave_like_cell_lists():
    """Cells are built on demand, yet the page answers like one built from lists."""
    doc_backend = _get_backend(_DOCLAYNET, page_range=(1, 1))
    page_backend = next(doc_backend.iter_pages())
    page = page_backend.get_segmented_page()
    assert page is not None
    words = page.word_cells
    assert len(words) > 0 and all(cell is None for cell in words._cells)

    as_lists = SegmentedPdfPage.model_validate(page.model_dump())
    h = page.dimension.height
    boxes = [
        BoundingBox(l=102, t=77, r=511, b=124, coord_origin=CoordOrigin.TOPLEFT),
        BoundingBox(l=317, t=246, r=574, b=527, coord_origin=CoordOrigin.TOPLEFT),
        BoundingBox(
            l=50, t=h - 500, r=300, b=h - 700, coord_origin=CoordOrigin.BOTTOMLEFT
        ),
    ]
    for bbox in boxes:
        for unit in (TextCellUnit.WORD, TextCellUnit.LINE):
            for ios in (0.8, 0.0):
                assert page.get_cells_in_bbox(
                    unit, bbox, ios
                ) == as_lists.get_cells_in_bbox(unit, bbox, ios)

    assert copy.deepcopy(page) == as_lists
    assert pickle.loads(pickle.dumps(page)) == as_lists
    page_backend.unload()
    doc_backend.unload()


@pytest.mark.ml_pdf_model
@pytest.mark.parametrize("pdf_doc", _PARITY_PDFS[:2], ids=lambda p: p.name)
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


# PDFs with pictures, and whether their pixels equal docling-parse's. They do
# for DeviceRGB images. In 2206.01062.pdf they do not: docling-parse decodes the
# CMYK JPEG on page 1 dark, gives no image for the Indexed Flate images and
# ignores the ICC profiles of the other JPEGs.
_PICTURE_PDFS = [
    (Path("./tests/data/pdf/sources/picture_classification.pdf"), True),
    (Path("./tests/data/pdf/sources/newspaper-00.pdf"), True),
    (Path("./tests/data/pdf/sources/2206.01062.pdf"), False),
]


@pytest.mark.parametrize(
    ("pdf_doc", "same_pixels"), _PICTURE_PDFS, ids=lambda p: getattr(p, "name", "")
)
def test_native_pipeline_pictures_match_docling_parse(pdf_doc, same_pixels):
    def convert(backend):
        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: NativePdfFormatOption(
                    backend=backend,
                    # Without page images docling-parse skips the shapes and,
                    # with them, the visible (clipped) image boxes.
                    pipeline_options=NativePdfPipelineOptions(
                        generate_picture_images=True, generate_page_images=True
                    ),
                )
            }
        )
        return converter.convert(pdf_doc).document.pictures

    ours = convert(DoclingPdfDocumentBackend)
    theirs = convert(ThreadedDoclingParseDocumentBackend)
    assert len(ours) == len(theirs) > 0
    for our, their in zip(ours, theirs):
        assert our.prov == their.prov
        assert our.image is not None
        if their.image is None:
            assert not same_pixels
            continue
        assert our.image.size == their.image.size
        assert our.image.dpi == their.image.dpi
        if same_pixels:
            assert np.array_equal(
                np.asarray(our.image.pil_image), np.asarray(their.image.pil_image)
            )
