# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import copy
import pickle
from pathlib import Path

import numpy as np
import pytest
from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import SegmentedPdfPage, TextCellUnit
from PIL import Image

from docling.backend.docling_parse_backend import ThreadedDoclingParseDocumentBackend
from docling.datamodel.backend_options import (
    DoclingPdfBackendOptions,
    ThreadedDoclingParseBackendOptions,
)
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.datamodel.pipeline_options import NativePdfPipelineOptions
from docling.datamodel.settings import DEFAULT_PAGE_RANGE, DocumentLimits, PageRange
from docling.document_converter import DocumentConverter, NativePdfFormatOption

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
    backend_options=None,
):
    in_doc = InputDocument(
        path_or_stream=pdf_doc,
        format=InputFormat.PDF,
        backend=backend,
        backend_options=backend_options,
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
    words, lines = page.word_cells, page.textline_cells
    assert len(words) > 0 and all(cell is None for cell in words._cells)

    # A copy has its own cells: the dump builds them there, not in `page`.
    as_lists = SegmentedPdfPage.model_validate(copy.deepcopy(page).model_dump())
    assert all(cell is None for cell in words._cells + lines._cells)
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

    # The queries built no cell that lies clear of every query box.
    query_boxes = [b.to_top_left_origin(h) for b in boxes]

    def clear_of_queries(cell) -> bool:
        c = cell.rect.to_bounding_box().to_top_left_origin(h)
        return all(
            c.r < q.l - 1 or c.l > q.r + 1 or c.b < q.t - 1 or c.t > q.b + 1
            for q in query_boxes
        )

    for lazy, built in ((words, as_lists.word_cells), (lines, as_lists.textline_cells)):
        clear = [i for i, cell in enumerate(built) if clear_of_queries(cell)]
        assert clear and all(lazy._cells[i] is None for i in clear)

    assert copy.deepcopy(page) == as_lists
    assert pickle.loads(pickle.dumps(page)) == as_lists
    page_backend.unload()
    doc_backend.unload()


_BACKENDS = [
    (DoclingPdfDocumentBackend, DoclingPdfBackendOptions),
    (ThreadedDoclingParseDocumentBackend, ThreadedDoclingParseBackendOptions),
]


def _embedded_images(pdf_doc, include_bitmap_images: bool) -> list:
    """Per backend: the page-1 bitmap images and `get_embedded_image` of the first."""
    results = []
    for backend, options in _BACKENDS:
        doc_backend = _get_backend(
            pdf_doc,
            backend,
            page_range=(1, 1),
            backend_options=options(include_bitmap_images=include_bitmap_images),
        )
        try:
            page_backend = next(doc_backend.iter_pages())
            page = page_backend.get_segmented_page()
            assert page_backend.is_valid() and page is not None
            bitmap_bbox = next(iter(page_backend.get_bitmap_rects()))
            embedded = page_backend.get_embedded_image(bitmap_bbox)
            results.append(
                (
                    [r.image is not None for r in page.bitmap_resources],
                    None if embedded is None else embedded.size,
                )
            )
        finally:
            doc_backend.unload()
    return results


def _pdf_with_jpeg(data: bytes) -> bytes:
    """One 200 x 200 pt page drawing an 8 x 8 DCTDecode image with `data`."""
    content = b"q 100 0 0 100 50 50 cm /Im0 Do Q"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R"
        b" /Resources << /XObject << /Im0 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
        b"<< /Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceRGB"
        b" /BitsPerComponent 8 /Filter /DCTDecode /Length %d >>\nstream\n%s\nendstream"
        % (len(data), data),
    ]
    pdf = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(pdf)
    pdf += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    pdf += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    pdf += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return pdf


@pytest.mark.parametrize("include_bitmap_images", [True, False])
def test_damaged_jpeg_gives_no_image(tmp_path, include_bitmap_images):
    """A JPEG that cannot be decoded leaves a placeholder, as with docling-parse."""
    pdf_doc = tmp_path / "damaged_jpeg.pdf"
    pdf_doc.write_bytes(_pdf_with_jpeg(b"\xff\xd8\xff\xe0 damaged \xff\xd9"))
    ours, theirs = _embedded_images(pdf_doc, include_bitmap_images)
    assert ours == theirs == ([False], None)


@pytest.mark.parametrize(("limit_offset", "decoded"), [(0, True), (-1, False)])
def test_bitmap_pixel_limit_matches_docling_parse(monkeypatch, limit_offset, decoded):
    """An image over twice Pillow's `MAX_IMAGE_PIXELS` is not decoded."""
    pdf_doc = Path("./tests/data/pdf/sources/picture_classification.pdf")
    width, height = 768, 474  # the page-1 image, an even pixel count
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", width * height // 2 + limit_offset)
    ours, theirs = _embedded_images(pdf_doc, include_bitmap_images=True)
    assert ours == theirs == ([decoded], (width, height) if decoded else None)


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
