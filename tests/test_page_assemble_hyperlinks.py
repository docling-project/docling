# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from io import BytesIO
from pathlib import PurePath
from unittest.mock import MagicMock

from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    InlineGroup,
    RichTableCell,
    Size,
    TableCell,
)
from docling_core.types.doc.page import (
    BoundingRectangle,
    PdfHyperlink,
    SegmentedPdfPage,
)

from docling.backend.docling_parse_backend import (
    ThreadedDoclingParseDocumentBackend,
    ThreadedDoclingParsePageBackend,
)
from docling.datamodel.base_models import (
    AssembledUnit,
    Cluster,
    InputFormat,
    LayoutPrediction,
    Page,
    Table,
    TableStructurePrediction,
)
from docling.datamodel.document import ConversionResult, InputDocument
from docling.models.stages.page_assemble.page_assemble_model import (
    PageAssembleModel,
    PageAssembleOptions,
)
from docling.models.stages.reading_order.readingorder_model import (
    ReadingOrderModel,
    ReadingOrderOptions,
)


def _make_pdf() -> bytes:
    content = b"BT /F1 12 Tf 50 700 Td (Resources: Demo, Pitch Deck, Blog) Tj ET"
    links = [
        ((113, 698, 146, 712), b"https://example.com/demo"),
        ((153, 698, 211, 712), b"https://example.com/deck"),
        ((218, 698, 244, 712), b"https://example.com/blog"),
    ]
    annots = " ".join(f"{6 + i} 0 R" for i in range(len(links)))
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            f"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R "
            f"/Annots [{annots}] >> endobj\n"
        ).encode(),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(content)} >> stream\n".encode()
        + content
        + b"\nendstream endobj\n",
    ]
    for i, ((x0, y0, x1, y1), uri) in enumerate(links):
        objs.append(
            f"{6 + i} 0 obj << /Type /Annot /Subtype /Link "
            f"/Rect [{x0} {y0} {x1} {y1}] /Border [0 0 0] "
            f"/A << /S /URI /URI ({uri.decode()}) >> >> endobj\n".encode()
        )
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode())
    buf.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode()
    )
    return bytes(buf)


def _parsed_page() -> tuple[SegmentedPdfPage, float, float]:
    in_doc = InputDocument(
        path_or_stream=BytesIO(_make_pdf()),
        format=InputFormat.PDF,
        backend=ThreadedDoclingParseDocumentBackend,
        filename="links.pdf",
    )
    doc_backend = in_doc._backend
    try:
        page_backend = next(doc_backend.iter_pages())
        assert isinstance(page_backend, ThreadedDoclingParsePageBackend)
        size = page_backend.get_size()
        parsed = page_backend.get_segmented_page()
        assert parsed is not None
        return parsed, size.width, size.height
    finally:
        doc_backend.unload()


def _conversion_result(page: Page) -> ConversionResult:
    input_doc = InputDocument.model_construct(
        file=PurePath("links.pdf"),
        document_hash="0" * 64,
        valid=True,
        format=InputFormat.PDF,
    )
    return ConversionResult(input=input_doc, pages=[page])


def _assemble_and_read(parsed: SegmentedPdfPage, width: float, height: float) -> object:
    bbox = BoundingBox.enclosing_bbox(
        [cell.rect.to_bounding_box() for cell in parsed.word_cells]
    )
    cluster = Cluster(
        id=1,
        label=DocItemLabel.TEXT,
        bbox=bbox,
        cells=parsed.textline_cells,
    )
    page = Page(page_no=1, size=Size(width=width, height=height), parsed_page=parsed)
    page.predictions.layout = LayoutPrediction(clusters=[cluster])
    conv_res = _conversion_result(page)
    page._backend = MagicMock()
    page._backend.is_valid.return_value = True
    list(PageAssembleModel(PageAssembleOptions())(conv_res, [page]))
    assert page.assembled is not None
    conv_res.assembled = AssembledUnit(
        elements=page.assembled.elements,
        body=page.assembled.body,
        headers=page.assembled.headers,
    )
    return ReadingOrderModel(ReadingOrderOptions())(conv_res)


def test_pdf_subspan_and_multi_hyperlinks_emit_inline_group_runs() -> None:
    parsed, width, height = _parsed_page()

    doc = _assemble_and_read(parsed, width, height)

    assert doc.export_to_markdown() == (
        "Resources: [Demo](https://example.com/demo), "
        "[Pitch Deck](https://example.com/deck), "
        "[Blog](https://example.com/blog)"
    )
    inline_groups = [
        child.resolve(doc) for item in doc.texts for child in item.children
    ]
    assert any(isinstance(group, InlineGroup) for group in inline_groups)


def test_pdf_hyperlink_inside_table_cell_becomes_rich_cell() -> None:
    parsed, width, height = _parsed_page()
    bbox = BoundingBox.enclosing_bbox(
        [cell.rect.to_bounding_box() for cell in parsed.word_cells]
    )
    cluster = Cluster(
        id=1,
        label=DocItemLabel.TABLE,
        bbox=bbox,
        cells=parsed.textline_cells,
    )
    table = Table(
        label=DocItemLabel.TABLE,
        id=1,
        page_no=1,
        cluster=cluster,
        otsl_seq=[],
        num_rows=1,
        num_cols=1,
        table_cells=[
            TableCell(
                text="Resources: Demo, Pitch Deck, Blog",
                bbox=bbox,
                start_row_offset_idx=0,
                end_row_offset_idx=1,
                start_col_offset_idx=0,
                end_col_offset_idx=1,
            )
        ],
    )
    page = Page(page_no=1, size=Size(width=width, height=height), parsed_page=parsed)
    page.predictions.layout = LayoutPrediction(clusters=[cluster])
    page.predictions.tablestructure = TableStructurePrediction(
        table_map={cluster.id: table}
    )
    conv_res = _conversion_result(page)
    page._backend = MagicMock()
    page._backend.is_valid.return_value = True
    list(PageAssembleModel(PageAssembleOptions())(conv_res, [page]))
    assert page.assembled is not None
    conv_res.assembled = AssembledUnit(
        elements=page.assembled.elements,
        body=page.assembled.body,
        headers=page.assembled.headers,
    )
    doc = ReadingOrderModel(ReadingOrderOptions())(conv_res)

    (table_item,) = doc.tables
    (cell,) = table_item.data.table_cells
    assert isinstance(cell, RichTableCell)
    group = cell.ref.resolve(doc)
    assert isinstance(group, InlineGroup)
    runs = [child.resolve(doc) for child in group.children]
    assert [
        (run.text, None if run.hyperlink is None else str(run.hyperlink))
        for run in runs
    ] == [
        ("Resources: ", None),
        ("Demo", "https://example.com/demo"),
        (", ", None),
        ("Pitch Deck", "https://example.com/deck"),
        (", ", None),
        ("Blog", "https://example.com/blog"),
    ]
    assert "[Demo](https://example.com/demo)" in doc.export_to_markdown()
