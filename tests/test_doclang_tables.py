# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ImageRefMode,
    PictureClassificationMetaField,
    PictureMeta,
    ProvenanceItem,
    RichTableCell,
    Size,
    TableData,
)
from docling_core.types.doc.document import PictureClassificationPrediction
from docling_core.types.doc.page import BoundingRectangle, TextCell
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from docling.backend.pdf_backend import PdfDocumentBackend
from docling.cli.main import _save_markdown, app
from docling.datamodel.base_models import (
    ConversionStatus,
    InputFormat,
    Page,
    VlmPrediction,
)
from docling.datamodel.pipeline_options import DocLangOptions, VlmConvertOptions
from docling.models.stages.vlm_convert.doclang_diagrams import DiagramPage
from docling.models.stages.vlm_convert.doclang_tables import (
    _grid,
    restore_table_diagrams,
)
from docling.models.stages.vlm_convert.vlm_convert_model import VlmConvertModel
from docling.pipeline.vlm_pipeline import VlmPipeline


def test_join_keeps_pictures_in_their_original_cells():
    first = DoclingDocument(name="cover")
    first.add_page(page_no=1, size=Size(width=120, height=140))
    first.add_picture()
    second = DoclingDocument(name="drawings")
    second.add_page(page_no=1, size=Size(width=120, height=140))
    table = second.add_table(data=TableData(num_rows=3, num_cols=1))
    for row in range(3):
        box = BoundingBox(l=10, t=40 * row, r=100, b=40 * row + 30)
        pic = second.add_picture(
            parent=table, prov=ProvenanceItem(bbox=box, page_no=1, charspan=(0, 0))
        )
        table.data.table_cells.append(
            RichTableCell(
                text="",
                ref=pic.get_ref(),
                bbox=box,
                start_row_offset_idx=row,
                end_row_offset_idx=row + 1,
                start_col_offset_idx=0,
                end_col_offset_idx=1,
            )
        )
    pipeline = VlmPipeline.__new__(VlmPipeline)
    pipeline._response_format = Mock(return_value=None)
    joined = pipeline._join_page_documents([(1, first), (2, second)])
    cells = joined.tables[0].data.table_cells
    assert [
        (
            cell.ref.resolve(joined).prov[0].page_no,
            cell.ref.resolve(joined).prov[0].bbox.t,
        )
        for cell in cells
    ] == [(2, 0), (2, 40), (2, 80)]


def _rules():
    return [BoundingBox(l=0, t=y, r=100, b=y) for y in (0, 20, 60)] + [
        BoundingBox(l=40, t=40, r=100, b=40),
        BoundingBox(l=0, t=0, r=0, b=60),
        BoundingBox(l=40, t=0, r=40, b=60),
        BoundingBox(l=70, t=0, r=70, b=40),
        BoundingBox(l=100, t=0, r=100, b=60),
    ]


def test_ruled_table_uses_intersections_for_merged_cells():
    grid = _grid(_rules(), BoundingBox(l=0, t=0, r=100, b=60))

    assert (grid.num_rows, grid.num_cols) == (3, 3)
    assert len(grid.table_cells) == 7
    assert grid.grid[1][0].row_span == 2
    assert grid.grid[2][0].bbox.as_tuple() == (0, 20, 40, 60)
    assert grid.grid[2][1].col_span == 2
    assert grid.grid[2][2].bbox.as_tuple() == (40, 40, 100, 60)


def test_incomplete_outer_border_leaves_recognition_intact():
    assert _grid(_rules()[:-1], BoundingBox(l=0, t=0, r=100, b=60)) is None


@pytest.fixture
def diagram_page():
    size = Size(width=100, height=100)
    page = Page(page_no=1, size=size)
    doc = DoclingDocument(name="cells")
    doc.add_page(page_no=1, size=size)
    table = doc.add_table(
        data=TableData(num_rows=1, num_cols=1),
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=0, t=0, r=100, b=60), charspan=(0, 0)
        ),
    )
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Table of ports")
    table.captions.append(caption.get_ref())
    backend = Mock()
    page._backend = backend
    backend.get_shape_lines.return_value = _rules()
    backend.get_segmented_page.return_value = SimpleNamespace(
        word_cells=[
            TextCell(
                index=0,
                text="A&B",
                orig="A&B",
                from_ocr=False,
                rect=BoundingRectangle.from_bounding_box(
                    BoundingBox(l=6, t=5, r=31, b=15)
                ),
            ),
            TextCell(
                index=1,
                text="Data",
                orig="Data",
                from_ocr=False,
                rect=BoundingRectangle.from_bounding_box(
                    BoundingBox(l=6, t=28, r=31, b=36)
                ),
            ),
        ]
    )
    backend.has_content_in.side_effect = lambda *, bbox: bbox.l > 40 and bbox.t < 80
    image = Image.new("RGB", (300, 300), "white")
    ImageDraw.Draw(image).line((139, 90, 190, 90), fill="black", width=3)
    page._image_cache = {3: image}
    return page, doc


@pytest.mark.parametrize("option", [None, "--doclang-hybrid", "--doclang-native-first"])
def test_doclang_picture_export_requires_opt_in(tmp_path, monkeypatch, option):
    doc = DoclingDocument(name="chart")
    doc.add_page(page_no=1, size=Size(width=100, height=100))
    picture = doc.add_picture(
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=10, t=10, r=90, b=70), charspan=(0, 0)
        )
    )
    picture.meta = PictureMeta(
        classification=PictureClassificationMetaField(
            predictions=[
                PictureClassificationPrediction(
                    class_name="bar_chart", confidence=0.99, created_by="classifier"
                )
            ]
        )
    )
    caption = doc.add_text(
        label=DocItemLabel.CAPTION,
        text="Figure 1: caption",
        parent=picture,
        prov=ProvenanceItem(
            page_no=1, bbox=BoundingBox(l=10, t=75, r=90, b=85), charspan=(0, 17)
        ),
    )
    picture.captions.append(caption.get_ref())
    page = Page(page_no=1)
    page.predictions.vlm_response = VlmPrediction(text="<doclang><picture/></doclang>")
    source = tmp_path / "chart.pdf"
    source.write_bytes(b"%PDF-1.4")
    result = SimpleNamespace(
        document=doc,
        pages=[page],
        status=ConversionStatus.SUCCESS,
        input=SimpleNamespace(format=InputFormat.PDF, file=source),
    )
    monkeypatch.setattr(
        "docling.document_converter.DocumentConverter.convert_all",
        lambda *args, **kwargs: [result],
    )
    args = [
        str(source),
        "--image-export-mode",
        "placeholder",
        "--vlm-model",
        "granite_docling_v2_500m",
        "--output",
        str(tmp_path),
    ]
    if option:
        args.append(option)
    run = CliRunner().invoke(app, args)
    assert run.exit_code == 0, run.output
    markdown = (tmp_path / "chart.md").read_text()
    if option:
        assert markdown == "<!-- image -->\n\nFigure 1: caption"
    else:
        assert markdown == "Figure 1: caption\n\n<!-- image -->\n\nBar chart"


@pytest.mark.parametrize("native_first", [False, True])
def test_embedded_diagrams_keep_native_labels_and_spans(
    diagram_page, tmp_path, native_first
):
    page, doc = diagram_page
    page.predictions.vlm_response = VlmPrediction(text="<doclang><table/></doclang>")
    page._backend.get_visible_text_cells.return_value = []
    pipeline = VlmPipeline.__new__(VlmPipeline)
    pipeline.pipeline_options = SimpleNamespace(
        generate_picture_images=True,
        vlm_options=VlmConvertOptions.from_preset(
            "granite_docling_v2_500m",
            doclang=DocLangOptions(hybrid=not native_first, native_first=native_first),
        ),
    )
    pipeline.build_pipe = [Mock(spec=VlmConvertModel)]
    pipeline.enrichment_pipe = []
    pipeline.hybrid_layout_model = None
    backend = Mock(spec=PdfDocumentBackend)
    backend.options = SimpleNamespace(max_image_pixels=10000)
    table = doc.tables[0]
    result = SimpleNamespace(
        document=doc,
        pages=[page],
        _progress=Mock(),
        input=SimpleNamespace(
            format=InputFormat.PDF, file=tmp_path / "missing.pdf", _backend=backend
        ),
    )
    pipeline._page_documents = Mock(return_value=[(DiagramPage(page, result), doc)])
    pipeline._process_page_batch(
        conv_res=result,
        page_batch=[page],
        page_documents={},
        processed_page_nos=set(),
        total_pages=1,
    )
    filename = tmp_path / "table.md"
    _save_markdown(result, filename, ImageRefMode.EMBEDDED, doclang_recovery=True)
    markdown = filename.read_text()
    cell = table.data.grid[1][1]

    assert table.data.grid[0][0].text == "A&B"
    assert table.data.grid[1][0].text == "Data"
    assert isinstance(cell, RichTableCell)
    assert cell.ref.resolve(doc).image.dpi == 216
    assert len(doc.pictures) == 1
    assert doc.validate_tree(doc.body)
    assert markdown.count("Table of ports") == 1
    assert markdown.count('<img src="data:image/png;base64,') == 1
    assert '<td rowspan="2">Data</td>' in markdown
    assert '<td colspan="2"></td>' in markdown
    assert "<th>A&amp;B</th>" in markdown


def test_table_crop_respects_pixel_budget(diagram_page):
    page, doc = diagram_page
    with pytest.raises(ValueError, match="pixels"):
        restore_table_diagrams(page, doc, 10)
    assert doc.pictures == []
    assert doc.tables[0].data.num_rows == 1


def test_ordinary_table_keeps_original_data(diagram_page):
    page, doc = diagram_page
    page._backend.has_content_in.side_effect = None
    page._backend.has_content_in.return_value = False
    original = doc.model_dump()
    restore_table_diagrams(page, doc, 10000)
    assert doc.model_dump() == original
