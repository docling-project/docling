# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Replay Granite 2B and TableFormer V2 on the public PDF from docling#2223.

The PDF is WO2024040109 p. 146, https://github.com/user-attachments/files/22197268/WO2024040109-eval-small.pdf.
predictions.json contains the primary and picture/layout MLX transcripts and TableFormer V2 cell boxes in page points.
"""

import json
from pathlib import Path

import pytest
from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DoclingDocument,
    RichTableCell,
    TableCell,
)
from PIL import ImageOps

from docling.datamodel.base_models import InputFormat, Table
from docling.datamodel.pipeline_options import (
    DocLangOptions,
    VlmConvertOptions,
    VlmPipelineOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.models.inference_engines.vlm import VlmEngineOutput
from docling.models.stages.table_structure.table_structure_model_v2 import (
    TableStructureModelV2,
)
from docling.pipeline.vlm_pipeline import VlmPipeline

_DATA = Path(__file__).parent / "data/pdf/granite_table_pictures"


@pytest.fixture
def replay(monkeypatch):
    records = json.loads((_DATA / "predictions.json").read_text())
    prompts = []

    class RecordedGranite:
        def predict_batch(self, inputs):
            answers = []
            for item in inputs:
                prompts.append(item.prompt)
                text = (
                    records["page"] if item.prompt == "<doclang>" else records["layout"]
                )
                answers.append(VlmEngineOutput(text=text))
            return answers

    def predict_crop(self, *, table_image, table_cluster, page_no):
        assert table_image.width < 1190 and table_image.height < 1684
        cells = [
            TableCell(
                text="",
                bbox=BoundingBox.from_tuple(tuple(box), origin=CoordOrigin.TOPLEFT),
                start_row_offset_idx=row,
                end_row_offset_idx=row + 1,
                start_col_offset_idx=col,
                end_col_offset_idx=col + 1,
                column_header=row == 0,
            )
            for row, col, box in records["cells"]
        ]
        return Table(
            id=0,
            label=table_cluster.label,
            cluster=table_cluster,
            page_no=page_no,
            num_rows=3,
            num_cols=5,
            table_cells=cells,
            otsl_seq=[],
        )

    monkeypatch.setattr(
        "docling.models.stages.vlm_convert.vlm_convert_model.create_vlm_engine",
        lambda **kw: RecordedGranite(),
    )
    monkeypatch.setattr(TableStructureModelV2, "__init__", lambda self, **kw: None)
    monkeypatch.setattr(TableStructureModelV2, "predict_table_crop", predict_crop)
    options = VlmPipelineOptions(
        vlm_options=VlmConvertOptions.from_preset(
            "granite_docling_v2_2b", doclang=DocLangOptions(recover_table_pictures=True)
        ),
        generate_picture_images=True,
        images_scale=2,
    )
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=VlmPipeline, pipeline_options=options
            )
        }
    )
    return records, prompts, converter.convert


@pytest.mark.parametrize("initial_pictures", [0, 1, 2])
def test_issue_2223_preserves_each_structure_under_its_compound(
    replay, initial_pictures
):
    import xml.etree.ElementTree as ET

    records, prompts, convert = replay
    primary = ET.fromstring(records["page"])
    drawings = ET.fromstring(records["layout"]).findall("picture")
    primary.extend(drawings[:initial_pictures])
    records["page"] = ET.tostring(primary, encoding="unicode")
    result = convert(_DATA / "WO2024040109.pdf")
    assert not result.errors
    expected = ["<doclang>"]
    if initial_pictures < 2:
        expected.append("<doclang> [<picture>, <layout>]")
    assert prompts == expected
    doc = DoclingDocument.model_validate_json(
        result.document.model_dump_json(by_alias=True)
    )
    assert len(doc.tables) == 1 and len(doc.pictures) == 2
    table = doc.tables[0]
    assert (table.data.num_rows, table.data.num_cols) == (3, 5)
    grid = table.data.grid
    assert grid[0][1].text == "Structure"
    assert grid[1][3].text == "590.5"
    for row, compound, min_y, max_y in [(1, "1-4", 280, 355), (2, "1-5", 570, 645)]:
        assert grid[row][0].text == compound
        cell = grid[row][1]
        assert isinstance(cell, RichTableCell)
        group = cell.ref.resolve(doc)
        assert group.parent == table.get_ref() and len(group.children) == 1
        picture = group.children[0].resolve(doc)
        assert (
            picture.parent == group.get_ref()
            and picture.get_ref() not in doc.body.children
        )
        assert (
            min_y
            < picture.prov[0].bbox.to_top_left_origin(doc.pages[1].size.height).t
            < max_y
        )
        assert (
            picture.image
            and ImageOps.grayscale(picture.image.pil_image).getextrema()[0] < 128
        )


@pytest.mark.parametrize("missing", ["column header", "predicted cell"])
def test_insufficient_evidence_keeps_layout_pictures_at_page_level(replay, missing):
    records, _, convert = replay
    if missing == "column header":
        records["page"] = records["page"].replace("<ched/>#", "<fcel/>#")
    else:
        records["cells"].pop()
    result = convert(_DATA / "WO2024040109.pdf")
    doc = result.document
    assert not result.errors and len(doc.pictures) == 2
    assert all(p.parent == doc.body.get_ref() for p in doc.pictures)
    assert not any(isinstance(c, RichTableCell) for c in doc.tables[0].data.table_cells)


def test_same_position_on_two_pages_keeps_separate_owners(replay, tmp_path):
    import pypdfium2 as pdfium

    _, _, convert = replay
    path = tmp_path / "twice.pdf"
    with (
        pdfium.PdfDocument(_DATA / "WO2024040109.pdf") as page,
        pdfium.PdfDocument.new() as pdf,
    ):
        pdf.import_pages(page)
        pdf.import_pages(page)
        pdf.save(path)
    result = convert(path)
    assert not result.errors
    doc = DoclingDocument.model_validate_json(
        result.document.model_dump_json(by_alias=True)
    )
    assert len(doc.tables) == 2 and len(doc.pictures) == 4
    for page_no, table in enumerate(doc.tables, start=1):
        for row in (1, 2):
            cell = table.data.grid[row][1]
            group = cell.ref.resolve(doc)
            picture = group.children[0].resolve(doc)
            assert group.parent == table.get_ref() and picture.parent == group.get_ref()
            assert table.prov[0].page_no == picture.prov[0].page_no == page_no
