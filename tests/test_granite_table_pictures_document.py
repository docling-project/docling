# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Replay Granite 2B and TableFormer V2 on four pages of WO2024040109 Table 1 and Table 8.

WO2024040109_continued.pdf holds PDF pages 3, 4, 21 and 26 of the evaluation excerpt of
the publication behind docling#2223 (printed pages 146, 147, 355 and 359):
- 146: Table 1 with its header row;
- 147: Table 1 continued, without a header row;
- 355: a table whose first row only holds the end of the previous compound's NMR text,
  a row TableFormer V2 does not see;
- 359: a paragraph whose italic chemical name Granite opened as a formula and never closed.

predictions_continued.json holds the recorded answers: Granite's ``<doclang>`` and
``<doclang> [<picture>, <layout>]`` transcripts keyed by an 8x8 average hash of the page
image, and TableFormer V2 cell boxes keyed by a 16x16 average hash of the table crop.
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
from PIL import Image, ImageOps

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


def _ahash(image: Image.Image, size: int) -> str:
    pixels = list(image.convert("L").resize((size, size)).getdata())
    mean = sum(pixels) / len(pixels)
    return "".join("1" if p > mean else "0" for p in pixels)


def _nearest(records: list[dict], key: str) -> dict:
    distance, record = min(
        (sum(a != b for a, b in zip(r["hash"], key)), i) for i, r in enumerate(records)
    )
    assert distance <= len(key) // 8, "no recorded answer for this image"
    return records[record]


def _convert(monkeypatch, doclang: DocLangOptions):
    records = json.loads((_DATA / "predictions_continued.json").read_text())

    class RecordedGranite:
        def predict_batch(self, inputs):
            return [
                VlmEngineOutput(
                    text=_nearest(
                        [r for r in records["engine"] if r["prompt"] == item.prompt],
                        _ahash(item.image, 8),
                    )["text"]
                )
                for item in inputs
            ]

    def predict_crop(self, *, table_image, table_cluster, page_no):
        record = _nearest(records["tableformer"], _ahash(table_image, 16))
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
            for row, col, box in record["cells"]
        ]
        return Table(
            id=0,
            label=table_cluster.label,
            cluster=table_cluster,
            page_no=page_no,
            num_rows=record["num_rows"],
            num_cols=record["num_cols"],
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
            "granite_docling_v2_2b", doclang=doclang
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
    return converter.convert(
        _DATA / "WO2024040109_continued.pdf", raises_on_error=False
    )


@pytest.fixture
def convert(monkeypatch):
    result = _convert(
        monkeypatch,
        DocLangOptions(
            recover_table_pictures=True,
            repair_unclosed_formulas=True,
            locate_inline_runs=True,
        ),
    )
    assert not result.errors
    return DoclingDocument.model_validate_json(
        result.document.model_dump_json(by_alias=True)
    )


def _owned(doc: DoclingDocument) -> list[tuple[int, str]]:
    owners = []
    for table in doc.tables:
        for row in table.data.grid:
            cell = row[1]
            if not isinstance(cell, RichTableCell):
                continue
            pictures = [
                child.resolve(doc)
                for child in cell.ref.resolve(doc).children
                if child.cref.startswith("#/pictures/")
            ]
            assert len(pictures) == 1
            image = pictures[0].image
            assert image and ImageOps.grayscale(image.pil_image).getextrema()[0] < 128
            owners.append((table.prov[0].page_no, row[0].text))
    return owners


def test_each_compound_owns_its_drawing_across_page_breaks(convert) -> None:
    doc = convert
    assert _owned(doc) == [
        (1, "1-4"),
        (1, "1-5"),
        (2, "1-6"),
        (2, "1-7"),
        (3, "10-4"),
        (3, "10-5"),
        (4, "11-2"),
        (4, "11-3"),
    ]
    assert all(p.parent != doc.body.get_ref() for p in doc.pictures)


def test_the_page_with_an_unclosed_formula_keeps_its_content(convert) -> None:
    page = convert.export_to_markdown(page_no=4)
    assert "Fraction collection was triggered by MS" in page
    assert "571.2" in page and "11-3" in page


def test_without_the_repair_the_page_with_an_unclosed_formula_stays_empty(
    monkeypatch,
) -> None:
    result = _convert(monkeypatch, DocLangOptions(recover_table_pictures=True))
    assert [error.page_no for error in result.errors] == [4]
    assert "DoclangDeserializer failed" in result.errors[0].error_message
