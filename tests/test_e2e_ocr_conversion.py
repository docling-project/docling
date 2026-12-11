# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import sys
from pathlib import Path

import pytest

from docling.backend.docling_parse_backend import ThreadedDoclingParseDocumentBackend
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.accelerator_options import AcceleratorDevice
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import (
    EasyOcrOptions,
    OcrMacOptions,
    OcrMode,
    OcrOptions,
    PdfPipelineOptions,
    RapidOcrOptions,
    TesseractCliOcrOptions,
    TesseractOcrOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption

from .groundtruth_paths import get_ocr_groundtruth_paths
from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import verify_conversion_result_v2

GENERATE_V2 = GEN_TEST_DATA
pytestmark = pytest.mark.ml_ocr


def get_pdf_paths():
    # Define the directory you want to search
    directory = Path("./tests/data/ocr/sources")

    # List all PDF files in the directory and its subdirectories
    pdf_files = sorted(directory.rglob("ocr_test*.pdf"))

    return pdf_files


def get_converter(ocr_options: OcrOptions):
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = True
    pipeline_options.do_table_structure = True
    pipeline_options.table_structure_options.do_cell_matching = True
    pipeline_options.ocr_options = ocr_options
    pipeline_options.accelerator_options.device = AcceleratorDevice.CPU

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options,
                backend=ThreadedDoclingParseDocumentBackend,
            )
        }
    )

    return converter


def test_e2e_conversions():
    pdf_paths = get_pdf_paths()

    # Each config is (OcrOptions, supports_rotation)
    configs: list[tuple[OcrOptions, bool]] = [
        # Default OCR mode
        (TesseractOcrOptions(), True),
        (TesseractCliOcrOptions(), True),
        (EasyOcrOptions(), False),
        (TesseractOcrOptions(psm=3), True),
        # Layout-regions OCR
        (TesseractOcrOptions(mode=OcrMode.LAYOUT_REGIONS), True),
        (TesseractCliOcrOptions(mode=OcrMode.LAYOUT_REGIONS), True),
        (EasyOcrOptions(mode=OcrMode.LAYOUT_REGIONS), False),
        # Full page OCR
        (TesseractOcrOptions(mode=OcrMode.FULL_PAGE), True),
        (TesseractOcrOptions(mode=OcrMode.FULL_PAGE, lang=[]), True),
        (TesseractCliOcrOptions(mode=OcrMode.FULL_PAGE), True),
        (TesseractCliOcrOptions(mode=OcrMode.FULL_PAGE, lang=[]), True),
        (EasyOcrOptions(mode=OcrMode.FULL_PAGE), False),
    ]

    for rapidocr_backend in ["onnxruntime", "torch"]:
        configs.append((RapidOcrOptions(backend=rapidocr_backend), False))
        configs.append(
            (
                RapidOcrOptions(backend=rapidocr_backend, mode=OcrMode.FULL_PAGE),
                False,
            )
        )
        configs.append(
            (
                RapidOcrOptions(
                    backend=rapidocr_backend,
                    mode=OcrMode.FULL_PAGE,
                    rec_font_path="test",
                    rapidocr_params={"Rec.font_path": None},  # overwrites rec_font_path
                ),
                False,
            )
        )

    # Orientation detection must not change the upright pages
    configs.append((RapidOcrOptions(detect_orientation=True), False))
    configs.append(
        (RapidOcrOptions(detect_orientation=True, mode=OcrMode.FULL_PAGE), False)
    )

    # only works on mac
    if "darwin" == sys.platform:
        configs.append((OcrMacOptions(), True))
        configs.append((OcrMacOptions(mode=OcrMode.FULL_PAGE), True))

    for ocr_options, supports_rotation in configs:
        print(
            f"Converting with ocr_engine: {ocr_options.kind}, language: {ocr_options.lang}"
        )
        converter = get_converter(ocr_options=ocr_options)
        for pdf_path in pdf_paths:
            if not supports_rotation and "rotated" in pdf_path.name:
                continue
            print(f"converting {pdf_path}")

            doc_result: ConversionResult = converter.convert(pdf_path)

            verify_conversion_result_v2(
                gt=get_ocr_groundtruth_paths(
                    pdf_path, mode=ocr_options.mode, engine=ocr_options.kind
                ),
                doc_result=doc_result,
                generate=GENERATE_V2,
                fuzzy=True,
            )


def test_rapidocr_keeps_word_spaces_in_short_lines():
    """RapidOCR keeps the spaces of the short lines on a page that also has long lines.

    RapidOCR pads the lines of a recognition batch to the widest line, and the default
    recognizer drops spaces from the padded lines (docling#2887).
    """
    pdf_path = Path("./tests/data/ocr/sources/scanned_mixed_line_widths.pdf")
    converter = get_converter(ocr_options=RapidOcrOptions(mode=OcrMode.FULL_PAGE))

    text = converter.convert(pdf_path).document.export_to_markdown()

    assert "Discharge report of 12 March 2024" in text
    assert "Medication: Olanzapine 10 mg at night" in text
