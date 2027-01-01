# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Integration test for a heading printed just above a picture (issue #6304)."""

import ctypes
from io import BytesIO

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
import pytest
from PIL import Image, ImageDraw, ImageFont

from docling.datamodel.accelerator_options import AcceleratorDevice
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

pytestmark = pytest.mark.ml_pdf_model

LINES = """\
680 16 Visitor report
655 11 This report sets out how many people came to the centre and when it is open.
641 11 The numbers are counted at the door each day.
612 13 Opening hours
592 11 The centre is open every day from nine to five.
523 13 Visitors
334 13 What to bring
314 11 Bring your ticket and a bottle of water."""


def _chart() -> Image.Image:
    image = Image.new("RGB", (480, 260), "white")
    draw = ImageDraw.Draw(image)
    draw.line([(60, 20), (60, 215), (460, 215)], fill=(60, 60, 60), width=2)
    for index, value in enumerate([90, 120, 150, 175]):
        left = 95 + index * 95
        draw.rectangle([left, 215 - value, left + 55, 214], fill=(79, 129, 189))
        font = ImageFont.load_default(16)
        draw.text((left + 8, 225), str(2022 + index), fill="black", font=font)
    return image


def _heading_above_picture_pdf() -> BytesIO:
    """Draw LINES (baseline, font size, text) and a chart 7 pt below "Visitors"."""
    pdf = pdfium.PdfDocument.new()
    page = pdf.new_page(612, 792)
    for entry in LINES.splitlines():
        baseline, size, text = entry.split(" ", 2)
        bold = int(size) > 11
        font = b"Helvetica-Bold" if bold else b"Helvetica"
        line = pdfium_c.FPDFPageObj_NewTextObj(pdf, font, int(size))
        encoded = ctypes.create_string_buffer(f"{text}\0".encode("utf-16-le"))
        pdfium_c.FPDFText_SetText(line, ctypes.cast(encoded, pdfium_c.FPDF_WIDESTRING))
        rgb = (79, 130, 189) if bold else (0, 0, 0)
        pdfium_c.FPDFPageObj_SetFillColor(line, *rgb, 255)
        pdfium_c.FPDFPageObj_Transform(line, 1, 0, 0, 1, 90, int(baseline))
        pdfium_c.FPDFPage_InsertObject(page, line)
    chart = pdfium.PdfImage.new(pdf)
    chart.set_bitmap(pdfium.PdfBitmap.from_pil(_chart()))
    chart.set_matrix(pdfium.PdfMatrix().scale(288, 156).translate(99, 360))
    page.insert_obj(chart)
    page.gen_content()
    stream = BytesIO()
    pdf.save(stream)
    stream.seek(0)
    return stream


def test_heading_is_exported_before_the_picture() -> None:
    options = PdfPipelineOptions(do_ocr=False, do_table_structure=False)
    options.accelerator_options.device = AcceleratorDevice.CPU
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    source = DocumentStream(name="heading.pdf", stream=_heading_above_picture_pdf())
    doc = converter.convert(source).document

    assert (
        "## Visitors\n\n<!-- image -->\n\n## What to bring" in doc.export_to_markdown()
    )
    (picture,) = doc.pictures
    assert picture.prov[0].bbox.t == pytest.approx(516, abs=0.5)
