# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Mixed Arabic-English PDF lines stay in logical reading order.

The fixture was printed by headless Chromium from HTML with a right-to-left line
containing Latin words and a left-to-right line containing an Arabic phrase. The
text layer stores those runs in visual order, and docling-parse reverses the Latin
run inside the RTL line and the runs of the LTR line.
"""

from pathlib import Path

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import NativePdfPipelineOptions
from docling.document_converter import DocumentConverter, NativePdfFormatOption

PDF_PATH = Path("tests/data/pdf/fixtures/mixed_arabic_english.pdf")

EXPECTED_LINES = [
    "أطلقت الشركة خدمة 5G بالتعاون مع Nokia، وبلغت السرعة 850 Mbps في",
    "الاختبار الأول.",
    "The new office opened in March with فريق المبيعات and 37 staff.",
]


def test_mixed_arabic_english_pdf_keeps_logical_line_order() -> None:
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: NativePdfFormatOption(
                pipeline_options=NativePdfPipelineOptions(generate_page_images=False)
            )
        }
    )

    result = converter.convert(PDF_PATH)

    assert result.status == ConversionStatus.SUCCESS
    assert [item.text for item in result.document.texts] == EXPECTED_LINES
