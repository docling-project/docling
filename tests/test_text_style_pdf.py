# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""End-to-end tests for bold, italic and underline recovery in the PDF pipeline."""

from io import BytesIO
from pathlib import Path

import pytest
from docling_core.types.doc.document import InlineGroup
from PIL import Image

from docling.backend.docling_parse_backend import ThreadedDoclingParseDocumentBackend
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    ScriptPositionOptions,
    TextStyleOptions,
)
from docling.document_converter import (
    DocumentConverter,
    ImageFormatOption,
    PdfFormatOption,
)
from docling.utils.pdf_char_geometry import open_pdf
from docling.utils.text_style import read_styled_page
from tests.test_text_style import _line, _pdf

pytestmark = pytest.mark.ml_pdf_model

# Bold and italic fonts, synthetic bold (render mode 2), synthetic italic (a sheared
# matrix) and, drawn in `_write`, an underline under "every".
_CONTENT = (
    _line(
        700,
        ("F1", b"Take one "),
        ("F2", b"tablet"),
        ("F1", b" with "),
        ("F3", b"water"),
        ("F1", b" twice a day."),
    )
    + b"BT 72 670 Td /F1 12 Tf (Do not take it more than ) Tj 2 Tr (once) Tj 0 Tr "
    b"( in an hour.) Tj ET\n"
    + b"BT 1 0 0.33 1 72 640 Tm /F1 12 Tf (Keep out of reach of children.) Tj ET\n"
    + b"BT 72 610 Td /F1 12 Tf (Check the label ) Tj (every) Tj ( time.) Tj ET\n"
)


def _write(tmp_path: Path) -> Path:
    """Write the PDF, with the underline drawn from the real glyph boxes of "every"."""
    with open_pdf(BytesIO(_pdf(_CONTENT))) as pdf:
        page = read_styled_page(pdf, 0)
    k = "".join(c.text for c in page.chars).index("every")
    word = page.chars[k : k + 5]
    x0, x1 = min(c.left for c in word), max(c.right for c in word)
    path = tmp_path / "styles.pdf"
    path.write_bytes(_pdf(_CONTENT + b"%.2f 608.6 %.2f 0.6 re f\n" % (x0, x1 - x0)))
    return path


def _convert(path: Path, backend, enabled: bool):
    options = PdfPipelineOptions(do_ocr=False, do_table_structure=False)
    options.text_style_options = TextStyleOptions(enabled=enabled)
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=options, backend=backend)
        }
    )
    return converter.convert(path).document


def _styled(document) -> list[tuple[str, str]]:
    """(text, style letters) of every styled run."""
    out = []
    for group in document.groups:
        if not isinstance(group, InlineGroup):
            continue
        for ref in group.children:
            item = ref.resolve(document)
            f = item.formatting
            if f is None:
                continue
            letters = "b" * f.bold + "i" * f.italic + "u" * f.underline
            if letters:
                out.append((item.text.strip(), letters))
    return out


@pytest.mark.parametrize(
    "backend", [ThreadedDoclingParseDocumentBackend, PyPdfiumDocumentBackend]
)
def test_marks_bold_and_italic_runs(tmp_path, backend):
    document = _convert(_write(tmp_path), backend, enabled=True)
    styled = _styled(document)
    assert ("tablet", "b") in styled
    assert ("water", "i") in styled
    assert ("once", "b") in styled
    assert ("Keep out of reach of children.", "i") in styled
    assert ("every", "u") in styled
    markdown = document.export_to_markdown()
    assert "Take one **tablet** with *water* twice a day." in markdown


def test_works_after_superscript_and_subscript_recovery(tmp_path):
    # "mg" bold and "2" raised in the same paragraph: the script run is split in place.
    content = (
        b"BT 72 700 Td /F1 12 Tf (Give 5 ) Tj /F2 12 Tf (mg) Tj /F1 12 Tf "
        b"( per m) Tj /F1 7 Tf 4 Ts (2) Tj 0 Ts /F1 12 Tf ( each day.) Tj ET\n"
    )
    path = tmp_path / "both.pdf"
    path.write_bytes(_pdf(content))
    options = PdfPipelineOptions(do_ocr=False, do_table_structure=False)
    options.script_position_options = ScriptPositionOptions(enabled=True)
    options.text_style_options = TextStyleOptions(enabled=True)
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    document = converter.convert(path).document
    assert ("mg", "b") in _styled(document)
    html = document.export_to_html()
    assert "<strong>mg</strong>" in html
    assert "<sup>2</sup>" in html


def test_disabled_leaves_the_document_unchanged(tmp_path):
    path = _write(tmp_path)
    document = _convert(path, ThreadedDoclingParseDocumentBackend, enabled=False)
    assert not _styled(document)
    assert "Take one tablet with water twice a day." in document.export_to_markdown()


def test_image_input_is_skipped_without_a_warning(tmp_path, caplog):
    """The PDF pipeline also converts images, which have no PDF characters."""
    image = tmp_path / "page.png"
    Image.new("RGB", (200, 100), "white").save(image)
    options = PdfPipelineOptions(do_ocr=False, do_table_structure=False)
    options.text_style_options = TextStyleOptions(enabled=True)
    converter = DocumentConverter(
        format_options={InputFormat.IMAGE: ImageFormatOption(pipeline_options=options)}
    )

    with caplog.at_level("WARNING", logger="docling.models.stages.text_style"):
        converter.convert(image)

    assert not [r for r in caplog.records if "recovery" in r.getMessage()]
