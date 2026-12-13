# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import codecs
from io import BytesIO

import pytest

from docling.backend.latex.utils.encoding import decode_latex_content
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.document_converter import DocumentConverter


@pytest.mark.parametrize(
    ("encoding", "inputenc", "text"),
    [
        ("cp1252", "cp1252", "The \u201cquoted\u201d price is 5\u20ac \u2013 net."),
        ("latin-1", "latin1", "Résumé of the thesis."),
    ],
    ids=["cp1252", "latin-1"],
)
@pytest.mark.parametrize("from_path", [False, True], ids=["stream", "path"])
def test_latex_8bit_source_decoded(tmp_path, encoding, inputenc, text, from_path):
    """Windows-1252 punctuation is not decoded as Latin-1 control characters."""
    latex = (
        "\\documentclass{article}\n"
        f"\\usepackage[{inputenc}]{{inputenc}}\n"
        "\\begin{document}\n"
        f"{text}\n"
        "\\end{document}\n"
    ).encode(encoding)
    path = tmp_path / "main.tex"
    path.write_bytes(latex)
    source = (
        path if from_path else DocumentStream(name="main.tex", stream=BytesIO(latex))
    )

    converter = DocumentConverter(allowed_formats=[InputFormat.LATEX])
    md = converter.convert(source).document.export_to_markdown()

    assert text in md


@pytest.mark.parametrize(
    ("bom", "encoding"),
    [
        (codecs.BOM_UTF8, "utf-8"),
        (codecs.BOM_UTF16_LE, "utf-16-le"),
        (codecs.BOM_UTF16_BE, "utf-16-be"),
        (codecs.BOM_UTF32_LE, "utf-32-le"),
        (codecs.BOM_UTF32_BE, "utf-32-be"),
    ],
    ids=["utf-8", "utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be"],
)
@pytest.mark.parametrize("from_path", [False, True], ids=["stream", "path"])
def test_latex_source_with_byte_order_mark_decoded(tmp_path, bom, encoding, from_path):
    """A byte-order mark states the encoding of the source and is not text."""
    text = "Résumé of the thesis."
    latex = bom + f"{text}\n".encode(encoding)
    path = tmp_path / "chapter.tex"
    path.write_bytes(latex)
    source = (
        path if from_path else DocumentStream(name="chapter.tex", stream=BytesIO(latex))
    )

    converter = DocumentConverter(allowed_formats=[InputFormat.LATEX])
    document = converter.convert(source).document

    assert [item.text for item in document.texts] == [text]


def test_decode_latex_content_falls_back_to_latin1(tmp_path):
    """Bytes that Windows-1252 leaves undefined still decode as Latin-1."""
    raw = b"caf\xe9 \x81"
    path = tmp_path / "main.tex"
    path.write_bytes(raw)

    assert decode_latex_content(BytesIO(raw)) == "café \x81"
    assert decode_latex_content(path) == "café \x81"


def test_decode_latex_content_of_a_missing_file_is_empty(tmp_path):
    assert decode_latex_content(tmp_path / "missing.tex") == ""
