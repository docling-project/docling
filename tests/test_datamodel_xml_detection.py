# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for UTF-8 BOM and XML DOCTYPE whitespace format detection."""

from io import BytesIO
from pathlib import Path

import pytest

from docling.datamodel.base_models import (
    ConversionStatus,
    DocumentStream,
    InputFormat,
)
from docling.datamodel.document import _DocumentConversionInput
from docling.document_converter import DocumentConverter


@pytest.mark.parametrize("with_decl", [False, True])
@pytest.mark.parametrize("name", ["upload", "sample.xml"])
@pytest.mark.parametrize("from_stream", [False, True])
def test_guess_format_and_convert_utf8_bom_doclang(
    tmp_path: Path, with_decl: bool, name: str, from_stream: bool
) -> None:
    """A DocLang XML file with a UTF-8 BOM is detected and converted."""
    decl = '<?xml version="1.0" encoding="UTF-8"?>\n' if with_decl else ""
    content = (
        b"\xef\xbb\xbf"
        + (
            f"{decl}<doclang><heading>Title</heading><text>Hello DocLang</text></doclang>"
        ).encode()
    )
    if from_stream:
        source: Path | DocumentStream = DocumentStream(
            name=name, stream=BytesIO(content)
        )
    else:
        doc_path = tmp_path / name
        doc_path.write_bytes(content)
        source = doc_path

    dci = _DocumentConversionInput(path_or_stream_iterator=[])
    assert dci._guess_format(source) is InputFormat.XML_DOCLANG

    converter = DocumentConverter(allowed_formats=[InputFormat.XML_DOCLANG])
    result = converter.convert(source)
    assert result.status == ConversionStatus.SUCCESS
    assert "Hello DocLang" in result.document.export_to_markdown()


@pytest.mark.parametrize("sep", ["\n", "\t", "\r\n", "  "])
@pytest.mark.parametrize("doctype_case", ["<!DOCTYPE", "<!doctype"])
@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (
            'us-patent-grant-v4 SYSTEM "us-patent-grant-v45-2014-04-03.dtd">'
            "<us-patent-grant-v4/>",
            InputFormat.XML_USPTO,
        ),
        (
            'article PUBLIC "-//NLM//DTD JATS-archivearticle1.2//EN" "x.dtd">'
            "<article/>",
            InputFormat.XML_JATS,
        ),
    ],
)
def test_guess_format_non_space_doctype_xml(
    sep: str, doctype_case: str, body: str, expected: InputFormat
) -> None:
    """XML DOCTYPE declarations with any XML whitespace are recognized."""
    content = (
        f'<?xml version="1.0" encoding="UTF-8"?>{doctype_case}{sep}{body}'.encode()
    )
    dci = _DocumentConversionInput(path_or_stream_iterator=[])
    stream = DocumentStream(name="doc.xml", stream=BytesIO(content))

    assert dci._guess_format(stream) is expected


@pytest.mark.parametrize("from_stream", [False, True])
def test_convert_utf8_bom_uspto_patn(tmp_path: Path, from_stream: bool) -> None:
    """A USPTO APS text file with a UTF-8 BOM is detected and converted."""
    source_file = Path("./tests/data/uspto/sources/pftaps057006474.txt")
    content = b"\xef\xbb\xbf" + source_file.read_bytes()
    if from_stream:
        source: Path | DocumentStream = DocumentStream(
            name=source_file.name, stream=BytesIO(content)
        )
    else:
        doc_path = tmp_path / source_file.name
        doc_path.write_bytes(content)
        source = doc_path

    dci = _DocumentConversionInput(path_or_stream_iterator=[])
    assert dci._guess_format(source) is InputFormat.XML_USPTO

    converter = DocumentConverter(allowed_formats=[InputFormat.XML_USPTO])
    result = converter.convert(source)
    assert result.status == ConversionStatus.SUCCESS
    assert (
        "Carbocation containing cyanine-type dye"
        in result.document.export_to_markdown()
    )
