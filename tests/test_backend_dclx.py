# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import tempfile
from io import BytesIO
from pathlib import Path

import pytest
from docling_core.types.doc import DocItemLabel, DoclingDocument, ImageRef, Size
from PIL import Image

from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.document import _DocumentConversionInput
from docling.document_converter import DocumentConverter

DOCLANG_XML = """<doclang>
  <heading>DocLang Title</heading>
  <text>Hello world</text>
  <table>
    <fcel/><text>H1</text><fcel/><text>H2</text><nl/>
    <fcel/><text>C1</text><fcel/><text>C2</text><nl/>
  </table>
</doclang>
"""


def _write_dclx_archive(path: Path, *, xml: str = DOCLANG_XML) -> None:
    DocumentConverter(allowed_formats=[InputFormat.XML_DOCLANG]).convert_string(
        xml,
        format=InputFormat.XML_DOCLANG,
        name=f"{path.stem}.dclg.xml",
    ).document.save_as_doclang_archive(filename=path)


def test_dclx_backend_converts_path(tmp_path: Path):
    archive_path = tmp_path / "sample.dclx"
    _write_dclx_archive(archive_path)

    result = DocumentConverter(allowed_formats=[InputFormat.DCLX]).convert(archive_path)

    assert result.input.format == InputFormat.DCLX
    assert result.document.texts[0].label == DocItemLabel.TITLE
    assert result.document.texts[0].text == "DocLang Title"
    assert result.document.texts[1].text == "Hello world"
    assert len(result.document.tables) == 1


def test_dclx_backend_converts_stream(tmp_path: Path):
    archive_path = tmp_path / "sample.dclx"
    _write_dclx_archive(archive_path)
    stream = DocumentStream(
        name="sample.dclx",
        stream=BytesIO(archive_path.read_bytes()),
    )

    result = DocumentConverter(allowed_formats=[InputFormat.DCLX]).convert(stream)

    assert result.input.format == InputFormat.DCLX
    assert result.document.export_to_markdown().startswith("# DocLang Title")


def test_dclx_stream_keeps_page_images_and_leaves_no_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    doc = DoclingDocument(name="sample")
    doc.add_page(
        page_no=1,
        size=Size(width=40, height=40),
        image=ImageRef.from_pil(Image.new("RGB", (40, 40), "blue"), dpi=72),
    )
    doc.add_text(label=DocItemLabel.TEXT, text="Hello world")
    archive_path = tmp_path / "sample.dclx"
    doc.save_as_doclang_archive(filename=archive_path)

    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_root))
    converter = DocumentConverter(allowed_formats=[InputFormat.DCLX])
    from_path = converter.convert(archive_path).document
    from_stream = converter.convert(
        DocumentStream(name="sample.dclx", stream=BytesIO(archive_path.read_bytes()))
    ).document

    # A stream must give the same document as the file: the page image is held
    # in the document, not as a path to an extracted copy of the archive.
    assert from_stream.export_to_dict() == from_path.export_to_dict()
    assert list(temp_root.iterdir()) == []


def test_dclx_guess_format_by_extension(tmp_path: Path):
    dci = _DocumentConversionInput(path_or_stream_iterator=[])
    archive_path = tmp_path / "sample.dclx"
    _write_dclx_archive(archive_path)

    assert dci._guess_format(archive_path) == InputFormat.DCLX

    stream = DocumentStream(
        name="sample.dclx",
        stream=BytesIO(archive_path.read_bytes()),
    )
    assert dci._guess_format(stream) == InputFormat.DCLX


def test_dclx_not_guessed_without_dclx_extension(tmp_path: Path):
    dci = _DocumentConversionInput(path_or_stream_iterator=[])
    archive_path = tmp_path / "sample.dclx"
    _write_dclx_archive(archive_path)

    zip_path = tmp_path / "archive.zip"
    zip_path.write_bytes(archive_path.read_bytes())
    assert dci._guess_format(zip_path) is None

    extensionless_path = tmp_path / "archive_no_ext"
    extensionless_path.write_bytes(archive_path.read_bytes())
    assert dci._guess_format(extensionless_path) is None

    stream = DocumentStream(
        name="archive.zip",
        stream=BytesIO(zip_path.read_bytes()),
    )
    assert dci._guess_format(stream) is None


ROUNDTRIP_GT_PATHS = [
    Path("tests/data/md_deepseek/groundtruth/deepseek_simple.md.json"),
]


@pytest.mark.parametrize("gt_path", ROUNDTRIP_GT_PATHS)
def test_dclx_roundtrip_from_groundtruth(gt_path: Path, tmp_path: Path):
    original_doc = DoclingDocument.load_from_json(gt_path)
    archive_path = tmp_path / f"{gt_path.stem}.dclx"
    original_doc.save_as_doclang_archive(filename=archive_path)

    result = DocumentConverter(allowed_formats=[InputFormat.DCLX]).convert(archive_path)
    roundtrip_doc = result.document

    assert roundtrip_doc.export_to_markdown() == original_doc.export_to_markdown()
