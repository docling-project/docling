# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for PowerPoint files saved as Strict Open XML presentations."""

import re
import zipfile
from io import BytesIO
from pathlib import Path

import pytest
from pptx import Presentation
from pptx.util import Inches

from docling.backend.mspowerpoint_backend import MsPowerpointDocumentBackend
from docling.backend.utils.archive_limits import (
    ArchiveLimits,
    check_archive_limits,
    read_member,
)
from docling.datamodel.backend_options import MsPowerpointBackendOptions
from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.document import InputDocument
from docling.exceptions import SecurityError

from .test_backend_pptx import get_converter

_SAMPLE = Path("./tests/data/pptx/sources/powerpoint_sample.pptx")


def _read_parts(source: Path | BytesIO) -> dict[str, bytes]:
    limits = ArchiveLimits.from_options(MsPowerpointBackendOptions())
    with zipfile.ZipFile(source) as archive:
        check_archive_limits(archive, limits)
        return {
            part.filename: read_member(archive, part, limits.max_file_bytes)
            for part in archive.infolist()
        }


def _as_strict(source: Path | BytesIO) -> bytes:
    """Copy a presentation with Strict namespaces and relationship types."""
    stream = BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in _read_parts(source).items():
            if name.endswith((".xml", ".rels")):
                data = re.sub(
                    rb"http://schemas\.openxmlformats\.org/(?!package/)([\w-]+)/2006/",
                    rb"http://purl.oclc.org/ooxml/\1/",
                    data,
                )
                # The MIME type keeps its hyphen.
                data = data.replace(b"/extended-properties", b"/extendedProperties")
            archive.writestr(name, data)
    return stream.getvalue()


@pytest.fixture(scope="module")
def strict_pptx() -> bytes:
    return _as_strict(_SAMPLE)


def test_pptx_strict_namespaces(strict_pptx: bytes) -> None:
    """Only package names keep the schemas.openxmlformats.org prefix."""
    parts = _read_parts(BytesIO(strict_pptx))
    rels = parts["_rels/.rels"]
    assert b"http://schemas.openxmlformats.org/package/2006/relationships" in rels
    assert (
        b"http://purl.oclc.org/ooxml/officeDocument/relationships/officeDocument"
        in rels
    )
    assert (
        b"http://purl.oclc.org/ooxml/officeDocument/extendedProperties"
        in parts["docProps/app.xml"]
    )
    for name, data in parts.items():
        if name.endswith((".xml", ".rels")):
            assert not re.search(
                rb"http://schemas\.openxmlformats\.org/(?!package/)", data
            ), name


@pytest.mark.parametrize("as_stream", [False, True], ids=["path", "stream"])
def test_pptx_strict_matches_sample(
    tmp_path: Path, strict_pptx: bytes, as_stream: bool
) -> None:
    """The Strict presentation gives the same Markdown as the original."""
    converter = get_converter()
    expected = converter.convert(_SAMPLE).document.export_to_markdown()
    assert "Test Table Slide" in expected

    if as_stream:
        source = DocumentStream(name="strict.pptx", stream=BytesIO(strict_pptx))
    else:
        source = tmp_path / "strict.pptx"
        source.write_bytes(strict_pptx)

    result = converter.convert(source)

    assert result.status == ConversionStatus.SUCCESS
    assert result.document.export_to_markdown() == expected


def test_pptx_strict_rejects_unsafe_member(strict_pptx: bytes) -> None:
    """The backend must propagate SecurityError for an unsafe ZIP member."""
    stream = BytesIO(strict_pptx)
    with zipfile.ZipFile(stream, "a") as archive:
        archive.writestr("../evil.xml", b"<x/>")
    stream.seek(0)

    in_doc = InputDocument.model_construct(
        file=Path("strict.pptx"), document_hash="0" * 64, format=InputFormat.PPTX
    )
    with pytest.raises(SecurityError, match="ZIP slip"):
        MsPowerpointDocumentBackend(in_doc, stream)


def test_pptx_strict_preserves_fragment_link() -> None:
    """A fragment-only target on a text run must survive the Strict rewrite."""
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(0), Inches(0), Inches(4), Inches(1))
    run = box.text_frame.paragraphs[0].add_run()
    run.text = "Jump"
    run.hyperlink.address = "#anchor"
    stream = BytesIO()
    presentation.save(stream)

    source = DocumentStream(name="strict.pptx", stream=BytesIO(_as_strict(stream)))
    result = get_converter().convert(source)

    assert result.status == ConversionStatus.SUCCESS
    assert "[Jump](#anchor)" in result.document.export_to_markdown()
