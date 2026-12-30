# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import codecs
import re
import zipfile
from io import BytesIO
from pathlib import Path

import pytest
from docling_core.types.io import DocumentStream
from pptx import Presentation

from docling.backend import mspowerpoint_backend as pptx_backend_module
from docling.backend.mspowerpoint_backend import MsPowerpointDocumentBackend
from docling.backend.utils.ooxml import (
    _detect_xml_encoding,
    is_strict_ooxml,
    strict_ns_to_transitional,
)
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument, get_input_rejection_cause
from docling.document_converter import DocumentConverter
from docling.exceptions import SecurityError


def _get_converter() -> DocumentConverter:
    return DocumentConverter(allowed_formats=[InputFormat.PPTX])


def _to_strict_ooxml_pptx(
    transitional_bytes: bytes,
    extra_members: dict[str, bytes] | None = None,
    *,
    xml_encoding: str = "utf-8",
    xml_bom: bytes = b"",
    declared_encoding: str | None = None,
) -> bytes:
    """Rewrite a Transitional PPTX archive to use Strict OOXML namespaces."""

    def _to_strict_ns(match: re.Match[str]) -> str:
        segment, tail = match.group(1), match.group(2)
        if segment in {"package", "markup-compatibility", "schemaLibrary"}:
            return match.group(0)
        tail = tail.replace("extended-properties", "extendedProperties")
        tail = tail.replace("custom-properties", "customProperties")
        return f"http://purl.oclc.org/ooxml/{segment}{tail}"

    strict_re = re.compile(
        r"http://schemas\.openxmlformats\.org/([A-Za-z0-9_-]+)/2006(/[A-Za-z0-9_./-]*)?"
    )
    encoding_decl_re = re.compile(
        r'(<\?xml[^>]*\bencoding\s*=\s*["\'])[^"\']+(["\'])',
        re.IGNORECASE,
    )
    out = BytesIO()
    with (
        zipfile.ZipFile(BytesIO(transitional_bytes), "r") as src,
        zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst,
    ):
        for info in src.infolist():
            content = src.read(info)
            if info.filename.endswith((".xml", ".rels")):
                text = strict_re.sub(_to_strict_ns, content.decode("utf-8"))
                if declared_encoding is not None:
                    text = encoding_decl_re.sub(
                        rf"\g<1>{declared_encoding}\g<2>", text, count=1
                    )
                content = xml_bom + text.encode(xml_encoding)
            dst.writestr(info, content)
        for name, content in (extra_members or {}).items():
            dst.writestr(name, content)
    return out.getvalue()


def test_strict_ooxml_pptx_loads_and_extracts_text(tmp_path: Path) -> None:
    """Strict Open XML (.pptx) files normalize to Transitional before python-pptx opens them."""
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "Title"
    slide.placeholders[1].text = "Subtitle"

    transitional = BytesIO()
    prs.save(transitional)
    strict_bytes = _to_strict_ooxml_pptx(transitional.getvalue())

    with zipfile.ZipFile(BytesIO(strict_bytes)) as archive:
        assert is_strict_ooxml(archive) is True

    strict_path = tmp_path / "strict.pptx"
    strict_path.write_bytes(strict_bytes)

    converter = _get_converter()
    for source in (
        strict_path,
        DocumentStream(name="strict.pptx", stream=BytesIO(strict_bytes)),
    ):
        doc = converter.convert(source).document
        texts = [item.text for item in doc.texts]
        assert "Title" in texts
        assert "Subtitle" in texts


@pytest.mark.parametrize(
    ("xml_encoding", "xml_bom", "declared_encoding"),
    [
        pytest.param("utf-16-le", b"\xff\xfe", "UTF-16", id="utf16-le-bom"),
        pytest.param("utf-16-be", b"\xfe\xff", "UTF-16", id="utf16-be-bom"),
        pytest.param("utf-16-le", b"", "UTF-16LE", id="utf16-le-no-bom"),
    ],
)
def test_strict_ooxml_pptx_utf16_loads_and_extracts_text(
    tmp_path: Path,
    xml_encoding: str,
    xml_bom: bytes,
    declared_encoding: str,
) -> None:
    """Strict Open XML (.pptx) packages with UTF-16 XML/rels parts are detected and normalized."""
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "Title"
    slide.placeholders[1].text = "Subtitle"

    transitional = BytesIO()
    prs.save(transitional)
    strict_bytes = _to_strict_ooxml_pptx(
        transitional.getvalue(),
        xml_encoding=xml_encoding,
        xml_bom=xml_bom,
        declared_encoding=declared_encoding,
    )

    with zipfile.ZipFile(BytesIO(strict_bytes)) as archive:
        assert is_strict_ooxml(archive) is True

    strict_path = tmp_path / f"strict_{xml_encoding}.pptx"
    strict_path.write_bytes(strict_bytes)

    doc = _get_converter().convert(strict_path).document
    texts = [item.text for item in doc.texts]
    assert "Title" in texts
    assert "Subtitle" in texts


def test_strict_ooxml_pptx_rejects_zip_slip() -> None:
    """A malicious Strict PPTX surfaces SecurityError instead of DocumentLoadError."""
    prs = Presentation()
    transitional = BytesIO()
    prs.save(transitional)
    evil_bytes = _to_strict_ooxml_pptx(
        transitional.getvalue(), extra_members={"../evil.xml": b"<x/>"}
    )

    in_doc = InputDocument(
        path_or_stream=BytesIO(evil_bytes),
        format=InputFormat.PPTX,
        backend=MsPowerpointDocumentBackend,
        filename="evil.pptx",
    )
    assert not in_doc.valid
    cause = get_input_rejection_cause(in_doc)
    assert isinstance(cause, SecurityError)
    assert "ZIP slip" in str(cause)


def test_transitional_pptx_skips_strict_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transitional PPTX files skip full archive rewriting."""

    def _boom(*args, **kwargs):  # pragma: no cover - only runs on regression
        raise AssertionError("Transitional file must not be normalized")

    monkeypatch.setattr(pptx_backend_module, "normalize_strict_ooxml", _boom)

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "Title"
    pptx_path = tmp_path / "transitional.pptx"
    prs.save(pptx_path)

    doc = _get_converter().convert(pptx_path).document
    assert any(item.text == "Title" for item in doc.texts)


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (codecs.BOM_UTF8 + b"<?xml version='1.0'?><a/>", ("utf-8", codecs.BOM_UTF8)),
        (
            codecs.BOM_UTF16_LE + "<a/>".encode("utf-16-le"),
            ("utf-16-le", codecs.BOM_UTF16_LE),
        ),
        (
            codecs.BOM_UTF16_BE + "<a/>".encode("utf-16-be"),
            ("utf-16-be", codecs.BOM_UTF16_BE),
        ),
        ("<a/>".encode("utf-16-le"), ("utf-16-le", b"")),
        ("<a/>".encode("utf-16-be"), ("utf-16-be", b"")),
        (b'<?xml version="1.0" encoding="latin-1"?><a/>', ("latin-1", b"")),
        (b'<?xml version="1.0" encoding="not-a-real-encoding"?><a/>', ("utf-8", b"")),
        (b"<Relationships/>", ("utf-8", b"")),
    ],
)
def test_detect_xml_encoding_variants(
    content: bytes, expected: tuple[str, bytes]
) -> None:
    """XML encoding detection covers BOMs, BOM-less UTF-16, declared, unknown, and default UTF-8."""
    assert _detect_xml_encoding(content) == expected


def test_ooxml_helper_edge_cases() -> None:
    """Cover single-segment Strict URIs and archives without _rels/.rels."""
    assert (
        strict_ns_to_transitional("http://purl.oclc.org/ooxml/wordprocessingml")
        == "http://schemas.openxmlformats.org/wordprocessingml/2006"
    )
    empty_zip = BytesIO()
    with zipfile.ZipFile(empty_zip, "w"):
        pass
    empty_zip.seek(0)
    with zipfile.ZipFile(empty_zip, "r") as archive:
        assert is_strict_ooxml(archive) is False
