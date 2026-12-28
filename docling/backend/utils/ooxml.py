# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Detection and normalization helpers for Strict Open XML (ISO/IEC 29500-1) packages."""

from __future__ import annotations

import codecs
import re
import zipfile
from collections.abc import Callable
from io import BytesIO
from typing import Final

from docling.backend.utils.archive_limits import (
    ArchiveLimits,
    check_archive_limits,
    read_member,
)
from docling.exceptions import SecurityError

_STRICT_OOXML_NS_PREFIX: Final[str] = "http://purl.oclc.org/ooxml/"
"""Common prefix of all Strict OOXML namespace and relationship URIs."""

_TRANSITIONAL_NS_HOST: Final[str] = "http://schemas.openxmlformats.org/"
"""Host segment of all Transitional OOXML namespace URIs."""

_STRICT_OOXML_MARKER_TEXT: Final[str] = "purl.oclc.org/ooxml"
_STRICT_OOXML_MARKER: Final[bytes] = _STRICT_OOXML_MARKER_TEXT.encode("ascii")
"""ASCII byte string present in UTF-8/ASCII-compatible Strict OOXML parts."""

_STRICT_OOXML_MARKERS: Final[tuple[bytes, ...]] = (
    _STRICT_OOXML_MARKER,
    _STRICT_OOXML_MARKER_TEXT.encode("utf-16-le"),
    _STRICT_OOXML_MARKER_TEXT.encode("utf-16-be"),
)
"""Byte markers for Strict OOXML across UTF-8/ASCII-compatible and UTF-16 encodings."""

_XML_ENCODING_DECL_RE: Final = re.compile(
    rb'<\?xml[^>]*\bencoding\s*=\s*["\']([A-Za-z0-9._-]+)["\']',
    re.IGNORECASE,
)
_XML_DECL_SCAN_BYTES: Final[int] = 256

_OOXML_ROOT_RELS: Final[str] = "_rels/.rels"
"""OPC root relationships part; its ``officeDocument`` type identifies Strict vs Transitional."""

_MAX_ROOT_RELS_SIZE: Final[int] = 64 * 1024
"""Read cap (64 KiB) for ``_rels/.rels`` during Strict detection (the part is typically ~500 bytes)."""

_STRICT_OOXML_NS_OVERRIDES: Final[dict[str, str]] = {
    "http://purl.oclc.org/ooxml/descriptions/base": "http://descriptions.openxmlformats.org/description/base",
    "http://purl.oclc.org/ooxml/descriptions/full": "http://descriptions.openxmlformats.org/description/full",
    "http://purl.oclc.org/ooxml/officeDocument/relationships/customXml": "http://schemas.openxmlformats.org/officeDocument/2006/customXml",
    "http://purl.oclc.org/ooxml/officeDocument/relationships/metadata/thumbnail": "http://schemas.openxmlformats.org/package/2006/relationships/metadata/thumbnail",
}
"""Strict namespace URIs whose Transitional equivalents are irregular (Open XML SDK NamespaceIdMap)."""

_STRICT_OOXML_NS_RE: Final = re.compile(
    r"http://purl\.oclc\.org/ooxml/[A-Za-z0-9_./-]+"
)
"""Matches Strict OOXML namespace/relationship URIs."""


def strict_ns_to_transitional(strict_ns: str) -> str:
    """Map a single Strict OOXML namespace/relationship URI to its Transitional form."""
    if strict_ns in _STRICT_OOXML_NS_OVERRIDES:
        return _STRICT_OOXML_NS_OVERRIDES[strict_ns]
    rest = strict_ns[len(_STRICT_OOXML_NS_PREFIX) :]
    rest = rest.replace("extendedProperties", "extended-properties")
    rest = rest.replace("customProperties", "custom-properties")
    segment, separator, tail = rest.partition("/")
    if not separator:
        return f"{_TRANSITIONAL_NS_HOST}{segment}/2006"
    return f"{_TRANSITIONAL_NS_HOST}{segment}/2006/{tail}"


def _has_strict_marker(content: bytes) -> bool:
    """Return whether raw XML/rels bytes contain the Strict OOXML URI marker."""
    return any(marker in content for marker in _STRICT_OOXML_MARKERS)


def _detect_xml_encoding(content: bytes) -> tuple[str, bytes]:
    """Detect the encoding and leading BOM of an XML byte buffer."""
    if content.startswith(codecs.BOM_UTF8):
        return "utf-8", codecs.BOM_UTF8
    if content.startswith(codecs.BOM_UTF16_LE):
        return "utf-16-le", codecs.BOM_UTF16_LE
    if content.startswith(codecs.BOM_UTF16_BE):
        return "utf-16-be", codecs.BOM_UTF16_BE
    if content.startswith(b"\x3c\x00"):
        return "utf-16-le", b""
    if content.startswith(b"\x00\x3c"):
        return "utf-16-be", b""

    match = _XML_ENCODING_DECL_RE.search(content[:_XML_DECL_SCAN_BYTES])
    if match is not None:
        declared = match.group(1).decode("ascii")
        try:
            codecs.lookup(declared)
            return declared, b""
        except LookupError:
            pass
    return "utf-8", b""


def is_strict_ooxml(archive: zipfile.ZipFile) -> bool:
    """Cheaply decide whether an open OOXML archive is a Strict OOXML package.

    Only the small package root relationships part (``_rels/.rels``) is read, so
    the common Transitional case does not pay for decompressing the whole file.
    """
    try:
        with archive.open(_OOXML_ROOT_RELS) as root_rels:
            return _has_strict_marker(root_rels.read(_MAX_ROOT_RELS_SIZE))
    except KeyError:
        # No root relationships: not a well-formed OOXML package. Let the caller's
        # parser deal with it on the unchanged path.
        return False


def is_safe_zip_member(name: str) -> bool:
    """Return whether a zip member name stays inside the archive root.

    Guards against zip-slip: absolute paths, drive-letter paths and ``..``
    traversal are rejected.
    """
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) > 1 and normalized[1] == ":"):
        return False
    return not any(part == ".." for part in normalized.split("/"))


def normalize_strict_ooxml(
    archive: zipfile.ZipFile,
    limits: ArchiveLimits,
    *,
    rels_transform: Callable[[bytes], bytes] | None = None,
) -> BytesIO:
    """Rewrite an open Strict OOXML package to Transitional namespaces in memory.

    Only XML/relationship parts that actually carry a Strict namespace are
    decoded and rewritten; every other member (images, fonts, ...) is copied
    through unchanged. Each member is decompressed exactly once. The archive is
    validated against zip-slip and checked against the decompressed size
    ``limits`` before it is read.

    Args:
        archive: Open Strict OOXML ZIP archive.
        limits: Decompressed size and member count limits.
        rels_transform: Optional transform applied to every ``*.rels`` member
            after Strict namespace rewriting.
    """
    for info in archive.infolist():
        if not is_safe_zip_member(info.filename):
            raise SecurityError(f"ZIP slip attempt: {info.filename}")
    check_archive_limits(archive, limits)
    normalized = BytesIO()
    with zipfile.ZipFile(normalized, "w", zipfile.ZIP_DEFLATED) as target:
        for info in archive.infolist():
            content = read_member(archive, info, limits.max_file_bytes)
            if info.filename.endswith((".xml", ".rels")) and _has_strict_marker(
                content
            ):
                encoding, bom = _detect_xml_encoding(content)
                decoded = content[len(bom) :].decode(encoding)
                rewritten = _STRICT_OOXML_NS_RE.sub(
                    lambda match: strict_ns_to_transitional(match.group(0)),
                    decoded,
                )
                content = bom + rewritten.encode(encoding)
            if rels_transform is not None and info.filename.endswith(".rels"):
                content = rels_transform(content)
            target.writestr(info, content)
    normalized.seek(0)
    return normalized
