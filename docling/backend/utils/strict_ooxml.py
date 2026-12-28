# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Rewrite Strict Office Open XML packages to Transitional names.

Strict (ISO/IEC 29500-1) files use ``purl.oclc.org`` namespace and relationship
URIs. python-docx and python-pptx know only the Transitional ones.
"""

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

_STRICT_OOXML_MARKER: Final[str] = "purl.oclc.org/ooxml"
"""Text present in every Strict OOXML part that carries a Strict namespace URI."""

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


def _strict_ns_to_transitional(strict_ns: str) -> str:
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


def _xml_encoding(content: bytes) -> str:
    """Return the encoding of an XML part, from its BOM or its first ``<``.

    The UTF-16 names include the byte order, so Python keeps a BOM as text when
    it decodes the part and writes the same BOM back when it encodes it.
    """
    if content.startswith((codecs.BOM_UTF16_LE, b"<\x00")):
        return "utf-16-le"
    if content.startswith((codecs.BOM_UTF16_BE, b"\x00<")):
        return "utf-16-be"
    return "utf-8"


def _is_strict_ooxml(archive: zipfile.ZipFile) -> bool:
    """Cheaply decide whether an open .docx archive is a Strict OOXML package.

    Only the small package root relationships part (``_rels/.rels``) is read, so
    the common Transitional case does not pay for decompressing the whole file.
    """
    try:
        with archive.open(_OOXML_ROOT_RELS) as root_rels:
            content = root_rels.read(_MAX_ROOT_RELS_SIZE)
        return _STRICT_OOXML_MARKER.encode(_xml_encoding(content)) in content
    except KeyError:
        # No root relationships: not a well-formed OOXML package. Let python-docx
        # deal with it on the unchanged path.
        return False


def _is_safe_zip_member(name: str) -> bool:
    """Return whether a zip member name stays inside the archive root.

    Guards against zip-slip: absolute paths, drive-letter paths and ``..``
    traversal are rejected.
    """
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) > 1 and normalized[1] == ":"):
        return False
    return not any(part == ".." for part in normalized.split("/"))


def _normalize_strict_ooxml(
    archive: zipfile.ZipFile,
    limits: ArchiveLimits,
    edit_rels: Callable[[bytes], bytes] | None = None,
) -> BytesIO:
    """Rewrite an open Strict OOXML package to Transitional namespaces in memory.

    Only XML/relationship parts that actually carry a Strict namespace are
    decoded and rewritten; every other member (images, fonts, ...) is copied
    through with its original compression, avoiding a needless decode pass. Each
    member is decompressed exactly once. The archive is validated against
    zip-slip and checked against the decompressed size ``limits`` before it is
    read.

    ``edit_rels``, when given, is applied to the content of every ``*.rels``
    part in the same pass, so a backend that also has to edit relationships
    needs only a single archive traversal.

    Do not read ``archive`` after this call. Writing the copy changes the
    entries of the open source archive, so reading a member from it again
    raises ``zipfile.BadZipFile``.
    """
    for info in archive.infolist():
        if not _is_safe_zip_member(info.filename):
            raise SecurityError(f"ZIP slip attempt: {info.filename}")
    check_archive_limits(archive, limits)
    normalized = BytesIO()
    with zipfile.ZipFile(normalized, "w", zipfile.ZIP_DEFLATED) as target:
        for info in archive.infolist():
            content = read_member(archive, info, limits.max_file_bytes)
            encoding = _xml_encoding(content)
            if info.filename.endswith((".xml", ".rels")) and (
                _STRICT_OOXML_MARKER.encode(encoding) in content
            ):
                content = _STRICT_OOXML_NS_RE.sub(
                    lambda match: _strict_ns_to_transitional(match.group(0)),
                    content.decode(encoding),
                ).encode(encoding)
            if edit_rels is not None and info.filename.endswith(".rels"):
                content = edit_rels(content)
            target.writestr(info, content)
    normalized.seek(0)
    return normalized
