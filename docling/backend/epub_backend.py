# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import codecs
import logging
import posixpath
import re
import shutil
import tempfile
from html import escape
from io import BytesIO
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit
from zipfile import ZipFile

import defusedxml.ElementTree as ET
from defusedxml.common import DefusedXmlException
from docling_core.types.doc import DoclingDocument, DocumentOrigin
from typing_extensions import override

from docling.backend.abstract_backend import DeclarativeDocumentBackend
from docling.backend.html_backend import HTMLDocumentBackend
from docling.backend.utils.archive_limits import (
    ArchiveLimitError,
    ArchiveLimits,
    check_archive_limits,
    check_referenced_total,
    read_member,
)
from docling.datamodel.backend_options import EpubBackendOptions, HTMLBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.exceptions import DocumentLoadError

_log = logging.getLogger(__name__)

# A start tag such as <a href="ch2.xhtml#n">. Only its attributes are markup: the
# same characters in text, like a code listing that shows an HTML tag, have their
# "<" escaped, since XML text cannot hold a literal "<", and must stay as written.
# An attribute value cannot hold a literal "<" either, but it can hold a ">".
_START_TAG = re.compile(r"""<[A-Za-z](?:[^<>"']|"[^"<]*"|'[^'<]*')*>""")

# The start of a comment or of a CDATA section.
_COMMENT_OR_CDATA_START = re.compile(r"<!--|<!\[CDATA\[")

# General purpose bit 11 of a ZIP entry: its name is encoded as UTF-8.
_ZIP_UTF8_NAME_FLAG = 0x800


def _decode_utf8_member_names(archive: ZipFile) -> None:
    """Decode the member names of an EPUB archive as UTF-8.

    EPUB requires UTF-8 file names in the container, but not the ZIP flag that
    marks a name as UTF-8. Tools such as Info-ZIP ``zip`` leave the flag unset,
    so ``zipfile`` decodes the name as CP437 and a manifest reference to a
    non-ASCII file name finds no member. A name that is not valid UTF-8 keeps
    its CP437 decoding.

    Only ``filename`` changes: ``zipfile`` compares ``orig_filename`` with the
    local file header when a member is opened. A name that ``zipfile`` has
    already changed is kept, such as one that Python 3.12+ takes from an
    Info-ZIP Unicode Path extra field.
    """
    for info in archive.infolist():
        if info.flag_bits & _ZIP_UTF8_NAME_FLAG or info.filename != info.orig_filename:
            continue
        try:
            info.filename = info.filename.encode("cp437").decode("utf-8")
        except UnicodeDecodeError:
            continue
    archive.NameToInfo = {info.filename: info for info in archive.infolist()}


class EpubDocumentBackend(DeclarativeDocumentBackend):
    """Backend for converting EPUB files to DoclingDocument format.

    EPUB files are essentially ZIP archives containing XHTML content files.
    This backend extracts the content and delegates to HTMLDocumentBackend
    for processing the XHTML structure.

    Note:
        This module limits the decompressed size of the archive members it reads
            (container, package document and content documents) and of the
            members it extracts for image processing. These limits keep the
            memory and disk use proportional to the configured values. Limits
            can be configured via EpubBackendOptions.

    Known Limitations:
        Internal anchor links (e.g., footnote references) are converted but
            the target anchor IDs are not preserved in the final Markdown output.
            This is a limitation of the HTML-to-DoclingDocument conversion process.
            Links like [1](#note-1) will be present, but the corresponding anchor
            targets may not be accessible in the exported Markdown.
    """

    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: BytesIO | Path,
        options: EpubBackendOptions | None = None,
    ):
        if options is None:
            options = EpubBackendOptions()
        super().__init__(in_doc, path_or_stream, options)

        _log.debug("Starting EpubDocumentBackend...")

        self.path_or_stream = path_or_stream
        self.valid = False
        self.epub_zip: ZipFile | None = None
        self.content_files: list[str] = []
        self.metadata: dict[str, str] = {}
        self.temp_dir: Path | None = None

        try:
            # Open the EPUB file as a ZIP archive
            if isinstance(self.path_or_stream, BytesIO):
                self.epub_zip = ZipFile(self.path_or_stream, "r")
            elif isinstance(self.path_or_stream, Path):
                self.epub_zip = ZipFile(self.path_or_stream, "r")
            else:
                raise ValueError("path_or_stream must be BytesIO or Path")
            _decode_utf8_member_names(self.epub_zip)

            # Parse the EPUB structure
            self._parse_epub_structure()
            self.valid = True

            _log.debug(f"Found {len(self.content_files)} content files in EPUB")
        except ArchiveLimitError as e:
            _log.error(f"EPUB archive exceeds the configured limits: {e}")
            raise
        except Exception as e:
            _log.error(f"Failed to initialize EPUB backend: {e}")
            raise DocumentLoadError(
                f"Could not initialize EPUB backend for file with hash {self.document_hash}."
            ) from e

    def _parse_epub_structure(self):
        """Parse the EPUB structure to find content files and metadata."""
        if not self.epub_zip:
            return

        # Read container.xml to find the content.opf file
        try:
            max_file_bytes = self.options.max_file_bytes
            container_data = read_member(
                self.epub_zip, "META-INF/container.xml", max_file_bytes
            )
            container_root = ET.fromstring(container_data)

            # Find the content.opf path
            ns = {"container": "urn:oasis:names:tc:opendocument:xmlns:container"}
            rootfile = container_root.find(".//container:rootfile", ns)

            if rootfile is None:
                raise ValueError("Could not find rootfile in container.xml")

            opf_path = rootfile.get("full-path")
            if not opf_path:
                raise ValueError("Could not find full-path in rootfile")
            # full-path is a reference inside the container, so it is a URL,
            # while the archive stores the literal file name. Some books store
            # the escaped name as is, so an exact match is used first.
            if opf_path not in self.epub_zip.namelist():
                opf_path = unquote(opf_path)

            # Parse content.opf to get the reading order
            opf_data = read_member(self.epub_zip, opf_path, max_file_bytes)
            opf_root = ET.fromstring(opf_data)

            # Extract metadata
            self._extract_metadata(opf_root)

            # Get the base directory for content files
            opf_dir = posixpath.dirname(opf_path)

            # Extract spine (reading order)
            ns_opf = {"opf": "http://www.idpf.org/2007/opf"}
            spine = opf_root.find(".//opf:spine", ns_opf)
            manifest = opf_root.find(".//opf:manifest", ns_opf)

            if spine is None or manifest is None:
                raise ValueError("Could not find spine or manifest in content.opf")

            # Build manifest map (id -> href)
            manifest_map = {}
            for item in manifest.findall("opf:item", ns_opf):
                item_id = item.get("id")
                href = item.get("href")
                if item_id and href:
                    # A manifest href is a URL, while the archive stores the
                    # literal file name, so percent-escapes are decoded here.
                    manifest_map[item_id] = unquote(href)

            # Get content files in reading order
            for itemref in spine.findall("opf:itemref", ns_opf):
                idref = itemref.get("idref")
                if idref and idref in manifest_map:
                    href = manifest_map[idref]
                    # Construct full path
                    full_path = posixpath.normpath(posixpath.join(opf_dir, href))
                    self.content_files.append(full_path)

            _log.debug(f"Content files in reading order: {self.content_files}")
            self._check_content_sizes()

        except DefusedXmlException as e:
            _log.error(f"Security issue detected while parsing EPUB XML: {e}")
            raise RuntimeError(
                "EPUB file contains potentially malicious XML content"
            ) from e
        except Exception as e:
            _log.error(f"Error parsing EPUB structure: {e}")
            raise

    def _check_content_sizes(self) -> None:
        """Check the declared sizes of the content documents before they are read.

        Raises:
            ArchiveLimitError: If a content document is larger than
                ``max_file_bytes``, or all of them together are larger than
                ``max_total_bytes``, or there are more than ``max_member_count``.
        """
        if not self.epub_zip:
            return
        names = set(self.epub_zip.namelist())
        references = [
            self.epub_zip.getinfo(name) for name in self.content_files if name in names
        ]
        limits = ArchiveLimits.from_options(self.options)
        check_archive_limits(
            self.epub_zip,
            limits,
            {info.filename: info for info in references}.values(),
        )
        # convert() reads a content document once for each spine entry.
        check_referenced_total(limits, references)

    def _safe_extract_epub(self, target_dir: Path) -> bool:
        """Safely extract EPUB contents with zip-bomb protection.

        Args:
            target_dir: Directory to extract files to

        Returns:
            True if extraction succeeded, False if limits were exceeded

        Raises:
            RuntimeError: If extraction fails due to I/O errors
        """
        if not self.epub_zip:
            return False

        total_bytes = 0
        member_count = 0
        max_total_bytes = self.options.max_total_bytes
        max_file_bytes = self.options.max_file_bytes
        max_member_count = self.options.max_member_count

        try:
            for member in self.epub_zip.infolist():
                member_count += 1
                if member_count > max_member_count:
                    _log.warning(
                        f"EPUB archive exceeds member count limit ({max_member_count})"
                    )
                    return False

                # Check uncompressed size
                if member.file_size > max_file_bytes:
                    _log.warning(
                        f"EPUB member {member.filename} exceeds size limit "
                        f"({member.file_size} > {max_file_bytes} bytes)"
                    )
                    return False

                total_bytes += member.file_size
                if total_bytes > max_total_bytes:
                    _log.warning(
                        f"EPUB archive exceeds total size limit ({max_total_bytes} bytes)"
                    )
                    return False

                # Extract the member
                self.epub_zip.extract(member, target_dir)

            _log.debug(
                f"Successfully extracted {member_count} members ({total_bytes} bytes)"
            )
            return True

        except Exception as e:
            _log.error(f"Error during EPUB extraction: {e}")
            raise RuntimeError(f"Failed to extract EPUB archive: {e}") from e

    def _extract_metadata(self, opf_root):
        """Extract metadata from the OPF file."""
        ns_dc = {"dc": "http://purl.org/dc/elements/1.1/"}
        ns_opf = {"opf": "http://www.idpf.org/2007/opf"}

        metadata = opf_root.find(".//opf:metadata", ns_opf)
        if metadata is None:
            return

        # Extract common metadata fields
        for field in [
            "title",
            "creator",
            "publisher",
            "date",
            "language",
            "identifier",
        ]:
            element = metadata.find(f"dc:{field}", ns_dc)
            if element is not None and element.text:
                self.metadata[field] = element.text

        _log.debug(f"Extracted metadata: {self.metadata}")

    def _fix_image_paths(self, html_content: str, content_file_path: str) -> str:
        """Convert relative image paths to paths relative to temp directory root.

        Args:
            html_content: HTML content with image references
            content_file_path: Path of the current XHTML file (for resolving relative paths)

        Returns:
            HTML content with fixed image paths
        """
        if not self.temp_dir:
            return html_content

        # Get the directory of the current content file
        content_dir = posixpath.dirname(content_file_path)

        def replace_image_src(match: re.Match[str]) -> str:
            src = match.group(2)

            # Skip data URIs and absolute URLs
            if src.startswith(("data:", "http://", "https://", "/")):
                return match.group(0)

            # Only a plain relative reference names an archive entry. Leave a
            # malformed src, or one with a scheme or host, unchanged.
            try:
                parts = urlsplit(src)
            except ValueError:
                return match.group(0)
            if parts.scheme or parts.netloc or not parts.path:
                return match.group(0)

            # Decode after the split: an escaped "#" or "?" belongs to the file name.
            image_path = posixpath.normpath(
                posixpath.join(content_dir, unquote(parts.path))
            )
            # Encode it again: the HTML backend reads "src" as a URL.
            return f'src="{quote(image_path)}"'

        # Group 1: the opening quote (" or '). Group 2: the value, up to the
        # matching closing quote. The lookbehind skips attributes that only end
        # in "src", such as data-src.
        pattern = r"""(?<![\w-])src=(["'])((?:(?!\1).)+)\1"""
        return _START_TAG.sub(
            lambda tag: re.sub(pattern, replace_image_src, tag.group(0)), html_content
        )

    def _fix_internal_links(self, html_content: str) -> str:
        """Reduce a link into another content document to its anchor.

        All content documents end up in a single HTML document, so
        'endnotes.xhtml#note-1' has to become '#note-1': the file it names does
        not exist on its own any more. The extension varies because a content
        document is XHTML by its declared manifest media-type,
        application/xhtml+xml, and not by its file name. So .xhtml, .xht, .htm
        and .html all occur, and Calibre commonly writes .html.

        An href with a scheme, or a protocol-relative one, is left alone: its
        fragment belongs to a host and not to this book.

        Args:
            html_content: HTML content with potentially broken internal links

        Returns:
            HTML content with fixed internal links
        """
        # Group 1: the opening quote (" or '), which single-quoted markup makes
        # as legal as a double quote. Group 3: the fragment, up to the matching
        # closing quote.
        pattern = (
            r"""href=(["'])(?!\w+:|//)"""
            r"""((?:(?!\1)[\s\S])*\.(?:xhtml|xht|html?))"""
            r"""(#(?:(?!\1)[\s\S])*)\1"""
        )

        # Replace with just the anchor part
        fixed_content = _START_TAG.sub(
            lambda tag: re.sub(pattern, r"href=\1\3\1", tag.group(0)), html_content
        )

        return fixed_content

    @staticmethod
    def _decode_content_file(xhtml_data: bytes) -> str:
        """Decode a content document, honouring a UTF-16 byte order mark.

        Args:
            xhtml_data: Raw bytes of a content document as stored in the archive

        Returns:
            The decoded document text
        """
        if xhtml_data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            return xhtml_data.decode("utf-16")

        return xhtml_data.decode("utf-8")

    @staticmethod
    def _resolve_comments_and_cdata(xhtml_text: str) -> str:
        """Remove comments and turn CDATA sections into escaped text.

        A content document is XML, but it is read as HTML from here on. HTML has
        no CDATA sections, so their text would be lost, and a tag inside either
        construct, such as a commented-out ``</body>``, would be taken for markup.

        The text is scanned once. It is kept as it is from the first comment or
        section that is never closed, so many of them cannot cause a rescan each.

        Args:
            xhtml_text: Text of a content document

        Returns:
            The same document without comments and CDATA sections
        """
        parts: list[str] = []
        position = 0
        while start := _COMMENT_OR_CDATA_START.search(xhtml_text, position):
            is_comment = start.group() == "<!--"
            terminator = "-->" if is_comment else "]]>"
            end = xhtml_text.find(terminator, start.end())
            if end == -1:
                break
            parts.append(xhtml_text[position : start.start()])
            if not is_comment:
                parts.append(escape(xhtml_text[start.end() : end], quote=False))
            position = end + len(terminator)
        parts.append(xhtml_text[position:])
        return "".join(parts)

    @override
    def is_valid(self) -> bool:
        return self.valid

    @override
    def unload(self):
        """Clean up resources."""
        if self.epub_zip:
            self.epub_zip.close()
            self.epub_zip = None
        if isinstance(self.path_or_stream, BytesIO):
            self.path_or_stream.close()
        self.path_or_stream = None

        # Clean up temporary directory
        if self.temp_dir and self.temp_dir.exists():
            try:
                shutil.rmtree(self.temp_dir)
                _log.debug(f"Cleaned up temporary directory: {self.temp_dir}")
            except Exception as e:
                _log.warning(
                    f"Failed to clean up temporary directory {self.temp_dir}: {e}"
                )
            self.temp_dir = None

    @classmethod
    @override
    def supports_pagination(cls) -> bool:
        return False

    @classmethod
    @override
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.EPUB}

    @override
    def convert(self) -> DoclingDocument:
        """Convert the EPUB file to a DoclingDocument.

        This method extracts all content files from the EPUB and processes
        them sequentially using the HTMLDocumentBackend.
        """
        _log.debug("Converting EPUB...")

        if not self.is_valid() or not self.epub_zip:
            raise RuntimeError(
                f"Cannot convert EPUB with hash {self.document_hash} because the backend failed to init."
            )

        # Create document origin
        origin = DocumentOrigin(
            filename=self.file.name or "file",
            mimetype="application/epub+zip",
            binary_hash=self.document_hash,
        )

        # Initialize the main document
        doc = DoclingDocument(name=self.file.stem or "file", origin=origin)

        # Extract EPUB to temporary directory if images need to be fetched
        # This allows the HTML backend to access images from the filesystem
        if self.options.fetch_images and self.options.enable_local_fetch:
            try:
                self.temp_dir = Path(tempfile.mkdtemp(prefix="docling_epub_"))
                _log.debug(f"Extracting EPUB to temporary directory: {self.temp_dir}")
                if not self._safe_extract_epub(self.temp_dir):
                    _log.warning(
                        "EPUB extraction aborted due to size/count limits. "
                        "Images will not be available."
                    )
                    # Clean up the temp directory since extraction failed
                    if self.temp_dir and self.temp_dir.exists():
                        shutil.rmtree(self.temp_dir)
                    self.temp_dir = None
            except Exception as e:
                _log.warning(f"Failed to extract EPUB to temp directory: {e}")
                if self.temp_dir and self.temp_dir.exists():
                    shutil.rmtree(self.temp_dir)
                self.temp_dir = None

        # Concatenate all XHTML content into a single HTML document
        combined_html_parts = [
            '<!DOCTYPE html><html><head><meta charset="utf-8"/></head><body>'
        ]

        # TODO: leverage `self.metadata` once DoclingDocument supports file metadata

        # Process each content file in reading order
        for content_file in self.content_files:
            try:
                _log.debug(f"Reading content file: {content_file}")

                # Read the XHTML content
                xhtml_data = read_member(
                    self.epub_zip, content_file, self.options.max_file_bytes
                )
                xhtml_text = self._resolve_comments_and_cdata(
                    self._decode_content_file(xhtml_data)
                )

                # Extract the body content from the XHTML
                # Simple extraction - find content between <body> tags
                body_match = re.search(
                    r"<body[^>]*>(.*?)</body>", xhtml_text, re.DOTALL | re.IGNORECASE
                )

                if body_match:
                    body_content = body_match.group(1)
                else:
                    # If no body tags, use the whole content
                    body_content = xhtml_text

                # Fix internal links: convert file.xhtml#anchor to #anchor
                # This is necessary because we're combining all XHTML files into one HTML
                body_content = self._fix_internal_links(body_content)

                # Fix image paths if we extracted to temp directory
                if self.temp_dir:
                    body_content = self._fix_image_paths(body_content, content_file)

                combined_html_parts.append(body_content)

            except ArchiveLimitError:
                raise
            except Exception as e:
                _log.warning(f"Failed to read content file {content_file}: {e}")
                continue

        combined_html_parts.append("</body></html>")
        combined_html = "\n".join(combined_html_parts)

        # Now process the combined HTML with HTMLDocumentBackend
        html_stream = BytesIO(combined_html.encode("utf-8"))

        epub_options = self.options
        html_options = HTMLBackendOptions(
            enable_local_fetch=epub_options.enable_local_fetch,
            enable_remote_fetch=epub_options.enable_remote_fetch,
            fetch_images=epub_options.fetch_images,
            infer_furniture=False,
            add_title=False,  # We already added the title
        )

        if self.temp_dir:
            dummy_file = self.temp_dir / "combined.html"
            html_options.source_uri = str(dummy_file)
            _log.debug(f"Set HTML backend source_uri to: {html_options.source_uri}")

        in_doc = InputDocument(
            path_or_stream=html_stream,
            format=InputFormat.HTML,
            backend=HTMLDocumentBackend,
            filename="combined.html",
            backend_options=html_options,
        )

        html_backend = HTMLDocumentBackend(
            in_doc=in_doc,
            path_or_stream=html_stream,
            options=html_options,
        )

        # Convert and return the combined document
        doc = html_backend.convert()

        # Update the origin to reflect it's an EPUB
        doc.origin = DocumentOrigin(
            filename=self.file.name or "file",
            mimetype="application/epub+zip",
            binary_hash=self.document_hash,
        )
        doc.name = self.file.stem or "file"

        html_stream.close()

        return doc
