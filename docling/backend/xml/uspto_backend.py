# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Backend to parse patents from the United States Patent Office (USPTO).

The parsers included in this module can handle patent grants published since 1976 and
patent applications since 2001.
The original files can be found in https://bulkdata.uspto.gov.

Security Note:
    This module parses the XML formats with defusedxml.sax.make_parser(), which
    creates an expat SAX parser. The parser is configured with:

    - feature_external_ges: False (blocks external general entity resolution)
    - feature_external_pes: False (blocks external parameter entity resolution)
    - forbid_dtd: False (allows DTD declarations required by USPTO XML format)
    - forbid_entities: False (allows entity declarations including NDATA)
    - forbid_external: False (allows SYSTEM declarations in DTD)

    Security Analysis:
    1. XXE Prevention: While external entities can be declared (forbid_external=False),
       they are never resolved or fetched due to feature_external_ges=False and
       feature_external_pes=False. This prevents XXE attacks.

    2. Entity Expansion: With forbid_entities=False, defusedxml does not limit the
       expansion of internal entities. The limit comes from expat: expat 2.4.0 and
       later stop the parse with an error when the entity expansion is too large
       compared to the input (billion laughs protection). The text that expat
       accepts can still be millions of characters, reported in many small chunks.
       The SAX handlers collect these chunks in a list and join them once, so the
       processing time is linear in the size of the text.

    3. NDATA Entities: USPTO files use NDATA entities for image references
       (e.g., <!ENTITY img SYSTEM "file.tif" NDATA TIF>). These are unparsed
       entities that don't expand inline and aren't fetched due to the external
       entity resolution being disabled.

    USPTO entity references such as ISO 8879 Greek letters (e.g., &sgr;) are not
    declared in the document, because the external DTD is not loaded. The parser
    reports them as skipped entities and the handlers map them to Unicode text.
"""

from __future__ import annotations

import html
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum, unique
from fractions import Fraction
from io import BytesIO, StringIO
from itertools import pairwise
from pathlib import Path
from typing import Final, TypeAlias
from xml.sax import SAXParseException
from xml.sax.handler import ContentHandler, feature_external_ges, feature_external_pes
from xml.sax.xmlreader import AttributesImpl

from docling_core.types.doc import (
    DocItem,
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
    Formatting,
    RichTableCell,
    Script,
    TableCell,
    TableData,
    TableItem,
    TextItem,
)
from docling_core.types.doc.document import LevelNumber
from pydantic import NonNegativeInt
from typing_extensions import Self, TypedDict, override

from docling.backend.abstract_backend import DeclarativeDocumentBackend
from docling.backend.utils.table_spans import clamp_span
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.exceptions import DocumentLoadError

_BS4_AVAILABLE: bool = False
_BS4_IMPORT_ERROR: ImportError | None = None
try:  # pragma: no cover - import-time guard
    from bs4 import BeautifulSoup, NavigableString, Tag
    from defusedxml.common import DefusedXmlException
    from defusedxml.sax import make_parser

    _BS4_AVAILABLE = True
except ImportError as e:  # pragma: no cover - import-time guard
    _BS4_IMPORT_ERROR = e

_INSTALL_HINT = (
    "The 'beautifulsoup4' and 'defusedxml' packages are required to process USPTO patent files. "
    "Install them with `pip install 'docling-slim[format-xml-uspto]'`."
)

_log = logging.getLogger(__name__)


class _TextBuffer:
    """Collect the character data of a SAX stream in linear time.

    A SAX parser can report the text of one element in many small chunks, for
    example one chunk for each character or entity reference. Appending each chunk
    to a `str` attribute copies the whole text every time. This buffer keeps the
    chunks in a list and joins them only when the text is read.
    """

    def __init__(self) -> None:
        self._chunks: list[str] = []
        self._has_content: bool = False

    def append(self, chunk: str) -> None:
        """Add a chunk of text at the end of the buffer."""
        self._chunks.append(chunk)
        if not self._has_content and chunk.strip():
            self._has_content = True

    @property
    def has_content(self) -> bool:
        """Whether the buffer has a character that is not whitespace."""
        return self._has_content

    def getvalue(self) -> str:
        """Return the text in the buffer."""
        if len(self._chunks) > 1:
            self._chunks = ["".join(self._chunks)]
        return self._chunks[0] if self._chunks else ""

    def clear(self) -> None:
        """Remove all the text from the buffer."""
        self._chunks = []
        self._has_content = False


XML_DECLARATION: Final[str] = '<?xml version="1.0" encoding="UTF-8"?>'

_TABLE_START: Final[re.Pattern[str]] = re.compile(
    r"^[ \t]*(<table)(?=[ \t\r\n>])", re.MULTILINE
)
_TABLE_END: Final[str] = "</table>"


def _extract_raw_tables(content: str) -> list[str]:
    """Extract the raw ``<table>`` elements that start at the beginning of a line.

    Allow indentation and XML whitespace before attributes. Stop at the first following
    ``</table>``. The search runs in linear time: once no closing tag is left, no
    further table can be completed, so the scan stops instead of rescanning the
    remaining content for every unterminated opening tag.

    Args:
        content: The raw patent XML content.

    Returns:
        The table strings, in document order.
    """
    tables: list[str] = []
    pos = 0
    for match in _TABLE_START.finditer(content):
        start = match.start(1)
        if start < pos:
            continue
        end = content.find(_TABLE_END, match.end())
        if end == -1:
            break
        pos = end + len(_TABLE_END)
        tables.append(content[start:pos])

    return tables


def _add_tables(doc: DoclingDocument, content: str) -> None:
    """Parse the tables of a patent and put them in the placeholder tables.

    Args:
        doc: The document with one empty placeholder table for each table.
        content: The patent XML content.
    """
    raw_tables = _extract_raw_tables(content)
    parsed_tables: list[tuple[XmlTable, TableData]] = []
    _log.debug(f"Found {len(raw_tables)} tables to be parsed with XmlTable.")
    for table in raw_tables:
        table_parser = XmlTable(XML_DECLARATION + "\n" + table)
        try:
            table_data = table_parser.parse()
            if table_data:
                parsed_tables.append((table_parser, table_data))
        except Exception as exc_table:
            _log.error(f"Error in parsing USPTO tables: {exc_table}")
    if len(parsed_tables) != len(doc.tables):
        _log.error(
            f"Number of referenced ({len(doc.tables)}) and parsed "
            f"({len(parsed_tables)}) tables differ."
        )
    else:
        for item, (table_parser, table_data) in zip(
            doc.tables, parsed_tables, strict=True
        ):
            item.data = table_data
            table_parser.add_rich_cells(doc, item)


@unique
class PatentHeading(Enum):
    """Text of docling headings for tagged sections in USPTO patent documents."""

    ABSTRACT = "ABSTRACT", 2
    CLAIMS = "CLAIMS", 2

    @override
    def __new__(cls, value: str, _) -> Self:
        obj = object.__new__(cls)
        obj._value_ = value
        return obj

    @override
    def __init__(self, _, level: LevelNumber) -> None:
        self.level: LevelNumber = level


class PatentUsptoDocumentBackend(DeclarativeDocumentBackend):
    @override
    def __init__(self, in_doc: InputDocument, path_or_stream: BytesIO | Path) -> None:
        if not _BS4_AVAILABLE:
            raise ImportError(_INSTALL_HINT) from _BS4_IMPORT_ERROR
        super().__init__(in_doc, path_or_stream)

        self.patent_content: str = ""
        self.parser: PatentUspto | None = None

        try:
            if isinstance(self.path_or_stream, BytesIO):
                # The stream has already been read to the end to hash it, so
                # rewind or every line of the patent reads as empty.
                self.path_or_stream.seek(0)
                while line := self.path_or_stream.readline().decode("utf-8"):
                    if line.startswith("<!DOCTYPE") or line.rstrip("\r\n") == "PATN":
                        self._set_parser(line)
                    self.patent_content += line
            elif isinstance(self.path_or_stream, Path):
                with open(self.path_or_stream, encoding="utf-8") as file_obj:
                    while line := file_obj.readline():
                        if line.startswith("<!DOCTYPE") or line == "PATN\n":
                            self._set_parser(line)
                        self.patent_content += line
        except Exception as exc:
            raise DocumentLoadError(
                f"Could not initialize USPTO backend for file with hash {self.document_hash}."
            ) from exc

    def _set_parser(self, doctype: str) -> None:
        doctype_line = doctype.rstrip("\r\n").lower()
        if doctype_line == "patn":
            self.parser = PatentUsptoGrantAps()
        elif "us-patent-application-v4" in doctype_line:
            self.parser = PatentUsptoIce()
        elif "us-patent-grant-v4" in doctype_line:
            self.parser = PatentUsptoIce()
        elif "us-grant-025" in doctype_line:
            self.parser = PatentUsptoGrantV2()
        elif all(
            item in doctype_line
            for item in ("patent-application-publication", "pap-v1")
        ):
            self.parser = PatentUsptoAppV1()
        else:
            self.parser = None

    @override
    def is_valid(self) -> bool:
        return bool(self.patent_content) and bool(self.parser)

    @classmethod
    @override
    def supports_pagination(cls) -> bool:
        return False

    @override
    def unload(self) -> None:
        return

    @classmethod
    @override
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.XML_USPTO}

    @override
    def convert(self) -> DoclingDocument:
        if self.parser is not None:
            doc = self.parser.parse(self.patent_content)
            if doc is None:
                raise RuntimeError(
                    f"Failed to convert doc (hash={self.document_hash}, "
                    f"name={self.file.name})."
                )
            doc.name = self.file.name or "file"
            mime_type = (
                "text/plain"
                if isinstance(self.parser, PatentUsptoGrantAps)
                else "application/xml"
            )
            doc.origin = DocumentOrigin(
                mimetype=mime_type,
                binary_hash=self.document_hash,
                filename=self.file.name or "file",
            )

            return doc
        else:
            raise RuntimeError(
                f"Cannot convert doc (hash={self.document_hash}, "
                f"name={self.file.name}) because the backend failed to init."
            )


class PatentUspto(ABC):
    """Parser of patent documents from the US Patent Office."""

    @abstractmethod
    def parse(self, patent_content: str) -> DoclingDocument | None:
        """Parse a USPTO patent.

        Parameters:
            patent_content: The content of a single patent in a USPTO file.

        Returns:
            The patent parsed as a docling document.
        """


class PatentUsptoIce(PatentUspto):
    """Parser of patent documents from the US Patent Office (ICE).

    The compatible formats are:
    - Patent Grant Full Text Data/XML Version 4.x ICE (from January 2005)
    - Patent Application Full Text Data/XML Version 4.x ICE (from January 2005)
    """

    def __init__(self) -> None:
        """Build an instance of PatentUsptoIce class."""
        self.handler = PatentUsptoIce.PatentHandler()

    def parse(self, patent_content: str) -> DoclingDocument | None:
        try:
            parser = make_parser()
            parser.setFeature(feature_external_ges, False)
            parser.setFeature(feature_external_pes, False)
            parser.forbid_dtd = False
            parser.forbid_entities = False
            parser.forbid_external = False
            parser.setContentHandler(self.handler)
            parser.parse(StringIO(patent_content))
        except SAXParseException as exc_sax:
            _log.error(f"Error in parsing USPTO document (malformed XML): {exc_sax}")
            return None
        except DefusedXmlException as exc_defused:
            _log.error(
                f"Error in parsing USPTO document (security issue detected): {exc_defused}"
            )
            return None
        except Exception as exc:
            _log.error(f"Unexpected error in parsing USPTO document: {exc}")
            return None

        doc = self.handler.doc
        if doc:
            _add_tables(doc, patent_content)

        return doc

    class PatentHandler(ContentHandler):
        """SAX ContentHandler for patent documents."""

        APP_DOC_ELEMENT: Final[str] = "us-patent-application"
        GRANT_DOC_ELEMENT: Final[str] = "us-patent-grant"

        @unique
        class Element(Enum):
            """Represents an element of interest in the patent application document."""

            ABSTRACT = "abstract", True
            TITLE = "invention-title", True
            CLAIMS = "claims", False
            CLAIM = "claim", False
            CLAIM_TEXT = "claim-text", True
            PARAGRAPH = "p", True
            HEADING = "heading", True
            DESCRIPTION = "description", False
            TABLE = "table", False  # to track its position, without text
            DRAWINGS = "description-of-drawings", True
            STYLE_SUPERSCRIPT = "sup", True
            STYLE_SUBSCRIPT = "sub", True
            MATHS = "maths", False  # to avoid keeping formulas

            @override
            def __new__(cls, value: str, _) -> Self:
                obj = object.__new__(cls)
                obj._value_ = value
                return obj

            @override
            def __init__(self, _, is_text: bool) -> None:
                self.is_text: bool = is_text

        @override
        def __init__(self) -> None:
            """Build an instance of the patent handler."""
            # Current patent being parsed
            self.doc: DoclingDocument | None = None
            # Keep track of docling hierarchy level
            self.level: LevelNumber = 1
            # Keep track of docling parents by level
            self.parents: dict[LevelNumber, DocItem | None] = {1: None}
            # Content to retain for the current patent
            self.property: list[str]
            self.claim: _TextBuffer
            self.claims: list[str]
            self.abstract: _TextBuffer
            self.text = _TextBuffer()
            self._clean_data()
            # To handle mathematical styling
            self.style_html = HtmlEntity()

        @override
        def startElement(self, tag, attributes):
            """Signal the start of an element.

            Args:
                tag: The element tag.
                attributes: The element attributes.
            """
            if tag in (
                self.APP_DOC_ELEMENT,
                self.GRANT_DOC_ELEMENT,
            ):
                self.doc = DoclingDocument(name="file")
                self.text.clear()
            self._start_registered_elements(tag, attributes)

        @override
        def skippedEntity(self, name):
            """Receive notification of a skipped entity.

            HTML entities will be skipped by the parser. This method will unescape them
            and add them to the text.

            Args:
                name: Entity name.
            """
            if self.property:
                elm_val = self.property[-1]
                element = self.Element(elm_val)
                if element.is_text:
                    escaped = self.style_html.get_greek_from_iso8879(f"&{name};")
                    unescaped = html.unescape(escaped)
                    if unescaped == escaped:
                        _log.debug(f"Unrecognized HTML entity: {name}")
                        return

                    if element in (
                        self.Element.STYLE_SUPERSCRIPT,
                        self.Element.STYLE_SUBSCRIPT,
                    ):
                        # superscripts and subscripts need to be under text elements
                        if len(self.property) < 2:
                            return
                        parent_val = self.property[-2]
                        parent = self.Element(parent_val)
                        if parent.is_text:
                            self.text.append(self._apply_style(unescaped, elm_val))
                    else:
                        self.text.append(unescaped)

        @override
        def endElement(self, tag):
            """Signal the end of an element.

            Args:
                tag: The element tag.
            """
            if tag in (
                self.APP_DOC_ELEMENT,
                self.GRANT_DOC_ELEMENT,
            ):
                self._clean_data()
            self._end_registered_element(tag)

        @override
        def characters(self, content):
            """Receive notification of character data.

            Args:
                content: Data reported by the handler.
            """
            if self.property:
                elm_val = self.property[-1]
                element = self.Element(elm_val)
                if element.is_text:
                    if element in (
                        self.Element.STYLE_SUPERSCRIPT,
                        self.Element.STYLE_SUBSCRIPT,
                    ):
                        # superscripts and subscripts need to be under text elements
                        if len(self.property) < 2:
                            return
                        parent_val = self.property[-2]
                        parent = self.Element(parent_val)
                        if parent.is_text:
                            self.text.append(self._apply_style(content, elm_val))
                    else:
                        self.text.append(content)

        def _start_registered_elements(
            self, tag: str, attributes: AttributesImpl
        ) -> None:
            if tag in [member.value for member in self.Element]:
                # special case for claims: claim lines may start before the
                # previous one is closed
                if (
                    tag == self.Element.CLAIM_TEXT.value
                    and self.property
                    and self.property[-1] == tag
                    and self.text.has_content
                ):
                    self.claim.append(" " + self.text.getvalue().strip())
                    self.text.clear()
                elif tag == self.Element.HEADING.value:
                    level_attr: str = attributes.get("level", "")
                    new_level: int = int(level_attr) if level_attr.isnumeric() else 1
                    max_level = min(self.parents.keys())
                    # increase heading level with 1 for title, if any
                    self.level = (
                        new_level + 1 if (new_level + 1) in self.parents else max_level
                    )
                self.property.append(tag)

        def _end_registered_element(self, tag: str) -> None:
            if tag in [item.value for item in self.Element] and self.property:
                current_tag = self.property.pop()
                # read the text only if an element uses it, to keep linear time
                text = ""
                if (
                    self.doc
                    and self.text.has_content
                    and current_tag
                    in (
                        self.Element.TITLE.value,
                        self.Element.CLAIM_TEXT.value,
                        self.Element.PARAGRAPH.value,
                        self.Element.HEADING.value,
                    )
                ):
                    text = self.text.getvalue().strip()
                self._add_property(current_tag, text)

        def _add_property(self, name: str, text: str) -> None:
            if not name or not self.doc:
                return

            if name == self.Element.TITLE.value:
                if text:
                    self.parents[self.level + 1] = self.doc.add_title(
                        parent=self.parents[self.level],
                        text=text,
                    )
                    self.level += 1
                self.text.clear()

            elif name == self.Element.ABSTRACT.value:
                if self.abstract.has_content:
                    heading_text = PatentHeading.ABSTRACT.value
                    heading_level = (
                        PatentHeading.ABSTRACT.level
                        if PatentHeading.ABSTRACT.level in self.parents
                        else 1
                    )
                    abstract_item = self.doc.add_heading(
                        heading_text,
                        level=heading_level,
                        parent=self.parents[heading_level],
                    )
                    self.doc.add_text(
                        label=DocItemLabel.PARAGRAPH,
                        text=self.abstract.getvalue(),
                        parent=abstract_item,
                    )

            elif name == self.Element.CLAIM_TEXT.value:
                text = re.sub("\\s+", " ", text).strip()
                if text:
                    self.claim.append(" " + text)
                self.text.clear()

            elif name == self.Element.CLAIM.value and self.claim.has_content:
                self.claims.append(self.claim.getvalue().strip())
                self.claim.clear()

            elif name == self.Element.CLAIMS.value and self.claims:
                heading_text = PatentHeading.CLAIMS.value
                heading_level = (
                    PatentHeading.CLAIMS.level
                    if PatentHeading.CLAIMS.level in self.parents
                    else 1
                )
                claims_item = self.doc.add_heading(
                    heading_text,
                    level=heading_level,
                    parent=self.parents[heading_level],
                )
                for text in self.claims:
                    self.doc.add_text(
                        label=DocItemLabel.PARAGRAPH, text=text, parent=claims_item
                    )

            elif name == self.Element.PARAGRAPH.value and text:
                # remove blank spaces added in paragraphs
                text = re.sub("\\s+", " ", text)
                if self.Element.ABSTRACT.value in self.property:
                    if self.abstract.has_content:
                        self.abstract.append(" ")
                    self.abstract.append(text)
                else:
                    self.doc.add_text(
                        label=DocItemLabel.PARAGRAPH,
                        text=text,
                        parent=self.parents[self.level],
                    )
                self.text.clear()

            elif name == self.Element.HEADING.value and text:
                self.parents[self.level + 1] = self.doc.add_heading(
                    text=text,
                    level=self.level,
                    parent=self.parents[self.level],
                )
                self.level += 1
                self.text.clear()

            elif name == self.Element.TABLE.value:
                # set an empty table as placeholder
                empty_table = TableData(num_rows=0, num_cols=0, table_cells=[])
                self.doc.add_table(
                    data=empty_table,
                    parent=self.parents[self.level],
                )

        def _apply_style(self, text: str, style_tag: str) -> str:
            """Apply an HTML style to text.

            Args:
                text: A string containing plain text.
                style_tag: An HTML tag name for styling text. If the tag name is not
                  recognized as one of the supported styles, the method will return
                  the original `text`.

            Returns:
                A string after applying the style.
            """
            formatted = text

            if style_tag == self.Element.STYLE_SUPERSCRIPT.value:
                formatted = html.unescape(self.style_html.get_superscript(text))
            elif style_tag == self.Element.STYLE_SUBSCRIPT.value:
                formatted = html.unescape(self.style_html.get_subscript(text))

            return formatted

        def _clean_data(self) -> None:
            """Reset the variables from stream data."""
            self.property = []
            self.claim = _TextBuffer()
            self.claims = []
            self.abstract = _TextBuffer()


class PatentUsptoGrantV2(PatentUspto):
    """Parser of patent documents from the US Patent Office (grants v2.5).

    The compatible format is:
    - Patent Grant Full Text Data/XML Version 2.5 (from January 2002 till December 2004)
    """

    @override
    def __init__(self) -> None:
        """Build an instance of PatentUsptoGrantV2 class."""
        self.handler = PatentUsptoGrantV2.PatentHandler()

    @override
    def parse(self, patent_content: str) -> DoclingDocument | None:
        try:
            parser = make_parser()
            parser.setFeature(feature_external_ges, False)
            parser.setFeature(feature_external_pes, False)
            parser.forbid_dtd = False
            parser.forbid_entities = False
            parser.forbid_external = False
            parser.setContentHandler(self.handler)
            parser.parse(StringIO(patent_content))
        except SAXParseException as exc_sax:
            _log.error(f"Error in parsing USPTO document (malformed XML): {exc_sax}")
            return None
        except DefusedXmlException as exc_defused:
            _log.error(
                f"Error in parsing USPTO document (security issue detected): {exc_defused}"
            )
            return None
        except Exception as exc:
            _log.error(f"Unexpected error in parsing USPTO document: {exc}")
            return None

        doc = self.handler.doc
        if doc:
            _add_tables(doc, patent_content)

        return doc

    class PatentHandler(ContentHandler):
        """SAX ContentHandler for patent documents."""

        GRANT_DOC_ELEMENT: Final[str] = "PATDOC"
        CLAIM_STATEMENT: Final[str] = "What is claimed is:"

        @unique
        class Element(Enum):
            """Represents an element of interest in the patent application document."""

            PDAT = "PDAT", True  # any type of data
            ABSTRACT = ("SDOAB", False)
            SDOCL = ("SDOCL", False)
            TITLE = ("B540", False)
            CLAIMS = ("CL", False)
            CLAIM = ("CLM", False)
            PARAGRAPH = ("PARA", True)
            HEADING = ("H", True)
            DRAWINGS = ("DRWDESC", False)
            STYLE_SUPERSCRIPT = ("SP", False)
            STYLE_SUBSCRIPT = ("SB", False)
            STYLE_ITALIC = ("ITALIC", False)
            CWU = ("CWU", False)  # avoid tables, chemicals, formulas
            TABLE = ("table", False)  # to keep track of table positions

            @override
            def __new__(cls, value: str, _) -> Self:
                obj = object.__new__(cls)
                obj._value_ = value
                return obj

            @override
            def __init__(self, _, is_text: bool) -> None:
                self.is_text: bool = is_text

        @override
        def __init__(self) -> None:
            """Build an instance of the patent handler."""
            # Current patent being parsed
            self.doc: DoclingDocument | None = None
            # Keep track of docling hierarchy level
            self.level: LevelNumber = 1
            # Keep track of docling parents by level
            self.parents: dict[LevelNumber, DocItem | None] = {1: None}
            # Content to retain for the current patent
            self.property: list[str]
            self.claim: _TextBuffer
            self.claims: list[str]
            self.paragraph: _TextBuffer
            self.abstract: _TextBuffer
            self.text = _TextBuffer()
            self._clean_data()
            # To handle mathematical styling
            self.style_html = HtmlEntity()

        @override
        def startElement(self, tag, attributes):
            """Signal the start of an element.

            Args:
                tag: The element tag.
                attributes: The element attributes.
            """
            if tag == self.GRANT_DOC_ELEMENT:
                self.doc = DoclingDocument(name="file")
                self.text.clear()
            self._start_registered_elements(tag, attributes)

        @override
        def skippedEntity(self, name):
            """Receive notification of a skipped entity.

            HTML entities will be skipped by the parser. This method will unescape them
            and add them to the text.

            Args:
                name: Entity name.
            """
            if self.property:
                elm_val = self.property[-1]
                element = self.Element(elm_val)
                if element.is_text:
                    escaped = self.style_html.get_greek_from_iso8879(f"&{name};")
                    unescaped = html.unescape(escaped)
                    if unescaped == escaped:
                        _log.debug("Unrecognized HTML entity: " + name)
                        return

                    if element in (
                        self.Element.STYLE_SUPERSCRIPT,
                        self.Element.STYLE_SUBSCRIPT,
                    ):
                        # superscripts and subscripts need to be under text elements
                        if len(self.property) < 2:
                            return
                        parent_val = self.property[-2]
                        parent = self.Element(parent_val)
                        if parent.is_text:
                            self.text.append(self._apply_style(unescaped, elm_val))
                    else:
                        self.text.append(unescaped)

        @override
        def endElement(self, tag):
            """Signal the end of an element.

            Args:
                tag: The element tag.
            """
            if tag == self.GRANT_DOC_ELEMENT:
                self._clean_data()
            self._end_registered_element(tag)

        @override
        def characters(self, content):
            """Receive notification of character data.

            Args:
                content: Data reported by the handler.
            """
            if self.property:
                elm_val = self.property[-1]
                element = self.Element(elm_val)
                if element.is_text:
                    if element in (
                        self.Element.STYLE_SUPERSCRIPT,
                        self.Element.STYLE_SUBSCRIPT,
                    ):
                        # superscripts and subscripts need to be under text elements
                        if len(self.property) < 2:
                            return
                        parent_val = self.property[-2]
                        parent = self.Element(parent_val)
                        if parent.is_text:
                            self.text.append(self._apply_style(content, elm_val))
                    else:
                        self.text.append(content)

        def _start_registered_elements(
            self, tag: str, attributes: AttributesImpl
        ) -> None:
            if tag in [member.value for member in self.Element]:
                if (
                    tag == self.Element.HEADING.value
                    and self.Element.SDOCL.value not in self.property
                ):
                    level_attr: str = attributes.get("LVL", "")
                    new_level: int = int(level_attr) if level_attr.isnumeric() else 1
                    max_level = min(self.parents.keys())
                    # increase heading level with 1 for title, if any
                    self.level = (
                        new_level + 1 if (new_level + 1) in self.parents else max_level
                    )
                self.property.append(tag)

        def _end_registered_element(self, tag: str) -> None:
            if tag in [elm.value for elm in self.Element] and self.property:
                current_tag = self.property.pop()
                # read the text only if an element uses it, to keep linear time
                text = ""
                if self.doc and current_tag == self.Element.PDAT.value:
                    text = self.text.getvalue()
                self._add_property(current_tag, text)

        def _add_property(self, name: str, text: str) -> None:
            if not name or not self.doc:
                return
            if name == self.Element.PDAT.value and text:
                if not self.property:
                    self.text.clear()
                    return

                wrapper = self.property[-1]
                text = self._apply_style(text, wrapper)

                if self.Element.TITLE.value in self.property and text.strip():
                    title = text.strip()
                    self.parents[self.level + 1] = self.doc.add_title(
                        parent=self.parents[self.level],
                        text=title,
                    )
                    self.level += 1

                elif self.Element.ABSTRACT.value in self.property:
                    self.abstract.append(text)

                elif self.Element.CLAIM.value in self.property:
                    self.claim.append(text)

                # Paragraph text not in claims or abstract
                elif (
                    self.Element.PARAGRAPH.value in self.property
                    and self.Element.CLAIM.value not in self.property
                    and self.Element.ABSTRACT.value not in self.property
                ):
                    self.paragraph.append(text)

                # headers except claims statement
                elif (
                    self.Element.HEADING.value in self.property
                    and self.Element.SDOCL.value not in self.property
                    and text.strip()
                ):
                    self.parents[self.level + 1] = self.doc.add_heading(
                        text=text.strip(),
                        level=self.level,
                        parent=self.parents[self.level],
                    )
                    self.level += 1

                self.text.clear()

            elif name == self.Element.CLAIM.value and self.claim.has_content:
                self.claims.append(self.claim.getvalue().strip())
                self.claim.clear()

            elif name == self.Element.CLAIMS.value and self.claims:
                heading_text = PatentHeading.CLAIMS.value
                heading_level = (
                    PatentHeading.CLAIMS.level
                    if PatentHeading.CLAIMS.level in self.parents
                    else 1
                )
                claims_item = self.doc.add_heading(
                    heading_text,
                    level=heading_level,
                    parent=self.parents[heading_level],
                )
                for text in self.claims:
                    self.doc.add_text(
                        label=DocItemLabel.PARAGRAPH, text=text, parent=claims_item
                    )

            elif name == self.Element.ABSTRACT.value and self.abstract.has_content:
                abstract = self.abstract.getvalue().strip()
                heading_text = PatentHeading.ABSTRACT.value
                heading_level = (
                    PatentHeading.ABSTRACT.level
                    if PatentHeading.ABSTRACT.level in self.parents
                    else 1
                )
                abstract_item = self.doc.add_heading(
                    heading_text,
                    level=heading_level,
                    parent=self.parents[heading_level],
                )
                self.doc.add_text(
                    label=DocItemLabel.PARAGRAPH, text=abstract, parent=abstract_item
                )

            elif name == self.Element.PARAGRAPH.value:
                paragraph = self.paragraph.getvalue().strip()
                if paragraph and self.Element.CLAIM.value not in self.property:
                    self.doc.add_text(
                        label=DocItemLabel.PARAGRAPH,
                        text=paragraph,
                        parent=self.parents[self.level],
                    )
                elif self.Element.CLAIM.value in self.property:
                    # we may need a space after a paragraph in claim text
                    self.claim.append(" ")
                self.paragraph.clear()

            elif name == self.Element.TABLE.value:
                # set an empty table as placeholder
                empty_table = TableData(num_rows=0, num_cols=0, table_cells=[])
                self.doc.add_table(
                    data=empty_table,
                    parent=self.parents[self.level],
                )

        def _apply_style(self, text: str, style_tag: str) -> str:
            """Apply an HTML style to text.

            Args:
                text: A string containing plain text.
                style_tag: An HTML tag name for styling text. If the tag name is not
                  recognized as one of the supported styles, the method will return
                  the original `text`.

            Returns:
                A string after applying the style.
            """
            formatted = text

            if style_tag == self.Element.STYLE_SUPERSCRIPT.value:
                formatted = html.unescape(self.style_html.get_superscript(text))
            elif style_tag == self.Element.STYLE_SUBSCRIPT.value:
                formatted = html.unescape(self.style_html.get_subscript(text))
            elif style_tag == self.Element.STYLE_ITALIC.value:
                formatted = html.unescape(self.style_html.get_math_italic(text))

            return formatted

        def _clean_data(self) -> None:
            """Reset the variables from stream data."""
            self.text.clear()
            self.property = []
            self.claim = _TextBuffer()
            self.claims = []
            self.paragraph = _TextBuffer()
            self.abstract = _TextBuffer()


class PatentUsptoGrantAps(PatentUspto):
    """Parser of patents documents from the US Patent Office (grants APS).

    The compatible format is:
    - Patent Grant Full Text Data/APS (from January 1976 till December 2001)
    """

    @unique
    class Section(Enum):
        """Represent a section in a patent APS document."""

        ABSTRACT = "ABST"
        SUMMARY = "BSUM"
        DETAILS = "DETD"
        CLAIMS = "CLMS"
        DRAWINGS = "DRWD"

    @unique
    class Field(Enum):
        """Represent a field in a patent APS document."""

        DOC_NUMBER = "WKU"
        TITLE = "TTL"
        PARAGRAPH = "PAR"
        PARAGRAPH_0 = "PA0"
        PARAGRAPH_1 = "PA1"
        PARAGRAPH_2 = "PA2"
        PARAGRAPH_3 = "PA3"
        TEXT = "PAL"
        CAPTION = "PAC"
        NUMBER = "NUM"
        NAME = "NAM"
        IPC = "ICL"
        ISSUED = "ISD"
        FILED = "APD"
        PATENT_NUMBER = "PNO"
        APPLICATION_NUMBER = "APN"
        APPLICATION_TYPE = "APT"
        COUNTRY = "CNT"

    @override
    def __init__(self) -> None:
        """Build an instance of PatentUsptoGrantAps class."""
        self.doc: DoclingDocument | None = None
        # Keep track of docling hierarchy level
        self.level: LevelNumber = 1
        # Keep track of docling parents by level
        self.parents: dict[LevelNumber, DocItem | None] = {1: None}

    def get_last_text_item(self) -> TextItem | None:
        """Get the last text item at the current document level.

        Returns:
            The text item or None, if the current level parent has no children."""
        if self.doc:
            parent = self.parents[self.level]
            children = parent.children if parent is not None else []
        else:
            return None
        text_list: list[TextItem] = [
            item
            for item in self.doc.texts
            if isinstance(item, TextItem) and item.get_ref() in children
        ]

        if text_list:
            return text_list[-1]
        else:
            return None

    def store_section(self, section: str) -> None:
        """Store the section heading in the docling document.

        Only the predefined sections from PatentHeading will be handled.
        The other sections are created by the Field.CAPTION field.

        Args:
            section: A patent section name."""
        heading: PatentHeading
        if self.doc is None:
            return
        elif section == self.Section.ABSTRACT.value:
            heading = PatentHeading.ABSTRACT
        elif section == self.Section.CLAIMS.value:
            heading = PatentHeading.CLAIMS
        else:
            return None

        self.level = heading.level if heading.level in self.parents else 1
        self.parents[self.level + 1] = self.doc.add_heading(
            heading.value,
            level=self.level,
            parent=self.parents[self.level],
        )
        self.level += 1

    def store_content(self, section: str, field: str, value: str) -> None:
        """Store the key value within a document section in the docling document.

        Args:
            section: A patent section name.
            field: A field name.
            value: A field value name.
        """
        if (
            not self.doc
            or not field
            or field not in [item.value for item in PatentUsptoGrantAps.Field]
        ):
            return

        if field == self.Field.TITLE.value:
            self.parents[self.level + 1] = self.doc.add_title(
                parent=self.parents[self.level], text=value
            )
            self.level += 1

        elif field == self.Field.TEXT.value and section == self.Section.ABSTRACT.value:
            abst_item = self.get_last_text_item()
            if abst_item:
                abst_item.text += " " + value
            else:
                self.doc.add_text(
                    label=DocItemLabel.PARAGRAPH,
                    text=value,
                    parent=self.parents[self.level],
                )

        elif field == self.Field.NUMBER.value and section == self.Section.CLAIMS.value:
            self.doc.add_text(
                label=DocItemLabel.PARAGRAPH,
                text="",
                parent=self.parents[self.level],
            )

        elif (
            field
            in (
                self.Field.PARAGRAPH.value,
                self.Field.PARAGRAPH_0.value,
                self.Field.PARAGRAPH_1.value,
                self.Field.PARAGRAPH_2.value,
                self.Field.PARAGRAPH_3.value,
                self.Field.TEXT.value,
            )
            and section == self.Section.CLAIMS.value
        ):
            last_claim = self.get_last_text_item()
            if last_claim is None:
                last_claim = self.doc.add_text(
                    label=DocItemLabel.PARAGRAPH,
                    text="",
                    parent=self.parents[self.level],
                )

            last_claim.text += f" {value.strip()}" if last_claim.text else value.strip()

        elif field == self.Field.CAPTION.value and section in (
            self.Section.SUMMARY.value,
            self.Section.DETAILS.value,
            self.Section.DRAWINGS.value,
        ):
            # captions are siblings of abstract since no level info is provided
            head_item = PatentHeading.ABSTRACT
            self.level = head_item.level if head_item.level in self.parents else 1
            self.parents[self.level + 1] = self.doc.add_heading(
                value,
                level=self.level,
                parent=self.parents[self.level],
            )
            self.level += 1

        elif field in (
            self.Field.PARAGRAPH.value,
            self.Field.PARAGRAPH_0.value,
            self.Field.PARAGRAPH_1.value,
            self.Field.PARAGRAPH_2.value,
            self.Field.PARAGRAPH_3.value,
            self.Field.TEXT.value,
        ) and section in (
            self.Section.SUMMARY.value,
            self.Section.DETAILS.value,
            self.Section.DRAWINGS.value,
        ):
            self.doc.add_text(
                label=DocItemLabel.PARAGRAPH,
                text=value,
                parent=self.parents[self.level],
            )

    def parse(self, patent_content: str) -> DoclingDocument | None:
        self.doc = self.doc = DoclingDocument(name="file")
        section: str = ""
        key: str = ""
        value: str = ""
        line_num = 0
        for line in patent_content.splitlines():
            cols = re.split("\\s{2,}", line, maxsplit=1)
            if key and value and (len(cols) == 1 or (len(cols) == 2 and cols[0])):
                self.store_content(section, key, value)
                key = ""
                value = ""
            if len(cols) == 1:  # section title
                section = cols[0]
                self.store_section(section)
                _log.debug(f"Parsing section {section}")
            elif len(cols) == 2:  # key value
                if cols[0]:  # key present
                    key = cols[0]
                    value = cols[1]
                elif not re.match(r"^##STR\d+##$", cols[1]):  # line continues
                    value += " " + cols[1]
            line_num += 1
        if key and value:
            self.store_content(section, key, value)

        # TODO: parse tables
        return self.doc


class PatentUsptoAppV1(PatentUspto):
    """Parser of patent documents from the US Patent Office (applications v1.x)

    The compatible format is:
    - Patent Application Full Text Data/XML Version 1.x (from March 2001 till December
      2004)
    """

    @override
    def __init__(self) -> None:
        """Build an instance of PatentUsptoAppV1 class."""
        self.handler = PatentUsptoAppV1.PatentHandler()

    @override
    def parse(self, patent_content: str) -> DoclingDocument | None:
        try:
            parser = make_parser()
            parser.setFeature(feature_external_ges, False)
            parser.setFeature(feature_external_pes, False)
            parser.forbid_dtd = False
            parser.forbid_entities = False
            parser.forbid_external = False
            parser.setContentHandler(self.handler)
            parser.parse(StringIO(patent_content))
        except SAXParseException as exc_sax:
            _log.error(f"Error in parsing USPTO document (malformed XML): {exc_sax}")
            return None
        except DefusedXmlException as exc_defused:
            _log.error(
                f"Error in parsing USPTO document (security issue detected): {exc_defused}"
            )
            return None
        except Exception as exc:
            _log.error(f"Unexpected error in parsing USPTO document: {exc}")
            return None

        doc = self.handler.doc
        if doc:
            _add_tables(doc, patent_content)

        return doc

    class PatentHandler(ContentHandler):
        """SAX ContentHandler for patent documents."""

        APP_DOC_ELEMENT: Final[str] = "patent-application-publication"

        @unique
        class Element(Enum):
            """Represents an element of interest in the patent application document."""

            DRAWINGS = "brief-description-of-drawings", False
            ABSTRACT = "subdoc-abstract", False
            TITLE = "title-of-invention", True
            CLAIMS = "subdoc-claims", False
            CLAIM = "claim", False
            CLAIM_TEXT = "claim-text", True
            NUMBER = ("number", False)
            PARAGRAPH = "paragraph", True
            HEADING = "heading", True
            STYLE_SUPERSCRIPT = "superscript", True
            STYLE_SUBSCRIPT = "subscript", True
            # do not store text of a table, since it can be within paragraph
            TABLE = "table", False
            # do not store text of a formula, since it can be within paragraph
            MATH = "math-cwu", False

            @override
            def __new__(cls, value: str, _) -> Self:
                obj = object.__new__(cls)
                obj._value_ = value
                return obj

            @override
            def __init__(self, _, is_text: bool) -> None:
                self.is_text: bool = is_text

        @override
        def __init__(self) -> None:
            """Build an instance of the patent handler."""
            # Current patent being parsed
            self.doc: DoclingDocument | None = None
            # Keep track of docling hierarchy level
            self.level: LevelNumber = 1
            # Keep track of docling parents by level
            self.parents: dict[LevelNumber, DocItem | None] = {1: None}
            # Content to retain for the current patent
            self.property: list[str]
            self.claim: _TextBuffer
            self.claims: list[str]
            self.abstract: _TextBuffer
            self.text = _TextBuffer()
            self._clean_data()
            # To handle mathematical styling
            self.style_html = HtmlEntity()

        @override
        def startElement(self, tag, attributes):
            """Signal the start of an element.

            Args:
                tag: The element tag.
                attributes: The element attributes.
            """
            if tag == self.APP_DOC_ELEMENT:
                self.doc = DoclingDocument(name="file")
                self.text.clear()
            self._start_registered_elements(tag, attributes)

        @override
        def skippedEntity(self, name):
            """Receive notification of a skipped entity.

            HTML entities will be skipped by the parser. This method will unescape them
            and add them to the text.

            Args:
                name: Entity name.
            """
            if self.property:
                elm_val = self.property[-1]
                element = self.Element(elm_val)
                if element.is_text:
                    escaped = self.style_html.get_greek_from_iso8879(f"&{name};")
                    unescaped = html.unescape(escaped)
                    if unescaped == escaped:
                        _log.debug("Unrecognized HTML entity: " + name)
                        return

                    if element in (
                        self.Element.STYLE_SUPERSCRIPT,
                        self.Element.STYLE_SUBSCRIPT,
                    ):
                        # superscripts and subscripts need to be under text elements
                        if len(self.property) < 2:
                            return
                        parent_val = self.property[-2]
                        parent = self.Element(parent_val)
                        if parent.is_text:
                            self.text.append(self._apply_style(unescaped, elm_val))
                    else:
                        self.text.append(unescaped)

        @override
        def endElement(self, tag):
            """Signal the end of an element.

            Args:
                tag: The element tag.
            """
            if tag == self.APP_DOC_ELEMENT:
                self._clean_data()
            self._end_registered_element(tag)

        @override
        def characters(self, content):
            """Receive notification of character data.

            Args:
                content: Data reported by the handler.
            """
            if self.property:
                elm_val = self.property[-1]
                element = self.Element(elm_val)
                if element.is_text:
                    if element in (
                        self.Element.STYLE_SUPERSCRIPT,
                        self.Element.STYLE_SUBSCRIPT,
                    ):
                        # superscripts and subscripts need to be under text elements
                        if len(self.property) < 2:
                            return
                        parent_val = self.property[-2]
                        parent = self.Element(parent_val)
                        if parent.is_text:
                            self.text.append(self._apply_style(content, elm_val))
                    else:
                        self.text.append(content)

        def _start_registered_elements(
            self, tag: str, attributes: AttributesImpl
        ) -> None:
            if tag in [member.value for member in self.Element]:
                # special case for claims: claim lines may start before the
                # previous one is closed
                if (
                    tag == self.Element.CLAIM_TEXT.value
                    and self.property
                    and self.property[-1] == tag
                    and self.text.has_content
                ):
                    self.claim.append(" " + self.text.getvalue().strip("\n"))
                    self.text.clear()
                elif tag == self.Element.HEADING.value:
                    level_attr: str = attributes.get("lvl", "")
                    new_level: int = int(level_attr) if level_attr.isnumeric() else 1
                    max_level = min(self.parents.keys())
                    # increase heading level with 1 for title, if any
                    self.level = (
                        new_level + 1 if (new_level + 1) in self.parents else max_level
                    )
                self.property.append(tag)

        def _end_registered_element(self, tag: str) -> None:
            if tag in [elm.value for elm in self.Element] and self.property:
                current_tag = self.property.pop()
                # read the text only if an element uses it, to keep linear time
                text = ""
                if self.doc and current_tag in (
                    self.Element.TITLE.value,
                    self.Element.CLAIM_TEXT.value,
                    self.Element.PARAGRAPH.value,
                    self.Element.HEADING.value,
                ):
                    text = self.text.getvalue()
                self._add_property(current_tag, text)

        def _add_property(self, name: str, text: str) -> None:
            if not name or not self.doc:
                return

            if name == self.Element.TITLE.value:
                title = text.strip()
                if title:
                    self.parents[self.level + 1] = self.doc.add_text(
                        parent=self.parents[self.level],
                        label=DocItemLabel.TITLE,
                        text=title,
                    )
                    self.level += 1
                self.text.clear()
            elif name == self.Element.ABSTRACT.value:
                abstract = self.abstract.getvalue().strip()
                if abstract:
                    heading_text = PatentHeading.ABSTRACT.value
                    heading_level = (
                        PatentHeading.ABSTRACT.level
                        if PatentHeading.ABSTRACT.level in self.parents
                        else 1
                    )
                    abstract_item = self.doc.add_heading(
                        heading_text,
                        level=heading_level,
                        parent=self.parents[heading_level],
                    )
                    self.doc.add_text(
                        label=DocItemLabel.PARAGRAPH,
                        text=self.abstract.getvalue(),
                        parent=abstract_item,
                    )
                    self.abstract.clear()
                self.text.clear()
            elif name == self.Element.CLAIM_TEXT.value:
                if text:
                    self.claim.append(text.strip("\n"))
                self.text.clear()

            elif name == self.Element.CLAIM.value:
                claim = self.claim.getvalue().strip()
                if claim:
                    self.claims.append(claim)
                self.claim.clear()

            elif name == self.Element.CLAIMS.value and self.claims:
                heading_text = PatentHeading.CLAIMS.value
                heading_level = (
                    PatentHeading.CLAIMS.level
                    if PatentHeading.CLAIMS.level in self.parents
                    else 1
                )
                claims_item = self.doc.add_heading(
                    heading_text,
                    level=heading_level,
                    parent=self.parents[heading_level],
                )
                for text in self.claims:
                    self.doc.add_text(
                        label=DocItemLabel.PARAGRAPH, text=text, parent=claims_item
                    )

            elif name in (
                self.Element.PARAGRAPH.value,
                self.Element.HEADING.value,
            ):
                if text and self.Element.ABSTRACT.value in self.property:
                    self.abstract.append(text)
                elif text.strip():
                    text = re.sub("\\s+", " ", text).strip()
                    if name == self.Element.HEADING.value:
                        self.parents[self.level + 1] = self.doc.add_heading(
                            text=text,
                            level=self.level,
                            parent=self.parents[self.level],
                        )
                        self.level += 1
                    else:
                        self.doc.add_text(
                            label=DocItemLabel.PARAGRAPH,
                            text=text,
                            parent=self.parents[self.level],
                        )
                self.text.clear()

            elif name == self.Element.TABLE.value:
                # set an empty table as placeholder
                empty_table = TableData(num_rows=0, num_cols=0, table_cells=[])
                self.doc.add_table(
                    data=empty_table,
                    parent=self.parents[self.level],
                )

        def _apply_style(self, text: str, style_tag: str) -> str:
            """Apply an HTML style to text.

            Args:
                text: A string containing plain text.
                style_tag: An HTML tag name for styling text. If the tag name is not
                  recognized as one of the supported styles, the method will return
                  the original `text`.

            Returns:
                A string after applying the style.
            """
            formatted = html.unescape(text)

            if style_tag == self.Element.STYLE_SUPERSCRIPT.value:
                formatted = html.unescape(self.style_html.get_superscript(formatted))
            elif style_tag == self.Element.STYLE_SUBSCRIPT.value:
                formatted = html.unescape(self.style_html.get_subscript(formatted))

            return formatted

        def _clean_data(self):
            """Reset the variables from stream data."""
            self.property = []
            self.abstract = _TextBuffer()
            self.claim = _TextBuffer()
            self.claims = []
            self.text.clear()


# Script elements of the ICE, application v1 and grant v2.5 formats.
_TABLE_SUPERSCRIPTS: Final[frozenset[str]] = frozenset({"sup", "superscript", "SP"})
_TABLE_SUBSCRIPTS: Final[frozenset[str]] = frozenset({"sub", "subscript", "SB"})

# Text runs of a table entry: the text and its script.
_ScriptRuns: TypeAlias = list[tuple[str, Script]]


# Digits to read from a column number or a number of rows.
_MAX_DIGITS: Final[int] = 9


@dataclass
class _RowSpan:
    """A table cell that also covers some of the next rows."""

    cells: list[TableCell]
    columns: range
    last_row: int

    def extend(self) -> None:
        """Extend the cell to the next row."""
        for cell in self.cells:
            cell.row_span += 1
            cell.end_row_offset_idx += 1


class XmlTable:
    """Provide a table parser for xml tables in USPTO patent documents.

    The OASIS Open XML Exchange Table Model can be downloaded from:
    http://oasis-open.org/specs/soextblx.dtd
    """

    _COLWIDTH_RE: Final = re.compile(
        r"^\s*(\d+(?:\.\d*)?|\.\d+|(?=\*))\s*(pt|mm|cm|in|pc|pi|px|em|\*)?\s*$",
        flags=re.I,
    )
    _COLWIDTH_FACTORS: Final[dict[str, Fraction]] = {
        "": Fraction(1),
        "pt": Fraction(1),
        "mm": Fraction(1),
        "cm": Fraction(72, 1) / Fraction("2.54"),
        "in": Fraction(72),
        "pc": Fraction(12),
        "pi": Fraction(12),
        "px": Fraction(3, 4),
        "em": Fraction(12),
    }

    class ColInfo(TypedDict):
        ncols: int
        colinfo: list[dict[str, str | None]]

    class MinColInfoType(TypedDict):
        offset: list[Fraction]
        colwidth: list[Fraction]

    class ColInfoType(MinColInfoType):
        cell_range: list[int]
        cell_offst: list[int]

    def __init__(self, input: str) -> None:
        """Initialize the table parser with the xml content.

        Args:
            input: The xml content.

        Security Note:
            This parser uses BeautifulSoup with lxml, which can be vulnerable to XXE.
            However, the input here comes from table strings extracted AFTER the main
            document has been safely parsed by defusedxml, so the content is already
            sanitized and safe to parse.
        """
        self.max_nbr_messages = 2
        self.nbr_messages = 0
        self.empty_text = ""
        self._soup = BeautifulSoup(input, features="xml")
        # script runs of the rich cells, by cell index in the table data
        self._cell_runs: dict[int, _ScriptRuns] = {}

    @classmethod
    def _parse_colwidth(cls, raw: object) -> Fraction:
        """Parse an OASIS CALS colwidth attribute into an exact width."""
        if not isinstance(raw, str) or len(raw) > 64:
            return Fraction(1)
        match = cls._COLWIDTH_RE.match(raw)
        if match is None:
            return Fraction(1)
        num_str, unit = match.group(1), (match.group(2) or "").lower()
        if unit == "*":
            if not num_str:
                return Fraction(1)
            try:
                return Fraction(num_str)
            except ValueError:
                return Fraction(1)
        try:
            return Fraction(num_str) * cls._COLWIDTH_FACTORS[unit]
        except ValueError:
            return Fraction(1)

    def _create_tg_range(self, tgs: list[ColInfo]) -> dict[int, ColInfoType]:
        """Create a unified range along the table groups.

        Args:
            tgs: Table group column specifications.

        Returns:
            Unified group column specifications.
        """
        colinfo: dict[int, XmlTable.ColInfoType] = {}

        if len(tgs) == 0:
            return colinfo

        for itg, tg in enumerate(tgs):
            colinfo[itg] = {
                "offset": [],
                "colwidth": [],
                "cell_range": [],
                "cell_offst": [0],
            }
            offst = Fraction(0)
            for info in tg["colinfo"]:
                cw = self._parse_colwidth(info["colwidth"])
                colinfo[itg]["colwidth"].append(cw)
                colinfo[itg]["offset"].append(offst)
                offst += cw
            colinfo[itg]["offset"].append(offst)

        min_colinfo: XmlTable.MinColInfoType = {"offset": [], "colwidth": []}

        min_colinfo["offset"] = colinfo[0]["offset"]
        offset_w0 = []
        for itg, col in colinfo.items():
            # keep track of col with 0 width
            for ic, cw in enumerate(col["colwidth"]):
                if cw == 0:
                    offset_w0.append(col["offset"][ic])

            min_colinfo["offset"] = sorted(set(col["offset"] + min_colinfo["offset"]))

        # add back the 0 width cols to offset list
        offset_w0 = list(set(offset_w0))
        min_colinfo["offset"] = sorted(min_colinfo["offset"] + offset_w0)

        for i in range(len(min_colinfo["offset"]) - 1):
            min_colinfo["colwidth"].append(
                min_colinfo["offset"][i + 1] - min_colinfo["offset"][i]
            )

        for col in colinfo.values():
            i = 1
            range_ = 1
            last_col_idx = len(col["offset"]) - 1
            last_min_i = len(min_colinfo["offset"]) - 1
            for min_i in range(1, len(min_colinfo["offset"])):
                min_offst = min_colinfo["offset"][min_i]
                offst = col["offset"][i]
                if min_offst == offst:
                    if i == last_col_idx and min_i < last_min_i:
                        range_ += 1
                    else:
                        col["cell_range"].append(range_)
                        col["cell_offst"].append(col["cell_offst"][-1] + range_)
                        range_ = 1
                        i += 1
                elif min_offst < offst:
                    range_ += 1
                elif i == last_col_idx:
                    if min_i < last_min_i:
                        range_ += 1
                else:
                    _log.debug("A USPTO XML table has wrong offsets.")
                    return {}
            if i < len(col["offset"]):
                col["cell_range"].append(range_)
                col["cell_offst"].append(col["cell_offst"][-1] + range_)

        return colinfo

    def _get_max_ncols(self, tgs_info: dict[int, ColInfoType]) -> NonNegativeInt:
        """Get the maximum number of columns across table groups.

        Args:
            tgs_info: Unified group column specifications.

        Return:
            The maximum number of columns.
        """
        ncols_max = 0
        for rowinfo in tgs_info.values():
            ncols_max = max(ncols_max, len(rowinfo["colwidth"]))

        return ncols_max

    @staticmethod
    def _get_number(entry: Tag, attribute: str) -> int | None:
        """Get the value of an attribute of a table entry if it is a number."""
        value = entry.get(attribute)
        if not isinstance(value, str) or not value.isdecimal():
            return None
        # more digits are out of range in any table, and int() can refuse them
        return int(value.lstrip("0")[:_MAX_DIGITS] or "0")

    def _place_entries(
        self,
        entries: list[Tag],
        colnames: dict[str, int],
        cell_offst: list[int],
        covered: Iterable[int],
    ) -> list[range] | None:
        """Get the table columns of the entries of a row, as the CALS attributes say.

        Args:
            entries: The table entry elements of the row.
            colnames: The columns (from 1) of the table group by name.
            cell_offst: The table column where each column of the group starts.
            covered: The table columns that cells from the rows above cover.

        Returns:
            The table columns of each entry, or None if the entries do not fit in
            the columns that are not covered.
        """
        ncols = len(cell_offst) - 1
        used = set(covered)
        free = {
            icol for icol in range(1, ncols + 1) if cell_offst[icol - 1] not in used
        }
        places: list[range] = []
        next_col = 1
        for entry in entries:
            first, single, last = (
                colnames.get(str(entry.get(name, "")))
                for name in ("namest", "colname", "nameend")
            )
            while next_col <= ncols and next_col not in free:
                next_col += 1

            start = self._get_number(entry, "namest")
            if start is None:
                start = first or single
            if start is None or start not in free:
                start = next_col
            last_number = self._get_number(entry, "nameend")
            end = max(start, last_number or last or start)
            if end > ncols:
                return None
            columns = range(start, end + 1)
            if not free.issuperset(columns):
                return None
            free.difference_update(columns)
            next_col = end + 1
            stop = cell_offst[end]
            if last_number is not None:
                stop = cell_offst[end - 1] + 1
            places.append(range(cell_offst[start - 1], stop))
        return places

    def _get_empty_cells(
        self,
        filled: set[int],
        ncols: int,
        i_row: int,
        is_header: bool,
    ) -> list[TableCell]:
        """Get empty cells for the columns of a row that have no cell.

        Args:
            filled: The columns that have a cell, also from the rows above.
            ncols: The number of columns of the table.
            i_row: The row index.
            is_header: Whether the row belongs to the table header.

        Returns:
            The empty cells.
        """
        return [
            TableCell(
                column_header=is_header,
                text=self.empty_text,
                start_row_offset_idx=i_row,
                end_row_offset_idx=i_row + 1,
                row_span=1,
                start_col_offset_idx=icol,
                end_col_offset_idx=icol + 1,
                col_span=1,
            )
            for icol in range(ncols)
            if icol not in filled
        ]

    @staticmethod
    def _extract_tg_colinfo(tg_sec: Tag) -> ColInfo:
        """Extract column specifications for a tgroup, padding missing colspecs."""
        col_val = tg_sec.get("cols")
        ncols = int(col_val) if isinstance(col_val, str) and col_val.isnumeric() else 1
        tg_align: XmlTable.ColInfo = {"ncols": ncols, "colinfo": []}
        for cs_sec in tg_sec("colspec"):
            if not isinstance(cs_sec, Tag):
                continue
            raw_colname = cs_sec.get("colname")
            colname = raw_colname if isinstance(raw_colname, str) else None
            raw_colwidth = cs_sec.get("colwidth")
            colwidth = raw_colwidth if isinstance(raw_colwidth, str) else None
            tg_align["colinfo"].append({"colname": colname, "colwidth": colwidth})
        while len(tg_align["colinfo"]) < ncols:
            tg_align["colinfo"].append({"colname": None, "colwidth": None})
        return tg_align

    def _parse_table(self, table: Tag) -> TableData:
        """Parse the content of a table tag.

        Args:
            The table element.

        Returns:
            A docling table object.
        """
        self._cell_runs = {}
        tgs_align: list[XmlTable.ColInfo] = []
        tg_secs = table("tgroup")
        if tg_secs:
            for tg_sec in tg_secs:
                if not isinstance(tg_sec, Tag):
                    continue
                tgs_align.append(self._extract_tg_colinfo(tg_sec))

        # create unified range along the table groups
        tgs_range = self._create_tg_range(tgs_align)

        # if the structure is broken, return an empty table
        if not tgs_range:
            dl_table = TableData(num_rows=0, num_cols=0, table_cells=[])
            return dl_table

        ncols_max = self._get_max_ncols(tgs_range)

        # extract table data
        table_data: list[TableCell] = []
        i_row_global = 0
        is_row_empty: bool = True
        tg_secs = table("tgroup")
        if tg_secs:
            for itg, tg_sec in enumerate(tg_secs):
                if not isinstance(tg_sec, Tag):
                    continue
                tg_range = tgs_range[itg]
                cell_offst = tg_range["cell_offst"]
                ncols = len(cell_offst) - 1
                colnames: dict[str, int] = {}
                for icol, col in enumerate(tgs_align[itg]["colinfo"][:ncols]):
                    if col["colname"]:
                        colnames.setdefault(col["colname"], icol + 1)
                # the cells from the rows above, by the table columns they cover
                row_spans: dict[int, _RowSpan] = {}
                row_parent: Tag | None = None
                row_secs = tg_sec(["row", "tr"])

                if row_secs:
                    for i_row, row_sec in enumerate(row_secs):
                        if not isinstance(row_sec, Tag):
                            continue
                        entry_secs = [
                            entry
                            for entry in row_sec(["entry", "td"])
                            if isinstance(entry, Tag)
                        ]
                        is_header: bool = (
                            row_sec.parent is not None
                            and row_sec.parent.name == "thead"
                        )
                        # a cell does not span from the header into the body
                        if row_sec.parent is not row_parent:
                            row_parent = row_sec.parent
                            row_spans = {}
                        new_spans: list[_RowSpan] = []

                        local_row: list[TableCell] = []
                        local_runs: dict[int, _ScriptRuns] = {}
                        is_row_empty = True
                        if entry_secs:
                            row_spans = {
                                icol: span
                                for icol, span in row_spans.items()
                                if span.last_row >= i_row
                            }
                            places = self._place_entries(
                                entry_secs, colnames, cell_offst, row_spans
                            )
                            if places is None:
                                # wrong markup must not remove text: ignore it
                                row_spans = {}
                                places = [
                                    range(*stops) for stops in pairwise(cell_offst)
                                ][: len(entry_secs)]
                            if len(entry_secs) > ncols:
                                # keep empty text, not to introduce noise
                                places = []
                                is_row_empty = not row_sec.get_text(strip=True)
                                self.nbr_messages += 1
                                if self.nbr_messages <= self.max_nbr_messages:
                                    _log.debug("USPTO table has # entries != # columns")

                            for entry_sec, columns in zip(entry_secs, places):
                                text = entry_sec.get_text().strip()
                                runs = self._get_script_runs(entry_sec)

                                # add row and replicate cell if needed
                                cell_text = text if text else self.empty_text
                                if cell_text != self.empty_text:
                                    is_row_empty = False
                                cells = [
                                    TableCell(
                                        column_header=is_header,
                                        text=cell_text,
                                        start_row_offset_idx=i_row_global,
                                        end_row_offset_idx=i_row_global + 1,
                                        row_span=1,
                                        start_col_offset_idx=columns.start,
                                        end_col_offset_idx=columns.stop,
                                        col_span=len(columns),
                                    )
                                    for _ in columns
                                ]
                                local_row += cells
                                # a rich cell cannot share its group, so only
                                # the last copy (the one in the grid) is rich
                                if runs:
                                    local_runs[len(local_row) - 1] = runs

                                rows = clamp_span(
                                    (self._get_number(entry_sec, "morerows") or 0) + 1,
                                    len(row_secs) - i_row,
                                )
                                new_spans.append(
                                    _RowSpan(
                                        cells=cells,
                                        columns=columns,
                                        last_row=i_row + rows - 1,
                                    )
                                )

                            filled = set(row_spans).union(*places)
                            local_row += self._get_empty_cells(
                                filled, ncols_max, i_row_global, is_header
                            )
                        # do not add empty rows
                        if not is_row_empty:
                            for icell, cell_runs in local_runs.items():
                                self._cell_runs[len(table_data) + icell] = cell_runs
                            table_data.extend(local_row)
                            i_row_global += 1
                            for icol, span in row_spans.items():
                                if icol == span.columns.start:
                                    span.extend()
                        for span in new_spans:
                            if span.last_row > i_row:
                                row_spans.update(dict.fromkeys(span.columns, span))

        dl_table = TableData(
            num_rows=i_row_global, num_cols=ncols_max, table_cells=table_data
        )

        return dl_table

    @staticmethod
    def _get_script_runs(entry: Tag) -> _ScriptRuns | None:
        """Split the text of a table entry into runs of the same script.

        Args:
            entry: The table entry element.

        Returns:
            The text runs and their script, or None if the entry has no
            superscript or subscript text.
        """
        runs: _ScriptRuns = []
        for string in entry.strings:
            if not isinstance(string, NavigableString):
                continue
            script = Script.BASELINE
            for parent in string.parents:
                if parent is entry:
                    break
                if parent.name in _TABLE_SUPERSCRIPTS:
                    script = Script.SUPER
                    break
                if parent.name in _TABLE_SUBSCRIPTS:
                    script = Script.SUB
                    break
            if runs and runs[-1][1] == script:
                runs[-1] = (runs[-1][0] + str(string), script)
            else:
                runs.append((str(string), script))

        # strip the runs as the cell text is stripped
        while runs and not runs[0][0].strip():
            runs.pop(0)
        while runs and not runs[-1][0].strip():
            runs.pop()
        if not runs or all(script == Script.BASELINE for _, script in runs):
            return None
        runs[0] = (runs[0][0].lstrip(), runs[0][1])
        runs[-1] = (runs[-1][0].rstrip(), runs[-1][1])

        return runs

    def add_rich_cells(self, doc: DoclingDocument, table: TableItem) -> None:
        """Change the cells with superscript or subscript text to rich cells.

        Each rich cell refers to an inline group under the table. The inline
        group has one text item for each run, with the script of the run.

        Call this method once, after `parse`, with the table item whose data is
        the `TableData` that `parse` returned. The cells are found by their
        index in that data.

        Args:
            doc: The document that holds the table.
            table: The table item with the data from `parse`.
        """
        for idx, runs in self._cell_runs.items():
            group = doc.add_inline_group(parent=table)
            for text, script in runs:
                doc.add_text(
                    label=DocItemLabel.TEXT,
                    text=text,
                    parent=group,
                    formatting=Formatting(script=script),
                )
            cell = table.data.table_cells[idx]
            table.data.table_cells[idx] = RichTableCell(
                **cell.model_dump(), ref=group.get_ref()
            )

    def parse(self) -> TableData | None:
        """Parse the first table from an xml content.

        Returns:
            A docling table data.
        """
        section = self._soup.find("table")
        if isinstance(section, Tag):
            table = self._parse_table(section)
            if table.num_rows == 0 or table.num_cols == 0:
                _log.warning("The parsed USPTO table is empty")
            return table
        else:
            return None


class HtmlEntity:
    """Provide utility functions to get the HTML entities of styled characters.

    This class has been developed from:
    https://unicode-table.com/en/html-entities/
    https://www.w3.org/TR/WD-math-970515/table03.html
    """

    def __init__(self):
        """Initialize this class by loading the HTML entity dictionaries."""
        self.superscript = str.maketrans(
            {
                "1": "&sup1;",
                "2": "&sup2;",
                "3": "&sup3;",
                "4": "&#8308;",
                "5": "&#8309;",
                "6": "&#8310;",
                "7": "&#8311;",
                "8": "&#8312;",
                "9": "&#8313;",
                "0": "&#8304;",
                "+": "&#8314;",
                "-": "&#8315;",
                "−": "&#8315;",  # noqa: RUF001
                "=": "&#8316;",
                "(": "&#8317;",
                ")": "&#8318;",
                "a": "&#170;",
                "o": "&#186;",
                "i": "&#8305;",
                "n": "&#8319;",
            }
        )
        self.subscript = str.maketrans(
            {
                "1": "&#8321;",
                "2": "&#8322;",
                "3": "&#8323;",
                "4": "&#8324;",
                "5": "&#8325;",
                "6": "&#8326;",
                "7": "&#8327;",
                "8": "&#8328;",
                "9": "&#8329;",
                "0": "&#8320;",
                "+": "&#8330;",
                "-": "&#8331;",
                "−": "&#8331;",  # noqa: RUF001
                "=": "&#8332;",
                "(": "&#8333;",
                ")": "&#8334;",
                "a": "&#8336;",
                "e": "&#8337;",
                "o": "&#8338;",
                "x": "&#8339;",
            }
        )
        self.mathematical_italic = str.maketrans(
            {
                "A": "&#119860;",
                "B": "&#119861;",
                "C": "&#119862;",
                "D": "&#119863;",
                "E": "&#119864;",
                "F": "&#119865;",
                "G": "&#119866;",
                "H": "&#119867;",
                "I": "&#119868;",
                "J": "&#119869;",
                "K": "&#119870;",
                "L": "&#119871;",
                "M": "&#119872;",
                "N": "&#119873;",
                "O": "&#119874;",
                "P": "&#119875;",
                "Q": "&#119876;",
                "R": "&#119877;",
                "S": "&#119878;",
                "T": "&#119879;",
                "U": "&#119880;",
                "V": "&#119881;",
                "W": "&#119882;",
                "X": "&#119883;",
                "Y": "&#119884;",
                "Z": "&#119885;",
                "a": "&#119886;",
                "b": "&#119887;",
                "c": "&#119888;",
                "d": "&#119889;",
                "e": "&#119890;",
                "f": "&#119891;",
                "g": "&#119892;",
                # U+1D455 is unassigned: the italic small h is U+210E.
                "h": "&#8462;",
                "i": "&#119894;",
                "j": "&#119895;",
                "k": "&#119896;",
                "l": "&#119897;",
                "m": "&#119898;",
                "n": "&#119899;",
                "o": "&#119900;",
                "p": "&#119901;",
                "q": "&#119902;",
                "r": "&#119903;",
                "s": "&#119904;",
                "t": "&#119905;",
                "u": "&#119906;",
                "v": "&#119907;",
                "w": "&#119908;",
                "x": "&#119909;",
                "y": "&#119910;",
                "z": "&#119911;",
            }
        )

        self.lookup_iso8879 = {
            "&Agr;": "&Alpha;",
            "&Bgr;": "&Beta;",
            "&Ggr;": "&Gamma;",
            "&Dgr;": "&Delta;",
            "&Egr;": "&Epsilon;",
            "&Zgr;": "&Zeta;",
            "&EEgr;": "&Eta;",
            "&THgr;": "&Theta;",
            "&Igr;": "&Iota;",
            "&Kgr;": "&Kappa;",
            "&Lgr;": "&Lambda;",
            "&Mgr;": "&Mu;",
            "&Ngr;": "&Nu;",
            "&Xgr;": "&Xi;",
            "&Ogr;": "&Omicron;",
            "&Pgr;": "&Pi;",
            "&Rgr;": "&Rho;",
            "&Sgr;": "&Sigma;",
            "&Tgr;": "&Tau;",
            "&Ugr;": "&Upsilon;",
            "&PHgr;": "&Phi;",
            "&KHgr;": "&Chi;",
            "&PSgr;": "&Psi;",
            "&OHgr;": "&Omega;",
            "&agr;": "&alpha;",
            "&bgr;": "&beta;",
            "&ggr;": "&gamma;",
            "&dgr;": "&delta;",
            "&egr;": "&epsilon;",
            "&zgr;": "&zeta;",
            "&eegr;": "&eta;",
            "&thgr;": "&theta;",
            "&igr;": "&iota;",
            "&kgr;": "&kappa;",
            "&lgr;": "&lambda;",
            "&mgr;": "&mu;",
            "&ngr;": "&nu;",
            "&xgr;": "&xi;",
            "&ogr;": "&omicron;",
            "&pgr;": "&pi;",
            "&rgr;": "&rho;",
            "&sgr;": "&sigma;",
            "&sfgr;": "&sigmaf;",
            "&tgr;": "&tau;",
            "&ugr;": "&upsilon;",
            "&phgr;": "&phi;",
            "&khgr;": "&chi;",
            "&psgr;": "&psi;",
            "&ohgr;": "&omega;",
        }

    def get_superscript(self, text: str) -> str:
        """Get a text in superscript as HTML entities.

        Args:
            text: The text to transform.

        Returns:
            The text in superscript as HTML entities.
        """
        return text.translate(self.superscript)

    def get_subscript(self, text: str) -> str:
        """Get a text in subscript as HTML entities.

        Args:
            The text to transform.

        Returns:
            The text in subscript as HTML entities.
        """
        return text.translate(self.subscript)

    def get_math_italic(self, text: str) -> str:
        """Get a text in italic as HTML entities.

        Args:
            The text to transform.

        Returns:
            The text in italics as HTML entities.
        """
        return text.translate(self.mathematical_italic)

    def get_greek_from_iso8879(self, text: str) -> str:
        """Get an HTML entity of a greek letter in ISO 8879.

        Args:
            The text to transform, as an ISO 8879 entity.

        Returns:
            The HTML entity representing a greek letter. If the input text is not
              supported, the original text is returned.
        """
        return self.lookup_iso8879.get(text, text)
