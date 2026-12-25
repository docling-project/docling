# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Backend to parse patents of the European Patent Office (EPO).

The backend reads the XML files of the European Publication Server, whose document type is
`ep-patent-document`. It converts the title, abstract, description, claims and cited documents, with
their lists and tables. It leaves out formulas, drawings, search reports and incorrectly filed
parts.

Further information about the files can be found at https://data.epo.org/publication-server.
"""

import html
import logging
from collections import Counter
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Final

from docling_core.types.doc import (
    DocItem,
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
    TableCell,
    TableData,
)
from typing_extensions import override

from docling.backend.abstract_backend import DeclarativeDocumentBackend
from docling.backend.utils.table_spans import MAX_COLSPAN, clamp_span
from docling.backend.xml.uspto_backend import HtmlEntity
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.exceptions import DocumentLoadError

_INSTALL_HINT = (
    "The 'lxml' package is required to process EPO patent files. "
    "Install it with `pip install 'docling-slim[format-xml-epo]'`."
)

try:
    from lxml import etree

    _LXML_AVAILABLE = True
except ImportError as e:
    _LXML_AVAILABLE = False
    _LXML_IMPORT_ERROR = e

_log = logging.getLogger(__name__)

ROOT_ELEMENT: Final[str] = "ep-patent-document"


class PatentEpoDocumentBackend(DeclarativeDocumentBackend):
    """Backend for the patents of the European Patent Office."""

    HEADING_LEVEL: Final[int] = 2
    NAMES: Final[dict[str, str]] = {
        "abstract": "ABSTRACT",
        "claims": "CLAIMS",
        "amended-claims": "AMENDED CLAIMS",
    }
    BLOCKS: Final[frozenset[str]] = frozenset({"ul", "ol", "dl", "table"})
    IMAGES: Final[frozenset[str]] = frozenset({"maths", "chemistry", "img"})
    SPACED: Final[frozenset[str]] = frozenset(
        {"br", "claim-text", "li", "dt", "dd", "entry"}
    )
    CITATIONS: Final[frozenset[str]] = frozenset(
        {"article", "book", "online", "document-id"}
    )

    @override
    def __init__(self, in_doc: InputDocument, path_or_stream: BytesIO | Path) -> None:
        if not _LXML_AVAILABLE:
            raise ImportError(_INSTALL_HINT) from _LXML_IMPORT_ERROR
        super().__init__(in_doc, path_or_stream)

        self.root: etree._Element | None = None
        self.symbols = HtmlEntity()
        try:
            if isinstance(self.path_or_stream, BytesIO):
                self.path_or_stream.seek(0)
            parser = etree.XMLParser(
                load_dtd=False,
                no_network=True,
                resolve_entities=False,
                remove_comments=True,
                remove_pis=True,
            )
            root = etree.parse(self.path_or_stream, parser).getroot()
        except Exception as exc:
            raise DocumentLoadError(
                f"Could not initialize EPO backend for file with hash {self.document_hash}."
            ) from exc
        if root.tag == ROOT_ELEMENT:
            self.root = root
        self.sections = Counter(section.tag for section in root)

    @override
    def is_valid(self) -> bool:
        return self.root is not None

    @classmethod
    @override
    def supports_pagination(cls) -> bool:
        return False

    @classmethod
    @override
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.XML_EPO}

    @override
    def convert(self) -> DoclingDocument:
        if self.root is None:
            raise RuntimeError(
                f"Cannot convert doc (hash={self.document_hash}, "
                f"name={self.file.name}) because the backend failed to init."
            )
        doc = DoclingDocument(
            name=self.file.name or "file",
            origin=DocumentOrigin(
                mimetype="application/xml",
                binary_hash=self.document_hash,
                filename=self.file.name or "file",
            ),
        )
        title = self._title(self.root)
        parent = doc.add_title(text=title) if title else None
        for section in self.root:
            if section.tag in self.NAMES:
                if self._text(section):
                    heading = doc.add_heading(
                        self._heading(section), level=self.HEADING_LEVEL, parent=parent
                    )
                    if states := section.get("claim-type"):
                        doc.add_text(
                            label=DocItemLabel.TEXT, text=states, parent=heading
                        )
                    self._add_blocks(doc, section, heading, parent)
            elif section.tag in ("description", "ep-reference-list"):
                self._add_blocks(doc, section, parent, parent)
        return doc

    def _title(self, root: "etree._Element") -> str:
        """Return the title in the language of the document, or the first title."""
        titles: dict[str, str] = {}
        language = ""
        for element in root.iterfind(".//B540/*"):
            if element.tag == "B541":
                language = self._text(element)
            elif element.tag == "B542":
                titles.setdefault(language, self._text(element))
        return titles.get(root.get("lang", ""), next(iter(titles.values()), ""))

    def _heading(self, section: "etree._Element") -> str:
        """Return the heading of a section, with its language when the document has several."""
        name = self.NAMES[section.tag]
        language = section.get("lang")
        if language and self.sections[section.tag] > 1:
            return f"{name} ({language.upper()})"
        return name

    def _add_blocks(
        self,
        doc: DoclingDocument,
        element: "etree._Element",
        parent: DocItem | None,
        heading_parent: DocItem | None,
    ) -> None:
        """Add the headings, paragraphs, claims, lists and tables of an element in order."""
        for child in element:
            if child.tag == "heading":
                if text := self._text(child):
                    parent = doc.add_heading(
                        text, level=self.HEADING_LEVEL, parent=heading_parent
                    )
            elif child.tag == "p":
                self._add_paragraph(doc, child, parent)
            elif child.tag == "claim":
                if text := self._text(child):
                    if number := child.get("num", "").lstrip("0"):
                        text = f"{number}. {text}"
                    doc.add_text(label=DocItemLabel.TEXT, text=text, parent=parent)
            elif child.tag in self.BLOCKS:
                self._add_block(doc, child, parent)
            else:
                self._add_blocks(doc, child, parent, heading_parent)

    def _add_paragraph(
        self, doc: DoclingDocument, element: "etree._Element", parent: DocItem | None
    ) -> None:
        """Add a paragraph, split at the lists and tables inside it."""
        for part in self._parts(element):
            if isinstance(part, str):
                if text := " ".join(part.split()):
                    doc.add_text(label=DocItemLabel.TEXT, text=text, parent=parent)
            else:
                self._add_block(doc, part, parent)

    def _add_block(
        self, doc: DoclingDocument, element: "etree._Element", parent: DocItem | None
    ) -> None:
        """Add a list or a table."""
        if element.tag == "table":
            self._add_table(doc, element, parent)
        else:
            self._add_list(doc, element, parent)

    def _add_list(
        self, doc: DoclingDocument, element: "etree._Element", parent: DocItem | None
    ) -> None:
        group = doc.add_list_group(parent=parent)
        if element.tag == "dl":
            for text in self._definitions(element):
                doc.add_list_item(text, parent=group)
            return
        for child in element.iterfind("li"):
            first, *parts = self._parts(child)
            text = " ".join(first.split())
            if not text and not parts:
                continue
            item = doc.add_list_item(text, parent=group)
            for part in parts:
                if not isinstance(part, str):
                    self._add_block(doc, part, item)
                elif text := " ".join(part.split()):
                    doc.add_text(label=DocItemLabel.TEXT, text=text, parent=item)

    def _definitions(self, element: "etree._Element") -> Iterator[str]:
        """Yield each term of a definition list with its definition."""
        term = ""
        for child in element.iterchildren("dt", "dd"):
            text = self._text(child)
            if child.tag == "dd":
                text, term = f"{term} {text}".strip(), ""
            else:
                text, term = term, text
            if text:
                yield text
        if term:
            yield term

    def _add_table(
        self, doc: DoclingDocument, element: "etree._Element", parent: DocItem | None
    ) -> None:
        """Add a table of the OASIS Exchange Table Model, with one grid for its column groups."""
        cells: list[TableCell] = []
        num_rows = 0
        try:
            for group in element.iterfind("tgroup"):
                columns = {
                    name: index
                    for index, column in enumerate(group.iterfind("colspec"))
                    if (name := column.get("colname")) and index < MAX_COLSPAN
                }
                for section in group.iterchildren("thead", "tbody"):
                    rows = section.findall("row")
                    cells.extend(self._cells(rows, columns, num_rows, section.tag))
                    num_rows += len(rows)
            if not cells:
                return
            data = TableData(
                num_rows=num_rows,
                num_cols=max(cell.end_col_offset_idx for cell in cells),
                table_cells=cells,
            )
        except ValueError as exc:
            _log.warning(f"Skipping a table in {self.file!s}: {exc}")
            return
        title = element.find("title")
        text = "" if title is None else self._text(title)
        caption = (
            doc.add_text(label=DocItemLabel.CAPTION, text=text, parent=parent)
            if text
            else None
        )
        doc.add_table(data=data, caption=caption, parent=parent)

    def _cells(
        self,
        rows: list["etree._Element"],
        columns: dict[str, int],
        first_row: int,
        section: str,
    ) -> Iterator[TableCell]:
        """Yield the cells of a table section, placed by column name and row span."""
        covered: dict[int, int] = {}
        for index, row in enumerate(rows):
            column = 0
            for entry in row.iterfind("entry"):
                while column < MAX_COLSPAN and covered.get(column, 0) > index:
                    column += 1
                if column == MAX_COLSPAN:
                    raise ValueError(f"more than {MAX_COLSPAN} columns")
                start = columns.get(
                    entry.get("namest") or entry.get("colname", ""), column
                )
                start = max(start, column)
                end = max(columns.get(entry.get("nameend", ""), start), start) + 1
                more_rows = entry.get("morerows", "")
                row_span = clamp_span(
                    int(more_rows[:6]) + 1 if more_rows.isdecimal() else 1,
                    len(rows) - index,
                )
                for position in range(start, end):
                    covered[position] = index + row_span
                yield TableCell(
                    text=self._text(entry),
                    row_span=row_span,
                    col_span=end - start,
                    start_row_offset_idx=first_row + index,
                    end_row_offset_idx=first_row + index + row_span,
                    start_col_offset_idx=start,
                    end_col_offset_idx=end,
                    column_header=section == "thead",
                )
                column = end

    def _parts(self, element: "etree._Element") -> Iterator["str | etree._Element"]:
        """Yield the text of an element, cut at each list and table, and these elements."""
        text = [element.text or ""]
        for child in element:
            if child.tag in self.BLOCKS:
                yield "".join(text)
                yield child
                text = []
            elif child.tag in ("sup", "sub"):
                text.append(self._style(child, "".join(child.itertext())))
            elif child.tag in self.CITATIONS:
                text.append(" ".join(child.itertext()))
            elif child.tag not in self.IMAGES:
                for part in self._parts(child):
                    if isinstance(part, str):
                        text.append(self._style(child, part))
                    else:
                        yield "".join(text)
                        yield part
                        text = []
            text.append(child.tail or "")
        yield "".join(text)

    def _style(self, element: "etree._Element", text: str) -> str:
        """Return the text of an inline element, with the spaces that its tag stands for."""
        if element.tag == "sup":
            return html.unescape(self.symbols.get_superscript(text))
        if element.tag == "sub":
            return html.unescape(self.symbols.get_subscript(text))
        if element.tag in self.SPACED:
            return f" {text} "
        if element.tag == "crossref":
            previous = element.getprevious()
            return text if previous is None or previous.tail else f" {text}"
        return text

    def _text(self, element: "etree._Element") -> str:
        """Return the text of an element on one line, with that of its lists and tables."""
        parts = (
            part if isinstance(part, str) else self._text(part)
            for part in self._parts(element)
        )
        return " ".join(" ".join(parts).split())
