# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Shared base classes, import guards, and core helpers for OpenDocument backends."""

from __future__ import annotations

import functools
import logging
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from docling_core.types.doc import (
    ContentLayer,
    DocItem,
    DocItemLabel,
    DoclingDocument,
    FineRef,
    Formatting,
    GroupLabel,
    NodeItem,
)
from pydantic import AnyUrl, ValidationError
from typing_extensions import override

from docling.backend.abstract_backend import DeclarativeDocumentBackend
from docling.backend.utils.image_resource_loader import ImageResourceLoader
from docling.backend.utils.media import load_linked_media
from docling.datamodel.backend_options import OdsBackendOptions
from docling.datamodel.document import InputDocument

_ODFDO_AVAILABLE: bool = False
_ODFDO_IMPORT_ERROR: ImportError | None = None
if TYPE_CHECKING:
    from odfdo import (
        Document as OdfDocument,
        DrawPage,
        Element,
        Frame,
        Header,
        List as OdfList,
        ListItem,
        Paragraph,
        Section,
        Table as OdfTable,
    )
else:
    try:  # pragma: no cover - import-time guard
        from odfdo import (
            Document as OdfDocument,
            DrawPage,
            Element,
            Frame,
            Header,
            List as OdfList,
            ListItem,
            Paragraph,
            Section,
            Table as OdfTable,
        )

        _ODFDO_AVAILABLE = True
    except ImportError as e:  # pragma: no cover - import-time guard
        _ODFDO_IMPORT_ERROR = e
        OdfDocument = Any
        DrawPage = Any
        Element = Any
        Frame = Any
        Header = Any
        OdfList = Any
        ListItem = Any
        Paragraph = Any
        Section = Any
        OdfTable = Any

_log = logging.getLogger(__name__)

_INSTALL_HINT = (
    "The 'odfdo' package is required to process OpenDocument files. "
    "Install it with `pip install 'docling-slim[format-opendocument]'`."
)


class _OdfComments:
    """ODT comment threads, keyed by the paragraph or heading that holds them."""

    def __init__(self, threads: list[tuple[Element | None, list[str]]]) -> None:
        # Keyed by the lxml element: odfdo builds a new wrapper on every access.
        self._threads: dict[Any, list[tuple[int, list[str]]]] = {}
        for index, (anchor, thread) in enumerate(threads, start=1):
            key = None if anchor is None else anchor._xml_element
            self._threads.setdefault(key, []).append((index, thread))

    def attach(
        self, doc: DoclingDocument, item: NodeItem | None, blocks: list[Element]
    ) -> None:
        """Add the threads of these paragraphs as children of the item."""
        for block in blocks:
            for index, thread in self._threads.pop(block._xml_element, []):
                self._add_group(doc, item, index, thread)

    def attach_rest(self, doc: DoclingDocument) -> None:
        """Add the threads whose paragraph made no item to the root."""
        rest = sorted(t for threads in self._threads.values() for t in threads)
        self._threads.clear()
        for index, thread in rest:
            self._add_group(doc, None, index, thread)

    @staticmethod
    def _add_group(
        doc: DoclingDocument, item: NodeItem | None, index: int, thread: list[str]
    ) -> None:
        group = doc.add_group(
            label=GroupLabel.COMMENT_SECTION,
            name=f"comment-{index}",
            parent=item,
            content_layer=ContentLayer.NOTES,
        )
        for comment in thread:
            doc.add_comment(text=comment, parent=group)
        # As in the DOCX backend. An InlineGroup has no comments field.
        if isinstance(item, DocItem):
            item.comments.append(FineRef(cref=group.self_ref))


@dataclass
class _OdfListState:
    group: NodeItem
    last_item: NodeItem | None
    enumerated: bool
    counter: int


@dataclass
class _OdfTextRun:
    text: str
    formatting: Formatting | None = None
    hyperlink: AnyUrl | Path | None = None


_ODF_HREF_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


def _odf_hyperlink_from_href(href: str | None) -> AnyUrl | Path | None:
    if href is None:
        return None
    href = href.strip()
    if not href:
        return None
    try:
        return AnyUrl(href)
    except ValidationError:
        if _ODF_HREF_SCHEME_RE.match(href):
            # Looks like an attempted absolute URL (has a scheme) that failed
            # to parse, e.g. a malformed host. Don't guess by treating it as
            # a filesystem path.
            return None
        return Path(href)


def _load_odf_document(
    path_or_stream: BytesIO | Path, document_hash: str
) -> OdfDocument:
    """Load an ODF document from a path or in-memory stream."""
    try:
        if isinstance(path_or_stream, BytesIO):
            return OdfDocument(path_or_stream)
        return OdfDocument(str(path_or_stream))
    except Exception as e:
        raise RuntimeError(
            f"OpenDocument backend could not load document with hash {document_hash}"
        ) from e


# Style families looked up by the backends, with the tag odfdo matches for each.
_ODF_INDEXED_STYLE_TAGS = {
    "drawing-page": "style:style",
    "list": "text:list-style",
    "paragraph": "style:style",
    "text": "style:style",
}


class _OdfAutomaticStyleIndex:
    """Look up named styles of ``content.xml`` in a dict.

    ``OdfDocument.get_style()`` scans every style in the container for each new
    name, which is quadratic for documents with thousands of automatic styles
    (common in files exported from Word). The index returns what odfdo would:
    the first style in document order with that family and name. Anything it
    does not hold goes to odfdo.
    """

    def __init__(self, odf_obj: OdfDocument) -> None:
        self._odf_get_style = odf_obj.get_style
        self._content = odf_obj.content
        self._styles: dict[tuple[str, str], Any] | None = None

    def _build(self) -> dict[tuple[str, str], Any]:
        styles: dict[tuple[str, str], Any] = {}
        for query in ("//office:font-face-decls", "//office:automatic-styles"):
            container = self._content.get_element(query)
            if container is None:
                continue
            for style in container.children:
                name = style.attributes.get("style:name")
                if not name:
                    continue
                if style.tag == "text:list-style":
                    family = "list"
                else:
                    family = style.attributes.get("style:family", "")
                if _ODF_INDEXED_STYLE_TAGS.get(family) == style.tag:
                    styles.setdefault((family, name), style)
        return styles

    def get_style(
        self,
        family: str,
        name_or_element: Any = None,
        display_name: str | None = None,
    ) -> Any:
        if (
            family in _ODF_INDEXED_STYLE_TAGS
            and isinstance(name_or_element, str)
            and name_or_element
            and display_name is None
        ):
            if self._styles is None:
                self._styles = self._build()
            style = self._styles.get((family, name_or_element))
            if style is not None:
                return style
        return self._odf_get_style(family, name_or_element, display_name)


class _OdfBaseBackend(DeclarativeDocumentBackend):
    """Shared loading / validation logic for ODT, ODS and ODP backends."""

    _odf_type: str = ""  # "text", "spreadsheet" or "presentation"

    @override
    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: BytesIO | Path,
        options: OdsBackendOptions | None = None,
    ) -> None:
        if not _ODFDO_AVAILABLE:
            raise ImportError(_INSTALL_HINT) from _ODFDO_IMPORT_ERROR
        super().__init__(in_doc, path_or_stream, options)
        self.path_or_stream: BytesIO | Path = path_or_stream
        self.page_range = in_doc.limits.page_range
        self.valid: bool = False
        self.odf_obj: OdfDocument = _load_odf_document(
            path_or_stream, self.document_hash
        )
        # get_style() runs an XPath query over the whole document and is called for
        # every paragraph and text run; styles do not change during conversion.
        self.odf_obj.get_style = functools.cache(  # type: ignore[method-assign]
            _OdfAutomaticStyleIndex(self.odf_obj).get_style
        )
        # On each miss, get_style() finds the style containers again with
        # "//office:..." queries that walk the whole part, body included.
        for part in (self.odf_obj.content, self.odf_obj.styles):
            part.get_element = functools.cache(part.get_element)  # type: ignore[method-assign]
        if self._odf_type and self.odf_obj.get_type() != self._odf_type:
            raise RuntimeError(
                f"Expected an OpenDocument {self._odf_type!r} but got "
                f"{self.odf_obj.get_type()!r}"
            )
        self.valid = True
        self._image_loader = ImageResourceLoader(
            enable_local_fetch=self.options.enable_local_fetch,
            enable_remote_fetch=self.options.enable_remote_fetch,
        )

    @override
    def is_valid(self) -> bool:
        return self.valid

    @override
    def unload(self):
        if isinstance(self.path_or_stream, BytesIO):
            self.path_or_stream.close()
        self.path_or_stream = None

    def _add_footnotes(self, doc: DoclingDocument, comments: _OdfComments) -> None:
        """Add footnote/endnote body text to the furniture layer.

        ``_odf_text_runs`` skips ``text:note`` entirely wherever it's referenced
        inline (see its own docstring), since splicing an arbitrary-length note
        body into the middle of the citing sentence would corrupt the reading
        order rather than just losing content. This recovers the body text
        separately: each note becomes its own ``FOOTNOTE`` item in the furniture
        layer, the same layer headers/footers use in the Word/iWork backends -
        available to callers, out of the reading order by default.
        """
        for note in self.odf_obj.body.get_elements("descendant::text:note"):
            bodies = note.get_elements("text:note-body")
            if not bodies:
                continue
            text = bodies[0].text_content.strip()
            if not text:
                continue
            item = doc.add_text(
                label=DocItemLabel.FOOTNOTE,
                text=text,
                content_layer=ContentLayer.FURNITURE,
            )
            comments.attach(
                doc,
                item,
                bodies[0].get_elements("descendant::text:p | descendant::text:h"),
            )


# The rows that odfdo expands when it traverses a table (``odfdo.table._XP_ROW``).
_ODF_TABLE_ROWS_XPATH = (
    "table:table-row|table:table-rows/table:table-row|"
    "table:table-header-rows/table:table-row|"
    "table:table-row-group/child::table:table-row"
)
_ODF_ROW_CELLS_XPATH = "table:table-cell|table:covered-table-cell"
_ODF_ROWS_REPEATED = "table:number-rows-repeated"
_ODF_COLUMNS_REPEATED = "table:number-columns-repeated"


class _OdfRepeatBudget:
    """Limit the cells that repeated rows and cells add to a spreadsheet.

    odfdo expands ``table:number-rows-repeated`` and
    ``table:number-columns-repeated`` each time it traverses a sheet, and the
    backend traverses each sheet several times. A small file can declare
    millions of copies. The copies of all sheets share one budget. A repetition
    that does not fit is reduced to the copies that fit, and to one copy when the
    budget is spent. The cells written in the file are always kept.
    """

    def __init__(self, cells: int) -> None:
        self._remaining = cells

    def fit(self, table: OdfTable) -> int:
        """Reduce the repetitions of a sheet to the remaining budget.

        The attributes change in the XML tree only. The caller must refresh the
        odfdo caches of the table when cells were removed.

        Returns:
            The number of declared cells that were removed.
        """
        removed = 0
        for row in table.get_elements(_ODF_TABLE_ROWS_XPATH):
            width = 0
            for cell in row.get_elements(_ODF_ROW_CELLS_XPATH):
                declared, kept = self._fit_repeat(cell, _ODF_COLUMNS_REPEATED, cost=1)
                removed += declared - kept
                width += kept
            # A row without cells still costs one step of each traversal.
            declared, kept = self._fit_repeat(
                row, _ODF_ROWS_REPEATED, cost=max(width, 1)
            )
            removed += (declared - kept) * width
        return removed

    def _fit_repeat(
        self, element: Element, attribute: str, cost: int
    ) -> tuple[int, int]:
        """Fit the copies of one row or cell into the budget.

        Args:
            element: The ``table:table-row`` or ``table:table-cell`` element.
            attribute: The repetition attribute of the element.
            cost: The cells that each added copy creates.

        Returns:
            The declared and the kept number of copies.
        """
        value = element.get_attribute(attribute)
        if not isinstance(value, str):
            return (1, 1)
        # odfdo yields no copy for a count below one.
        declared = max(int(value), 0)
        if declared <= 1:
            return (declared, declared)
        kept = 1 + min(declared - 1, self._remaining // cost)
        self._remaining -= (kept - 1) * cost
        if kept < declared:
            if kept == 1:
                element.del_attribute(attribute)
            else:
                element.set_attribute(attribute, str(kept))
        return (declared, kept)


def _odf_span(attrs: dict[str, str], key: str) -> int:
    """Read a ``table:number-*-spanned`` attribute as a span of at least 1."""
    try:
        return max(int(attrs.get(key) or 1), 1)
    except ValueError:
        return 1
