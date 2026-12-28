# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Backends to parse OpenDocument formats (ODT, ODS, ODP).

The backends leverage the ``odfdo`` library (https://github.com/jdum/odfdo) to
read the underlying XML structure and translate it into a :class:`DoclingDocument`.

The conventions used here mirror the corresponding Microsoft Office backends
(:mod:`docling.backend.msword_backend`, :mod:`docling.backend.mspowerpoint_backend`,
:mod:`docling.backend.msexcel_backend`).

Known gaps to improve:
- rich text styling is not preserved yet;
- ODP table extraction and ordered-list markers are incomplete;
- ODS conversion focuses on cell/table content rather than spreadsheet rendering
  fidelity.
"""

from __future__ import annotations

import functools
import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Final, cast

from docling_core.types.doc import (
    BoundingBox,
    ContentLayer,
    CoordOrigin,
    DocItem,
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
    FineRef,
    Formatting,
    GroupLabel,
    ImageRef,
    NodeItem,
    PictureClassificationLabel,
    PictureClassificationMetaField,
    PictureClassificationPrediction,
    PictureItem,
    PictureMeta,
    ProvenanceItem,
    RichTableCell,
    Script,
    Size,
    TableCell,
    TableData,
    TableItem,
    TabularChartMetaField,
)
from PIL import Image as PILImage
from pydantic import AnyUrl, ValidationError
from typing_extensions import override

from docling.backend.abstract_backend import (
    DeclarativeDocumentBackend,
    PaginatedDocumentBackend,
)
from docling.backend.utils.image import normalize_image_for_png
from docling.backend.utils.image_resource_loader import ImageResourceLoader
from docling.backend.utils.media import load_linked_media, media_kind, media_ref
from docling.datamodel.backend_options import OdsBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.utils._inline_runs import trim_run_edges
from docling.utils.image_utils import open_image

_ODFDO_AVAILABLE: bool = False
_ODFDO_IMPORT_ERROR: ImportError | None = None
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

_log = logging.getLogger(__name__)

_INSTALL_HINT = (
    "The 'odfdo' package is required to process OpenDocument files. "
    "Install it with `pip install 'docling-slim[format-opendocument]'`."
)

_ODF_CHART_CLASS_TO_PICTURE_CLASSIFICATION = {
    "chart:bar": PictureClassificationLabel.BAR_CHART,
    "chart:line": PictureClassificationLabel.LINE_CHART,
    "chart:circle": PictureClassificationLabel.PIE_CHART,
    "chart:pie": PictureClassificationLabel.PIE_CHART,
    "chart:scatter": PictureClassificationLabel.SCATTER_PLOT,
}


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

# Shapes of a notes page that show the slide or a field, not the speaker notes:
# the slide thumbnail, and the slide number, date, header and footer fields.
_ODP_NOTES_PAGE_FIELD_CLASSES = frozenset(
    {"page", "page-number", "date-time", "header", "footer"}
)

_ODF_LENGTH_TO_PT: Final[dict[str, float]] = {
    "pt": 1.0,
    "in": 72.0,
    "cm": 72.0 / 2.54,
    "mm": 72.0 / 25.4,
    "pc": 12.0,
    "px": 72.0 / 96.0,
}
_ODF_LENGTH_RE: Final = re.compile(
    r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*([a-zA-Z]+)?\s*$"
)
# Bound untrusted document dimensions so malformed or extreme values cannot
# produce non-finite or unbounded coordinates.
_MAX_ODF_LENGTH_PT: Final[float] = 1_000_000.0


def _parse_odf_length_pt(raw: Any) -> float | None:
    """Parse an ODF/SVG length string into bounded points, or return None."""
    if not isinstance(raw, str):
        return None
    match = _ODF_LENGTH_RE.match(raw)
    if match is None:
        return None
    value = float(match.group(1))
    if not math.isfinite(value):
        return None
    unit = (match.group(2) or "").lower()
    if not unit:
        return 0.0 if value == 0.0 else None
    factor = _ODF_LENGTH_TO_PT.get(unit)
    if factor is None:
        return None
    result = value * factor
    if not math.isfinite(result) or abs(result) > _MAX_ODF_LENGTH_PT:
        return None
    return result


def _odf_slide_bbox(slide_size: Size) -> BoundingBox:
    """Return a TOPLEFT bounding box covering the whole slide."""
    return BoundingBox(
        l=0.0,
        t=0.0,
        r=slide_size.width,
        b=slide_size.height,
        coord_origin=CoordOrigin.TOPLEFT,
    )


def _odf_shape_bbox(element: Any, slide_size: Size) -> BoundingBox:
    """Return a shape's TOPLEFT bounding box in points, or the whole slide."""
    attrs = getattr(element, "attributes", {})
    left = _parse_odf_length_pt(attrs.get("svg:x"))
    top = _parse_odf_length_pt(attrs.get("svg:y"))
    width = _parse_odf_length_pt(attrs.get("svg:width"))
    height = _parse_odf_length_pt(attrs.get("svg:height"))
    if (
        left is None
        or top is None
        or width is None
        or height is None
        or width < 0.0
        or height < 0.0
    ):
        return _odf_slide_bbox(slide_size)
    return BoundingBox(
        l=left,
        t=top,
        r=left + width,
        b=top + height,
        coord_origin=CoordOrigin.TOPLEFT,
    )


def _odf_prov_factory(
    page_no: int, bbox: BoundingBox
) -> Callable[[str], ProvenanceItem]:
    """Return a builder that stamps items with ``page_no`` and a copy of ``bbox``."""

    def make_prov(text: str = "") -> ProvenanceItem:
        return ProvenanceItem(
            page_no=page_no,
            charspan=(0, len(text)),
            bbox=bbox.model_copy(),
        )

    return make_prov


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


def _find_true_data_bounds(table: OdfTable) -> tuple[int, int, int, int]:
    """Find the true data boundaries (min/max rows and columns) in an ODS table.

    This function scans all cells to find the smallest rectangular region that contains
    all non-empty cells or merged cell ranges, similar to the Excel backend approach.

    Args:
        table: The ODF table to analyze.

    Returns:
        A tuple (min_row, max_row, min_col, max_col) representing the 0-based indices
        of the data region. If the table is empty, returns (0, 0, 0, 0).
    """
    min_row, min_col = None, None
    max_row, max_col = 0, 0
    # Extent of the rows and cells actually present in the table, used to keep
    # merged ranges from reaching past the table.
    last_row, last_col = 0, 0
    span_max_row, span_max_col = 0, 0

    # Scan all rows and cells to find non-empty cells
    for row_idx, row in enumerate(table.traverse()):
        last_row = row_idx
        for col_idx, cell in enumerate(row.traverse()):
            last_col = max(last_col, col_idx)
            # Check if cell has content (value or is part of a span)
            if _odf_cell_has_content(cell) or cell.tag == "table:covered-table-cell":
                if min_row is None:
                    min_row = row_idx
                if min_col is None or col_idx < min_col:
                    min_col = col_idx
                max_row = max(max_row, row_idx)
                max_col = max(max_col, col_idx)

            # Also check for cells with spans (they define data regions)
            if cell.tag != "table:covered-table-cell":
                attrs = cell.attributes
                row_span = _odf_span(attrs, "table:number-rows-spanned")
                col_span = _odf_span(attrs, "table:number-columns-spanned")
                if row_span > 1 or col_span > 1:
                    if min_row is None:
                        min_row = row_idx
                    if min_col is None or col_idx < min_col:
                        min_col = col_idx
                    span_max_row = max(span_max_row, row_idx + row_span - 1)
                    span_max_col = max(span_max_col, col_idx + col_span - 1)

    # If no data found, return empty bounds
    if min_row is None or min_col is None:
        return (0, 0, 0, 0)

    max_row = max(max_row, min(span_max_row, last_row))
    max_col = max(max_col, min(span_max_col, last_col))
    return (min_row, max_row, min_col, max_col)


def _odf_span(attrs: dict[str, str], key: str) -> int:
    """Read a ``table:number-*-spanned`` attribute as a span of at least 1."""
    try:
        return max(int(attrs.get(key) or 1), 1)
    except ValueError:
        return 1


def _clean_odf_text_lines(text: str) -> list[str]:
    return [line for line in (line.strip() for line in text.splitlines()) if line]


def _odf_text_without_notes(element: Any) -> str:
    """Return the recursive text of an element without its footnotes and endnotes.

    odfdo reads a ``text:note`` as its citation and body. The body is added as
    its own footnote item (see ``_OdfBaseBackend._add_footnotes``), and the text
    runs of a paragraph skip the note, so it is left out here too.
    """
    if element.get_element("descendant::text:note") is None:
        return element.text_recursive
    clone = element.clone
    for note in clone.get_elements("descendant::text:note"):
        Element.delete(note)
    return clone.text_recursive


def _formatting_or_none(formatting: Formatting) -> Formatting | None:
    return None if formatting == Formatting() else formatting


def _copy_formatting(formatting: Formatting | None) -> Formatting:
    if formatting is None:
        return Formatting()
    return formatting.model_copy()


def _is_bold_weight(value: str) -> bool:
    if value == "bold":
        return True
    if value in {"normal", ""}:
        return False
    try:
        return int(value) >= 600
    except ValueError:
        return False


def _formatting_from_odf_text_style(
    odf_obj: OdfDocument | None,
    style_name: str | None,
    base_formatting: Formatting | None = None,
) -> Formatting | None:
    formatting = _copy_formatting(base_formatting)
    if odf_obj is None or style_name is None:
        return _formatting_or_none(formatting)

    style = odf_obj.get_style("text", style_name)
    if style is None:
        return _formatting_or_none(formatting)

    props = style.get_properties() or {}
    font_weight = next(
        (
            props[name]
            for name in (
                "fo:font-weight",
                "style:font-weight-asian",
                "style:font-weight-complex",
            )
            if name in props
        ),
        None,
    )
    if font_weight is not None:
        formatting.bold = _is_bold_weight(font_weight)

    font_style = next(
        (
            props[name]
            for name in (
                "fo:font-style",
                "style:font-style-asian",
                "style:font-style-complex",
            )
            if name in props
        ),
        None,
    )
    if font_style is not None:
        formatting.italic = font_style in {"italic", "oblique"}

    underline_style = props.get("style:text-underline-style")
    if underline_style is not None:
        formatting.underline = underline_style != "none"

    line_through = props.get("style:text-line-through-style") or props.get(
        "style:text-line-through-type"
    )
    if line_through is not None:
        formatting.strikethrough = line_through != "none"

    text_position = props.get("style:text-position")
    if text_position is not None:
        if text_position.startswith("super"):
            formatting.script = Script.SUPER
        elif text_position.startswith("sub"):
            formatting.script = Script.SUB
        else:
            formatting.script = Script.BASELINE

    return _formatting_or_none(formatting)


# The style family of the text:style-name of the elements that can hide text.
_ODF_TEXT_STYLE_FAMILIES = {
    "text:p": "paragraph",
    "text:h": "paragraph",
    "text:span": "text",
    "text:a": "text",
}


def _odf_hides_text(odf_obj: OdfDocument, element: Any) -> bool:
    """Return True if the style of ``element`` hides its text.

    Writer saves the Hidden font effect as ``text:display="none"`` in the text
    properties of a paragraph or character style. The first style in the
    parent chain that sets it decides.
    """
    family = _ODF_TEXT_STYLE_FAMILIES.get(element.tag)
    style_name = element.attributes.get("text:style-name")
    seen: set[str] = set()
    while family is not None and style_name and style_name not in seen:
        seen.add(style_name)
        style = odf_obj.get_style(family, style_name)
        if style is None:
            break
        properties = style.get_element("style:text-properties")
        display = (
            None if properties is None else properties.get_attribute("text:display")
        )
        if display is not None:
            return display == "none"
        style_name = style.attributes.get("style:parent-style-name")
    return False


def _odf_text_runs(
    element: Any,
    odf_obj: OdfDocument | None,
    inherited_formatting: Formatting | None = None,
    inherited_hyperlink: AnyUrl | Path | None = None,
) -> list[_OdfTextRun]:
    style_name = element.attributes.get("text:style-name")
    formatting = _formatting_from_odf_text_style(
        odf_obj, style_name, inherited_formatting
    )
    tag = element.tag
    hyperlink = (
        _odf_hyperlink_from_href(element.attributes.get("xlink:href"))
        if tag == "text:a"
        else inherited_hyperlink
    )
    if tag == "text:line-break":
        return [
            _OdfTextRun(
                text=element.text or "\n", formatting=formatting, hyperlink=hyperlink
            )
        ]
    if tag == "text:tab":
        return [_OdfTextRun(text="\t", formatting=formatting, hyperlink=hyperlink)]
    if tag == "text:note":
        # A footnote/endnote's citation marker and body live inside this element,
        # but neither belongs in the citing sentence's own text: the body can be
        # arbitrarily long, and splicing it in here would corrupt the reading
        # order instead of just losing content. The body is recovered separately
        # as its own furniture item; see _OdfBaseBackend._add_footnotes.
        return []

    runs: list[_OdfTextRun] = []
    children = element.children
    text = element.text
    if text:
        runs.append(_OdfTextRun(text=text, formatting=formatting, hyperlink=hyperlink))

    for child in children:
        runs.extend(_odf_text_runs(child, odf_obj, formatting, hyperlink))
        if child.tail:
            runs.append(
                _OdfTextRun(text=child.tail, formatting=formatting, hyperlink=hyperlink)
            )

    if not runs and not children:
        inner_text = element.inner_text
        if inner_text:
            runs.append(
                _OdfTextRun(text=inner_text, formatting=formatting, hyperlink=hyperlink)
            )

    return runs


def _normalize_odf_text_runs(runs: list[_OdfTextRun]) -> list[_OdfTextRun]:
    merged_runs: list[_OdfTextRun] = []
    for run in runs:
        if run.text == "":
            continue
        if (
            merged_runs
            and merged_runs[-1].formatting == run.formatting
            and merged_runs[-1].hyperlink == run.hyperlink
        ):
            merged_runs[-1].text += run.text
            continue

        # A hyperlink boundary is not special under the whitespace contract: the
        # boundary space stays in whichever plain run owns it, and the serializer
        # places it outside the link markup. No stripping here.
        merged_runs.append(
            _OdfTextRun(
                text=run.text, formatting=run.formatting, hyperlink=run.hyperlink
            )
        )

    return trim_run_edges(
        merged_runs,
        get_text=lambda run: run.text,
        with_text=lambda run, text: _OdfTextRun(text, run.formatting, run.hyperlink),
    )


def _odf_text_from_runs(runs: list[_OdfTextRun]) -> str:
    runs = _normalize_odf_text_runs(runs)
    return "".join(run.text for run in runs).strip()


def _add_odf_text_runs(
    doc: DoclingDocument,
    runs: list[_OdfTextRun],
    *,
    label: DocItemLabel,
    parent: NodeItem | None,
    content_layer: ContentLayer | None,
    make_prov: Callable[[str], ProvenanceItem] | None = None,
) -> NodeItem | None:
    runs = _normalize_odf_text_runs(runs)
    if not runs:
        return None
    if len(runs) == 1:
        return doc.add_text(
            label=label,
            parent=parent,
            text=runs[0].text,
            prov=make_prov(runs[0].text) if make_prov is not None else None,
            content_layer=content_layer,
            formatting=runs[0].formatting,
            hyperlink=runs[0].hyperlink,
        )

    inline_group = doc.add_inline_group(parent=parent, content_layer=content_layer)
    for run in runs:
        doc.add_text(
            label=label,
            parent=inline_group,
            text=run.text,
            prov=make_prov(run.text) if make_prov is not None else None,
            content_layer=content_layer,
            formatting=run.formatting,
            hyperlink=run.hyperlink,
        )
    return inline_group


def _add_odf_rich_block(
    doc: DoclingDocument,
    runs: list[_OdfTextRun],
    *,
    add_block: Callable[..., NodeItem],
    parent: NodeItem | None,
    content_layer: ContentLayer | None,
    make_prov: Callable[[str], ProvenanceItem] | None = None,
) -> NodeItem | None:
    """Add a heading/title-like block from text runs.

    A single run becomes the block directly. Multiple runs (e.g. a heading
    with a hyperlink or mixed formatting in the middle) become one empty
    block wrapping an InlineGroup of TEXT runs, so the block stays a single
    semantic item instead of fragmenting into several headings/titles.
    """
    runs = _normalize_odf_text_runs(runs)
    if not runs:
        return None
    if len(runs) == 1:
        return add_block(
            text=runs[0].text,
            parent=parent,
            prov=make_prov(runs[0].text) if make_prov is not None else None,
            content_layer=content_layer,
            formatting=runs[0].formatting,
            hyperlink=runs[0].hyperlink,
        )

    block = add_block(
        text="",
        parent=parent,
        prov=make_prov("") if make_prov is not None else None,
        content_layer=content_layer,
    )
    inline_group = doc.add_inline_group(parent=block, content_layer=content_layer)
    for run in runs:
        doc.add_text(
            label=DocItemLabel.TEXT,
            parent=inline_group,
            text=run.text,
            prov=make_prov(run.text) if make_prov is not None else None,
            content_layer=content_layer,
            formatting=run.formatting,
            hyperlink=run.hyperlink,
        )
    return block


def _add_odf_heading(
    doc: DoclingDocument,
    element: Header,
    *,
    parent: NodeItem | None,
    content_layer: ContentLayer | None,
    odf_obj: OdfDocument | None,
    comments: _OdfComments | None = None,
    make_prov: Callable[[str], ProvenanceItem] | None = None,
) -> None:
    level = max(1, element.get_attribute_integer("text:outline-level") or 1)
    if odf_obj is not None and _odf_hides_text(odf_obj, element):
        content_layer = ContentLayer.INVISIBLE
    runs = _odf_text_runs(element, odf_obj)
    item = _add_odf_rich_block(
        doc,
        runs,
        add_block=lambda **kwargs: doc.add_heading(level=level, **kwargs),
        parent=parent,
        content_layer=content_layer,
        make_prov=make_prov,
    )
    if comments is not None:
        comments.attach(doc, item, [element])


def _odf_paragraph_style_names(
    odf_obj: OdfDocument | None, element: Paragraph
) -> set[str]:
    style_names: set[str] = set()
    style_name = element.attributes.get("text:style-name")
    if style_name is not None:
        style_names.add(style_name)

    if odf_obj is None or style_name is None:
        return style_names

    style = odf_obj.get_style("paragraph", style_name)
    if style is None:
        return style_names

    parent_style_name = style.attributes.get("style:parent-style-name")
    if parent_style_name is not None:
        style_names.add(parent_style_name)
    display_name = style.attributes.get("style:display-name")
    if display_name is not None:
        style_names.add(display_name)
    return style_names


def _add_odf_paragraph(
    doc: DoclingDocument,
    element: Paragraph,
    *,
    parent: NodeItem | None,
    content_layer: ContentLayer | None,
    odf_obj: OdfDocument | None,
    image_loader: ImageResourceLoader | None = None,
    comments: _OdfComments | None = None,
) -> None:
    if odf_obj is not None and _odf_hides_text(odf_obj, element):
        # Writer does not show it: keep it, like a hidden section, but out of
        # the default exports.
        content_layer = ContentLayer.INVISIBLE
    chart_count = _add_odf_charts(doc, element, parent, content_layer, odf_obj)
    images = element.get_images()
    image_count = _add_odf_images(
        doc,
        images,
        parent,
        content_layer,
        odf_obj,
        image_loader=image_loader,
        skip_object_replacements=chart_count > 0,
    )
    runs = _odf_text_runs(element, odf_obj)
    text = _odf_text_from_runs(runs)
    if images:
        stripped_text = _strip_odf_image_reference_text(text, images).strip()
        if stripped_text != text:
            runs = [_OdfTextRun(text=stripped_text)] if stripped_text else []
            text = stripped_text
    if image_count > 0 and _odf_text_is_generated_image_references(text, images):
        return
    if chart_count > 0 and ("ObjectReplacements" in text or not text):
        return

    style_names = _odf_paragraph_style_names(odf_obj, element)
    if "Title" in style_names:
        item = _add_odf_rich_block(
            doc,
            runs,
            add_block=lambda **kwargs: doc.add_text(label=DocItemLabel.TITLE, **kwargs),
            parent=parent,
            content_layer=content_layer,
        )
    elif "Subtitle" in style_names:
        item = _add_odf_rich_block(
            doc,
            runs,
            add_block=lambda **kwargs: doc.add_heading(level=1, **kwargs),
            parent=parent,
            content_layer=content_layer,
        )
    else:
        item = _add_odf_text_runs(
            doc,
            runs,
            label=DocItemLabel.TEXT,
            parent=parent,
            content_layer=content_layer,
        )
    if comments is not None:
        comments.attach(doc, item, [element])


def _odf_element_text_lines(element: Any) -> list[str]:
    if isinstance(element, OdfList):
        lines: list[str] = []
        for child in element.children:
            if isinstance(child, ListItem):
                lines.extend(_odf_element_text_lines(child))
        return lines

    if isinstance(element, ListItem):
        lines: list[str] = []
        for child in element.children:
            lines.extend(_odf_element_text_lines(child))
        if lines:
            return lines
        return _clean_odf_text_lines(_odf_text_without_notes(element))

    if isinstance(element, (Header, Paragraph)):
        return _clean_odf_text_lines(_odf_text_without_notes(element))

    child_lines: list[str] = []
    for child in getattr(element, "children", []):
        child_lines.extend(_odf_element_text_lines(child))
    if child_lines:
        return child_lines

    return _clean_odf_text_lines(_odf_text_without_notes(element))


def _odf_list_item_content(
    item: ListItem, *, flatten_nested_text: bool = True
) -> tuple[str, list[OdfList]]:
    text_parts: list[str] = []
    nested: list[OdfList] = []
    for child in item.children:
        if isinstance(child, OdfList):
            nested.append(child)
        elif isinstance(child, Paragraph):
            text_parts.extend(_clean_odf_text_lines(child.text_recursive))
    if not text_parts and (flatten_nested_text or not nested):
        text_parts.extend(_clean_odf_text_lines(item.text_recursive))
    return " ".join(text_parts), nested


def _odf_list_item_text_runs(
    item: ListItem,
    odf_obj: OdfDocument | None,
    *,
    flatten_nested_text: bool = True,
) -> list[_OdfTextRun]:
    runs: list[_OdfTextRun] = []
    has_nested = False
    for child in item.children:
        if isinstance(child, OdfList):
            has_nested = True
        elif isinstance(child, Paragraph):
            runs.extend(_odf_text_runs(child, odf_obj))
    if not runs and (flatten_nested_text or not has_nested):
        text = _odf_text_from_runs(_odf_text_runs(item, odf_obj))
        if text:
            runs.append(_OdfTextRun(text=text))
    return _normalize_odf_text_runs(runs)


def _odf_list_starts_with_empty_nested_item(
    odf_list: OdfList, *, flatten_nested_text: bool
) -> bool:
    for child in odf_list.children:
        if not isinstance(child, ListItem):
            continue
        text, nested = _odf_list_item_content(
            child, flatten_nested_text=flatten_nested_text
        )
        return text == "" and any(
            _odf_list_has_renderable_content(
                item, flatten_nested_text=flatten_nested_text
            )
            for item in nested
        )
    return False


def _odf_list_has_direct_item_text(
    odf_list: OdfList, *, flatten_nested_text: bool
) -> bool:
    for child in odf_list.children:
        if not isinstance(child, ListItem):
            continue
        text, _nested = _odf_list_item_content(
            child, flatten_nested_text=flatten_nested_text
        )
        if text:
            return True
    return False


def _odf_list_has_renderable_content(
    odf_list: OdfList, *, flatten_nested_text: bool = True
) -> bool:
    for child in odf_list.children:
        if not isinstance(child, ListItem):
            continue
        text, nested = _odf_list_item_content(
            child, flatten_nested_text=flatten_nested_text
        )
        if text or any(
            _odf_list_has_renderable_content(
                item, flatten_nested_text=flatten_nested_text
            )
            for item in nested
        ):
            return True
    return False


def _odf_list_level_style(
    odf_obj: OdfDocument | None, odf_list: OdfList, level: int
) -> Any | None:
    if odf_obj is None:
        return None

    style_name = odf_list.attributes.get("text:style-name")
    if style_name is None:
        return None

    style = odf_obj.get_style("list", style_name)
    if style is None:
        return None

    return style.get_level_style(level)


def _odf_list_level_is_enumerated(
    odf_obj: OdfDocument | None,
    odf_list: OdfList,
    level: int,
    fallback: bool,
) -> bool:
    level_style = _odf_list_level_style(odf_obj, odf_list, level)
    if level_style is None:
        return fallback
    return level_style.tag == "text:list-level-style-number"


def _odf_list_start_value(
    odf_obj: OdfDocument | None,
    odf_list: OdfList,
    level: int,
) -> int:
    level_style = _odf_list_level_style(odf_obj, odf_list, level)
    if level_style is None:
        return 1

    start_value = level_style.attributes.get("text:start-value")
    if start_value is None:
        return 1

    try:
        return max(1, int(start_value))
    except ValueError:
        return 1


# Larger counters keep the decimal number: letter and Roman markers grow with
# the counter, and `text:start-value` comes from the document. The limit
# matches _MAX_START_OVERRIDE and _MAX_AUTO_NUMBER_START in the MS Office backends.
_MAX_ODF_FORMATTED_COUNTER: Final = 32767


def _odf_letter_counter(value: int, letter_sync: bool) -> str:
    """Convert a positive list counter to lower-case letters."""
    if value <= 0:
        return str(value)
    if letter_sync:
        quotient, remainder = divmod(value - 1, 26)
        return chr(ord("a") + remainder) * (quotient + 1)

    result = ""
    while value > 0:
        value, remainder = divmod(value - 1, 26)
        result = chr(ord("a") + remainder) + result
    return result


def _odf_roman_counter(value: int) -> str:
    """Convert a positive list counter to lower-case Roman numerals."""
    if value <= 0:
        return str(value)

    numerals = (
        (1000, "m"),
        (900, "cm"),
        (500, "d"),
        (400, "cd"),
        (100, "c"),
        (90, "xc"),
        (50, "l"),
        (40, "xl"),
        (10, "x"),
        (9, "ix"),
        (5, "v"),
        (4, "iv"),
        (1, "i"),
    )
    result = ""
    for number, numeral in numerals:
        count, value = divmod(value, number)
        result += numeral * count
    return result


def _odf_list_marker(
    counter: int,
    odf_obj: OdfDocument | None,
    odf_list: OdfList,
    level: int,
) -> str:
    level_style = _odf_list_level_style(odf_obj, odf_list, level)
    prefix = ""
    suffix = "."
    num_format = "1"
    letter_sync = False
    if level_style is not None:
        prefix = level_style.attributes.get("style:num-prefix", "")
        suffix = level_style.attributes.get("style:num-suffix") or (
            "" if prefix else suffix
        )
        # Not fo:num-format: odfdo's set_level_style writes it, but it is not a
        # list-level attribute in ODF and LibreOffice ignores it.
        num_format = level_style.attributes.get("style:num-format", "1")
        letter_sync = level_style.attributes.get("style:num-letter-sync") == "true"

    if counter <= _MAX_ODF_FORMATTED_COUNTER and num_format in {"a", "A"}:
        number = _odf_letter_counter(counter, letter_sync)
        if num_format == "A":
            number = number.upper()
    elif counter <= _MAX_ODF_FORMATTED_COUNTER and num_format in {"i", "I"}:
        number = _odf_roman_counter(counter)
        if num_format == "I":
            number = number.upper()
    else:
        number = str(counter)
    return f"{prefix}{number}{suffix}"


def _odf_table_has_content(table: OdfTable) -> bool:
    for row in table.traverse():
        for cell in row.traverse():
            if cell.tag == "table:covered-table-cell":
                return True
            if _odf_cell_has_content(cell):
                return True
    return False


def _odf_cell_has_rich_content(cell: Any) -> bool:
    if _odf_cell_has_images(cell):
        return True

    non_empty_paragraphs = 0
    for child in cell.children:
        if isinstance(child, OdfList):
            if _odf_list_has_renderable_content(child):
                return True
        elif isinstance(child, Header):
            if _clean_odf_text_lines(_odf_text_without_notes(child)):
                return True
        elif isinstance(child, Paragraph):
            if _clean_odf_text_lines(_odf_text_without_notes(child)):
                non_empty_paragraphs += 1
            if child.get_images():
                return True
        elif isinstance(child, OdfTable):
            if _odf_table_has_content(child):
                return True

    return non_empty_paragraphs > 1 or (cell.value is None and non_empty_paragraphs > 0)


def _odf_cell_child_text(cell: Any) -> str:
    lines: list[str] = []
    for child in cell.children:
        lines.extend(_odf_element_text_lines(child))
    return "\n".join(lines)


def _odf_cell_text(cell: Any) -> str:
    child_text = _odf_cell_child_text(cell)
    if _odf_cell_has_rich_content(cell):
        return _strip_odf_image_reference_text(child_text, cell.get_images())

    # The text:p content is the text the application displays (a rounded
    # number, a percentage, a currency or date format). The typed value is
    # only a fallback for a cell that stores no text.
    if child_text:
        return child_text
    if cell.value is not None:
        return str(cell.value)
    if cell.children:
        return ""

    return "\n".join(_clean_odf_text_lines(cell.text_recursive))


def _odf_cell_has_images(cell: Any) -> bool:
    return len(cell.get_images()) > 0


def _odf_cell_has_content(cell: Any) -> bool:
    return _odf_cell_text(cell) != "" or _odf_cell_has_images(cell)


def _odf_cell_has_styled_run(cell: Any, odf_obj: OdfDocument | None) -> bool:
    return any(
        run.formatting is not None or run.hyperlink is not None
        for child in cell.children
        if isinstance(child, Paragraph)
        for run in _odf_text_runs(child, odf_obj)
    )


def _odf_cell_is_rich(cell: Any, odf_obj: OdfDocument | None) -> bool:
    return _odf_cell_has_rich_content(cell) or _odf_cell_has_styled_run(cell, odf_obj)


def _image_ref_from_odf_image(
    odf_obj: OdfDocument | None,
    image: Any,
    *,
    image_loader: ImageResourceLoader | None = None,
) -> ImageRef | None:
    image_url = _odf_image_href(image)
    if not _odf_image_can_be_bitmap(image, image_url):
        return None

    image_data: bytes | None = None
    get_data = getattr(image, "get_data", None)
    if callable(get_data):
        image_data = get_data()

    if image_data is None and odf_obj is not None and image_url:
        try:
            image_data = odf_obj.get_part(image_url)
        except Exception:
            image_data = None

    # External xlink:href values (remote URLs or local paths) are resolved through
    # ImageResourceLoader, governed by enable_remote_fetch / enable_local_fetch.
    if image_data is None and image_url and image_loader is not None:
        image_data = image_loader.load_image_data(image_url, base_path=None)

    if image_data is None:
        return None

    pil_image = open_image(image_data)
    pil_image.load()
    return ImageRef.from_pil(image=normalize_image_for_png(pil_image), dpi=72)


def _odf_image_href(image: Any) -> str | None:
    return getattr(image, "url", None) or getattr(image, "attributes", {}).get(
        "xlink:href"
    )


def _odf_image_can_be_bitmap(image: Any, image_url: str | None) -> bool:
    mime_type = getattr(image, "attributes", {}).get("draw:mime-type")
    if mime_type is not None:
        return mime_type.startswith("image/") and mime_type != "image/svg+xml"

    if image_url is None:
        return True

    suffix = Path(image_url).suffix.lower()
    if suffix in {".pdf", ".svg", ".emf", ".wmf"}:
        return False
    # Empty suffix is intentionally excluded: extension-less paths are typical of
    # system files (e.g. /etc/passwd) and are not valid ODF image references.
    return suffix in {
        ".bmp",
        ".gif",
        ".jpeg",
        ".jpg",
        ".png",
        ".tif",
        ".tiff",
        ".webp",
    }


def _odf_text_is_generated_image_references(text: str, images: list[Any]) -> bool:
    return _strip_odf_image_reference_text(text, images).strip() == ""


def _strip_odf_image_reference_text(text: str, images: list[Any]) -> str:
    remaining = text
    for image in images:
        href = _odf_image_href(image)
        if href is None:
            continue
        href = href.strip()
        refs = {href, href.removeprefix("./")}
        for ref in refs:
            remaining = remaining.replace(f"({ref})", "")

    return remaining


def _add_odf_images(
    doc: DoclingDocument,
    images: list[Any],
    parent: NodeItem,
    content_layer: ContentLayer | None,
    odf_obj: OdfDocument | None,
    *,
    image_loader: ImageResourceLoader | None = None,
    skip_object_replacements: bool = False,
    make_prov: Callable[[str], ProvenanceItem] | None = None,
) -> int:
    image_count = 0
    for image in images:
        image_url = _odf_image_href(image)
        if skip_object_replacements and image_url is not None:
            if image_url.removeprefix("./").startswith("ObjectReplacements/"):
                continue
        try:
            image_ref = _image_ref_from_odf_image(
                odf_obj,
                image,
                image_loader=image_loader,
            )
        except Exception as e:
            _log.debug("Could not extract OpenDocument image: %s", e)
            image_ref = None
        if image_ref is None:
            continue
        doc.add_picture(
            parent=parent,
            image=image_ref,
            prov=make_prov("") if make_prov is not None else None,
            content_layer=content_layer,
        )
        image_count += 1
    return image_count


def _add_odf_media_track(
    doc: DoclingDocument,
    frame: Frame,
    parent: NodeItem,
    odf_obj: OdfDocument,
    pictures: list[PictureItem],
    *,
    make_prov: Callable[[str], ProvenanceItem] | None = None,
) -> None:
    """Turn the video or audio that a frame plays into a track.

    The media is a ``draw:plugin`` in the frame, next to a ``draw:image``
    preview that is already a picture. The track takes the place of the first
    such picture, with its image as the cover. A frame without one gets a track
    without a cover, so the media keeps its place.
    """
    plugin = frame.get_element("draw:plugin")
    if plugin is None:
        return
    location = (plugin.get_attribute_string("xlink:href") or "").removeprefix("./")
    if not location:
        return
    # LibreOffice may declare its generic "application/vnd.sun.star.media" type.
    # The manifest entry of an embedded file, or else the extension, then tells
    # video from audio.
    kind = media_kind(plugin.get_attribute_string("draw:mime-type")) or media_kind(
        odf_obj.manifest.get_media_type(location), location
    )
    if kind is None or (ref := media_ref(kind, location)) is None:
        return
    media = {kind: ref}
    if not pictures:
        doc.add_track(
            parent=parent,
            prov=make_prov("") if make_prov is not None else None,
            **media,
        )
        return
    picture = pictures[0]
    doc.insert_track(
        sibling=picture,
        image=picture.image,
        prov=picture.prov[0] if picture.prov else None,
        content_layer=picture.content_layer,
        **media,
    )
    doc.delete_items(node_items=[picture])


def _add_odf_child(
    doc: DoclingDocument,
    element: Any,
    *,
    parent: NodeItem | None,
    content_layer: ContentLayer | None,
    odf_obj: OdfDocument | None,
    image_loader: ImageResourceLoader | None = None,
    comments: _OdfComments | None = None,
) -> _OdfListState | None:
    if isinstance(element, Header):
        _add_odf_heading(
            doc,
            element,
            parent=parent,
            content_layer=content_layer,
            odf_obj=odf_obj,
            comments=comments,
        )
    elif isinstance(element, Paragraph) and not isinstance(element, Header):
        _add_odf_paragraph(
            doc,
            element,
            parent=parent,
            content_layer=content_layer,
            odf_obj=odf_obj,
            image_loader=image_loader,
            comments=comments,
        )
    elif isinstance(element, OdfList):
        return _add_odf_list(
            doc,
            element,
            parent=parent,
            content_layer=content_layer,
            odf_obj=odf_obj,
            enumerated=False,
            flatten_nested_text=False,
            comments=comments,
        )
    elif isinstance(element, OdfTable):
        _add_table_from_odf(
            doc,
            element,
            parent=parent,
            content_layer=content_layer,
            odf_obj=odf_obj,
            image_loader=image_loader,
            comments=comments,
        )
    elif isinstance(element, Section):
        # Writer saves a section hidden with Format > Sections > Hide as
        # text:display="none", so its content is not shown or printed.
        if element.get_attribute("text:display") == "none":
            content_layer = ContentLayer.INVISIBLE
        _add_odf_children(
            doc,
            element.children,
            parent=parent,
            content_layer=content_layer,
            odf_obj=odf_obj,
            image_loader=image_loader,
            comments=comments,
        )
    elif isinstance(element, Frame):
        chart_count = _add_odf_charts(doc, element, parent, content_layer, odf_obj)
        _add_odf_images(
            doc,
            element.get_images(),
            parent,
            content_layer,
            odf_obj,
            image_loader=image_loader,
            skip_object_replacements=chart_count > 0,
        )
    else:
        get_images = getattr(element, "get_images", None)
        if callable(get_images):
            _add_odf_images(
                doc,
                get_images(),
                parent,
                content_layer,
                odf_obj,
                image_loader=image_loader,
            )
        else:
            _log.debug(
                "Ignoring ODF element with tag: %s", getattr(element, "tag", None)
            )
    return None


def _add_odf_children(
    doc: DoclingDocument,
    elements: list[Any],
    *,
    parent: NodeItem | None,
    content_layer: ContentLayer | None,
    odf_obj: OdfDocument | None,
    image_loader: ImageResourceLoader | None = None,
    comments: _OdfComments | None = None,
) -> None:
    previous_list_state: _OdfListState | None = None
    for element in elements:
        if isinstance(element, OdfList):
            previous_list_state = _add_odf_list(
                doc,
                element,
                parent=parent,
                content_layer=content_layer,
                odf_obj=odf_obj,
                enumerated=False,
                continued_state=previous_list_state,
                flatten_nested_text=False,
                comments=comments,
            )
        else:
            previous_list_state = None
            _add_odf_child(
                doc,
                element,
                parent=parent,
                content_layer=content_layer,
                odf_obj=odf_obj,
                image_loader=image_loader,
                comments=comments,
            )


def _embedded_odf_content_path(href: str) -> str:
    return f"{href.removeprefix('./').rstrip('/')}/content.xml"


def _odf_chart_classification(chart_content: Any) -> PictureClassificationLabel:
    for chart in chart_content.get_elements("descendant::chart:chart"):
        chart_class = chart.attributes.get("chart:class")
        if chart_class in _ODF_CHART_CLASS_TO_PICTURE_CLASSIFICATION:
            return _ODF_CHART_CLASS_TO_PICTURE_CLASSIFICATION[chart_class]

    for series in chart_content.get_elements("descendant::chart:series"):
        chart_class = series.attributes.get("chart:class")
        if chart_class in _ODF_CHART_CLASS_TO_PICTURE_CLASSIFICATION:
            return _ODF_CHART_CLASS_TO_PICTURE_CLASSIFICATION[chart_class]

    return PictureClassificationLabel.OTHER_CHART


def _odf_chart_title(chart_content: Any) -> str | None:
    """Read the chart object's own title, the way the PowerPoint backend emits one."""
    for title in chart_content.get_elements("descendant::chart:title"):
        text = title.text_content.strip()
        if text:
            return text
    return None


def _chart_data_from_frame(
    frame: Frame, odf_obj: OdfDocument | None
) -> tuple[TableData, PictureClassificationLabel, str | None] | None:
    if odf_obj is None:
        return None

    object_href: str | None = None
    for child in frame.children:
        if getattr(child, "tag", None) == "draw:object":
            object_href = child.attributes.get("xlink:href")
            break
    if object_href is None:
        return None

    try:
        chart_content = odf_obj.get_part(_embedded_odf_content_path(object_href))
        # odfdo resolves XML parts lazily, so a reference to a part that is missing
        # from the package only fails once the part is actually read.
        chart_classification = _odf_chart_classification(chart_content)
        chart_tables = chart_content.get_elements("descendant::table:table")
        chart_title = _odf_chart_title(chart_content)
    except Exception as e:
        _log.warning(
            "Could not read embedded OpenDocument object %s: %s", object_href, e
        )
        return None
    for table in chart_tables:
        if isinstance(table, OdfTable) and table.name == "local-table":
            table_data = _table_data_from_odf(table)
            if table_data is not None:
                return table_data, chart_classification, chart_title
    return None


def _add_odf_charts(
    doc: DoclingDocument,
    element: Any,
    parent: NodeItem | None,
    content_layer: ContentLayer | None,
    odf_obj: OdfDocument | None,
    *,
    make_prov: Callable[[str], ProvenanceItem] | None = None,
) -> int:
    chart_count = 0
    frames = [element] if isinstance(element, Frame) else []
    get_frames = getattr(element, "get_frames", None)
    if callable(get_frames):
        frames.extend(get_frames())
    else:
        frames.extend(
            child
            for child in getattr(element, "children", [])
            if isinstance(child, Frame)
        )
    for frame in frames:
        chart_result = _chart_data_from_frame(frame, odf_obj)
        if chart_result is None:
            continue
        chart_data, chart_classification, chart_title = chart_result
        # A chart's title is the caption of its picture, next to the data in the
        # meta, the shape the PowerPoint/Word/Excel/iWork backends give a chart.
        # A chart showing no title gets no caption; nothing is invented.
        caption = (
            doc.add_text(
                label=DocItemLabel.CAPTION,
                text=chart_title,
                parent=parent,
                prov=make_prov(chart_title) if make_prov is not None else None,
                content_layer=content_layer,
            )
            if chart_title
            else None
        )
        chart = doc.add_picture(
            parent=parent,
            prov=make_prov("") if make_prov is not None else None,
            content_layer=content_layer,
            caption=caption,
        )
        chart.label = DocItemLabel.PICTURE
        chart.meta = PictureMeta(
            classification=PictureClassificationMetaField(
                predictions=[
                    PictureClassificationPrediction(class_name=chart_classification)
                ]
            ),
            tabular_chart=TabularChartMetaField(
                chart_data=chart_data, title=chart_title
            ),
        )
        chart_count += 1
    return chart_count


def _add_odf_list(
    doc: DoclingDocument,
    odf_list: OdfList,
    parent: NodeItem,
    content_layer: ContentLayer | None,
    odf_obj: OdfDocument | None,
    enumerated: bool = False,
    level: int = 1,
    continued_state: _OdfListState | None = None,
    flatten_nested_text: bool = True,
    comments: _OdfComments | None = None,
    make_prov: Callable[[str], ProvenanceItem] | None = None,
) -> _OdfListState | None:
    if not _odf_list_has_renderable_content(
        odf_list, flatten_nested_text=flatten_nested_text
    ):
        return None

    style_enumerated = _odf_list_level_is_enumerated(
        odf_obj, odf_list, level, fallback=enumerated
    )
    should_continue = (
        continued_state is not None
        and continued_state.last_item is not None
        and _odf_list_starts_with_empty_nested_item(
            odf_list, flatten_nested_text=flatten_nested_text
        )
    )
    if not should_continue and not _odf_list_has_direct_item_text(
        odf_list, flatten_nested_text=flatten_nested_text
    ):
        for child in odf_list.children:
            if not isinstance(child, ListItem):
                continue
            _text, nested = _odf_list_item_content(
                child, flatten_nested_text=flatten_nested_text
            )
            for nested_list in nested:
                _add_odf_list(
                    doc,
                    nested_list,
                    parent=parent,
                    content_layer=content_layer,
                    odf_obj=odf_obj,
                    enumerated=style_enumerated,
                    level=level + 1,
                    flatten_nested_text=flatten_nested_text,
                    comments=comments,
                    make_prov=make_prov,
                )
        return None

    if should_continue and continued_state is not None:
        list_group = continued_state.group
        current_enumerated = continued_state.enumerated
        counter = continued_state.counter
        previous_item = continued_state.last_item
    else:
        list_group = doc.add_list_group(
            name="list", parent=parent, content_layer=content_layer
        )
        current_enumerated = style_enumerated
        counter = _odf_list_start_value(odf_obj, odf_list, level) - 1
        previous_item = None

    for child in odf_list.children:
        if not isinstance(child, ListItem):
            continue
        text, nested = _odf_list_item_content(
            child, flatten_nested_text=flatten_nested_text
        )
        nested = [
            item
            for item in nested
            if _odf_list_has_renderable_content(
                item, flatten_nested_text=flatten_nested_text
            )
        ]
        if not text and not nested:
            continue
        if not text:
            nested_parent = previous_item or list_group
            for nested_list in nested:
                _add_odf_list(
                    doc,
                    nested_list,
                    parent=nested_parent,
                    content_layer=content_layer,
                    odf_obj=odf_obj,
                    enumerated=style_enumerated,
                    level=level + 1,
                    flatten_nested_text=flatten_nested_text,
                    comments=comments,
                    make_prov=make_prov,
                )
            continue
        counter += 1
        marker = (
            _odf_list_marker(counter, odf_obj, odf_list, level)
            if current_enumerated
            else ""
        )
        runs = _odf_list_item_text_runs(
            child,
            odf_obj,
            flatten_nested_text=flatten_nested_text,
        )
        if len(runs) <= 1:
            item_text = runs[0].text if runs else ""
            item = doc.add_list_item(
                marker=marker,
                enumerated=current_enumerated,
                parent=list_group,
                # Use only the run-derived text: odfdo's own text_recursive
                # renders hyperlinked children as "[text](href)" markdown, an
                # image or a chart as "(href)" and a footnote as its citation
                # and body, which would otherwise leak into the plain item text.
                text=item_text,
                prov=make_prov(item_text) if make_prov is not None else None,
                content_layer=content_layer,
                formatting=runs[0].formatting if runs else None,
                hyperlink=runs[0].hyperlink if runs else None,
            )
        else:
            item = doc.add_list_item(
                marker=marker,
                enumerated=current_enumerated,
                parent=list_group,
                text="",
                prov=make_prov("") if make_prov is not None else None,
                content_layer=content_layer,
            )
            inline_group = doc.add_inline_group(
                parent=item, content_layer=content_layer
            )
            for run in runs:
                doc.add_text(
                    label=DocItemLabel.TEXT,
                    parent=inline_group,
                    text=run.text,
                    prov=make_prov(run.text) if make_prov is not None else None,
                    content_layer=content_layer,
                    formatting=run.formatting,
                    hyperlink=run.hyperlink,
                )
        if comments is not None:
            comments.attach(doc, item, child.get_elements("text:p | text:h"))
        previous_item = item
        for nested_list in nested:
            _add_odf_list(
                doc,
                nested_list,
                parent=item,
                content_layer=content_layer,
                odf_obj=odf_obj,
                enumerated=style_enumerated,
                level=level + 1,
                flatten_nested_text=flatten_nested_text,
                comments=comments,
                make_prov=make_prov,
            )
    return _OdfListState(
        group=list_group,
        last_item=previous_item,
        enumerated=current_enumerated,
        counter=counter,
    )


def _add_rich_cell_children(
    doc: DoclingDocument,
    cell: Any,
    parent: NodeItem,
    content_layer: ContentLayer | None,
    odf_obj: OdfDocument | None,
    image_loader: ImageResourceLoader | None = None,
    comments: _OdfComments | None = None,
) -> None:
    for child in cell.children:
        _add_odf_child(
            doc,
            child,
            parent=parent,
            content_layer=content_layer,
            odf_obj=odf_obj,
            image_loader=image_loader,
            comments=comments,
        )


def _add_table_from_odf(
    doc: DoclingDocument,
    table: OdfTable,
    parent: NodeItem | None,
    *,
    min_row: int | None = None,
    max_row: int | None = None,
    min_col: int | None = None,
    max_col: int | None = None,
    prov: ProvenanceItem | None = None,
    content_layer: ContentLayer | None = None,
    odf_obj: OdfDocument | None = None,
    image_loader: ImageResourceLoader | None = None,
    comments: _OdfComments | None = None,
) -> TableItem | None:
    if min_row is None or max_row is None or min_col is None or max_col is None:
        min_row, max_row, min_col, max_col = _find_true_data_bounds(table)

    height = max_row - min_row + 1
    width = max_col - min_col + 1
    if width == 0 or height == 0:
        return None

    data = TableData(num_rows=height, num_cols=width, table_cells=[])
    table_item = doc.add_table(
        parent=parent,
        data=data,
        prov=prov,
        content_layer=content_layer,
    )

    for row_idx, row in enumerate(table.traverse()):
        if row_idx < min_row or row_idx > max_row:
            continue

        for col_idx, cell in enumerate(row.traverse()):
            if col_idx < min_col or col_idx > max_col:
                continue

            if cell.tag == "table:covered-table-cell":
                continue

            attrs = cell.attributes
            # Keep merged ranges within the table region.
            row_span = min(
                _odf_span(attrs, "table:number-rows-spanned"), max_row - row_idx + 1
            )
            col_span = min(
                _odf_span(attrs, "table:number-columns-spanned"), max_col - col_idx + 1
            )
            adjusted_row = row_idx - min_row
            adjusted_col = col_idx - min_col
            text = _odf_cell_text(cell)
            cell_kwargs = {
                "text": text,
                "row_span": row_span,
                "col_span": col_span,
                "start_row_offset_idx": adjusted_row,
                "end_row_offset_idx": adjusted_row + row_span,
                "start_col_offset_idx": adjusted_col,
                "end_col_offset_idx": adjusted_col + col_span,
                "column_header": adjusted_row == 0,
                "row_header": False,
            }

            if _odf_cell_is_rich(cell, odf_obj):
                group = doc.add_group(
                    label=GroupLabel.UNSPECIFIED,
                    name=f"rich_cell_group_{len(doc.tables) - 1}_{adjusted_col}_{adjusted_row}",
                    parent=table_item,
                    content_layer=content_layer,
                )
                _add_rich_cell_children(
                    doc,
                    cell,
                    parent=group,
                    content_layer=content_layer,
                    odf_obj=odf_obj,
                    image_loader=image_loader,
                    comments=comments,
                )
                table_cell = RichTableCell(**cell_kwargs, ref=group.get_ref())
            else:
                table_cell = TableCell(**cell_kwargs)
                if comments is not None:
                    comments.attach(
                        doc, table_item, cell.get_elements("text:p | text:h")
                    )

            doc.add_table_cell(table_item=table_item, cell=table_cell)

    return table_item


def _table_region_has_rich_cell(
    table: OdfTable,
    min_row: int,
    max_row: int,
    min_col: int,
    max_col: int,
    odf_obj: OdfDocument | None,
) -> bool:
    for row_idx, row in enumerate(table.traverse()):
        if row_idx < min_row or row_idx > max_row:
            continue
        for col_idx, cell in enumerate(row.traverse()):
            if col_idx < min_col or col_idx > max_col:
                continue
            if cell.tag != "table:covered-table-cell" and _odf_cell_is_rich(
                cell, odf_obj
            ):
                return True
    return False


def _table_data_from_odf(
    table: OdfTable,
    min_row: int | None = None,
    max_row: int | None = None,
    min_col: int | None = None,
    max_col: int | None = None,
) -> TableData | None:
    """Convert an ODF table to a :class:`TableData` object.

    This function finds the true data boundaries and only processes cells within
    that region, avoiding the inclusion of large numbers of empty cells that may
    exist beyond the actual data.

    Args:
        table: The ODF table to convert.
        min_row: Optional minimum row index (0-based). If None, will be computed.
        max_row: Optional maximum row index (0-based). If None, will be computed.
        min_col: Optional minimum column index (0-based). If None, will be computed.
        max_col: Optional maximum column index (0-based). If None, will be computed.

    Returns ``None`` when the table has no rows or columns.
    """
    # Find the actual data boundaries if not provided
    if min_row is None or max_row is None or min_col is None or max_col is None:
        min_row, max_row, min_col, max_col = _find_true_data_bounds(table)

    # Calculate the dimensions of the actual data region
    height = max_row - min_row + 1
    width = max_col - min_col + 1

    if width == 0 or height == 0:
        return None

    cells: list[TableCell] = []

    # Only process rows and columns within the data bounds
    for row_idx, row in enumerate(table.traverse()):
        if row_idx < min_row or row_idx > max_row:
            continue

        for col_idx, cell in enumerate(row.traverse()):
            if col_idx < min_col or col_idx > max_col:
                continue

            if cell.tag == "table:covered-table-cell":
                # Spanned-over cells are skipped; the anchoring cell carries the span.
                continue

            attrs = cell.attributes
            # Keep merged ranges within the table region.
            row_span = min(
                _odf_span(attrs, "table:number-rows-spanned"), max_row - row_idx + 1
            )
            col_span = min(
                _odf_span(attrs, "table:number-columns-spanned"), max_col - col_idx + 1
            )
            text = _odf_cell_text(cell)

            # Adjust cell coordinates to be relative to the data region
            adjusted_row = row_idx - min_row
            adjusted_col = col_idx - min_col

            cells.append(
                TableCell(
                    text=text,
                    row_span=row_span,
                    col_span=col_span,
                    start_row_offset_idx=adjusted_row,
                    end_row_offset_idx=adjusted_row + row_span,
                    start_col_offset_idx=adjusted_col,
                    end_col_offset_idx=adjusted_col + col_span,
                    column_header=adjusted_row == 0,
                    row_header=False,
                )
            )

    return TableData(num_rows=height, num_cols=width, table_cells=cells)


class OdtDocumentBackend(_OdfBaseBackend):
    """Backend for OpenDocument Text (``.odt``) files."""

    _odf_type = "text"

    @classmethod
    @override
    def supports_pagination(cls) -> bool:
        return False

    @classmethod
    @override
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.ODT}

    @override
    def convert(self) -> DoclingDocument:
        origin = DocumentOrigin(
            filename=self.file.name or "file",
            mimetype="application/vnd.oasis.opendocument.text",
            binary_hash=self.document_hash,
        )
        doc = DoclingDocument(name=self.file.stem or "file", origin=origin)
        if not self.is_valid():
            raise RuntimeError(
                f"Cannot convert doc with {self.document_hash} because the backend failed to init."
            )

        comments = self._detach_annotations()
        self._detach_hidden_text()
        self._walk(self.odf_obj.body.children, parent=None, doc=doc, comments=comments)
        self._add_footnotes(doc, comments)
        comments.attach_rest(doc)
        self._add_header_footer(doc)
        return doc

    def _used_master_pages(self) -> list[Element]:
        """Return potentially used page definitions, without laying out pages."""
        if "styles.xml" not in self.odf_obj.container.get_parts():
            return []
        container = self.odf_obj.styles.get_element("office:master-styles")
        if container is None:
            return []
        masters = {
            master.get_attribute("style:name"): master
            for master in container.get_elements("style:master-page")
        }
        if not masters:
            return []

        style_masters: dict[tuple[str, str | None], str | None] = {}

        def master_for_style(family: str, name: str | None) -> str | None:
            key = (family, name)
            if key in style_masters:
                return style_masters[key]
            visited: set[str | None] = set()
            master_name = None
            while name not in visited:
                cached_key = (family, name)
                if cached_key in style_masters:
                    master_name = style_masters[cached_key]
                    break
                visited.add(name)
                style = self.odf_obj.get_style(family, name)
                if style is None:
                    break
                master_name = style.get_attribute("style:master-page-name")
                if master_name:
                    break
                name = style.get_attribute("style:parent-style-name")
                if name is None:
                    break
            # Parent lookup conservatively retains potentially used definitions.
            for visited_name in visited:
                style_masters[(family, visited_name)] = master_name
            return master_name

        selected: list[str] = []
        seen: set[str] = set()

        def select(name: str | None) -> None:
            if name and name in masters and name not in seen:
                seen.add(name)
                selected.append(name)

        first = True
        for block in self.odf_obj.body.get_elements(
            "descendant::text:p | descendant::text:h | descendant::table:table"
        ):
            ancestor = block.parent
            while ancestor is not None and ancestor != self.odf_obj.body:
                if ancestor.tag in (
                    "table:table",
                    "draw:frame",
                    "text:note",
                    "office:annotation",
                    "text:tracked-changes",
                ) or (
                    ancestor.tag == "text:section"
                    and ancestor.get_attribute("text:display") == "none"
                ):
                    break
                ancestor = ancestor.parent
            if ancestor is not None and ancestor != self.odf_obj.body:
                continue
            family = "table" if block.tag == "table:table" else "paragraph"
            name = block.get_attribute(
                "table:style-name" if family == "table" else "text:style-name"
            )
            master_name = master_for_style(family, name)
            if first and not master_name:
                # Non-normative producer fallback: LibreOffice uses Standard.
                select("Standard" if "Standard" in masters else next(iter(masters)))
            first = False
            select(master_name)
        if first:
            select("Standard" if "Standard" in masters else next(iter(masters)))
        # A next style can be used on a subsequent page. No page count is inferred.
        for name in selected:
            select(masters[name].get_attribute("style:next-style-name"))
        return [masters[name] for name in selected]

    def _add_header_footer(self, doc: DoclingDocument) -> None:
        for master in self._used_master_pages():
            for tag in (
                "header",
                "header-left",
                "header-first",
                "footer",
                "footer-left",
                "footer-first",
            ):
                part = master.get_element(f"style:{tag}")
                if part is None or part.attributes.get("style:display") in (
                    "false",
                    "0",
                ):
                    continue
                comments = self._detach_annotations(part)
                self._detach_hidden_text(part)
                if not part.text_content.strip() and not part.get_elements(
                    "descendant::table:table | descendant::draw:image | descendant::draw:object"
                ):
                    comments.attach_rest(doc)
                    continue
                parent = doc.add_group(
                    label=GroupLabel.SECTION,
                    name="page header" if tag.startswith("header") else "page footer",
                    content_layer=ContentLayer.FURNITURE,
                )
                _add_odf_children(
                    doc,
                    part.children,
                    parent=parent,
                    content_layer=ContentLayer.FURNITURE,
                    odf_obj=self.odf_obj,
                    image_loader=self._image_loader,
                    comments=comments,
                )
                comments.attach_rest(doc)

    def _detach_annotations(self, root: Element | None = None) -> _OdfComments:
        """Remove the comments (``office:annotation``) from a body or furniture part.

        The text paths for paragraphs, headings, list items and table cells all
        read an annotation's creator, date and body as inline text, so the
        comment would otherwise be spliced into the text it annotates.

        Returns the comments as threads: a comment, then its replies. Each entry
        uses the '[author: Name (initials), time: date]: text' form of the DOCX
        backend. A thread is keyed by the paragraph or heading around its first
        comment.
        """
        body = self.odf_obj.body if root is None else root
        # The walk drops deleted tracked-change text, so drop its comments too.
        for annotation in body.get_elements(
            "descendant::text:tracked-changes//office:annotation"
        ):
            Element.delete(annotation)
        comments: list[tuple[str | None, str | None, str]] = []
        anchors: list[Element | None] = []
        for annotation in body.get_elements("descendant::office:annotation"):
            anchor = annotation.parent
            while anchor is not None and anchor.tag not in ("text:p", "text:h"):
                anchor = anchor.parent
            metadata: list[str] = []
            creator = annotation.get_element("dc:creator")
            if creator is not None and creator.text:
                author = f"author: {creator.text}"
                # LibreOffice writes loext:sender-initials for ODF 1.2.
                initials = annotation.get_element(
                    "meta:creator-initials | loext:sender-initials"
                )
                if initials is not None and initials.text:
                    author += f" ({initials.text})"
                metadata.append(author)
            date = annotation.get_element("dc:date")
            if date is not None and date.text:
                metadata.append(f"time: {date.text}")
            prefix = ", ".join(metadata)
            text = annotation.text_content.strip()
            name = annotation.attributes.get("office:name")
            parent_name = annotation.attributes.get("loext:parent-name")
            # Not Annotation.delete(): it searches the whole body for the
            # matching office:annotation-end, once per comment.
            Element.delete(annotation)

            if prefix and text:
                comment = f"[{prefix}]: {text}"
            elif prefix:
                comment = f"[{prefix}]"
            elif text:
                comment = text
            else:
                continue
            comments.append((name, parent_name, comment))
            anchors.append(anchor)

        # LibreOffice links a reply to the comment it answers by name. A reply
        # can come before that comment, so build the threads after the pass.
        # As in the XLSX backend, each comment comes before its replies.
        index_by_name: dict[str, int] = {}
        for index, (name, _, _) in enumerate(comments):
            if name:
                index_by_name.setdefault(name, index)
        roots: list[int] = []
        replies: dict[int, list[int]] = {}
        for index, (_, parent_name, _) in enumerate(comments):
            parent = index_by_name.get(parent_name) if parent_name else None
            if parent is None or parent == index:
                roots.append(index)
            else:
                replies.setdefault(parent, []).append(index)
        threads: list[tuple[Element | None, list[str]]] = []
        visited: set[int] = set()
        # A parent-name cycle has no root, so its first comment starts a thread.
        for start in [*roots, *range(len(comments))]:
            if start in visited:
                continue
            thread: list[str] = []
            stack = [start]
            while stack:
                index = stack.pop()
                if index in visited:
                    continue
                visited.add(index)
                thread.append(comments[index][2])
                stack.extend(reversed(replies.get(index, [])))
            threads.append((anchors[start], thread))
        return _OdfComments(threads)

    def _detach_hidden_text(self, root: Element | None = None) -> None:
        """Remove the hidden text that has no content layer of its own.

        The text paths for list items, table cells and notes read text that
        Writer hides (``text:display="none"``) as shown text. A hidden span is
        removed. So is a hidden paragraph or heading in a list item, a table
        cell or a note; any other one is kept and goes to the invisible layer.
        """
        body = self.odf_obj.body if root is None else root
        for paragraph in body.get_elements("descendant::text:p | descendant::text:h"):
            if _odf_hides_text(self.odf_obj, paragraph) and (
                paragraph.get_element(
                    "ancestor::text:list-item | ancestor::table:table-cell"
                    " | ancestor::text:note"
                )
                is not None
            ):
                Element.delete(paragraph)
        for span in body.get_elements("descendant::text:span | descendant::text:a"):
            if not _odf_hides_text(self.odf_obj, span):
                continue
            paragraph = span.get_element(
                "(ancestor::text:p | ancestor::text:h)[last()]"
            )
            # A hidden paragraph keeps all of its text in the invisible layer.
            if paragraph is None or not _odf_hides_text(self.odf_obj, paragraph):
                Element.delete(span)

    def _walk(
        self,
        elements: list[Any],
        parent: NodeItem | None,
        doc: DoclingDocument,
        comments: _OdfComments,
    ) -> None:
        _add_odf_children(
            doc,
            elements,
            parent=parent,
            content_layer=None,
            odf_obj=self.odf_obj,
            image_loader=self._image_loader,
            comments=comments,
        )


class OdpDocumentBackend(_OdfBaseBackend, PaginatedDocumentBackend):
    """Backend for OpenDocument Presentation (``.odp``) files."""

    _odf_type = "presentation"

    @classmethod
    @override
    def supports_pagination(cls) -> bool:
        return True

    @override
    def page_count(self) -> int:
        if not self.is_valid():
            return 0
        return len(self.odf_obj.body.get_draw_pages())

    @classmethod
    @override
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.ODP}

    @override
    def convert(self) -> DoclingDocument:
        origin = DocumentOrigin(
            filename=self.file.name or "file",
            mimetype="application/vnd.oasis.opendocument.presentation",
            binary_hash=self.document_hash,
        )
        doc = DoclingDocument(name=self.file.stem or "file", origin=origin)
        if not self.is_valid():
            raise RuntimeError(
                f"Cannot convert doc with {self.document_hash} because the backend failed to init."
            )

        start_page, end_page = self.page_range
        for slide_idx, page in enumerate(self.odf_obj.body.get_draw_pages()):
            page_no = slide_idx + 1
            if not start_page <= page_no <= end_page:
                continue
            slide_size = self._slide_size(page)
            doc.add_page(page_no=page_no, size=slide_size)
            slide_name = page.name or f"slide-{page_no}"
            slide_group = doc.add_group(
                name=f"slide-{slide_idx}",
                label=GroupLabel.CHAPTER,
                parent=None,
            )
            if not self._slide_has_visible_title(page):
                slide_prov = _odf_prov_factory(page_no, _odf_slide_bbox(slide_size))
                doc.add_text(
                    label=DocItemLabel.TITLE,
                    parent=slide_group,
                    text=slide_name,
                    prov=slide_prov(slide_name),
                )
            self._walk_slide(
                page,
                parent=slide_group,
                doc=doc,
                page_no=page_no,
                slide_size=slide_size,
            )
            if self._is_slide_hidden(page):
                self._hide_slide(doc, slide_group)
        return doc

    def _slide_size(self, page: DrawPage) -> Size:
        """Return slide dimensions in points from its master page layout."""
        if "styles.xml" not in self.odf_obj.container.get_parts():
            return Size(width=0.0, height=0.0)
        master_page = None
        master_name = page.get_attribute("draw:master-page-name")
        if isinstance(master_name, str) and master_name:
            master_page = self.odf_obj.get_style("master-page", master_name)
        else:
            master_styles = self.odf_obj.styles.get_element("office:master-styles")
            if master_styles is not None:
                master_page = master_styles.get_element("style:master-page")
        if master_page is None:
            return Size(width=0.0, height=0.0)
        layout_name = master_page.get_attribute("style:page-layout-name")
        if not isinstance(layout_name, str) or not layout_name:
            return Size(width=0.0, height=0.0)
        page_layout = self.odf_obj.get_style("page-layout", layout_name)
        if page_layout is None:
            return Size(width=0.0, height=0.0)
        props = page_layout.get_element("style:page-layout-properties")
        if props is None:
            return Size(width=0.0, height=0.0)
        width = _parse_odf_length_pt(props.get_attribute("fo:page-width"))
        height = _parse_odf_length_pt(props.get_attribute("fo:page-height"))
        if width is None or height is None or width <= 0.0 or height <= 0.0:
            return Size(width=0.0, height=0.0)
        return Size(width=width, height=height)

    @override
    def load_media(self, location: str) -> bytes | None:
        if location in self.odf_obj.get_parts():
            part = self.odf_obj.get_part(location)
            if isinstance(part, bytes):
                return part
        base_path = (
            str(self.path_or_stream) if isinstance(self.path_or_stream, Path) else None
        )
        return load_linked_media(location, self.options, base_path)

    @staticmethod
    def _hide_slide(doc: DoclingDocument, slide_group: NodeItem) -> None:
        """Move the content of a hidden slide to the invisible layer.

        A hidden slide is not presented, so it is kept like a hidden ODS sheet:
        available, but out of the default exports.
        """
        items = [
            item
            for item, _ in doc.iterate_items(
                root=slide_group,
                with_groups=True,
                included_content_layers={ContentLayer.BODY},
            )
        ]
        for item in items:
            item.content_layer = ContentLayer.INVISIBLE

    def _is_slide_hidden(self, page: DrawPage) -> bool:
        """Return True if the slide is hidden in the presentation.

        Impress marks a hidden slide with ``presentation:visibility="hidden"`` on
        the ``style:drawing-page-properties`` of the slide's style.
        """
        style_name = page.get_attribute("draw:style-name")
        if not isinstance(style_name, str):
            return False
        style = self.odf_obj.get_style("drawing-page", style_name)
        if style is None:
            return False
        properties = style.get_element("style:drawing-page-properties")
        return (
            properties is not None
            and properties.get_attribute("presentation:visibility") == "hidden"
        )

    def _walk_slide(
        self,
        page: DrawPage,
        parent: NodeItem,
        doc: DoclingDocument,
        *,
        page_no: int,
        slide_size: Size,
    ) -> None:
        seen_text_content = False
        for element in page.children:
            tag = getattr(element, "tag", None)
            if tag == "presentation:notes":
                self._walk_slide_notes(element, parent=parent, doc=doc, page_no=page_no)
                continue
            if tag == "anim:par":
                continue
            has_text = bool(
                _clean_odf_text_lines(getattr(element, "text_recursive", ""))
            )
            is_title = self._is_slide_title_element(element, not seen_text_content)
            if has_text:
                seen_text_content = True
            self._walk_slide_element(
                element,
                parent=parent,
                doc=doc,
                is_title=is_title,
                page_no=page_no,
                slide_size=slide_size,
            )

    def _walk_slide_element(
        self,
        element: Any,
        parent: NodeItem,
        doc: DoclingDocument,
        *,
        is_title: bool,
        page_no: int,
        slide_size: Size,
    ) -> None:
        if getattr(element, "tag", None) == "draw:g":
            # Shapes in a group keep their own text; walk them like slide children.
            for child in element.children:
                self._walk_slide_element(
                    child,
                    parent=parent,
                    doc=doc,
                    is_title=False,
                    page_no=page_no,
                    slide_size=slide_size,
                )
        elif isinstance(element, Frame):
            make_prov = _odf_prov_factory(page_no, _odf_shape_bbox(element, slide_size))
            self._walk_slide_frame(
                element,
                parent=parent,
                doc=doc,
                is_title=is_title,
                make_prov=make_prov,
            )
        else:
            make_prov = _odf_prov_factory(page_no, _odf_shape_bbox(element, slide_size))
            self._walk_textbox_children(
                element.children,
                parent=parent,
                doc=doc,
                is_title=is_title,
                make_prov=make_prov,
            )

    def _walk_slide_notes(
        self,
        notes: Element,
        parent: NodeItem,
        doc: DoclingDocument,
        *,
        page_no: int,
    ) -> None:
        """Add the speaker notes of a slide to the notes content layer.

        As in the PowerPoint backend, the notes go under the group of their
        slide. A notes page also shows a thumbnail of the slide and can show
        the slide number, date, header and footer, which are not notes.
        """
        notes_prov = _odf_prov_factory(
            page_no,
            BoundingBox(l=0.0, t=0.0, r=0.0, b=0.0, coord_origin=CoordOrigin.TOPLEFT),
        )
        for element in notes.children:
            if (
                element.get_attribute("presentation:class")
                in _ODP_NOTES_PAGE_FIELD_CLASSES
            ):
                continue
            textboxes = (
                element.get_elements("descendant::draw:text-box")
                if isinstance(element, Frame)
                else [element]
            )
            for textbox in textboxes:
                self._walk_textbox_children(
                    textbox.children,
                    parent=parent,
                    doc=doc,
                    content_layer=ContentLayer.NOTES,
                    make_prov=notes_prov,
                )

    @staticmethod
    def _slide_has_visible_title(page: DrawPage) -> bool:
        seen_text_content = False
        for element in page.children:
            if getattr(element, "tag", None) in {"anim:par", "presentation:notes"}:
                continue
            if OdpDocumentBackend._is_slide_title_element(
                element, not seen_text_content
            ):
                return True
            if _clean_odf_text_lines(getattr(element, "text_recursive", "")):
                seen_text_content = True
        return False

    @staticmethod
    def _is_slide_title_element(element: Any, is_first_text_content: bool) -> bool:
        attrs = getattr(element, "attributes", {})
        if attrs.get("presentation:class") == "title":
            return True
        return is_first_text_content and getattr(element, "tag", None) == (
            "draw:custom-shape"
        )

    def _walk_slide_frame(
        self,
        frame: Frame,
        parent: NodeItem,
        doc: DoclingDocument,
        *,
        is_title: bool,
        make_prov: Callable[[str], ProvenanceItem],
    ) -> None:
        chart_count = _add_odf_charts(
            doc,
            frame,
            parent=parent,
            content_layer=None,
            odf_obj=self.odf_obj,
            make_prov=make_prov,
        )

        for tbl in frame.get_elements("descendant::table:table"):
            _add_table_from_odf(
                doc,
                tbl,
                parent=parent,
                prov=make_prov(""),
                odf_obj=self.odf_obj,
                image_loader=self._image_loader,
            )

        first_picture = len(doc.pictures)
        _add_odf_images(
            doc,
            frame.get_images(),
            parent,
            None,
            self.odf_obj,
            image_loader=self._image_loader,
            skip_object_replacements=chart_count > 0,
            make_prov=make_prov,
        )
        _add_odf_media_track(
            doc,
            frame,
            parent,
            self.odf_obj,
            doc.pictures[first_picture:],
            make_prov=make_prov,
        )

        for textbox in frame.get_elements("descendant::draw:text-box"):
            self._walk_textbox_children(
                textbox.children,
                parent=parent,
                doc=doc,
                is_title=is_title,
                make_prov=make_prov,
            )

    def _walk_textbox_children(
        self,
        elements: list[Any],
        parent: NodeItem,
        doc: DoclingDocument,
        *,
        is_title: bool = False,
        content_layer: ContentLayer | None = None,
        make_prov: Callable[[str], ProvenanceItem] | None = None,
    ) -> None:
        previous_list_state: _OdfListState | None = None
        for el in elements:
            if isinstance(el, Header):
                previous_list_state = None
                _add_odf_heading(
                    doc,
                    el,
                    parent=parent,
                    content_layer=content_layer,
                    odf_obj=self.odf_obj,
                    make_prov=make_prov,
                )
            elif isinstance(el, Paragraph):
                previous_list_state = None
                _add_odf_text_runs(
                    doc,
                    _odf_text_runs(el, self.odf_obj),
                    label=DocItemLabel.TITLE if is_title else DocItemLabel.TEXT,
                    parent=parent,
                    content_layer=content_layer,
                    make_prov=make_prov,
                )
            elif isinstance(el, OdfList):
                previous_list_state = _add_odf_list(
                    doc,
                    el,
                    parent=parent,
                    content_layer=content_layer,
                    odf_obj=self.odf_obj,
                    enumerated=False,
                    continued_state=previous_list_state,
                    flatten_nested_text=False,
                    make_prov=make_prov,
                )


class OdsDocumentBackend(_OdfBaseBackend, PaginatedDocumentBackend):
    """Backend for OpenDocument Spreadsheet (``.ods``) files.

    Each sheet becomes a separate page. The backend can detect multiple disconnected
    tables within a sheet and optionally treat singleton cells as text items (e.g., titles).
    """

    _odf_type = "spreadsheet"

    @override
    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: BytesIO | Path,
        options: OdsBackendOptions | None = None,
    ) -> None:
        if options is None:
            options = OdsBackendOptions()
        super().__init__(in_doc, path_or_stream, options)

    @classmethod
    @override
    def supports_pagination(cls) -> bool:
        return True

    @override
    def page_count(self) -> int:
        if not self.is_valid():
            return 0
        sheet_names_filter: list[str] | None = (
            self.options.sheet_names
            if isinstance(self.options, OdsBackendOptions)
            else None
        )
        if sheet_names_filter is None:
            return len(self.odf_obj.body.tables)
        return sum(
            1 for table in self.odf_obj.body.tables if table.name in sheet_names_filter
        )

    @classmethod
    @override
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.ODS}

    @override
    def convert(self) -> DoclingDocument:
        origin = DocumentOrigin(
            filename=self.file.name or "file",
            mimetype="application/vnd.oasis.opendocument.spreadsheet",
            binary_hash=self.document_hash,
        )
        doc = DoclingDocument(name=self.file.stem or "file", origin=origin)
        if not self.is_valid():
            raise RuntimeError(
                f"Cannot convert doc with {self.document_hash} because the backend failed to init."
            )

        sheet_names_filter: list[str] | None = (
            self.options.sheet_names
            if isinstance(self.options, OdsBackendOptions)
            else None
        )

        max_repeated_cells = cast(OdsBackendOptions, self.options).max_repeated_cells
        repeat_budget = _OdfRepeatBudget(max_repeated_cells)
        start_page, end_page = self.page_range
        page_no = 0
        for sheet_idx, table in enumerate(self.odf_obj.body.tables):
            if sheet_names_filter is not None and table.name not in sheet_names_filter:
                _log.debug(f"Skipping sheet {sheet_idx}: {table.name} (filtered out)")
                continue

            # Page numbers are positions within the filtered sheets, as in XLSX.
            page_no += 1
            if not start_page <= page_no <= end_page:
                continue
            _log.info(f"Processing sheet {sheet_idx}: {table.name} as page {page_no}")

            # LibreOffice pads sheets towards its full grid (16,384 columns and
            # 1,048,576 rows) with repeated empty cells and rows that only carry a
            # style. odfdo expands each repetition when it traverses the sheet, so
            # remove the trailing padding first. Cells with content are kept.
            table.rstrip(aggressive=True)
            removed = repeat_budget.fit(table)
            if removed > 0:
                _log.warning(
                    "Sheet %s repeats more cells than the limit of %s repeated "
                    "cells (max_repeated_cells). %s repeated cells were not "
                    "converted.",
                    table.name,
                    max_repeated_cells,
                    removed,
                )
                # Remove the new trailing empty cells and refresh odfdo's caches.
                table.rstrip(aggressive=True)

            # Add page for this sheet
            page = doc.add_page(page_no=page_no, size=Size(width=0, height=0))

            # Determine content layer based on sheet visibility
            content_layer = self._get_sheet_content_layer(table)

            sheet_group = doc.add_group(
                parent=None,
                label=GroupLabel.SECTION,
                name=f"sheet: {table.name}",
                content_layer=content_layer,
            )

            # Convert table data with provenance
            self._convert_sheet_table(doc, table, sheet_group, page_no, content_layer)

            # Extract images from the sheet
            self._find_images_in_sheet(doc, table, sheet_group, page_no, content_layer)

            # Calculate and set page size based on content
            width, height = self._find_page_size(doc, page_no)
            page.size = Size(width=width, height=height)

            _log.debug("Processed ODS sheet %s as page %s", table.name, page_no)
        return doc

    def _convert_sheet_table(
        self,
        doc: DoclingDocument,
        table: OdfTable,
        parent: NodeItem,
        page_no: int,
        content_layer: ContentLayer | None,
    ) -> None:
        """Convert an ODS table and add it to the document with provenance.

        This method finds all disconnected data regions in the sheet and creates
        separate tables for each. Singleton cells can optionally be treated as text.
        """
        # Find all data tables in the sheet
        data_tables = self._find_data_tables_in_sheet(table)

        treat_singleton_as_text = (
            isinstance(self.options, OdsBackendOptions)
            and self.options.treat_singleton_as_text
        )

        for data_table in data_tables:
            min_row, max_row, min_col, max_col = data_table["bounds"]
            table_data = data_table["data"]
            has_rich_content = _table_region_has_rich_cell(
                table, min_row, max_row, min_col, max_col, self.odf_obj
            )

            # Check if this is a singleton (1x1 table)
            if (
                treat_singleton_as_text
                and len(table_data.table_cells) == 1
                and not has_rich_content
            ):
                # Treat as text item instead of table
                cell = table_data.table_cells[0]
                doc.add_text(
                    text=cell.text,
                    label=DocItemLabel.TEXT,
                    parent=parent,
                    prov=ProvenanceItem(
                        page_no=page_no,
                        charspan=(0, 0),
                        bbox=BoundingBox.from_tuple(
                            (min_col, min_row, max_col + 1, max_row + 1),
                            origin=CoordOrigin.TOPLEFT,
                        ),
                    ),
                    content_layer=content_layer,
                )
            else:
                # Add as table with provenance information
                _add_table_from_odf(
                    doc,
                    table,
                    parent,
                    min_row=min_row,
                    max_row=max_row,
                    min_col=min_col,
                    max_col=max_col,
                    prov=ProvenanceItem(
                        page_no=page_no,
                        charspan=(0, 0),
                        bbox=BoundingBox.from_tuple(
                            (min_col, min_row, max_col + 1, max_row + 1),
                            origin=CoordOrigin.TOPLEFT,
                        ),
                    ),
                    content_layer=content_layer,
                    odf_obj=self.odf_obj,
                    image_loader=self._image_loader,
                )

    def _find_data_tables_in_sheet(
        self, table: OdfTable
    ) -> list[dict[str, tuple[int, int, int, int] | TableData]]:
        """Find all disconnected data tables in an ODS sheet using flood-fill.

        Returns a list of dictionaries, each containing:
        - 'bounds': (min_row, max_row, min_col, max_col)
        - 'data': TableData object
        """
        import collections

        # Get the overall data bounds
        overall_min_row, overall_max_row, overall_min_col, overall_max_col = (
            _find_true_data_bounds(table)
        )

        # Check if we found any data
        if (
            overall_min_row == 0
            and overall_max_row == 0
            and overall_min_col == 0
            and overall_max_col == 0
        ):
            first_cell = table.get_cell("A1")
            if not _odf_cell_has_content(first_cell):
                return []

        GAP_TOLERANCE = cast(OdsBackendOptions, self.options).gap_tolerance
        tables: list[dict[str, tuple[int, int, int, int] | TableData]] = []
        visited: set[tuple[int, int]] = set()

        # Build a map of cell contents for quick lookup
        cell_map: dict[tuple[int, int], bool] = {}
        rows_with_values: set[int] = set()
        blank_spans: list[tuple[int, int, int, int]] = []
        last_row, last_col = 0, 0
        for row_idx, row in enumerate(table.traverse()):
            last_row = row_idx
            for col_idx, cell in enumerate(row.traverse()):
                last_col = max(last_col, col_idx)
                has_value = _odf_cell_has_content(cell)
                if has_value:
                    rows_with_values.add(row_idx)
                elif cell.tag != "table:covered-table-cell":
                    attrs = cell.attributes
                    row_span = _odf_span(attrs, "table:number-rows-spanned")
                    col_span = _odf_span(attrs, "table:number-columns-spanned")
                    if row_span > 1 or col_span > 1:
                        blank_spans.append(
                            (
                                row_idx,
                                row_idx + row_span - 1,
                                col_idx,
                                col_idx + col_span - 1,
                            )
                        )
                cell_map[(row_idx, col_idx)] = (
                    has_value or cell.tag == "table:covered-table-cell"
                )

        # A blank merged range whose rows hold no value is a separator row. It
        # does not connect the tables above and below it.
        for top, bottom, left, right in blank_spans:
            bottom, right = min(bottom, last_row), min(right, last_col)
            if rows_with_values.isdisjoint(range(top, bottom + 1)):
                for r in range(top, bottom + 1):
                    for c in range(left, right + 1):
                        cell_map[(r, c)] = False

        # Helper: Check if a cell has content
        def has_content(r: int, c: int) -> bool:
            if (
                r < overall_min_row
                or r > overall_max_row
                or c < overall_min_col
                or c > overall_max_col
            ):
                return False
            return cell_map.get((r, c), False)

        # Scan for table starts in row-major order. Only cells with content can
        # start a table, so the scan does not walk the empty part of the bounds.
        for ri, ci in sorted(key for key, value in cell_map.items() if value):
            if (ri, ci) in visited:
                continue

            if not has_content(ri, ci):
                continue

            # Found a new table start - use flood fill to find its bounds
            table_cells: set[tuple[int, int]] = set()
            queue = collections.deque([(ri, ci)])
            table_cells.add((ri, ci))

            min_r, max_r = ri, ri
            min_c, max_c = ci, ci

            # Phase 1: Flood Fill
            while queue:
                curr_r, curr_c = queue.popleft()

                # Update bounds
                min_r = min(min_r, curr_r)
                max_r = max(max_r, curr_r)
                min_c = min(min_c, curr_c)
                max_c = max(max_c, curr_c)

                # Check neighbors in 4 directions with gap tolerance
                directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]

                for dr, dc in directions:
                    for step in range(1, GAP_TOLERANCE + 2):
                        nr, nc = curr_r + (dr * step), curr_c + (dc * step)

                        if (nr, nc) in table_cells:
                            break

                        if has_content(nr, nc):
                            table_cells.add((nr, nc))
                            queue.append((nr, nc))
                            break

            # Mark all cells in this table as visited
            visited.update(table_cells)

            # Phase 2: Extract data for this table region
            # Create a sub-table with just this region
            data = _table_data_from_odf(
                table, min_row=min_r, max_row=max_r, min_col=min_c, max_col=max_c
            )

            if data is not None:
                tables.append({"bounds": (min_r, max_r, min_c, max_c), "data": data})

        return tables

    def _find_images_in_sheet(
        self,
        doc: DoclingDocument,
        table: OdfTable,
        parent: NodeItem,
        page_no: int,
        content_layer: ContentLayer | None,
    ) -> None:
        """Find and extract images from an ODS sheet."""
        try:
            # Pictures anchored to a cell are added with that cell. The ones
            # anchored to the sheet itself are in <table:shapes>.
            images = table.get_elements("table:shapes//draw:image")
            for img in images:
                try:
                    image_ref = _image_ref_from_odf_image(
                        self.odf_obj, img, image_loader=self._image_loader
                    )
                    if image_ref is not None:
                        # For now, use a default position
                        anchor = (0, 0, 1, 1)

                        doc.add_picture(
                            parent=parent,
                            image=image_ref,
                            caption=None,
                            prov=ProvenanceItem(
                                page_no=page_no,
                                charspan=(0, 0),
                                bbox=BoundingBox.from_tuple(
                                    anchor, origin=CoordOrigin.TOPLEFT
                                ),
                            ),
                            content_layer=content_layer,
                        )
                except Exception as e:
                    _log.debug(f"Could not extract image from ODS sheet: {e}")
        except Exception as e:
            _log.debug(f"Could not find images in ODS sheet: {e}")

    @staticmethod
    def _find_page_size(doc: DoclingDocument, page_no: int) -> tuple[float, float]:
        """Compute page dimensions from item bounding boxes.

        Width and height are the largest ``r`` and ``b`` bbox values on the
        page, in every content layer. Bboxes count cells from ``(0, 0)``, so
        the extent is the maximum edge.

        Args:
            doc: Document containing converted page items.
            page_no: 1-based page number to measure.

        Returns:
            The (width, height) of the page in cell-index units.
        """
        width: float = 0.0
        height: float = 0.0

        for item, _ in doc.iterate_items(
            traverse_pictures=True,
            page_no=page_no,
            included_content_layers=set(ContentLayer),
        ):
            if not isinstance(item, DocItem):
                continue
            for provenance in item.prov:
                if provenance.page_no != page_no:
                    continue
                width = max(width, provenance.bbox.r)
                height = max(height, provenance.bbox.b)

        return (width, height)

    @staticmethod
    def _get_sheet_content_layer(table: OdfTable) -> ContentLayer | None:
        """Determine if a sheet is hidden and should be marked as invisible."""
        # Check if the table has a display attribute indicating it's hidden
        # ODF uses table:display="false" for hidden sheets
        display = table.get_attribute("table:display")
        if display == "false":
            return ContentLayer.INVISIBLE
        return None
