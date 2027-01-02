# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Readers for the ``sf`` vocabulary an iWork '09 (and earlier) document is written in.

Before 2013 every iWork app wrote a plain XML tree rather than an object graph,
and the parts of that tree which describe content — paragraphs and their runs,
character and list styles, tables, placed images — are spelled the same way in a
Pages document and in a Keynote presentation. They are read once here, leaving
each app's module with only the elements its own namespace adds.
"""

import logging
import zipfile
import zlib
from collections.abc import Callable, Iterator
from typing import NamedTuple, TypeVar
from xml.etree.ElementTree import Element

import defusedxml.ElementTree as ET
from docling_core.types.doc import (
    DocItemLabel,
    Formatting,
    Script,
    TableCell,
    TableData,
)

from docling.backend.iwork.content import (
    LABEL_TYPE_NONE,
    LABEL_TYPE_NUMBER,
    LABEL_TYPE_STRING,
    SCRIPTS,
    Geometry,
    ListLabel,
    ListStyle,
    Paragraph,
    Picture,
    Run,
    build_formatting,
    clean,
    format_bool,
    format_date,
    format_number,
    trim,
)
from docling.backend.iwork.merges import Merge, merge_spans
from docling.exceptions import DocumentLoadError

_log = logging.getLogger(__name__)

_T = TypeVar("_T")


# An index.xml.gz can expand enormously relative to its stored size, so the
# legacy path decompresses incrementally against this ceiling rather than
# trusting the member size that max_total_bytes is computed from.
MAX_LEGACY_XML_BYTES = 100 * 1024 * 1024

SF_NAMESPACE = "http://developer.apple.com/namespaces/sf"

SF_PARAGRAPH = f"{{{SF_NAMESPACE}}}p"

SF_GHOST_TEXT = f"{{{SF_NAMESPACE}}}ghost-text"
SF_GHOST_TEXT_REF = f"{{{SF_NAMESPACE}}}ghost-text-ref"

SF_PLACEHOLDER_TEXT = frozenset({SF_GHOST_TEXT, SF_GHOST_TEXT_REF})
"""Elements holding iWork '09 placeholder text.

It is what the template shows before the author types anything, so it must never
be emitted as document content. A template defines each placeholder once as an
``sf:ghost-text`` and every later paragraph that reuses it holds an
``sf:ghost-text-ref``, which names the original by ``sfa:IDREF`` but carries its
own inline copy of the text — so both have to be pruned, not just the first.
"""

SF_PARAGRAPH_STYLE = f"{{{SF_NAMESPACE}}}paragraphstyle"

SFA_NAMESPACE = "http://developer.apple.com/namespaces/sfa"

SF_ATTR_IDENT = f"{{{SF_NAMESPACE}}}ident"

SF_ATTR_NAME = f"{{{SF_NAMESPACE}}}name"

SF_ATTR_STYLE = f"{{{SF_NAMESPACE}}}style"

SF_ATTR_NUMCOLS = f"{{{SF_NAMESPACE}}}numcols"

SF_ATTR_NUMROWS = f"{{{SF_NAMESPACE}}}numrows"

SF_ATTR_HEADER_ROWS = f"{{{SF_NAMESPACE}}}num-header-rows"

SFA_ATTR_STRING = f"{{{SFA_NAMESPACE}}}s"

SF_TABULAR_MODEL = f"{{{SF_NAMESPACE}}}tabular-model"

SF_GRID = f"{{{SF_NAMESPACE}}}grid"

SF_DATASOURCE = f"{{{SF_NAMESPACE}}}datasource"

SF_CELL_TEXT = f"{{{SF_NAMESPACE}}}ct"

SF_SPAN = f"{{{SF_NAMESPACE}}}span"

SF_CHARACTER_STYLE = f"{{{SF_NAMESPACE}}}characterstyle"

SFA_ATTR_NUMBER = "{http://developer.apple.com/namespaces/sfa}number"

SF_MEDIA = f"{{{SF_NAMESPACE}}}media"

SF_IMAGE = f"{{{SF_NAMESPACE}}}image"

SF_DATA = f"{{{SF_NAMESPACE}}}data"

SF_ATTR_PATH = "path"

SF_MEDIA_ELEMENTS = frozenset({SF_MEDIA, SF_IMAGE})
"""Elements that place an image in an iWork '09 document.

Both wrap an ``sf:data`` naming the container member that holds the bytes, and
neither is descended into once found: the renditions Pages keeps below them all
name the same picture.
"""

SF_GEOMETRY = f"{{{SF_NAMESPACE}}}geometry"

SF_POSITION = f"{{{SF_NAMESPACE}}}position"

SF_SIZE = f"{{{SF_NAMESPACE}}}size"

SFA_ATTR_X = f"{{{SFA_NAMESPACE}}}x"

SFA_ATTR_Y = f"{{{SFA_NAMESPACE}}}y"

SFA_ATTR_W = f"{{{SFA_NAMESPACE}}}w"

SFA_ATTR_H = f"{{{SFA_NAMESPACE}}}h"
"""The iWork '09 vocabulary for where a drawable sits.

An ``sf:geometry`` gives a position and a size, both in points, and the
natural size beside them is the drawable's own rather than the one it was
scaled to, so it is not read.
"""

SF_LIST_STYLE = f"{{{SF_NAMESPACE}}}liststyle"

SF_LIST_LABEL_TYPE = f"{{{SF_NAMESPACE}}}list-label-typeinfo"

SF_TEXT_LABEL = f"{{{SF_NAMESPACE}}}text-label"

SF_ATTR_TYPE = f"{{{SF_NAMESPACE}}}type"

SF_ATTR_FORMAT = f"{{{SF_NAMESPACE}}}format"

SF_ATTR_LIST_LEVEL = f"{{{SF_NAMESPACE}}}list-level"

SF_ATTR_LIST_STYLE = f"{{{SF_NAMESPACE}}}list-style"
"""The iWork '09 vocabulary for lists.

An ``sf:liststyle`` holds one ``sf:list-label-typeinfo`` per rung of a ladder
nine deep, and a paragraph joins the list by naming the style and the rung it
sits on. Rung zero is the unlabelled one ordinary body text sits on, so a
paragraph that names no level is not a list item.
"""

SF_ATTR_PARENT_IDENT = f"{{{SF_NAMESPACE}}}parent-ident"

SF_LIST_STYLE_PROPERTY = f"{{{SF_NAMESPACE}}}listStyle"

SF_LIST_STYLE_REF = f"{{{SF_NAMESPACE}}}liststyle-ref"
"""How a paragraph style hands a list style down to the paragraphs using it.

Pages names the list style on the paragraph itself, but Keynote leaves it to
the theme: a bulleted paragraph names an empty style whose ``sf:parent-ident``
leads, sometimes through several more, to the one carrying the list style in
its property map. Without following that chain a Keynote '09 deck loses every
bullet it has.
"""

MAX_STYLE_INHERITANCE = 8
"""How far to follow ``sf:parent-ident`` before giving up.

A real chain is two or three long. The bound is what keeps a document whose
styles inherit from each other in a circle from looping forever.
"""

SF_LABEL_TYPE_NONE = "none"
"""``sf:list-label-typeinfo`` type that leaves a level unlabelled."""

SF_BULLET_LABEL_TYPES = frozenset({"bullet", "image", "string", "text"})
"""``sf:text-label`` types that draw a fixed marker rather than a number."""

SF_SUPERSCRIPT = f"{{{SF_NAMESPACE}}}superscript"
"""Property-map entry of an '09 character style holding its script setting.

Its number matches the modern ``SuperscriptType``: one raises the text and two
lowers it.
"""

SF_LINK = f"{{{SF_NAMESPACE}}}link"

SF_ATTR_HREF = "href"
"""The iWork '09 vocabulary for hyperlinks.

``href`` is one of the few attributes iWork writes unqualified, so it is read
through :func:`sf_attr` rather than by namespaced name alone.
"""

SF_PROPERTY_LABELS = {
    f"{{{SF_NAMESPACE}}}bold": "bold",
    f"{{{SF_NAMESPACE}}}italic": "italic",
    f"{{{SF_NAMESPACE}}}underline": "underline",
    f"{{{SF_NAMESPACE}}}strikethru": "strikethrough",
}
"""Property-map entries of an iWork '09 character style, as ``Formatting`` names."""

SFA_ATTR_ID = f"{{{SFA_NAMESPACE}}}ID"
"""The identifier iWork '09 gives an element it may refer back to elsewhere."""

SFA_ATTR_IDREF = f"{{{SFA_NAMESPACE}}}IDREF"
"""The identifier one iWork '09 element refers to another by."""

TEXT_CELL = f"{{{SF_NAMESPACE}}}t"
NUMBER_CELL = f"{{{SF_NAMESPACE}}}n"
DATE_CELL = f"{{{SF_NAMESPACE}}}d"
BOOL_CELL = f"{{{SF_NAMESPACE}}}b"
CHECKBOX_CELL = f"{{{SF_NAMESPACE}}}cb"
POPUP_CELL = f"{{{SF_NAMESPACE}}}pm"
FORMULA_CELL = f"{{{SF_NAMESPACE}}}f"
SPANNED_CELL = f"{{{SF_NAMESPACE}}}s"
"""The cell elements a datasource is built from.

Anything else there — ``sf:g`` for an empty cell — holds no value of its own and
only takes up its place in the row. ``sf:s`` stands where a merge has swallowed a
cell.
"""

SF_ATTR_CELL_STEP = f"{{{SF_NAMESPACE}}}ct"
SF_ATTR_ROW_SPAN = f"{{{SF_NAMESPACE}}}row-span"
SF_ATTR_COL_SPAN = f"{{{SF_NAMESPACE}}}col-span"

GRID_STRIDE = 256
"""How many columns apart ``sf:ct`` counts two cells in the same column of two rows."""

SF_ATTR_VALUE = f"{{{SF_NAMESPACE}}}v"
SF_ATTR_CELL_DATE = f"{{{SF_NAMESPACE}}}cell-date"
"""The attributes a number, a checkbox and a date cell keep their value in."""

SF_RESULT = f"{{{SF_NAMESPACE}}}r"
RESULT_NUMBER = f"{{{SF_NAMESPACE}}}rn"
RESULT_TEXT = f"{{{SF_NAMESPACE}}}rt"
RESULT_DATE = f"{{{SF_NAMESPACE}}}rd"
RESULT_BOOL = f"{{{SF_NAMESPACE}}}rb"
"""The cached results a formula cell keeps beside its expression."""

SF_PROXIED_CELL = f"{{{SF_NAMESPACE}}}proxied-cell-ref"
"""The reference a pop-up menu cell makes to the choice that is selected."""


def parse_index(
    archive: zipfile.ZipFile,
    member: str,
    max_total_bytes: int,
    document_hash: str,
    kind: str,
) -> Element:
    """Decompress and parse the index of an iWork '09 document.

    Args:
        archive: The open container.
        member: The name of its index member.
        max_total_bytes: The largest index this is willing to decompress to.
        document_hash: The document's hash, for error messages.
        kind: What the app calls its documents, for error messages.

    Returns:
        The parsed root element.

    Raises:
        DocumentLoadError: If the member cannot be decompressed or parsed.
    """
    raw = archive.read(member)
    if member.endswith(".gz"):
        # max_total_bytes only counts the stored size of a gzipped member, so a
        # small index.xml.gz could otherwise expand without bound. Cap the
        # output instead of using gzip.decompress, which has no limit.
        limit = min(MAX_LEGACY_XML_BYTES, max_total_bytes)
        try:
            decompressor = zlib.decompressobj(wbits=31)
            raw = decompressor.decompress(raw, limit)
            if decompressor.unconsumed_tail:
                raise DocumentLoadError(
                    f"'{member}' in {kind} document with hash {document_hash} "
                    f"expands beyond the {limit} byte limit."
                )
        except zlib.error as exc:
            raise DocumentLoadError(
                f"Could not decompress '{member}' in {kind} document with hash "
                f"{document_hash}."
            ) from exc

    try:
        return ET.fromstring(raw)
    except Exception as exc:
        raise DocumentLoadError(
            f"Could not parse '{member}' in {kind} document with hash {document_hash}."
        ) from exc


class GridCell(NamedTuple):
    """One cell of an '09 datasource, put back onto its grid."""

    row: int
    col: int
    row_span: int
    col_span: int
    element: Element


def legacy_grid_cells(
    datasource: Element, num_rows: int, num_cols: int
) -> list[GridCell]:
    """Put the flat cell list of an '09 table back onto its grid.

    The datasource holds the stored cells in row-major order, and leaves out the
    cells of a sparse row. ``sf:ct`` on a cell says how far it sits from the cell
    before it, counted on a grid of 256 columns. A cell without it sits right
    behind the one before it.

    Args:
        datasource: The ``sf:datasource`` element of the table.
        num_rows: How many rows the grid declares.
        num_cols: How many columns the grid declares.

    Returns:
        The stored cells in document order, without the placeholders of cells
        that a merge has swallowed.
    """
    placed = list(_placed_elements(datasource, num_rows, num_cols))
    spans = merge_spans(
        (
            Merge(
                row,
                col,
                int_attr(element, SF_ATTR_ROW_SPAN) or 1,
                int_attr(element, SF_ATTR_COL_SPAN) or 1,
            )
            for row, col, element in placed
        ),
        num_rows,
        num_cols,
    )
    return [
        GridCell(row, col, *spans.get((row, col), (1, 1)), element)
        for row, col, element in placed
    ]


def _placed_elements(
    datasource: Element, num_rows: int, num_cols: int
) -> Iterator[tuple[int, int, Element]]:
    """Walk a datasource, yielding the row and the column of each stored cell."""
    row = col = 0
    for index, element in enumerate(datasource):
        step = int_attr(element, SF_ATTR_CELL_STEP)
        if step is not None:
            rows_down, col = divmod(col + step, GRID_STRIDE)
            row += rows_down
        elif index:
            col += 1
            if col >= num_cols:
                row, col = row + 1, 0
        if element.tag == SPANNED_CELL:
            continue
        if 0 <= row < num_rows and col < num_cols:
            yield row, col, element


def legacy_table(model: Element) -> TableData | None:
    """Build table data from one ``sf:tabular-model`` of an '09 document.

    The datasource holds one element per stored cell, named for what the cell
    holds: ``sf:t`` for text, ``sf:n`` for a number, and so on.

    Args:
        model: An ``sf:tabular-model`` element.

    Returns:
        The table, or None when its grid or its cells are missing.
    """
    grid = next(iter(model.iter(SF_GRID)), None)
    if grid is None:
        return None

    num_cols = int_attr(grid, SF_ATTR_NUMCOLS)
    num_rows = int_attr(grid, SF_ATTR_NUMROWS)
    header_rows = int_attr(model, SF_ATTR_HEADER_ROWS) or 0
    if not num_cols or not num_rows:
        return None

    source = next(iter(grid.iter(SF_DATASOURCE)), None)
    if source is None:
        return None

    cells = [
        TableCell(
            text=clean(legacy_cell_value(cell.element) or "").strip(),
            row_span=cell.row_span,
            col_span=cell.col_span,
            start_row_offset_idx=cell.row,
            end_row_offset_idx=cell.row + cell.row_span,
            start_col_offset_idx=cell.col,
            end_col_offset_idx=cell.col + cell.col_span,
            column_header=cell.row < header_rows,
        )
        for cell in legacy_grid_cells(source, num_rows, num_cols)
    ]
    if not any(cell.text for cell in cells):
        return None

    return TableData(num_rows=num_rows, num_cols=num_cols, table_cells=cells)


def legacy_cell_value(cell: Element) -> str | None:
    """Render one cell, or None when it holds nothing readable."""
    tag = cell.tag
    if tag == TEXT_CELL:
        return text_value(cell)
    if tag in (NUMBER_CELL, CHECKBOX_CELL, BOOL_CELL):
        value = float_attr(cell, SF_ATTR_VALUE)
        if value is None:
            return None
        return format_number(value) if tag == NUMBER_CELL else format_bool(value)
    if tag == DATE_CELL:
        seconds = float_attr(cell, SF_ATTR_CELL_DATE)
        return format_date(seconds) if seconds is not None else None
    if tag == POPUP_CELL:
        return popup_text(cell)
    if tag == FORMULA_CELL:
        return formula_text(cell)
    # sf:g is an empty cell; it only holds the place its column takes up.
    return None


def text_value(cell: Element) -> str | None:
    """Read a text cell, whose string is an attribute or an inline run."""
    content = cell.find(SF_CELL_TEXT)
    if content is None:
        return None
    text = content.get(SFA_ATTR_STRING)
    if text is None:
        text = "".join(content.itertext())
    return text.strip() or None


def popup_text(cell: Element) -> str | None:
    """Read a pop-up menu cell, which points at whichever choice is selected.

    A choice is a value cell, so a pop-up menu is never followed as one. This
    includes the cell itself. A cell that selected itself, or a chain of nested
    pop-up menus, would otherwise recurse until the whole document failed.
    """
    reference = cell.find(SF_PROXIED_CELL)
    if reference is None:
        return None
    chosen = reference.get(SFA_ATTR_IDREF)
    if chosen is None:
        return None
    for choice in cell.iter():
        if choice.tag != POPUP_CELL and choice.get(SFA_ATTR_ID) == chosen:
            return legacy_cell_value(choice)
    return None


def formula_text(cell: Element) -> str | None:
    """Read a formula cell's cached result rather than its expression.

    Docling records what the document shows, and what a formula cell shows is the
    value iWork last computed for it, which it caches beside the formula.
    """
    result = cell.find(SF_RESULT)
    if result is None:
        return None
    for value in result:
        if value.tag == RESULT_NUMBER:
            number = float_attr(value, SF_ATTR_VALUE)
            return format_number(number) if number is not None else None
        if value.tag == RESULT_TEXT:
            return text_value(value)
        if value.tag == RESULT_DATE:
            seconds = float_attr(value, SF_ATTR_CELL_DATE)
            return format_date(seconds) if seconds is not None else None
        if value.tag == RESULT_BOOL:
            flag = float_attr(value, SF_ATTR_VALUE)
            return format_bool(flag) if flag is not None else None
    return None


def legacy_picture(media: Element, archive: zipfile.ZipFile) -> Picture | None:
    """Read an '09 image, whose bytes are a member of the container.

    Args:
        media: An ``sf:media`` or ``sf:image`` element.
        archive: The open ``.pages`` container.

    Returns:
        The picture, or None when the element names no stored data.
    """
    for data in media.iter(SF_DATA):
        path = sf_attr(data, SF_ATTR_PATH)
        if not path:
            continue
        try:
            return Picture(archive.read(path), path)
        except KeyError:
            _log.debug("iWork image data member %s is missing", path)
            return Picture(None, path)
    return None


def legacy_geometry(element: Element) -> Geometry | None:
    """Read where an iWork '09 drawable sits, from its ``sf:geometry``.

    Args:
        element: The drawable to read.

    Returns:
        The geometry, or None when the drawable carries none — which is what
        an element that merely refers to a positioned one looks like.
    """
    geometry = next(iter(element.iter(SF_GEOMETRY)), None)
    if geometry is None:
        return None

    position = next(iter(geometry.iter(SF_POSITION)), None)
    if position is None:
        return None
    left = float_attr(position, SFA_ATTR_X)
    top = float_attr(position, SFA_ATTR_Y)
    if left is None or top is None:
        return None

    size = next(iter(geometry.iter(SF_SIZE)), None)
    width = float_attr(size, SFA_ATTR_W) if size is not None else None
    height = float_attr(size, SFA_ATTR_H) if size is not None else None
    return Geometry(left, top, width or 0.0, height or 0.0)


def float_attr(element: Element, name: str) -> float | None:
    """Read a measurement attribute, tolerating absent or malformed values."""
    raw = element.get(name)
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def sf_attr(element: Element, name: str) -> str | None:
    """Read an attribute iWork '09 may or may not have qualified.

    Most attributes carry the ``sf`` namespace, but a few — ``href`` on
    ``sf:link`` among them — are written unqualified, and which spelling a
    document uses varies with the release that wrote it.

    Args:
        element: The element to read.
        name: The local name of the attribute.

    Returns:
        The attribute's value under either spelling, or None.
    """
    return element.get(f"{{{SF_NAMESPACE}}}{name}") or element.get(name)


def int_attr(element: Element, name: str) -> int | None:
    """Read an integer attribute, tolerating absent or malformed values."""
    raw = element.get(name)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def legacy_runs(
    paragraph: Element, character_styles: dict[str | None, Formatting | None]
) -> tuple[Run, ...]:
    """Build the runs of an iWork '09 paragraph.

    ``sf:span`` carries the character style, so the paragraph is walked span by
    span rather than flattened. Template placeholder text is skipped, as
    ``itertext()`` would otherwise emit what the template displays before the
    author types anything.

    Walked with an explicit stack: nesting depth is attacker-controlled, and a
    recursive walk exhausts the interpreter stack on a deeply nested document.

    Args:
        paragraph: An ``sf:p`` element.
        character_styles: Character style formatting, keyed by style identifier.

    Returns:
        The paragraph's non-empty runs, in document order.
    """
    runs: list[Run] = []
    # (element, formatting in force, link in force, whether this emits the tail)
    stack: list[tuple[Element, Formatting | None, str | None, bool]] = [
        (paragraph, None, None, False)
    ]

    while stack:
        element, formatting, link, want_tail = stack.pop()

        if want_tail:
            if element.tail:
                runs.append(Run(clean(element.tail), formatting, link))
            continue

        if element.text:
            runs.append(Run(clean(element.text), formatting, link))

        # Push in reverse so children pop in document order. A child's tail sits
        # outside it, so it keeps the parent's formatting.
        for child in reversed(list(element)):
            stack.append((child, formatting, link, True))
            if child.tag in SF_PLACEHOLDER_TEXT:
                continue
            inherited = formatting
            if child.tag == SF_SPAN:
                inherited = character_styles.get(child.get(SF_ATTR_STYLE), formatting)
            nested = link
            if child.tag == SF_LINK:
                nested = sf_attr(child, SF_ATTR_HREF) or link
            stack.append((child, inherited, nested, False))

    return trim(runs)


def legacy_styles(
    root: Element, tag: str, decode: Callable[[Element], _T]
) -> dict[str | None, _T]:
    """Read one kind of iWork '09 style, keyed by every name it answers to.

    A paragraph or a span names its style through ``sf:style``, and what it puts
    there is sometimes the style's ``sf:ident`` and sometimes its ``sfa:ID``.
    Both are indexed so a reference resolves either way; a style that carries
    neither cannot be referenced at all and is skipped.

    Args:
        root: The parsed ``index.xml`` root element.
        tag: The style element to collect.
        decode: Reads one style element into the value to key.

    Returns:
        The decoded styles, keyed by identifier.
    """
    styles: dict[str | None, _T] = {}
    for element in root.iter(tag):
        keys = [element.get(SF_ATTR_IDENT), element.get(SFA_ATTR_ID)]
        if not any(keys):
            continue
        value = decode(element)
        for key in keys:
            if key:
                styles.setdefault(key, value)
    return styles


def legacy_list_styles(root: Element) -> dict[str, ListStyle]:
    """Read the ``sf:liststyle`` definitions of an '09 document by identifier.

    Args:
        root: The parsed ``index.xml`` root element.

    Returns:
        The label ladder of every named list style, keyed by its identifier.
    """
    styles: dict[str, ListStyle] = {}

    for element in root.iter(SF_LIST_STYLE):
        keys = [element.get(SF_ATTR_IDENT), element.get(SFA_ATTR_ID)]
        if not any(key and key not in styles for key in keys):
            continue

        label_types: list[int] = []
        strings: list[str] = []
        for level in element.iter(SF_LIST_LABEL_TYPE):
            if level.get(SF_ATTR_TYPE) == SF_LABEL_TYPE_NONE:
                label_types.append(LABEL_TYPE_NONE)
                strings.append("")
                continue
            text_label = next(iter(level.iter(SF_TEXT_LABEL)), None)
            kind = text_label.get(SF_ATTR_TYPE) if text_label is not None else None
            if kind is not None and kind not in SF_BULLET_LABEL_TYPES:
                # Anything else names a numbering sequence: decimal, upper-roman,
                # lower-alpha and the rest, which Pages counts rather than draws.
                label_types.append(LABEL_TYPE_NUMBER)
                strings.append("")
                continue
            label_types.append(LABEL_TYPE_STRING)
            strings.append(
                (text_label.get(SF_ATTR_FORMAT) or "") if text_label is not None else ""
            )

        style = ListStyle(tuple(label_types), tuple(strings))
        for key in keys:
            if key:
                styles.setdefault(key, style)

    return styles


def legacy_inherited_lists(root: Element) -> dict[str, str]:
    """Map each paragraph style to the list style it ends up carrying.

    A style that does not carry one inherits whatever its parent carries, so
    the chains are walked once here and flattened into a single lookup rather
    than followed again for every paragraph.

    Args:
        root: The parsed index root element.

    Returns:
        The identifier of the list style in force, keyed by every name the
        paragraph style using it answers to.
    """
    styles: dict[str, Element] = {}
    for element in root.iter(SF_PARAGRAPH_STYLE):
        for key in (element.get(SF_ATTR_IDENT), element.get(SFA_ATTR_ID)):
            if key:
                styles.setdefault(key, element)

    resolved: dict[str, str] = {}
    for key, element in styles.items():
        current: Element | None = element
        for _ in range(MAX_STYLE_INHERITANCE):
            if current is None:
                break
            named = own_list_style(current)
            if named is not None:
                resolved[key] = named
                break
            parent = current.get(SF_ATTR_PARENT_IDENT)
            current = styles.get(parent) if parent else None
    return resolved


def own_list_style(style: Element) -> str | None:
    """Read the list style one paragraph style names, ignoring what it inherits."""
    for named in style.iter(SF_LIST_STYLE_PROPERTY):
        for reference in named.iter(SF_LIST_STYLE_REF):
            identifier = reference.get(SFA_ATTR_IDREF)
            if identifier:
                return identifier
    return None


def legacy_list_label(
    paragraph: Element,
    list_styles: dict[str, ListStyle],
    inherited: dict[str, str] | None = None,
) -> ListLabel | None:
    """Return how an '09 paragraph is labelled as a list item, if it is one.

    Args:
        paragraph: An ``sf:p`` element.
        list_styles: The document's list styles, keyed by identifier.
        inherited: The list style each paragraph style ends up carrying, for the
            apps that leave it off the paragraph. None means only what the
            paragraph names itself is considered.

    Returns:
        The label, or None when the paragraph reaches no list style or the style
        leaves its rung unlabelled.
    """
    named = paragraph.get(SF_ATTR_LIST_STYLE)
    if named is None and inherited is not None:
        named = inherited.get(paragraph.get(SF_ATTR_STYLE) or "")

    style = list_styles.get(named or "")
    if style is None:
        return None

    # sf:list-level is the rung of the style's ladder, counted from the
    # unlabelled one ordinary body text sits on; a paragraph that names no level
    # is on that rung. Docling counts nesting from the first labelled rung
    # instead, so the depth is one less.
    rung = int_attr(paragraph, SF_ATTR_LIST_LEVEL) or 0
    label = style.label(rung)
    if label is None:
        return None
    return label._replace(depth=max(rung - 1, 0))


def legacy_formatting(style: Element) -> Formatting | None:
    """Read an iWork '09 character style's property map as a ``Formatting``."""
    active: set[str] = set()
    script: Script | None = None

    for element in style.iter():
        number = next(
            (
                child.get(SFA_ATTR_NUMBER)
                for child in element
                if child.get(SFA_ATTR_NUMBER) is not None
            ),
            None,
        )
        if number in (None, "0"):
            continue

        label = SF_PROPERTY_LABELS.get(element.tag)
        if label is not None:
            active.add(label)
        elif element.tag == SF_SUPERSCRIPT and number is not None:
            script = SCRIPTS.get(as_int(number))

    return build_formatting(active, script)


class Styles(NamedTuple):
    """The style lookups a drawable's text is read against.

    They are built once for the whole document and carried down to every
    paragraph, since the text of a slide or a sheet is styled from the theme
    rather than from anything the drawable itself holds.
    """

    characters: dict[str | None, Formatting | None]
    lists: dict[str, ListStyle]
    inherited: dict[str, str]


def legacy_text_styles(root: Element) -> Styles:
    """Read the character and list styles of an iWork '09 document once."""
    return Styles(
        characters=legacy_styles(root, SF_CHARACTER_STYLE, legacy_formatting),
        lists=legacy_list_styles(root),
        inherited=legacy_inherited_lists(root),
    )


def element_paragraphs(
    element: Element, label: DocItemLabel, styles: Styles
) -> list[Paragraph]:
    """Read the paragraphs of a placeholder, a text box or the presenter notes.

    Args:
        element: The element holding the text.
        label: The label to give every paragraph of it.
        styles: The document's style lookups.

    Returns:
        The non-empty paragraphs, in document order.
    """
    paragraphs: list[Paragraph] = []
    for para in element.iter(SF_PARAGRAPH):
        runs = legacy_runs(para, styles.characters)
        if not runs:
            continue
        list_label = legacy_list_label(para, styles.lists, styles.inherited)
        paragraphs.append(Paragraph(runs, label, None, list_label))
    return paragraphs


def as_int(number: str) -> int:
    """Read an iWork property number, which may be written as a float."""
    try:
        return int(float(number))
    except ValueError:
        return 0
