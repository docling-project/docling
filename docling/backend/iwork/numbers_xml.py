# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Reader for the ``index.xml`` of an iWork '09 (or earlier) Numbers document.

Everything the spreadsheet shows sits inside an ``ls:workspace``, one per sheet.
The rest of the file also carries the tables and charts of the template the
document was made from, which the spreadsheet never draws, so the workspaces are
what is walked rather than the document as a whole.

Two things are stored more indirectly than they look. A table's datasource holds
only the cells a row actually uses, with no coordinates on them, so the grid's
occupancy counts are what put them back; and a chart bound to a table keeps the
values it last plotted in a property list of its own rather than inline.
"""

import logging
import plistlib
import zipfile
from xml.etree.ElementTree import Element

from docling_core.types.doc import DocItemLabel

from docling.backend.iwork.charts import LEGACY_CHART_TYPES, ChartType
from docling.backend.iwork.content import Block, Chart, ChartKind, ChartSeries
from docling.backend.iwork.legacy import (
    SF_ATTR_HEADER_ROWS,
    SF_ATTR_NAME,
    SF_ATTR_NUMCOLS,
    SF_ATTR_NUMROWS,
    SF_DATASOURCE,
    SF_GRID,
    SF_MEDIA_ELEMENTS,
    SF_NAMESPACE,
    SF_PARAGRAPH,
    SF_TABULAR_MODEL,
    SFA_NAMESPACE,
    SPANNED_CELL,
    Styles,
    element_paragraphs,
    int_attr,
    legacy_cell_value,
    legacy_geometry,
    legacy_picture,
    legacy_text_styles,
    parse_index,
)
from docling.backend.iwork.numbers_content import (
    MAX_TABLE_CELLS,
    Cell,
    Comment,
    PlacedChart,
    PlacedPicture,
    PlacedText,
    Sheet,
    Table,
    sheet_order,
)

_log = logging.getLogger(__name__)

NUMBERS_KIND = "Numbers"
"""What Numbers calls its documents, for the error messages of a shared reader."""

LS_NAMESPACE = "http://developer.apple.com/namespaces/ls"

LS_WORKSPACE = f"{{{LS_NAMESPACE}}}workspace"
LS_ATTR_WORKSPACE_NAME = f"{{{LS_NAMESPACE}}}workspace-name"
LS_PAGE_INFO = f"{{{LS_NAMESPACE}}}page-info"

SF_TABULAR_INFO = f"{{{SF_NAMESPACE}}}tabular-info"
SF_ROWS = f"{{{SF_NAMESPACE}}}rows"
SF_GRID_ROW = f"{{{SF_NAMESPACE}}}grid-row"
SF_COLUMNS = f"{{{SF_NAMESPACE}}}columns"
SF_GRID_COLUMN = f"{{{SF_NAMESPACE}}}grid-column"
SF_CHART_INFO = f"{{{SF_NAMESPACE}}}chart-info"
SF_CHART_MODEL = f"{{{SF_NAMESPACE}}}formula-chart-model"
SF_CHART_NAME = f"{{{SF_NAMESPACE}}}chart-name"
SF_CHART_COLUMN_NAMES = f"{{{SF_NAMESPACE}}}chart-column_names"
SF_CHART_ROW_NAMES = f"{{{SF_NAMESPACE}}}chart-row_names"
SF_ENTITY_ID = f"{{{SF_NAMESPACE}}}entity-id"
SF_STICKY_NOTE = f"{{{SF_NAMESPACE}}}sticky-note"
SF_SHAPE = f"{{{SF_NAMESPACE}}}shape"
SF_LAYERS = f"{{{SF_NAMESPACE}}}layers"
SF_LAYER = f"{{{SF_NAMESPACE}}}layer"
SF_DRAWABLES = f"{{{SF_NAMESPACE}}}drawables"

SHEET_DRAWABLES = f"{LS_PAGE_INFO}/{SF_LAYERS}/{SF_LAYER}/{SF_DRAWABLES}"
"""Path from a workspace to the lists of what its sheet draws.

A picture and a text box are read only from these lists, as on a Keynote '09
slide. Renditions that an image keeps below it are not read as pictures of their
own.
"""

SF_ATTR_HEADER_COLS = f"{{{SF_NAMESPACE}}}num-header-columns"
SF_ATTR_CELL_COUNT = f"{{{SF_NAMESPACE}}}nc"
SF_ATTR_COL_SPAN = f"{{{SF_NAMESPACE}}}col-span"
SF_ATTR_CHART_TYPE = f"{{{SF_NAMESPACE}}}chart-type"
SF_ATTR_CHART_DIRECTION = f"{{{SF_NAMESPACE}}}chart-direction"

SERIES_BY_ROW = 0
"""``sf:chart-direction`` of a chart plotting each of its rows as a series.

1 plots each column instead, which is also how a chart that does not say is
read. A pie draws a wedge per series, and the one in the Tika fixtures says 0
and is drawn with a wedge per row in the thumbnail Numbers saved beside it; the
3D area chart beside it says 1 and draws a legend entry per column.
"""

SFA_ATTR_TEXT = f"{{{SFA_NAMESPACE}}}string"

CHART_SHARE_SUFFIX = ".chrtshr"
"""Extension of the member holding one chart's cached data.

A chart bound to a table keeps its ``sf:chart-data`` empty and its numbers in a
property list of its own, named after the chart's entity id. That is the only
place the plotted values survive when the chart is read without recomputing its
formula.
"""

SHARE_COLUMNS_KEY = "columns"
SHARE_ROWS_KEY = "rows"
SHARE_ROW_NAME_KEY = "rowName"
SHARE_ROW_VALUES_KEY = "rowValues"
"""Keys of a chart share: its series, and one entry per category."""


def read_content(
    archive: zipfile.ZipFile,
    member: str,
    max_total_bytes: int,
    max_file_bytes: int,
    document_hash: str,
) -> list[Sheet]:
    """Read the sheets of an iWork '09 document out of its ``index.xml``.

    Args:
        archive: The open ``.numbers`` container, which also holds the chart data
            and the image data.
        member: The name of its index member.
        max_total_bytes: The largest index this is willing to decompress to.
        max_file_bytes: The largest chart share this is willing to read.
        document_hash: The document's hash, for error messages.

    Returns:
        The document's sheets, in document order.

    Raises:
        DocumentLoadError: If the index cannot be decompressed or parsed.
    """
    root = parse_index(archive, member, max_total_bytes, document_hash, NUMBERS_KIND)
    shares = read_chart_shares(archive, max_file_bytes)
    styles = legacy_text_styles(root)

    sheets: list[Sheet] = []
    for workspace in root.iter(LS_WORKSPACE):
        tables = [
            table
            for info in workspace.iter(SF_TABULAR_INFO)
            if (table := read_table(info)) is not None
        ]
        charts = [
            chart
            for info in workspace.iter(SF_CHART_INFO)
            if (chart := read_chart(info, shares)) is not None
        ]
        pictures = [
            picture
            for drawables in workspace.iterfind(SHEET_DRAWABLES)
            for drawable in drawables
            if (picture := read_picture(drawable, archive)) is not None
        ]
        texts = [
            text
            for drawables in workspace.iterfind(SHEET_DRAWABLES)
            for drawable in drawables
            if (text := read_text(drawable, styles)) is not None
        ]
        comments = [
            comment
            for note in workspace.iter(SF_STICKY_NOTE)
            if (comment := read_comment(note)) is not None
        ]
        tables.sort(key=sheet_order)
        charts.sort(key=sheet_order)
        pictures.sort(key=sheet_order)
        texts.sort(key=sheet_order)
        comments.sort(key=sheet_order)
        sheets.append(
            Sheet(
                name=workspace.get(LS_ATTR_WORKSPACE_NAME) or "",
                tables=tables,
                charts=charts,
                pictures=pictures,
                texts=texts,
                comments=comments,
            )
        )
    return sheets


def read_chart_shares(archive: zipfile.ZipFile, max_file_bytes: int) -> dict[str, dict]:
    """Read the cached data of every chart in the container.

    Args:
        archive: The open ``.numbers`` container.
        max_file_bytes: The largest share this is willing to read.

    Returns:
        One property list per chart, keyed by the chart's entity id. A share that
        is missing or unreadable is left out rather than failing the document,
        since the chart still has its names without it.
    """
    shares: dict[str, dict] = {}
    for info in archive.infolist():
        if not info.filename.endswith(CHART_SHARE_SUFFIX):
            continue
        if info.file_size > max_file_bytes:
            _log.warning(
                "Skipping chart data '%s': %d bytes exceeds max_file_bytes.",
                info.filename,
                info.file_size,
            )
            continue
        try:
            share = plistlib.loads(archive.read(info))
        except Exception:
            _log.debug("Could not read chart data '%s'.", info.filename)
            continue
        if isinstance(share, dict):
            shares[info.filename[: -len(CHART_SHARE_SUFFIX)]] = share
    return shares


def read_table(info: Element) -> Table | None:
    """Build one table from an ``sf:tabular-info``."""
    model = info.find(SF_TABULAR_MODEL)
    if model is None:
        return None
    grid = model.find(SF_GRID)
    if grid is None:
        return None

    num_rows = int_attr(grid, SF_ATTR_NUMROWS) or 0
    num_cols = int_attr(grid, SF_ATTR_NUMCOLS) or 0
    if num_rows <= 0 or num_cols <= 0:
        return None
    if num_rows * num_cols > MAX_TABLE_CELLS:
        _log.warning(
            "Skipping a Numbers table declaring %d rows by %d columns.",
            num_rows,
            num_cols,
        )
        return None

    return Table(
        name=model.get(SF_ATTR_NAME) or "",
        num_rows=num_rows,
        num_cols=num_cols,
        header_rows=int_attr(model, SF_ATTR_HEADER_ROWS) or 0,
        header_cols=int_attr(model, SF_ATTR_HEADER_COLS) or 0,
        cells=read_cells(grid, num_rows, num_cols),
        geometry=legacy_geometry(info),
    )


def read_cells(grid: Element, num_rows: int, num_cols: int) -> list[Cell]:
    """Place a datasource's flat cell list back onto its grid.

    The datasource holds one element per stored cell, in row-major order and with
    no coordinates of its own; what puts them back is the occupancy counts on the
    grid lines. Each ``sf:grid-row`` says how many of the entries belong to that
    row, and each ``sf:grid-column`` how many rows store anything in that column
    — which is what places the entries of a row that does not fill it: a column
    whose quota is already spent is skipped over rather than written to, so a
    sparse row lands where the spreadsheet shows it instead of packing left.

    Two elements are counted differently from the rest. A cell with
    ``sf:col-span`` takes up every column it covers, and an ``sf:s`` placeholder,
    which stands where a merge has swallowed a cell, takes up its column without
    ever having been counted in that column's quota. A merge reaching down into
    later rows is left as the one cell that starts it, since a row on its own does
    not say how far down it goes.

    Args:
        grid: The table's ``sf:grid`` element.
        num_rows: How many rows the grid declares.
        num_cols: How many columns the grid declares.

    Returns:
        The cells that hold a value, in document order.
    """
    datasource = grid.find(SF_DATASOURCE)
    rows = grid.find(SF_ROWS)
    if datasource is None or rows is None:
        return []

    entries = list(datasource)
    quotas = column_quotas(grid, num_cols, len(entries))
    cells: list[Cell] = []
    consumed = 0

    for row_index, row in enumerate(rows.iter(SF_GRID_ROW)):
        if row_index >= num_rows:
            break
        count = max(0, int_attr(row, SF_ATTR_CELL_COUNT) or 0)
        cells.extend(
            place_row(entries[consumed : consumed + count], row_index, num_cols, quotas)
        )
        consumed += count

    return cells


def place_row(
    entries: list[Element],
    row_index: int,
    num_cols: int,
    quotas: list[int] | None,
) -> list[Cell]:
    """Lay one row's entries across the grid, spending each column's quota."""
    cells: list[Cell] = []
    column = 0

    for entry in entries:
        if entry.tag == SPANNED_CELL:
            # Stands where a merge has swallowed a cell: it holds the column but
            # was never counted against that column's quota.
            column += 1
            continue

        if quotas is not None:
            while column < num_cols and quotas[column] == 0:
                column += 1
        if column >= num_cols:
            break

        col_span = min(
            max(1, int_attr(entry, SF_ATTR_COL_SPAN) or 1), num_cols - column
        )
        if quotas is not None:
            for spanned in range(column, column + col_span):
                quotas[spanned] -= 1

        text = legacy_cell_value(entry)
        if text:
            cells.append(Cell(row=row_index, col=column, text=text, col_span=col_span))
        column += col_span

    return cells


def column_quotas(grid: Element, num_cols: int, entry_count: int) -> list[int] | None:
    """Read how many entries each column stores, or None when they do not add up.

    The counts only place cells if they describe the datasource that is actually
    there, so a document whose totals disagree with it falls back to laying each
    row out from its first column.

    Args:
        grid: The table's ``sf:grid`` element.
        num_cols: How many columns the grid declares.
        entry_count: How many entries the datasource holds.

    Returns:
        One remaining count per column, or None when they cannot be trusted.
    """
    columns = grid.find(SF_COLUMNS)
    if columns is None:
        return None

    quotas = [
        max(0, int_attr(column, SF_ATTR_CELL_COUNT) or 0)
        for column in columns.iter(SF_GRID_COLUMN)
    ]
    if len(quotas) != num_cols or sum(quotas) > entry_count:
        return None
    return quotas


def read_chart(info: Element, shares: dict[str, dict]) -> PlacedChart | None:
    """Build one chart from an ``sf:chart-info``, and say where it sits.

    A chart bound to a table leaves ``sf:chart-data`` empty and keeps the values
    it last plotted in a share of its own, so the names come from the chart and
    the numbers from the share.

    The share is laid out the way the chart's data is, a row per row name with
    a value in every column, and ``sf:chart-direction`` says whether the rows or
    the columns are the series; the others are the categories.

    Args:
        info: The chart element.
        shares: The cached chart data, keyed by chart entity id.

    Returns:
        The chart and its frame, or None when it names neither a row nor a
        column.
    """
    row_names = strings(info.find(f".//{SF_CHART_ROW_NAMES}"))
    column_names = strings(info.find(f".//{SF_CHART_COLUMN_NAMES}"))
    rows: list[list[float | None]] = []

    entity = info.find(f".//{SF_ENTITY_ID}")
    key = entity.get(SFA_ATTR_TEXT) if entity is not None else None
    share = shares.get(key or "")
    if share is not None:
        # The share is what the chart last drew, so where the two disagree — a
        # stale name left behind in the element, say — the share wins.
        shared_names = [str(name) for name in share.get(SHARE_COLUMNS_KEY, [])]
        if shared_names:
            column_names = shared_names
        shared_rows = share.get(SHARE_ROWS_KEY) or []
        if shared_rows:
            row_names = [str(row.get(SHARE_ROW_NAME_KEY, "")) for row in shared_rows]
            rows = [points(row) for row in shared_rows]

    if not row_names and not column_names:
        return None

    model = info.find(f".//{SF_CHART_MODEL}")
    if model is not None and int_attr(model, SF_ATTR_CHART_DIRECTION) == SERIES_BY_ROW:
        categories = column_names
        series = tuple(
            ChartSeries(
                name,
                tuple(
                    _point_of(rows, row, column) for column in range(len(categories))
                ),
            )
            for row, name in enumerate(row_names)
        )
    else:
        categories = row_names
        series = tuple(
            ChartSeries(
                name,
                tuple(_point_of(rows, row, column) for row in range(len(categories))),
            )
            for column, name in enumerate(column_names)
        )

    chart_type = LEGACY_CHART_TYPES.get(
        int_attr(info, SF_ATTR_CHART_TYPE) or 0, ChartType(ChartKind.OTHER)
    )
    return PlacedChart(
        chart=Chart(
            kind=chart_type.kind,
            title=legacy_chart_title(info),
            categories=tuple(categories),
            series=series,
            stacked=chart_type.stacked,
        ),
        geometry=legacy_geometry(info),
    )


def legacy_chart_title(info: Element) -> str | None:
    """Read the title a chart shows, or None when it shows none."""
    name = info.find(f".//{SF_CHART_NAME}")
    if name is None:
        return None
    return (name.get(SFA_ATTR_TEXT) or "").strip() or None


def _point_of(rows: list[list[float | None]], row: int, column: int) -> float | None:
    """Read one plotted value out of the share's rows."""
    if row >= len(rows):
        return None
    values = rows[row]
    return values[column] if column < len(values) else None


def points(row: dict) -> list[float | None]:
    """Read one row's plotted values, leaving the gaps empty."""
    return [
        float(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else None
        for value in row.get(SHARE_ROW_VALUES_KEY, [])
    ]


def strings(container: Element | None) -> list[str]:
    """Read a list of ``sf:string`` children as plain text."""
    if container is None:
        return []
    return [child.get(SFA_ATTR_TEXT) or "" for child in container]


def read_picture(drawable: Element, archive: zipfile.ZipFile) -> PlacedPicture | None:
    """Build one picture from a drawable of a sheet, and say where it sits.

    Args:
        drawable: One element of the drawables of the sheet.
        archive: The open ``.numbers`` container, which holds the image data.

    Returns:
        The picture and its frame, or None when the drawable is not an
        ``sf:media`` or ``sf:image`` or names no data.
    """
    if drawable.tag not in SF_MEDIA_ELEMENTS:
        return None
    picture = legacy_picture(drawable, archive)
    if picture is None:
        return None
    return PlacedPicture(picture=picture, geometry=legacy_geometry(drawable))


def read_text(drawable: Element, styles: Styles) -> PlacedText | None:
    """Build the text of one shape or text box on a sheet, and say where it sits.

    Its paragraphs are body text whatever paragraph style they use, as the 2013
    reader reads them.

    Args:
        drawable: One element of the drawables of the sheet.
        styles: The document's style lookups.

    Returns:
        The text and the shape's frame, or None when the drawable is not an
        ``sf:shape`` or holds no text.
    """
    if drawable.tag != SF_SHAPE:
        return None
    blocks: list[Block] = [*element_paragraphs(drawable, DocItemLabel.TEXT, styles)]
    if not blocks:
        return None
    return PlacedText(blocks=blocks, geometry=legacy_geometry(drawable))


def read_comment(note: Element) -> Comment | None:
    """Build one comment from an ``sf:sticky-note``.

    The note keeps its text and nothing else: iWork '09 recorded neither who
    wrote a sticky note nor when.
    """
    text = "\n".join(
        line
        for paragraph in note.iter(SF_PARAGRAPH)
        if (line := "".join(paragraph.itertext()).strip())
    )
    if not text:
        return None
    return Comment(text=text, author="", timestamp=None, geometry=legacy_geometry(note))
