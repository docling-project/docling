# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Reader for the object graph of a Numbers 3+ (2013 onwards) document.

The route through the graph is short: ``TN.DocumentArchive`` lists the sheets,
each ``TN.SheetArchive`` lists what is drawn on it, and every drawable read is a
table, a chart, a picture, a shape holding text or a sticky note. Tables
themselves are the same ``TST`` archives Pages embeds, so
:mod:`docling.backend.iwork.tables` reads them; what is added here is everything
around them — the sheets, the frames that position them, and the pictures a
spreadsheet cell holds that a Pages cell never does.

Only the message and field numbers are format knowledge; the container layer
lives in :mod:`docling.backend.iwork.iwa`.
"""

import logging
import struct
import zipfile
from datetime import datetime

from docling_core.types.doc import DocItemLabel

from docling.backend.iwork import archives, cells
from docling.backend.iwork.archives import IWAReader, drawable_geometry, read_objects
from docling.backend.iwork.charts import TSCH_CHART_DRAWABLE, iwa_chart
from docling.backend.iwork.content import Geometry, moment, titled
from docling.backend.iwork.iwa import IWAObject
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
from docling.exceptions import DocumentLoadError

_log = logging.getLogger(__name__)

NUMBERS_KIND = "Numbers"
"""What Numbers calls its documents, for the error messages of a shared reader."""

TN_DOCUMENT_ARCHIVE = 1
"""Message type of ``TN.DocumentArchive``, the root of a Numbers document."""

TN_SHEET_ARCHIVE = 2
"""Message type of ``TN.SheetArchive``, one tab of the document."""


TN_COMMENT_INFO = 2014
"""Message type of the archive placing a comment on a sheet.

Numbers calls these sticky notes. A comment anchored to a cell is stored in a
list beside the table instead, and is not read.
"""

PICTURE_DRAWABLES = frozenset({archives.TSD_IMAGE, archives.TSD_GROUP})
"""Message types of the drawables a sheet's pictures are read from.

A group is read for the pictures in it, as Pages and Keynote read one.
"""

TSK_ANNOTATION = 3056
"""Message type of the annotation a comment archive points at."""

TSK_AUTHOR = 212
"""Message type of the author archive an annotation is attributed to."""

DOCUMENT_SHEETS_FIELD = 1
"""Field of ``TN.DocumentArchive`` listing its sheets."""

SHEET_NAME_FIELD = 1

SHEET_DRAWABLES_FIELD = 2
"""Fields of ``TN.SheetArchive``: its name, and what is drawn on it."""

INFO_SUPER_FIELD = 1

INFO_MODEL_FIELD = 2
"""Fields of ``TST.TableInfoArchive``: its drawable super, and its table."""

TABLE_NAME_FIELD = 8

TABLE_HEADER_COLS_FIELD = 10
"""Fields of ``TST.TableModelArchive`` a Pages table has no use for.

Numbers names every table and can freeze columns as well as rows, so both are
read here rather than in the shared table layer.
"""

STORE_STYLES_FIELD = 5
"""Field of a table's data store referencing its list of cell styles."""

STYLE_ENTRY_REFERENCE_FIELD = 4
"""Field of a style list entry referencing the style."""

TST_CELL_STYLE = 6004
"""Message type of ``TST.CellStyleArchive``, the style of one or more cells."""

CELL_STYLE_PROPERTIES_FIELD = 11

CELL_PROPERTIES_FILL_FIELD = 1

FILL_IMAGE_FIELD = 3

IMAGE_FILL_DATA_FIELD = 6
"""Fields leading from a cell style to the data of the image it fills cells with.

The route is the cell properties of the style, then their fill, then the image
fill, then a ``TSP.DataReference``. A fill that is a colour or a gradient has no
image fill.
"""

DRAWABLE_GEOMETRY_FIELD = 1

GEOMETRY_POSITION_FIELD = 1

GEOMETRY_SIZE_FIELD = 2

POINT_X_FIELD = 1

POINT_Y_FIELD = 2
"""Fields leading from a drawable to where it sits on the sheet, in points."""

COMMENT_ANNOTATION_FIELD = 2

ANNOTATION_TEXT_FIELD = 1

ANNOTATION_TIME_FIELD = 2

ANNOTATION_AUTHOR_FIELD = 3

AUTHOR_NAME_FIELD = 1
"""Fields leading from a comment archive to its text, date and author."""


class NumbersReader(IWAReader):
    """Reads the parts of a spreadsheet that the shared reader leaves to an app.

    A sheet lists its drawables itself and places each of them, so the shared
    reader is asked for one drawable at a time rather than for a text it is
    anchored in, as a Pages document asks.
    """

    def text(self, shape: IWAObject) -> PlacedText | None:
        """Read the text one shape or text box holds, and where it sits.

        Its paragraphs are body text whatever paragraph style they use, as on a
        Keynote slide: a sheet has no outline for a heading to belong to, and
        Numbers' own templates set whole sentences in a style called "Heading".
        A list item keeps its marker.

        Args:
            shape: A ``TSWP.ShapeInfoArchive`` placed on the sheet.

        Returns:
            The text and the shape's frame, or None when the shape holds no
            text, as a line or an empty box does.
        """
        blocks = [
            titled(block, DocItemLabel.TEXT)
            for block in self._drawable_blocks(shape.identifier)
        ]
        if not blocks:
            return None
        return PlacedText(
            blocks=blocks,
            geometry=drawable_frame(
                archives.safe_fields(shape.payload).get(INFO_SUPER_FIELD, [None])[0]
            ),
        )


def read_content(
    archive: zipfile.ZipFile,
    infos: list[zipfile.ZipInfo],
    max_file_bytes: int,
    max_total_bytes: int,
    document_hash: str,
) -> list[Sheet]:
    """Read the sheets of a Numbers 3+ document out of its IWA object graph.

    Args:
        archive: The open ``.numbers`` container.
        infos: Its members.
        max_file_bytes: The largest member this is willing to decompress.
        max_total_bytes: The most bytes all ``.iwa`` streams together may
            decompress to.
        document_hash: The document's hash, for error messages.

    Returns:
        The document's sheets, in document order.

    Raises:
        DocumentLoadError: If a member is too large, or the object graph has no
            document archive.
    """
    objects = read_objects(
        archive, infos, max_file_bytes, max_total_bytes, NUMBERS_KIND
    )

    document = next(
        (o for o in objects.values() if o.message_type == TN_DOCUMENT_ARCHIVE), None
    )
    if document is None:
        raise DocumentLoadError(
            f"Numbers document with hash {document_hash} has no "
            "TN.DocumentArchive; the container may be corrupt or "
            "password-protected."
        )

    # The image data and the text of shapes are read through the reader Pages
    # and Keynote share.
    reader = NumbersReader(archive, objects)
    sheets: list[Sheet] = []
    for reference in archives.safe_fields(document.payload).get(
        DOCUMENT_SHEETS_FIELD, []
    ):
        sheet = resolve(reference, objects, TN_SHEET_ARCHIVE)
        if sheet is not None:
            sheets.append(read_sheet(sheet, objects, reader))
    return sheets


def read_sheet(
    sheet: IWAObject, objects: dict[int, IWAObject], reader: NumbersReader
) -> Sheet:
    """Read one sheet's name and what is drawn on it, each kind in reading order."""
    fields = archives.safe_fields(sheet.payload)

    sheet_tables: list[Table] = []
    charts: list[PlacedChart] = []
    pictures: list[PlacedPicture] = []
    texts: list[PlacedText] = []
    comments: list[Comment] = []
    for reference in fields.get(SHEET_DRAWABLES_FIELD, []):
        drawable = dereference(reference, objects)
        if drawable is None:
            continue
        if drawable.message_type == archives.TST_TABULAR_INFO:
            table = read_table(drawable, objects, reader)
            if table is not None:
                sheet_tables.append(table)
        elif drawable.message_type == TSCH_CHART_DRAWABLE:
            chart = read_chart(drawable, objects)
            if chart is not None:
                charts.append(chart)
        elif drawable.message_type in PICTURE_DRAWABLES:
            pictures.extend(read_pictures(drawable, reader))
        elif drawable.message_type == archives.TSWP_SHAPE_INFO:
            text = reader.text(drawable)
            if text is not None:
                texts.append(text)
        elif drawable.message_type == TN_COMMENT_INFO:
            comment = read_comment(drawable, objects)
            if comment is not None:
                comments.append(comment)

    sheet_tables.sort(key=sheet_order)
    charts.sort(key=sheet_order)
    pictures.sort(key=sheet_order)
    texts.sort(key=sheet_order)
    comments.sort(key=sheet_order)
    return Sheet(
        name=text_of(fields.get(SHEET_NAME_FIELD, [None])[0]) or "",
        tables=sheet_tables,
        charts=charts,
        pictures=pictures,
        texts=texts,
        comments=comments,
    )


def read_table(
    info: IWAObject, objects: dict[int, IWAObject], reader: IWAReader
) -> Table | None:
    """Build one table from the archive placing it on its sheet.

    Args:
        info: The ``TST.TableInfoArchive`` for this table.
        objects: Every object in the document, keyed by identifier.
        reader: The shared reader, which finds the bytes of a cell's picture.

    Returns:
        The table, or None when it does not resolve to a readable model.
    """
    info_fields = archives.safe_fields(info.payload)
    model = resolve(
        info_fields.get(INFO_MODEL_FIELD, [None])[0], objects, archives.TST_TABLE_MODEL
    )
    if model is None:
        return None

    fields = archives.safe_fields(model.payload)
    num_rows = fields.get(archives.TABLE_ROWS_FIELD, [None])[0]
    num_cols = fields.get(archives.TABLE_COLS_FIELD, [None])[0]
    if not isinstance(num_rows, int) or not isinstance(num_cols, int):
        return None
    if num_rows <= 0 or num_cols <= 0:
        return None
    if num_rows * num_cols > MAX_TABLE_CELLS:
        _log.warning(
            "Skipping a Numbers table declaring %d rows by %d columns.",
            num_rows,
            num_cols,
        )
        return None

    store_raw = fields.get(archives.TABLE_DATA_STORE_FIELD, [None])[0]
    store = archives.safe_fields(store_raw) if isinstance(store_raw, bytes) else {}
    values = archives.iwa_cell_values(store, objects)

    return Table(
        name=text_of(fields.get(TABLE_NAME_FIELD, [None])[0]) or "",
        num_rows=num_rows,
        num_cols=num_cols,
        header_rows=count(fields.get(archives.TABLE_HEADER_ROWS_FIELD, [None])[0]),
        header_cols=count(fields.get(TABLE_HEADER_COLS_FIELD, [None])[0]),
        cells=read_cells(store, objects, values, num_rows, num_cols, reader),
        geometry=drawable_frame(info_fields.get(INFO_SUPER_FIELD, [None])[0]),
    )


def read_cells(
    store: dict[int, list[int | bytes]],
    objects: dict[int, IWAObject],
    values: cells.CellValues,
    num_rows: int,
    num_cols: int,
    reader: IWAReader,
) -> list[Cell]:
    """Read every cell of a table that holds something, in tile order.

    Args:
        store: The table's decoded data store.
        objects: Every object in the document, keyed by identifier.
        values: The table's shared value lists.
        num_rows: How many rows the table declares.
        num_cols: How many columns the table declares.
        reader: The shared reader, which finds the bytes of a cell's picture.

    Returns:
        The cells that hold text or a picture, with the text rendered.
    """
    fills = archives.iwa_value_list(store, STORE_STYLES_FIELD, objects, image_fill)
    placed_cells: list[Cell] = []
    for placed in archives.iwa_placements(store, objects):
        if placed.row >= num_rows or placed.col >= num_cols:
            continue
        decoded = cells.iwa_cell(placed.storage, placed.start, values)
        rendered = cells.render(decoded)
        style = decoded.style if decoded is not None else None
        data = fills.get(style) if style is not None else None
        picture = reader.data_picture(data) if data is not None else None
        if rendered or picture is not None:
            placed_cells.append(
                Cell(
                    row=placed.row,
                    col=placed.col,
                    text=rendered or "",
                    picture=picture,
                )
            )
    return placed_cells


def image_fill(
    entry: dict[int, list[int | bytes]], objects: dict[int, IWAObject]
) -> int | None:
    """Read the data of the image a style list entry fills its cells with.

    Args:
        entry: The decoded entry of the table's style list.
        objects: Every object in the document, keyed by identifier.

    Returns:
        The data identifier, or None when the style fills its cells with no
        image.
    """
    style = resolve(
        entry.get(STYLE_ENTRY_REFERENCE_FIELD, [None])[0], objects, TST_CELL_STYLE
    )
    if style is None:
        return None
    message = style.payload
    for field in (
        CELL_STYLE_PROPERTIES_FIELD,
        CELL_PROPERTIES_FILL_FIELD,
        FILL_IMAGE_FIELD,
    ):
        nested = archives.safe_fields(message).get(field, [None])[0]
        if not isinstance(nested, bytes):
            return None
        message = nested
    return archives.iwa_reference_field(message, IMAGE_FILL_DATA_FIELD)


def read_chart(
    drawable: IWAObject, objects: dict[int, IWAObject]
) -> PlacedChart | None:
    """Read one chart on a sheet, and where it sits.

    The chart itself is read by :func:`~docling.backend.iwork.charts.iwa_chart`,
    which every iWork app shares: a chart on a Numbers sheet and one on a Keynote
    slide are the same archives, down to the kind of chart and the data it was
    last drawn from.

    Args:
        drawable: The archive placing the chart on its sheet.
        objects: Every object in the document, keyed by identifier.

    Returns:
        The chart and its frame, or None when it carries nothing to plot.
    """
    chart = iwa_chart(drawable, objects)
    if chart is None:
        return None
    return PlacedChart(
        chart=chart,
        geometry=drawable_frame(
            archives.safe_fields(drawable.payload).get(INFO_SUPER_FIELD, [None])[0]
        ),
    )


def read_pictures(drawable: IWAObject, reader: IWAReader) -> list[PlacedPicture]:
    """Read the pictures one drawable places on its sheet, and where it sits.

    Args:
        drawable: A ``TSD.ImageArchive``, or a ``TSD.GroupArchive`` that may hold
            one.
        reader: The shared reader, which finds each picture's bytes.

    Returns:
        One entry per picture. A picture whose bytes are not in the container
        is still returned, so that it keeps its place on the sheet.
    """
    geometry = drawable_frame(
        archives.safe_fields(drawable.payload).get(INFO_SUPER_FIELD, [None])[0]
    )
    return [
        PlacedPicture(picture=picture, geometry=geometry)
        for picture in reader.pictures(drawable.identifier)
    ]


def read_comment(info: IWAObject, objects: dict[int, IWAObject]) -> Comment | None:
    """Read one sticky note: its text, and who left it when.

    Args:
        info: The archive placing the comment on its sheet.
        objects: Every object in the document, keyed by identifier.

    Returns:
        The comment, or None when it has no text.
    """
    fields = archives.safe_fields(info.payload)
    annotation = resolve(
        fields.get(COMMENT_ANNOTATION_FIELD, [None])[0], objects, TSK_ANNOTATION
    )
    if annotation is None:
        return None

    parsed = archives.safe_fields(annotation.payload)
    text = (text_of(parsed.get(ANNOTATION_TEXT_FIELD, [None])[0]) or "").strip()
    if not text:
        return None

    author = resolve(
        parsed.get(ANNOTATION_AUTHOR_FIELD, [None])[0], objects, TSK_AUTHOR
    )
    name = (
        text_of(archives.safe_fields(author.payload).get(AUTHOR_NAME_FIELD, [None])[0])
        if author is not None
        else None
    )

    return Comment(
        text=text,
        author=name or "",
        timestamp=timestamp(parsed.get(ANNOTATION_TIME_FIELD, [None])[0]),
        geometry=drawable_frame(fields.get(INFO_SUPER_FIELD, [None])[0]),
    )


def timestamp(raw: int | bytes | None) -> datetime | None:
    """Read a ``TSP.Date``, which counts seconds from the Apple epoch."""
    if not isinstance(raw, bytes):
        return None
    seconds = archives.safe_fields(raw).get(1, [None])[0]
    value = read_fixed64(seconds) if isinstance(seconds, bytes) else None
    return None if value is None else moment(value)


def read_fixed64(raw: bytes) -> float | None:
    """Decode one 64-bit protobuf float, as a chart point and a date store one."""
    if len(raw) != 8:
        return None
    return float(struct.unpack("<d", raw)[0])


def drawable_frame(super_raw: int | bytes | None) -> Geometry | None:
    """Read where a drawable sits on its sheet, in points from the top left."""
    if not isinstance(super_raw, bytes):
        return None
    return drawable_geometry(super_raw)


def dereference(
    reference: int | bytes | None, objects: dict[int, IWAObject]
) -> IWAObject | None:
    """Follow a ``TSP.Reference`` to whatever archive it lands on."""
    if not isinstance(reference, bytes):
        return None
    target = archives.iwa_reference_field(
        b"\x0a" + bytes([len(reference)]) + reference, 1
    )
    return objects.get(target) if target is not None else None


def resolve(
    reference: int | bytes | None,
    objects: dict[int, IWAObject],
    message_type: int,
) -> IWAObject | None:
    """Follow a ``TSP.Reference``, checking it lands on the expected archive."""
    obj = dereference(reference, objects)
    return obj if obj is not None and obj.message_type == message_type else None


def text_of(raw: int | bytes | None) -> str | None:
    """Decode a UTF-8 string field, tolerating one that is not a string."""
    if not isinstance(raw, bytes):
        return None
    return raw.decode("utf-8", errors="replace")


def count(raw: int | bytes | None) -> int:
    """Read a non-negative count field, treating anything else as zero."""
    return raw if isinstance(raw, int) and raw >= 0 else 0
