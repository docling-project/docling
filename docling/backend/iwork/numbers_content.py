# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""The content a Numbers document holds, however its container spells it.

Both container generations describe the same things — sheets of positioned
tables, charts, pictures, text and comments — so they are modelled once here
and read into that model by :mod:`docling.backend.iwork.numbers_iwa` and
:mod:`docling.backend.iwork.numbers_xml`. Turning the result into a
:class:`~docling_core.types.doc.DoclingDocument` is the backend's job, which is
what keeps the two readers from having to agree on anything else.
"""

from datetime import datetime
from typing import NamedTuple

from docling.backend.iwork.content import Block, Chart, Geometry, Picture

MAX_TABLE_CELLS = 4_000_000
"""Cells one table may declare before it is rejected as implausible.

The row and column counts come from the document, so a corrupt or hostile one can
declare a grid far larger than it stores. Numbers' own ceiling is a million cells
per table, and both readers hold a table to this one.
"""


class Comment(NamedTuple):
    """One comment: a sticky note on a sheet, or one entry of a cell's thread.

    Only a sticky note has a geometry. A comment on a cell is where its cell is.
    """

    text: str
    author: str
    timestamp: datetime | None
    geometry: Geometry | None


class Cell(NamedTuple):
    """One cell of a table, already rendered to text.

    ``picture`` is the image the cell is filled with. Numbers draws it behind
    the cell's text, and a cell can hold a picture and no text.

    ``comments`` is the thread on the cell: the comment first, then its replies.
    A cell can hold a comment and nothing else.

    A merged cell spans more than one row or column, and can hold nothing at all.
    """

    row: int
    col: int
    text: str
    row_span: int = 1
    col_span: int = 1
    picture: Picture | None = None
    comments: tuple[Comment, ...] = ()

    @property
    def reference(self) -> str:
        """The cell's name as Numbers shows it: column letters, then row number."""
        letters = ""
        col = self.col + 1
        while col:
            col, remainder = divmod(col - 1, 26)
            letters = chr(ord("A") + remainder) + letters
        return f"{letters}{self.row + 1}"


class Table(NamedTuple):
    """One table on a sheet.

    ``geometry`` is the table's frame on the sheet canvas in points, which is
    what Numbers positions a table with; it is None when the document does not
    say where the table sits.
    """

    name: str
    num_rows: int
    num_cols: int
    header_rows: int
    header_cols: int
    cells: list[Cell]
    geometry: Geometry | None


class PlacedChart(NamedTuple):
    """One chart on a sheet, and where Numbers put it.

    The chart itself is the shared :class:`~docling.backend.iwork.content.Chart`
    every iWork app's charts are read into; what a sheet adds is a position,
    since a sheet is a canvas and the order things are read in comes from where
    they sit.
    """

    chart: Chart
    geometry: Geometry | None


class PlacedPicture(NamedTuple):
    """One picture on a sheet, and where Numbers put it.

    A picture in a group takes the frame of the group, since that is what sits
    on the sheet.
    """

    picture: Picture
    geometry: Geometry | None


class PlacedText(NamedTuple):
    """The text of one shape or text box on a sheet, and where Numbers put it.

    ``blocks`` are its paragraphs, and anything anchored in its text, in order.
    """

    blocks: list[Block]
    geometry: Geometry | None


class Sheet(NamedTuple):
    """One sheet of the document, with what is drawn on it in reading order."""

    name: str
    tables: list[Table]
    charts: list[PlacedChart]
    pictures: list[PlacedPicture]
    texts: list[PlacedText]
    comments: list[Comment]


Drawable = Table | PlacedChart | PlacedPicture | PlacedText | Comment
"""Anything a sheet places on its canvas."""


def sheet_order(drawable: Drawable) -> tuple[float, float]:
    """Sort key placing a drawable by where it sits, top row first.

    Numbers keeps a sheet's drawables in z-order — the order they were added,
    not the order a reader meets them — so a summary added after the register it
    summarises would otherwise come second.

    A sheet is sorted more simply than a slide is by
    :func:`~docling.backend.iwork.keynote_content.reading_order`: things on a
    sheet are laid out down the page, so top edge then left edge is enough, and
    there is no band of shapes across a row to hold together.
    """
    if drawable.geometry is None:
        return (0.0, 0.0)
    return (drawable.geometry.top, drawable.geometry.left)
