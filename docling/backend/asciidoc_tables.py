# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Table-cell parsing for the AsciiDoc backend."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from docling.backend.utils.table_spans import MAX_COLSPAN, MAX_ROWSPAN, clamp_span

_CELL_SPEC: Final = r"(?:(?:\d+(?:\.\d+)?|\.\d+)[*+])*[<^>]?(?:\.[<^>])?[adehlms]?"
# The span part of a cell specifier: "2+" spans two columns, ".3+" three rows,
# "2.3+" both. A "*" factor duplicates the cell instead and is not a span.
_CELL_SPAN_RE: Final = re.compile(r"(?P<col>\d+)?(?:\.(?P<row>\d+))?\+")
# The duplication factor of a cell specifier: "3*" writes the cell three times.
# Asciidoctor takes one span or one factor per cell and keeps "2*3+" as text;
# Docling drops it as a specifier, as it did before the factor was read.
_CELL_REPEAT_RE: Final = re.compile(r"(?P<repeat>\d+)\*(?![\d.])")


@dataclass
class TableCellSource:
    """One table cell as written: its text, spans and duplication factor."""

    text: str
    col_span: int = 1
    row_span: int = 1
    repeat: int = 1


def is_table_line(line: str) -> bool:
    # A cell may be the only one on its line: vertical AsciiDoc tables
    # commonly write one cell per line, so a second "|" is not required.
    return re.match(rf"^{_CELL_SPEC}\|", line) is not None


def parse_table_cells(line: str) -> list[TableCellSource]:
    """Split a table line into its cells, reading each cell's spans.

    A specifier glued to a "|" (e.g. "^.^h", "2+") belongs to the cell that
    "|" opens. It is anchored to whitespace, so content ending in a style
    letter (e.g. "Eth") survives. A "\\|" is a pipe in the cell text and
    loses its backslash.
    """
    pipes = [match.start() for match in re.finditer(r"(?<!\\)\|", line)]
    specs: list[str] = []
    texts: list[str] = []
    for index, pipe in enumerate(pipes):
        start = pipes[index - 1] + 1 if index else 0
        segment = line[start:pipe]
        anchor = r"(?:^|\s)" if index == 0 else r"\s"
        match = re.search(rf"{anchor}({_CELL_SPEC})$", segment)
        spec = match.group(1) if match else ""
        specs.append(spec)
        if index:
            texts.append(segment[: len(segment) - len(spec)])
    if pipes:
        texts.append(line[pipes[-1] + 1 :])

    cells = []
    for spec, text in zip(specs, texts):
        span = _CELL_SPAN_RE.match(spec)
        repeat = _CELL_REPEAT_RE.match(spec)
        cols, rows = (span.group("col"), span.group("row")) if span else ("", "")
        cells.append(
            TableCellSource(
                text=text.replace("\\|", "|").strip(),
                col_span=clamp_span(int(cols or 1), MAX_COLSPAN),
                row_span=clamp_span(int(rows or 1), MAX_ROWSPAN),
                repeat=int(repeat.group("repeat")) if repeat else 1,
            )
        )
    return cells
