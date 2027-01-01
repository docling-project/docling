# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import csv
import logging
import re
import threading
import warnings
from collections.abc import Callable
from io import BytesIO, StringIO
from pathlib import Path
from typing import Final, Optional, Set, Union, cast

from docling_core.types.doc import DoclingDocument, DocumentOrigin, TableCell, TableData

from docling.backend.abstract_backend import DeclarativeDocumentBackend
from docling.datamodel.backend_options import CsvBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.exceptions import DocumentLoadError
from docling.utils.text_decoding import decode_text

_log = logging.getLogger(__name__)

_SNIFF_SAMPLE_SIZE: Final[int] = 4096
"""Number of characters handed to csv.Sniffer when the first line cannot be sniffed."""

_DELIMITERS: Final[str] = ",;\t|:"
"""Candidate delimiters handed to csv.Sniffer.

A `sep=` hint is not limited to them.
"""

_SEP_LINE: Final[re.Pattern[str]] = re.compile(r"sep=(.)[ \t]*", re.IGNORECASE)
"""Pattern for the first line that names the delimiter, as Excel writes it.

The line is `sep=<char>`, which Excel reads as the delimiter and does not show.
The keyword is case-insensitive: real files use both `sep=;` and `SEP=;`.
Trailing spaces or tabs are allowed after the character.
"""

_BASE_DIALECT: Final[type[csv.Dialect]] = csv.excel
"""Dialect the backend starts from.

The `sep=` hint subclasses it, and it is the fallback when the delimiter cannot
be detected.
"""

_MAX_FIELD_SIZE: Final[int] = 2**31 - 1
"""Field size limit applied while a file is parsed.

`csv.reader` rejects fields over 131072 characters by default. The limit is a C
long, which has 32 bits on Windows, so `sys.maxsize` would overflow.
"""

_FIELD_SIZE_LIMIT_LOCK: Final[threading.Lock] = threading.Lock()
"""Serializes changes to the process-wide csv field size limit."""


def _parse_sep_hint(line: str) -> Optional[str]:
    """Return the delimiter named by an Excel `sep=` first line, if valid.

    A letter, a digit, the quote character and control characters other than
    the tab do not name a separator, so such a line is not a hint and stays a
    data row.
    """
    match = _SEP_LINE.fullmatch(line.rstrip("\r\n"))
    if match is None:
        return None
    char = match.group(1)
    if char.isalnum() or char == _BASE_DIALECT.quotechar:
        return None
    if not (char.isprintable() or char == "\t"):
        return None
    return char


def _sep_dialect(delimiter: str) -> type[csv.Dialect]:
    """Return `_BASE_DIALECT` with the delimiter named by a `sep=` hint."""
    attrs = {"delimiter": delimiter}
    return cast(
        type[csv.Dialect],
        type("_SepDialect", (_BASE_DIALECT,), attrs),  # ty: ignore[unsupported-dynamic-base]
    )


def _scan_quoted_fields(
    text: str, in_quotes: bool = False, quotechar: str = '"'
) -> tuple[bool, bool]:
    """Scan ``text`` and return whether it ends inside a quoted field.

    The second value says whether ``text`` ends on the first quote of a doubled
    quote, which the next character decides: another quote continues the field,
    anything else closes it.

    Quotes follow the csv rules: a field is quoted when it starts with the
    quote character, and a doubled quote inside it is a literal quote. Scanning
    starts inside a quoted field when ``in_quotes`` is true.
    """
    at_field_start = not in_quotes
    pending_quote = False
    i = 0
    while i < len(text):
        c = text[i]
        if pending_quote:
            pending_quote = False
            if c == quotechar:
                i += 1
                continue
            in_quotes = False
        if in_quotes:
            if c == quotechar:
                if i + 1 < len(text):
                    if text[i + 1] == quotechar:
                        i += 2
                        continue
                    in_quotes = False
                else:
                    pending_quote = True
        elif at_field_start and c == quotechar:
            in_quotes = True
            at_field_start = False
        else:
            at_field_start = c in _DELIMITERS or c in "\r\n"
        i += 1
    return in_quotes, pending_quote


def _read_past_quoted_field(content: StringIO, pending_quote: bool) -> str:
    """Read from ``content`` until the open quoted field closes, or to the end.

    ``pending_quote`` is true when the text read so far ends on a quote that may
    close the field or be the first half of a doubled quote.
    """
    chunks: list[str] = []
    while True:
        chunk = content.read(_SNIFF_SAMPLE_SIZE)
        if not chunk:
            break
        chunks.append(chunk)
        if pending_quote:
            # A doubled quote keeps the field open; anything else closes it.
            pending_quote = False
            if chunk[0] != '"':
                break
            chunk = chunk[1:]
        in_quotes, pending_quote = _scan_quoted_fields(chunk, in_quotes=True)
        if not in_quotes:
            break
    return "".join(chunks)


def _sniff_dialect(head: str, read_sample: Callable[[], str]) -> type[csv.Dialect]:
    """Detect the dialect from the first line, falling back to a larger sample.

    The first line is enough for most files and is what the sniffer reads best:
    it rejects samples whose rows hold different numbers of delimiters. A
    successful sniff must also parse as a complete record: a line cut inside a
    quoted field can otherwise mistake its content for a delimiter. Retrying
    with a sample that closes the quote recovers those. A first line holding
    several candidate delimiters is also checked against the sample.
    `read_sample` is only called on those paths.

    Raises csv.Error if neither can be detected.
    """
    try:
        dialect = csv.Sniffer().sniff(head, _DELIMITERS)
        # Sniffer can succeed on a delimiter inside an unfinished quoted field.
        # Only trust the first-line dialect if it also parses a complete record.
        next(csv.reader([head], dialect=dialect, doublequote=True, strict=True))
    except csv.Error:
        sample = read_sample()
        dialect = csv.Sniffer().sniff(sample, _DELIMITERS)
        # URLs and times make `:` look consistent in a single-column file, so
        # only accept it if it also splits the header record. That record can
        # span several lines, so checking the first line is not enough.
        if dialect.delimiter == ":":
            header = next(csv.reader(StringIO(sample), dialect, doublequote=True))
            if len(header) < 2:
                raise csv.Error("the sniffed ':' does not split the header")
        return dialect

    # A line holding more than one candidate delimiter is ambiguous on its own:
    # the sniffer then picks the first one in its preference order, e.g. `,`
    # for `a;b (x, y);c`. The following rows can tell them apart, so prefer a
    # sample-based dialect when its delimiter splits the line into at least as
    # many fields. Only occurrences outside brackets count: ragged rows can make
    # the sample favour a delimiter that only appears inside a header field,
    # like the `:` in `Time (hh:mm:ss)`, and a column name rarely splits there.
    # The sample never switches the file to `:`: time values make it look
    # consistent in ragged rows, and colon-separated files are rare.
    # When both agree on the delimiter, the first-line dialect is kept, since
    # the sample may pick a different quote character (e.g. `'` for `,'n/a'`).
    # For the same reason, a switch only takes the delimiter from the sample.
    # Limitation: when the data rows hold as many commas as the header, as in
    # `Name;Size (w, h);Price` with rows like `A;1,5;2`, the sample also prefers
    # `,` and the header delimiter is not recovered.
    if sum(delimiter in head for delimiter in _DELIMITERS) > 1:
        try:
            sample_dialect = csv.Sniffer().sniff(read_sample(), _DELIMITERS)
        except csv.Error:
            return dialect
        if sample_dialect.delimiter in (dialect.delimiter, ":"):
            return dialect
        sample_count = _count_outside_brackets(head, sample_dialect.delimiter)
        if sample_count and sample_count >= _count_outside_brackets(
            head, dialect.delimiter
        ):
            return _with_delimiter(dialect, sample_dialect)
    return dialect


def _with_delimiter(
    dialect: type[csv.Dialect], sample_dialect: type[csv.Dialect]
) -> type[csv.Dialect]:
    """Return `dialect` with the delimiter taken from `sample_dialect`.

    Only the delimiter (and whether spaces follow it) comes from the sample.
    The quoting stays as sniffed from the first line: the sample may pick `'`
    as the quote character for cells like `'n/a'`, which would strip those
    quotes, or fail on an unclosed one such as `'90s music`.
    """
    attrs = {
        "delimiter": sample_dialect.delimiter,
        "skipinitialspace": sample_dialect.skipinitialspace,
        "quotechar": dialect.quotechar,
        "quoting": dialect.quoting,
        "doublequote": dialect.doublequote,
        "escapechar": dialect.escapechar,
        "lineterminator": dialect.lineterminator,
    }
    return cast(type[csv.Dialect], type("_SwitchedDialect", (csv.Dialect,), attrs))


def _count_outside_brackets(line: str, char: str) -> int:
    """Count `char` in `line`, skipping occurrences inside (), [] or {}."""
    depth = 0
    count = 0
    for c in line:
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth = max(depth - 1, 0)
        elif c == char and depth == 0:
            count += 1
    return count


class CsvDocumentBackend(DeclarativeDocumentBackend):
    content: StringIO

    def __init__(
        self,
        in_doc: "InputDocument",
        path_or_stream: Union[BytesIO, Path],
        options: Optional[CsvBackendOptions] = None,
    ):
        if options is None:
            options = CsvBackendOptions()
        super().__init__(in_doc, path_or_stream, options)

        # A leading BOM is dropped, which matters here because Excel and Google
        # Sheets both write one when exporting "CSV UTF-8"; left in, it becomes
        # part of the first header cell.
        try:
            self.content = StringIO(decode_text(path_or_stream, options.encoding))
            self.valid = True
        except DocumentLoadError:
            # Already carries a message naming what could not be decoded.
            raise
        except Exception as e:
            raise DocumentLoadError(
                f"CsvDocumentBackend could not load document with hash {self.document_hash}"
            ) from e
        return

    def is_valid(self) -> bool:
        return self.valid

    @classmethod
    def supports_pagination(cls) -> bool:
        return False

    def unload(self):
        if isinstance(self.path_or_stream, BytesIO):
            self.path_or_stream.close()
        self.path_or_stream = None

    @classmethod
    def supported_formats(cls) -> Set[InputFormat]:
        return {InputFormat.CSV}

    def convert(self) -> DoclingDocument:
        """Parse the CSV content into a DoclingDocument.

        Dialect detection sniffs and validates the first line; a larger sample
        is only read when that fails (e.g. a quoted field spanning multiple
        lines cuts the first line mid-quote). If sniffing fails entirely, `csv.excel`
        (comma delimiter) is used as the fallback.

        `doublequote=True` is passed explicitly because `csv.Sniffer` only
        sets it when it actually sees `""` in the sample, and the sample is
        usually the header line, which rarely contains one. RFC 4180 and
        `csv.excel` both use doubling, so it is the correct default.
        """
        # Rewind before sniffing so repeated conversions use the same dialect.
        self.content.seek(0)
        # Dialect detection: the larger sample is only read on fallback.
        head = self.content.readline()
        while head in ("\n", "\r\n", "\r"):
            head = self.content.readline()
        data_start = 0
        sep = _parse_sep_hint(head)
        if sep is not None:
            data_start = self.content.tell()
            head = self.content.readline()
        sample_start = self.content.tell() - len(head)

        def read_sample() -> str:
            self.content.seek(sample_start)
            sample = self.content.read(_SNIFF_SAMPLE_SIZE)
            in_quotes, pending_quote = _scan_quoted_fields(sample)
            if in_quotes:
                # The sample stops inside a quoted field that spans lines, so it
                # holds no complete record and the sniffer cannot find the
                # delimiter. Keep reading until that field closes.
                sample += _read_past_quoted_field(self.content, pending_quote)
            return sample

        try:
            dialect: type[csv.Dialect]
            if sep is not None:
                dialect = _sep_dialect(sep)
            else:
                dialect = _sniff_dialect(head, read_sample)
            _log.info(f'Parsing CSV with delimiter: "{dialect.delimiter}"')
        except csv.Error as e:
            # Fall back to comma (e.g. single-column or insufficient data to detect).
            _log.info(
                f"Could not detect delimiter ({e}), using default comma delimiter"
            )
            dialect = _BASE_DIALECT

        self.content.seek(data_start)
        # The limit is process-wide, so the lock stops concurrent conversions
        # from restoring it while another one is parsing.
        with _FIELD_SIZE_LIMIT_LOCK:
            previous_limit = csv.field_size_limit(_MAX_FIELD_SIZE)
            try:
                result = csv.reader(
                    self.content,
                    dialect=dialect,
                    doublequote=True,
                    strict=True,
                )
                self.csv_data = list(result)
            except csv.Error as e:
                raise DocumentLoadError(
                    f"CsvDocumentBackend could not parse document with hash {self.document_hash}."
                ) from e
            finally:
                csv.field_size_limit(previous_limit)

        # csv.reader yields [] for blank lines; ["", ...] for empty-field rows like ",,".
        # Filtering on truthiness keeps the latter and drops the former.
        self.csv_data = [row for row in self.csv_data if row]

        _log.info(f"Detected {len(self.csv_data)} lines")

        # Parse the CSV into a structured document model
        origin = DocumentOrigin(
            filename=self.file.name or "file.csv",
            mimetype="text/csv",
            binary_hash=self.document_hash,
        )

        doc = DoclingDocument(name=self.file.stem or "file.csv", origin=origin)

        if self.is_valid():
            # Convert CSV data to table
            if not self.csv_data:
                _log.warning("CSV file is empty, returning empty document.")
            else:
                expected_length = len(self.csv_data[0])
                is_uniform = all(len(row) == expected_length for row in self.csv_data)
                if not is_uniform:
                    warnings.warn(
                        f"Inconsistent column lengths detected in CSV data. "
                        f"Expected {expected_length} columns, but found rows with varying lengths. "
                        f"Ensure all rows have the same number of columns."
                    )

                num_rows = len(self.csv_data)
                num_cols = max(len(row) for row in self.csv_data)

                table_data = TableData(
                    num_rows=num_rows,
                    num_cols=num_cols,
                    table_cells=[],
                )

                # Convert each cell to TableCell
                for row_idx, row in enumerate(self.csv_data):
                    for col_idx, cell_value in enumerate(row):
                        cell = TableCell(
                            text=str(cell_value),
                            row_span=1,  # CSV doesn't support merged cells
                            col_span=1,
                            start_row_offset_idx=row_idx,
                            end_row_offset_idx=row_idx + 1,
                            start_col_offset_idx=col_idx,
                            end_col_offset_idx=col_idx + 1,
                            column_header=row_idx == 0,  # First row as header
                            row_header=False,
                        )
                        table_data.table_cells.append(cell)

                doc.add_table(data=table_data)
        else:
            raise RuntimeError(
                f"Cannot convert doc with {self.document_hash} because the backend failed to init."
            )

        return doc
