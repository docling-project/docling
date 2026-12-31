# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import csv
import warnings
from io import BytesIO
from pathlib import Path

import pytest

from docling.backend.csv_backend import CsvDocumentBackend
from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.document import ConversionResult, DoclingDocument, InputDocument
from docling.document_converter import DocumentConverter

from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import verify_document, verify_export

GENERATE = GEN_TEST_DATA
pytestmark = pytest.mark.cross_platform


def get_csv_paths():
    # Define the directory you want to search
    directory = Path("./tests/data/csv/sources/")

    # List all CSV files in the directory and its subdirectories
    return sorted(directory.rglob("*.csv"))


def get_csv_path(name: str):
    # Return the matching CSV file path
    return Path(f"./tests/data/csv/sources/{name}.csv")


def get_converter():
    converter = DocumentConverter(allowed_formats=[InputFormat.CSV])

    return converter


def test_e2e_valid_csv_conversions():
    valid_csv_paths = get_csv_paths()
    converter = get_converter()

    for csv_path in valid_csv_paths:
        print(f"converting {csv_path}")

        gt_path = csv_path.parent.parent / "groundtruth" / csv_path.name
        if csv_path.stem in (
            "csv-too-few-columns",
            "csv-too-many-columns",
            "csv-inconsistent-header",
        ):
            with pytest.warns(UserWarning, match="Inconsistent column lengths"):
                conv_result: ConversionResult = converter.convert(csv_path)
        else:
            conv_result: ConversionResult = converter.convert(csv_path)

        doc: DoclingDocument = conv_result.document

        pred_md: str = doc.export_to_markdown(compact_tables=True)
        assert verify_export(pred_md, str(gt_path) + ".md", GENERATE), "export to md"

        pred_itxt: str = doc._export_to_indented_text(
            max_text_len=70, explicit_tables=False
        )
        assert verify_export(pred_itxt, str(gt_path) + ".itxt", GENERATE), (
            "export to indented-text"
        )

        assert verify_document(
            pred_doc=doc,
            gtfile=str(gt_path) + ".json",
            generate=GENERATE,
        ), "export to json"


def test_e2e_invalid_csv_conversions():
    csv_too_few_columns = get_csv_path("csv-too-few-columns")
    csv_too_many_columns = get_csv_path("csv-too-many-columns")
    csv_inconsistent_header = get_csv_path("csv-inconsistent-header")
    converter = get_converter()

    print(f"converting {csv_too_few_columns}")
    with pytest.warns(UserWarning, match="Inconsistent column lengths"):
        converter.convert(csv_too_few_columns)

    print(f"converting {csv_too_many_columns}")
    with pytest.warns(UserWarning, match="Inconsistent column lengths"):
        converter.convert(csv_too_many_columns)

    print(f"converting {csv_inconsistent_header}")
    with pytest.warns(UserWarning, match="Inconsistent column lengths"):
        converter.convert(csv_inconsistent_header)


def test_quoted_newline_in_first_field():
    """A quoted field spanning several lines must not break delimiter sniffing.

    Reading a single line split the field mid-quote, so the sniffer saw an
    unterminated quote and the conversion failed outright.
    """
    csv_bytes = b'"line one\nstill line one";b;c\n1;2;3\n'
    conv_result = get_converter().convert(
        DocumentStream(name="quoted.csv", stream=BytesIO(csv_bytes)),
        raises_on_error=True,
    )
    table = conv_result.document.tables[0]
    assert table.data.num_cols == 3
    assert table.data.table_cells[0].text == "line one\nstill line one"


def test_doubled_quotes_are_unescaped():
    """A doubled quote inside a quoted field is an escaped quote (RFC 4180).

    The dialect is sniffed from the header line, which almost never contains a
    doubled quote, so `csv.Sniffer` reported `doublequote=False` and the reader
    kept the doubling, so the value came back with its quotes still doubled.
    """
    csv_bytes = b'a,b\n"he said ""hi""",2\n'
    conv_result = get_converter().convert(
        DocumentStream(name="quotes.csv", stream=BytesIO(csv_bytes)),
        raises_on_error=True,
    )
    cells = conv_result.document.tables[0].data.table_cells
    assert [cell.text for cell in cells] == ["a", "b", 'he said "hi"', "2"]


def test_doubled_quotes_with_non_comma_delimiter():
    """The same holds once the sniffer has picked a different delimiter."""
    csv_bytes = b'a;b\n"say ""x""";2\n'
    conv_result = get_converter().convert(
        DocumentStream(name="quotes-semicolon.csv", stream=BytesIO(csv_bytes)),
        raises_on_error=True,
    )
    cells = conv_result.document.tables[0].data.table_cells
    assert [cell.text for cell in cells] == ["a", "b", 'say "x"', "2"]


@pytest.mark.parametrize(
    "payload, expected",
    [
        (
            b"Product;Weight (kg, net);Price\nApple;0,2;1,50\nPear;0,35;2\n",
            [
                "Product",
                "Weight (kg, net)",
                "Price",
                "Apple",
                "0,2",
                "1,50",
                "Pear",
                "0,35",
                "2",
            ],
        ),
        (
            b"Product,Weight (kg; net),Price\nApple,0.2,1.50\nPear,0.35,2\n",
            [
                "Product",
                "Weight (kg; net)",
                "Price",
                "Apple",
                "0.2",
                "1.50",
                "Pear",
                "0.35",
                "2",
            ],
        ),
        (
            b"Date,Time (hh:mm),Value,Note\n2024-01-01,10:30,5,a\n2024-01-02,11:45,6\n",
            [
                "Date",
                "Time (hh:mm)",
                "Value",
                "Note",
                "2024-01-01",
                "10:30",
                "5",
                "a",
                "2024-01-02",
                "11:45",
                "6",
            ],
        ),
        (
            b"id,ratio (a;b),x,y\n1,2;3,4,5\n2,6;7,8\n",
            ["id", "ratio (a;b)", "x", "y", "1", "2;3", "4", "5", "2", "6;7", "8"],
        ),
        (
            b"id,ratio (a;b),x,y\n1,0.5,2,3\n2,0.7,4\n",
            ["id", "ratio (a;b)", "x", "y", "1", "0.5", "2", "3", "2", "0.7", "4"],
        ),
        (
            b"Time (hh:mm:ss),Value\n10:30:00,5\n11:45:00\n",
            ["Time (hh:mm:ss)", "Value", "10:30:00", "5", "11:45:00"],
        ),
        (
            b"Time (hh:mm),Value\n10:30,5\n11:45\n",
            ["Time (hh:mm)", "Value", "10:30", "5", "11:45"],
        ),
        (
            b"Name,Time hh:mm:ss,Value\nA,10:30:00,5\nB,11:45:00\n",
            ["Name", "Time hh:mm:ss", "Value", "A", "10:30:00", "5", "B", "11:45:00"],
        ),
        (
            b"Start: time,Value\n10:30,5\n11:45\n",
            ["Start: time", "Value", "10:30", "5", "11:45"],
        ),
        (
            b"Date,Time (hh:mm),Note\n2024-01-01,10:30,'n/a'\n2024-01-02,11:45,'90s music\n",
            [
                "Date",
                "Time (hh:mm)",
                "Note",
                "2024-01-01",
                "10:30",
                "'n/a'",
                "2024-01-02",
                "11:45",
                "'90s music",
            ],
        ),
        (
            b"id,ratio (a;b),Note\n1,0.5,'n/a'\n2,0.7,'90s music\n",
            [
                "id",
                "ratio (a;b)",
                "Note",
                "1",
                "0.5",
                "'n/a'",
                "2",
                "0.7",
                "'90s music",
            ],
        ),
        (
            b"Date,Time (hh:mm),Note\n2024-01-01,10:30,'tbd'\n2024-01-02,11:45,'tbd'\n",
            [
                "Date",
                "Time (hh:mm)",
                "Note",
                "2024-01-01",
                "10:30",
                "'tbd'",
                "2024-01-02",
                "11:45",
                "'tbd'",
            ],
        ),
        (
            b"Product;Weight (kg, net);Note\nApple;0,2;'n/a'\nPear;0,35;'90s music\n",
            [
                "Product",
                "Weight (kg, net)",
                "Note",
                "Apple",
                "0,2",
                "'n/a'",
                "Pear",
                "0,35",
                "'90s music",
            ],
        ),
        (
            b"Product;Weight (kg, net);Note\nApple;0,2;'tbd'\nPear;0,35;'tbd'\n",
            [
                "Product",
                "Weight (kg, net)",
                "Note",
                "Apple",
                "0,2",
                "'tbd'",
                "Pear",
                "0,35",
                "'tbd'",
            ],
        ),
        (
            b'Product;Weight (kg, net);Note\nApple;0,2;"a; b"\nPear;0,35;c\n',
            [
                "Product",
                "Weight (kg, net)",
                "Note",
                "Apple",
                "0,2",
                "a; b",
                "Pear",
                "0,35",
                "c",
            ],
        ),
    ],
    ids=[
        "semicolon_with_comma_in_header",
        "comma_with_semicolon_in_header",
        "ragged_comma_with_colon_in_header",
        "ragged_comma_with_semicolon_in_header",
        "ragged_comma_sample_not_sniffable",
        "ragged_comma_with_two_colons_in_header",
        "ragged_comma_with_one_colon_in_header",
        "ragged_comma_with_unbracketed_colons_in_header",
        "ragged_comma_with_colon_label_in_header",
        "comma_with_unclosed_single_quote",
        "comma_with_unclosed_single_quote_semicolon_in_header",
        "comma_keeps_closed_single_quotes",
        "semicolon_with_unclosed_single_quote",
        "semicolon_keeps_closed_single_quotes",
        "semicolon_with_quoted_delimiter",
    ],
)
def test_header_with_second_delimiter_uses_following_rows(payload, expected):
    """A header holding two candidate delimiters is ambiguous on its own.

    `csv.Sniffer` then picks the first one in its preference order, so a
    semicolon file whose header contains a comma was split on commas. The
    following rows disambiguate it (#4895), unless their delimiter splits the
    header into fewer fields, as in ragged comma files with a `:` or `;` inside
    a header field.
    """
    doc = (
        get_converter()
        .convert(
            DocumentStream(name="ambiguous.csv", stream=BytesIO(payload)),
            raises_on_error=True,
        )
        .document
    )
    assert [cell.text for cell in doc.tables[0].data.table_cells] == expected


def test_backslash_escaped_quotes_are_a_load_error():
    """A file using backslash-escaped quotes (e.g. MySQL SELECT … INTO OUTFILE) fails to load.

    Such files contain bare `"` characters that are not doubled, which is
    malformed under RFC 4180. The strict parse rejects them as a load error.
    """
    conv_result = get_converter().convert(
        DocumentStream(
            name="backslash.csv",
            stream=BytesIO(b'id,text\n1,"say \\"hi\\" now"\n2,plain\n'),
        ),
        raises_on_error=False,
    )
    assert conv_result.status == ConversionStatus.FAILURE


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_quoted_newline_with_delimiter_in_first_physical_line(delimiter):
    """A delimiter inside an unfinished quoted field must not win sniffing."""
    csv_bytes = (
        f'"Title: details\ncontinued"{delimiter}value\n1{delimiter}2\n'
    ).encode()
    doc = (
        get_converter()
        .convert(
            DocumentStream(name="multiline.csv", stream=BytesIO(csv_bytes)),
            raises_on_error=True,
        )
        .document
    )

    table_data = doc.tables[0].data
    assert table_data.num_rows == 2
    assert table_data.num_cols == 2
    assert [cell.text for cell in table_data.table_cells] == [
        "Title: details\ncontinued",
        "value",
        "1",
        "2",
    ]


def test_empty_csv():
    """Regression test: converting an empty CSV file should not raise an IndexError."""
    conv_result = get_converter().convert(
        DocumentStream(name="empty.csv", stream=BytesIO(b"")),
        raises_on_error=True,
    )
    doc = conv_result.document
    assert doc is not None
    # The empty CSV should result in an empty document (no tables and no texts).
    assert len(getattr(doc, "tables", [])) == 0
    assert len(getattr(doc, "texts", [])) == 0


def test_utf8_bom_is_not_part_of_the_first_cell(tmp_path):
    """A leading UTF-8 BOM must not survive into the first header cell.

    Excel and Google Sheets write a BOM when exporting "CSV UTF-8". Decoding
    with plain utf-8 kept it, so the first header came back as U+FEFF followed
    by "Name", and matching on that header silently missed the column. Both the
    stream and the file path are covered, since each decodes separately.
    """
    csv_bytes = "\ufeffName,Age\nAlice,30\n".encode()
    converter = get_converter()

    stream_doc = converter.convert(
        DocumentStream(name="bom.csv", stream=BytesIO(csv_bytes)),
        raises_on_error=True,
    ).document

    csv_file = tmp_path / "bom.csv"
    csv_file.write_bytes(csv_bytes)
    file_doc = converter.convert(csv_file, raises_on_error=True).document

    for doc in (stream_doc, file_doc):
        cells = doc.tables[0].data.table_cells
        assert cells[0].text == "Name"
        assert cells[1].text == "Age"


@pytest.mark.parametrize(
    "csv_text, expected",
    [
        ("sep=;\nName;Price\nApple;1,50\n", ["Name", "Price", "Apple", "1,50"]),
        ("SEP=;\nName;Price\nApple;1,50\n", ["Name", "Price", "Apple", "1,50"]),
        ("Sep=;\nName;Price\nApple;1,50\n", ["Name", "Price", "Apple", "1,50"]),
        ("sep=,\r\nName,Price\r\nApple,1.50\r\n", ["Name", "Price", "Apple", "1.50"]),
        ("sep=\t\nName\tPrice\nApple\t1.50\n", ["Name", "Price", "Apple", "1.50"]),
        ("sep=^\nName^Price\nApple^1.50\n", ["Name", "Price", "Apple", "1.50"]),
        ("sep=^ \nName^Price\nApple^1.50\n", ["Name", "Price", "Apple", "1.50"]),
        ("sep=^\t\nName^Price\nApple^1.50\n", ["Name", "Price", "Apple", "1.50"]),
        ("sep= \nName Price\nApple 1.50\n", ["Name", "Price", "Apple", "1.50"]),
        (
            "sep=^\nName^Price\nApple, Inc.^1,50\n",
            ["Name", "Price", "Apple, Inc.", "1,50"],
        ),
        ("\ufeffsep=|\nName|Price\nApple|1.50\n", ["Name", "Price", "Apple", "1.50"]),
        ("\ufeffSEP=|\nName|Price\nApple|1.50\n", ["Name", "Price", "Apple", "1.50"]),
    ],
)
def test_excel_sep_line_sets_the_delimiter(csv_text, expected):
    """A first line `sep=<char>` names the delimiter and is not a row.

    Excel writes and reads this line, typically for files whose values contain
    the delimiter the sniffer would otherwise pick, such as decimal commas.
    The keyword matches in any letter case, so `SEP=;` is the same instruction
    as `sep=;` and is not kept as a header row. The hint is not limited to the
    candidates the sniffer uses, so a custom delimiter such as `^` or a space
    is accepted too. Spaces or tabs after the character are ignored.
    """
    conv_result = get_converter().convert(
        DocumentStream(name="sep.csv", stream=BytesIO(csv_text.encode())),
        raises_on_error=True,
    )
    cells = conv_result.document.tables[0].data.table_cells
    assert [cell.text for cell in cells] == expected


@pytest.mark.parametrize(
    "csv_text, expected",
    [
        (
            "sep=a\nName,Price\nApple,1.50\n",
            ["sep=a", "Name", "Price", "Apple", "1.50"],
        ),
        (
            "sep=1\nName,Price\nApple,1.50\n",
            ["sep=1", "Name", "Price", "Apple", "1.50"],
        ),
        (
            'sep="\nName,Price\nApple,1.50\n',
            ['sep="', "Name", "Price", "Apple", "1.50"],
        ),
        (
            # A form feed, not a NUL: Python 3.10 rejects a NUL in any CSV line.
            "sep=\x0c\nName,Price\nApple,1.50\n",
            ["sep=\x0c", "Name", "Price", "Apple", "1.50"],
        ),
        (
            "sep=##\nName##Price\nApple##1.50\n",
            ["sep=##", "Name##Price", "Apple##1.50"],
        ),
        ("sep=^ x\nName^Price\nApple^1.50\n", ["sep=^ x", "Name^Price", "Apple^1.50"]),
    ],
    ids=[
        "letter",
        "digit",
        "quote_character",
        "control_character",
        "two_characters",
        "junk_after_character",
    ],
)
def test_sep_line_that_is_not_a_hint(csv_text: str, expected: list[str]) -> None:
    """A first line that does not name one usable separator stays a data row.

    A letter or a digit would split every field, `csv.reader` rejects the quote
    character as a delimiter, a control character other than the tab does not
    separate fields, and a hint names exactly one character. Such a line is far
    more likely data than a malformed hint, so it is kept as a row.
    """
    conv_result = get_converter().convert(
        DocumentStream(name="sep.csv", stream=BytesIO(csv_text.encode())),
        raises_on_error=True,
    )
    cells = conv_result.document.tables[0].data.table_cells

    assert [cell.text for cell in cells] == expected


def test_malformed_quoted_csv_is_a_load_error():
    """An unclosed quote used to escape convert() as csv.Error after sniffing."""
    conv_result = get_converter().convert(
        DocumentStream(name="bad.csv", stream=BytesIO(b'"unclosed quote,1,2\n')),
        raises_on_error=False,
    )
    assert conv_result.status == ConversionStatus.FAILURE


def test_blank_lines_do_not_become_empty_rows():
    """A blank line is not a record, so it must not add a row of empty cells.

    `csv.reader` yields an empty list for a blank line. Those were kept, so a file
    ending in a newline pair -- which plenty of exporters write -- gained a trailing
    empty row, and a blank line between records gained one in the middle. The empty
    row also made the row lengths non-uniform, raising a spurious "Inconsistent
    column lengths" warning on a perfectly uniform file.
    """
    converter = get_converter()
    cases = {
        "trailing": b"a,b\n1,2\n\n",
        "two trailing": b"a,b\n1,2\n\n\n",
        "trailing crlf": b"a,b\r\n1,2\r\n\r\n",
        "leading": b"\na,b\n1,2\n",
    }

    for name, csv_bytes in cases.items():
        with warnings.catch_warnings():
            # -- a uniform file must not warn about inconsistent column lengths --
            warnings.simplefilter("error")
            doc = converter.convert(
                DocumentStream(name=f"{name}.csv", stream=BytesIO(csv_bytes)),
                raises_on_error=True,
            ).document

        table_data = doc.tables[0].data
        assert table_data.num_rows == 2, name
        assert [cell.text for cell in table_data.table_cells] == ["a", "b", "1", "2"], (
            name
        )


def test_blank_line_between_records_is_dropped():
    """The records on either side of a blank line stay adjacent."""
    doc = (
        get_converter()
        .convert(
            DocumentStream(name="gap.csv", stream=BytesIO(b"a,b\n1,2\n\n3,4\n")),
            raises_on_error=True,
        )
        .document
    )

    table_data = doc.tables[0].data
    assert table_data.num_rows == 3
    assert [cell.text for cell in table_data.table_cells] == [
        "a",
        "b",
        "1",
        "2",
        "3",
        "4",
    ]


def test_row_of_empty_fields_is_kept():
    """A line of delimiters is a real record of empty fields, unlike a blank line."""
    doc = (
        get_converter()
        .convert(
            DocumentStream(name="empties.csv", stream=BytesIO(b"a,b\n,\n")),
            raises_on_error=True,
        )
        .document
    )

    table_data = doc.tables[0].data
    assert table_data.num_rows == 2
    assert [cell.text for cell in table_data.table_cells] == ["a", "b", "", ""]


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|", ":"])
@pytest.mark.parametrize("prefix", ["\n", "\n\n", "\r\n\r\n"])
@pytest.mark.parametrize("source_kind", ["path", "stream"])
def test_leading_blank_lines_preserve_nonuniform_dialect(
    delimiter, prefix, source_kind, tmp_path
):
    payload = (
        prefix + f"name{delimiter}value\na{delimiter}1{delimiter}extra\nb{delimiter}2\n"
    ).encode()
    if source_kind == "path":
        source = tmp_path / "leading.csv"
        source.write_bytes(payload)
    else:
        source = DocumentStream(name="leading.csv", stream=BytesIO(payload))

    with pytest.warns(UserWarning, match="Inconsistent column lengths"):
        doc = get_converter().convert(source, raises_on_error=True).document
    data = doc.tables[0].data
    assert (data.num_rows, data.num_cols) == (3, 3)
    assert [cell.text for cell in data.table_cells] == [
        "name",
        "value",
        "a",
        "1",
        "extra",
        "b",
        "2",
    ]


@pytest.mark.parametrize(
    "prefix",
    ["\n", "\n" * 4096],
    ids=["single_blank_line", "many_blank_lines"],
)
def test_leading_blank_lines_before_quoted_multiline_header(prefix):
    payload = (prefix + '"Title: details\ncontinued";value\n1;2\n').encode()
    doc = (
        get_converter()
        .convert(
            DocumentStream(name="multiline.csv", stream=BytesIO(payload)),
            raises_on_error=True,
        )
        .document
    )
    data = doc.tables[0].data
    assert (data.num_rows, data.num_cols) == (2, 2)
    assert [cell.text for cell in data.table_cells] == [
        "Title: details\ncontinued",
        "value",
        "1",
        "2",
    ]


@pytest.mark.parametrize(
    "payload, expected",
    [
        (b"\n;;\na;b;c\n", ["", "", "", "a", "b", "c"]),
        (b'\n"";b\na;c\n', ["", "b", "a", "c"]),
        (b"\n ;b\na;c\n", [" ", "b", "a", "c"]),
    ],
)
def test_leading_blank_lines_keep_nonblank_first_record(payload, expected):
    doc = (
        get_converter()
        .convert(
            DocumentStream(name="nonblank.csv", stream=BytesIO(payload)),
            raises_on_error=True,
        )
        .document
    )
    assert [cell.text for cell in doc.tables[0].data.table_cells] == expected


def test_file_of_only_blank_lines_is_empty():
    """Dropping every row must leave an empty document, not an empty table."""
    doc = (
        get_converter()
        .convert(
            DocumentStream(name="blank.csv", stream=BytesIO(b"\n\n\n")),
            raises_on_error=True,
        )
        .document
    )

    assert len(doc.tables) == 0


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_repeated_backend_conversion_preserves_dialect(delimiter: str):
    payload = f"name{delimiter}value\nAlice{delimiter}1\n".encode()
    stream = BytesIO(payload)
    in_doc = InputDocument(
        path_or_stream=stream,
        filename="repeat.csv",
        format=InputFormat.CSV,
        backend=CsvDocumentBackend,
    )
    backend = CsvDocumentBackend(in_doc=in_doc, path_or_stream=stream)
    first = backend.convert()
    second = backend.convert()

    for doc in (first, second):
        table = doc.tables[0].data
        assert (table.num_rows, table.num_cols) == (2, 2)
        assert [cell.text for cell in table.table_cells] == [
            "name",
            "value",
            "Alice",
            "1",
        ]
    assert first.export_to_dict() == second.export_to_dict()


def test_field_over_default_csv_limit_is_kept():
    long_text = "x" * 200_000
    payload = f"id,text\n1,{long_text}\n2,short\n".encode()
    limit_before = csv.field_size_limit()

    result = get_converter().convert(
        DocumentStream(name="long_field.csv", stream=BytesIO(payload))
    )

    assert result.status == ConversionStatus.SUCCESS
    table = result.document.tables[0].data
    assert (table.num_rows, table.num_cols) == (3, 2)
    assert table.table_cells[3].text == long_text
    assert csv.field_size_limit() == limit_before


@pytest.mark.parametrize(
    ("header", "value"),
    [
        ("url", "https://example.com/page"),
        ("time", "10:30"),
        ("timestamp", "2026-11-01T10:30:00"),
    ],
)
def test_colon_in_single_column_values_is_not_a_delimiter(header, value):
    # csv.Sniffer only accepts a delimiter missing from the header if enough
    # rows contain it: at least 22 here on Python 3.11. Use 30 to be safe.
    rows = [header, *[value] * 30]

    result = get_converter().convert(
        DocumentStream(name="single.csv", stream=BytesIO("\n".join(rows).encode()))
    )

    table = result.document.tables[0].data
    assert (table.num_rows, table.num_cols) == (31, 1)
    assert [cell.text for cell in table.table_cells] == rows
    assert result.document.export_to_markdown().count(value) == 30


def test_colon_delimiter_after_quoted_multiline_header_field():
    """The first physical line has no colon, but the header record does."""
    payload = '"full\nname":uid\n' + "".join(f"user{i}:{i}\n" for i in range(30))

    result = get_converter().convert(
        DocumentStream(name="colon.csv", stream=BytesIO(payload.encode()))
    )

    table = result.document.tables[0].data
    assert (table.num_rows, table.num_cols) == (31, 2)
    assert [cell.text for cell in table.table_cells[:4]] == [
        "full\nname",
        "uid",
        "user0",
        "0",
    ]


@pytest.mark.parametrize(
    "payload, expected",
    [
        (
            b"id,'label',note\r\n1,\"rock,pop\",ok\r\n",
            ["id", "'label'", "note", "1", "rock,pop", "ok"],
        ),
        (
            b"id;'label';note\n1;\"rock;pop\";ok\n",
            ["id", "'label'", "note", "1", "rock;pop", "ok"],
        ),
        (
            b"id, 'label', note\n1, \"rock,pop\", ok\n",
            ["id", "'label'", "note", "1", "rock,pop", "ok"],
        ),
        (
            b"id,'label',note\n1,\"multi\nline\",ok\n",
            ["id", "'label'", "note", "1", "multi\nline", "ok"],
        ),
        (
            b"id,'label',note\n1,'rock,pop',ok\n",
            ["id", "label", "note", "1", "rock,pop", "ok"],
        ),
        (
            b"""'id','label','note'\n'1','a,"b,c"','ok'\n""",
            ["id", "label", "note", "1", 'a,"b,c"', "ok"],
        ),
        (
            b"id,'a,1',note\n1,\"Hello\",ok\n",
            ["id", "a,1", "note", "1", '"Hello"', "ok"],
        ),
        (
            b"id;'a;1';note\n1;\"Hello\";ok\n",
            ["id", "a;1", "note", "1", '"Hello"', "ok"],
        ),
    ],
    ids=[
        "double-quoted-comma",
        "double-quoted-semicolon",
        "spaces-before-quotes",
        "double-quoted-newline",
        "consistent-single-quotes",
        "double-quotes-inside-single-quoted-field",
        "single-quoted-header-delimiter",
        "single-quoted-header-semicolon",
    ],
)
def test_data_rows_determine_quote_character(
    payload: bytes, expected: list[str]
) -> None:
    doc = (
        get_converter()
        .convert(
            DocumentStream(name="sample.csv", stream=BytesIO(payload)),
            raises_on_error=True,
        )
        .document
    )
    table = doc.tables[0].data
    assert table.num_cols == len(expected) // 2
    assert [cell.text for cell in table.table_cells] == expected
