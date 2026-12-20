# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import glob
import threading
import time
from io import BytesIO
from pathlib import Path

import pytest
from docling_core.types.doc import (
    CodeItem,
    CodeLanguageLabel,
    ContentLayer,
    DocItemLabel,
    DoclingDocument,
    Formatting,
    GroupLabel,
    ImageRefMode,
    ListItem,
)

from docling.backend.abstract_backend import DeclarativeDocumentBackend
from docling.backend.asciidoc_backend import AsciiDocBackend
from docling.datamodel.backend_options import AsciiDocBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument

from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import verify_document, verify_export


def _get_backend(fname: Path) -> DeclarativeDocumentBackend:
    in_doc = InputDocument(
        path_or_stream=fname,
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
    )

    doc_backend = in_doc._backend
    assert isinstance(doc_backend, DeclarativeDocumentBackend)
    return doc_backend


def _convert_adoc(
    source: bytes | str, options: AsciiDocBackendOptions | None = None
) -> DoclingDocument:
    raw = source if isinstance(source, bytes) else source.encode("utf-8")
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="test.adoc",
        backend_options=options,
    )
    return in_doc._backend.convert()


def test_list_dedent_to_base_does_not_crash() -> None:
    # A list that starts indented and then dedents back to the base level used
    # to raise "TypeError: '<' not supported between instances of 'int' and
    # 'NoneType'": the dedent loop walked past level 0, where the base indent is
    # never set. It should keep both items instead.
    doc = _convert_adoc(b"  * a\n* b\n")
    assert [item.text for item in doc.texts] == ["a", "b"]


def test_rowspan_only_cell_specifier_keeps_the_row() -> None:
    # AsciiDoc writes a span as [colspan][.rowspan] followed by "+" or "*", and
    # either number may be omitted, so ".2+" is a rowspan on its own. The cell
    # specifier pattern required a leading digit, so _is_table_line rejected the
    # line, the block loop read that as the end of the table, and the row after
    # it leaked into the document as literal text.
    doc = _convert_adoc(b"|===\n|A |B\n.2+|tall |x\n|y\n|===\n")
    assert doc.tables, "the table was dropped entirely"
    table = doc.tables[0]
    # The trailing single-cell row "|y" is kept: cells flow into the grid, so it
    # lands in row 3, column 1, with the second column left empty.
    assert (table.data.num_rows, table.data.num_cols) == (3, 2)
    assert [cell.text for cell in table.data.table_cells] == [
        "A",
        "B",
        "tall",
        "x",
        "y",
    ]
    assert [item.text for item in doc.texts] == []


def test_incomplete_table_does_not_emit_an_empty_table() -> None:
    # A trailing row with fewer cells than the table's column count is kept and
    # padded with an empty cell (matching how Asciidoctor fills the grid), so no
    # empty phantom table is emitted and no cell content is lost.
    for row, first in ((b"|3", "3"), (b"2+|wide", "wide")):
        doc = _convert_adoc(b"|===\n|A |B\n" + row + b"\n|===\n")
        assert len(doc.tables) == 1
        assert (doc.tables[0].data.num_rows, doc.tables[0].data.num_cols) == (2, 2)
        assert [cell.text for cell in doc.tables[0].data.table_cells] == [
            "A",
            "B",
            first,
        ]


def test_single_cell_per_line_table_is_not_truncated() -> None:
    # Vertical AsciiDoc tables write one cell per line. A single-| line used to
    # be read as the end of the table: the first such line was silently
    # dropped, the remaining ones leaked into the document as literal text, and
    # the closing |=== reopened an empty table that vanished at EOF.
    doc = _convert_adoc(b"|===\n|Name\n|Age\n|Alice\n|30\n|===\n")
    assert len(doc.tables) == 1
    assert (doc.tables[0].data.num_rows, doc.tables[0].data.num_cols) == (4, 1)
    assert [cell.text for cell in doc.tables[0].data.table_cells] == [
        "Name",
        "Age",
        "Alice",
        "30",
    ]
    assert [item.text for item in doc.texts] == []


def _table_grid(src: bytes) -> tuple[int, list[tuple[str, int, int, int, int]]]:
    data = _convert_adoc(src).tables[0].data
    cells = [
        (c.text, c.start_row_offset_idx, c.start_col_offset_idx, c.row_span, c.col_span)
        for c in data.table_cells
    ]
    return data.num_cols, cells


def _table_rows(src: bytes) -> list[list[str]]:
    _, cells = _table_grid(src)
    rows: dict[int, list[str]] = {}
    for text, r, _, _, _ in cells:
        rows.setdefault(r, []).append(text)
    return [rows[idx] for idx in sorted(rows)]


def test_table_row_written_over_several_lines() -> None:
    # Asciidoctor takes the column count from the first line and fills each
    # row with that many cells, so its basic table example writes one cell per
    # line after a header on one line. Each line used to become its own row.
    src = (
        b"|===\n"
        b"|Column 1, header row |Column 2, header row\n\n"
        b"|Cell in column 1, row 2\n|Cell in column 2, row 2\n\n"
        b"|Cell in column 1, row 3\n|Cell in column 2, row 3\n"
        b"|===\n"
    )
    assert _table_rows(src) == [
        ["Column 1, header row", "Column 2, header row"],
        ["Cell in column 1, row 2", "Cell in column 2, row 2"],
        ["Cell in column 1, row 3", "Cell in column 2, row 3"],
    ]


@pytest.mark.parametrize(
    "attributes",
    [
        b'[cols="1,2"]',
        b'[cols="2*"]',
        b"[cols=2]",
        b'[%header, cols="<.^1a;>3"]',
        b"[cols='1,2',options=\"header\"]",
    ],
)
def test_table_cols_attribute_sets_the_column_count(attributes: bytes) -> None:
    src = (
        attributes + b"\n|===\n"
        b"|Cell in column 1, row 1\n|Cell in column 2, row 1\n\n"
        b"|Cell in column 1, row 2\n|Cell in column 2, row 2\n"
        b"|===\n"
    )
    assert _table_rows(src) == [
        ["Cell in column 1, row 1", "Cell in column 2, row 1"],
        ["Cell in column 1, row 2", "Cell in column 2, row 2"],
    ]


def test_table_cols_attribute_applies_only_to_its_table() -> None:
    doc = _convert_adoc(
        b'[cols="3*"]\n|===\n|a\n|b\n|c\n|d\n|e\n|f\n|===\n\n|===\n|x\n|y\n|===\n'
    )
    first, second = (table.data for table in doc.tables)
    assert (first.num_rows, first.num_cols) == (2, 3)
    assert (second.num_rows, second.num_cols) == (2, 1)


def test_table_spans_take_their_grid_positions() -> None:
    # Each cell carries its spans and starts at the first column that no
    # column span to its left and no row span from above covers.
    # (text, row, col, row_span, col_span)
    assert _table_grid(b"|===\n|A |B\n2+|wide\n|x\n|y\n|===\n") == (
        2,
        [
            ("A", 0, 0, 1, 1),
            ("B", 0, 1, 1, 1),
            ("wide", 1, 0, 1, 2),
            ("x", 2, 0, 1, 1),
            ("y", 2, 1, 1, 1),
        ],
    )
    assert _table_grid(b"|===\n|A |B\n.2+|tall\n|x\n|y\n|z\n|===\n") == (
        2,
        [
            ("A", 0, 0, 1, 1),
            ("B", 0, 1, 1, 1),
            ("tall", 1, 0, 2, 1),
            ("x", 1, 1, 1, 1),
            ("y", 2, 1, 1, 1),
            ("z", 3, 0, 1, 1),
        ],
    )
    # A row span below the last row is cut at the end of the table.
    assert _table_grid(b"|===\n|A |B\n.3+|tall |x\n|===\n")[1][2] == (
        "tall",
        1,
        0,
        1,
        1,
    )


def test_table_rows_over_several_lines_count_duplicated_cells() -> None:
    # "2*|x" writes the cell twice, so a first line "2*|x |y" sets three
    # columns, as Asciidoctor reads it. A line continuing the cell's text
    # applies to both copies.
    assert _table_rows(b"|===\n2*|x |y\n|z\n|p\n|q\n|===\n") == [
        ["x", "x", "y"],
        ["z", "p", "q"],
    ]
    assert _table_rows(b"|===\n|A |B |C\n2*|x\nmore\n|y\n|===\n") == [
        ["A", "B", "C"],
        ["x more", "x more", "y"],
    ]


@pytest.mark.parametrize(
    ("cell", "expected"),
    [
        (b"1000000000+|wide", [("wide", 1, 0, 1, 2), ("x", 2, 0, 1, 1)]),
        (b".1000000000+|tall", [("tall", 1, 0, 2, 1), ("x", 1, 1, 1, 1)]),
        (b"1000000000*|copy", [("copy", 1, 0, 1, 1), ("copy", 1, 1, 1, 1)]),
    ],
)
def test_huge_spans_and_copy_factors_stay_within_the_table(
    cell: bytes, expected: list[tuple[str, int, int, int, int]]
) -> None:
    # The spans are cut at the edges of the table, and a "*" factor makes at
    # most one copy for each column, instead of one grid cell or one copy for
    # each declared column, row or copy.
    num_cols, cells = _table_grid(b"|===\n|A |B\n" + cell + b"\n|x |y\n|===\n")
    assert num_cols == 2
    assert cells[2:4] == expected


def test_blank_line_inside_table_does_not_split_it() -> None:
    # Inside |=== ... |=== a blank line only separates rows: Asciidoctor's own
    # examples put one after the header row. It used to end the table, so the
    # header and the body came out as two tables and the second lost the
    # caption.
    for src in (
        b".Formats\n|===\n|Format |Extension\n\n|Markdown |.md\n|JSON |.json\n|===\n",
        b".Formats\n|===\n\n|Format |Extension\n\n|Markdown |.md\n\n|JSON |.json\n|===\n",
    ):
        doc = _convert_adoc(src)
        assert len(doc.tables) == 1
        table = doc.tables[0]
        assert (table.data.num_rows, table.data.num_cols) == (3, 2)
        assert [cell.text for cell in table.data.table_cells] == [
            "Format",
            "Extension",
            "Markdown",
            ".md",
            "JSON",
            ".json",
        ]
        assert table.caption_text(doc) == "Formats"


def test_wrapped_cell_text_stays_in_its_cell() -> None:
    # A line without a leading "|" inside a table continues the cell above it.
    # It used to end the table: the line was dropped and the rows after it
    # became a second table.
    src = (
        b"|===\n|Format |Extension\n|Markdown |.md or\n(also .markdown)\n"
        b"|JSON |.json\n|===\nAfter.\n"
    )
    doc = _convert_adoc(src)
    assert len(doc.tables) == 1
    assert [cell.text for cell in doc.tables[0].data.table_cells] == [
        "Format",
        "Extension",
        "Markdown",
        ".md or (also .markdown)",
        "JSON",
        ".json",
    ]
    assert [item.text for item in doc.texts] == ["After."]


def test_wrapped_line_with_a_pipe_opens_the_next_cell() -> None:
    # A wrapped line continues the cell above only up to its first "|", which
    # opens the next cell, also when the line is indented. The whole line used
    # to go into the cell above, so every later cell moved one column left.
    src = (
        b"|===\n|Name |Description |Default\n"
        b"|timeout |How long to wait\nbefore giving up |30s\n"
        b"|retries |Number of retries\n  |3\n|===\n"
    )
    doc = _convert_adoc(src)
    assert len(doc.tables) == 1
    table = doc.tables[0]
    assert (table.data.num_rows, table.data.num_cols) == (3, 3)
    assert [cell.text for cell in table.data.table_cells] == [
        "Name",
        "Description",
        "Default",
        "timeout",
        "How long to wait before giving up",
        "30s",
        "retries",
        "Number of retries",
        "3",
    ]


def test_stray_line_before_the_first_row_stays_out_of_the_table() -> None:
    # A line without "|" right after "|===" is not a wrapped continuation:
    # there is no cell above to extend, so _continue_table returns False and
    # the empty table ends. Only the following row forms the table.
    src = b"|===\nStray text\n|a |b\n|===\n"
    doc = _convert_adoc(src)
    assert len(doc.tables) == 1
    table = doc.tables[0]
    assert (table.data.num_rows, table.data.num_cols) == (1, 2)
    assert [cell.text for cell in table.data.table_cells] == ["a", "b"]


def test_escaped_pipe_stays_inside_its_cell() -> None:
    # A backslash-escaped pipe is cell content: Asciidoctor partitions cells on
    # unescaped pipes only and drops the backslash from the output. Splitting on
    # every "|" cut the cell at the escaped pipe, left the backslash in the text
    # and gave the row more columns than the header.
    src = (
        b"|===\n|Option |Values\n"
        b"|--format |json\\|yaml\n"
        b"|--level |debug\\|info\\|warn\n|===\n"
    )
    doc = _convert_adoc(src)
    assert len(doc.tables) == 1
    table = doc.tables[0]
    assert (table.data.num_rows, table.data.num_cols) == (3, 2)
    assert [cell.text for cell in table.data.table_cells] == [
        "Option",
        "Values",
        "--format",
        "json|yaml",
        "--level",
        "debug|info|warn",
    ]


def test_source_listing_block_becomes_code_item() -> None:
    # "[source,python] / ---- / ... / ----" is a listing block: it must become a
    # code item carrying the declared language, not a paragraph with the block
    # markers leaked into the text.
    doc = _convert_adoc(b"[source,python]\n----\nx = 1\ny = 2\n----\n")
    code_items = [item for item in doc.texts if item.label == DocItemLabel.CODE]
    assert len(code_items) == 1
    assert code_items[0].text == "x = 1\ny = 2"
    assert code_items[0].code_language == CodeLanguageLabel.PYTHON
    assert [item.text for item in doc.texts if item.label != DocItemLabel.CODE] == []


@pytest.mark.parametrize(
    "attribute",
    [
        b"[,python]",
        b"[source%linenums,python]",
        b"[%linenums,python]",
        b"[,python,linenums]",
        b"[source#hello.example,python]",
    ],
)
def test_source_block_attribute_forms_keep_the_language(attribute: bytes) -> None:
    # Asciidoctor reads a listing as a source block when the style is "source"
    # or when the style is empty and a language is given, and the style can
    # carry "%option", "#id" and ".role" shorthands. Only "[source,lang]" was
    # read, so these forms lost the language.
    doc = _convert_adoc(attribute + b"\n----\nx = 1\n----\n")
    code_items = [item for item in doc.texts if item.label == DocItemLabel.CODE]
    assert [item.text for item in code_items] == ["x = 1"]
    assert code_items[0].code_language == CodeLanguageLabel.PYTHON
    assert [item.text for item in doc.texts if item.label != DocItemLabel.CODE] == []


def test_source_language_attribute_sets_the_default_language() -> None:
    # ":source-language:" sets the language of the source blocks after it,
    # and of a listing without an attribute line. An explicit language wins,
    # a literal block stays without a language, and ":source-language!:"
    # removes the default.
    src = (
        b"----\nbefore = 1\n----\n\n"
        b":source-language: java\n\n"
        b"[source]\n----\nsource_style = 1\n----\n\n"
        b"----\nplain_listing = 1\n----\n\n"
        b"[source,python]\n----\nexplicit = 1\n----\n\n"
        b"....\nliteral = 1\n....\n\n"
        b":source-language!:\n\n"
        b"[source]\n----\nafter_unset = 1\n----\n"
    )
    doc = _convert_adoc(src)
    code_items = [item for item in doc.texts if item.label == DocItemLabel.CODE]
    assert [(item.text, item.code_language) for item in code_items] == [
        ("before = 1", CodeLanguageLabel.UNKNOWN),
        ("source_style = 1", CodeLanguageLabel.JAVA),
        ("plain_listing = 1", CodeLanguageLabel.JAVA),
        ("explicit = 1", CodeLanguageLabel.PYTHON),
        ("literal = 1", CodeLanguageLabel.UNKNOWN),
        ("after_unset = 1", CodeLanguageLabel.UNKNOWN),
    ]
    assert [item.text for item in doc.texts if item.label != DocItemLabel.CODE] == []


def test_non_source_attribute_does_not_open_a_source_block() -> None:
    # A styled block ("[quote,...]") or a named attribute ('cols="1,2"') before
    # a listing is not a source block, so the listing keeps no language.
    doc = _convert_adoc(
        b'[quote,python]\n----\nx = 1\n----\n\n[cols="1,python"]\n----\ny = 2\n----\n'
    )
    code_items = [item for item in doc.texts if item.label == DocItemLabel.CODE]
    assert [(item.text, item.code_language) for item in code_items] == [
        ("x = 1", CodeLanguageLabel.UNKNOWN),
        ("y = 2", CodeLanguageLabel.UNKNOWN),
    ]


def _code_languages(src: bytes) -> list[CodeLanguageLabel]:
    doc = _convert_adoc(src)
    return [item.code_language for item in doc.texts if item.label == DocItemLabel.CODE]


@pytest.mark.parametrize(
    "between",
    [
        b".Example\n",
        b"[[example]]\n",
        b"\n",
        b"// a comment\n",
        b"////\na comment block\n////\n",
        b"[%linenums]\n",
        b"[#example]\n",
        b"[.highlight]\n",
        b":icons: font\n",
    ],
)
def test_source_attribute_applies_across_block_metadata(between: bytes) -> None:
    # Asciidoctor applies the attribute lines to the next block across block
    # titles, anchors, blank lines, comments, attribute entries and further
    # attribute lines. Only the line directly above the listing was read, so
    # these blocks lost the language. Expected values checked with
    # Asciidoctor.js.
    src = b"[source,python]\n" + between + b"----\nx = 1\n----\n"
    assert _code_languages(src) == [CodeLanguageLabel.PYTHON]


@pytest.mark.parametrize(
    "attributes, expected",
    [
        # An explicit style other than "source" opts out of the default.
        (b"[listing]\n", CodeLanguageLabel.UNKNOWN),
        (b"[literal]\n", CodeLanguageLabel.UNKNOWN),
        (b"[quote]\n", CodeLanguageLabel.UNKNOWN),
        # An option, id or role is no style, so the listing takes the default.
        (b"[%linenums]\n", CodeLanguageLabel.JAVA),
        # A later attribute line replaces what an earlier one sets.
        (b"[source,python]\n[listing]\n", CodeLanguageLabel.UNKNOWN),
        (b"[source,python]\n[source,c]\n", CodeLanguageLabel.C),
        (b"[source,python]\n[,c]\n", CodeLanguageLabel.C),
        # The named "language" attribute of a source block.
        (b"[source,language=python]\n", CodeLanguageLabel.PYTHON),
        # A comma inside quotes does not split the list, and the third
        # positional attribute is no language, so the default applies.
        (b'[source,role="a,b",python]\n', CodeLanguageLabel.JAVA),
        # Attribute lines do not carry past a paragraph to the next block.
        (b"[source,python]\nsome text\n\n", CodeLanguageLabel.JAVA),
    ],
)
def test_block_attributes_choose_the_listing_language(
    attributes: bytes, expected: CodeLanguageLabel
) -> None:
    # Expected values checked with Asciidoctor.js, with ":source-language:
    # java" set before the block.
    src = b":source-language: java\n\n" + attributes + b"----\nx = 1\n----\n"
    assert _code_languages(src) == [expected]


def test_source_style_sets_the_language_of_a_literal_block() -> None:
    # The "source" style also applies to a "...." literal block, but the
    # ":source-language:" default alone does not.
    src = (
        b":source-language: java\n\n"
        b"[source,python]\n....\nx = 1\n....\n\n"
        b"....\ny = 2\n....\n"
    )
    assert _code_languages(src) == [CodeLanguageLabel.PYTHON, CodeLanguageLabel.UNKNOWN]


def test_delimiter_longer_than_four_characters_opens_the_block() -> None:
    # A listing block opens on four or more hyphens and a literal block on four
    # or more dots, so a valid marker is not always exactly four characters
    # long. Only "----" and "...." opened a block, so a longer marker stayed in
    # the body as a paragraph and its code became prose.
    src = b"[source,python]\n-----\nx = 1\n-----\n\n.....\nraw\n.....\n"
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="long-delimiter.adoc",
    )
    doc = in_doc._backend.convert()

    code_items = [item for item in doc.texts if item.label == DocItemLabel.CODE]
    assert [item.text for item in code_items] == ["x = 1", "raw"]
    assert code_items[0].code_language == CodeLanguageLabel.PYTHON
    # no marker or attribute text may leak into the body
    assert [item.text for item in doc.texts if item.label != DocItemLabel.CODE] == []


def test_hyphen_underlined_title_is_a_section_not_a_listing() -> None:
    # A title underlined by hyphens (within one character of its length) is a
    # level-1 section in Asciidoctor, not a listing delimiter. Read as a
    # listing, the underline turned the rest of the document into code. An
    # underline two characters off, a title inside a delimited block, and a
    # title on the second line of a paragraph stay as Asciidoctor reads them.
    src = (
        b"[[install]]\nInstall\n-------\n\nRun the installer.\n\n"
        b"Usage\n-----\nCall the tool.\n\n"
        b"Note\n------\nraw\n------\n\n"
        b"====\nInside\n------\nx\n------\n====\n\n"
        b"Para line\nTitle\n-----\ny\n-----\n"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="setext.adoc",
    )
    doc = in_doc._backend.convert()

    assert [(item.label, item.text) for item in doc.texts] == [
        (DocItemLabel.SECTION_HEADER, "Install"),
        (DocItemLabel.PARAGRAPH, "Run the installer."),
        (DocItemLabel.SECTION_HEADER, "Usage"),
        (DocItemLabel.PARAGRAPH, "Call the tool."),
        (DocItemLabel.PARAGRAPH, "Note"),
        (DocItemLabel.CODE, "raw"),
        (DocItemLabel.PARAGRAPH, "Inside"),
        (DocItemLabel.CODE, "x"),
        (DocItemLabel.PARAGRAPH, "Para line Title"),
        (DocItemLabel.CODE, "y"),
    ]


def test_listing_block_without_language_stays_code() -> None:
    doc = _convert_adoc(b"----\nplain listing\n----\n")
    code_items = [item for item in doc.texts if item.label == DocItemLabel.CODE]
    assert len(code_items) == 1
    assert code_items[0].text == "plain listing"
    assert [item.text for item in doc.texts if item.label != DocItemLabel.CODE] == []


def test_content_block_delimiters_do_not_leak() -> None:
    # Example (====), sidebar (****), open (--) blocks carry regular content:
    # the delimiter lines must be consumed, not echoed into the text.
    src = b"====\nexample content\n====\n\n****\nsidebar text\n****\n\n--\nopen content\n--\n"
    doc = _convert_adoc(src)
    texts = [item.text for item in doc.texts]
    assert "example content" in texts
    assert "sidebar text" in texts
    assert "open content" in texts
    for leaked in ("====", "****", "--"):
        assert not any(leaked in text for text in texts)


def test_stray_dashes_are_not_swallowed() -> None:
    # A lone "--" line without a matching closer (e.g. a changelog separator)
    # must not be treated as an open-block delimiter consuming the document.
    doc = _convert_adoc(b"before\n--\nafter\n")
    texts = [item.text for item in doc.texts]
    assert texts == ["before", "after"]


def test_trailing_plus_is_a_hard_line_break() -> None:
    # A line ending in " +" breaks the line in AsciiDoc; the "+" is not text.
    src = b"Roses are red, +\nviolets are blue.\n\nA *bold* line +\nand more.\n"
    doc = _convert_adoc(src)
    texts = [item.text for item in doc.texts]
    assert texts == [
        "Roses are red,\nviolets are blue.",
        "A ",
        "bold",
        " line\nand more.",
    ]


def test_block_attributes_and_anchors_are_not_emitted_as_text() -> None:
    # "[cols=...]", "[[id]]" and admonition names like "[NOTE]" are block
    # metadata for whatever follows; they used to leak into the document body
    # as literal text items.
    src = (
        b":_mod-docs-content-type: PROCEDURE\n"
        b":experimental:\n"
        b"[[table-id]]\n"
        b'[cols="2"]\n'
        b"|===\n| a | b\n| c | d\n|===\n"
        b"\n"
        b"[NOTE]\nThis is a caveat.\n"
    )
    doc = _convert_adoc(src)
    assert len(doc.tables) == 1
    assert [item.text for item in doc.texts] == ["This is a caveat."]


def test_unclosed_table_at_end_keeps_caption() -> None:
    doc = _convert_adoc(b".End table\n|===\n|A |B")
    assert len(doc.tables) == 1
    assert [caption.resolve(doc).text for caption in doc.tables[0].captions] == [
        "End table"
    ]


def test_auto_numbered_list_keeps_items_and_following_text() -> None:
    source = b"""= Installation Guide

== Steps

. Download the archive
. Unpack it
. Run the installer

== Troubleshooting

If the installer fails, check the log file.
"""
    doc = _convert_adoc(source)
    list_items = [item for item in doc.texts if isinstance(item, ListItem)]
    assert [item.text for item in list_items] == [
        "Download the archive",
        "Unpack it",
        "Run the installer",
    ]
    assert all(item.enumerated for item in list_items)
    assert "If the installer fails, check the log file." in doc.export_to_markdown()


def test_ordered_list_start_attribute_sets_the_first_number() -> None:
    # "[start=4]" was skipped as metadata, so the list was numbered from 1.
    source = b"""[start=4]
. four
. five
.. nested
. six

.Steps
[arabic, start="2"]

. two
. three

[start=7]
Not a list.

. one
"""
    doc = _convert_adoc(source)
    assert doc.export_to_markdown() == (
        "4. four\n"
        "5. five\n"
        "    1. nested\n"
        "6. six\n\n"
        "**Steps**\n\n"
        "2. two\n"
        "3. three\n\n"
        "Not a list.\n\n"
        "1. one"
    )


def test_line_starting_with_an_abbreviation_is_not_a_list_item() -> None:
    source = b"""= Review

The report was reviewed.
Dr. Smith approved it on Monday.

Fig. 2 shows the architecture.

a. First option
b. Second option
"""
    doc = _convert_adoc(source)

    paragraphs = [item.text for item in doc.texts if item.label == "paragraph"]
    assert paragraphs == [
        "The report was reviewed. Dr. Smith approved it on Monday.",
        "Fig. 2 shows the architecture.",
    ]
    list_items = [item for item in doc.texts if isinstance(item, ListItem)]
    assert [item.text for item in list_items] == ["First option", "Second option"]
    assert all(item.enumerated for item in list_items)


def test_nested_list_belongs_to_the_item_above_it() -> None:
    # A nested list used to be added next to the items of the outer list
    # instead of under the item above it. The outer list then counted it as an
    # item, so "Run the installer" was exported as "3." instead of "2.".
    source = b""". Download the archive
.. Pick the file for your platform
. Run the installer
"""
    doc = _convert_adoc(source)
    download, pick, run = (item for item in doc.texts if isinstance(item, ListItem))
    nested_list = pick.parent.resolve(doc)
    assert nested_list.parent == download.get_ref()
    assert run.parent == download.parent
    assert doc.export_to_markdown() == (
        "1. Download the archive\n"
        "    1. Pick the file for your platform\n"
        "2. Run the installer"
    )


def test_nested_bullet_list_keeps_items_nested_and_in_order() -> None:
    # "**" and "***" mark nested bullet items, the same way ".." does for
    # ordered lists. They used to fall through to paragraph text, which lost the
    # nesting and moved that text after the rest of the list.
    source = b"""* apple
* banana
** banana split
*** with cherries
** banana bread
* cherry
"""
    doc = _convert_adoc(source)
    list_items = [item for item in doc.texts if isinstance(item, ListItem)]
    assert [item.text for item in list_items] == [
        "apple",
        "banana",
        "banana split",
        "with cherries",
        "banana bread",
        "cherry",
    ]
    assert not any(item.enumerated for item in list_items)
    assert doc.export_to_markdown() == (
        "- apple\n"
        "- banana\n"
        "    - banana split\n"
        "        - with cherries\n"
        "    - banana bread\n"
        "- cherry"
    )


def test_wrapped_line_stays_in_its_list_item() -> None:
    # A line right below a list item is more of the text of that item. It used
    # to close the list: the items after it started a new list, numbered from 1
    # again, and the line became a paragraph under the next item.
    source = b""". Download the archive
for your platform
.. Unpack it
   into an empty folder
. Run the installer +
as an administrator
// A comment does not end the text of the item.
and wait

Done.
"""
    doc = _convert_adoc(source)
    list_items = [item for item in doc.texts if isinstance(item, ListItem)]
    assert [item.text for item in list_items] == [
        "Download the archive for your platform",
        "Unpack it into an empty folder",
        "Run the installer\nas an administrator and wait",
    ]
    download, unpack, run = list_items
    assert unpack.parent.resolve(doc).parent == download.get_ref()
    assert run.parent == download.parent
    body_texts = [
        item.text for item in doc.texts if item.content_layer == ContentLayer.BODY
    ]
    assert body_texts[3:] == ["Done."]


def test_wrapped_text_of_a_list_item_ends_at_a_blank_line_or_a_block() -> None:
    source = b"""* apple

Not in the list.

* banana
+
----
code
----
* cherry
== Section
"""
    doc = _convert_adoc(source)
    list_items = [item for item in doc.texts if isinstance(item, ListItem)]
    assert [item.text for item in list_items] == ["apple", "banana", "cherry"]
    paragraph = next(item for item in doc.texts if item.text == "Not in the list.")
    assert paragraph.parent == doc.body.get_ref()
    code = next(item for item in doc.texts if isinstance(item, CodeItem))
    assert code.parent == list_items[1].get_ref()
    assert [item.text for item in doc.texts if item.label == "section_header"] == [
        "Section"
    ]


@pytest.mark.parametrize("delimiter", ["====", "****", "____", "--", "++++"])
def test_delimited_block_ends_the_text_of_a_list_item(delimiter: str) -> None:
    # The opening delimiter of a block is not passed on as a line, so the text
    # of the block was read as more of the item text, and so was the text of
    # a paragraph right above a block.
    source = f"""* apple
{delimiter}
Block text
{delimiter}

A paragraph
{delimiter}
More block text
{delimiter}
""".encode()
    doc = _convert_adoc(source)
    list_items = [item for item in doc.texts if isinstance(item, ListItem)]
    assert [item.text for item in list_items] == ["apple"]
    assert "Block text" not in list_items[0].text
    body_texts = [item.text for item in doc.texts if not isinstance(item, ListItem)]
    assert "A paragraph" in body_texts
    assert "A paragraph More block text" not in body_texts


def test_text_after_a_nested_list_is_not_part_of_the_list() -> None:
    # Ending a list used to close only its innermost level, so the paragraph
    # after a nested list was added to the outer list group, and so was the
    # next list.
    source = b"""* apple
** apple pie

After the list.

* mango
"""
    doc = _convert_adoc(source)
    paragraph = next(item for item in doc.texts if item.text == "After the list.")
    assert paragraph.parent == doc.body.get_ref()
    mango = next(item for item in doc.texts if item.text == "mango")
    assert mango.parent.resolve(doc).parent == doc.body.get_ref()
    assert doc.export_to_markdown() == (
        "- apple\n    - apple pie\n\nAfter the list.\n\n- mango"
    )


def test_bullet_items_under_an_ordered_list_are_nested() -> None:
    # AsciiDoc nests lists by marker, not by indentation: a "*" item after a
    # "." item opens a nested bullet list, and the next "." item returns to the
    # ordered list, also after a deeper "**" item. Both kinds used to share one
    # list group, so "a" was exported as item "3." and "z" joined the bullets.
    source = b""". one
. two

* a
** b

Separate paragraph.

. x
* y
** y2
. z
"""
    doc = _convert_adoc(source)
    list_items = {item.text: item for item in doc.texts if isinstance(item, ListItem)}
    assert [text for text, item in list_items.items() if item.enumerated] == [
        "one",
        "two",
        "x",
        "z",
    ]
    assert list_items["x"].parent == list_items["z"].parent
    assert list_items["y"].parent != list_items["x"].parent
    assert doc.export_to_markdown() == (
        "1. one\n"
        "2. two\n"
        "    - a\n"
        "        - b\n"
        "\n"
        "Separate paragraph.\n"
        "\n"
        "1. x\n"
        "    - y\n"
        "        - y2\n"
        "2. z"
    )


def test_different_bullet_markers_are_nested() -> None:
    # "*" and "-" are different list markers, so a "-" item after a "*" item
    # opens a nested list, as Asciidoctor renders it. Both used to share one
    # bullet list. An item returns to the closest enclosing list with its own
    # marker, also across more than one level ("d" below).
    source = b"""- a
* b
** c
- d

Separate paragraph.

. one
* two
- three
. four
"""
    doc = _convert_adoc(source)
    list_items = {item.text: item for item in doc.texts if isinstance(item, ListItem)}
    assert list_items["a"].parent == list_items["d"].parent
    assert list_items["b"].parent.resolve(doc).parent == list_items["a"].get_ref()
    assert list_items["one"].parent == list_items["four"].parent
    assert doc.export_to_markdown() == (
        "- a\n"
        "    - b\n"
        "        - c\n"
        "- d\n"
        "\n"
        "Separate paragraph.\n"
        "\n"
        "1. one\n"
        "    - two\n"
        "        - three\n"
        "2. four"
    )


def test_literal_block_keeps_its_content_and_following_text() -> None:
    source = b"""= Guide

== One

Before the block.

....
raw literal
second line
....

== Two

After the block.
"""
    doc = _convert_adoc(source)
    code_items = [item for item in doc.texts if isinstance(item, CodeItem)]
    assert [item.text for item in code_items] == ["raw literal\nsecond line"]
    assert "After the block." in doc.export_to_markdown()


def test_literal_block_attaches_caption_to_code_item() -> None:
    # A block title before a literal block must be attached as a proper caption
    # on the CodeItem (FloatingItem), not emitted as a standalone orphan.
    source = b""".Literal example
....
raw literal
....

image::next.png[]
"""
    doc = _convert_adoc(source)
    code_items = [item for item in doc.texts if isinstance(item, CodeItem)]
    assert len(code_items) == 1
    assert code_items[0].text == "raw literal"
    # The block title must be structurally linked as the code item's caption.
    assert len(code_items[0].captions) == 1
    assert code_items[0].captions[0].resolve(doc).text == "Literal example"


def test_block_title_before_list_renders_as_bold_paragraph() -> None:
    # A block title preceding a list (GroupItem) has no caption slot; it must
    # be emitted as a bold PARAGRAPH immediately before the list.
    source = b""".Steps

. First step
. Second step
"""
    doc = _convert_adoc(source)

    from docling_core.types.doc import Formatting

    non_list_texts = [item for item in doc.texts if not isinstance(item, ListItem)]
    assert len(non_list_texts) == 1
    title_item = non_list_texts[0]
    assert title_item.label == DocItemLabel.PARAGRAPH
    assert title_item.text == "Steps"
    assert title_item.formatting == Formatting(bold=True)

    # The block title must appear before the list items in export order.
    md = doc.export_to_markdown()
    assert md.index("**Steps**") < md.index("First step")


def test_parse_picture() -> None:
    line = (
        "image::images/example1.png[Example Image, width=200, height=150, align=center]"
    )
    res = AsciiDocBackend._parse_picture(line)
    assert res
    assert res.get("width", 0) == "200"
    assert res.get("height", 0) == "150"
    assert res.get("uri", "") == "images/example1.png"

    line = "image::renamed-bookmark.png[Renamed bookmark]"
    res = AsciiDocBackend._parse_picture(line)
    assert res
    assert "width" not in res
    assert "height" not in res
    assert res.get("uri", "") == "renamed-bookmark.png"

    line = "image::images/screenshot.png[A screenshot showing a dialog box, containing text fields, buttons, and validation errors, width=604, height=422]"
    res = AsciiDocBackend._parse_picture(line)
    assert res
    assert res.get("width", 0) == "604"
    assert res.get("height", 0) == "422"
    assert res.get("uri", "") == "images/screenshot.png"
    assert (
        res.get("alt", "")
        == "A screenshot showing a dialog box, containing text fields, buttons, and validation errors"
    )


def _cell_texts(line: str) -> list[str]:
    return [cell.text for cell in AsciiDocBackend._parse_table_cells(line)]


def test_table_cell_format_specifiers() -> None:
    # A header row whose cells carry alignment + style specifiers ("^.^h|")
    # must still be detected as a table line and parsed into clean cells.
    line = "^.^h|Field               ^.^h| Description"
    assert AsciiDocBackend._is_table_line(line)
    assert _cell_texts(line) == ["Field", "Description"]

    # A column-spanning specifier ("2+^|") is dropped from the cell text.
    assert _cell_texts("2+^|Spanned ^|Next") == [
        "Spanned",
        "Next",
    ]


def test_table_cell_content_preserved() -> None:
    # Single-letter cells that coincide with style operators (s, h, m, ...) and
    # words ending in one (Eth) must not be mistaken for cell specifiers.
    assert _cell_texts("| s | Strong") == ["s", "Strong"]
    assert _cell_texts("| eth | Eth | Ethernet") == [
        "eth",
        "Eth",
        "Ethernet",
    ]


def test_empty_table_does_not_crash() -> None:
    # An empty table must yield an empty grid rather than raising.
    data = AsciiDocBackend._populate_table_as_grid([])
    assert data.num_rows == 0
    assert data.num_cols == 0


def test_non_numeric_image_dimensions_do_not_crash() -> None:
    # image width/height can be non-numeric in real AsciiDoc (e.g. "50%", "auto").
    # convert() used int(item["width"]) directly, so such an image raised
    # ValueError and failed the whole document; it must fall back to the default
    # size and keep converting the rest of the content.
    from io import BytesIO

    adoc = (
        b"= Title\n\n"
        b"Intro text.\n\n"
        b"image::diagram.png[Architecture, width=50%, height=auto]\n\n"
        b"Text after the image.\n"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(adoc),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="dims.adoc",
    )
    doc = in_doc._backend.convert()

    md = doc.export_to_markdown()
    assert "Intro text." in md
    assert "Text after the image." in md

    assert doc.pictures[0].image is None


def test_local_images_are_embedded_and_missing_images_do_not_break_export(
    tmp_path: Path,
) -> None:
    import pytest

    in_path = Path("tests/data/asciidoc/sources/asciidoc_03.asciidoc")
    options = AsciiDocBackendOptions(
        fetch_images=True,
        enable_local_fetch=True,
        source_uri=in_path,
    )
    in_doc = InputDocument(
        path_or_stream=in_path,
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        backend_options=options,
    )
    with pytest.warns(UserWarning, match="Could not process an image"):
        doc = in_doc._backend.convert()

    assert doc.pictures[0].image is not None
    assert doc.pictures[0].image.uri.scheme == "data"
    assert doc.pictures[1].image is None
    assert doc.pictures[2].image is None

    output_path = tmp_path / "asciidoc_03.md"
    doc.save_as_markdown(output_path, image_mode=ImageRefMode.EMBEDDED)
    assert "data:image/png;base64," in output_path.read_text(encoding="utf-8")


def test_images_not_fetched_when_fetch_images_is_false() -> None:
    """Images are not loaded when fetch_images is False (the default).

    No image data should be loaded even when the source file is on disk and
    enable_local_fetch would otherwise allow it.
    """
    in_path = Path("tests/data/asciidoc/sources/asciidoc_03.asciidoc")
    doc = _get_backend(in_path).convert()

    assert all(pic.image is None for pic in doc.pictures)


def test_asciidocs_examples() -> None:
    fnames = sorted(glob.glob("./tests/data/asciidoc/sources/*.asciidoc"))

    for fname in fnames:
        in_path = Path(fname)
        gt_path = Path("./tests/data/asciidoc/groundtruth/") / f"{in_path.name}"

        doc_backend = _get_backend(in_path)
        doc = doc_backend.convert()

        pred_md = doc.export_to_markdown(compact_tables=True)

        # Verify markdown export
        assert verify_export(pred_md, str(gt_path) + ".md", generate=GEN_TEST_DATA)


def test_utf8_bom_does_not_hide_the_document_title(tmp_path: Path) -> None:
    """A leading UTF-8 BOM must not survive into the first line.

    Decoding with plain utf-8 kept it, so "= Title" started with U+FEFF, was no
    longer recognized as the document title, and the BOM reached the exported
    text. Both the stream and the file path are covered, since each decodes
    separately.
    """
    adoc_bytes = "\ufeff= Document Title\n\nSome body text.\n".encode()

    in_doc = InputDocument(
        path_or_stream=BytesIO(adoc_bytes),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="bom.adoc",
    )
    stream_doc = in_doc._backend.convert()

    adoc_file = tmp_path / "bom.adoc"
    adoc_file.write_bytes(adoc_bytes)
    file_doc = _get_backend(adoc_file).convert()

    for doc in (stream_doc, file_doc):
        assert doc.texts[0].label == "title"
        assert doc.texts[0].text == "Document Title"


def test_inline_formatting_in_paragraphs() -> None:
    # Bold, italic and monospace marks used to stay in the text as literal
    # "*", "_" and "`". Single marks only count at word boundaries, so
    # "snake_case" and "2*3*4" stay plain, as in Asciidoctor.
    source = b"""Some *bold*, _italic_ and `mono` text, with **st**rong.

*_both_* and snake_case_name and 2*3*4.

No marks here.
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(source),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="inline-formatting.adoc",
    )
    doc = in_doc._backend.convert()

    styled = {
        item.text: (item.formatting.bold, item.formatting.italic)
        for item in doc.texts
        if item.formatting is not None
    }
    assert styled == {
        "bold": (True, False),
        "italic": (False, True),
        "st": (True, False),
        "both": (True, True),
    }
    assert [item.text for item in doc.texts if isinstance(item, CodeItem)] == ["mono"]
    # Runs carry their own boundary whitespace; only the block edges are trimmed.
    assert [item.text for item in doc.texts] == [
        "Some ",
        "bold",
        ", ",
        "italic",
        " and ",
        "mono",
        " text, with ",
        "st",
        "rong.",
        "both",
        " and snake_case_name and 2*3*4.",
        "No marks here.",
    ]
    assert doc.export_to_markdown() == (
        "Some **bold**, *italic* and `mono` text, with **st**rong.\n\n"
        "***both*** and snake\\_case\\_name and 2*3*4.\n\n"
        "No marks here."
    )


def test_inline_formatting_marks_and_spans() -> None:
    source = b"""Text with __ui__, ``um`` and *a b c* marks.

Nested **bold _and italic_** text.
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(source),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="inline-spans.adoc",
    )
    doc = in_doc._backend.convert()

    styled = [
        (item.text, item.formatting.bold, item.formatting.italic)
        for item in doc.texts
        if item.formatting is not None
    ]
    assert styled == [
        ("ui", False, True),
        ("a b c", True, False),
        ("bold ", True, False),
        ("and italic", True, True),
    ]
    assert [item.text for item in doc.texts if isinstance(item, CodeItem)] == ["um"]
    assert doc.export_to_markdown() == (
        "Text with *ui*, `um` and **a b c** marks.\n\n"
        "Nested **bold** ***and italic*** text."
    )


def test_links_in_paragraphs() -> None:
    # URL and link macros used to stay in the text as literal markup, such as
    # "https://example.com[Example]". They are now text with a hyperlink.
    source = b"""See https://example.com[Example site], link:docs/install.html[Install]
and mailto:team@example.com[].

Bare https://example.com/a_b/c.html, <https://example.com/x> and
https://example.com[Docs, window=_blank] or https://example.com[*Bold* link^].

Not linked: word:https://example.com.
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(source),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="links.adoc",
    )
    doc = in_doc._backend.convert()

    links = [
        (item.text, str(item.hyperlink), item.formatting is not None)
        for item in doc.texts
        if item.hyperlink is not None
    ]
    assert links == [
        ("Example site", "https://example.com/", False),
        ("Install", str(Path("docs/install.html")), False),
        ("team@example.com", "mailto:team@example.com", False),
        ("https://example.com/a_b/c.html", "https://example.com/a_b/c.html", False),
        ("https://example.com/x", "https://example.com/x", False),
        ("Docs", "https://example.com/", False),
        ("Bold", "https://example.com/", True),
        (" link", "https://example.com/", False),
    ]
    plain = [item.text for item in doc.texts if item.hyperlink is None]
    assert "Not linked: word:https://example.com." in plain
    md = doc.export_to_markdown()
    assert "[Example site](https://example.com/)" in md
    assert "example.com[" not in md
    assert "link:" not in md


def test_malformed_link_target_keeps_text_without_hyperlink() -> None:
    in_doc = InputDocument(
        path_or_stream=BytesIO(b"https://api.example.com:{port}/v1[API]\n"),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="links.adoc",
    )
    doc = in_doc._backend.convert()

    assert [(item.text, item.hyperlink) for item in doc.texts] == [("API", None)]


@pytest.mark.parametrize(
    "source, expected_text",
    [
        ('https://example.com["Docs, API", window=_blank]', "Docs, API"),
        (
            r'https://example.com["Say \"hello\", API", window=_blank]',
            'Say "hello", API',
        ),
        ("https://example.com[window=_blank]", "https://example.com"),
        (r"https://example.com[Array \[index\], window=_blank]", "Array [index]"),
    ],
)
def test_link_labels_and_attributes(source: str, expected_text: str) -> None:
    in_doc = InputDocument(
        path_or_stream=BytesIO(source.encode()),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="link-attributes.adoc",
    )
    doc = in_doc._backend.convert()

    links = [item for item in doc.texts if item.hyperlink is not None]
    assert len(links) == 1
    assert links[0].text == expected_text
    assert str(links[0].hyperlink) == "https://example.com/"
    assert links[0].parent is not None
    assert links[0].parent.resolve(doc).label == GroupLabel.INLINE
    assert "window=_blank" not in doc.export_to_markdown()


def test_url_in_link_label_keeps_outer_hyperlink() -> None:
    in_doc = InputDocument(
        path_or_stream=BytesIO(b"https://outer.example[https://inner.example]"),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="url-label.adoc",
    )
    doc = in_doc._backend.convert()

    links = [item for item in doc.texts if item.hyperlink is not None]
    assert [(item.text, str(item.hyperlink)) for item in links] == [
        ("https://inner.example", "https://outer.example/")
    ]
    assert "[https://inner.example](https://outer.example/)" in doc.export_to_markdown()


def test_inline_code_link_keeps_code_item_and_hyperlink() -> None:
    in_doc = InputDocument(
        path_or_stream=BytesIO(b"https://example.com[`API`]"),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="code-link.adoc",
    )
    doc = in_doc._backend.convert()

    links = [item for item in doc.texts if item.hyperlink is not None]
    assert len(links) == 1
    assert isinstance(links[0], CodeItem)
    assert links[0].text == "API"
    assert str(links[0].hyperlink) == "https://example.com/"
    assert links[0].parent is not None
    assert links[0].parent.resolve(doc).label == GroupLabel.INLINE
    assert "[`API`](https://example.com/)" in doc.export_to_markdown()


def test_links_in_block_titles_of_paragraphs_and_lists() -> None:
    doc = _convert_adoc(
        b".Caption https://example.com[Docs]\n"
        b"Para after title.\n\n"
        b".Steps https://example.com[Docs]\n"
        b"* one\n"
    )

    links = [
        (
            item.text,
            str(item.hyperlink),
            item.formatting is not None and item.formatting.bold,
        )
        for item in doc.texts
        if item.hyperlink is not None
    ]
    assert links == [("Docs", "https://example.com/", True)] * 2
    for item in doc.texts:
        if item.hyperlink is not None:
            assert item.parent is not None
            assert item.parent.resolve(doc).label == GroupLabel.INLINE
    bold = [
        item.text
        for item in doc.texts
        if item.formatting is not None and item.formatting.bold
    ]
    assert "Caption " in bold
    assert "Steps " in bold
    paragraph = next(item for item in doc.texts if item.text == "Para after title.")
    assert paragraph.formatting is None
    assert all("example.com[" not in item.text for item in doc.texts)
    assert "example.com[" not in doc.export_to_markdown()


def test_links_in_block_titles_strip_inline_marks() -> None:
    doc = _convert_adoc(b".The *main* step\nPara after title.\n")

    bold = [
        item.text
        for item in doc.texts
        if item.formatting is not None and item.formatting.bold
    ]
    assert bold == ["The main step"]


@pytest.mark.parametrize(
    "target",
    [
        pytest.param(b"image::x.png[]", id="picture"),
        pytest.param(b"|===\n|a\n|===", id="table"),
        pytest.param(b"----\nx = 1\n----", id="code"),
    ],
)
@pytest.mark.parametrize(
    "title, expected_text, expected_link",
    [
        (b".See https://example.com[Docs]", "See Docs", None),
        (b".https://example.com[Docs]", "Docs", "https://example.com/"),
    ],
)
def test_links_in_block_titles_of_pictures_tables_and_code(
    target: bytes, title: bytes, expected_text: str, expected_link: str | None
) -> None:
    doc = _convert_adoc(title + b"\n" + target + b"\n")

    captions = [item for item in doc.texts if item.label == DocItemLabel.CAPTION]
    assert len(captions) == 1
    assert captions[0].text == expected_text
    actual = None if captions[0].hyperlink is None else str(captions[0].hyperlink)
    assert actual == expected_link


@pytest.mark.parametrize("mark", ["*", "_", "`"])
def test_many_unclosed_inline_marks_stay_plain_text(mark: str) -> None:
    # A long line of opening marks that never close must convert in linear
    # time and keep the marks as plain text.
    line = f" {mark}a" * 16_000
    in_doc = InputDocument(
        path_or_stream=BytesIO(line.encode()),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="unclosed-marks.adoc",
    )

    start = time.monotonic()
    doc = in_doc._backend.convert()
    elapsed = time.monotonic() - start

    assert [item.text for item in doc.texts] == [line.strip()]
    assert doc.texts[0].formatting is None
    assert elapsed < 2.0


def test_heading_flushes_pending_paragraph() -> None:
    # text accumulated before a section header used to be appended to the
    # text after the header and attributed to the wrong section
    src = b"= Doc\n== S1\n=== S1.1\nbody\n== S2\nbody2\n"
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="section-flush.adoc",
    )
    doc = in_doc._backend.convert()

    paras = {
        item.text: item.parent.resolve(doc).text
        for item, _ in doc.iterate_items()
        if item.label.value == "paragraph"
    }
    assert paras == {"body": "S1.1", "body2": "S2"}


def test_symmetric_titles_drop_their_closing_marks() -> None:
    # Asciidoctor accepts titles closed by the marks that open them
    # ("== Title =="); the closing marks used to end up in the heading text.
    # Marks of a different length are part of the title, as in Asciidoctor.
    src = b"= Doc =\n\n== Intro ==\n\ntext\n\n=== Details ==\n"
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="symmetric.adoc",
    )
    doc = in_doc._backend.convert()

    headings = [
        (item.label, item.text)
        for item in doc.texts
        if item.label in (DocItemLabel.TITLE, DocItemLabel.SECTION_HEADER)
    ]
    assert headings == [
        (DocItemLabel.TITLE, "Doc"),
        (DocItemLabel.SECTION_HEADER, "Intro"),
        (DocItemLabel.SECTION_HEADER, "Details =="),
    ]


def test_block_title_without_floating_target_keeps_content() -> None:
    # A block title followed by a paragraph used to absorb every following
    # line as "multiline caption" and drop all of it at EOF.
    src = b"para one\n\n.Procedure\nDo the thing.\n"
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="block-title-paragraph.adoc",
    )
    doc = in_doc._backend.convert()

    texts = [item.text for item, _ in doc.iterate_items()]
    assert "para one" in texts
    assert any("Do the thing." in t for t in texts)


def test_block_title_blank_line_separates_paragraphs() -> None:
    src = b".Overview\n\nBody text.\n"
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="block-title-blank.adoc",
    )
    doc = in_doc._backend.convert()

    texts = [item.text for item, _ in doc.iterate_items()]
    assert "Overview" in texts
    assert "Body text." in texts


def test_text_before_block_title_is_not_merged_with_text_after() -> None:
    # Plain text followed by a block title and more text on the next line:
    # the pre-title paragraph must be emitted before the title, not merged
    # with the paragraph that follows the blank line after the title.
    src = b"text1\n.Caption\ntext2\n\ntext3\n"
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="text-caption-text.adoc",
    )
    doc = in_doc._backend.convert()

    texts = [item.text for item, _ in doc.iterate_items()]
    assert texts == ["text1", "Caption", "text2", "text3"]


def test_block_title_is_not_merged_into_the_paragraph_it_titles() -> None:
    # A block title is a single line; the paragraph after it is ordinary text.
    doc = _convert_adoc(
        b"Intro.\n\n.Block title\nTitled paragraph,\nsecond line.\n\nAfter.\n"
    )

    assert [(item.text, item.formatting) for item in doc.texts] == [
        ("Intro.", None),
        ("Block title", Formatting(bold=True)),
        ("Titled paragraph, second line.", None),
        ("After.", None),
    ]


def test_content_block_delimiters_not_leaked() -> None:
    # paired example/sidebar/open/passthrough/quote/listing delimiters used
    # to render as literal text around their content
    src = b"====\nexample content\n====\nafter\n"
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="example-block.adoc",
    )
    doc = in_doc._backend.convert()

    texts = [item.text for item, _ in doc.iterate_items()]
    assert any("example content" in t for t in texts)
    assert not any("====" in t for t in texts)
    assert "after" in texts


def test_content_block_delimiter_variants() -> None:
    # "****", "____", and "++++" are content-block delimiters handled by
    # _CONTENT_BLOCK_DELIMITERS; their inner lines must be preserved and the
    # delimiter lines must not appear in the output.
    for delim in (b"****", b"____", b"++++"):
        src = delim + b"\ninner\n" + delim + b"\n"
        in_doc = InputDocument(
            path_or_stream=BytesIO(src),
            format=InputFormat.ASCIIDOC,
            backend=AsciiDocBackend,
            filename="delim.adoc",
        )
        doc = in_doc._backend.convert()
        texts = [item.text for item, _ in doc.iterate_items()]
        assert any("inner" in t for t in texts), f"{delim!r}: {texts}"
        assert not any(delim.decode() in t for t in texts), f"{delim!r}: {texts}"


def test_line_comments_not_body_text() -> None:
    # a line starting with // is a comment; it used to render as a paragraph
    src = b"// a comment line\nreal para\n"
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="comments.adoc",
    )
    doc = in_doc._backend.convert()

    texts = [item.text for item, _ in doc.iterate_items()]
    assert not any("comment line" in t for t in texts)
    assert "real para" in texts


def test_comment_block_hides_content() -> None:
    # //// delimited comment blocks hide everything up to the closer
    src = b"////\nhidden text\n////\nvisible\n"
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="comment-block.adoc",
    )
    doc = in_doc._backend.convert()

    texts = [item.text for item, _ in doc.iterate_items()]
    assert not any("hidden" in t for t in texts)
    assert "visible" in texts


def _convert_adoc(
    src: bytes, options: AsciiDocBackendOptions | None = None
) -> DoclingDocument:
    in_doc = InputDocument(
        path_or_stream=BytesIO(src),
        format=InputFormat.ASCIIDOC,
        backend=AsciiDocBackend,
        filename="comments.adoc",
        backend_options=options,
    )
    return in_doc._backend.convert()


def _notes(doc: DoclingDocument) -> list[str]:
    return [
        item.text
        for item, _ in doc.iterate_items(
            included_content_layers={ContentLayer.NOTES},
        )
    ]


def test_comments_are_kept_in_the_notes_layer() -> None:
    doc = _convert_adoc(b"// a review note\nreal para\n")

    assert _notes(doc) == ["a review note"]
    assert "real para" in [item.text for item, _ in doc.iterate_items()]


def test_comment_run_is_one_note_with_its_lines_kept() -> None:
    # consecutive // lines are one comment; the line breaks inside it survive
    doc = _convert_adoc(b"// ask legal about this\n// and check the date\n\nbody\n")

    assert _notes(doc) == ["ask legal about this\nand check the date"]


def test_comment_block_is_kept_verbatim_in_the_notes_layer() -> None:
    # the content of a //// block may be disabled markup, so it is not reflowed
    doc = _convert_adoc(b"////\n* disabled item\n* another\n////\nvisible\n")

    assert _notes(doc) == ["* disabled item\n* another"]
    assert "visible" in [item.text for item, _ in doc.iterate_items()]


def test_empty_comments_add_no_note() -> None:
    doc = _convert_adoc(b"//\n//\n\nbody\n")

    assert _notes(doc) == []


def test_comments_stay_out_of_default_exports() -> None:
    # markdown and HTML leave the notes layer out, so #4394's output stands
    doc = _convert_adoc(b"// a review note\nreal para\n")

    assert doc.export_to_markdown() == "real para"
    assert "a review note" not in doc.export_to_html()
    assert "a review note" in doc.export_to_markdown(
        included_content_layers={ContentLayer.BODY, ContentLayer.NOTES}
    )


def test_capture_comments_disabled_drops_comments() -> None:
    doc = _convert_adoc(
        b"// a review note\nreal para\n",
        AsciiDocBackendOptions(capture_comments=False),
    )

    assert _notes(doc) == []
    assert "real para" in [item.text for item, _ in doc.iterate_items()]


def test_comment_inside_a_content_block_is_a_note_not_body_text() -> None:
    # the lines of an example/sidebar/quote/passthrough/open block used to be
    # passed through unfiltered, so a comment in one leaked as body text
    for delim in (b"====", b"****", b"____", b"++++", b"--"):
        src = delim + b"\n// a note inside\ninner text\n" + delim + b"\n"
        doc = _convert_adoc(src)

        texts = [item.text for item, _ in doc.iterate_items()]
        assert _notes(doc) == ["a note inside"], f"{delim!r}"
        assert "inner text" in texts, f"{delim!r}: {texts}"
        assert not any("a note inside" in t for t in texts), f"{delim!r}: {texts}"


def test_comment_block_hides_a_verbatim_delimiter() -> None:
    # a "----" between //// delimiters is comment text; it used to open a
    # listing block and leak the commented-out lines as a code item
    doc = _convert_adoc(b"before\n\n////\n----\nhidden code\n----\n////\n\nafter\n")

    texts = [item.text for item, _ in doc.iterate_items()]
    assert texts == ["before", "after"], texts
    assert _notes(doc) == ["----\nhidden code\n----"]


def test_comment_does_not_break_the_list_it_sits_in() -> None:
    doc = _convert_adoc(b"* item one\n// a note on item one\n* item two\n")

    items = [item.text for item, _ in doc.iterate_items() if isinstance(item, ListItem)]
    assert items == ["item one", "item two"]
    assert _notes(doc) == ["a note on item one"]


def test_comment_markers_inside_a_listing_stay_code() -> None:
    doc = _convert_adoc(b"----\n// not a comment, this is code\ncode()\n----\n")

    assert _notes(doc) == []
    codes = [item.text for item, _ in doc.iterate_items() if isinstance(item, CodeItem)]
    assert codes == ["// not a comment, this is code\ncode()"]


def test_unclosed_comment_block_comments_out_the_rest() -> None:
    doc = _convert_adoc(b"visible before\n\n////\nhidden rest\nmore hidden\n")

    assert [item.text for item, _ in doc.iterate_items()] == ["visible before"]
    assert _notes(doc) == ["hidden rest\nmore hidden"]


def test_three_slashes_are_body_text_not_a_comment() -> None:
    # only exactly two slashes start a line comment, as in Asciidoctor
    doc = _convert_adoc(b"/// not a comment\n//// nor this\n\n// a note\n")

    assert [item.text for item, _ in doc.iterate_items()] == [
        "/// not a comment //// nor this"
    ]
    assert _notes(doc) == ["a note"]


@pytest.mark.parametrize("delimiter", ["/////", "///////"])
def test_longer_comment_delimiter_needs_an_identical_closer(delimiter: str) -> None:
    src = f"before\n\n{delimiter}\nhidden\n////\nstill hidden\n{delimiter}\n\nafter\n"
    doc = _convert_adoc(src.encode())

    assert [item.text for item, _ in doc.iterate_items()] == ["before", "after"]
    assert _notes(doc) == ["hidden\n////\nstill hidden"]


def _convert_within(src: bytes, seconds: float = 10.0) -> DoclingDocument:
    """Convert `src`, failing rather than hanging if the parser never returns.

    The work runs on a daemon thread so a parser stuck in a loop cannot hold up
    the test session: the deadline turns it into a plain assertion failure and
    the thread dies with the interpreter.
    """
    result: list[DoclingDocument] = []
    worker = threading.Thread(
        target=lambda: result.append(_convert_adoc(src)), daemon=True
    )
    worker.start()
    worker.join(seconds)
    assert not worker.is_alive(), (
        f"convert() did not return within {seconds}s for {src!r}; "
        "the parser is looping over one line"
    )
    return result[0]


def test_unclosed_content_block_delimiter_terminates() -> None:
    # A content block delimiter with no closer used to leave the line cursor in
    # place, so _iter_blocks looped over that one line forever and convert()
    # never returned. The delimiter is markup, so it breaks the paragraph and
    # the text around it survives.
    for delim in (b"====", b"****", b"____", b"++++", b"--"):
        doc = _convert_within(b"before\n" + delim + b"\nafter\n")

        texts = [item.text for item, _ in doc.iterate_items()]
        assert "before" in texts, f"{delim!r}: {texts}"
        assert "after" in texts, f"{delim!r}: {texts}"
        assert not any(delim.decode() in t for t in texts), f"{delim!r}: {texts}"
