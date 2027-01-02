# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Test methods in module docling.backend.patent_uspto_backend.py."""

import logging
import os
import re
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import pytest
from docling_core.types import DoclingDocument
from docling_core.types.doc import (
    DocItemLabel,
    InlineGroup,
    RichTableCell,
    Script,
    TableCell,
    TableData,
    TextItem,
)

from docling.backend.xml.uspto_backend import (
    PatentUsptoDocumentBackend,
    XmlTable,
    _extract_raw_tables,
)
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.document import InputDocument
from docling.document_converter import DocumentConverter

from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import CONFID_PREC, COORD_PREC, verify_document

GENERATE: bool = GEN_TEST_DATA
DATA_PATH: Path = Path("./tests/data/uspto/sources/")
GT_PATH: Path = Path("./tests/data/uspto/groundtruth/")


def test_patent_uspto_grant_aps_accepts_crlf_bytesio(tmp_path: Path) -> None:
    source = DATA_PATH / "pftaps057006474.txt"
    content = b"\r\n".join(source.read_bytes().splitlines()) + b"\r\n"
    path = tmp_path / "pftaps057006474.txt"
    path.write_bytes(content)

    in_doc = InputDocument(
        path_or_stream=path,
        format=InputFormat.XML_USPTO,
        backend=PatentUsptoDocumentBackend,
    )
    stream_backend = PatentUsptoDocumentBackend(
        in_doc=in_doc,
        path_or_stream=BytesIO(content),
    )

    assert stream_backend.is_valid()

    stream_document = stream_backend.convert()
    assert len(stream_document.texts) == 75
    assert stream_document.texts[0].text == "Carbocation containing cyanine-type dye"


@pytest.mark.parametrize(
    "name",
    [
        "pftaps057006474.txt",  # APS text
        "pg06442728.xml",  # grant v2.5
        "pa20010031492.xml",  # application v1
        "ipg07997973.xml",  # ICE v4
    ],
)
def test_patent_uspto_converts_a_stream_source(name: str) -> None:
    """A stream source must convert to the same document as its path.

    ``InputDocument`` reads a stream to its end to hash it, and the backend read
    on from wherever the stream happened to be, so the patent came out empty and
    the document was rejected. That hit every stream source, including a plain
    string path, which ``DocumentConverter`` turns into a stream.
    """
    source = DATA_PATH / name
    converter = DocumentConverter(allowed_formats=[InputFormat.XML_USPTO])

    expected = converter.convert(source).document.export_to_markdown()

    from_stream = converter.convert(
        DocumentStream(name=name, stream=BytesIO(source.read_bytes()))
    ).document
    assert from_stream.export_to_markdown() == expected

    from_string_path = converter.convert(str(source)).document
    assert from_string_path.export_to_markdown() == expected


def _generate_groundtruth(doc: DoclingDocument, file_stem: str) -> None:
    with open(GT_PATH / f"{file_stem}.itxt", "w", encoding="utf-8") as file_obj:
        file_obj.write(doc._export_to_indented_text())
    doc.save_as_json(
        GT_PATH / f"{file_stem}.json",
        coord_precision=COORD_PREC,
        confid_precision=CONFID_PREC,
    )
    doc.save_as_markdown(GT_PATH / f"{file_stem}.md", compact_tables=True)


@pytest.fixture(scope="module")
def patents() -> list[tuple[Path, DoclingDocument]]:
    patent_paths = (
        sorted(DATA_PATH.glob("ip*.xml"))
        + sorted(DATA_PATH.glob("pg*.xml"))
        + sorted(DATA_PATH.glob("pa*.xml"))
        + sorted(DATA_PATH.glob("pftaps*.txt"))
    )
    patents: list[dict[Path, DoclingDocument]] = []
    for in_path in patent_paths:
        in_doc = InputDocument(
            path_or_stream=in_path,
            format=InputFormat.XML_USPTO,
            backend=PatentUsptoDocumentBackend,
        )
        backend = PatentUsptoDocumentBackend(in_doc=in_doc, path_or_stream=in_path)
        logging.info(f"Converting patent from file {in_path}")
        doc = backend.convert()
        assert doc, f"Failed to parse document {in_path}"
        patents.append((in_path, doc))

    return patents


@pytest.fixture(scope="module")
def groundtruth() -> list[tuple[Path, str]]:
    patent_paths = (
        sorted(GT_PATH.glob("ip*"))
        + sorted(GT_PATH.glob("pg*"))
        + sorted(GT_PATH.glob("pa*"))
        + sorted(GT_PATH.glob("pftaps*"))
    )
    groundtruth: list[tuple[Path, str]] = []
    for in_path in patent_paths:
        with open(in_path, encoding="utf-8") as file_obj:
            content = file_obj.read()
            groundtruth.append((in_path, content))

    return groundtruth


@pytest.fixture(scope="module")
def tables() -> list[tuple[Path, TableData]]:
    table_paths = sorted(DATA_PATH.glob("tables*.xml"))
    tables: list[tuple[Path, TableData]] = []
    for in_path in table_paths:
        with open(in_path, encoding="utf-8") as file_obj:
            content = file_obj.read()
            parser = XmlTable(content)
            parsed_table = parser.parse()
            assert parsed_table
            tables.append((in_path, parsed_table))

    return tables


@pytest.mark.skip("Slow test")
def test_patent_export(patents):
    for _, doc in patents:
        with NamedTemporaryFile(suffix=".yaml", delete=False) as tmp_file:
            doc.save_as_yaml(
                Path(tmp_file.name),
                coord_precision=COORD_PREC,
                confid_precision=CONFID_PREC,
            )
            assert os.path.getsize(tmp_file.name) > 0

        with NamedTemporaryFile(suffix=".html", delete=False) as tmp_file:
            doc.save_as_html(Path(tmp_file.name))
            assert os.path.getsize(tmp_file.name) > 0

        with NamedTemporaryFile(suffix=".md", delete=False) as tmp_file:
            doc.save_as_markdown(Path(tmp_file.name))
            assert os.path.getsize(tmp_file.name) > 0


def test_patent_groundtruth(patents, groundtruth):
    gt_stems: list[str] = [item[0].stem for item in groundtruth]
    gt_names: dict[str, str] = {item[0].name: item[1] for item in groundtruth}
    for path, doc in patents:
        if path.stem not in gt_stems:
            continue
        md_name = path.stem + ".md"
        if md_name in gt_names:
            pred_md = doc.export_to_markdown(compact_tables=True)
            assert pred_md == gt_names[md_name], (
                f"Markdown file mismatch against groundtruth {md_name}"
            )
        json_path = path.with_suffix(".json")
        if json_path.stem in gt_names:
            assert verify_document(doc, str(json_path), GENERATE), (
                f"JSON file mismatch against groundtruth {json_path}"
            )
        itxt_name = path.stem + ".itxt"
        if itxt_name in gt_names:
            pred_itxt = doc._export_to_indented_text()
            assert pred_itxt == gt_names[itxt_name], (
                f"Indented text file mismatch against groundtruth {itxt_name}"
            )


def test_tables(tables):
    """Test the table parser."""
    # CHECK table in file tables_20180000016.xml
    file_name = "tables_ipa20180000016.xml"
    file_table = next(item[1] for item in tables if item[0].name == file_name)
    assert file_table.num_rows == 13
    assert file_table.num_cols == 10
    assert len(file_table.table_cells) == 130


def test_table_out_of_range_namest_does_not_crash():
    """An entry whose numeric namest points past the declared columns must degrade, not crash."""
    xml = (
        '<table><tgroup cols="2">'
        '<colspec colname="1" colwidth="1"/><colspec colname="2" colwidth="1"/>'
        '<tbody><row><entry namest="9">a</entry></row></tbody>'
        "</tgroup></table>"
    )
    table = XmlTable(xml).parse()
    assert table is not None
    assert table.num_cols == 2
    # the malformed cell is dropped; a well-formed sibling table still parses
    well_formed = (
        '<table><tgroup cols="2">'
        '<colspec colname="1" colwidth="1"/><colspec colname="2" colwidth="1"/>'
        "<tbody><row><entry>a</entry><entry>b</entry></row></tbody>"
        "</tgroup></table>"
    )
    ok = XmlTable(well_formed).parse()
    assert ok is not None
    assert [cell.text for cell in ok.table_cells] == ["a", "b"]


@pytest.mark.parametrize(
    ("sup", "sub"),
    [
        ("sup", "sub"),  # ICE
        ("superscript", "subscript"),  # application v1
        ("SP", "SB"),  # grant v2.5
    ],
)
def test_table_cell_scripts_are_rich_cells(sup: str, sub: str) -> None:
    """A table entry with a sub- or superscript becomes a rich cell.

    The cell refers to an inline group under the table. Each text item of the
    group has the script of its run. An entry without a script stays a plain cell.
    """
    xml = (
        '<table><tgroup cols="4">'
        '<colspec colname="1" colwidth="1"/><colspec colname="2" colwidth="1"/>'
        '<colspec colname="3" colwidth="1"/><colspec colname="4" colwidth="1"/>'
        "<tbody><row>"
        "<entry>plain</entry>"
        f"<entry>ZnSO<{sub}>4</{sub}></entry>"
        '<entry namest="3" nameend="4">'
        f"m<{sup}>&#x2212;2 </{sup}>s<{sup}>&#x2212;1</{sup}></entry>"
        "</row></tbody></tgroup></table>"
    )
    doc = DoclingDocument(name="scripts")
    item = doc.add_table(data=TableData(num_rows=0, num_cols=0, table_cells=[]))
    table_parser = XmlTable(xml)
    table = table_parser.parse()
    assert table is not None
    item.data = table

    table_parser.add_rich_cells(doc, item)

    cells = item.data.table_cells
    assert [type(cell) for cell in cells] == [
        TableCell,
        RichTableCell,
        TableCell,  # the first copy of the spanning entry
        RichTableCell,
    ]
    runs = []
    for cell in cells:
        if isinstance(cell, RichTableCell):
            group = cell.ref.resolve(doc)
            assert isinstance(group, InlineGroup)
            assert group.parent is not None and group.parent.resolve(doc) is item
            texts = [child.resolve(doc) for child in group.children]
            assert all(isinstance(text, TextItem) for text in texts)
            assert "".join(text.text for text in texts) == cell.text
            runs.append([(text.text, text.formatting.script) for text in texts])
    assert runs == [
        [("ZnSO", Script.BASELINE), ("4", Script.SUB)],
        [
            ("m", Script.BASELINE),
            ("\u22122 ", Script.SUPER),
            ("s", Script.BASELINE),
            ("\u22121", Script.SUPER),
        ],
    ]
    assert "ZnSO<sub>4</sub>" in doc.export_to_html()


def _parse_table_rows(ncols: int, rows: str) -> TableData:
    colspecs = "".join(
        f'<colspec colname="col{i}" colwidth="50pt"/>' for i in range(1, ncols + 1)
    )
    return XmlTable(
        f'<table><tgroup cols="{ncols}">{colspecs}{rows}</tgroup></table>'
    ).parse()


@pytest.mark.parametrize("named", [True, False])
def test_table_row_span_keeps_the_next_rows_aligned(named: bool) -> None:
    """The layout of table 1 in US20230125351A1, with and without column names."""
    rows = (
        '<thead><row><entry colname="col1">MODE</entry><entry colname="col2">SUB-MODE'
        '</entry><entry colname="col3">FIGURE</entry></row></thead><tbody>'
        '<row><entry colname="col1" morerows="1">PARK</entry>'
        '<entry colname="col2">STORING</entry><entry colname="col3">2</entry></row>'
        '<row><entry colname="col2">SETTING</entry><entry colname="col3">3</entry></row>'
        '<row><entry colname="col1">EXIT</entry><entry colname="col2">USAGE</entry>'
        '<entry colname="col3">4</entry></row></tbody>'
    )
    if not named:
        rows = re.sub(r' colname="col\d"', "", rows)

    data = _parse_table_rows(3, rows)

    assert [[cell.text for cell in row] for row in data.grid] == [
        ["MODE", "SUB-MODE", "FIGURE"],
        ["PARK", "STORING", "2"],
        ["PARK", "SETTING", "3"],
        ["EXIT", "USAGE", "4"],
    ]
    park = data.grid[1][0]
    assert (park.row_span, park.start_row_offset_idx, park.end_row_offset_idx) == (
        2,
        1,
        3,
    )


def test_table_row_span_in_header_with_named_column_spans() -> None:
    data = _parse_table_rows(
        4,
        '<thead><row><entry colname="col1" morerows="1">Event</entry>'
        '<entry namest="col2" nameend="col3">SGI</entry>'
        '<entry colname="col4" morerows="5">Increase</entry></row>'
        '<row><entry colname="col2">Avg</entry><entry colname="col3">SE</entry></row>'
        "</thead><tbody><row><entry>a</entry><entry>1</entry><entry>2</entry>"
        "<entry>3</entry></row></tbody>",
    )

    assert [[cell.text for cell in row] for row in data.grid] == [
        ["Event", "SGI", "SGI", "Increase"],
        ["Event", "Avg", "SE", "Increase"],
        ["a", "1", "2", "3"],
    ]


def test_table_row_span_over_a_dropped_empty_row() -> None:
    data = _parse_table_rows(
        2,
        '<tbody><row><entry morerows="2">a</entry><entry>1</entry></row>'
        "<row><entry/></row><row><entry>2</entry></row>"
        "<row><entry>b</entry><entry>3</entry></row></tbody>",
    )

    assert [[cell.text for cell in row] for row in data.grid] == [
        ["a", "1"],
        ["a", "2"],
        ["b", "3"],
    ]


@pytest.mark.parametrize("morerows", ["99999999999", "9" * 5000])
def test_table_row_span_is_limited_to_the_table(morerows: str) -> None:
    data = _parse_table_rows(
        2,
        f'<tbody><row><entry morerows="{morerows}">a</entry><entry>1</entry></row>'
        "<row><entry>2</entry></row></tbody>",
    )

    assert [[cell.text for cell in row] for row in data.grid] == [
        ["a", "1"],
        ["a", "2"],
    ]
    assert data.grid[0][0].row_span == 2


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param(
            '<row><entry morerows="1">a</entry><entry>1</entry></row>'
            "<row><entry>b</entry><entry>2</entry></row>",
            [["a", "1"], ["b", "2"]],
            id="full row below a row span",
        ),
        pytest.param(
            '<row><entry colname="col2">1</entry>'
            '<entry colname="col1" morerows="1">a</entry></row>'
            "<row><entry>2</entry></row>",
            [["a", "1"], ["a", "2"]],
            id="names out of order",
        ),
        pytest.param(
            '<row><entry morerows="\u00b2">a</entry><entry>1</entry></row>',
            [["a", "1"]],
            id="not a decimal number",
        ),
    ],
)
def test_table_with_irregular_rows_keeps_all_text(
    rows: str, expected: list[list[str]]
) -> None:
    data = _parse_table_rows(2, f"<tbody>{rows}</tbody>")

    assert [[cell.text for cell in row] for row in data.grid] == expected


def test_table_entries_without_name_and_unnamed_colspec() -> None:
    data = XmlTable(
        '<table><tgroup cols="2"><colspec colname="a" colwidth="50pt"/>'
        '<colspec colwidth="50pt"/><tbody><row><entry>X</entry><entry>Y</entry></row>'
        "</tbody></tgroup></table>"
    ).parse()

    assert [[cell.text for cell in row] for row in data.grid] == [["X", "Y"]]


@pytest.mark.parametrize(
    ("xml", "expected"),
    [
        pytest.param(
            '<table><tgroup cols="2">'
            "<thead><row><entry>Metric</entry><entry>Amount</entry></row></thead>"
            "<tbody><row><entry>Revenue</entry><entry>100</entry></row></tbody>"
            "</tgroup></table>",
            [["Metric", "Amount"], ["Revenue", "100"]],
            id="no-colspecs",
        ),
        pytest.param(
            '<table><tgroup cols="2">'
            '<colspec colname="c1" colwidth="50pt"/>'
            "<tbody><row><entry>A</entry><entry>B</entry></row></tbody>"
            "</tgroup></table>",
            [["A", "B"]],
            id="fewer-colspecs-than-cols",
        ),
        pytest.param(
            '<table><tgroup cols="2">'
            '<colspec colname="c1"/><colspec colname="c2"/>'
            "<tbody><row><entry>A</entry><entry>B</entry></row></tbody>"
            "</tgroup></table>",
            [["A", "B"]],
            id="omitted-colwidth",
        ),
        pytest.param(
            '<table><tgroup cols="3">'
            '<colspec colname="c1" colwidth="1*"/>'
            '<colspec colname="c2" colwidth="2*"/>'
            '<colspec colname="c3" colwidth="*"/>'
            "<tbody><row><entry>A</entry><entry>B</entry><entry>C</entry></row></tbody>"
            "</tgroup></table>",
            [["A", "B", "C"]],
            id="proportional-colwidths",
        ),
        pytest.param(
            '<table><tgroup cols="4">'
            '<colspec colname="c1" colwidth="1in"/>'
            '<colspec colname="c2" colwidth="2.54cm"/>'
            '<colspec colname="c3" colwidth="6pc"/>'
            '<colspec colname="c4" colwidth="6pi"/>'
            "<tbody><row><entry>A</entry><entry>B</entry><entry>C</entry>"
            "<entry>D</entry></row></tbody></tgroup></table>",
            [["A", "B", "C", "D"]],
            id="standard-cals-units",
        ),
        pytest.param(
            '<table><tgroup cols="2">'
            '<colspec colname="c1" colwidth="auto"/>'
            '<colspec colname="c2" colwidth=""/>'
            "<tbody><row><entry>A</entry><entry>B</entry></row></tbody>"
            "</tgroup></table>",
            [["A", "B"]],
            id="unrecognized-colwidth-fallback",
        ),
    ],
)
def test_table_optional_colspecs_and_cals_colwidths(
    xml: str, expected: list[list[str]]
) -> None:
    data = XmlTable(xml).parse()
    assert data is not None

    assert [[cell.text for cell in row] for row in data.grid] == expected


def test_table_multiple_tgroups_align_converted_cals_units() -> None:
    """Different units with the same physical width align without float drift."""
    xml = (
        "<table>"
        '<tgroup cols="3">'
        '<colspec colname="a" colwidth="2.54cm"/>'
        '<colspec colname="b" colwidth="72pt"/>'
        '<colspec colname="c" colwidth="6pc"/>'
        "<tbody><row><entry>g1a</entry><entry>g1b</entry><entry>g1c</entry></row></tbody>"
        "</tgroup>"
        '<tgroup cols="3">'
        '<colspec colname="d" colwidth="1in"/>'
        '<colspec colname="e" colwidth="6pi"/>'
        '<colspec colname="f" colwidth="1in"/>'
        "<tbody><row><entry>g2a</entry><entry>g2b</entry><entry>g2c</entry></row></tbody>"
        "</tgroup>"
        '<tgroup cols="2">'
        '<colspec colname="g" colwidth="2in"/>'
        '<colspec colname="h" colwidth="1in"/>'
        "<tbody><row><entry>g3ab</entry><entry>g3c</entry></row></tbody>"
        "</tgroup>"
        "</table>"
    )
    data = XmlTable(xml).parse()
    assert data is not None

    assert (data.num_rows, data.num_cols) == (3, 3)
    assert [[cell.text for cell in row] for row in data.grid] == [
        ["g1a", "g1b", "g1c"],
        ["g2a", "g2b", "g2c"],
        ["g3ab", "g3ab", "g3c"],
    ]
    span_cell = data.grid[2][0]
    assert (
        span_cell.col_span,
        span_cell.start_col_offset_idx,
        span_cell.end_col_offset_idx,
    ) == (
        2,
        0,
        2,
    )


def test_table_narrower_first_tgroup_does_not_drop_table() -> None:
    """A narrower leading tgroup must not fail offset alignment."""
    xml = (
        "<table>"
        '<tgroup cols="1">'
        '<colspec colname="a" colwidth="50pt"/>'
        "<tbody><row><entry>g1</entry></row></tbody>"
        "</tgroup>"
        '<tgroup cols="2">'
        '<colspec colname="b" colwidth="50pt"/>'
        '<colspec colname="c" colwidth="50pt"/>'
        "<tbody><row><entry>g2a</entry><entry>g2b</entry></row></tbody>"
        "</tgroup>"
        "</table>"
    )
    data = XmlTable(xml).parse()
    assert data is not None

    assert (data.num_rows, data.num_cols) == (2, 2)
    assert [[cell.text for cell in row] for row in data.grid] == [
        ["g1", "g1"],
        ["g2a", "g2b"],
    ]
    span_cell = data.grid[0][0]
    assert (
        span_cell.col_span,
        span_cell.start_col_offset_idx,
        span_cell.end_col_offset_idx,
    ) == (2, 0, 2)


def test_table_cell_script_runs_match_stripped_cell_text() -> None:
    """The runs of a rich cell add up to the stripped cell text.

    A whitespace-only run at the start or the end of the entry must not leave
    a space at the edge of the next or previous run.
    """
    xml = (
        '<table><tgroup cols="2">'
        '<colspec colname="1" colwidth="1"/><colspec colname="2" colwidth="1"/>'
        "<tbody><row>"
        "<entry> <sub> 4</sub>x</entry>"
        "<entry>y<sup>2 </sup> </entry>"
        "</row></tbody></tgroup></table>"
    )
    doc = DoclingDocument(name="scripts")
    item = doc.add_table(data=TableData(num_rows=0, num_cols=0, table_cells=[]))
    table_parser = XmlTable(xml)
    table = table_parser.parse()
    assert table is not None
    item.data = table

    table_parser.add_rich_cells(doc, item)

    runs = []
    for cell in item.data.table_cells:
        assert isinstance(cell, RichTableCell)
        group = cell.ref.resolve(doc)
        texts = [child.resolve(doc) for child in group.children]
        assert "".join(text.text for text in texts) == cell.text
        runs.append([(text.text, text.formatting.script) for text in texts])
    assert runs == [
        [("4", Script.SUB), ("x", Script.BASELINE)],
        [("y", Script.BASELINE), ("2", Script.SUPER)],
    ]


def test_table_cell_scripts_after_dropped_and_cleared_rows() -> None:
    """Rich cells stay on their own cell after an empty row and a cleared row.

    An empty row is dropped from the table. A row with more entries than columns
    keeps its place but is cleared, and its scripts must not become rich cells.
    """
    xml = (
        '<table><tgroup cols="2">'
        '<colspec colname="1" colwidth="1"/><colspec colname="2" colwidth="1"/>'
        "<tbody>"
        "<row><entry>a<sub>1</sub></entry><entry>b</entry></row>"
        "<row><entry></entry><entry></entry></row>"
        "<row><entry>c<sub>8</sub></entry><entry>d</entry><entry>e</entry></row>"
        "<row><entry>f</entry><entry>g<sup>2</sup></entry></row>"
        "</tbody></tgroup></table>"
    )
    doc = DoclingDocument(name="scripts")
    item = doc.add_table(data=TableData(num_rows=0, num_cols=0, table_cells=[]))
    table_parser = XmlTable(xml)
    table = table_parser.parse()
    assert table is not None
    item.data = table

    table_parser.add_rich_cells(doc, item)

    assert (item.data.num_rows, item.data.num_cols) == (3, 2)
    grid_text = [[cell.text for cell in row] for row in item.data.grid]
    assert grid_text == [["a1", "b"], ["", ""], ["f", "g2"]]
    rich = {}
    for cell in item.data.table_cells:
        if isinstance(cell, RichTableCell):
            group = cell.ref.resolve(doc)
            texts = [child.resolve(doc) for child in group.children]
            rich[(cell.start_row_offset_idx, cell.start_col_offset_idx)] = [
                (text.text, text.formatting.script) for text in texts
            ]
    assert rich == {
        (0, 0): [("a", Script.BASELINE), ("1", Script.SUB)],
        (2, 1): [("g", Script.BASELINE), ("2", Script.SUPER)],
    }


@pytest.mark.parametrize("opening", [b"    <table ", b"\t<table\n", b"<table\t"])
def test_patent_table_survives_xml_indentation(opening: bytes) -> None:
    """Whitespace before the table or its attributes must not erase the grid."""
    source = (DATA_PATH / "ipa20180000016.xml").read_bytes()
    indented = source.replace(b"\n<table ", b"\n" + opening, 1)
    converter = DocumentConverter(allowed_formats=[InputFormat.XML_USPTO])
    original = converter.convert(DATA_PATH / "ipa20180000016.xml").document
    doc = converter.convert(
        DocumentStream(name="indented.xml", stream=BytesIO(indented))
    ).document
    assert len(doc.tables) == 1
    table = doc.tables[0].data
    assert table == original.tables[0].data
    assert any(cell.text == "Fluorescent material" for cell in table.table_cells)
    assert "Fluorescent material" in doc.export_to_markdown()


def test_extract_raw_tables_matches_only_complete_tag_names() -> None:
    content = "  <tables>\n  <table-info>ignore</table-info>\n  <table>a</table>\n<table>b</table>"
    assert _extract_raw_tables(content) == ["<table>a</table>", "<table>b</table>"]


def test_extract_raw_tables_matches_line_leading_tables():
    """Tables start at a line-leading ``<table `` and end at the next ``</table>``."""
    content = (
        '<p>inline <table id="skip">no</table></p>\n'
        '<table id="t1">\n<table id="nested">\n</table>\n'
        '<table id="t2">b</table> tail\n'
        '<table id="open">\n'
    )
    assert _extract_raw_tables(content) == [
        '<table id="t1">\n<table id="nested">\n</table>',
        '<table id="t2">b</table>',
    ]


def test_extract_raw_tables_stops_at_unterminated_tables():
    """Many unterminated ``<table `` lines must not trigger a quadratic scan (#4410)."""
    content = '<table id="t1">a</table>\n' + '<table id="open">\n' * 200_000

    assert _extract_raw_tables(content) == ['<table id="t1">a</table>']


def test_patent_uspto_ice(patents):
    """Test applications and grants Full Text Data/XML Version 4.x ICE."""

    # CHECK application doc number 20200022300
    file_name = "ipa20200022300.xml"
    doc = next(item[1] for item in patents if item[0].name == file_name)
    if GENERATE:
        _generate_groundtruth(doc, Path(file_name).stem)

    assert doc.name == file_name
    texts = doc.texts
    assert len(texts) == 78
    assert isinstance(texts[0], TextItem)
    assert (
        texts[0].text
        == "SYSTEM FOR CONTROLLING THE OPERATION OF AN ACTUATOR MOUNTED ON A SEED PLANTING IMPLEMENT"
    )
    assert texts[0].label == DocItemLabel.TITLE
    assert texts[0].parent.cref == "#/body"
    assert isinstance(texts[1], TextItem)
    assert texts[1].text == "ABSTRACT"
    assert texts[1].label == DocItemLabel.SECTION_HEADER
    assert texts[1].parent.cref == "#/texts/0"
    assert isinstance(texts[2], TextItem)
    assert texts[2].text == (
        "In one aspect, a system for controlling an operation of an actuator mounted "
        "on a seed planting implement may include an actuator configured to adjust a "
        "position of a row unit of the seed planting implement relative to a toolbar "
        "of the seed planting implement. The system may also include a flow restrictor"
        " fluidly coupled to a fluid chamber of the actuator, with the flow restrictor"
        " being configured to reduce a rate at which fluid is permitted to exit the "
        "fluid chamber in a manner that provides damping to the row unit. Furthermore,"
        " the system may include a valve fluidly coupled to the flow restrictor in a "
        "parallel relationship such that the valve is configured to permit the fluid "
        "exiting the fluid chamber to flow through the flow restrictor and the fluid "
        "entering the fluid chamber to bypass the flow restrictor."
    )
    assert texts[2].label == DocItemLabel.PARAGRAPH
    assert texts[2].parent.cref == "#/texts/1"
    assert isinstance(texts[3], TextItem)
    assert texts[3].text == "FIELD"
    assert texts[3].label == DocItemLabel.SECTION_HEADER
    assert texts[3].parent.cref == "#/texts/0"
    assert isinstance(texts[4], TextItem)
    assert texts[4].text == (
        "The present disclosure generally relates to seed planting implements and, "
        "more particularly, to systems for controlling the operation of an actuator "
        "mounted on a seed planting implement in a manner that provides damping to "
        "one or more components of the seed planting implement."
    )
    assert texts[4].label == DocItemLabel.PARAGRAPH
    assert texts[4].parent.cref == "#/texts/3"
    assert isinstance(texts[5], TextItem)
    assert texts[5].text == "BACKGROUND"
    assert texts[5].label == DocItemLabel.SECTION_HEADER
    assert texts[5].parent.cref == "#/texts/0"
    assert isinstance(texts[6], TextItem)
    assert texts[6].text == (
        "Modern farming practices strive to increase yields of agricultural fields. In"
        " this respect, seed planting implements are towed behind a tractor or other "
        "work vehicle to deposit seeds in a field. For example, seed planting "
        "implements typically include one or more ground engaging tools or openers "
        "that form a furrow or trench in the soil. One or more dispensing devices of "
        "the seed planting implement may, in turn, deposit seeds into the furrow(s). "
        "After deposition of the seeds, a packer wheel may pack the soil on top of the"
        " deposited seeds."
    )
    assert texts[6].label == DocItemLabel.PARAGRAPH
    assert texts[6].parent.cref == "#/texts/5"
    assert isinstance(texts[7], TextItem)
    assert texts[7].text == (
        "In certain instances, the packer wheel may also control the penetration depth"
        " of the furrow. In this regard, the position of the packer wheel may be moved"
        " vertically relative to the associated opener(s) to adjust the depth of the "
        "furrow. Additionally, the seed planting implement includes an actuator "
        "configured to exert a downward force on the opener(s) to ensure that the "
        "opener(s) is able to penetrate the soil to the depth set by the packer wheel."
        " However, the seed planting implement may bounce or chatter when traveling at"
        " high speeds and/or when the opener(s) encounters hard or compacted soil. As "
        "such, operators generally operate the seed planting implement with the "
        "actuator exerting more downward force on the opener(s) than is necessary in "
        "order to prevent such bouncing or chatter. Operation of the seed planting "
        "implement with excessive down pressure applied to the opener(s), however, "
        "reduces the overall stability of the seed planting implement."
    )
    assert texts[7].label == DocItemLabel.PARAGRAPH
    assert texts[7].parent.cref == "#/texts/5"
    assert isinstance(texts[8], TextItem)
    assert texts[8].text == (
        "Accordingly, an improved system for controlling the operation of an actuator "
        "mounted on s seed planting implement to enhance the overall operation of the "
        "implement would be welcomed in the technology."
    )
    assert texts[8].label == DocItemLabel.PARAGRAPH
    assert texts[8].parent.cref == "#/texts/5"
    assert isinstance(texts[9], TextItem)
    assert texts[9].text == "BRIEF DESCRIPTION"
    assert texts[9].label == DocItemLabel.SECTION_HEADER
    assert texts[9].parent.cref == "#/texts/0"
    assert isinstance(texts[15], TextItem)
    assert texts[15].text == "BRIEF DESCRIPTION OF THE DRAWINGS"
    assert texts[15].label == DocItemLabel.SECTION_HEADER
    assert texts[15].parent.cref == "#/texts/0"
    assert isinstance(texts[17], TextItem)
    assert texts[17].text == (
        "FIG. 1 illustrates a perspective view of one embodiment of a seed planting "
        "implement in accordance with aspects of the present subject matter;"
    )
    assert texts[17].label == DocItemLabel.PARAGRAPH
    assert texts[17].parent.cref == "#/texts/15"
    assert isinstance(texts[27], TextItem)
    assert texts[27].text == "DETAILED DESCRIPTION"
    assert texts[27].label == DocItemLabel.SECTION_HEADER
    assert texts[27].parent.cref == "#/texts/0"
    assert isinstance(texts[57], TextItem)
    assert texts[57].text == (
        "This written description uses examples to disclose the technology, including "
        "the best mode, and also to enable any person skilled in the art to practice "
        "the technology, including making and using any devices or systems and "
        "performing any incorporated methods. The patentable scope of the technology "
        "is defined by the claims, and may include other examples that occur to those "
        "skilled in the art. Such other examples are intended to be within the scope "
        "of the claims if they include structural elements that do not differ from the"
        " literal language of the claims, or if they include equivalent structural "
        "elements with insubstantial differences from the literal language of the "
        "claims."
    )
    assert texts[57].label == DocItemLabel.PARAGRAPH
    assert texts[57].parent.cref == "#/texts/27"
    assert isinstance(texts[58], TextItem)
    assert texts[58].text == "CLAIMS"
    assert texts[58].label == DocItemLabel.SECTION_HEADER
    assert texts[58].parent.cref == "#/texts/0"
    assert isinstance(texts[77], TextItem)
    assert texts[77].text == (
        "19. The system of claim 18, wherein the flow restrictor and the valve are "
        "fluidly coupled in a parallel relationship."
    )
    assert texts[77].label == DocItemLabel.PARAGRAPH
    assert texts[77].parent.cref == "#/texts/58"

    # CHECK application doc number 20180000016 for HTML entities, level 2 headings, tables
    file_name = "ipa20180000016.xml"
    doc = next(item[1] for item in patents if item[0].name == file_name)
    if GENERATE:
        _generate_groundtruth(doc, Path(file_name).stem)

    assert doc.name == file_name
    texts = doc.texts
    assert len(texts) == 188  # 5 text items of the rich table cells
    assert isinstance(texts[0], TextItem)
    assert texts[0].text == "LIGHT EMITTING DEVICE AND PLANT CULTIVATION METHOD"
    assert texts[0].label == DocItemLabel.TITLE
    assert texts[0].parent.cref == "#/body"
    assert isinstance(texts[1], TextItem)
    assert texts[1].text == "ABSTRACT"
    assert texts[1].label == DocItemLabel.SECTION_HEADER
    assert texts[1].parent.cref == "#/texts/0"
    assert isinstance(texts[2], TextItem)
    assert texts[2].text == (
        "Provided is a light emitting device that includes a light emitting element "
        "having a light emission peak wavelength ranging from 380 nm to 490 nm, and a "
        "fluorescent material excited by light from the light emitting element and "
        "emitting light having at a light emission peak wavelength ranging from 580 nm"
        " or more to less than 680 nm. The light emitting device emits light having a "
        "ratio R/B of a photon flux density R to a photon flux density B ranging from "
        "2.0 to 4.0 and a ratio R/FR of the photon flux density R to a photon flux "
        "density FR ranging from 0.7 to 13.0, the photon flux density R being in a "
        "wavelength range of 620 nm or more and less than 700 nm, the photon flux "
        "density B being in a wavelength range of 380 nm or more and 490 nm or less, "
        "and the photon flux density FR being in a wavelength range of 700 nm or more "
        "and 780 nm or less."
    )
    assert isinstance(texts[3], TextItem)
    assert texts[3].text == "CROSS-REFERENCE TO RELATED APPLICATION"
    assert texts[3].label == DocItemLabel.SECTION_HEADER
    assert texts[3].parent.cref == "#/texts/0"
    assert isinstance(texts[4], TextItem)
    assert texts[5].text == "BACKGROUND"
    assert texts[5].label == DocItemLabel.SECTION_HEADER
    assert texts[5].parent.cref == "#/texts/0"
    assert isinstance(texts[6], TextItem)
    assert texts[6].text == "Technical Field"
    assert texts[6].label == DocItemLabel.SECTION_HEADER
    assert texts[6].parent.cref == "#/texts/0"
    assert isinstance(texts[7], TextItem)
    assert texts[7].text == (
        "The present disclosure relates to a light emitting device and a plant "
        "cultivation method."
    )
    assert texts[7].label == DocItemLabel.PARAGRAPH
    assert texts[7].parent.cref == "#/texts/6"
    assert isinstance(texts[8], TextItem)
    assert texts[8].text == "Description of Related Art"
    assert texts[8].label == DocItemLabel.SECTION_HEADER
    assert texts[8].parent.cref == "#/texts/0"
    assert isinstance(texts[63], TextItem)
    assert texts[63].text == (
        "wherein r, s, and t are numbers satisfying 0≦r≦1.0, 0≦s≦1.0, 0<t<1.0, and "
        "r+s+t≦1.0."
    )
    assert texts[63].label == DocItemLabel.PARAGRAPH
    assert texts[63].parent.cref == "#/texts/51"
    assert isinstance(texts[89], TextItem)
    assert texts[89].text == (
        "Examples of the compound containing Al, Ga, or In specifically include Al₂O₃, "
        "Ga₂O₃, and In₂O₃."
    )
    assert texts[89].label == DocItemLabel.PARAGRAPH
    assert texts[89].parent.cref == "#/texts/87"

    # CHECK application doc number 20110039701 for complex long tables
    file_name = "ipa20110039701.xml"
    doc = next(item[1] for item in patents if item[0].name == file_name)
    assert doc.name == file_name
    assert len(doc.tables) == 17


def test_patent_uspto_grant_v2(patents):
    """Test applications and grants Full Text Data/APS."""

    # CHECK application doc number 06442728
    file_name = "pg06442728.xml"
    doc = next(item[1] for item in patents if item[0].name == file_name)
    if GENERATE:
        _generate_groundtruth(doc, Path(file_name).stem)

    assert doc.name == file_name
    texts = doc.texts
    assert len(texts) == 108
    assert isinstance(texts[0], TextItem)
    assert texts[0].text == "Methods and apparatus for turbo code"
    assert texts[0].label == DocItemLabel.TITLE
    assert texts[0].parent.cref == "#/body"
    assert isinstance(texts[1], TextItem)
    assert texts[1].text == "ABSTRACT"
    assert texts[1].label == DocItemLabel.SECTION_HEADER
    assert texts[1].parent.cref == "#/texts/0"
    assert isinstance(texts[2], TextItem)
    assert texts[2].text == (
        "An interleaver receives incoming data frames of size N. The interleaver "
        "indexes the elements of the frame with an N₁×N₂ index array. The interleaver "  # noqa: RUF001
        "then effectively rearranges (permutes) the data by permuting the rows of the "
        "index array. The interleaver employs the equation I(j,k)=I(j,αjk+βj)modP) to "  # noqa: RUF001
        "permute the columns (indexed by k) of each row (indexed by j). P is at least "
        "equal to N₂, βj is a constant which may be different for each row, and each "
        "αj is a relative prime number relative to P. After permuting, the "  # noqa: RUF001
        "interleaver outputs the data in a different order than received (e.g., "
        "receives sequentially row by row, outputs sequentially each column by column)."
    )
    # check that the formula has been skipped
    assert texts[43].text == (
        "Calculating the specified equation with the specified values for permuting "
        "row 0 of array D 350 into row 0 of array D₁ 360 proceeds as:"
    )
    assert texts[44].text == (
        "and the permuted data frame is contained in array D₁ 360 shown in FIG. 3. "
        "Outputting the array column by column outputs the frame elements in the "
        "order:"
    )


def test_patent_uspto_iso8879_sigma_entities() -> None:
    """ISO 8879 &sgr; is the small sigma and &sfgr; is the final small sigma.

    &sgr; was converted to the final sigma, and &sfgr; was not known, so the
    letter was dropped from the text.
    """
    source = (DATA_PATH / "pg06442728.xml").read_bytes()
    source = source.replace(b"&agr;", b"&sgr;").replace(b"&bgr;", b"&sfgr;")
    converter = DocumentConverter(allowed_formats=[InputFormat.XML_USPTO])

    doc = converter.convert(
        DocumentStream(name="pg06442728.xml", stream=BytesIO(source))
    ).document

    sigma = "\N{GREEK SMALL LETTER SIGMA}"
    final_sigma = "\N{GREEK SMALL LETTER FINAL SIGMA}"
    abstract = doc.texts[2].text
    assert f"I(j,k)=I(j,{sigma}jk+{final_sigma}j)modP)" in abstract
    assert f"{final_sigma}j is a constant" in abstract
    assert f"each {sigma}j is a relative prime number" in abstract


def test_patent_uspto_grant_v2_italic_h() -> None:
    """An italic h is the Planck constant sign, U+210E.

    Unicode leaves U+1D455 in the Mathematical Italic block unassigned, because
    the italic small h was already encoded as U+210E. The text had the
    unassigned code point instead of the letter.
    """
    source = (DATA_PATH / "pg06442728.xml").read_bytes()
    source = source.replace(
        b"<ITALIC><PDAT>modP</PDAT></ITALIC>", b"<ITALIC><PDAT>modh</PDAT></ITALIC>"
    )
    converter = DocumentConverter(allowed_formats=[InputFormat.XML_USPTO])

    doc = converter.convert(
        DocumentStream(name="pg06442728.xml", stream=BytesIO(source))
    ).document

    italic_mod = "\N{MATHEMATICAL ITALIC SMALL M}\N{MATHEMATICAL ITALIC SMALL O}"
    italic_mod += "\N{MATHEMATICAL ITALIC SMALL D}"
    claim = next(item.text for item in doc.texts if item.text.startswith("1. "))
    assert f"{italic_mod}\N{PLANCK CONSTANT})" in claim
    assert "\U0001d455" not in claim


_SPLIT_TEXT = "DOCLINGLA&#66;" * 50_000


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            '<!DOCTYPE us-patent-application SYSTEM "us-patent-application-v44-2014-04-03.dtd" [ ]>\n'
            f"<us-patent-application><description><p>{_SPLIT_TEXT}</p></description>"
            f"<claims><claim><claim-text>{_SPLIT_TEXT}</claim-text></claim></claims>"
            "</us-patent-application>\n",
            id="ice",
        ),
        pytest.param(
            '<!DOCTYPE PATDOC SYSTEM "ST32-US-Grant-025xml.dtd" [ ]>\n'
            "<PATDOC><SDODE><BTEXT><PARA><PTEXT>"
            f"<PDAT>{_SPLIT_TEXT}</PDAT></PTEXT></PARA></BTEXT></SDODE>"
            "<SDOCL><CL><CLM><PARA><PTEXT>"
            f"<PDAT>{_SPLIT_TEXT}</PDAT></PTEXT></PARA></CLM></CL></SDOCL>"
            "</PATDOC>\n",
            id="grant_v2",
        ),
        pytest.param(
            '<!DOCTYPE patent-application-publication SYSTEM "pap-v15-2001-01-31.dtd" [ ]>\n'
            "<patent-application-publication><subdoc-description>"
            f"<paragraph>{_SPLIT_TEXT}</paragraph></subdoc-description>"
            "<subdoc-claims><claim>"
            f"<claim-text>{_SPLIT_TEXT}</claim-text></claim></subdoc-claims>"
            "</patent-application-publication>\n",
            id="app_v1",
        ),
    ],
)
def test_patent_uspto_text_in_many_chunks(source: str) -> None:
    """Text that the parser reports in many small chunks is kept complete.

    Each character reference splits the text of an element into one more chunk.
    The handlers appended each chunk to a string, which copied the full text each
    time, so a large paragraph took quadratic time.
    """
    content = f'<?xml version="1.0" encoding="UTF-8"?>\n{source}'
    converter = DocumentConverter(allowed_formats=[InputFormat.XML_USPTO])

    doc = converter.convert(
        DocumentStream(name="split.xml", stream=BytesIO(content.encode("utf-8")))
    ).document

    expected = "DOCLINGLAB" * 50_000
    texts = [item.text for item in doc.texts if item.text.startswith("DOCLINGLAB")]
    assert texts == [expected, expected]


def test_patent_uspto_app_v1(patents):
    """Test applications Full Text Data/XML Version 1.x."""

    # CHECK application doc number 20010031492
    file_name = "pa20010031492.xml"
    doc = next(item[1] for item in patents if item[0].name == file_name)
    if GENERATE:
        _generate_groundtruth(doc, Path(file_name).stem)

    assert doc.name == file_name
    texts = doc.texts
    assert len(texts) == 118  # 15 text items of the rich table cells
    assert isinstance(texts[0], TextItem)
    assert texts[0].text == "Assay reagent"
    assert texts[0].label == DocItemLabel.TITLE
    assert texts[0].parent.cref == "#/body"
    assert isinstance(texts[1], TextItem)
    assert texts[1].text == "ABSTRACT"
    assert texts[1].label == DocItemLabel.SECTION_HEADER
    assert texts[1].parent.cref == "#/texts/0"
    # check that the formula has been skipped
    assert texts[62].text == (
        "5. The % toxic effect for each sample was calculated as follows:"
    )
    assert texts[63].text == "where: Cₒ=light in control at time zero"
    assert len(doc.tables) == 1
    assert doc.tables[0].data.num_rows == 6
    assert doc.tables[0].data.num_cols == 3


def test_patent_uspto_grant_aps(patents):
    """Test applications Full Text Data/APS."""

    # CHECK application doc number 057006474
    file_name = "pftaps057006474.txt"
    doc = next(item[1] for item in patents if item[0].name == file_name)
    if GENERATE:
        _generate_groundtruth(doc, Path(file_name).stem)

    assert doc.name == file_name
    texts = doc.texts
    assert len(texts) == 75
    assert isinstance(texts[0], TextItem)
    assert texts[0].text == "Carbocation containing cyanine-type dye"
    assert texts[0].label == DocItemLabel.TITLE
    assert texts[0].parent.cref == "#/body"
    assert isinstance(texts[1], TextItem)
    assert texts[1].text == "ABSTRACT"
    assert texts[1].label == DocItemLabel.SECTION_HEADER
    assert texts[1].parent.cref == "#/texts/0"
    assert isinstance(texts[2], TextItem)
    assert texts[2].text == (
        "To provide a reagent with excellent stability under storage, which can detect"
        " a subject compound to be measured with higher specificity and sensitibity. "
        "Complexes of a compound represented by the general formula (IV):"
    )
    assert len(doc.tables) == 0
    for item in texts:
        assert "##STR1##" not in item.text


@pytest.mark.parametrize("section", ["BSUM", "DRWD", "DETD"])
def test_patent_uspto_grant_aps_keeps_pal_and_pa0_paragraphs(section):
    """PAL and PA0 are also used in the description and the claims."""
    content = (
        "PATN\n"
        "TTL  Widget\n"
        f"{section}\n"
        "PAR  The ratio is given by:\n"
        "PAL  where A is the area of\n"
        "      the widget.\n"
        "PA0  A second paragraph.\n"
        "CLMS\n"
        "NUM  1.\n"
        "PAR  1. A widget comprising\n"
        "PAL  a handle and\n"
        "PA0  a lid.\n"
    ).encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(content),
        format=InputFormat.XML_USPTO,
        backend=PatentUsptoDocumentBackend,
        filename="pftaps000000000.txt",
    )
    doc = in_doc._backend.convert()

    texts = [item.text for item in doc.texts]
    assert "where A is the area of the widget." in texts
    assert "A second paragraph." in texts
    assert texts[-1] == "1. A widget comprising a handle and a lid."
