# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Test the backend for the patents of the European Patent Office."""

from io import BytesIO
from pathlib import Path

import pytest

from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.document_converter import DocumentConverter
from docling.exceptions import ConversionError

from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import verify_document, verify_export

SOURCE = Path("./tests/data/epo/sources/ep_synthetic_b1.xml")
GROUNDTRUTH = Path("./tests/data/epo/groundtruth/ep_synthetic_b1.xml")


def convert(content: bytes):
    source = DocumentStream(name="patent.xml", stream=BytesIO(content))
    converter = DocumentConverter(allowed_formats=[InputFormat.XML_EPO])
    return converter.convert(source).document


def patent(content: str) -> bytes:
    name = "ep-patent-document"
    if not content.startswith("<abstract"):
        content = f"<description>{content}</description>"
    return f'<?xml version="1.0"?><!DOCTYPE {name}><{name}>{content}</{name}>'.encode()


def table(rows: str, columns: str = "") -> str:
    return f"<table><tgroup>{columns}<tbody>{rows}</tbody></tgroup></table>"


def test_patent_epo_groundtruth() -> None:
    doc = DocumentConverter().convert(SOURCE).document

    markdown = doc.export_to_markdown(compact_tables=True)
    assert verify_export(markdown, f"{GROUNDTRUTH}.md", GEN_TEST_DATA)
    assert verify_document(doc, f"{GROUNDTRUTH}.json", GEN_TEST_DATA)
    assert convert(SOURCE.read_bytes()).export_to_markdown(compact_tables=True) == (
        markdown
    )


@pytest.mark.parametrize(
    ("language", "title"),
    [("de", "FLASCHENÖFFNER"), ("fr", "OUVRE-BOUTEILLE"), ("es", "FLASCHENÖFFNER")],
)
def test_patent_epo_title_language(language: str, title: str) -> None:
    content = SOURCE.read_text(encoding="utf-8").replace(
        'NWB1.xml" lang="de"', f'NWB1.xml" lang="{language}"'
    )

    assert convert(content.encode()).texts[0].text == title


def test_patent_epo_without_text() -> None:
    content = SOURCE.read_text(encoding="utf-8")
    content = content[: content.index("<abstract")] + "</ep-patent-document>"

    assert [item.text for item in convert(content.encode()).texts] == ["FLASCHENÖFFNER"]


def test_patent_epo_heading_parents() -> None:
    items = {item.text: item for item in convert(SOURCE.read_bytes()).texts}

    assert items["Versuche"].parent == items["Technisches Gebiet"].parent
    assert items["Tabelle 1"].parent == items["Versuche"].get_ref()


def test_patent_epo_empty_section() -> None:
    doc = convert(patent('<abstract><p><img file="a.tif"/></p></abstract>'))

    assert doc.texts == []


def test_patent_epo_table_spans() -> None:
    tables = convert(SOURCE.read_bytes()).tables

    assert [[[cell.text for cell in row] for row in t.data.grid] for t in tables] == [
        [
            ["Stoff", "Haltekraft", "Haltekraft"],
            ["Stoff", "trocken", "nass"],
            ["Stahl", "12 N", "11 N"],
            ["Verbund", "", "9 N"],
        ],
        [["Griff", "kurz"], ["Griff", "lang"]],
    ]


def test_patent_epo_misplaced_cell() -> None:
    columns = '<colspec colname="c0"/><colspec colname="c1"/>'
    row = '<entry colname="c1">A</entry><entry colname="c0">B</entry>'

    data = convert(patent(table(f"<row>{row}</row>", columns))).tables[0].data

    assert [cell.text for cell in data.grid[0]] == ["", "A", "B"]


def test_patent_epo_reversed_column_names() -> None:
    columns = '<colspec colname="c0"/><colspec colname="c1"/>'
    row = '<row><entry namest="c1" nameend="c0">A</entry></row>'

    cell = convert(patent(table(row, columns))).tables[0].data.table_cells[0]

    assert (cell.start_col_offset_idx, cell.col_span) == (1, 1)


def test_patent_epo_list_in_cell() -> None:
    entry = "<entry>x<ul><li>one</li><li>two</li></ul>y</entry>"

    data = convert(patent(table(f"<row>{entry}</row>"))).tables[0].data

    assert data.table_cells[0].text == "x one two y"


def test_patent_epo_nested_list_only() -> None:
    doc = convert(patent("<p><ul><li><ul><li>one</li></ul></li></ul></p>"))

    assert [item.text for item in doc.texts] == ["", "one"]


def test_patent_epo_reference_spacing() -> None:
    claims = [f"<crossref>claim {number}</crossref>" for number in (1, 2)]

    doc = convert(patent(f"<p>see {claims[0]}, and ({claims[1]}).</p>"))

    assert doc.texts[0].text == "see claim 1, and (claim 2)."


def test_patent_epo_nested_index() -> None:
    doc = convert(patent("<p>x<sup>2<sub>3</sub></sup></p>"))

    assert doc.texts[0].text == "x²³"


def test_patent_epo_other_root() -> None:
    content = patent("<p>Text</p>").replace(b"<ep-patent-document>", b"<other>")

    with pytest.raises(ConversionError):
        convert(content.replace(b"</ep-patent-document>", b"</other>"))


def test_patent_epo_oversized_row_span() -> None:
    row = f'<row><entry morerows="{"9" * 5000}">A</entry></row><row/>'

    data = convert(patent(table(row))).tables[0].data

    assert (data.num_rows, data.table_cells[0].row_span) == (2, 2)


def test_patent_epo_oversized_column_span() -> None:
    columns = "".join(f'<colspec colname="c{index}"/>' for index in range(1501))
    row = '<row><entry namest="c0" nameend="c1500">A</entry></row>'

    assert convert(patent(table(row, columns))).tables[0].data.num_cols == 1


@pytest.mark.parametrize("span", ['morerows="x"', 'morerows="1.5"'])
def test_patent_epo_unreadable_row_span(span: str) -> None:
    data = convert(patent(table(f"<row><entry {span}>A</entry></row><row/>"))).tables[0]

    assert data.data.table_cells[0].row_span == 1


@pytest.mark.parametrize("size", [(1001, 1), (1000, 1001)])
def test_patent_epo_oversized_table(size: tuple[int, int]) -> None:
    row = f"<row>{'<entry>A</entry>' * size[0]}</row>"

    doc = convert(patent(f"{table(row + '<row/>' * (size[1] - 1))}<p>Text</p>"))

    assert doc.tables == []
    assert [item.text for item in doc.texts] == ["Text"]


def test_patent_epo_external_entity(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("secret value")
    content = SOURCE.read_text(encoding="utf-8")
    content = content.replace(
        'ep-patent-document-v1-7.dtd">',
        f'ep-patent-document-v1-7.dtd" [<!ENTITY file SYSTEM "{secret.as_uri()}">]>',
    ).replace("Ein Flaschenöffner", "&file; Ein Flaschenöffner")

    assert "secret value" not in convert(content.encode()).export_to_markdown()
