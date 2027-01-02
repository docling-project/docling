# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Regression tests for a JATS table-wrap that holds more than one table."""

from io import BytesIO

from docling_core.types.doc import DoclingDocument, TableItem

from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.document_converter import DocumentConverter


def _convert(content: str) -> DoclingDocument:
    xml = f"""<!DOCTYPE article
PUBLIC "-//NLM//DTD JATS (Z39.96) Journal Archiving and Interchange DTD v1.2 20190208//EN" "JATS-archivearticle1.dtd">
<article article-type="research-article">
  <front>
    <article-meta>
      <title-group><article-title>Several Tables</article-title></title-group>
    </article-meta>
  </front>
  <body>
    <p>Before.</p>
    <table-wrap>
      <label>Table 1</label>
      <caption><p>Panels.</p></caption>
      {content}
      <table-wrap-foot><fn><p>A note.</p></fn></table-wrap-foot>
    </table-wrap>
    <p>After.</p>
  </body>
</article>
"""
    stream = DocumentStream(name="several-tables.nxml", stream=BytesIO(xml.encode()))
    converter = DocumentConverter(allowed_formats=[InputFormat.XML_JATS])
    return converter.convert(stream).document


def _table(cell: str) -> str:
    return f"<table><tbody><tr><td>{cell}</td></tr></tbody></table>"


def _cells(table: TableItem) -> list[str]:
    return [cell.text for cell in table.data.table_cells]


def test_each_table_is_kept_in_order():
    doc = _convert(_table("a") + _table("b") + _table("c"))

    assert [_cells(table) for table in doc.tables] == [["a"], ["b"], ["c"]]
    # The caption goes before the first table and the note after the last one.
    assert [table.caption_text(doc) for table in doc.tables] == [
        "Table 1 Panels.",
        "",
        "",
    ]
    assert [len(table.footnotes) for table in doc.tables] == [0, 0, 1]

    markdown = doc.export_to_markdown()
    parts = ["Before.", "Table 1 Panels.", "| a", "| b", "| c", "A note.", "After."]
    positions = [markdown.index(part) for part in parts]
    assert positions == sorted(positions)
    assert markdown.count("Table 1 Panels.") == 1


def test_one_table_is_kept_from_each_alternatives():
    doc = _convert(
        f"<alternatives>{_table('a')}{_table('a again')}</alternatives>"
        + _table("b")
        + f"<alternatives>{_table('c')}</alternatives>"
    )

    assert [_cells(table) for table in doc.tables] == [["a"], ["b"], ["c"]]


def test_unsupported_table_does_not_drop_the_others():
    doc = _convert(_table(_table("nested")) + _table("b"))

    assert [_cells(table) for table in doc.tables] == [["b"]]
    assert len(doc.tables[0].footnotes) == 1
    assert doc.export_to_markdown().count("Table 1 Panels.") == 1
