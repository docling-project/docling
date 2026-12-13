# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for nested lists inside Word table cells.

Kept separate from ``test_backend_msword.py`` and ``test_backend_msword_lists.py``
so those files stay under the repository's per-file line limit.
"""

from pathlib import Path
from typing import Any

from docling_core.types.doc import (
    DocItemLabel,
    DoclingDocument,
    GroupItem,
    NodeItem,
    TableData,
    TableItem,
)
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from docling.backend.msword_backend import MsWordDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument


def _add_multilevel_numbering(
    doc: Any,
    abstract_id: str,
    num_id: str,
    num_fmt: str = "bullet",
    lvl_text: str = "•",
    levels: int = 3,
) -> None:
    numbering = doc.part.numbering_part.element
    abstract_num = OxmlElement("w:abstractNum")
    abstract_num.set(qn("w:abstractNumId"), abstract_id)
    for level in range(levels):
        lvl = OxmlElement("w:lvl")
        lvl.set(qn("w:ilvl"), str(level))
        start = OxmlElement("w:start")
        start.set(qn("w:val"), "1")
        lvl.append(start)
        fmt = OxmlElement("w:numFmt")
        fmt.set(qn("w:val"), num_fmt)
        lvl.append(fmt)
        text = OxmlElement("w:lvlText")
        text.set(qn("w:val"), lvl_text if num_fmt == "bullet" else f"%{level + 1}.")
        lvl.append(text)
        abstract_num.append(lvl)
    numbering.append(abstract_num)

    num = OxmlElement("w:num")
    num.set(qn("w:numId"), num_id)
    ref = OxmlElement("w:abstractNumId")
    ref.set(qn("w:val"), abstract_id)
    num.append(ref)
    numbering.append(num)


def _add_list_item(
    container: Any,
    text: str,
    num_id: str,
    ilvl: int,
    *,
    bold_suffix: str | None = None,
) -> None:
    paragraph = container.add_paragraph(style="List Paragraph")
    if bold_suffix is not None:
        paragraph.add_run(f"{text} ")
        bold_run = paragraph.add_run(bold_suffix)
        bold_run.bold = True
    else:
        paragraph.add_run(text)
    num_pr = OxmlElement("w:numPr")
    ilvl_elem = OxmlElement("w:ilvl")
    ilvl_elem.set(qn("w:val"), str(ilvl))
    num_pr.append(ilvl_elem)
    num_id_elem = OxmlElement("w:numId")
    num_id_elem.set(qn("w:val"), num_id)
    num_pr.append(num_id_elem)
    paragraph._element.get_or_add_pPr().append(num_pr)


def _convert(document: Any, tmp_path: Path, name: str) -> DoclingDocument:
    path = tmp_path / name
    document.save(str(path))
    in_doc = InputDocument(
        path_or_stream=path,
        format=InputFormat.DOCX,
        backend=MsWordDocumentBackend,
        filename=path.name,
    )
    return MsWordDocumentBackend(in_doc=in_doc, path_or_stream=path).convert()


def _rich_cell_group(doc: DoclingDocument, table: TableItem) -> GroupItem:
    groups = [child.resolve(doc) for child in table.children]
    assert len(groups) == 1
    group = groups[0]
    assert isinstance(group, GroupItem)
    return group


def _tree_signature(doc: DoclingDocument, node: NodeItem) -> list[Any]:
    result: list[Any] = []
    for child_ref in node.children:
        child = child_ref.resolve(doc)
        label = getattr(child, "text", None)
        if label is None:
            label = getattr(child, "name", "")
        result.append((type(child).__name__, label, _tree_signature(doc, child)))
    return result


def test_nested_list_in_table_cell_matches_body_tree(tmp_path: Path) -> None:
    """A multi-level list inside a table cell must keep sub-lists nested under
    their parent list items rather than re-parenting them to the rich-cell group.
    """

    def make_doc(in_table: bool) -> Any:
        doc = Document()
        _add_multilevel_numbering(doc, "500", "501")
        if in_table:
            table = doc.add_table(rows=2, cols=2)
            table.cell(0, 0).text = "Col1"
            table.cell(0, 1).text = "Col2"
            table.cell(1, 0).text = "row"
            cell = table.cell(1, 1)
            cell._element.remove(cell.paragraphs[0]._element)
            target: Any = cell
        else:
            target = doc

        _add_list_item(target, "MANAGEMENT", "501", 0)
        _add_list_item(target, "KPIs", "501", 1)
        _add_list_item(target, "Reports", "501", 1)
        _add_list_item(target, "LEADERSHIP", "501", 0)
        _add_list_item(target, "Vision", "501", 1)
        return doc

    body_doc = _convert(make_doc(in_table=False), tmp_path, "body_list.docx")
    cell_doc = _convert(make_doc(in_table=True), tmp_path, "cell_list.docx")

    cell_group = _rich_cell_group(cell_doc, cell_doc.tables[0])
    assert _tree_signature(cell_doc, cell_group) == _tree_signature(
        body_doc, body_doc.body
    )


def test_three_level_list_with_inline_formatting_in_table_cell(tmp_path: Path) -> None:
    """Three-level lists and formatted inline runs inside nested list items in a
    table cell must match the structure produced outside tables.
    """

    def make_doc(in_table: bool) -> Any:
        doc = Document()
        _add_multilevel_numbering(doc, "600", "601")
        if in_table:
            table = doc.add_table(rows=1, cols=2)
            table.cell(0, 0).text = "Area"
            cell = table.cell(0, 1)
            cell._element.remove(cell.paragraphs[0]._element)
            target: Any = cell
        else:
            target = doc

        _add_list_item(target, "MANAGEMENT", "601", 0)
        _add_list_item(target, "KPIs", "601", 1, bold_suffix="Q4")
        _add_list_item(target, "Sub-metric", "601", 2)
        _add_list_item(target, "Reports", "601", 1)
        _add_list_item(target, "LEADERSHIP", "601", 0)
        _add_list_item(target, "Vision", "601", 1)
        return doc

    body_doc = _convert(make_doc(in_table=False), tmp_path, "body_3lvl.docx")
    cell_doc = _convert(make_doc(in_table=True), tmp_path, "cell_3lvl.docx")

    cell_group = _rich_cell_group(cell_doc, cell_doc.tables[0])
    assert _tree_signature(cell_doc, cell_group) == _tree_signature(
        body_doc, body_doc.body
    )


def test_multiple_lists_and_paragraphs_in_table_cell_keep_nesting(
    tmp_path: Path,
) -> None:
    """A bullet list, separating paragraph, and numbered list in the same cell
    must keep each list's internal hierarchy and relative order.
    """

    def make_doc(in_table: bool) -> Any:
        doc = Document()
        _add_multilevel_numbering(doc, "700", "701", num_fmt="bullet", lvl_text="•")
        _add_multilevel_numbering(doc, "800", "801", num_fmt="decimal")
        if in_table:
            table = doc.add_table(rows=1, cols=2)
            table.cell(0, 0).text = "Section"
            cell = table.cell(0, 1)
            cell._element.remove(cell.paragraphs[0]._element)
            target: Any = cell
        else:
            target = doc

        _add_list_item(target, "Bullet A", "701", 0)
        _add_list_item(target, "Bullet A.1", "701", 1)
        target.add_paragraph("Between lists")
        _add_list_item(target, "Step 1", "801", 0)
        _add_list_item(target, "Step 1a", "801", 1)
        return doc

    body_doc = _convert(make_doc(in_table=False), tmp_path, "body_mixed.docx")
    cell_doc = _convert(make_doc(in_table=True), tmp_path, "cell_mixed.docx")

    cell_group = _rich_cell_group(cell_doc, cell_doc.tables[0])
    assert _tree_signature(cell_doc, cell_group) == _tree_signature(
        body_doc, body_doc.body
    )


def test_group_cell_elements_skips_parentless_inline_group() -> None:
    """A run whose parent InlineGroup has ``parent is None`` must be skipped
    during candidate collection without crashing or polluting ``seen_crefs``.
    """
    doc = DoclingDocument(name="synthetic_cell")
    table = doc.add_table(data=TableData(num_rows=1, num_cols=1, table_cells=[]))

    detached_inline = doc.add_inline_group()
    if detached_inline.parent is not None:
        old_parent = detached_inline.parent.resolve(doc)
        if detached_inline.get_ref() in old_parent.children:
            old_parent.children.remove(detached_inline.get_ref())
        detached_inline.parent = None

    orphan_run = doc.add_text(
        label=DocItemLabel.TEXT,
        text="orphan run",
        parent=detached_inline,
    )
    mid_group = doc.add_group(parent=detached_inline)
    child_list = doc.add_list_group(parent=mid_group)
    doc.add_list_item(text="nested under detached", parent=child_list)
    sibling_text = doc.add_text(label=DocItemLabel.TEXT, text="cell paragraph")

    cell_group_ref = MsWordDocumentBackend._group_cell_elements(
        "rich_cell_group_0_0_0",
        doc,
        [orphan_run.get_ref(), child_list.get_ref(), sibling_text.get_ref()],
        table,
    )
    cell_group = cell_group_ref.resolve(doc)

    assert detached_inline.parent is None
    assert detached_inline.get_ref() not in cell_group.children
    assert cell_group.children == [child_list.get_ref(), sibling_text.get_ref()]
