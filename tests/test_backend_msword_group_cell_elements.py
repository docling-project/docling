# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for grouping rich table cell elements in the Word backend.

``_group_cell_elements`` moves the items collected for a rich table cell out
of their current parent (usually the document body) into a new group under
the table. These tests pin the grouping semantics: order, removal from the
parent, parent pointers, duplicate handling, and whole inline groups.
"""

from docling_core.types.doc import (
    DocItemLabel,
    DoclingDocument,
    GroupItem,
    InlineGroup,
    TableData,
    TableItem,
)

from docling.backend.msword_backend import MsWordDocumentBackend


def _add_table(doc: DoclingDocument) -> TableItem:
    return doc.add_table(data=TableData(num_rows=1, num_cols=1, table_cells=[]))


def _group(doc: DoclingDocument, provs, table: TableItem) -> GroupItem:
    group_ref = MsWordDocumentBackend._group_cell_elements("cell", doc, provs, table)
    group = group_ref.resolve(doc)
    assert isinstance(group, GroupItem)
    return group


def test_grouping_keeps_order_and_removes_items_from_body():
    doc = DoclingDocument(name="test")
    before = doc.add_text(label=DocItemLabel.TEXT, text="before")
    cell_items = [
        doc.add_text(label=DocItemLabel.TEXT, text=f"cell {i}") for i in range(3)
    ]
    after = doc.add_text(label=DocItemLabel.TEXT, text="after")
    table = _add_table(doc)

    group = _group(doc, [item.get_ref() for item in cell_items], table)

    assert [child.cref for child in group.children] == [
        item.get_ref().cref for item in cell_items
    ]
    assert [child.cref for child in doc.body.children] == [
        before.get_ref().cref,
        after.get_ref().cref,
        table.get_ref().cref,
    ]
    for item in cell_items:
        assert item.parent.cref == group.get_ref().cref
    assert group.parent.cref == table.get_ref().cref


def test_grouping_many_items_removes_exactly_those_items():
    doc = DoclingDocument(name="test")
    body_items = [
        doc.add_text(label=DocItemLabel.TEXT, text=f"body {i}") for i in range(50)
    ]
    cell_items = [
        doc.add_text(label=DocItemLabel.TEXT, text=f"cell {i}") for i in range(20)
    ]
    table = _add_table(doc)

    group = _group(doc, [item.get_ref() for item in cell_items], table)

    assert [child.cref for child in group.children] == [
        item.get_ref().cref for item in cell_items
    ]
    assert [child.cref for child in doc.body.children] == [
        *[item.get_ref().cref for item in body_items],
        table.get_ref().cref,
    ]


def test_duplicate_provs_are_grouped_once():
    doc = DoclingDocument(name="test")
    first = doc.add_text(label=DocItemLabel.TEXT, text="first")
    second = doc.add_text(label=DocItemLabel.TEXT, text="second")
    table = _add_table(doc)

    provs = [first.get_ref(), second.get_ref(), first.get_ref(), second.get_ref()]
    group = _group(doc, provs, table)

    assert [child.cref for child in group.children] == [
        first.get_ref().cref,
        second.get_ref().cref,
    ]
    assert [child.cref for child in doc.body.children] == [table.get_ref().cref]


def test_inline_group_moves_as_a_whole():
    doc = DoclingDocument(name="test")
    before = doc.add_text(label=DocItemLabel.TEXT, text="before")
    inline_group = doc.add_inline_group()
    runs = [
        doc.add_text(label=DocItemLabel.TEXT, text=f"run {i}", parent=inline_group)
        for i in range(2)
    ]
    table = _add_table(doc)

    # Both runs are reported; the inline group must move once, as a whole.
    group = _group(doc, [run.get_ref() for run in runs], table)

    assert [child.cref for child in group.children] == [inline_group.get_ref().cref]
    assert isinstance(group.children[0].resolve(doc), InlineGroup)
    assert [child.cref for child in doc.body.children] == [
        before.get_ref().cref,
        table.get_ref().cref,
    ]
    assert inline_group.parent.cref == group.get_ref().cref
    for run in runs:
        assert run.parent.cref == inline_group.get_ref().cref


def test_item_missing_from_parent_children_is_still_grouped():
    doc = DoclingDocument(name="test")
    item = doc.add_text(label=DocItemLabel.TEXT, text="orphaned")
    # Simulate an item whose parent pointer names the body but which is no
    # longer listed among the body's children.
    doc.body.children = [
        child for child in doc.body.children if child.cref != item.get_ref().cref
    ]
    table = _add_table(doc)

    group = _group(doc, [item.get_ref()], table)

    assert [child.cref for child in group.children] == [item.get_ref().cref]
    assert item.parent.cref == group.get_ref().cref
    assert [child.cref for child in doc.body.children] == [table.get_ref().cref]


def test_empty_provs_create_empty_group():
    doc = DoclingDocument(name="test")
    table = _add_table(doc)

    group = _group(doc, [], table)

    assert group.children == []
    assert group.parent.cref == table.get_ref().cref
