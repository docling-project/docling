# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Regression tests for explicit JATS uri hyperlink destinations."""

from pathlib import Path

import pytest
from bs4 import BeautifulSoup
from docling_core.types.doc import DocItemLabel, DoclingDocument, RichTableCell

from .test_backend_jats import (
    _citation_runs,
    _inline_group_items,
    convert_jats_article_meta,
    convert_jats_body,
)


def test_jats_uri_keeps_explicit_target_and_neighbor_boundaries():
    doc = convert_jats_body(
        '<p>Data: <uri xlink:href="https://example.org/dataset?version=2#excluded-records">'
        "https://example.org/dataset</uri>. Check exclusions.</p>"
    )

    groups = _inline_group_items(doc)
    assert len(groups) == 1
    assert [
        (item.text, str(item.hyperlink) if item.hyperlink is not None else None)
        for item in groups[0]
    ] == [
        ("Data: ", None),
        (
            "https://example.org/dataset",
            "https://example.org/dataset?version=2#excluded-records",
        ),
        (". Check exclusions.", None),
    ]
    assert all(item.label == DocItemLabel.TEXT for item in groups[0])


def test_jats_abstract_uri_keeps_target_and_surrounding_formatting():
    doc = convert_jats_article_meta(
        "<abstract><p>See <italic><uri "
        'xlink:href="https://example.org/abstract?version=2#methods">'
        "abstract data</uri></italic>.</p></abstract>"
    )

    (runs,) = _inline_group_items(doc)
    assert [
        (item.text, str(item.hyperlink) if item.hyperlink is not None else None)
        for item in runs
    ] == [
        ("See ", None),
        ("abstract data", "https://example.org/abstract?version=2#methods"),
        (".", None),
    ]
    assert runs[1].formatting is not None and runs[1].formatting.italic


def test_jats_article_footnote_uri_keeps_target_and_label():
    doc = convert_jats_body(
        "<fn-group><fn><p>See <italic><uri "
        'xlink:href="https://example.org/note?version=2#methods">'
        "note data</uri></italic>.</p></fn></fn-group>"
    )

    (runs,) = _inline_group_items(doc)
    assert [
        (item.text, str(item.hyperlink) if item.hyperlink is not None else None)
        for item in runs
    ] == [
        ("See ", None),
        ("note data", "https://example.org/note?version=2#methods"),
        (".", None),
    ]
    assert all(item.label == DocItemLabel.FOOTNOTE for item in runs)
    assert runs[1].formatting is not None and runs[1].formatting.italic


def test_jats_table_cell_uri_keeps_target_and_neighbor_boundaries():
    doc = convert_jats_body(
        "<table-wrap><table><tbody><tr><td>See <bold><uri "
        'xlink:href="https://example.org/table?version=2#methods">'
        "table data</uri></bold>.</td></tr></tbody></table></table-wrap>"
    )

    (cell,) = doc.tables[0].data.table_cells
    assert isinstance(cell, RichTableCell)
    inline = cell.ref.resolve(doc).children[0].resolve(doc)
    runs = [child.resolve(doc) for child in inline.children]
    assert [
        (item.text, str(item.hyperlink) if item.hyperlink is not None else None)
        for item in runs
    ] == [
        ("See ", None),
        ("table data", "https://example.org/table?version=2#methods"),
        (".", None),
    ]
    assert runs[1].formatting is not None and runs[1].formatting.bold


_CONTEXTS = ["body", "mixed-citation", "abstract", "article-footnote", "table-cell"]


def _convert_uri_context(context: str, content: str) -> DoclingDocument:
    if context == "abstract":
        return convert_jats_article_meta(f"<abstract><p>{content}</p></abstract>")
    if context == "mixed-citation":
        return convert_jats_body(
            f'<ref-list><ref id="r1"><mixed-citation>{content}'
            "</mixed-citation></ref></ref-list>"
        )
    if context == "article-footnote":
        return convert_jats_body(f"<fn-group><fn><p>{content}</p></fn></fn-group>")
    if context == "table-cell":
        return convert_jats_body(
            f"<table-wrap><table><tbody><tr><td>{content}</td></tr>"
            "</tbody></table></table-wrap>"
        )
    assert context == "body"
    return convert_jats_body(f"<p>{content}</p>")


def test_jats_mixed_citation_uri_keeps_target_in_reference():
    doc = _convert_uri_context(
        "mixed-citation",
        'Doe J. Data: <uri xlink:href="https://example.org/data?version=2#records">'
        "https://example.org/data</uri>. Accessed 2026.",
    )

    assert _citation_runs(doc) == [
        [
            ("Doe J. Data: ", None),
            ("https://example.org/data", "https://example.org/data?version=2#records"),
            (". Accessed 2026.", None),
        ]
    ]


@pytest.mark.parametrize("context", _CONTEXTS)
@pytest.mark.parametrize(
    "attribute",
    [
        "",
        ' xlink:href=""',
        ' xlink:href="   "',
        ' xlink:href="https://api.example.org:{port}/v1"',
    ],
    ids=["missing", "empty", "whitespace", "malformed"],
)
def test_jats_uri_without_valid_href_stays_plain_text(context: str, attribute: str):
    doc = _convert_uri_context(
        context, f"Before <uri{attribute}>https://example.org/data</uri> after."
    )

    assert all(item.hyperlink is None for item in doc.texts)
    assert "Before https://example.org/data after." in doc.export_to_markdown()
    assert BeautifulSoup(doc.export_to_html(), "html.parser").find_all("a") == []


@pytest.mark.parametrize("context", _CONTEXTS)
def test_jats_adjacent_uri_destinations_do_not_merge_with_existing_ext_link(
    context: str,
):
    doc = _convert_uri_context(
        context,
        '<uri xlink:href="https://example.org/first?version=2#one">first</uri>'
        '<uri xlink:href="https://example.org/second?version=3#two">second</uri>'
        '<ext-link xlink:href="https://example.org/legacy?version=1#three">'
        "legacy</ext-link>.",
    )

    (runs,) = _inline_group_items(doc)
    assert [
        (item.text, str(item.hyperlink) if item.hyperlink is not None else None)
        for item in runs
    ] == [
        ("first", "https://example.org/first?version=2#one"),
        ("second", "https://example.org/second?version=3#two"),
        ("legacy", "https://example.org/legacy?version=1#three"),
        (".", None),
    ]


@pytest.mark.parametrize("context", _CONTEXTS)
def test_jats_uri_targets_survive_json_save_reload_and_exports(
    context: str, tmp_path: Path
):
    target = "https://example.org/dataset?version=2&view=full#excluded-records"
    doc = _convert_uri_context(
        context,
        'Data: <uri xlink:href="https://example.org/dataset?version=2&amp;view=full#excluded-records">'
        "https://example.org/dataset</uri>. Check exclusions.",
    )
    path = tmp_path / "uri.json"
    doc.save_as_json(path)
    reloaded = DoclingDocument.load_from_json(path)

    for document in [doc, reloaded]:
        (runs,) = _inline_group_items(document)
        assert [
            (item.text, str(item.hyperlink) if item.hyperlink is not None else None)
            for item in runs
        ] == [
            ("Data: ", None),
            ("https://example.org/dataset", target),
            (". Check exclusions.", None),
        ]
        assert (
            f"[https://example.org/dataset]({target})" in document.export_to_markdown()
        )
        html = BeautifulSoup(document.export_to_html(), "html.parser")
        anchors = html.find_all("a")
        assert [(anchor.get_text(), anchor.get("href")) for anchor in anchors] == [
            ("https://example.org/dataset", target)
        ]
        assert "Data:" in html.get_text()
        assert ". Check exclusions." in html.get_text()
