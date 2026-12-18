# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import pytest
from docling_core.types.doc import (
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
    GroupLabel,
    ProvenanceItem,
)
from docling_core.types.doc.base import BoundingBox, CoordOrigin

from docling.datamodel.base_models import Cluster, TextElement, TextRun
from docling.models.stages.reading_order.readingorder_model import (
    ReadingOrderModel,
    ReadingOrderOptions,
)


def _bounding_box() -> BoundingBox:
    return BoundingBox(l=0, t=0, r=10, b=10, coord_origin=CoordOrigin.TOPLEFT)


def _list_item(text: str):
    document = DoclingDocument(
        name="test",
        origin=DocumentOrigin(
            filename="test.pdf", mimetype="application/pdf", binary_hash="0" * 64
        ),
    )
    list_group = document.add_group(label=GroupLabel.LIST, name="list")
    return document.add_list_item(
        text=text,
        prov=ProvenanceItem(page_no=1, charspan=(0, len(text)), bbox=_bounding_box()),
        parent=list_group,
    )


def _element(cluster_id: int, text: str) -> TextElement:
    return TextElement(
        id=cluster_id,
        page_no=1,
        label=DocItemLabel.LIST_ITEM,
        text=text,
        cluster=Cluster(
            id=cluster_id,
            label=DocItemLabel.LIST_ITEM,
            bbox=_bounding_box(),
        ),
    )


@pytest.mark.parametrize(
    ("prefix", "continuation", "expected"),
    [
        ("algo-", "rithms", "algorithms"),
        ("algo\u00ad", "rithms", "algorithms"),
        ("algo-", "Rithms", "algo- Rithms"),
        ("undecanal or n-", "tridecanal", "undecanal or n-tridecanal"),
        ("6-methyl-", "5-hepten-2-one", "6-methyl-5-hepten-2-one"),
        ("6-methyl-", " 5-hepten-2-one", "6-methyl-5-hepten-2-one"),
        ("cost is -", "5.00 USD", "cost is - 5.00 USD"),
        ("the DNA-", "binding domain", "the DNA-binding domain"),
        ("EØS-", "rettslige", "EØS-rettslige"),
        ("INFOR-", "MATION", "INFOR- MATION"),
    ],
)
def test_merge_elements_dehyphenates_lowercase_continuations(
    prefix: str, continuation: str, expected: str
) -> None:
    item = _list_item(prefix)
    model = ReadingOrderModel(ReadingOrderOptions())

    model._merge_elements(
        _element(1, prefix),
        _element(2, continuation),
        item,
        page_height=100,
    )

    assert item.text == expected
    assert item.orig == expected


@pytest.mark.parametrize("prefix_linked", [False, True])
def test_merge_preserves_partial_links_in_continuation(prefix_linked: bool) -> None:
    doc = DoclingDocument(name="continued-links")
    model = ReadingOrderModel(ReadingOrderOptions())
    first = _element(1, "See Intro")
    first.label = DocItemLabel.TEXT
    if prefix_linked:
        first.runs = [
            TextRun(text="See "),
            TextRun(text="Intro", hyperlink="https://example.com/intro"),
        ]
    next_text = _element(2, "Guide or API.")
    next_text.label = DocItemLabel.TEXT
    next_text.page_no = 2
    next_text.runs = [
        TextRun(text="Guide", hyperlink="https://example.com/guide"),
        TextRun(text=" or "),
        TextRun(text="API", hyperlink="https://example.com/api"),
        TextRun(text="."),
    ]
    item = doc.add_text(
        label=DocItemLabel.TEXT, text="" if prefix_linked else first.text
    )
    if first.runs:
        model._add_inline_runs(item, first.runs, doc)

    model._merge_elements(first, next_text, item, 100, out_doc=doc)

    prefix = "See [Intro](https://example.com/intro)" if prefix_linked else "See Intro"
    assert doc.export_to_markdown() == (
        prefix
        + " [Guide](https://example.com/guide) or [API](https://example.com/api)."
    )
    assert item.prov[-1].page_no == 2


def test_merge_dehyphenates_without_losing_link() -> None:
    doc = DoclingDocument(name="continued-hyperlink")
    model = ReadingOrderModel(ReadingOrderOptions())
    link = "https://example.com/algorithms"
    first = _element(1, "See algo-")
    first.label = DocItemLabel.TEXT
    first.runs = [TextRun(text="See "), TextRun(text="algo-", hyperlink=link)]
    continuation = _element(2, "rithms.")
    continuation.label = DocItemLabel.TEXT
    continuation.runs = [TextRun(text="rithms", hyperlink=link), TextRun(text=".")]
    item = doc.add_text(label=DocItemLabel.TEXT, text="")
    model._add_inline_runs(item, first.runs, doc)

    model._merge_elements(first, continuation, item, 100, out_doc=doc)

    assert (
        doc.export_to_markdown() == "See [algorithms](https://example.com/algorithms)."
    )
