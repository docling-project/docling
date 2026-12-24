# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Each caption belongs to a floating item.

A `CAPTION` is always in the `captions` of a `FloatingItem` (a picture, table or
code block). When the source has an explicit caption without such an item (for
example the `<figcaption>` of a video, or `\\captionof` outside a float), the
backend adds an empty item that owns the caption.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from docling_core.types.doc import (
    DocItemLabel,
    DoclingDocument,
    FloatingItem,
    PictureItem,
    TableData,
    TableItem,
    TextItem,
)

CaptionOwnerKind = Literal["picture", "table"]


def add_empty_owner(
    doc: DoclingDocument, caption: TextItem, kind: CaptionOwnerKind = "picture"
) -> PictureItem | TableItem:
    """Add an empty picture or table just before `caption`, and give it the caption."""
    if kind == "table":
        return doc.insert_table(
            sibling=caption,
            data=TableData(num_rows=0, num_cols=0),
            caption=caption,
            content_layer=caption.content_layer,
            after=False,
        )
    return doc.insert_picture(
        sibling=caption,
        caption=caption,
        content_layer=caption.content_layer,
        after=False,
    )


def give_captions_an_owner(
    doc: DoclingDocument, kinds: Mapping[str, CaptionOwnerKind] | None = None
) -> None:
    """Add an empty floating item for each caption that has no owner.

    `kinds` gives the kind of the item for a caption (by its `self_ref`), when the
    source tells it, for example `\\captionof{table}`. The default is a picture.
    """
    owned = {
        ref.cref
        for item in [*doc.pictures, *doc.tables, *doc.texts]
        if isinstance(item, FloatingItem)
        for ref in item.captions
    }
    for item in list(doc.texts):
        if item.label == DocItemLabel.CAPTION and item.self_ref not in owned:
            add_empty_owner(doc, item, (kinds or {}).get(item.self_ref, "picture"))
