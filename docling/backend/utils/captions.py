# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Each caption belongs to a floating item.

A `CAPTION` is always in the `captions` of a `FloatingItem` (a picture, table or
code block). When the source has an explicit caption without such an item (for
example the `<figcaption>` of a video, or `\\captionof` outside a float), the
backend adds an empty item that owns the caption.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Literal

from docling_core.types.doc import (
    CodeItem,
    DocItemLabel,
    DoclingDocument,
    FloatingItem,
    NodeItem,
    PictureItem,
    RefItem,
    TableData,
    TableItem,
    TextItem,
)

CaptionOwnerKind = Literal["picture", "table", "code"]


def floating_items(doc: DoclingDocument) -> Iterator[FloatingItem]:
    """Include stored owners even when traversal skips their parent."""
    for items in (
        doc.pictures,
        doc.tables,
        doc.texts,
        doc.key_value_items,
        doc.form_items,
        doc.tracks,
    ):
        for item in items:
            if isinstance(item, FloatingItem):
                yield item


def caption_kind_from_prefix(text: str) -> CaptionOwnerKind | None:
    """Identify a conventional caption label when the source gives no field."""
    match = re.match(r"(Table|Figure|Listing)\b", text.strip(), re.I)
    if not match:
        return None
    name = match.group(1).lower()
    if name == "table":
        return "table"
    return "code" if name == "listing" else "picture"


def attach_adjacent_captions(
    doc: DoclingDocument,
    kinds: Mapping[str, CaptionOwnerKind | None],
    *,
    require_unclaimed_match: bool = False,
) -> None:
    """Link separate caption paragraphs with a sibling in the same layer.

    For Word, a caption can also describe an item with its own internal title.
    For saved documents, preserve existing links and require a matching kind.
    """
    types: dict[CaptionOwnerKind, type[FloatingItem]] = {
        "table": TableItem,
        "picture": PictureItem,
        "code": CodeItem,
    }
    parents = {
        t.parent.cref: t.parent for t in doc.texts if t.self_ref in kinds and t.parent
    }
    missing: dict[str, CaptionOwnerKind] = {
        ref: kind or "picture" for ref, kind in kinds.items()
    }
    for parent in parents.values():
        siblings = parent.resolve(doc).children
        for index, ref in enumerate(siblings):
            if ref.cref not in missing:
                continue
            caption = ref.resolve(doc)
            kind = kinds[ref.cref]
            if require_unclaimed_match and kind is None:
                continue
            candidates: list[FloatingItem] = []
            for adjacent in (index - 1, index + 1):
                if not 0 <= adjacent < len(siblings):
                    continue
                item = siblings[adjacent].resolve(doc)
                if (
                    isinstance(item, FloatingItem)
                    and item.content_layer == caption.content_layer
                    and (kind is None or isinstance(item, types[kind]))
                    and (not require_unclaimed_match or not item.captions)
                ):
                    candidates.append(item)
            if candidates:
                # A caption between successive tables can introduce the second.
                owner = min(candidates, key=lambda item: bool(item.captions))
                owner.captions.append(ref)
                del missing[ref.cref]
    if missing:
        give_captions_an_owner(doc, missing)


def _append_owner(
    doc: DoclingDocument, parent: NodeItem, caption: TextItem, kind: CaptionOwnerKind
) -> FloatingItem:
    if kind == "table":
        return doc.add_table(
            parent=parent,
            data=TableData(num_rows=0, num_cols=0),
            caption=caption,
            content_layer=caption.content_layer,
        )
    if kind == "code":
        return doc.add_code(
            parent=parent, text="", caption=caption, content_layer=caption.content_layer
        )
    return doc.add_picture(
        parent=parent, caption=caption, content_layer=caption.content_layer
    )


def add_empty_owner(
    doc: DoclingDocument, caption: TextItem, kind: CaptionOwnerKind = "picture"
) -> FloatingItem:
    """Place an owner before a newly emitted caption in constant time."""
    parent = caption.parent.resolve(doc) if caption.parent else doc.body
    owner = _append_owner(doc, parent, caption, kind)
    siblings = parent.children
    ref = siblings.pop()
    if siblings and siblings[-1].cref == caption.self_ref:
        siblings.insert(-1, ref)
    else:
        # A caller with several earlier captions should use the batch helper.
        siblings.insert(siblings.index(caption.get_ref()), ref)
    return owner


def give_captions_an_owner(
    doc: DoclingDocument, kinds: Mapping[str, CaptionOwnerKind] | None = None
) -> None:
    """Place missing owners in reading order in one pass per affected parent.

    Each kind is keyed by the caption's self_ref. An unspecified owner is a
    picture. Append to storage so all existing references remain valid.
    """
    owned = {ref.cref for item in floating_items(doc) for ref in item.captions}
    pending: dict[str, RefItem] = {}
    parents: dict[str, NodeItem] = {}
    # An empty code block also goes in doc.texts.
    for caption in list(doc.texts):
        if caption.label != DocItemLabel.CAPTION or caption.self_ref in owned:
            continue
        parent = caption.parent.resolve(doc) if caption.parent else doc.body
        if caption.parent is None:
            caption.parent = parent.get_ref()
            parent.children.append(caption.get_ref())
        kind = (kinds or {}).get(caption.self_ref, "picture")
        _append_owner(doc, parent, caption, kind)
        pending[caption.self_ref] = parent.children.pop()
        parents[parent.self_ref] = parent

    for parent in parents.values():
        children: list[RefItem] = []
        for ref in parent.children:
            if ref.cref in pending:
                children.append(pending[ref.cref])
            children.append(ref)
        parent.children[:] = children
