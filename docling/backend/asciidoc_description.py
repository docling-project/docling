# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Description-list parsing for the AsciiDoc backend."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from docling_core.types.doc import Formatting

from docling.backend.asciidoc_tables import is_table_line

if TYPE_CHECKING:
    from docling.backend.asciidoc_backend import AsciiDocBackend

# A description-list entry: "term:: definition", with the definition on the same
# line or on the line after a bare "term::". Asciidoctor treats it as a <dl>.
_DESCRIPTION_ITEM_PATTERN = re.compile(r"^(?P<term>\S.*?)::(?:\s+(?P<definition>.*))?$")
# Block macros share the "name::target[]" shape but are not description terms.
_DESCRIPTION_ITEM_MACROS = frozenset(
    {
        "audio",
        "endif",
        "ifdef",
        "ifeval",
        "ifndef",
        "image",
        "include",
        "toc",
        "video",
    }
)


def is_description_item(line: str) -> re.Match[str] | None:
    """Is `line` a "term:: definition" entry (and not a block macro)?"""
    match = _DESCRIPTION_ITEM_PATTERN.match(line)
    if match is None:
        return None
    if match.group("term").lower() in _DESCRIPTION_ITEM_MACROS:
        return None
    return match


def parse_description_item(line: str) -> dict[str, str]:
    """Split a description-list line into its term and definition."""
    match = _DESCRIPTION_ITEM_PATTERN.match(line)
    if match is None:
        return {"type": "description_item", "term": "", "definition": ""}
    return {
        "type": "description_item",
        "term": match.group("term").strip(),
        "definition": (match.group("definition") or "").strip(),
    }


def is_dlist_continuation(backend: AsciiDocBackend, line: str) -> bool:
    """Is `line` the plain definition of the bare "term::" above it?"""
    return not (
        backend._is_title(line)
        or backend._is_section_header(line)
        or backend._is_list_item(line)
        or line.strip() == "|==="
        or is_table_line(line)
        or backend._is_picture(line)
        or backend._is_caption(line)
        or is_description_item(line)
    )


def continue_description_list(
    backend: AsciiDocBackend,
    *,
    doc,
    line,
    stripped_line,
    in_dlist,
    dlist_pending_term,
):
    """Advance an open description list; return (consumed, state)."""
    if not stripped_line:
        return False, False, None
    if dlist_pending_term is not None and is_dlist_continuation(backend, line):
        add_description(
            doc=doc,
            term_item=dlist_pending_term,
            text=backend._parse_text(line)["text"],
        )
        return True, True, None
    if is_description_item(line):
        return False, True, dlist_pending_term
    return False, False, None


def extend_description_list(
    backend: AsciiDocBackend,
    *,
    doc,
    line,
    text_data,
    parents,
    in_dlist,
    dlist_group,
    dlist_pending_term,
):
    """Add one "term:: definition" entry; return the updated parser state."""
    item = parse_description_item(line)
    text_data = backend._flush_text_data(
        doc=doc,
        text_data=text_data,
        parent=backend._get_current_parent(parents),
    )
    if not in_dlist:
        in_dlist = True
        dlist_group = doc.add_list_group(
            parent=backend._get_current_parent(parents),
            name="description list",
        )
    assert dlist_group is not None
    term_item = doc.add_list_item(
        item["term"],
        parent=dlist_group,
        formatting=Formatting(bold=True),
    )
    if item["definition"]:
        add_description(doc, term_item, item["definition"])
        dlist_pending_term = None
    else:
        dlist_pending_term = term_item
    return text_data, in_dlist, dlist_group, dlist_pending_term


def add_description(doc, term_item, text) -> None:
    """Add the definition of one term under a "descriptions" list group."""
    descriptions = doc.add_list_group(name="descriptions", parent=term_item)
    doc.add_list_item(text, parent=descriptions)
