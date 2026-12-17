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

# A description-list marker: "::" (or the deeper ":::" and "::::", or ";;")
# followed by whitespace or the end of the line, as in "term:: definition" or a
# bare "term::" with the definition on the next line. Asciidoctor treats these as
# a <dl>. Block macros such as "image::target[]" have text right after the
# "::", so they never match. The lookbehind makes the marker start at the first
# colon of a run, so "CPU::: x" gives the term "CPU", not "CPU:".
_DESCRIPTION_MARKER_PATTERN = re.compile(r"(?<![:;])(?:::{1,3}|;;)(?=\s|$)")


def _split_description_item(line: str) -> tuple[str, str] | None:
    """Return (term, definition) for a description-list line, or None."""
    if not line or line[0].isspace():
        return None
    marker = _DESCRIPTION_MARKER_PATTERN.search(line)
    if marker is None or marker.start() == 0:
        return None
    return line[: marker.start()].strip(), line[marker.end() :].strip()


def is_description_item(line: str) -> bool:
    """Is `line` a "term:: definition" entry (and not a block macro)?"""
    return _split_description_item(line) is not None


def parse_description_item(line: str) -> dict[str, str]:
    """Split a description-list line into its term and definition."""
    term, definition = _split_description_item(line) or ("", "")
    return {"type": "description_item", "term": term, "definition": definition}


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
