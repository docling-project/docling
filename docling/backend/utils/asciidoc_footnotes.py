# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Footnote macros for the AsciiDoc backend.

Asciidoctor replaces ``footnote:[text]`` with a reference and lists the note
text at the end of the document. ``footnote:id[text]`` names a note, and a
later ``footnote:id[]`` refers to it again. The deprecated
``footnoteref:[id,text]`` and ``footnoteref:[id]`` forms do the same.
"""

import re
from collections.abc import Callable, Sequence
from typing import Protocol

from docling_core.types.doc import ContentLayer, DocItemLabel, DoclingDocument

# The text ends at the first "]" that is not escaped and does not close the
# brackets of a macro in the text, such as a link: Asciidoctor converts links
# before footnotes.
_FOOTNOTE_RE = re.compile(
    r"(?<![\w\\])(?P<escape>\\)?footnote(?:(?P<ref>ref):|:(?P<id>[\w-]+)?)"
    r"\[(?P<text>(?:\\.|\[[^\]]*\]|[^\[\]\\])*)\]"
)

# A space before a removed macro is dropped when one of these follows it.
_CLOSING = " \t.,;:!?)]}"


class _Run(Protocol):
    text: str


class AsciiDocFootnotes:
    """Collect the footnotes of a document in the order they appear."""

    def __init__(self) -> None:
        self._notes: list[str] = []
        self._ids: set[str] = set()

    def replace(self, line: str) -> str:
        """Remove the footnote macros of a text line and keep their notes.

        Args:
            line: A text line. Lines of literal and listing blocks must not
                be passed, so that a macro in code stays as written.

        Returns:
            The line without its footnote macros. An escaped macro
            (``\\footnote:[...]``) stays as text, without the backslash.
        """
        parts: list[str] = []
        position = 0
        for match in _FOOTNOTE_RE.finditer(line):
            before = line[position : match.start()]
            position = match.end()
            if match.group("escape"):
                parts.extend((before, match.group(0)[1:]))
                continue
            note_id = match.group("id")
            text = match.group("text").replace("\\]", "]")
            if match.group("ref"):
                note_id, _, text = text.partition(",")
            text = text.strip()
            if text and not (note_id and note_id in self._ids):
                self._notes.append(text)
            if note_id:
                self._ids.add(note_id)
            # "a footnote:[x] b." reads "a b.", and "a footnote:[x]." reads "a.".
            following = line[position : position + 1]
            if before.endswith(" ") and (not following or following in _CLOSING):
                before = before[:-1]
            parts.append(before)
        parts.append(line[position:])
        return "".join(parts)

    def add_to(
        self, doc: DoclingDocument, parse_inline: Callable[[str], Sequence[_Run]]
    ) -> None:
        """Add each note as a ``FOOTNOTE`` item in the furniture layer.

        As in the Word and OpenDocument backends, the notes are kept out of
        the reading order. Inline markup in a note keeps only its text.
        """
        for note in self._notes:
            doc.add_text(
                label=DocItemLabel.FOOTNOTE,
                text="".join(run.text for run in parse_inline(note)),
                content_layer=ContentLayer.FURNITURE,
            )
