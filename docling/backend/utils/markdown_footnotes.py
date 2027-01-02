# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""GFM footnotes for the Markdown backend.

Without them, ``[^1]: Note.`` is a link reference definition, so ``[^1]``
becomes a link to the relative path "Note." and the note text is lost.
"""

import marko.block
import marko.element
import marko.inline
from marko.ext import footnote as _footnote
from marko.helpers import MarkoExtension
from marko.source import Source


class FootnoteRef(_footnote.FootnoteRef):
    """Footnote reference that keeps its marker as written, e.g. ``[^Note]``."""

    def __init__(self, match):
        super().__init__(match)
        self.marker: str = match.group(0)


class FootnoteDef(_footnote.FootnoteDef):
    """Footnote definition that keeps its marker as written."""

    def __init__(self, match, *args, **kwargs):
        # The prefix argument only exists in newer marko releases.
        super().__init__(match, *args, **kwargs)
        self.marker: str = f"[^{match.group(1)}]"


FOOTNOTE_EXTENSION = MarkoExtension(
    elements=[_footnote.Document, FootnoteDef, FootnoteRef],
)


def starts_footnote(source: Source) -> bool:
    """Return whether the next line starts a footnote definition.

    As on GitHub, a definition ends the open paragraph, so consecutive
    definitions do not join the previous note. ``source.match`` is restored.
    """
    prev_match = source.match
    matched = source.expect_re(FootnoteDef.pattern) is not None
    source.match = prev_match
    return matched


def _children(element: marko.element.Element) -> list[marko.element.Element]:
    """Return the child elements of a block or inline element."""
    if isinstance(element, marko.block.BlockElement | marko.inline.InlineElement):
        children = element.children
        if isinstance(children, list):
            return [c for c in children if isinstance(c, marko.element.Element)]
    return []


def replace_footnote_refs(root: marko.element.Element) -> None:
    """Replace each footnote reference in the AST with its marker as text."""
    stack: list[marko.element.Element] = [root]
    while stack:
        element = stack.pop()
        if not isinstance(
            element, marko.block.BlockElement | marko.inline.InlineElement
        ):
            continue
        if isinstance(element.children, list):
            element.children = [
                marko.inline.RawText(c.marker) if isinstance(c, FootnoteRef) else c
                for c in element.children
            ]
            stack.extend(_children(element))


def footnote_text(element: marko.element.Element) -> str:
    """Return the plain text of a footnote definition.

    Blocks are joined by a line break. Inline markup keeps its text, and a
    link keeps its destination after the text, e.g. ``docs (https://e.org)``.
    """
    if isinstance(
        element, marko.inline.RawText | marko.inline.Literal | marko.inline.CodeSpan
    ):
        return element.children if isinstance(element.children, str) else ""
    if isinstance(element, marko.inline.LineBreak):
        return " " if element.soft else "\n"
    children = _children(element)
    parts = [footnote_text(child) for child in children]
    if any(isinstance(child, marko.block.BlockElement) for child in children):
        return "\n".join(part for part in parts if part)
    text = "".join(parts)
    if isinstance(element, marko.inline.Link) and element.dest:
        return (
            f"{text} ({element.dest})"
            if text and text != element.dest
            else element.dest
        )
    if isinstance(element, marko.inline.AutoLink):
        return text or element.dest
    return text
