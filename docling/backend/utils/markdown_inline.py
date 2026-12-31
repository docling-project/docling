# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""The inline elements of the Markdown backend, and when runs go in an InlineGroup.

`docling.backend.md_backend` imports this module only when Marko is installed.
"""

from __future__ import annotations

import re

import marko
import marko.element
import marko.ext.gfm as _gfm
import marko.inline
from marko.ext.gfm import elements as _gfm_el
from marko.helpers import MarkoExtension

from docling.utils.markdown_math import _MATH


class _GfmParagraph(_gfm_el.Paragraph):
    @classmethod
    def break_paragraph(cls, source: marko.source.Source, lazy: bool = False) -> bool:
        if super().break_paragraph(source, lazy):
            return True
        if "Table" in source.parser.block_elements:
            # Paragraph.parse consumes the line through source.match, so the
            # probe must restore it or a lazy continuation line never advances.
            prev_match = source.match
            matched = source.parser.block_elements["Table"].match(source)
            source.match = prev_match
            if matched:
                source.reset()
                return True
        return False


class _GfmStrikethrough(marko.inline.InlineElement):
    """GFM double-tilde strikethrough element matching ``~~text~~``."""

    pattern = re.compile(r"(?<!~)~~([^~]+)~~(?!~)")
    priority = 5
    parse_children = True
    parse_group = 1


class _Math(marko.inline.InlineElement):
    """A formula: `$...$`, `$$...$$`, `\\(...\\)` or `\\[...\\]`.

    A dollar before a digit is an amount, not a formula (see
    `docling.utils.markdown_math`). The priorities are as there: a code span
    comes before a formula, so a dollar in code stays code, and a formula
    comes before a backslash escape, so `\\(` starts a formula.
    """

    pattern = _MATH
    priority = 8
    parse_children = False
    parse_group = 0

    def __init__(self, match: re.Match[str]) -> None:
        super().__init__(match)
        self.tex = next(
            (group for group in match.groups() if group is not None), ""
        ).strip()


class _CodeSpan(marko.inline.CodeSpan):
    """A code span, before a formula (see `_Math`)."""

    override = True
    priority = 9


_GFM_EXTENSION = MarkoExtension(
    elements=[
        _GfmParagraph,
        _GfmStrikethrough,
        _Math,
        _CodeSpan,
        _gfm_el.Url,
        _gfm_el.Table,
        _gfm_el.TableRow,
        _gfm_el.TableCell,
    ],
    renderer_mixins=_gfm.GFM.renderer_mixins,
)


def _is_inline_html_break(element: marko.element.Element) -> bool:
    """Recognize an opening HTML br tag already parsed and validated by Marko."""
    return (
        isinstance(element, marko.inline.InlineHTML)
        and re.match(r"<br(?=[\s/>])", element.children, re.IGNORECASE) is not None
    )


def _only_plain_line_breaks(children: list) -> bool:
    """Return True when children consist solely of RawText/Literal runs separated
    by LineBreak nodes or inline HTML br tags, with at least one break present.

    Such content is fully handled by the pending-line-break merge paths and does
    not need an inline_group wrapper.

    Args:
        children: Inline child nodes of a marko Paragraph, Heading, or ListItem
            paragraph to inspect.

    Returns:
        True if all children are plain-text runs joined only by line breaks,
        False otherwise.
    """
    has_break = any(
        isinstance(c, marko.inline.LineBreak) or _is_inline_html_break(c)
        for c in children
    )
    return has_break and all(
        isinstance(c, (marko.inline.RawText, marko.inline.Literal))
        or isinstance(c, marko.inline.LineBreak)
        or _is_inline_html_break(c)
        for c in children
    )


def _needs_single_run_group(element: marko.element.Element, *, owner: bool) -> bool:
    """Keep code spans inline, and keep a sole formula on its owning item."""
    if isinstance(element, marko.inline.CodeSpan):
        return True
    if isinstance(element, _Math):
        return owner
    children = getattr(element, "children", None)
    return (
        isinstance(
            element,
            marko.inline.Emphasis
            | marko.inline.StrongEmphasis
            | marko.inline.Link
            | _GfmStrikethrough,
        )
        and isinstance(children, list)
        and len(children) == 1
        and _needs_single_run_group(children[0], owner=owner)
    )


def _needs_inline_group(children: list, *, owner: bool) -> bool:
    """Whether the runs of a paragraph, heading or list item go in an InlineGroup.

    Two or more runs go in a group, except plain text joined by line breaks. A
    group distinguishes a code span from a code block. A heading or list
    item (`owner`) also holds a sole formula in a group.
    """
    if len(children) > 1:
        return not _only_plain_line_breaks(children)
    return len(children) == 1 and _needs_single_run_group(children[0], owner=owner)
