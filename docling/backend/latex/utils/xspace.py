# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

r"""Plain text for ``\xspace`` from the xspace package."""

from __future__ import annotations

try:  # pragma: no cover - import-time guard
    from pylatexenc.latexwalker import (
        LatexCharsNode,
        LatexGroupNode,
        LatexMacroNode,
        LatexSpecialsNode,
    )
except ImportError:
    pass  # guarded by LatexDocumentBackend.__init__

# Stands for a ``\xspace`` in a rendered macro definition until the text that
# follows the macro is known. A private-use character never occurs in the
# source text that survives parsing.
XSPACE_MARK = "\ue000"
# What ``\xspace`` does not put a space before (the xspace package exceptions).
_NO_SPACE_CHARS = frozenset(",.'/?;:!~-)")
_NO_SPACE_MACROS = frozenset(["footnote", "footnotemark", "/", "space", "~", " "])


def _xspace_follows(next_char: str | None, next_macro: str | None) -> bool:
    if next_macro is not None:
        return next_macro not in _NO_SPACE_MACROS
    return (
        bool(next_char) and not next_char.isspace() and next_char not in _NO_SPACE_CHARS
    )


def _following(siblings: list, index: int) -> tuple[str | None, str | None]:
    """The first character, or the macro name, of ``siblings[index]``."""
    if index >= len(siblings):
        return None, None
    node = siblings[index]
    if isinstance(node, LatexCharsNode):
        return node.chars[:1], None
    if isinstance(node, LatexMacroNode):
        return None, node.macroname
    if isinstance(node, LatexGroupNode):
        # A brace group is one of the xspace exceptions: ``\method{}s``.
        return None, None
    if isinstance(node, LatexSpecialsNode):
        # ``''``, ``--``, ``~``: the first character decides, as for plain text.
        return node.specials_chars[:1], None
    return "x", None


def resolve_xspace(text: str, siblings: list, index: int) -> str:
    r"""Turn each ``\xspace`` mark in ``text`` into a space or nothing.

    ``\xspace`` adds a space unless the next character is punctuation, a space
    or a brace group. At the end of ``text`` the next character is the first
    one of ``siblings[index]``; at the end of the siblings, nothing.
    """
    if XSPACE_MARK not in text:
        return text
    parts = text.split(XSPACE_MARK)
    out = [parts[0]]
    for position, part in enumerate(parts[1:], start=1):
        if part:
            needs_space = _xspace_follows(part[0], None)
        elif position == len(parts) - 1:
            needs_space = _xspace_follows(*_following(siblings, index))
        else:
            needs_space = False
        out.append((" " if needs_space else "") + part)
    return "".join(out)
