# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Removal of source text that a false TeX conditional hides."""

from __future__ import annotations

import re

_TEX_CONDITIONALS = frozenset(
    {
        "if",
        "ifcase",
        "ifcat",
        "ifcsname",
        "ifdefined",
        "ifdim",
        "ifeof",
        "iffalse",
        "iffontchar",
        "ifhbox",
        "ifhmode",
        "ifinner",
        "ifmmode",
        "ifnum",
        "ifodd",
        "iftrue",
        "ifvbox",
        "ifvmode",
        "ifvoid",
        "ifx",
    }
)
_NEWIF = re.compile(r"\\newif\s*\\([A-Za-z@]+)")

# \let\ifdraft\iffalse assigns the conditional, it does not start one.
_LIVE_TOKEN = re.compile(
    r"%[^\n]*"
    r"|\\begin\{(verbatim\*?|lstlisting|minted)\}.*?(?:\\end\{\1\}|\Z)"
    r"|\\(?:verb\*?|lstinline)([^A-Za-z\s*\[{]).*?(?:\2|\n)"
    r"|\\(?:let\s*\\[A-Za-z@]+|endcsname)\s*=?\s*\\iffalse(?![A-Za-z@])"
    r"|(?P<false>\\iffalse)(?![A-Za-z@])"
    r"|(?P<word>\\[A-Za-z@]+)"
    r"|\\.",
    re.DOTALL,
)
# TeX skips the spaces and the line end after a control word.
_HIDDEN_TOKEN = re.compile(
    r"%[^\n]*"
    r"|\\newif\s*\\[A-Za-z@]+"
    r"|\\(?P<word>[A-Za-z@]+)[ \t]*(?:\r?\n)?"
    r"|\\."
    r"|(?P<brace>[{}])",
    re.DOTALL,
)


def drop_false_branches(text: str) -> str:
    """Remove the text between ``\\iffalse`` and its ``\\else`` or ``\\fi``.

    A branch stays if its braces do not balance, as in ``\\def\\hide{\\iffalse}``.
    """
    conditionals = _TEX_CONDITIONALS.union(_NEWIF.findall(text))
    kept: list[str] = []
    cursor = index = 0
    word_end = -1
    while match := _LIVE_TOKEN.search(text, index):
        index = match.end()
        if match["word"]:
            word_end = index
        if not match["false"]:
            continue
        index, closed = _skip_false_branch(text, index, conditionals)
        if closed:
            kept.append(text[cursor : match.start()])
            if word_end == match.start():
                kept.append(" ")
            cursor = index
    kept.append(text[cursor:])
    return "".join(kept)


def _skip_false_branch(
    text: str, start: int, conditionals: frozenset[str]
) -> tuple[int, bool]:
    """Return where the branch ends, and whether it can be removed."""
    level = 1
    braces = 0
    for match in _HIDDEN_TOKEN.finditer(text, start):
        word = match["word"]
        if match["brace"]:
            braces += 1 if match["brace"] == "{" else -1
            if braces < 0:
                return match.start(), False
        elif word in conditionals:
            level += 1
        elif word == "fi" or (word == "else" and level == 1):
            level -= 1
            if level == 0:
                return match.end(), braces == 0
    return len(text), False
