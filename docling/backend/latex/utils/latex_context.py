# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""The pylatexenc parsing context shared by every LatexWalker the backend builds."""

from __future__ import annotations

from typing import Any

from docling.backend.latex.constants import (
    MACROS_NEWCOMMAND,
    MACROS_NEWENVIRONMENT,
    MACROS_URL,
)

try:  # pragma: no cover - import-time guard
    from pylatexenc.latexwalker import (
        LatexCharsNode,
        LatexGroupNode,
        LatexWalker,
        ParsingState,
        get_default_latex_context_db,
    )
    from pylatexenc.macrospec import (
        EnvironmentSpec,
        MacroSpec,
        MacroStandardArgsParser,
        ParsedMacroArgs,
    )

    _PYLATEXENC_AVAILABLE = True
except ImportError:  # pragma: no cover - import-time guard
    _PYLATEXENC_AVAILABLE = False


def skip_latex_space(text: str, cursor: int) -> int:
    """Skip whitespace and comments between arguments."""
    while cursor < len(text):
        if text[cursor].isspace():
            cursor += 1
        elif text[cursor] == "%":
            newline = text.find("\n", cursor)
            cursor = len(text) if newline < 0 else newline + 1
        else:
            break
    return cursor


def latex_group_end(
    text: str, start: int, opening: str, closing: str, *, comments: bool = True
) -> int | None:
    """Return the position after a balanced group, or None if it is unclosed."""
    depth = 1
    index = start + 1
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text) and text[index + 1] in "\\{}[]%":
            index += 2
            continue
        if comments and char == "%":
            newline = text.find("\n", index)
            index = len(text) if newline < 0 else newline + 1
            continue
        if char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return index + 1
        index += 1
    return None


if _PYLATEXENC_AVAILABLE:

    class _LiteralGroupArgsParser(MacroStandardArgsParser):
        """Parse selected braced arguments without interpreting their contents."""

        def __init__(
            self, argspec: str, literal: set[int], *, comments: bool = True
        ) -> None:
            super().__init__(argspec)
            self._literal = literal
            self._comments = comments
            self._parsers = [MacroStandardArgsParser(arg) for arg in argspec]

        def parse_args(
            self, w: LatexWalker, pos: int, parsing_state: ParsingState | None = None
        ) -> tuple[ParsedMacroArgs, int, int]:
            if parsing_state is None:
                parsing_state = w.make_parsing_state()
            args = []
            cursor = pos
            for index, parser in enumerate(self._parsers):
                start = cursor
                group = None
                if index in self._literal:
                    start = skip_latex_space(w.s, cursor)
                    if w.s[start : start + 1] == "{":
                        group = latex_group_end(
                            w.s, start, "{", "}", comments=self._comments
                        )
                if group is None:
                    parsed, _, length = parser.parse_args(
                        w, cursor, parsing_state=parsing_state
                    )
                    args.extend(parsed.argnlist)
                    cursor += length
                    continue
                chars = w.make_node(
                    LatexCharsNode,
                    parsing_state=parsing_state,
                    chars=w.s[start + 1 : group - 1],
                    pos=start + 1,
                    len=group - start - 2,
                )
                args.append(
                    w.make_node(
                        LatexGroupNode,
                        parsing_state=parsing_state,
                        nodelist=[chars],
                        delimiters=("{", "}"),
                        pos=start,
                        len=group - start,
                    )
                )
                cursor = group
            return (
                ParsedMacroArgs(argspec=self.argspec, argnlist=args),
                pos,
                cursor - pos,
            )


def _build_context_db() -> Any:
    if not _PYLATEXENC_AVAILABLE:
        return None
    db = get_default_latex_context_db()
    # pylatexenc knows tabular, tabular* and tabularx but not longtable, whose
    # column specification would otherwise stay in the body and be read as the
    # first cell of the table.
    db.add_context_category(
        "docling-tables",
        environments=[EnvironmentSpec("longtable", "[{")],
        macros=[
            MacroSpec("multicolumn", "{{{"),
            MacroSpec("multirow", "[{[{[{"),
        ],
        prepend=True,
    )
    db.add_context_category(
        "docling-metadata-and-bibliography",
        macros=[
            MacroSpec("title", "[{"),
            MacroSpec("affiliation", "{"),
            MacroSpec("affil", "{"),
            MacroSpec("address", "{"),
            MacroSpec("institute", "{"),
            MacroSpec("email", "{"),
            MacroSpec("altaffiliation", "[{"),
            MacroSpec("thanks", "{"),
            MacroSpec("inst", "{"),
            MacroSpec("preprint", "{"),
            MacroSpec("parbox", "[{{"),
            MacroSpec("caption", "*[{"),
            MacroSpec("captionof", "{{"),
            MacroSpec("bibitem", "[{"),
            MacroSpec("bibliographystyle", "{"),
            MacroSpec("newtheorem", "*{[{["),
        ],
        environments=[EnvironmentSpec("thebibliography", "{")],
        prepend=True,
    )
    # Replacement bodies can contain one half of an environment or math pair.
    db.add_context_category(
        "docling-definitions",
        macros=[
            *(
                MacroSpec(name, _LiteralGroupArgsParser("*{[[{", {4}))
                for name in sorted(MACROS_NEWCOMMAND)
            ),
            *(
                MacroSpec(name, _LiteralGroupArgsParser("*{[[{{", {4, 5}))
                for name in sorted(MACROS_NEWENVIRONMENT)
            ),
        ],
        prepend=True,
    )
    # A percent sign in a URL is literal. The link's display text is still LaTeX.
    db.add_context_category(
        "docling-links",
        macros=[
            MacroSpec("href", _LiteralGroupArgsParser("[{{", {1}, comments=False)),
            *(
                MacroSpec(name, _LiteralGroupArgsParser("{", {0}, comments=False))
                for name in sorted(MACROS_URL)
            ),
        ],
        prepend=True,
    )
    # Consume \tabularnewline's optional star and length so they do not enter cells.
    db.add_context_category(
        "docling-tabularnewline",
        macros=[MacroSpec("tabularnewline", "*[")],
        prepend=True,
    )
    return db


LATEX_CONTEXT_DB: Any = _build_context_db()
