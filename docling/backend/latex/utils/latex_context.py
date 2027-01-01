# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""The pylatexenc parsing context shared by every LatexWalker the backend builds."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from docling.backend.latex.constants import (
    MACROS_GLOSSARY_FIELDS,
    MACROS_NEWCOMMAND,
    MACROS_NEWENVIRONMENT,
    MACROS_URL,
)
from docling.backend.latex.utils.siunitx import SIUNITX_MACROS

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
        ParsedVerbatimArgs,
    )

    _PYLATEXENC_AVAILABLE = True

    class _CmidruleArgsParser(MacroStandardArgsParser):
        """Read ``\\cmidrule[width](trim){a-b}``.

        The parenthesized trim is not expressible in an argspec. It is consumed
        here so it does not remain as text in the next cell.
        """

        def __init__(self) -> None:
            super().__init__("{")

        def parse_args(
            self, w: LatexWalker, pos: int, parsing_state: ParsingState | None = None
        ) -> tuple[ParsedMacroArgs, int, int]:
            width_arg = w.get_latex_maybe_optional_arg(pos, parsing_state=parsing_state)
            width = None
            index = pos
            if width_arg is not None:
                width, width_pos, width_len = width_arg
                index = width_pos + width_len
            source = w.s
            limit = len(source)
            while index < limit and source[index] in " \t\r\n":
                index += 1
            if index < limit and source[index] == "(":
                close = source.find(")", index + 1, index + 32)
                if close != -1:
                    index = close + 1
            parsed, arg_pos, arg_len = super().parse_args(
                w, index, parsing_state=parsing_state
            )
            args = ParsedMacroArgs(argspec="[{", argnlist=[width, *parsed.argnlist])
            return args, pos, arg_pos + arg_len - pos

    class _LetArgsParser(MacroStandardArgsParser):
        """Read ``\\let\\new=\\old``, with the equals sign optional.

        The two tokens are names, not calls. Without this, ``\\old`` takes what
        follows as its argument, which can be ``\\begin{document}``.
        """

        _TOKENS = re.compile(
            r"\s*(?:\\[A-Za-z@]+|\\.|[^\s\\])\s*=?\s*(?:\\[A-Za-z@]+|\\.|[^\s\\])"
        )

        def __init__(self) -> None:
            super().__init__("")

        def parse_args(
            self, w: LatexWalker, pos: int, parsing_state: ParsingState | None = None
        ) -> tuple[ParsedMacroArgs, int, int]:
            match = self._TOKENS.match(w.s, pos)
            length = match.end() - pos if match else 0
            return ParsedMacroArgs(argspec="", argnlist=[]), pos, length

    class _BracedArgsParser(MacroStandardArgsParser):
        """Read ``[options]{arg}{arg}``, but only arguments written in braces.

        A standard argspec takes the next character when a brace is missing.
        A document can define a macro with the same name and no arguments, such
        as ``\\SI`` for "Supporting Information", and would then lose text.
        """

        def __init__(self, max_args: int) -> None:
            super().__init__("[" + "{" * max_args)
            self._max_args = max_args

        def parse_args(
            self, w: LatexWalker, pos: int, parsing_state: ParsingState | None = None
        ) -> tuple[ParsedMacroArgs, int, int]:
            options = None
            end = pos
            options_arg = w.get_latex_maybe_optional_arg(
                pos, parsing_state=parsing_state
            )
            if options_arg is not None:
                options, options_pos, options_len = options_arg
                end = options_pos + options_len

            braced_args = []
            for _ in range(self._max_args):
                start = _skip_whitespace(w.s, end)
                if not w.s.startswith("{", start):
                    break
                group, group_pos, group_len = w.get_latex_braced_group(
                    start, parsing_state=parsing_state
                )
                braced_args.append(group)
                end = group_pos + group_len

            if not braced_args:
                return ParsedMacroArgs(), pos, 0
            args = ParsedMacroArgs(
                argspec="[" + "{" * len(braced_args),
                argnlist=[options, *braced_args],
            )
            return args, pos, end - pos

    class _CodeEnvironmentArgsParser(MacroStandardArgsParser):
        """Read the body of a code environment as it is, as LaTeX does.

        Parsed as LaTeX, a lone ``$`` or brace in the code hides the ``\\end``,
        and the rest of the document is lost with it. The body becomes the
        argument, as pylatexenc does for ``verbatim``.
        """

        def __init__(self, envname: str) -> None:
            super().__init__("")
            self._closing = f"\\end{{{envname}}}"

        def parse_args(
            self, w: LatexWalker, pos: int, parsing_state: ParsingState | None = None
        ) -> tuple[ParsedMacroArgs, int, int]:
            end = w.s.find(self._closing, pos)
            # The preamble holds definitions, not code, for example
            # \renewenvironment{py}{\begin{minted}{python}}{\end{minted}}
            if end == -1 or pos < _document_start(w.s):
                return super().parse_args(w, pos, parsing_state=parsing_state)
            body = w.make_node(
                LatexCharsNode,
                parsing_state=parsing_state,
                chars=w.s[pos:end],
                pos=pos,
                len=end - pos,
            )
            return ParsedVerbatimArgs(verbatim_chars_node=body), pos, end - pos

except ImportError:  # pragma: no cover - import-time guard
    _PYLATEXENC_AVAILABLE = False


@lru_cache(maxsize=1)
def _document_start(source: str) -> int:
    """Return the index of ``\\begin{document}``, or -1. One in a comment is not it."""
    start = source.find(r"\begin{document}")
    while start != -1 and re.search(
        r"(?<!\\)%", source[source.rfind("\n", 0, start) + 1 : start]
    ):
        start = source.find(r"\begin{document}", start + 1)
    return start


SOURCE_TOKEN = re.compile(r"\\(?:[A-Za-z@]+|[^A-Za-z@\r\n])|%[^\r\n]*")
_BEGIN_ENVIRONMENT = re.compile(r"\\begin\s*\{\s*([^\s\\{}]+)\s*\}")
_VERBATIM_DECLARATION = re.compile(
    r"\\DefineVerbatimEnvironment\*?\s*\{\s*([A-Za-z][A-Za-z0-9*@_-]{0,127})\s*\}"
    r"\s*\{\s*(?:BVerbatim|LVerbatim|Verbatim)\s*\}"
)
# A percent sign in a URL does not start a comment. Only the same line matters.
_LITERAL_URL = re.compile(
    r"\\(?:url|nolinkurl|href\s*(?:\[[^\[\]\n]*\])?)\s*\{[^{}\n]*\}"
)
_BUILTIN_VERBATIM = {"verbatim", "verbatim*", "lstlisting", "minted"}


def _verbatim_closing_pattern(name: str) -> re.Pattern[str]:
    return re.compile(rf"(?m)^[ \t]*(?=\\end\s*\{{\s*{re.escape(name)}\s*\}})")


def raw_code_end(text: str, start: int, named_verbatim: set[str]) -> int | None:
    """Return the end of the code or URL at this token, if its text is literal."""
    if text.startswith(r"\verb", start):
        cursor = start + len(r"\verb")
        if cursor < len(text) and text[cursor] == "*":
            cursor += 1
        if cursor < len(text) and not (
            text[cursor].isalpha() or text[cursor].isspace()
        ):
            end = text.find(text[cursor], cursor + 1)
            if end >= 0:
                return end + 1
    url = _LITERAL_URL.match(text, start)
    if url is not None:
        return url.end()
    match = _BEGIN_ENVIRONMENT.match(text, start)
    if match is None:
        return None
    name = match[1]
    if name in _BUILTIN_VERBATIM:
        closing = r"\end{" + name + "}"
        end = text.find(closing, match.end())
        return len(text) if end < 0 else end + len(closing)
    if name in named_verbatim:
        boundary = _verbatim_closing_pattern(name).search(text, match.end())
        if boundary is not None:
            closing = text.index("}", boundary.end())
            return closing + 1
        return len(text)
    return None


def named_verbatim_environments(text: str) -> set[str]:
    """Read literal FancyVerb declarations outside comments and code."""
    names: set[str] = set()
    cursor = 0
    while token := SOURCE_TOKEN.search(text, cursor):
        cursor = token.end()
        if token[0] == r"\DefineVerbatimEnvironment":
            declaration = _VERBATIM_DECLARATION.match(text, token.start())
            if declaration is not None:
                name = declaration[1]
                if name != "document":
                    names.add(name)
                options = skip_latex_space(text, declaration.end())
                if text[options : options + 1] == "{":
                    cursor = latex_group_end(text, options, "{", "}") or len(text)
        else:
            cursor = raw_code_end(text, token.start(), names) or cursor
    return names


def strip_latex_comments(text: str) -> str:
    command_letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ@"
    parts: list[str] = []
    index = 0
    while index < len(text):
        if text[index] == "\\" and index + 1 < len(text) and text[index + 1] in "\\%":
            parts.append(text[index : index + 2])
            index += 2
            continue
        if text[index] == "%":
            newline = text.find("\n", index)
            next_index = len(text) if newline < 0 else newline + 1
            while next_index < len(text) and text[next_index] == "%":
                newline = text.find("\n", next_index)
                next_index = len(text) if newline < 0 else newline + 1
            if next_index < len(text) and text[next_index] in command_letters:
                word_start = index
                while word_start > 0 and text[word_start - 1] in command_letters:
                    word_start -= 1
                slash = word_start - 1
                if slash >= 0 and text[slash] == "\\":
                    while slash > 0 and text[slash - 1] == "\\":
                        slash -= 1
                    if (word_start - slash) % 2 == 1:
                        # A space ends the command without taking its argument.
                        parts.append(" ")
            index = next_index
            continue
        parts.append(text[index])
        index += 1
    return "".join(parts)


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


def optional_argument_default(argnlist: list) -> str | None:
    if len(argnlist) < 5:
        return None
    optional_arg = argnlist[3]
    if optional_arg is None:
        return None
    raw = optional_arg.latex_verbatim()
    if len(raw) < 2 or raw[0] != "[" or raw[-1] != "]":
        return None
    return raw[1:-1]


def simple_declaration_end(text: str, command: str, cursor: int) -> int | None:
    cursor = skip_latex_space(text, cursor)
    if command == "newif":
        if cursor >= len(text) or text[cursor] != "\\":
            return None
        cursor += 1
        while cursor < len(text) and text[cursor].isalpha():
            cursor += 1
        return cursor

    group_count = 9 if command == "newtheoremstyle" else 1
    for _ in range(group_count):
        cursor = skip_latex_space(text, cursor)
        if cursor >= len(text) or text[cursor] != "{":
            return None
        end = latex_group_end(text, cursor, "{", "}")
        if end is None:
            return len(text)
        cursor = end
    if command == "newcounter":
        optional = skip_latex_space(text, cursor)
        if optional < len(text) and text[optional] == "[":
            cursor = latex_group_end(text, optional, "[", "]") or len(text)
    return cursor


def macro_definition_spans(
    text: str, named_verbatim: set[str]
) -> list[tuple[int, int]]:
    """Find balanced definitions that may contain legacy shortcut names."""
    pattern = re.compile(
        r"\\(?P<command>newcommand|renewcommand|providecommand|"
        r"newenvironment|renewenvironment|provideenvironment|"
        r"newtheoremstyle|newtheorem|newlength|newcounter|"
        r"newif|def|edef|gdef|xdef)\b"
    )

    spans: list[tuple[int, int]] = []
    index = 0
    while index < len(text):
        if text[index] == "%":
            newline = text.find("\n", index)
            index = len(text) if newline < 0 else newline + 1
            continue
        if text[index] != "\\":
            index += 1
            continue
        if index + 1 < len(text) and text[index + 1] in "\\%":
            index += 2
            continue
        code_end = raw_code_end(text, index, named_verbatim)
        if code_end is not None:
            index = code_end
            continue
        match = pattern.match(text, index)
        if match is None:
            index += 1
            continue
        cursor = match.end()
        command = match.group("command")
        if command in {"newif", "newlength", "newcounter", "newtheoremstyle"}:
            end = simple_declaration_end(text, command, cursor)
            if end is not None:
                spans.append((match.start(), end))
            index = end if end is not None else match.end()
            continue
        if command in MACROS_NEWCOMMAND | MACROS_NEWENVIRONMENT | {"newtheorem"}:
            cursor = skip_latex_space(text, cursor)
            if cursor < len(text) and text[cursor] == "*":
                cursor += 1
            cursor = skip_latex_space(text, cursor)
            if cursor < len(text) and text[cursor] == "{":
                cursor = latex_group_end(text, cursor, "{", "}") or len(text)
            elif cursor < len(text) and text[cursor] == "\\":
                cursor += 1
                while cursor < len(text) and text[cursor].isalpha():
                    cursor += 1
            option_count = 2 if command != "newtheorem" else 1
            for _ in range(option_count):
                cursor = skip_latex_space(text, cursor)
                if cursor < len(text) and text[cursor] == "[":
                    cursor = latex_group_end(text, cursor, "[", "]") or len(text)
        else:
            while cursor < len(text) and text[cursor] != "{":
                cursor += 1
        cursor = skip_latex_space(text, cursor)
        if cursor < len(text) and text[cursor] == "{":
            end = latex_group_end(text, cursor, "{", "}") or len(text)
            if command in MACROS_NEWENVIRONMENT:
                second = skip_latex_space(text, end)
                if second < len(text) and text[second] == "{":
                    end = latex_group_end(text, second, "{", "}") or len(text)
            elif command == "newtheorem":
                second = skip_latex_space(text, end)
                if second < len(text) and text[second] == "[":
                    end = latex_group_end(text, second, "[", "]") or len(text)
            spans.append((match.start(), end))
            index = end
        else:
            index = match.end()
    return spans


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

    class _NamedVerbatimArgsParser(MacroStandardArgsParser):
        def __init__(self, name: str) -> None:
            super().__init__("[")
            self._closing = _verbatim_closing_pattern(name)

        def parse_args(
            self, w: LatexWalker, pos: int, parsing_state: ParsingState | None = None
        ) -> tuple[ParsedMacroArgs, int, int]:
            _, _, length = super().parse_args(w, pos, parsing_state)
            start = pos + length
            boundary = self._closing.search(w.s, start)
            end = boundary.end() if boundary is not None else len(w.s)
            body = w.make_node(
                LatexCharsNode,
                parsing_state=parsing_state,
                chars=w.s[start:end],
                pos=start,
                len=end - start,
            )
            return ParsedVerbatimArgs(body), pos, end - pos


def add_named_verbatim_specs(context: Any, names: set[str]) -> None:
    """Register environments that consume their body as raw source."""
    if names:
        context.add_context_category(
            "docling-named-verbatim",
            environments=[
                EnvironmentSpec(name, _NamedVerbatimArgsParser(name))
                for name in sorted(names)
            ],
            prepend=True,
        )


def _skip_whitespace(source: str, index: int) -> int:
    while index < len(source) and source[index] in " \t\r\n":
        index += 1
    return index


def _build_context_db() -> Any:
    if not _PYLATEXENC_AVAILABLE:
        return None
    db = get_default_latex_context_db()
    # pylatexenc does not know longtable, nor the optional position of tabular and
    # tabular*. The column specification would then stay in the body and be read
    # as the first cell of the table.
    db.add_context_category(
        "docling-tables",
        environments=[
            EnvironmentSpec("longtable", "[{"),
            EnvironmentSpec("tabular", "[{"),
            EnvironmentSpec("tabular*", "{[{"),
        ],
        macros=[
            MacroSpec("multicolumn", "{{{"),
            MacroSpec("multirow", "[{[{[{"),
            MacroSpec("cline", "{"),
            MacroSpec("specialrule", "{{{"),
            MacroSpec("rule", "[{{"),
            MacroSpec("toprule", "["),
            MacroSpec("midrule", "["),
            MacroSpec("bottomrule", "["),
            MacroSpec("addlinespace", "["),
            MacroSpec("cmidrule", _CmidruleArgsParser()),
            # Only rowcolor takes overhangs: a bracket after cellcolor is cell text.
            MacroSpec("cellcolor", "[{"),
            MacroSpec("rowcolor", "[{[["),
            MacroSpec("rowcolors", "*[{{{"),
            MacroSpec("arrayrulecolor", "[{"),
            MacroSpec("doublerulesepcolor", "[{"),
        ],
        prepend=True,
    )
    # pylatexenc reads the body of verbatim as it is, but not that of the other
    # environments that are converted to code.
    db.add_context_category(
        "docling-code",
        environments=[
            EnvironmentSpec(name, _CodeEnvironmentArgsParser(name))
            for name in ("lstlisting", "minted")
        ],
        prepend=True,
    )
    # Layout arguments (width, position, column count) of these environments are
    # not content. Unregistered, they stay in the body and are read as text.
    db.add_context_category(
        "docling-layout-environments",
        environments=[
            EnvironmentSpec(name, args)
            for name, args in (
                ("minipage", "[[[{"),
                ("subfigure", "[[[{"),
                ("subtable", "[[[{"),
                ("wrapfigure", "[{[{"),
                ("wraptable", "[{[{"),
                ("adjustbox", "{"),
                ("adjustwidth", "{{"),
                ("multicols", "{"),
                ("multicols*", "{"),
                ("columns", "["),
                ("column", "[{"),
                ("spacing", "{"),
                ("otherlanguage", "[{"),
                ("otherlanguage*", "[{"),
                ("algorithmic", "["),
            )
        ],
        prepend=True,
    )
    # pylatexenc does not know these counter macros, so their arguments would be
    # read as text.
    db.add_context_category(
        "docling-counters",
        macros=[MacroSpec("addtocounter", "{{"), MacroSpec("stepcounter", "{")],
        prepend=True,
    )
    # Register the label argument and consume the optional no-link star
    # before the label on hyperref and cleveref references.
    db.add_context_category(
        "docling-references",
        macros=[
            MacroSpec("pageref", "*{"),
            MacroSpec("autoref", "*{"),
            MacroSpec("cref", "*{"),
            MacroSpec("Cref", "*{"),
            MacroSpec("vref", "*{"),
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
    # pylatexenc misspells \paragraph as "pagagraph" and has no \part, so their
    # titles would stay in the body and be read as text instead of headings.
    db.add_context_category(
        "docling-sectioning",
        macros=[MacroSpec("part", "*[{"), MacroSpec("paragraph", "*[{")],
        prepend=True,
    )
    # Replacement bodies can contain one half of an environment or math pair.
    db.add_context_category(
        "docling-definitions",
        macros=[
            *(
                MacroSpec(name, _LiteralGroupArgsParser("*{[[{", {1, 4}))
                for name in sorted(MACROS_NEWCOMMAND)
            ),
            *(
                MacroSpec(name, _LiteralGroupArgsParser("*{[[{{", {4, 5}))
                for name in sorted(MACROS_NEWENVIRONMENT)
            ),
            MacroSpec(
                "DefineVerbatimEnvironment", _LiteralGroupArgsParser("*{{{", {3})
            ),
            MacroSpec("subfile", "{"),
            MacroSpec("subfileinclude", "{"),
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
    # \phantom reserves the space of its argument without printing it, so the
    # argument must not stay in the body and be read as text.
    db.add_context_category(
        "docling-phantom",
        macros=[
            MacroSpec("phantom", "{"),
            MacroSpec("hphantom", "{"),
            MacroSpec("vphantom", "{"),
        ],
        prepend=True,
    )
    # Consume \tabularnewline's optional star and length so they do not enter cells.
    db.add_context_category(
        "docling-tabularnewline",
        macros=[MacroSpec("tabularnewline", "*[")],
        prepend=True,
    )
    # pylatexenc does not know \index[name]{entry}, so the entry would stay in the
    # body and be read as text. An index entry is not printed where it is written.
    db.add_context_category(
        "docling-index",
        macros=[MacroSpec("index", "[{")],
        prepend=True,
    )
    db.add_context_category(
        "docling-glossaries",
        macros=[
            MacroSpec("newacronym", "*[{{{"),
            MacroSpec("newglossaryentry", "*{{"),
            *[MacroSpec(name, "[{") for name in MACROS_GLOSSARY_FIELDS],
        ],
        prepend=True,
    )
    db.add_context_category(
        "docling-let",
        macros=[MacroSpec("let", _LetArgsParser())],
        prepend=True,
    )
    # pylatexenc does not know \ding{code}, so the code would be read as text.
    db.add_context_category(
        "docling-pifont",
        macros=[MacroSpec("ding", "{")],
        prepend=True,
    )
    # pylatexenc does not know siunitx, so the numbers and units would stay in the
    # body, where the unit macros give no text.
    db.add_context_category(
        "docling-siunitx",
        macros=[
            MacroSpec(name, _BracedArgsParser(max_args))
            for name, max_args in SIUNITX_MACROS.items()
        ],
        prepend=True,
    )
    return db


LATEX_CONTEXT_DB: Any = _build_context_db()

_ENVIRONMENT_TAG = re.compile(r"\\(?:begin|end)\s*\{[^\s{}\\]+\}")
_ENVIRONMENT_SHORTCUT = re.compile(
    r"(?:\\left\s*(?:\\[{}]|\S)\s*)?" + _ENVIRONMENT_TAG.pattern
)
_ALIAS_BODY = re.compile(r"\\([A-Za-z@]+)")
_MAX_ALIAS_STEPS = 10


def is_environment_shortcut(expansion: str) -> bool:
    body = expansion.strip()
    if body == "$$":
        return True
    boundary = _ENVIRONMENT_SHORTCUT.match(body)
    return (
        boundary is not None and _ENVIRONMENT_TAG.search(body, boundary.end()) is None
    )


def alias_target(expansion: str) -> str | None:
    """Return the macro that a definition such as ``\\newcommand{\\tbf}{\\textbf}`` renames."""
    match = _ALIAS_BODY.fullmatch(expansion.strip())
    return match[1] if match else None


def resolve_alias(
    name: str,
    aliases: dict[str, str],
    shortcuts: set[str],
    custom_macros: dict[str, str],
) -> str | None:
    """Return the macro to read in place of ``name``, if it must be replaced.

    The parser reads the argument of ``\\textbf`` only behind the macro itself, so
    an alias is replaced before parsing if its target takes an argument.
    """
    if name in shortcuts:
        return name
    if name not in aliases:
        return None
    for _ in range(_MAX_ALIAS_STEPS):
        name = aliases[name]
        if name not in aliases:
            break
    if name in shortcuts:
        return name
    if name in custom_macros:
        return None
    spec = LATEX_CONTEXT_DB.get_macro_spec(name)
    return name if spec and "{" in spec.args_parser.argspec else None
