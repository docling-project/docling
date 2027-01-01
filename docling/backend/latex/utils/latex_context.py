# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""The pylatexenc parsing context shared by every LatexWalker the backend builds."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from docling.backend.latex.constants import MACROS_GLOSSARY_FIELDS
from docling.backend.latex.utils.siunitx import SIUNITX_MACROS

try:  # pragma: no cover - import-time guard
    from pylatexenc.latexwalker import (
        LatexCharsNode,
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
    # pylatexenc does not know hyperref's \href[options]{URL}{text}, so its two
    # arguments would stay in the body and be read as text glued together.
    db.add_context_category(
        "docling-links",
        macros=[MacroSpec("href", "[{{")],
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
    # pylatexenc does not know the arguments of these page layout, counter and
    # table-of-contents macros, so the arguments would stay in the body and be
    # read as text. None of them prints anything where it is written.
    db.add_context_category(
        "docling-layout",
        macros=[
            MacroSpec("pagestyle", "{"),
            MacroSpec("thispagestyle", "{"),
            MacroSpec("pagenumbering", "{"),
            MacroSpec("markboth", "{{"),
            MacroSpec("markright", "{"),
            MacroSpec("lhead", "[{"),
            MacroSpec("chead", "[{"),
            MacroSpec("rhead", "[{"),
            MacroSpec("lfoot", "[{"),
            MacroSpec("cfoot", "[{"),
            MacroSpec("rfoot", "[{"),
            MacroSpec("addcontentsline", "{{{"),
            MacroSpec("addtocontents", "{{"),
            MacroSpec("refstepcounter", "{"),
            MacroSpec("enlargethispage", "*{"),
            MacroSpec("linespread", "{"),
            MacroSpec("addvspace", "{"),
            MacroSpec("hyphenation", "{"),
            MacroSpec("nocite", "{"),
            MacroSpec("pagebreak", "["),
            MacroSpec("nopagebreak", "["),
            MacroSpec("linebreak", "["),
            MacroSpec("nolinebreak", "["),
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

# Source code in the document. Its macros are text, so they are not expanded.
VERBATIM_PATTERN = (
    r"\\begin\{(verbatim\*?|lstlisting|minted)\}.*?\\end\{\1\}"
    r"|\\verb\*?([^A-Za-z*\s])[^\n]*?\2"
)


def alias_target(
    body: str, custom_macros: dict[str, str], aliases: dict[str, str]
) -> str | None:
    """Return the macro that a definition renames, if it takes an argument.

    The parser reads the argument of ``\\textbf`` only behind the macro itself, so
    an alias such as ``\\newcommand{\\tbf}{\\textbf}`` is replaced before parsing.
    """
    if not re.fullmatch(r"\\[A-Za-z@]+", body):
        return None
    name = body[1:]
    if name in custom_macros:
        return aliases.get(name)
    spec = LATEX_CONTEXT_DB.get_macro_spec(name)
    return body if spec and "{" in spec.args_parser.argspec else None
