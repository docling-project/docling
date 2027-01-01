# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Expand the environments that a document defines with ``\\newenvironment``."""

from __future__ import annotations

import re
from dataclasses import dataclass

from docling.backend.latex.constants import ENV_LIST, ENV_MATH, ENV_QUOTE, ENV_THEOREM
from docling.backend.latex.context import MacroExpansionBudget
from docling.backend.latex.utils.latex_context import LATEX_CONTEXT_DB


def _skip_latex_space(text: str, cursor: int) -> int:
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    return cursor


def _latex_group_end(text: str, start: int, opening: str, closing: str) -> int:
    depth = 0
    index = start
    while index < len(text):
        if (
            text[index] == "\\"
            and index + 1 < len(text)
            and text[index + 1] in "\\{}[]%"
        ):
            index += 2
            continue
        if text[index] == "%":
            newline = text.find("\n", index)
            index = len(text) if newline < 0 else newline + 1
            continue
        if opening == "[" and text[index] == "{":
            index = _latex_group_end(text, index, "{", "}")
            continue
        if text[index] == opening:
            depth += 1
        elif text[index] == closing:
            depth -= 1
            if depth == 0:
                return index + 1
        index += 1
    return len(text)


def _strip_latex_comments(text: str) -> str:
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


_ENVIRONMENT_TOKEN = re.compile(
    # Comments, verbatim text and line breaks are matched first and kept as is.
    r"(?P<skip>%[^\n]*"
    r"|\\begin\{(?P<verbatim>verbatim\*?|lstlisting|minted)\}.*?\\end\{(?P=verbatim)\}"
    r"|\\verb\*?(?P<delimiter>[^A-Za-z*\s]).*?(?P=delimiter)"
    r"|\\[\\%])"
    r"|\\(?P<command>begin|end)\s*\{(?P<name>[^{}]+)\}",
    re.DOTALL,
)
_MAX_ENVIRONMENT_DEPTH = 10
# Environments that the backend reads itself. A definition does not replace them.
HANDLED_ENVIRONMENTS = (
    ENV_LIST
    | ENV_MATH
    | ENV_QUOTE
    | ENV_THEOREM
    | {"abstract", "document", "figure", "proof", "table", "thebibliography"}
)
# Commands in begin and end code to leave out. Counter and length commands print
# nothing, but their arguments read as text. The backend drops \qed, and leaving
# it in a proof would also remove the end-of-proof mark.
_SILENT_COMMAND = re.compile(
    r"\\(?:qed(?![A-Za-z])"
    r"|(?:refstepcounter|stepcounter|usecounter)\s*\{[^{}]*\}"
    r"|(?:setcounter|addtocounter|setlength|addtolength)\s*"
    r"(?:\{[^{}]*\}|\\[A-Za-z@]+)\s*\{[^{}]*\})"
)


def _environment_code(code: str) -> str:
    """Prepare begin or end code for the parser."""
    code = _SILENT_COMMAND.sub("", code)
    # The label and settings of a generic list are not text.
    while match := re.search(r"\\begin\s*\{list\}", code):
        cursor = match.end()
        for _ in range(2):
            start = _skip_latex_space(code, cursor)
            if start < len(code) and code[start] == "{":
                cursor = _latex_group_end(code, start, "{", "}")
        code = code[: match.start()] + r"\begin{itemize}" + code[cursor:]
    return re.sub(r"\\end\s*\{list\}", r"\\end{itemize}", code)


# Layout settings print nothing, but the parser reads their arguments as text.
_DIMEN = (
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*"
    r"(?:(?:pt|pc|in|bp|cm|mm|dd|cc|sp|em|ex|mu|filll|fill|fil)(?![A-Za-z])"
    r"|\\[A-Za-z@]+)"
)
_LAYOUT_SETTING = re.compile(
    # Not after the "\\" of a line break, where the letters are text.
    r"(?<!(?<!\\)\\)(?:"
    r"\\[hv]rule(?![A-Za-z@])"
    rf"(?:\s*(?:height|width|depth)\s*{_DIMEN})+"
    # Integer registers, such as \widowpenalty=10000.
    r"|\\(?:[A-Za-z@]*(?:penalty|badness|tolerance)|hangafter|looseness)"
    r"(?![A-Za-z@])\s*=?\s*[+-]?\d+"
    # Length registers and skips, such as \topskip=0pt or \vskip 1em.
    r"|(?:\\advance\s*)?\\(?:[A-Za-z@]*(?:skip|sep|width|height|depth|indent"
    r"|margin|rule|stretch|surround|offset|fuzz|kern)i*|jot|hsize|vsize)"
    r"(?![A-Za-z@])\s*(?:by\s*)?"
    # After "=", a length can also be another register, as in \parindent=\z@.
    rf"(?:=\s*(?:{_DIMEN}|-?\\[A-Za-z@]+)|{_DIMEN})"
    rf"(?:\s*(?:plus|minus)\s*{_DIMEN})*"
    r")"
)
# Commands whose arguments read as text, with the number of braced ones to drop.
_SETTING_ARGUMENTS = {
    "addcontentsline": 3,
    "addtocontents": 2,
    "addvspace": 1,
    "allowdisplaybreaks": 0,
    "captionsetup": 1,
    "enlargethispage": 1,
    "fontencoding": 1,
    "fontfamily": 1,
    "fontseries": 1,
    "fontshape": 1,
    "fontsize": 2,
    "linebreak": 0,
    "linespread": 1,
    "lstset": 1,
    "markboth": 2,
    "markright": 1,
    "newcounter": 1,
    "newgeometry": 1,
    "nopagebreak": 0,
    "pagebreak": 0,
    "pagecolor": 1,
    "pagenumbering": 1,
    "pagestyle": 1,
    "raisebox": 1,
    "selectlanguage": 1,
    "setlist": 1,
    "setstretch": 1,
    "sisetup": 1,
    "tcbset": 1,
    "thispagestyle": 1,
    "tikzset": 1,
    "usefont": 4,
}
_SETTING_COMMAND = re.compile(
    r"(?<!(?<!\\)\\)\\(?:"
    rf"(?P<name>{'|'.join(_SETTING_ARGUMENTS)})(?![A-Za-z@])\*?"
    # A definition with \def prints nothing either.
    r"|[gex]?def\s*\\[A-Za-z@]+[^{}]*)"
)
_BEGIN_WITH_OPTIONS = re.compile(r"\\begin\s*\{([^{}]+)\}\s*(?=\[)")
# Environments where text in brackets after \begin is printed.
_PRINTS_BRACKETS = HANDLED_ENVIRONMENTS | {"center", "flushleft", "flushright"}
_ENDS_WITH_COMMAND = re.compile(r"\\[A-Za-z@]+$")


def _strip_setting_commands(code: str) -> str:
    """Remove commands that only change settings, together with their arguments."""
    cursor = 0
    while match := _SETTING_COMMAND.search(code, cursor):
        name = match.group("name")
        braced = _SETTING_ARGUMENTS[name] if name else 1
        end = match.end()
        # Optional arguments come before the braced ones.
        while braced or end == match.end():
            start = _skip_latex_space(code, end)
            if code.startswith("[", start):
                end = _latex_group_end(code, start, "[", "]")
            elif braced and code.startswith("{", start):
                end = _latex_group_end(code, start, "{", "}")
                braced -= 1
            else:
                break
        cursor = match.start()
        # Keep the text or the command name before apart from what follows.
        code = f"{code[:cursor]} {code[end:]}"
        cursor += 1
    return code


def _strip_layout(code: str) -> str:
    """Remove layout settings from expanded begin or end code."""

    def remove(match: re.Match) -> str:
        # A horizontal skip separates words. A space also keeps a command name
        # apart from the text that follows the setting.
        if match.group().startswith(r"\hskip"):
            return " "
        return " " if _ENDS_WITH_COMMAND.search(match.string[: match.start()]) else ""

    code = _LAYOUT_SETTING.sub(remove, code)
    code = _strip_setting_commands(code)
    cursor = 0
    while match := _BEGIN_WITH_OPTIONS.search(code, cursor):
        cursor = match.end()
        name = match.group(1)
        # The parser reads the options of the environments that it knows.
        if (
            name.rstrip("*") not in _PRINTS_BRACKETS
            and LATEX_CONTEXT_DB.get_environment_spec(name) is None
        ):
            end = _latex_group_end(code, cursor, "[", "]")
            code = code[:cursor] + code[end:]
    return code


@dataclass
class CustomEnvironment:
    begin: str
    end: str
    num_args: int = 0
    opt_default: str | None = None


def parse_environment_definition(
    definition: str,
) -> tuple[str, CustomEnvironment] | None:
    """Read ``\\newenvironment{name}[n][default]{begin}{end}``."""
    text = _strip_latex_comments(definition)
    match = re.match(r"\\newenvironment\s*\*?\s*\{([^{}]+)\}", text)
    if match is None:
        return None
    cursor = match.end()
    options: list[str] = []
    bodies: list[str] = []
    for opening, closing, found in (("[", "]", options), ("{", "}", bodies)):
        for _ in range(2):
            cursor = _skip_latex_space(text, cursor)
            if cursor < len(text) and text[cursor] == opening:
                end = _latex_group_end(text, cursor, opening, closing)
                found.append(text[cursor + 1 : end - 1])
                cursor = end
    if len(bodies) != 2 or (options and not options[0].strip().isdigit()):
        return None
    return match.group(1), CustomEnvironment(
        begin=_environment_code(bodies[0]),
        end=_environment_code(bodies[1]),
        num_args=int(options[0]) if options else 0,
        opt_default=options[1] if len(options) > 1 else None,
    )


# One argument written without braces: a command or a single character.
_UNBRACED_ARGUMENT = re.compile(
    r"(?!\\(?:begin|end)\b)(?:(\\[A-Za-z@]+)[ \t]*|\\.|[^{}$%])"
)
# The spaces and comments that TeX skips before an argument.
_BEFORE_ARGUMENT = re.compile(r"(?:\s|%[^\n]*)*")


def _skip_to_argument(text: str, cursor: int) -> int:
    """Skip the spaces and comments before an argument."""
    skipped = _BEFORE_ARGUMENT.match(text, cursor)
    return skipped.end() if skipped else cursor


def _fill_environment_begin(
    environment: CustomEnvironment, text: str, cursor: int
) -> tuple[str, int] | None:
    """Put the arguments that follow ``\\begin{name}`` into the begin code."""
    args: list[str] = []
    if environment.opt_default is not None:
        start = _skip_latex_space(text, cursor)
        if start < len(text) and text[start] == "[":
            cursor = _latex_group_end(text, start, "[", "]")
            args.append(text[start + 1 : cursor - 1])
        else:
            args.append(environment.opt_default)
    while len(args) < environment.num_args:
        start = _skip_to_argument(text, cursor)
        if start < len(text) and text[start] == "{":
            cursor = _latex_group_end(text, start, "{", "}")
            args.append(text[start + 1 : cursor - 1])
        elif token := _UNBRACED_ARGUMENT.match(text, start):
            cursor = token.end()
            # TeX drops the spaces that follow a command name.
            args.append(token.group(1) or token.group())
        else:
            return None

    def argument(match: re.Match) -> str:
        index = int(match.group(2)) - 1
        if index >= len(args):
            return match.group()
        # Keep a command name apart from an argument that starts with a letter.
        command = f"{match.group(1)} " if match.group(1) else ""
        return command + args[index]

    return re.sub(r"(\\[A-Za-z@]+)?#([1-9])", argument, environment.begin), cursor


def expand_custom_environments(
    text: str,
    environments: dict[str, CustomEnvironment],
    budget: MacroExpansionBudget,
    active: frozenset[str] = frozenset(),
) -> str:
    """Replace custom environments with their begin and end code."""
    if not environments or len(active) >= _MAX_ENVIRONMENT_DEPTH:
        return text
    pieces: list[str] = []
    cursor = 0
    # For each open environment, whether its \\begin was replaced.
    opened: dict[str, list[bool]] = {}
    for match in _ENVIRONMENT_TOKEN.finditer(text):
        environment = environments.get(match.group("name"))
        name = match.group("name")
        if environment is None or name in active or match.start() < cursor:
            continue
        end = match.end()
        uses = opened.setdefault(name, [])
        if match.group("command") == "begin":
            filled = _fill_environment_begin(environment, text, end)
            uses.append(filled is not None)
            if filled is None:
                continue
            code, end = filled
        else:
            # An \\end without a \\begin here closes one that another definition
            # opened, so it is replaced too.
            if uses and not uses.pop():
                continue
            code = environment.end
        if not budget.spend(len(code)):
            break
        pieces.append(text[cursor : match.start()])
        # Nested environments are expanded first, so their options are not lost.
        code = _strip_layout(
            expand_custom_environments(code, environments, budget, active | {name})
        )
        # Keep a final command name apart from the text that follows it.
        if _ENDS_WITH_COMMAND.search(code):
            code += " "
        pieces.append(code)
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)
