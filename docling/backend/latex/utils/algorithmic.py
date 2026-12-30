# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Render an ``algorithmic`` body as readable pseudo-code.

The ``algorithmic`` and ``algpseudocode`` packages describe an algorithm with
commands that print nothing themselves: ``\\State`` starts a statement,
``\\For`` opens a loop, ``\\EndFor`` closes it. pylatexenc knows none of them,
so the backend dropped each command and kept only its argument, which joined
every statement of the algorithm into one paragraph.
"""

from __future__ import annotations

import re

INDENT = "    "
"""One level of pseudo-code indentation."""

_COMMAND = re.compile(r"\\([A-Za-z]+)\*?")

_BLOCK_START = {
    "for": "for {} do",
    "foreach": "for {} do",
    "forall": "for {} do",
    "while": "while {} do",
    "if": "if {} then",
    "loop": "loop",
    "repeat": "repeat",
    "procedure": "procedure {}",
    "function": "function {}",
}

_BLOCK_END = {
    "endfor": "end for",
    "endwhile": "end while",
    "endif": "end if",
    "endloop": "end loop",
    "endprocedure": "end procedure",
    "endfunction": "end function",
    "end": "end",
}

_ELSE_IF = frozenset({"elsif", "elseif", "elif"})

_PREFIXED = {
    "require": "Require: ",
    "ensure": "Ensure: ",
    "return": "return ",
    "print": "print ",
    "input": "Input: ",
    "output": "Output: ",
}

_INLINE = frozenset({"textbf", "textit", "emph", "texttt", "textsc", "textrm"})


_DROPPED = frozenset({"label", "index", "vspace", "hspace", "phantomsection"})
_ARGUMENT_COMMANDS = (
    set(_BLOCK_START)
    | set(_ELSE_IF)
    | set(_PREFIXED)
    | set(_INLINE)
    | set(_DROPPED)
    | {"until", "comment", "call"}
)
"""Commands that take arguments. Any other command leaves the text that follows
in the statement, so ``\\State [a, b] = f()`` keeps its left-hand side."""

_COMMENT_MARK = "\u25b7"


def _read_group(text: str, index: int) -> tuple[str, int]:
    """Read the braced group that starts at ``index``."""
    depth = 0
    i = index
    while i < len(text):
        char = text[i]
        if char == "\\":
            i += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[index + 1 : i], i + 1
        i += 1
    return text[index + 1 :], len(text)


def _read_arguments(text: str, index: int) -> tuple[list[str], int]:
    """Read the braced arguments of a command; skip any optional argument."""
    arguments: list[str] = []
    while True:
        start = index
        while index < len(text) and text[index] in " \t\r\n":
            index += 1
        if index < len(text) and text[index] == "[":
            end = text.find("]", index)
            if end == -1:
                return arguments, start
            index = end + 1
            continue
        if index < len(text) and text[index] == "{":
            argument, index = _read_group(text, index)
            arguments.append(argument)
            continue
        return arguments, start


_KNOWN = (
    set(_BLOCK_START)
    | set(_BLOCK_END)
    | set(_PREFIXED)
    | set(_INLINE)
    | set(_DROPPED)
    | _ELSE_IF
    | {"state", "statex", "else", "until", "comment", "call"}
)


def _strip_braces(text: str) -> str:
    """Remove one pair of braces that wraps the whole argument."""
    if not text.startswith("{"):
        return text
    depth = 0
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[1:index] if index == len(text) - 1 else text
        index += 1
    return text


def _read_to_line_end(text: str, index: int) -> tuple[str, int]:
    """Read the text that follows a command, up to the next algorithmic command.

    A backslash inside the text, as in ``$\\theta$``, is part of the argument,
    so the scan stops only at a command this module handles.
    """
    start = index
    while index < len(text) and text[index] in " \t":
        index += 1
    end = index
    while end < len(text) and text[end] != "\n":
        if text[end] == "\\":
            match = _COMMAND.match(text, end)
            if match is not None and match.group(1).lower() in _KNOWN:
                break
            end = match.end() if match is not None else end + 1
            continue
        end += 1
    return text[start:end].strip(), end


def _strip_environment(body: str) -> str:
    """Drop the ``\\begin`` and ``\\end`` lines that wrap the body."""
    begin = re.match(r"\s*\\begin\s*\{[^}]*\}(\[[^\]]*\])?", body)
    if begin is not None:
        body = body[begin.end() :]
    end = re.search(r"\\end\s*\{[^}]*\}\s*$", body)
    if end is not None:
        body = body[: end.start()]
    return body


def format_algorithmic_body(body: str) -> str:
    """Return the pseudo-code of an ``algorithmic`` environment.

    ``body`` may be the whole environment or only its content. Each statement
    becomes one line, and a block command indents the lines it contains.
    """
    text = _strip_environment(body)
    lines: list[str] = []
    buffer: list[str] = []
    level = 0
    index = 0

    def flush() -> None:
        statement = "".join(buffer).strip()
        buffer.clear()
        if statement:
            lines.append(INDENT * level + statement)

    def add(statement: str, at: int | None = None) -> None:
        if statement.strip():
            lines.append(INDENT * (level if at is None else at) + statement.strip())

    while index < len(text):
        match = _COMMAND.search(text, index)
        if match is None:
            buffer.append(text[index:])
            break
        buffer.append(text[index : match.start()])
        name = match.group(1)
        key = name.lower()
        index = match.end()
        arguments: list[str] = []
        if key in _PREFIXED or key == "comment":
            # These commands take their text to the end of the line, with or
            # without braces. Reading arguments first would drop an unbraced
            # text that starts with a bracket, as in ``\\Return [a] + b``.
            argument, index = _read_to_line_end(text, index)
            argument = _strip_braces(argument)
            if argument:
                arguments = [argument]
        elif key in _ARGUMENT_COMMANDS:
            arguments, index = _read_arguments(text, index)

        if key == "state":
            flush()
        elif key == "statex":
            flush()
            lines.append("")
        elif key in _PREFIXED:
            flush()
            add(_PREFIXED[key] + " ".join(argument.strip() for argument in arguments))
        elif key in _BLOCK_START:
            flush()
            add(_BLOCK_START[key].format(" ".join(a.strip() for a in arguments)))
            level += 1
        elif key in _ELSE_IF:
            flush()
            add(
                "else if {} then".format(" ".join(a.strip() for a in arguments)),
                at=max(level - 1, 0),
            )
        elif key == "else":
            flush()
            # The branch keyword aligns with the block opener, and its body keeps
            # the indentation that the opener already added.
            add("else", at=max(level - 1, 0))
        elif key in _BLOCK_END:
            flush()
            level = max(level - 1, 0)
            add(_BLOCK_END[key])
        elif key == "until":
            flush()
            level = max(level - 1, 0)
            add("until {}".format(" ".join(a.strip() for a in arguments)))
        elif key == "comment":
            comment = " ".join(a.strip() for a in arguments)
            if "".join(buffer).strip():
                buffer.append(f" {_COMMENT_MARK} {comment}")
            elif lines:
                # The comment belongs to the statement that was just written.
                lines[-1] = f"{lines[-1]} {_COMMENT_MARK} {comment}"
            else:
                add(f"{_COMMENT_MARK} {comment}")
        elif key == "call":
            name_argument = arguments[0].strip() if arguments else ""
            rest = ", ".join(a.strip() for a in arguments[1:])
            buffer.append(f"{name_argument}({rest})")
        elif key in _INLINE:
            buffer.append(arguments[0] if arguments else "")
        elif key in _DROPPED:
            continue
        else:
            buffer.append(text[match.start() : index])

    flush()
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)
