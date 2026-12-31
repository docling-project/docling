# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Render an ``algorithmic`` environment as readable pseudo-code.

The ``algorithmic`` and ``algpseudocode`` packages describe an algorithm with
commands that print nothing themselves: ``\\State`` starts a statement,
``\\For`` opens a loop, ``\\EndFor`` closes it. pylatexenc knows none of them,
so the backend dropped each command and kept only its argument, which joined
every statement of the algorithm into one paragraph.

The commands are read from the parsed nodes, not from the source text. A
fragment of the source is read by the caller's LaTeX-to-text conversion, so a
custom macro is expanded the way it is in a paragraph, and a formula stays one
unit: an ``\\end`` inside ``$...$`` can never close a pseudo-code block.
"""

from __future__ import annotations

import re
from typing import Callable

try:  # pragma: no cover - import-time guard
    from pylatexenc.latexwalker import (
        LatexCharsNode,
        LatexEnvironmentNode,
        LatexGroupNode,
        LatexMacroNode,
        LatexMathNode,
    )
except ImportError:  # pragma: no cover - guarded by LatexDocumentBackend.__init__
    LatexCharsNode = LatexEnvironmentNode = LatexGroupNode = ()  # type: ignore
    LatexMacroNode = LatexMathNode = ()  # type: ignore

INDENT = "    "
"""One level of pseudo-code indentation."""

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

_COMMENT_MARK = "\u25b7"

# pylatexenc has no context entry for these commands, so the braces that follow
# them arrive as group nodes of their own, not as arguments of the macro.
_TAKES_ARGUMENT = (
    set(_BLOCK_START)
    | set(_ELSE_IF)
    | set(_INLINE)
    | set(_DROPPED)
    | {"until", "comment", "call"}
)

# ``\Call{Name}{args}`` prints as a function call, and the two names of a
# procedure are printed as ``Name(args)``. The backend has no text form for
# them outside a code block, so they are rewritten here.
_CALL = re.compile(r"\\Call\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_CITATION = re.compile(
    r"\\(?:cite|citep|citet|citealp|citealt|citeauthor|citeyear)\*?"
    r"(?:\[[^\]]*\])?\{([^{}]*)\}"
)
_PROCEDURE = re.compile(r"^(\\Procedure|\\Function)\s*\{([^{}]*)\}\s*\{([^{}]*)\}")


def _call_to_text(text: str) -> str:
    """Print a citation, ``\\Call`` and ``\\Procedure`` the way LaTeX does."""
    text = _CITATION.sub(lambda match: f"[{match.group(1)}]", text)
    text = _CALL.sub(lambda match: f"{match.group(1).strip()}({match.group(2)})", text)
    match = _PROCEDURE.match(text)
    if match is not None:
        return f"{match.group(2).strip()}({match.group(3).strip()})"
    return text


def _argument_fragments(node: object) -> list[str]:
    """Return the source of the braced arguments of a macro node."""
    arguments = getattr(getattr(node, "nodeargd", None), "argnlist", None) or []
    fragments: list[str] = []
    for argument in arguments:
        if argument is None:
            continue
        if isinstance(argument, LatexGroupNode):
            fragments.append(argument.latex_verbatim())
        else:
            fragments.append(argument.latex_verbatim())
    return fragments


def _block_line(key: str, fragments: list[str]) -> tuple[str, int, int] | None:
    """Return the line, the level change and the indent offset of a block command."""
    if key in _BLOCK_START:
        arguments = " ".join(fragment.strip() for fragment in fragments)
        if key in ("procedure", "function") and len(fragments) >= 2:
            # LaTeX prints the name and the parameters as a call.
            arguments = f"{fragments[0].strip()}({fragments[1].strip()})"
        elif key in ("procedure", "function"):
            arguments = fragments[0].strip() if fragments else ""
        return _BLOCK_START[key].format(arguments), 1, 0
    if key in _ELSE_IF:
        return "else if {} then".format(" ".join(f.strip() for f in fragments)), 0, -1
    if key == "else":
        # The branch keyword aligns with the block opener, and its body keeps
        # the indentation that the opener already added.
        return "else", 0, -1
    if key in _BLOCK_END:
        return _BLOCK_END[key], -1, 0
    if key == "until":
        return "until {}".format(" ".join(f.strip() for f in fragments)), -1, 0
    return None


def format_algorithmic_nodes(nodes: list, render: Callable[[str], str]) -> str:
    """Return the pseudo-code of an ``algorithmic`` nodelist.

    ``render`` converts one fragment of LaTeX source to text. Each statement
    becomes one line, and a block command indents the lines it contains.
    """
    lines: list[str] = []
    buffer: list[str] = []
    level = 0

    def flush() -> None:
        statement = "".join(buffer).strip()
        buffer.clear()
        if statement:
            lines.append(INDENT * level + statement)

    def add(statement: str, at: int | None = None) -> None:
        if statement.strip():
            lines.append(INDENT * (level if at is None else at) + statement.strip())

    def append(text: str) -> None:
        text = text.replace("\n", " ")
        if text.strip() or text.endswith(" "):
            buffer.append(text)

    remaining = list(nodes)
    position = 0
    while position < len(remaining):
        node = remaining[position]
        position += 1
        if isinstance(node, LatexCharsNode):
            for index, chunk in enumerate(node.chars.split("\n")):
                if index:
                    flush()
                append(chunk)
            continue
        if isinstance(node, (LatexEnvironmentNode, LatexMathNode, LatexGroupNode)):
            # A formula or a bare group is one unit: it is never read as
            # commands, so an \\end inside it cannot close a block.
            append(_call_to_text(render(node.latex_verbatim())))
            continue
        if not isinstance(node, LatexMacroNode):
            continue
        key = node.macroname.lower()
        fragments = [
            _call_to_text(render(fragment)) for fragment in _argument_fragments(node)
        ]
        if key in _TAKES_ARGUMENT:
            while position < len(remaining) and isinstance(
                remaining[position], LatexGroupNode
            ):
                fragments.append(
                    _call_to_text(render(remaining[position].latex_verbatim()))
                )
                position += 1

        if key == "state":
            flush()
        elif key == "statex":
            flush()
            lines.append("")
        elif key in _PREFIXED:
            flush()
            buffer.append(_PREFIXED[key])
            if fragments:
                append(" ".join(fragment.strip() for fragment in fragments))
        elif (block := _block_line(key, fragments)) is not None:
            flush()
            text, change, offset = block
            if change < 0:
                level = max(level - 1, 0)
            add(text, at=level + offset if offset else None)
            if change > 0:
                level += 1
        elif key == "comment":
            comment = " ".join(f.strip() for f in fragments).replace("\n", " ")
            if "".join(buffer).strip():
                buffer[:] = ["".join(buffer).rstrip()]
                buffer.append(f" {_COMMENT_MARK} {comment}")
            elif lines:
                # The comment belongs to the statement that was just written.
                lines[-1] = f"{lines[-1]} {_COMMENT_MARK} {comment}"
            else:
                add(f"{_COMMENT_MARK} {comment}")
        elif key == "call":
            name = fragments[0].strip() if fragments else ""
            rest = ", ".join(fragment.strip() for fragment in fragments[1:])
            buffer.append(f"{name}({rest})")
        elif key in _INLINE:
            append(fragments[0] if fragments else "")
        elif key in _DROPPED:
            continue
        else:
            append(_call_to_text(render(node.latex_verbatim())))

    flush()
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)
