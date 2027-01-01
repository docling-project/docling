# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import re
from collections.abc import Sequence

from docling_core.types.doc.document import Script

from docling.utils.pdf_char_geometry import PdfChar
from docling.utils.script_position import (
    MAX_SCRIPT_SIZE,
    MIN_SHIFT_POINTS,
    script_positions,
)

_Role = Script | tuple[Script, Script] | None

_MATH_SIGNAL = re.compile(
    r"[\u0391-\u03f5\u2190-\u22ff\u27c0-\u27ff=<>±∓▷\u00d7◦\u0338\u2032]"
)
_MATH_PIECE = re.compile(
    r"(?<!\w)[A-Za-z]{1,2}(?![A-Za-z])"
    r"|(?<=[\u0391-\u03f5)])[A-Z](?![a-z])"
    r"|[0-9]+|[\u0391-\u03f5\u2190-\u22ff\u27c0-\u27ff=±∓▷\u00d7·•◦\u20d7\u0338]"
    r"|/∈|[()\[\]{}|<>+\\'\u2032-]"
)
_SYMBOLS = {
    "{": r"\{",
    "}": r"\}",
    "\\": r"\setminus ",
    "·": r"\cdot ",
    "•": r"\bullet ",
    "◦": r"\circ ",
    "\u2032": "'",
    "↠": r"\twoheadrightarrow ",
    "⊵": r"\unrhd ",
    "▷": r"\triangleright ",
    "↾": r"\upharpoonright ",
}


def _malformed_math(latex: str, projected: str | None) -> bool:
    if re.search(r"\\text\{[^{}\\]*[\^_]|[{][\u0300-\u036f]", latex):
        return True
    if projected and any(
        command in latex for command in re.findall(r"\\(?:[A-Za-z]+|\?)", projected)
    ):
        return True
    braces = delimiters = 0
    for token in re.findall(r"\\[a-zA-Z]+|\\.|[{}]", latex):
        if token == "{":
            braces += 1
        elif token == "}":
            braces -= 1
        elif token == r"\left":
            delimiters += 1
        elif token == r"\right":
            delimiters -= 1
        if braces < 0 or delimiters < 0:
            return True
    return braces != 0 or delimiters != 0


def _typeset(text: str, positions: Sequence[_Role]) -> str:
    pieces: list[str] = []
    current: tuple[Script, ...] = ()
    attached: set[Script] = set()
    target: tuple[Script, ...]
    for char, role in zip(text, positions, strict=True):
        if char.isspace():
            continue
        if not pieces or role is None or role == Script.BASELINE:
            target = ()
        elif isinstance(role, tuple):
            target = role
        else:
            target = (role,)
        if not target:
            attached.clear()
        elif not current or current[0] != target[0]:
            if target[0] in attached or (
                pieces and pieces[-1] == "'" and target[0] == Script.SUPER
            ):
                return ""
            attached.add(target[0])
        while current and target[: len(current)] != current:
            pieces.append("}")
            current = current[:-1]
        for script in target[len(current) :]:
            pieces.append("_{" if script == Script.SUB else "^{")
        current = target
        pieces.append(_SYMBOLS.get(char, char))
    latex = "".join(pieces) + "}" * len(current)
    latex = latex.replace("\u0338=", r"\neq ").replace("/∈", r"\notin ")
    latex = latex.replace("=⇒", r"\Longrightarrow ").replace("⇐=", r"\Longleftarrow ")
    label = r"\^\{([A-Za-z\u0391-\u03f5]_\{\d+\}(?:\\circ [A-Za-z\u0391-\u03f5]_\{\d+\})?)\}"
    latex = re.sub(label + r"-+→", r"\\xrightarrow{\1}", latex)
    latex = re.sub(label + r"←-+", r"\\xleftarrow{\1}", latex)
    return re.sub("\u20d7" + r"([A-Za-z])", r"\\vec{\1}", latex).strip()


def _math_fragments(
    text: str, positions: Sequence[_Role]
) -> list[tuple[int, int, str]]:
    if not _MATH_SIGNAL.search(text) and not re.search(r"\b[A-Z]\s*[+-]", text):
        return []
    spans = []
    tokens = [
        m
        for m in _MATH_PIECE.finditer(text)
        if not (len(m[0]) == 2 and m[0].isalpha() and m[0] != "Im")
        or positions[m.end() - 1] == Script.SUB
    ]
    first = depth = 0
    for i, token in enumerate(tokens):
        depth += int(token[0] in "{([") - int(token[0] in "})]")
        if depth >= 0 and i + 1 < len(tokens):
            gap = text[token.end() : tokens[i + 1].start()].strip()
            if (
                not gap
                or (gap == "," and depth > 0)
                or (gap == ":" and (token[0][-1].isalpha() or token[0] in "+-"))
                or (
                    gap == ","
                    and token[0].isdigit()
                    and depth == 0
                    and tokens[i + 1][0].isdigit()
                )
            ):
                continue
        unmatched, depth = depth, 0
        start, end = tokens[first].start(), token.end()
        first = i + 1
        while (
            start < end
            and text[start] in "-+"
            and text[start + 1 : start + 2].isspace()
        ):
            start += 1
        while start < end and text[start].isspace():
            start += 1
        if (
            text[start : start + 2] in {"a ", "A ", "I "}
            and text[start + 2 : start + 3].isalpha()
        ):
            start += 2
        if text[end - 1 : end] == "-" and text[end : end + 1].isalpha():
            end -= 1
        if unmatched < 0:
            end = start + len(text[start : end - 1].rstrip())
        if text[start:end].endswith("(i") and text.startswith(".e.", end):
            end -= 1
        if text[start:end].endswith("("):
            end = start + len(text[start : end - 1].rstrip())
        if unmatched > 0 and text[start:end].startswith("("):
            start += 1
        value = text[start:end]
        if (
            not _MATH_SIGNAL.search(value)
            and not re.fullmatch(r"[A-Za-z]\([A-Za-z]\)", value)
            and not any(p in (Script.SUB, Script.SUPER) for p in positions[start:end])
        ):
            continue
        if not any(c.isalpha() for c in value) and value.strip(" ()") not in {
            "=⇒",
            "⇐=",
            "⇐⇒",
        }:
            continue
        if (
            value.count("{") != value.count("}")
            or value.count("(") != value.count(")")
            or value.count("[") != value.count("]")
        ):
            continue
        if (start and text[start - 1].isalnum()) or text[end : end + 1].isalnum():
            continue
        latex = _typeset(value, positions[start:end])
        if latex and "\u20d7" not in latex and "\u0338" not in latex:
            spans.append((start, end, latex))
    return spans


def _glyph_roles(
    text: str, chars: list[PdfChar], mapping: dict[int, int]
) -> list[_Role]:
    roles = script_positions(chars)
    positions: list[_Role] = [
        roles[mapping[k]] if k in mapping else None for k in range(len(text))
    ]
    previous = None
    for index, char in enumerate(text):
        if char.isspace():
            continue
        base, previous = previous, index
        if base is None or base not in mapping or index not in mapping:
            continue
        left, right = chars[mapping[base]], chars[mapping[index]]
        parent = positions[base]
        if isinstance(parent, tuple) and char.isdigit() and left.size == right.size:
            positions[index] = parent
            continue
        # The prose detector deliberately ignores signs and returns only one script level.
        if char not in "+-\u2212⊕" and not (
            char.isdigit() and parent in (Script.SUB, Script.SUPER)
        ):
            continue
        shift = right.baseline - left.baseline
        if (
            0 < right.size <= MAX_SCRIPT_SIZE * left.size
            and MIN_SHIFT_POINTS <= abs(shift) < right.size
            and abs(right.left - left.right) < left.size / 2
        ):
            role = Script.SUPER if shift > 0 else Script.SUB
            positions[index] = (
                (parent, role) if parent in (Script.SUB, Script.SUPER) else role
            )
    return positions
