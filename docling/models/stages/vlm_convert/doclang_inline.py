# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import re
from collections.abc import Sequence
from itertools import pairwise

from docling_core.types.doc.document import Script

from docling.utils.pdf_char_geometry import PdfChar
from docling.utils.script_position import (
    MAX_SCRIPT_SIZE,
    MIN_SHIFT_POINTS,
    _align,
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


def _glyph_display(rows: list[tuple[str, list[PdfChar]]]) -> str | None:
    formulas = []
    for text, chars in rows:
        formula = _glyph_formula(text, chars)
        if formula is None:
            return None
        formulas.append(formula)
    if len(formulas) == 1:
        return formulas[0]
    if formulas:
        return r"\begin{gathered}" + r"\\".join(formulas) + r"\end{gathered}"
    return None


def _glyph_formula(
    text: str,
    chars: list[PdfChar],
    *,
    align_at: float | None = None,
    require_relation: bool = True,
) -> str | None:
    if (
        not re.fullmatch(
            r"[A-Za-z0-9\u0391-\u03c9\s(),:+\-=<>\\\u25e6\u2190\u2192\u21a0"
            r"\u2229\u222a\u2286\u2205\u2208\u0338\u2022]+",
            text,
        )
        or (
            require_relation
            and not re.search(r"[=<>\u2190\u2192\u21a0\u2286\u2208]", text)
        )
        or text.count("(") != text.count(")")
        or "\u0338" in text.replace("\u0338=", "")
        or "".join(text.split())
        != "".join(c.text for c in chars if not c.text.isspace())
        or any(not c.horizontal for c in chars if c.text.strip())
    ):
        return None
    mapping = _align(text, chars)
    if not mapping:
        return None
    roles = _glyph_roles(text, chars, mapping)
    # A text row may contain scripts, but not two independent baselines.
    baseline = [
        chars[j].baseline for i, j in mapping.items() if roles[i] == Script.BASELINE
    ]
    if not baseline or max(baseline) - min(baseline) > 0.5:
        return None
    if any(
        right.left - left.right > max(left.size, right.size)
        for left, right in pairwise(chars)
    ):
        return None
    if any(
        all(roles[i] == Script.BASELINE for i in range(m.start(), m.end()))
        for m in re.finditer(r"[A-Za-z]{2,}", text)
    ):
        return None
    if align_at is not None:
        relations = [
            i
            for i, j in mapping.items()
            if text[i] in "=<>\u2286" and abs(chars[j].left - align_at) <= 2
        ]
        if len(relations) != 1:
            return None
        i = relations[0]
        before = _typeset(text[:i], roles[:i])
        after = _typeset(text[i:], roles[i:])
        if (i and not before) or not after:
            return None
        formula = before + "&" + after
    else:
        formula = _typeset(text, roles)
    if not formula:
        return None
    return (
        formula.replace("\u2192", r"\to ")
        .replace("\u2190", r"\leftarrow ")
        .replace("\u222a", r"\cup ")
        .replace("\u2229", r"\cap ")
        .replace("\u2205", r"\emptyset ")
        .replace("\u2286", r"\subseteq ")
        .replace("\u2208", r"\in ")
    )


def _glyph_derivation(
    rows: list[list[tuple[str, list[PdfChar]]]],
) -> str | None:
    if (
        len(rows) < 3
        or any(len(row) not in (1, 2) for row in rows)
        or not any(len(row) == 2 for row in rows)
        or any(
            not row[0][0].lstrip().startswith(("=", "<", ">", "\u2286"))
            or not row[0][1]
            for row in rows[1:]
        )
    ):
        return None
    align_at = rows[1][0][1][0].left
    formulas = []
    note_positions = []
    for row in rows:
        text, chars = row[0]
        formula = _glyph_formula(text, chars, align_at=align_at)
        if formula is None:
            return None
        if len(row) == 2:
            note, glyphs = row[1]
            glyphs = [char for char in glyphs if char.text.strip()]
            match = re.fullmatch(r"([A-Za-z]{2,}(?: [A-Za-z]{2,})*)\s+(.+)", note)
            if match is None or "".join(note.split()) != "".join(
                char.text for char in glyphs
            ):
                return None
            if not glyphs or glyphs[0].left - chars[-1].right < chars[-1].size:
                return None
            note_positions.append(glyphs[0].left)
            start = len(match[1].replace(" ", ""))
            if any(
                not char.horizontal or abs(char.baseline - chars[0].baseline) > 0.5
                for char in glyphs[:start]
            ):
                return None
            condition = _glyph_formula(match[2], glyphs[start:])
            if condition is None:
                return None
            formula += r"&&\text{" + match[1] + " }" + condition
        formulas.append(formula)
    if max(note_positions) - min(note_positions) > 2:
        return None
    return r"\begin{aligned}" + r"\\".join(formulas) + r"\end{aligned}"


def _glyph_cases(
    rows: list[tuple[str, list[PdfChar]]],
    script_letters: set[str],
    extension_brace: bool,
) -> str | None:
    heads = [
        row for row in rows if row[0].startswith("\u2022") and row[0].endswith("=")
    ]
    first = [row for row in rows if row[0].startswith("{")]
    if len(heads) != 1 or len(first) != 1 or len(rows) not in (3, 4):
        return None
    head, head_chars = heads[0]
    upper, upper_chars = first[0]
    other = [row for row in rows if row not in (heads[0], first[0])]
    if not head_chars or not upper_chars or any(not chars for _, chars in other):
        return None
    other.sort(key=lambda row: row[1][0].left)
    lower = " ".join(text for text, _ in other)
    lower_chars = [char for _, chars in other for char in chars]
    brace, *upper_chars = upper_chars
    upper = upper[1:]
    # PDFium can decode a tall math extension brace as an opening parenthesis.
    if (
        not upper_chars
        or not brace.horizontal
        or (brace.text != "{" and not (brace.text == "(" and extension_brace))
        or brace.top - brace.bottom
        < 1.5 * max(upper_chars[0].size, lower_chars[0].size)
        or not brace.top
        > upper_chars[0].baseline
        > head_chars[-1].baseline
        > lower_chars[0].baseline
        > brace.bottom
        or abs(head_chars[0].baseline - head_chars[-1].baseline) > 0.5
        or not head_chars[-1].right <= brace.left < upper_chars[0].left + 0.5
        or abs(upper_chars[0].left - lower_chars[0].left) > 2
    ):
        return None
    phrase = re.search(r"\s+([A-Za-z]{2,}(?: [A-Za-z]{2,})+)\s+", head)
    if phrase is None or "".join(head.split()) != "".join(c.text for c in head_chars):
        return None
    left_count = len("".join(head[: phrase.start()].split()))
    right_start = len("".join(head[: phrase.end()].split()))
    if any(
        not char.horizontal or abs(char.baseline - head_chars[-1].baseline) > 0.5
        for char in head_chars[left_count:right_start]
    ):
        return None
    left = _glyph_formula(head[: phrase.start()], head_chars[:left_count])
    right = _glyph_formula(head[phrase.end() :], head_chars[right_start:])
    if left is None or right is None:
        return None
    cases = []
    condition_x = []
    for text, chars in ((upper, upper_chars), (lower, lower_chars)):
        condition = re.search(r"\s+(if|otherwise)\b", text)
        if condition is None or "".join(text.split()) != "".join(c.text for c in chars):
            return None
        value_count = len("".join(text[: condition.start()].split()))
        test_start = len("".join(text[: condition.end()].split()))
        if any(
            not char.horizontal or abs(char.baseline - chars[0].baseline) > 0.5
            for char in chars[value_count:test_start]
        ):
            return None
        value = _glyph_formula(
            text[: condition.start()], chars[:value_count], require_relation=False
        )
        tail = text[condition.end() :].strip()
        if condition[1] == "if":
            if (
                test_start >= len(chars)
                or abs(chars[test_start].baseline - chars[0].baseline) > 0.5
            ):
                return None
            test = _glyph_formula(tail, chars[test_start:])
        else:
            test = "" if not tail else None
        if value is None or test is None:
            return None
        condition_x.append(chars[value_count].left)
        cases.append(
            value + r"&\text{" + condition[1] + "}" + (r"\ " + test if test else "")
        )
    if abs(condition_x[0] - condition_x[1]) > 2:
        return None
    latex = (
        left
        + r"\text{ "
        + phrase[1]
        + " }"
        + right
        + r"\begin{cases}"
        + r"\\".join(cases)
        + r"\end{cases}"
    )
    for letter in script_letters:
        latex = latex.replace(letter, r"\mathscr{" + letter + "}")
    return latex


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
