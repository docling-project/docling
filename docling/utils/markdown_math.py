# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Math-aware Markdown rendering for native VLM response adapters."""

from __future__ import annotations

import html
import re
from bisect import bisect_left
from collections.abc import Iterator
from threading import local
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import marko
    import marko.inline
    import marko.inline_parser
    import marko.source

# Markdown escapes literal brackets as `\[` and `\]`. Brackets that hold only
# words, digits, and citation punctuation on one line (`\[9\]`, `\[3, 5\]`) are
# text. Greek letters, superscripts, and math alphanumerics count as math. A
# hyphen counts in a digit range (`\[12-14\]`) or after two letters and before
# two characters (`\[Smith-Jones\]`, `\[RFC-2119\]`): `\[n-1\]` is math.
_WORD_CHAR = r"[^\W_\u00b2\u00b3\u00b9\u0370-\u03ff\u2070-\u209f\U0001d400-\U0001d7ff]"
_ESCAPED_BRACKET_TEXT = (
    rf"(?:{_WORD_CHAR}|[ \t.,;:'&\u2013\u2014]"
    r"|(?<=\d)-(?=\d)|(?<=[^\W\d_]{2})-(?=[^\W_]{2}))*\\\]"
)

_MATH = re.compile(
    r"(\\\\|\\\$)"
    r"|\$\$((?:\\[\s\S]|(?!\$\$)[^\\])*?)\$\$"
    # A dollar before a digit starts an amount, not a closing math delimiter.
    r"|(?<!\$)\$(?![\s$])((?:\\[\s\S]|[^\n\\$])*?(?<!\s))\$(?![\d$])"
    r"|\\\(((?:\\[\s\S]|(?!\\\))[^\\])*?)\\\)"
    rf"|\\\[(?!{_ESCAPED_BRACKET_TEXT})((?:\\[\s\S]|(?!\\\])[^\\])*?)\\\]"
)
_ESCAPED_BRACKET_TEXT_RE = re.compile(_ESCAPED_BRACKET_TEXT)
_DIGIT_OR_DOLLAR_RE = re.compile(r"[\d$]")
_CODE_OPEN_RE = re.compile(r"<code\b", re.IGNORECASE)
_CODE_CLOSE_RE = re.compile(r"</code>", re.IGNORECASE)


class _SpanMatch:
    """Minimal match object returned by linear-time inline scanners."""

    __slots__ = ("_end", "_groups", "_start", "_text")

    def __init__(
        self,
        text: str,
        start: int,
        end: int,
        groups: tuple[str | None, ...],
    ) -> None:
        self._text = text
        self._start = start
        self._end = end
        self._groups = groups

    def group(self, n: int = 0) -> str:
        if n == 0:
            return self._text[self._start : self._end]
        value = self._groups[n - 1]
        return "" if value is None else value

    def groups(self) -> tuple[str | None, ...]:
        return self._groups

    def start(self, n: int = 0) -> int:
        if n == 0:
            return self._start
        raise ValueError(f"Unsupported group index {n}")

    def end(self, n: int = 0) -> int:
        if n == 0:
            return self._end
        raise ValueError(f"Unsupported group index {n}")

    def span(self, n: int = 0) -> tuple[int, int]:
        if n == 0:
            return (self._start, self._end)
        raise ValueError(f"Unsupported group index {n}")


def _has_even_backslashes(text: str, pos: int) -> bool:
    """Return whether ``pos`` is preceded by an even run of backslashes."""
    count = 0
    idx = pos - 1
    while idx >= 0 and text[idx] == "\\":
        count += 1
        idx -= 1
    return count % 2 == 0


def _unescaped_positions(text: str, needle: str) -> list[int]:
    """Return sorted indices of ``needle`` preceded by an even backslash run.

    Because every delimiter handled here starts with a character other than
    ``\\`` (or is ``\\)`` / ``\\]`` whose second character is not ``\\``),
    backslash runs before distinct hits never overlap, so total work is O(n).
    """
    positions: list[int] = []
    start = 0
    while (pos := text.find(needle, start)) != -1:
        if _has_even_backslashes(text, pos):
            positions.append(pos)
        start = pos + 1
    return positions


class _MathScanner:
    """Linear-time cursor-based matcher equivalent to ``_MATH``."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._n = len(text)
        self._double_closes: list[int] | None = None
        self._dollar_closes: list[int] | None = None
        self._newline_positions: list[int] | None = None
        self._paren_closes: list[int] | None = None
        self._bracket_closes: list[int] | None = None

    def find_next(self, start: int = 0) -> _SpanMatch | None:
        """Return the first ``_MATH`` match starting at or after ``start``."""
        text = self._text
        n = self._n
        i = start
        while i < n - 1:
            ch = text[i]
            if ch == "\\":
                nxt = text[i + 1]
                if nxt in ("\\", "$"):
                    return _SpanMatch(
                        text, i, i + 2, (text[i : i + 2], None, None, None, None)
                    )
                if nxt == "(":
                    if self._paren_closes is None:
                        self._paren_closes = _unescaped_positions(text, r"\)")
                    idx = bisect_left(self._paren_closes, i + 2)
                    if idx < len(self._paren_closes):
                        end = self._paren_closes[idx] + 2
                        inner = text[i + 2 : self._paren_closes[idx]]
                        return _SpanMatch(text, i, end, (None, None, None, inner, None))
                elif nxt == "[":
                    if self._bracket_closes is None:
                        self._bracket_closes = _unescaped_positions(text, r"\]")
                    idx = bisect_left(self._bracket_closes, i + 2)
                    if (
                        idx < len(self._bracket_closes)
                        and _ESCAPED_BRACKET_TEXT_RE.match(text, i + 2) is None
                    ):
                        end = self._bracket_closes[idx] + 2
                        inner = text[i + 2 : self._bracket_closes[idx]]
                        return _SpanMatch(text, i, end, (None, None, None, None, inner))
                i += 1
                continue

            if ch == "$":
                if text[i + 1] == "$":
                    if self._double_closes is None:
                        self._double_closes = _unescaped_positions(text, "$$")
                    idx = bisect_left(self._double_closes, i + 2)
                    if idx < len(self._double_closes):
                        end = self._double_closes[idx] + 2
                        inner = text[i + 2 : self._double_closes[idx]]
                        return _SpanMatch(text, i, end, (None, inner, None, None, None))
                elif (
                    (i == 0 or text[i - 1] != "$")
                    and not text[i + 1].isspace()
                    and text[i + 1] != "$"
                ):
                    if self._dollar_closes is None:
                        self._dollar_closes = _unescaped_positions(text, "$")
                        self._newline_positions = _unescaped_positions(text, "\n")
                    assert self._newline_positions is not None
                    # Single `$` forbids unescaped `$` inside the span, so only the
                    # very next unescaped `$` can close this opening delimiter.
                    idx = bisect_left(self._dollar_closes, i + 1)
                    if idx < len(self._dollar_closes):
                        close = self._dollar_closes[idx]
                        nl_idx = bisect_left(self._newline_positions, i + 1)
                        no_unescaped_nl = (
                            nl_idx >= len(self._newline_positions)
                            or self._newline_positions[nl_idx] > close
                        )
                        if (
                            close >= i + 2
                            and no_unescaped_nl
                            and not text[close - 1].isspace()
                            and (
                                close + 1 == n
                                or _DIGIT_OR_DOLLAR_RE.match(text[close + 1]) is None
                            )
                        ):
                            inner = text[i + 1 : close]
                            return _SpanMatch(
                                text, i, close + 1, (None, None, inner, None, None)
                            )
                i += 1
                continue

            i += 1
        return None


def _iter_math_matches(text: str) -> Iterator[_SpanMatch]:
    """Yield the same matches as ``_MATH.finditer(text)`` in linear time.

    Precomputes unescaped closing positions lazily per delimiter kind so
    repeated unclosed ``\\(``, ``\\[``, ``$$``, or ``$`` tokens finish in O(n)
    instead of rescanning to the end of the text for each opening token.
    """
    if len(text) < 2:
        return
    scanner = _MathScanner(text)
    pos = 0
    while (match := scanner.find_next(pos)) is not None:
        yield match
        pos = match.end()


class _LiteralCodeScanner:
    """Linear-time cursor-based matcher for ``<code ...>...</code>`` spans."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._open_spans: list[tuple[int, int]] | None = None
        self._open_starts: list[int] = []
        self._close_spans: list[tuple[int, int]] | None = None
        self._close_starts: list[int] = []

    def find_next(self, start: int = 0) -> tuple[int, int] | None:
        """Return the first literal ``<code>...</code>`` span at or after ``start``."""
        if "<" not in self._text:
            return None
        if self._open_spans is None:
            self._open_spans = [
                (m.start(), m.end()) for m in _CODE_OPEN_RE.finditer(self._text)
            ]
            self._open_starts = [s for s, _e in self._open_spans]
        idx = bisect_left(self._open_starts, start)
        if idx >= len(self._open_spans):
            return None
        if self._close_spans is None:
            self._close_spans = [
                (m.start(), m.end()) for m in _CODE_CLOSE_RE.finditer(self._text)
            ]
            self._close_starts = [s for s, _e in self._close_spans]
        open_start, open_end = self._open_spans[idx]
        gt = self._text.find(">", open_end)
        if gt == -1:
            return None
        close_idx = bisect_left(self._close_starts, gt + 1)
        if close_idx >= len(self._close_spans):
            return None
        return (open_start, self._close_spans[close_idx][1])


def iter_literal_code_spans(text: str) -> Iterator[tuple[int, int]]:
    """Yield ``(start, end)`` spans of ``<code ...>...</code>`` in linear time."""
    if "<" not in text:
        return
    scanner = _LiteralCodeScanner(text)
    pos = 0
    while (span := scanner.find_next(pos)) is not None:
        yield span
        pos = span[1]


class _MarkdownParsers(local):
    def __init__(self) -> None:
        self.by_mode: dict[bool, marko.Markdown] = {}


_parsers = _MarkdownParsers()


def create_markdown_parser(*, inline_only: bool = False) -> marko.Markdown:
    """Render LaTeX as literal math nodes and keep code and currency literal.

    ``inline_only`` leaves the enclosing native block type in control instead
    of interpreting its text as new Markdown lists, headings, or tables.

    Reuse one parser per mode and thread: Marko instances are not thread-safe.
    """
    # Markdown is an optional dependency for slim installations.
    try:
        import marko
    except ImportError as exc:
        raise ImportError(
            "Markdown parsing requires `pip install 'docling-slim[format-markdown]'`."
        ) from exc
    from marko.helpers import MarkoExtension
    from marko.inline_parser import Group, MatchObj

    if inline_only in _parsers.by_mode:
        return _parsers.by_mode[inline_only]

    class Math(marko.inline.InlineElement):
        children: str
        pattern = _MATH
        priority = 8
        parse_group = 0

        def __init__(self, match: marko.inline_parser._Match) -> None:
            self.children = match.group(0)
            self._groups: tuple[str | None, ...] = tuple(
                match.group(i) if match.start(i) != -1 else None for i in range(1, 6)
            )

        @classmethod
        def find(
            cls, text: str, *, source: marko.source.Source
        ) -> Iterator[marko.inline_parser._Match]:
            del source
            for match in _iter_math_matches(text):
                yield MatchObj(
                    "math",
                    text,
                    match.start(),
                    match.end(),
                    *(
                        Group(0, 0, group) if group is not None else Group(-1, -1, None)
                        for group in match.groups()
                    ),
                )

    class CodeSpan(marko.inline.CodeSpan):
        override = True
        priority = 9

    class LiteralCode(marko.inline.InlineElement):
        children: str
        pattern = re.compile(r"<code\b[^>]*>[\s\S]*?</code>", re.IGNORECASE)
        priority = 10
        parse_group = 0

        @classmethod
        def find(
            cls, text: str, *, source: marko.source.Source
        ) -> Iterator[marko.inline_parser._Match]:
            del source
            for start, end in iter_literal_code_spans(text):
                yield MatchObj("literal_code", text, start, end)

    class MathRenderer:
        def render_math(self, element: Math) -> str:
            groups = element._groups
            if groups[0] is not None:
                return html.escape(groups[0][1:])
            latex = next(group for group in groups[1:] if group is not None)
            display = groups[1] is not None or groups[4] is not None
            attrs = ' display="block"' if display else ""
            return f"<math{attrs}>{html.escape(latex.strip())}</math>"

        def render_literal_code(self, element: LiteralCode) -> str:
            return element.children

    class Paragraph(marko.block.Paragraph):
        override = True

        @classmethod
        def break_paragraph(
            cls, source: marko.source.Source, lazy: bool = False
        ) -> bool:
            return False

        @staticmethod
        def is_setext_heading(line: str) -> bool:
            return False

    class InlineParser(marko.Parser):
        def __init__(self) -> None:
            super().__init__()
            self.block_elements = {
                name: element
                for name, element in self.block_elements.items()
                if name in {"Document", "Paragraph", "BlankLine"}
            }

    markdown = marko.Markdown(
        parser=InlineParser if inline_only else marko.Parser,
        extensions=[
            # GFM adds block elements after InlineParser filters them, and its
            # strikethrough and autolinks change literal native block content.
            *([] if inline_only else ["gfm"]),
            MarkoExtension(
                elements=[
                    Math,
                    CodeSpan,
                    LiteralCode,
                    *([Paragraph] if inline_only else []),
                ],
                renderer_mixins=[MathRenderer],
            ),
        ],
    )
    _parsers.by_mode[inline_only] = markdown
    return markdown
