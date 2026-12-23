# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from docling_core.types.doc.document import (
    DocItemLabel,
    DoclingDocument,
    Formatting,
    ImageRef,
    NodeItem,
)
from PIL import Image

from docling.backend.latex.constants import (
    MACROS_CITATION,
    MACROS_COLOR,
    MACROS_COLOR_INLINE,
    MACROS_ESCAPED,
    MACROS_GLOSSARY_FIELDS,
    MACROS_HEADING,
    MACROS_IGNORED,
    MACROS_INLINE_VERBATIM,
    MACROS_LEGACY_FORMATTING,
    MACROS_METADATA,
    MACROS_NEWCOMMAND,
    MACROS_SPACING,
    MACROS_STRUCTURAL,
    MACROS_TEXT_FORMATTING,
    MACROS_TEXT_STYLE,
)
from docling.backend.latex.context import MacroExpansionBudget
from docling.backend.latex.handlers.math import InlineFormula
from docling.backend.latex.utils.encoding import decode_latex_content
from docling.backend.latex.utils.latex_context import LATEX_CONTEXT_DB
from docling.backend.latex.utils.text import iter_child_nodelists
from docling.backend.utils.image import normalize_image_for_png
from docling.utils.image_utils import open_image

if TYPE_CHECKING:
    from typing import Any

try:  # pragma: no cover - import-time guard
    from pylatexenc.latexwalker import (
        LatexCharsNode,
        LatexCommentNode,
        LatexEnvironmentNode,
        LatexGroupNode,
        LatexMacroNode,
        LatexMathNode,
        LatexSpecialsNode,
        LatexWalker,
        LatexWalkerParseError,
    )
except ImportError:
    pass  # guarded by LatexDocumentBackend.__init__

_log = logging.getLogger(__name__)

# Stands for a ``\xspace`` in a rendered macro definition until the text that
# follows the macro is known. A private-use character never occurs in the
# source text that survives parsing.
_XSPACE_MARK = "\ue000"
# What ``\xspace`` does not put a space before (the xspace package exceptions).
_XSPACE_NO_SPACE_CHARS = frozenset(",.'/?;:!~-)")
_XSPACE_NO_SPACE_MACROS = frozenset(
    ["footnote", "footnotemark", "/", "space", "~", " "]
)

# pypdfium2 ships with the PDF extras, not with format-latex. Only \includegraphics
# of a .pdf file needs it, so guard the import and report it on that path instead
# of breaking every LaTeX conversion at import time.
# See https://github.com/docling-project/docling/issues/3613.
_PYPDFIUM2_AVAILABLE: bool = False
_PYPDFIUM2_IMPORT_ERROR: ImportError | None = None
try:  # pragma: no cover - import-time guard
    import pypdfium2

    _PYPDFIUM2_AVAILABLE = True
except ImportError as e:  # pragma: no cover - import-time guard
    _PYPDFIUM2_IMPORT_ERROR = e

_PYPDFIUM2_INSTALL_HINT = (
    "The 'pypdfium2' package is required to embed PDF images from LaTeX "
    "sources. Install it with `pip install 'docling-slim[format-pdf-pypdfium2]'`."
)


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


def _optional_argument_default(argnlist: list) -> str | None:
    if len(argnlist) < 5:
        return None
    optional_arg = argnlist[3]
    if optional_arg is None:
        return None
    raw = optional_arg.latex_verbatim()
    if len(raw) < 2 or raw[0] != "[" or raw[-1] != "]":
        return None
    return raw[1:-1]


@dataclass
class _OptionalBracketScan:
    """Bracket matches in one sibling list, for optional macro arguments.

    Positions count the characters after the bracket, so they stay valid when
    the text before a bracket is consumed. After a stop, a later pass
    continues from the first node not yet scanned.
    """

    owner: list
    closers: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)
    open_brackets: list[tuple[int, int]] = field(default_factory=list)
    next_node: int = 0
    stopped: bool = False


def _split_top_level(text: str, separator: str) -> list[str]:
    """Split ``text`` at ``separator`` outside braces and escaped characters."""
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text):
            current.append(text[index : index + 2])
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
        if char == separator and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
        index += 1
    parts.append("".join(current))
    return parts


def _strip_outer_braces(text: str) -> str:
    text = text.strip()
    while (
        len(text) >= 2
        and text.startswith("{")
        and text.endswith("}")
        and _latex_group_end(text, 0, "{", "}") == len(text)
    ):
        text = text[1:-1].strip()
    return text


def _simple_declaration_end(text: str, command: str, cursor: int) -> int | None:
    cursor = _skip_latex_space(text, cursor)
    if command == "newif":
        if cursor >= len(text) or text[cursor] != "\\":
            return None
        cursor += 1
        while cursor < len(text) and text[cursor].isalpha():
            cursor += 1
        return cursor

    group_count = 9 if command == "newtheoremstyle" else 1
    for _ in range(group_count):
        cursor = _skip_latex_space(text, cursor)
        if cursor >= len(text) or text[cursor] != "{":
            return None
        cursor = _latex_group_end(text, cursor, "{", "}")
    if command == "newcounter":
        optional = _skip_latex_space(text, cursor)
        if optional < len(text) and text[optional] == "[":
            cursor = _latex_group_end(text, optional, "[", "]")
    return cursor


class MacroHandlerMixin:
    if TYPE_CHECKING:
        _source_dir: Path | None
        _input_stack: set[str]
        _custom_macros: dict[str, str]
        _custom_macro_num_args: dict[str, int]
        _custom_macro_opt_defaults: dict[str, str]
        _active_macro_expansions: set[str]
        _glossary_entries: dict[str, dict[str, str]]
        _masked_macro_spans: list[tuple[int, int]]
        _suppress_image_path_caption: bool
        _expansion_budget: MacroExpansionBudget
        labels: dict[str, bool]

        def _process_nodes(
            self,
            nodes: Any,
            doc: Any,
            parent: Any = ...,
            formatting: Any = ...,
            text_label: Any = ...,
            heading_level: int | None = ...,
        ) -> None: ...
        def _nodes_to_text(self, nodes: Any) -> str: ...
        def _char_macro_to_text(self, node: Any) -> str | None: ...
        def _item_term(self, node: Any) -> str: ...

    def _read_input(self, node) -> tuple[str, list] | None:
        """Parse the file of an ``\\input`` or ``\\include`` macro.

        Returns the resolved path and the parsed nodes, or None when the file is
        missing, outside the source directory, already being read, or too deep.
        The caller adds the path to ``_input_stack`` while it uses the nodes.
        """
        from pylatexenc.latexwalker import LatexWalker

        filepath = self._extract_macro_arg(node)
        if not filepath or self._source_dir is None:
            return None
        base_dir = self._source_dir.resolve()
        input_path = self._source_dir / filepath
        if not input_path.suffix:
            input_path = input_path.with_suffix(".tex")

        try:
            if not input_path.resolve().is_relative_to(base_dir):
                _log.warning(
                    f"Path traversal attempt blocked for input file: {filepath}"
                )
                return None
        except ValueError:
            _log.warning(
                f"Invalid path for input file (different drive or traversal): {filepath}"
            )
            return None

        resolved = str(input_path.resolve())
        if resolved in self._input_stack:
            _log.warning(f"Circular \\input detected: {filepath}")
            return None
        if len(self._input_stack) >= 10:
            _log.warning(f"\\input depth limit (10) reached, skipping: {filepath}")
            return None
        if not input_path.exists():
            return None
        try:
            content = decode_latex_content(input_path)
            sub_walker = LatexWalker(
                content, tolerant_parsing=True, latex_context=LATEX_CONTEXT_DB
            )
            sub_nodes, _, _ = sub_walker.get_latex_nodes()
        except Exception as e:
            _log.debug(f"Failed to load input file {filepath}: {e}")
            return None
        _log.debug(f"Loaded input file: {input_path}")
        return resolved, sub_nodes

    def _preprocess_custom_macros(self, latex_text: str) -> str:
        """Expand legacy shortcuts without changing macro definitions."""
        self._masked_macro_spans = self._macro_definition_spans(latex_text)
        shortcuts: dict[str, str] = {}
        environment_alias = re.compile(r"\\(?:begin|end)\{[^{}]+\}|\$\$")
        fuzz_assignment = re.compile(
            r"\\[vh]fuzz\s*=\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*"
            r"(?:pt|pc|in|bp|cm|mm|dd|cc|sp|em|ex)\b"
        )

        def replace(segment: str) -> str:
            if shortcuts:
                names = "|".join(
                    re.escape(name) for name in sorted(shortcuts, key=len, reverse=True)
                )
                pattern = re.compile(r"\\(?:" + names + r")(?![A-Za-z@])")
                segment = pattern.sub(
                    lambda match: shortcuts[match.group()[1:]], segment
                )
            return fuzz_assignment.sub("", segment)

        pieces: list[str] = []
        cursor = 0
        for start, end in self._masked_macro_spans:
            pieces.append(replace(latex_text[cursor:start]))
            definition = latex_text[start:end]
            if definition.startswith(
                (r"\newcommand", r"\renewcommand", r"\providecommand")
            ):
                definition_nodes, _, _ = LatexWalker(
                    definition, tolerant_parsing=True, latex_context=LATEX_CONTEXT_DB
                ).get_latex_nodes()
                self._extract_custom_macros(definition_nodes)
            elif match := re.fullmatch(
                r"\\(?:def|edef|gdef|xdef)\s*\\([A-Za-z@]+)\s*\{(.*)\}",
                definition,
                re.DOTALL,
            ):
                # A source definition can replace a built-in accent macro.
                # Register zero-argument definitions before the main parse so
                # the parser does not consume a following math delimiter.
                self._custom_macros[match.group(1)] = _strip_latex_comments(
                    match.group(2)
                )
                self._custom_macro_num_args[match.group(1)] = 0
                self._custom_macro_opt_defaults.pop(match.group(1), None)
            for name, expansion in self._custom_macros.items():
                body = expansion.strip()
                if self._custom_macro_num_args.get(
                    name
                ) == 0 and environment_alias.fullmatch(body):
                    shortcuts[name] = body
                else:
                    shortcuts.pop(name, None)
            pieces.append(re.sub(r"[^\n]", " ", definition))
            cursor = end
        pieces.append(replace(latex_text[cursor:]))
        return "".join(pieces)

    @staticmethod
    def _macro_definition_spans(text: str) -> list[tuple[int, int]]:
        """Find balanced definitions that may contain legacy shortcut names."""
        pattern = re.compile(
            r"\\(?P<command>newcommand|renewcommand|providecommand|"
            r"newenvironment|newtheoremstyle|newtheorem|newlength|newcounter|"
            r"newif|def|edef|gdef|xdef)\b"
        )

        verbatim_start = re.compile(r"\\begin\{(verbatim\*?|lstlisting|minted)\}")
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
            if match := verbatim_start.match(text, index):
                end = text.find(r"\end{" + match.group(1) + "}", match.end())
                index = len(text) if end < 0 else end + len(match.group(0))
                continue
            match = pattern.match(text, index)
            if match is None:
                index += 1
                continue
            cursor = match.end()
            command = match.group("command")
            if command in {"newif", "newlength", "newcounter", "newtheoremstyle"}:
                end = _simple_declaration_end(text, command, cursor)
                if end is not None:
                    spans.append((match.start(), end))
                index = end if end is not None else match.end()
                continue
            if command in MACROS_NEWCOMMAND | {"newenvironment", "newtheorem"}:
                cursor = _skip_latex_space(text, cursor)
                if cursor < len(text) and text[cursor] == "*":
                    cursor += 1
                cursor = _skip_latex_space(text, cursor)
                if cursor < len(text) and text[cursor] == "{":
                    cursor = _latex_group_end(text, cursor, "{", "}")
                elif cursor < len(text) and text[cursor] == "\\":
                    cursor += 1
                    while cursor < len(text) and text[cursor].isalpha():
                        cursor += 1
                option_count = 2 if command != "newtheorem" else 1
                for _ in range(option_count):
                    cursor = _skip_latex_space(text, cursor)
                    if cursor < len(text) and text[cursor] == "[":
                        cursor = _latex_group_end(text, cursor, "[", "]")
            else:
                while cursor < len(text) and text[cursor] != "{":
                    cursor += 1
            cursor = _skip_latex_space(text, cursor)
            if cursor < len(text) and text[cursor] == "{":
                end = _latex_group_end(text, cursor, "{", "}")
                if command == "newenvironment":
                    second = _skip_latex_space(text, end)
                    if second < len(text) and text[second] == "{":
                        end = _latex_group_end(text, second, "{", "}")
                elif command == "newtheorem":
                    second = _skip_latex_space(text, end)
                    if second < len(text) and text[second] == "[":
                        end = _latex_group_end(text, second, "[", "]")
                spans.append((match.start(), end))
                index = end
            else:
                index = match.end()
        return spans

    def _extract_custom_macros(self, nodes, depth: int = 0):
        if nodes is None or depth > 10:
            return

        for node in nodes:
            if isinstance(node, LatexMacroNode) and node.macroname in MACROS_NEWCOMMAND:
                if node.nodeargd and node.nodeargd.argnlist:
                    argnlist = node.nodeargd.argnlist

                    name_arg = argnlist[1] if len(argnlist) > 1 else None
                    num_args_arg = argnlist[2] if len(argnlist) > 2 else None

                    def_arg = None
                    for arg in reversed(argnlist):
                        if arg is not None:
                            def_arg = arg
                            break

                    if name_arg and def_arg and name_arg is not def_arg:
                        macro_name_raw = name_arg.latex_verbatim()
                        macro_name = macro_name_raw.strip("{} \n\t")
                        if macro_name.startswith("\\"):
                            macro_name = macro_name[1:]

                        macro_def = ""
                        if isinstance(def_arg, LatexGroupNode):
                            macro_def = def_arg.latex_verbatim()
                            if macro_def.startswith("{") and macro_def.endswith("}"):
                                macro_def = macro_def[1:-1]
                        else:
                            macro_def = def_arg.latex_verbatim().strip("{} ")

                        if macro_name:
                            num_args = self._parse_custom_macro_num_args(num_args_arg)
                            self._custom_macros[macro_name] = _strip_latex_comments(
                                macro_def
                            )
                            self._custom_macro_num_args[macro_name] = num_args
                            optional_default = _optional_argument_default(argnlist)
                            if num_args > 0 and optional_default is not None:
                                self._custom_macro_opt_defaults[macro_name] = (
                                    optional_default
                                )
                            else:
                                self._custom_macro_opt_defaults.pop(macro_name, None)
                            _log.debug(
                                f"Registered custom macro: \\{macro_name} -> '{macro_def}'"
                            )

            for child_nodes in iter_child_nodelists(node):
                self._extract_custom_macros(child_nodes, depth + 1)

    def _extract_glossary_entries(self, nodes, depth: int = 0) -> None:
        """Read glossaries definitions so reference macros can print their text."""
        if nodes is None or depth > 10:
            return
        for node in nodes:
            if isinstance(node, LatexMacroNode):
                if node.macroname == "newacronym":
                    self._register_acronym(node)
                elif node.macroname == "newglossaryentry":
                    self._register_glossary_entry(node)
            for child_nodes in iter_child_nodelists(node):
                self._extract_glossary_entries(child_nodes, depth + 1)

    def _register_acronym(self, node: LatexMacroNode) -> None:
        args = node.nodeargd.argnlist if node.nodeargd else []
        if len(args) < 3:
            return
        key_arg, short_arg, long_arg = args[-3], args[-2], args[-1]
        if not all(
            isinstance(arg, LatexGroupNode) for arg in (key_arg, short_arg, long_arg)
        ):
            return
        key = self._nodes_to_text(key_arg.nodelist or []).strip()
        if not key:
            return
        short = self._nodes_to_text(short_arg.nodelist or []).strip()
        long = self._nodes_to_text(long_arg.nodelist or []).strip()
        option_groups = [arg for arg in args[:-3] if isinstance(arg, LatexGroupNode)]
        options = (
            self._parse_glossary_options(option_groups[-1]) if option_groups else {}
        )

        shortplural = options.get("shortplural") or f"{short}s"
        longplural = options.get("longplural") or f"{long}s"
        first = options.get("first") or f"{long} ({short})"
        firstplural = options.get("firstplural") or f"{longplural} ({shortplural})"
        self._glossary_entries[key] = {
            "kind": "acronym",
            "key": key,
            "short": short,
            "shortplural": shortplural,
            "long": long,
            "longplural": longplural,
            "name": options.get("name") or short,
            "text": options.get("text") or short,
            "plural": options.get("plural") or shortplural,
            "first": first,
            "firstplural": firstplural,
            "description": options.get("description") or long,
            "descriptionplural": options.get("descriptionplural") or f"{long}s",
            "symbol": options.get("symbol") or "",
            "full": f"{long} ({short})",
            "fullplural": f"{longplural} ({shortplural})",
        }

    def _register_glossary_entry(self, node: LatexMacroNode) -> None:
        args = node.nodeargd.argnlist if node.nodeargd else []
        if len(args) < 2:
            return
        key_arg, options_arg = args[-2], args[-1]
        if not isinstance(key_arg, LatexGroupNode) or not isinstance(
            options_arg, LatexGroupNode
        ):
            return
        key = self._nodes_to_text(key_arg.nodelist or []).strip()
        if not key:
            return
        options = self._parse_glossary_options(options_arg)

        name = options.get("name") or key
        plural = options.get("plural") or f"{name}s"
        text = options.get("text") or name
        first = options.get("first") or text
        firstplural = options.get("firstplural") or plural
        self._glossary_entries[key] = {
            "kind": "entry",
            "key": key,
            "name": name,
            "text": text,
            "plural": plural,
            "first": first,
            "firstplural": firstplural,
            "description": options.get("description") or "",
            "descriptionplural": options.get("descriptionplural") or "",
            "symbol": options.get("symbol") or "",
            "short": options.get("short") or text,
            "shortplural": options.get("shortplural") or plural,
            "long": options.get("long") or name,
            "longplural": options.get("longplural") or plural,
            "full": options.get("full") or name,
            "fullplural": options.get("fullplural") or plural,
        }

    def _parse_glossary_options(self, group: LatexGroupNode) -> dict[str, str]:
        raw = group.latex_verbatim().strip()
        if (
            raw.startswith("[")
            and raw.endswith("]")
            and _latex_group_end(raw, 0, "[", "]") == len(raw)
        ):
            raw = raw[1:-1]
        else:
            raw = _strip_outer_braces(raw)
        options: dict[str, str] = {}
        for part in _split_top_level(raw, ","):
            key, separator, value = part.partition("=")
            key = key.strip()
            if not separator or not key:
                continue
            value = _strip_outer_braces(value)
            options[key] = self._parse_latex_fragment_to_text(value).strip()
        return options

    def _glossary_macro_to_text(self, node: LatexMacroNode) -> str | None:
        field_macro = MACROS_GLOSSARY_FIELDS.get(node.macroname)
        if field_macro is None:
            return None
        field, case_transform = field_macro
        key = self._extract_macro_arg(node)
        entry = self._glossary_entries.get(key)
        if entry is None:
            return key
        text = entry.get(field)
        if text is None:
            text = entry.get("text") or entry.get("name") or key
        if case_transform == "first":
            return text[:1].upper() + text[1:]
        if case_transform == "upper":
            return text.upper()
        return text

    def _link_or_glossary_text(self, node: LatexMacroNode) -> str:
        if node.macroname == "href":
            return self._href_link_text(node)
        if node.macroname == "url":
            return self._extract_macro_arg(node)
        return self._glossary_macro_to_text(node) or ""

    def _process_item_macro_inline(
        self,
        node: LatexMacroNode,
        text_buffer: list[str | InlineFormula],
        siblings: list,
        next_index: int,
    ) -> None:
        term = self._item_term(node)
        if term:
            text_buffer.append(f"{term}: ")
            if next_index < len(siblings):
                next_node = siblings[next_index]
                if isinstance(next_node, LatexCharsNode):
                    next_node.chars = next_node.chars.lstrip()

    def _append_custom_math_expansion(
        self,
        expansion: str,
        doc: DoclingDocument,
        parent: NodeItem | None,
        formatting: Formatting | None,
        text_label: DocItemLabel | None,
        text_buffer: list[str | InlineFormula],
        flush_fn: Callable[[], None],
    ) -> bool:
        if r"\ensuremath" not in expansion and "$" not in expansion:
            return False
        try:
            parsed_nodes, _, _ = LatexWalker(
                expansion,
                tolerant_parsing=True,
                latex_context=LATEX_CONTEXT_DB,
            ).get_latex_nodes()
        except LatexWalkerParseError:
            return False
        if not self._contains_math(parsed_nodes):
            return False
        self._append_inline_nodes(
            parsed_nodes, doc, parent, formatting, text_label, text_buffer, flush_fn
        )
        return True

    def _append_ensuremath(
        self, node: LatexMacroNode, text_buffer: list[str | InlineFormula]
    ) -> None:
        if not node.nodeargd or not node.nodeargd.argnlist:
            return
        argument = node.nodeargd.argnlist[-1]
        if isinstance(argument, LatexGroupNode):
            math_text = argument.latex_verbatim()[1:-1].strip()
            if math_text:
                text_buffer.append(InlineFormula(self._expand_macros(math_text)))

    def _process_macro_node_inline(
        self,
        node: LatexMacroNode,
        doc: DoclingDocument,
        parent: NodeItem | None,
        formatting: Formatting | None,
        text_label: DocItemLabel | None,
        text_buffer: list[str | InlineFormula],
        flush_fn: Callable[[], None],
        siblings: list,
        next_index: int,
    ) -> int:
        """Append the inline text of ``node`` and return the sibling count it used.

        ``siblings[next_index:]`` are the nodes after ``node``. The handlers read
        them in place, without a copy of the list.
        """
        char_text = self._char_macro_to_text(node)
        if char_text is not None:
            text_buffer.append(char_text)
        elif node.macroname in MACROS_INLINE_VERBATIM:
            if node.macroname == "~":
                text_buffer.append(" ")
            else:
                text_buffer.append(node.macroname)
        elif node.macroname == " ":
            text_buffer.append(" ")
        elif node.macroname in MACROS_TEXT_FORMATTING:
            formatted_text = self._extract_macro_arg(node)
            if formatted_text:
                text_buffer.append(formatted_text)
        elif node.macroname == "ensuremath":
            self._append_ensuremath(node, text_buffer)
        elif node.macroname in self._custom_macros:
            expansion, consumed = self._expand_custom_macro_invocation(
                node, siblings, next_index
            )
            if expansion:
                _log.debug(
                    f"Expanding custom macro \\{node.macroname} -> '{expansion}'"
                )
                if self._append_custom_math_expansion(
                    expansion,
                    doc,
                    parent,
                    formatting,
                    text_label,
                    text_buffer,
                    flush_fn,
                ):
                    if node.latex_verbatim()[-1].isspace():
                        text_buffer.append(" ")
                    return consumed
                text_buffer.append(
                    self._resolve_xspace(
                        self._parse_custom_macro_expansion(node.macroname, expansion),
                        siblings,
                        next_index + consumed,
                    )
                )
            return consumed
        elif node.macroname in MACROS_CITATION:
            citation = self._citation_text(node)
            if citation:
                text_buffer.append(citation)
        elif node.macroname in ("url", "href") or node.macroname in (
            MACROS_GLOSSARY_FIELDS
        ):
            link_text = self._link_or_glossary_text(node)
            if link_text:
                text_buffer.append(link_text)
        elif node.macroname in MACROS_COLOR:
            pass
        elif node.macroname in MACROS_TEXT_STYLE:
            formatted_text = self._extract_macro_arg(node)
            if formatted_text:
                text_buffer.append(formatted_text)
        elif node.macroname in MACROS_COLOR_INLINE:
            # Skip the color argument; the text content is always the last arg
            if node.nodeargd and node.nodeargd.argnlist:
                text_arg = node.nodeargd.argnlist[-1]
                if isinstance(text_arg, LatexGroupNode):
                    text = self._nodes_to_text(text_arg.nodelist)
                    if text:
                        text_buffer.append(text)
        elif node.macroname == "item":
            flush_fn()
            self._process_item_macro_inline(node, text_buffer, siblings, next_index)
        elif node.macroname == "label":
            self._process_macro(node, doc, parent, formatting, text_label)
        else:
            if node.macroname in MACROS_STRUCTURAL:
                flush_fn()
                self._process_macro(node, doc, parent, formatting, text_label)
            elif node.macroname in MACROS_SPACING or node.macroname in MACROS_IGNORED:
                # Spacing and ignored commands are silently discarded along with
                # their arguments (e.g. \vspace{-1mm} should not emit "-1mm")
                _log.debug(
                    f"Discarding spacing/ignored macro and its arguments: {node.macroname}"
                )
            elif node.nodeargd and node.nodeargd.argnlist:
                inline_text = self._extract_all_macro_args_inline(node)
                if inline_text:
                    text_buffer.append(inline_text)
                else:
                    _log.debug(
                        f"Skipping unknown macro with no extractable content: {node.macroname}"
                    )
            else:
                _log.debug(
                    f"Skipping unknown macro without arguments: {node.macroname}"
                )
        return 0

    def _process_macro(  # noqa: C901
        self,
        node: LatexMacroNode,
        doc: DoclingDocument,
        parent: NodeItem | None = None,
        formatting: Formatting | None = None,
        text_label: DocItemLabel | None = None,
    ):
        if node.macroname in MACROS_HEADING:
            if node.nodeargd is not None and node.nodeargd.argnlist:
                argument = node.nodeargd.argnlist[-1]
                if isinstance(argument, LatexGroupNode):
                    self._process_nodes(
                        argument.nodelist,
                        doc,
                        parent,
                        formatting,
                        heading_level=self._get_heading_level(node.macroname),
                    )

        elif node.macroname in MACROS_METADATA:
            self._metadata_handler.process_macro(node, doc, parent, formatting)

        elif node.macroname == "maketitle":
            pass

        elif node.macroname in MACROS_TEXT_STYLE:
            if node.nodeargd and node.nodeargd.argnlist:
                arg = node.nodeargd.argnlist[-1]
                if isinstance(arg, LatexGroupNode):
                    self._process_nodes(
                        arg.nodelist, doc, parent, formatting, text_label
                    )

        elif node.macroname in MACROS_CITATION:
            citation = self._citation_text(node)
            if citation:
                doc.add_text(parent=parent, label=DocItemLabel.REFERENCE, text=citation)

        elif node.macroname == "url":
            url_text = self._extract_macro_arg(node)
            if url_text:
                doc.add_text(parent=parent, label=DocItemLabel.REFERENCE, text=url_text)

        elif node.macroname == "label":
            label_text = self._extract_macro_arg(node)
            if label_text:
                self.labels[label_text] = True

        elif node.macroname in {"caption", "captionof"}:
            self._add_caption(node, doc, parent, formatting)

        elif node.macroname == "marginpar":
            footnote_text = self._extract_macro_arg(node)
            if footnote_text:
                doc.add_text(
                    parent=parent, label=DocItemLabel.FOOTNOTE, text=footnote_text
                )

        elif node.macroname == "includegraphics":
            img_path = self._extract_macro_arg(node)
            if img_path:
                image = None
                try:
                    if self._source_dir is not None:
                        base_dir = self._source_dir.resolve()
                        img_full_path = self._source_dir / img_path
                        try:
                            if not img_full_path.resolve().is_relative_to(base_dir):
                                _log.warning(
                                    f"Path traversal attempt blocked for image: {img_path}"
                                )
                                raise ValueError("Path traversal not allowed")
                        except ValueError:
                            _log.warning(
                                f"Invalid path for image (different drive or traversal): {img_path}"
                            )
                            raise
                        if img_full_path.exists():
                            suffix = img_full_path.suffix.lower()
                            if suffix == ".pdf":
                                if not _PYPDFIUM2_AVAILABLE:
                                    raise ImportError(
                                        _PYPDFIUM2_INSTALL_HINT
                                    ) from _PYPDFIUM2_IMPORT_ERROR
                                pdf = pypdfium2.PdfDocument(img_full_path)
                                page = pdf[0]
                                pil_image = page.render(scale=2).to_pil()
                                page.close()
                                pdf.close()
                                dpi = 144
                                _log.debug(
                                    f"Rendered PDF image {img_path}: {pil_image.size}"
                                )
                            else:
                                pil_image = open_image(img_full_path)
                                dpi = pil_image.info.get("dpi", (72, 72))
                                if isinstance(dpi, tuple):
                                    dpi = dpi[0]
                                _log.debug(
                                    f"Loaded image {img_path}: {pil_image.size}, DPI={dpi}"
                                )
                            image = ImageRef.from_pil(
                                image=normalize_image_for_png(pil_image), dpi=int(dpi)
                            )
                except Exception as e:
                    _log.debug(f"Could not load image {img_path}: {e}")

                caption = None
                if not self._suppress_image_path_caption:
                    caption = doc.add_text(
                        label=DocItemLabel.CAPTION, text=f"Image: {img_path}"
                    )

                doc.add_picture(
                    parent=parent,
                    caption=caption,
                    image=image,
                )

        elif node.macroname == "\\":
            pass

        elif node.macroname in MACROS_IGNORED:
            pass

        elif node.macroname in ["input", "include"]:
            loaded = self._read_input(node)
            if loaded is not None:
                resolved, sub_nodes = loaded
                self._input_stack.add(resolved)
                try:
                    self._process_nodes(sub_nodes, doc, parent, formatting, text_label)
                except Exception as e:
                    _log.debug(f"Failed to process input file {resolved}: {e}")
                finally:
                    self._input_stack.discard(resolved)

        elif node.macroname in MACROS_ESCAPED:
            doc.add_text(
                parent=parent,
                text=node.macroname,
                formatting=formatting,
                label=(text_label or DocItemLabel.TEXT),
            )

        elif node.macroname in MACROS_SPACING:
            if node.macroname == "newline":
                doc.add_text(
                    parent=parent,
                    text="\n",
                    formatting=formatting,
                    label=(text_label or DocItemLabel.TEXT),
                )

        elif node.macroname in MACROS_LEGACY_FORMATTING:
            pass

        elif node.macroname in ["textcolor", "colorbox"]:
            if node.nodeargd and node.nodeargd.argnlist:
                for arg in reversed(node.nodeargd.argnlist):
                    if isinstance(arg, LatexGroupNode):
                        self._process_nodes(
                            arg.nodelist, doc, parent, formatting, text_label
                        )
                        break

        elif node.macroname == "item":
            pass

        else:
            if node.nodeargd and node.nodeargd.argnlist:
                processed_any = False
                for arg in node.nodeargd.argnlist:
                    if isinstance(arg, LatexGroupNode):
                        self._process_nodes(
                            arg.nodelist, doc, parent, formatting, text_label
                        )
                        processed_any = True

                if processed_any:
                    _log.debug(f"Processed content of unknown macro: {node.macroname}")
                else:
                    _log.debug(f"Skipping unknown macro: {node.macroname}")
            else:
                _log.debug(f"Skipping unknown macro: {node.macroname}")

    def _add_caption(
        self,
        node: LatexMacroNode,
        doc: DoclingDocument,
        parent: NodeItem | None,
        formatting: Formatting | None = None,
    ) -> None:
        if node.nodeargd is None or not node.nodeargd.argnlist:
            return
        argument = node.nodeargd.argnlist[-1]
        if not isinstance(argument, LatexGroupNode):
            return
        self._process_nodes(
            argument.nodelist,
            doc,
            parent,
            formatting,
            DocItemLabel.CAPTION,
        )

    def _extract_macro_arg(self, node: LatexMacroNode) -> str:
        if node.nodeargd and node.nodeargd.argnlist:
            arg = node.nodeargd.argnlist[-1]
            if arg:
                if isinstance(arg, LatexGroupNode):
                    return self._nodes_to_text(arg.nodelist)
                return arg.latex_verbatim().strip("{} ")
        return ""

    def _citation_text(self, node: LatexMacroNode) -> str:
        """``[key]`` for a citation or reference, with the notes of ``\\cite``.

        ``\\cite[chap. 2]{key}`` gives ``[key, chap. 2]``. With two optional
        arguments, as in ``\\citep[see][p. 3]{key}``, the first is the note
        before the key: ``[see key, p. 3]``. This is the order of natbib and
        biblatex. An empty note is left out.
        """
        key = self._extract_macro_arg(node)
        if not key:
            return ""
        notes = [
            self._nodes_to_text(arg.nodelist).strip()
            for arg in (node.nodeargd.argnlist[:-1] if node.nodeargd else [])
            if isinstance(arg, LatexGroupNode) and arg.delimiters == ("[", "]")
        ]
        prenote, postnote = "", ""
        if len(notes) == 1:
            postnote = notes[0]
        elif len(notes) >= 2:
            prenote, postnote = notes[0], notes[1]
        text = f"{prenote} {key}" if prenote else key
        if postnote:
            text = f"{text}, {postnote}"
        return f"[{text}]"

    def _extract_macro_arg_by_index(self, node: LatexMacroNode, index: int) -> str:
        if node.nodeargd and node.nodeargd.argnlist:
            if 0 <= index < len(node.nodeargd.argnlist):
                arg = node.nodeargd.argnlist[index]
                if arg:
                    if isinstance(arg, LatexGroupNode):
                        return self._nodes_to_text(arg.nodelist)
                    return arg.latex_verbatim().strip("{} ")
        return ""

    def _href_link_text(self, node: LatexMacroNode) -> str:
        """``[text](url)`` for ``\\href[options]{url}{text}``, or whichever part is set."""
        args = node.nodeargd.argnlist if node.nodeargd else []
        if not args or len(args) < 2:
            return ""
        url_arg = args[-2]
        # Taken verbatim: characters such as _ and # are not markup in a URL.
        url = url_arg.latex_verbatim().strip("{} ") if url_arg is not None else ""
        text = self._extract_macro_arg(node)
        if url and text:
            return f"[{text}]({url})"
        return url or text

    def _extract_macro_arg_nodes(self, node: LatexMacroNode, index: int) -> list:
        if node.nodeargd and node.nodeargd.argnlist:
            if 0 <= index < len(node.nodeargd.argnlist):
                arg = node.nodeargd.argnlist[index]
                if isinstance(arg, LatexGroupNode):
                    return arg.nodelist
        return []

    def _extract_all_macro_args_inline(self, node: LatexMacroNode) -> str:
        if not node.nodeargd or not node.nodeargd.argnlist:
            return ""

        parts = []
        for arg in node.nodeargd.argnlist:
            if arg is not None:
                if isinstance(arg, LatexGroupNode):
                    text = self._nodes_to_text(arg.nodelist)
                    if text:
                        parts.append(text)
                else:
                    # A characters argument (\verb's content) is kept as is: its own
                    # braces and spaces are part of the text.
                    text = (
                        arg.chars
                        if isinstance(arg, LatexCharsNode)
                        else arg.latex_verbatim().strip("{} ")
                    )
                    if text:
                        parts.append(text)

        return " ".join(parts)

    def _expand_macros(self, latex_str: str) -> str:
        budget = self._expansion_budget

        def replacement(macro_def: str) -> Callable[[re.Match[str]], str]:
            def replace(match: re.Match[str]) -> str:
                # Past the budget, the macro stays as written.
                if budget.spend(len(macro_def)):
                    return macro_def
                return match.group()

            return replace

        for _ in range(10):
            if budget.is_exhausted():
                break
            previous = latex_str
            for macro_name, macro_def in self._custom_macros.items():
                if self._custom_macro_num_args.get(macro_name, 0) > 0:
                    continue
                if "\\" + macro_name not in latex_str:
                    continue
                latex_str = re.sub(
                    rf"\\{re.escape(macro_name)}(?![a-zA-Z])",
                    replacement(macro_def),
                    latex_str,
                )
            if latex_str == previous:
                break
        return latex_str

    def _parse_custom_macro_num_args(self, num_args_arg) -> int:
        if num_args_arg is None:
            return 0

        raw = num_args_arg.latex_verbatim().strip("{}[] \n\t")
        try:
            return int(raw)
        except (TypeError, ValueError):
            return 0

    def _extract_custom_macro_invocation_args(
        self, siblings: list, next_index: int, expected_arg_count: int
    ) -> tuple[list[str], int]:
        if expected_arg_count <= 0:
            return [], 0

        arg_values: list[str] = []
        consumed = 0

        for index in range(next_index, len(siblings)):
            next_node = siblings[index]
            if len(arg_values) >= expected_arg_count:
                break

            if isinstance(next_node, LatexCharsNode) and not next_node.chars.strip():
                consumed += 1
                continue

            if isinstance(next_node, LatexGroupNode):
                # The expansion is parsed again as LaTeX, so the argument is
                # substituted as written: as text, \% would start a comment.
                arg_values.append(
                    "".join(n.latex_verbatim() for n in next_node.nodelist or [])
                )
                consumed += 1
                continue

            break

        return arg_values, consumed

    def _render_custom_macro_expansion(
        self, macro_name: str, arg_values: list[str], max_length: int
    ) -> str | None:
        """Substitute the arguments, or return None past ``max_length`` characters.

        The length of each step is computed before the string is built.
        """
        expansion = self._custom_macros[macro_name]
        for idx in range(len(arg_values), 0, -1):
            placeholder = f"#{idx}"
            value = arg_values[idx - 1]
            length = len(expansion) + expansion.count(placeholder) * (
                len(value) - len(placeholder)
            )
            if length > max_length:
                return None
            expansion = expansion.replace(placeholder, value)
        if len(expansion) > max_length:
            return None
        return expansion

    def _parse_custom_macro_expansion(self, macro_name: str, expansion: str) -> str:
        if self._custom_macro_num_args.get(macro_name, 0) > 0:
            return self._parse_latex_fragment_to_text(expansion)
        if macro_name in self._active_macro_expansions:
            return expansion
        if len(self._active_macro_expansions) >= 100:
            return expansion
        self._active_macro_expansions.add(macro_name)
        try:
            if self._expansion_budget.is_exhausted():
                return expansion
            try:
                parsed_nodes, _, _ = LatexWalker(
                    expansion,
                    tolerant_parsing=True,
                    latex_context=LATEX_CONTEXT_DB,
                ).get_latex_nodes()
            except LatexWalkerParseError:
                return expansion
            return self._custom_expansion_nodes_to_text(parsed_nodes)
        finally:
            self._active_macro_expansions.discard(macro_name)

    @staticmethod
    def _xspace_follows(next_char: str | None, next_macro: str | None) -> bool:
        if next_macro is not None:
            return next_macro not in _XSPACE_NO_SPACE_MACROS
        return (
            bool(next_char)
            and not next_char.isspace()
            and next_char not in _XSPACE_NO_SPACE_CHARS
        )

    def _resolve_xspace(self, text: str, siblings: list, index: int) -> str:
        r"""Turn each ``\xspace`` left by a macro definition into a space or nothing.

        ``\xspace`` adds a space after the macro unless the next character is
        punctuation or a space. At the end of ``text`` the next character is the
        first one of ``siblings[index]``; at the end of the siblings, nothing.
        """
        if _XSPACE_MARK not in text:
            return text
        following_char: str | None = None
        following_macro: str | None = None
        if index < len(siblings):
            following = siblings[index]
            if isinstance(following, LatexCharsNode):
                following_char = following.chars[:1]
            elif isinstance(following, LatexMacroNode):
                following_macro = following.macroname
            else:
                following_char = "x"
        parts = text.split(_XSPACE_MARK)
        out = [parts[0]]
        for position, part in enumerate(parts[1:], start=1):
            is_last = position == len(parts) - 1
            if part:
                needs_space = self._xspace_follows(part[0], None)
            elif is_last:
                needs_space = self._xspace_follows(following_char, following_macro)
            else:
                needs_space = False
            out.append((" " if needs_space else "") + part)
        return "".join(out)

    def _custom_expansion_nodes_to_text(self, nodes) -> str:
        """Render a zero-argument macro definition without dropping unknown parts.

        Commands known to the backend, such as spacing, formatting and nested
        document macros, are processed. Unknown commands and special characters
        stay as written so a definition that uses an external package macro does
        not lose text.
        """
        text_parts: list[str] = []
        idx = 0
        while idx < len(nodes):
            node = nodes[idx]
            consumed = 0
            if isinstance(node, LatexCharsNode):
                text_parts.append(node.chars)
            elif isinstance(node, LatexSpecialsNode):
                text_parts.append(node.latex_verbatim())
            elif isinstance(node, LatexGroupNode):
                text_parts.append(
                    self._custom_expansion_nodes_to_text(node.nodelist or [])
                )
            elif isinstance(node, LatexMacroNode):
                if node.macroname == "xspace":
                    text_parts.append(_XSPACE_MARK)
                elif node.macroname in self._custom_macros:
                    macro_expansion, consumed = self._expand_custom_macro_invocation(
                        node, nodes, idx + 1
                    )
                    text_parts.append(
                        self._parse_custom_macro_expansion(
                            node.macroname, macro_expansion
                        )
                    )
                else:
                    text, consumed = self._macro_node_to_text(node, nodes, idx + 1)
                    if text:
                        text_parts.append(text)
                    elif (
                        node.macroname not in MACROS_SPACING
                        and node.macroname not in MACROS_IGNORED
                    ):
                        text_parts.append(node.latex_verbatim())
            elif isinstance(node, LatexMathNode):
                text_parts.append(self._expand_macros(node.latex_verbatim()))
            elif isinstance(node, LatexEnvironmentNode):
                if node.envname in ["equation", "align", "gather"]:
                    text_parts.append(node.latex_verbatim())
                else:
                    text_parts.append(
                        self._custom_expansion_nodes_to_text(node.nodelist or [])
                    )
            idx += 1 + consumed

        result = "".join(text_parts)
        result = re.sub(r" +", " ", result)
        result = re.sub(r"\n\n+", "\n\n", result)
        # Keep edge whitespace when the expansion is inserted into surrounding text.
        return result

    def _parse_latex_fragment_to_text(self, latex_fragment: str) -> str:
        # Past the budget, the fragment is kept as written: parsing it again
        # would expand its macros again.
        if self._expansion_budget.is_exhausted():
            return latex_fragment
        try:
            walker = LatexWalker(
                latex_fragment, tolerant_parsing=True, latex_context=LATEX_CONTEXT_DB
            )
            parsed_nodes, _, _ = walker.get_latex_nodes()
        except LatexWalkerParseError:
            return latex_fragment

        return self._nodes_to_text(parsed_nodes)

    def _optional_bracket_scan(self, siblings: list) -> _OptionalBracketScan:
        """Return the bracket matches of the sibling list, scanning each node once.

        Each node is scanned one time for the list, so all lookups together
        take time linear in the size of the list. The scan checks the parse
        timeout at each node. After a stop it keeps its state, and a later
        lookup continues from the first node not yet scanned.
        """
        scans = self.__dict__.setdefault("_optional_bracket_scans", {})
        scan = scans.get(id(siblings))
        if scan is None or scan.owner is not siblings:
            scan = scans[id(siblings)] = _OptionalBracketScan(siblings)
        budget = self._expansion_budget
        while scan.next_node < len(siblings):
            if budget.is_stopped():
                scan.stopped = True
                return scan
            node_index = scan.next_node
            scan.next_node += 1
            node = siblings[node_index]
            if not isinstance(node, LatexCharsNode):
                # Brackets inside a group or a macro argument do not count.
                continue
            chars = node.chars
            length = len(chars)
            for position, char in enumerate(chars):
                if char == "[":
                    scan.open_brackets.append((node_index, length - position))
                elif char == "]" and scan.open_brackets:
                    scan.closers[scan.open_brackets.pop()] = (
                        node_index,
                        length - position - 1,
                    )
        scan.stopped = False
        return scan

    def _parse_optional_call(
        self, siblings: list, next_index: int
    ) -> tuple[str, int, str] | None:
        """Read a bracket value that follows a macro call, across sibling nodes.

        Return the value as LaTeX source, the index of the node that holds the
        closing bracket and the text after it in that node, or None when no
        terminated bracket value follows. Whitespace and comments between the
        call and the opening bracket are skipped. Brackets nest, and a closing
        bracket inside a braced group does not close the value.
        """
        index = next_index
        while index < len(siblings):
            node = siblings[index]
            if isinstance(node, LatexCommentNode) or (
                isinstance(node, LatexCharsNode) and not node.chars.strip()
            ):
                index += 1
                continue
            break
        if index >= len(siblings) or not isinstance(siblings[index], LatexCharsNode):
            return None
        first = siblings[index].chars
        open_at = len(first) - len(first.lstrip())
        if first[open_at] != "[":
            return None

        scan = self._optional_bracket_scan(siblings)
        close = scan.closers.get((index, len(first) - open_at))
        if close is None or scan.stopped:
            return None
        close_index, after_close = close

        if close_index == index:
            parts = [first[open_at : len(first) - after_close - 1]]
        else:
            parts = [first[open_at:]]
            for node in siblings[index + 1 : close_index]:
                parts.append(
                    node.chars
                    if isinstance(node, LatexCharsNode)
                    else node.latex_verbatim()
                )
            last = siblings[close_index]
            parts.append(last.chars[: len(last.chars) - after_close - 1])
        value = "".join(parts)[1:]
        closing_chars = siblings[close_index].chars
        return value, close_index, closing_chars[len(closing_chars) - after_close :]

    def _optional_macro_call_args(
        self,
        macro_name: str,
        siblings: list,
        next_index: int,
        expected_arg_count: int,
    ) -> tuple[list[str], int, LatexCharsNode | None, str] | None:
        parsed = self._parse_optional_call(siblings, next_index)
        chars_node: LatexCharsNode | None = None
        saved_chars = ""
        if parsed is None:
            value = self._custom_macro_opt_defaults[macro_name]
            node_index = next_index
        else:
            # Nodes up to the one that holds the closing ``]`` are consumed;
            # that node keeps only the text after the ``]``.
            value, node_index, remainder = parsed
            chars_node = siblings[node_index]
            saved_chars = chars_node.chars
            chars_node.chars = remainder

        skipped = node_index - next_index
        braced_needed = expected_arg_count - 1
        arg_values, braced_consumed = self._extract_custom_macro_invocation_args(
            siblings, node_index, braced_needed
        )
        consumed = skipped + braced_consumed
        if len(arg_values) < braced_needed:
            if chars_node is not None:
                chars_node.chars = saved_chars
            return None
        return [value, *arg_values], consumed, chars_node, saved_chars

    def _expand_custom_macro_invocation(
        self, node: LatexMacroNode, siblings: list, next_index: int
    ) -> tuple[str, int]:
        """Return the expansion of a custom macro and the arguments it consumes.

        Past the expansion budget, the macro is returned as written and its
        arguments stay in the following nodes.
        """
        budget = self._expansion_budget
        expected_arg_count = self._custom_macro_num_args.get(node.macroname, 0)
        arg_values: list[str] = []
        consumed = 0
        node_args = (node.nodeargd.argnlist or []) if node.nodeargd else []
        chars_node: LatexCharsNode | None = None
        saved_chars = ""
        used_optional = False
        if expected_arg_count > 0 and node.macroname in self._custom_macro_opt_defaults:
            if node_args:
                # A known macro, such as a redefined heading, may already
                # have its optional argument attached to the invocation.
                parsed_optional = next(
                    (
                        arg
                        for arg in node_args
                        if isinstance(arg, LatexGroupNode) and arg.delimiters[0] == "["
                    ),
                    None,
                )
                default = self._custom_macro_opt_defaults[node.macroname]
                arg_values.append(
                    parsed_optional.latex_verbatim()[1:-1]
                    if parsed_optional is not None
                    else default
                )
            else:
                optional_args = self._optional_macro_call_args(
                    node.macroname, siblings, next_index, expected_arg_count
                )
                if optional_args is not None:
                    arg_values, consumed, chars_node, saved_chars = optional_args
                    used_optional = True
        if not used_optional and expected_arg_count > 0:
            # The parser attaches braced arguments of known macros to the
            # invocation. Read them before any arguments in the siblings.
            parsed_args = [
                arg
                for arg in node_args
                if isinstance(arg, LatexGroupNode) and arg.delimiters[0] == "{"
            ]
            parsed_values, _ = self._extract_custom_macro_invocation_args(
                parsed_args, 0, expected_arg_count - len(arg_values)
            )
            arg_values += parsed_values
            more_values, consumed = self._extract_custom_macro_invocation_args(
                siblings, next_index, expected_arg_count - len(arg_values)
            )
            arg_values += more_values
        if expected_arg_count <= 0 or len(arg_values) < expected_arg_count:
            if chars_node is not None:
                chars_node.chars = saved_chars
            definition = self._custom_macros[node.macroname]
            if not budget.spend(len(definition)):
                return node.latex_verbatim(), 0
            return definition, 0

        expansion = self._render_custom_macro_expansion(
            node.macroname, arg_values, budget.remaining_chars()
        )
        if expansion is None or not budget.spend(len(expansion)):
            if chars_node is not None:
                chars_node.chars = saved_chars
            if expansion is None:
                budget.exceed()
            return node.latex_verbatim(), 0
        return expansion, consumed

    def _get_heading_level(self, macroname: str) -> int:
        levels = {
            "part": 1,
            "chapter": 1,
            "section": 1,
            "subsection": 2,
            "subsubsection": 3,
            "paragraph": 4,
            "subparagraph": 5,
        }
        return levels.get(macroname, 1)
