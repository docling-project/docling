# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Callable

from docling_core.types.doc.document import (
    DocItemLabel,
    DoclingDocument,
    Formatting,
    InlineGroup,
    ListItem,
    NodeItem,
)

from docling.backend.latex.constants import (
    MACROS_ACCENTS,
    MACROS_CITATION,
    MACROS_CITATION_VARIANTS,
    MACROS_COLOR_INLINE,
    MACROS_ESCAPED,
    MACROS_GLOSSARY_FIELDS,
    MACROS_IGNORED,
    MACROS_LETTERS,
    MACROS_PARAGRAPH_BREAK,
    MACROS_SPACING,
    MACROS_STRUCTURAL,
    MACROS_TEXT_FORMATTING,
    MACROS_TEXT_STYLE,
    MACROS_TEXT_SYMBOLS,
    MACROS_WORD_SEPARATOR,
)
from docling.backend.latex.handlers.math import InlineFormula
from docling.backend.latex.utils.latex_context import LATEX_CONTEXT_DB
from docling.backend.latex.utils.pifont import DINGBATS
from docling.backend.latex.utils.siunitx import (
    SIUNITX_LIST_MACROS,
    SIUNITX_MACROS,
    unit_to_text,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

try:  # pragma: no cover - import-time guard
    from pylatexenc.latex2text import LatexNodes2Text
    from pylatexenc.latexwalker import (
        LatexCharsNode,
        LatexCommentNode,
        LatexEnvironmentNode,
        LatexGroupNode,
        LatexMacroNode,
        LatexMathNode,
        LatexSpecialsNode,
        LatexWalker,
    )
    from pylatexenc.macrospec import ParsedVerbatimArgs
except ImportError:
    pass  # guarded by LatexDocumentBackend.__init__

# One or more blank lines; splitting stripped text at it gives no empty part.
_BLANK_LINES_PATTERN = re.compile(r"\n\s*\n")

# Labels of body text that can become the text, or go on the line, of a list item.
_ITEM_TEXT_LABELS = frozenset(
    [DocItemLabel.TEXT, DocItemLabel.PARAGRAPH, DocItemLabel.LIST_ITEM]
)


# A {...} group, allowing one level of nested braces.
_BRACED_GROUP = r"\{(?:[^{}]|\{[^{}]*\})*\}"
# A [...] optional argument whose braced values may contain brackets,
# as in [caption={A [b] c}].
_OPTIONAL_ARGUMENT = rf"\[(?:[^\[\]{{}}]|{_BRACED_GROUP})*\]"
# A listings dialect that names another language than its base language.
_LISTINGS_DIALECT_LANGUAGES = {
    ("sharp", "c"): "c#",
    ("objective", "c"): "objective-c",
    ("visual", "basic"): "vb",
}


def iter_child_nodelists(node: Any) -> Iterator[list]:
    """Yield the node lists of ``node`` and of its group arguments."""
    if isinstance(node, (LatexGroupNode, LatexEnvironmentNode, LatexMathNode)):
        if node.nodelist is not None:
            yield node.nodelist
    if isinstance(node, (LatexMacroNode, LatexEnvironmentNode, LatexSpecialsNode)):
        if node.nodeargd and node.nodeargd.argnlist:
            for arg in node.nodeargd.argnlist:
                if isinstance(arg, LatexGroupNode) and arg.nodelist is not None:
                    yield arg.nodelist


class TextHelperMixin:
    if TYPE_CHECKING:
        _custom_macros: dict[str, str]
        _custom_macro_num_args: dict[str, int]
        _custom_macro_opt_defaults: dict[str, str]
        _declared_units: dict[str, str]
        _numrange_names: set[str]
        _active_macro_expansions: set[str]
        _list_item_lines: dict[str, InlineGroup]

        def _process_nodes(
            self,
            nodes: Any,
            doc: Any,
            parent: Any = ...,
            formatting: Any = ...,
            text_label: Any = ...,
        ) -> None: ...
        def _parse_optional_call(
            self, siblings: list, next_index: int
        ) -> tuple[str, int, str] | None: ...
        def _extract_macro_arg(self, node: Any) -> str: ...
        def _href_link_text(self, node: Any) -> str: ...
        def _expand_macros(self, latex_str: str) -> str: ...
        def _expand_custom_macro_invocation(
            self, node: Any, siblings: list, next_index: int
        ) -> tuple[str, int]: ...
        def _parse_latex_fragment_to_text(self, latex_fragment: str) -> str: ...
        def _parse_custom_macro_expansion(
            self, macro_name: str, expansion: str
        ) -> str: ...
        def _glossary_macro_to_text(self, node: Any) -> str | None: ...

    def _add_text(
        self,
        doc: DoclingDocument,
        parent: NodeItem | None,
        label: DocItemLabel,
        text: str,
        formatting: Formatting | None,
    ) -> None:
        """Add ``text`` under ``parent``, or make it the text of an empty list item.

        A list item is created without text and its content is added inside it.
        The first paragraph added while it has no text, and no children other
        than footnotes, becomes its text: from the text buffer, from a paragraph
        between blank lines, or nested in a quote or a group. As a child, it
        would leave an empty item, exported to Markdown as ``1. `` followed by
        the text on its own line. In an item that starts with a formula, the text
        goes on the line of the item (see ``_add_formula``) until a blank line.
        Text added to a list item is split at blank lines, which would otherwise
        end the list in a Markdown export.
        """
        # A footnote, or other text that is not body text, is attached to the
        # item and does not become its text.
        if not isinstance(parent, ListItem) or label not in _ITEM_TEXT_LABELS:
            doc.add_text(
                parent=parent, label=label, text=text.strip(), formatting=formatting
            )
            return

        for i, paragraph in enumerate(_BLANK_LINES_PATTERN.split(text.rstrip())):
            if i:
                self._end_item_line(parent)
            line = self._open_item_line(doc, parent)
            if line is not None:
                # The runs of an inline group are joined without a separator,
                # so text that continues the line keeps one leading space.
                stripped = paragraph.strip()
                if stripped and paragraph[0].isspace():
                    stripped = f" {stripped}"
                if stripped:
                    doc.add_text(
                        parent=line, label=label, text=stripped, formatting=formatting
                    )
                continue
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            if self._is_empty_list_item(doc, parent):
                parent.text = paragraph
                parent.orig = paragraph
            else:
                doc.add_text(
                    parent=parent, label=label, text=paragraph, formatting=formatting
                )

    def _open_inline_group(
        self,
        doc: DoclingDocument,
        parent: NodeItem | None,
        label: DocItemLabel,
        formatting: Formatting | None,
    ) -> tuple[InlineGroup, bool]:
        """The inline group for a paragraph with inline math under ``parent``.

        In a list item, the paragraph goes on the line of the item: the open line,
        or a new one if the item is still empty. As a paragraph child of an empty
        item, it would be exported to Markdown as ``1. `` followed by the text on
        its own line. Elsewhere the group is in a new text item. The second value
        is whether the group continues an open line.
        """
        if isinstance(parent, ListItem) and label in _ITEM_TEXT_LABELS:
            line = self._open_item_line(doc, parent)
            if line is not None:
                return line, True
            if self._is_empty_list_item(doc, parent):
                return self._start_item_line(doc, parent), False
        paragraph = doc.add_text(
            parent=parent, label=label, text="", formatting=formatting
        )
        return doc.add_inline_group(parent=paragraph), False

    def _start_item_line(self, doc: DoclingDocument, item: ListItem) -> InlineGroup:
        """Open the line of the empty list item ``item``."""
        line = doc.add_inline_group(parent=item)
        # The line comes before the footnotes attached to it; the Markdown
        # export only puts a first inline group on the line of the item.
        item.children.insert(0, item.children.pop())
        self._list_item_lines[item.self_ref] = line
        return line

    def _add_formula(
        self, doc: DoclingDocument, parent: NodeItem | None, text: str
    ) -> None:
        """Add a display formula under ``parent``.

        A formula at the start of a list item, before any text, opens the line of
        the item: an inline group that also takes the text that follows, up to a
        blank line, like an equation in a paragraph of a Word list item. As a
        block child of an item without text, it would be exported to Markdown as
        ``1. `` followed by the formula on its own line, which a CommonMark parser
        reads as an empty item.
        """
        if isinstance(parent, ListItem):
            line = self._open_item_line(doc, parent)
            if line is None and self._is_empty_list_item(doc, parent):
                line = self._start_item_line(doc, parent)
            if line is not None:
                parent = line
        doc.add_text(parent=parent, label=DocItemLabel.FORMULA, text=text)

    @staticmethod
    def _is_empty_list_item(doc: DoclingDocument, item: ListItem) -> bool:
        """Whether ``item`` has no text and no children other than footnotes."""
        return not item.text and all(
            # A footnote is attached to the text, so it does not come before it.
            child.resolve(doc).label == DocItemLabel.FOOTNOTE
            for child in item.children
        )

    def _open_item_line(
        self, doc: DoclingDocument, item: ListItem
    ) -> InlineGroup | None:
        """The line of ``item``, if content can still be added to it.

        The line ends at a blank line, or when other content, such as a nested
        list, is added to the item after it.
        """
        line = self._list_item_lines.get(item.self_ref)
        if line is None:
            return None
        last_ref = next(
            (
                ref
                for ref in reversed(item.children)
                if ref.resolve(doc).label != DocItemLabel.FOOTNOTE
            ),
            None,
        )
        if last_ref is not None and last_ref.cref == line.self_ref:
            return line
        self._end_item_line(item)
        return None

    def _end_item_line(self, item: NodeItem | None) -> None:
        if isinstance(item, ListItem):
            self._list_item_lines.pop(item.self_ref, None)

    @staticmethod
    def _specials_to_text(node: LatexSpecialsNode) -> str:
        """Return the text of a tie or ligature such as ``~``, ``--`` or ``````.

        A tie is a space, as in the metadata handler; the others become the
        characters they typeset: en and em dashes, curly quotes, inverted ! and ?.
        ``&`` separates table cells, which the table parser handles, so it gives
        no text.
        """
        if node.specials_chars == "&":
            return ""
        if node.specials_chars == "~":
            return " "
        return LatexNodes2Text().nodelist_to_text([node])

    def _char_macro_to_text(self, node: LatexMacroNode) -> str | None:
        """Return the text of an accent, letter, symbol, separator or siunitx macro.

        ``\\'e`` gives ``é``, ``\\~n`` gives ``ñ``, ``\\ss`` gives ``ß``,
        ``\\S`` gives ``§``, ``\\ding{51}`` gives ``✓`` and
        ``\\qty{5}{\\gram}`` gives ``5 g``.
        ``None`` means the node is not one of these: another macro, or a name
        the document redefines.
        """
        name = node.macroname
        if name in self._custom_macros:
            return None
        if name in SIUNITX_MACROS:
            return self._quantity_text(node)
        if name == "ding":
            code = self._nodes_to_text(node.nodeargd.argnlist).strip()
            return DINGBATS.get(code, code)
        if name in MACROS_PARAGRAPH_BREAK:
            return "\n\n"
        if name in MACROS_WORD_SEPARATOR:
            return " "
        if name in MACROS_ACCENTS:
            args = node.nodeargd.argnlist if node.nodeargd else []
            arg = next((a for a in args if a is not None), None)
            if self._uses_custom_macro(arg):
                text = self._accent_custom_macro_arg(name, arg)
            else:
                text = LatexNodes2Text().nodelist_to_text([node])
        elif name in MACROS_LETTERS:
            text = LatexNodes2Text().nodelist_to_text([node])
        elif name in MACROS_TEXT_SYMBOLS:
            text = MACROS_TEXT_SYMBOLS[name]
        else:
            return None
        # \~{} and \^{} are the usual way to typeset a literal ~ or ^, which
        # latex2text renders as an empty string.
        if not text and name in ("~", "^"):
            return name
        return text

    def _numrange_nodes(
        self, node: LatexMacroNode, siblings: list, start: int
    ) -> tuple[list, int] | None:
        r"""Read \numrange[options]{low}{high} after checking source definitions.

        Registering two arguments globally would swallow the next group when
        a nested macro or input file uses a one-argument definition instead.
        """
        if (
            node.macroname not in self._numrange_names
            or "numrange" in self._custom_macros
        ):
            return None
        index = start
        options = self._parse_optional_call(siblings, start)
        if options is not None:
            _, end, rest = options
            if rest.strip():
                return None
            index = end + 1

        groups = []
        while index < len(siblings):
            arg = siblings[index]
            index += 1
            if isinstance(arg, LatexCommentNode) or (
                isinstance(arg, LatexCharsNode) and not arg.chars.strip()
            ):
                continue
            if not isinstance(arg, LatexGroupNode) or not arg.nodelist:
                return None
            # A tolerant parse may end the group at its last child, without a "}".
            last = arg.nodelist[-1]
            if last.pos + last.len >= arg.pos + arg.len:
                return None
            if not self._is_text_only_group(arg):
                return None
            groups.append(arg)
            if len(groups) == 2:
                break
        if len(groups) != 2:
            return None

        low, high = (self._numrange_endpoint(group) for group in groups)
        if low is None or high is None:
            return None
        return [low, LatexCharsNode(chars=" to "), high], index - start

    def _numrange_endpoint(
        self, group: LatexGroupNode
    ) -> LatexGroupNode | LatexCharsNode | None:
        source = group.latex_verbatim()
        # Leave nested ranges and references to the ordinary text handlers.
        for name in re.findall(r"\\([A-Za-z@]+)", source):
            if (
                name in self._numrange_names
                or name in MACROS_CITATION
                or name in MACROS_PARAGRAPH_BREAK
                or name in ("url", "href", "index", "linebreak")
            ):
                return None
        # Reading an optional macro argument can modify its character nodes.
        # Parse it separately so a failed match leaves the original intact.
        if self._custom_macro_opt_defaults and "[" in source:
            value = self._parse_latex_fragment_to_text(source)
        else:
            value = self._nodes_to_text([group])
        if not any(c.isdigit() for c in value):
            return None
        # Keep inline formulas as formula items in the document.
        if self._contains_math(group.nodelist):
            return group
        return LatexCharsNode(chars=value)

    def _quantity_text(self, node: LatexMacroNode) -> str:
        """Return the numbers and unit of a siunitx macro.

        ``\\SI{5}{\\milli\\gram}`` gives ``5 mg`` and
        ``\\SIrange{1}{2}{\\metre}`` gives ``1 m to 2 m``.
        ``\\SIlist{1;2;3}{\\metre}`` gives ``1 m, 2 m and 3 m``.
        """
        if not node.nodeargd or not node.nodeargd.argnlist:
            return ""
        options, *braced_args = node.nodeargd.argnlist
        if len(braced_args) < SIUNITX_MACROS[node.macroname]:
            return self._nodes_to_text(braced_args)

        *number_args, unit_arg = braced_args
        numbers = [self._nodes_to_text([arg]) for arg in number_args]
        # In the older units package, \unit[5]{kg} holds the number in brackets.
        # A siunitx option starts with a letter, as in [per-mode=symbol].
        if node.macroname == "unit" and options is not None:
            option_text = self._nodes_to_text(options.nodelist)
            if not option_text[:1].isalpha():
                numbers.append(option_text)

        unit_source = unit_arg.latex_verbatim()
        if "$" in unit_source:
            unit = self._nodes_to_text([unit_arg])
        else:
            unit = unit_to_text(self._expand_macros(unit_source), self._declared_units)

        if not numbers:
            return unit
        is_list = node.macroname in SIUNITX_LIST_MACROS
        if is_list:
            numbers = numbers[0].split(";")
        quantities = [f"{number.strip()} {unit}".strip() for number in numbers]
        if is_list and len(quantities) > 1:
            return ", ".join(quantities[:-1]) + " and " + quantities[-1]
        return " to ".join(quantities)

    def _accent_custom_macro_arg(self, name: str, arg) -> str:
        """Apply accent ``name`` to an argument that uses document macros.

        latex2text does not know the document's macros and would drop them,
        so expand them first, one level at a time to follow chains such as
        ``\\newcommand{\\vowel}{\\letter}``: ``\\'{\\vowel}`` -> ``\\'{\\letter}``
        -> ``\\'{e}``. An argument that never resolves, e.g. a macro defined
        in terms of itself, is kept without the accent.
        """
        nodes = [arg]
        text = ""
        for _ in range(10):
            text = self._nodes_to_text(nodes)
            walker = LatexWalker(
                text, tolerant_parsing=True, latex_context=LATEX_CONTEXT_DB
            )
            nodes, _, _ = walker.get_latex_nodes()
            if not any(self._uses_custom_macro(n) for n in nodes):
                base = "".join(n.latex_verbatim() for n in nodes)
                return LatexNodes2Text().latex_to_text(f"\\{name}{{{base}}}")
        return text

    def _uses_custom_macro(self, node) -> bool:
        """Whether ``node`` or anything nested in it is a document macro."""
        if isinstance(node, LatexMacroNode):
            if node.macroname in self._custom_macros:
                return True
            args = node.nodeargd.argnlist if node.nodeargd else []
            return any(self._uses_custom_macro(a) for a in args if a is not None)
        if isinstance(node, LatexGroupNode):
            return any(self._uses_custom_macro(n) for n in node.nodelist or [])
        return False

    def _process_chars_node(
        self,
        node: LatexCharsNode,
        doc: DoclingDocument,
        parent: NodeItem | None,
        formatting: Formatting | None,
        text_label: DocItemLabel | None,
        text_buffer: list[str | InlineFormula],
        flush_fn: Callable[[], None],
    ):
        text = node.chars

        if "\n\n" in text:
            parts = text.split("\n\n")

            text_buffer.append(parts[0])

            flush_fn()
            self._end_item_line(parent)

            for part in parts[1:-1]:
                part_stripped = part.strip()
                if part_stripped:
                    self._add_text(
                        doc,
                        parent,
                        text_label or DocItemLabel.PARAGRAPH,
                        part_stripped,
                        formatting,
                    )

            text_buffer.append(parts[-1])
        else:
            text_buffer.append(text)

    def _process_group_node(
        self,
        node: LatexGroupNode,
        doc: DoclingDocument,
        parent: NodeItem | None,
        formatting: Formatting | None,
        text_label: DocItemLabel | None,
        text_buffer: list[str | InlineFormula],
        flush_fn: Callable[[], None],
    ):
        if (
            node.nodelist
            and self._is_text_only_group(node)
            and self._contains_math(node.nodelist)
        ):
            self._append_inline_nodes(
                node.nodelist,
                doc,
                parent,
                formatting,
                text_label,
                text_buffer,
                flush_fn,
            )
        elif node.nodelist and self._is_text_only_group(node):
            group_text = self._nodes_to_text(node.nodelist)
            if group_text:
                text_buffer.append(group_text)
        elif node.nodelist:
            flush_fn()
            self._process_nodes(node.nodelist, doc, parent, formatting, text_label)

    def _contains_math(self, nodes: list) -> bool:
        for node in nodes:
            if isinstance(node, LatexMathNode):
                return True
            if isinstance(node, LatexEnvironmentNode) and node.envname == "math":
                return True
            if isinstance(node, LatexMacroNode):
                if node.macroname == "ensuremath":
                    return True
                if node.macroname in self._custom_macros:
                    expansion = self._custom_macros[node.macroname]
                    if r"\ensuremath" in expansion or "$" in expansion:
                        return True
            for children in iter_child_nodelists(node):
                if self._contains_math(children):
                    return True
        return False

    def _append_inline_nodes(
        self,
        nodes: list,
        doc: DoclingDocument,
        parent: NodeItem | None,
        formatting: Formatting | None,
        text_label: DocItemLabel | None,
        text_buffer: list[str | InlineFormula],
        flush_fn: Callable[[], None],
    ) -> None:
        index = 0
        while index < len(nodes):
            node = nodes[index]
            consumed = 0
            if isinstance(node, LatexCharsNode):
                self._process_chars_node(
                    node, doc, parent, formatting, text_label, text_buffer, flush_fn
                )
            elif isinstance(node, LatexMathNode):
                self._process_math_node(node, doc, parent, text_buffer, flush_fn)
            elif isinstance(node, LatexSpecialsNode):
                if text := self._specials_to_text(node):
                    text_buffer.append(text)
            elif isinstance(node, LatexEnvironmentNode) and node.envname == "math":
                math_text = self._clean_math(node.latex_verbatim(), node.envname)
                if math_text:
                    text_buffer.append(InlineFormula(math_text))
            elif isinstance(node, LatexGroupNode):
                self._append_inline_nodes(
                    node.nodelist or [],
                    doc,
                    parent,
                    formatting,
                    text_label,
                    text_buffer,
                    flush_fn,
                )
            elif isinstance(node, LatexMacroNode):
                inline_args, consumed = self._inline_macro_nodes(node, nodes, index + 1)
                if inline_args is not None:
                    self._append_inline_nodes(
                        inline_args,
                        doc,
                        parent,
                        formatting,
                        text_label,
                        text_buffer,
                        flush_fn,
                    )
                else:
                    consumed = self._process_macro_node_inline(
                        node,
                        doc,
                        parent,
                        formatting,
                        text_label,
                        text_buffer,
                        flush_fn,
                        nodes,
                        index + 1,
                    )
            index += 1 + consumed

    def _inline_macro_nodes(
        self, node: LatexMacroNode, siblings: list, start: int
    ) -> tuple[list | None, int]:
        if result := self._numrange_nodes(node, siblings, start):
            return result
        return self._inline_math_argument_nodes(node), 0

    def _inline_math_argument_nodes(self, node: LatexMacroNode) -> list | None:
        if node.macroname not in (
            MACROS_TEXT_FORMATTING | MACROS_TEXT_STYLE | MACROS_COLOR_INLINE
        ):
            return None
        if not node.nodeargd or not node.nodeargd.argnlist:
            return None
        argument = node.nodeargd.argnlist[-1]
        if not isinstance(argument, LatexGroupNode) or not argument.nodelist:
            return None
        if self._contains_math(argument.nodelist):
            return argument.nodelist
        return None

    def _extract_verbatim_content(self, latex_str: str, env_name: str) -> str:
        name = re.escape(env_name)
        # minted takes the code's language as a mandatory {argument}.
        language = _BRACED_GROUP if env_name == "minted" else ""
        pattern = (
            rf"\\begin\{{{name}\}}(?:{_OPTIONAL_ARGUMENT})?{language}"
            rf"(.*?)\\end\{{{name}\}}"
        )
        match = re.search(pattern, latex_str, re.DOTALL)
        if match:
            return re.sub(r"\A(?:[ \t]*\r?\n)+", "", match.group(1)).rstrip()
        return latex_str

    @staticmethod
    def _code_environment_language(latex_str: str, env_name: str) -> str | None:
        """Return the language that a code environment declares, if any.

        minted names it in its mandatory argument. lstlisting names it in the
        ``language`` key of its optional argument, with an optional dialect, as
        in ``language={[Sharp]C}``.
        """
        name = re.escape(env_name)
        match = re.search(
            rf"\\begin\{{{name}\}}(?P<options>{_OPTIONAL_ARGUMENT})?"
            rf"(?P<language>{_BRACED_GROUP})?",
            latex_str,
        )
        if match is None:
            return None
        if env_name == "minted":
            language = match.group("language")
            return language[1:-1].strip() if language else None
        if env_name != "lstlisting" or not match.group("options"):
            return None

        # Split the key=value list at the commas outside braces.
        options = match.group("options")[1:-1]
        value: str | None = None
        depth = 0
        start = 0
        for index, char in enumerate(options + ","):
            if char == "{":
                depth += 1
            elif char == "}":
                depth = max(depth - 1, 0)
            elif char == "," and depth == 0:
                key, sep, item = options[start:index].partition("=")
                if sep and key.strip() == "language":
                    value = item.strip()
                start = index + 1
        if value is None:
            return None
        if value.startswith("{") and value.endswith("}"):
            value = value[1:-1].strip()
        dialect = re.fullmatch(r"\[([^\]]*)\](.*)", value, re.DOTALL)
        if dialect is None:
            return value
        base = dialect.group(2).strip()
        return _LISTINGS_DIALECT_LANGUAGES.get(
            (dialect.group(1).strip().lower(), base.lower()), base
        )

    def _item_term(self, node: LatexMacroNode) -> str:
        """Return the text of the ``\\item[...]`` term, or ``""`` if it has none."""
        if node.nodeargd and node.nodeargd.argnlist:
            arg = node.nodeargd.argnlist[0]
            if isinstance(arg, LatexGroupNode):
                term = self._nodes_to_text(arg.nodelist).strip()
                # \item[--] and \item[---] set a dash bullet, not a term.
                return "" if term in ("\N{EN DASH}", "\N{EM DASH}") else term
        return ""

    def _macro_node_to_text(
        self, node: LatexMacroNode, siblings: list, next_index: int
    ) -> tuple:
        """Return ``(text, consumed_following)`` for a single macro node.

        ``siblings[next_index:]`` are the nodes after ``node``. A custom macro reads
        its arguments from them without a copy of the list.
        """
        if result := self._numrange_nodes(node, siblings, next_index):
            nodes, consumed = result
            return self._nodes_to_text(nodes), consumed
        consumed = 0
        char_text = self._char_macro_to_text(node)
        if char_text is not None:
            return (char_text, consumed)
        if node.macroname in (MACROS_TEXT_FORMATTING | MACROS_TEXT_STYLE):
            text = self._extract_macro_arg(node)
            return (text or "", consumed)
        if node.macroname in MACROS_COLOR_INLINE:
            if node.nodeargd and node.nodeargd.argnlist:
                text_arg = node.nodeargd.argnlist[-1]
                if isinstance(text_arg, LatexGroupNode):
                    return (self._nodes_to_text(text_arg.nodelist), consumed)
            return ("", consumed)
        if node.macroname in MACROS_CITATION_VARIANTS:
            label = self._extract_macro_arg(node)
            return (f"[{label}]" if label else "", consumed)
        if node.macroname in MACROS_CITATION:
            return (node.latex_verbatim(), consumed)
        if node.macroname == "href":
            return (self._href_link_text(node), consumed)
        if node.macroname in MACROS_GLOSSARY_FIELDS:
            return (self._glossary_macro_to_text(node) or "", consumed)
        if node.macroname == "\\":
            return ("\n", consumed)
        if node.macroname in ["~"]:
            return (" ", consumed)
        if node.macroname == "item":
            term = self._item_term(node)
            return (f"{term}: " if term else "", consumed)
        if node.macroname in MACROS_ESCAPED:
            return (node.macroname, consumed)
        if node.macroname in self._custom_macros:
            expansion, consumed = self._expand_custom_macro_invocation(
                node, siblings, next_index
            )
            return (
                self._parse_custom_macro_expansion(node.macroname, expansion),
                consumed,
            )
        if node.macroname in MACROS_SPACING or node.macroname in MACROS_IGNORED:
            return ("", consumed)
        arg_parts = []
        if node.nodeargd and node.nodeargd.argnlist:
            for arg in node.nodeargd.argnlist:
                if arg is not None:
                    if isinstance(arg, LatexGroupNode):
                        text = self._nodes_to_text(arg.nodelist)
                        if text:
                            arg_parts.append(text)
                    else:
                        # A characters argument (\verb's content) is kept as is: its own
                        # braces and spaces are part of the text.
                        text = (
                            arg.chars
                            if isinstance(arg, LatexCharsNode)
                            else arg.latex_verbatim().strip("{} ")
                        )
                        if text:
                            arg_parts.append(text)
        return (" ".join(arg_parts), consumed)

    def _nodes_to_text(self, nodes) -> str:
        text_parts = []

        idx = 0
        while idx < len(nodes):
            node = nodes[idx]
            consumed_following = 0
            if isinstance(node, LatexCharsNode):
                text_parts.append(node.chars)
            elif isinstance(node, LatexGroupNode):
                text_parts.append(self._nodes_to_text(node.nodelist))
            elif isinstance(node, LatexMacroNode):
                text, consumed_following = self._macro_node_to_text(
                    node, nodes, idx + 1
                )
                if text:
                    text_parts.append(text)
            elif isinstance(node, LatexSpecialsNode):
                text_parts.append(self._specials_to_text(node))
            elif isinstance(node, LatexMathNode):
                text_parts.append(self._expand_macros(node.latex_verbatim()))
            elif isinstance(node, LatexEnvironmentNode):
                if node.envname in ["equation", "align", "gather"]:
                    text_parts.append(node.latex_verbatim())
                elif isinstance(node.nodeargd, ParsedVerbatimArgs):
                    code = self._extract_verbatim_content(
                        node.latex_verbatim(), node.envname
                    )
                    text_parts.append(f"\n{code}\n")
                else:
                    text_parts.append(self._nodes_to_text(node.nodelist))
            idx += 1 + consumed_following

        result = "".join(text_parts)
        result = re.sub(r" +", " ", result)
        result = re.sub(r"\n\n+", "\n\n", result)
        return result.strip()

    def _is_text_only_group(self, node: LatexGroupNode) -> bool:
        if not node.nodelist:
            return True

        for n in node.nodelist:
            if isinstance(n, LatexEnvironmentNode):
                return False
            elif isinstance(n, LatexMacroNode):
                if n.macroname in MACROS_STRUCTURAL:
                    return False
            elif isinstance(n, LatexGroupNode):
                if not self._is_text_only_group(n):
                    return False

        return True
