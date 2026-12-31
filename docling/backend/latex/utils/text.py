# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from docling_core.types.doc.document import (
    DocItemLabel,
    DoclingDocument,
    Formatting,
    InlineGroup,
    ListItem,
    NodeItem,
    Script,
)
from pydantic import AnyUrl

from docling.backend.latex.constants import (
    MACROS_ACCENTS,
    MACROS_CITATION,
    MACROS_CITATION_VARIANTS,
    MACROS_CODE,
    MACROS_COLOR_INLINE,
    MACROS_ESCAPED,
    MACROS_GLOSSARY_FIELDS,
    MACROS_IGNORED,
    MACROS_LETTERS,
    MACROS_LINK,
    MACROS_PARAGRAPH_BREAK,
    MACROS_SPACING,
    MACROS_STRUCTURAL,
    MACROS_TEXT_FORMATTING,
    MACROS_TEXT_STYLE,
    MACROS_TEXT_SYMBOLS,
    MACROS_WORD_SEPARATOR,
    TEXT_FORMATTING_BY_MACRO,
)
from docling.backend.latex.handlers.math import InlineFormula, InlinePart, InlineRun
from docling.backend.latex.utils.latex_context import LATEX_CONTEXT_DB
from docling.backend.latex.utils.siunitx import (
    SIUNITX_LIST_MACROS,
    SIUNITX_MACROS,
    unit_to_text,
)
from docling.backend.latex.utils.whitespace import collapse_source_layout_whitespace
from docling.backend.utils.hyperlink import parse_hyperlink

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

try:  # pragma: no cover - import-time guard
    from pylatexenc.latex2text import LatexNodes2Text
    from pylatexenc.latexwalker import (
        LatexCharsNode,
        LatexEnvironmentNode,
        LatexGroupNode,
        LatexMacroNode,
        LatexMathNode,
        LatexSpecialsNode,
        LatexWalker,
    )
except ImportError:
    pass  # guarded by LatexDocumentBackend.__init__

# One or more blank lines; splitting stripped text at it gives no empty part.
_BLANK_LINES_PATTERN = re.compile(r"\n\s*\n")

# Labels of body text that can become the text, or go on the line, of a list item.
_ITEM_TEXT_LABELS = frozenset([DocItemLabel.TEXT, DocItemLabel.LIST_ITEM])


def _link_target(target: str | None) -> AnyUrl | Path | None:
    """A link target as the other backends keep it: a URL, or a path such as ``#label``.

    A target that is not a valid URL, such as ``https://[bad``, gives ``None``: the
    text of the link stays, without the target.
    """
    return parse_hyperlink(target) if target else None


def _merge_formatting(
    outer: Formatting | None, inner: Formatting | None
) -> Formatting | None:
    """The formatting of text nested in two formatting macros."""
    if outer is None or inner is None:
        return inner or outer
    return Formatting(
        bold=outer.bold or inner.bold,
        italic=outer.italic or inner.italic,
        underline=outer.underline or inner.underline,
        strikethrough=outer.strikethrough or inner.strikethrough,
        script=inner.script if inner.script != Script.BASELINE else outer.script,
    )


def _merge_runs(parts: list[InlinePart]) -> list[InlineFormula | InlineRun]:
    """The parts as runs, with adjacent runs of the same kind joined."""
    runs: list[InlineFormula | InlineRun] = []
    for part in parts:
        run = InlineRun(part) if isinstance(part, str) else part
        last = runs[-1] if runs else None
        if (
            isinstance(run, InlineRun)
            and isinstance(last, InlineRun)
            and (run.formatting, run.hyperlink, run.code)
            == (last.formatting, last.hyperlink, last.code)
        ):
            runs[-1] = InlineRun(
                last.text + run.text, run.formatting, run.hyperlink, run.code
            )
        else:
            runs.append(run)
    return runs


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


def split_options(options: str) -> list[str]:
    """Split a key=value option list at the commas outside braces."""
    parts: list[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(options + ","):
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(depth - 1, 0)
        elif char == "," and depth == 0:
            parts.append(options[start:index])
            start = index + 1
    return parts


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
        _declared_units: dict[str, str]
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
        hyperlink: AnyUrl | Path | None = None,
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
                parent=parent,
                label=label,
                text=text.strip(),
                formatting=formatting,
                hyperlink=hyperlink,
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
                        parent=line,
                        label=label,
                        text=stripped,
                        formatting=formatting,
                        hyperlink=hyperlink,
                    )
                continue
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            if self._is_empty_list_item(doc, parent):
                parent.text = paragraph
                parent.orig = paragraph
                if formatting is not None:
                    parent.formatting = formatting
                if hyperlink is not None:
                    parent.hyperlink = hyperlink
            else:
                doc.add_text(
                    parent=parent,
                    label=label,
                    text=paragraph,
                    formatting=formatting,
                    hyperlink=hyperlink,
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

        A paragraph of body text is the inline group itself, as in the other
        backends (see AGENTS.md); other text, such as a caption, keeps its label in
        a text item around the group.
        """
        if isinstance(parent, ListItem) and label in _ITEM_TEXT_LABELS:
            line = self._open_item_line(doc, parent)
            if line is not None:
                return line, True
            if self._is_empty_list_item(doc, parent):
                return self._start_item_line(doc, parent), False
        if label in _ITEM_TEXT_LABELS and formatting is None:
            return doc.add_inline_group(parent=parent), False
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
        self,
        doc: DoclingDocument,
        parent: NodeItem | None,
        text: str,
        hyperlink: AnyUrl | Path | None = None,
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
        doc.add_text(
            parent=parent, label=DocItemLabel.FORMULA, text=text, hyperlink=hyperlink
        )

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
        ``\\S`` gives ``§`` and ``\\qty{5}{\\gram}`` gives ``5 g``.
        ``None`` means the node is not one of these: another macro, or a name
        the document redefines.
        """
        name = node.macroname
        if name in self._custom_macros:
            return None
        if name in SIUNITX_MACROS:
            return self._quantity_text(node)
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
        text_buffer: list[InlinePart],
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
                        text_label or DocItemLabel.TEXT,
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
        text_buffer: list[InlinePart],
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
        text_buffer: list[InlinePart],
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
            elif isinstance(node, LatexEnvironmentNode):
                # Another environment in inline content, for example a tabular
                # that stacks the lines of a header cell: keep its text.
                if env_text := self._nodes_to_text([node]):
                    text_buffer.append(env_text)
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
                inline_args = self._inline_math_argument_nodes(node)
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

    def _append_runs(
        self,
        nodes: list,
        doc: DoclingDocument,
        parent: NodeItem | None,
        formatting: Formatting | None,
        text_label: DocItemLabel | None,
        text_buffer: list[InlinePart],
        flush_fn: Callable[[], None],
        *,
        run_formatting: Formatting | None = None,
        hyperlink: str | None = None,
        code: bool = False,
    ) -> None:
        """Append ``nodes`` as runs with this formatting, link or code.

        The nodes keep their own inline formulas, formatting and links, so that
        ``\\textbf{a $x$ \\emph{b}}`` gives a bold run, a formula and a bold italic run.
        """
        inner: list[InlinePart] = []

        def wrap(part: InlinePart) -> InlinePart:
            if isinstance(part, InlineFormula):
                return InlineFormula(part.text, part.hyperlink or hyperlink)
            if isinstance(part, InlineRun):
                return InlineRun(
                    part.text,
                    _merge_formatting(run_formatting, part.formatting),
                    part.hyperlink or hyperlink,
                    part.code or code,
                )
            return InlineRun(part, run_formatting, hyperlink, code)

        def flush_inner() -> None:
            # A paragraph break in the argument: what comes before it goes first.
            text_buffer.extend(wrap(part) for part in inner)
            inner.clear()
            flush_fn()

        self._append_inline_nodes(
            nodes, doc, parent, formatting, text_label, inner, flush_inner
        )
        text_buffer.extend(wrap(part) for part in inner)

    @staticmethod
    def _last_argument_nodes(node: LatexMacroNode) -> list:
        args = node.nodeargd.argnlist if node.nodeargd else []
        argument = args[-1] if args else None
        if isinstance(argument, LatexGroupNode):
            return argument.nodelist or []
        return [argument] if argument is not None else []

    def _append_formatted_runs(
        self,
        node: LatexMacroNode,
        doc: DoclingDocument,
        parent: NodeItem | None,
        formatting: Formatting | None,
        text_label: DocItemLabel | None,
        text_buffer: list[InlinePart],
        flush_fn: Callable[[], None],
    ) -> None:
        """Append the argument of a formatting macro, such as ``\\textbf``, as runs."""
        values = TEXT_FORMATTING_BY_MACRO.get(node.macroname)
        self._append_runs(
            self._last_argument_nodes(node),
            doc,
            parent,
            formatting,
            text_label,
            text_buffer,
            flush_fn,
            run_formatting=Formatting.model_validate(values) if values else None,
            code=node.macroname in MACROS_CODE,
        )

    def _append_link_runs(
        self,
        node: LatexMacroNode,
        doc: DoclingDocument,
        parent: NodeItem | None,
        formatting: Formatting | None,
        text_label: DocItemLabel | None,
        text_buffer: list[InlinePart],
        flush_fn: Callable[[], None],
    ) -> None:
        """Append ``\\href``, ``\\url`` or ``\\hyperref`` as linked runs."""
        args = node.nodeargd.argnlist if node.nodeargd else []
        if node.macroname == "url":
            # Taken verbatim: characters such as _ and # are not markup in a URL.
            url = args[-1].latex_verbatim().strip("{} ") if args and args[-1] else ""
            if url:
                # A URL that is not valid stays as text, without a target.
                valid = _link_target(url) is not None
                text_buffer.append(InlineRun(url, hyperlink=url) if valid else url)
            return
        target = ""
        if node.macroname == "href" and len(args) >= 2 and args[-2] is not None:
            target = args[-2].latex_verbatim().strip("{} ")
        elif node.macroname == "hyperref" and args and args[0] is not None:
            label = args[0].latex_verbatim().strip("[]{} ")
            target = f"#{label}" if label else ""
        if target and _link_target(target) is None:
            # Not a valid URL, such as "https://[bad": keep the text of the link.
            target = ""
        self._append_runs(
            self._last_argument_nodes(node),
            doc,
            parent,
            formatting,
            text_label,
            text_buffer,
            flush_fn,
            hyperlink=target or None,
        )

    def _add_inline_parts(
        self,
        doc: DoclingDocument,
        parent: NodeItem | None,
        parts: list[InlinePart],
        formatting: Formatting | None,
        text_label: DocItemLabel | None,
        heading_level: int | None,
    ) -> None:
        """Add a paragraph, a heading or the text of a list item from its parts.

        Plain text is one text item. One run is one item with its formatting and
        link. Other content is an inline group of runs (see AGENTS.md).
        """
        label = text_label or DocItemLabel.TEXT
        runs = _merge_runs(parts)
        if all(isinstance(run, InlineRun) and run.is_plain for run in runs):
            text = "".join(run.text for run in runs if isinstance(run, InlineRun))
            if not text.strip():
                return
            if heading_level is not None:
                doc.add_heading(
                    parent=parent,
                    text=text.strip(),
                    level=heading_level,
                    formatting=formatting,
                )
            else:
                self._add_text(doc, parent, label, text, formatting)
            return

        shown = [
            run
            for run in runs
            if isinstance(run, InlineFormula) or run.text.strip() or run.is_plain
        ]
        content = [
            run for run in shown if isinstance(run, InlineFormula) or run.text.strip()
        ]
        single = content[0] if len(content) == 1 else None
        if (
            single is not None
            # \texttt is inline code, never a code block: it stays in an inline group.
            and not (isinstance(single, InlineRun) and single.code)
            # Titles, captions, headings and list items own even a single inline formula.
            and not (
                isinstance(single, InlineFormula)
                and (
                    label in (DocItemLabel.TITLE, DocItemLabel.CAPTION)
                    or heading_level is not None
                    or isinstance(parent, ListItem)
                )
            )
        ):
            self._add_one_run(doc, parent, single, formatting, label, heading_level)
            return

        if heading_level is not None:
            heading = doc.add_heading(
                parent=parent, text="", level=heading_level, formatting=formatting
            )
            group: NodeItem = doc.add_inline_group(parent=heading)
            continues_line = False
        else:
            group, continues_line = self._open_inline_group(
                doc, parent, label, formatting
            )
        # Text that continues the line of a list item keeps its leading whitespace:
        # serializers join the runs of an inline group without a separator.
        if shown and isinstance(shown[0], InlineRun) and not continues_line:
            shown[0] = InlineRun(
                shown[0].text.lstrip(),
                shown[0].formatting,
                shown[0].hyperlink,
                shown[0].code,
            )
        if shown and isinstance(shown[-1], InlineRun):
            shown[-1] = InlineRun(
                shown[-1].text.rstrip(),
                shown[-1].formatting,
                shown[-1].hyperlink,
                shown[-1].code,
            )
        for run in shown:
            if isinstance(run, InlineFormula):
                doc.add_formula(
                    parent=group,
                    text=collapse_source_layout_whitespace(run.text).strip(),
                    hyperlink=_link_target(run.hyperlink),
                )
            elif run.text and run.code:
                doc.add_code(
                    parent=group, text=run.text, hyperlink=_link_target(run.hyperlink)
                )
            elif run.text:
                doc.add_text(
                    parent=group,
                    label=DocItemLabel.TEXT,
                    text=run.text,
                    formatting=run.formatting,
                    hyperlink=_link_target(run.hyperlink),
                )

    def _add_one_run(
        self,
        doc: DoclingDocument,
        parent: NodeItem | None,
        run: InlineFormula | InlineRun,
        formatting: Formatting | None,
        label: DocItemLabel,
        heading_level: int | None,
    ) -> None:
        """Add a paragraph, heading or item text that is a single run, as one item.

        The run is a formula, or text with formatting or a link; not code.
        """
        if isinstance(run, InlineFormula):
            self._add_formula(
                doc,
                parent,
                collapse_source_layout_whitespace(run.text).strip(),
                _link_target(run.hyperlink),
            )
            return
        run_formatting = _merge_formatting(formatting, run.formatting)
        hyperlink = _link_target(run.hyperlink)
        if heading_level is not None:
            doc.add_heading(
                parent=parent,
                text=run.text.strip(),
                level=heading_level,
                formatting=run_formatting,
                hyperlink=hyperlink,
            )
        else:
            self._add_text(doc, parent, label, run.text, run_formatting, hyperlink)

    def _contains_runs(self, nodes: list) -> bool:
        """Whether the nodes hold inline math, formatting, code or a link."""
        for node in nodes:
            if isinstance(node, LatexMacroNode) and (
                node.macroname in MACROS_TEXT_FORMATTING
                or node.macroname in MACROS_LINK
            ):
                return True
            if self._contains_math([node]):
                return True
            for children in iter_child_nodelists(node):
                if self._contains_runs(children):
                    return True
        return False

    def _inline_math_argument_nodes(self, node: LatexMacroNode) -> list | None:
        if node.macroname not in (MACROS_TEXT_STYLE | MACROS_COLOR_INLINE):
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
    def _code_environment_options(
        latex_str: str, env_name: str
    ) -> tuple[str | None, str | None]:
        """Return the language and caption declared by a code environment.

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
            return None, None
        if env_name == "minted":
            language = match.group("language")
            return (language[1:-1].strip() if language else None), None
        if env_name != "lstlisting" or not match.group("options"):
            return None, None

        values: dict[str, str] = {}
        for option in split_options(match.group("options")[1:-1]):
            key, sep, item = option.partition("=")
            if sep:
                item = item.strip()
                if item.startswith("{") and item.endswith("}"):
                    item = item[1:-1].strip()
                values[key.strip()] = item
        caption = values.get("caption")
        value = values.get("language")
        if value is None:
            return None, caption
        dialect = re.fullmatch(r"\[([^\]]*)\](.*)", value, re.DOTALL)
        if dialect is None:
            return value, caption
        base = dialect.group(2).strip()
        return _LISTINGS_DIALECT_LANGUAGES.get(
            (dialect.group(1).strip().lower(), base.lower()), base
        ), caption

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
