# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Optional, cast

from docling_core.types.doc import CodeLanguageLabel
from docling_core.types.doc.document import (
    CodeMetaField,
    DocItemLabel,
    DoclingDocument,
    FloatingItem,
    Formatting,
    GroupLabel,
    ListItem,
    NodeItem,
    PictureMeta,
)

from docling.backend.latex.constants import (
    ENV_CAPTION_SCOPE,
    ENV_LIST,
    ENV_MATH,
    ENV_QUOTE,
    ENV_THEOREM,
)
from docling.backend.latex.utils.text import iter_child_nodelists
from docling.backend.utils.captions import CaptionOwnerKind
from docling.utils.code_language import detect_code_language

if TYPE_CHECKING:
    from concurrent.futures import Future, ThreadPoolExecutor
    from typing import Any

    from docling.backend.latex.engines.tectonic import TectonicEngine
    from docling.datamodel.backend_options import (
        BaseBackendOptions,
        LatexBackendOptions,
    )

try:  # pragma: no cover - import-time guard
    from pylatexenc.latexwalker import (
        LatexCharsNode,
        LatexEnvironmentNode,
        LatexGroupNode,
        LatexMacroNode,
    )
except ImportError:
    pass  # guarded by LatexDocumentBackend.__init__

_log = logging.getLogger(__name__)
_TIKZ_END_PATTERN = re.compile(r"\\end\s*\{\s*tikzpicture\s*\}")
# The counter of each enumerate level; LaTeX allows four levels.
_ENUMERATE_COUNTERS = ("enumi", "enumii", "enumiii", "enumiv")


def _split_options(options: str) -> list[str]:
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


def _parse_int(text: str) -> int | None:
    """Return ``text`` as an integer, or None if it is not a plain integer."""
    text = text.strip().strip("{}").strip()
    return int(text) if re.fullmatch(r"[+-]?\d+", text) else None


class EnvironmentHandlerMixin:
    if TYPE_CHECKING:
        options: BaseBackendOptions
        latex_preamble: str
        _source_dir: Path | None
        _tectonic_engine: TectonicEngine | None
        _tikz_executor: ThreadPoolExecutor | None
        _tikz_futures: list[Future[Any]]
        _tikz_untrusted_warned: bool
        _suppress_image_path_caption: bool
        _caption_scopes: list[CaptionOwnerKind]
        _input_stack: set[str]
        _enumerate_depth: int
        _enumerate_resume_value: int

        def _read_input(self, node: Any) -> tuple[str, list] | None: ...
        def _process_nodes(
            self,
            nodes: Any,
            doc: Any,
            parent: Any = ...,
            formatting: Any = ...,
            text_label: Any = ...,
        ) -> None: ...
        def _clean_math(self, latex_str: str, env_name: str) -> str: ...
        def _parse_table(self, node: Any) -> Any: ...
        def _add_rich_table_cells(self, parsed: Any, doc: Any, table: Any) -> None: ...
        def _extract_verbatim_content(self, latex_str: str, env_name: str) -> str: ...
        def _code_environment_language(
            self, latex_str: str, env_name: str
        ) -> str | None: ...
        def _extract_macro_arg(self, node: Any) -> str: ...
        def _add_formula(self, doc: Any, parent: Any, text: str) -> None: ...
        def _nodes_to_text(self, nodes: Any) -> str: ...
        def _item_term(self, node: Any) -> str: ...
        def _add_caption(
            self, node: Any, doc: Any, parent: Any, formatting: Any = ...
        ) -> None: ...

    def _find_document_env(self, nodes, depth: int = 0):
        if nodes is None or depth > 10:
            return None
        for node in nodes:
            if isinstance(node, LatexEnvironmentNode) and node.envname == "document":
                return node
            for child_nodes in iter_child_nodelists(node):
                result = self._find_document_env(child_nodes, depth + 1)
                if result:
                    return result
        return None

    def _process_environment(
        self,
        node: LatexEnvironmentNode,
        doc: DoclingDocument,
        parent: NodeItem | None = None,
        formatting: Formatting | None = None,
        text_label: DocItemLabel | None = None,
    ):
        if node.envname == "document":
            self._process_nodes(node.nodelist, doc, parent, formatting, text_label)

        elif node.envname == "abstract":
            doc.add_heading(parent=parent, text="Abstract", level=1)
            self._process_nodes(node.nodelist, doc, parent, formatting, text_label)

        elif node.envname.replace("*", "") in ENV_MATH:
            math_text = self._clean_math(node.latex_verbatim(), node.envname)
            self._add_formula(doc, parent, math_text)

        elif node.envname == "math":
            math_text = self._clean_math(node.latex_verbatim(), node.envname)
            self._add_formula(doc, parent, math_text)

        elif node.envname == "subequations":
            self._process_nodes(node.nodelist, doc, parent, formatting, text_label)

        elif node.envname.replace("*", "") in ENV_THEOREM:
            env_title = node.envname.replace("*", "").capitalize()
            doc.add_text(
                parent=parent,
                label=DocItemLabel.TEXT,
                text=f"{env_title}.",
                formatting=Formatting(bold=True),
            )
            self._process_nodes(node.nodelist, doc, parent, formatting, text_label)

        elif node.envname == "proof":
            doc.add_text(
                parent=parent,
                label=DocItemLabel.TEXT,
                text="Proof.",
                formatting=Formatting(italic=True),
            )
            self._process_nodes(node.nodelist, doc, parent, formatting, text_label)
            body_latex = node.latex_verbatim() if node else ""
            if "\\qed" not in body_latex and "\\qedsymbol" not in body_latex:
                doc.add_text(
                    parent=parent,
                    label=DocItemLabel.TEXT,
                    text="\u25fb",
                )

        elif node.envname in ENV_QUOTE:
            self._process_nodes(node.nodelist, doc, parent, formatting, text_label)

        elif node.envname in ENV_LIST:
            self._process_list(node, doc, parent, formatting, text_label)

        elif node.envname in {"tabular", "tabular*", "tabularx", "longtable"}:
            parsed_table = self._parse_table(node)
            if parsed_table:
                table = doc.add_table(parent=parent, data=parsed_table.data)
                self._add_rich_table_cells(parsed_table, doc, table)
                if node.envname == "longtable":
                    caption_start = len(doc.texts)
                    for child in node.nodelist or []:
                        if (
                            isinstance(child, LatexMacroNode)
                            and child.macroname == "caption"
                        ):
                            self._add_caption(child, doc, parent, formatting)
                    table.captions.extend(
                        caption.get_ref()
                        for caption in doc.texts[caption_start:]
                        if caption.label == DocItemLabel.CAPTION
                    )

        elif node.envname in ["figure", "figure*"]:
            self._process_figure(node, doc, parent, formatting, text_label)

        elif node.envname in ENV_CAPTION_SCOPE:
            # As in a figure, a picture gets the caption of the environment,
            # not the placeholder caption with its path.
            starts = (len(doc.pictures), len(doc.tables), len(doc.texts))
            previous_suppression = self._suppress_image_path_caption
            self._suppress_image_path_caption = True
            self._caption_scopes.append(ENV_CAPTION_SCOPE[node.envname])
            try:
                self._process_nodes(node.nodelist, doc, parent, formatting, text_label)
            finally:
                self._suppress_image_path_caption = previous_suppression
                self._caption_scopes.pop()
            self._attach_captions(doc, ENV_CAPTION_SCOPE[node.envname], *starts)

        elif node.envname == "tikzpicture":
            self._process_tikzpicture(node, doc, parent, formatting, text_label)

        elif node.envname in ["verbatim", "lstlisting", "minted"]:
            verbatim = node.latex_verbatim()
            code_text = self._extract_verbatim_content(verbatim, node.envname)
            language = self._code_environment_language(verbatim, node.envname)
            doc.add_code(
                parent=parent,
                text=code_text,
                code_language=(
                    detect_code_language(code_text, hint=language)
                    if language is not None
                    else None
                ),
            )

        elif node.envname == "thebibliography":
            doc.add_heading(parent=parent, text="References", level=1)
            self._process_bibliography(node, doc, parent, formatting)

        elif node.envname in ["filecontents", "filecontents*"]:
            pass

        else:
            self._process_nodes(node.nodelist, doc, parent, formatting, text_label)

    def _process_tikzpicture(
        self,
        node: LatexEnvironmentNode,
        doc: DoclingDocument,
        parent: NodeItem | None = None,
        formatting: Formatting | None = None,
        text_label: DocItemLabel | None = None,
    ):
        tikz_raw = self._extract_tikzpicture_atomic(node)
        if tikz_raw is None:
            _log.warning(
                "tikzpicture extraction failed, using recursive environment fallback"
            )
            self._process_nodes(node.nodelist, doc, parent, formatting, text_label)
            return

        opts = cast("LatexBackendOptions", self.options)
        if opts.tikz_engine == "tectonic" and not opts.tikz_engine_trusted_input:
            self._warn_tikz_untrusted_input()
        elif opts.tikz_engine == "tectonic":
            try:
                from docling.backend.latex.engines.tectonic import TectonicEngine

                if self._tectonic_engine is None:
                    self._tectonic_engine = TectonicEngine(
                        timeout=opts.tikz_engine_timeout,
                        allow_shell_escape=opts.tikz_engine_allow_shell_escape,
                    )

                pic = doc.add_picture(parent=parent)

                def render_task(engine, raw_tikz, picture_item, preamble, source_root):
                    def set_code_fallback():
                        picture_item.meta = PictureMeta(
                            code=CodeMetaField(
                                text=raw_tikz,
                                language=CodeLanguageLabel.TIKZ,
                            )
                        )

                    try:
                        img_ref = engine.render(
                            raw_tikz, preamble=preamble, source_root=source_root
                        )
                        if img_ref:
                            picture_item.image = img_ref
                        else:
                            # Any Tectonic failure should degrade to raw TikZ.
                            set_code_fallback()
                    except Exception as e:
                        _log.warning(f"Async Tectonic rendering failed: {e}")
                        set_code_fallback()

                preamble = self.latex_preamble
                source_root = self._source_dir
                if self._tikz_executor:
                    future = self._tikz_executor.submit(
                        render_task,
                        self._tectonic_engine,
                        tikz_raw,
                        pic,
                        preamble,
                        source_root,
                    )
                    self._tikz_futures.append(future)
                else:
                    render_task(
                        self._tectonic_engine, tikz_raw, pic, preamble, source_root
                    )
                return
            except Exception as e:
                _log.warning(f"Failed to setup Tectonic async task: {e}")

        pic = doc.add_picture(parent=parent)
        pic.meta = PictureMeta(
            code=CodeMetaField(
                text=tikz_raw,
                language=CodeLanguageLabel.TIKZ,
            )
        )

    def _warn_tikz_untrusted_input(self) -> None:
        if self._tikz_untrusted_warned:
            return
        self._tikz_untrusted_warned = True
        _log.warning(
            "TikZ rendering with Tectonic is skipped because the LaTeX input "
            "is not marked as trusted. Tectonic can read and write files "
            "outside the working directory. Set "
            "LatexBackendOptions(tikz_engine_trusted_input=True) only for "
            "trusted input, or run the conversion in an isolated environment."
        )

    def _extract_tikzpicture_atomic(self, node: LatexEnvironmentNode) -> str | None:
        raw = node.latex_verbatim()
        if _TIKZ_END_PATTERN.search(raw) is None:
            return None
        if not self._validate_tikz_nodelist(node.nodelist, 0):
            return None
        return raw

    def _validate_tikz_nodelist(self, nodes, depth: int = 0) -> bool:
        if nodes is None:
            return True
        if depth > 50:
            return False

        for node in nodes:
            if isinstance(node, LatexEnvironmentNode) and node.envname == "tikzpicture":
                nested_raw = node.latex_verbatim()
                if _TIKZ_END_PATTERN.search(nested_raw) is None:
                    return False

            for child_nodes in iter_child_nodelists(node):
                if not self._validate_tikz_nodelist(child_nodes, depth + 1):
                    return False

        return True

    def _process_figure(
        self,
        node: LatexEnvironmentNode,
        doc: DoclingDocument,
        parent: NodeItem | None = None,
        formatting: Formatting | None = None,
        text_label: DocItemLabel | None = None,
    ):
        figure_group = doc.add_group(
            parent=parent, name="figure", label=GroupLabel.SECTION
        )
        starts = (len(doc.pictures), len(doc.tables), len(doc.texts))
        previous_suppression = self._suppress_image_path_caption
        self._suppress_image_path_caption = True
        self._caption_scopes.append("picture")
        try:
            self._process_nodes(
                node.nodelist, doc, figure_group, formatting, text_label
            )
        finally:
            self._suppress_image_path_caption = previous_suppression
            self._caption_scopes.pop()
        self._attach_captions(doc, "picture", *starts)

    @staticmethod
    def _attach_captions(
        doc: DoclingDocument,
        first_kind: CaptionOwnerKind,
        picture_start: int,
        table_start: int,
        caption_start: int,
    ) -> None:
        """Put the new captions of a float in the `captions` of its first item.

        The first picture is the owner in a figure and the first table in a
        table; with no item of that kind, the first item of the other kind is.
        A caption that a nested float (a `subfigure` or a `minipage`) attached
        already stays with its item.
        """
        pictures: list[FloatingItem] = list(doc.pictures[picture_start:])
        tables: list[FloatingItem] = list(doc.tables[table_start:])
        owners = pictures + tables if first_kind == "picture" else tables + pictures
        if not owners:
            return
        attached = {ref.cref for item in owners for ref in item.captions}
        owners[0].captions.extend(
            caption.get_ref()
            for caption in doc.texts[caption_start:]
            if caption.label == DocItemLabel.CAPTION
            and caption.self_ref not in attached
        )

    def _process_list(
        self,
        node: LatexEnvironmentNode,
        doc: DoclingDocument,
        parent: NodeItem | None = None,
        formatting: Formatting | None = None,
        text_label: DocItemLabel | None = None,
    ):
        list_group = doc.add_group(parent=parent, name="list", label=GroupLabel.LIST)

        leading: list = []
        items: list[list] = []

        if node.nodelist is not None:
            for n in self._splice_list_inputs(node.nodelist):
                if isinstance(n, LatexMacroNode) and n.macroname == "item":
                    items.append([n] if n.nodeargd and n.nodeargd.argnlist else [])
                elif items:
                    items[-1].append(n)
                else:
                    leading.append(n)

        enumerated = node.envname == "enumerate"
        # In these lists, \item[...] sets the marker; in a description it is a term.
        term_is_marker = node.envname in ("itemize", "enumerate")

        # Whitespace, comments and macros such as ``\setlength`` before the
        # first ``\item`` add nothing; stray text there becomes a list item.
        self._process_nodes(
            leading, doc, list_group, formatting, text_label=DocItemLabel.LIST_ITEM
        )
        for child in list_group.children:
            stray = child.resolve(doc)
            if isinstance(stray, ListItem):
                stray.enumerated = enumerated
        stray_count = len(list_group.children)

        # Every ``\item`` adds a list item, even an empty one, so that the
        # numbering matches the document.
        depth = self._enumerate_depth
        if enumerated:
            self._enumerate_depth += 1
        try:
            for item_nodes in items:
                self._process_list_item(
                    item_nodes,
                    doc,
                    list_group,
                    formatting,
                    enumerated=enumerated,
                    term_is_marker=term_is_marker,
                )
        finally:
            if enumerated:
                self._enumerate_depth = depth

        if enumerated:
            self._number_enumerate_items(
                node, doc, list_group, stray_count, leading, items, depth
            )

    def _number_enumerate_items(
        self,
        node: LatexEnvironmentNode,
        doc: DoclingDocument,
        list_group: NodeItem,
        stray_count: int,
        leading: list,
        items: list[list],
        depth: int,
    ) -> None:
        """Give the items of an ``enumerate`` the numbers that LaTeX prints.

        The counter starts at 1, at the ``start`` of enumitem, or after the
        last item of the previous ``enumerate`` with enumitem's ``resume``.
        A ``\\setcounter`` of the counter of the list level (``enumi`` to
        ``enumiv``) sets it before the next ``\\item``.

        docling-core numbers an item without a marker by its position in the
        list group. The items only get a marker when the numbers differ from
        that, so a list that counts from 1 keeps the default labels of its
        level, such as ``(a)`` in a nested list.
        """
        counter = (
            _ENUMERATE_COUNTERS[depth] if depth < len(_ENUMERATE_COUNTERS) else None
        )
        value = self._enumerate_start(node) - 1
        value = self._apply_setcounter(leading, counter, value)
        # Stray text before the first ``\item`` takes the first numbers.
        numbers: list[int | None] = list(range(value + 1, value + stray_count + 1))
        value += stray_count
        for item_nodes in items:
            if self._item_marker(item_nodes):
                # \item[...] prints its own marker and does not step the counter.
                numbers.append(None)
            else:
                value += 1
                numbers.append(value)
            value = self._apply_setcounter(item_nodes, counter, value)
        self._enumerate_resume_value = value

        if numbers == list(range(1, len(numbers) + 1)):
            return
        for ref, number in zip(list_group.children, numbers, strict=False):
            item = ref.resolve(doc)
            if number is not None and isinstance(item, ListItem):
                item.marker = f"{number}."

    def _item_marker(self, item_nodes: list) -> str:
        """Return the marker that ``\\item[...]`` sets, or "" for a plain item."""
        if (
            item_nodes
            and isinstance(item_nodes[0], LatexMacroNode)
            and item_nodes[0].macroname == "item"
        ):
            return self._item_term(item_nodes[0])
        return ""

    def _enumerate_start(self, node: LatexEnvironmentNode) -> int:
        """Return the first number of an ``enumerate`` from its enumitem options."""
        start = 1
        if not (node.nodeargd and node.nodeargd.argnlist):
            return start
        options = node.nodeargd.argnlist[0]
        if not isinstance(options, LatexGroupNode):
            return start
        verbatim = options.latex_verbatim()
        for option in _split_options(verbatim[1:-1]):
            key, sep, value = option.partition("=")
            key = key.strip()
            if key in ("resume", "resume*") and not sep:
                start = self._enumerate_resume_value + 1
            elif key == "start" and sep:
                number = _parse_int(value)
                if number is not None:
                    start = number
        return start

    @staticmethod
    def _apply_setcounter(nodes: list, counter: str | None, value: int) -> int:
        """Return the counter value after the ``\\setcounter`` of ``counter`` in ``nodes``."""
        if counter is None:
            return value
        for n in nodes:
            if not (
                isinstance(n, LatexMacroNode)
                and n.macroname == "setcounter"
                and n.nodeargd
            ):
                continue
            args = [
                arg.latex_verbatim().strip("{} \t\n") if arg is not None else ""
                for arg in n.nodeargd.argnlist
            ]
            if len(args) < 2 or args[-2] != counter:
                continue
            number = _parse_int(args[-1])
            if number is not None:
                value = number
        return value

    def _splice_list_inputs(self, nodes) -> list:
        """Replace each ``\\input`` in a list body with the nodes of its file.

        ``\\input`` is plain text inclusion in LaTeX, so an ``\\item`` in the
        file starts a new item of the enclosing list.
        """
        spliced: list = []
        for n in nodes:
            if not (
                isinstance(n, LatexMacroNode) and n.macroname in ("input", "include")
            ):
                spliced.append(n)
                continue
            loaded = self._read_input(n)
            if loaded is None:
                continue
            resolved, sub_nodes = loaded
            self._input_stack.add(resolved)
            try:
                spliced.extend(self._splice_list_inputs(sub_nodes))
            finally:
                self._input_stack.discard(resolved)
        return spliced

    def _process_list_item(
        self,
        item_nodes: list,
        doc: DoclingDocument,
        list_group: NodeItem,
        formatting: Formatting | None = None,
        enumerated: bool = False,
        term_is_marker: bool = False,
    ):
        """Add the content of one ``\\item`` to ``list_group`` as one list item.

        docling-core numbers an item by its position among the children of its
        list group, so every ``\\item`` must add exactly one child. The content
        is added inside the list item, as in the other backends: a paragraph
        break, display math, a link, a quote or a nested list each flush the text
        buffer and would otherwise add further siblings. The leading text becomes
        the text of the list item itself.
        """
        # A ``\newline`` before any content has nothing to break; it would add
        # an empty text item ahead of the text of the list item.
        nodes = []
        content_seen = False
        for n in item_nodes:
            if not content_seen:
                if isinstance(n, LatexMacroNode) and n.macroname == "newline":
                    continue
                content_seen = not (
                    (isinstance(n, LatexMacroNode) and n.macroname == "item")
                    or (isinstance(n, LatexCharsNode) and not n.chars.strip())
                )
            nodes.append(n)

        marker = ""
        if (
            term_is_marker
            and nodes
            and isinstance(nodes[0], LatexMacroNode)
            and nodes[0].macroname == "item"
        ):
            marker = self._item_term(nodes[0])
            if marker:
                nodes = nodes[1:]
        list_item = doc.add_list_item(
            text="",
            enumerated=enumerated,
            marker=marker,
            parent=list_group,
            formatting=formatting,
        )
        self._process_nodes(nodes, doc, list_item, formatting)

    def _process_bibliography(
        self,
        node: LatexEnvironmentNode,
        doc: DoclingDocument,
        parent: NodeItem | None = None,
        formatting: Formatting | None = None,
    ):
        bib_group = doc.add_group(
            parent=parent, name="bibliography", label=GroupLabel.LIST
        )

        items = []
        current_item: list = []
        current_key = ""

        if node.nodelist is not None:
            for n in node.nodelist:
                if isinstance(n, LatexMacroNode) and n.macroname == "bibitem":
                    if current_item:
                        items.append((current_key, current_item))
                    current_item = []
                    current_key = self._extract_macro_arg(n)
                else:
                    current_item.append(n)

        if current_item:
            items.append((current_key, current_item))

        for key, item_nodes in items:
            body = self._nodes_to_text(item_nodes).strip()
            if body:
                doc.add_list_item(
                    parent=bib_group,
                    text=f"[{key}] {body}" if key else body,
                    formatting=formatting,
                )
