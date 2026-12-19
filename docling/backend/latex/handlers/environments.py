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
    Formatting,
    GroupLabel,
    ListItem,
    NodeItem,
    PictureMeta,
)

from docling.backend.latex.constants import ENV_LIST, ENV_MATH, ENV_QUOTE, ENV_THEOREM
from docling.backend.latex.utils.text import iter_child_nodelists
from docling.utils.code_language import normalize_code_language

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
        LatexMacroNode,
    )
except ImportError:
    pass  # guarded by LatexDocumentBackend.__init__

_log = logging.getLogger(__name__)
_TIKZ_END_PATTERN = re.compile(r"\\end\s*\{\s*tikzpicture\s*\}")


_LISTING_OPTIONS = re.compile(r"\\begin\{lstlisting\}\s*\[([^\]]*)\]")
_LISTING_LANGUAGE = re.compile(r"language\s*=\s*\{?\s*(?:\[[^\]]*\])?\s*([^,}\]\s]+)")
_MINTED_LANGUAGE = re.compile(r"\\begin\{minted\}\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}")


def _code_language(source: str, env_name: str) -> CodeLanguageLabel:
    """The language of a ``lstlisting`` (``language=`` option) or ``minted`` block."""
    language = ""
    if env_name == "minted":
        if match := _MINTED_LANGUAGE.match(source):
            language = match.group(1)
    elif env_name == "lstlisting" and (options := _LISTING_OPTIONS.match(source)):
        if match := _LISTING_LANGUAGE.search(options.group(1)):
            language = match.group(1)
    return normalize_code_language(language.strip())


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
        _input_stack: set[str]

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
                text=f"**{env_title}.**",
            )
            self._process_nodes(node.nodelist, doc, parent, formatting, text_label)

        elif node.envname == "proof":
            doc.add_text(
                parent=parent,
                label=DocItemLabel.TEXT,
                text="*Proof.*",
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

        elif node.envname in ["table", "table*"]:
            table_start = len(doc.tables)
            caption_start = len(doc.texts)
            self._process_nodes(node.nodelist, doc, parent, formatting, text_label)
            if len(doc.tables) > table_start:
                doc.tables[table_start].captions.extend(
                    caption.get_ref()
                    for caption in doc.texts[caption_start:]
                    if caption.label == DocItemLabel.CAPTION
                )

        elif node.envname in ["figure", "figure*"]:
            self._process_figure(node, doc, parent, formatting, text_label)

        elif node.envname == "tikzpicture":
            self._process_tikzpicture(node, doc, parent, formatting, text_label)

        elif node.envname in ["verbatim", "lstlisting", "minted"]:
            source = node.latex_verbatim()
            code_text = self._extract_verbatim_content(source, node.envname)
            doc.add_code(
                parent=parent,
                text=code_text,
                code_language=_code_language(source, node.envname),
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
        picture_start = len(doc.pictures)
        caption_start = len(doc.texts)
        previous_suppression = self._suppress_image_path_caption
        self._suppress_image_path_caption = True
        try:
            self._process_nodes(
                node.nodelist, doc, figure_group, formatting, text_label
            )
        finally:
            self._suppress_image_path_caption = previous_suppression
        if len(doc.pictures) > picture_start:
            doc.pictures[picture_start].captions.extend(
                caption.get_ref()
                for caption in doc.texts[caption_start:]
                if caption.label == DocItemLabel.CAPTION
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

        # Every ``\item`` adds a list item, even an empty one, so that the
        # numbering matches the document.
        for item_nodes in items:
            self._process_list_item(
                item_nodes,
                doc,
                list_group,
                formatting,
                enumerated=enumerated,
                term_is_marker=term_is_marker,
            )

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
