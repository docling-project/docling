# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import os
import re
import threading
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union, cast

from docling_core.types.doc import ContentLayer, DocItemLabel, DoclingDocument, NodeItem
from docling_core.types.doc.document import Formatting, InlineGroup

from docling.backend.abstract_backend import DeclarativeDocumentBackend
from docling.backend.latex.constants import MACROS_IGNORED
from docling.backend.latex.context import MacroExpansionBudget
from docling.backend.latex.handlers.environments import EnvironmentHandlerMixin
from docling.backend.latex.handlers.macros import (
    MacroHandlerMixin,
    _strip_latex_comments,
)
from docling.backend.latex.handlers.math import InlineFormula, MathHandlerMixin
from docling.backend.latex.handlers.metadata import LatexMetadataHandler
from docling.backend.latex.utils.conditionals import drop_false_branches
from docling.backend.latex.utils.encoding import decode_latex_content
from docling.backend.latex.utils.latex_context import LATEX_CONTEXT_DB
from docling.backend.latex.utils.siunitx import SIUNITX_MACROS, declared_units
from docling.backend.latex.utils.table import TableHelperMixin
from docling.backend.latex.utils.text import TextHelperMixin, iter_child_nodelists
from docling.backend.latex.utils.whitespace import collapse_source_layout_whitespace
from docling.datamodel.backend_options import LatexBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument

_log = logging.getLogger(__name__)

_PYLATEXENC_AVAILABLE: bool = False
_PYLATEXENC_IMPORT_ERROR: ImportError | None = None
try:  # pragma: no cover - import-time guard
    from pylatexenc.latexwalker import (
        LatexCharsNode,
        LatexEnvironmentNode,
        LatexGroupNode,
        LatexMacroNode,
        LatexMathNode,
        LatexSpecialsNode,
        LatexWalker,
    )
    from pylatexenc.macrospec import LatexContextDb, MacroSpec

    _PYLATEXENC_AVAILABLE = True
except ImportError as e:  # pragma: no cover - import-time guard
    _PYLATEXENC_IMPORT_ERROR = e

_INSTALL_HINT = (
    "The 'pylatexenc' package is required to process LaTeX files. "
    "Install it with `pip install 'docling-slim[format-latex]'`."
)

if TYPE_CHECKING:
    import concurrent.futures

    from docling.backend.latex.engines.tectonic import TectonicEngine


class LatexDocumentBackend(
    DeclarativeDocumentBackend,
    MacroHandlerMixin,
    EnvironmentHandlerMixin,
    MathHandlerMixin,
    TextHelperMixin,
    TableHelperMixin,
):
    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: Union[BytesIO, Path],
        options: Optional[LatexBackendOptions] = None,
    ):
        if not _PYLATEXENC_AVAILABLE:
            raise ImportError(_INSTALL_HINT) from _PYLATEXENC_IMPORT_ERROR
        if options is None:
            options = LatexBackendOptions()
        super().__init__(in_doc, path_or_stream, options)
        self.options = LatexBackendOptions.model_validate(self.options)
        # Directory that relative \input, \include and \includegraphics paths
        # resolve against. A stream has none unless source_uri gives it.
        self._source_dir: Path | None = None
        if isinstance(self.path_or_stream, Path):
            self._source_dir = self.path_or_stream.parent
        elif self.options.source_uri is not None:
            self._source_dir = Path(self.options.source_uri).parent
        self.labels: dict[str, bool] = {}
        self._custom_macros: dict[str, str] = {}
        # Macros to replace in the source before it is parsed, over all files.
        self._source_shortcuts: dict[str, str] = {}
        self._custom_macro_num_args: dict[str, int] = {}
        self._custom_macro_opt_defaults: dict[str, str] = {}
        self._active_macro_expansions: set[str] = set()
        self._declared_units: dict[str, str] = {}
        self._glossary_entries: dict[str, dict[str, str]] = {}
        self._metadata_handler = LatexMetadataHandler(self)
        self._masked_macro_spans: list[tuple[int, int]] = []
        self._suppress_image_path_caption = False
        self._input_stack: set[str] = set()
        # Parsed nodes of each input file, by resolved path.
        self._input_nodes: dict[str, list] = {}
        # The line of a list item that starts with a formula, by item reference.
        self._list_item_lines: dict[str, InlineGroup] = {}
        # Nesting level of the enumerate being read, and the number of the last
        # item of the last enumerate, which enumitem's `resume` continues.
        self._enumerate_depth = 0
        self._enumerate_resume_value = 0
        self._tectonic_engine: TectonicEngine | None = None
        self._tikz_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._tikz_futures: list[concurrent.futures.Future] = []
        self._tikz_untrusted_warned = False
        self._expansion_budget = self._new_expansion_budget()
        self.latex_text = drop_false_branches(decode_latex_content(self.path_or_stream))

    def _new_expansion_budget(self) -> MacroExpansionBudget:
        opts = cast(LatexBackendOptions, self.options)
        return MacroExpansionBudget(
            max_chars=opts.max_macro_expansion_chars,
            max_expansions=opts.max_macro_expansions,
            stop_event=threading.Event(),
        )

    def is_valid(self) -> bool:
        text = self.latex_text.strip()
        if not text:
            return False
        return True

    @classmethod
    def supports_pagination(cls) -> bool:
        return False

    @classmethod
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.LATEX}

    def _do_parse_and_process(self, doc: DoclingDocument) -> DoclingDocument:
        import concurrent.futures

        self._declared_units = declared_units(_strip_latex_comments(self.latex_text))
        preprocessed_text = self._preprocess_custom_macros(self.latex_text)

        # Extract preamble: everything before \begin{document}
        preamble_match = re.search(
            r"^(.*?)\\begin\{document\}", preprocessed_text, re.DOTALL
        )
        if preamble_match:
            raw_preamble = preamble_match.group(1)
            # Remove the original \documentclass declaration
            self.latex_preamble = re.sub(
                r"\\documentclass(?:\[[^\]]*\])?\s*\{[^}]*\}", "", raw_preamble
            )
        else:
            self.latex_preamble = ""

        def parse(text: str) -> list:
            walker = LatexWalker(
                text,
                tolerant_parsing=True,
                latex_context=self._parser_context(),
            )
            nodes, _pos, _len = walker.get_latex_nodes()
            return nodes

        try:
            nodes = parse(preprocessed_text)
            self._extract_custom_macros(nodes)
            main_macros = set(self._custom_macros)
            reparse = self._load_input_macros(nodes)
            input_shortcuts = {
                name: target
                for name, target in self._source_shortcuts.items()
                if name not in main_macros
            }
            if input_shortcuts:
                # An input file renames a macro, such as \tbf for \textbf.
                self._source_shortcuts = input_shortcuts
                preprocessed_text = self._preprocess_custom_macros(self.latex_text)
                reparse = True
            if reparse:
                nodes = parse(preprocessed_text)
        except Exception as e:
            _log.warning(f"LaTeX parsing failed: {e}. Using fallback text extraction.")
            doc.add_text(label=DocItemLabel.TEXT, text=self.latex_text)
            return doc

        self._preserve_source_commands(nodes, doc)

        workers = max(1, (os.cpu_count() or 2) - 1)
        self._tikz_executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
        self._tikz_futures = []  # type: ignore

        try:
            self._extract_glossary_entries(nodes)
            self._metadata_handler.process_preamble(nodes, doc)

            doc_node = self._find_document_env(nodes)

            if doc_node:
                self._process_nodes(doc_node.nodelist, doc)
            else:
                self._process_nodes(nodes, doc)

            if self._tikz_futures:
                concurrent.futures.wait(self._tikz_futures)

        except Exception as e:
            _log.error(f"Error processing LaTeX nodes: {e}")
        finally:
            self._tikz_executor.shutdown(wait=False)

        return doc

    def _read_input(self, node) -> tuple[str, list] | None:
        """Parse the file of an ``\\input`` or ``\\include`` macro.

        Returns the resolved path and the parsed nodes, or None when the file is
        missing, outside the source directory, already being read, or too deep.
        The caller adds the path to ``_input_stack`` while it uses the nodes.
        """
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
        if resolved in self._input_nodes:
            return resolved, self._input_nodes[resolved]
        try:
            # The masked spans are positions in the main file, so keep them.
            masked_spans = self._masked_macro_spans
            try:
                content = self._preprocess_custom_macros(
                    drop_false_branches(decode_latex_content(input_path))
                )
            finally:
                self._masked_macro_spans = masked_spans
            sub_walker = LatexWalker(
                content, tolerant_parsing=True, latex_context=self._parser_context()
            )
            sub_nodes, _, _ = sub_walker.get_latex_nodes()
        except Exception as e:
            _log.debug(f"Failed to load input file {filepath}: {e}")
            return None
        _log.debug(f"Loaded input file: {input_path}")
        self._input_nodes[resolved] = sub_nodes
        return resolved, sub_nodes

    def _parser_context(self) -> "LatexContextDb":
        """Return the parser context with the macros that the source defines."""
        context = LATEX_CONTEXT_DB.filter_context()
        # A siunitx name that the document defines can take fewer arguments. The
        # expansion then reads them from the nodes that follow.
        source_macros = [
            MacroSpec(name, "")
            for name, count in self._custom_macro_num_args.items()
            if count == 0 or name in SIUNITX_MACROS
        ]
        if source_macros:
            context.add_context_category(
                "docling-source-macros", macros=source_macros, prepend=True
            )
        return context

    def _load_input_macros(self, nodes: list) -> bool:
        """Register the macros that ``\\input`` and ``\\include`` files define.

        A definition in the main file wins, because a document redefines a shared
        macro after it reads the file.

        Returns True when a file redefines a built-in macro that takes arguments,
        such as ``\\c``, as one that takes none, or redefines a siunitx macro. The
        main file was then parsed with the wrong arguments.
        """
        macros = dict(self._custom_macros)
        num_args = dict(self._custom_macro_num_args)
        opt_defaults = dict(self._custom_macro_opt_defaults)
        self._visit_inputs(nodes, set())
        for name in macros:
            self._custom_macro_opt_defaults.pop(name, None)
        self._custom_macros.update(macros)
        self._custom_macro_num_args.update(num_args)
        self._custom_macro_opt_defaults.update(opt_defaults)
        for name in self._custom_macros.keys() - macros.keys():
            builtin = LATEX_CONTEXT_DB.get_macro_spec(name)
            if (
                builtin is not None
                and builtin.args_parser.argspec
                and (self._custom_macro_num_args[name] == 0 or name in SIUNITX_MACROS)
            ):
                return True
        return False

    def _visit_inputs(self, nodes: list, seen: set[str], depth: int = 0) -> None:
        """Read each input file one time, in document order."""
        if depth > 10:
            return
        for node in nodes:
            if isinstance(node, LatexMacroNode) and node.macroname in (
                "input",
                "include",
            ):
                loaded = self._read_input(node)
                if loaded is None or loaded[0] in seen:
                    continue
                resolved, sub_nodes = loaded
                seen.add(resolved)
                self._input_stack.add(resolved)
                try:
                    self._visit_inputs(sub_nodes, seen)
                finally:
                    self._input_stack.discard(resolved)
                continue
            for child_nodes in iter_child_nodelists(node):
                self._visit_inputs(child_nodes, seen, depth + 1)

    def _preserve_source_commands(self, nodes, doc: DoclingDocument) -> None:
        """Keep source commands in a layer supported by DocLang."""
        commands = [
            (start, self.latex_text[start:end])
            for start, end in self._masked_macro_spans
        ]

        def visit(items, in_preamble: bool) -> None:
            for node in items:
                if (
                    isinstance(node, LatexMacroNode)
                    and node.macroname in MACROS_IGNORED
                ):
                    if in_preamble or node.macroname.startswith("new"):
                        commands.append((node.pos, node.latex_verbatim()))
                if (
                    isinstance(node, LatexEnvironmentNode)
                    and node.envname == "document"
                ):
                    visit(node.nodelist or [], False)
                    in_preamble = False
                elif not (
                    isinstance(node, LatexEnvironmentNode)
                    and node.envname in {"verbatim", "lstlisting", "minted"}
                ):
                    for children in iter_child_nodelists(node):
                        visit(children, in_preamble)

        visit(nodes, True)
        for _, command in sorted(commands):
            doc.add_text(
                label=DocItemLabel.TEXT,
                text=command,
                content_layer=ContentLayer.FURNITURE,
            )

    def convert(self) -> DoclingDocument:
        doc = DoclingDocument(name=self.file.stem)
        opts = cast(LatexBackendOptions, self.options)
        timeout = opts.parse_timeout
        self._expansion_budget = self._new_expansion_budget()
        self._enumerate_depth = 0
        self._enumerate_resume_value = 0

        if timeout is None:
            return self._normalize_document_text(self._do_parse_and_process(doc))

        result_container: list[DoclingDocument] = []
        error_container: list[Exception] = []

        def _worker_fn():
            try:
                res = self._do_parse_and_process(doc)
                result_container.append(res)
            except Exception as e:
                error_container.append(e)

        thread = threading.Thread(target=_worker_fn, daemon=True)
        thread.start()
        thread.join(timeout=timeout)

        if thread.is_alive():
            # Ask the worker to stop at its next checkpoint, so that it does
            # not keep running after convert() returns.
            self._expansion_budget.stop_event.set()
            _log.warning(
                f"LaTeX parsing timed out after {timeout}s for "
                f"'{self.file.name}'. "
                "Returning partial document with raw text fallback."
            )
            fallback = DoclingDocument(name=self.file.stem)
            fallback.add_text(label=DocItemLabel.TEXT, text=self.latex_text)
            return self._normalize_document_text(fallback)

        if error_container:
            _log.error(f"Error during LaTeX parsing: {error_container[0]}")
            return self._normalize_document_text(doc)

        if result_container:
            return self._normalize_document_text(result_container[0])

        return self._normalize_document_text(doc)

    @staticmethod
    def _normalize_document_text(doc: DoclingDocument) -> DoclingDocument:
        for item in doc.texts:
            if item.content_layer == ContentLayer.FURNITURE or item.label in {
                DocItemLabel.FORMULA,
                DocItemLabel.CODE,
            }:
                continue
            item.text = collapse_source_layout_whitespace(item.text)
            item.orig = collapse_source_layout_whitespace(item.orig)

        for table in doc.tables:
            for cell in table.data.table_cells:
                cell.text = collapse_source_layout_whitespace(cell.text)

        return doc

    def _process_nodes(
        self,
        nodes,
        doc: DoclingDocument,
        parent: NodeItem | None = None,
        formatting: Formatting | None = None,
        text_label: DocItemLabel | None = None,
        heading_level: int | None = None,
    ):
        if nodes is None:
            return

        text_buffer: list[str | InlineFormula] = []

        def flush_text_buffer():
            if text_buffer:
                if any(isinstance(part, InlineFormula) for part in text_buffer):
                    parts: list[str | InlineFormula] = []
                    for part in text_buffer:
                        if (
                            isinstance(part, str)
                            and parts
                            and isinstance(parts[-1], str)
                        ):
                            parts[-1] += part
                        else:
                            parts.append(part)
                    if heading_level is not None:
                        paragraph = doc.add_heading(
                            parent=parent,
                            text="",
                            level=heading_level,
                            formatting=formatting,
                        )
                        inline_group = doc.add_inline_group(parent=paragraph)
                        continues_line = False
                    else:
                        inline_group, continues_line = self._open_inline_group(
                            doc, parent, text_label or DocItemLabel.TEXT, formatting
                        )
                    # Text that continues the line of a list item keeps its
                    # leading whitespace: serializers join the runs of an
                    # inline group without a separator.
                    if isinstance(parts[0], str) and not continues_line:
                        parts[0] = parts[0].lstrip()
                    if isinstance(parts[-1], str):
                        parts[-1] = parts[-1].rstrip()
                    text_run = ""
                    for part in parts:
                        if isinstance(part, InlineFormula):
                            if text_run:
                                doc.add_text(
                                    parent=inline_group,
                                    label=DocItemLabel.TEXT,
                                    text=text_run,
                                )
                                text_run = ""
                            doc.add_formula(
                                parent=inline_group,
                                text=collapse_source_layout_whitespace(
                                    part.text
                                ).strip(),
                            )
                        else:
                            text_run += part
                    if text_run:
                        doc.add_text(
                            parent=inline_group,
                            label=DocItemLabel.TEXT,
                            text=text_run,
                        )
                else:
                    combined_text = "".join(text_buffer)
                    if combined_text.strip():
                        if heading_level is not None:
                            doc.add_heading(
                                parent=parent,
                                text=combined_text.strip(),
                                level=heading_level,
                                formatting=formatting,
                            )
                        else:
                            self._add_text(
                                doc,
                                parent,
                                text_label or DocItemLabel.TEXT,
                                combined_text,
                                formatting,
                            )
                text_buffer.clear()

        idx = 0
        while idx < len(nodes):
            if self._expansion_budget.is_stopped():
                break
            node = nodes[idx]
            consumed_following = 0
            try:
                if isinstance(node, LatexCharsNode):
                    self._process_chars_node(
                        node,
                        doc,
                        parent,
                        formatting,
                        text_label,
                        text_buffer,
                        flush_text_buffer,
                    )

                elif isinstance(node, InlineFormula):
                    text_buffer.append(node)

                elif isinstance(node, LatexSpecialsNode):
                    if text := self._specials_to_text(node):
                        text_buffer.append(text)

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
                            flush_text_buffer,
                        )
                    else:
                        consumed_following = self._process_macro_node_inline(
                            node,
                            doc,
                            parent,
                            formatting,
                            text_label,
                            text_buffer,
                            flush_text_buffer,
                            nodes,
                            idx + 1,
                        )

                elif isinstance(node, LatexEnvironmentNode):
                    if node.envname == "math":
                        math_text = self._clean_math(
                            node.latex_verbatim(), node.envname
                        )
                        if math_text:
                            text_buffer.append(InlineFormula(math_text))
                    else:
                        flush_text_buffer()
                        self._process_environment(
                            node, doc, parent, formatting, text_label
                        )

                elif isinstance(node, LatexMathNode):
                    self._process_math_node(
                        node, doc, parent, text_buffer, flush_text_buffer
                    )

                elif isinstance(node, LatexGroupNode):
                    self._process_group_node(
                        node,
                        doc,
                        parent,
                        formatting,
                        text_label,
                        text_buffer,
                        flush_text_buffer,
                    )

            except Exception as e:
                _log.warning(f"Failed to process node {type(node).__name__}: {e}")
            idx += 1 + consumed_following

        flush_text_buffer()
