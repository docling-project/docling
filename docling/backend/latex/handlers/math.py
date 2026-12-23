# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from docling_core.types.doc.document import DoclingDocument, Formatting, NodeItem

from docling.backend.latex.constants import ENV_MATH_CLEAN, ENV_MATH_DISPLAY_PREFIXES
from docling.backend.latex.utils.whitespace import collapse_source_layout_whitespace

if TYPE_CHECKING:
    from typing import Any

try:  # pragma: no cover - import-time guard
    from pylatexenc.latexwalker import LatexMathNode
except ImportError:
    pass  # guarded by LatexDocumentBackend.__init__


@dataclass(frozen=True)
class InlineFormula:
    """An inline formula, with the target of a link around it, if any."""

    text: str
    hyperlink: str | None = None


@dataclass(frozen=True)
class InlineRun:
    """Inline text with formatting or a link, or inline code.

    A plain ``str`` in a text buffer is a run without formatting, link or code.
    """

    text: str
    formatting: Formatting | None = None
    hyperlink: str | None = None
    code: bool = False

    @property
    def is_plain(self) -> bool:
        return self.formatting is None and self.hyperlink is None and not self.code


InlinePart = str | InlineFormula | InlineRun
"""One part of a text buffer: plain text, an inline formula or a run."""


class MathHandlerMixin:
    if TYPE_CHECKING:

        def _expand_macros(self, latex_str: str) -> str: ...
        def _add_formula(
            self, doc: DoclingDocument, parent: NodeItem | None, text: str
        ) -> None: ...

    def _process_math_node(
        self,
        node: LatexMathNode,
        doc: DoclingDocument,
        parent: NodeItem | None,
        text_buffer: list[InlinePart],
        flush_fn: Callable[[], None],
    ):
        is_display = node.displaytype == "display"

        if not is_display:
            math_verbatim = node.latex_verbatim()
            is_display = math_verbatim.startswith(ENV_MATH_DISPLAY_PREFIXES)

        if is_display:
            flush_fn()
            math_text = self._clean_math(node.latex_verbatim(), "display")
            self._add_formula(doc, parent, math_text)
        else:
            math_text = self._clean_math(node.latex_verbatim(), "inline")
            if math_text:
                text_buffer.append(InlineFormula(math_text))

    def _clean_math(self, latex_str: str, env_name: str) -> str:
        if env_name in ENV_MATH_CLEAN:
            pattern = rf"\\begin\{{{re.escape(env_name)}\}}(.*?)\\end\{{{re.escape(env_name)}\}}"
            match = re.search(pattern, latex_str, re.DOTALL)
            if match:
                latex_str = match.group(1)

        latex_str = latex_str.strip()

        if latex_str.startswith("$$") and latex_str.endswith("$$"):
            latex_str = latex_str[2:-2]
        elif latex_str.startswith("$") and latex_str.endswith("$"):
            latex_str = latex_str[1:-1]
        elif latex_str.startswith("\\[") and latex_str.endswith("\\]"):
            latex_str = latex_str[2:-2]
        elif latex_str.startswith("\\(") and latex_str.endswith("\\)"):
            latex_str = latex_str[2:-2]

        latex_str = re.sub(r"\\label\{.*?\}", "", latex_str)
        latex_str = self._expand_macros(latex_str)

        latex_str = latex_str.strip()
        if env_name == "inline":
            latex_str = collapse_source_layout_whitespace(latex_str)
        return latex_str
