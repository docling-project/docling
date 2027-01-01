# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from docling_core.types.doc.document import (
    DoclingDocument,
    RichTableCell,
    TableCell,
    TableData,
    TableItem,
)

from docling.backend.latex.constants import (
    LONGTABLE_SECTION_MARKERS,
    MACROS_ESCAPED,
    MACROS_LEGACY_FORMATTING,
    MACROS_SPACING,
    MACROS_TEXT_FORMATTING,
    MACROS_TEXT_STYLE,
    TABLE_MACROS_IGNORE,
    TABLE_MACROS_RULE,
)
from docling.backend.utils.table_spans import (
    MAX_COLSPAN,
    MAX_ROWSPAN,
    clamp_span,
    table_width,
)

try:  # pragma: no cover - import-time guard
    from pylatexenc.latexwalker import (
        LatexCharsNode,
        LatexCommentNode,
        LatexEnvironmentNode,
        LatexGroupNode,
        LatexMacroNode,
        LatexSpecialsNode,
    )
except ImportError:
    pass  # guarded by LatexDocumentBackend.__init__

# macroname -> (is_col_span, span_arg_idx, content_arg_idx, clamp_limit)
_SPAN_MACRO_SPECS: dict[str, tuple[bool, int, int, int]] = {
    "multicolumn": (True, 0, 2, MAX_COLSPAN),
    "multirow": (False, 1, 5, MAX_ROWSPAN),
}


@dataclass
class ParsedTable:
    data: TableData
    rich_cells: list[tuple[int, list[Any]]]
    footnotes: list[str]


class TableHelperMixin:
    if TYPE_CHECKING:
        _cell_footnotes: list[str] | None

        def _nodes_to_text(self, nodes: Any) -> str: ...
        def _contains_math(self, nodes: list) -> bool: ...
        def _process_nodes(
            self, nodes: Any, doc: DoclingDocument, parent: Any
        ) -> None: ...

    @staticmethod
    def _table_sections(node: LatexEnvironmentNode) -> list[list[Any]]:
        """Group table nodes into the head, body and foot printed on one page.

        A ``longtable`` starts with the rows to repeat at its page breaks. Each
        group of rows ends with a marker: ``\\endfirsthead`` and ``\\endlastfoot``
        for the first and the last page, ``\\endhead`` and ``\\endfoot`` for the
        other pages, or for all pages without the first two. On one page, only
        one head and one foot remain, and the foot is after the body.

        Returns:
            The selected table sections in head, body and foot order. Non-longtable
            environments return one section containing all table nodes.
        """
        nodes = list(node.nodelist or [])
        if node.envname != "longtable":
            return [nodes]

        sections: dict[str, list[Any]] = {}
        current: list[Any] = []
        for n in nodes:
            if (
                isinstance(n, LatexMacroNode)
                and n.macroname in LONGTABLE_SECTION_MARKERS
            ):
                sections[n.macroname] = current
                current = []
            else:
                current.append(n)
        head = sections.get("endfirsthead", sections.get("endhead", []))
        foot = sections.get("endlastfoot", sections.get("endfoot", []))
        return [head, current, foot]

    @staticmethod
    def _extract_arg_nodes(arg_node: Any) -> list[Any]:
        """Extract child nodes from a parsed macro argument node."""
        if arg_node is None:
            return []
        if isinstance(arg_node, LatexGroupNode):
            return list(arg_node.nodelist) if arg_node.nodelist is not None else []
        return [arg_node]

    def _parse_span_count(self, arg_node: Any, limit: int) -> int:
        """Parse and clamp a table span count from an AST argument node."""
        if arg_node is None:
            return 1
        if isinstance(arg_node, LatexCharsNode):
            raw = arg_node.chars.strip()
        elif isinstance(arg_node, LatexGroupNode):
            nodelist = arg_node.nodelist or []
            if len(nodelist) == 1 and isinstance(nodelist[0], LatexCharsNode):
                raw = nodelist[0].chars.strip()
            else:
                raw = self._nodes_to_text(nodelist).strip()
        else:
            raw = self._nodes_to_text([arg_node]).strip()

        if not raw:
            return 1
        # Avoid Python's int digit-string limit on pathological spans like "9" * 5000.
        stripped = raw.lstrip("0")
        if not stripped:
            return 1
        if stripped.isascii() and stripped.isdigit():
            if len(stripped) > len(str(limit)):
                return limit
            return clamp_span(int(stripped), limit)
        try:
            return clamp_span(int(raw), limit)
        except (ValueError, TypeError):
            return 1

    @staticmethod
    def _is_blank_or_declaration(node: Any) -> bool:
        """Tell if a node is blank text, a comment, or a macro such as ``\\bf``."""
        if isinstance(node, LatexCharsNode):
            return not node.chars.strip()
        if isinstance(node, LatexMacroNode):
            return node.macroname in MACROS_LEGACY_FORMATTING | MACROS_SPACING
        return isinstance(node, LatexCommentNode)

    def _unwrap_span_macro(self, node: Any) -> Any:
        """Return the span macro that a group or a text style macro holds.

        ``\\textbf{\\multirow{2}{*}{x}}`` and ``{\\bf \\multirow{2}{*}{x}}`` span
        rows like the macro alone. Any other node is returned as it is.
        """
        inner = node
        while True:
            if isinstance(inner, LatexGroupNode):
                children = inner.nodelist or []
            elif (
                isinstance(inner, LatexMacroNode)
                and inner.macroname in MACROS_TEXT_FORMATTING | MACROS_TEXT_STYLE
                and inner.nodeargd is not None
                and inner.nodeargd.argnlist
            ):
                children = self._extract_arg_nodes(inner.nodeargd.argnlist[-1])
            elif (
                isinstance(inner, LatexMacroNode)
                and inner.macroname in _SPAN_MACRO_SPECS
            ):
                return inner
            else:
                return node
            content = [
                child for child in children if not self._is_blank_or_declaration(child)
            ]
            if len(content) != 1:
                return node
            inner = content[0]

    def _parse_span_macro(
        self, node: LatexMacroNode
    ) -> tuple[int, int, list[Any]] | None:
        """Resolve a \\multicolumn or \\multirow AST node into (col_span, row_span, nodes)."""
        spec = _SPAN_MACRO_SPECS.get(node.macroname)
        if spec is None:
            return None
        is_col_span, span_idx, content_idx, limit = spec

        argnlist = node.nodeargd.argnlist if node.nodeargd is not None else None
        if (
            not argnlist
            or len(argnlist) <= content_idx
            or argnlist[span_idx] is None
            or argnlist[content_idx] is None
        ):
            return None

        span_val = self._parse_span_count(argnlist[span_idx], limit)
        col_span = span_val if is_col_span else 1
        row_span = 1 if is_col_span else span_val

        resolved_nodes: list[Any] = []
        for child in self._extract_arg_nodes(argnlist[content_idx]):
            child = self._unwrap_span_macro(child)
            if (
                isinstance(child, LatexMacroNode)
                and child.macroname in _SPAN_MACRO_SPECS
            ):
                nested = self._parse_span_macro(child)
                if nested is not None:
                    nested_cols, nested_rows, nested_nodes = nested
                    col_span = max(col_span, nested_cols)
                    row_span = max(row_span, nested_rows)
                    resolved_nodes.extend(nested_nodes)
                    continue
            resolved_nodes.append(child)

        return col_span, row_span, resolved_nodes

    def _process_table_macro_node(
        self,
        n: LatexMacroNode,
        current_cell_nodes: list[Any],
        finish_cell_fn: Callable[[], None],
        finish_row_fn: Callable[[], None],
        set_span_fn: Callable[[int, int], None],
    ) -> None:
        if n.macroname in ("\\", "tabularnewline"):  # Row break
            finish_row_fn()
        elif n.macroname in _SPAN_MACRO_SPECS:
            parsed_span = self._parse_span_macro(n)
            if parsed_span is not None:
                col_span, row_span, content_nodes = parsed_span
                current_cell_nodes.extend(content_nodes)
                set_span_fn(col_span, row_span)
            else:
                current_cell_nodes.append(n)
        elif n.macroname in TABLE_MACROS_RULE:
            pass
        elif n.macroname == "caption":
            pass
        elif n.macroname in TABLE_MACROS_IGNORE:
            pass
        elif n.macroname in MACROS_ESCAPED:
            current_cell_nodes.append(n)
        else:
            current_cell_nodes.append(n)

    def _cell_text(self, nodes: list[Any], footnotes: list[str]) -> str:
        """The text of a cell. Its footnotes are added to ``footnotes`` instead."""
        self._cell_footnotes = footnotes
        try:
            return self._nodes_to_text(nodes).strip()
        finally:
            self._cell_footnotes = None

    def _parse_table(self, node: LatexEnvironmentNode) -> ParsedTable | None:
        # None marks a column that a \multicolumn cell before it covers.
        rows: list[list[tuple[TableCell, int, int, list[Any] | None] | None]] = []
        current_row: list[tuple[TableCell, int, int, list[Any] | None] | None] = []
        current_cell_nodes: list[Any] = []
        pending_col_span = 1
        pending_row_span = 1
        has_span_macro = False
        footnotes: list[str] = []

        def set_span(col_span: int, row_span: int) -> None:
            nonlocal pending_col_span, pending_row_span, has_span_macro
            pending_col_span = max(pending_col_span, col_span)
            pending_row_span = max(pending_row_span, row_span)
            has_span_macro = True

        def finish_cell() -> None:
            nonlocal pending_col_span, pending_row_span, has_span_macro
            col_span = pending_col_span
            row_span = pending_row_span
            rich_nodes = (
                current_cell_nodes.copy()
                if self._contains_math(current_cell_nodes)
                else None
            )
            text = (
                ""
                if rich_nodes is not None
                else self._cell_text(current_cell_nodes, footnotes)
            )
            cell = TableCell(
                text=text,
                start_row_offset_idx=0,
                end_row_offset_idx=0,
                start_col_offset_idx=0,
                end_col_offset_idx=0,
            )
            current_row.append((cell, col_span, row_span, rich_nodes))
            current_cell_nodes.clear()
            pending_col_span = 1
            pending_row_span = 1
            has_span_macro = False

            for _ in range(col_span - 1):
                current_row.append(None)

        def finish_row() -> None:
            nonlocal pending_col_span, pending_row_span, has_span_macro
            # What follows the last \\ of a table is only whitespace and rules,
            # which must not become a row of one empty cell.
            if has_span_macro or (
                current_cell_nodes
                and (
                    current_row
                    or self._contains_math(current_cell_nodes)
                    or self._nodes_to_text(current_cell_nodes).strip()
                )
            ):
                finish_cell()
            current_cell_nodes.clear()
            pending_col_span = 1
            pending_row_span = 1
            has_span_macro = False
            if current_row:
                rows.append(current_row[:])
            current_row.clear()

        if node.nodelist is None:
            return None

        for section in self._table_sections(node):
            for n in section:
                n = self._unwrap_span_macro(n)
                if isinstance(n, LatexMacroNode):
                    self._process_table_macro_node(
                        n,
                        current_cell_nodes,
                        finish_cell,
                        finish_row,
                        set_span,
                    )
                elif isinstance(n, LatexCharsNode):
                    text = n.chars
                    if "&" in text:
                        parts = text.split("&")
                        for i, part in enumerate(parts):
                            if part:
                                current_cell_nodes.append(LatexCharsNode(chars=part))
                            if i < len(parts) - 1:
                                finish_cell()
                    else:
                        current_cell_nodes.append(n)
                else:
                    if isinstance(n, LatexSpecialsNode) and n.specials_chars == "&":
                        finish_cell()
                    else:
                        current_cell_nodes.append(n)

            # A \\ after the last row (often followed by \hline or \bottomrule)
            # does not start another row: only whitespace or comments follow it,
            # so there is no row to finish. The span of an empty cell must not
            # reach the next section.
            if (
                current_row
                or has_span_macro
                or not all(
                    isinstance(n, LatexCommentNode)
                    or (isinstance(n, LatexCharsNode) and not n.chars.strip())
                    for n in current_cell_nodes
                )
            ):
                finish_row()

        if not rows:
            return None

        num_rows = len(rows)
        # Columns to the right of the last cell that starts in them hold no
        # cell of their own, so a span wider than the table does not widen it.
        num_cols = min(
            max(len(row) for row in rows),
            table_width(
                [
                    [(entry[1], entry[2]) for entry in row if entry is not None]
                    for row in rows
                ]
            ),
        )

        flat_cells: list[TableCell] = []
        rich_cells: list[tuple[int, list[Any]]] = []
        # Track cells covered by an earlier rowspan/colspan so LaTeX's empty
        # placeholder cells (e.g. `& Large` under `\multirow`) do not overwrite grid.
        covered: set[tuple[int, int]] = set()
        for i, row in enumerate(rows):
            for j in range(num_cols):
                if j < len(row):
                    entry = row[j]
                    if entry is None:
                        continue
                    cell, col_span, row_span, rich_nodes = entry
                else:
                    if (i, j) in covered:
                        continue
                    cell = TableCell(
                        text="",
                        start_row_offset_idx=0,
                        end_row_offset_idx=0,
                        start_col_offset_idx=0,
                        end_col_offset_idx=0,
                    )
                    col_span, row_span = 1, 1
                    rich_nodes = None

                end_row = min(i + row_span, num_rows)
                end_col = min(j + col_span, num_cols)

                if (
                    not cell.text
                    and rich_nodes is None
                    and row_span == 1
                    and (i, j) in covered
                    and (
                        col_span == 1
                        or all((i, cc) in covered for cc in range(j + 1, end_col))
                    )
                ):
                    continue

                cell.row_span = end_row - i
                cell.col_span = end_col - j
                cell.start_row_offset_idx = i
                cell.start_col_offset_idx = j
                cell.end_row_offset_idx = end_row
                cell.end_col_offset_idx = end_col

                if cell.row_span > 1 or cell.col_span > 1:
                    for rr in range(i, end_row):
                        for cc in range(j, end_col):
                            if rr != i or cc != j:
                                covered.add((rr, cc))

                if rich_nodes is not None:
                    rich_cells.append((len(flat_cells), rich_nodes))
                flat_cells.append(cell)

        return ParsedTable(
            data=TableData(
                num_rows=num_rows, num_cols=num_cols, table_cells=flat_cells
            ),
            rich_cells=rich_cells,
            footnotes=footnotes,
        )

    def _add_rich_table_cells(
        self, parsed: ParsedTable, doc: DoclingDocument, table: TableItem
    ) -> None:
        for index, nodes in parsed.rich_cells:
            cell_group = doc.add_group(parent=table)
            self._process_nodes(nodes, doc, parent=cell_group)
            cell = table.data.table_cells[index]
            table.data.table_cells[index] = RichTableCell(
                **cell.model_dump(exclude={"text"}),
                text="",
                ref=cell_group.get_ref(),
            )
