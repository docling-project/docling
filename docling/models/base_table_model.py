# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from typing import Type

from docling_core.types.doc import DocItemLabel
from docling_core.types.doc.page import TextCell

from docling.datamodel.base_models import Cluster, Page, TableStructurePrediction
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import BaseTableStructureOptions
from docling.models.base_model import BaseModelWithOptions, BasePageModel


def degenerate_structure_reason(otsl_seq: list[str], max_steps: int) -> str | None:
    """Explain why a predicted OTSL sequence cannot describe a table, or None.

    The structure decoder is autoregressive with a fixed step budget. On some
    crops it never emits a row break (``nl``) and repeats one cell token until
    the budget runs out. The cell matcher then turns that into a one-row grid
    and silently drops nearly every text cell the layout stage assigned to the
    table (issue #3002). A complete table always ends with a row break, so a
    sequence that stops within a couple of tokens of the budget without one
    was cut off.
    """
    if not otsl_seq:
        return None
    if "nl" not in otsl_seq:
        return "the predicted structure has no row break"
    if len(otsl_seq) >= max_steps - 2 and otsl_seq[-1] != "nl":
        return f"the predicted structure hit the {max_steps}-step decode limit"
    return None


def _reads_vertically(cell: TextCell) -> bool:
    """Whether the baseline of the cell is closer to vertical than to horizontal."""
    return abs(math.sin(cell.rect.angle)) > math.sin(math.pi / 4)


def join_text_cells_by_line(cells: Iterable[TextCell]) -> str:
    """Join the text cells of one table cell, with a newline between lines.

    The cells are words or whole lines, in reading order. A cell continues the
    current line when it shares at least half of the smaller extent across the
    baseline with it, so superscripts and mixed font sizes stay on their line.
    For rotated text the lines are side by side, and the extent is horizontal.
    """
    text = ""
    line_start = line_end = 0.0
    line_is_vertical = False
    for cell in cells:
        cell_text = cell.text.strip()
        if not cell_text:
            continue
        bbox = cell.rect.to_bounding_box()
        is_vertical = _reads_vertically(cell)
        start, end = sorted(
            (bbox.l, bbox.r) if is_vertical else (bbox.t, bbox.b),
        )
        overlap = min(end, line_end) - max(start, line_start)
        if (
            text
            and is_vertical == line_is_vertical
            and overlap >= 0.5 * min(end - start, line_end - line_start)
        ):
            text += f" {cell_text}"
            line_start, line_end = min(start, line_start), max(end, line_end)
        else:
            text += f"\n{cell_text}" if text else cell_text
            line_start, line_end = start, end
            line_is_vertical = is_vertical
    return text


def page_cells_in_table(table_cluster: Cluster, page: Page) -> list[TextCell]:
    """The page's non-blank text cells that lie mostly inside the table box."""
    return [
        cell
        for cell in page.cells
        if cell.text.strip()
        and cell.rect.to_bounding_box().intersection_over_self(table_cluster.bbox) > 0.5
    ]


def _clusters_in_tree(clusters: Iterable[Cluster]) -> Iterator[Cluster]:
    """The clusters and, recursively, the clusters nested in them."""
    for cluster in clusters:
        yield cluster
        yield from _clusters_in_tree(cluster.children)


def keep_table_text_as_child(table_cluster: Cluster, page: Page) -> None:
    """Make sure the text under a table cluster survives a discarded structure.

    The reading-order stage emits a table's nested clusters only when the
    table has no grid, so a table whose structure was discarded keeps its text
    through them. The layout stage nests the regular clusters that lie inside
    the table box, but the cells they do not cover would go with the grid, so
    those cells get one extra text child.

    The layout stage gives each text cell to at most one regular cluster, and
    a cluster at the table edge can hold a line inside the table box without
    being nested in the table (it nests a cluster only when more than 80% of
    it lies inside). Such a line is output through its own cluster, so only
    the cells no other cluster holds are gathered.
    """
    layout = page.predictions.layout
    clusters = list(
        _clusters_in_tree(
            [*(layout.clusters if layout is not None else []), *table_cluster.children]
        )
    )
    held = {
        cell.index
        for cluster in clusters
        if cluster is not table_cluster
        for cell in cluster.cells
    }
    cells = [
        cell
        for cell in page_cells_in_table(table_cluster, page)
        if cell.index not in held
    ]
    if not cells:
        return
    table_cluster.children = [
        *table_cluster.children,
        Cluster(
            id=max([table_cluster.id, *(cluster.id for cluster in clusters)]) + 1,
            label=DocItemLabel.TEXT,
            bbox=table_cluster.bbox,
            confidence=table_cluster.confidence,
            cells=cells,
        ),
    ]


class BaseTableStructureModel(BasePageModel, BaseModelWithOptions, ABC):
    """Shared interface for table structure models."""

    enabled: bool

    @classmethod
    @abstractmethod
    def get_options_type(cls) -> Type[BaseTableStructureOptions]:
        """Return the options type supported by this table model."""

    @abstractmethod
    def predict_tables(
        self,
        conv_res: ConversionResult,
        pages: Sequence[Page],
    ) -> Sequence[TableStructurePrediction]:
        """Produce table structure predictions for the provided pages."""

    def __call__(
        self,
        conv_res: ConversionResult,
        page_batch: Iterable[Page],
    ) -> Iterable[Page]:
        if not getattr(self, "enabled", True):
            yield from page_batch
            return

        pages = list(page_batch)
        predictions = self.predict_tables(conv_res, pages)

        for page, prediction in zip(pages, predictions):
            page.predictions.tablestructure = prediction
            yield page
