# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tables that follow the rules drawn on a PDF page.

The layout model and the table structure model read a picture of the page.
On small tables with a rule round every cell they can go wrong with the
layout round the table, not with its content: the table is missed (its rows
come out as loose text, or under a picture over the table or the whole page),
or it takes in the heading or the sentence above as extra rows. The table
structure model can also join or split rows of a table it is given. In a
born-digital PDF the rules of such a table are drawn as lines, and they give
its cells (`grid`).

The stage runs twice, on the page's own data, and acts only on closed grids of
rules that are a table by itself.

Before table structure (`seed`), it finds the tables the layout model missed.
Where no table cluster lies over a grid, a table cluster is made with the
grid's outline. The text clusters that held its words become its children. A
picture cluster that holds such grids, and in whose box nothing is drawn but
text, rules and cell shading, gives way to its text clusters. The table
structure model then reads the new table as it reads any other, header cells
included. A grid with a table over it is left to the second run.

After table structure, it checks each table against its grid:

- The table's structure differs from the grid: the table gets the grid's
  cells, and keeps the header flags the model gave to the cells inside each
  cell of the grid.
- The table reaches beyond the grid. The rules cannot say whether its cells
  outside the grid are rows drawn without rules or text the table took in.
  The layout model can: a table cluster keeps the regions it took in as its
  children, with their labels. Only when every cell outside the grid lies
  above or below it and in such a region is the table cut to the grid; the
  region is a cluster of its own again.
- The table agrees with the grid, or is finer (rules round groups of rows
  only): nothing changes.
- No table cluster lies over the grid, as the first run left the grid with a
  grid that had a table: a table is built from the grid's cells. The rules do
  not say which cells are headers, so it has no header flags.

In any other case, such as a cluster half inside the grid, a picture with
other drawings over it, two tables over one grid or one table over two grids,
the grid is left as predicted. A text region that holds words of two grids is
a child of neither table: each table takes the words of its own grid.
"""

import logging
import math
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    Size,
    TableCell,
)
from docling_core.types.doc.page import TextCell

from docling.datamodel.base_models import (
    Cluster,
    Page,
    Table,
    TableStructurePrediction,
)
from docling.datamodel.document import ConversionResult
from docling.models.base_layout_model import (
    CONTAINER_LABELS,
    FIGURE_LABEL,
    TABLE_LABELS,
    TEXT_ELEM_LABELS,
)
from docling.models.base_model import BasePageModel
from docling.models.stages.ruled_tables.grid import (
    JOIN,
    MAX_RULE_THICKNESS,
    FilledCell,
    Rect,
    Rule,
    RuledGrid,
    TableCellBox,
    Word,
    WorkBudget,
    WorkLimitExceeded,
    centre,
    compare,
    contains,
    divided_by_fill,
    find_grids,
    inside,
    is_cell_shading,
    join_rules,
    line_index,
    rule_of,
    table_from_grid,
)
from docling.utils.profiling import TimeRecorder
from docling.utils.text_normalization import normalize_extracted_text

_log = logging.getLogger(__name__)

# Limits for one page, each checked before the work it bounds. A page past one
# is left as the models predicted it.
MAX_PAGE_SHAPES = 100_000  # stroked segments and painted shapes the backend lists
MAX_PAGE_RULES = 5_000  # rules and filled boxes kept from them, sorted and joined
MAX_PAGE_LINES = 1_000  # rules after joining, grouped by the rules they touch
MAX_PAGE_GRIDS = 50
MAX_PAGE_WORDS = 20_000
# Every test of a rule against a rule, a word or text cell against a grid, a
# cluster against a grid, and a drawn box against a picture.
MAX_PAGE_STEPS = 2_000_000

# A table cluster lies over a grid when they share this much of the grid, or
# half of the table. A picture or container blocks a grid when they share this
# much of the smaller of the two.
_OVER_SHARE = 0.1
# A picture holds a grid when this much of the grid lies in it, or when their
# boxes agree this far. A picture this much inside one cell stays in the cell.
_HOLDS_SHARE = 0.9
_SAME_AREA_IOU = 0.5
# Labels of a region that may hold a whole row of cells the table took in (a
# heading the table structure split over two cells).
_HEADING_LABELS = (
    DocItemLabel.SECTION_HEADER,
    DocItemLabel.TITLE,
    DocItemLabel.CAPTION,
)


def _rect(box: BoundingBox, page_height: float) -> Rect:
    box = box.to_top_left_origin(page_height)
    return (min(box.l, box.r), min(box.t, box.b), max(box.l, box.r), max(box.t, box.b))


def _area(rect: Rect) -> float:
    return max(rect[2] - rect[0], 0.0) * max(rect[3] - rect[1], 0.0)


def _shared(a: Rect, b: Rect) -> float:
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def _iou(a: Rect, b: Rect) -> float:
    union = _area(a) + _area(b) - _shared(a, b)
    return _shared(a, b) / union if union > 0 else 0.0


def _over(table: Rect, grid: Rect) -> bool:
    shared = _shared(table, grid)
    return shared >= _OVER_SHARE * _area(grid) or shared >= 0.5 * _area(table) > 0


class _Drawing(NamedTuple):
    """What a page draws besides text, read for its grids."""

    grids: list[RuledGrid]
    rules: list[Rule]  # joined
    fills: list[Rect]  # painted boxes thicker than a rule


def _read_drawing(page: Page, budget: WorkBudget) -> _Drawing | None:
    """The page's rules and their grids; None when the backend cannot list shapes."""
    assert page._backend is not None
    lines = page._shape_lines
    if lines is None:
        lines = page._backend.get_shape_lines()
    # Rules drawn as thin filled rectangles are not stroked segments, and the
    # other painted shapes tell a picture from cell shading: list them all.
    shapes = page._backend.get_thin_shape_boxes(max_thickness=math.inf)
    if lines is None or shapes is None:
        return None
    if len(lines) + len(shapes) > MAX_PAGE_SHAPES:
        raise WorkLimitExceeded(f"more than {MAX_PAGE_SHAPES:,} shapes")
    rules: list[Rule] = []
    fills: list[Rect] = []
    height = page.size.height if page.size is not None else 0.0
    for box in (*lines, *shapes):
        # The backend gives these with a top-left origin.
        rect = (
            box.as_tuple()
            if box.coord_origin == CoordOrigin.TOPLEFT
            else _rect(box, height)
        )
        rule = rule_of(rect)
        if rule is not None:
            rules.append(rule)
        elif min(rect[2] - rect[0], rect[3] - rect[1]) > MAX_RULE_THICKNESS:
            fills.append(rect)
    if len(rules) + len(fills) > MAX_PAGE_RULES:
        raise WorkLimitExceeded(f"more than {MAX_PAGE_RULES:,} rules and filled boxes")
    joined = join_rules(rules)
    if len(joined) > MAX_PAGE_LINES:
        raise WorkLimitExceeded(f"more than {MAX_PAGE_LINES:,} separate rules")
    grids = find_grids(joined, budget)
    if len(grids) > MAX_PAGE_GRIDS:
        raise WorkLimitExceeded(f"more than {MAX_PAGE_GRIDS} grids")
    return _Drawing(grids, joined, fills)


@dataclass
class _GridPlan:
    """What the stage does with one grid that is a table by itself."""

    grid: RuledGrid
    filled: list[FilledCell]
    table: Cluster | None = None  # the table cluster whose structure is replaced
    keep: bool = False  # the table over the grid agrees with it, or is finer
    texts: list[Cluster] = field(default_factory=list)  # their text is the grid's
    own: list[Cluster] = field(default_factory=list)  # texts wholly in this grid
    released: list[Cluster] = field(default_factory=list)  # taken in from outside
    pictures: list[Cluster] = field(default_factory=list)  # pictures over the grid
    reason: str = ""  # why the grid is left as predicted

    def leave(self, reason: str) -> None:
        self.reason = self.reason or reason

    @property
    def acts(self) -> bool:
        return not self.keep and not self.reason


class _PagePlanner:
    """Plans every grid of one page against its clusters, before anything changes."""

    def __init__(
        self, page: Page, drawing: _Drawing, budget: WorkBudget, seed: bool
    ) -> None:
        assert page.size is not None and page.predictions.layout is not None
        self.page = page
        self.seed = seed
        self.drawing = drawing
        self.budget = budget
        self.height = page.size.height
        clusters = page.predictions.layout.clusters
        self.tables = [c for c in clusters if c.label in TABLE_LABELS]
        self.pictures = [c for c in clusters if c.label == FIGURE_LABEL]
        self.containers = [c for c in clusters if c.label in CONTAINER_LABELS]
        self.texts = [c for c in clusters if c.label in TEXT_ELEM_LABELS]
        structure = page.predictions.tablestructure
        self.table_map = {} if structure is None else structure.table_map
        self._ink: list[Rect] | None = None
        self._text_boxes: dict[int, list[Rect]] = {}

    def box(self, cluster: Cluster) -> Rect:
        return _rect(cluster.bbox, self.height)

    def text_boxes(self, cluster: Cluster) -> list[Rect]:
        """The boxes of a cluster's text, or its own box when it holds none.

        Read once per cluster; each use is counted, as the caller tests them all.
        """
        boxes = self._text_boxes.get(id(cluster))
        if boxes is None:
            self.budget.spend(len(cluster.cells))
            boxes = [
                _rect(cell.rect.to_bounding_box(), self.height)
                for cell in cluster.cells
                if cell.text.strip()
            ] or [self.box(cluster)]
            self._text_boxes[id(cluster)] = boxes
        self.budget.spend(len(boxes))
        return boxes

    def in_grid(self, cluster: Cluster, rect: Rect) -> bool:
        """Whether text of the cluster lies in the grid's outline."""
        return any(contains(rect, *centre(box)) for box in self.text_boxes(cluster))

    def within(self, cluster: Cluster, rects: Sequence[Rect]) -> bool:
        """Whether all text of the cluster lies inside the given grids."""
        boxes = self.text_boxes(cluster)
        self.budget.spend(len(boxes) * len(rects))
        return all(any(inside(box, rect) for rect in rects) for box in boxes)

    def other_ink(self) -> list[Rect]:
        """What the page draws besides text, rules and cell shading: shapes and bitmaps."""
        if self._ink is None:
            assert self.page._backend is not None
            bitmaps = list(self.page._backend.get_bitmap_rects())
            self.budget.spend(len(bitmaps) + len(self.drawing.fills))
            index = line_index(self.drawing.rules)
            self._ink = [
                fill
                for fill in self.drawing.fills
                if not is_cell_shading(fill, index, self.budget)
            ] + [_rect(bitmap, self.height) for bitmap in bitmaps]
        return self._ink

    def blocks(self, picture: Cluster, grid: RuledGrid) -> bool:
        """Whether a picture lies over the grid, and not inside one of its cells."""
        box = self.box(picture)
        if _shared(box, grid.rect) <= _OVER_SHARE * min(_area(box), _area(grid.rect)):
            return False
        cell = grid.cell_at(*centre(box))
        return cell is None or _shared(box, cell.rect) < _HOLDS_SHARE * _area(box)

    def gives_way(self, picture: Cluster, rect: Rect) -> bool:
        """Whether a picture holds the grid and is nothing but text, rules and shading."""
        box = self.box(picture)
        if not (
            _shared(box, rect) >= _HOLDS_SHARE * _area(rect)
            or _iou(box, rect) >= _SAME_AREA_IOU
        ):
            return False
        if any(
            child.label not in TEXT_ELEM_LABELS or child.children
            for child in picture.children
        ):
            return False
        ink = self.other_ink()
        self.budget.spend(len(ink))
        grown = (box[0] - 0.5, box[1] - 0.5, box[2] + 0.5, box[3] + 0.5)
        return not any(_shared(grown, other) > 1.0 for other in ink)

    def plan(self, plan: _GridPlan, grid_rects: Sequence[Rect]) -> None:
        rect = plan.grid.rect
        self.budget.spend(len(self.tables) + len(self.pictures) + len(self.containers))
        over = [t for t in self.tables if _over(self.box(t), rect)]
        plan.pictures = [p for p in self.pictures if self.blocks(p, plan.grid)]
        candidates = self.texts + [c for p in plan.pictures for c in p.children]
        self.budget.spend(len(candidates))
        plan.texts = [c for c in candidates if self.in_grid(c, rect)]
        plan.own = [c for c in plan.texts if self.within(c, [rect])]
        if any(
            _shared(self.box(c), rect)
            > _OVER_SHARE * min(_area(self.box(c)), _area(rect))
            for c in self.containers
        ):
            plan.leave("a form region lies over the grid")
        if len(over) > 1:
            plan.leave("more than one table lies over the grid")
        elif over and self.seed:
            plan.leave(
                "a table lies over the grid; it is checked after table structure"
            )
        elif over:
            self.against_table(plan, over[0], grid_rects)
        for picture in plan.pictures:
            if over or not self.gives_way(picture, rect):
                plan.leave("a picture lies over the grid")
        for text in plan.texts:
            if not self.within(text, grid_rects):
                plan.leave("a text region holds text inside and outside the grid")

    def against_table(
        self, plan: _GridPlan, table: Cluster, grid_rects: Sequence[Rect]
    ) -> None:
        rect = plan.grid.rect
        if any(other != rect and _over(self.box(table), other) for other in grid_rects):
            plan.leave("the table lies over more than one grid")
            return
        predicted = self.table_map.get(table.id)
        cells = [] if predicted is None else _cell_boxes(predicted, self.height)
        self.budget.spend(len(cells) + len(plan.filled))
        relation, _reason = compare(plan.grid, plan.filled, cells)
        if relation in ("agrees", "finer"):
            plan.keep = True
            return
        plan.table = table
        # Regions the table took in: those in the grid stay its own, those
        # wholly outside are released, and one across the outline is left.
        for child in table.children:
            if not self.in_grid(child, rect):
                plan.released.append(child)
            elif not self.within(child, [rect]):
                plan.leave("a region of the table lies across the grid's outline")
        if relation == "beyond" and not self.taken_in(plan, cells):
            plan.leave("the table has cells outside the grid that may be its own rows")

    def taken_in(self, plan: _GridPlan, cells: Sequence[TableCellBox]) -> bool:
        """Whether the table's cells outside the grid are text it took in, not rows.

        Each must lie wholly above or below the grid, in a region the table
        took in, and the cells of one row in one region, which must be a
        heading or a caption when the row has more than one cell.
        """
        rect = plan.grid.rect
        regions = [self.box(region) for region in plan.released]
        self.budget.spend(len(cells) * len(regions))
        rows: dict[int, list[int]] = {}
        for cell in cells:
            if cell.box is None or not cell.text.strip():
                continue
            x, y = centre(cell.box)
            if contains(rect, x, y):
                continue
            if not (cell.box[3] <= rect[1] + JOIN or cell.box[1] >= rect[3] - JOIN):
                return False  # beside the grid: a column of the table
            held = [i for i, region in enumerate(regions) if contains(region, x, y)]
            if not held:
                return False
            rows.setdefault(cell.row, []).append(held[0])
        for held_in in rows.values():
            if len(set(held_in)) > 1:
                return False  # a region for each cell: a row of cells
            if (
                len(held_in) > 1
                and plan.released[held_in[0]].label not in _HEADING_LABELS
            ):
                return False
        return True


def _cell_boxes(table: Table, page_height: float) -> list[TableCellBox]:
    return [
        TableCellBox(
            row=cell.start_row_offset_idx,
            col=cell.start_col_offset_idx,
            row_span=max(cell.row_span, 1),
            col_span=max(cell.col_span, 1),
            box=None if cell.bbox is None else _rect(cell.bbox, page_height),
            text=cell.text,
        )
        for cell in table.table_cells
    ]


def _settle(plans: Sequence[_GridPlan]) -> None:
    """Leave every grid that shares a text region or a picture with a grid that is left.

    A text region holding words of two grids goes only when both tables are
    made, and a picture gives way only when every grid under it gets a table.
    Grids that share a cluster, directly or through other grids, stand together.
    """
    group = list(range(len(plans)))

    def find(i: int) -> int:
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    holder: dict[int, int] = {}
    for i, plan in enumerate(plans):
        for cluster in (*plan.texts, *plan.pictures):
            group[find(i)] = find(holder.setdefault(id(cluster), i))
    left = {find(i) for i, plan in enumerate(plans) if not plan.acts}
    for i, plan in enumerate(plans):
        if plan.acts and find(i) in left:
            plan.leave("it shares a region with a grid that is left as predicted")


def plan_page(page: Page, budget: WorkBudget, seed: bool = False) -> list[_GridPlan]:
    """What to change on the page, for each grid that is a table by itself.

    With `seed` (before table structure), only grids with no table over them
    are planned. Reads the page and changes nothing. Raises
    `WorkLimitExceeded` when the page needs more work than the limits allow.
    """
    if (
        page._backend is None
        or page.size is None
        or page.parsed_page is None
        or page.predictions.layout is None
    ):
        return []
    drawing = _read_drawing(page, budget)
    if drawing is None or not drawing.grids:
        return []
    word_cells = page.parsed_page.word_cells
    if len(word_cells) > MAX_PAGE_WORDS:
        raise WorkLimitExceeded(f"more than {MAX_PAGE_WORDS:,} words")
    words = sorted(
        (
            Word(cell.text, _rect(cell.rect.to_bounding_box(), page.size.height))
            for cell in word_cells
            if cell.text.strip()
        ),
        key=lambda word: centre(word.box)[1],
    )
    middles = [centre(word.box)[1] for word in words]
    plans: list[_GridPlan] = []
    for grid in drawing.grids:
        # A grid is given the words of its own band of the page.
        first = bisect_left(middles, grid.ys[0])
        last = bisect_right(middles, grid.ys[-1])
        budget.spend(last - first)
        filled = table_from_grid(grid, words[first:last])
        if not isinstance(filled, str) and divided_by_fill(grid, drawing.fills, budget):
            filled = "a filled band parts a cell where no rule is drawn"
        if isinstance(filled, str):
            _log.debug(
                "Page %d: a grid is not a table by itself: %s", page.page_no, filled
            )
            continue
        plans.append(_GridPlan(grid, filled))
    planner = _PagePlanner(page, drawing, budget, seed)
    grid_rects = [plan.grid.rect for plan in plans]
    for plan in plans:
        planner.plan(plan, grid_rects)
    _settle(plans)
    for plan in plans:
        if plan.reason:
            _log.debug(
                "Page %d: a ruled grid is left as predicted: %s",
                page.page_no,
                plan.reason,
            )
    return [plan for plan in plans if plan.acts]


def _all_clusters(clusters: Iterable[Cluster]) -> Iterable[Cluster]:
    for cluster in clusters:
        yield cluster
        yield from _all_clusters(cluster.children)


def _cells_in(
    cells: Iterable[TextCell], rect: Rect, page_height: float
) -> list[TextCell]:
    """The text cells whose middle lies in the rectangle, once each, in page order."""
    held = {
        id(cell): cell
        for cell in cells
        if contains(rect, *centre(_rect(cell.rect.to_bounding_box(), page_height)))
    }
    return sorted(held.values(), key=lambda cell: cell.index)


_HEADER_FLAGS = ("column_header", "row_header", "row_section")


def _header_flags(
    table: Table, grid: RuledGrid, page_height: float
) -> dict[tuple[int, int], set[str]]:
    """The header flags of the model's cells, by the grid cell (row, column) they lie in.

    A grid cell takes a flag when every cell of the model's with text in it has it.
    """
    seen: dict[tuple[int, int], list[set[str]]] = {}
    for cell in table.table_cells:
        if cell.bbox is None or not cell.text.strip():
            continue
        place = grid.cell_at(*centre(_rect(cell.bbox, page_height)))
        if place is not None:
            flags = {name for name in _HEADER_FLAGS if getattr(cell, name)}
            seen.setdefault((place.row, place.col), []).append(flags)
    return {place: set.intersection(*flags) for place, flags in seen.items()}


def _table_cells(
    filled: Sequence[FilledCell], flags: dict[tuple[int, int], set[str]]
) -> list[TableCell]:
    """The grid's cells with text as table cells; an empty place has none."""
    return [
        TableCell(
            bbox=BoundingBox.from_tuple(cell.box, CoordOrigin.TOPLEFT),
            row_span=cell.cell.row_span,
            col_span=cell.cell.col_span,
            start_row_offset_idx=cell.cell.row,
            end_row_offset_idx=cell.cell.row + cell.cell.row_span,
            start_col_offset_idx=cell.cell.col,
            end_col_offset_idx=cell.cell.col + cell.cell.col_span,
            text=normalize_extracted_text(cell.text),
            **dict.fromkeys(flags.get((cell.cell.row, cell.cell.col), ()), True),
        )
        for cell in filled
        if cell.words
    ]


def _otsl(grid: RuledGrid, filled: Sequence[FilledCell]) -> list[str]:
    """The grid as an OTSL tag sequence, as the table structure model gives one."""
    with_text = {(cell.cell.row, cell.cell.col) for cell in filled if cell.words}
    tags: list[str] = []
    for row in range(grid.num_rows):
        for col in range(grid.num_cols):
            cell = grid.cell_of_place(row, col)
            if (cell.row, cell.col) == (row, col):
                tags.append("fcel" if (row, col) in with_text else "ecel")
            elif cell.row == row:
                tags.append("lcel")
            elif cell.col == col:
                tags.append("ucel")
            else:
                tags.append("xcel")
        tags.append("nl")
    return tags


def _outline(grid: RuledGrid, size: Size) -> BoundingBox:
    """The table's box: the grid with the rules drawn round it, on the page.

    The grid's lines run through the middle of its rules. A box that holds the
    whole width of its outer rules keeps reading order from taking them as
    separators beside the table.
    """
    pad = MAX_RULE_THICKNESS / 2
    left, top, right, bottom = grid.rect
    return BoundingBox(
        l=max(left - pad, 0.0),
        t=max(top - pad, 0.0),
        r=min(right + pad, size.width),
        b=min(bottom + pad, size.height),
        coord_origin=CoordOrigin.TOPLEFT,
    )


def apply_plans(page: Page, plans: Sequence[_GridPlan], seed: bool = False) -> None:
    """Change the page's clusters and table structure as the plans say.

    With `seed` (before table structure), only clusters change: the table
    structure model reads each new table cluster.
    """
    assert page.size is not None and page.predictions.layout is not None
    layout = page.predictions.layout
    next_id = 1 + max((c.id for c in _all_clusters(layout.clusters)), default=0)
    taken = {id(text) for plan in plans for text in plan.texts}
    gone = set(taken)
    added: list[Cluster] = []
    changed: list[tuple[_GridPlan, Cluster, dict[tuple[int, int], set[str]]]] = []
    table_map = (
        {}
        if page.predictions.tablestructure is None
        else page.predictions.tablestructure.table_map
    )
    for plan in plans:
        grid = plan.grid
        bbox = _outline(grid, page.size)
        flags: dict[tuple[int, int], set[str]] = {}
        # A text region may hold words of a grid beside this one: it is a
        # child of neither table, and each takes the words of its own grid.
        texts_cells = [cell for text in plan.texts for cell in text.cells]
        if plan.table is None:
            cluster = Cluster(
                id=next_id,
                label=DocItemLabel.TABLE,
                bbox=bbox,
                cells=_cells_in(texts_cells, grid.rect, page.size.height),
                children=sorted(plan.own, key=lambda c: c.id),
            )
            next_id += 1
            added.append(cluster)
        else:
            cluster = plan.table
            released = {id(region) for region in plan.released}
            kept = [c for c in cluster.children if id(c) not in released]
            cluster.bbox = bbox
            cluster.children = sorted([*kept, *plan.own], key=lambda c: c.id)
            cluster.cells = _cells_in(
                [*cluster.cells, *texts_cells], grid.rect, page.size.height
            )
            added.extend(plan.released)
            if cluster.id in table_map:
                flags = _header_flags(table_map[cluster.id], grid, page.size.height)
        changed.append((plan, cluster, flags))
    pictures = {id(picture): picture for plan in plans for picture in plan.pictures}
    for key, picture in pictures.items():
        gone.add(key)
        added.extend(child for child in picture.children if id(child) not in taken)
    layout.clusters = sorted(
        [c for c in layout.clusters if id(c) not in gone] + added, key=lambda c: c.id
    )
    if seed:
        return
    if page.predictions.tablestructure is None:
        page.predictions.tablestructure = TableStructurePrediction()
    table_map = page.predictions.tablestructure.table_map
    for plan, cluster, flags in changed:
        grid = plan.grid
        table = table_map.get(cluster.id) or Table(
            label=cluster.label,
            id=cluster.id,
            page_no=page.page_no,
            cluster=cluster,
            otsl_seq=[],
            table_cells=[],
        )
        table.otsl_seq = _otsl(grid, plan.filled)
        table.num_rows, table.num_cols = grid.num_rows, grid.num_cols
        table.table_cells = _table_cells(plan.filled, flags)
        table_map[cluster.id] = table


class RuledTableModel(BasePageModel):
    """Makes the tables of each page follow the closed grids of rules drawn on it.

    With `seed`, the stage runs before table structure: it only makes a table
    cluster where a grid has none, for the table structure model to read.
    Without it, the stage runs after table structure and checks each table
    against its grid.
    """

    def __init__(self, enabled: bool, seed: bool = False) -> None:
        self.enabled = enabled
        self.seed = seed

    def __call__(
        self, conv_res: ConversionResult, page_batch: Iterable[Page]
    ) -> Iterable[Page]:
        name = "ruled_table_seed" if self.seed else "ruled_tables"
        for page in page_batch:
            if self.enabled and page._backend is not None and page._backend.is_valid():
                with TimeRecorder(conv_res, name):
                    self._follow_rules(page)
            yield page

    def _follow_rules(self, page: Page) -> None:
        try:
            plans = plan_page(page, WorkBudget(MAX_PAGE_STEPS), seed=self.seed)
        except WorkLimitExceeded as limit:
            _log.info(
                "Page %d draws more than the ruled-table limits allow (%s); "
                "its tables are left as predicted",
                page.page_no,
                limit,
            )
            return
        except Exception:
            # Planning reads the page and changes nothing, so a failure leaves
            # the page as the models predicted it.
            _log.warning(
                "Reading the ruled tables of page %d failed; its tables are left "
                "as predicted",
                page.page_no,
                exc_info=True,
            )
            return
        if plans:
            apply_plans(page, plans, seed=self.seed)
            _log.debug(
                "Page %d: %d table(s) %s the ruled grids drawn on the page",
                page.page_no,
                len(plans),
                "found from" if self.seed else "follow",
            )
