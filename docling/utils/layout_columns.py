# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Split layout clusters that hold two columns of lines side by side.

The layout model can give one region for two columns of short lines: one
`text` region over both columns, and one `section_header` region over both
column headings. The line cells of a region are joined in content-stream
order, so a page that is written row by row reads across the gutter:
"The river The town", then "Left one. Right one. Left two. Right two.".

Two columns, a borderless table and label/value rows have the same shape: two
groups of lines with a vertical gap that no line crosses. The geometry alone
does not tell them apart, so a region is split only when more evidence is
available:

- both groups read as running text (`reads_as_sentences`), or
- the text clusters directly above or below already stand as two columns
  of running text at the gap (the last line of each column was read as one
  region).

A heading row of two parts directly above a split region, with one part over
each group, is split at the same gap. A region that is not split keeps its
text, so a table or a list of labels and values reads as before.

Each split records the gutter, a strip of the page from the top of the split
lines to their bottom. The strip extends up and down over the page's lines as
long as no line crosses it. The reading-order model uses the gutters as
vertical separators, so it does not read the pieces left to right.
"""

import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from docling_core.types.doc import BoundingBox, DocItemLabel
from docling_core.types.doc.page import TextCell

from docling.datamodel.base_models import Cluster

# A gap between two groups is at least this many line heights wide. Word
# spaces are inside the line cells, so the bound keeps tab stops out.
GUTTER_LINE_HEIGHTS = 2.0
# A heading row is at most this many line heights above the region it heads,
# and a gutter extends over lines at most this many line heights away.
NEAR_LINE_HEIGHTS = 3.0
# The clusters beside a region's last line are at most this many line
# heights away from it (the line spacing).
TOUCHING_LINE_HEIGHTS = 1.5
# Tolerance in points when a box is compared with a gap.
_PAD = 1.0
# Characters that end a sentence, after closing quotes and brackets.
_SENTENCE_END = frozenset(".!?\u2026\u3002\uff01\uff1f")
_CLOSERS = "\"')]}\u2019\u201d\u00bb"

_BODY_LABELS = frozenset({DocItemLabel.TEXT, DocItemLabel.PARAGRAPH})
_HEADING_LABELS = frozenset({DocItemLabel.SECTION_HEADER, DocItemLabel.TITLE})


@dataclass(frozen=True)
class ColumnGap:
    """A vertical gap from `left` to `right` (points) that no line crosses."""

    left: float
    right: float

    @property
    def middle(self) -> float:
        return (self.left + self.right) / 2

    def meet(self, other: "ColumnGap") -> "ColumnGap | None":
        """The part of the page that both gaps leave clear, if any."""
        left, right = max(self.left, other.left), min(self.right, other.right)
        return ColumnGap(left, right) if right > left else None

    def side_of(self, box: BoundingBox) -> int | None:
        """-1 when the whole box is left of the gap, 1 when right, else None."""
        if box.r <= self.right + _PAD and box.l < self.middle:
            return -1
        if box.l >= self.left - _PAD and box.r > self.middle:
            return 1
        return None


@dataclass
class _Region:
    """A cluster whose line cells stand in two groups at `gap`."""

    cluster: Cluster
    gap: ColumnGap
    left: list[TextCell]
    right: list[TextCell]
    line_height: float

    @property
    def one_row(self) -> bool:
        return len(self.left) == 1 and len(self.right) == 1

    def side_box(self, side: int) -> BoundingBox:
        return _union(
            cell_box(cell) for cell in (self.left if side < 0 else self.right)
        )


def cell_box(cell: TextCell) -> BoundingBox:
    return cell.rect.to_bounding_box()


def _union(boxes: Iterable[BoundingBox]) -> BoundingBox:
    boxes = list(boxes)
    return BoundingBox(
        l=min(box.l for box in boxes),
        t=min(box.t for box in boxes),
        r=max(box.r for box in boxes),
        b=max(box.b for box in boxes),
        coord_origin=boxes[0].coord_origin,
    )


def _line_height(cells: Iterable[TextCell]) -> float:
    heights = [abs(cell_box(cell).b - cell_box(cell).t) for cell in cells]
    return max(statistics.median(heights), 1.0) if heights else 1.0


def _vertical_distance(a: BoundingBox, b: BoundingBox) -> float:
    """How far apart two top-left boxes are up or down (0 when they overlap)."""
    return max(a.t - b.b, b.t - a.b, 0.0)


def _overlaps_across(a: BoundingBox, b: BoundingBox) -> bool:
    return min(a.r, b.r) > max(a.l, b.l)


def find_gap(cells: Sequence[TextCell], min_width: float) -> ColumnGap | None:
    """The widest vertical gap that no cell crosses, with cells on both sides.

    None when every such gap is narrower than `min_width`.
    """
    spans = sorted((cell_box(cell).l, cell_box(cell).r) for cell in cells)
    if len(spans) < 2:
        return None
    best: ColumnGap | None = None
    reach = spans[0][1]
    for left, right in spans[1:]:
        width = left - reach
        if width >= min_width and (best is None or width > best.right - best.left):
            best = ColumnGap(reach, left)
        reach = max(reach, right)
    return best


def reads_as_sentences(cells: Sequence[TextCell]) -> bool:
    """Whether a group of at least two lines, top to bottom, is running text.

    At least half of the lines end a sentence or continue in the next line
    (which starts with a lower-case letter). A label ("Name:"), an amount, a
    name or an address line does neither.
    """
    if len(cells) < 2:
        return False
    texts = [cell.text.strip() for cell in cells]
    running = 0
    for at, text in enumerate(texts):
        last = text.rstrip(_CLOSERS)[-1:]
        follows = texts[at + 1][:1] if at + 1 < len(texts) else ""
        if last in _SENTENCE_END or (follows.isalpha() and follows.islower()):
            running += 1
    return 2 * running >= len(texts)


def _top_down(cells: Iterable[TextCell]) -> list[TextCell]:
    return sorted(cells, key=lambda cell: (cell_box(cell).t, cell_box(cell).l))


def _region(cluster: Cluster) -> _Region | None:
    if len(cluster.cells) < 2:
        return None
    height = _line_height(cluster.cells)
    gap = find_gap(cluster.cells, GUTTER_LINE_HEIGHTS * height)
    if gap is None:
        return None
    return _Region(
        cluster=cluster,
        gap=gap,
        left=_top_down(c for c in cluster.cells if cell_box(c).r <= gap.middle),
        right=_top_down(c for c in cluster.cells if cell_box(c).l >= gap.middle),
        line_height=height,
    )


def _beside_columns(region: _Region, others: Sequence[Cluster]) -> bool:
    """Whether the text clusters touching it above or below are two columns at its gap.

    One text cluster on each side of the gap, over the region's lines on that
    side, and running text together with those lines: the region holds the
    first or the last line of each column. Page headers and footers, a form's
    labels and values, and pictures are not columns.
    """
    box = region.cluster.bbox
    reach = TOUCHING_LINE_HEIGHTS * region.line_height
    above = [o for o in others if o.bbox.b <= box.t + _PAD]
    below = [o for o in others if o.bbox.t >= box.b - _PAD]

    def column(o: Cluster, side: int) -> bool:
        lines = region.left if side < 0 else region.right
        return (
            region.gap.side_of(o.bbox) == side
            and _overlaps_across(o.bbox, region.side_box(side))
            and reads_as_sentences(_top_down([*o.cells, *lines]))
        )

    for neighbours in (above, below):
        near = [
            o
            for o in neighbours
            if o.label in _BODY_LABELS and _vertical_distance(o.bbox, box) <= reach
        ]
        if all(any(column(o, side) for o in near) for side in (-1, 1)):
            return True
    return False


def _heads(head: _Region, body: _Region, others: Sequence[Cluster]) -> bool:
    """Whether `head` is a heading row directly above `body`, one part over each group."""
    if not head.one_row or head.gap.meet(body.gap) is None:
        return False
    top, bottom = head.cluster.bbox.b, body.cluster.bbox.t
    if not 0 <= bottom - top <= NEAR_LINE_HEIGHTS * body.line_height + _PAD:
        return False
    if not all(
        _overlaps_across(head.side_box(side), body.side_box(side)) for side in (-1, 1)
    ):
        return False
    band = _union([head.cluster.bbox, body.cluster.bbox])
    return not any(
        top - _PAD < o.bbox.t
        and o.bbox.b < bottom + _PAD
        and _overlaps_across(o.bbox, band)
        for o in others
        if o.id not in (head.cluster.id, body.cluster.id)
    )


def _gutter(
    gap: ColumnGap,
    top: float,
    bottom: float,
    page_cells: Sequence[TextCell],
    height: float,
) -> BoundingBox:
    """The strip between the groups, extended over the lines above and below
    for as long as none crosses it and each is near the last."""
    reach = NEAR_LINE_HEIGHTS * height
    boxes = sorted((cell_box(cell) for cell in page_cells), key=lambda box: -box.b)
    for box in boxes:  # upward, nearest first
        if box.b > top + _PAD:
            continue
        if top - box.b > reach or gap.side_of(box) is None:
            break
        top = min(top, box.t)
    for box in sorted(boxes, key=lambda box: box.t):  # downward, nearest first
        if box.t < bottom - _PAD:
            continue
        if box.t - bottom > reach or gap.side_of(box) is None:
            break
        bottom = max(bottom, box.b)
    return BoundingBox(l=gap.left, t=top, r=gap.right, b=bottom)


def split_column_clusters(
    clusters: list[Cluster], page_cells: Sequence[TextCell], next_id: int
) -> tuple[list[Cluster], list[BoundingBox]]:
    """Split the clusters of one page that hold two columns of lines.

    Returns the clusters, each split one replaced by its left and its right
    piece (new ids from `next_id`), and the gutters of the splits as top-left
    boxes.
    """
    regions = {
        cluster.id: region
        for cluster in clusters
        if cluster.label in _BODY_LABELS | _HEADING_LABELS
        and (region := _region(cluster)) is not None
    }
    if not regions:
        return clusters, []

    split: list[_Region] = []
    for region in regions.values():
        if region.cluster.label not in _BODY_LABELS:
            continue
        others = [c for c in clusters if c.id != region.cluster.id]
        if (
            reads_as_sentences(region.left) and reads_as_sentences(region.right)
        ) or _beside_columns(region, others):
            split.append(region)

    gutters: list[BoundingBox] = []
    for body in list(split):
        gap, top = body.gap, body.cluster.bbox.t
        for head in regions.values():
            if head.cluster.label in _HEADING_LABELS and _heads(head, body, clusters):
                split.append(head)
                gap, top = head.gap.meet(body.gap) or gap, head.cluster.bbox.t
                break
        gutters.append(
            _gutter(gap, top, body.cluster.bbox.b, page_cells, body.line_height)
        )

    by_id = {region.cluster.id: region for region in split}
    out: list[Cluster] = []
    for cluster in clusters:
        region = by_id.get(cluster.id)
        if region is None:
            out.append(cluster)
            continue
        for cells in (region.left, region.right):
            out.append(
                Cluster(
                    id=next_id,
                    label=cluster.label,
                    bbox=_union(cell_box(c) for c in cells),
                    confidence=cluster.confidence,
                    cells=sorted(cells, key=lambda c: c.index),
                )
            )
            next_id += 1
    return out, gutters
