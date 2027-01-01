# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import itertools
import logging
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator

from docling_core.types.doc import BoundingBox, DocItemLabel, Size
from docling_core.types.doc.page import TextCell

from docling.datamodel.base_models import Cluster, Page
from docling.datamodel.pipeline_options import BaseLayoutPostprocessorOptions
from docling.datamodel.spatial import (
    BoundingBoxSpatialIndex,
    has_positive_area,
    ordered_bounding_box,
    ordered_bounds,
)

_log = logging.getLogger(__name__)


class UnionFind:
    """Efficient Union-Find data structure for grouping elements."""

    def __init__(self, elements):
        self.parent = {elem: elem for elem in elements}
        self.rank = dict.fromkeys(elements, 0)

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])  # Path compression
        return self.parent[x]

    def union(self, x, y):
        root_x, root_y = self.find(x), self.find(y)
        if root_x == root_y:
            return

        if self.rank[root_x] > self.rank[root_y]:
            self.parent[root_y] = root_x
        elif self.rank[root_x] < self.rank[root_y]:
            self.parent[root_x] = root_y
        else:
            self.parent[root_y] = root_x
            self.rank[root_x] += 1

    def get_groups(self) -> dict[int, list[int]]:
        """Returns groups as {root: [elements]}."""
        groups = defaultdict(list)
        for elem in self.parent:
            groups[self.find(elem)].append(elem)
        return groups


class SpatialClusterIndex:
    """Efficient spatial indexing for clusters using an R-tree."""

    def __init__(self, clusters: list[Cluster]):
        self.spatial_index = BoundingBoxSpatialIndex()
        self.clusters_by_id: dict[int, Cluster] = {}

        for cluster in clusters:
            self.add_cluster(cluster)

    def add_cluster(self, cluster: Cluster):
        self.spatial_index.insert(cluster.id, cluster.bbox)
        self.clusters_by_id[cluster.id] = cluster

    def remove_cluster(self, cluster: Cluster):
        self.spatial_index.delete(cluster.id, cluster.bbox)
        del self.clusters_by_id[cluster.id]

    def find_candidates(self, bbox: BoundingBox) -> set[int]:
        """Find cluster IDs whose bbox intersects ``bbox``.

        Every relation ``check_overlap`` accepts -- IoU or either containment
        ratio above a positive threshold -- requires a positive intersection
        area, so the R-tree query is already a superset of the pairs that can
        survive. Widening it further only adds candidates that are then
        rejected.
        """
        return set(self.spatial_index.intersection(bbox))

    def check_overlap(
        self,
        bbox1: BoundingBox,
        bbox2: BoundingBox,
        overlap_threshold: float,
        containment_threshold: float,
    ) -> bool:
        """Check if two bboxes overlap sufficiently."""
        bbox1 = ordered_bounding_box(bbox1)
        bbox2 = ordered_bounding_box(bbox2)
        if not has_positive_area(bbox1) or not has_positive_area(bbox2):
            return False

        iou = bbox1.intersection_over_union(bbox2)
        containment1 = bbox1.intersection_over_self(bbox2)
        containment2 = bbox2.intersection_over_self(bbox1)

        return (
            iou > overlap_threshold
            or containment1 > containment_threshold
            or containment2 > containment_threshold
        )


class LayoutPostprocessor:
    """Postprocesses layout predictions by cleaning up clusters and mapping cells."""

    # Cluster type-specific parameters for overlap resolution
    OVERLAP_PARAMS = {
        "regular": {"area_threshold": 1.3, "conf_threshold": 0.05},
        "picture": {"area_threshold": 2.0, "conf_threshold": 0.3},
        "wrapper": {"area_threshold": 2.0, "conf_threshold": 0.2},
    }

    CONTAINER_TYPES = {
        DocItemLabel.FORM,
        DocItemLabel.KEY_VALUE_REGION,
    }
    TABLE_TYPES = {
        DocItemLabel.TABLE,
        DocItemLabel.DOCUMENT_INDEX,
    }
    WRAPPER_TYPES = CONTAINER_TYPES.union(TABLE_TYPES)
    SPECIAL_TYPES = WRAPPER_TYPES.union({DocItemLabel.PICTURE})

    # Same-label lines that two boxes took in turns. See _reclaim_alternating_lines.
    ALTERNATING_LINE_LABELS = frozenset({DocItemLabel.TEXT, DocItemLabel.LIST_ITEM})
    # Majority of the line. A slight boundary overlap stays with its assignment.
    # In #5824 the paragraph box still covers 0.7758 of the line it should keep.
    ALTERNATING_LINE_COVERAGE = 0.5
    # Weak-box lines are distant when the space between them exceeds this
    # multiple of the page's normal line pitch. One skipped line is about
    # two pitches, so it stays one paragraph. Page 47 is many pitches apart.
    DISTANT_LINE_PITCH_FACTOR = 3.0

    CONFIDENCE_THRESHOLDS = {
        DocItemLabel.CAPTION: 0.5,
        DocItemLabel.FOOTNOTE: 0.5,
        DocItemLabel.FORMULA: 0.5,
        DocItemLabel.LIST_ITEM: 0.5,
        DocItemLabel.PAGE_FOOTER: 0.5,
        DocItemLabel.PAGE_HEADER: 0.5,
        DocItemLabel.PICTURE: 0.5,
        DocItemLabel.SECTION_HEADER: 0.45,
        DocItemLabel.TABLE: 0.5,
        DocItemLabel.TEXT: 0.5,  # 0.45,
        DocItemLabel.TITLE: 0.45,
        DocItemLabel.CODE: 0.45,
        DocItemLabel.CHECKBOX_SELECTED: 0.45,
        DocItemLabel.CHECKBOX_UNSELECTED: 0.45,
        DocItemLabel.FORM: 0.45,
        DocItemLabel.KEY_VALUE_REGION: 0.45,
        DocItemLabel.DOCUMENT_INDEX: 0.45,
    }

    LABEL_REMAPPING = {
        # DocItemLabel.DOCUMENT_INDEX: DocItemLabel.TABLE,
        DocItemLabel.TITLE: DocItemLabel.SECTION_HEADER,
    }

    def __init__(
        self,
        page: Page,
        clusters: list[Cluster],
        options: BaseLayoutPostprocessorOptions,
    ) -> None:
        """Initialize processor with page and clusters."""

        self.cells = page.cells
        self.page = page
        self.page_size = page.size
        self.all_clusters = clusters
        self.options = options
        self.regular_clusters = [
            c for c in clusters if c.label not in self.SPECIAL_TYPES
        ]
        self.special_clusters = [c for c in clusters if c.label in self.SPECIAL_TYPES]

        # Build spatial indices once
        self.regular_index = SpatialClusterIndex(self.regular_clusters)
        self.picture_index = SpatialClusterIndex(
            [c for c in self.special_clusters if c.label == DocItemLabel.PICTURE]
        )
        self.wrapper_index = SpatialClusterIndex(
            [c for c in self.special_clusters if c.label in self.WRAPPER_TYPES]
        )

    def postprocess(self) -> list[Cluster]:
        """Main processing pipeline."""
        self.regular_clusters = self._process_regular_clusters()
        self.special_clusters = self._process_special_clusters()

        # Remove regular clusters that are included in wrappers
        contained_ids = {
            child.id
            for wrapper in self.special_clusters
            if wrapper.label in self.TABLE_TYPES
            or wrapper.label == DocItemLabel.PICTURE
            for child in wrapper.children
        }
        self.regular_clusters = [
            c for c in self.regular_clusters if c.id not in contained_ids
        ]

        # Keep a deterministic assembly order. Semantic reading order is predicted later.
        final_clusters = self._sort_clusters(
            self.regular_clusters + self.special_clusters, mode="id"
        )

        # Conditionally process cells if not skipping cell assignment
        if not self.options.skip_cell_assignment:
            for cluster in final_clusters:
                cluster.cells = self._sort_cells(cluster.cells)
                # Also sort cells in children if any
                for child in cluster.children:
                    child.cells = self._sort_cells(child.cells)

            # parsed_page is absent when native cell extraction was skipped
            # (PagePreprocessingOptions.skip_cell_extraction); there are no
            # textline cells to write back in that case.
            if self.page.parsed_page is not None:
                self.page.parsed_page.textline_cells = self.cells
                self.page.parsed_page.has_lines = len(self.cells) > 0

        return final_clusters

    def _process_regular_clusters(self) -> list[Cluster]:
        """Process regular clusters with iterative refinement."""
        clusters = [
            c
            for c in self.regular_clusters
            if c.confidence >= self.CONFIDENCE_THRESHOLDS[c.label]
        ]

        # Apply label remapping
        for cluster in clusters:
            if cluster.label in self.LABEL_REMAPPING:
                cluster.label = self.LABEL_REMAPPING[cluster.label]

        # Conditionally assign cells to clusters
        if not self.options.skip_cell_assignment:
            new_cluster_ids = itertools.count(
                max((c.id for c in self.all_clusters), default=0) + 1
            )
            # Initial cell assignment
            clusters = self._assign_cells_to_clusters(clusters)
            # Near-ties can split one paragraph across two boxes. Put those lines back.
            self._reclaim_alternating_lines(clusters, new_cluster_ids)

            # Remove clusters with no cells (if keep_empty_clusters is False),
            # but always keep clusters with label DocItemLabel.FORMULA
            if not self.options.keep_empty_clusters:
                clusters = [
                    cluster
                    for cluster in clusters
                    if cluster.cells or cluster.label == DocItemLabel.FORMULA
                ]

            # Preserve orphan cells as ordinary text clusters. Their source-cell order is
            # only an assembly tie-break; the reading-order stage still orders them.
            unassigned = self._find_unassigned_cells(clusters)
            if unassigned and self.options.create_orphan_clusters:
                orphan_clusters = []
                for cell in unassigned:
                    conf = cell.confidence

                    orphan_clusters.append(
                        Cluster(
                            id=next(new_cluster_ids),
                            label=DocItemLabel.TEXT,
                            bbox=cell.to_bounding_box(),
                            confidence=conf,
                            cells=[cell],
                        )
                    )
                clusters.extend(orphan_clusters)

        # Iterative refinement
        prev_count = len(clusters) + 1
        for _ in range(3):  # Maximum 3 iterations
            if prev_count == len(clusters):
                break
            prev_count = len(clusters)

            # Resolve nested section headers before adjusting their bounding
            # boxes. Cell assignment can shrink nested headers so their original
            # overlap is no longer detectable.
            section_headers = [
                cluster
                for cluster in clusters
                if cluster.label == DocItemLabel.SECTION_HEADER
            ]
            if section_headers:
                resolved_headers = self._remove_overlapping_clusters(
                    section_headers, "regular"
                )
                header_ids = {cluster.id for cluster in section_headers}
                clusters = self._sort_clusters(
                    [c for c in clusters if c.id not in header_ids] + resolved_headers,
                    mode="id",
                )

            clusters = self._adjust_cluster_bboxes(clusters)
            clusters = self._remove_overlapping_clusters(clusters, "regular")

        return clusters

    def _process_special_clusters(self) -> list[Cluster]:
        special_clusters = [
            c
            for c in self.special_clusters
            if c.confidence >= self.CONFIDENCE_THRESHOLDS[c.label]
        ]

        # Calculate page area from known page size
        assert self.page_size is not None
        page_area = self.page_size.width * self.page_size.height
        if page_area > 0:
            # Filter out full-page pictures
            special_clusters = [
                cluster
                for cluster in special_clusters
                if not (
                    cluster.label == DocItemLabel.PICTURE
                    and cluster.bbox.area() / page_area > 0.90
                )
            ]

        picture_clusters = [
            c for c in special_clusters if c.label == DocItemLabel.PICTURE
        ]
        picture_clusters = self._remove_overlapping_clusters(
            picture_clusters, "picture"
        )

        table_clusters = [c for c in special_clusters if c.label in self.TABLE_TYPES]
        table_clusters = self._remove_overlapping_clusters(table_clusters, "wrapper")

        container_clusters = [
            c for c in special_clusters if c.label in self.CONTAINER_TYPES
        ]
        container_clusters = self._remove_overlapping_clusters(
            container_clusters, "wrapper"
        )

        special_clusters = self._handle_cross_type_overlaps(
            picture_clusters + table_clusters + container_clusters
        )
        picture_clusters = [
            cluster
            for cluster in special_clusters
            if cluster.label == DocItemLabel.PICTURE
        ]
        table_clusters = [
            cluster for cluster in special_clusters if cluster.label in self.TABLE_TYPES
        ]
        container_clusters = [
            cluster
            for cluster in special_clusters
            if cluster.label in self.CONTAINER_TYPES
        ]

        nested_clusters = table_clusters + picture_clusters
        for cluster in nested_clusters:
            children = [
                regular
                for regular in self.regular_clusters
                if regular.bbox.intersection_over_self(cluster.bbox) > 0.8
            ]
            self._set_cluster_children(cluster, children)

        parent_by_child_id = {}
        for child in nested_clusters:
            parents = [
                container
                for container in container_clusters
                if child.bbox.intersection_over_self(container.bbox) > 0.8
            ]
            if parents:
                parent = min(
                    parents,
                    key=lambda container: (
                        container.bbox.area(),
                        -container.confidence,
                        container.id,
                    ),
                )
                parent_by_child_id[child.id] = parent.id

        nested_regular_ids = {
            regular.id for child in nested_clusters for regular in child.children
        }
        parent_by_regular_id = {}
        for child in self.regular_clusters:
            if child.id in nested_regular_ids:
                continue
            parents = [
                container
                for container in container_clusters
                if child.bbox.intersection_over_self(container.bbox) > 0.8
            ]
            if parents:
                parent = min(
                    parents,
                    key=lambda container: (
                        container.bbox.area(),
                        -container.confidence,
                        container.id,
                    ),
                )
                parent_by_regular_id[child.id] = parent.id

        for container in container_clusters:
            nested_children = [
                child
                for child in nested_clusters
                if parent_by_child_id.get(child.id) == container.id
            ]
            direct_children = [
                regular
                for regular in self.regular_clusters
                if parent_by_regular_id.get(regular.id) == container.id
            ]
            self._set_cluster_children(container, direct_children + nested_children)

        return picture_clusters + table_clusters + container_clusters

    def _set_cluster_children(self, cluster: Cluster, children: list[Cluster]) -> None:
        if not children:
            return

        cluster.children = self._sort_clusters(children, mode="id")

        if cluster.label in self.CONTAINER_TYPES:
            cluster.bbox = BoundingBox(
                l=min(child.bbox.l for child in cluster.children),
                t=min(child.bbox.t for child in cluster.children),
                r=max(child.bbox.r for child in cluster.children),
                b=max(child.bbox.b for child in cluster.children),
            )

        if not self.options.skip_cell_assignment:
            cluster.cells = self._deduplicate_cells(
                [cell for child in cluster.children for cell in child.cells]
            )
            cluster.cells = self._sort_cells(cluster.cells)
        else:
            cluster.cells = []

    @staticmethod
    def _resolve_coincident_pairs(
        losers: list[Cluster],
        winners: list[Cluster],
        iou_threshold: float = 0.8,
        conf_tolerance: float = 0.1,
    ) -> set[int]:
        """Elect a winner for near-identical (loser, winner) label pairs.

        For each pair whose bboxes are near-identical (``IoU > iou_threshold``)
        AND whose confidences are within ``conf_tolerance`` of each other, the
        loser label is dropped so the winner label survives. Nothing else --
        containment, area, downstream behaviour -- is considered.

        Pairs outside this envelope (low IoU, or a clearly more confident
        loser) are left alone for other passes to handle.
        """
        to_drop: set[int] = set()
        for loser in losers:
            for winner in winners:
                if loser.bbox.intersection_over_union(winner.bbox) <= iou_threshold:
                    continue
                if (loser.confidence - winner.confidence) < conf_tolerance:
                    to_drop.add(loser.id)
                    break
        return to_drop

    def _handle_cross_type_overlaps(self, special_clusters) -> list[Cluster]:
        """Elect a winner for cross-type label pairs at near-identical bboxes.

        The layout model can emit the same grounded region under several
        labels. When two labels sit at near-identical bboxes with similar
        confidence, this step picks the label carrying the richer downstream
        semantic. Anything outside that envelope is out of scope here.

        | pair                                | loser     | winner                 |
        |-------------------------------------|-----------|------------------------|
        | TABLE vs DOCUMENT_INDEX             | TABLE     | DOCUMENT_INDEX         |
        | PICTURE vs TABLE / DOC_INDEX        | PICTURE   | TABLE / DOCUMENT_INDEX |
        | FORM / KVR vs TABLE / DOC / PICTURE | container | structured element     |
        """
        tables = [c for c in special_clusters if c.label == DocItemLabel.TABLE]
        doc_indices = [
            c for c in special_clusters if c.label == DocItemLabel.DOCUMENT_INDEX
        ]
        pictures = [c for c in special_clusters if c.label == DocItemLabel.PICTURE]
        containers = [c for c in special_clusters if c.label in self.CONTAINER_TYPES]

        clusters_to_remove: set[int] = set()
        clusters_to_remove |= self._resolve_coincident_pairs(tables, doc_indices)
        clusters_to_remove |= self._resolve_coincident_pairs(
            pictures, tables + doc_indices
        )
        surviving_structured = [
            c for c in tables + doc_indices + pictures if c.id not in clusters_to_remove
        ]
        clusters_to_remove |= self._resolve_coincident_pairs(
            containers, surviving_structured
        )

        return [c for c in special_clusters if c.id not in clusters_to_remove]

    def _should_prefer_cluster(
        self, candidate: Cluster, other: Cluster, params: dict
    ) -> bool:
        """Determine if candidate cluster should be preferred over other cluster based on rules.
        Returns True if candidate should be preferred, False if not."""

        # Rule 1: LIST_ITEM vs TEXT
        if (
            candidate.label == DocItemLabel.LIST_ITEM
            and other.label == DocItemLabel.TEXT
        ):
            # Check if areas are similar (within 20% of each other)
            area_ratio = candidate.bbox.area() / other.bbox.area()
            area_similarity = abs(1 - area_ratio) < 0.2
            if area_similarity:
                return True

        # Rule 2: CODE vs others
        if candidate.label == DocItemLabel.CODE:
            # Calculate how much of the other cluster is contained within the CODE cluster
            containment = other.bbox.intersection_over_self(candidate.bbox)
            if containment > 0.8:  # other is 80% contained within CODE
                return True

        # If no label-based rules matched, fall back to area/confidence thresholds
        area_ratio = candidate.bbox.area() / other.bbox.area()
        conf_diff = other.confidence - candidate.confidence

        if (
            area_ratio <= params["area_threshold"]
            and conf_diff > params["conf_threshold"]
        ):
            return False

        return True  # Default to keeping candidate if no rules triggered rejection

    def _select_best_cluster_from_group(
        self,
        group_clusters: list[Cluster],
        params: dict,
    ) -> Cluster:
        """Select best cluster from a group of overlapping clusters based on all rules."""
        current_best = None

        for candidate in group_clusters:
            should_select = True

            for other in group_clusters:
                if other == candidate:
                    continue

                if not self._should_prefer_cluster(candidate, other, params):
                    should_select = False
                    break

            if should_select:
                if current_best is None:
                    current_best = candidate
                else:
                    # If both clusters pass rules, prefer the larger one unless confidence differs significantly
                    if (
                        candidate.bbox.area() > current_best.bbox.area()
                        and current_best.confidence - candidate.confidence
                        <= params["conf_threshold"]
                    ):
                        current_best = candidate

        return current_best if current_best else group_clusters[0]

    def _remove_overlapping_clusters(
        self,
        clusters: list[Cluster],
        cluster_type: str,
        overlap_threshold: float = 0.8,
        containment_threshold: float = 0.8,
    ) -> list[Cluster]:
        if not clusters:
            return []

        spatial_index = (
            self.regular_index
            if cluster_type == "regular"
            else self.picture_index
            if cluster_type == "picture"
            else self.wrapper_index
        )

        # Map of currently valid clusters
        valid_clusters = {c.id: c for c in clusters}
        uf = UnionFind(valid_clusters.keys())
        params = self.OVERLAP_PARAMS[cluster_type]

        for cluster in clusters:
            candidates = spatial_index.find_candidates(cluster.bbox)
            candidates &= valid_clusters.keys()  # Only keep existing candidates
            candidates.discard(cluster.id)

            for other_id in candidates:
                if spatial_index.check_overlap(
                    cluster.bbox,
                    valid_clusters[other_id].bbox,
                    overlap_threshold,
                    containment_threshold,
                ):
                    uf.union(cluster.id, other_id)

        result = []
        for group in uf.get_groups().values():
            if len(group) == 1:
                result.append(valid_clusters[group[0]])
                continue

            group_clusters = [valid_clusters[cid] for cid in group]
            best = self._select_best_cluster_from_group(group_clusters, params)

            # Simple cell merging - no special cases
            for cluster in group_clusters:
                if cluster != best:
                    best.cells.extend(cluster.cells)

            best.cells = self._deduplicate_cells(best.cells)
            best.cells = self._sort_cells(best.cells)
            result.append(best)

        return result

    def _select_best_cluster(
        self,
        clusters: list[Cluster],
        area_threshold: float,
        conf_threshold: float,
    ) -> Cluster:
        """Iteratively select best cluster based on area and confidence thresholds."""
        current_best = None
        for candidate in clusters:
            should_select = True
            for other in clusters:
                if other == candidate:
                    continue

                area_ratio = candidate.bbox.area() / other.bbox.area()
                conf_diff = other.confidence - candidate.confidence

                if area_ratio <= area_threshold and conf_diff > conf_threshold:
                    should_select = False
                    break

            if should_select:
                if current_best is None or (
                    candidate.bbox.area() > current_best.bbox.area()
                    and current_best.confidence - candidate.confidence <= conf_threshold
                ):
                    current_best = candidate

        return current_best if current_best else clusters[0]

    def _deduplicate_cells(self, cells: list[TextCell]) -> list[TextCell]:
        """Ensure each cell appears only once, maintaining order of first appearance."""
        seen_ids = set()
        unique_cells = []
        for cell in cells:
            if cell.index not in seen_ids:
                seen_ids.add(cell.index)
                unique_cells.append(cell)
        return unique_cells

    def _assign_cells_to_clusters(
        self, clusters: list[Cluster], min_overlap: float = 0.2
    ) -> list[Cluster]:
        """Assign cells to best overlapping cluster."""
        for cluster in clusters:
            cluster.cells = []

        cluster_by_id = {cluster.id: cluster for cluster in clusters}
        cluster_ids = set(cluster_by_id)
        cluster_order = {cluster.id: order for order, cluster in enumerate(clusters)}
        cluster_index = SpatialClusterIndex(clusters)

        for cell in self.cells:
            if not cell.text.strip():
                continue

            cell_bbox = cell.rect.to_bounding_box()
            if cell_bbox.area() <= 0:
                continue

            best_overlap = min_overlap
            best_cluster = None
            candidate_ids = cluster_index.find_candidates(cell_bbox) & cluster_ids

            for cluster_id in sorted(candidate_ids, key=cluster_order.__getitem__):
                cluster = cluster_by_id[cluster_id]

                overlap_ratio = cell_bbox.intersection_over_self(
                    ordered_bounding_box(cluster.bbox)
                )
                if overlap_ratio > best_overlap:
                    best_overlap = overlap_ratio
                    best_cluster = cluster

            if best_cluster is not None:
                best_cluster.cells.append(cell)

        # Deduplicate cells in each cluster after assignment
        for cluster in clusters:
            cluster.cells = self._deduplicate_cells(cluster.cells)

        return clusters

    def _reclaim_alternating_lines(
        self, clusters: list[Cluster], new_cluster_ids: Iterator[int]
    ) -> None:
        """Give interrupted lines back to the more confident text or list item.

        ``_assign_cells_to_clusters`` selects the box that covers the largest
        part of a line and, on a tie, the earlier box. It does not use
        confidence. Two predictions of one paragraph can therefore take its
        lines in turns, and each prediction becomes its own item.

        1. Interleaving. In source order, two successive lines of one box
           with another box of the same label between them form a bracket.
           The lines involved are those two lines and the interrupting lines
           between them. The less confident box of that pair gives up its
           involved lines that the other box still covers. These claims stop
           at the bracket. One handoff between two contiguous blocks has no
           line between it, so it makes no interleaving claim.

        2. Distant tails. A weak box that owns only isolated lines gives each
           line to a different, more confident box when the lines are farther
           apart than normal line spacing and the box between them overlaps
           the weak box. A neighbor that only separates the lines in source
           order does not qualify, so one real paragraph keeps its first line.

        3. Trailing runs. Before splitting the remaining runs of a box that
           gave up lines, join a run to the preceding, stronger box when it
           continues that box's last line near the bottom of the prediction.
        """
        groups: dict[DocItemLabel, list[Cluster]] = defaultdict(list)
        for cluster in clusters:
            if cluster.label in self.ALTERNATING_LINE_LABELS and cluster.cells:
                groups[cluster.label].append(cluster)

        for group in groups.values():
            clusters.extend(self._reclaim_alternating_group(group, new_cluster_ids))

    def _reclaim_alternating_group(
        self, group: list[Cluster], new_cluster_ids: Iterator[int]
    ) -> list[Cluster]:
        sequence = self._lines_in_source_order(group)
        if len(sequence) < 3:
            return []

        claims = self._alternating_line_claims(group, sequence)
        if not claims:
            return []

        source_ids = {cluster.id for cell, cluster in sequence if cell.index in claims}
        reassigned = (
            claims.get(cell.index, (cell, cluster)) for cell, cluster in sequence
        )
        ordered_runs: list[tuple[Cluster, list[TextCell]]] = []
        for _, run in itertools.groupby(reassigned, key=lambda item: item[1].id):
            first_cell, owner = next(run)
            cells = [first_cell]
            cells.extend(cell for cell, _ in run)
            ordered_runs.append((owner, cells))
        runs_by_owner = self._join_trailing_runs(ordered_runs, source_ids)

        # A cluster that gave up lines may still span separate text blocks.
        # Split its remaining runs so its bbox does not span the text between them.
        fragments: list[Cluster] = []
        for cluster in group:
            runs = runs_by_owner[cluster.id]
            if cluster.id not in source_ids or len(runs) < 2:
                cluster.cells = self._deduplicate_cells(
                    [cell for run in runs for cell in run]
                )
                continue

            self.regular_index.remove_cluster(cluster)
            cluster.cells = self._deduplicate_cells(runs[0])
            split_clusters = [
                cluster.model_copy(
                    update={
                        "id": next(new_cluster_ids),
                        "cells": self._deduplicate_cells(run),
                        "children": [],
                    }
                )
                for run in runs[1:]
            ]
            for fragment in self._adjust_cluster_bboxes([cluster, *split_clusters]):
                self.regular_index.add_cluster(fragment)
            fragments.extend(split_clusters)
        return fragments

    def _join_trailing_runs(
        self, runs: list[tuple[Cluster, list[TextCell]]], source_ids: set[int]
    ) -> dict[int, list[list[TextCell]]]:
        """Keep a trailing run with its paragraph when the weak box would split."""
        run_counts = Counter(owner.id for owner, _ in runs)
        split_ids = {owner_id for owner_id in source_ids if run_counts[owner_id] > 1}
        preceding_indexes: dict[int, int] = {}
        if split_ids:
            page_cells = self._sort_cells(
                [cell for cell in self.cells if cell.text.strip()]
            )
            preceding_indexes = {
                cell.index: prev.index for prev, cell in itertools.pairwise(page_cells)
            }

        runs_by_owner: dict[int, list[list[TextCell]]] = defaultdict(list)
        previous: tuple[Cluster, list[TextCell]] | None = None
        for owner, cells in runs:
            if previous is not None and owner.id in split_ids:
                destination, preceding_run = previous
                preceding = preceding_run[-1]
                pairs = itertools.pairwise(itertools.chain((preceding,), cells))
                is_adjacent = all(
                    preceding_indexes.get(cell.index) == prev.index
                    for prev, cell in pairs
                )
                if is_adjacent and self._continues_paragraph(
                    owner, destination, preceding, cells
                ):
                    preceding_run.extend(cells)
                    continue
            runs_by_owner[owner.id].append(cells)
            previous = owner, cells
        return runs_by_owner

    def _continues_paragraph(
        self,
        source: Cluster,
        destination: Cluster,
        preceding: TextCell,
        cells: list[TextCell],
    ) -> bool:
        if destination.confidence <= source.confidence:
            return False

        box = ordered_bounding_box(destination.bbox)
        if box.intersection_over_self(ordered_bounding_box(source.bbox)) <= 0.5:
            return False

        previous = ordered_bounding_box(preceding.to_bounding_box())
        line_boxes = [ordered_bounding_box(cell.to_bounding_box()) for cell in cells]
        pitch = line_boxes[0].t - previous.t
        # The run must end within one line pitch of the predicted bottom.
        if abs(line_boxes[-1].b - box.b) > pitch:
            return False

        for line in line_boxes:
            if not (box.l <= line.l < line.r <= box.r):
                return False
            # The line must sit mostly inside the box. A line that starts below
            # it is the first line of the next paragraph, not a trailing one.
            if (line.t + line.b) / 2 > box.b:
                return False
            # A following line starts below the last one, with at most a line
            # height of whitespace between them.
            if not (0 <= line.t - previous.b <= previous.b - previous.t):
                return False
            previous = line
        return True

    def _lines_in_source_order(
        self, group: list[Cluster]
    ) -> list[tuple[TextCell, Cluster]]:
        sequence = [(cell, cluster) for cluster in group for cell in cluster.cells]
        sequence.sort(key=lambda item: item[0].index)
        return sequence

    def _alternating_line_claims(
        self,
        group: list[Cluster],
        sequence: list[tuple[TextCell, Cluster]],
    ) -> dict[int, tuple[TextCell, Cluster]]:
        """Pick at most one destination per line.

        The destination must intersect the line. Higher confidence wins,
        then greater coverage, then the lower cluster id.
        """
        # Geometry first. Disjoint boxes never become pairs, so a page of
        # separate columns does not scan every gap.
        spatial_index = SpatialClusterIndex(group)
        partners = self._intersecting_partner_ids(group, spatial_index)
        offers = self._interleaved_line_offers(sequence, partners)
        offers.extend(self._distant_tail_offers(sequence, spatial_index))
        if not offers:
            return {}

        best: dict[int, tuple[tuple[float, float, int], TextCell, Cluster]] = {}
        for cell, source, destination in offers:
            claim = self._alternating_claim_key(
                cell, source, destination, spatial_index
            )
            if claim is None:
                continue
            current = best.get(cell.index)
            if current is None or claim > current[0]:
                best[cell.index] = (claim, cell, destination)
        return {
            index: (cell, destination) for index, (_, cell, destination) in best.items()
        }

    def _alternating_claim_key(
        self,
        cell: TextCell,
        source: Cluster,
        destination: Cluster,
        spatial_index: SpatialClusterIndex,
    ) -> tuple[float, float, int] | None:
        if destination.id == source.id or destination.confidence <= source.confidence:
            return None

        cell_bbox = cell.rect.to_bounding_box()
        if cell_bbox.area() <= 0:
            return None
        # Boxes that miss the line cannot cover it. Skip the coverage math.
        if destination.id not in spatial_index.find_candidates(cell_bbox):
            return None

        coverage = cell_bbox.intersection_over_self(
            ordered_bounding_box(destination.bbox)
        )
        if coverage <= self.ALTERNATING_LINE_COVERAGE:
            return None
        return (destination.confidence, coverage, -destination.id)

    def _intersecting_partner_ids(
        self,
        group: list[Cluster],
        spatial_index: SpatialClusterIndex,
    ) -> dict[int, set[int]]:
        """Same-label boxes whose bboxes meet. The index already is one label."""
        partners: dict[int, set[int]] = {}
        for cluster in group:
            hits = spatial_index.find_candidates(cluster.bbox)
            hits.discard(cluster.id)
            partners[cluster.id] = hits
        return partners

    def _interleaved_line_offers(
        self,
        sequence: list[tuple[TextCell, Cluster]],
        partners: dict[int, set[int]],
    ) -> list[tuple[TextCell, Cluster, Cluster]]:
        """Offers for lines that sit in an interleaving bracket."""
        involved = self._interleaved_line_indexes(sequence, partners)
        if not involved:
            return []

        cluster_by_id: dict[int, Cluster] = {}
        cell_by_index: dict[int, TextCell] = {}
        owner_by_index: dict[int, Cluster] = {}
        for cell, cluster in sequence:
            cluster_by_id[cluster.id] = cluster
            cell_by_index[cell.index] = cell
            owner_by_index[cell.index] = cluster

        offers: list[tuple[TextCell, Cluster, Cluster]] = []
        for (left_id, right_id), indexes in involved.items():
            left = cluster_by_id[left_id]
            right = cluster_by_id[right_id]
            if left.confidence == right.confidence:
                continue
            if left.confidence > right.confidence:
                winner, loser = left, right
            else:
                winner, loser = right, left
            for index in indexes:
                if owner_by_index[index].id != loser.id:
                    continue
                offers.append((cell_by_index[index], loser, winner))
        return offers

    def _interleaved_line_indexes(
        self,
        sequence: list[tuple[TextCell, Cluster]],
        partners: dict[int, set[int]],
    ) -> dict[tuple[int, int], set[int]]:
        """Indexes that form each interleaving pair.

        One forward pass records, for each box, the gap between its
        successive lines. A gap is scanned only when the box meets another
        box on the page. The pair's involved lines are the bracket's two
        ends and the interrupting lines. A later contiguous run of the
        wider box is outside every bracket, so it is not involved.
        """
        involved: dict[tuple[int, int], set[int]] = defaultdict(set)
        last_pos: dict[int, int] = {}
        for pos, (cell, cluster) in enumerate(sequence):
            previous = last_pos.get(cluster.id)
            last_pos[cluster.id] = pos
            if previous is None or pos <= previous + 1:
                continue
            partner_ids = partners.get(cluster.id)
            if not partner_ids:
                continue

            intruder_indexes: dict[int, list[int]] = defaultdict(list)
            for mid_cell, mid_cluster in sequence[previous + 1 : pos]:
                if mid_cluster.id == cluster.id or mid_cluster.id not in partner_ids:
                    continue
                intruder_indexes[mid_cluster.id].append(mid_cell.index)

            opening = sequence[previous][0].index
            closing = cell.index
            for intruder_id, indexes in intruder_indexes.items():
                pair = (
                    (cluster.id, intruder_id)
                    if cluster.id < intruder_id
                    else (intruder_id, cluster.id)
                )
                bucket = involved[pair]
                bucket.add(opening)
                bucket.add(closing)
                bucket.update(indexes)
        return involved

    def _distant_tail_offers(
        self,
        sequence: list[tuple[TextCell, Cluster]],
        spatial_index: SpatialClusterIndex,
    ) -> list[tuple[TextCell, Cluster, Cluster]]:
        """Isolated lines of a weak box return to the paragraphs that hold them.

        Page 47 of #5824: a weak box owns only the last line of two
        paragraphs, hundreds of points apart. Source order alone is not
        enough. The lines must be farther apart than normal line spacing,
        each must lie in a different more confident box, and every box
        between them must overlap the weak box.
        """
        isolated = self._isolated_line_owner_ids(sequence)
        if not isolated:
            return []
        pitch = self._median_line_pitch(sequence)
        if pitch <= 0:
            return []

        cluster_by_id: dict[int, Cluster] = {}
        cells_by_owner: dict[int, list[TextCell]] = defaultdict(list)
        for cell, cluster in sequence:
            cluster_by_id[cluster.id] = cluster
            cells_by_owner[cluster.id].append(cell)

        offers: list[tuple[TextCell, Cluster, Cluster]] = []
        for owner_id in isolated:
            cluster = cluster_by_id[owner_id]
            cells = cells_by_owner[owner_id]
            if not self._lines_exceed_normal_spacing(cells, pitch):
                continue
            if not self._gap_owners_overlap_box(sequence, cluster, spatial_index):
                continue
            paired = self._distinct_stronger_containers(
                cells, cluster, cluster_by_id, spatial_index
            )
            if paired is None:
                continue
            for cell, destination in paired:
                offers.append((cell, cluster, destination))
        return offers

    def _median_line_pitch(self, sequence: list[tuple[TextCell, Cluster]]) -> float:
        """Median top-to-top distance of lines that do not share a band."""
        lows: list[float] = []
        for cell, _cluster in sequence:
            _left, low, _right, high = ordered_bounds(cell.rect.to_bounding_box())
            if high <= low:
                continue
            lows.append(low)
        if len(lows) < 2:
            return 0.0
        lows.sort()
        pitches = [nxt - prev for prev, nxt in itertools.pairwise(lows) if nxt > prev]
        if not pitches:
            return 0.0
        pitches.sort()
        return pitches[len(pitches) // 2]

    def _lines_exceed_normal_spacing(self, cells: list[TextCell], pitch: float) -> bool:
        lows: list[float] = []
        for cell in cells:
            _left, low, _right, high = ordered_bounds(cell.rect.to_bounding_box())
            if high <= low:
                continue
            lows.append(low)
        if len(lows) < 2:
            return False
        lows.sort()
        limit = self.DISTANT_LINE_PITCH_FACTOR * pitch
        return all(nxt - prev > limit for prev, nxt in itertools.pairwise(lows))

    def _gap_owners_overlap_box(
        self,
        sequence: list[tuple[TextCell, Cluster]],
        cluster: Cluster,
        spatial_index: SpatialClusterIndex,
    ) -> bool:
        """The boxes between this box's lines are the same label and meet it.

        The caller already grouped by label. A column neighbor can still
        sit between two lines in source order without meeting this box.
        """
        partners = spatial_index.find_candidates(cluster.bbox)
        partners.discard(cluster.id)
        if not partners:
            return False

        positions = [
            pos for pos, item in enumerate(sequence) if item[1].id == cluster.id
        ]
        saw_intruder = False
        for left, right in itertools.pairwise(positions):
            for mid in range(left + 1, right):
                intruder = sequence[mid][1]
                if intruder.id == cluster.id:
                    continue
                if intruder.label != cluster.label or intruder.id not in partners:
                    return False
                saw_intruder = True
        return saw_intruder

    def _distinct_stronger_containers(
        self,
        cells: list[TextCell],
        source: Cluster,
        cluster_by_id: dict[int, Cluster],
        spatial_index: SpatialClusterIndex,
    ) -> list[tuple[TextCell, Cluster]] | None:
        """Each line lies in a different more confident box, or none do."""
        paired: list[tuple[TextCell, Cluster]] = []
        seen: set[int] = set()
        for cell in cells:
            container = self._stronger_container(
                cell, source, cluster_by_id, spatial_index
            )
            if container is None or container.id in seen:
                return None
            seen.add(container.id)
            paired.append((cell, container))
        return paired

    def _stronger_container(
        self,
        cell: TextCell,
        source: Cluster,
        cluster_by_id: dict[int, Cluster],
        spatial_index: SpatialClusterIndex,
    ) -> Cluster | None:
        cell_bbox = cell.rect.to_bounding_box()
        if cell_bbox.area() <= 0:
            return None

        best: Cluster | None = None
        best_key: tuple[float, float, int] | None = None
        for other_id in spatial_index.find_candidates(cell_bbox):
            other = cluster_by_id.get(other_id)
            if other is None or other.id == source.id:
                continue
            if other.confidence <= source.confidence:
                continue
            coverage = cell_bbox.intersection_over_self(
                ordered_bounding_box(other.bbox)
            )
            if coverage <= self.ALTERNATING_LINE_COVERAGE:
                continue
            key = (other.confidence, coverage, -other.id)
            if best_key is None or key > best_key:
                best = other
                best_key = key
        return best

    def _isolated_line_owner_ids(
        self, sequence: list[tuple[TextCell, Cluster]]
    ) -> set[int]:
        """Owners whose every source-order run is one separated line."""
        run_count: dict[int, int] = defaultdict(int)
        longest_run: dict[int, int] = defaultdict(int)
        start = 0
        for pos in range(1, len(sequence) + 1):
            same_owner = (
                pos < len(sequence) and sequence[pos][1].id == sequence[start][1].id
            )
            if same_owner:
                continue
            owner_id = sequence[start][1].id
            length = pos - start
            run_count[owner_id] += 1
            if length > longest_run[owner_id]:
                longest_run[owner_id] = length
            start = pos
        return {
            owner_id
            for owner_id, count in run_count.items()
            if count >= 2 and longest_run[owner_id] == 1
        }

    def _find_unassigned_cells(self, clusters: list[Cluster]) -> list[TextCell]:
        """Find cells not assigned to any cluster."""
        assigned = {cell.index for cluster in clusters for cell in cluster.cells}
        return [
            cell
            for cell in self.cells
            if cell.index not in assigned and cell.text.strip()
        ]

    def _adjust_cluster_bboxes(self, clusters: list[Cluster]) -> list[Cluster]:
        """Adjust cluster bounding boxes to contain their cells."""
        for cluster in clusters:
            if not cluster.cells:
                continue

            cells_bbox = BoundingBox(
                l=min(cell.rect.to_bounding_box().l for cell in cluster.cells),
                t=min(cell.rect.to_bounding_box().t for cell in cluster.cells),
                r=max(cell.rect.to_bounding_box().r for cell in cluster.cells),
                b=max(cell.rect.to_bounding_box().b for cell in cluster.cells),
            )

            if cluster.label in {
                DocItemLabel.TABLE,
                DocItemLabel.CHECKBOX_SELECTED,
                DocItemLabel.CHECKBOX_UNSELECTED,
            }:
                # For tables, take union of current bbox and cells bbox; a
                # checkbox keeps its drawn box, which holds no text cell
                cluster.bbox = BoundingBox(
                    l=min(cluster.bbox.l, cells_bbox.l),
                    t=min(cluster.bbox.t, cells_bbox.t),
                    r=max(cluster.bbox.r, cells_bbox.r),
                    b=max(cluster.bbox.b, cells_bbox.b),
                )
            else:
                cluster.bbox = cells_bbox

        return clusters

    def _sort_cells(self, cells: list[TextCell]) -> list[TextCell]:
        """Sort cells by their source/parser index."""
        return sorted(cells, key=lambda c: c.index)

    def _sort_clusters(
        self, clusters: list[Cluster], mode: str = "id"
    ) -> list[Cluster]:
        """Sort clusters for deterministic layout-stage storage."""
        if mode == "id":  # Source-cell order, with geometry for empty/tied clusters.
            return sorted(
                clusters,
                key=lambda cluster: (
                    (
                        min(cell.index for cell in cluster.cells)
                        if cluster.cells
                        else sys.maxsize
                    ),
                    cluster.bbox.t,
                    cluster.bbox.l,
                ),
            )
        elif mode == "tblr":  # Sort top-to-bottom, then left-to-right ("row first")
            return sorted(
                clusters, key=lambda cluster: (cluster.bbox.t, cluster.bbox.l)
            )
        elif mode == "lrtb":  # Sort left-to-right, then top-to-bottom ("column first")
            return sorted(
                clusters, key=lambda cluster: (cluster.bbox.l, cluster.bbox.t)
            )
        else:
            return clusters
