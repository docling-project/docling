# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import copy
import logging
import math
import re
import time
from dataclasses import dataclass, field
from functools import cmp_to_key
from itertools import islice, takewhile
from typing import ClassVar, Dict, Iterable, List, Literal, Set, Tuple

from docling_core.types.doc.base import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.document import RefItem
from docling_core.types.doc.labels import DocItemLabel

_RTREE_IMPORT_ERROR: ImportError | None = None
try:  # pragma: no cover - import-time guard
    from rtree import index as rtree_index
except ImportError as e:  # pragma: no cover - import-time guard
    _RTREE_IMPORT_ERROR = e

_INSTALL_HINT = (
    "The 'rtree' package is required for rule-based reading order. "
    "Install it with `pip install 'docling-slim[convert-core]'`."
)

_log = logging.getLogger(__name__)


class PageElement(BoundingBox):
    eps: float = 1.0e-3

    cid: int
    ref: RefItem = RefItem(cref="#")  # type: ignore

    text: str = ""

    page_no: int
    page_size: Size

    label: DocItemLabel

    def __str__(self):
        return f"{self.cid:6.2f}\t{self.label!s:<10}\t{self.l:6.2f}, {self.b:6.2f}, {self.r:6.2f}, {self.t:6.2f}"

    def __lt__(self, other):
        if self.page_no == other.page_no:
            if self.overlaps_horizontally(other):
                return self.b > other.b
            else:
                return self.l < other.l
        else:
            return self.page_no < other.page_no

    def follows_maintext_order(self, rhs) -> bool:
        return self.cid + 1 == rhs.cid


class SeparatorElement(BoundingBox):
    """Transient page rule used only while constructing the reading-order graph."""

    cid: int
    page_no: int
    page_size: Size
    orientation: Literal["horizontal", "vertical"]

    def __lt__(self, other) -> bool:
        if self.page_no == other.page_no:
            if self.overlaps_horizontally(other):
                return self.b > other.b
            return self.l < other.l
        return self.page_no < other.page_no

    def follows_maintext_order(self, rhs) -> bool:
        return False


ReadingOrderNode = PageElement | SeparatorElement


def _is_horizontal_separator(element: ReadingOrderNode) -> bool:
    return isinstance(element, SeparatorElement) and element.orientation == "horizontal"


_MIN_HORIZONTAL_SEPARATOR_LENGTH_NORM = 0.08
_MIN_VERTICAL_SEPARATOR_LENGTH_NORM = 0.05
_MAX_FILLED_RULE_THICKNESS = 3.5
_SEPARATOR_MERGE_TOLERANCE = 1.0
_AXIS_ALIGNMENT_TOLERANCE = 1.0e-3
# Upper bound on raw separator candidates per page. Merging is quadratic in
# the candidate count, and pages whose vector geometry yields tens of
# thousands of tiny segments (e.g. seat maps drawn as small rectangles) can
# never produce trustworthy page separators. Above this count the page is
# skipped: reading order falls back to the pre-separator behavior.
_MAX_SEPARATOR_CANDIDATES = 5000


def _as_bottom_left_box(bbox: BoundingBox, page_size: Size) -> BoundingBox:
    return bbox.to_bottom_left_origin(page_height=page_size.height)


def _candidate_separator(
    bbox: BoundingBox,
    *,
    page_no: int,
    page_size: Size,
    allow_thickness: bool,
) -> SeparatorElement | None:
    box = _as_bottom_left_box(bbox, page_size)
    max_thickness = (
        _MAX_FILLED_RULE_THICKNESS if allow_thickness else _AXIS_ALIGNMENT_TOLERANCE
    )
    horizontal = box.height <= max_thickness and box.width > box.height
    vertical = box.width <= max_thickness and box.height > box.width

    if horizontal:
        left = max(0.0, box.l)
        right = min(page_size.width, box.r)
        if left >= right:
            return None
        y = (box.b + box.t) / 2
        return SeparatorElement(
            cid=0,
            page_no=page_no,
            page_size=page_size,
            orientation="horizontal",
            l=left,
            r=right,
            b=y,
            t=y,
            coord_origin=CoordOrigin.BOTTOMLEFT,
        )
    if vertical:
        bottom = max(0.0, box.b)
        top = min(page_size.height, box.t)
        if bottom >= top:
            return None
        x = (box.l + box.r) / 2
        return SeparatorElement(
            cid=0,
            page_no=page_no,
            page_size=page_size,
            orientation="vertical",
            l=x,
            r=x,
            b=bottom,
            t=top,
            coord_origin=CoordOrigin.BOTTOMLEFT,
        )
    return None


def _separator_is_long_enough(separator: SeparatorElement) -> bool:
    if separator.orientation == "horizontal":
        return separator.r - separator.l >= (
            _MIN_HORIZONTAL_SEPARATOR_LENGTH_NORM * separator.page_size.width
        )
    return separator.t - separator.b >= (
        _MIN_VERTICAL_SEPARATOR_LENGTH_NORM * separator.page_size.height
    )


def _merge_separator_candidates(
    candidates: list[SeparatorElement],
    *,
    deadline: float | None = None,
) -> list[SeparatorElement]:
    # A merge widens its target, which can make it mergeable with a separator
    # kept earlier in the pass. Repeat until stable: two zero-height
    # separators left overlapping at the same height would each count as
    # strictly above the other and form a cycle in the ordering graph.
    while True:
        if deadline is not None and time.monotonic() > deadline:
            _log.warning(
                "Aborting separator candidate merge: document time budget "
                "exhausted. Returning no separators for this page."
            )
            return []
        merged = _merge_separator_candidates_once(candidates)
        if len(merged) == len(candidates):
            return merged
        candidates = merged


def _merge_separator_candidates_once(
    candidates: list[SeparatorElement],
) -> list[SeparatorElement]:
    merged: list[SeparatorElement] = []
    ordered = sorted(
        candidates,
        key=lambda item: (
            item.orientation,
            item.b if item.orientation == "horizontal" else item.l,
            item.l if item.orientation == "horizontal" else item.b,
        ),
    )
    for candidate in ordered:
        match = next(
            (
                item
                for item in merged
                if _separator_candidates_can_merge(item, candidate)
            ),
            None,
        )
        if match is None:
            merged.append(candidate)
            continue

        if candidate.orientation == "horizontal":
            y = (match.b + candidate.b) / 2
            match.l = min(match.l, candidate.l)
            match.r = max(match.r, candidate.r)
            match.b = y
            match.t = y
        else:
            x = (match.l + candidate.l) / 2
            match.b = min(match.b, candidate.b)
            match.t = max(match.t, candidate.t)
            match.l = x
            match.r = x
    return merged


def _separator_candidates_can_merge(
    lhs: SeparatorElement, rhs: SeparatorElement
) -> bool:
    if lhs.orientation != rhs.orientation:
        return False
    if lhs.orientation == "horizontal":
        return (
            abs(lhs.b - rhs.b) <= _SEPARATOR_MERGE_TOLERANCE
            and rhs.l <= lhs.r + _SEPARATOR_MERGE_TOLERANCE
            and lhs.l <= rhs.r + _SEPARATOR_MERGE_TOLERANCE
        )
    return (
        abs(lhs.l - rhs.l) <= _SEPARATOR_MERGE_TOLERANCE
        and rhs.b <= lhs.t + _SEPARATOR_MERGE_TOLERANCE
        and lhs.b <= rhs.t + _SEPARATOR_MERGE_TOLERANCE
    )


def _separator_crosses_content(
    separator: SeparatorElement, page_elements: list[PageElement]
) -> bool:
    # Graphics carry no text, but a rule through one is part of the graphic
    # (a chart axis, a table rule) even where it overshoots the predicted box.
    for element in page_elements:
        if not element.text.strip() and element.label not in GRAPHIC_LABELS:
            continue
        if separator.orientation == "horizontal":
            if (
                element.b + element.eps < separator.b < element.t - element.eps
                and element.l < separator.r
                and separator.l < element.r
            ):
                return True
        elif (
            element.l + element.eps < separator.l < element.r - element.eps
            and element.b < separator.t
            and separator.b < element.t
        ):
            return True
    return False


def _separator_is_inside_graphic(
    separator: SeparatorElement, page_elements: list[PageElement]
) -> bool:
    for element in page_elements:
        if element.label not in GRAPHIC_LABELS:
            continue
        if (
            element.l - element.eps <= separator.l
            and separator.r <= element.r + element.eps
            and element.b - element.eps <= separator.b
            and separator.t <= element.t + element.eps
        ):
            return True
    return False


def _separator_has_content_on_both_sides(
    separator: SeparatorElement, page_elements: list[PageElement]
) -> bool:
    structural_elements = [
        element
        for element in page_elements
        if element.text.strip() or element.label in GRAPHIC_LABELS
    ]
    if separator.orientation == "horizontal":
        above = any(
            element.b >= separator.b
            and element.l < separator.r
            and separator.l < element.r
            for element in structural_elements
        )
        below = any(
            element.t <= separator.t
            and element.l < separator.r
            and separator.l < element.r
            for element in structural_elements
        )
        return above and below

    left = any(
        element.r <= separator.l and element.b < separator.t and separator.b < element.t
        for element in structural_elements
    )
    right = any(
        element.l >= separator.r and element.b < separator.t and separator.b < element.t
        for element in structural_elements
    )
    return left and right


def build_page_separators(
    *,
    page_no: int,
    page_size: Size,
    page_elements: list[PageElement],
    shape_lines: list[BoundingBox] | None,
    shape_bounding_boxes: list[BoundingBox] | None,
    time_limit_s: float | None = None,
) -> list[SeparatorElement]:
    """Build trustworthy reading-order separators from visible PDF geometry.

    `time_limit_s` bounds the work spent on separator extraction for this
    page. When the budget is exhausted (or was already exhausted on entry),
    no separators are returned and reading order falls back to the
    pre-separator behavior instead of blocking the conversion.
    """
    if shape_lines is None and shape_bounding_boxes is None:
        return []
    if time_limit_s is not None and time_limit_s <= 0:
        _log.warning(
            "Skipping page separator extraction on page %s: document time "
            "budget exhausted.",
            page_no,
        )
        return []

    deadline = time.monotonic() + time_limit_s if time_limit_s is not None else None

    bottom_left_elements: list[PageElement] = []
    for element in page_elements:
        box = _as_bottom_left_box(element, page_size)
        bottom_left_elements.append(
            element.model_copy(
                update={
                    "l": box.l,
                    "r": box.r,
                    "b": box.b,
                    "t": box.t,
                    "coord_origin": box.coord_origin,
                }
            )
        )

    candidates: list[SeparatorElement] = []
    for boxes, allow_thickness in (
        (shape_lines or [], False),
        (shape_bounding_boxes or [], True),
    ):
        for bbox in boxes:
            if deadline is not None and time.monotonic() > deadline:
                _log.warning(
                    "Skipping page separator extraction on page %s: document "
                    "time budget exhausted while collecting candidates.",
                    page_no,
                )
                return []
            candidate = _candidate_separator(
                bbox,
                page_no=page_no,
                page_size=page_size,
                allow_thickness=allow_thickness,
            )
            if candidate is not None:
                candidates.append(candidate)

    if len(candidates) > _MAX_SEPARATOR_CANDIDATES:
        _log.warning(
            "Skipping page separator extraction on page %s: %d separator "
            "candidates exceed the limit of %d. Such dense vector geometry "
            "cannot yield trustworthy page separators; reading order falls "
            "back to the pre-separator behavior.",
            page_no,
            len(candidates),
            _MAX_SEPARATOR_CANDIDATES,
        )
        return []

    accepted = [
        separator
        for separator in _merge_separator_candidates(candidates, deadline=deadline)
        if _separator_is_long_enough(separator)
        and not _separator_crosses_content(separator, bottom_left_elements)
        and not _separator_is_inside_graphic(separator, bottom_left_elements)
        and _separator_has_content_on_both_sides(separator, bottom_left_elements)
    ]
    return [
        separator.model_copy(update={"cid": -(index + 1)})
        for index, separator in enumerate(accepted)
    ]


@dataclass
class _ReadingOrderPredictorState:
    """
    State container of the reading order of a single page
    """

    h2i_map: Dict[int, int] = field(default_factory=dict)
    i2h_map: Dict[int, int] = field(default_factory=dict)
    l2r_map: Dict[int, int] = field(default_factory=dict)
    r2l_map: Dict[int, int] = field(default_factory=dict)
    up_map: Dict[int, List[int]] = field(default_factory=dict)
    dn_map: Dict[int, List[int]] = field(default_factory=dict)
    heads: List[int] = field(default_factory=list)


GRAPHIC_LABELS = {DocItemLabel.TABLE, DocItemLabel.PICTURE, DocItemLabel.CODE}


def _is_graphic(element: PageElement) -> bool:
    return element.label in GRAPHIC_LABELS


def _graphic_run(elements: Iterable[PageElement]) -> List[PageElement]:
    """The unbroken run of graphics `elements` opens with."""
    return list(takewhile(_is_graphic, elements))


def _shortest_box_gap(lhs: PageElement, rhs: PageElement) -> float:
    """
    Shortest distance between two boxes, 0 once they touch or overlap.

    Along either axis the boxes span their union, so whatever the union has
    left over once both are laid down is the gap between them. The union
    helpers keep that right for either coordinate origin.
    """
    dx = max(0.0, lhs.x_union_with(rhs) - lhs.width - rhs.width)
    dy = max(0.0, lhs.y_union_with(rhs) - lhs.height - rhs.height)
    return math.hypot(dx, dy)


class ReadingOrderPredictor:
    r"""
    Rule based reading order for DoclingDocument
    """

    _HORIZONTAL_DILATION_THRESHOLD_NORM: ClassVar[float] = 0.15
    _VERTICAL_OVERLAP_IOU_THRESHOLD: ClassVar[float] = 0.8
    _RTREE_QUERY_PADDING: ClassVar[float] = 0.1
    _NEAR_VERTICAL_OVERLAP_THRESHOLD_NORM: ClassVar[float] = 0.0025
    _LEFT_EDGE_ALIGNMENT_THRESHOLD_NORM: ClassVar[float] = 0.01
    _INTERRUPTION_QUERY_PADDING: ClassVar[float] = 1.0
    _CAPTION_MAX_GAP_NORM: ClassVar[float] = 0.05
    _CAPTION_MIN_SHARED_SIDE: ClassVar[float] = 0.5

    def __init__(self):
        self.dilated_page_element = True

    def predict_reading_order(
        self,
        page_elements: List[PageElement],
        page_separators: List[SeparatorElement] | None = None,
    ) -> List[PageElement]:

        page_nos: Set[int] = set()

        for elem in page_elements:
            page_nos.add(elem.page_no)
        if page_separators is not None:
            for separator in page_separators:
                page_nos.add(separator.page_no)

        page_to_elems: Dict[int, List[PageElement]] = {}
        page_to_separators: Dict[int, List[SeparatorElement]] = {}
        page_to_headers: Dict[int, List[PageElement]] = {}
        page_to_footers: Dict[int, List[PageElement]] = {}

        for page_no in page_nos:
            page_to_elems[page_no] = []
            page_to_separators[page_no] = []
            page_to_footers[page_no] = []
            page_to_headers[page_no] = []

        for elem in page_elements:
            if elem.label == DocItemLabel.PAGE_HEADER:
                page_to_headers[elem.page_no].append(elem)
            elif elem.label == DocItemLabel.PAGE_FOOTER:
                page_to_footers[elem.page_no].append(elem)
            else:
                page_to_elems[elem.page_no].append(elem)

        if page_separators is not None:
            for separator in page_separators:
                page_to_separators[separator.page_no].append(separator)

        # print("headers ....")
        for page_no, elems in page_to_headers.items():
            page_to_headers[page_no] = self._predict_page(elems)

        # print("elems ....")
        for page_no, elems in page_to_elems.items():
            separators = page_to_separators[page_no]
            horizontal_separators = [
                separator
                for separator in separators
                if separator.orientation == "horizontal"
            ]
            vertical_separators = [
                separator
                for separator in separators
                if separator.orientation == "vertical"
            ]
            ordered_nodes = self._predict_page(
                [*elems, *horizontal_separators],
                vertical_separators=vertical_separators,
            )
            page_to_elems[page_no] = [
                node for node in ordered_nodes if isinstance(node, PageElement)
            ]

        # print("footers ....")
        for page_no, elems in page_to_footers.items():
            page_to_footers[page_no] = self._predict_page(elems)

        sorted_elements = []
        for page_no in sorted(page_nos):
            sorted_elements.extend(page_to_headers[page_no])
            sorted_elements.extend(page_to_elems[page_no])
            sorted_elements.extend(page_to_footers[page_no])

        return sorted_elements

    def predict_to_captions(
        self, sorted_elements: List[PageElement]
    ) -> Dict[int, List[int]]:

        to_captions: Dict[int, List[int]] = {}

        page_nos: Set[int] = set()
        for i, elem in enumerate(sorted_elements):
            page_nos.add(elem.page_no)

        page_to_elems: Dict[int, List[PageElement]] = {}
        for page_no in page_nos:
            page_to_elems[page_no] = []

        for i, elem in enumerate(sorted_elements):
            page_to_elems[elem.page_no].append(elem)

        for page_no, elems in page_to_elems.items():
            page_to_captions = self._find_to_captions(
                page_elements=page_to_elems[page_no]
            )
            for key, val in page_to_captions.items():
                to_captions[key] = val

        return to_captions

    def predict_to_footnotes(
        self, sorted_elements: List[PageElement]
    ) -> Dict[int, List[int]]:

        to_footnotes: Dict[int, List[int]] = {}

        page_nos: Set[int] = set()
        for i, elem in enumerate(sorted_elements):
            page_nos.add(elem.page_no)

        page_to_elems: Dict[int, List[PageElement]] = {}
        for page_no in page_nos:
            page_to_elems[page_no] = []

        for i, elem in enumerate(sorted_elements):
            page_to_elems[elem.page_no].append(elem)

        for page_no, elems in page_to_elems.items():
            page_to_footnotes = self._find_to_footnotes(
                page_elements=page_to_elems[page_no]
            )
            for key, val in page_to_footnotes.items():
                to_footnotes[key] = val

        return to_footnotes

    def predict_merges(
        self, sorted_elements: List[PageElement]
    ) -> Dict[int, List[int]]:

        merges: Dict[int, List[int]] = {}

        skip_labels = [
            DocItemLabel.PAGE_HEADER,
            DocItemLabel.PAGE_FOOTER,
            DocItemLabel.TABLE,
            DocItemLabel.PICTURE,
            DocItemLabel.CAPTION,
            DocItemLabel.FOOTNOTE,
        ]

        curr_ind = -1
        for ind, elem in enumerate(sorted_elements):
            if ind <= curr_ind:
                continue

            if elem.label in [DocItemLabel.TEXT]:
                merge_list: List[int] = []
                check_ind = ind

                while True:
                    ind_p1 = check_ind + 1
                    while (
                        ind_p1 < len(sorted_elements)
                        and sorted_elements[ind_p1].label in skip_labels
                    ):
                        ind_p1 += 1

                    if (
                        ind_p1 < len(sorted_elements)
                        and sorted_elements[ind_p1].label == elem.label
                        and (
                            sorted_elements[check_ind].page_no
                            != sorted_elements[ind_p1].page_no
                            or sorted_elements[check_ind].is_strictly_left_of(
                                sorted_elements[ind_p1]
                            )
                        )
                    ):
                        m1 = re.fullmatch(
                            r".+([a-z,\-\u00AD])(\s*)", sorted_elements[check_ind].text
                        )
                        m2 = re.fullmatch(
                            r"(\s*[a-zA-Z\u00C0-\u024F])(.+)",
                            sorted_elements[ind_p1].text,
                        )

                        if m1 and m2:
                            merge_list.append(sorted_elements[ind_p1].cid)
                            curr_ind = ind_p1
                            check_ind = ind_p1
                        else:
                            break
                    else:
                        break

                if merge_list:
                    merges[elem.cid] = merge_list

        return merges

    def _predict_page(
        self,
        page_elements: List[ReadingOrderNode],
        *,
        vertical_separators: List[SeparatorElement] | None = None,
    ) -> List[ReadingOrderNode]:
        r"""
        Reorder the output of the page elements into a single-page reading order.
        """

        state = _ReadingOrderPredictorState()

        """
        for i, elem in enumerate(page_elements):
            print(f"{i:6.2f}\t{str(elem)}")
        """

        for i, elem in enumerate(page_elements):
            box = elem.to_bottom_left_origin(page_height=elem.page_size.height)
            page_elements[i] = elem.model_copy(
                update={
                    "l": box.l,
                    "r": box.r,
                    "b": box.b,
                    "t": box.t,
                    "coord_origin": box.coord_origin,
                }
            )
        self._init_h2i_map(page_elements, state)

        self._init_l2r_map(
            page_elements,
            state,
            vertical_separators=vertical_separators,
        )

        self._init_ud_maps(page_elements, state)

        if self.dilated_page_element:
            dilated_page_elements: List[ReadingOrderNode] = copy.deepcopy(
                page_elements
            )  # deep-copy

            dilated_page_elements = self._do_horizontal_dilation(
                page_elements,
                dilated_page_elements,
                state,
                vertical_separators=vertical_separators,
            )

            # redo with dilated provs
            self._init_ud_maps(dilated_page_elements, state)

        self._find_heads(page_elements, state)

        self._sort_ud_maps(page_elements, state)

        """
        print(f"heads: {state.heads}")

        print("l2r: ")
        for k,v in state.l2r_map.items():
            print(f" -> {k}: {v}")

        print("r2l: ")
        for k,v in state.r2l_map.items():
            print(f" -> {k}: {v}")

        print("up: ")
        for k,v in state.up_map.items():
            print(f" -> {k}: {v}")

        print("dn: ")
        for k,v in state.dn_map.items():
            print(f" -> {k}: {v}")
        """

        order: List[int] = self._find_order(page_elements, state)
        # print(f"order: {order}")

        sorted_elements: List[ReadingOrderNode] = []
        for ind in order:
            sorted_elements.append(page_elements[ind])

        """
        for i, elem in enumerate(sorted_elements):
            print(f"{i:6.2f}\t{str(elem)}")
        """

        return sorted_elements

    def _init_h2i_map(
        self, page_elems: List[ReadingOrderNode], state: _ReadingOrderPredictorState
    ) -> None:
        state.h2i_map = {}
        state.i2h_map = {}

        for i, pelem in enumerate(page_elems):
            state.h2i_map[pelem.cid] = i
            state.i2h_map[i] = pelem.cid

    def _init_l2r_map(
        self,
        page_elems: List[ReadingOrderNode],
        state: _ReadingOrderPredictorState,
        *,
        vertical_separators: List[SeparatorElement] | None,
    ) -> None:
        state.l2r_map = {}
        state.r2l_map = {}

        for i, pelem_i in enumerate(page_elems):
            for j, pelem_j in enumerate(page_elems):
                if (
                    pelem_i.follows_maintext_order(pelem_j)
                    and pelem_i.is_strictly_left_of(pelem_j)
                    and pelem_i.overlaps_vertically_with_iou(
                        pelem_j, self._VERTICAL_OVERLAP_IOU_THRESHOLD
                    )
                    and not self._has_vertical_separator_between(
                        pelem_i,
                        pelem_j,
                        vertical_separators=vertical_separators,
                    )
                    and not self._has_page_element_between(
                        page_elems, left_index=i, right_index=j
                    )
                ):
                    state.l2r_map[i] = j
                    state.r2l_map[j] = i

    @staticmethod
    def _has_page_element_between(
        page_elems: List[ReadingOrderNode],
        *,
        left_index: int,
        right_index: int,
    ) -> bool:
        left = page_elems[left_index]
        right = page_elems[right_index]
        overlap_bottom = max(left.b, right.b)
        overlap_top = min(left.t, right.t)

        return any(
            index not in (left_index, right_index)
            and isinstance(element, PageElement)
            and left.r < element.r
            and element.l < right.l
            and overlap_bottom < element.t
            and element.b < overlap_top
            for index, element in enumerate(page_elems)
        )

    def _init_ud_maps(
        self, page_elems: List[ReadingOrderNode], state: _ReadingOrderPredictorState
    ) -> None:
        """
        Initialize up/down maps for reading order prediction using R-tree spatial indexing.

        Uses R-tree for spatial queries.
        Determines linear reading sequence by finding preceding/following elements.
        """
        state.up_map = {}
        state.dn_map = {}

        for i, pelem_i in enumerate(page_elems):
            state.up_map[i] = []
            state.dn_map[i] = []

        # Build R-tree spatial index
        if _RTREE_IMPORT_ERROR is not None:
            raise ImportError(_INSTALL_HINT) from _RTREE_IMPORT_ERROR
        spatial_idx = rtree_index.Index()
        for i, pelem in enumerate(page_elems):
            spatial_idx.insert(i, (pelem.l, pelem.b, pelem.r, pelem.t))

        for j, pelem_j in enumerate(page_elems):
            if j in state.r2l_map:
                left_partner = state.r2l_map[j]
                # Link the same-row left partner, then keep searching for vertical parents
                if j not in state.dn_map[left_partner]:
                    state.dn_map[left_partner].append(j)
                if left_partner not in state.up_map[j]:
                    state.up_map[j].append(left_partner)
            # Find elements above current that might precede it in reading order
            query_bbox = (
                pelem_j.l - self._RTREE_QUERY_PADDING,
                pelem_j.t,
                pelem_j.r + self._RTREE_QUERY_PADDING,
                float("inf"),
            )
            candidates = list(spatial_idx.intersection(query_bbox))

            for i in candidates:
                if i == j:
                    continue

                pelem_i = page_elems[i]

                # Check spatial relationship
                if not (
                    pelem_i.is_strictly_above(pelem_j)
                    and pelem_i.overlaps_horizontally(pelem_j)
                ):
                    continue

                # Check for interrupting elements
                if not self._has_sequence_interruption(
                    spatial_idx, page_elems, i, j, pelem_i, pelem_j
                ):
                    # Follow left-to-right mapping
                    while i in state.l2r_map:
                        i = state.l2r_map[i]

                    state.dn_map[i].append(j)
                    state.up_map[j].append(i)

        # Consecutive text boxes in a column can overlap slightly at their edges.
        # Keep their source sequence when the strict-above check misses the link.
        cid_to_index = {
            element.cid: index
            for index, element in enumerate(page_elems)
            if isinstance(element, PageElement)
        }
        for i, upper in enumerate(page_elems):
            if not isinstance(upper, PageElement) or _is_graphic(upper):
                continue
            j = cid_to_index.get(upper.cid + 1)
            if j is None:
                continue
            lower = page_elems[j]
            if not isinstance(lower, PageElement) or _is_graphic(lower):
                continue
            tolerance = (
                upper.page_size.height * self._NEAR_VERTICAL_OVERLAP_THRESHOLD_NORM
            )
            if (
                abs(upper.l - lower.l)
                < upper.page_size.width * self._LEFT_EDGE_ALIGNMENT_THRESHOLD_NORM
                and upper.b < lower.t <= upper.b + tolerance
                and upper.t > lower.t
                and upper.b > lower.b
                and j not in state.dn_map[i]
            ):
                state.dn_map[i].append(j)
                state.up_map[j].append(i)

    def _has_sequence_interruption(
        self,
        spatial_idx: "rtree_index.Index",
        page_elems: List[ReadingOrderNode],
        i: int,
        j: int,
        pelem_i: ReadingOrderNode,
        pelem_j: ReadingOrderNode,
    ) -> bool:
        """Check if elements interrupt the reading sequence between i and j."""
        # Query R-tree for elements between i and j
        x_min = min(pelem_i.l, pelem_j.l) - self._INTERRUPTION_QUERY_PADDING
        x_max = max(pelem_i.r, pelem_j.r) + self._INTERRUPTION_QUERY_PADDING
        y_min = pelem_j.t
        y_max = pelem_i.b

        # pelem_i is only guaranteed to sit above pelem_j within is_strictly_above's
        # epsilon, so pelem_i.b can slightly exceed pelem_j.t and leave y_min > y_max.
        # Keep the query rectangle well-formed (min <= max on every axis); otherwise
        # rtree raises "Coordinates must not have minimums more than maximums".
        y_min, y_max = min(y_min, y_max), max(y_min, y_max)
        x_min, x_max = min(x_min, x_max), max(x_min, x_max)

        candidates = list(spatial_idx.intersection((x_min, y_min, x_max, y_max)))

        for w in candidates:
            if w in (i, j):
                continue

            pelem_w = page_elems[w]

            horizontal_i = _is_horizontal_separator(pelem_i)
            horizontal_j = _is_horizontal_separator(pelem_j)
            if horizontal_i != horizontal_j:
                # A page-wide separator is a synchronization point, not an
                # extension of the ordinary element's horizontal lane.
                lane_element = pelem_j if horizontal_i else pelem_i
                overlaps_sequence = lane_element.overlaps_horizontally(pelem_w)
            else:
                overlaps_sequence = pelem_i.overlaps_horizontally(
                    pelem_w
                ) or pelem_j.overlaps_horizontally(pelem_w)

            # Check if w interrupts the i->j sequence
            if (
                overlaps_sequence
                and pelem_i.is_strictly_above(pelem_w)
                and pelem_w.is_strictly_above(pelem_j)
            ):
                return True

        return False

    def _do_horizontal_dilation(
        self,
        page_elems: List[ReadingOrderNode],
        dilated_page_elems: List[ReadingOrderNode],
        state: _ReadingOrderPredictorState,
        *,
        vertical_separators: List[SeparatorElement] | None,
    ) -> List[ReadingOrderNode]:
        # Compute the dilation threshold
        th = 0.0
        if page_elems:
            page_size = page_elems[0].page_size
            th = self._HORIZONTAL_DILATION_THRESHOLD_NORM * page_size.width

        for i, pelem_i in enumerate(dilated_page_elems):
            if _is_horizontal_separator(pelem_i):
                continue

            x0 = pelem_i.l
            y0 = pelem_i.b

            x1 = pelem_i.r
            y1 = pelem_i.t

            if i in state.up_map and len(state.up_map[i]) > 0:
                up_index = state.up_map[i][0]
                pelem_up = page_elems[up_index]

                if not _is_horizontal_separator(
                    pelem_up
                ) and self._is_one_to_one_vertical_edge(state, up_index, i):
                    # Apply threshold for horizontal dilation
                    x0_dil = min(x0, pelem_up.l)
                    x1_dil = max(x1, pelem_up.r)
                    x0_dil, x1_dil = self._clamp_dilation_to_vertical_separators(
                        pelem_i,
                        x0=x0_dil,
                        x1=x1_dil,
                        vertical_separators=vertical_separators,
                    )
                    if (x0 - x0_dil) > th or (x1_dil - x1) > th:
                        continue
                    x0 = x0_dil
                    x1 = x1_dil

            if i in state.dn_map and len(state.dn_map[i]) > 0:
                down_index = state.dn_map[i][0]
                pelem_dn = page_elems[down_index]

                if not _is_horizontal_separator(
                    pelem_dn
                ) and self._is_one_to_one_vertical_edge(state, i, down_index):
                    # Apply threshold for horizontal dilation
                    x0_dil = min(x0, pelem_dn.l)
                    x1_dil = max(x1, pelem_dn.r)
                    x0_dil, x1_dil = self._clamp_dilation_to_vertical_separators(
                        pelem_i,
                        x0=x0_dil,
                        x1=x1_dil,
                        vertical_separators=vertical_separators,
                    )
                    if (x0 - x0_dil) > th or (x1_dil - x1) > th:
                        continue
                    x0 = x0_dil
                    x1 = x1_dil

            dilated_box = BoundingBox(
                l=x0, b=y0, r=x1, t=y1, coord_origin=pelem_i.coord_origin
            )

            overlaps_with_rest: bool = False
            for j, pelem_j in enumerate(page_elems):
                if i == j:
                    continue

                if not overlaps_with_rest:
                    overlaps_with_rest = pelem_j.overlaps(dilated_box)

            # update
            if not overlaps_with_rest:
                dilated_page_elems[i].l = x0
                dilated_page_elems[i].b = y0
                dilated_page_elems[i].r = x1
                dilated_page_elems[i].t = y1

        return dilated_page_elems

    @staticmethod
    def _is_one_to_one_vertical_edge(
        state: _ReadingOrderPredictorState, upper_index: int, lower_index: int
    ) -> bool:
        return state.dn_map.get(upper_index) == [lower_index] and state.up_map.get(
            lower_index
        ) == [upper_index]

    @staticmethod
    def _has_vertical_separator_between(
        lhs: ReadingOrderNode,
        rhs: ReadingOrderNode,
        *,
        vertical_separators: List[SeparatorElement] | None,
    ) -> bool:
        if vertical_separators is None:
            return False

        overlap_bottom = max(lhs.b, rhs.b)
        overlap_top = min(lhs.t, rhs.t)
        if overlap_bottom >= overlap_top:
            return False

        gap_left = min(lhs.r, rhs.r)
        gap_right = max(lhs.l, rhs.l)
        return any(
            gap_left <= separator.l <= gap_right
            and separator.b < overlap_top
            and overlap_bottom < separator.t
            for separator in vertical_separators
        )

    @staticmethod
    def _clamp_dilation_to_vertical_separators(
        element: ReadingOrderNode,
        *,
        x0: float,
        x1: float,
        vertical_separators: List[SeparatorElement] | None,
    ) -> tuple[float, float]:
        if vertical_separators is None:
            return x0, x1

        for separator in vertical_separators:
            if separator.t <= element.b or element.t <= separator.b:
                continue
            if x0 < separator.l <= element.l:
                x0 = max(x0, separator.l)
            if element.r <= separator.l < x1:
                x1 = min(x1, separator.l)
        return x0, x1

    def _find_heads(
        self, page_elems: List[ReadingOrderNode], state: _ReadingOrderPredictorState
    ) -> None:
        head_page_elems = []
        for key, vals in state.up_map.items():
            if len(vals) == 0:
                head_page_elems.append(page_elems[key])

        """
        print("before sorting the heads: ")
        for l, elem in enumerate(head_page_elems):
            print(f"{l}\t{str(elem)}")
        """

        if _RTREE_IMPORT_ERROR is not None:
            raise ImportError(_INSTALL_HINT) from _RTREE_IMPORT_ERROR
        spatial_idx = rtree_index.Index()
        for i, pelem in enumerate(page_elems):
            spatial_idx.insert(i, (pelem.l, pelem.b, pelem.r, pelem.t))

        def compare(lhs: ReadingOrderNode, rhs: ReadingOrderNode) -> int:
            if self._is_separated_above(spatial_idx, page_elems, lhs, rhs):
                return -1
            if self._is_separated_above(spatial_idx, page_elems, rhs, lhs):
                return 1
            # this will invoke __lt__ from PageElements
            return -1 if lhs < rhs else 1

        head_page_elems = sorted(head_page_elems, key=cmp_to_key(compare))

        """
        print("after sorting the heads: ")
        for l, elem in enumerate(head_page_elems):
            print(f"{l}\t{str(elem)}")
        """

        state.heads = []
        for item in head_page_elems:
            state.heads.append(state.h2i_map[item.cid])

    @staticmethod
    def _is_separated_above(
        spatial_idx: "rtree_index.Index",
        page_elems: List[ReadingOrderNode],
        upper: ReadingOrderNode,
        lower: ReadingOrderNode,
    ) -> bool:
        """
        Whether `upper` must be read before `lower` although the two do not
        share a column: some element lies between them and spans both, so they
        sit in successive bands of the page rather than in side-by-side columns.
        """
        if upper.overlaps_horizontally(lower) or not upper.is_strictly_above(lower):
            return False

        y_min, y_max = sorted((lower.t, upper.b))
        query_bbox = (
            min(upper.l, lower.l),
            y_min,
            max(upper.r, lower.r),
            y_max,
        )
        for w in spatial_idx.intersection(query_bbox):
            pelem_w = page_elems[w]
            if pelem_w.cid in (upper.cid, lower.cid):
                continue
            if (
                upper.is_strictly_above(pelem_w)
                and pelem_w.is_strictly_above(lower)
                and pelem_w.overlaps_horizontally(upper)
                and pelem_w.overlaps_horizontally(lower)
            ):
                return True

        return False

    def _sort_ud_maps(
        self, provs: List[ReadingOrderNode], state: _ReadingOrderPredictorState
    ) -> None:
        for neighbor_map in (state.up_map, state.dn_map):
            for element_index, neighbor_indices in neighbor_map.items():
                # This invokes __lt__ on the reading-order nodes.
                sorted_neighbors = sorted(provs[index] for index in neighbor_indices)
                neighbor_map[element_index] = [
                    state.h2i_map[neighbor.cid] for neighbor in sorted_neighbors
                ]

    def _find_order(
        self, provs: List[ReadingOrderNode], state: _ReadingOrderPredictorState
    ) -> List[int]:
        order: List[int] = []

        visited: List[bool] = [False for _ in provs]

        for j in state.heads:
            if not visited[j]:
                order.append(j)
                visited[j] = True
                self._depth_first_search_downwards(j, order, visited, state)

        if len(order) != len(provs):
            _log.error("something went wrong")

        return order

    def _depth_first_search_upwards(
        self, j: int, visited: List[bool], state: _ReadingOrderPredictorState
    ) -> int:
        """depth_first_search_upwards without recursion"""
        k = j
        # Nodes on this walk; a cycle in up_map would otherwise loop forever.
        walked = {j}
        while True:
            inds: List[int] = state.up_map[k]
            found_not_visited = False
            for ind in inds:
                if not visited[ind] and ind not in walked:
                    k = ind
                    walked.add(ind)
                    found_not_visited = True
                    break

            # If a not-visited is found repeat the while loop
            if not found_not_visited:
                return k

    def _depth_first_search_downwards(
        self,
        j: int,
        order: List[int],
        visited: List[bool],
        state: _ReadingOrderPredictorState,
    ) -> None:
        """depth_first_search_downwards without recursion"""
        # The outermost list is the main stack.
        # Each list element is a tuple containint the list of the indices to be checked and an offset
        stack: List[Tuple[List[int], int]] = [(state.dn_map[j], 0)]

        while stack:
            inds, offset = stack[-1]

            found_non_visited = False
            if offset < len(inds):
                for new_offset, i in enumerate(inds[offset:]):
                    k: int = self._depth_first_search_upwards(i, visited, state)

                    if not visited[k]:
                        order.append(k)
                        visited[k] = True
                        stack[-1] = (inds, new_offset + 1)
                        stack.append((state.dn_map[k], 0))
                        found_non_visited = True
                        break

            if not found_non_visited:
                stack.pop()

    @staticmethod
    def _rank_caption_candidates(
        page_elements: List[PageElement],
    ) -> Dict[int, List[int]]:
        """
        Map each caption cid to the cids of the graphics it could belong to,
        nearest first.

        A caption only reaches the graphics in an unbroken run on either side
        of it, ranked by the gap each leaves on the page rather than by
        position in the run: the nearer graphic is not always the one above.
        Equal gaps go to the preceding graphic.
        """
        # Reversed once for the whole page, so that each caption can scan back
        # from its own index without a slice of its own.
        backwards = page_elements[::-1]
        size = len(page_elements)

        preferred: Dict[int, List[int]] = {}
        for ind, caption in enumerate(page_elements):
            if caption.label != DocItemLabel.CAPTION:
                continue
            preceding = _graphic_run(islice(backwards, size - ind, None))
            following = _graphic_run(islice(page_elements, ind + 1, None))
            # The candidates, in run order, tagged 0 preceding / 1 following so
            # that equal gaps go to the graphic above.
            ranked = {
                graphic.cid: (_shortest_box_gap(caption, graphic), side)
                for side, run in ((0, preceding), (1, following))
                for graphic in run
            }
            preferred[caption.cid] = sorted(ranked, key=lambda cid: ranked[cid])
        return preferred

    @classmethod
    def _is_next_to(
        cls,
        caption: PageElement,
        other: PageElement,
        page_elements: List[PageElement],
        *,
        stacked: bool,
    ) -> bool:
        """
        Whether the caption sits right above or below the other element
        (`stacked`), or right beside it, with nothing in between.

        The two boxes must share at least half of the shorter facing side, and
        an element in between counts only if it covers half of what they share,
        so a panel letter does not separate a picture from its caption.
        """
        # y runs downwards or upwards, depending on the coordinate origin.
        caption_y = sorted((caption.t, caption.b))
        other_y = sorted((other.t, other.b))
        x_near = max(caption.l, other.l), min(caption.r, other.r)
        y_near = max(caption_y[0], other_y[0]), min(caption_y[1], other_y[1])
        if stacked:
            shared = x_near[1] - x_near[0]
            shorter = min(caption.width, other.width)
            gap = y_near[0] - y_near[1]
            max_gap = cls._CAPTION_MAX_GAP_NORM * caption.page_size.height
        else:
            shared = y_near[1] - y_near[0]
            shorter = min(caption.height, other.height)
            gap = x_near[0] - x_near[1]
            max_gap = cls._CAPTION_MAX_GAP_NORM * caption.page_size.width
        min_share = cls._CAPTION_MIN_SHARED_SIDE
        if shared <= 0 or shared < min_share * shorter or gap > max_gap:
            return False
        if gap <= 0:
            return True

        # The space between the two boxes, along the side they share.
        left, right = sorted(x_near)
        low, high = sorted(y_near)
        bottom_left = caption.coord_origin == CoordOrigin.BOTTOMLEFT
        between = BoundingBox(
            l=left,
            r=right,
            t=high if bottom_left else low,
            b=low if bottom_left else high,
            coord_origin=caption.coord_origin,
        )
        for element in page_elements:
            if element.cid in (caption.cid, other.cid):
                continue
            across, along = (
                element.x_overlap_with(between),
                element.y_overlap_with(between),
            )
            if not stacked:
                across, along = along, across
            if along > 0 and across >= min_share * shared:
                return False
        return True

    def _add_adjacent_candidates(
        self, page_elements: List[PageElement], preferred: Dict[int, List[int]]
    ) -> Dict[int, List[int]]:
        """
        Extend the candidates in `preferred` with the graphics right next to
        each caption on the page, wherever the reading order puts them.

        A graphic beside the caption counts only if no graphic or caption is
        right above or below it. Otherwise a caption under its own figure, or
        the second part of a split one, could take the figure in the next
        column.
        """
        by_cid = {element.cid: element for element in page_elements}
        graphics = [element for element in page_elements if _is_graphic(element)]
        captions = [by_cid[cid] for cid in preferred]

        extended: Dict[int, List[int]] = {}
        for caption_cid, run in preferred.items():
            caption = by_cid[caption_cid]
            neighbours = [
                other
                for other in (*graphics, *captions)
                if other is not caption
                and self._is_next_to(caption, other, page_elements, stacked=True)
            ] or [
                graphic
                for graphic in graphics
                if self._is_next_to(caption, graphic, page_elements, stacked=False)
            ]
            adjacent = [other.cid for other in neighbours if _is_graphic(other)]
            # sorted is stable, so equal gaps keep the order of the run.
            extended[caption_cid] = sorted(
                dict.fromkeys([*run, *adjacent]),
                key=lambda cid: _shortest_box_gap(caption, by_cid[cid]),
            )
        return extended

    @staticmethod
    def _match_caption(
        caption_cid: int,
        preferred: Dict[int, List[int]],
        matched: Dict[int, int],
        seen: Set[int],
    ) -> Dict[int, int]:
        """
        Given the current matching `matched` (graphic cid -> caption cid),
        return a new matching in which the caption owns one of its graphics,
        displacing an earlier caption when that one can rehouse itself. Empty
        if no graphic can be freed up.

        The displacement chain is walked on an explicit stack, since it can
        grow as long as the page. Each frame is a caption and the graphics it
        has left to try, and the moves in `chain` take effect only once the
        chain reaches a graphic nobody holds. `seen` keeps it from revisiting
        a graphic; pass a fresh set per caption.
        """
        stack = [(caption_cid, iter(preferred[caption_cid]))]
        chain: List[Tuple[int, int]] = []
        while stack:
            claimant, candidates = stack[-1]
            graphic_cid = next((cid for cid in candidates if cid not in seen), None)
            if graphic_cid is None:
                # Out of options: undo the move that got here, and let the
                # caption below resume its own search.
                stack.pop()
                if chain:
                    chain.pop()
                continue
            seen.add(graphic_cid)
            chain.append((graphic_cid, claimant))
            held_by = matched.get(graphic_cid)
            if held_by is None:
                return matched | dict(chain)
            # The graphic is taken; let its caption look for another one.
            stack.append((held_by, iter(preferred[held_by])))
        return {}

    def _find_to_captions(
        self, page_elements: List[PageElement]
    ) -> Dict[int, List[int]]:

        # page_elements arrives in reading order, which already places each caption
        # next to its graphic; cids are parse order and would scatter them.
        preferred = self._rank_caption_candidates(page_elements)

        # Match by augmenting paths, not best-first: a caption with a second
        # choice must give way to one that has none, or both end up orphaned.
        matched: Dict[int, int] = {}
        for cid in preferred:
            matched = self._match_caption(cid, preferred, matched, set()) or matched

        # The run breaks at any text the reading order puts between a caption and
        # its graphic, such as the body text next to a caption in the margin. Give
        # the captions left over a second try with the graphics next to them on the
        # page. An augmenting path never unlinks a graphic or a caption, so this
        # only adds links.
        unmatched = preferred.keys() - set(matched.values())
        if unmatched:
            extended = self._add_adjacent_candidates(page_elements, preferred)
            for cid in preferred:
                if cid in unmatched:
                    matched = (
                        self._match_caption(cid, extended, matched, set()) or matched
                    )

        return {graphic: [caption] for graphic, caption in matched.items()}

    def _find_to_footnotes(
        self, page_elements: List[PageElement]
    ) -> Dict[int, List[int]]:

        to_footnotes: Dict[int, List[int]] = {}

        # Try find captions that precede the table and footnotes that come after the table
        for ind, page_element in enumerate(page_elements):
            if page_element.label in [DocItemLabel.TABLE, DocItemLabel.PICTURE]:
                ind_p1 = ind + 1
                while (
                    ind_p1 < len(page_elements)
                    and page_elements[ind_p1].label == DocItemLabel.FOOTNOTE
                ):
                    if page_element.cid in to_footnotes:
                        to_footnotes[page_element.cid].append(page_elements[ind_p1].cid)
                    else:
                        to_footnotes[page_element.cid] = [page_elements[ind_p1].cid]

                    ind_p1 += 1

        return to_footnotes
