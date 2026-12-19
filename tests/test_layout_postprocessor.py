# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import pytest
from docling_core.types.doc import DocItemLabel, Size
from docling_core.types.doc.page import BoundingRectangle, TextCell

from docling.datamodel.base_models import BoundingBox, Cluster, Page
from docling.datamodel.pipeline_options import LayoutPostprocessorOptions
from docling.utils.layout_postprocessor import LayoutPostprocessor


def _text_cell(
    index: int, bbox: BoundingBox | None = None, text: str | None = None
) -> TextCell:
    value = f"cell-{index}" if text is None else text
    bbox = bbox or BoundingBox(l=0, t=0, r=1, b=1)
    return TextCell(
        index=index,
        rect=BoundingRectangle.from_bounding_box(bbox),
        text=value,
        orig=value,
        from_ocr=False,
    )


def _cluster(
    index: int,
    bbox: BoundingBox,
    label: DocItemLabel = DocItemLabel.TEXT,
    confidence: float = 0.9,
) -> Cluster:
    return Cluster(
        id=index,
        label=label,
        bbox=bbox,
        confidence=confidence,
    )


class _PageStub:
    def __init__(self, cells: list[TextCell]) -> None:
        self.cells = cells
        self.size = Size(width=400, height=400)
        self.parsed_page = None


def _reference_assignments(
    clusters: list[Cluster], cells: list[TextCell], min_overlap: float = 0.2
) -> dict[int, list[int]]:
    assignments = {cluster.id: [] for cluster in clusters}
    for cell in cells:
        if not cell.text.strip():
            continue

        cell_bbox = cell.rect.to_bounding_box()
        if cell_bbox.area() <= 0:
            continue

        best_overlap = min_overlap
        best_cluster = None
        for cluster in clusters:
            overlap_ratio = cell_bbox.intersection_over_self(cluster.bbox)
            if overlap_ratio > best_overlap:
                best_overlap = overlap_ratio
                best_cluster = cluster

        if best_cluster is not None:
            assignments[best_cluster.id].append(cell.index)

    return assignments


def _postprocessor(*clusters: Cluster) -> LayoutPostprocessor:
    return LayoutPostprocessor(
        page=Page(page_no=1, size=Size(width=1000, height=1000)),
        clusters=list(clusters),
        options=LayoutPostprocessorOptions(skip_cell_assignment=True),
    )


def _process_special_clusters(*clusters: Cluster) -> list[Cluster]:
    processor = _postprocessor(*clusters)
    processor.regular_clusters = processor._process_regular_clusters()
    return processor._process_special_clusters()


def test_sort_cells_uses_native_cell_index_order() -> None:
    processor = object.__new__(LayoutPostprocessor)
    cells = [_text_cell(3), _text_cell(1), _text_cell(2)]

    sorted_cells = processor._sort_cells(cells)

    assert [cell.index for cell in sorted_cells] == [1, 2, 3]
    assert [cell.index for cell in cells] == [3, 1, 2]


def test_checkbox_keeps_its_drawn_box_left_of_its_text() -> None:
    # The model boxes a checkbox together with its label; the drawn square
    # holds no text cell, so shrinking to the cells would cut it off.
    checkbox = _cluster(
        1, BoundingBox(l=55, t=10, r=540, b=30), DocItemLabel.CHECKBOX_UNSELECTED
    )
    text = _cluster(2, BoundingBox(l=55, t=40, r=540, b=50))
    checkbox.cells = [_text_cell(0, BoundingBox(l=73, t=12, r=530, b=28))]
    text.cells = [_text_cell(1, BoundingBox(l=73, t=41, r=530, b=49))]

    _postprocessor()._adjust_cluster_bboxes([checkbox, text])

    assert checkbox.bbox == BoundingBox(l=55, t=10, r=540, b=30)
    assert text.bbox == BoundingBox(l=73, t=41, r=530, b=49)


def test_assign_cells_to_clusters_matches_exhaustive_selection() -> None:
    clusters = [
        _cluster(0, BoundingBox(l=0, t=0, r=100, b=100)),
        _cluster(1, BoundingBox(l=40, t=40, r=140, b=140)),
        _cluster(2, BoundingBox(l=300, t=300, r=360, b=360)),
        _cluster(3, BoundingBox(l=0, t=0, r=100, b=100)),
    ]
    cells = [
        _text_cell(0, BoundingBox(l=10, t=10, r=30, b=30)),
        _text_cell(1, BoundingBox(l=50, t=50, r=80, b=80)),
        _text_cell(2, BoundingBox(l=310, t=310, r=350, b=350)),
        _text_cell(3, BoundingBox(l=180, t=180, r=190, b=190)),
        _text_cell(4, BoundingBox(l=0, t=0, r=0, b=10)),
        _text_cell(5, BoundingBox(l=20, t=20, r=40, b=40), text=" "),
    ]
    page = _PageStub(cells)

    postprocessor = LayoutPostprocessor(page, clusters, LayoutPostprocessorOptions())
    assigned = postprocessor._assign_cells_to_clusters(clusters)

    assert {
        cluster.id: [cell.index for cell in cluster.cells] for cluster in assigned
    } == _reference_assignments(clusters, cells)


def test_assign_cells_to_clusters_indexes_passed_clusters() -> None:
    cells = [_text_cell(0, BoundingBox(l=10, t=10, r=30, b=30))]
    stale_clusters = [_cluster(0, BoundingBox(l=300, t=300, r=360, b=360))]
    page = _PageStub(cells)
    postprocessor = LayoutPostprocessor(
        page, stale_clusters, LayoutPostprocessorOptions()
    )
    current_clusters = [_cluster(0, BoundingBox(l=0, t=0, r=100, b=100))]

    assigned = postprocessor._assign_cells_to_clusters(current_clusters)

    assert [cell.index for cell in assigned[0].cells] == [0]


def test_nested_same_label_clusters_resolve_before_bbox_adjustment() -> None:
    cells = [
        _text_cell(
            0,
            BoundingBox(l=10.0, t=10.0, r=90.0, b=20.0),
            text="Design Review Summary: Greenhouse Monitoring Dashboard",
        ),
        _text_cell(
            1,
            # Deliberately extends beyond the outer cluster to model partial overlap.
            BoundingBox(l=75.0, t=45.0, r=110.0, b=80.0),
            text="01/01/2025",
        ),
    ]

    outer = _cluster(
        0,
        BoundingBox(l=0.0, t=0.0, r=100.0, b=100.0),
        DocItemLabel.SECTION_HEADER,
        confidence=0.714,
    )
    nested = _cluster(
        1,
        BoundingBox(l=70.0, t=40.0, r=105.0, b=80.0),
        DocItemLabel.SECTION_HEADER,
        confidence=0.530,
    )

    page = _PageStub(cells)
    postprocessor = LayoutPostprocessor(
        page,
        [outer, nested],
        LayoutPostprocessorOptions(),
    )

    result = postprocessor._process_regular_clusters()

    assert len(result) == 1
    assert result[0].id == outer.id
    assert [cell.index for cell in result[0].cells] == [0, 1]


def test_cross_type_overlaps_removes_picture_coinciding_with_table() -> None:
    # The layout model proposes the same region as both a PICTURE and a TABLE.
    # The PICTURE (near-identical bbox, high IoU) must be removed; the TABLE kept.
    processor = object.__new__(LayoutPostprocessor)
    processor.regular_clusters = []

    table = _cluster(
        1,
        BoundingBox(l=10, t=10, r=200, b=150),
        DocItemLabel.TABLE,
        confidence=0.72,
    )
    picture = _cluster(
        2,
        BoundingBox(l=10, t=10, r=200, b=150),
        DocItemLabel.PICTURE,
        confidence=0.81,
    )

    result = processor._handle_cross_type_overlaps([table, picture])

    labels = {c.label for c in result}
    assert DocItemLabel.TABLE in labels
    assert DocItemLabel.PICTURE not in labels


def test_cross_type_overlaps_removes_picture_coinciding_with_document_index() -> None:
    # Same rule as PICTURE-vs-TABLE: a near-identical PICTURE against a
    # DOCUMENT_INDEX must be dropped so the richer structured label survives.
    processor = object.__new__(LayoutPostprocessor)
    processor.regular_clusters = []

    doc_index = _cluster(
        1,
        BoundingBox(l=10, t=10, r=200, b=150),
        DocItemLabel.DOCUMENT_INDEX,
        confidence=0.72,
    )
    picture = _cluster(
        2,
        BoundingBox(l=10, t=10, r=200, b=150),
        DocItemLabel.PICTURE,
        confidence=0.81,
    )

    result = processor._handle_cross_type_overlaps([doc_index, picture])

    labels = {c.label for c in result}
    assert DocItemLabel.DOCUMENT_INDEX in labels
    assert DocItemLabel.PICTURE not in labels


def test_cross_type_overlaps_keeps_picture_not_overlapping_table() -> None:
    # A genuine figure elsewhere on the page must be preserved.
    processor = object.__new__(LayoutPostprocessor)
    processor.regular_clusters = []

    table = _cluster(1, BoundingBox(l=10, t=10, r=200, b=150), DocItemLabel.TABLE)
    picture = _cluster(2, BoundingBox(l=10, t=300, r=200, b=450), DocItemLabel.PICTURE)

    result = processor._handle_cross_type_overlaps([table, picture])

    ids = {c.id for c in result}
    assert ids == {1, 2}


def test_cross_type_overlaps_keeps_both_when_picture_clearly_more_confident() -> None:
    # The near-tie label preference only fires when confidences are within 0.1.
    # A near-identical PICTURE that is clearly more confident than the TABLE is
    # outside our envelope, so we leave both in place. Downstream (or a future
    # dedicated PICTURE/TABLE sieve) can decide what to do with the pair.
    processor = object.__new__(LayoutPostprocessor)
    processor.regular_clusters = []

    table = _cluster(
        1, BoundingBox(l=10, t=10, r=200, b=150), DocItemLabel.TABLE, confidence=0.55
    )
    picture = _cluster(
        2,
        BoundingBox(l=10, t=10, r=200, b=150),
        DocItemLabel.PICTURE,
        confidence=0.95,
    )

    result = processor._handle_cross_type_overlaps([table, picture])

    ids = {c.id for c in result}
    assert ids == {1, 2}


def test_cross_type_overlaps_keeps_small_picture_inside_table() -> None:
    # A small figure fully contained in a large table (high containment but low IoU)
    # must NOT be removed -- only a near-coinciding picture is a true mislabel.
    processor = object.__new__(LayoutPostprocessor)
    processor.regular_clusters = []

    table = _cluster(1, BoundingBox(l=0, t=0, r=400, b=400), DocItemLabel.TABLE)
    small_picture = _cluster(
        2, BoundingBox(l=10, t=10, r=60, b=60), DocItemLabel.PICTURE
    )

    result = processor._handle_cross_type_overlaps([table, small_picture])

    ids = {c.id for c in result}
    assert ids == {1, 2}


def _bbox(left: float, top: float, right: float, bottom: float) -> BoundingBox:
    return BoundingBox(l=left, t=top, r=right, b=bottom)


def test_cross_type_overlaps_removes_kvregion_coinciding_with_table() -> None:
    # A KEY_VALUE_REGION that nearly covers the same area as a TABLE should be
    # dropped in favour of the TABLE. Previously this check was unreachable because
    # TABLE is in WRAPPER_TYPES and therefore never appears in regular_clusters.
    processor = object.__new__(LayoutPostprocessor)

    table = _cluster(
        1, BoundingBox(l=10, t=10, r=200, b=150), DocItemLabel.TABLE, confidence=0.85
    )
    kvr = _cluster(
        2,
        BoundingBox(l=10, t=10, r=200, b=150),
        DocItemLabel.KEY_VALUE_REGION,
        confidence=0.80,
    )

    result = processor._handle_cross_type_overlaps([table, kvr])

    labels = {c.label for c in result}
    assert DocItemLabel.TABLE in labels
    assert DocItemLabel.KEY_VALUE_REGION not in labels


def test_cross_type_overlaps_keeps_kvregion_not_overlapping_table() -> None:
    # A KEY_VALUE_REGION on a different part of the page should not be affected.
    processor = object.__new__(LayoutPostprocessor)

    table = _cluster(1, BoundingBox(l=10, t=10, r=200, b=150), DocItemLabel.TABLE)
    kvr = _cluster(
        2, BoundingBox(l=10, t=300, r=200, b=450), DocItemLabel.KEY_VALUE_REGION
    )

    result = processor._handle_cross_type_overlaps([table, kvr])

    ids = {c.id for c in result}
    assert ids == {1, 2}


def test_cross_type_overlaps_removes_form_coinciding_with_table() -> None:
    # A FORM whose bbox is near-identical to a TABLE should lose to the structured
    # TABLE.
    processor = object.__new__(LayoutPostprocessor)

    table = _cluster(
        1, BoundingBox(l=10, t=10, r=200, b=150), DocItemLabel.TABLE, confidence=0.80
    )
    form = _cluster(
        2, BoundingBox(l=10, t=10, r=200, b=150), DocItemLabel.FORM, confidence=0.75
    )

    result = processor._handle_cross_type_overlaps([table, form])

    labels = {c.label for c in result}
    assert DocItemLabel.TABLE in labels
    assert DocItemLabel.FORM not in labels


def test_cross_type_overlaps_keeps_form_containing_small_table() -> None:
    # A TABLE that only overlaps a portion of a larger FORM must NOT drop the FORM.
    # This is the guard-rail against the previous intersection_over_self behaviour,
    # which would have removed the FORM whenever a TABLE landed anywhere inside it.
    processor = object.__new__(LayoutPostprocessor)

    form = _cluster(
        1, BoundingBox(l=0, t=0, r=400, b=400), DocItemLabel.FORM, confidence=0.80
    )
    table = _cluster(
        2, BoundingBox(l=20, t=20, r=120, b=120), DocItemLabel.TABLE, confidence=0.80
    )

    result = processor._handle_cross_type_overlaps([form, table])

    ids = {c.id for c in result}
    assert ids == {1, 2}


def test_cross_type_overlaps_keeps_form_when_clearly_more_confident() -> None:
    # Label preference only applies when the two heads are similarly confident.
    # A near-identical FORM proposal that is clearly more confident than the TABLE
    # must survive.
    processor = object.__new__(LayoutPostprocessor)

    table = _cluster(
        1, BoundingBox(l=10, t=10, r=200, b=150), DocItemLabel.TABLE, confidence=0.55
    )
    form = _cluster(
        2, BoundingBox(l=10, t=10, r=200, b=150), DocItemLabel.FORM, confidence=0.95
    )

    result = processor._handle_cross_type_overlaps([table, form])

    ids = {c.id for c in result}
    assert ids == {1, 2}


def test_cross_type_overlaps_keeps_document_index_over_coinciding_table() -> None:
    # DOCUMENT_INDEX carries the "this is an index/TOC" semantic and is treated as
    # a table downstream anyway, so a near-identical TABLE proposal must lose.
    processor = object.__new__(LayoutPostprocessor)

    table = _cluster(
        1, BoundingBox(l=10, t=10, r=200, b=150), DocItemLabel.TABLE, confidence=0.80
    )
    doc_index = _cluster(
        2,
        BoundingBox(l=10, t=10, r=200, b=150),
        DocItemLabel.DOCUMENT_INDEX,
        confidence=0.75,
    )

    result = processor._handle_cross_type_overlaps([table, doc_index])

    labels = {c.label for c in result}
    assert DocItemLabel.DOCUMENT_INDEX in labels
    assert DocItemLabel.TABLE not in labels


def test_cross_type_overlaps_keeps_table_when_clearly_more_confident_than_docindex() -> (
    None
):
    # Same confidence gate in the DocIndex direction: a clearly-more-confident
    # TABLE proposal is not overridden by a low-confidence DOCUMENT_INDEX.
    processor = object.__new__(LayoutPostprocessor)

    table = _cluster(
        1, BoundingBox(l=10, t=10, r=200, b=150), DocItemLabel.TABLE, confidence=0.95
    )
    doc_index = _cluster(
        2,
        BoundingBox(l=10, t=10, r=200, b=150),
        DocItemLabel.DOCUMENT_INDEX,
        confidence=0.55,
    )

    result = processor._handle_cross_type_overlaps([table, doc_index])

    ids = {c.id for c in result}
    assert ids == {1, 2}


@pytest.mark.parametrize(
    "container_label",
    [DocItemLabel.FORM, DocItemLabel.KEY_VALUE_REGION],
)
def test_container_nests_structured_children(container_label: DocItemLabel) -> None:
    container = _cluster(1, _bbox(0, 0, 400, 400), container_label, confidence=0.65)
    table = _cluster(2, _bbox(10, 10, 150, 100), DocItemLabel.TABLE, confidence=0.88)
    picture = _cluster(
        3, _bbox(200, 200, 300, 300), DocItemLabel.PICTURE, confidence=0.82
    )
    text = _cluster(4, _bbox(20, 20, 140, 80), DocItemLabel.TEXT, confidence=0.9)

    result = _process_special_clusters(container, table, picture, text)

    by_id = {cluster.id: cluster for cluster in result}
    assert set(by_id) == {1, 2, 3}
    assert [child.id for child in by_id[1].children] == [2, 3]
    assert [child.id for child in by_id[2].children] == [4]
    assert by_id[3].children == []


def test_container_direct_text_remains_available_for_reading_order() -> None:
    container = _cluster(1, _bbox(0, 0, 400, 400), DocItemLabel.FORM, confidence=0.8)
    caption = _cluster(
        2, _bbox(10, 300, 300, 350), DocItemLabel.CAPTION, confidence=0.8
    )

    result = _postprocessor(container, caption).postprocess()

    by_id = {cluster.id: cluster for cluster in result}
    assert set(by_id) == {1, 2}
    assert [child.id for child in by_id[1].children] == [2]


@pytest.mark.parametrize(
    "child_label",
    [DocItemLabel.TABLE, DocItemLabel.PICTURE],
)
def test_container_does_not_wrap_nearly_identical_child(
    child_label: DocItemLabel,
) -> None:
    container = _cluster(1, _bbox(0, 0, 400, 400), DocItemLabel.FORM, confidence=0.65)
    child = _cluster(2, _bbox(2, 2, 398, 398), child_label, confidence=0.88)

    result = _process_special_clusters(container, child)

    assert [cluster.id for cluster in result] == [2]


def test_filtered_full_page_picture_does_not_remove_container() -> None:
    container = _cluster(1, _bbox(0, 0, 1000, 1000), DocItemLabel.FORM, confidence=0.8)
    picture = _cluster(2, _bbox(0, 0, 1000, 1000), DocItemLabel.PICTURE, confidence=0.8)

    result = _process_special_clusters(container, picture)

    assert [cluster.id for cluster in result] == [1]


def test_removed_picture_does_not_remove_container() -> None:
    container = _cluster(1, _bbox(0, 0, 100, 100), DocItemLabel.FORM, confidence=0.8)
    picture = _cluster(2, _bbox(10, 0, 110, 100), DocItemLabel.PICTURE, confidence=0.8)
    table = _cluster(3, _bbox(20, 0, 120, 100), DocItemLabel.TABLE, confidence=0.8)

    result = _process_special_clusters(container, picture, table)

    assert {cluster.id for cluster in result} == {1, 3}


def test_structured_child_uses_tightest_container() -> None:
    form = _cluster(1, _bbox(0, 0, 300, 300), DocItemLabel.FORM, confidence=0.7)
    key_value_region = _cluster(
        2, _bbox(100, 100, 350, 350), DocItemLabel.KEY_VALUE_REGION, confidence=0.7
    )
    table = _cluster(3, _bbox(150, 150, 200, 200), DocItemLabel.TABLE, confidence=0.9)
    text = _cluster(4, _bbox(160, 160, 190, 190), DocItemLabel.TEXT, confidence=0.9)

    result = _process_special_clusters(form, key_value_region, table, text)

    by_id = {cluster.id: cluster for cluster in result}
    assert by_id[1].children == []
    assert [child.id for child in by_id[2].children] == [3]
    assert [child.id for child in by_id[3].children] == [4]


def test_direct_child_uses_tightest_container() -> None:
    form = _cluster(1, _bbox(0, 0, 300, 300), DocItemLabel.FORM, confidence=0.7)
    key_value_region = _cluster(
        2, _bbox(100, 100, 350, 350), DocItemLabel.KEY_VALUE_REGION, confidence=0.7
    )
    text = _cluster(3, _bbox(150, 150, 200, 200), DocItemLabel.TEXT, confidence=0.9)

    result = _process_special_clusters(form, key_value_region, text)

    by_id = {cluster.id: cluster for cluster in result}
    assert by_id[1].children == []
    assert [child.id for child in by_id[2].children] == [3]


def _line_cell(
    index: int,
    top: float,
    *,
    left: float = 10,
    right: float = 200,
    height: float = 12,
) -> TextCell:
    return _text_cell(
        index,
        BoundingBox(l=left, t=top, r=right, b=top + height),
        text=f"line-{index}",
    )


def _assigned_lines(cells: list[TextCell], *clusters: Cluster) -> dict[int, list[int]]:
    page = _PageStub(cells)
    page.size = Size(width=1000, height=1000)
    processor = LayoutPostprocessor(page, list(clusters), LayoutPostprocessorOptions())
    processed = processor._process_regular_clusters()
    return {cluster.id: [cell.index for cell in cluster.cells] for cluster in processed}


def _paragraph_lines() -> list[TextCell]:
    """Six lines. Line 1 sticks out of the tight box by a fraction of a point."""
    return [
        _line_cell(0, 0),
        _line_cell(1, 20, right=200.5),
        _line_cell(2, 40),
        _line_cell(3, 60),
        _line_cell(4, 80),
        _line_cell(5, 100),
    ]


@pytest.mark.parametrize("label", [DocItemLabel.TEXT, DocItemLabel.LIST_ITEM])
def test_alternating_lines_stay_with_the_more_confident_paragraph(
    label: DocItemLabel,
) -> None:
    # #5824. Box A (0.74) covers the first paragraph. Box B (0.54) also covers
    # the next paragraphs. Ties and a near-tie give A, B, A, B the first four
    # lines. Those four lines are one paragraph. The later lines stay with B.
    cells = _paragraph_lines()
    tight = _cluster(1, BoundingBox(l=10, t=0, r=200, b=69), label, confidence=0.74)
    wide = _cluster(2, BoundingBox(l=0, t=0, r=220, b=130), label, confidence=0.54)

    assert _assigned_lines(cells, tight, wide) == {1: [0, 1, 2, 3], 2: [4, 5]}


def test_weak_page_box_does_not_join_distant_paragraph_tails() -> None:
    # #5824 page 47. A weak box over the page takes only the short last line of
    # two paragraphs, hundreds of points apart. Each line returns to its paragraph.
    cells = [
        _line_cell(0, 0, right=400),
        _line_cell(1, 30, right=400),
        _line_cell(2, 60, right=400),
        _line_cell(3, 90, right=80),
        _line_cell(10, 300, right=400),
        _line_cell(11, 330, right=400),
        _line_cell(12, 360, right=400),
        _line_cell(13, 390, right=80),
    ]
    first = _cluster(1, BoundingBox(l=10, t=0, r=400, b=99), confidence=0.80)
    fifth = _cluster(5, BoundingBox(l=10, t=300, r=400, b=399), confidence=0.78)
    weak = _cluster(9, BoundingBox(l=0, t=0, r=500, b=500), confidence=0.52)

    assert _assigned_lines(cells, first, fifth, weak) == {
        1: [0, 1, 2, 3],
        5: [10, 11, 12, 13],
    }


def test_adjacent_column_keeps_both_lines_of_a_real_paragraph() -> None:
    # Owners A, A, C, B, C. C is one paragraph. B is the adjacent column and
    # its line sits between C's lines in source order. A covers 0.6 of C's
    # first line and is more confident. The lines are one pitch apart, and
    # B does not meet C, so C keeps both lines.
    cells = [
        _line_cell(0, 0),
        _line_cell(1, 20),
        _line_cell(2, 40),
        _line_cell(3, 40, left=300, right=480),
        _line_cell(4, 60),
    ]
    paragraph_a = _cluster(1, BoundingBox(l=10, t=0, r=200, b=47.2), confidence=0.90)
    column_b = _cluster(2, BoundingBox(l=300, t=40, r=480, b=52), confidence=0.75)
    paragraph_c = _cluster(3, BoundingBox(l=10, t=40, r=200, b=72), confidence=0.70)

    assert _assigned_lines(cells, paragraph_a, column_b, paragraph_c) == {
        1: [0, 1],
        2: [3],
        3: [2, 4],
    }


def test_confident_box_reclaims_an_interior_line_from_a_later_paragraph() -> None:
    # #5824 page 70. The weaker box covers the page and wins one middle line
    # by 1.0000 against 0.997. That line must not join the later paragraph.
    cells = [_line_cell(index, index * 20) for index in range(8)]
    cells[2] = _line_cell(2, 40, right=200.5)
    paragraph = _cluster(1, BoundingBox(l=10, t=0, r=200, b=92), confidence=0.80)
    later = _cluster(2, BoundingBox(l=0, t=0, r=220, b=180), confidence=0.55)

    assert _assigned_lines(cells, paragraph, later) == {
        1: [0, 1, 2, 3, 4],
        2: [5, 6, 7],
    }


def test_reclaimed_quotation_line_leaves_separate_runs_in_source_order() -> None:
    # The weak box owns the end of the first quotation (0), the end of the
    # paragraph (3, 4), and a line in the next quotation (6). Once the next
    # quotation takes back line 6, the paragraph still separates the two runs.
    cells = [
        _line_cell(0, 0, right=110),
        _line_cell(1, 20),
        _line_cell(2, 40),
        _line_cell(3, 60, right=120),
        _line_cell(4, 80, right=100),
        _line_cell(5, 100),
        _line_cell(6, 120, right=200.5),
        _line_cell(7, 140),
        _line_cell(8, 160),  # Orphan line.
    ]
    paragraph = _cluster(1, _bbox(10, 20, 200, 52), confidence=0.80)
    quotation = _cluster(2, _bbox(10, 100, 200, 152), confidence=0.85)
    weak = _cluster(3, _bbox(0, 0, 220, 133), confidence=0.55)
    processor = LayoutPostprocessor(
        _PageStub(cells), [paragraph, quotation, weak], LayoutPostprocessorOptions()
    )

    clusters = processor.postprocess()

    assert [[cell.index for cell in cluster.cells] for cluster in clusters] == [
        [0],
        [1, 2],
        [3, 4],
        [5, 6, 7],
        [8],
    ]
    assert clusters[0].bbox == _bbox(10, 0, 110, 12)
    assert clusters[2].bbox == _bbox(10, 60, 120, 92)
    assert len({cluster.id for cluster in clusters}) == len(clusters)


def test_weak_box_returns_trailing_lines_to_their_paragraphs() -> None:
    # Page 7. Box 13 takes two short final lines, the preceding paragraph line
    # that extends past box 4, and an interior line from the second quotation.
    line_boxes = [
        (125.4, 74.5, 497.0, 84.5),
        (125.4, 85.6, 489.0, 95.6),
        (125.4, 96.8, 495.0, 106.8),
        (125.4, 107.9, 491.0, 117.9),
        (125.4, 119.0, 493.0, 129.0),
        (125.4, 132.0, 377.4, 140.6),
        (90.0, 150.0, 503.3, 160.3),
        (90.0, 163.8, 499.5, 174.1),
        (90.0, 177.6, 501.0, 187.9),
        (90.0, 191.4, 503.4, 201.7),
        (90.0, 205.2, 312.9, 215.5),
        (125.4, 224.5, 500.0, 234.5),
        (125.4, 235.8, 501.8, 245.8),
        (125.4, 247.1, 498.5, 257.1),
        (125.4, 258.4, 499.0, 268.4),
        (125.4, 269.7, 501.0, 279.7),
        (125.4, 281.0, 499.5, 291.0),
        (125.4, 292.3, 500.5, 302.3),
        (125.4, 303.6, 390.0, 313.6),
    ]
    cells = [_text_cell(index, _bbox(*box)) for index, box in enumerate(line_boxes)]
    first_quotation = _cluster(2, _bbox(124.3, 71.1, 497.4, 138.4), confidence=0.719)
    paragraph = _cluster(4, _bbox(88.9, 146.6, 503.3, 214.6), confidence=0.707)
    second_quotation = _cluster(5, _bbox(124.4, 220.9, 501.7, 311.9), confidence=0.701)
    weak = _cluster(13, _bbox(88.6, 70.7, 503.6, 311.4), confidence=0.609)
    processor = LayoutPostprocessor(
        _PageStub(cells),
        [first_quotation, paragraph, second_quotation, weak],
        LayoutPostprocessorOptions(),
    )

    clusters = processor.postprocess()

    assigned = [
        (cluster.id, [cell.index for cell in cluster.cells]) for cluster in clusters
    ]
    assert assigned == [
        (2, list(range(6))),
        (4, list(range(6, 11))),
        (5, list(range(11, 19))),
    ]


def test_first_line_of_the_next_paragraph_does_not_join_the_previous_one() -> None:
    # #5824 page 29. "Når det gjelder ..." starts the next paragraph and ends
    # 0.2 right of box 1, so weak box 8 keeps it. It starts below box 0 after the
    # paragraph gap, so it must not join box 0 as a trailing line.
    line_boxes = [
        (90.0, 75.0, 400.0, 85.3),  # Lines only box 8 covers.
        (90.0, 88.8, 400.0, 99.1),
        *((90.0, 408.0 + 13.8 * k, 500.0, 418.3 + 13.8 * k) for k in range(5)),
        (90.0, 477.0, 503.0, 487.3),  # Sticks out of box 0, comes back.
        *((90.0, 490.8 + 13.8 * k, 500.0, 501.1 + 13.8 * k) for k in range(7)),
        (90.0, 588.0, 331.2, 598.3),  # "... bokstav b, c og e."
        (90.0, 607.8, 493.0, 618.1),  # "Når det gjelder ..."
        (90.0, 621.6, 463.7, 631.9),
        (90.0, 635.4, 480.0, 645.7),
    ]
    cells = [_text_cell(index, _bbox(*box)) for index, box in enumerate(line_boxes)]
    box_0 = _cluster(0, _bbox(89.4, 406.5, 502.9, 598.5), confidence=0.784)
    box_1 = _cluster(1, _bbox(89.3, 606.3, 492.8, 700.6), confidence=0.729)
    box_8 = _cluster(8, _bbox(89.4, 71.6, 503.0, 699.2), confidence=0.625)
    processor = LayoutPostprocessor(
        _PageStub(cells), [box_0, box_1, box_8], LayoutPostprocessorOptions()
    )

    clusters = processor.postprocess()

    by_cell = {cell.index: cluster.id for cluster in clusters for cell in cluster.cells}
    assert [by_cell[index] for index in range(2, 16)] == [0] * 14
    assert by_cell[16] != 0


def test_raised_character_keeps_its_line_with_the_more_confident_box() -> None:
    # tests/data/pdf/fixtures/script_position.pdf with the pypdfium2 backend.
    # The raised "2" of "mc2" lies fully in the tight line box and goes there on
    # the tie. The text around it sticks out of that box by half a point and goes
    # to the weak box over the paragraph. Interleaving gives it back, so the line
    # stays whole and script recovery has a baseline for the "2".
    cells = [
        _text_cell(1, _bbox(90.5, 75.4, 201.6, 83.5), "Einstein wrote E = mc"),
        _text_cell(2, _bbox(202.5, 74.0, 205.5, 78.7), "2"),
        _text_cell(3, _bbox(205.9, 75.3, 249.6, 83.5), " in 1905."),
        _text_cell(4, _bbox(90.3, 101.5, 143.6, 109.7), "Water is H"),
        _text_cell(5, _bbox(144.4, 106.0, 147.3, 110.7), "2"),
        _text_cell(6, _bbox(148.4, 101.2, 284.1, 109.6), "O and carbon dioxide is CO"),
        _text_cell(7, _bbox(285.3, 106.0, 290.5, 110.7), "2."),
    ]
    line = _cluster(4, _bbox(89.4, 71.3, 250.2, 83.0), confidence=0.768)
    weak = _cluster(5, _bbox(89.2, 71.4, 327.9, 187.8), confidence=0.538)

    assert _assigned_lines(cells, line, weak) == {4: [1, 2, 3], 5: [4, 5, 6, 7]}


def test_alternating_box_keeps_a_line_it_only_partly_covers() -> None:
    # The same turn-taking as #5824, but the tight box covers only 0.4 of line 3.
    # Line 1, which it does cover, comes back. Line 3 stays with the wide box.
    cells = _paragraph_lines()
    tight = _cluster(1, BoundingBox(l=10, t=0, r=200, b=64.8), confidence=0.74)
    wide = _cluster(2, BoundingBox(l=0, t=0, r=220, b=130), confidence=0.54)

    assert _assigned_lines(cells, tight, wide) == {1: [0, 1, 2], 2: [3, 4, 5]}


def test_contiguous_paragraphs_keep_a_boundary_line() -> None:
    # One handoff is not turn-taking. The next box keeps the boundary line even
    # when the previous box still covers most of it and has higher confidence.
    cells = [_line_cell(index, index * 20) for index in range(5)]
    first = _cluster(1, BoundingBox(l=10, t=0, r=200, b=47.2), confidence=0.90)
    second = _cluster(2, BoundingBox(l=10, t=40, r=200, b=100), confidence=0.70)

    assert _assigned_lines(cells, first, second) == {1: [0, 1], 2: [2, 3, 4]}


def test_third_cluster_keeps_both_lines_after_one_handoff() -> None:
    # Owners A, B, A, C, C. B sits between A's lines, so A takes that line
    # back. C meets A at one boundary only. A still covers 0.75 of C's first
    # line and is more confident, and C keeps both of its lines.
    cells = [_line_cell(index, index * 20) for index in range(5)]
    cells[1] = _line_cell(1, 20, right=200.5)
    paragraph = _cluster(1, BoundingBox(l=10, t=0, r=200, b=69), confidence=0.80)
    intruder = _cluster(2, BoundingBox(l=0, t=18, r=220, b=34), confidence=0.51)
    follower = _cluster(3, BoundingBox(l=0, t=55, r=220, b=120), confidence=0.60)

    assert _assigned_lines(cells, paragraph, intruder, follower) == {
        1: [0, 1, 2],
        3: [3, 4],
    }


def test_equal_confidence_boxes_keep_the_turn_assignment() -> None:
    cells = _paragraph_lines()
    first = _cluster(1, BoundingBox(l=10, t=0, r=200, b=69), confidence=0.80)
    second = _cluster(2, BoundingBox(l=0, t=0, r=220, b=130), confidence=0.80)

    assert _assigned_lines(cells, first, second) == {1: [0, 2], 2: [1, 3, 4, 5]}


def test_text_box_does_not_take_alternating_list_item_lines() -> None:
    cells = _paragraph_lines()
    text = _cluster(
        1, BoundingBox(l=10, t=0, r=200, b=69), DocItemLabel.TEXT, confidence=0.90
    )
    items = _cluster(
        2,
        BoundingBox(l=0, t=0, r=220, b=130),
        DocItemLabel.LIST_ITEM,
        confidence=0.60,
    )

    assert _assigned_lines(cells, text, items) == {1: [0, 2], 2: [1, 3, 4, 5]}
