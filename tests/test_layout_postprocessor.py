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


def _orphan_texts_of(clusters: list[Cluster], cells: list[TextCell]) -> list[str]:
    """Texts of the clusters that the regular pass makes on a 400 x 400 page."""
    postprocessor = LayoutPostprocessor(
        _PageStub(cells), clusters, LayoutPostprocessorOptions()
    )
    return [
        cell.text
        for cluster in postprocessor._process_regular_clusters()
        for cell in cluster.cells
    ]


def _orphan_texts(picture: Cluster, cells: list[TextCell]) -> list[str]:
    return _orphan_texts_of([picture], cells)


def _markers(
    count: int, first_index: int = 0, top: float = 20, glyph: str = "●"
) -> list[TextCell]:
    """Plot markers as a PDF parser reads R's ZapfDingbats circles."""
    return [
        _text_cell(
            first_index + i,
            _bbox(20 + 7 * i, top, 25 + 7 * i, top + 5),
            text=f"{glyph} {glyph}" if i % 4 == 0 else glyph,
        )
        for i in range(count)
    ]


# Pictures on the 400 x 400 page of `_orphan_texts` that hold the cells of
# `_markers` and the label cells below. `_process_special_clusters` drops the
# full-page picture and keeps the other one.
_PICTURE_BOXES = {
    "dropped-full-page": _bbox(0, 0, 400, 400),
    "kept": _bbox(10, 10, 390, 360),
}


def _labels() -> list[TextCell]:
    return [
        _text_cell(100, _bbox(20, 300, 120, 310), text="Proportions of cured"),
        _text_cell(101, _bbox(20, 320, 120, 330), text="0.2 0.4 0.6 0.8 1.0"),
        _text_cell(102, _bbox(20, 340, 60, 350), text="+ DHA"),
    ]


@pytest.mark.parametrize("box", _PICTURE_BOXES.values(), ids=_PICTURE_BOXES.keys())
def test_picture_keeps_plot_markers_out_of_text(box: BoundingBox) -> None:
    # Glyph markers would each become a text cluster: in the body when the
    # full-page filter drops the picture, and as children of a kept picture.
    # The labels stay text.
    picture = _cluster(1, box, DocItemLabel.PICTURE, 0.95)

    texts = _orphan_texts(picture, _markers(30) + _labels())

    assert texts == ["Proportions of cured", "0.2 0.4 0.6 0.8 1.0", "+ DHA"]


@pytest.mark.parametrize(
    "glyph",
    ["●", "■", "▲", "▼", "◆", "○", "□"],
    ids=["circle", "square", "up", "down", "diamond", "hollow-circle", "hollow-square"],
)
def test_kept_picture_keeps_each_geometric_shape_marker_out_of_text(
    glyph: str,
) -> None:
    picture = _cluster(1, _PICTURE_BOXES["kept"], DocItemLabel.PICTURE, 0.95)

    texts = _orphan_texts(picture, _markers(30, glyph=glyph) + _labels())

    assert texts == ["Proportions of cured", "0.2 0.4 0.6 0.8 1.0", "+ DHA"]


def test_picture_keeps_legend_cells_with_a_shape_and_text() -> None:
    picture = _cluster(1, _PICTURE_BOXES["kept"], DocItemLabel.PICTURE, 0.95)
    legend = [
        _text_cell(100, _bbox(20, 300, 90, 310), text="● Group A"),
        _text_cell(101, _bbox(20, 320, 90, 330), text="■ Group B"),
    ]

    texts = _orphan_texts(picture, _markers(30) + legend)

    assert texts == ["● Group A", "■ Group B"]


@pytest.mark.parametrize("box", _PICTURE_BOXES.values(), ids=_PICTURE_BOXES.keys())
def test_picture_removes_30_marker_cells(box: BoundingBox) -> None:
    picture = _cluster(1, box, DocItemLabel.PICTURE, 0.95)

    texts = _orphan_texts(picture, _markers(30))

    assert texts == []


@pytest.mark.parametrize("box", _PICTURE_BOXES.values(), ids=_PICTURE_BOXES.keys())
def test_picture_keeps_29_marker_cells_as_text(box: BoundingBox) -> None:
    picture = _cluster(1, box, DocItemLabel.PICTURE, 0.95)
    cells = _markers(29)

    texts = _orphan_texts(picture, cells)

    assert texts == [cell.text for cell in cells]


@pytest.mark.parametrize("bottom", [370, 300], ids=["dropped-full-page", "kept"])
def test_marker_cells_outside_picture_stay_text(bottom: float) -> None:
    picture = _cluster(1, _bbox(0, 0, 400, bottom), DocItemLabel.PICTURE, 0.95)
    inside = _markers(30)
    outside = _markers(30, first_index=50, top=380)

    texts = _orphan_texts(picture, inside + outside)

    assert texts == [cell.text for cell in outside]


def test_marker_cell_in_two_pictures_is_removed_when_either_has_enough() -> None:
    # The large picture holds all 30 markers. The small one overlaps it and
    # holds only the first 6, fewer than the minimum.
    large = _cluster(1, _bbox(10, 10, 390, 200), DocItemLabel.PICTURE, 0.95)
    small = _cluster(2, _bbox(10, 10, 60, 40), DocItemLabel.PICTURE, 0.9)

    texts = _orphan_texts_of([large, small], _markers(30) + _labels())

    assert texts == ["Proportions of cured", "0.2 0.4 0.6 0.8 1.0", "+ DHA"]


def test_marker_cells_split_over_pictures_below_the_minimum_stay_text() -> None:
    # Each picture holds 29 cells, one fewer than the minimum; together they
    # hold more.
    upper = _cluster(1, _bbox(10, 10, 390, 100), DocItemLabel.PICTURE, 0.95)
    lower = _cluster(2, _bbox(10, 150, 390, 250), DocItemLabel.PICTURE, 0.95)
    cells = _markers(29) + _markers(29, first_index=50, top=170)

    texts = _orphan_texts_of([upper, lower], cells)

    assert texts == [cell.text for cell in cells]


@pytest.mark.parametrize(
    "clusters",
    [
        [],
        [_cluster(1, _bbox(10, 10, 390, 360), DocItemLabel.TABLE, 0.95)],
    ],
    ids=["no-cluster", "table"],
)
def test_marker_cells_stay_text_without_a_picture(clusters: list[Cluster]) -> None:
    cells = _markers(30)

    texts = _orphan_texts_of(clusters, cells)

    assert texts == [cell.text for cell in cells]


def _answer_grid(rows: int) -> tuple[list[TextCell], list[TextCell]]:
    """Question labels and the three answer marks of each row of a check-box
    grid, one filled and two hollow circles."""
    questions = [
        _text_cell(
            100 + row, _bbox(20, 30 + 15 * row, 150, 40 + 15 * row), text=f"Q{row}"
        )
        for row in range(rows)
    ]
    answers = [
        _text_cell(
            3 * row + col,
            _bbox(200 + 20 * col, 30 + 15 * row, 205 + 20 * col, 35 + 15 * row),
            text="●" if col == 0 else "○",
        )
        for row in range(rows)
        for col in range(3)
    ]
    return questions, answers


def test_picture_keeps_a_small_grid_of_glyph_only_cells_as_text() -> None:
    # The minimum count protects a figure with up to 29 cells that are only
    # geometric shapes, here the 12 answer marks of a four-row grid.
    picture = _cluster(1, _PICTURE_BOXES["kept"], DocItemLabel.PICTURE, 0.95)
    questions, answers = _answer_grid(4)

    texts = _orphan_texts(picture, questions + answers)

    assert texts == [cell.text for cell in questions + answers]


def test_picture_removes_a_large_grid_of_glyph_only_cells() -> None:
    # A known limit: the rule cannot tell plot markers from other cells of only
    # geometric shapes. The 30 answer marks of a ten-row grid in a confident
    # picture lose their text. The question labels stay.
    picture = _cluster(1, _PICTURE_BOXES["kept"], DocItemLabel.PICTURE, 0.95)
    questions, answers = _answer_grid(10)

    texts = _orphan_texts(picture, questions + answers)

    assert texts == [f"Q{row}" for row in range(10)]


@pytest.mark.parametrize("box", _PICTURE_BOXES.values(), ids=_PICTURE_BOXES.keys())
def test_picture_below_threshold_keeps_marker_cells_as_text(box: BoundingBox) -> None:
    picture = _cluster(1, box, DocItemLabel.PICTURE, 0.3)
    cells = _markers(30)

    texts = _orphan_texts(picture, cells)

    assert texts == [cell.text for cell in cells]


@pytest.mark.parametrize("box", _PICTURE_BOXES.values(), ids=_PICTURE_BOXES.keys())
@pytest.mark.parametrize("text", ["•", "☐", "✓", "+", "\u2212", "★"])
def test_picture_keeps_other_symbol_cells_as_text(text: str, box: BoundingBox) -> None:
    # Bullets, check boxes, check marks, signs and stars can carry content, so
    # only geometric shapes count as plot markers.
    picture = _cluster(1, box, DocItemLabel.PICTURE, 0.95)
    cells = [
        _text_cell(i, _bbox(20, 20 + 10 * i, 25, 25 + 10 * i), text=text)
        for i in range(30)
    ]

    texts = _orphan_texts(picture, cells)

    assert texts == [text] * 30


def test_kept_picture_children_are_its_labels_without_its_markers() -> None:
    # The children of a kept picture are what a Markdown export with
    # traverse_pictures=True writes as the picture's text.
    picture = _cluster(1, _PICTURE_BOXES["kept"], DocItemLabel.PICTURE, 0.95)
    postprocessor = LayoutPostprocessor(
        _PageStub(_markers(30) + _labels()), [picture], LayoutPostprocessorOptions()
    )

    result = postprocessor.postprocess()

    assert [cluster.id for cluster in result] == [1]
    assert [cell.text for child in result[0].children for cell in child.cells] == [
        "Proportions of cured",
        "0.2 0.4 0.6 0.8 1.0",
        "+ DHA",
    ]
