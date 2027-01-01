# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from docling_core.types.doc import DocItemLabel, Size

from docling.datamodel.base_models import BoundingBox, Cluster, Page
from docling.datamodel.pipeline_options import LayoutPostprocessorOptions
from docling.utils.layout_postprocessor import LayoutPostprocessor

BITMAP = BoundingBox(l=99, t=276, r=387, b=432)


def _cluster(index: int, label: DocItemLabel, bbox: BoundingBox) -> Cluster:
    return Cluster(id=index, label=label, bbox=bbox, confidence=0.9)


def _picture() -> Cluster:
    bbox = BoundingBox(l=88.5, t=257, r=375.1, b=423.1)
    return _cluster(1, DocItemLabel.PICTURE, bbox)


def _heading(top: float = 259.7) -> Cluster:
    bbox = BoundingBox(l=90, t=top, r=137.7, b=top + 12)
    return _cluster(2, DocItemLabel.SECTION_HEADER, bbox)


def _axis_label() -> Cluster:
    return _cluster(3, DocItemLabel.TEXT, BoundingBox(l=160, t=412, r=184, b=422.7))


def _legend() -> Cluster:
    return _cluster(4, DocItemLabel.TEXT, BoundingBox(l=200, t=262, r=260, b=272))


def _postprocess(
    clusters: list[Cluster], bitmaps: list[BoundingBox]
) -> dict[int, Cluster]:
    page = Page(page_no=1, size=Size(width=612, height=792))
    get_bitmap_rects = Mock(return_value=bitmaps)
    page._backend = SimpleNamespace(get_bitmap_rects=get_bitmap_rects)  # type: ignore[assignment]
    result = LayoutPostprocessor(
        page, clusters, LayoutPostprocessorOptions(skip_cell_assignment=True)
    ).postprocess()
    get_bitmap_rects.assert_called_once_with()
    return {cluster.id: cluster for cluster in result}


def test_heading_above_bitmap_is_not_a_picture_child() -> None:
    result = _postprocess([_picture(), _heading(), _axis_label()], [BITMAP])

    assert set(result) == {1, 2}
    assert result[2].label == DocItemLabel.SECTION_HEADER
    assert [child.id for child in result[1].children] == [3]
    assert result[1].bbox == BoundingBox(l=88.5, t=276, r=375.1, b=423.1)


def test_each_picture_is_trimmed_with_a_single_bitmap_lookup() -> None:
    def shifted(bbox: BoundingBox) -> BoundingBox:
        return bbox.model_copy(update={"t": bbox.t + 300, "b": bbox.b + 300})

    lower = [
        _cluster(cluster.id + 10, cluster.label, shifted(cluster.bbox))
        for cluster in (_picture(), _heading(), _axis_label())
    ]

    result = _postprocess(
        [_picture(), _heading(), _axis_label(), *lower], [BITMAP, shifted(BITMAP)]
    )

    assert set(result) == {1, 2, 11, 12}
    assert [child.id for child in result[1].children] == [3]
    assert [child.id for child in result[11].children] == [13]
    assert result[1].bbox.t == BITMAP.t
    assert result[11].bbox.t == BITMAP.t + 300


@pytest.mark.parametrize(
    ("bitmaps", "children"),
    [
        ([BoundingBox(l=88, t=256, r=376, b=424)], [_heading()]),
        ([], [_heading()]),
        ([BoundingBox(l=100, t=276, r=140, b=316)], [_heading()]),
        ([BITMAP], [_heading(), _legend()]),
        ([BoundingBox(l=99, t=300, r=387, b=432)], [_heading(top=284)]),
    ],
    ids=["on-bitmap", "no-bitmap", "icon-only", "other-text-above", "far-above"],
)
def test_heading_stays_a_picture_child(
    bitmaps: list[BoundingBox], children: list[Cluster]
) -> None:
    result = _postprocess([_picture(), *children], bitmaps)

    assert set(result) == {1}
    assert result[1].bbox == _picture().bbox
    assert {c.id for c in result[1].children} == {c.id for c in children}


def test_chart_title_printed_above_bitmap_is_kept_in_the_body() -> None:
    bbox = BoundingBox(l=190, t=261, r=296, b=273)
    title = _cluster(2, DocItemLabel.SECTION_HEADER, bbox)

    result = _postprocess([_picture(), title], [BITMAP])

    assert set(result) == {1, 2}
    assert result[1].children == []
