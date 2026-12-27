# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Section headers that are the emphasized first lines of a paragraph (issue #6003)."""

import pytest
from docling_core.types.doc import BoundingBox, DocItemLabel, Size
from docling_core.types.doc.page import (
    BoundingRectangle,
    PdfPageBoundaryType,
    PdfPageGeometry,
    SegmentedPdfPage,
    TextCell,
    TextDirection,
)

from docling.datamodel.base_models import Cluster, Page
from docling.datamodel.pipeline_options import LayoutPostprocessorOptions
from docling.utils.layout_postprocessor import LayoutPostprocessor

_LEFT = 100.0
_CHAR = 5.0
_HEIGHT = 10.0
_PITCH = 13.0

# The lines below are wrapped at 50 characters.
_BODY = [
    "The second reviewer checks the recording in a room",
    "that is quiet. The reviewer marks any defects on a",
    "timeline.",
]
_LEAD_IN = [
    "The archive team checks each new recording before",
    "publication and also covers the background noise.",
]


def _cells(
    lines: list[str],
    top: float,
    *,
    start: int = 0,
    left: float = _LEFT,
    height: float = _HEIGHT,
    direction: TextDirection = TextDirection.LEFT_TO_RIGHT,
) -> list[TextCell]:
    return [
        TextCell(
            index=start + i,
            rect=BoundingRectangle.from_bounding_box(
                BoundingBox(
                    l=left,
                    t=top + i * _PITCH,
                    r=left + len(line) * _CHAR,
                    b=top + i * _PITCH + height,
                )
            ),
            text=line,
            orig=line,
            text_direction=direction,
            from_ocr=False,
        )
        for i, line in enumerate(lines)
    ]


def _cluster(id: int, label: DocItemLabel, cells: list[TextCell]) -> Cluster:
    boxes = [cell.rect.to_bounding_box() for cell in cells]
    return Cluster(
        id=id, label=label, bbox=BoundingBox.enclosing_bbox(boxes), confidence=0.9
    )


def _postprocess(
    *parts: tuple[DocItemLabel, list[TextCell]], **options: bool
) -> list[tuple[DocItemLabel, list[str]]]:
    """Run the layout postprocessor on clusters that hold the given cells."""
    cells = [cell for _, part in parts for cell in part]
    box = BoundingBox(l=0, t=0, r=600, b=800)
    page = Page(page_no=1, size=Size(width=600, height=800))
    page.parsed_page = SegmentedPdfPage(
        dimension=PdfPageGeometry(
            angle=0,
            rect=BoundingRectangle.from_bounding_box(box),
            boundary_type=PdfPageBoundaryType.CROP_BOX,
            art_bbox=box,
            bleed_bbox=box,
            crop_bbox=box,
            media_bbox=box,
            trim_bbox=box,
        ),
        char_cells=[],
        word_cells=[],
        textline_cells=cells,
    )
    clusters = [_cluster(i, label, part) for i, (label, part) in enumerate(parts)]
    result = LayoutPostprocessor(
        page, clusters, LayoutPostprocessorOptions(**options)
    ).postprocess()
    for cluster in result:
        assert cluster.bbox == BoundingBox.enclosing_bbox(
            [cell.rect.to_bounding_box() for cell in cluster.cells] or [cluster.bbox]
        )
    return [(c.label, [cell.text for cell in c.cells]) for c in result]


def _header_and_body(
    header: list[str],
    body: list[str],
    *,
    gap: float = 0,
    header_left: float = _LEFT,
    header_height: float = _HEIGHT,
    direction: TextDirection = TextDirection.LEFT_TO_RIGHT,
) -> list[tuple[DocItemLabel, list[str]]]:
    return _postprocess(
        (
            DocItemLabel.SECTION_HEADER,
            _cells(
                header, 100, left=header_left, height=header_height, direction=direction
            ),
        ),
        (
            DocItemLabel.TEXT,
            _cells(
                body,
                100 + len(header) * _PITCH + gap,
                start=len(header),
                direction=direction,
            ),
        ),
    )


@pytest.mark.parametrize(
    ("header", "body"),
    [
        pytest.param(_LEAD_IN, _BODY, id="ends-with-the-sentence"),
        pytest.param(_LEAD_IN[1:], _BODY, id="one-line"),
        pytest.param(
            [_LEAD_IN[0], "publication and also covers background noise. The"],
            ["organization manages these steps in line with its", *_BODY[1:]],
            id="includes-a-word-of-the-next-sentence",
        ),
        pytest.param(
            [_LEAD_IN[0], "publication, and derives the estimates with expert"],
            ["adjustments where necessary. The other steps follow", *_BODY[1:]],
            id="stops-inside-the-sentence",
        ),
    ],
)
def test_paragraph_lead_in_stays_in_its_paragraph(header, body) -> None:
    assert _header_and_body(header, body) == [(DocItemLabel.TEXT, header + body)]


def test_lead_in_split_over_two_headers_is_merged() -> None:
    result = _postprocess(
        (DocItemLabel.SECTION_HEADER, _cells(_LEAD_IN[:1], 100)),
        (DocItemLabel.SECTION_HEADER, _cells(_LEAD_IN[1:], 100 + _PITCH, start=1)),
        (DocItemLabel.TEXT, _cells(_BODY, 100 + 2 * _PITCH, start=2)),
    )

    assert result == [(DocItemLabel.TEXT, _LEAD_IN + _BODY)]


def test_line_split_into_two_cells_is_read_as_one_line() -> None:
    """A change of font or color inside a line can start a new cell."""
    first, second = _LEAD_IN[1][:20], _LEAD_IN[1][20:]
    header = [
        *_cells([first], 100),
        *_cells([second], 100, start=1, left=_LEFT + 20 * _CHAR),
    ]

    result = _postprocess(
        (DocItemLabel.SECTION_HEADER, header),
        (DocItemLabel.TEXT, _cells(_BODY, 100 + _PITCH, start=2)),
    )

    assert result == [(DocItemLabel.TEXT, [first, second, *_BODY])]


@pytest.mark.parametrize(
    ("header", "body", "layout"),
    [
        pytest.param(["Audio quality review"], _BODY, {}, id="short-heading"),
        pytest.param(
            # "The" fits after "review.", so the author ended this line.
            [_LEAD_IN[0], "publication and review."],
            _BODY,
            {},
            id="line-ends-before-the-column-edge",
        ),
        pytest.param(
            ["Quality Review of New Recordings and Their Editors"],
            _BODY,
            {},
            id="full-line-heading-without-full-stop",
        ),
        pytest.param(
            ["How does the archive team check all new recordings?"],
            _BODY,
            {},
            id="question",
        ),
        pytest.param(
            ["2.1 The archive team checks each of the recordings."],
            _BODY,
            {},
            id="numbered-heading",
        ),
        pytest.param(_LEAD_IN, _BODY, {"gap": 5}, id="space-below"),
        pytest.param(_LEAD_IN, _BODY, {"header_height": 12.5}, id="larger-text"),
        pytest.param(_LEAD_IN, _BODY, {"header_left": 80}, id="other-left-edge"),
        pytest.param(
            ["The archive team checks each new recording before it is published."],
            _BODY,
            {},
            id="heading-wider-than-its-text",
        ),
        pytest.param(_LEAD_IN, _BODY[:1], {}, id="one-line-of-text"),
        pytest.param(
            _LEAD_IN,
            _BODY,
            {"direction": TextDirection.RIGHT_TO_LEFT},
            id="right-to-left",
        ),
    ],
)
def test_heading_is_kept(header, body, layout) -> None:
    assert _header_and_body(header, body, **layout) == [
        (DocItemLabel.SECTION_HEADER, header),
        (DocItemLabel.TEXT, body),
    ]


def test_text_in_another_column_is_not_merged() -> None:
    other_column = _cells(_BODY, 100 + 2 * _PITCH, start=2, left=400)

    result = _postprocess(
        (DocItemLabel.SECTION_HEADER, _cells(_LEAD_IN, 100)),
        (DocItemLabel.TEXT, other_column),
    )

    assert [label for label, _ in result] == [
        DocItemLabel.SECTION_HEADER,
        DocItemLabel.TEXT,
    ]


@pytest.mark.parametrize(
    ("last_line", "expected"),
    [
        ("検査は背景の雑音と音量とを対象とする。", [DocItemLabel.TEXT]),
        ("検査の範囲。", [DocItemLabel.SECTION_HEADER, DocItemLabel.TEXT]),
    ],
)
def test_text_without_spaces_wraps_between_characters(last_line, expected) -> None:
    """The next character, not the whole next line, must fit on the last line."""
    body = [
        "二人目の担当者が静かな部屋で録音を聴く",
        "担当者は時間軸に欠陥を記録して編集者へ",
        "送る。",
    ]

    assert [label for label, _ in _header_and_body([last_line], body)] == expected


def test_clusters_without_cells_are_left_alone() -> None:
    result = _postprocess(
        (DocItemLabel.SECTION_HEADER, _cells(_LEAD_IN, 100)),
        (DocItemLabel.TEXT, _cells(_BODY, 100 + 2 * _PITCH, start=2)),
        skip_cell_assignment=True,
    )

    assert [label for label, _ in result] == [
        DocItemLabel.SECTION_HEADER,
        DocItemLabel.TEXT,
    ]
