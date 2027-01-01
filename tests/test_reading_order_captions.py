# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Captions that are next to their graphic on the page, but not in reading order.

The boxes with a figure number come from issues #5569, #5572 and #5573 (PDF points).
Every test runs the real reading order first, because the order decides which
graphics a caption can reach without the page geometry.
"""

import pytest
from docling_core.types.doc.base import CoordOrigin, Size
from docling_core.types.doc.labels import DocItemLabel

from docling.models.postprocessing.reading_order_rb import (
    PageElement,
    ReadingOrderPredictor,
)

PAGE = Size(width=612.0, height=792.0)

PICTURE = DocItemLabel.PICTURE
CAPTION = DocItemLabel.CAPTION
TEXT = DocItemLabel.TEXT

# label, left, bottom, right, top
Box = tuple[DocItemLabel, float, float, float, float]


def _captions(*boxes: Box) -> dict[int, list[int]]:
    """Predict the caption links; an element's cid is its position in `boxes`."""
    predictor = ReadingOrderPredictor()
    ordered = predictor.predict_reading_order(
        [
            PageElement(
                cid=cid,
                page_no=1,
                page_size=PAGE,
                label=label,
                l=left,
                b=bottom,
                r=right,
                t=top,
                coord_origin=CoordOrigin.BOTTOMLEFT,
            )
            for cid, (label, left, bottom, right, top) in enumerate(boxes)
        ]
    )
    links = predictor.predict_to_captions(ordered)

    # The geometry must not depend on the direction of the y axis.
    flipped = [
        element.model_copy(
            update={
                "t": PAGE.height - element.t,
                "b": PAGE.height - element.b,
                "coord_origin": CoordOrigin.TOPLEFT,
            }
        )
        for element in ordered
    ]
    assert predictor.predict_to_captions(flipped) == links
    return links


@pytest.mark.parametrize(
    "picture",
    [(PICTURE, 73, 564, 354, 709), (PICTURE, 87, 588, 378, 708)],
    ids=["figure-15-7", "figure-1-3"],
)
def test_caption_in_the_margin_links_to_the_picture_beside_it(picture: Box):
    # #5572: the body text under the picture is read before the margin column.
    assert _captions(
        picture,
        (CAPTION, 381, 640, 512, 709),
        (TEXT, 73, 380, 354, 550),
        (TEXT, 73, 200, 354, 360),
    ) == {0: [1]}


def test_margin_caption_gives_back_the_picture_of_another_caption():
    # #5569: Figure 15-7 is read right before the picture of Figure 15-8 and takes
    # it. It must move to its own picture, so that both captions are linked.
    assert _captions(
        (PICTURE, 73, 564, 354, 709),
        (CAPTION, 381, 680, 512, 709),  # Figure 15-7
        (TEXT, 73, 380, 354, 550),
        (TEXT, 73, 200, 354, 360),
        (PICTURE, 382, 220, 512, 359),
        (CAPTION, 381, 190, 512, 215),  # Figure 15-8
        (TEXT, 382, 100, 512, 180),
    ) == {0: [1], 4: [5]}


def test_captions_below_side_by_side_pictures_with_a_note_read_in_between():
    # The pictures of #5573. The margin note is read between the right picture and
    # the caption right below it.
    assert _captions(
        (PICTURE, 67, 149, 282, 312),
        (CAPTION, 67, 71, 282, 147),  # Figure 6-5
        (PICTURE, 297, 149, 511, 348),
        (CAPTION, 297, 76, 520, 151),  # Figure 6-6
        (TEXT, 515, 90, 590, 140),
    ) == {0: [1], 2: [3]}


def test_panel_letter_does_not_separate_a_picture_from_its_caption():
    assert _captions(
        (PICTURE, 100, 400, 400, 600),
        (TEXT, 240, 388, 255, 398),
        (CAPTION, 100, 350, 400, 385),
    ) == {0: [2]}


@pytest.mark.parametrize(
    "boxes",
    [
        pytest.param(
            [
                (PICTURE, 100, 400, 400, 600),
                (TEXT, 100, 386, 400, 398),
                (CAPTION, 100, 350, 400, 384),
            ],
            id="text-line-between",
        ),
        pytest.param(
            [
                (PICTURE, 73, 564, 340, 709),
                (TEXT, 344, 564, 362, 709),
                (CAPTION, 366, 680, 512, 709),
            ],
            id="text-column-between",
        ),
        pytest.param(
            [
                (PICTURE, 73, 564, 354, 709),
                (CAPTION, 420, 680, 540, 709),
                (TEXT, 73, 380, 354, 550),
            ],
            id="too-far-to-the-side",
        ),
        pytest.param(
            [
                (PICTURE, 73, 564, 354, 709),
                (CAPTION, 381, 530, 512, 575),
                (TEXT, 73, 380, 354, 550),
            ],
            id="only-a-corner-beside",
        ),
    ],
)
def test_caption_that_is_not_next_to_the_picture_stays_unlinked(boxes: list[Box]):
    assert _captions(*boxes) == {}


def test_second_caption_of_a_figure_does_not_take_the_figure_in_the_next_column():
    # The layout model split the caption of the left figure in two. The part left
    # over must not push the first part to the uncaptioned figure beside it.
    links = _captions(
        (PICTURE, 60, 400, 295, 600),
        (CAPTION, 60, 385, 295, 398),
        (CAPTION, 60, 370, 295, 383),
        (TEXT, 60, 100, 295, 360),
        (PICTURE, 315, 300, 550, 600),
        (TEXT, 315, 100, 550, 290),
    )

    assert links.get(0) in ([1], [2])
    assert 4 not in links
