# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Layout clusters that hold two columns of lines side by side.

The page is written row by row (left line, then right line), so the line
cells of one cluster over both columns join across the gutter.
"""

from pathlib import PurePath

import pytest
from docling_core.types.doc import BoundingBox, CoordOrigin, DocItemLabel, Size
from docling_core.types.doc.page import BoundingRectangle, TextCell

from docling.datamodel.base_models import (
    AssembledUnit,
    Cluster,
    InputFormat,
    Page,
    TextElement,
)
from docling.datamodel.document import ConversionResult, InputDocument
from docling.datamodel.pipeline_options import LayoutPostprocessorOptions
from docling.models.postprocessing.reading_order_rb import (
    PageElement,
    ReadingOrderPredictor,
    column_gutter_separators,
)
from docling.models.stages.reading_order.readingorder_model import (
    ReadingOrderModel,
    ReadingOrderOptions,
)
from docling.utils.layout_postprocessor import LayoutPostprocessor

PAGE = Size(width=612, height=792)
LEFT_X, RIGHT_X = 72.0, 267.5
ALPHA = [
    "ALPHA one is by the water.",
    "ALPHA two has a small boat.",
    "ALPHA three sees the bridge.",
]
BRAVO = [
    "BRAVO one is in the square.",
    "BRAVO two has a red door.",
    "BRAVO three sees the market.",
]


class _PageStub:
    def __init__(self, cells: list[TextCell]) -> None:
        self.cells = cells
        self.size = PAGE
        self.parsed_page = None
        self._column_gutters: list[BoundingBox] = []


def _cell(index: int, text: str, x: float, top: float, height: float = 11) -> TextCell:
    box = BoundingBox(l=x, t=top, r=x + 5.2 * len(text), b=top + height)
    return TextCell(
        index=index,
        rect=BoundingRectangle.from_bounding_box(box),
        text=text,
        orig=text,
        from_ocr=False,
    )


def _rows(left: list[str], right: list[str], top: float, first: int) -> list[TextCell]:
    cells = []
    for row, (a, b) in enumerate(zip(left, right)):
        cells.append(_cell(first + 2 * row, a, LEFT_X, top + 18 * row))
        cells.append(_cell(first + 2 * row + 1, b, RIGHT_X, top + 18 * row))
    return cells


def _cluster(cid: int, label: DocItemLabel, cells: list[TextCell]) -> Cluster:
    boxes = [cell.rect.to_bounding_box() for cell in cells]
    return Cluster(
        id=cid,
        label=label,
        bbox=BoundingBox(
            l=min(b.l for b in boxes) - 2,
            t=min(b.t for b in boxes) - 2,
            r=max(b.r for b in boxes) + 2,
            b=max(b.b for b in boxes) + 2,
        ),
        confidence=0.9,
    )


def _process(*groups: tuple[DocItemLabel, list[TextCell]]):
    cells = [cell for _, group in groups for cell in group]
    clusters = [_cluster(k, label, group) for k, (label, group) in enumerate(groups)]
    page = _PageStub(cells)
    result = LayoutPostprocessor(
        page,  # type: ignore[arg-type]
        clusters,
        LayoutPostprocessorOptions(),
    )._process_regular_clusters()
    result.sort(key=lambda cluster: min(cell.index for cell in cluster.cells))
    texts = [
        (cluster.label.value, [cell.text for cell in cluster.cells])
        for cluster in result
    ]
    return texts, page._column_gutters


def test_two_columns_of_sentences_and_their_heading_row_are_split() -> None:
    heads = [
        _cell(0, "The river", LEFT_X, 100, 14),
        _cell(1, "The town", RIGHT_X, 100, 14),
    ]
    body = _rows(ALPHA, BRAVO, 130, first=2)

    clusters, gutters = _process(
        (DocItemLabel.SECTION_HEADER, heads), (DocItemLabel.TEXT, body)
    )

    assert clusters == [
        ("section_header", ["The river"]),
        ("section_header", ["The town"]),
        ("text", ALPHA),
        ("text", BRAVO),
    ]
    assert len(gutters) == 1
    left_edge = max(cell.rect.to_bounding_box().r for cell in body[0::2])
    assert gutters[0].l == left_edge and gutters[0].r == RIGHT_X
    assert gutters[0].t == 100 and gutters[0].b == 130 + 2 * 18 + 11


def test_label_value_rows_and_address_blocks_are_not_split() -> None:
    labels = _rows(
        ["Name:", "Phone:", "Email:"],
        ["Jane Doe", "555 0100", "jane@example.org"],
        100,
        0,
    )
    heads = [_cell(10, "From", LEFT_X, 200, 14), _cell(11, "To", RIGHT_X, 200, 14)]
    addresses = _rows(
        ["Jane Doe", "12 Mill Lane", "Riverside"],
        ["Town Council", "1 Market Square", "Riverside"],
        230,
        12,
    )

    clusters, gutters = _process(
        (DocItemLabel.TEXT, labels),
        (DocItemLabel.SECTION_HEADER, heads),
        (DocItemLabel.TEXT, addresses),
    )

    # Docling's reading across the rows stays: it is right for these.
    assert clusters == [
        ("text", [cell.text for cell in labels]),
        ("section_header", ["From", "To"]),
        ("text", [cell.text for cell in addresses]),
    ]
    assert gutters == []


def test_the_last_line_of_two_columns_read_as_one_region_is_split() -> None:
    left = [_cell(k, text, LEFT_X, 100 + 18 * k) for k, text in enumerate(ALPHA[:2])]
    right = [
        _cell(10 + k, text, RIGHT_X, 100 + 18 * k) for k, text in enumerate(BRAVO[:2])
    ]
    last = [_cell(20, ALPHA[2], LEFT_X, 136), _cell(21, BRAVO[2], RIGHT_X, 136)]

    clusters, gutters = _process(
        (DocItemLabel.TEXT, left), (DocItemLabel.TEXT, right), (DocItemLabel.TEXT, last)
    )

    assert clusters == [
        ("text", ALPHA[:2]),
        ("text", BRAVO[:2]),
        ("text", [ALPHA[2]]),
        ("text", [BRAVO[2]]),
    ]
    # The gutter runs up between the two columns above the last line.
    assert len(gutters) == 1
    assert gutters[0].t == 100 and gutters[0].b == 136 + 11


def test_a_signature_row_over_a_footer_in_two_parts_is_not_split() -> None:
    # From tests/data/pdf/sources/table_misidentified_as_form.pdf: one row
    # of labels and handwritten values, and under it the page footer, with
    # one part on each side of the row's widest gap. The footer parts are
    # not columns, and neither are text clusters of labels.
    row = [_cell(0, "Tested By: RM", LEFT_X, 700), _cell(1, "Date: 11-9-25", 190, 700)]
    footer = [_cell(2, "K Medical Corp.", 84, 716), _cell(3, "CONFIDENTIAL", 250, 716)]
    for label in (DocItemLabel.PAGE_FOOTER, DocItemLabel.TEXT):
        clusters, gutters = _process(
            (DocItemLabel.TEXT, row), (label, footer[:1]), (label, footer[1:])
        )
        assert clusters[0] == ("text", ["Tested By: RM", "Date: 11-9-25"])
        assert gutters == []


def _element(cid: int, label: DocItemLabel, box: tuple[float, float, float, float]):
    left, top, right, bottom = box
    return PageElement(
        cid=cid,
        page_no=1,
        page_size=PAGE,
        label=label,
        l=left,
        t=PAGE.height - top,
        r=right,
        b=PAGE.height - bottom,
        coord_origin=CoordOrigin.BOTTOMLEFT,
    )


def test_a_column_gutter_stops_the_columns_from_being_read_across() -> None:
    # The four pieces of a split come in content-stream order (as the cell
    # indexes give them): both headings, then both columns.
    elements = [
        _element(0, DocItemLabel.SECTION_HEADER, (72, 100, 119, 114)),
        _element(1, DocItemLabel.SECTION_HEADER, (267.5, 100, 309, 114)),
        _element(2, DocItemLabel.TEXT, (72, 130, 218, 177)),
        _element(3, DocItemLabel.TEXT, (267.5, 130, 413, 177)),
        _element(4, DocItemLabel.TEXT, (72, 200, 380, 212)),
    ]
    gutter = BoundingBox(l=218, t=100, r=267.5, b=177)
    predictor = ReadingOrderPredictor()

    def order(separators) -> list[int]:
        return [
            element.cid
            for element in predictor.predict_reading_order(
                page_elements=[e.model_copy() for e in elements],
                page_separators=separators,
            )
        ]

    # Without the gutter the headings are linked left to right, and both are
    # read before both columns.
    assert order(None) == [0, 1, 2, 3, 4]
    separators = column_gutter_separators(page_no=1, page_size=PAGE, gutters=[gutter])
    assert order(separators) == [0, 2, 1, 3, 4]


@pytest.mark.parametrize("use_page_separators", [True, False])
def test_column_gutters_do_not_depend_on_the_visible_rule_option(
    use_page_separators: bool,
) -> None:
    pieces = [
        ("The river", DocItemLabel.SECTION_HEADER, (72, 100, 119, 114)),
        ("The town", DocItemLabel.SECTION_HEADER, (267.5, 100, 309, 114)),
        (" ".join(ALPHA), DocItemLabel.TEXT, (72, 130, 218, 177)),
        (" ".join(BRAVO), DocItemLabel.TEXT, (267.5, 130, 413, 177)),
    ]
    elements = [
        TextElement(
            id=cid,
            page_no=1,
            label=label,
            text=text,
            cluster=Cluster(
                id=cid,
                label=label,
                bbox=BoundingBox(l=left, t=top, r=right, b=bottom),
            ),
        )
        for cid, (text, label, (left, top, right, bottom)) in enumerate(pieces)
    ]
    page = Page(page_no=1, size=PAGE)
    page._column_gutters = [BoundingBox(l=218, t=100, r=267.5, b=177)]
    conv_res = ConversionResult(
        input=InputDocument.model_construct(
            file=PurePath("input.pdf"),
            document_hash="0" * 64,
            valid=True,
            format=InputFormat.PDF,
        ),
        pages=[page],
        assembled=AssembledUnit(elements=elements, body=elements),
    )
    options = ReadingOrderOptions(use_page_separators=use_page_separators)

    document = ReadingOrderModel(options)(conv_res)

    assert [item.text for item in document.texts] == [
        "The river",
        " ".join(ALPHA),
        "The town",
        " ".join(BRAVO),
    ]
