# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tables without rules that the layout model labels as running text."""

import pytest
from docling_core.types.doc import BoundingBox, CoordOrigin, DocItemLabel, Size
from docling_core.types.doc.page import (
    BoundingRectangle,
    PdfPageBoundaryType,
    PdfPageGeometry,
    SegmentedPdfPage,
    TextCell,
)

from docling.datamodel.base_models import Cluster, Page
from docling.datamodel.pipeline_options import LayoutPostprocessorOptions
from docling.utils.layout_postprocessor import LayoutPostprocessor

LINE_HEIGHT = 7.0
LINE_PITCH = 14.0
CHAR_WIDTH = 3.5

# x position of each column of the sample statement
COLUMNS = [68.0, 126.0, 296.0, 379.0, 438.0, 499.0]
HEADER = ["Date", "Description", "Ref", "Debit", "Credit", "Balance"]


def _statement_row(number: int) -> list[str]:
    debit, credit = ("891.00", "") if number % 3 else ("", "2,571.50")
    return [
        f"{number:02d}/01/2027",
        "Cash withdrawal",
        f"TXN{number:04d}",
        debit,
        credit,
        "52,571.50",
    ]


def _line(words: list[tuple[float, str]], top: float) -> list[tuple[BoundingBox, str]]:
    return [
        (
            BoundingBox(
                l=left,
                t=top,
                r=left + CHAR_WIDTH * len(text),
                b=top + LINE_HEIGHT,
            ),
            text,
        )
        for left, text in words
    ]


def _table_line(values: list[str], top: float) -> list[tuple[BoundingBox, str]]:
    return _line([(x, v) for x, v in zip(COLUMNS, values) if v], top)


def _prose_line(text: str, top: float, left: float = 68.0):
    words, x = [], left
    for word in text.split():
        words.append((x, word))
        x += CHAR_WIDTH * (len(word) + 1)
    return _line(words, top)


def _cells(boxes: list[tuple[BoundingBox, str]]) -> list[TextCell]:
    return [
        TextCell(
            index=i,
            rect=BoundingRectangle.from_bounding_box(bbox),
            text=text,
            orig=text,
            from_ocr=False,
        )
        for i, (bbox, text) in enumerate(boxes)
    ]


def _cluster(
    index: int,
    top: float,
    bottom: float,
    label: DocItemLabel = DocItemLabel.TEXT,
    confidence: float = 0.9,
) -> Cluster:
    return Cluster(
        id=index,
        label=label,
        bbox=BoundingBox(l=60, t=top, r=540, b=bottom),
        confidence=confidence,
    )


OPTIONS = LayoutPostprocessorOptions(recover_borderless_tables=True)


def _postprocess(
    cells: list[TextCell],
    clusters: list[Cluster],
    options: LayoutPostprocessorOptions = OPTIONS,
) -> list[Cluster]:
    page = Page(page_no=1, size=Size(width=595, height=842))
    # Page.cells is a read-only view of the parsed page, which a page built by
    # hand does not have.
    processor = LayoutPostprocessor(page, clusters, options)
    processor.cells = cells
    return processor.postprocess()


def _tables(clusters: list[Cluster]) -> list[Cluster]:
    return [c for c in clusters if c.label == DocItemLabel.TABLE]


def test_text_cluster_over_aligned_columns_becomes_a_table_with_its_header() -> None:
    boxes = _table_line(HEADER, 104)
    for number in range(1, 11):
        boxes += _table_line(_statement_row(number), 104 + LINE_PITCH * number)
    clusters = [
        _cluster(0, 103, 112, DocItemLabel.SECTION_HEADER),
        _cluster(1, 117, 252),
        # the model saw a table, but not with enough confidence to keep it
        _cluster(2, 103, 252, DocItemLabel.TABLE, confidence=0.4),
    ]

    result = _postprocess(_cells(boxes), clusters)

    assert [c.label for c in result] == [DocItemLabel.TABLE]
    assert len(result[0].cells) == len(boxes)


def test_text_stays_text_by_default() -> None:
    boxes = []
    for number in range(1, 11):
        boxes += _table_line(_statement_row(number), 104 + LINE_PITCH * number)

    result = _postprocess(
        _cells(boxes), [_cluster(0, 117, 252)], LayoutPostprocessorOptions()
    )

    assert [c.label for c in result] == [DocItemLabel.TEXT]


def test_wrapped_description_lines_stay_inside_the_table() -> None:
    boxes = _table_line(HEADER, 104)
    top = 104 + LINE_PITCH
    for number in range(1, 10):
        boxes += _table_line(_statement_row(number), top)
        if number % 3 == 0:
            top += LINE_HEIGHT + 2
            boxes += _prose_line("for the month, sample entry", top, COLUMNS[1])
        top += LINE_PITCH
    clusters = [_cluster(0, 103, top)]

    tables = _tables(_postprocess(_cells(boxes), clusters))

    assert len(tables) == 1
    assert len(tables[0].cells) == len(boxes)


def test_heading_above_the_table_stays_a_heading() -> None:
    boxes = _prose_line("Statement of account for the month of January", 80)
    boxes += _table_line(HEADER, 104)
    for number in range(1, 9):
        boxes += _table_line(_statement_row(number), 104 + LINE_PITCH * number)
    clusters = [
        _cluster(0, 79, 89, DocItemLabel.SECTION_HEADER),
        _cluster(1, 103, 225),
    ]

    result = _postprocess(_cells(boxes), clusters)

    assert sorted(c.label.value for c in result) == ["section_header", "table"]


def test_paragraph_with_numbers_stays_text() -> None:
    sentence = (
        "In 2026 the group sold 1,204 units in 14 regions and paid 33.5 million for"
    )
    boxes = []
    for i in range(12):
        words = sentence.split()
        boxes += _prose_line(" ".join(words[i:] + words[:i]), 104 + LINE_PITCH * i)

    result = _postprocess(_cells(boxes), [_cluster(0, 103, 270)])

    assert [c.label for c in result] == [DocItemLabel.TEXT]


def test_columns_of_words_without_numbers_stay_text() -> None:
    # e.g. the author block of a paper, or three text columns in one cluster
    boxes = []
    for i in range(8):
        boxes += _table_line(
            ["Ada", "Example", "Lab", "", "North", "City"], 104 + 14 * i
        )

    result = _postprocess(_cells(boxes), [_cluster(0, 103, 215)])

    assert [c.label for c in result] == [DocItemLabel.TEXT]


def test_numbered_list_stays_text() -> None:
    boxes = []
    for i in range(10):
        top = 104 + LINE_PITCH * i
        boxes += _line([(68.0, f"{i + 1}.")], top)
        boxes += _prose_line("Check the 3 seals and the 12 bolts", top, 90.0)

    result = _postprocess(_cells(boxes), [_cluster(0, 103, 245)])

    assert [c.label for c in result] == [DocItemLabel.TEXT]


def _parsed_page(
    words: list[tuple[BoundingBox, str]], lines: list[tuple[BoundingBox, str]]
) -> Page:
    page_box = BoundingBox(l=0, t=842, r=595, b=0, coord_origin=CoordOrigin.BOTTOMLEFT)
    # As the backend does, give the words a bottom-left origin.
    word_cells = _cells(words)
    for cell in word_cells:
        cell.rect = cell.rect.to_bottom_left_origin(842)
    page = Page(page_no=1, size=Size(width=595, height=842))
    page.parsed_page = SegmentedPdfPage(
        dimension=PdfPageGeometry(
            angle=0.0,
            rect=BoundingRectangle.from_bounding_box(page_box),
            boundary_type=PdfPageBoundaryType.CROP_BOX,
            art_bbox=page_box,
            bleed_bbox=page_box,
            crop_bbox=page_box,
            media_bbox=page_box,
            trim_bbox=page_box,
        ),
        char_cells=[],
        word_cells=word_cells,
        textline_cells=_cells(lines),
        has_words=True,
        has_lines=True,
    )
    return page


def _joined(words: list[tuple[BoundingBox, str]]) -> tuple[BoundingBox, str]:
    """One text line cell over `words`, as the backend makes of a tight line."""
    return (
        BoundingBox.enclosing_bbox([box for box, _ in words]),
        " ".join(text for _, text in words),
    )


def _tight_rows(joined_words: int) -> tuple[list, list]:
    """Rows with narrow gutters whose first words share one text line cell."""
    words, lines = [], []
    for number in range(1, 11):
        row = _line(
            [
                (68.0, f"{number:02d}/01/2027"),
                (114.0, "Rent"),
                (140.0, f"TXN{number:04d}"),
            ],
            104 + LINE_PITCH * number,
        )
        words += row
        lines += [_joined(row[:joined_words]), *row[joined_words:]]
    return words, lines


@pytest.mark.parametrize("joined_words", [2, 3])
def test_rows_that_the_backend_joins_are_split_into_words(joined_words: int) -> None:
    words, lines = _tight_rows(joined_words)

    result = LayoutPostprocessor(
        _parsed_page(words, lines), [_cluster(0, 117, 252)], OPTIONS
    ).postprocess()

    assert [c.label for c in result] == [DocItemLabel.TABLE]


def test_header_that_the_backend_joins_goes_into_the_table() -> None:
    words, lines = _tight_rows(joined_words=3)
    header = _line([(68.0, "Date"), (114.0, "For"), (140.0, "Ref")], 104)

    result = LayoutPostprocessor(
        _parsed_page(header + words, [_joined(header), *lines]),
        [
            _cluster(0, 103, 112, DocItemLabel.SECTION_HEADER),
            _cluster(1, 117, 252),
        ],
        OPTIONS,
    ).postprocess()

    assert [c.label for c in result] == [DocItemLabel.TABLE]


def test_sentence_above_the_table_is_not_its_header() -> None:
    # Each word is over one column, but the word gaps are those of a sentence.
    words, lines = _tight_rows(joined_words=3)
    heading = _line(
        [(80.0, "Statement"), (114.0, "of"), (123.5, "many"), (140.0, "shops")], 104
    )

    result = LayoutPostprocessor(
        _parsed_page(heading + words, [_joined(heading), *lines]),
        [
            _cluster(0, 103, 112, DocItemLabel.SECTION_HEADER),
            _cluster(1, 117, 252),
        ],
        OPTIONS,
    ).postprocess()

    assert sorted(c.label.value for c in result) == ["section_header", "table"]


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(
            [["No 123", "", "Date 01/02/24", "", "", "Page 1"]], id="invoice-header"
        ),
        pytest.param(
            [
                ["Subtotal", "", "", "", "", "1,200.00"],
                ["Tax", "", "", "", "", "216.00"],
                ["Shipping", "", "", "", "", "40.00"],
                ["Discount", "", "", "", "", "-100.00"],
                ["Total", "", "", "", "", "1,356.00"],
            ],
            id="key-value-amounts",
        ),
        pytest.param(
            [
                ["Weight", "", "12 kg"],
                ["Height", "", "340 mm"],
                ["Width", "", "210 mm"],
                ["Power", "", "65 W"],
                ["Voltage", "", "230 V"],
            ],
            id="spec-list",
        ),
    ],
)
def test_short_or_two_column_blocks_with_numbers_stay_text(
    rows: list[list[str]],
) -> None:
    boxes = []
    for i, row in enumerate(rows):
        for box, text in _table_line(row, 104 + LINE_PITCH * i):
            boxes += _prose_line(text, box.t, box.l)

    result = _postprocess(
        _cells(boxes), [_cluster(0, 103, 112 + LINE_PITCH * len(rows))]
    )

    assert [c.label for c in result] == [DocItemLabel.TEXT]
