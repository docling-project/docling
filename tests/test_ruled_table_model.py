# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""The ruled-table stage on built pages (`RuledTableModel`).

Each page holds one small table with a rule round every cell, the clusters
the layout model might have predicted for it, and a backend that lists the
page's drawn shapes. Before table structure (`seed`) the stage must make a
table region of a grid the layout model missed. After it, the stage must give
a table the grid's cells when the model read them wrong, cut a table back to
its grid only when what it took in is a region of its own, and leave the page
as predicted whenever that is not certain.
"""

import logging
from collections.abc import Sequence
from pathlib import Path

import pytest
from docling_core.types.doc import BoundingBox, DocItemLabel, Size, TableCell
from docling_core.types.doc.page import (
    BoundingRectangle,
    PdfPageBoundaryType,
    PdfPageGeometry,
    SegmentedPdfPage,
    TextCell,
)

from docling.datamodel.base_models import (
    Cluster,
    InputFormat,
    LayoutPrediction,
    Page,
    Table,
    TableStructurePrediction,
)
from docling.datamodel.document import ConversionResult, InputDocument, _DummyBackend
from docling.models.stages.ruled_tables import ruled_table_model
from docling.models.stages.ruled_tables.ruled_table_model import RuledTableModel

PAGE_WIDTH, PAGE_HEIGHT = 300.0, 400.0
XS = [60.0, 120.0, 180.0, 240.0]
YS = [100.0, 120.0, 140.0, 160.0]
GRID = BoundingBox(l=XS[0], t=YS[0], r=XS[-1], b=YS[-1])
# A table's box: the grid with half the width of the thickest rule it may draw.
OUTLINE = BoundingBox(l=XS[0] - 1.5, t=YS[0] - 1.5, r=XS[-1] + 1.5, b=YS[-1] + 1.5)
ROWS = [["Team", "Mon", "Tue"], ["North", "4", "5"], ["South", "6", "7"]]
HEADING = BoundingBox(l=64.0, t=80.0, r=150.0, b=92.0)


def _lines(xs: Sequence[float], ys: Sequence[float]) -> list[BoundingBox]:
    """A grid's rules as stroked segments: degenerate boxes, top-left origin."""
    return [BoundingBox(l=xs[0], t=y, r=xs[-1], b=y) for y in ys] + [
        BoundingBox(l=x, t=ys[0], r=x, b=ys[-1]) for x in xs
    ]


class _Backend:
    """The part of a PDF page backend the stage reads."""

    def __init__(
        self,
        lines: list[BoundingBox] | None,
        shapes: Sequence[BoundingBox] = (),
        bitmaps: Sequence[BoundingBox] = (),
    ) -> None:
        self.lines = lines
        self.shapes = list(shapes)
        self.bitmaps = list(bitmaps)

    def is_valid(self) -> bool:
        return True

    def get_shape_lines(self) -> list[BoundingBox] | None:
        return self.lines

    def get_thin_shape_boxes(self, max_thickness: float) -> list[BoundingBox]:
        return self.shapes

    def get_bitmap_rects(self) -> list[BoundingBox]:
        return self.bitmaps


def _word(index: int, text: str, left: float, top: float) -> TextCell:
    box = BoundingBox(l=left, t=top, r=left + 5 * len(text), b=top + 10)
    return TextCell(
        index=index,
        rect=BoundingRectangle.from_bounding_box(box),
        text=text,
        orig=text,
        from_ocr=False,
    )


def _grid_words(
    rows: list[list[str]], xs: Sequence[float] = XS, first: int = 0
) -> list[list[TextCell]]:
    """A word in each cell with text, row by row."""
    words: list[list[TextCell]] = []
    index = first
    for row, texts in enumerate(rows):
        words.append([])
        for col, text in enumerate(texts):
            if text:
                words[-1].append(_word(index, text, xs[col] + 4, YS[row] + 5))
                index += 1
    return words


def _union(cells: Sequence[TextCell]) -> BoundingBox:
    boxes = [cell.rect.to_bounding_box() for cell in cells]
    return BoundingBox(
        l=min(b.l for b in boxes),
        t=min(b.t for b in boxes),
        r=max(b.r for b in boxes),
        b=max(b.b for b in boxes),
    )


def _cluster(
    cluster_id: int,
    label: DocItemLabel,
    cells: Sequence[TextCell] = (),
    bbox: BoundingBox | None = None,
    children: Sequence[Cluster] = (),
) -> Cluster:
    return Cluster(
        id=cluster_id,
        label=label,
        bbox=bbox or _union(cells),
        cells=list(cells),
        children=list(children),
    )


def _model_cell(
    row: int, col: int, text: str, box: BoundingBox, header: bool = False
) -> TableCell:
    return TableCell(
        bbox=box,
        row_span=1,
        col_span=1,
        start_row_offset_idx=row,
        end_row_offset_idx=row + 1,
        start_col_offset_idx=col,
        end_col_offset_idx=col + 1,
        text=text,
        column_header=header,
    )


def _table(cluster: Cluster, cells: list[TableCell]) -> Table:
    return Table(
        label=cluster.label,
        id=cluster.id,
        page_no=1,
        cluster=cluster,
        otsl_seq=["fcel", "nl"],
        num_rows=1 + max(cell.start_row_offset_idx for cell in cells),
        num_cols=1 + max(cell.start_col_offset_idx for cell in cells),
        table_cells=cells,
    )


def _page(
    words: Sequence[TextCell],
    clusters: list[Cluster],
    backend: _Backend,
    tables: Sequence[Table] = (),
) -> Page:
    full = BoundingBox(l=0, t=0, r=PAGE_WIDTH, b=PAGE_HEIGHT)
    page = Page(page_no=1, size=Size(width=PAGE_WIDTH, height=PAGE_HEIGHT))
    page.parsed_page = SegmentedPdfPage(
        dimension=PdfPageGeometry(
            angle=0,
            boundary_type=PdfPageBoundaryType.CROP_BOX,
            rect=BoundingRectangle.from_bounding_box(full),
            art_bbox=full,
            bleed_bbox=full,
            crop_bbox=full,
            media_bbox=full,
            trim_bbox=full,
        ),
        textline_cells=list(words),
        char_cells=[],
        word_cells=list(words),
        has_chars=False,
        has_words=True,
        has_lines=True,
    )
    page.predictions.layout = LayoutPrediction(clusters=clusters)
    page.predictions.tablestructure = TableStructurePrediction(
        table_map={table.id: table for table in tables}
    )
    page._backend = backend  # type: ignore[assignment]
    return page


@pytest.fixture
def conv_res(tmp_path: Path) -> ConversionResult:
    pdf_path = tmp_path / "input.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")
    return ConversionResult(
        input=InputDocument(
            path_or_stream=pdf_path, format=InputFormat.PDF, backend=_DummyBackend
        )
    )


def _run(page: Page, conv_res: ConversionResult, seed: bool = False) -> Page:
    return next(iter(RuledTableModel(enabled=True, seed=seed)(conv_res, [page])))


def _snapshot(page: Page) -> tuple[list[dict], dict]:
    assert page.predictions.layout is not None
    assert page.predictions.tablestructure is not None
    return (
        [cluster.model_dump() for cluster in page.predictions.layout.clusters],
        {
            key: table.model_dump()
            for key, table in page.predictions.tablestructure.table_map.items()
        },
    )


def _tables(page: Page) -> list[tuple[Cluster, Table]]:
    assert page.predictions.layout is not None
    assert page.predictions.tablestructure is not None
    table_map = page.predictions.tablestructure.table_map
    return [
        (cluster, table_map[cluster.id])
        for cluster in page.predictions.layout.clusters
        if cluster.label == DocItemLabel.TABLE
    ]


def _grid_text(table: Table) -> list[list[str]]:
    texts = [[""] * table.num_cols for _ in range(table.num_rows)]
    for cell in table.table_cells:
        texts[cell.start_row_offset_idx][cell.start_col_offset_idx] = cell.text
    return texts


def _loose_rows_page(
    backend: _Backend | None = None,
) -> tuple[Page, list[Cluster], Cluster]:
    """The table's rows read as text clusters, with a heading above them."""
    rows = _grid_words(ROWS)
    heading = _word(100, "Weekly", HEADING.l, HEADING.t)
    texts = [_cluster(i + 1, DocItemLabel.TEXT, cells) for i, cells in enumerate(rows)]
    title = _cluster(10, DocItemLabel.SECTION_HEADER, [heading])
    page = _page(
        [heading, *(word for row in rows for word in row)],
        [title, *texts],
        backend or _Backend(_lines(XS, YS)),
    )
    return page, texts, title


def _beyond_page(
    outside: list[TextCell], label: DocItemLabel
) -> tuple[Page, Cluster, Cluster]:
    """A table that reaches above its grid into one region with the given words."""
    rows = _grid_words(ROWS)
    texts = [_cluster(i + 1, DocItemLabel.TEXT, cells) for i, cells in enumerate(rows)]
    region = _cluster(10, label, outside)
    table = _cluster(
        20,
        DocItemLabel.TABLE,
        [*outside, *(word for row in rows for word in row)],
        bbox=BoundingBox(l=XS[0], t=HEADING.t - 2, r=XS[-1], b=YS[-1]),
        children=[region, *texts],
    )
    cells = [
        _model_cell(0, col, word.text, word.rect.to_bounding_box())
        for col, word in enumerate(outside)
    ] + [
        _model_cell(
            1 + row, col, word.text, word.rect.to_bounding_box(), header=row == 0
        )
        for row, row_words in enumerate(rows)
        for col, word in enumerate(row_words)
    ]
    page = _page(
        [*outside, *(word for row in rows for word in row)],
        [table],
        _Backend(_lines(XS, YS)),
        [_table(table, cells)],
    )
    return page, table, region


def test_loose_rows_of_a_ruled_grid_become_a_table(conv_res):
    page, texts, title = _loose_rows_page()

    _run(page, conv_res)

    [(cluster, table)] = _tables(page)
    assert cluster.bbox.as_tuple() == OUTLINE.as_tuple()
    assert cluster.children == texts
    assert (table.num_rows, table.num_cols) == (3, 3)
    assert _grid_text(table) == ROWS
    assert table.otsl_seq == (["fcel"] * 3 + ["nl"]) * 3
    assert not any(cell.column_header for cell in table.table_cells)
    assert page.predictions.layout is not None
    assert page.predictions.layout.clusters == [title, cluster]


def test_a_picture_of_text_and_rules_gives_way_to_its_tables(conv_res):
    page, texts, title = _loose_rows_page()
    assert page.predictions.layout is not None
    picture = _cluster(
        30,
        DocItemLabel.PICTURE,
        bbox=BoundingBox(l=50, t=95, r=250, b=170),
        children=texts,
    )
    page.predictions.layout.clusters = [title, picture]

    _run(page, conv_res)

    [(cluster, table)] = _tables(page)
    assert _grid_text(table) == ROWS
    assert cluster.children == texts
    assert page.predictions.layout.clusters == [title, cluster]


@pytest.mark.parametrize(
    "backend",
    [
        _Backend(_lines(XS, YS), bitmaps=[BoundingBox(l=244, t=100, r=249, b=160)]),
        _Backend(_lines(XS, YS), shapes=[BoundingBox(l=62, t=162, r=110, b=168)]),
    ],
    ids=["bitmap", "shape"],
)
def test_a_picture_with_other_drawings_in_it_stays(backend, conv_res):
    page, texts, title = _loose_rows_page(backend)
    assert page.predictions.layout is not None
    picture = _cluster(
        30,
        DocItemLabel.PICTURE,
        bbox=BoundingBox(l=50, t=95, r=250, b=170),
        children=texts,
    )
    page.predictions.layout.clusters = [title, picture]
    before = _snapshot(page)

    _run(page, conv_res)

    assert _snapshot(page) == before


def test_rows_parted_by_a_band_of_colour_keep_the_page_as_predicted(conv_res):
    # A dark band over the top half of the first row, with no rule under it.
    band = BoundingBox(l=XS[0], t=YS[0], r=XS[-1], b=YS[0] + 10)
    page, _, _ = _loose_rows_page(_Backend(_lines(XS, YS), shapes=[band]))
    before = _snapshot(page)

    _run(page, conv_res)

    assert _snapshot(page) == before


def test_text_inside_and_outside_the_grid_keeps_the_page_as_predicted(conv_res):
    page, texts, _ = _loose_rows_page()
    assert page.parsed_page is not None
    below = _word(50, "note", XS[0] + 4, YS[-1] + 8)
    page.parsed_page.word_cells.append(below)
    texts[-1].cells.append(below)
    texts[-1].bbox = _union(texts[-1].cells)
    before = _snapshot(page)

    _run(page, conv_res)

    assert _snapshot(page) == before


def test_a_table_that_took_in_the_heading_above_is_cut_to_its_grid(conv_res):
    heading = [
        _word(100, "Weekly", HEADING.l, HEADING.t),
        _word(101, "hours", HEADING.l + 64, HEADING.t),
    ]
    page, table_cluster, region = _beyond_page(heading, DocItemLabel.SECTION_HEADER)

    _run(page, conv_res)

    [(cluster, table)] = _tables(page)
    assert cluster is table_cluster
    assert cluster.bbox.as_tuple() == OUTLINE.as_tuple()
    assert region not in cluster.children
    assert [cell.text for cell in cluster.cells] == [
        text for row in ROWS for text in row
    ]
    assert _grid_text(table) == ROWS
    # The model's header flags stay with the cells they were given to.
    assert [
        cell.column_header
        for cell in sorted(
            table.table_cells,
            key=lambda c: (c.start_row_offset_idx, c.start_col_offset_idx),
        )
    ] == [True] * 3 + [False] * 6
    assert page.predictions.layout is not None
    assert region in page.predictions.layout.clusters


def test_a_row_of_cells_above_the_grid_keeps_the_table_as_predicted(conv_res):
    # Three cells in one text region could be a row drawn without rules.
    row = [
        _word(100 + col, text, XS[col] + 4, HEADING.t)
        for col, text in enumerate(["Week", "1", "2"])
    ]
    page, _, _ = _beyond_page(row, DocItemLabel.TEXT)
    before = _snapshot(page)

    _run(page, conv_res)

    assert _snapshot(page) == before


def test_a_table_whose_rows_differ_from_the_grid_gets_its_cells(conv_res):
    rows = _grid_words(ROWS)
    texts = [_cluster(i + 1, DocItemLabel.TEXT, cells) for i, cells in enumerate(rows)]
    table_cluster = _cluster(
        20,
        DocItemLabel.TABLE,
        [word for row in rows for word in row],
        bbox=GRID,
        children=texts,
    )
    # The model read the two body rows as one.
    body = [
        BoundingBox(l=XS[col] + 2, t=YS[1] + 2, r=XS[col + 1] - 2, b=YS[3] - 2)
        for col in range(3)
    ]
    cells = [
        _model_cell(0, col, word.text, word.rect.to_bounding_box(), header=True)
        for col, word in enumerate(rows[0])
    ] + [
        _model_cell(1, col, f"{ROWS[1][col]} {ROWS[2][col]}", body[col])
        for col in range(3)
    ]
    page = _page(
        [word for row in rows for word in row],
        [table_cluster],
        _Backend(_lines(XS, YS)),
        [_table(table_cluster, cells)],
    )

    _run(page, conv_res)

    [(cluster, table)] = _tables(page)
    assert cluster is table_cluster
    assert _grid_text(table) == ROWS
    assert {
        (cell.start_row_offset_idx, cell.start_col_offset_idx)
        for cell in table.table_cells
        if cell.column_header
    } == {(0, 0), (0, 1), (0, 2)}


def test_a_table_that_agrees_with_the_grid_is_left_alone(conv_res):
    rows = _grid_words(ROWS)
    table_cluster = _cluster(
        20, DocItemLabel.TABLE, [word for row in rows for word in row], bbox=GRID
    )
    cells = [
        _model_cell(row, col, word.text, word.rect.to_bounding_box(), header=row == 0)
        for row, row_words in enumerate(rows)
        for col, word in enumerate(row_words)
    ]
    page = _page(
        [word for row in rows for word in row],
        [table_cluster],
        _Backend(_lines(XS, YS)),
        [_table(table_cluster, cells)],
    )
    before = _snapshot(page)

    _run(page, conv_res)

    assert _snapshot(page) == before


LEFT_XS, RIGHT_XS = [20.0, 60.0, 100.0], [160.0, 200.0, 240.0]
SMALL = [["A", "B"], ["1", "2"], ["3", "4"]]


def _side_by_side_page(form_over_right: bool) -> Page:
    """Two grids side by side whose rows the layout model read as one line each."""
    left = _grid_words(SMALL, LEFT_XS)
    right = _grid_words(SMALL, RIGHT_XS, first=20)
    lines = [*left, *right]
    rows = [_cluster(i + 1, DocItemLabel.TEXT, [*left[i], *right[i]]) for i in range(3)]
    clusters = rows
    if form_over_right:
        form = BoundingBox(l=150, t=95, r=250, b=165)
        clusters = [*rows, _cluster(10, DocItemLabel.FORM, bbox=form)]
    return _page(
        [word for line in lines for word in line],
        clusters,
        _Backend(_lines(LEFT_XS, YS) + _lines(RIGHT_XS, YS)),
    )


def test_text_shared_by_two_grids_goes_only_when_both_become_tables(conv_res):
    page = _side_by_side_page(form_over_right=False)
    _run(page, conv_res)
    tables = _tables(page)
    assert [_grid_text(table) for _, table in tables] == [SMALL] * 2
    # Each table holds the words of its own grid only.
    assert [[cell.index for cell in cluster.cells] for cluster, _ in tables] == [
        [0, 1, 2, 3, 4, 5],
        [20, 21, 22, 23, 24, 25],
    ]

    page = _side_by_side_page(form_over_right=True)
    before = _snapshot(page)
    _run(page, conv_res)
    assert _snapshot(page) == before


def _table_clusters(page: Page) -> list[Cluster]:
    assert page.predictions.layout is not None
    return sorted(
        (c for c in page.predictions.layout.clusters if c.label == DocItemLabel.TABLE),
        key=lambda c: c.bbox.l,
    )


@pytest.mark.parametrize("under_picture", [False, True], ids=["loose", "picture"])
def test_before_table_structure_a_missed_table_becomes_a_table_region(
    under_picture, conv_res
):
    page, texts, title = _loose_rows_page()
    assert page.predictions.layout is not None
    if under_picture:
        picture = _cluster(
            30,
            DocItemLabel.PICTURE,
            bbox=BoundingBox(l=50, t=95, r=250, b=170),
            children=texts,
        )
        page.predictions.layout.clusters = [title, picture]
    page.predictions.tablestructure = None

    _run(page, conv_res, seed=True)

    # The table structure model reads the new region, header cells included.
    assert page.predictions.tablestructure is None
    [cluster] = _table_clusters(page)
    assert cluster.bbox.as_tuple() == OUTLINE.as_tuple()
    assert cluster.children == texts
    assert [cell.text for cell in cluster.cells] == [
        text for row in ROWS for text in row
    ]
    assert page.predictions.layout.clusters == [title, cluster]


def test_before_table_structure_a_grid_with_a_table_over_it_waits(conv_res):
    heading = [
        _word(100, "Weekly", HEADING.l, HEADING.t),
        _word(101, "hours", HEADING.l + 64, HEADING.t),
    ]
    page, _, _ = _beyond_page(heading, DocItemLabel.SECTION_HEADER)
    page.predictions.tablestructure = TableStructurePrediction()
    before = _snapshot(page)
    _run(page, conv_res, seed=True)
    assert _snapshot(page) == before

    # Each row line holds words of both grids, and the layout model found the
    # left table: the right grid waits with it, so no line is split before the
    # left table is checked.
    page = _side_by_side_page(form_over_right=False)
    assert page.predictions.layout is not None
    left_grid = BoundingBox(l=LEFT_XS[0], t=YS[0], r=LEFT_XS[-1], b=YS[-1])
    page.predictions.layout.clusters.append(
        _cluster(30, DocItemLabel.TABLE, bbox=left_grid)
    )
    before = _snapshot(page)
    _run(page, conv_res, seed=True)
    assert _snapshot(page) == before


def test_a_table_found_before_table_structure_is_checked_after_it(conv_res):
    page = _side_by_side_page(form_over_right=False)
    page.predictions.tablestructure = None
    _run(page, conv_res, seed=True)
    left, right = _table_clusters(page)
    # Each row line holds words of both grids: it is a child of neither table.
    assert left.children == [] == right.children

    # The model reads the left table right and joins the body rows of the right.
    def model_cells(cluster: Cluster) -> list[TableCell]:
        words = sorted(cluster.cells, key=lambda cell: cell.index)
        return [
            _model_cell(i // 2, i % 2, w.text, w.rect.to_bounding_box(), i < 2)
            for i, w in enumerate(words)
        ]

    joined = model_cells(right)[:2] + [
        _model_cell(
            1,
            col,
            f"{SMALL[1][col]} {SMALL[2][col]}",
            BoundingBox(
                l=RIGHT_XS[col] + 2, t=YS[1] + 2, r=RIGHT_XS[col + 1] - 2, b=YS[3] - 2
            ),
        )
        for col in range(2)
    ]
    left_table = _table(left, model_cells(left))
    page.predictions.tablestructure = TableStructurePrediction(
        table_map={left.id: left_table, right.id: _table(right, joined)}
    )
    left_before = left_table.model_dump()

    _run(page, conv_res)

    [(_, left_after), (_, right_after)] = sorted(
        _tables(page), key=lambda pair: pair[0].bbox.l
    )
    assert left_after.model_dump() == left_before
    assert _grid_text(right_after) == SMALL
    # The right table keeps the header cells the model read.
    assert {
        (cell.start_row_offset_idx, cell.start_col_offset_idx)
        for cell in right_after.table_cells
        if cell.column_header
    } == {(0, 0), (0, 1)}


def test_a_backend_without_shapes_leaves_the_page_as_predicted(conv_res):
    page, _, _ = _loose_rows_page(_Backend(None))
    before = _snapshot(page)

    _run(page, conv_res)

    assert _snapshot(page) == before


class _FailingBackend(_Backend):
    def get_bitmap_rects(self) -> list[BoundingBox]:
        raise RuntimeError("broken page")


def test_a_failure_while_reading_leaves_the_page_as_predicted(caplog, conv_res):
    page, texts, title = _loose_rows_page(_FailingBackend(_lines(XS, YS)))
    assert page.predictions.layout is not None
    picture = _cluster(
        30,
        DocItemLabel.PICTURE,
        bbox=BoundingBox(l=50, t=95, r=250, b=170),
        children=texts,
    )
    page.predictions.layout.clusters = [title, picture]
    before = _snapshot(page)

    with caplog.at_level(logging.WARNING, logger=ruled_table_model.__name__):
        _run(page, conv_res)

    assert _snapshot(page) == before
    assert "failed" in caplog.text


# The loose-rows page draws 8 rules round one grid of 9 words. Each limit is
# set just below what that page needs; the page must then be left as it was.
@pytest.mark.parametrize(
    ("limit", "value"),
    [
        ("MAX_PAGE_SHAPES", 7),
        ("MAX_PAGE_RULES", 7),
        ("MAX_PAGE_LINES", 7),
        ("MAX_PAGE_GRIDS", 0),
        ("MAX_PAGE_WORDS", 8),
        ("MAX_PAGE_STEPS", 20),
    ],
)
def test_a_page_past_a_limit_is_left_as_predicted(
    monkeypatch, caplog, limit, value, conv_res
):
    page, _, _ = _loose_rows_page()
    before = _snapshot(page)
    monkeypatch.setattr(ruled_table_model, limit, value)

    with caplog.at_level(logging.INFO, logger=ruled_table_model.__name__):
        _run(page, conv_res)

    assert _snapshot(page) == before
    assert "limits allow" in caplog.text
