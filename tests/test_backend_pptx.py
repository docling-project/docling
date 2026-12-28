# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import re
import struct
import warnings
import zipfile
import zlib
from collections.abc import Iterable
from pathlib import Path

import pytest
from docling_core.types.doc import (
    ContentLayer,
    GroupItem,
    NodeItem,
    PictureClassificationLabel,
    PictureItem,
    TextItem,
)

from docling.backend.docx.drawingml.utils import get_libreoffice_cmd
from docling.backend.mspowerpoint_backend import MsPowerpointDocumentBackend
from docling.backend.utils.charts import (
    MAX_CHART_TABLE_CELLS,
    _last_populated_row,
    build_chart_table,
)
from docling.datamodel.backend_options import MsPowerpointBackendOptions
from docling.datamodel.base_models import InputFormat, ItemAndImageEnrichmentElement
from docling.datamodel.document import ConversionResult, DoclingDocument, InputDocument
from docling.datamodel.pipeline_options import ConvertPipelineOptions
from docling.document_converter import DocumentConverter, PowerpointFormatOption
from docling.models.base_model import BaseItemAndImageEnrichmentModel
from docling.pipeline.simple_pipeline import SimplePipeline
from docling.utils.image_utils import is_metafile

from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import verify_document, verify_export

GENERATE = GEN_TEST_DATA

CHART_PPTX = Path("./tests/data/pptx/sources/pptx_chart.pptx")


class _PictureEnrichmentModel(BaseItemAndImageEnrichmentModel):
    images_scale = 1.0

    def is_processable(self, doc: DoclingDocument, element: NodeItem) -> bool:
        return isinstance(element, PictureItem)

    def __call__(
        self,
        doc: DoclingDocument,
        element_batch: Iterable[ItemAndImageEnrichmentElement],
    ) -> Iterable[NodeItem]:
        for element in element_batch:
            yield element.item


class _ChartEnrichmentPipeline(SimplePipeline):
    def __init__(self, pipeline_options: ConvertPipelineOptions) -> None:
        super().__init__(pipeline_options)
        self.enrichment_pipe = [_PictureEnrichmentModel()]


@pytest.fixture(scope="module")
def libreoffice_available() -> bool:
    """Return True when a working LibreOffice installation is detected."""
    try:
        return get_libreoffice_cmd(raise_if_unavailable=True) is not None
    except Exception:
        return False


def get_pptx_paths():
    # Define the directory you want to search
    directory = Path("./tests/data/pptx/sources/")

    # List all PPTX files in the directory and its subdirectories, skipping the
    # lock files that PowerPoint creates while a source is open.
    pptx_files = sorted(
        path for path in directory.rglob("*.pptx") if not path.name.startswith("~$")
    )
    return pptx_files


def get_converter():
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter(allowed_formats=[InputFormat.PPTX])

    return converter


def convert_with_pptx_backend(pptx_path: Path) -> DoclingDocument:
    in_doc = InputDocument(
        path_or_stream=pptx_path,
        format=InputFormat.PPTX,
        backend=MsPowerpointDocumentBackend,
    )

    assert in_doc.valid
    return in_doc._backend.convert()


def test_e2e_pptx_conversions():
    pptx_paths = get_pptx_paths()
    converter = get_converter()

    for pptx_path in pptx_paths:
        gt_path = pptx_path.parent.parent / "groundtruth" / pptx_path.name

        # Two source files intentionally contain picture shapes the backend
        # cannot decode and skips with a UserWarning
        if pptx_path.stem in {
            "powerpoint_malformed_pictures",  # structurally broken <p:pic>
            "powerpoint_with_image",  # externally linked (r:link) image
        }:
            with pytest.warns(UserWarning, match="Skipping malformed picture shape"):
                conv_result = converter.convert(pptx_path)
        else:
            conv_result = converter.convert(pptx_path)

        doc: DoclingDocument = conv_result.document

        included_content_layers = (
            set(ContentLayer) if gt_path.stem in "powerpoint_comments" else None
        )
        pred_md: str = doc.export_to_markdown(
            compact_tables=True,
            included_content_layers=included_content_layers,
        )
        assert verify_export(
            pred_md,
            str(gt_path) + ".md",
            GENERATE,
        ), "export to md"

        pred_itxt: str = doc._export_to_indented_text(
            max_text_len=70, explicit_tables=False
        )
        assert verify_export(pred_itxt, str(gt_path) + ".itxt", GENERATE), (
            "export to indented-text"
        )

        assert verify_document(doc, str(gt_path) + ".json", GENERATE, fuzzy=True), (
            "document document"
        )


def test_comments_extraction() -> None:
    """Test comprehensive comment extraction including metadata, authors, and slide distribution."""

    converter = get_converter()
    path = Path("./tests/data/pptx/sources/powerpoint_comments.pptx")
    doc: DoclingDocument = converter.convert(path).document

    assert doc.num_pages() == 3, f"Expected 3 slides, got {doc.num_pages()}"

    # Comment groups: 4 total (2 on slide 1, 0 on slide 2, 2 on slide 3)
    comment_groups = [
        g
        for g in doc.groups
        if isinstance(g, GroupItem) and g.name.startswith("comment-")
    ]
    assert len(comment_groups) == 4, (
        f"Expected 4 comment groups, got {len(comment_groups)}"
    )

    assert all(g.content_layer == ContentLayer.NOTES for g in comment_groups), (
        "All comment groups should be in NOTES content layer"
    )

    slide1_comments = [g for g in comment_groups if "slide1" in g.name]
    slide2_comments = [g for g in comment_groups if "slide2" in g.name]
    slide3_comments = [g for g in comment_groups if "slide3" in g.name]
    assert len(slide1_comments) == 2, (
        f"Expected 2 comments on slide 1, got {len(slide1_comments)}"
    )
    assert len(slide2_comments) == 0, (
        f"Expected 0 comments on slide 2, got {len(slide2_comments)}"
    )
    assert len(slide3_comments) == 2, (
        f"Expected 2 comments on slide 3, got {len(slide3_comments)}"
    )

    comment_texts = [
        t.text
        for t in doc.texts
        if isinstance(t, TextItem) and t.content_layer == ContentLayer.NOTES
    ]
    assert len(comment_texts) == 4, (
        f"Expected 4 comment texts, got {len(comment_texts)}"
    )

    assert all("[author:" in text for text in comment_texts), (
        "All comments should have author metadata"
    )

    all_text = " ".join(comment_texts)
    assert "John Reviewer (JR)" in all_text, "Expected John Reviewer (JR) in comments"
    assert "Jane Smith (JS)" in all_text, "Expected Jane Smith (JS) in comments"
    assert "sample reviewer comment" in all_text, "Expected original comment text"
    assert "sample response" in all_text, "Expected reply comment text"

    jr_comments = [t for t in comment_texts if "John Reviewer (JR)" in t]
    js_comments = [t for t in comment_texts if "Jane Smith (JS)" in t]
    assert len(jr_comments) == 1, f"Expected 1 comment from JR, got {len(jr_comments)}"
    assert len(js_comments) == 3, f"Expected 3 comments from JS, got {len(js_comments)}"


def test_comments_respect_page_range() -> None:
    """Test that comments are only extracted for slides within page_range."""
    path = Path("./tests/data/pptx/sources/powerpoint_comments.pptx")
    converter = get_converter()

    doc: DoclingDocument = converter.convert(path, page_range=(1, 1)).document

    comment_groups = [g for g in doc.groups if g.name.startswith("comment-")]
    assert len(comment_groups) == 2, (
        f"Expected 2 comment groups from slide 1, got {len(comment_groups)}"
    )

    assert all("slide1" in g.name for g in comment_groups), (
        "Comments should only be from slide 1 when page_range is (1,1)"
    )

    doc3: DoclingDocument = converter.convert(path, page_range=(3, 3)).document

    comment_groups3 = [g for g in doc3.groups if g.name.startswith("comment-")]
    assert len(comment_groups3) == 2, (
        f"Expected 2 comment groups from slide 3, got {len(comment_groups3)}"
    )

    assert all("slide3" in g.name for g in comment_groups3), (
        "Comments should only be from slide 3 when page_range is (3,3)"
    )

    doc2: DoclingDocument = converter.convert(path, page_range=(2, 2)).document
    comment_groups2 = [g for g in doc2.groups if g.name.startswith("comment-")]
    assert len(comment_groups2) == 0, (
        f"Expected 0 comment groups from slide 2, got {len(comment_groups2)}"
    )


def test_pptx_unrecognized_shape_type():
    """PPTX with a <p:sp> that has no geometry should not crash.

    python-pptx raises NotImplementedError from Shape.shape_type for shapes
    that aren't placeholders, autoshapes, textboxes, or freeforms. The
    backend should skip the unrecognized shape gracefully and still extract
    text from the rest of the presentation.

    Ref: https://github.com/docling-project/docling/issues/3308
    """
    converter = get_converter()
    pptx_path = Path("./tests/data/pptx/sources/powerpoint_unrecognized_shape.pptx")

    conv_result: ConversionResult = converter.convert(pptx_path)
    doc: DoclingDocument = conv_result.document

    pred_md = doc.export_to_markdown()

    # Normal slide content should still be extracted
    assert "Q3 Revenue Summary" in pred_md
    assert "Enterprise segment" in pred_md
    assert "Key Metrics" in pred_md
    assert "Next Steps" in pred_md


def test_pptx_malformed_picture_shapes():
    """PPTX with malformed <p:pic> shapes should not crash conversion.

    python-pptx's shape.image accessor raises three distinct exceptions on
    picture shapes that slip past other tools' parsers (Keynote/Google Drive
    open these files fine): InvalidXmlError when <p:blipFill> is missing,
    KeyError when <a:blip r:embed> points at an unknown relationship, and
    AttributeError when the embedded part's content-type isn't an image.

    The backend should skip each malformed picture with a warning and still
    extract text from the slides.
    """
    converter = get_converter()
    pptx_path = Path("./tests/data/pptx/sources/powerpoint_malformed_pictures.pptx")

    with pytest.warns(UserWarning, match="Skipping malformed picture shape"):
        conv_result: ConversionResult = converter.convert(pptx_path)

    doc: DoclingDocument = conv_result.document

    pred_md = doc.export_to_markdown()
    assert "Slide With Missing BlipFill" in pred_md
    assert "Slide With Dangling Rel" in pred_md
    assert "Slide With Wrong Content Type" in pred_md


def test_pptx_left_flush_shape_keeps_own_bbox(tmp_path: Path):
    """A shape positioned at x = 0 EMU must keep its own bounding box.

    shape.left is an Emu, an int subclass, so a left-flush shape made the
    old truthiness check fall into the position-unknown fallback and its
    provenance bbox covered the entire slide.
    """
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    flush = slide.shapes.add_textbox(Inches(0), Inches(1), Inches(3), Inches(1))
    flush.text_frame.text = "flush left"
    pptx_path = tmp_path / "flush_left.pptx"
    prs.save(pptx_path)

    doc = get_converter().convert(pptx_path).document

    item = next(t for t in doc.texts if t.text == "flush left")
    bbox = item.prov[0].bbox
    assert (bbox.l, bbox.r) == (0, Inches(3))
    assert abs(bbox.t - bbox.b) == Inches(1)
    assert bbox.r != prs.slide_width


def test_pptx_page_range():
    converter = get_converter()
    pptx_path = Path("./tests/data/pptx/sources/powerpoint_sample.pptx")

    conv_result: ConversionResult = converter.convert(pptx_path, page_range=(2, 2))

    assert conv_result.input.page_count == 3
    assert conv_result.document.num_pages() == 1
    assert list(conv_result.document.pages.keys()) == [2]

    pred_md = conv_result.document.export_to_markdown()
    assert "Second slide title" in pred_md
    assert "Test Table Slide" not in pred_md
    assert "List item4" not in pred_md


def test_chart_parsed_as_classified_picture_with_data():
    """A native PPTX chart becomes a classified picture carrying its data.

    ``pptx_chart.pptx`` holds two slides:

    * Slide 1 — a 2-D clustered-column chart titled "Wild Duck Observations by
      Year" with two series over four years. It should convert to a PictureItem
      classified as a bar chart, captioned with the chart title, and carrying
      the chart's plotted numbers reconstructed as a table::

          | <blank> | Freshwater Ducks | Saltwater Ducks |
          | 2019    | 120              | 80              |
          ...
          | 2022    | 175              | 130             |

    * Slide 2 — a 3-D column chart (``c:bar3DChart``) for which python-pptx has
      no plot class. It is still classified as a bar chart and carries its
      data: one series "2026" over the categories Q1 to Q3.
    """
    converter = get_converter()
    doc = converter.convert(CHART_PPTX).document

    pictures = list(doc.pictures)
    assert len(pictures) == 2, f"Expected two chart pictures, got {len(pictures)}"

    # --- slide 1: 2-D chart with full data ---
    duck_pic = next(
        p for p in pictures if p.caption_text(doc) == "Wild Duck Observations by Year"
    )
    assert (
        duck_pic.meta.classification.predictions[0].class_name
        == PictureClassificationLabel.BAR_CHART
    )
    chart_data = duck_pic.meta.tabular_chart.chart_data
    assert (chart_data.num_rows, chart_data.num_cols) == (5, 3)
    grid = {
        (cell.start_row_offset_idx, cell.start_col_offset_idx): cell.text
        for cell in chart_data.table_cells
    }
    assert grid[(0, 1)] == "Freshwater Ducks"
    assert grid[(0, 2)] == "Saltwater Ducks"
    assert grid[(1, 0)] == "2019"
    assert grid[(4, 0)] == "2022"
    assert grid[(4, 1)] == "175"
    assert grid[(4, 2)] == "130"

    # --- slide 2: 3-D chart with full data ---
    revenue_pic = next(
        p for p in pictures if p.caption_text(doc) != "Wild Duck Observations by Year"
    )
    assert revenue_pic.meta is not None
    assert (
        revenue_pic.meta.classification.predictions[0].class_name
        == PictureClassificationLabel.BAR_CHART
    )
    assert [
        [cell.text for cell in row]
        for row in revenue_pic.meta.tabular_chart.chart_data.grid
    ] == [["", "2026"], ["Q1", "10"], ["Q2", "20"], ["Q3", "30"]]


def test_chart_image_not_rendered_by_default():
    """Charts carry classification and data but no image unless opted in.

    render_chart_images defaults to False, so chart pictures keep their
    classification and reconstructed data but no pixels. This guards the promise
    that the feature does not change default output size for existing users.
    """
    converter = get_converter()
    doc = converter.convert(CHART_PPTX).document

    for picture in doc.pictures:
        assert picture.image is None, (
            "chart picture should have no image when render_chart_images is off"
        )


def _build_inflated_ptcount_pptx(path: Path, declared: int) -> None:
    """Build a one-slide deck whose 3-point chart declares ``declared`` categories.

    Mirrors what Excel writes for charts referencing whole columns
    (``$A$2:$A$1048576``): python-pptx then reports ``declared`` categories
    while the series hold 3 values. See
    https://github.com/docling-project/docling/issues/4607.
    """
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    data = CategoryChartData()
    data.categories = ["Jan", "Feb", "Mar"]
    data.add_series("Price", (10.0, 11.5, 12.25))
    slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED,
        Inches(1),
        Inches(1.5),
        Inches(8),
        Inches(5),
        data,
    )

    tmp = path.with_suffix(".build.pptx")
    prs.save(tmp)
    with zipfile.ZipFile(tmp) as zin:
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                blob = zin.read(item.filename)
                if re.fullmatch(r"ppt/charts/chart\d+\.xml", item.filename):
                    xml = blob.decode("utf8")
                    xml = re.sub(
                        r'(<c:cat>.*?<c:ptCount val=")\d+(")',
                        rf"\g<1>{declared}\g<2>",
                        xml,
                        flags=re.S,
                    )
                    xml = re.sub(
                        r"(<c:cat>.*?<c:f>[^<]*\$A\$2:\$A\$)\d+(</c:f>)",
                        rf"\g<1>{declared + 1}\g<2>",
                        xml,
                        flags=re.S,
                    )
                    blob = xml.encode("utf8")
                zout.writestr(item, blob)
    tmp.unlink()


def test_chart_with_inflated_category_range_trims_trailing_empty_rows(tmp_path):
    """A chart whose declared range exceeds its data is trimmed to populated rows.

    Regression test for https://github.com/docling-project/docling/issues/4607:
    Excel writes whole-column references (``$A$2:$A$1048576``) for such charts,
    so python-pptx reports thousands of categories for a 3-point chart. The
    reconstructed table must be sized by populated data (4 rows: 1 header + 3
    data), not by the declared range.
    """
    pptx_path = tmp_path / "chart_inflated_range.pptx"
    _build_inflated_ptcount_pptx(pptx_path, declared=5000)

    doc = convert_with_pptx_backend(pptx_path)
    pictures = list(doc.pictures)
    assert len(pictures) == 1

    tabular_chart = pictures[0].meta.tabular_chart
    assert tabular_chart is not None
    chart_data = tabular_chart.chart_data
    assert (chart_data.num_rows, chart_data.num_cols) == (4, 2)
    grid = {
        (cell.start_row_offset_idx, cell.start_col_offset_idx): cell.text
        for cell in chart_data.table_cells
    }
    assert grid[(1, 0)] == "Jan"
    assert grid[(1, 1)] == "10"
    assert grid[(3, 0)] == "Mar"
    assert grid[(3, 1)] == "12.25"


def test_last_populated_row_trims_only_trailing_empty_rows():
    """Only trailing all-empty rows are trimmed; interior gaps are kept."""
    columns = [("s1", ["1", "", "3", ""]), ("s2", ["", "", "", ""])]
    # Row 3 is all-empty; the boundary sits at row 2 ("3" in s1).
    assert _last_populated_row(["a", "b", "c", ""], columns, 4) == 2
    # An interior empty row does not move the boundary.
    assert _last_populated_row(["a", "", "c", ""], columns, 4) == 2
    # A row is populated by its category label alone.
    assert _last_populated_row(["a", "b", "c", "d"], [("s1", [])], 4) == 3
    # Nothing populated.
    assert _last_populated_row(["", ""], [("s1", ["", ""])], 2) == -1
    # Ragged: indexes past a column's length count as empty for that column.
    assert _last_populated_row([], [("s1", ["", "", "9"])], 3) == 2


def test_chart_with_no_populated_data_returns_no_table():
    """A chart whose declared range holds no data at all yields no table."""
    assert build_chart_table(["", "", ""], [("s1", [])]) is None


def test_chart_data_table_capped_at_max_cells(caplog):
    """Genuinely huge charts are truncated at the cell cap with a warning.

    60k populated points in 2 series would emit 180k cells; the table is cut to
    ``MAX_CHART_TABLE_CELLS`` cells instead of ballooning. The header row counts
    against the cap, so 3 columns hold at most
    ``MAX_CHART_TABLE_CELLS // 3 - 1`` data rows.
    """
    n_points = 60_000
    values = [str(i) for i in range(n_points)]
    categories = [f"c{i}" for i in range(n_points)]

    with caplog.at_level(logging.WARNING, logger="docling.backend.utils.charts"):
        table_data = build_chart_table(categories, [("s1", values), ("s2", values)])

    assert table_data is not None
    assert table_data.num_cols == 3
    capped_rows = MAX_CHART_TABLE_CELLS // 3 - 1
    assert table_data.num_rows == capped_rows + 1
    assert len(table_data.table_cells) <= MAX_CHART_TABLE_CELLS
    assert "cell cap" in caplog.text
    grid = {
        (cell.start_row_offset_idx, cell.start_col_offset_idx): cell.text
        for cell in table_data.table_cells
    }
    assert grid[(1, 0)] == "c0"
    assert grid[(capped_rows, 0)] == f"c{capped_rows - 1}"


def test_chart_data_table_cap_reached_exactly(caplog):
    """A table that lands exactly on the cap is truncated, not left untouched.

    One series over 50k points and 2 columns hold 100,002 cells with the header
    row; the old data-row-only arithmetic (`100_000 > 100_000` is false) skipped
    the cap and emitted the header row past it.
    """
    n_points = 50_000
    values = [str(i) for i in range(n_points)]
    categories = [f"c{i}" for i in range(n_points)]

    with caplog.at_level(logging.WARNING, logger="docling.backend.utils.charts"):
        table_data = build_chart_table(categories, [("s1", values)])

    assert table_data is not None
    assert table_data.num_cols == 2
    assert table_data.num_rows == MAX_CHART_TABLE_CELLS // 2
    assert len(table_data.table_cells) == MAX_CHART_TABLE_CELLS
    assert "cell cap" in caplog.text


def test_chart_enrichment_skips_image_when_pages_empty():
    """Image enrichment skips native charts without an embedded or page image."""
    format_options = {
        InputFormat.PPTX: PowerpointFormatOption(pipeline_cls=_ChartEnrichmentPipeline)
    }
    converter = DocumentConverter(
        allowed_formats=[InputFormat.PPTX], format_options=format_options
    )

    result = converter.convert(CHART_PPTX, raises_on_error=True)

    pictures = list(result.document.pictures)
    assert len(pictures) == 2
    assert all(p.image is None for p in pictures)


def test_chart_image_rendering(libreoffice_available):
    """render_chart_images=True attaches a LibreOffice-rendered image.

    LibreOffice output is not byte-stable and the cropped image size depends on
    the LibreOffice version, so pixels are not compared against groundtruth. We
    assert the Duck Survey picture (slide 1) gains a non-trivial image while
    keeping the classification and tabular data. Requires LibreOffice; skipped
    when it is not installed.
    """
    if not libreoffice_available:
        pytest.skip("LibreOffice is not installed — chart rendering cannot be tested")

    options = MsPowerpointBackendOptions(render_chart_images=True)
    format_options = {InputFormat.PPTX: PowerpointFormatOption(backend_options=options)}
    converter = DocumentConverter(
        allowed_formats=[InputFormat.PPTX], format_options=format_options
    )
    doc = converter.convert(CHART_PPTX).document

    pictures = list(doc.pictures)
    assert len(pictures) == 2, f"Expected two chart pictures, got {len(pictures)}"

    duck_pic = next(
        p for p in pictures if p.caption_text(doc) == "Wild Duck Observations by Year"
    )
    assert (
        duck_pic.meta.classification.predictions[0].class_name
        == PictureClassificationLabel.BAR_CHART
    )
    assert duck_pic.meta.tabular_chart is not None

    image = duck_pic.get_image(doc=doc)
    assert image is not None, "chart picture should carry a rendered image"
    assert image.width > 50 and image.height > 50, (
        f"rendered chart image is implausibly small: {image.size}"
    )


def _add_bar_chart(shapes):
    """Add a small bar chart to a slide or group shape tree."""
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE
    from pptx.util import Inches

    chart_data = CategoryChartData()
    chart_data.categories = ["a", "b", "c"]
    chart_data.add_series("s1", (1.0, 2.0, 3.0))
    return shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED,
        Inches(1),
        Inches(1),
        Inches(4),
        Inches(3),
        chart_data,
    )


def _iter_shapes_recursive(shapes) -> Iterable:
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    for shape in shapes:
        yield shape
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_shapes_recursive(shape.shapes)


def test_chart_isolation_keeps_chart_nested_in_a_group(tmp_path: Path):
    """Isolating a grouped chart must keep the chart, not delete its group.

    Charts inside a group are reached through the recursive shape walk, so the
    shape_id handed to the isolation step belongs to a nested shape. Pruning
    only the slide's top-level shapes removed the enclosing group along with
    the chart, leaving an empty slide that LibreOffice rendered as a blank
    page. The enclosing groups must survive, since their chOff/chExt define
    the coordinate space the chart's own position is expressed in.
    """
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    group = slide.shapes.add_group_shape()
    chart_frame = _add_bar_chart(group.shapes)
    group.shapes.add_textbox(
        Inches(1), Inches(4.2), Inches(3), Inches(0.5)
    ).text_frame.text = "sibling inside the group"
    slide.shapes.add_textbox(
        Inches(0.2), Inches(0.2), Inches(3), Inches(0.5)
    ).text_frame.text = "sibling outside the group"
    source = tmp_path / "grouped_chart.pptx"
    prs.save(source)
    geometry = (
        chart_frame.left,
        chart_frame.top,
        chart_frame.width,
        chart_frame.height,
    )

    backend = object.__new__(MsPowerpointDocumentBackend)
    backend.pptx_obj = Presentation(str(source))
    isolated_path = tmp_path / "isolated.pptx"
    assert backend._isolate_chart_presentation(0, chart_frame.shape_id, isolated_path)

    isolated = Presentation(str(isolated_path))
    shapes = list(_iter_shapes_recursive(isolated.slides[0].shapes))
    charts = [shape for shape in shapes if shape.has_chart]
    assert len(charts) == 1, "the grouped chart was deleted along with its group"
    assert [shape.shape_type for shape in isolated.slides[0].shapes] == [
        MSO_SHAPE_TYPE.GROUP
    ]
    assert len(shapes) == 2, "sibling shapes should have been pruned"
    assert (
        charts[0].left,
        charts[0].top,
        charts[0].width,
        charts[0].height,
    ) == geometry
    plot = charts[0].chart.plots[0]
    assert list(plot.categories) == ["a", "b", "c"]


def test_chart_isolation_prunes_siblings_at_every_group_level(tmp_path: Path):
    """Only the chart and the groups enclosing it survive the isolation."""
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    outer = slide.shapes.add_group_shape()
    inner = outer.shapes.add_group_shape()
    chart_frame = _add_bar_chart(inner.shapes)
    inner.shapes.add_textbox(Inches(1), Inches(4.2), Inches(2), Inches(0.4))
    outer.shapes.add_textbox(Inches(5), Inches(1), Inches(2), Inches(0.4))
    slide.shapes.add_textbox(Inches(0.2), Inches(0.2), Inches(2), Inches(0.4))
    source = tmp_path / "nested_chart.pptx"
    prs.save(source)

    backend = object.__new__(MsPowerpointDocumentBackend)
    backend.pptx_obj = Presentation(str(source))
    isolated_path = tmp_path / "isolated_nested.pptx"
    assert backend._isolate_chart_presentation(0, chart_frame.shape_id, isolated_path)

    isolated = Presentation(str(isolated_path))
    shapes = list(_iter_shapes_recursive(isolated.slides[0].shapes))
    assert [shape.has_chart for shape in shapes] == [False, False, True]


def test_chart_isolation_fails_when_shape_id_is_unknown(tmp_path: Path, caplog):
    """An id matching no graphic frame yields no image rather than a screenshot.

    Rendering the untouched slide would attach a picture of the whole slide as
    the chart's image, which misleads picture classification and enrichment
    more than having no image at all. The caller keeps the chart data.
    """
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_bar_chart(slide.shapes)
    slide.shapes.add_textbox(Inches(0.2), Inches(0.2), Inches(2), Inches(0.4))
    source = tmp_path / "chart.pptx"
    prs.save(source)

    backend = object.__new__(MsPowerpointDocumentBackend)
    backend.pptx_obj = Presentation(str(source))
    isolated_path = tmp_path / "isolated_unknown.pptx"

    with caplog.at_level(
        logging.WARNING, logger="docling.backend.mspowerpoint_backend"
    ):
        assert backend._isolate_chart_presentation(0, 9999, isolated_path) is False

    assert not isolated_path.exists()
    assert "9999" in caplog.text


def test_chart_isolation_ignores_alternate_content_with_a_duplicate_id(
    tmp_path: Path,
):
    """A shape id reused inside mc:AlternateContent must not shadow the chart.

    Shape ids are not reliably unique on a slide: an mc:AlternateContent block
    repeats the same shape with the same cNvPr/@id in its mc:Choice and
    mc:Fallback, and some generators emit duplicates outright. An unscoped
    lookup taking the first match in document order would keep that shape and
    delete the real chart, attaching a picture of an unrelated shape.
    """
    from lxml import etree
    from pptx import Presentation
    from pptx.oxml.ns import nsdecls
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    chart_frame = _add_bar_chart(slide.shapes)
    duplicate_id = chart_frame.shape_id

    # An AlternateContent block ahead of the chart whose fallback reuses the
    # chart's id, as a SmartArt or ink shape written by PowerPoint would.
    alternate = etree.fromstring(
        f"""<mc:AlternateContent {nsdecls("p", "a")}
              xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006">
             <mc:Choice Requires="a14">
               <p:graphicFrame>
                 <p:nvGraphicFramePr>
                   <p:cNvPr id="{duplicate_id}" name="Decoy choice"/>
                   <p:cNvGraphicFramePr/>
                   <p:nvPr/>
                 </p:nvGraphicFramePr>
                 <p:xfrm><a:off x="0" y="0"/><a:ext cx="100" cy="100"/></p:xfrm>
                 <a:graphic><a:graphicData uri="decoy"/></a:graphic>
               </p:graphicFrame>
             </mc:Choice>
             <mc:Fallback>
               <p:graphicFrame>
                 <p:nvGraphicFramePr>
                   <p:cNvPr id="{duplicate_id}" name="Decoy fallback"/>
                   <p:cNvGraphicFramePr/>
                   <p:nvPr/>
                 </p:nvGraphicFramePr>
                 <p:xfrm><a:off x="0" y="0"/><a:ext cx="100" cy="100"/></p:xfrm>
                 <a:graphic><a:graphicData uri="decoy"/></a:graphic>
               </p:graphicFrame>
             </mc:Fallback>
           </mc:AlternateContent>"""
    )
    sp_tree = slide.shapes._spTree
    sp_tree.insert(list(sp_tree).index(chart_frame._element), alternate)
    source = tmp_path / "alternate_content.pptx"
    prs.save(source)

    backend = object.__new__(MsPowerpointDocumentBackend)
    backend.pptx_obj = Presentation(str(source))
    isolated_path = tmp_path / "isolated_alternate.pptx"
    assert backend._isolate_chart_presentation(0, duplicate_id, isolated_path)

    isolated = Presentation(str(isolated_path))
    shapes = list(_iter_shapes_recursive(isolated.slides[0].shapes))
    assert [shape.has_chart for shape in shapes] == [True], (
        "the decoy was kept instead of the chart"
    )
    assert list(shapes[0].chart.plots[0].categories) == ["a", "b", "c"]


def test_pptx_shapes_are_sorted_by_visual_position():
    class FakeShape:
        def __init__(self, name, top=None, left=None):
            self.name = name
            self.top = top
            self.left = left

    class BadPositionShape:
        @property
        def top(self):
            raise ValueError("bad position")

    backend = object.__new__(MsPowerpointDocumentBackend)

    same_row_right = FakeShape("same-row-right", top=100, left=300)
    lower_left = FakeShape("lower-left", top=200000, left=100)
    same_row_left = FakeShape("same-row-left", top=1000, left=100)
    unpositioned = FakeShape("unpositioned")

    ordered_shapes = backend._iter_shapes_by_position(
        [lower_left, same_row_right, unpositioned, same_row_left]
    )

    assert [shape.name for shape in ordered_shapes] == [
        "same-row-left",
        "same-row-right",
        "lower-left",
        "unpositioned",
    ]
    assert backend._get_shape_position(BadPositionShape(), "top") is None


def test_pptx_row_grouping_uses_sliding_window():
    """Shapes in a contiguous band should all land in the same row.

    With a fixed-anchor strategy, shapes at tops 0, 40000, and 80000 EMUs
    (each 40000 apart, within the 45720 EMU tolerance) would be split: the
    third shape is 80000 EMUs from the first anchor (0), exceeding tolerance.
    The sliding-window strategy compares each shape against its immediate
    predecessor, so all three end up in the same row and are sorted by left.
    """

    class FakeShape:
        def __init__(self, name, top, left):
            self.name = name
            self.top = top
            self.left = left

    backend = object.__new__(MsPowerpointDocumentBackend)

    # Three shapes in a contiguous band, each 40 000 EMUs apart.
    # Fixed-anchor would split them; sliding-window keeps them together.
    a = FakeShape("a", top=0, left=200)
    b = FakeShape("b", top=40000, left=100)
    c = FakeShape("c", top=80000, left=300)
    # This shape is more than one tolerance step from c, so it forms a new row.
    d = FakeShape("d", top=200000, left=100)

    ordered = [s.name for s in backend._iter_shapes_by_position([d, c, a, b])]

    # a, b, c are in the same row sorted left-to-right; d is in its own row.
    assert ordered == ["b", "a", "c", "d"]


def _emf_bytes(width: int = 200, height: int = 100, drawable: bool = False) -> bytes:
    """Build a structurally valid EMF.

    python-pptx reads the header for the picture's dimensions, and the backend
    only has to recognize the " EMF" signature 40 bytes in, so the header and
    EMR_EOF are enough on their own. ``drawable`` adds a rectangle and an
    ellipse for the cases that rasterize the picture for real and need it to
    produce visible ink. Synthesizing the bytes keeps a binary fixture out of
    ``tests/data``.

    Args:
        width: Picture width in device units.
        height: Picture height in device units.
        drawable: Whether to emit drawing records.

    Returns:
        The bytes of a complete EMF.
    """
    records = b""
    record_count = 2
    if drawable:
        records += struct.pack("<II4i", 43, 24, 10, 10, width - 10, height - 10)
        records += struct.pack("<II4i", 42, 24, 30, 20, width - 30, height - 20)
        record_count += 2

    header = struct.pack(
        "<II4i4i4sIIIHHIII2i2i",
        1,
        88,
        0,
        0,
        width,
        height,
        0,
        0,
        width * 100,
        height * 100,
        b" EMF",
        0x10000,
        88 + len(records) + 20,
        record_count,
        0,
        0,
        0,
        0,
        0,
        1920,
        1080,
        508,
        286,
    )
    eof = struct.pack("<IIIII", 14, 20, 0, 16, 20)
    return header + records + eof


def _deck_with_picture(tmp_path: Path, image_bytes: bytes, suffix: str) -> Path:
    """Save a one-slide deck holding a title and a single picture."""
    from pptx import Presentation
    from pptx.util import Inches

    image_path = tmp_path / f"picture{suffix}"
    image_path.write_bytes(image_bytes)

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "Quarterly results"
    slide.shapes.add_picture(str(image_path), Inches(1), Inches(2), width=Inches(4))

    deck_path = tmp_path / f"deck{suffix}.pptx"
    prs.save(deck_path)
    return deck_path


@pytest.mark.parametrize(
    ("image_bytes", "expected"),
    [
        (_emf_bytes(), True),
        (b"\xd7\xcd\xc6\x9a" + b"\x00" * 60, True),
        (b"\x89PNG\r\n\x1a\n" + b"\x00" * 60, False),
        (b"\xff\xd8\xff\xe0" + b"\x00" * 60, False),
        (b"\x01\x00\x09\x00" + b"\x00" * 60, False),
        (b"", False),
    ],
    ids=["emf", "placeable-wmf", "png", "jpeg", "bare-wmf", "empty"],
)
def test_metafile_detection(image_bytes: bytes, expected: bool):
    """Only the metafile flavours Pillow identifies count as metafiles.

    The signature check decides whether an undecodable picture is worth
    rasterizing externally or is simply broken, so a raster format must never
    match — otherwise a corrupt JPEG would be silently turned into an empty
    picture instead of being reported.

    A bare (non-placeable) WMF is deliberately excluded: Pillow's ``_accept``
    only recognizes the placeable magic and EMF, so python-pptx raises while
    reading the picture and the bytes never reach this check.
    """
    assert is_metafile(image_bytes) is expected


def _clear_pillow_wmf_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make Pillow behave as on a platform without a metafile renderer.

    The plugin registers a GDI-backed handler on Windows only; on other
    platforms the value is already None. Pillow < 13 stores the handler on the
    module and Pillow >= 13 on ``WmfStubImageFile``. The lock resolves Pillow 12
    on Python 3.10, so clear both locations; ``raising=False`` lets the patch
    create the attribute that the installed version does not define.
    """
    from PIL import WmfImagePlugin

    monkeypatch.setattr(WmfImagePlugin, "_handler", None, raising=False)
    monkeypatch.setattr(
        WmfImagePlugin.WmfStubImageFile, "_handler", None, raising=False
    )


def test_pptx_emf_picture_survives_without_pillow_metafile_support(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """An EMF picture stays in the document when nothing can rasterize it.

    Pillow only draws metafiles on Windows, where it delegates to the GDI
    ``PlayEnhMetaFile`` API; every other platform gets a stub that raises on
    load. Dropping the shape there loses the picture -- commonly a chart pasted
    in from Excel -- from an otherwise successful conversion, and does so on
    Linux only. Clearing the handler reproduces a non-Windows Pillow, and
    patching get_libreoffice_cmd to return None reproduces a machine without
    LibreOffice, so the picture has to survive on structure alone.
    """
    import docling.backend.mspowerpoint_backend as _pptx_backend

    _clear_pillow_wmf_handler(monkeypatch)
    # Patch get_docx_to_pdf_converter in the pptx backend's own namespace so
    # LibreOffice is reported as unavailable regardless of PATH, environment
    # variables, or hardcoded install paths on the test machine.
    monkeypatch.setattr(_pptx_backend, "get_docx_to_pdf_converter", lambda: None)

    deck_path = _deck_with_picture(tmp_path, _emf_bytes(), ".emf")

    with caplog.at_level(
        logging.WARNING, logger="docling.backend.mspowerpoint_backend"
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            doc = get_converter().convert(deck_path).document

    assert len(doc.pictures) == 1, "the EMF picture should survive the conversion"
    picture = doc.pictures[0]
    assert picture.prov, "the picture should keep its place on the slide"
    assert picture.prov[0].page_no == 1
    assert picture.get_image(doc=doc) is None, (
        "without a rasterizer the picture is recorded without image data"
    )
    assert "LibreOffice is required" in caplog.text, (
        "the user should be told how to recover the picture's pixels"
    )

    assert "Quarterly results" in [t.text for t in doc.texts]


def test_pptx_undecodable_raster_picture_is_still_skipped(tmp_path: Path):
    """A truncated raster picture is skipped, not turned into a placeholder.

    Recovering metafiles must not quietly widen into recovering every image
    Pillow rejects: a genuinely broken raster carries no position worth keeping
    and should still be reported to the caller.
    """

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    # Identifies as an 8x8 PNG, so python-pptx accepts it, but the pixel data
    # is not a zlib stream, so decoding it raises.
    broken_png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", b"not-a-zlib-stream")
        + chunk(b"IEND", b"")
    )
    deck_path = _deck_with_picture(tmp_path, broken_png, ".png")

    with pytest.warns(UserWarning, match="Skipping malformed picture shape"):
        doc = get_converter().convert(deck_path).document

    assert len(doc.pictures) == 0
    assert "Quarterly results" in [t.text for t in doc.texts]


def test_pptx_emf_picture_rasterized_via_libreoffice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, libreoffice_available: bool
):
    """LibreOffice recovers the actual pixels of a metafile Pillow cannot draw.

    Keeping the picture without image data preserves the document structure,
    but the drawing itself is recoverable whenever LibreOffice is installed —
    the same tool the chart path already shells out to. Its output is not
    byte-stable across versions, so this asserts the picture carries a
    plausibly sized image rather than comparing pixels.
    """
    if not libreoffice_available:
        pytest.skip("LibreOffice is not installed — rasterization cannot be tested")

    _clear_pillow_wmf_handler(monkeypatch)

    deck_path = _deck_with_picture(tmp_path, _emf_bytes(drawable=True), ".emf")
    doc = get_converter().convert(deck_path).document

    assert len(doc.pictures) == 1
    image = doc.pictures[0].get_image(doc=doc)
    assert image is not None, "the metafile should have been rasterized"
    assert image.width > 50 and image.height > 20, (
        f"rasterized metafile is implausibly small: {image.size}"
    )


def test_chart_caption_is_parented_to_its_slide():
    """A chart caption belongs to the slide holding the chart, not the body root.

    ``add_picture`` only records the caption in the picture's ``captions``
    list; it does not reparent it. Adding the caption without an explicit
    parent therefore left it as a child of ``body``, so it surfaced as a stray
    item between the slide groups and carried no provenance.
    """
    doc = get_converter().convert(CHART_PPTX).document

    slide = doc.pictures[0].parent.resolve(doc)
    caption = doc.pictures[0].captions[0].resolve(doc)

    assert caption.parent.cref == slide.self_ref, (
        f"caption is parented to {caption.parent.cref}, expected {slide.self_ref}"
    )
    assert caption.self_ref in [child.cref for child in slide.children]
    assert caption.self_ref not in [child.cref for child in doc.body.children]

    assert len(caption.prov) == 1
    assert caption.prov[0].charspan == (0, len(caption.text))


def test_paragraph_provenance_spans_its_own_text():
    """Each paragraph of a shape gets a charspan for its own text.

    The provenance used to be built once per shape from the whole shape text,
    so every paragraph and list item of a multi-paragraph shape reported the
    same charspan.
    """
    doc = (
        get_converter()
        .convert(Path("./tests/data/pptx/sources/powerpoint_sample.pptx"))
        .document
    )

    texts = [t for t in doc.texts if t.text.strip()]
    assert len(texts) > 1

    for item in texts:
        for prov in item.prov:
            assert prov.charspan == (0, len(item.text)), (
                f"{item.self_ref} ({item.label}) spans {prov.charspan} "
                f"but its text is {len(item.text)} characters"
            )


def test_pptx_shape_bbox_is_not_vertically_mirrored(tmp_path: Path):
    """python-pptx reports positions from the slide's top-left, y growing down.

    Tagging those coordinates BOTTOMLEFT does not convert them. A consumer that
    un-flips a BOTTOMLEFT box, which ``BoundingBox.to_top_left_origin`` does by
    computing ``page_height - t``, then mirrors every box that is not centred
    vertically onto the wrong half of the slide.
    """
    from docling_core.types.doc import CoordOrigin
    from pptx import Presentation
    from pptx.util import Emu

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.shapes.add_textbox(
        Emu(100000), Emu(100000), Emu(2000000), Emu(400000)
    ).text_frame.text = "Near top"
    slide.shapes.add_textbox(
        Emu(100000), Emu(6000000), Emu(2000000), Emu(400000)
    ).text_frame.text = "Near bottom"

    pptx_path = tmp_path / "vertical_order.pptx"
    prs.save(pptx_path)

    converter = DocumentConverter(allowed_formats=[InputFormat.PPTX])
    doc = converter.convert(pptx_path, raises_on_error=True).document

    tops = {
        item.text: item.prov[0].bbox
        for item, _ in doc.iterate_items()
        if isinstance(item, TextItem) and item.prov
    }

    assert set(tops) == {"Near top", "Near bottom"}
    for text, bbox in tops.items():
        assert bbox.coord_origin == CoordOrigin.TOPLEFT, text
        assert bbox.t < bbox.b, f"{text}: top edge must sit above the bottom edge"

    assert tops["Near top"].t < tops["Near bottom"].t


def test_pptx_indented_paragraphs_become_nested_lists(tmp_path: Path):
    """Paragraph levels (``a:pPr/@lvl``) nest list items under their parent item.

    Every list paragraph of a shape used to land in one flat list, so sub-bullets
    lost their parent and numbered sub-items continued the outer numbering.
    """
    from pptx import Presentation
    from pptx.oxml.ns import qn
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Agenda"
    body = slide.placeholders[1].text_frame
    body.text = "Intro"
    for text, level in [("Background", 1), ("Motivation", 1), ("Method", 0)]:
        paragraph = body.add_paragraph()
        paragraph.text = text
        paragraph.level = level

    steps = slide.shapes.add_textbox(Inches(1), Inches(5), Inches(4), Inches(2))
    steps.text_frame.text = "Step one"
    for text, level in [("Sub a", 1), ("Sub b", 1), ("Step two", 0)]:
        paragraph = steps.text_frame.add_paragraph()
        paragraph.text = text
        paragraph.level = level
    for paragraph in steps.text_frame.paragraphs:
        paragraph._p.get_or_add_pPr().append(
            paragraph._p.makeelement(qn("a:buAutoNum"), {"type": "arabicPeriod"})
        )

    pptx_path = tmp_path / "nested_lists.pptx"
    prs.save(pptx_path)

    doc = get_converter().convert(pptx_path).document

    assert doc.export_to_markdown() == (
        "# Agenda\n\n"
        "- Intro\n"
        "    - Background\n"
        "    - Motivation\n"
        "- Method\n\n"
        "1. Step one\n"
        "    1. Sub a\n"
        "    2. Sub b\n"
        "2. Step two"
    )
    sub_item = next(t for t in doc.texts if t.text == "Background")
    intro = next(t for t in doc.texts if t.text == "Intro")
    assert sub_item.parent.resolve(doc).parent.cref == intro.self_ref


def test_pptx_numbered_list_honors_start_at(tmp_path: Path):
    """A numbered list starts from its ``a:buAutoNum/@startAt`` value.

    A list continued from a previous slide is numbered from "Start at" in
    PowerPoint, but its items used to be renumbered from 1.
    """
    from pptx import Presentation
    from pptx.oxml.ns import qn
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    steps = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(2))
    steps.text_frame.text = "Step four"
    for text, level in [("Sub a", 1), ("Step five", 0)]:
        paragraph = steps.text_frame.add_paragraph()
        paragraph.text = text
        paragraph.level = level
    for paragraph in steps.text_frame.paragraphs:
        attrs = {"type": "arabicPeriod"}
        if paragraph.level == 0:
            attrs["startAt"] = "4"
        paragraph._p.get_or_add_pPr().append(
            paragraph._p.makeelement(qn("a:buAutoNum"), attrs)
        )

    pptx_path = tmp_path / "start_at.pptx"
    prs.save(pptx_path)

    doc = get_converter().convert(pptx_path).document

    assert doc.export_to_markdown() == "4. Step four\n    1. Sub a\n5. Step five"


def test_pptx_picture_in_placeholder(tmp_path: Path):
    """A picture inserted into a picture placeholder is extracted.

    PowerPoint layouts like "Picture with Caption" contain a picture placeholder
    (`PP_PLACEHOLDER.PICTURE`). When a user inserts a picture into it,
    python-pptx returns a `PlaceholderPicture` whose `shape_type` is
    `MSO_SHAPE_TYPE.PLACEHOLDER`, not `MSO_SHAPE_TYPE.PICTURE`. The backend
    must still extract the picture because `PlaceholderPicture` subclasses
    `pptx.shapes.picture.Picture`.
    """
    from io import BytesIO

    from PIL import Image
    from pptx import Presentation
    from pptx.enum.shapes import PP_PLACEHOLDER

    png = BytesIO()
    Image.new("RGB", (200, 100), (200, 30, 30)).save(png, format="PNG")
    png.seek(0)

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[8])
    placeholder = next(
        p
        for p in slide.placeholders
        if p.placeholder_format.type == PP_PLACEHOLDER.PICTURE
    )
    placeholder.insert_picture(png)

    pptx_path = tmp_path / "placeholder_picture.pptx"
    prs.save(pptx_path)

    doc = get_converter().convert(pptx_path).document

    assert len(doc.pictures) == 1
    picture = doc.pictures[0]
    assert picture.image is not None
    assert picture.image.mimetype == "image/png"
    assert picture.image.size.width == 200.0
    assert picture.image.size.height == 100.0


def test_pptx_hidden_slide_goes_to_invisible_layer(tmp_path: Path):
    """A slide hidden in PowerPoint (``show="0"``) is left out of the default export.

    Its content stays available in ``ContentLayer.INVISIBLE``, like a hidden
    Excel sheet, and speaker notes keep the notes layer.
    """
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    for title, body, hidden in [
        ("Visible slide", "Presented text", False),
        ("Hidden slide", "Backup text", True),
    ]:
        slide = prs.slides.add_slide(prs.slide_layouts[5])
        slide.shapes.title.text = title
        box = slide.shapes.add_textbox(Inches(1), Inches(2), Inches(4), Inches(1))
        box.text_frame.text = body
        if hidden:
            slide._element.set("show", "0")
        slide.notes_slide.notes_text_frame.text = f"Notes for {title}"

    pptx_path = tmp_path / "hidden.pptx"
    prs.save(pptx_path)

    doc = get_converter().convert(pptx_path).document

    def texts(layer: ContentLayer) -> list[str]:
        return [
            item.text
            for item, _ in doc.iterate_items(included_content_layers={layer})
            if isinstance(item, TextItem)
        ]

    assert doc.export_to_markdown() == "# Visible slide\n\nPresented text"
    assert texts(ContentLayer.INVISIBLE) == ["Hidden slide", "Backup text"]
    assert texts(ContentLayer.NOTES) == [
        "Notes for Visible slide",
        "Notes for Hidden slide",
    ]


def test_pptx_footer_placeholders_go_to_furniture_layer(tmp_path: Path):
    """Footer, date and slide-number placeholders are slide chrome, not body text."""
    from lxml import etree
    from pptx import Presentation
    from pptx.util import Inches

    ns = (
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
    )

    prs = Presentation()
    for body, hidden in [("Presented text", False), ("Backup text", True)]:
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1))
        box.text_frame.text = body
        for idx, (ph_type, text) in enumerate(
            [("dt", "10 October 2026"), ("ftr", "Confidential"), ("sldNum", "1")],
            start=10,
        ):
            slide.shapes._spTree.append(
                etree.fromstring(
                    f'<p:sp {ns}><p:nvSpPr><p:cNvPr id="{idx}" name="{ph_type}"/>'
                    "<p:cNvSpPr/><p:nvPr>"
                    f'<p:ph type="{ph_type}" idx="{idx}"/></p:nvPr></p:nvSpPr>'
                    f"<p:spPr/><p:txBody><a:bodyPr/><a:p><a:r><a:t>{text}</a:t>"
                    "</a:r></a:p></p:txBody></p:sp>"
                )
            )
        if hidden:
            slide._element.set("show", "0")

    pptx_path = tmp_path / "footer.pptx"
    prs.save(pptx_path)

    doc = get_converter().convert(pptx_path).document

    def texts(layer: ContentLayer) -> list[str]:
        return [
            item.text
            for item, _ in doc.iterate_items(included_content_layers={layer})
            if isinstance(item, TextItem)
        ]

    assert doc.export_to_markdown() == "Presented text"
    assert texts(ContentLayer.FURNITURE) == ["10 October 2026", "Confidential", "1"]
    assert texts(ContentLayer.INVISIBLE) == [
        "Backup text",
        "10 October 2026",
        "Confidential",
        "1",
    ]


def test_pptx_whitespace_only_shapes_are_skipped(tmp_path: Path):
    """A shape whose text is only whitespace does not become a blank text item."""
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])  # "Title Only"
    slide.shapes.title.text_frame.text = " "
    blank = slide.shapes.add_textbox(Inches(1), Inches(2), Inches(4), Inches(1))
    blank.text_frame.text = "   "
    real = slide.shapes.add_textbox(Inches(1), Inches(4), Inches(4), Inches(1))
    real.text_frame.text = "Real line"

    pptx_path = tmp_path / "whitespace-shapes.pptx"
    prs.save(pptx_path)

    doc = get_converter().convert(pptx_path).document

    assert [(item.label, item.text) for item in doc.texts] == [("text", "Real line")]


@pytest.mark.parametrize(
    ("layout_marker", "override_layer", "expected"),
    [
        ("buNone", None, "Item one\n\nItem two"),
        ("buAutoNum", None, "1. Item one\n2. Item two"),
        (None, None, "- Item one\n- Item two"),
        ("buNone", "shape", "- Item one\n- Item two"),
        ("buNone", "paragraph", "- Item one\n- Item two"),
    ],
)
def test_pptx_layout_list_marker_precedence(
    tmp_path: Path,
    layout_marker: str | None,
    override_layer: str | None,
    expected: str,
) -> None:
    from pptx import Presentation
    from pptx.oxml.ns import qn

    presentation = Presentation()
    layout = presentation.slide_layouts[1]
    layout_body = layout.placeholders[1]
    layout_style = layout_body._element.find(".//" + qn("a:lstStyle"))
    assert layout_style is not None
    if layout_marker is not None:
        level = layout_style.makeelement(qn("a:lvl1pPr"))
        attrs = {"type": "arabicPeriod"} if layout_marker == "buAutoNum" else {}
        level.append(level.makeelement(qn("a:" + layout_marker), attrs))
        layout_style.append(level)

    slide = presentation.slides.add_slide(layout)
    slide.shapes.title.text = "Agenda"
    body = slide.placeholders[1]
    body.text_frame.text = "Item one"
    body.text_frame.add_paragraph().text = "Item two"
    if override_layer == "shape":
        style = body._element.find(".//" + qn("a:lstStyle"))
        assert style is not None
        level = style.makeelement(qn("a:lvl1pPr"))
        level.append(level.makeelement(qn("a:buChar"), {"char": "•"}))
        style.append(level)
    elif override_layer == "paragraph":
        for paragraph in body.text_frame.paragraphs:
            properties = paragraph._p.get_or_add_pPr()
            properties.append(properties.makeelement(qn("a:buChar"), {"char": "•"}))

    path = tmp_path / "layout_bullets.pptx"
    presentation.save(path)
    document = get_converter().convert(path).document

    assert document.export_to_markdown() == "# Agenda\n\n" + expected


def _to_strict_ooxml_pptx(
    transitional_bytes: bytes,
    extra_members: dict[str, bytes] | None = None,
    *,
    xml_encoding: str = "utf-8",
    xml_bom: bytes = b"",
    declared_encoding: str | None = None,
) -> bytes:
    """Rewrite a Transitional PPTX archive to use Strict OOXML namespaces."""
    from io import BytesIO

    def _to_strict_ns(match: re.Match[str]) -> str:
        segment, tail = match.group(1), match.group(2)
        if segment in {"package", "markup-compatibility", "schemaLibrary"}:
            return match.group(0)
        tail = tail.replace("extended-properties", "extendedProperties")
        tail = tail.replace("custom-properties", "customProperties")
        return f"http://purl.oclc.org/ooxml/{segment}{tail}"

    strict_re = re.compile(
        r"http://schemas\.openxmlformats\.org/([A-Za-z0-9_-]+)/2006(/[A-Za-z0-9_./-]*)?"
    )
    encoding_decl_re = re.compile(
        r'(<\?xml[^>]*\bencoding\s*=\s*["\'])[^"\']+(["\'])',
        re.IGNORECASE,
    )
    out = BytesIO()
    with (
        zipfile.ZipFile(BytesIO(transitional_bytes), "r") as src,
        zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst,
    ):
        for info in src.infolist():
            content = src.read(info)
            if info.filename.endswith((".xml", ".rels")):
                text = strict_re.sub(_to_strict_ns, content.decode("utf-8"))
                if declared_encoding is not None:
                    text = encoding_decl_re.sub(
                        rf"\g<1>{declared_encoding}\g<2>", text, count=1
                    )
                content = xml_bom + text.encode(xml_encoding)
            dst.writestr(info, content)
        for name, content in (extra_members or {}).items():
            dst.writestr(name, content)
    return out.getvalue()


def test_strict_ooxml_pptx_loads_and_extracts_text(tmp_path: Path) -> None:
    """Strict Open XML (.pptx) files normalize to Transitional before python-pptx opens them."""
    from io import BytesIO

    from docling_core.types.io import DocumentStream
    from pptx import Presentation

    from docling.backend.utils.ooxml import is_strict_ooxml

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "Title"
    slide.placeholders[1].text = "Subtitle"

    transitional = BytesIO()
    prs.save(transitional)
    strict_bytes = _to_strict_ooxml_pptx(transitional.getvalue())

    with zipfile.ZipFile(BytesIO(strict_bytes)) as archive:
        assert is_strict_ooxml(archive) is True

    strict_path = tmp_path / "strict.pptx"
    strict_path.write_bytes(strict_bytes)

    converter = get_converter()
    for source in (
        strict_path,
        DocumentStream(name="strict.pptx", stream=BytesIO(strict_bytes)),
    ):
        doc = converter.convert(source).document
        texts = [item.text for item in doc.texts]
        assert "Title" in texts
        assert "Subtitle" in texts


@pytest.mark.parametrize(
    ("xml_encoding", "xml_bom", "declared_encoding"),
    [
        pytest.param("utf-16-le", b"\xff\xfe", "UTF-16", id="utf16-le-bom"),
        pytest.param("utf-16-be", b"\xfe\xff", "UTF-16", id="utf16-be-bom"),
        pytest.param("utf-16-le", b"", "UTF-16LE", id="utf16-le-no-bom"),
    ],
)
def test_strict_ooxml_pptx_utf16_loads_and_extracts_text(
    tmp_path: Path,
    xml_encoding: str,
    xml_bom: bytes,
    declared_encoding: str,
) -> None:
    """Strict Open XML (.pptx) packages with UTF-16 XML/rels parts are detected and normalized."""
    from io import BytesIO

    from pptx import Presentation

    from docling.backend.utils.ooxml import is_strict_ooxml

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "Title"
    slide.placeholders[1].text = "Subtitle"

    transitional = BytesIO()
    prs.save(transitional)
    strict_bytes = _to_strict_ooxml_pptx(
        transitional.getvalue(),
        xml_encoding=xml_encoding,
        xml_bom=xml_bom,
        declared_encoding=declared_encoding,
    )

    with zipfile.ZipFile(BytesIO(strict_bytes)) as archive:
        assert is_strict_ooxml(archive) is True

    strict_path = tmp_path / f"strict_{xml_encoding}.pptx"
    strict_path.write_bytes(strict_bytes)

    doc = get_converter().convert(strict_path).document
    texts = [item.text for item in doc.texts]
    assert "Title" in texts
    assert "Subtitle" in texts


def test_strict_ooxml_pptx_rejects_zip_slip() -> None:
    """A malicious Strict PPTX surfaces SecurityError instead of DocumentLoadError."""
    from io import BytesIO

    from pptx import Presentation

    from docling.datamodel.document import get_input_rejection_cause
    from docling.exceptions import SecurityError

    prs = Presentation()
    transitional = BytesIO()
    prs.save(transitional)
    evil_bytes = _to_strict_ooxml_pptx(
        transitional.getvalue(), extra_members={"../evil.xml": b"<x/>"}
    )

    in_doc = InputDocument(
        path_or_stream=BytesIO(evil_bytes),
        format=InputFormat.PPTX,
        backend=MsPowerpointDocumentBackend,
        filename="evil.pptx",
    )
    assert not in_doc.valid
    cause = get_input_rejection_cause(in_doc)
    assert isinstance(cause, SecurityError)
    assert "ZIP slip" in str(cause)


def test_transitional_pptx_skips_strict_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transitional PPTX files skip full archive rewriting."""
    from pptx import Presentation

    from docling.backend import mspowerpoint_backend as pptx_backend_module

    def _boom(*args, **kwargs):  # pragma: no cover - only runs on regression
        raise AssertionError("Transitional file must not be normalized")

    monkeypatch.setattr(pptx_backend_module, "normalize_strict_ooxml", _boom)

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "Title"
    pptx_path = tmp_path / "transitional.pptx"
    prs.save(pptx_path)

    doc = get_converter().convert(pptx_path).document
    assert any(item.text == "Title" for item in doc.texts)
