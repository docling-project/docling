# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import tracemalloc
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator
from datetime import datetime, time, timedelta
from io import BytesIO
from pathlib import Path

import pytest
from docling_core.transforms.serializer.markdown import MarkdownParams
from docling_core.transforms.serializer.markdown_excel import (
    MsExcelMarkdownDocSerializer,
)
from docling_core.types.doc import (
    ContentLayer,
    GroupLabel,
    PictureClassificationLabel,
    PictureItem,
    RichTableCell,
    TableCell,
    TableItem,
    TextItem,
)
from docling_core.types.doc.document import DEFAULT_CONTENT_LAYERS
from openpyxl import Workbook, load_workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.pivot import PivotSource
from openpyxl.comments import Comment
from openpyxl.pivot.cache import (
    CacheDefinition,
    CacheField,
    CacheSource,
    SharedItems,
    WorksheetSource,
)
from openpyxl.pivot.fields import Number, Text
from openpyxl.pivot.record import Record, RecordList
from openpyxl.pivot.table import Location, TableDefinition
from openpyxl.styles.numbers import BUILTIN_FORMATS
from openpyxl.worksheet.merge import MergedCellRange
from PIL import Image

from docling.backend.docx.drawingml.utils import get_libreoffice_cmd
from docling.backend.msexcel_backend import (
    ExcelCell,
    ExcelTable,
    MsExcelDocumentBackend,
    _format_excel_value,
    _order_comment_thread,
)
from docling.datamodel.backend_options import MsExcelBackendOptions
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.document import ConversionResult, DoclingDocument, InputDocument
from docling.document_converter import DocumentConverter, ExcelFormatOption
from docling.exceptions import DocumentLoadError

from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import verify_document, verify_export

_log = logging.getLogger(__name__)

GENERATE = GEN_TEST_DATA


class _TrackingMergedRanges(set[MergedCellRange]):
    def __init__(self, ranges: set[MergedCellRange]) -> None:
        super().__init__(ranges)
        self.iteration_count = 0

    def __iter__(self) -> Iterator[MergedCellRange]:
        self.iteration_count += 1
        return super().__iter__()


@pytest.fixture(scope="module")
def libreoffice_available() -> bool:
    """Return True when a working LibreOffice installation is detected."""
    try:
        return get_libreoffice_cmd(raise_if_unavailable=True) is not None
    except Exception:
        return False


def get_excel_paths():
    # Define the directory you want to search
    directory = Path("./tests/data/xlsx/sources/")

    # List all Excel files in the directory and its subdirectories.
    # Exclude ~$ prefixed lock files created by Excel when a file is open.
    excel_files = sorted(
        f for f in directory.rglob("*.xlsx") if not f.name.startswith("~$")
    ) + sorted(f for f in directory.rglob("*.xlsm") if not f.name.startswith("~$"))
    return excel_files


def get_converter():
    converter = DocumentConverter(allowed_formats=[InputFormat.XLSX])

    return converter


@pytest.fixture(scope="module")
def documents() -> list[tuple[Path, DoclingDocument]]:
    documents: list[dict[Path, DoclingDocument]] = []

    excel_paths = get_excel_paths()
    converter = get_converter()

    for excel_path in excel_paths:
        _log.debug(f"converting {excel_path}")

        gt_path = excel_path.parent.parent / "groundtruth" / excel_path.name

        conv_result: ConversionResult = converter.convert(excel_path)

        doc: DoclingDocument = conv_result.document

        assert doc, f"Failed to convert document from file {gt_path}"
        documents.append((gt_path, doc))

    return documents


def test_comments_extraction(documents) -> None:
    """Test that cell comments are extracted into the NOTES content layer."""
    from docling_core.types.doc import GroupItem

    doc = next(item for path, item in documents if path.stem == "xlsx_comments")

    comment_groups = [
        g
        for g in doc.groups
        if isinstance(g, GroupItem) and g.name.startswith("comment-")
    ]
    assert len(comment_groups) == 4, (
        f"Expected 4 comment groups (2 notes + 2 threaded), got {len(comment_groups)}"
    )

    comment_texts = [
        t.text
        for t in doc.texts
        if isinstance(t, TextItem) and t.content_layer == ContentLayer.NOTES
    ]

    # Check for old-style notes
    assert any("John Reviewer" in t for t in comment_texts), (
        "Expected 'John Reviewer' in comment texts"
    )
    assert any("Jane Editor" in t for t in comment_texts), (
        "Expected 'Jane Editor' in comment texts"
    )
    assert any("Why Python" in t for t in comment_texts), (
        "Expected comment body text content"
    )

    # Check for threaded comments with author and timestamp
    assert any("Marcus Sterling" in t and "time:" in t for t in comment_texts), (
        "Expected threaded comment with author Marcus Sterling and timestamp"
    )
    assert any("Jane Smith" in t and "time:" in t for t in comment_texts), (
        "Expected threaded comment with author Jane Smith and timestamp"
    )
    assert any("never thought it would be so low" in t for t in comment_texts), (
        "Expected threaded comment reply text"
    )
    assert any("Maximum number of ducks" in t for t in comment_texts), (
        "Expected threaded comment text"
    )

    for group in comment_groups:
        assert group.content_layer == ContentLayer.NOTES, (
            "Comments should be in NOTES content layer"
        )


def test_comment_cell_coordinates(documents) -> None:
    """Test that comment names include cell coordinates."""
    from docling_core.types.doc import GroupItem

    doc = next(item for path, item in documents if path.stem == "xlsx_comments")

    comment_groups = [
        g
        for g in doc.groups
        if isinstance(g, GroupItem) and g.name.startswith("comment-")
    ]

    # Should have 4 comments (2 notes + 2 threaded)
    assert len(comment_groups) == 4, (
        f"Expected 4 comment groups, got {len(comment_groups)}"
    )

    # Verify comment names include cell coordinates
    comment_names = [g.name for g in comment_groups]
    assert any("A1" in name for name in comment_names), "Expected comment for cell A1"
    assert any("B2" in name for name in comment_names), "Expected comment for cell B2"
    assert any("F7" in name for name in comment_names), (
        "Expected threaded comment for cell F7"
    )
    assert any("G12" in name for name in comment_names), (
        "Expected threaded comment for cell G12"
    )


def test_threaded_comment_keeps_root_and_replies(documents) -> None:
    """Test that a comment thread keeps its root comment and replies in order."""
    doc = next(item for path, item in documents if path.stem == "xlsx_comments")

    thread = next(g for g in doc.groups if g.name.endswith("-F7"))
    texts = [child.resolve(doc).text for child in thread.children]

    assert len(texts) == 2
    assert "Minimum number of saltwater ducks" in texts[0]
    assert "I never thought it would be so low" in texts[1]


@pytest.mark.parametrize(
    ("entries", "expected"),
    [
        pytest.param(
            [("c", "a", 3), ("b", "a", 2), ("a", None, 1)],
            ["a", "b", "c"],
            id="reversed-order",
        ),
        pytest.param(
            [("p", "q", 1), ("q", "p", 2), ("a", None, 3)],
            ["a", "p", "q"],
            id="cycle",
        ),
        pytest.param(
            [("r", "a", 3), ("a", None, 2), ("o", "gone", 1)],
            ["o", "a", "r"],
            id="orphaned-parent",
        ),
        pytest.param(
            [("r2", "b", 4), ("b", None, 2), ("r1", "a", 3), ("a", None, 1)],
            ["a", "r1", "b", "r2"],
            id="multi-root",
        ),
    ],
)
def test_order_comment_thread(
    entries: list[tuple[str, str | None, int]], expected: list[str]
) -> None:
    """Test that each comment comes before its replies, whatever the XML order."""
    thread = _order_comment_thread(
        [
            (
                comment_id,
                parent_id,
                ("Author", comment_id, datetime(2024, 1, 1, 0, minute)),
            )
            for comment_id, parent_id, minute in entries
        ]
    )

    assert [text for _, text, _ in thread] == expected


_THREADED_COMMENT_REL = (
    "http://schemas.microsoft.com/office/2017/10/relationships/threadedComment"
)
_PERSON_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<personList xmlns="http://schemas.microsoft.com/office/spreadsheetml/2018/threadedcomments">'
    '<person displayName="Jane Smith" id="{P1}"/>'
    '<person displayName="Marcus Sterling" id="{P2}"/>'
    "</personList>"
)


def _threaded_comment_xml(cell_ref: str, root_text: str, reply_text: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<ThreadedComments xmlns="http://schemas.microsoft.com/office/spreadsheetml/2018/threadedcomments">'
        f'<threadedComment ref="{cell_ref}" dT="2026-06-18T17:12:37.41" '
        'personId="{P1}" id="{C1}">'
        f"<text>{root_text}</text></threadedComment>"
        f'<threadedComment ref="{cell_ref}" dT="2026-06-18T17:15:52.31" '
        'personId="{P2}" id="{C2}" parentId="{C1}">'
        f"<text>{reply_text}</text></threadedComment>"
        "</ThreadedComments>"
    )


def _patch_xlsx_zip(
    base_path: Path,
    out_path: Path,
    *,
    extra_files: dict[str, str],
    extra_sheet_rels: dict[str, list[tuple[str, str, str | None]]],
    reverse_workbook_sheets: bool = False,
) -> Path:
    """Copy an openpyxl-saved xlsx, injecting threaded-comment parts and rels."""
    ns_rel = "http://schemas.openxmlformats.org/package/2006/relationships"
    with zipfile.ZipFile(base_path, "r") as zin, zipfile.ZipFile(out_path, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if reverse_workbook_sheets and info.filename == "xl/workbook.xml":
                ET.register_namespace(
                    "", "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
                )
                ET.register_namespace(
                    "r",
                    "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
                )
                root = ET.fromstring(data)
                sheets = root.find(
                    "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}sheets"
                )
                assert sheets is not None
                children = list(sheets)
                for child in children:
                    sheets.remove(child)
                for child in reversed(children):
                    sheets.append(child)
                data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            if info.filename in extra_sheet_rels:
                ET.register_namespace("", ns_rel)
                root = ET.fromstring(data)
                for rel_id, rel_type, target, mode in (
                    (f"rIdTc{idx}", rel_type, target, mode)
                    for idx, (rel_type, target, mode) in enumerate(
                        extra_sheet_rels[info.filename], start=1
                    )
                ):
                    attrs = {"Id": rel_id, "Type": rel_type, "Target": target}
                    if mode is not None:
                        attrs["TargetMode"] = mode
                    ET.SubElement(root, f"{{{ns_rel}}}Relationship", attrs)
                data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            zout.writestr(info.filename, data)
        existing = set(zin.namelist())
        for rels_name, entries in extra_sheet_rels.items():
            if rels_name in existing:
                continue
            rel_xml = [
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
                f'<Relationships xmlns="{ns_rel}">',
            ]
            for idx, (rel_type, target, mode) in enumerate(entries, start=1):
                mode_attr = f' TargetMode="{mode}"' if mode is not None else ""
                rel_xml.append(
                    f'<Relationship Id="rIdTc{idx}" Type="{rel_type}" '
                    f'Target="{target}"{mode_attr}/>'
                )
            rel_xml.append("</Relationships>")
            zout.writestr(rels_name, "".join(rel_xml))
        for name, content in extra_files.items():
            zout.writestr(name, content)
    return out_path


@pytest.mark.parametrize(
    "target",
    [
        "../threadedComments/threadedComment1.xml",
        "/xl/threadedComments/threadedComment1.xml",
    ],
    ids=["relative", "root-relative"],
)
def test_threaded_comments_follow_sheet_rels_when_first_sheet_has_none(
    tmp_path: Path, target: str
) -> None:
    """Resolve threadedComment parts via worksheet rels, not sheet tab index."""
    wb = Workbook()
    summary = wb.active
    assert summary is not None
    summary.title = "Summary"
    summary["A1"] = "Overview"
    summary["A1"].comment = Comment("Summary legacy note", "Alice")

    details = wb.create_sheet("Details")
    details["A1"] = "Metric"
    details["A1"].comment = Comment(
        "[Threaded comment]\n\nComment:\nInitial review",
        "tc={C1}",
    )

    base = tmp_path / "base.xlsx"
    wb.save(base)
    xlsx = _patch_xlsx_zip(
        base,
        tmp_path / "offset_threaded.xlsx",
        extra_files={
            "xl/persons/person.xml": _PERSON_XML,
            "xl/threadedComments/threadedComment1.xml": _threaded_comment_xml(
                "A1", "Initial review", "Looks good"
            ),
        },
        extra_sheet_rels={
            "xl/worksheets/_rels/sheet2.xml.rels": [
                (_THREADED_COMMENT_REL, target, None)
            ]
        },
    )

    doc = get_converter().convert(xlsx).document
    summary_group = next(g for g in doc.groups if g.name == "comment-Summary-A1")
    details_group = next(g for g in doc.groups if g.name == "comment-Details-A1")

    summary_texts = [child.resolve(doc).text for child in summary_group.children]
    details_texts = [child.resolve(doc).text for child in details_group.children]

    assert len(summary_texts) == 1
    assert "Summary legacy note" in summary_texts[0]
    assert "Alice" in summary_texts[0]
    assert "Jane Smith" not in summary_texts[0]

    assert len(details_texts) == 2
    assert "Jane Smith" in details_texts[0]
    assert "time:" in details_texts[0]
    assert "Initial review" in details_texts[0]
    assert "Marcus Sterling" in details_texts[1]
    assert "time:" in details_texts[1]
    assert "Looks good" in details_texts[1]


def test_threaded_comments_follow_reordered_sheets(tmp_path: Path) -> None:
    """Keep each sheet's threaded comment thread when workbook tab order changes."""
    wb = Workbook()
    first = wb.active
    assert first is not None
    first.title = "First"
    first["A1"] = "Alpha"
    first["A1"].comment = Comment(
        "[Threaded comment]\n\nComment:\nFirst root",
        "tc={C1}",
    )

    second = wb.create_sheet("Second")
    second["A1"] = "Beta"
    second["A1"].comment = Comment(
        "[Threaded comment]\n\nComment:\nSecond root",
        "tc={C1}",
    )

    base = tmp_path / "base_reorder.xlsx"
    wb.save(base)
    xlsx = _patch_xlsx_zip(
        base,
        tmp_path / "reordered.xlsx",
        extra_files={
            "xl/persons/person.xml": _PERSON_XML,
            "xl/threadedComments/threadedComment1.xml": _threaded_comment_xml(
                "A1", "First root", "First reply"
            ),
            "xl/threadedComments/threadedComment2.xml": _threaded_comment_xml(
                "A1", "Second root", "Second reply"
            ),
        },
        extra_sheet_rels={
            "xl/worksheets/_rels/sheet1.xml.rels": [
                (
                    _THREADED_COMMENT_REL,
                    "../threadedComments/threadedComment1.xml",
                    None,
                )
            ],
            "xl/worksheets/_rels/sheet2.xml.rels": [
                (
                    _THREADED_COMMENT_REL,
                    "../threadedComments/threadedComment2.xml",
                    None,
                )
            ],
        },
        reverse_workbook_sheets=True,
    )

    doc = get_converter().convert(xlsx).document
    first_group = next(g for g in doc.groups if g.name == "comment-First-A1")
    second_group = next(g for g in doc.groups if g.name == "comment-Second-A1")

    first_texts = [child.resolve(doc).text for child in first_group.children]
    second_texts = [child.resolve(doc).text for child in second_group.children]

    assert len(first_texts) == 2
    assert "First root" in first_texts[0]
    assert "First reply" in first_texts[1]
    assert len(second_texts) == 2
    assert "Second root" in second_texts[0]
    assert "Second reply" in second_texts[1]


def test_threaded_comments_ignore_external_relationship(tmp_path: Path) -> None:
    """Ignore an External threadedComment relationship instead of reading a zip member."""
    wb = Workbook()
    sheet = wb.active
    assert sheet is not None
    sheet.title = "Sheet1"
    sheet["A1"] = "Value"
    sheet["A1"].comment = Comment(
        "[Threaded comment]\n\nComment:\nFallback body",
        "tc={C1}",
    )

    base = tmp_path / "base_external.xlsx"
    wb.save(base)
    xlsx = _patch_xlsx_zip(
        base,
        tmp_path / "external_rel.xlsx",
        extra_files={
            "xl/persons/person.xml": _PERSON_XML,
            "xl/threadedComments/threadedComment1.xml": _threaded_comment_xml(
                "A1", "Should not load", "Should not load reply"
            ),
        },
        extra_sheet_rels={
            "xl/worksheets/_rels/sheet1.xml.rels": [
                (
                    _THREADED_COMMENT_REL,
                    "../threadedComments/threadedComment1.xml",
                    "External",
                )
            ]
        },
    )

    doc = get_converter().convert(xlsx).document
    group = next(g for g in doc.groups if g.name == "comment-Sheet1-A1")
    texts = [child.resolve(doc).text for child in group.children]

    assert len(texts) == 1
    assert "Fallback body" in texts[0]
    assert "Should not load" not in texts[0]


def test_e2e_excel_conversions(documents, libreoffice_available) -> None:
    for gt_path, doc in documents:
        # xlsx_emf.xlsx contains EMF images that require LibreOffice to render.
        # Skip its groundtruth comparison when LibreOffice is not available.
        if gt_path.stem == "xlsx_emf" and not libreoffice_available:
            _log.info(
                "Skipping groundtruth comparison for %s: LibreOffice not available",
                gt_path.name,
            )
            continue

        included_content_layers = (
            set(ContentLayer) if gt_path.stem in "xlsx_comments" else None
        )
        my_layers = (
            included_content_layers
            if included_content_layers is not None
            else DEFAULT_CONTENT_LAYERS
        )
        pred_md: str = (
            MsExcelMarkdownDocSerializer(
                doc=doc,
                params=MarkdownParams(compact_tables=True, layers=my_layers),
            )
            .serialize()
            .text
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


def test_pages(documents) -> None:
    """Test the page count and page size of converted documents.

    Args:
        documents: The paths and converted documents.
    """
    # number of pages from the backend method
    path = next(item for item in get_excel_paths() if item.stem == "xlsx_01")
    in_doc = InputDocument(
        path_or_stream=path,
        format=InputFormat.XLSX,
        filename=path.stem,
        backend=MsExcelDocumentBackend,
    )
    backend = MsExcelDocumentBackend(in_doc=in_doc, path_or_stream=path)
    assert backend.page_count() == 4

    # number of pages from the converted document
    doc = next(item for path, item in documents if path.stem == "xlsx_01")
    assert len(doc.pages) == 4

    # page sizes as number of cells
    assert doc.pages.get(1).size.as_tuple() == (3.0, 7.0)
    assert doc.pages.get(2).size.as_tuple() == (16.0, 36.0)
    assert doc.pages.get(3).size.as_tuple() == (13.0, 36.0)
    # Sheet4 is hidden (ContentLayer.INVISIBLE) but still has real content
    assert doc.pages.get(4).size.as_tuple() == (1.0, 2.0)


def test_page_range() -> None:
    """Test that page_range selects a contiguous subset of sheets.

    xlsx_01.xlsx has 4 sheets. Converting with page_range=(2, 4) should yield
    only sheets 2-4, keeping their original page numbers (2, 3, 4).
    """
    path = next(item for item in get_excel_paths() if item.stem == "xlsx_01")

    converter = get_converter()
    doc = converter.convert(path, page_range=(2, 4)).document

    assert set(doc.pages.keys()) == {2, 3, 4}
    # original page numbering is preserved, so sizes match the full-document ones
    assert doc.pages.get(2).size.as_tuple() == (16.0, 36.0)
    assert doc.pages.get(3).size.as_tuple() == (13.0, 36.0)
    # Sheet4 is hidden (ContentLayer.INVISIBLE) but still has real content
    assert doc.pages.get(4).size.as_tuple() == (1.0, 2.0)


def test_page_range_with_sheet_names() -> None:
    """Test that page_range applies to the sheet_names-filtered set.

    With sheet_names dropping "Sheet2", the filtered sequence is
    [Sheet1, Sheet3, Sheet4] at positions 1, 2, 3. page_range=(2, 3) then
    selects Sheet3 and Sheet4 (pages 2 and 3 of the filtered set).
    """
    path = next(item for item in get_excel_paths() if item.stem == "xlsx_01")

    options = MsExcelBackendOptions(sheet_names=["Sheet1", "Sheet3", "Sheet4"])
    format_options = {InputFormat.XLSX: ExcelFormatOption(backend_options=options)}
    converter = DocumentConverter(
        allowed_formats=[InputFormat.XLSX], format_options=format_options
    )
    doc = converter.convert(path, page_range=(2, 3)).document

    assert set(doc.pages.keys()) == {2, 3}
    sheet_groups = [g.name for g in doc.groups if g.label == GroupLabel.SHEET]
    assert sheet_groups == ["Sheet3", "Sheet4"]


def test_chartsheet(documents) -> None:
    """Test that a native chart is parsed into a classified picture with data.

    ``parse_charts`` defaults to True, so the default converter extracts the
    "Duck Chart" bar chart. It should become a single PictureItem classified as a
    bar chart, captioned with the chart title, and carrying the chart's underlying
    data reconstructed as a table. The opt-out path is covered by
    ``test_chart_parsing_disabled``.

    Args:
        documents: The paths and converted documents.
    """
    doc = next(item for path, item in documents if path.stem == "xlsx_03_chartsheet")

    assert len(doc.pages) == 2
    assert doc.groups[1].name == "Duck Chart"

    # The chart anchors on the second sheet, so page 2 has a non-zero extent.
    assert doc.pages[2].size.width > 0
    assert doc.pages[2].size.height > 0

    pictures = list(doc.pictures)
    assert len(pictures) == 1, f"Expected one chart picture, got {len(pictures)}"

    picture = pictures[0]
    assert picture.prov[0].page_no == 2
    assert (
        picture.meta.classification.predictions[0].class_name
        == PictureClassificationLabel.BAR_CHART
    )
    assert picture.caption_text(doc) == "Wild Duck Observations by Year"

    # The two series and their shared categories are rebuilt as a table, with
    # the category axis title in the top-left cell:
    #   | Year | Freshwater Ducks | Saltwater Ducks |
    #   | 2019 | 120              | 80              |
    #   ...
    #   | 2024 | 180              | 130             |
    chart_data = picture.meta.tabular_chart.chart_data
    assert (chart_data.num_rows, chart_data.num_cols) == (7, 3)
    grid = {
        (cell.start_row_offset_idx, cell.start_col_offset_idx): cell.text
        for cell in chart_data.table_cells
    }
    assert grid[(0, 0)] == "Year"
    assert grid[(0, 1)] == "Freshwater Ducks"
    assert grid[(0, 2)] == "Saltwater Ducks"
    assert grid[(6, 0)] == "2024"
    assert grid[(6, 1)] == "180"
    assert grid[(6, 2)] == "130"


def test_chartsheet_data_values(documents) -> None:
    """Test that data values are extracted correctly from xlsx_03_chartsheet.

    This test verifies that calculated values (not formulas) are returned.
    The file contains duck observations with year 2024 having a total of 310 ducks.
    We need to verify that both 2024 and 310 appear in the parsed data.

    Args:
        documents: The paths and converted documents.
    """
    doc = next(item for path, item in documents if path.stem == "xlsx_03_chartsheet")

    # Find all tables
    tables = list(doc.tables)
    assert len(tables) > 0, "Should have at least one table"

    # Look for a table that has the year 2024 in it
    table_with_2024 = None
    row_index_of_2024 = None

    for table in tables:
        for cell in table.data.table_cells:
            if cell.text == "2024":
                table_with_2024 = table
                row_index_of_2024 = cell.start_row_offset_idx
                break
        if table_with_2024:
            break

    assert table_with_2024 is not None, "Should find a table containing year 2024"
    assert row_index_of_2024 is not None, "Should find row index for 2024"

    # Now verify that the value 310 exists in the document
    # (it may be in the same table or a different table due to how the parser splits tables)
    found_310 = False
    for table in tables:
        for cell in table.data.table_cells:
            if cell.text == "310":
                found_310 = True
                break
        if found_310:
            break

    assert found_310, "Should find the value 310 (total ducks for 2024) in the document"


def test_chart_data_keeps_raw_values_in_formatted_cells(tmp_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Sales"
    sheet.append(["Month", "Revenue"])
    sheet.append([datetime(2025, 2, 1), 1234.5])
    sheet.append([datetime(2025, 3, 1), 99.125])
    for row in (2, 3):
        sheet.cell(row, 1).number_format = "mmm-yy"
        sheet.cell(row, 2).number_format = '"$"#,##0.00'
    chart = BarChart()
    chart.add_data(
        Reference(sheet, min_col=2, min_row=1, max_row=3), titles_from_data=True
    )
    chart.set_categories(Reference(sheet, min_col=1, min_row=2, max_row=3))
    sheet.add_chart(chart, "D1")
    path = tmp_path / "formatted_chart_data.xlsx"
    workbook.save(path)

    document = get_converter().convert(path).document
    assert len(document.tables) == 1
    worksheet_grid = {
        (cell.start_row_offset_idx, cell.start_col_offset_idx): cell.text
        for cell in document.tables[0].data.table_cells
    }
    assert worksheet_grid[(1, 0)] == "Feb-25"
    assert worksheet_grid[(1, 1)] == "$1,234.50"
    assert worksheet_grid[(2, 1)] == "$99.13"
    assert len(document.pictures) == 1
    chart_data = document.pictures[0].meta.tabular_chart.chart_data
    assert (chart_data.num_rows, chart_data.num_cols) == (3, 2)
    chart_grid = {
        (cell.start_row_offset_idx, cell.start_col_offset_idx): cell.text
        for cell in chart_data.table_cells
    }
    assert chart_grid[(0, 1)] == "Revenue"
    assert chart_grid[(1, 0)] == "2025-02-01"
    assert chart_grid[(2, 0)] == "2025-03-01"
    assert chart_grid[(1, 1)] == "1234.5"
    assert chart_grid[(2, 1)] == "99.125"


def test_chart_parsing_disabled() -> None:
    """Test that parse_charts=False suppresses chart pictures.

    xlsx_03_chartsheet contains a single bar chart and no other images, so with
    chart parsing turned off the converted document has no pictures and the chart
    sheet's page keeps its empty extent.
    """
    path = next(item for item in get_excel_paths() if item.stem == "xlsx_03_chartsheet")

    options = MsExcelBackendOptions(parse_charts=False)
    format_options = {InputFormat.XLSX: ExcelFormatOption(backend_options=options)}
    converter = DocumentConverter(
        allowed_formats=[InputFormat.XLSX], format_options=format_options
    )
    doc = converter.convert(path).document

    assert len(list(doc.pictures)) == 0
    assert doc.pages[2].size.width == 0
    assert doc.pages[2].size.height == 0


def test_chart_image_rendering_disabled_by_default(documents) -> None:
    """Test that charts carry no rendered image unless the option is enabled.

    The default converter (used by the ``documents`` fixture) leaves
    render_chart_images=False, so the xlsx_03 chart picture keeps its
    classification and tabular data but no pixels. This guards the promise that
    the feature does not change default output for existing users.
    """
    doc = next(item for path, item in documents if path.stem == "xlsx_03_chartsheet")

    pictures = list(doc.pictures)
    assert len(pictures) == 1
    assert pictures[0].image is None, (
        "chart picture should have no image when render_chart_images is off"
    )


def test_chart_image_rendering(libreoffice_available) -> None:
    """Test that render_chart_images=True attaches a LibreOffice-rendered image.

    LibreOffice output is not byte-stable, and the cropped image size depends on
    the LibreOffice version and page setup, so the pixels are not compared
    against groundtruth. We assert the picture gains a non-trivial image while
    keeping the classification and tabular data extracted from the chart.

    Requires LibreOffice; skipped when it is not installed.
    """
    if not libreoffice_available:
        pytest.skip("LibreOffice is not installed — chart rendering cannot be tested")

    path = next(item for item in get_excel_paths() if item.stem == "xlsx_03_chartsheet")

    options = MsExcelBackendOptions(render_chart_images=True)
    format_options = {InputFormat.XLSX: ExcelFormatOption(backend_options=options)}
    converter = DocumentConverter(
        allowed_formats=[InputFormat.XLSX], format_options=format_options
    )
    doc = converter.convert(path).document

    pictures = list(doc.pictures)
    assert len(pictures) == 1, f"Expected one chart picture, got {len(pictures)}"

    picture = pictures[0]
    assert (
        picture.meta.classification.predictions[0].class_name
        == PictureClassificationLabel.BAR_CHART
    )
    assert picture.meta.tabular_chart is not None

    image = picture.get_image(doc=doc)
    assert image is not None, "chart picture should carry a rendered image"
    assert image.width > 50 and image.height > 50, (
        f"rendered chart image is implausibly small: {image.size}"
    )


def test_chart_render_does_not_mutate_source_chart() -> None:
    """Test that assembling the render workbook leaves the source chart intact.

    ``Worksheet.add_chart`` overwrites ``chart.anchor``. Were the backend to
    hand its own chart object to the temporary render workbook, the source
    chart's anchor would be replaced by a plain "A1" string and every later
    provenance bbox would silently collapse to (0, 0, 0, 0). Only the workbook
    assembly is exercised, so this runs without LibreOffice.
    """
    path = next(item for item in get_excel_paths() if item.stem == "xlsx_03_chartsheet")
    in_doc = InputDocument(
        path_or_stream=path,
        format=InputFormat.XLSX,
        filename=path.stem,
        backend=MsExcelDocumentBackend,
    )
    backend = MsExcelDocumentBackend(
        in_doc=in_doc,
        path_or_stream=path,
        options=MsExcelBackendOptions(render_chart_images=True),
    )
    chart = next(
        chart
        for name in backend.workbook.sheetnames
        for chart in backend.workbook[name]._charts
    )
    bbox_before = backend._anchor_to_tuple(chart.anchor)
    assert bbox_before != (0, 0, 0, 0), "test fixture should have a real anchor"

    assert backend._build_standalone_chart_workbook(chart) is not None

    assert backend._anchor_to_tuple(chart.anchor) == bbox_before, (
        "assembling the render workbook must not overwrite the source anchor"
    )


def test_inflated_rows_handling(documents) -> None:
    """Test that files with inflated max_row are handled correctly.

    xlsx_04_inflated.xlsx has inflated max_row (1,048,496) but only 7 rows of actual data.
    This test verifies that our backend correctly identifies true data bounds.
    """
    # First, verify the file has inflated max_row using openpyxl directly
    path = next(item for item in get_excel_paths() if item.stem == "xlsx_04_inflated")

    wb = load_workbook(path)
    ws = wb.active
    reported_max_row = ws.max_row

    # Assert that openpyxl reports inflated max_row
    assert reported_max_row > 100000, (
        f"xlsx_04_inflated.xlsx should have inflated max_row (expected >100k, got {reported_max_row:,}). "
        f"This test file is designed to verify proper handling of Excel files with inflated row counts."
    )

    _log.info(
        f"xlsx_04_inflated.xlsx - Openpyxl reported max_row: {reported_max_row:,}"
    )

    # Now test that our backend handles it correctly
    in_doc = InputDocument(
        path_or_stream=path,
        format=InputFormat.XLSX,
        filename=path.stem,
        backend=MsExcelDocumentBackend,
    )
    backend = MsExcelDocumentBackend(in_doc=in_doc, path_or_stream=path)

    # Verify backend detects correct number of pages (should be 4, like test-01)
    page_count = backend.page_count()
    assert page_count == 4, (
        f"Backend should detect 4 pages (same as test-01), got {page_count}"
    )

    # Verify converted document has correct pages
    doc = next(item for path, item in documents if path.stem == "xlsx_04_inflated")
    assert len(doc.pages) == 4, f"Document should have 4 pages, got {len(doc.pages)}"

    # Verify page sizes match expected dimensions (same as test-01)
    # These should reflect actual data, not inflated row counts
    assert doc.pages.get(1).size.as_tuple() == (3.0, 7.0), (
        f"Page 1 should be 3x7 cells, got {doc.pages.get(1).size.as_tuple()}"
    )
    assert doc.pages.get(2).size.as_tuple() == (16.0, 36.0), (
        f"Page 2 should be 16x36 cells, got {doc.pages.get(2).size.as_tuple()}"
    )
    assert doc.pages.get(3).size.as_tuple() == (13.0, 36.0), (
        f"Page 3 should be 13x36 cells, got {doc.pages.get(3).size.as_tuple()}"
    )
    # Sheet4 is hidden (ContentLayer.INVISIBLE) but still has real content
    assert doc.pages.get(4).size.as_tuple() == (1.0, 2.0), (
        f"Page 4 should be 1x2 cells (hidden sheet), got {doc.pages.get(4).size.as_tuple()}"
    )

    _log.info(
        f"✓ Successfully handled inflated max_row: "
        f"reported {reported_max_row:,} rows, "
        f"correctly processed as {page_count} pages with proper dimensions"
    )


def test_table_with_title():
    """Test that singleton cells with non-numeric content are treated as TextItem.

    When treat_singleton_as_text option is enabled, 1x1 tables containing non-numeric
    text should be converted to TextItem instead of TableItem. This test verifies that
    xlsx_05_table_with_title.xlsx is correctly parsed with this option.
    """
    path = next(
        item for item in get_excel_paths() if item.stem == "xlsx_05_table_with_title"
    )

    # Create converter with treat_singleton_as_text=True
    options = MsExcelBackendOptions(treat_singleton_as_text=True)
    format_options = {InputFormat.XLSX: ExcelFormatOption(backend_options=options)}
    converter = DocumentConverter(
        allowed_formats=[InputFormat.XLSX], format_options=format_options
    )

    conv_result: ConversionResult = converter.convert(path)
    doc: DoclingDocument = conv_result.document

    # With treat_singleton_as_text=True, the singleton title cell should be a TextItem
    texts = list(doc.texts)
    tables = list(doc.tables)

    assert len(texts) == 1, f"Should have 1 text item (the title), got {len(texts)}"
    assert len(tables) == 1, f"Should have 1 table, got {len(tables)}"

    # Verify the text item contains the title
    assert texts[0].text == "Number of freshwater ducks per year", (
        f"Text should be 'Number of freshwater ducks per year', got '{texts[0].text}'"
    )

    # Verify table dimensions
    table = tables[0]
    assert table.data.num_rows == 7, (
        f"Table should have 7 rows, got {table.data.num_rows}"
    )
    assert table.data.num_cols == 2, (
        f"Table should have 2 columns, got {table.data.num_cols}"
    )


def test_merged_section_label_above_table_preserves_column_headers() -> None:
    path = next(
        item
        for item in get_excel_paths()
        if item.stem == "xlsx_09_section_label_header"
    )
    headers = ["#", "Genre", "Sub-Genre", "Title", "Author", "Publisher", "Added"]

    converter = DocumentConverter(allowed_formats=[InputFormat.XLSX])
    doc = converter.convert(path).document

    assert [text.text for text in doc.texts] == ["Reading List"]
    assert len(doc.tables) == 1

    table = doc.tables[0]
    assert table.prov[0].bbox.t == 1
    assert table.data.num_rows == 3
    assert table.data.num_cols == len(headers)
    assert all(cell.text != "Reading List" for cell in table.data.table_cells)

    header_cells = [
        cell for cell in table.data.table_cells if cell.start_row_offset_idx == 0
    ]
    assert [cell.text for cell in header_cells] == headers
    assert all(cell.column_header for cell in header_cells)

    html = doc.export_to_html()
    assert '<th colspan="2">Reading List</th>' not in html
    assert "<th>#</th>" in html
    assert "<th>Genre</th>" in html


def test_merged_cells_are_indexed_once_and_preserve_semantics(tmp_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    for row in range(1, 11):
        sheet.append([f"row-{row}", None, None, row])
        sheet.merge_cells(f"A{row}:C{row}")
    sheet["D4"].comment = Comment("Synthetic note", "Codex")
    file_path = tmp_path / "merged-cells.xlsx"
    workbook.save(file_path)
    in_doc = InputDocument(
        path_or_stream=file_path,
        format=InputFormat.XLSX,
        filename=file_path.stem,
        backend=MsExcelDocumentBackend,
    )
    backend = MsExcelDocumentBackend(in_doc=in_doc, path_or_stream=file_path)
    loaded_sheet = backend.workbook.active
    tracked_ranges = _TrackingMergedRanges(loaded_sheet.merged_cells.ranges)
    loaded_sheet.merged_cells.ranges = tracked_ranges

    tables, comment_map = backend._find_data_tables(loaded_sheet)

    assert tracked_ranges.iteration_count == 1
    assert len(tables) == 1
    table = tables[0]
    assert (table.anchor, table.num_rows, table.num_cols) == ((0, 0), 10, 4)
    assert len(table.data) == 20
    assert [(cell.row_span, cell.col_span) for cell in table.data if cell.col == 0] == [
        (1, 3)
    ] * 10
    assert comment_map[(3, 3)] == [("Codex", "Synthetic note", None)]


def _rewrite_sheet_xml(
    path: Path, old: str, new: str, sheet_part: str = "xl/worksheets/sheet1.xml"
) -> None:
    """Rewrite a range in a sheet part, as openpyxl cannot save such ranges."""
    with zipfile.ZipFile(path) as source:
        parts = {info.filename: source.read(info) for info in source.infolist()}
    assert old.encode() in parts[sheet_part]
    parts[sheet_part] = parts[sheet_part].replace(old.encode(), new.encode())
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as target:
        for name, data in parts.items():
            target.writestr(name, data)


def _save_pivot_workbook(path: Path, *, with_pivot: bool = True) -> None:
    """Save three sheets: source data, a summary with a chart, and a note.

    With a pivot table, the summary is its output and the chart is a PivotChart.
    """
    workbook = Workbook()
    data = workbook.active
    data.title = "Data"
    rows = [("East", 10), ("West", 20), ("East", 30)]
    for row in [("Region", "Sales"), *rows]:
        data.append(row)
    summary = workbook.create_sheet("Summary")
    for row in [("Row Labels", "Sum of Sales"), ("East", 40), ("West", 20)]:
        summary.append(row)
    workbook.create_sheet("Notes")["A1"] = "A note"

    chart = BarChart()
    chart.add_data(
        Reference(summary, min_col=2, min_row=1, max_row=3), titles_from_data=True
    )
    chart.set_categories(Reference(summary, min_col=1, min_row=2, max_row=3))
    summary.add_chart(chart, "D1")

    if with_pivot:
        chart.pivotSource = PivotSource(name="[pivot.xlsx]Summary!Pivot", fmtId=0)
        cache = CacheDefinition(
            cacheSource=CacheSource(
                type="worksheet",
                worksheetSource=WorksheetSource(ref="A1:B4", sheet="Data"),
            ),
            cacheFields=[
                CacheField(name=name, sharedItems=SharedItems())
                for name in ("Region", "Sales")
            ],
        )
        cache.records = RecordList(
            r=[Record(_fields=[Text(v=text), Number(v=value)]) for text, value in rows]
        )
        pivot = TableDefinition(
            name="Pivot",
            cacheId=1,
            dataCaption="Values",
            location=Location(
                ref="A1:B3", firstHeaderRow=1, firstDataRow=1, firstDataCol=1
            ),
        )
        pivot.cache = cache
        summary.add_pivot(pivot)
    workbook.save(path)


def _drop_member(path: Path, member: str) -> None:
    with zipfile.ZipFile(path) as source:
        parts = {name: source.read(name) for name in source.namelist()}
    del parts[member]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as target:
        for name, data in parts.items():
            target.writestr(name, data)


@pytest.fixture
def opened_members(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the name of each archive member that is opened."""
    names: list[str] = []
    open_member = zipfile.ZipFile.open

    def recording_open(self, name, *args, **kwargs):
        names.append(name.filename if isinstance(name, zipfile.ZipInfo) else name)
        return open_member(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", recording_open)
    return names


@pytest.mark.parametrize("as_stream", [False, True], ids=["path", "stream"])
def test_pivot_caches_are_not_read(
    tmp_path: Path, opened_members: list[str], as_stream: bool
) -> None:
    """The copy of the source data behind a pivot table is never read."""
    path = tmp_path / "pivot.xlsx"
    _save_pivot_workbook(path)
    plain_path = tmp_path / "plain" / "pivot.xlsx"
    plain_path.parent.mkdir()
    _save_pivot_workbook(plain_path, with_pivot=False)

    opened_members.clear()
    source = (
        DocumentStream(name=path.name, stream=BytesIO(path.read_bytes()))
        if as_stream
        else path
    )
    doc = get_converter().convert(source).document

    assert "xl/worksheets/sheet3.xml" in opened_members
    assert [name for name in opened_members if "pivotCache" in name] == []

    # The cells and the PivotChart are the same as without a pivot table.
    plain = get_converter().convert(plain_path).document
    assert [table.data for table in doc.tables] == [
        table.data for table in plain.tables
    ]
    assert doc.export_to_markdown() == plain.export_to_markdown()
    [chart] = doc.pictures
    assert chart.meta is not None and chart.meta.tabular_chart is not None
    assert [cell.text for cell in chart.meta.tabular_chart.chart_data.table_cells] == [
        "",
        "Sum of Sales",
        "East",
        "40",
        "West",
        "20",
    ]


def test_skipped_pivot_caches_do_not_affect_other_openpyxl_users(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workbook that other code loads during a conversion keeps its caches."""
    path = tmp_path / "pivot.xlsx"
    _save_pivot_workbook(path)
    open_member = zipfile.ZipFile.open
    record_counts: list[int] = []

    def open_with_concurrent_load(self, name, *args, **kwargs):
        # The backend opens this part while its reader is in use.
        if name == "xl/worksheets/sheet2.xml" and not record_counts:
            record_counts.append(0)
            [pivot] = load_workbook(path)["Summary"]._pivots
            record_counts[0] = len(pivot.cache.records.r)
        return open_member(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", open_with_concurrent_load)
    backend, _ = _load_backend_sheet(path)

    assert record_counts == [3]
    [pivot] = backend.workbook["Summary"]._pivots
    assert pivot.cache is None


@pytest.mark.parametrize(
    "member",
    [
        "xl/pivotCache/pivotCacheDefinition1.xml",
        "xl/pivotCache/pivotCacheRecords1.xml",
    ],
)
def test_missing_pivot_cache_part_does_not_stop_the_conversion(
    tmp_path: Path, member: str
) -> None:
    path = tmp_path / "pivot.xlsx"
    _save_pivot_workbook(path)
    _drop_member(path, member)

    doc = get_converter().convert(path).document

    assert [table.data.num_rows for table in doc.tables] == [4, 3, 1]
    assert len(doc.pictures) == 1


def test_invalid_pivot_table_is_still_rejected(tmp_path: Path) -> None:
    """Only the caches are skipped: a missing pivot table part is an error."""
    path = tmp_path / "pivot.xlsx"
    _save_pivot_workbook(path)
    _drop_member(path, "xl/pivotTables/pivotTable1.xml")

    with pytest.raises(DocumentLoadError):
        _load_backend_sheet(path)


def test_whole_sheet_merged_range_is_clipped_to_data(tmp_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet["A1"] = "Quarterly report"
    sheet["B3"] = "end"
    sheet.merge_cells("A1:B2")
    file_path = tmp_path / "whole-sheet-merge.xlsx"
    workbook.save(file_path)
    _rewrite_sheet_xml(
        file_path, '<mergeCell ref="A1:B2"/>', '<mergeCell ref="A1:XFD1048576"/>'
    )

    converter = DocumentConverter(allowed_formats=[InputFormat.XLSX])
    tracemalloc.start()
    try:
        doc = converter.convert(file_path).document
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 50 * 1024 * 1024
    assert len(doc.tables) == 1
    table = doc.tables[0].data
    assert (table.num_rows, table.num_cols) == (3, 2)
    [anchor] = [cell for cell in table.table_cells if cell.text == "Quarterly report"]
    assert (anchor.row_span, anchor.col_span) == (3, 2)


def _load_backend_sheet(file_path: Path):
    in_doc = InputDocument(
        path_or_stream=file_path,
        format=InputFormat.XLSX,
        filename=file_path.stem,
        backend=MsExcelDocumentBackend,
    )
    backend = MsExcelDocumentBackend(in_doc=in_doc, path_or_stream=file_path)
    return backend, backend.workbook.active


def test_find_data_tables_does_not_materialize_empty_cells(tmp_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet["A1"] = "first"
    sheet["AD33334"] = "last"  # ~1M-position bounding rectangle
    file_path = tmp_path / "sparse.xlsx"
    workbook.save(file_path)
    backend, loaded_sheet = _load_backend_sheet(file_path)
    cells_before = len(loaded_sheet._cells)

    tracemalloc.start()
    try:
        tables, _ = backend._find_data_tables(loaded_sheet)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(tables) == 2
    found = sorted((t.anchor, [(c.row, c.col, c.text) for c in t.data]) for t in tables)
    assert found == [
        ((0, 0), [(0, 0, "first")]),
        ((29, 33333), [(0, 0, "last")]),
    ]
    assert len(loaded_sheet._cells) == cells_before
    assert peak < 50 * 1024 * 1024


def test_sparse_merged_anchor_and_comment_only_cell_tables(tmp_path: Path) -> None:
    # Coverage test: passes on main too, pins output for merges and comments.
    workbook = Workbook()
    sheet = workbook.active
    sheet["A1"] = "head"
    sheet["B1"] = "x"
    sheet["A2"] = "merged"
    sheet.merge_cells("A2:B2")
    sheet["C2"].comment = Comment("only a note", "Codex")
    sheet["A5000"] = "far"
    sheet["B5000"] = "far2"
    file_path = tmp_path / "sparse-merge-comment.xlsx"
    workbook.save(file_path)
    backend, loaded_sheet = _load_backend_sheet(file_path)

    tables, comment_map = backend._find_data_tables(loaded_sheet)

    found = sorted(
        (
            t.anchor,
            t.num_rows,
            t.num_cols,
            sorted((c.row, c.col, c.text, c.row_span, c.col_span) for c in t.data),
        )
        for t in tables
    )
    assert found == [
        (
            (0, 0),
            2,
            2,
            [(0, 0, "head", 1, 1), (0, 1, "x", 1, 1), (1, 0, "merged", 1, 2)],
        ),
        ((0, 4999), 1, 2, [(0, 0, "far", 1, 1), (0, 1, "far2", 1, 1)]),
    ]
    assert comment_map == {}  # comment-only cell outside any table is dropped


def test_missing_merge_anchor_inside_table_keeps_span(tmp_path: Path) -> None:
    # Coverage test for the contains_at fallback; main recreates the cell instead.
    workbook = Workbook()
    sheet = workbook.active
    sheet["A1"] = "head"
    sheet.merge_cells("A2:B2")
    file_path = tmp_path / "missing-merge-anchor.xlsx"
    workbook.save(file_path)
    backend, loaded_sheet = _load_backend_sheet(file_path)
    del loaded_sheet._cells[(2, 1)]  # force the merged-anchor fallback

    tables, _ = backend._find_data_tables(loaded_sheet)

    assert len(tables) == 1
    table = tables[0]
    assert (table.num_rows, table.num_cols) == (2, 2)
    anchor = next(c for c in table.data if (c.row, c.col) == (1, 0))
    assert anchor.col_span == 2


def test_merged_range_beyond_data_is_clipped(tmp_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["Inventory", None, None])
    sheet.append(["Item", "Count", "Price"])
    sheet.append(["Fruit", 3, 1.5])
    sheet.append([None, 4, 2.5])
    sheet.append(["Total", None, None])
    sheet.merge_cells("A1:C1")
    sheet.merge_cells("A3:A4")
    sheet.merge_cells("A5:B5")
    file_path = tmp_path / "partial-merge.xlsx"
    workbook.save(file_path)
    _rewrite_sheet_xml(
        file_path, '<mergeCell ref="A5:B5"/>', '<mergeCell ref="A5:XFD1000"/>'
    )

    in_doc = InputDocument(
        path_or_stream=file_path,
        format=InputFormat.XLSX,
        filename=file_path.stem,
        backend=MsExcelDocumentBackend,
    )
    backend = MsExcelDocumentBackend(in_doc=in_doc, path_or_stream=file_path)
    loaded_sheet = backend.workbook.active
    assert {str(merged) for merged in loaded_sheet.merged_cells.ranges} == {
        "A1:C1",
        "A3:A4",
        "A5:C5",
    }

    tables, _ = backend._find_data_tables(loaded_sheet)

    assert len(tables) == 1
    table = tables[0]
    assert (table.anchor, table.num_rows, table.num_cols) == ((0, 0), 5, 3)
    spans = {
        cell.text: (cell.row_span, cell.col_span)
        for cell in table.data
        if cell.text in {"Inventory", "Fruit", "Total"}
    }
    assert spans == {"Inventory": (1, 3), "Fruit": (2, 1), "Total": (1, 3)}


def test_hyperlink_range_is_clipped_to_data(tmp_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet["A1"] = "Docs"
    sheet["A1"].hyperlink = "https://example.com/docs"
    sheet["B3"] = "end"
    small = workbook.create_sheet("Small")
    small["A1"] = "Home"
    small["A1"].hyperlink = "https://example.com/"
    small["C3"] = "end"
    file_path = tmp_path / "hyperlink-range.xlsx"
    workbook.save(file_path)
    _rewrite_sheet_xml(file_path, 'ref="A1" r:id', 'ref="A1:J100000" r:id')
    _rewrite_sheet_xml(
        file_path,
        'ref="A1" r:id',
        'ref="A1:B2" r:id',
        sheet_part="xl/worksheets/sheet2.xml",
    )

    in_doc = InputDocument(
        path_or_stream=file_path,
        format=InputFormat.XLSX,
        filename=file_path.stem,
        backend=MsExcelDocumentBackend,
    )
    tracemalloc.start()
    try:
        backend = MsExcelDocumentBackend(in_doc=in_doc, path_or_stream=file_path)
        doc = backend.convert()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 50 * 1024 * 1024
    loaded_sheet = backend.workbook["Sheet"]
    assert loaded_sheet["A1"].hyperlink.target == "https://example.com/docs"
    assert (loaded_sheet.max_row, loaded_sheet.max_column) == (3, 2)
    loaded_small = backend.workbook["Small"]
    linked = {
        cell.coordinate
        for row in loaded_small.iter_rows()
        for cell in row
        if cell.hyperlink is not None
    }
    assert linked == {"A1", "A2", "B1", "B2"}
    [docs_table] = [
        table.data
        for table in doc.tables
        if any(cell.text == "Docs" for cell in table.data.table_cells)
    ]
    assert (docs_table.num_rows, docs_table.num_cols) == (3, 2)


def _number_sheet(rows: int, cols: int) -> Workbook:
    workbook = Workbook()
    sheet = workbook.active
    for row in range(1, rows + 1):
        for col in range(1, cols + 1):
            sheet.cell(row, col, row * col)
    return workbook


def test_row_merged_across_the_sheet_keeps_the_data_width(tmp_path: Path) -> None:
    # The merged range covers all 16,384 columns of the row, but only 30
    # columns hold data. The table used to have one cell for each column.
    workbook = _number_sheet(50, 30)
    sheet = workbook.active
    sheet.merge_cells("A10:XFD10")
    sheet["A10"] = "Section"
    file_path = tmp_path / "merged-row.xlsx"
    workbook.save(file_path)

    doc = DocumentConverter().convert(file_path).document

    [table] = [item.data for item in doc.tables]
    assert (table.num_rows, table.num_cols) == (50, 30)
    [section] = [cell for cell in table.table_cells if cell.text == "Section"]
    assert (section.start_col_offset_idx, section.col_span) == (0, 30)


def test_long_row_next_to_a_narrow_table_is_split(tmp_path: Path) -> None:
    # A hyperlink range sets its target as the value of each empty cell, so
    # the link row holds 10,000 values next to 600 rows of 30 values. One
    # table for the bounding box of these cells would have 6,000,000 cells.
    workbook = _number_sheet(600, 30)
    sheet = workbook.active
    for col in range(1, 31):
        sheet.cell(10, col).value = None
    sheet["A10"].hyperlink = "https://example.com/"
    file_path = tmp_path / "hyperlink-row.xlsx"
    workbook.save(file_path)
    _rewrite_sheet_xml(file_path, 'ref="A10" r:id', 'ref="A10:NTP10" r:id')

    doc = DocumentConverter().convert(file_path).document

    tables = [item.data for item in doc.tables]
    assert sum(table.num_rows * table.num_cols for table in tables) < 100_000
    assert (tables[0].num_cols, tables[-1].num_cols) == (30, 30)
    texts = [cell.text for table in tables for cell in table.table_cells]
    assert sum(1 for text in texts if text) == 599 * 30 + 10_000


def test_split_leading_section_label_helper() -> None:
    backend = object.__new__(MsExcelDocumentBackend)

    no_split_table = ExcelTable(
        anchor=(2, 4),
        num_rows=1,
        num_cols=3,
        data=[
            ExcelCell(row=0, col=0, text="Reading List", row_span=1, col_span=2),
            ExcelCell(row=0, col=2, text="", row_span=1, col_span=1),
        ],
    )
    title_cell, unchanged_table = backend._split_leading_section_label(no_split_table)
    assert title_cell is None
    assert unchanged_table == no_split_table

    not_header_table = ExcelTable(
        anchor=(2, 4),
        num_rows=2,
        num_cols=3,
        data=[
            ExcelCell(row=0, col=0, text="Reading List", row_span=1, col_span=2),
            ExcelCell(row=0, col=1, text="", row_span=1, col_span=1),
            ExcelCell(row=0, col=2, text="", row_span=1, col_span=1),
            ExcelCell(row=1, col=0, text="Only one header", row_span=1, col_span=1),
            ExcelCell(row=1, col=1, text="", row_span=1, col_span=1),
            ExcelCell(row=1, col=2, text="", row_span=1, col_span=1),
        ],
    )
    title_cell, unchanged_table = backend._split_leading_section_label(not_header_table)
    assert title_cell is None
    assert unchanged_table == not_header_table

    split_table = ExcelTable(
        anchor=(2, 4),
        num_rows=3,
        num_cols=4,
        data=[
            ExcelCell(row=0, col=0, text="Reading List", row_span=1, col_span=2),
            ExcelCell(row=0, col=1, text="", row_span=1, col_span=1),
            ExcelCell(row=0, col=2, text="", row_span=1, col_span=1),
            ExcelCell(row=0, col=3, text="", row_span=1, col_span=1),
            ExcelCell(row=1, col=0, text="#", row_span=1, col_span=1),
            ExcelCell(row=1, col=1, text="Genre", row_span=1, col_span=1),
            ExcelCell(row=1, col=2, text="Sub-Genre", row_span=1, col_span=1),
            ExcelCell(row=1, col=3, text="Title", row_span=1, col_span=1),
            ExcelCell(row=2, col=0, text="1", row_span=1, col_span=1),
            ExcelCell(row=2, col=1, text="Fiction", row_span=1, col_span=1),
            ExcelCell(row=2, col=2, text="Mystery", row_span=1, col_span=1),
            ExcelCell(row=2, col=3, text="The Hound", row_span=1, col_span=1),
        ],
    )

    title_cell, split_result = backend._split_leading_section_label(split_table)

    assert title_cell is not None
    assert title_cell.text == "Reading List"
    assert split_result.anchor == (2, 5)
    assert split_result.num_rows == 2
    assert split_result.num_cols == 4
    assert [cell.row for cell in split_result.data] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert [cell.text for cell in split_result.data[:4]] == [
        "#",
        "Genre",
        "Sub-Genre",
        "Title",
    ]


def test_bytesio_stream():
    """Test that Excel files can be loaded from BytesIO streams.

    This test verifies that the BytesIO code path in the backend is working correctly,
    ensuring that data_only=True is applied when loading workbooks from streams.
    """
    # Get a test Excel file
    path = next(item for item in get_excel_paths() if item.stem == "xlsx_01")

    # Load the file into a BytesIO stream
    buf = BytesIO(path.open("rb").read())

    # Create an InputDocument with the BytesIO stream
    in_doc = InputDocument(
        path_or_stream=buf,
        format=InputFormat.XLSX,
        filename=path.stem,
        backend=MsExcelDocumentBackend,
    )

    # Initialize the backend with the BytesIO stream
    backend = MsExcelDocumentBackend(in_doc=in_doc, path_or_stream=buf)

    # Verify the backend is valid
    assert backend.is_valid(), "Backend should be valid when loaded from BytesIO"

    # Verify page count matches expected value
    assert backend.page_count() == 4, "Should detect 4 pages from BytesIO stream"

    # Convert the document
    doc = backend.convert()

    # Verify the document was converted successfully
    assert doc is not None, "Document should be converted from BytesIO stream"
    assert len(doc.pages) == 4, "Document should have 4 pages"

    # Verify page sizes match expected dimensions
    assert doc.pages.get(1).size.as_tuple() == (3.0, 7.0)
    assert doc.pages.get(2).size.as_tuple() == (16.0, 36.0)
    assert doc.pages.get(3).size.as_tuple() == (13.0, 36.0)
    # Sheet4 is hidden (ContentLayer.INVISIBLE) but still has real content
    assert doc.pages.get(4).size.as_tuple() == (1.0, 2.0)


def test_edge_cases_merging() -> None:
    """Test that split tables are correctly merged using the region growing algorithm.

    Verifies:
    - Sheet 1 (missing_header): 1 table (Standard case)
    - Sheet 2 (Attached_left): 1 MERGED table (The critical fix!)
    - Sheet 3 (Diagonal): 2 separate tables (Correctly separated)
    """
    path = next(
        item for item in get_excel_paths() if item.stem == "xlsx_06_edge_cases_"
    )

    if not path.exists():
        pytest.skip(f"Test file {path} not found.")

    converter = DocumentConverter(allowed_formats=[InputFormat.XLSX])
    conv_result = converter.convert(path)
    doc = conv_result.document

    # Organize tables by Page Number (1-based index)
    tables_by_page = {}
    for table in doc.tables:
        p_no = table.prov[0].page_no
        if p_no not in tables_by_page:
            tables_by_page[p_no] = []
        tables_by_page[p_no].append(table)

    # Page 1: Standard table
    assert len(tables_by_page.get(1, [])) == 1, "Page 1 should have 1 table"

    # Page 2: The 'Attached left' case.
    # SUCCESS CONDITION: It is 1 single table.
    # (If the fix failed, this would be 2 tables).
    assert len(tables_by_page.get(2, [])) == 1, (
        f"Page 2 (Attached Left) should be 1 merged table, but found {len(tables_by_page.get(2, []))}"
    )

    # Page 3: Diagonal case.
    # These are physically separated by empty space, so they should remain 2 tables.
    assert len(tables_by_page.get(3, [])) == 2, (
        "Page 3 (Diagonal) should have 2 separate tables"
    )


def test_sparse_table_cells_inside_bbox_are_not_duplicated(tmp_path: Path) -> None:
    """Sparse cells already included in a table bbox must not become extra tables.

    Regression test for #4230. The Note column is disconnected from the rest
    of the table below the header, but those cells are already included in the
    rectangular table that spans A1:C4.
    """
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["ID", "Name", "Note"])
    sheet.append([1, "alpha", None])
    sheet.append([2, None, "foo"])
    sheet.append([3, None, "bar"])

    file_path = tmp_path / "sparse_sheet.xlsx"
    workbook.save(file_path)

    converter = DocumentConverter(allowed_formats=[InputFormat.XLSX])
    doc = converter.convert(file_path).document

    assert len(doc.tables) == 1
    table = doc.tables[0]
    assert (table.data.num_rows, table.data.num_cols) == (4, 3)

    texts = [cell.text for cell in table.data.table_cells]
    assert texts.count("foo") == 1
    assert texts.count("bar") == 1


def test_gap_tolerance_comparison() -> None:
    """Test the effect of gap_tolerance on table detection.

    Target: excel-tests.xlsx (Page 1), 'Power system' table.
    Structure: Col A ("1") | Col B (Empty) | Col C ("Rated system voltage")

    Verifies:
    1. Tolerance 0 (Default): The gap causes a split. The main data table starts at Col C.
    2. Tolerance 1: The gap is bridged. The table merges with Col A, starting at Col A.
    """
    path = next(
        item for item in get_excel_paths() if item.stem == "xlsx_07_gap_tolerance_"
    )
    if not path.exists():
        pytest.skip("Test file not found")

    # --- Helper to get the start column of the "Rated system voltage" table ---
    def get_table_start_col(tolerance: int) -> int:
        options = MsExcelBackendOptions(gap_tolerance=tolerance)
        format_options = {InputFormat.XLSX: ExcelFormatOption(backend_options=options)}

        converter = DocumentConverter(
            allowed_formats=[InputFormat.XLSX], format_options=format_options
        )
        doc = converter.convert(path).document
        print(doc)

        for table in doc.tables:
            # Check for unique text in the main body of the table
            texts = {cell.text for cell in table.data.table_cells}
            if "Rated system voltage" in texts:
                # Return the leftmost column index (0-based)
                return table.prov[0].bbox.l

        pytest.fail(f"Could not find 'Power system' table with tolerance={tolerance}")

    # --- ASSERTION 1: Strict Behavior (gap_tolerance=0) ---
    # The empty Col B should split the table.
    # The text "Rated system voltage" is in Col C (Index 2).
    start_col_strict = get_table_start_col(0)
    assert start_col_strict == 2, (
        f"Default (0) tolerance should split the table. "
        f"Expected start at Col C (2), got {start_col_strict}"
    )

    # --- ASSERTION 2: Merged Behavior (gap_tolerance=1) ---
    # The empty Col B should be ignored.
    # The table should merge left to include "1" in Col A (Index 0).
    start_col_merged = get_table_start_col(1)
    assert start_col_merged == 0, (
        f"Tolerance 1 should merge the table. "
        f"Expected start at Col A (0), got {start_col_merged}"
    )


def test_one_cell_anchor_image():
    """Test that images with OneCellAnchor are positioned correctly.

    OneCellAnchor images (the default when inserting images in Excel) should
    use the anchor cell as the bounding box origin, not default to (0,0,0,0).
    """
    path = next(
        item for item in get_excel_paths() if item.stem == "xlsx_08_one_cell_anchor"
    )

    converter = get_converter()
    conv_result = converter.convert(path)
    doc = conv_result.document

    pictures = list(doc.pictures)
    assert len(pictures) == 1, f"Should have 1 picture, got {len(pictures)}"

    prov = pictures[0].prov[0]
    # Image was placed at cell D2 (col=3, row=1 in 0-based)
    assert prov.bbox.l == 3.0, f"Image left should be 3.0 (col D), got {prov.bbox.l}"
    assert prov.bbox.t == 1.0, f"Image top should be 1.0 (row 2), got {prov.bbox.t}"
    assert prov.bbox.r == 4.0, f"Image right should be 4.0, got {prov.bbox.r}"
    assert prov.bbox.b == 2.0, f"Image bottom should be 2.0, got {prov.bbox.b}"


def test_images_placed_in_cells(documents) -> None:
    """Test that images placed in cells become pictures in rich table cells.

    Excel stores an image placed in a cell ("Place in Cell") as a rich value in
    xl/richData. The cell itself only holds the fallback error value #VALUE!.
    """
    doc = next(doc for path, doc in documents if path.stem == "xlsx_10_place_in_cell")

    table = doc.tables[0]
    cells = {
        (cell.start_row_offset_idx, cell.start_col_offset_idx): cell
        for cell in table.data.table_cells
    }
    for row, alt_text in ((1, "A red square"), (2, "A green square")):
        cell = cells[(row, 1)]
        assert isinstance(cell, RichTableCell)
        assert cell.text == ""
        picture = cell.ref.resolve(doc)
        assert isinstance(picture, PictureItem)
        assert picture.parent is not None
        assert picture.parent.cref == table.self_ref
        assert picture.image is not None
        assert picture.meta is not None
        assert picture.meta.description is not None
        assert picture.meta.description.text == alt_text

    # An error value without an image is cell content and keeps its text.
    assert not isinstance(cells[(1, 3)], RichTableCell)
    assert cells[(1, 3)].text == "#N/A"


def _image_cells(doc: DoclingDocument) -> dict[str, TableCell]:
    """Return the "logo" cell of the first table, by the "name" of its row."""
    return {row[0].text: row[1] for row in doc.tables[0].data.grid[1:]}


def _cell_picture(doc: DoclingDocument, cell: TableCell) -> PictureItem:
    """Return the picture of an image cell."""
    assert isinstance(cell, RichTableCell)
    picture = cell.ref.resolve(doc)
    assert isinstance(picture, PictureItem)
    return picture


def _assert_image_cell(
    doc: DoclingDocument,
    cell: TableCell,
    color: tuple[int, int, int],
    alt_text: str | None,
) -> None:
    """Assert that a cell holds a picture of one color with the alternative text."""
    picture = _cell_picture(doc, cell)
    image = picture.get_image(doc)
    assert image is not None
    assert image.convert("RGB").getpixel((0, 0)) == color
    if alt_text is None:
        assert picture.meta is None
    else:
        assert picture.meta is not None
        assert picture.meta.description is not None
        assert picture.meta.description.text == alt_text


def test_images_from_the_image_function(documents) -> None:
    """Test that images from the IMAGE() function become pictures in table cells.

    Excel stores such an image with the _webimage structure, and the workbook has
    no richValueRel part. An IMAGE() cell without a stored image keeps its text.
    """
    doc = next(doc for path, doc in documents if path.stem == "xlsx_11_image_function")

    cells = _image_cells(doc)
    _assert_image_cell(doc, cells["red"], (255, 0, 0), "A red square")
    _assert_image_cell(doc, cells["green"], (0, 128, 0), None)
    assert not isinstance(cells["lost"], RichTableCell)
    assert cells["lost"].text == "#VALUE!"
    assert len(doc.pictures) == 2


def test_image_function_next_to_an_image_placed_in_a_cell(documents) -> None:
    """Test that both kinds of images in cells are read from one workbook."""
    doc = next(
        doc
        for path, doc in documents
        if path.stem == "xlsx_12_image_function_and_place_in_cell"
    )

    cells = _image_cells(doc)
    _assert_image_cell(doc, cells["placed"], (255, 255, 0), "A yellow square")
    _assert_image_cell(doc, cells["function"], (0, 0, 255), "A blue square")


def _convert_with_replaced_member(
    tmp_path: Path, member: str, data: bytes
) -> DoclingDocument:
    """Convert the workbook with both kinds of images, with one member replaced."""
    source = next(
        item
        for item in get_excel_paths()
        if item.stem == "xlsx_12_image_function_and_place_in_cell"
    )
    file_path = tmp_path / source.name
    with zipfile.ZipFile(source) as src, zipfile.ZipFile(file_path, "w") as dst:
        for info in src.infolist():
            dst.writestr(
                info, data if info.filename == member else src.read(info.filename)
            )
    return get_converter().convert(file_path).document


def test_oversized_image_keeps_the_other_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that an image over the size limit of Pillow loses only its own data."""
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    oversized = BytesIO()
    Image.new("RGB", (64, 64), "blue").save(oversized, format="PNG")
    doc = _convert_with_replaced_member(
        tmp_path, "xl/media/image2.png", oversized.getvalue()
    )

    cells = _image_cells(doc)
    _assert_image_cell(doc, cells["placed"], (255, 255, 0), "A yellow square")
    assert _cell_picture(doc, cells["function"]).image is None


def test_truncated_image_keeps_the_other_images(tmp_path: Path) -> None:
    """Test that an image that fails while it decodes loses only its own data."""
    image = BytesIO()
    Image.new("RGB", (64, 64), "blue").save(image, format="PNG")
    png = image.getvalue()
    doc = _convert_with_replaced_member(
        tmp_path, "xl/media/image2.png", png[: len(png) // 2]
    )

    cells = _image_cells(doc)
    _assert_image_cell(doc, cells["placed"], (255, 255, 0), "A yellow square")
    assert _cell_picture(doc, cells["function"]).image is None


def test_image_placed_in_a_singleton_cell() -> None:
    """Test that a lone image cell becomes a picture with treat_singleton_as_text."""
    path = next(
        item for item in get_excel_paths() if item.stem == "xlsx_10_place_in_cell"
    )
    options = MsExcelBackendOptions(treat_singleton_as_text=True)
    format_options = {InputFormat.XLSX: ExcelFormatOption(backend_options=options)}
    converter = DocumentConverter(
        allowed_formats=[InputFormat.XLSX], format_options=format_options
    )
    doc = converter.convert(path).document

    # The "Logo" sheet (page 2) holds only one image cell.
    assert not [table for table in doc.tables if table.prov[0].page_no == 2]
    assert not [text for text in doc.texts if text.prov[0].page_no == 2]
    pictures = [picture for picture in doc.pictures if picture.prov[0].page_no == 2]
    assert len(pictures) == 1
    assert pictures[0].image is not None


def test_image_cell_next_to_a_section_label(tmp_path: Path) -> None:
    """Test that an image cell keeps a merged label in its table."""
    xlsxwriter = pytest.importorskip("xlsxwriter")

    image_path = tmp_path / "icon.png"
    Image.new("RGB", (16, 16), "red").save(image_path)
    file_path = tmp_path / "section_image.xlsx"
    workbook = xlsxwriter.Workbook(str(file_path))
    sheet = workbook.add_worksheet()
    sheet.merge_range("A1:B1", "Fruit list")
    sheet.embed_image("C1", str(image_path), {"description": "Section icon"})
    sheet.write_row("A2", ["name", "qty", "note"])
    sheet.write_row("A3", ["apple", 1, "x"])
    sheet.write_row("A4", ["pear", 2, "y"])
    workbook.close()

    doc = DocumentConverter().convert(file_path).document

    # The image is content in the first row, so the label is not split off.
    assert not doc.texts
    [table] = doc.tables
    assert (table.data.num_rows, table.data.num_cols) == (4, 3)
    [picture] = doc.pictures
    cell = table.data.grid[0][2]
    assert isinstance(cell, RichTableCell)
    assert cell.ref.cref == picture.self_ref
    assert picture.parent is not None
    assert picture.parent.cref == table.self_ref


def test_find_data_tables_handles_a_filled_last_excel_row(tmp_path):
    workbook = Workbook()
    sheet = workbook.active
    sheet["A1048576"] = "last row"
    file_path = tmp_path / "test.xlsx"
    workbook.save(file_path)

    in_doc = InputDocument(
        path_or_stream=file_path,
        format=InputFormat.XLSX,
        filename=file_path.stem,
        backend=MsExcelDocumentBackend,
    )
    backend = MsExcelDocumentBackend(in_doc=in_doc, path_or_stream=file_path)
    doc: DoclingDocument = backend.convert()

    tables = doc.tables
    assert len(tables) == 1

    table = tables[0]
    print(table)
    assert table.prov[0].bbox.t == 1048575
    assert table.data.num_rows == 1
    assert table.data.num_cols == 1
    assert len(table.data.table_cells) == 1
    assert table.data.table_cells[0].text == "last row"


def test_format_excel_value_matches_excel_display() -> None:
    """Currency, percent, and mmm-yy formats keep the text Excel shows."""
    assert _format_excel_value(12.5, '"$"#,##0.00') == "$12.50"
    assert _format_excel_value(0.1, "0%") == "10%"
    assert _format_excel_value(datetime(2025, 2, 1), "mmm-yy") == "Feb-25"
    assert (
        _format_excel_value(
            datetime(2024, 1, 2, 0, 0),
            "yyyy\\-mm\\-dd\\ hh:mm:ss",
        )
        == "2024-01-02 00:00:00"
    )
    assert _format_excel_value(12.5, "General") == "12.5"
    assert _format_excel_value(1, "\\1\\.0#") == "1"


@pytest.mark.parametrize(
    "value,number_format,expected",
    [
        (datetime(2025, 2, 1), "mm-dd-yy", "2025-02-01"),
        (datetime(2025, 2, 1, 13, 30), "m/d/yy h:mm", "2025-02-01 13:30:00"),
        (time(0, 7, 45), "mm:ss", "07:45"),
        (time(13, 30), "h:mm AM/PM", "1:30 PM"),
        (time(13, 30), "h:mm am/pm", "1:30 pm"),
        (time(0, 7), "hh:mm am/pm", "12:07 am"),
        (time(0, 7), "hh:mm AM/PM", "12:07 AM"),
        (time(13, 30), "h:mm", "13:30"),
        (time(12, 0, 59, 600_000), "h:mm", "12:01"),
        (time(11, 59, 59, 600_000), "h:mm:ss AM/PM", "12:00:00 PM"),
        (time(23, 59, 59, 600_000), "hh:mm:ss", "00:00:00"),
        (
            datetime(2024, 12, 31, 23, 59, 59, 600_000),
            "yyyy-mm-dd hh:mm:ss",
            "2025-01-01 00:00:00",
        ),
        (datetime(2024, 12, 31, 23, 59, 59, 600_000), "yyyy-mm-dd", "2025-01-01"),
        (datetime(2025, 2, 1), "d-mmm-yy", "1-Feb-25"),
        (datetime(2025, 2, 1), "mmmmm", "F"),
        (datetime(2025, 3, 1), "mmmmm d", "M 1"),
        (datetime(2025, 2, 1), '"mmmmm "mmmmm', "mmmmm F"),
        (time(13, 30), "mmmmm", "13:30:00"),
        (datetime(2025, 2, 1), '"Due "mmm d', "Due Feb 1"),
        (datetime(2025, 2, 1), '"Due; "mmm d', "Due; Feb 1"),
        (datetime(2025, 2, 1), "yyyy-mm-dd", "2025-02-01"),
        (12.5, "[$$-409]#,##0.00", "$12.50"),
        (-5, '"$"#,##0.00_);\\("$"#,##0.00\\)', "($5.00)"),
        (-5, '"$"#,##0.00;[Red]"$"-#,##0.00', "$-5.00"),
        (-5, '"$"#,##0.00', "-$5.00"),
        (0.125, "0%", "13%"),
        (-0.125, "0%", "-13%"),
        (-0.004, '"$"0.00', "$0.00"),
        (0.0125, "0.00%", "1.25%"),
        (12.5, '"$"#,##0', "$13"),
        (-12.5, '"$"#,##0', "-$13"),
        (1234.565, '"$"#,##0.00', "$1,234.57"),
        (0, '"$"0;("$"0);"-"', "-"),
        (0, '"$"0;("$"0);', ""),
        # Keep quoted and escaped question marks in zero sections.
        (0, '0;[Red]-0;"Pending?"', "Pending?"),
        (0, r"0;-0;\?", "?"),
        (0, r"0;-0;\ ", ""),
        (12.5, '0.00"$"', "12.50$"),
        # Currencies other than $: quoted symbols and [$<symbol>-<locale>] tags.
        (1234.5, '"€"#,##0.00', "€1,234.50"),
        (1234.5, '"£"#,##0.00', "£1,234.50"),
        (-1234.5, '"£"#,##0.00', "-£1,234.50"),
        (1234.5, '#,##0.00 "€"', "1,234.50 €"),
        (1234.5, "[$€-407] #,##0.00", "€ 1,234.50"),
        (1234.5, "#,##0.00 [$€-407]", "1,234.50 €"),
        (1234.5, "[$₹-4009] #,##0.00", "₹ 1,234.50"),
        (1234.5, "[$¥-411]#,##0", "¥1,235"),
        # Accounting formats: the * fill becomes one space, _x padding is
        # dropped, and the zero section is its literal text.
        (
            1234.5,
            '_("$"* #,##0.00_);_("$"* \\(#,##0.00\\);_("$"* "-"??_);_(@_)',
            "$ 1,234.50",
        ),
        (
            -1234.5,
            '_("$"* #,##0.00_);_("$"* \\(#,##0.00\\);_("$"* "-"??_);_(@_)',
            "$ (1,234.50)",
        ),
        (0, '_("$"* #,##0.00_);_("$"* \\(#,##0.00\\);_("$"* "-"??_);_(@_)', "$ -"),
        (1234.5, '_("$"* #,##0_);_("$"* \\(#,##0\\);_("$"* "-"_);_(@_)', "$ 1,235"),
        (
            1234.5,
            '_-[$€-407]* #,##0.00_-;-[$€-407]* #,##0.00_-;_-[$€-407]* "-"??_-;_-@_-',
            "€ 1,234.50",
        ),
        (
            -1234.5,
            '_-[$€-407]* #,##0.00_-;-[$€-407]* #,##0.00_-;_-[$€-407]* "-"??_-;_-@_-',
            "-€ 1,234.50",
        ),
        # openpyxl reports built-in 44 without its section separators.
        (
            1234.5,
            '_("$"* #,##0.00_)_("$"* \\(#,##0.00\\)_("$"* "-"??_)_(@_)',
            "$ 1,234.50",
        ),
        (
            -1234.5,
            '_("$"* #,##0.00_)_("$"* \\(#,##0.00\\)_("$"* "-"??_)_(@_)',
            "$ (1,234.50)",
        ),
        # Text beside the number: currency codes, currency signs with letters, units.
        (5000, r"[$AED]\ #,##0.00", "AED 5,000.00"),
        (-5000, r"[$AED]\ #,##0.00", "-AED 5,000.00"),
        (-5000, r"[$AED]\ #,##0.00_);\([$AED]\ #,##0.00\)", "(AED 5,000.00)"),
        (
            1234.5,
            r'_-"R$"\ * #,##0.00_-;\-"R$"\ * #,##0.00_-;_-"R$"\ * "-"??_-;_-@_-',
            "R$ 1,234.50",
        ),
        (1234.5, r'#,##0.00\ "zł"', "1,234.50 zł"),
        (1234.5, r"#,##0.00\ [$kr.-406]", "1,234.50 kr."),
        (1234.5, '"Rs."#,##0.00', "Rs.1,234.50"),
        (5000, '"$"#,##0.00" USD"', "$5,000.00 USD"),
        (250, '0" mg"', "250 mg"),
        (12.5, r"0.0\x", "12.5x"),
        (100, '0" m2"', "100 m2"),
        (5, '"<"0', "<5"),
        (1.5, r'"kg"\ 0.00\ ', "kg 1.50"),
        (-3, '0" left";0" over"', "3 over"),
        (1.5, '+0.0" pts";-0.0" pts"', "+1.5 pts"),
        (-0.4, '0" kg"', "0 kg"),
        # Only a percent sign that is not a literal scales the value.
        (0.045, '0.0%" p.a."', "4.5% p.a."),
        (4.5, '0.0"%"', "4.5%"),
        # Unsupported formats retain the value instead of dropping format semantics.
        # Excel shows ##### for a negative duration in the 1900 date system.
        (-timedelta(hours=1), "[h]:mm:ss", "-1 day, 23:00:00"),
        (timedelta(seconds=5, milliseconds=250), "[mm]:ss.00", "0:00:05.250000"),
        (time(12, 0, 59, 600_000), "h:mm:ss.0", "12:00:59.600000"),
        (datetime.max, "yyyy-mm-dd hh:mm:ss", "9999-12-31 23:59:59.999999"),
        (datetime(2025, 2, 1), "[$-409]mmmm d, yyyy", "2025-02-01 00:00:00"),
        (0.125, "[>=1]0%;0.0%", "0.125"),
        (12.5, '"$"0.##', "12.5"),
        (12.5, '"$0"0.00', "12.5"),
        (12.5, '0.0"0 kg"', "12.5"),
        (12.5, '"AED" 0.0#', "12.5"),
        # Only the color, which is not in the text, marks the value as negative.
        (-5000, "[$AED] #,##0.00;[Red][$AED] #,##0.00", "-5000"),
        # Longer than Office accepts.
        (12.5, '"' + "k" * 255 + '"0', "12.5"),
        (12.5, '"' + "k" * 255 + '"', "12.5"),
        (12.5, '"$"0.0?', "12.5"),
        (12.5, '"$"€0.00', "12.5"),
        # Accounting without a currency sign or percent (built-in 43) stays raw.
        (1234.5, '_(* #,##0.00_);_(* \\(#,##0.00\\);_(* "-"??_);_(@_)', "1234.5"),
    ],
)
def test_excel_number_format_tokens_and_sections(
    value, number_format, expected
) -> None:
    assert _format_excel_value(value, number_format) == expected


@pytest.mark.parametrize(
    ("value", "number_format", "expected"),
    [
        # The bracketed unit is the whole duration, so hours do not roll over.
        (timedelta(hours=26, minutes=30), "[h]:mm:ss", "26:30:00"),
        (timedelta(hours=26, minutes=30), "[hh]:mm:ss", "26:30:00"),
        (timedelta(hours=1, minutes=5), "[hh]:mm", "01:05"),
        (timedelta(hours=250), "[h]", "250"),
        # Without seconds in the format, they are not shown.
        (timedelta(minutes=90, seconds=40), "[h]:mm", "1:30"),
        (timedelta(minutes=90), "[h]:m", "1:30"),
        (timedelta(minutes=2, seconds=5), "[mm]:ss", "02:05"),
        (timedelta(minutes=2, seconds=5), "[m]:s", "2:5"),
        (timedelta(hours=1, minutes=1, seconds=1), "[ss]", "3661"),
        (timedelta(0), "[h]:mm:ss", "0:00:00"),
        # Rounded to whole seconds before the units are split.
        (timedelta(minutes=59, seconds=59, milliseconds=500), "[h]:mm:ss", "1:00:00"),
        (timedelta(seconds=59, milliseconds=499), "[m]:ss", "0:59"),
        # Quoted and escaped literals are kept.
        (timedelta(hours=26, minutes=30), '[h]" h "mm" min"', "26 h 30 min"),
        (timedelta(hours=26, minutes=30), "[h]\\hmm", "26h30"),
        # Anything else keeps str(value).
        (timedelta(hours=1), "[h]:ss", "1:00:00"),
        (timedelta(hours=1), "mm:[h]", "1:00:00"),
        (timedelta(hours=1), "[h]:mm;@", "1:00:00"),
        (timedelta(hours=1), "[Red][h]:mm", "1:00:00"),
    ],
)
def test_excel_elapsed_time_formats(
    value: timedelta, number_format: str, expected: str
) -> None:
    assert _format_excel_value(value, number_format) == expected


def test_xlsx_number_formats_survive_document_conversion(tmp_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    rows = [
        ("Date", datetime(2025, 2, 1), "mm-dd-yy", "2025-02-01"),
        ("Minutes", time(0, 7, 45), "mm:ss", "07:45"),
        ("Clock round down", 43_259.4 / 86_400, "h:mm:ss", "12:00:59"),
        ("Clock minute carry", 43_259.6 / 86_400, "h:mm:ss", "12:01:00"),
        ("Elapsed minute carry", 43_259.6 / 86_400, "[h]:mm:ss", "12:01:00"),
        ("Afternoon", time(13, 30), "h:mm AM/PM", "1:30 PM"),
        ("Lowercase afternoon", time(13, 30), "h:mm am/pm", "1:30 pm"),
        ("Month initial", datetime(2025, 2, 1), "mmmmm", "F"),
        ("Due", datetime(2025, 2, 1), '"Due "mmm d', "Due Feb 1"),
        ("Negative", -5, '"$"#,##0.00_);\\("$"#,##0.00\\)', "($5.00)"),
        ("Percent", 0.125, "0%", "13%"),
        ("Currency", 12.5, "[$$-409]#,##0", "$13"),
        ("Euro", 1234.5, "[$€-407] #,##0.00", "€ 1,234.50"),
        ("Rupee", 1234.5, "[$₹-4009] #,##0.00", "₹ 1,234.50"),
        ("Accounting", -1234.5, BUILTIN_FORMATS[44], "$ (1,234.50)"),
        ("Dirham", 5000, "[$AED] #,##0.00", "AED 5,000.00"),
        ("Dollar", 5000, "[$USD] #,##0.00", "USD 5,000.00"),
        ("Dose", 250, '0" mg"', "250 mg"),
        ("Duration", timedelta(hours=26, minutes=7), "[h]:mm:ss", "26:07:00"),
        ("Minutes total", timedelta(minutes=2, seconds=5), "[mm]:ss", "02:05"),
    ]
    sheet.append(["Format", "Value"])
    for row_index, (label, value, number_format, _) in enumerate(rows, start=2):
        sheet.cell(row_index, 1, label)
        sheet.cell(row_index, 2, value).number_format = number_format
    path = tmp_path / "number_format_tokens.xlsx"
    workbook.save(path)

    document = get_converter().convert(path).document
    table = document.tables[0].data
    assert [
        (cell.start_row_offset_idx, cell.text)
        for cell in table.table_cells
        if cell.start_col_offset_idx == 1
    ] == [
        (0, "Value"),
        *[(index, expected) for index, (_, _, _, expected) in enumerate(rows, start=1)],
    ]


def test_xlsx_keeps_excel_number_formats(tmp_path: Path) -> None:
    """Table cell text uses the stored number format, not str(value)."""
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Order"
    sheet["A1"] = "Item"
    sheet["B1"] = "Qty"
    sheet["C1"] = "Price"
    sheet["D1"] = "Line total"
    sheet["A2"] = "Orange juice"
    sheet["B2"] = 10
    sheet["C2"] = 12.5
    sheet["C2"].number_format = '"$"#,##0.00'
    sheet["D2"] = 125
    sheet["D2"].number_format = '"$"#,##0.00'
    sheet["C4"] = "Discount"
    sheet["D4"] = 0.1
    sheet["D4"].number_format = "0%"
    sheet["C5"] = "Order month"
    sheet["D5"] = datetime(2025, 2, 1)
    sheet["D5"].number_format = "mmm-yy"
    file_path = tmp_path / "number_formats.xlsx"
    workbook.save(file_path)

    converter = get_converter()
    doc = converter.convert(file_path).document
    cells = {cell.text for table in doc.tables for cell in table.data.table_cells}

    assert "$12.50" in cells
    assert "$125.00" in cells
    assert "10%" in cells
    assert "Feb-25" in cells
    assert "12.5" not in cells
    assert "0.1" not in cells
    assert "2025-02-01 00:00:00" not in cells


def test_emf_images_in_xlsx(libreoffice_available):
    """Test that EMF images embedded in XLSX files are extracted via LibreOffice.

    The test file xlsx_emf.xlsx contains three sheets:
      - 'Raster in emf'  - a raster image stored as EMF (openpyxl drops these)
      - 'Vector in emf'  - a vector image stored as EMF (openpyxl drops these)
      - 'Raster in webp' - a regular PNG image (openpyxl handles these normally)

    On every sheet the image sits above a small table (image at rows 1-10,
    table at rows 11-13), so the picture must appear before the table in the
    exported document.

    Requires LibreOffice for the EMF sheets; skipped when it is not installed.
    """
    if not libreoffice_available:
        pytest.skip("LibreOffice is not installed — EMF conversion cannot be tested")

    path = next(item for item in get_excel_paths() if item.stem == "xlsx_emf")

    converter = get_converter()
    conv_result = converter.convert(path)
    doc = conv_result.document

    # Three sheets → three pages, each with one picture and one table
    assert doc.num_pages() == 3

    pictures = list(doc.pictures)
    tables = list(doc.tables)
    assert len(pictures) == 3, (
        f"Expected 3 pictures (one per sheet), got {len(pictures)}"
    )
    assert len(tables) == 3, f"Expected 3 tables (one per sheet), got {len(tables)}"

    # All pictures must carry image data (i.e. not be empty placeholders)
    for pic in pictures:
        assert pic.image is not None, (
            f"Picture on page {pic.prov[0].page_no} has no image data"
        )

    # On every page the picture must come before the table in document order
    items_by_page: dict[int, list] = {}
    for item, _ in doc.iterate_items(traverse_pictures=True):
        if not item.prov:
            continue
        page_no = item.prov[0].page_no
        items_by_page.setdefault(page_no, []).append(item)

    for page_no, items in items_by_page.items():
        pic_indices = [i for i, it in enumerate(items) if isinstance(it, PictureItem)]
        tbl_indices = [i for i, it in enumerate(items) if isinstance(it, TableItem)]
        assert pic_indices and tbl_indices, f"Page {page_no} missing picture or table"
        assert max(pic_indices) < min(tbl_indices), (
            f"Page {page_no}: picture (idx {pic_indices}) should come before "
            f"table (idx {tbl_indices}) in document order"
        )


def test_chart_caption_is_parented_to_its_sheet(documents) -> None:
    """A chart caption belongs to the sheet holding the chart, not the body root.

    ``add_picture`` only records the caption in the picture's ``captions``
    list; it does not reparent it. Adding the caption without an explicit
    parent therefore left it as a child of ``body``, so it surfaced outside its
    sheet group and carried no provenance.
    """
    doc = next(item for path, item in documents if path.stem == "xlsx_03_chartsheet")

    picture = doc.pictures[0]
    sheet = picture.parent.resolve(doc)
    caption = picture.captions[0].resolve(doc)

    assert caption.parent.cref == sheet.self_ref, (
        f"caption is parented to {caption.parent.cref}, expected {sheet.self_ref}"
    )
    assert caption.self_ref in [child.cref for child in sheet.children]
    assert caption.self_ref not in [child.cref for child in doc.body.children]

    assert len(caption.prov) == 1
    assert caption.prov[0].charspan == (0, len(caption.text))
