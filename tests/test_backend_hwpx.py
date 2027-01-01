# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for the native HWPX (Hangul Word Processor XML / OWPML) backend."""

import io
import zipfile
from pathlib import Path

import pytest
from docling_core.types.doc import DocItemLabel, DoclingDocument, RichTableCell
from lxml import etree, html
from PIL import Image

from docling.backend import hwpx_backend
from docling.backend.utils.archive_limits import ArchiveLimits
from docling.datamodel.base_models import (
    ConversionStatus,
    DocumentStream,
    InputFormat,
)
from docling.datamodel.document import InputDocument, _DocumentConversionInput
from docling.document_converter import DocumentConverter
from docling.exceptions import DocumentLoadError

from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import verify_document, verify_export

GENERATE = GEN_TEST_DATA
pytestmark = pytest.mark.cross_platform

DATA_DIR = Path("./tests/data/hwpx")


def get_converter() -> DocumentConverter:
    return DocumentConverter(allowed_formats=[InputFormat.HWPX])


def _convert(name: str) -> DoclingDocument:
    return get_converter().convert(DATA_DIR / name).document


def _hwpx(content: str, *, picture: Image.Image | None = None) -> DocumentStream:
    """Build a one-paragraph document with the given OWPML run content."""
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as zf:
        zf.writestr("mimetype", "application/hwp+zip")
        zf.writestr(
            "Contents/section0.xml",
            '<section xmlns:hp="http://www.hancom.co.kr/hwpml/2011/paragraph" '
            'xmlns:hc="http://www.hancom.co.kr/hwpml/2011/core">'
            f"<hp:p><hp:run>{content}</hp:run></hp:p></section>",
        )
        if picture is not None:
            zf.writestr(
                "Contents/content.hpf",
                '<manifest><item id="img" href="BinData/img.png"/></manifest>',
            )
            data = io.BytesIO()
            picture.save(data, "PNG")
            zf.writestr("BinData/img.png", data.getvalue())
    stream.seek(0)
    return DocumentStream(name="sample.hwpx", stream=stream)


def _table(content: str, *, caption: str = "") -> str:
    return (
        f'<hp:tbl rowCnt="1" colCnt="1">{caption}<hp:tr><hp:tc header="1">'
        f"<hp:subList><hp:p><hp:run>{content}</hp:run></hp:p></hp:subList>"
        '<hp:cellAddr rowAddr="0" colAddr="0"/></hp:tc></hp:tr></hp:tbl>'
    )


# --- End-to-end groundtruth regression --------------------------------------


def test_e2e_hwpx_conversions():
    hwpx_paths = sorted(DATA_DIR.glob("*.hwpx"))
    assert hwpx_paths, "no HWPX fixtures found"
    converter = get_converter()

    for hwpx_path in hwpx_paths:
        gt_path = DATA_DIR / "groundtruth" / hwpx_path.name

        doc = converter.convert(hwpx_path).document

        pred_md = doc.export_to_markdown(compact_tables=True)
        assert verify_export(pred_md, str(gt_path) + ".md", GENERATE), "export to md"

        pred_itxt = doc._export_to_indented_text(max_text_len=70, explicit_tables=False)
        assert verify_export(pred_itxt, str(gt_path) + ".itxt", GENERATE), (
            "export to indented-text"
        )

        assert verify_document(doc, str(gt_path) + ".json", GENERATE), "export to json"


# --- Format detection --------------------------------------------------------


def test_hwpx_format_detection_by_extension():
    dci = _DocumentConversionInput(path_or_stream_iterator=[])
    assert dci._guess_format(DATA_DIR / "para-001.hwpx") == InputFormat.HWPX


def test_hwpx_format_detection_by_content_without_extension():
    """An HWPX renamed without an extension is still recognised by its
    ``application/hwp+zip`` mimetype entry."""
    data = (DATA_DIR / "para-001.hwpx").read_bytes()
    dci = _DocumentConversionInput(path_or_stream_iterator=[])
    stream = DocumentStream(name="mysteryfile", stream=io.BytesIO(data))
    assert dci._guess_format(stream) == InputFormat.HWPX


def test_generic_zip_is_not_detected_as_hwpx():
    """A plain ZIP without the HWPX marker must not be mistaken for HWPX."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("hello.txt", "hi")
    dci = _DocumentConversionInput(path_or_stream_iterator=[])
    stream = DocumentStream(name="archive", stream=io.BytesIO(buf.getvalue()))
    assert dci._guess_format(stream) != InputFormat.HWPX


# --- Structural mapping ------------------------------------------------------


def test_paragraphs_preserve_run_text():
    doc = _convert("para-001.hwpx")
    body = " ".join(t.text for t in doc.texts)
    # Merged run text keeps both Hangul and the inline Hanja of the source run.
    assert "오호라" in body
    assert "乾坤" in body


def test_inline_controls_separate_words_without_splitting_runs():
    content = (
        "<hp:t>성명<hp:tab/>홍길동<hp:lineBreak/>연</hp:t></hp:run>"
        "<hp:run><hp:t>락처<hp:nbSpace/>서울<hp:fwSpace/>시청</hp:t>"
    )
    doc = get_converter().convert(_hwpx(content)).document
    assert doc.texts[0].text == "성명\t홍길동\n연락처 서울 시청"


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ('<hp:deleteBegin Id="7"/>1,200<hp:deleteEnd Id="7"/>1,450', "1,450"),
        (
            '<hp:deleteBegin Id="7"/>1,<hp:tab/></hp:t></hp:run>'
            '<hp:run><hp:t>200<hp:deleteEnd Id="7"/>1,450',
            "1,450",
        ),
        ('<hp:deleteBegin Id="7"/>1,200<hp:deleteEnd Id="8"/>원', "1,200원"),
    ],
)
def test_only_matched_deletions_are_removed(change: str, expected: str):
    doc = get_converter().convert(_hwpx(f"<hp:t>예산 {change} 확정</hp:t>")).document
    assert doc.texts[0].text == f"예산 {expected} 확정"


def test_unpaired_deletion_does_not_cross_paragraphs():
    content = (
        '<hp:t>공개<hp:deleteBegin Id="3"/> 자료</hp:t></hp:run></hp:p>'
        '<hp:p><hp:run><hp:t>안내<hp:deleteEnd Id="3"/>문</hp:t>'
    )
    doc = get_converter().convert(_hwpx(content)).document
    assert [t.text for t in doc.texts] == ["공개 자료", "안내문"]


def test_ruby_base_and_composed_characters_survive():
    content = (
        "<hp:dutmal><hp:mainText>법률</hp:mainText><hp:subText>法律</hp:subText>"
        '</hp:dutmal><hp:t> 제</hp:t><hp:compose composeText="⑫"/><hp:t>조</hp:t>'
    )
    doc = get_converter().convert(_hwpx(content)).document
    assert doc.texts[0].text == "법률 제⑫조"


def test_table_and_picture_own_their_numbered_captions():
    caption = (
        "<hp:caption><hp:subList><hp:p><hp:run><hp:t>{label} </hp:t>"
        '<hp:ctrl><hp:autoNum numType="{kind}" num="{number}">'
        '<hp:autoNumFormat type="DIGIT" suffixChar="."/></hp:autoNum></hp:ctrl>'
        "<hp:t> 현황</hp:t></hp:run></hp:p></hp:subList></hp:caption>"
    )
    table = _table(
        "<hp:t>항목</hp:t>", caption=caption.format(label="표", kind="TABLE", number=3)
    )
    picture = caption.format(label="그림", kind="PICTURE", number=5)
    doc = get_converter().convert(_hwpx(table + f"<hp:pic>{picture}</hp:pic>")).document
    assert doc.tables[0].caption_text(doc) == "표 3. 현황"
    assert doc.pictures[0].caption_text(doc) == "그림 5. 현황"
    markdown = doc.export_to_markdown()
    assert markdown.count("표 3. 현황") == markdown.count("그림 5. 현황") == 1


def test_nested_table_and_note_belong_to_the_cell():
    note = (
        "<hp:ctrl><hp:footNote><hp:subList><hp:p><hp:run><hp:t>비고</hp:t>"
        "</hp:run></hp:p></hp:subList></hp:footNote></hp:ctrl>"
    )
    inner = _table("<hp:t>개발팀</hp:t>")
    outer = _table(f"<hp:t>일정</hp:t>{inner}{note}")
    doc = get_converter().convert(_hwpx(outer)).document
    assert len(doc.tables) == 2
    cell = doc.tables[0].data.table_cells[0]
    assert isinstance(cell, RichTableCell)
    assert cell.text == "일정"
    group = cell.ref.resolve(doc)
    assert group.parent == doc.tables[0].get_ref()
    assert doc.tables[1].parent == group.get_ref()
    assert doc.tables[1].data.grid[0][0].text == "개발팀"
    assert any(t.text == "비고" and t.parent == group.get_ref() for t in doc.texts)
    assert doc.export_to_markdown().count("개발팀") == 1
    tree = html.fromstring(doc.export_to_html())
    assert len(tree.xpath("//table//table")) == 1


def test_grouped_pictures_keep_image_and_placeholder():
    content = (
        "<hp:t>앞</hp:t><hp:container><hp:container>"
        '<hp:pic><hc:img binaryItemIDRef="img"/></hp:pic></hp:container>'
        "<hp:pic/></hp:container><hp:t>뒤</hp:t>"
    )
    picture = Image.new("RGB", (2, 3), "blue")
    doc = get_converter().convert(_hwpx(content, picture=picture)).document
    assert doc.texts[0].text == "앞뒤"
    assert len(doc.pictures) == 2
    assert doc.pictures[0].image is not None
    assert doc.pictures[1].image is None


def test_outline_paragraphs_map_to_headings_with_levels():
    doc = _convert("headings-synth.hwpx")
    headings = [
        (t.level, t.text) for t in doc.texts if t.label == DocItemLabel.SECTION_HEADER
    ]
    assert headings == [
        (1, "제1장 서론"),
        (2, "1.1 연구 배경"),
        (3, "1.1.1 세부 사항"),
    ]
    # The trailing plain paragraph must stay body text, not a heading.
    assert any(t.label == DocItemLabel.TEXT for t in doc.texts)


def test_table_grid_dimensions_and_merged_cells():
    doc = _convert("table-text.hwpx")
    assert len(doc.tables) == 1
    data = doc.tables[0].data
    assert (data.num_rows, data.num_cols) == (3, 8)

    merged = [c for c in data.table_cells if c.col_span > 1 or c.row_span > 1]
    assert len(merged) == 2
    spans = {
        (c.start_row_offset_idx, c.start_col_offset_idx, c.col_span) for c in merged
    }
    # Two side-by-side header groups, each spanning four columns of the top row.
    assert spans == {(0, 0, 4), (0, 4, 4)}
    assert "기부 금액" in merged[0].text


def test_bulleted_outline_paragraphs_map_to_list_items():
    doc = _convert("footnote-01.hwpx")
    list_items = [t for t in doc.texts if t.label == DocItemLabel.LIST_ITEM]
    assert len(list_items) > 5
    assert any("개념" in t.text for t in list_items)


def test_footnotes_are_captured():
    doc = _convert("footnote-01.hwpx")
    footnotes = [t for t in doc.texts if t.label == DocItemLabel.FOOTNOTE]
    assert len(footnotes) >= 1
    assert all(t.text.strip() for t in footnotes)


def test_equation_script_becomes_formula():
    doc = _convert("eq-002.hwpx")
    formulas = [t for t in doc.texts if t.label == DocItemLabel.FORMULA]
    assert len(formulas) >= 1
    # The raw Hancom equation script is preserved verbatim (no LaTeX conversion).
    assert any("sqrt" in t.text for t in formulas)


def test_embedded_picture_carries_image_bytes():
    doc = _convert("test-image.hwpx")
    assert len(doc.pictures) >= 1
    assert any(p.image is not None for p in doc.pictures)


@pytest.mark.parametrize(
    ("mode", "color", "expected"),
    [
        ("RGBA", (0, 0, 0, 0), (255, 255, 255)),
        ("RGBA", (255, 0, 0, 128), (255, 127, 127)),
        ("I;16", 32768, (128, 128, 128)),
    ],
)
def test_embedded_png_converts_alpha_and_16_bit_grayscale_to_rgb(mode, color, expected):
    content = '<hp:pic><hc:img binaryItemIDRef="img"/></hp:pic>'
    picture = Image.new(mode, (1, 1), color)
    doc = get_converter().convert(_hwpx(content, picture=picture)).document
    image = doc.pictures[0].image
    assert image is not None
    assert image.pil_image.getpixel((0, 0)) == expected


# --- Failure handling --------------------------------------------------------


@pytest.mark.parametrize(
    "member", ["Contents/header.xml", "Contents/content.hpf", "Contents/section0.xml"]
)
def test_malformed_xml_identifies_the_failed_member(member: str):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as zf:
        zf.writestr("mimetype", "application/hwp+zip")
        if member != "Contents/section0.xml":
            zf.writestr("Contents/section0.xml", "<section/>")
        zf.writestr(member, "<broken>")
    stream.seek(0)
    source = InputDocument(
        path_or_stream=stream,
        filename="broken.hwpx",
        format=InputFormat.HWPX,
        backend=hwpx_backend.HwpxDocumentBackend,
    )
    assert isinstance(source._backend, hwpx_backend.HwpxDocumentBackend)
    with pytest.raises(DocumentLoadError) as exc:
        source._backend.convert()
    assert member in str(exc.value)
    assert isinstance(exc.value.__cause__, etree.XMLSyntaxError)


def test_cell_spans_stay_inside_their_own_table():
    content = _table("<hp:t>제목</hp:t>").replace(
        "</hp:tc>", '<hp:cellSpan rowSpan="999999" colSpan="999999"/></hp:tc>'
    )
    doc = get_converter().convert(_hwpx(content)).document
    cell = doc.tables[0].data.grid[0][0]
    assert (cell.row_span, cell.col_span) == (1, 1)
    assert cell.column_header


def test_archive_limit_applies_across_members(monkeypatch):
    stream = _hwpx("<hp:t>자료</hp:t>")
    with zipfile.ZipFile(stream.stream) as zf:
        largest = max(item.file_size for item in zf.infolist())
    stream.stream.seek(0)
    monkeypatch.setattr(
        hwpx_backend,
        "_ARCHIVE_LIMITS",
        ArchiveLimits(
            max_file_bytes=largest, max_total_bytes=largest, max_member_count=2
        ),
    )
    result = get_converter().convert(stream, raises_on_error=False)
    assert result.status == ConversionStatus.FAILURE


def test_oversized_grouped_picture_keeps_its_anchor(monkeypatch):
    monkeypatch.setattr(hwpx_backend, "DEFAULT_MAX_IMAGE_PIXELS", 5)
    content = (
        '<hp:container><hp:pic><hc:img binaryItemIDRef="img"/></hp:pic></hp:container>'
    )
    picture = Image.new("RGB", (2, 3), "blue")
    doc = get_converter().convert(_hwpx(content, picture=picture)).document
    assert len(doc.pictures) == 1
    assert doc.pictures[0].image is None


def test_section_does_not_expand_declared_entities():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as zf:
        zf.writestr("mimetype", "application/hwp+zip")
        zf.writestr(
            "Contents/section0.xml",
            '<!DOCTYPE section [<!ENTITY extra "unexpected">]>'
            '<section xmlns:hp="http://www.hancom.co.kr/hwpml/2011/paragraph">'
            "<hp:p><hp:run><hp:t>앞&extra;뒤</hp:t></hp:run></hp:p></section>",
        )
    stream.seek(0)
    doc = (
        get_converter()
        .convert(DocumentStream(name="text.hwpx", stream=stream))
        .document
    )
    assert doc.texts[0].text == "앞뒤"


def test_generic_zip_with_hwpx_extension_fails_cleanly():
    """Detection trusts the extension; the backend rejects a non-HWPX ZIP."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("hello.txt", "hi")
    result = get_converter().convert(
        DocumentStream(name="fake.hwpx", stream=io.BytesIO(buf.getvalue())),
        raises_on_error=False,
    )
    assert result.status == ConversionStatus.FAILURE


def test_binary_hwp_reports_unsupported():
    """A legacy binary ``.hwp`` (OLE/CFB compound file) is not a ZIP."""
    cfb = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 512
    result = get_converter().convert(
        DocumentStream(name="legacy.hwpx", stream=io.BytesIO(cfb)),
        raises_on_error=False,
    )
    assert result.status == ConversionStatus.FAILURE


def test_empty_hwpx_fails_cleanly():
    result = get_converter().convert(
        DocumentStream(name="empty.hwpx", stream=io.BytesIO(b"")),
        raises_on_error=False,
    )
    assert result.status == ConversionStatus.FAILURE
