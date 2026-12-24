# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import warnings
from io import BytesIO
from pathlib import Path

import pytest
from docling_core.types.doc import DoclingDocument, GroupItem, TextItem, TrackItem

from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.document import ConversionResult, _DocumentConversionInput
from docling.document_converter import DocumentConverter

from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import verify_document, verify_export

GENERATE = GEN_TEST_DATA
pytestmark = pytest.mark.cross_platform


def test_e2e_vtt_conversions():
    directory = Path("./tests/data/webvtt/sources/")
    vtt_paths = sorted(directory.rglob("*.vtt"))
    converter = DocumentConverter(allowed_formats=[InputFormat.VTT])

    for vtt in vtt_paths:
        gt_path = vtt.parent.parent / "groundtruth" / vtt.name

        conv_result: ConversionResult = converter.convert(vtt)

        doc: DoclingDocument = conv_result.document

        pred_md: str = doc.export_to_markdown(escape_html=False, compact_tables=True)
        assert verify_export(pred_md, str(gt_path) + ".md", generate=GENERATE), (
            "export to md"
        )

        pred_itxt: str = doc._export_to_indented_text(
            max_text_len=70, explicit_tables=False
        )
        assert verify_export(pred_itxt, str(gt_path) + ".itxt", generate=GENERATE), (
            "export to indented-text"
        )

        assert verify_document(doc, str(gt_path) + ".json", GENERATE)


def _create_vtt_stream(content: str) -> DocumentStream:
    stream = DocumentStream(name="test.vtt", stream=BytesIO(content.strip().encode()))
    dci = _DocumentConversionInput(path_or_stream_iterator=[])
    assert dci._guess_format(stream) == InputFormat.VTT

    return stream


def _process_vtt_doc(doc: DoclingDocument) -> str:
    text: str = ""
    for item in doc.texts:
        if (
            isinstance(item, TextItem)
            and item.source
            and item.source[0].kind == "track"
        ):
            parent = item.parent.resolve(doc)
            if parent and isinstance(parent, (GroupItem, TrackItem)):
                text += " "
            text += item.text

    return text.strip()


@pytest.fixture(scope="module")
def converter() -> DocumentConverter:
    return DocumentConverter()


def test_simple_two_cues_basic(converter):
    vtt = """
WEBVTT

00:00:00.000 --> 00:00:02.000
Hello world!

00:00:02.500 --> 00:00:04.000
Second cue.
"""
    stream = _create_vtt_stream(vtt)
    doc = converter.convert(stream).document

    expected = "Hello world! Second cue."
    assert _process_vtt_doc(doc) == expected


def test_cue_ids_present_are_ignored_in_output(converter):
    vtt = """
WEBVTT

1
00:00:00.000 --> 00:00:01.000
First with ID.

2
00:00:01.250 --> 00:00:02.000
Second with ID.
"""
    stream = _create_vtt_stream(vtt)
    doc = converter.convert(stream).document

    expected = "First with ID. Second with ID."
    assert _process_vtt_doc(doc) == expected


def test_multi_line_cue_text_preserved(converter):
    vtt = """
WEBVTT

00:00:00.000 --> 00:00:03.000
This is line one.
This is line two.

00:00:03.500 --> 00:00:05.000
Another cue line one.
Another cue line two.
"""
    stream = _create_vtt_stream(vtt)
    doc = converter.convert(stream).document

    expected = "This is line one. This is line two. Another cue line one. Another cue line two."
    assert _process_vtt_doc(doc) == expected


def test_styling_and_voice_tags_stripped(converter):
    vtt = """
WEBVTT

00:00:00.000 --> 00:00:02.000
<v Roger><b>Hello</b> <i>there</i><u>!</u></v>

00:00:02.200 --> 00:00:04.000
<c.red>Styled</c> and <v Ann>voiced</v> text.
"""
    stream = _create_vtt_stream(vtt)
    doc = converter.convert(stream).document

    # Expect tags removed but inner text retained, spacing preserved.
    # expected = "Hello there! Styled and voiced text."
    # TODO: temporary ground truth (issue docling-project/docling-core/#371)
    expected = "Hello   there ! Styled  and  voiced  text."
    assert _process_vtt_doc(doc) == expected


def test_blank_cue_contributes_no_text(converter):
    # First cue has text; second cue is intentionally blank (zero transcript lines).
    vtt = """
WEBVTT

00:00:00.000 --> 00:00:02.000
Visible text.

00:00:02.500 --> 00:00:04.000

"""
    stream = _create_vtt_stream(vtt)
    doc = converter.convert(stream).document

    expected = "Visible text."
    assert _process_vtt_doc(doc) == expected


def test_note_blocks_are_ignored(converter):
    vtt = """
WEBVTT


NOTE This is a file-level note
It can span multiple lines.


00:00:00.000 --> 00:00:02.000
First cue text.


NOTE Another note between cues


00:00:02.500 --> 00:00:04.000
Second cue text.
"""
    stream = _create_vtt_stream(vtt)
    doc = converter.convert(stream).document

    expected = "First cue text. Second cue text."
    assert _process_vtt_doc(doc) == expected


def test_region_block_ignored_but_region_reference_ok(converter):
    vtt = """
WEBVTT

REGION
id:top
width:40%
lines:3

00:00:00.000 --> 00:00:02.000 region:top line:90% position:50% size:35% align:start
Top region text.

00:00:02.500 --> 00:00:04.000
Normal region text.
"""
    stream = _create_vtt_stream(vtt)
    doc = converter.convert(stream).document

    expected = "Top region text. Normal region text."
    assert _process_vtt_doc(doc) == expected


def test_varied_timestamp_formats_and_settings_ignored(converter):
    # First cue uses MM:SS.mmm; second uses HH:MM:SS.mmm and includes settings.
    vtt = """
WEBVTT

00:01.000 --> 00:03.000
Under one minute format.

01:00:00.000 --> 01:00:02.000 line:0 position:10% align:end
Hour format with settings.
"""
    stream = _create_vtt_stream(vtt)
    doc = converter.convert(stream).document

    expected = "Under one minute format. Hour format with settings."
    assert _process_vtt_doc(doc) == expected


def test_cue_ids_plus_multiline_with_voice_and_style(converter):
    # Mix multiple concepts: cue IDs, multi-line text, voice tags, style tags.
    vtt = """
WEBVTT



intro
00:00:00.000 --> 00:00:02.000
<v Narrator><i>Welcome</i> to the show.</v>
<b>Enjoy</b> your time.



outro
00:00:02.500 --> 00:00:04.000
<v Host>Goodbye</v>, see you <u>soon</u>.
"""
    stream = _create_vtt_stream(vtt)
    doc = converter.convert(stream).document

    # expected = "Welcome to the show. Enjoy your time. Goodbye, see you soon."
    # TODO: temporary ground truth (issue docling-project/docling-core/#371)
    expected = "Welcome  to the show. Enjoy  your time. Goodbye , see you  soon ."
    assert _process_vtt_doc(doc) == expected


def test_text_after_multiline_span_stays_in_reading_order(converter):
    # The voice span wraps a line terminator, so "and afterwards" belongs to the
    # second line, together with "there".
    vtt = """
WEBVTT

00:00:01.000 --> 00:00:05.000
<v Bob>Hello
there</v> and afterwards
"""
    stream = _create_vtt_stream(vtt)
    doc = converter.convert(stream).document

    assert [item.text for item in doc.texts] == ["Hello", "there", " and afterwards"]
    assert _process_vtt_doc(doc) == "Hello there  and afterwards"


def test_ruby_text_is_left_out_of_the_base_text(converter):
    vtt = """
WEBVTT

00:00:01.000 --> 00:00:05.000
首都は<ruby>東京<rt>とうきょう</rt></ruby>です。<ruby>漢<rt>かん</rt>字<rt>じ</ruby>
"""
    stream = _create_vtt_stream(vtt)
    doc = converter.convert(stream).document

    assert "".join(item.text for item in doc.texts) == "首都は東京です。漢字"


def test_style_blocks_and_note_between_styles_are_ignored(converter):
    vtt = """
WEBVTT

STYLE
::cue {
  background-image: linear-gradient(to bottom, dimgray, lightgray);
  color: papayawhip;
}
/* Style blocks cannot use blank lines nor "dash dash greater than" */

NOTE comment blocks can be used between style blocks.

STYLE
::cue(b) {
    color: peachpuff;
}

hello
00:00:00.000 --> 00:00:10.000
Hello <b>world</b>.
"""
    stream = _create_vtt_stream(vtt)
    with warnings.catch_warnings():
        # STYLE and NOTE blocks should be ignored without warnings
        warnings.simplefilter("error")
        doc = converter.convert(stream).document

    # expected = "Hello world."
    # TODO: temporary ground truth (issue docling-project/docling-core/#371)
    expected = "Hello  world ."
    assert _process_vtt_doc(doc) == expected


def test_utf8_bom_does_not_invalidate_the_signature(converter, tmp_path):
    """The WebVTT file body grammar allows an optional U+FEFF before "WEBVTT".

    Decoding with plain utf-8 kept it, so verify_signature() no longer saw the
    signature at position 0 and the whole file was rejected as invalid. Both the
    stream and the file path are covered, since each decodes separately.
    """
    vtt_bytes = (
        "\ufeffWEBVTT\n\n00:00:01.000 --> 00:00:05.000\nHello there\n"
    ).encode()

    stream = DocumentStream(name="bom.vtt", stream=BytesIO(vtt_bytes))
    stream_doc = converter.convert(stream, raises_on_error=True).document

    vtt_file = tmp_path / "bom.vtt"
    vtt_file.write_bytes(vtt_bytes)
    file_doc = converter.convert(vtt_file, raises_on_error=True).document

    for doc in (stream_doc, file_doc):
        assert _process_vtt_doc(doc) == "Hello there"


@pytest.mark.parametrize("terminator", ["\r\n", "\r"])
def test_crlf_and_cr_line_terminators(converter, terminator, tmp_path):
    """WebVTT counts CRLF, LF and a lone CR as line terminators.

    WebVTTFile.parse() normalizes them, but is_valid() calls verify_signature()
    on the content as decoded, and that rejects a CR after "WEBVTT". Only the
    stream arrives with the CR still in it, since a path is read in text mode.
    """
    vtt_bytes = (
        "WEBVTT\n\n00:00:01.000 --> 00:00:05.000\nHello there\n".replace(
            "\n", terminator
        )
    ).encode()

    stream = DocumentStream(name="eol.vtt", stream=BytesIO(vtt_bytes))
    stream_doc = converter.convert(stream, raises_on_error=True).document

    vtt_file = tmp_path / "eol.vtt"
    vtt_file.write_bytes(vtt_bytes)
    file_doc = converter.convert(vtt_file, raises_on_error=True).document

    for doc in (stream_doc, file_doc):
        assert _process_vtt_doc(doc) == "Hello there"


_SRT = """1
00:00:01,000 --> 00:00:02,500
Hello <i>there</i>.

2
00:00:03,000 --> 00:00:04,250
<b>Two</b> lines
in one cue.
"""


def _track_items(doc: DoclingDocument) -> list[tuple[str, float, float, str | None]]:
    return [
        (
            item.text,
            item.source[0].start_time,
            item.source[0].end_time,
            item.source[0].identifier,
        )
        for item in doc.texts
        if item.source and item.source[0].kind == "track"
    ]


def test_srt_cues_become_timed_text(converter, tmp_path):
    """A SubRip file converts like WebVTT: one timed text item per cue line."""
    srt_file = tmp_path / "clip.srt"
    srt_file.write_text(_SRT, encoding="utf-8")
    stream = DocumentStream(name="clip.srt", stream=BytesIO(_SRT.encode()))
    dci = _DocumentConversionInput(path_or_stream_iterator=[])
    assert dci._guess_format(stream) == InputFormat.VTT

    for source in (srt_file, stream):
        doc = converter.convert(source).document

        assert _track_items(doc) == [
            ("Hello ", 1.0, 2.5, "1"),
            ("there", 1.0, 2.5, "1"),
            (".", 1.0, 2.5, "1"),
            ("Two", 3.0, 4.25, "2"),
            (" lines", 3.0, 4.25, "2"),
            ("in one cue.", 3.0, 4.25, "2"),
        ]
        formatted = {item.text: item.formatting for item in doc.texts}
        assert formatted["there"] is not None and formatted["there"].italic
        assert formatted["Two"] is not None and formatted["Two"].bold


def test_srt_text_that_webvtt_reads_as_markup_is_kept(converter):
    """Text in a SubRip cue that is not one of its tags stays text.

    A ``<`` that starts no tag made the WebVTT parser drop the whole cue, a
    position code was kept as text, and a line with only a position code ended
    the cue early.
    """
    srt = (
        "1\n00:00:01,000 --> 00:00:02,000\n5 <3 you & R&D\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\n{\\an8}Top <I>line</I>\n\n"
        '3\n00:00:03,000 --> 00:00:04,000\n{\\an8}\n<font color="#ffff00">Yellow</font>\n'
    )
    stream = DocumentStream(name="marks.srt", stream=BytesIO(srt.encode()))
    doc = converter.convert(stream).document

    assert _process_vtt_doc(doc) == "5 <3 you & R&D Top  line Yellow"
    assert [text for text, _, _, _ in _track_items(doc)] == [
        "5 <3 you & R&D",
        "Top ",
        "line",
        "Yellow",
    ]


def test_srt_that_is_not_utf8_is_decoded_as_cp1252(converter):
    """SubRip declares no encoding, and many files are saved as cp1252."""
    srt = "1\n00:00:01,000 --> 00:00:02,000\nCafé à côté\n".encode("cp1252")
    stream = DocumentStream(name="legacy.srt", stream=BytesIO(srt))
    doc = converter.convert(stream).document

    assert _process_vtt_doc(doc) == "Café à côté"


def test_srt_file_without_cues_is_not_converted(converter):
    stream = DocumentStream(name="notes.srt", stream=BytesIO(b"Just some text.\n"))
    result = converter.convert(stream, raises_on_error=False)

    assert result.status == ConversionStatus.FAILURE
    assert result.document.texts == []


@pytest.mark.parametrize(
    ("srt", "expected"),
    [
        (
            "1\n00:00:01,000 --> 00:00:03,000\nFirst line\n\nand its second paragraph\n\n"
            "2\n00:00:03,500 --> 00:00:05,000\nNext cue\n",
            [
                ("First line", 1.0, 3.0, "1"),
                ("and its second paragraph", 1.0, 3.0, "1"),
                ("Next cue", 3.5, 5.0, "2"),
            ],
        ),
        (
            "1\n00:00:01,000 --> 00:00:02,000\nHello\n"
            "2\n00:00:03,000 --> 00:00:04,000\nWorld",
            [("Hello", 1.0, 2.0, "1"), ("World", 3.0, 4.0, "2")],
        ),
        (
            "1\n00:00:01,5 --> 00:00:02,25\nShort\n\n\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nFull\n",
            [("Short", 1.5, 2.25, "1"), ("Full", 3.0, 4.0, "2")],
        ),
    ],
    ids=["blank-line-in-cue", "no-blank-line-between-cues", "short-fraction"],
)
def test_srt_cues_start_at_their_timing_line(converter, srt, expected):
    """Blank lines don't decide where a SubRip cue ends, so no text is lost."""
    stream = DocumentStream(name="loose.srt", stream=BytesIO(srt.encode()))
    doc = converter.convert(stream).document

    assert _track_items(doc) == expected


@pytest.mark.parametrize(
    "vtt_bytes",
    [
        "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nCafé\n".encode("cp1252"),
        b"00:00:01.000 --> 00:00:02.000\nHello\n",
    ],
    ids=["not-utf8", "no-signature"],
)
def test_vtt_file_is_not_read_as_srt(converter, vtt_bytes):
    """Only a .srt file is read as SubRip: a .vtt file must still be UTF-8 and signed."""
    stream = DocumentStream(name="clip.vtt", stream=BytesIO(vtt_bytes))
    result = converter.convert(stream, raises_on_error=False)

    assert result.status == ConversionStatus.FAILURE
    assert result.document.texts == []
