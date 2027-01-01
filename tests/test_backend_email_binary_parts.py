# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Email parts that hold a file but have no file name."""

from email import message_from_bytes
from email.message import EmailMessage, Message
from io import BytesIO
from unittest.mock import patch

import mailparser
import pytest
from docling_core.types.doc import DocItemLabel, DoclingDocument, ListItem

from docling.backend.email_backend import _mark_unnamed_files
from docling.datamodel.backend_options import EmailBackendOptions
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.document_converter import DocumentConverter, EmailFormatOption

_PDF = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n"
_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
_CALENDAR = (
    "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nBEGIN:VEVENT\r\nUID:1@example.com\r\n"
    "DTSTART:20261120T090000Z\r\nSUMMARY:Quarterly planning\r\n"
    "END:VEVENT\r\nEND:VCALENDAR\r\n"
)


def _part(
    content_type: str,
    payload: bytes,
    *,
    charset: str | None = None,
    disposition: str | None = None,
) -> EmailMessage:
    """Return a base64 part, which has a file name only if the disposition has one."""
    part = EmailMessage()
    part.set_content(payload, maintype="application", subtype="octet-stream")
    part.replace_header("Content-Type", content_type)
    if charset:
        part.set_param("charset", charset)
    if disposition:
        part["Content-Disposition"] = disposition
    return part


def _mail(*parts: EmailMessage, text: str | None = None) -> EmailMessage:
    """Return a mail that holds an optional text and the parts."""
    message = EmailMessage()
    message["Subject"] = "Scan"
    if text is not None:
        message.set_content(text)
    message.make_mixed()
    for part in parts:
        message.attach(part)
    return message


def _convert(message: Message) -> DoclingDocument:
    converter = DocumentConverter(
        allowed_formats=[InputFormat.EMAIL],
        format_options={
            InputFormat.EMAIL: EmailFormatOption(
                backend_options=EmailBackendOptions(list_attachments=True)
            )
        },
    )
    stream = DocumentStream(name="mail.eml", stream=BytesIO(message.as_bytes()))
    return converter.convert(stream).document


def _body(document: DoclingDocument) -> list[str]:
    return [item.text for item in document.texts if item.label == DocItemLabel.TEXT]


def _attachments(document: DoclingDocument) -> list[str]:
    return [item.text for item in document.texts if isinstance(item, ListItem)]


def _attachment_types(document: DoclingDocument) -> list[str]:
    """Return only the content types, because mailparser makes up a random name."""
    return [label.rpartition(" ")[2].strip("()") for label in _attachments(document)]


@pytest.mark.parametrize(
    ("content_type", "payload"),
    [
        ("application/pdf", _PDF),
        ("application/octet-stream", _PDF),
        ("image/png", _PNG),
    ],
)
def test_mail_that_is_only_an_unnamed_file(content_type: str, payload: bytes):
    """The bytes of the file used to become the text of the document."""
    message = _part(content_type, payload)
    message["Subject"] = "Scan"

    document = _convert(message)

    assert _body(document) == []
    assert _attachment_types(document) == [content_type]


def test_unnamed_file_next_to_a_text():
    """The file used to be missing from the list of attachments."""
    document = _convert(_mail(_part("application/pdf", _PDF), text="See the scan."))

    assert _body(document) == ["See the scan."]
    assert _attachment_types(document) == ["application/pdf"]


def test_unnamed_file_in_a_forwarded_mail():
    scan = _mail(_part("image/png", _PNG, disposition="inline"))
    message = EmailMessage()
    message.set_content(scan)

    document = _convert(message)

    assert _body(document) == []
    assert _attachment_types(document) == ["image/png"]


@pytest.mark.parametrize("charset", ["latin-1", "utf-8", "x-unknown"])
def test_declared_charset_does_not_make_a_file_text(charset: str):
    document = _convert(_mail(_part("image/png", _PNG, charset=charset)))

    assert _body(document) == []
    assert _attachment_types(document) == ["image/png"]


@pytest.mark.parametrize(
    ("content_type", "text", "charset"),
    [
        ("application/json", '{"status": "paid"}', "utf-8"),
        ("application/json", '{"head": "%PDF-1.7"}', "utf-8"),
        ("application/xml", "<status>bezahlt für Müller</status>", "utf-16"),
        ("application/octet-stream", "first line\nsecond line", "x-unknown"),
        ("application/edifact", "UNB\x1dUNOB\x1f2\x15UNH\x1e1\x1cUNT", "utf-8"),
        ("image/jpg", "Thank you for using our service.", "utf-8"),
        ("multipart/mixed", "The boundary is missing.\x00", "utf-8"),
        ("text/x-log", "start\x00stop", "utf-8"),
    ],
    ids=[
        "json",
        "pdf-header-inside",
        "utf-16",
        "charset",
        "edi",
        "wrong-type",
        "multipart",
        "text",
    ],
)
def test_unnamed_text_stays_in_the_body(content_type: str, text: str, charset: str):
    payload = text.encode("utf-16" if charset == "utf-16" else "utf-8")

    document = _convert(_mail(_part(content_type, payload, charset=charset)))

    assert _body(document) == [text]
    assert _attachments(document) == []


def test_charset_with_a_nul_character_does_not_stop_the_conversion():
    """Python raises a plain ValueError for it, and not a UnicodeError."""
    raw = b'Content-Type: application/json; charset="a\x00b"\r\n\r\n{"status": "paid"}'

    document = _convert(message_from_bytes(raw))

    assert _body(document) == ['{"status": "paid"}']


def test_name_with_a_nul_character_does_not_stop_the_conversion():
    """The empty file name hides the bad one in Content-Type, and must stay."""
    raw = (
        b"Content-Type: application/pdf; name*=a\x00b''scan.pdf\r\n"
        b'Content-Disposition: inline; filename=""\r\n\r\n%PDF-1.4'
    )

    document = _convert(message_from_bytes(raw))

    assert _body(document) == []
    assert _attachment_types(document) == ["application/pdf"]


@pytest.mark.parametrize(
    ("encoding", "attachment_types"),
    [("utf-8", ["image/png"]), ("utf-16", ["application/ics", "image/png"])],
)
def test_unnamed_calendar_is_shown_as_a_calendar(
    encoding: str, attachment_types: list[str]
):
    """A UTF-16 calendar has NUL characters, so its raw text used to be in the body."""
    calendar = _part("application/ics", _CALENDAR.encode(encoding))

    document = _convert(_mail(calendar, _part("image/png", _PNG)))

    markdown = document.export_to_markdown()
    assert "Quarterly planning" in markdown
    assert "VCALENDAR" not in markdown.replace("\x00", "")
    assert _attachment_types(document) == attachment_types


def test_named_file_keeps_its_name():
    photo = _part("image/png", _PNG, disposition='inline; filename="photo.png"')

    document = _convert(_mail(photo, _part("application/pdf", _PDF)))

    assert _body(document) == []
    assert _attachments(document)[0] == "photo.png (image/png)"
    assert _attachment_types(document) == ["image/png", "application/pdf"]


def test_only_files_in_the_body_are_marked():
    logo = _part("image/png", _PNG, disposition="inline")
    logo["Content-ID"] = "<logo>"
    scan = _part("application/pdf", _PDF, disposition='attachment; size="46"')

    assert not _mark_unnamed_files(_mail(logo, scan))
    assert logo["Content-Disposition"] == "inline"
    assert scan["Content-Disposition"] == 'attachment; size="46"'


@pytest.mark.parametrize(
    "name",
    [b"name*=a\x00b''scan.pdf", b"name*=utf-8''scan.pdf; name*0=scan.pdf"],
    ids=["nul-character", "two-forms"],
)
def test_file_with_an_unreadable_name_is_not_marked(name: bytes):
    """The email package raises an error for these names, or did in older versions."""
    raw = b"Content-Type: application/pdf; " + name + b"\r\n\r\n%PDF-1.4"

    assert not _mark_unnamed_files(message_from_bytes(raw))


@pytest.mark.parametrize(
    ("extra_parts", "parse_count"),
    [
        ([], 1),
        ([_part("application/json", b"{}")], 1),
        ([_part("application/pdf", _PDF)], 2),
    ],
    ids=["none", "json", "pdf"],
)
def test_mail_is_parsed_again_only_for_an_unnamed_file(
    extra_parts: list[EmailMessage], parse_count: int
):
    """An HTML mail with inline images must not take longer than before."""
    html = EmailMessage()
    html.set_content('<p>Hello</p><img src="cid:logo">', subtype="html")
    html.add_related(_PNG, maintype="image", subtype="png", cid="<logo>")

    with patch.object(
        mailparser.MailParser,
        "parse",
        autospec=True,
        side_effect=mailparser.MailParser.parse,
    ) as parse:
        document = _convert(_mail(html, *extra_parts))

    assert parse.call_count == parse_count
    assert _body(document)[0] == "Hello"
    assert _attachments(document)[0] == "<logo> (image/png)"
