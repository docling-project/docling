# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Email text parts that declare no charset, or US-ASCII, but are not UTF-8 (#6539)."""

from io import BytesIO

import pytest

from docling.backend.email_backend import EmailDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument

_HEADERS = b"From: a@example.com\r\nTo: b@example.com\r\nMIME-Version: 1.0\r\n"
_CP1252_TEXT = "café \u2013 50 €".encode("cp1252")
_CP1252_HTML = (
    b'<html><head><meta charset="windows-1252"></head>'
    b"<body><p>" + _CP1252_TEXT + b"</p></body></html>"
)


def _part(body: bytes, content_type: str = "text/plain", cte: str = "8bit") -> bytes:
    return (
        f"Content-Type: {content_type}\r\nContent-Transfer-Encoding: {cte}\r\n\r\n"
    ).encode() + body


def _backend(raw_email: bytes) -> EmailDocumentBackend:
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_email),
        format=InputFormat.EMAIL,
        filename="mail.eml",
        backend=EmailDocumentBackend,
    )
    return EmailDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(raw_email))


def _last_text(raw_email: bytes) -> str:
    return _backend(raw_email).convert().texts[-1].text


@pytest.mark.parametrize(
    ("part", "expected"),
    [
        # The HTML backend normalizes dashes to ASCII.
        (_part(_CP1252_HTML, "text/html"), "café - 50 €"),
        (
            _part(
                b'<html><head><meta charset="windows-1252"></head><body><p>'
                b"caf=E9 =96 50 =80</p></body></html>",
                "text/html",
                cte="quoted-printable",
            ),
            "café - 50 €",
        ),
        (_part(b"<p>" + _CP1252_TEXT + b"</p>", "text/html"), "café - 50 €"),
        (_part(_CP1252_TEXT), "café \u2013 50 €"),
        (_part(_CP1252_TEXT, "text/plain; charset=us-ascii"), "café \u2013 50 €"),
        # A byte-order mark names the encoding, as for text files.
        (_part("café \u2013 50 €".encode("utf-16")), "café \u2013 50 €"),
    ],
    ids=[
        "html-meta",
        "html-meta-qp",
        "html-no-meta",
        "plain",
        "plain-us-ascii",
        "plain-utf-16-bom",
    ],
)
def test_undeclared_windows_1252_body_keeps_its_characters(part: bytes, expected: str):
    assert _last_text(_HEADERS + part) == expected


def test_forwarded_message_without_charset_keeps_its_characters():
    raw_email = (
        _HEADERS
        + b"Content-Type: message/rfc822\r\n\r\n"
        + b"From: c@example.com\r\nSubject: Fwd\r\n"
        + _part(_CP1252_TEXT)
    )

    assert _last_text(raw_email) == "café \u2013 50 €"


def test_html_meta_charset_is_used_before_the_guess():
    # 0xB3 is "ł" in Windows-1250 and "³" in Windows-1252.
    body = b'<html><head><meta charset="windows-1250"></head><body><p>z\xb3oty</p>'

    assert _last_text(_HEADERS + _part(body, "text/html")) == "złoty"


def test_html_meta_charset_with_two_codes_for_a_character():
    # cp932 has two codes for "∵": 0x81E6 and 0x879A. Encoding gives 0x81E6.
    body = (
        b'<html><head><meta charset="cp932"></head><body><p>'
        + "日本語".encode("cp932")
        + b" \x87\x9a</p></body></html>"
    )

    assert _last_text(_HEADERS + _part(body, "text/html")) == "日本語 ∵"


def test_html_meta_charset_that_does_not_decode_the_part_is_not_replaced():
    # Python's shift_jis does not define 0x879A, which cp1252 reads as "‡š".
    body = (
        b'<html><head><meta charset="shift_jis"></head><body><p>'
        + "日本語".encode("shift_jis")
        + b" \x87\x9a</p></body></html>"
    )

    text = _last_text(_HEADERS + _part(body, "text/html"))

    assert "\ufffd" in text
    assert "\u2021" not in text


@pytest.mark.parametrize(
    ("part", "expected"),
    [
        (_part("café \u2013 50 €".encode()), "café \u2013 50 €"),
        (_part(b"z\xb3oty", "text/plain; charset=iso-8859-2"), "złoty"),
        # Damaged UTF-8 is not read as Windows-1252 text.
        (_part("café résumé".encode() + b"\xff"), "café résumé\ufffd"),
        # Windows-1252 does not define 0x81.
        (_part(b"50 \x80 \x81x"), "50 \ufffd \ufffdx"),
    ],
    ids=["utf-8", "declared-charset", "damaged-utf-8", "not-windows-1252"],
)
def test_other_bodies_are_read_as_before(part: bytes, expected: str):
    assert _last_text(_HEADERS + part) == expected


def test_attachment_without_charset_keeps_its_label():
    raw_email = (
        _HEADERS
        + b'Content-Type: multipart/mixed; boundary="b"\r\n\r\n'
        + b"--b\r\n"
        + _part(b"See the attachment.")
        + b"\r\n--b\r\n"
        + b"Content-Type: text/plain\r\n"
        + b'Content-Disposition: attachment; filename="notes.txt"\r\n'
        + b"Content-Transfer-Encoding: 8bit\r\n\r\n"
        + _CP1252_TEXT
        + b"\r\n--b--\r\n"
    )

    mail = _backend(raw_email).mail
    assert mail is not None
    attachment = next(part for part in mail.message.walk() if part.get_filename())

    assert attachment.get_param("charset") is None


@pytest.mark.parametrize(
    "charset",
    [
        "undefined",
        "unicode_escape",
        "raw_unicode_escape",
        "utf-16",
        "utf-16le",
        "x-no-such-charset",
    ],
)
def test_html_meta_charset_that_is_not_a_charset_is_ignored(charset: str):
    body = (
        f'<html><head><meta charset="{charset}"></head><body><p>'.encode()
        + _CP1252_TEXT
        + b"</p></body></html>"
    )
    # An even length, so that UTF-16 decodes the bytes.
    body += b" " * (len(body) % 2)

    assert _last_text(_HEADERS + _part(body, "text/html")) == "café - 50 €"


@pytest.mark.parametrize(
    ("content_type", "expected"),
    [
        # set_param adds a second charset beside an empty one.
        ('text/plain; charset=""', "caf\u00e9 \u2013 50 \u20ac"),
        # Labels that Python cannot decode with: the message still converts.
        ('text/plain; charset="us-\x00ascii"', "caf\ufffd \ufffd 50 \ufffd"),
        ('text/plain; charset="undefined"', "caf\ufffd \ufffd 50 \ufffd"),
    ],
    ids=["empty", "nul-byte", "undefined-codec"],
)
def test_malformed_charset_label(content_type: str, expected: str):
    assert _last_text(_HEADERS + _part(_CP1252_TEXT, content_type)) == expected
