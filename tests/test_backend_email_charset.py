# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for email bodies that declare ISO-8859-1 but hold Windows-1252 bytes."""

from io import BytesIO

import mailparser
import pytest

from docling.backend.email_backend import EmailDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument

_HEADERS = b"From: a@example.com\r\nTo: b@example.com\r\nMIME-Version: 1.0\r\n"


def _part(body: bytes, charset: str, subtype: str = "plain") -> bytes:
    return (
        f"Content-Type: text/{subtype}; charset={charset}\r\n"
        "Content-Transfer-Encoding: 8bit\r\n\r\n"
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


def test_latin1_plain_text_with_windows_1252_characters():
    body = b"Coste: 50 \x80 \x93hola\x94 \x96 fin"

    text = _last_text(_HEADERS + _part(body, "iso-8859-1"))

    assert text == "Coste: 50 € “hola” \u2013 fin"


def test_latin1_html_with_windows_1252_characters():
    body = b"<html><body><p>Coste: 50 \x80 \x93hola\x94 \x96 fin</p></body></html>"

    text = _last_text(_HEADERS + _part(body, "iso-8859-1", subtype="html"))

    # The HTML backend normalizes curly quotes and dashes to ASCII.
    assert text == 'Coste: 50 € "hola" - fin'


@pytest.mark.parametrize(
    ("charset", "body", "expected"),
    [
        ("iso-8859-1", b"Caf\xe9 con le\xf1a", "Café con leña"),
        # 0xB3 is "ł" in ISO-8859-2 and "³" in Windows-1252
        ("iso-8859-2", b"z\xb3oty \x80", "złoty \x80"),
        # Windows-1252 does not define 0x81, so the declared charset is kept
        ("iso-8859-1", b"50 \x80 \x81x", "50 \x80 \x81x"),
    ],
    ids=["latin1", "latin2", "undefined-byte"],
)
def test_other_text_keeps_its_declared_charset(
    charset: str, body: bytes, expected: str
):
    assert _last_text(_HEADERS + _part(body, charset)) == expected


def test_latin1_attachment_is_not_changed():
    raw_email = (
        _HEADERS
        + b"Content-Type: multipart/mixed; boundary=B\r\n\r\n--B\r\n"
        + _part(b"Coste: 50 \x80", "iso-8859-1")
        + b"\r\n--B\r\nContent-Disposition: attachment; filename=precio.txt\r\n"
        + _part(b"Precio: 20 \x80", "iso-8859-1")
        + b"\r\n--B--\r\n"
    )

    backend = _backend(raw_email)

    assert backend.convert().texts[-1].text == "Coste: 50 €"
    assert backend.mail is not None
    assert (
        backend.mail.attachments == mailparser.parse_from_bytes(raw_email).attachments
    )
