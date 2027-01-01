# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for S/MIME messages, in MIME (.eml) and Outlook (.msg) files.

The signed and the encrypted messages below come from OpenSSL (``openssl cms -sign
-nodetach`` and ``openssl cms -encrypt``), with a key that was thrown away.
"""

import struct
import sys
from base64 import b64decode, encodebytes
from email import message_from_bytes
from email.message import Message
from io import BytesIO

import mailparser
import pytest
from docling_core.types.doc import DoclingDocument
from oxmsg import Message as OxMsgMessage
from oxmsg.storage import Storage, Stream

from docling.backend.utils.smime import read_smime_message
from docling.datamodel.backend_options import EmailBackendOptions
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.document_converter import DocumentConverter, EmailFormatOption

_HEADERS = (
    b"From: Alice <alice@example.com>\r\n"
    b"To: bob@example.com\r\n"
    b"Subject: Contract M\xc3\xbcller\r\n"
    b"Date: Fri, 15 Jan 2027 09:00:00 +0000\r\n"
)
_HEADER_TEXTS = [
    "Contract Müller",
    "From: Alice <alice@example.com>",
    "To: bob@example.com",
    "Date: 2027-01-15T09:00:00+00:00",
]

_ENTITY = (
    b"Content-Type: multipart/mixed; boundary=B\r\n\r\n"
    b"--B\r\nContent-Type: text/plain; charset=utf-8\r\n"
    b"Content-Transfer-Encoding: 8bit\r\n\r\n"
    b"The contract is signed. Gr\xc3\xbc\xc3\x9fe\r\n"
    b"--B\r\nContent-Type: text/calendar; name=invite.ics\r\n\r\n"
    b"BEGIN:VCALENDAR\r\nBEGIN:VEVENT\r\nUID:1\r\nSUMMARY:Handover\r\n"
    b"DTSTART:20270115T090000Z\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n"
    b"--B\r\nContent-Type: application/pdf; name=contract.pdf\r\n"
    b"Content-Transfer-Encoding: base64\r\n\r\nJVBERi0=\r\n--B--\r\n"
)
_TEXT = "The contract is signed. Grüße"

_SIGNED = b64decode(
    """
MIICegYJKoZIhvcNAQcCoIICazCCAmcCAQExDTALBglghkgBZQMEAgEwggHBBgkqhkiG9w0BBwGg
ggGyBIIBrkNvbnRlbnQtVHlwZTogbXVsdGlwYXJ0L21peGVkOyBib3VuZGFyeT1CDQoNCi0tQg0K
Q29udGVudC1UeXBlOiB0ZXh0L3BsYWluOyBjaGFyc2V0PXV0Zi04DQpDb250ZW50LVRyYW5zZmVy
LUVuY29kaW5nOiA4Yml0DQoNClRoZSBjb250cmFjdCBpcyBzaWduZWQuIEdyw7zDn2UNCi0tQg0K
Q29udGVudC1UeXBlOiB0ZXh0L2NhbGVuZGFyOyBuYW1lPWludml0ZS5pY3MNCg0KQkVHSU46VkNB
TEVOREFSDQpCRUdJTjpWRVZFTlQNClVJRDoxDQpTVU1NQVJZOkhhbmRvdmVyDQpEVFNUQVJUOjIw
MjcwMTE1VDA5MDAwMFoNCkVORDpWRVZFTlQNCkVORDpWQ0FMRU5EQVINCi0tQg0KQ29udGVudC1U
eXBlOiBhcHBsaWNhdGlvbi9wZGY7IG5hbWU9Y29udHJhY3QucGRmDQpDb250ZW50LVRyYW5zZmVy
LUVuY29kaW5nOiBiYXNlNjQNCg0KSlZCRVJpMD0NCi0tQi0tDQoxgY0wgYoCAQEwJDAMMQowCAYD
VQQDDAFUAhRUqcCkyZYxdq6CwP4JiZQi8PYEjDALBglghkgBZQMEAgEwCgYIKoZIzj0EAwIERjBE
AiAyUrjpUz4vk9KD1NXr+f+Im21RAl7agfMJfgQD11lFpgIgFcFuGtd2RA645S1fwOcJ8j0jXlFM
4SVFMS6NhqIMUpg=
"""
)

_SIGNED_STREAM = b64decode(
    """
MIAGCSqGSIb3DQEHAqCAMIACAQExDTALBglghkgBZQMEAgEwgAYJKoZIhvcNAQcBoIAkgASCAa5D
b250ZW50LVR5cGU6IG11bHRpcGFydC9taXhlZDsgYm91bmRhcnk9Qg0KDQotLUINCkNvbnRlbnQt
VHlwZTogdGV4dC9wbGFpbjsgY2hhcnNldD11dGYtOA0KQ29udGVudC1UcmFuc2Zlci1FbmNvZGlu
ZzogOGJpdA0KDQpUaGUgY29udHJhY3QgaXMgc2lnbmVkLiBHcsO8w59lDQotLUINCkNvbnRlbnQt
VHlwZTogdGV4dC9jYWxlbmRhcjsgbmFtZT1pbnZpdGUuaWNzDQoNCkJFR0lOOlZDQUxFTkRBUg0K
QkVHSU46VkVWRU5UDQpVSUQ6MQ0KU1VNTUFSWTpIYW5kb3Zlcg0KRFRTVEFSVDoyMDI3MDExNVQw
OTAwMDBaDQpFTkQ6VkVWRU5UDQpFTkQ6VkNBTEVOREFSDQotLUINCkNvbnRlbnQtVHlwZTogYXBw
bGljYXRpb24vcGRmOyBuYW1lPWNvbnRyYWN0LnBkZg0KQ29udGVudC1UcmFuc2Zlci1FbmNvZGlu
ZzogYmFzZTY0DQoNCkpWQkVSaTA9DQotLUItLQ0KAAAAAAAAMYGOMIGLAgEBMCQwDDEKMAgGA1UE
AwwBVAIUVKnApMmWMXaugsD+CYmUIvD2BIwwCwYJYIZIAWUDBAIBMAoGCCqGSM49BAMCBEcwRQIg
P7iTIPrtf2xF6FdpdObgXX1F5jsRtHMo46OngJYurs8CIQDDMQU+0lz2yP07fUlbtLlNp5kwj78f
R5ChFmr4Z1x4tQAAAAAAAA==
"""
)

_ENVELOPED = b64decode(
    """
MIIBLgYJKoZIhvcNAQcDoIIBHzCCARsCAQIxgbehgbQCAQOgUaFPMAkGByqGSM49AgEDQgAEHoli
L1EBkm9/oVj9VuAh4FgwPVPAHXKy0xEnRjqQiFimZ8odbBBq/CmJ/WbVzxkwVWYcacHVYHpwAgGK
irvl3zAYBgkrgQUQhkg/AAIwCwYJYIZIAWUDBAEFMEIwQDAkMAwxCjAIBgNVBAMMAVQCFFSpwKTJ
ljF2roLA/gmJlCLw9gSMBBipDpHbeG06wHM1Gj6JtCGntvNujAYlu1cwXAYJKoZIhvcNAQcBMB0G
CWCGSAFlAwQBAgQQTJWlSInGNdNmG1IidBl8V4AwXWOuxTazQuEDSv+t/GDwWZ/Zai9tpj1TaW1s
JoIjyFvTiHZ4gNtCHaazSJ0drp0w
"""
)

_AUTH_ENVELOPED = b64decode(
    """
MIIBPAYLKoZIhvcNAQkQARegggErMIIBJwIBADGBt6GBtAIBA6BRoU8wCQYHKoZIzj0CAQNCAARA
GrKoX22tkptn3EL5sGR/XivDizT88ZbhVMYr/MSFQ4oXlPJ+w3A/ZmDyNwgoAZpVvAr6DChmdg3a
9C7at4CCMBgGCSuBBRCGSD8AAjALBglghkgBZQMEAQUwQjBAMCQwDDEKMAgGA1UEAwwBVAIUVKnA
pMmWMXaugsD+CYmUIvD2BIwEGGkOXPf+5wd18HSTsGwi9OW+vhLJkyTlOzBWBgkqhkiG9w0BBwEw
HgYJYIZIAWUDBAEGMBEEDGl8Aoihxb24uBuLHwIBEIApsbzvQOgaoCPSF1uJXRlNj1N6LQfueIOX
Jil9/IBAiLpxA/pQjJQz7pgEEDaK0lSSNivb19EDBZ1/GEU=
"""
)

_PGP_ENCRYPTED = (
    b'Content-Type: multipart/encrypted; protocol="application/pgp-encrypted";'
    b" boundary=B\r\n\r\n--B\r\nContent-Type: application/pgp-encrypted\r\n\r\n"
    b"Version: 1\r\n--B\r\nContent-Type: application/octet-stream\r\n\r\n"
    b"-----BEGIN PGP MESSAGE-----\r\n\r\nhQEMA7\r\n-----END PGP MESSAGE-----\r\n"
    b"--B--\r\n"
)

_NAMED = (
    'application/pkcs7-mime; name="smime.p7m"\r\n'
    'Content-Disposition: attachment; filename="smime.p7m"'
)
_UNNAMED = "application/pkcs7-mime"

_DAMAGED = "has a damaged S/MIME object"
_NO_MESSAGE = "has an S/MIME object that holds no readable message"
_TOO_MANY = "has too many signatures inside each other"
_TOO_MANY_HEADERS = "has too many headers in the signed content"
_TOO_DEEP = "has too many parts inside each other"

_OID_DATA = bytes.fromhex("06092a864886f70d010701")
_OID_SIGNED_DATA = bytes.fromhex("06092a864886f70d010702")


def _mail(entity: bytes) -> bytes:
    return _HEADERS + entity


def _part(data: bytes, content_type: str = _NAMED) -> bytes:
    return (
        f"Content-Type: {content_type}\r\nContent-Transfer-Encoding: base64\r\n\r\n"
    ).encode() + encodebytes(data)


def _convert(
    raw: bytes, name: str = "mail.eml", list_attachments: bool = True
) -> DoclingDocument:
    options = EmailFormatOption(
        backend_options=EmailBackendOptions(list_attachments=list_attachments)
    )
    converter = DocumentConverter(
        allowed_formats=[InputFormat.EMAIL],
        format_options={InputFormat.EMAIL: options},
    )
    return converter.convert(DocumentStream(name=name, stream=BytesIO(raw))).document


def _texts(doc: DoclingDocument) -> list[str]:
    return [item.text for item in doc.texts]


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "docling.backend.email_backend"
    ]


def _element(tag: int, *content: bytes) -> bytes:
    data = b"".join(content)
    if len(data) < 0x80:
        return bytes([tag, len(data)]) + data
    return bytes([tag, 0x84]) + len(data).to_bytes(4, "big") + data


def _signed_data(
    content_info: bytes, digest_algorithms: bytes = _element(0x31)
) -> bytes:
    """Build a CMS object with an empty certificate and without a signature."""
    signed = _element(
        0x30,
        _element(0x02, b"\x01"),
        digest_algorithms,
        content_info,
        _element(0xA0, _element(0x30)),
        _element(0x31),
    )
    return _element(0x30, _OID_SIGNED_DATA, _element(0xA0, signed))


def _content_info(octet_string: bytes) -> bytes:
    return _element(0x30, _OID_DATA, _element(0xA0, octet_string))


def _sign(content: bytes) -> bytes:
    return _signed_data(_content_info(_element(0x04, content)))


_SIGNED_PDF = _sign(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n")
_NESTED_DEEPLY = b"".join(
    b"Content-Type: multipart/mixed; boundary=%d\r\n\r\n--%d\r\n" % (level, level)
    for level in range(2_000)
)


def _unreadable_reason(data: bytes) -> str:
    return read_smime_message(message_from_bytes(_part(data))).unreadable_reason


@pytest.fixture
def default_recursion_limit():
    """Use the limit of a new process. Compiling a PyTorch model raises it."""
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(1_000)
    yield
    sys.setrecursionlimit(limit)


@pytest.mark.parametrize(
    ("data", "content_type"),
    [
        (_SIGNED, _NAMED),
        (_SIGNED_STREAM, _NAMED),
        (_SIGNED, _UNNAMED),
        (_SIGNED, "application/x-pkcs7-mime; smime-type=signed-data"),
        (_SIGNED, 'application/octet-stream; name="SMIME.P7M"'),
    ],
    ids=["der", "stream", "unnamed", "x-pkcs7-mime", "octet-stream"],
)
def test_signed_message_converts_like_the_unsigned_message(
    data: bytes, content_type: str, caplog: pytest.LogCaptureFixture
):
    """The text, the calendar and the attachment names come from the signed content."""
    signed = _convert(_mail(_part(data, content_type)))
    unsigned = _convert(_mail(_ENTITY))

    assert _texts(signed)[:5] == [*_HEADER_TEXTS, _TEXT]
    assert "Handover" in _texts(signed)
    assert _texts(signed)[-1] == "contract.pdf (application/pdf)"
    signed.origin = unsigned.origin
    assert signed == unsigned
    assert _warnings(caplog) == []


def test_raw_8bit_character_in_a_header_does_not_stop_the_conversion():
    """Some mail programs write the name of the time zone without an encoding."""
    headers = _HEADERS.replace(b"+0000", b"+0000 (Westeurop\xe4ische Zeit)")

    signed = _convert(headers + _part(_SIGNED))
    unsigned = _convert(headers + _ENTITY)

    assert _texts(signed)[:5] == [*_HEADER_TEXTS, _TEXT]
    signed.origin = unsigned.origin
    assert signed == unsigned


@pytest.mark.parametrize(
    "entity",
    [
        _part(_ENVELOPED, _NAMED),
        _part(_ENVELOPED, _UNNAMED),
        _part(_AUTH_ENVELOPED, _NAMED),
        _part(_AUTH_ENVELOPED, _UNNAMED),
        _part(_sign(_part(_ENVELOPED, _UNNAMED))),
        _PGP_ENCRYPTED,
    ],
    ids=[
        "enveloped",
        "enveloped-unnamed",
        "auth-enveloped",
        "auth-enveloped-unnamed",
        "signed-around-encrypted",
        "pgp",
    ],
)
def test_encrypted_message_keeps_the_headers_and_warns_once(
    entity: bytes, caplog: pytest.LogCaptureFixture
):
    """No raw byte of the encrypted content reaches the document."""
    doc = _convert(_mail(entity), name="secret.eml", list_attachments=False)

    assert _texts(doc) == _HEADER_TEXTS
    assert _warnings(caplog) == [
        "Converted only the headers of secret.eml: the message is encrypted."
    ]


@pytest.mark.parametrize(
    "content_type",
    ['application/pkcs7-mime; name="contract.pdf.p7m"', _UNNAMED],
    ids=["named", "unnamed"],
)
def test_signed_file_as_the_whole_mail_does_not_become_the_body(content_type: str):
    doc = _convert(_mail(_part(_SIGNED_PDF, content_type)), list_attachments=False)

    assert _texts(doc) == _HEADER_TEXTS


@pytest.mark.parametrize(
    ("data", "name"),
    [(_ENVELOPED, "smime.p7m"), (_SIGNED_PDF, "contract.pdf.p7m")],
    ids=["encrypted", "signed-file"],
)
def test_object_with_a_file_name_is_in_the_attachment_list(data: bytes, name: str):
    """The list still shows an object whose content is not converted."""
    entity = _part(data, f'application/pkcs7-mime; name="{name}"')

    doc = _convert(_mail(entity))

    assert _texts(doc) == [
        *_HEADER_TEXTS,
        "Attachments",
        f"{name} (application/pkcs7-mime)",
    ]


def test_signed_message_that_is_attached_stays_an_attachment():
    mixed = (
        b"Content-Type: multipart/mixed; boundary=M\r\n\r\n"
        b"--M\r\nContent-Type: text/plain\r\n\r\nSee the file.\r\n--M\r\n"
        + _part(_SIGNED, 'application/pkcs7-mime; name="other.p7m"')
        + b"--M--\r\n"
    )

    doc = _convert(_mail(mixed))

    assert _texts(doc) == [
        *_HEADER_TEXTS,
        "See the file.",
        "Attachments",
        "other.p7m (application/pkcs7-mime)",
    ]


def test_mail_of_an_unknown_type_keeps_its_text(caplog: pytest.LogCaptureFixture):
    """Only a file name that ends in .p7m makes unknown data an S/MIME object."""
    entity = b"Content-Type: application/octet-stream\r\n\r\nPlain text\r\n"

    doc = _convert(_mail(entity))

    assert _texts(doc) == [*_HEADER_TEXTS, "Plain text"]
    assert _warnings(caplog) == []


@pytest.mark.parametrize(
    "name",
    [b"name*=a\0b''scan.pdf", b"name*=utf-8''scan.pdf; name*0=scan.pdf"],
    ids=["nul-character", "two-forms"],
)
def test_message_with_an_unreadable_file_name_is_not_changed(name: bytes):
    """The email package raises an error for these names, or did in older versions."""
    header = b"Content-Type: application/octet-stream; " + name
    message = message_from_bytes(header + b"\r\n\r\nPlain text\r\n")

    assert read_smime_message(message) == (message, "")


def test_headers_inside_the_signature_do_not_replace_the_outer_headers():
    inner = b"Subject: Inner\r\nFrom: inner@example.com\r\n" + _ENTITY

    doc = _convert(_mail(_part(_sign(inner))))

    assert _texts(doc)[:5] == [*_HEADER_TEXTS, _TEXT]


def test_signed_text_does_not_get_the_headers_of_the_object_around_it():
    """The outer encoding and file name describe the S/MIME object, not the text."""
    entity = b"Content-Type: text/plain\r\n\r\nOnly text\r\n"

    doc = _convert(_mail(_part(_sign(entity))))

    assert _texts(doc) == [*_HEADER_TEXTS, "Only text"]


def test_calendar_with_an_unusable_charset_does_not_stop_the_conversion():
    """Python has a text encoding "undefined" that raises an error for any text."""
    entity = _ENTITY.replace(b"text/calendar;", b"text/calendar; charset=undefined;")

    signed = _convert(_mail(_part(_sign(entity))))
    unsigned = _convert(_mail(entity))

    assert _texts(signed) == [
        *_HEADER_TEXTS,
        _TEXT,
        "Attachments",
        "invite.ics (text/calendar)",
        "contract.pdf (application/pdf)",
    ]
    signed.origin = unsigned.origin
    assert signed == unsigned


@pytest.mark.parametrize(
    ("layers", "reason"), [(1, ""), (5, ""), (6, _TOO_MANY), (300, _TOO_MANY)]
)
def test_number_of_signatures_inside_each_other_is_limited(layers: int, reason: str):
    """Each layer costs few bytes, so without a limit the time grows with the square."""
    content = _ENTITY
    for _ in range(layers):
        content = (
            b"Content-Type: application/pkcs7-mime\r\n"
            b"Content-Transfer-Encoding: binary\r\n\r\n"
        ) + _sign(content)

    result = read_smime_message(message_from_bytes(content))

    assert result.unreadable_reason == reason
    assert result.message.is_multipart() is (not reason)


@pytest.mark.parametrize(("count", "reason"), [(1_000, ""), (1_001, _TOO_MANY_HEADERS)])
def test_number_of_headers_in_the_signed_content_is_limited(count: int, reason: str):
    """Removing one header reads all of them, so the time grows with the square."""
    others = b"".join(b"X-%d: 1\r\n" % number for number in range(count - 1))

    assert _unreadable_reason(_sign(others + _ENTITY)) == reason


@pytest.mark.usefixtures("default_recursion_limit")
def test_signed_content_with_too_many_parts_inside_each_other_is_reported():
    """The email package is recursive, so it cannot read such a message."""
    assert _unreadable_reason(_sign(_NESTED_DEEPLY)) == _TOO_DEEP


@pytest.mark.parametrize(
    "octet_string",
    [
        b"\x24\x80" + _element(4, _ENTITY[:9]) + _element(4, _ENTITY[9:]) + b"\0\0",
        _element(0x24, _element(4, _ENTITY[:9]), _element(4, _ENTITY[9:])),
    ],
    ids=["open-length", "known-length"],
)
def test_content_in_chunks_is_joined(octet_string: bytes):
    data = _signed_data(_content_info(octet_string))

    result = read_smime_message(message_from_bytes(_part(data)))

    assert result.unreadable_reason == ""
    assert result.message.as_bytes() == message_from_bytes(_ENTITY).as_bytes()


def test_elements_nested_deeply_before_the_content_are_skipped():
    depth = 20_000
    algorithms = b"\x31\x80" + b"\x30\x80" * depth + b"\0\0" * depth + b"\0\0"

    data = _signed_data(_content_info(_element(4, _ENTITY)), algorithms)

    assert _unreadable_reason(data) == ""


def test_every_cut_off_object_is_reported_as_damaged():
    reasons = {_unreadable_reason(_SIGNED[:size]) for size in range(len(_SIGNED))}

    assert reasons == {_DAMAGED}


def test_cut_off_stream_is_read_only_when_its_content_is_complete():
    complete = _SIGNED_STREAM.index(_ENTITY) + len(_ENTITY) + 2

    for size in range(len(_SIGNED_STREAM)):
        expected = "" if size >= complete else _DAMAGED
        assert _unreadable_reason(_SIGNED_STREAM[:size]) == expected


@pytest.mark.parametrize(
    "data",
    [
        b"\x30\xff" + b"\xff" * 127,
        b"\x30\x84\xff\xff\xff\xff" + _SIGNED[4:],
        b"\x30\x80\x06\x80" + _SIGNED[6:],
        b"\x31" + _SIGNED[1:],
        _signed_data(_content_info(b"\x04\x7f" + b"x")),
        _signed_data(_content_info(_element(0x30, _element(4, _ENTITY)))),
        _signed_data(_content_info(b"\x04\x80" + _ENTITY + b"\0\0")),
        _signed_data(_content_info(b"\x24\x80\x02\x01A\0\0")),
        _signed_data(_content_info(b"\x24\x80\x24\x03\x04\x01A\0\0")),
        _signed_data(_content_info(b"\x24\x80\x04\x80A\0\0\0\0")),
    ],
    ids=[
        "length-of-127-bytes",
        "length-of-4-gigabytes",
        "type-with-open-length",
        "no-sequence",
        "content-longer-than-data",
        "content-is-no-octet-string",
        "octet-string-with-open-length",
        "chunk-is-no-octet-string",
        "chunk-inside-chunk",
        "chunk-with-open-length",
    ],
)
def test_malformed_object_is_reported_as_damaged(data: bytes):
    assert _unreadable_reason(data) == _DAMAGED


@pytest.mark.parametrize(
    "data",
    [
        _signed_data(_element(0x30, _OID_DATA)),
        _signed_data(b"\x30\x80" + _OID_DATA + b"\0\0"),
        _content_info(_element(4, _ENTITY)),
        _sign(b""),
        _sign(b"Text without a header"),
    ],
    ids=[
        "certificates-only",
        "certificates-only-open-length",
        "other-type",
        "empty",
        "no-header",
    ],
)
def test_object_without_a_message_is_reported(data: bytes):
    assert _unreadable_reason(data) == _NO_MESSAGE


@pytest.mark.parametrize(
    "boundary",
    [b"boundary*=a\0b''B", b"boundary*=utf-8''B; boundary*0=B"],
    ids=["nul-character", "two-forms"],
)
def test_damaged_boundary_in_the_signed_content_raises_no_error(boundary: bytes):
    """The email package raises an error for these values, or did in older versions."""
    entity = _ENTITY.replace(b"boundary=B", boundary)

    assert _unreadable_reason(_sign(entity)) in ("", _NO_MESSAGE)


def test_signed_message_gets_the_class_of_the_input_message():
    """The class of mailparser accepts headers for which Message raises an error."""

    class MailParserMessage(Message):
        pass

    message = message_from_bytes(_part(_SIGNED), _class=MailParserMessage)

    parts = list(read_smime_message(message).message.walk())

    assert [type(part) for part in parts] == [MailParserMessage] * 4


def _storage(
    path: str,
    header_size: int,
    properties: dict[int, str | bytes | None],
    children: tuple[Storage, ...] = (),
) -> Storage:
    """Build the storage of an Outlook object. None is a value whose stream is lost."""
    table = bytearray(header_size)
    streams = []
    for prop_id, value in properties.items():
        prop_type = 0x001F if isinstance(value, str) else 0x0102
        data = value.encode("utf-16-le") if isinstance(value, str) else value
        table += struct.pack("<HHIII", prop_type, prop_id, 0, len(data or b""), 0)
        if data is not None:
            name = f"{path}/__substg1.0_{prop_id:04X}{prop_type:04X}"
            streams.append(Stream(name, data))
    streams.append(Stream(f"{path}/__properties_version1.0", bytes(table)))
    return Storage(path, tuple(streams), children)


@pytest.fixture
def convert_msg(monkeypatch: pytest.MonkeyPatch):
    """Convert an Outlook message from its class, its attachments and its body."""

    def convert(
        message_class: str,
        attachments: list[dict[int, str | bytes | None]],
        body: str | None = None,
    ) -> DoclingDocument:
        properties: dict[int, str | bytes | None] = {
            0x001A: message_class,
            0x0037: "Contract Müller",
            0x0C1A: "Alice",
            0x5D01: "alice@example.com",
        }
        if body is not None:
            properties[0x1000] = body
        storages = tuple(
            _storage(f"__attach_version1.0_#{index:08X}", 8, attachment)
            for index, attachment in enumerate(attachments)
        )
        message = OxMsgMessage(_storage("", 32, properties, storages))
        monkeypatch.setattr(OxMsgMessage, "load", lambda _: message)
        return _convert(bytes.fromhex("d0cf11e0a1b11ae1"), name="mail.msg")

    return convert


def _attachment(
    data: bytes | None, mime_type: str | None, name: str = "smime.p7m"
) -> dict[int, str | bytes | None]:
    attachment: dict[int, str | bytes | None] = {0x3701: data, 0x3707: name}
    if mime_type is not None:
        attachment[0x370E] = mime_type
    return attachment


def _clear_sign(entity: bytes) -> bytes:
    return (
        b"Content-Type: multipart/signed; boundary=S;\r\n"
        b' protocol="application/pkcs7-signature"; micalg=sha-256\r\n\r\n--S\r\n'
        + entity
        + b"\r\n--S\r\nContent-Type: application/pkcs7-signature; name=smime.p7s\r\n"
        b"Content-Transfer-Encoding: base64\r\n\r\nMIAG\r\n--S--\r\n"
    )


_CLEAR_SIGNED = _clear_sign(_ENTITY)
_FIRST_PART = _CLEAR_SIGNED.index(_ENTITY)
_MSG_HEADER_TEXTS = ["Contract Müller", "From: Alice <alice@example.com>"]


@pytest.mark.parametrize(
    ("message_class", "mime_type"),
    [
        ("IPM.Note.SMIME", "application/x-pkcs7-mime"),
        ("IPM.Note.SMIME", "application/octet-stream"),
        ("ipm.note.smime\x00", None),
    ],
)
def test_msg_with_wrapped_signature_reads_the_signed_message(
    convert_msg, message_class: str, mime_type: str | None
):
    """Outlook stores no body for such a message, only one attachment."""
    texts = _texts(convert_msg(message_class, [_attachment(_SIGNED, mime_type)]))

    assert texts[:3] == [*_MSG_HEADER_TEXTS, _TEXT]
    assert "Handover" in texts
    assert texts[-1] == "contract.pdf (application/pdf)"


@pytest.mark.parametrize(
    "message_class", ["IPM.Note.SMIME.MultipartSigned", "IPM.Note.SMIME"]
)
@pytest.mark.parametrize(
    "repeated", [b"", b"MIME-Version: 1.0\r\nSubject: Contract Mueller\r\n"]
)
def test_msg_with_clear_signature_lists_the_real_attachments(
    convert_msg, message_class: str, repeated: bytes
):
    """The attachment is the signed MIME entity, which can repeat message headers."""
    attachment = _attachment(repeated + _CLEAR_SIGNED, "multipart/signed")

    texts = _texts(convert_msg(message_class, [attachment], body="Copy of the text"))

    subject = "Contract Mueller" if repeated else "Contract Müller"
    assert texts[:3] == [subject, _MSG_HEADER_TEXTS[1], _TEXT]
    assert "Handover" in texts
    assert texts[-2:] == [
        "contract.pdf (application/pdf)",
        "smime.p7s (application/pkcs7-signature)",
    ]


@pytest.mark.parametrize(
    ("data", "mime_type", "name", "reason"),
    [
        (_ENVELOPED, "application/pkcs7-mime", "smime.p7m", "is encrypted"),
        (_CLEAR_SIGNED[:60], "multipart/signed", "smime.p7m", _DAMAGED),
        (b"%PDF-1.4", "application/pdf", "report.pdf", _DAMAGED),
    ],
    ids=["encrypted", "cut-off", "other-file"],
)
def test_msg_with_unreadable_content_keeps_its_attachment_and_warns_once(
    convert_msg,
    caplog: pytest.LogCaptureFixture,
    data: bytes,
    mime_type: str,
    name: str,
    reason: str,
):
    doc = convert_msg("IPM.Note.SMIME", [_attachment(data, mime_type, name)])

    assert _texts(doc) == [
        *_MSG_HEADER_TEXTS,
        "Attachments",
        f"{name} ({mime_type})",
    ]
    assert _warnings(caplog) == [
        f"Could not read the S/MIME content of a .msg message: the message {reason}"
    ]


@pytest.mark.parametrize("subtype", ["plain", "html"])
def test_msg_with_its_own_body_shows_the_signed_text(convert_msg, subtype: str):
    entity = f"Content-Type: text/{subtype}\r\n\r\nSigned text\r\n".encode()
    attachment = _attachment(_sign(entity), None)

    texts = _texts(convert_msg("IPM.Note.SMIME", [attachment], body="Own body"))

    assert texts == [*_MSG_HEADER_TEXTS, "Signed text"]


def test_msg_without_a_text_lists_the_signed_file(convert_msg):
    entity = _part(b"%PDF-1.4", "application/pdf; name=contract.pdf")
    attachment = _attachment(_sign(entity), None)

    texts = _texts(convert_msg("IPM.Note.SMIME", [attachment]))

    assert texts == [
        *_MSG_HEADER_TEXTS,
        "Attachments",
        "contract.pdf (application/pdf)",
    ]


@pytest.mark.usefixtures("default_recursion_limit")
@pytest.mark.parametrize(
    "data",
    [
        _ENVELOPED,
        _SIGNED_PDF,
        b"no S/MIME content",
        _ENTITY,
        _clear_sign(_part(_ENVELOPED)),
        _clear_sign(b"Content-Type: text/plain\r\n\r\n \r\n"),
        _clear_sign(_NESTED_DEEPLY),
        _CLEAR_SIGNED.replace(b"boundary=S", b"boundary*=a\0b''S"),
        _CLEAR_SIGNED.replace(b"boundary=S", b"boundary*=utf-8''S; boundary*0=X"),
        _CLEAR_SIGNED[:60],
        _CLEAR_SIGNED[:_FIRST_PART],
        b"",
        None,
    ],
    ids=[
        "encrypted",
        "signed-file",
        "damaged",
        "not-signed",
        "clear-signed-around-encrypted",
        "blank-text",
        "nested-deeply",
        "nul-character-in-boundary",
        "two-forms-of-boundary",
        "cut-off-in-header",
        "cut-off-before-the-text",
        "empty",
        "lost-stream",
    ],
)
def test_msg_keeps_its_own_body_if_the_signed_content_has_no_text(
    convert_msg, data: bytes | None
):
    attachment = _attachment(data, "multipart/signed")

    texts = _texts(convert_msg("IPM.Note.SMIME", [attachment], body="Own body"))

    assert texts == [
        *_MSG_HEADER_TEXTS,
        "Own body",
        "Attachments",
        "smime.p7m (multipart/signed)",
    ]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (b"name=contract.pdf", b"name*=a\0b''contract.pdf"),
        (b"text/calendar;", b"text/calendar; charset*=a\0b''utf-8;"),
        (b"text/plain;", b"text/plain; format*=a\0b''flowed;"),
        (b"text/plain;", b"text/plain; format=flowed; delsp*=a\0b''yes;"),
    ],
    ids=["file-name", "charset", "format", "delsp"],
)
def test_msg_keeps_its_own_body_if_a_header_in_the_signed_content_is_damaged(
    convert_msg, caplog: pytest.LogCaptureFixture, old: bytes, new: bytes
):
    attachment = _attachment(_clear_sign(_ENTITY.replace(old, new)), "multipart/signed")

    texts = _texts(convert_msg("IPM.Note.SMIME", [attachment], body="Own body"))

    assert texts == [
        *_MSG_HEADER_TEXTS,
        "Own body",
        "Attachments",
        "smime.p7m (multipart/signed)",
    ]
    assert [warning.partition(": ")[0] for warning in _warnings(caplog)] == [
        "Could not read the S/MIME content of a .msg message"
    ]


def test_msg_keeps_its_own_body_if_mailparser_cannot_read_the_signed_content(
    convert_msg, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    def raise_error(_: Message):
        raise ValueError("damaged part")

    monkeypatch.setattr(mailparser, "MailParser", raise_error)
    attachment = _attachment(_SIGNED, "application/pkcs7-mime")

    texts = _texts(convert_msg("IPM.Note.SMIME", [attachment], body="Own body"))

    assert texts == [
        *_MSG_HEADER_TEXTS,
        "Own body",
        "Attachments",
        "smime.p7m (application/pkcs7-mime)",
    ]
    assert _warnings(caplog) == [
        "Could not read the S/MIME content of a .msg message: damaged part"
    ]


@pytest.mark.parametrize(
    ("message_class", "names"),
    [("IPM.Note", ["offer.p7m"]), ("IPM.Note.SMIME", ["offer.p7m", "plan.p7m"])],
    ids=["ordinary-class", "two-attachments"],
)
def test_msg_with_signed_files_is_read_as_an_ordinary_message(
    convert_msg, message_class: str, names: list[str]
):
    attachments = [_attachment(_SIGNED, "application/pkcs7-mime", n) for n in names]

    texts = _texts(convert_msg(message_class, attachments, body="See the files."))

    assert texts == [
        *_MSG_HEADER_TEXTS,
        "See the files.",
        "Attachments",
        *(f"{name} (application/pkcs7-mime)" for name in names),
    ]
