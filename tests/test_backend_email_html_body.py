# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Which body the email backend reads: plain text, HTML, or HTML kept in the RTF body."""

from io import BytesIO
from pathlib import Path

from docling.backend.email_backend import EmailDocumentBackend
from docling.datamodel.backend_options import EmailBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument

_TABLE_EMAIL = (
    b"From: Alice <alice@example.com>\r\n"
    b"To: Bob <bob@example.com>\r\n"
    b"Subject: Table\r\n"
    b"MIME-Version: 1.0\r\n"
    b'Content-Type: multipart/alternative; boundary="b"\r\n'
    b"\r\n"
    b"--b\r\n"
    b'Content-Type: text/plain; charset="utf-8"\r\n'
    b"\r\n"
    b"Name\r\n\r\nValue\r\n\r\nSteel\r\n\r\n7850\r\n"
    b"--b\r\n"
    b'Content-Type: text/html; charset="utf-8"\r\n'
    b"\r\n"
    b"<table><tr><th>Name</th><th>Value</th></tr>"
    b"<tr><td>Steel</td><td>7850</td></tr></table>\r\n"
    b"--b--\r\n"
)


def _convert_raw_email(raw: bytes, options: EmailBackendOptions | None = None):
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw),
        format=InputFormat.EMAIL,
        filename="table.eml",
        backend=EmailDocumentBackend,
    )
    return EmailDocumentBackend(
        in_doc=in_doc, path_or_stream=BytesIO(raw), options=options
    ).convert()


def test_email_uses_the_plain_body_by_default():
    markdown = _convert_raw_email(_TABLE_EMAIL).export_to_markdown()

    assert "Steel\n\n7850" in markdown
    assert "| Steel" not in markdown


def test_email_uses_the_html_body_when_prefer_html_is_set():
    markdown = _convert_raw_email(
        _TABLE_EMAIL, EmailBackendOptions(prefer_html=True)
    ).export_to_markdown()

    assert "| Steel  |    7850 |" in markdown


def test_email_prefer_html_falls_back_to_the_plain_body():
    raw = _TABLE_EMAIL.split(b"--b\r\nContent-Type: text/html")[0] + b"--b--\r\n"

    markdown = _convert_raw_email(
        raw, EmailBackendOptions(prefer_html=True)
    ).export_to_markdown()

    assert "Steel\n\n7850" in markdown


def test_msg_reads_the_html_body_from_the_rtf_body():
    # Outlook stored the HTML of this message only in PidTagRtfCompressed.
    in_path = Path("tests/data/email/sources/msg_html_in_rtf.msg")
    in_doc = InputDocument(
        path_or_stream=in_path, format=InputFormat.EMAIL, backend=EmailDocumentBackend
    )

    default = EmailDocumentBackend(in_doc=in_doc, path_or_stream=in_path)
    assert default.mail is not None
    assert default.mail.text_html
    assert (
        "Matériau\n\nMasse volumique (kg/m³)" in default.convert().export_to_markdown()
    )

    preferred = EmailDocumentBackend(
        in_doc=in_doc,
        path_or_stream=in_path,
        options=EmailBackendOptions(prefer_html=True),
    )
    markdown = preferred.convert().export_to_markdown()
    assert "| **Matériau**" in markdown
    assert "| Béton          | 2 300                         | 1,6" in markdown


class _RtfOnlyProperties:
    def __init__(self, rtf: bytes) -> None:
        self.rtf = rtf

    def binary_prop_value(self, prop_id: int) -> bytes | None:
        return self.rtf if prop_id == 0x1009 else None


class _RtfOnlyMessage:
    def __init__(self, rtf: bytes) -> None:
        self.properties = _RtfOnlyProperties(rtf)


def test_msg_skips_an_rtf_body_that_cannot_be_read(caplog):
    # A truncated PidTagRtfCompressed must not fail the conversion: the HTML body is optional.
    message = _RtfOnlyMessage(b"LZFu-too-short")

    with caplog.at_level("WARNING", logger="docling.backend.email_backend"):
        assert EmailDocumentBackend._html_from_rtf_body(message) is None

    assert "Skipped an RTF body that cannot be read" in caplog.text
