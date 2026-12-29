# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Reply-To handling of .eml and Outlook .msg files (#6402)."""

from io import BytesIO
from pathlib import Path

import pytest
from docling_core.types.doc import DoclingDocument, TextItem

from docling.backend.email_backend import EmailDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument

MSG_SIMPLE = Path("tests/data/email/sources/msg_simple.msg")


def _convert(raw_email: bytes, filename: str = "reply_to.eml") -> DoclingDocument:
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_email),
        format=InputFormat.EMAIL,
        filename=filename,
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(raw_email))
    return backend.convert()


def _texts(doc: DoclingDocument) -> list[str]:
    return [item.text for item in doc.texts if isinstance(item, TextItem)]


def test_email_backend_keeps_reply_to():
    """Reply-To says where answers go, so it is kept like the other address headers."""
    raw_email = b"""From: Alice Example <alice@example.com>
To: Bob Example <bob@example.com>
Cc: Carol Example <carol@example.com>
Reply-To: Support Team <support@example.com>, help@example.com
Subject: Reply-To Email
Date: Tue, 20 May 2026 10:30:00 +0000
MIME-Version: 1.0
Content-Type: text/plain; charset="utf-8"

Please reply to the support team.
"""
    assert _texts(_convert(raw_email)) == [
        "Reply-To Email",
        "From: Alice Example <alice@example.com>",
        "To: Bob Example <bob@example.com>",
        "Cc: Carol Example <carol@example.com>",
        "Reply-To: Support Team <support@example.com>, help@example.com",
        "Date: 2026-05-20T10:30:00+00:00",
        "Please reply to the support team.",
    ]


def test_msg_keeps_reply_to_from_transport_headers():
    """A received .msg keeps Reply-To from its original RFC 822 headers."""
    from unittest.mock import PropertyMock, patch

    from oxmsg import Message as OxMsgMessage

    headers = PropertyMock(
        return_value={
            "From": "Alice Example <alice@example.com>",
            "reply-to": "Support Team <support@example.com>,\r\n help@example.com\x00",
        }
    )
    with patch.object(OxMsgMessage, "message_headers", headers):
        rfc822, _ = EmailDocumentBackend._msg_to_rfc822_bytes(MSG_SIMPLE.read_bytes())

    texts = _texts(_convert(rfc822, filename="reply_to.msg"))

    assert "Reply-To: Support Team <support@example.com>, help@example.com" in texts


def test_msg_without_transport_headers_has_no_reply_to():
    """A .msg without transport headers (e.g. a draft) gets no Reply-To line."""
    rfc822, _ = EmailDocumentBackend._msg_to_rfc822_bytes(MSG_SIMPLE.read_bytes())

    texts = _texts(_convert(rfc822, filename="simple.msg"))

    assert not any(text.startswith("Reply-To:") for text in texts)


def test_msg_loads_when_transport_headers_fail_to_decode():
    """Undecodable transport headers drop Reply-To but keep the message."""
    from unittest.mock import PropertyMock, patch

    from oxmsg import Message as OxMsgMessage

    headers = PropertyMock(
        side_effect=UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
    )
    with patch.object(OxMsgMessage, "message_headers", headers):
        rfc822, _ = EmailDocumentBackend._msg_to_rfc822_bytes(MSG_SIMPLE.read_bytes())

    markdown = _convert(rfc822, filename="simple.msg").export_to_markdown()

    assert "Reply-To:" not in markdown
    assert "Hello Bob" in markdown


@pytest.mark.parametrize(
    "reply_to",
    [
        'help@example.com, "',
        ":;[(",
        "=?utf-8?Q?Support=0D=0A?= <help@example.com>",
    ],
    ids=["open-quote", "broken-group", "encoded-line-break"],
)
def test_msg_loads_when_reply_to_is_malformed(reply_to: str):
    """A Reply-To the header parser rejects is dropped, not the whole message."""
    from unittest.mock import PropertyMock, patch

    from oxmsg import Message as OxMsgMessage

    headers = PropertyMock(return_value={"Reply-To": reply_to})
    with patch.object(OxMsgMessage, "message_headers", headers):
        rfc822, _ = EmailDocumentBackend._msg_to_rfc822_bytes(MSG_SIMPLE.read_bytes())

    markdown = _convert(rfc822, filename="simple.msg").export_to_markdown()

    assert "Reply-To:" not in markdown
    assert "Hello Bob" in markdown
