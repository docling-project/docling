# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Email body selection when HTML and plain-text parts are not alternatives."""

from email.message import EmailMessage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from io import BytesIO

import pytest

from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.document_converter import DocumentConverter


def _html(text: str) -> MIMEText:
    return MIMEText(f"<html><body><p>{text}</p></body></html>", "html")


def _multipart(subtype: str, *parts: EmailMessage | MIMEText | MIMEMultipart):
    return MIMEMultipart(subtype, _subparts=parts)


def _attached_message(body: MIMEText) -> EmailMessage:
    attachment = EmailMessage()
    attachment["Content-Type"] = "message/rfc822"
    attachment["Content-Disposition"] = "attachment"
    attachment.set_payload([body])
    return attachment


@pytest.mark.parametrize(
    "message, expected",
    [
        pytest.param(
            # Mailman adds the list footer to an HTML message as a separate part.
            _multipart("mixed", _html("Report."), MIMEText("List footer.")),
            ["Report.", "List footer."],
            id="plain-footer-after-html",
        ),
        pytest.param(
            _multipart("mixed", MIMEText("Notice."), _html("Report.")),
            ["Notice.", "Report."],
            id="plain-banner-before-html",
        ),
        pytest.param(
            _multipart(
                "mixed",
                _multipart(
                    "alternative",
                    MIMEText("Plain report."),
                    _multipart("related", _html("HTML report.")),
                ),
                _html("Disclaimer."),
            ),
            ["Plain report.", "Disclaimer."],
            id="html-alternative-is-left-out",
        ),
        pytest.param(
            _multipart(
                "mixed",
                _multipart("alternative", MIMEText(" \n"), _html("Report.")),
                MIMEText("List footer."),
            ),
            ["Report.", "List footer."],
            id="blank-plain-alternative",
        ),
        pytest.param(
            _multipart(
                "mixed", MIMEText("See attached."), _attached_message(_html("Old."))
            ),
            ["See attached."],
            id="html-of-attached-message-is-left-out",
        ),
    ],
)
def test_email_keeps_html_parts_without_a_plain_text_alternative(
    message: MIMEMultipart, expected: list[str]
):
    doc = (
        DocumentConverter(allowed_formats=[InputFormat.EMAIL])
        .convert(DocumentStream(name="mixed.eml", stream=BytesIO(message.as_bytes())))
        .document
    )

    assert [item.text for item in doc.texts] == expected
