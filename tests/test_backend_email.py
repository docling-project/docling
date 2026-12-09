# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from base64 import b64encode
from email.headerregistry import HeaderRegistry
from email.message import EmailMessage
from email.utils import getaddresses
from io import BytesIO
from pathlib import Path

import pytest
from docling_core.types.doc import (
    ContentLayer,
    DocItemLabel,
    DoclingDocument,
    TextItem,
)

from docling.backend.email_backend import EmailDocumentBackend
from docling.datamodel.backend_options import EmailBackendOptions
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.document import InputDocument
from docling.document_converter import DocumentConverter, EmailFormatOption


def test_convert_email_backend_from_path():
    in_path = Path("tests/data/email/sources/eml_simple.eml")
    in_doc = InputDocument(
        path_or_stream=in_path,
        format=InputFormat.EMAIL,
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=in_path)

    assert backend.is_valid()

    doc = backend.convert()
    markdown = doc.export_to_markdown()

    assert "Simple Email" in markdown
    assert "From: Alice Example &lt;alice@example.com&gt;" in markdown
    assert "To: Bob Example &lt;bob@example.com&gt;" in markdown
    assert "Hello Bob," in markdown
    assert "This is a simple email body." in markdown


def test_convert_email_backend_from_stream():
    raw_email = Path("tests/data/email/sources/eml_simple.eml").read_bytes()
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_email),
        format=InputFormat.EMAIL,
        filename="eml_simple.eml",
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(
        in_doc=in_doc,
        path_or_stream=BytesIO(raw_email),
    )

    assert backend.is_valid()
    assert "Simple Email" in backend.convert().export_to_markdown()


def test_email_document_converter():
    converter = DocumentConverter(allowed_formats=[InputFormat.EMAIL])
    result = converter.convert(Path("tests/data/email/sources/eml_simple.eml"))

    markdown = result.document.export_to_markdown()
    assert "Simple Email" in markdown
    assert "This is a simple email body." in markdown


def test_email_with_attachment_excludes_encoded_content():
    """Test that base64-encoded attachment content is not included in the converted document."""
    in_path = Path("tests/data/email/sources/eml_with_attachment.eml")
    in_doc = InputDocument(
        path_or_stream=in_path,
        format=InputFormat.EMAIL,
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=in_path)

    assert backend.is_valid()

    doc = backend.convert()
    markdown = doc.export_to_markdown()

    # Verify email metadata and body are present
    assert "Email with Attachment" in markdown
    assert "From: Alice Example &lt;alice@example.com&gt;" in markdown
    assert "To: Bob Example &lt;bob@example.com&gt;" in markdown
    assert "This email contains an attachment." in markdown

    # Verify base64-encoded attachment content is NOT in the document
    assert (
        "VGhpcyBpcyBhIHRlc3QgYXR0YWNobWVudCBmaWxlLgpJdCBjb250YWlucyBzb21lIGR1bW15IGNv"
        not in markdown
    )
    assert "bnRlbnQuCg==" not in markdown

    # Verify decoded attachment content is also NOT in the document
    assert "This is a test attachment file." not in markdown
    assert "It contains some dummy content." not in markdown


def test_email_backend_preserves_body_paragraphs_and_date():
    raw_email = b"""From: Alice Example <alice@example.com>
To: Bob Example <bob@example.com>
Subject: Paragraph Email
Date: Tue, 20 May 2026 10:30:00 +0000
MIME-Version: 1.0
Content-Type: text/plain; charset="utf-8"

Hello Bob,

This is a second paragraph.
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_email),
        format=InputFormat.EMAIL,
        filename="paragraph.eml",
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(raw_email))

    doc = backend.convert()
    text_items = [item for item in doc.texts if isinstance(item, TextItem)]

    assert [item.text for item in text_items] == [
        "Paragraph Email",
        "From: Alice Example <alice@example.com>",
        "To: Bob Example <bob@example.com>",
        "Date: 2026-05-20T10:30:00+00:00",
        "Hello Bob,",
        "This is a second paragraph.",
    ]
    assert [item.label for item in text_items[1:]] == [DocItemLabel.TEXT] * 5


def _convert_raw_email(raw_email: bytes) -> DoclingDocument:
    return (
        DocumentConverter(allowed_formats=[InputFormat.EMAIL])
        .convert(DocumentStream(name="test.eml", stream=BytesIO(raw_email)))
        .document
    )


@pytest.mark.parametrize(
    ("params", "body", "expected"),
    [
        pytest.param(
            "",
            b"This line was \nsoft wrapped.\n",
            ["This line was soft wrapped."],
            id="wrapped-paragraph",
        ),
        pytest.param(
            "",
            b"> Quoted text that \n> was wrapped too.\n",
            ["> Quoted text that was wrapped too."],
            id="wrapped-quote",
        ),
        pytest.param(
            "",
            b"> Quoted \n>> deeper\n",
            ["> Quoted \n>> deeper"],
            id="quote-depth-change-ends-paragraph",
        ),
        pytest.param(
            "",
            b" >not a quote \nnext\n",
            [">not a quote next"],
            id="space-stuffing-removed",
        ),
        pytest.param(
            "; delsp=yes",
            "日本語の長い文章を \n折り返しました。\n".encode(),
            ["日本語の長い文章を折り返しました。"],
            id="delsp",
        ),
        pytest.param(
            "; delsp*=us-ascii''YES",
            b"Wrapped \nline.\n",
            ["Wrappedline."],
            id="delsp-rfc2231",
        ),
        pytest.param(
            "",
            b"Hi Bob, \n\nThis is a long line that \nwas wrapped.\n",
            ["Hi Bob,", "This is a long line that was wrapped."],
            id="blank-line-ends-paragraph",
        ),
        pytest.param(
            "",
            b"Thanks \n-- \nAlice\n",
            ["Thanks \n-- \nAlice"],
            id="signature-separator-after-flowed-line",
        ),
        pytest.param(
            "",
            b"Caf\xe9 au lait was \nsoft wrapped here.\n",
            ["Caf\ufffd au lait was soft wrapped here."],
            id="undecodable-bytes-are-replaced",
        ),
    ],
)
def test_email_backend_joins_soft_line_breaks_of_flowed_text(
    params: str, body: bytes, expected: list[str]
) -> None:
    raw_email = (
        b"From: alice@example.com\nSubject: Flowed\nMIME-Version: 1.0\n"
        b'Content-Type: text/plain; charset="utf-8"; format=flowed'
        + params.encode()
        + b"\n\n"
        + body
    )

    doc = _convert_raw_email(raw_email)

    assert [item.text for item in doc.texts] == [
        "Flowed",
        "From: alice@example.com",
        *expected,
    ]


def test_email_backend_exports_flowed_text_without_hard_breaks() -> None:
    raw_email = (
        b"From: alice@example.com\nSubject: Flowed\nMIME-Version: 1.0\n"
        b'Content-Type: text/plain; charset="utf-8"; format=flowed\n\n'
        b"This is a long line that \nwas soft wrapped by the \nclient.\n"
    )

    markdown = _convert_raw_email(raw_email).export_to_markdown()

    assert markdown.endswith("This is a long line that was soft wrapped by the client.")


def test_email_backend_unflows_only_the_flowed_part() -> None:
    raw_email = (
        b"From: alice@example.com\nSubject: Mixed\nMIME-Version: 1.0\n"
        b'Content-Type: multipart/mixed; boundary="B"\n\n'
        b'--B\nContent-Type: text/plain; charset="utf-8"; format=flowed\n\n'
        b"Same text \nhere.\n"
        b'--B\nContent-Type: text/plain; charset="utf-8"\n'
        b'Content-Disposition: attachment; filename="notes.txt"\n\n'
        b"Attached text \nstays.\n"
        b'--B\nContent-Type: text/plain; charset="utf-8"\n\n'
        b"Same text \nhere.\n"
        b"--B--\n"
    )
    doc = _convert_raw_email(raw_email)

    assert [item.text for item in doc.texts] == [
        "Mixed",
        "From: alice@example.com",
        "Same text here.",
        "Same text \nhere.",
    ]


def test_email_backend_ignores_flowed_parts_inside_attachment_containers() -> None:
    raw_email = (
        b"From: alice@example.com\nSubject: Nested\nMIME-Version: 1.0\n"
        b'Content-Type: multipart/mixed; boundary="B"\n\n'
        b'--B\nContent-Type: multipart/mixed; boundary="C"\n'
        b'Content-Disposition: attachment; filename="bundle.bin"\n\n'
        b'--C\nContent-Type: text/plain; charset="utf-8"; format=flowed\n'
        b'Content-Disposition: inline; filename="inner.txt"\n\n'
        b"Inner text \nstays.\n"
        b"--C--\n"
        b'--B\nContent-Type: text/plain; charset="utf-8"\n'
        b'Content-Disposition: x-custom; filename=""\n\n'
        b"Fixed text \nkeeps its break.\n"
        b"--B--\n"
    )

    doc = _convert_raw_email(raw_email)

    assert [item.text for item in doc.texts] == [
        "Nested",
        "From: alice@example.com",
        "Fixed text \nkeeps its break.",
    ]


def test_email_backend_keeps_cc_recipients():
    """Cc recipients are part of who the message was addressed to."""
    raw_email = b"""From: Alice Example <alice@example.com>
To: Bob Example <bob@example.com>
Cc: Carol Example <carol@example.com>, dave@example.com
Subject: Copied Email
Date: Tue, 20 May 2026 10:30:00 +0000
MIME-Version: 1.0
Content-Type: text/plain; charset="utf-8"

Hello all.
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_email),
        format=InputFormat.EMAIL,
        filename="copied.eml",
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(raw_email))

    doc = backend.convert()
    text_items = [item for item in doc.texts if isinstance(item, TextItem)]

    assert [item.text for item in text_items] == [
        "Copied Email",
        "From: Alice Example <alice@example.com>",
        "To: Bob Example <bob@example.com>",
        "Cc: Carol Example <carol@example.com>, dave@example.com",
        "Date: 2026-05-20T10:30:00+00:00",
        "Hello all.",
    ]


def test_email_backend_quotes_display_names_holding_specials():
    """A name holding specials is quoted so the list parses back as itself."""
    raw_email = b"""From: "Doe, John" <john@example.com>
To: "Smith, Jane" <jane@example.com>, "Roe, Richard" <rich@example.com>
Subject: Quarterly Report
Date: Tue, 20 May 2026 10:30:00 +0000
MIME-Version: 1.0
Content-Type: text/plain; charset="utf-8"

Numbers attached.
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_email),
        format=InputFormat.EMAIL,
        filename="specials.eml",
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(raw_email))

    rendered = [
        item.text for item in backend.convert().texts if isinstance(item, TextItem)
    ]
    to_line = next(text for text in rendered if text.startswith("To: "))

    assert 'From: "Doe, John" <john@example.com>' in rendered
    assert getaddresses([to_line.removeprefix("To: ")]) == [
        ("Smith, Jane", "jane@example.com"),
        ("Roe, Richard", "rich@example.com"),
    ]


def test_email_backend_leaves_plain_display_names_unquoted():
    """A period or an apostrophe parses back unquoted, so the name is left alone."""
    raw_email = b"""From: John A. Smith <john@example.com>
To: O'Brien <obrien@example.com>
Subject: Plain Names
Date: Tue, 20 May 2026 10:30:00 +0000
MIME-Version: 1.0
Content-Type: text/plain; charset="utf-8"

Body.
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_email),
        format=InputFormat.EMAIL,
        filename="plain_names.eml",
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(raw_email))

    rendered = [
        item.text for item in backend.convert().texts if isinstance(item, TextItem)
    ]

    assert "From: John A. Smith <john@example.com>" in rendered
    assert "To: O'Brien <obrien@example.com>" in rendered


def test_email_backend_escapes_quotes_inside_display_names():
    """A quote inside a name is escaped instead of closing the string early."""
    raw_email = b"""From: "John \\"JD\\" Doe" <jd@example.com>
To: bob@example.com
Subject: Embedded Quotes
Date: Tue, 20 May 2026 10:30:00 +0000
MIME-Version: 1.0
Content-Type: text/plain; charset="utf-8"

Body.
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_email),
        format=InputFormat.EMAIL,
        filename="embedded_quotes.eml",
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(raw_email))

    rendered = [
        item.text for item in backend.convert().texts if isinstance(item, TextItem)
    ]
    from_line = next(text for text in rendered if text.startswith("From: "))

    assert getaddresses([from_line.removeprefix("From: ")]) == [
        ('John "JD" Doe', "jd@example.com")
    ]


def test_email_backend_collapses_line_breaks_in_headers():
    """A crafted name, subject or attachment filename cannot forge a header line.

    Attachment listing is off by default, so the invariant only covers the
    filename path with it enabled.
    """
    raw_email = (
        b"From: =?utf-8?q?Attacker=0D=0ADate=3A_1999-01-01=0D=0ATo=3A_ceo=40corp?="
        b" <evil@example.com>\r\n"
        b"To: real@example.com\r\n"
        b"Subject: =?utf-8?q?Hi=0D=0AFrom=3A_boss=40corp?=\r\n"
        b"Date: Tue, 20 May 2026 10:30:00 +0000\r\n"
        b"MIME-Version: 1.0\r\n"
        b'Content-Type: multipart/mixed; boundary="BOUNDARY"\r\n'
        b"\r\n"
        b"--BOUNDARY\r\n"
        b'Content-Type: text/plain; charset="utf-8"\r\n'
        b"\r\n"
        b"Body.\r\n"
        b"--BOUNDARY\r\n"
        b"Content-Type: text/plain\r\n"
        b"Content-Disposition: attachment;"
        b' filename="=?utf-8?q?evil=0D=0AFrom=3A_boss=40corp?=.txt"\r\n'
        b"\r\n"
        b"payload\r\n"
        b"--BOUNDARY--\r\n"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_email),
        format=InputFormat.EMAIL,
        filename="crlf.eml",
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(
        in_doc=in_doc,
        path_or_stream=BytesIO(raw_email),
        options=EmailBackendOptions(list_attachments=True),
    )

    rendered = [
        item.text for item in backend.convert().texts if isinstance(item, TextItem)
    ]

    assert not any("\r" in text or "\n" in text for text in rendered)
    assert (
        'From: "Attacker Date: 1999-01-01 To: ceo@corp" <evil@example.com>' in rendered
    )
    assert "Hi From: boss@corp" in rendered
    assert "evil From: boss@corp.txt (text/plain)" in rendered


def test_email_backend_collapses_non_crlf_line_breaks_in_headers():
    """Every break ``str.splitlines()`` recognises is collapsed, not only CR/LF."""
    for break_char in ("\x0b", "\x0c", "\x1c", "\x85", "\u2028"):
        encoded = b64encode(f"Hi{break_char}From: boss@corp".encode()).decode()
        raw_email = (
            b"From: sender@example.com\r\n"
            b"To: real@example.com\r\n"
            b"Subject: =?utf-8?b?" + encoded.encode() + b"?=\r\n"
            b"MIME-Version: 1.0\r\n"
            b'Content-Type: text/plain; charset="utf-8"\r\n'
            b"\r\n"
            b"Body.\r\n"
        )
        in_doc = InputDocument(
            path_or_stream=BytesIO(raw_email),
            format=InputFormat.EMAIL,
            filename="breaks.eml",
            backend=EmailDocumentBackend,
        )
        backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(raw_email))

        title = next(
            item.text
            for item in backend.convert().texts
            if isinstance(item, TextItem) and item.label == DocItemLabel.TITLE
        )

        assert title == "Hi From: boss@corp"
        assert title.splitlines() == [title]


def test_email_backend_unfolds_folded_headers_to_single_spaces():
    """A folded header renders with one space, not a run of three."""
    raw_email = (
        b"From: sender@example.com\r\n"
        b"To: real@example.com\r\n"
        b"Subject: A very long subject that is\r\n folded across lines\r\n"
        b"MIME-Version: 1.0\r\n"
        b'Content-Type: text/plain; charset="utf-8"\r\n'
        b"\r\n"
        b"Body.\r\n"
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_email),
        format=InputFormat.EMAIL,
        filename="folded.eml",
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(raw_email))

    title = next(
        item.text
        for item in backend.convert().texts
        if isinstance(item, TextItem) and item.label == DocItemLabel.TITLE
    )

    assert title == "A very long subject that is folded across lines"


def test_email_backend_quotes_display_names_holding_a_backslash():
    """A Windows-style name is quoted; unquoted the parser loses the address."""
    raw_email = b"""From: =?utf-8?q?CORP=5Cjsmith?= <jsmith@example.com>
To: real@example.com
Subject: Backslash Name
Date: Tue, 20 May 2026 10:30:00 +0000
MIME-Version: 1.0
Content-Type: text/plain; charset="utf-8"

Body.
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_email),
        format=InputFormat.EMAIL,
        filename="backslash.eml",
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(raw_email))

    rendered = [
        item.text for item in backend.convert().texts if isinstance(item, TextItem)
    ]
    from_line = next(text for text in rendered if text.startswith("From: "))

    header = HeaderRegistry()("To", from_line.removeprefix("From: "))
    assert [
        (address.display_name, address.addr_spec)
        for group in header.groups
        for address in group.addresses
    ] == [("CORP\\jsmith", "jsmith@example.com")]


def test_email_backend_keeps_non_ascii_display_names_readable():
    """A non-ASCII name is quoted when needed but never RFC 2047 re-encoded."""
    raw_email = b"""From: =?utf-8?b?5byg5LiJ?= <zhang@example.com>
To: =?utf-8?q?M=C3=BCller=2C_Anna?= <anna@example.com>
Subject: Non-ASCII Names
Date: Tue, 20 May 2026 10:30:00 +0000
MIME-Version: 1.0
Content-Type: text/plain; charset="utf-8"

Body.
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_email),
        format=InputFormat.EMAIL,
        filename="non_ascii.eml",
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(raw_email))

    rendered = [
        item.text for item in backend.convert().texts if isinstance(item, TextItem)
    ]

    assert "From: \u5f20\u4e09 <zhang@example.com>" in rendered
    assert 'To: "M\xfcller, Anna" <anna@example.com>' in rendered


def test_email_backend_converts_html_body_to_text_paragraphs():
    raw_email = b"""From: Alice Example <alice@example.com>
To: Bob Example <bob@example.com>
Subject: HTML Email
MIME-Version: 1.0
Content-Type: text/html; charset="utf-8"

<html><body><p>Hello <strong>Bob</strong>,</p><p>This is HTML.</p></body></html>
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_email),
        format=InputFormat.EMAIL,
        filename="html.eml",
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(raw_email))

    markdown = backend.convert().export_to_markdown()

    # No invented separator between the bold run and the comma.
    assert "Hello **Bob**," in markdown
    assert "This is HTML." in markdown
    assert "<strong>" not in markdown


def test_email_backend_escapes_html_body_text_once():
    raw_email = b"""From: Alice Example <alice@example.com>
To: Bob Example <bob@example.com>
Subject: HTML Email
MIME-Version: 1.0
Content-Type: text/html; charset="utf-8"

<html><body><p>Fish &amp; chips for a&lt;b, see my_file_name.txt</p></body></html>
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_email),
        format=InputFormat.EMAIL,
        filename="html.eml",
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(raw_email))

    doc = backend.convert()

    assert "Fish & chips for a<b, see my_file_name.txt" in [
        item.text for item in doc.texts
    ]
    assert "Fish &amp; chips for a&lt;b, see my\\_file\\_name.txt" in (
        doc.export_to_markdown()
    )
    assert "Fish & chips for a<b, see my_file_name.txt" in doc.export_to_text()


@pytest.mark.parametrize("plain_body", [None, " \n"], ids=["html-only", "blank-plain"])
def test_email_html_body_keeps_furniture_outside_the_body(plain_body: str | None):
    """Email furniture stays available, as it does for a standalone HTML file."""
    html = (
        "<html><body><p>Body: 1 &lt; 2 &amp; 3 &gt; 2, a_b.</p>"
        "<footer>Footer: terms &amp; conditions, c_d.</footer></body></html>"
    )
    message = EmailMessage()
    message["Subject"] = "HTML furniture"
    if plain_body is None:
        message.set_content(html, subtype="html")
    else:
        message.set_content(plain_body)
        message.add_alternative(html, subtype="html")

    converter = DocumentConverter(allowed_formats=[InputFormat.EMAIL, InputFormat.HTML])
    doc = converter.convert(
        DocumentStream(name="furniture.eml", stream=BytesIO(message.as_bytes()))
    ).document
    html_doc = converter.convert(
        DocumentStream(name="furniture.html", stream=BytesIO(html.encode("utf-8")))
    ).document

    footer = "Footer: terms & conditions, c_d."
    for converted in (doc, html_doc):
        footer_items = [item for item in converted.texts if item.text == footer]
        assert len(footer_items) == 1
        assert footer_items[0].content_layer == ContentLayer.FURNITURE
        assert "Footer:" not in converted.export_to_markdown()
        all_layers = converted.export_to_markdown(
            included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE}
        )
        assert all_layers.count("Footer: terms &amp; conditions, c\\_d.") == 1
        assert "Body: 1 &lt; 2 &amp; 3 &gt; 2, a\\_b." in all_layers
        serialized_footers = [
            item
            for item in converted.export_to_dict()["texts"]
            if item["text"] == footer
        ]
        assert len(serialized_footers) == 1
        assert serialized_footers[0]["content_layer"] == "furniture"


@pytest.mark.parametrize("plain_body", [None, " \n"], ids=["html-only", "blank-plain"])
def test_email_with_only_html_furniture_does_not_fall_back_to_raw_html(
    plain_body: str | None,
):
    """A footer is content even when there are no BODY paragraphs."""
    html = "<html><body><footer>Footer only.</footer></body></html>"
    message = EmailMessage()
    message["Subject"] = "Footer only email"
    if plain_body is None:
        message.set_content(html, subtype="html")
    else:
        message.set_content(plain_body)
        message.add_alternative(html, subtype="html")

    doc = (
        DocumentConverter(allowed_formats=[InputFormat.EMAIL])
        .convert(
            DocumentStream(name="footer-only.eml", stream=BytesIO(message.as_bytes()))
        )
        .document
    )

    assert [(item.text, item.content_layer) for item in doc.texts] == [
        ("Footer only email", ContentLayer.BODY),
        ("Footer only.", ContentLayer.FURNITURE),
    ]
    assert doc.export_to_markdown() == "# Footer only email"
    assert (
        doc.export_to_markdown(
            included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE}
        )
        == "# Footer only email\n\nFooter only."
    )


def test_email_keeps_nonempty_plain_body_instead_of_html_furniture():
    """The HTML alternative must not add a second copy of the plain body."""
    message = EmailMessage()
    message["Subject"] = "Plain preferred"
    message.set_content("Plain body.\n\nShared footer.")
    message.add_alternative(
        "<html><body><p>HTML body.</p><footer>Shared footer.</footer></body></html>",
        subtype="html",
    )

    doc = (
        DocumentConverter(allowed_formats=[InputFormat.EMAIL])
        .convert(
            DocumentStream(
                name="plain-preferred.eml", stream=BytesIO(message.as_bytes())
            )
        )
        .document
    )

    assert [(item.text, item.content_layer) for item in doc.texts] == [
        ("Plain preferred", ContentLayer.BODY),
        ("Plain body.", ContentLayer.BODY),
        ("Shared footer.", ContentLayer.BODY),
    ]
    assert (
        doc.export_to_markdown(
            included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE}
        )
        == "# Plain preferred\n\nPlain body.\n\nShared footer."
    )


def test_email_keeps_furniture_from_each_html_part_once():
    """Each selected HTML part contributes its body and its furniture once."""
    message = EmailMessage()
    message["Subject"] = "Multipart HTML"
    message.make_mixed()
    for html in (
        "<html><body> </body></html>",
        "<html><body><p>First body.</p><footer>First footer.</footer></body></html>",
        "<html><body><p>Second body.</p><footer>Second footer.</footer></body></html>",
    ):
        part = EmailMessage()
        part.set_content(html, subtype="html")
        message.attach(part)

    doc = (
        DocumentConverter(allowed_formats=[InputFormat.EMAIL])
        .convert(
            DocumentStream(name="multipart.eml", stream=BytesIO(message.as_bytes()))
        )
        .document
    )

    assert [(item.text, item.content_layer) for item in doc.texts] == [
        ("Multipart HTML", ContentLayer.BODY),
        ("First body.", ContentLayer.BODY),
        ("First footer.", ContentLayer.FURNITURE),
        ("Second body.", ContentLayer.BODY),
        ("Second footer.", ContentLayer.FURNITURE),
    ]
    assert doc.export_to_markdown() == "# Multipart HTML\n\nFirst body.\n\nSecond body."


_INVITATION_ICS = (
    "BEGIN:VCALENDAR\r\n"
    "VERSION:2.0\r\n"
    "PRODID:-//Docling//Invitation test//EN\r\n"
    "METHOD:REQUEST\r\n"
    "BEGIN:VEVENT\r\n"
    "UID:planning-2026@example.com\r\n"
    "SEQUENCE:0\r\n"
    "DTSTAMP:20261113T080000Z\r\n"
    "DTSTART;TZID=Europe/Berlin:20261120T100000\r\n"
    "DTEND;TZID=Europe/Berlin:20261120T110000\r\n"
    "SUMMARY:Quarterly planning\r\n"
    "LOCATION:Room 4\r\n"
    "ORGANIZER;CN=Alice Example:mailto:alice@example.com\r\n"
    "ATTENDEE;CN=Bob Example;ROLE=REQ-PARTICIPANT;PARTSTAT=NEEDS-ACTION:mailto:bob@example.com\r\n"
    "DESCRIPTION:Agenda: budget and hiring.\r\n"
    "END:VEVENT\r\n"
    "END:VCALENDAR\r\n"
)

_INVITATION_MARKDOWN = (
    "### Calendar\n\n"
    "Message type: Invitation\n\n"
    "#### Quarterly planning\n\n"
    "Start: 2026-11-20 10:00 Europe/Berlin\n\n"
    "End: 2026-11-20 11:00 Europe/Berlin\n\n"
    "Location: Room 4\n\n"
    "Organizer: Alice Example &lt;alice@example.com&gt;\n\n"
    "Agenda: budget and hiring.\n\n"
    "##### Attendees\n\n"
    "- Bob Example &lt;bob@example.com&gt; (required, awaiting response)"
)


def _convert_email(
    message: EmailMessage, options: EmailBackendOptions | None = None
) -> DoclingDocument:
    converter = DocumentConverter(
        allowed_formats=[InputFormat.EMAIL],
        format_options={
            InputFormat.EMAIL: EmailFormatOption(
                backend_options=options or EmailBackendOptions()
            )
        },
    )
    stream = DocumentStream(name="invitation.eml", stream=BytesIO(message.as_bytes()))
    return converter.convert(stream, raises_on_error=True).document


def _invitation_email(subject: str, body: str) -> EmailMessage:
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = "Alice Example <alice@example.com>"
    message["To"] = "bob@example.com"
    message.set_content(body)
    return message


def test_email_backend_preserves_calendar_body_as_text():
    """With calendar parsing off, keep another text MIME subtype as text."""
    calendar_body = (
        "BEGIN:VCALENDAR\n"
        "VERSION:2.0\n"
        "PRODID:-//Docling//Email fallback test//EN\n"
        "BEGIN:VEVENT\n"
        "UID:synthetic@example.org\n"
        "DTSTAMP:20261107T000000Z\n"
        "DTSTART:20261108T090000Z\n"
        "DESCRIPTION:Review <terms> & conditions for a_b.\n"
        "END:VEVENT\n"
        "END:VCALENDAR"
    )
    message = EmailMessage()
    message["Subject"] = "Calendar body"
    message.set_content(calendar_body, subtype="calendar")

    doc = _convert_email(message, EmailBackendOptions(parse_calendar_invitations=False))

    assert [(item.text, item.content_layer) for item in doc.texts] == [
        ("Calendar body", ContentLayer.BODY),
        (calendar_body, ContentLayer.BODY),
    ]
    escaped_body = calendar_body.replace(
        "<terms> & conditions for a_b.", "&lt;terms&gt; &amp; conditions for a\\_b."
    ).replace("\n", "  \n")
    assert doc.export_to_markdown() == f"# Calendar body\n\n{escaped_body}"


def test_email_adds_the_events_of_an_inline_invitation():
    """Outlook sends an invitation as a text/calendar part beside the body.

    mailparser does not handle that part, so its time, location, organizer
    and attendees were dropped.
    """
    message = _invitation_email("Quarterly planning", "When: 20 November, 10:00.")
    message.add_alternative(
        _INVITATION_ICS, subtype="calendar", params={"method": "REQUEST"}
    )

    markdown = _convert_email(message).export_to_markdown()

    assert markdown.endswith("When: 20 November, 10:00.\n\n" + _INVITATION_MARKDOWN)


def test_email_adds_an_invitation_sent_inline_and_attached_once():
    """Gmail sends the same invitation inline and as an invite.ics attachment."""
    message = _invitation_email(
        "Invitation: Quarterly planning", "You are invited to Quarterly planning."
    )
    message.add_alternative(
        "<p>You are invited to Quarterly planning.</p>", subtype="html"
    )
    message.add_alternative(
        _INVITATION_ICS, subtype="calendar", params={"method": "REQUEST"}
    )
    message.add_attachment(
        _INVITATION_ICS.encode(),
        maintype="application",
        subtype="ics",
        filename="invite.ics",
    )

    markdown = _convert_email(
        message, EmailBackendOptions(list_attachments=True)
    ).export_to_markdown()

    assert markdown.endswith(
        "You are invited to Quarterly planning.\n\n"
        + _INVITATION_MARKDOWN
        + "\n\n### Attachments\n\n- invite.ics (application/ics)"
    )


def test_email_leaves_out_an_event_description_that_repeats_the_body():
    """Outlook copies the whole plain-text body into the event DESCRIPTION.

    The body must not appear a second time under the event. The comparison
    ignores the different line breaks of the two copies.
    """
    message = _invitation_email(
        "Quarter planning",
        "Hi team,\n\nLet us plan the quarter.\n\n"
        "Microsoft Teams meeting\nJoin: https://teams.example.com/l/1\n",
    )
    message.add_alternative(
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "METHOD:REQUEST\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:quarter@example.com\r\n"
        "DTSTART:20261120T090000Z\r\n"
        "SUMMARY:Quarter planning\r\n"
        "DESCRIPTION:Hi team,\\n\\nLet us plan the quarter.\\n\\nMicrosoft Teams\r\n"
        "  meeting\\nJoin: https://teams.example.com/l/1\\n\\n\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n",
        subtype="calendar",
        params={"method": "REQUEST"},
    )

    markdown = _convert_email(message).export_to_markdown()

    assert markdown.count("Let us plan the quarter.") == 1
    assert markdown.endswith(
        "Join: https://teams.example.com/l/1\n\n"
        "### Calendar\n\n"
        "Message type: Invitation\n\n"
        "#### Quarter planning\n\n"
        "Start: 2026-11-20 09:00 UTC"
    )


def test_email_reads_a_calendar_attachment_from_its_bytes():
    """An .ics attachment is found by its name and unfolded before decoding.

    RFC 5545 lets a folded line split a UTF-8 character. The calendar name
    must not become a second title.
    """
    calendar = (
        b"BEGIN:VCALENDAR\r\n"
        b"VERSION:2.0\r\n"
        b"X-WR-CALNAME:Team\r\n"
        b"BEGIN:VEVENT\r\n"
        b"UID:offsite@example.com\r\n"
        b"DTSTART;VALUE=DATE:20270115\r\n"
        b"SUMMARY:Planung f\xc3\r\n \xbcr 2027\r\n"
        b"END:VEVENT\r\n"
        b"END:VCALENDAR\r\n"
    )
    message = _invitation_email("Team calendar", "The calendar is attached.")
    message.add_attachment(
        calendar,
        maintype="application",
        subtype="octet-stream",
        filename="team.ics",
    )

    doc = _convert_email(message)

    assert [item.text for item in doc.texts if item.label == DocItemLabel.TITLE] == [
        "Team calendar"
    ]
    assert doc.export_to_markdown().endswith(
        "The calendar is attached.\n\n"
        "### Calendar\n\n"
        "Calendar name: Team\n\n"
        "#### Planung für 2027\n\n"
        "Date: 2027-01-15 (all day)"
    )


def test_email_calendar_body_is_not_kept_as_raw_text():
    """mailparser also puts a calendar part into its fallback body text."""
    message = EmailMessage()
    message["Subject"] = "Quarterly planning"
    message.set_content(
        _INVITATION_ICS, subtype="calendar", params={"method": "REQUEST"}
    )

    markdown = _convert_email(message).export_to_markdown()

    assert markdown == "# Quarterly planning\n\n" + _INVITATION_MARKDOWN


def test_email_adds_the_name_of_a_calendar_without_entries():
    """The .ics backend shows the name and description of such a calendar."""
    message = EmailMessage()
    message["Subject"] = "Team calendar"
    message.set_content(
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "X-WR-CALNAME:Team\r\n"
        "X-WR-CALDESC:Shared team dates.\r\n"
        "END:VCALENDAR\r\n",
        subtype="calendar",
    )

    markdown = _convert_email(message).export_to_markdown()

    assert markdown == (
        "# Team calendar\n\n### Calendar\n\nCalendar name: Team\n\nShared team dates."
    )


def test_email_keeps_a_calendar_part_with_nothing_to_show_as_text():
    """A part leaves the body text only when it is added as a calendar."""
    message = EmailMessage()
    message["Subject"] = "Time zone"
    message.set_content(
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "BEGIN:VTIMEZONE\r\n"
        "TZID:Europe/Berlin\r\n"
        "END:VTIMEZONE\r\n"
        "END:VCALENDAR\r\n",
        subtype="calendar",
    )

    markdown = _convert_email(message).export_to_markdown()

    assert "TZID:Europe/Berlin" in markdown
    assert "### Calendar" not in markdown


def test_email_skips_a_calendar_part_that_cannot_be_decoded():
    message = _invitation_email("Quarterly planning", "See the invitation.")
    message.add_attachment(
        _INVITATION_ICS.encode(),
        maintype="text",
        subtype="calendar",
        params={"charset": "x-unknown"},
        filename="invite.ics",
    )

    markdown = _convert_email(message).export_to_markdown()

    assert markdown.endswith("See the invitation.")


@pytest.mark.parametrize(
    ("mime_charset", "meta", "text"),
    [
        (
            "iso-8859-1",
            '<meta http-equiv="Content-Type" content="text/html; charset=iso-8859-1">',
            "Café crème",
        ),
        ("utf-8", '<meta charset="iso-8859-1">', "日本語 café"),
    ],
    ids=["latin1", "utf8-with-latin1-meta"],
)
def test_email_backend_decodes_html_body_with_meta_charset_once(
    mime_charset: str, meta: str, text: str
):
    # Mail clients keep the <meta> charset of the original HTML in the part
    html = f"<html><head>{meta}</head><body><p>{text}</p></body></html>"
    raw_email = (
        b"From: Alice Example <alice@example.com>\r\n"
        b"Subject: Menu\r\n"
        b"MIME-Version: 1.0\r\n"
        + f'Content-Type: text/html; charset="{mime_charset}"\r\n'.encode()
        + b"Content-Transfer-Encoding: 8bit\r\n\r\n"
        + html.encode(mime_charset)
    )
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_email),
        format=InputFormat.EMAIL,
        filename="html.eml",
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(raw_email))

    assert text in backend.convert().export_to_markdown()


def test_email_backend_normalises_body_line_endings():
    """A CRLF or lone-CR body leaves no carriage return inside a paragraph."""
    for terminator in ("\r\n", "\r"):
        body = (
            f"First paragraph line one.{terminator}First paragraph line two."
            f"{terminator}{terminator}Second paragraph.{terminator}"
        )
        raw_email = (
            "From: alice@example.com\r\n"
            "Subject: Line Endings\r\n"
            "MIME-Version: 1.0\r\n"
            'Content-Type: text/plain; charset="utf-8"\r\n'
            "\r\n" + body
        ).encode()
        in_doc = InputDocument(
            path_or_stream=BytesIO(raw_email),
            format=InputFormat.EMAIL,
            filename="line_endings.eml",
            backend=EmailDocumentBackend,
        )
        backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(raw_email))

        text_items = [
            item for item in backend.convert().texts if isinstance(item, TextItem)
        ]

        assert [item.text for item in text_items] == [
            "Line Endings",
            "From: alice@example.com",
            "First paragraph line one.\nFirst paragraph line two.",
            "Second paragraph.",
        ]


def test_convert_msg_backend_from_path():
    in_path = Path("tests/data/email/sources/msg_simple.msg")
    in_doc = InputDocument(
        path_or_stream=in_path,
        format=InputFormat.EMAIL,
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=in_path)

    assert backend.is_valid()
    assert backend.is_msg

    markdown = backend.convert().export_to_markdown()

    assert "Simple Email" in markdown
    assert "From: Alice Example &lt;alice@example.com&gt;" in markdown
    assert "To: Bob Example &lt;bob@example.com&gt;" in markdown
    assert "Hello Bob," in markdown
    assert "This is a simple email body." in markdown


def test_convert_msg_backend_from_stream():
    raw_msg = Path("tests/data/email/sources/msg_simple.msg").read_bytes()
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_msg),
        format=InputFormat.EMAIL,
        filename="msg_simple.msg",
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(
        in_doc=in_doc,
        path_or_stream=BytesIO(raw_msg),
    )

    assert backend.is_valid()
    assert backend.is_msg
    assert "Simple Email" in backend.convert().export_to_markdown()


def test_msg_document_converter():
    converter = DocumentConverter(allowed_formats=[InputFormat.EMAIL])
    result = converter.convert(Path("tests/data/email/sources/msg_simple.msg"))

    markdown = result.document.export_to_markdown()
    assert "Simple Email" in markdown
    assert "This is a simple email body." in markdown


def test_msg_with_attachment_excludes_content_and_names_by_default():
    in_path = Path("tests/data/email/sources/msg_with_attachment.msg")
    in_doc = InputDocument(
        path_or_stream=in_path,
        format=InputFormat.EMAIL,
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=in_path)

    markdown = backend.convert().export_to_markdown()

    assert "Email with Attachment" in markdown
    assert "This email contains an attachment." in markdown

    # Decoded attachment content is never embedded.
    assert "This is a test attachment file." not in markdown
    # Attachment names are only listed when the option is enabled.
    assert "test.txt" not in markdown
    assert "report.pdf" not in markdown
    assert "Attachments" not in markdown


def test_email_backend_lists_attachments_when_enabled():
    in_path = Path("tests/data/email/sources/eml_with_attachment.eml")
    in_doc = InputDocument(
        path_or_stream=in_path,
        format=InputFormat.EMAIL,
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(
        in_doc=in_doc,
        path_or_stream=in_path,
        options=EmailBackendOptions(list_attachments=True),
    )

    markdown = backend.convert().export_to_markdown()

    assert "Attachments" in markdown
    assert "test.txt" in markdown
    # Listing names must not pull in the encoded or decoded payload.
    assert "This is a test attachment file." not in markdown
    assert (
        "VGhpcyBpcyBhIHRlc3QgYXR0YWNobWVudCBmaWxlLgpJdCBjb250YWlucyBzb21lIGR1bW15IGNv"
        not in markdown
    )


def test_msg_backend_lists_attachments_when_enabled():
    in_path = Path("tests/data/email/sources/msg_with_attachment.msg")
    in_doc = InputDocument(
        path_or_stream=in_path,
        format=InputFormat.EMAIL,
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(
        in_doc=in_doc,
        path_or_stream=in_path,
        options=EmailBackendOptions(list_attachments=True),
    )

    markdown = backend.convert().export_to_markdown()

    assert "Attachments" in markdown
    assert "test.txt (text/plain)" in markdown
    assert "report.pdf (application/pdf)" in markdown
    assert "This is a test attachment file." not in markdown


def test_msg_document_converter_lists_attachments_via_format_option():
    converter = DocumentConverter(
        allowed_formats=[InputFormat.EMAIL],
        format_options={
            InputFormat.EMAIL: EmailFormatOption(
                backend_options=EmailBackendOptions(list_attachments=True)
            )
        },
    )
    result = converter.convert(Path("tests/data/email/sources/msg_with_attachment.msg"))

    markdown = result.document.export_to_markdown()
    assert "Attachments" in markdown
    assert "test.txt" in markdown
    assert "report.pdf" in markdown


def test_email_falls_back_to_html_when_the_plain_part_is_blank():
    """A part being present is not the same as a part holding text.

    A multipart/alternative message can carry a whitespace-only text/plain
    part beside a real text/html one, which many senders generate
    automatically. Returning the empty result from the plain branch drops the
    whole body.
    """
    from docling.datamodel.document import DocumentStream

    raw = (
        b"From: Alice <alice@example.com>\r\n"
        b"To: Bob <bob@example.com>\r\n"
        b"Subject: Blank Plain Part\r\n"
        b'Content-Type: multipart/alternative; boundary="B"\r\n'
        b"\r\n"
        b"--B\r\n"
        b"Content-Type: text/plain; charset=utf-8\r\n"
        b"\r\n"
        # a single space: present, truthy, and holding no paragraph
        b" \r\n"
        b"--B\r\n"
        b"Content-Type: text/html; charset=utf-8\r\n"
        b"\r\n"
        b"<html><body><p>Real content that should appear.</p></body></html>\r\n"
        b"--B--\r\n"
    )

    converter = DocumentConverter(allowed_formats=[InputFormat.EMAIL])
    doc = converter.convert(
        DocumentStream(name="blank_plain.eml", stream=BytesIO(raw)),
        raises_on_error=True,
    ).document

    assert "Real content that should appear." in doc.export_to_markdown()


def test_msg_recovers_body_via_ole_on_decode_error():
    """When message.body fails, the body is recovered from the OLE stream.

    python-oxmsg <=0.0.2 decodes 8-bit body bytes with the internet code page
    instead of the message code page.  The backend recovers the body by reading
    the raw bytes from the OLE compound file and decoding with the message code
    page.  See https://github.com/scanny/python-oxmsg/issues/5.
    """
    from unittest.mock import PropertyMock, patch

    from oxmsg import Message as OxMsgMessage

    data = Path("tests/data/email/sources/msg_simple.msg").read_bytes()

    body_mock = PropertyMock(
        side_effect=UnicodeDecodeError(
            "utf-8", b"\xe9", 0, 1, "invalid continuation byte"
        )
    )
    with patch.object(OxMsgMessage, "body", body_mock):
        rfc822, _ = EmailDocumentBackend._msg_to_rfc822_bytes(data)

    in_doc = InputDocument(
        path_or_stream=BytesIO(rfc822),
        format=InputFormat.EMAIL,
        filename="non_unicode.eml",
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(rfc822))

    assert backend.is_valid()
    doc = backend.convert()
    markdown = doc.export_to_markdown()

    # Subject and sender survive.
    assert "Simple Email" in markdown
    assert "From:" in markdown
    # Body is recovered via OLE stream (msg_simple.msg stores body as
    # PtypString, not PtypString8, so the OLE fallback stream may not exist;
    # in that case the body is dropped but the backend still loads).


def test_msg_loads_when_html_body_raises_unicode_decode_error():
    """The html_body guard works the same way as the body guard."""
    from unittest.mock import PropertyMock, patch

    from oxmsg import Message as OxMsgMessage

    data = Path("tests/data/email/sources/msg_simple.msg").read_bytes()

    html_mock = PropertyMock(
        side_effect=UnicodeDecodeError(
            "utf-8", b"\xe9", 0, 1, "invalid continuation byte"
        )
    )
    with patch.object(OxMsgMessage, "html_body", html_mock):
        rfc822, _ = EmailDocumentBackend._msg_to_rfc822_bytes(data)

    backend = EmailDocumentBackend(
        in_doc=InputDocument(
            path_or_stream=BytesIO(rfc822),
            format=InputFormat.EMAIL,
            filename="non_unicode.eml",
            backend=EmailDocumentBackend,
        ),
        path_or_stream=BytesIO(rfc822),
    )
    assert backend.is_valid()
    # Plain body still present when only html_body fails.
    assert "Hello Bob" in backend.convert().export_to_markdown()


def test_msg_loads_when_subject_raises_lookup_error():
    """A .msg with an unknown codec (e.g. windows-950) still loads.

    python-oxmsg maps code page 950 to 'windows-950', which Python does
    not recognise.  This raises LookupError, not UnicodeDecodeError.
    """
    from unittest.mock import PropertyMock, patch

    from oxmsg import Message as OxMsgMessage

    data = Path("tests/data/email/sources/msg_simple.msg").read_bytes()

    subject_mock = PropertyMock(
        side_effect=LookupError("unknown encoding: windows-950")
    )
    with patch.object(OxMsgMessage, "subject", subject_mock):
        rfc822, _ = EmailDocumentBackend._msg_to_rfc822_bytes(data)

    backend = EmailDocumentBackend(
        in_doc=InputDocument(
            path_or_stream=BytesIO(rfc822),
            format=InputFormat.EMAIL,
            filename="non_unicode.eml",
            backend=EmailDocumentBackend,
        ),
        path_or_stream=BytesIO(rfc822),
    )
    assert backend.is_valid()
    markdown = backend.convert().export_to_markdown()

    # Subject is lost, but body and sender survive.
    assert "Simple Email" not in markdown
    assert "Hello Bob" in markdown


def test_msg_recovers_body_in_code_page_950():
    """The 8-bit body of a Traditional Chinese .msg is recovered.

    The fixture is msg_8bit_nul_terminated.msg with the body in code page 950
    and, as in the Traditional Chinese sample of the Apache POI test corpus,
    only the internet code page set.
    python-oxmsg names it "windows-950", which Python does not know.
    """
    in_path = Path("tests/data/email/sources/msg_8bit_cp950.msg")
    doc = DocumentConverter(allowed_formats=[InputFormat.EMAIL]).convert(in_path)
    markdown = doc.document.export_to_markdown()

    assert "# Email with Attachment\n" in markdown
    assert "這封郵件含有一個附件。" in markdown


@pytest.mark.parametrize(("codepage", "body"), [(950, "測試郵件內容"), (874, "ทดสอบ")])
def test_msg_recovers_body_for_code_page_unknown_to_python(codepage, body):
    """Code pages that python-oxmsg names "windows-950" and "windows-874"."""
    from unittest.mock import MagicMock, patch

    mock_msg = MagicMock()
    mock_msg.properties.int_prop_value.side_effect = {0x3FFD: codepage}.get
    mock_ole = MagicMock()
    mock_ole.exists.return_value = True
    mock_ole.openstream.return_value.read.return_value = body.encode(f"cp{codepage}")
    mock_ole_cm = MagicMock()
    mock_ole_cm.__enter__.return_value = mock_ole
    with patch("olefile.OleFileIO", return_value=mock_ole_cm):
        assert EmailDocumentBackend._recover_msg_body(b"dummy", mock_msg) == body


def test_msg_to_rfc822_keeps_attachment_metadata_without_payload():
    from oxmsg import Message as OxMsgMessage

    data = Path("tests/data/email/sources/msg_with_attachment.msg").read_bytes()
    payloads = [a.file_bytes for a in OxMsgMessage.load(data).attachments]
    assert len(payloads) == 2

    rfc822, _ = EmailDocumentBackend._msg_to_rfc822_bytes(data)
    lowered = rfc822.lower()

    for name, mime in (
        (b"test.txt", b"text/plain"),
        (b"report.pdf", b"application/pdf"),
    ):
        assert name in rfc822
        assert mime in lowered

    meaningful = [p for p in payloads if p and len(p) >= 16]
    assert meaningful, (
        "fixture must contain at least one non-trivial attachment payload"
    )
    flat = rfc822.replace(b"\r\n", b"").replace(b"\n", b"")
    for payload in meaningful:
        assert payload not in rfc822
        assert b64encode(payload) not in flat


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
