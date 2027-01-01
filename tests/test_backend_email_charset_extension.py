# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for emails that use an extension of the East Asian charset they declare."""

from base64 import b64encode
from io import BytesIO

import pytest

from docling.backend.email_backend import EmailDocumentBackend
from docling.datamodel.backend_options import EmailBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument

_HEADERS = b"From: a@example.com\r\nTo: b@example.com\r\nMIME-Version: 1.0\r\n"

# (declared charset, codec of the bytes, text)
_EXTENDED = [
    # 됬 and 샾 are not in EUC-KR
    ("euc-kr", "cp949", "예약 됬습니다. 네일샾에서 만나요."),
    ("ks_c_5601-1987", "cp949", "예약 됬습니다. 네일샾에서 만나요."),
    # 髙, ① and ㈱ are not in Shift_JIS
    ("shift_jis", "cp932", "髙橋①㈱の資料です。"),
    # 镕 and 喆 are not in GB2312, and € is not in GBK
    ("gb2312", "gbk", "朱镕基和李喆"),
    ("gbk", "gb18030", "价格 €5"),
]


def _part(body: bytes, charset: str, subtype: str = "plain", cte: str = "8bit"):
    if cte == "base64":
        body = b64encode(body)
    return (
        f'Content-Type: text/{subtype}; charset="{charset}"\r\n'
        f"Content-Transfer-Encoding: {cte}\r\n\r\n"
    ).encode() + body


def _encoded_word(text: str, charset: str, codec: str) -> bytes:
    return f"=?{charset}?B?{b64encode(text.encode(codec)).decode()}?=".encode()


def _texts(raw_email: bytes) -> list[str]:
    in_doc = InputDocument(
        path_or_stream=BytesIO(raw_email),
        format=InputFormat.EMAIL,
        filename="mail.eml",
        backend=EmailDocumentBackend,
    )
    backend = EmailDocumentBackend(
        in_doc=in_doc,
        path_or_stream=BytesIO(raw_email),
        options=EmailBackendOptions(list_attachments=True),
    )
    return [item.text for item in backend.convert().texts]


@pytest.mark.parametrize("cte", ["8bit", "base64"])
@pytest.mark.parametrize("subtype", ["plain", "html"])
@pytest.mark.parametrize(("charset", "codec", "text"), _EXTENDED)
def test_body_with_extension_characters(
    charset: str, codec: str, text: str, subtype: str, cte: str
):
    """One character outside the declared charset does not garble the whole body."""
    body = f"<p>{text}</p>" if subtype == "html" else text

    texts = _texts(_HEADERS + _part(body.encode(codec), charset, subtype, cte))

    assert texts[-1] == text


@pytest.mark.parametrize(("charset", "codec", "text"), _EXTENDED)
def test_headers_with_extension_characters(charset: str, codec: str, text: str):
    word = _encoded_word(text, charset, codec)
    raw_email = (
        b"Subject: " + word + b"\r\nFrom: " + word + b" <a@example.com>\r\n"
        b"MIME-Version: 1.0\r\nContent-Type: multipart/mixed; boundary=B\r\n\r\n"
        b"--B\r\n" + _part(b"Hello", "us-ascii") + b"\r\n--B\r\n"
        b"Content-Type: application/pdf\r\n"
        b'Content-Disposition: attachment; filename="' + word + b'"\r\n\r\n'
        b"%PDF\r\n--B--\r\n"
    )

    texts = _texts(raw_email)

    assert texts[0] == text
    assert texts[1] == f"From: {text} <a@example.com>"
    assert texts[-1].startswith(text)


def test_header_with_several_charsets():
    words = [
        _encoded_word("됬", "EUC-KR", "cp949"),
        _encoded_word("①", "shift_jis", "cp932"),
        _encoded_word("é", "iso-8859-1", "latin-1"),
    ]
    raw_email = b"Subject: " + b" x ".join(words) + b"\r\n" + _HEADERS
    raw_email += _part(b"Hello", "us-ascii")

    assert _texts(raw_email)[0] == "됬 x ① x é"


def test_corrected_email_has_each_item_once():
    raw_email = (
        _HEADERS
        + b"Content-Type: multipart/mixed; boundary=B\r\n\r\n--B\r\n"
        + _part("네일샾".encode("cp949"), "euc-kr")
        + b"\r\n--B\r\nContent-Type: application/pdf\r\n"
        b"Content-Disposition: attachment; filename=a.pdf\r\n\r\n%PDF\r\n--B--\r\n"
    )

    texts = _texts(raw_email)

    assert texts.count("네일샾") == 1
    assert sum("a.pdf" in text for text in texts) == 1


def test_attachment_with_an_ill_formed_file_name():
    attachment = _part("네일샾".encode("cp949"), "euc-kr")
    # The file name declares euc-kr, but its bytes are not euc-kr.
    attachment = attachment.replace(b"\r\n", b"; name*=euc-kr''%8C%63.txt\r\n", 1)
    raw_email = (
        _HEADERS
        + b"Content-Type: multipart/mixed; boundary=B\r\n\r\n--B\r\n"
        + _part(b"Hello", "us-ascii")
        + b"\r\n--B\r\n"
        + attachment
        + b"\r\n--B--\r\n"
    )

    assert "Hello" in _texts(raw_email)


def test_each_part_keeps_its_own_charset():
    raw_email = (
        _HEADERS
        + b"Content-Type: multipart/mixed; boundary=B\r\n\r\n--B\r\n"
        + _part("네일샾".encode("cp949"), "euc-kr")
        + b"\r\n--B\r\n"
        + _part("안녕하세요".encode("euc-kr"), "euc-kr")
        + b"\r\n--B\r\n"
        + _part("Grüße".encode("latin-1"), "iso-8859-1")
        + b"\r\n--B--\r\n"
    )

    assert _texts(raw_email)[-3:] == ["네일샾", "안녕하세요", "Grüße"]


@pytest.mark.parametrize(
    ("charset", "body", "expected"),
    [
        # cp932 reads this Shift_JIS character as another one (U+FF5E)
        ("shift_jis", "10時〜12時".encode("shift_jis"), "10時〜12時"),
        # cp949 decodes these UTF-8 bytes without an error, as other characters
        ("euc-kr", "資料".encode(), "資料"),
        # mailparser raises an error for an empty charset name
        ("", b"abc", "abc"),
        # 0xFF is in neither codec
        ("euc-kr", b"abc \xff", "abc \ufffd"),
    ],
    ids=["declared-charset-works", "utf-8", "empty-label", "invalid-in-both"],
)
def test_other_text_is_read_as_before(charset: str, body: bytes, expected: str):
    assert _texts(_HEADERS + _part(body, charset))[-1] == expected
