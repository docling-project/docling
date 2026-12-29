# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Correction of the charset labels of email text."""

from __future__ import annotations

import codecs
import re
from email.errors import HeaderParseError
from email.header import decode_header
from email.message import Message

# East Asian codecs and the extension that browsers use for the same label
# (https://encoding.spec.whatwg.org/#names-and-labels).
_EXTENDED_CODECS = {
    "euc_kr": "cp949",
    "shift_jis": "cp932",
    "gb2312": "gb18030",
    "gbk": "gb18030",
}

# The headers that the email backend reads: subject, addresses and file names.
_HEADERS = (
    "subject",
    "from",
    "to",
    "cc",
    "content-type",
    "content-disposition",
)


def _can_decode(data: bytes, codec: str) -> bool:
    try:
        data.decode(codec)
    except UnicodeDecodeError:
        return False
    return True


def _find_extended_codec(data: bytes, charset: str) -> str | None:
    """Return the extension of the declared charset if the bytes need it.

    Args:
        data: The encoded text.
        charset: The charset that the message declares for the text.

    Returns:
        The codec name, or None if the declared charset can decode the text, the
        text is UTF-8, or the extension cannot decode it either.
    """
    try:
        declared = codecs.lookup(charset).name
    except (LookupError, ValueError):  # ValueError: the label holds a NUL byte
        return None
    extended = _EXTENDED_CODECS.get(declared)
    if (
        extended is None
        or _can_decode(data, declared)
        or _can_decode(data, "utf-8")
        or not _can_decode(data, extended)
    ):
        return None
    return extended


def relabel_extended_charsets(message: Message) -> bool:
    """Correct the charset of text that uses an extension of its declared charset.

    One character outside the declared charset makes the strict Python codec fail.
    mailparser then reads the whole body as UTF-8 with replacement characters, and
    leaves an encoded header as it is.

    Args:
        message: The parsed message. Its charset labels are changed in place.

    Returns:
        True if a label changed, so that the message must be parsed again.
    """
    changed = False
    for part in message.walk():
        for name in _HEADERS:
            values = part.get_all(name, [])
            if len(values) != 1:  # replace_header changes only the first
                continue
            value = values[0]
            # A header with raw 8-bit text is a Header object, not a str.
            if not isinstance(value, str) or "=?" not in value:
                continue
            try:
                chunks = decode_header(value)
            except HeaderParseError:
                continue
            labels = {}
            for data, charset in chunks:
                if charset and (codec := _find_extended_codec(data, charset)):
                    labels[charset] = codec
            relabeled = re.sub(
                r"(?<==\?)[^?*]+(?=[?*])",
                lambda label: labels.get(label[0].lower(), label[0]),
                value,
            )
            if relabeled != value:
                part.replace_header(name, relabeled)
                changed = True

        if part.get_content_type() not in ("text/plain", "text/html"):
            continue
        try:
            charset = part.get_content_charset()
        except (LookupError, ValueError):  # ill-formed name, such as an empty one
            continue
        payload = part.get_payload(decode=True)
        if not charset or not isinstance(payload, bytes):
            continue
        if codec := _find_extended_codec(payload, charset):
            try:
                part.set_param("charset", codec)
            except (LookupError, ValueError):  # another parameter is ill-formed
                continue
            changed = True
    return changed
