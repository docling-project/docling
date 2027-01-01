# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Read the message inside an S/MIME message.

An S/MIME message can carry its whole content, with the signature, in one CMS
object: the part ``smime.p7m`` (RFC 8551, RFC 5652). These helpers take the signed
message out of that object. They do not verify signatures and do not decrypt.

CMS objects use BER, so the length of an element can be open (an end marker closes
the element), and the content can be split into chunks. The input is not trusted:
each length is checked against the data, the CMS reader is not recursive, and the
signatures and headers have a maximum number.
"""

from email import message_from_bytes
from email.message import Message
from typing import Final, NamedTuple

_MAX_SIGNATURE_LAYERS: Final = 5
_MAX_HEADERS: Final = 1000
_SMIME_CONTENT_TYPES: Final = frozenset(
    {"application/pkcs7-mime", "application/x-pkcs7-mime"}
)

_SIGNED_DATA: Final = bytes.fromhex("2a864886f70d010702")
_ENVELOPED_DATA: Final = bytes.fromhex("2a864886f70d010703")
_AUTH_ENVELOPED_DATA: Final = bytes.fromhex("2a864886f70d0109100117")

_END_OF_CONTENTS: Final = 0x00
_OCTET_STRING: Final = 0x04
_OBJECT_IDENTIFIER: Final = 0x06
_CHUNKED_OCTET_STRING: Final = 0x24
_SEQUENCE: Final = 0x30
_EXPLICIT_CONTENT: Final = 0xA0

_NO_MESSAGE: Final = "has an S/MIME object that holds no readable message"


class SmimeMessage(NamedTuple):
    """The result of reading an S/MIME message.

    Attributes:
        message: The message to convert. It is the input message if there is no
            signed message to take out of it.
        unreadable_reason: Why the content cannot be read, as the end of a sentence
            that starts with "the message". Empty if the content can be read.
    """

    message: Message
    unreadable_reason: str


class _CmsError(ValueError):
    """The data is not a CMS object that can be read."""


def _read_header(data: bytes, pos: int) -> tuple[int, int, int | None]:
    """Read the tag and the length of the element at a position.

    Returns:
        The tag, the start of the content, and the end of the content. The end is
        None if the length is open.

    Raises:
        _CmsError: If the element does not fit in the data.
    """
    if pos + 2 > len(data):
        raise _CmsError("The data ends before an element.")
    tag, length = data[pos], data[pos + 1]
    start = pos + 2
    if length == 0x80:
        return tag, start, None
    if length > 0x80:
        size = length & 0x7F
        length = int.from_bytes(data[start : start + size], "big")
        start += size
    end = start + length
    if end > len(data):
        raise _CmsError("An element is longer than the data.")
    return tag, start, end


def _enter(data: bytes, pos: int, expected_tag: int) -> tuple[int, int | None]:
    """Return the start and the end of the content of an element with a known tag."""
    tag, start, end = _read_header(data, pos)
    if tag != expected_tag:
        raise _CmsError(f"Found the tag {tag:#04x}, expected {expected_tag:#04x}.")
    return start, end


def _skip(data: bytes, pos: int) -> int:
    """Return the position after an element, also if its length is open."""
    open_elements = 0
    while True:
        tag, start, end = _read_header(data, pos)
        if end is None:
            open_elements += 1
            pos = start
        else:
            if tag == _END_OF_CONTENTS and start == end:
                open_elements -= 1
            pos = end
        if open_elements <= 0:
            return pos


def _read_object_identifier(data: bytes, pos: int) -> tuple[bytes, int]:
    """Return an object identifier and the position after it."""
    start, end = _enter(data, pos, _OBJECT_IDENTIFIER)
    if end is None:
        raise _CmsError("An object identifier has an open length.")
    return data[start:end], end


def _read_octet_string(data: bytes, pos: int) -> bytes:
    """Read an octet string, in one piece or in chunks."""
    tag, pos, end = _read_header(data, pos)
    if tag == _OCTET_STRING and end is not None:
        return data[pos:end]
    if tag != _CHUNKED_OCTET_STRING:
        raise _CmsError("The content is not an octet string.")
    content = bytearray()
    while end is None or pos < end:
        tag, start, chunk_end = _read_header(data, pos)
        if end is None and tag == _END_OF_CONTENTS and start == chunk_end:
            break
        if tag != _OCTET_STRING or chunk_end is None:
            raise _CmsError("A chunk of the content is not an octet string.")
        content += data[start:chunk_end]
        pos = chunk_end
    return bytes(content)


def _read_cms(data: bytes) -> tuple[bytes, bytes | None]:
    """Read the type of a CMS object, and the content that it signs.

    The structure of signed data (RFC 5652, sections 3 and 5)::

        SEQUENCE {
          OBJECT IDENTIFIER signedData,
          [0] SEQUENCE {
            version, digestAlgorithms,
            SEQUENCE {
              OBJECT IDENTIFIER contentType,
              [0] OCTET STRING content (optional) },
            ... } }

    Returns:
        The object identifier of the type, and the signed content. The content is
        None for another type, and for signed data that holds only certificates.

    Raises:
        _CmsError: If the data does not have this structure.
    """
    pos, _ = _enter(data, 0, _SEQUENCE)
    cms_type, pos = _read_object_identifier(data, pos)
    if cms_type != _SIGNED_DATA:
        return cms_type, None
    pos, _ = _enter(data, pos, _EXPLICIT_CONTENT)
    pos, _ = _enter(data, pos, _SEQUENCE)
    pos = _skip(data, pos)
    pos = _skip(data, pos)
    pos, end = _enter(data, pos, _SEQUENCE)
    _, pos = _read_object_identifier(data, pos)
    if end is not None and pos >= end:
        return cms_type, None
    tag, pos, _ = _read_header(data, pos)
    if tag != _EXPLICIT_CONTENT:
        return cms_type, None
    return cms_type, _read_octet_string(data, pos)


def _is_smime_object(message: Message) -> bool:
    """Tell whether the message is one CMS object and nothing else."""
    if message.is_multipart():
        return False
    content_type = message.get_content_type()
    if content_type != "application/octet-stream":
        return content_type in _SMIME_CONTENT_TYPES
    try:
        filename = message.get_filename() or ""
    except (TypeError, ValueError):
        return False
    return filename.lower().endswith(".p7m")


def _describes_content(header_name: str) -> bool:
    return header_name.lower().startswith("content-")


def _move_headers(outer: Message, inner: Message) -> None:
    """Give a signed message the headers of the message that carried it.

    The headers that describe the content stay as they are inside.
    """
    for name in inner.keys():
        if not _describes_content(name):
            del inner[name]
    for name, value in outer.raw_items():
        if not _describes_content(name):
            inner[name] = value


def read_smime_message(message: Message) -> SmimeMessage:
    """Take the signed message out of an S/MIME message.

    Only the message as a whole is read. A signed file that is attached to a
    message, or that is sent as the whole message, stays an attachment.

    The signed message gets the class of the input message. The class of mailparser
    accepts damaged headers for which the email package raises an error.

    Args:
        message: The parsed message.

    Returns:
        The message to convert, and why its content cannot be read, if so.
    """
    layers = 0
    while True:
        if message.get_content_type() == "multipart/encrypted":
            return SmimeMessage(message, "is encrypted")
        if not _is_smime_object(message):
            return SmimeMessage(message, "")
        if layers == _MAX_SIGNATURE_LAYERS:
            return SmimeMessage(message, "has too many signatures inside each other")
        payload = message.get_payload(decode=True)
        try:
            cms_type, content = _read_cms(
                payload if isinstance(payload, bytes) else b""
            )
        except _CmsError:
            return SmimeMessage(message, "has a damaged S/MIME object")
        if cms_type in (_ENVELOPED_DATA, _AUTH_ENVELOPED_DATA):
            return SmimeMessage(message, "is encrypted")
        try:
            signed_message = message_from_bytes(content or b"", _class=type(message))
        except RecursionError:
            return SmimeMessage(message, "has too many parts inside each other")
        except (TypeError, ValueError):
            return SmimeMessage(message, _NO_MESSAGE)
        if "Content-Type" not in signed_message:
            return SmimeMessage(message, _NO_MESSAGE)
        if len(signed_message) > _MAX_HEADERS:
            return SmimeMessage(message, "has too many headers in the signed content")
        _move_headers(outer=message, inner=signed_message)
        message = signed_message
        layers += 1
