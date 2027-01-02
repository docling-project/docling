# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Reader for Apple's IWA (iWork Archive) container format.

Pages, Numbers and Keynote from 2013 onwards store their documents as
``Index/*.iwa`` members inside the package. Apple has never published the
schemas, but the container itself is straightforward and stable:

1. An ``.iwa`` file is a sequence of chunks. Each chunk has a four-byte header —
   one compression tag (``0x00`` for Snappy) plus a three-byte little-endian
   payload length — followed by that many bytes of **raw** Snappy: no stream
   identifier, no CRC-32C, so a framed Snappy decoder cannot read it.
2. Concatenating the decompressed chunks yields a stream of archives. Each is a
   varint length, a ``TSP.ArchiveInfo`` message carrying an object identifier and
   one or more ``MessageInfo`` descriptors, then the payload bytes each
   descriptor claims.

That is enough to walk the document's object graph without any ``.proto``
definitions: the fields this backend needs are read positionally by
:func:`read_fields`. Only the message *type numbers* are format knowledge, and
those live in the Pages backend rather than here.
"""

import logging
import zipfile
from collections.abc import Iterator
from typing import NamedTuple

from docling.backend.utils.archive_limits import ArchiveLimitError
from docling.exceptions import DocumentLoadError

try:
    import pyarrow as pa

    _SNAPPY_CODEC = pa.Codec("snappy") if pa.Codec.is_available("snappy") else None
except ImportError:
    _SNAPPY_CODEC = None

_log = logging.getLogger(__name__)

_SNAPPY_TAG = 0x00
_HEADER_LEN = 4

# Protobuf wire types.
_WIRE_VARINT = 0
_WIRE_64BIT = 1
_WIRE_LENGTH_DELIMITED = 2
_WIRE_32BIT = 5
_VARINT_CONTINUES = 0x80

# Snappy element tags, taken from the low two bits of each tag byte.
_TAG_LITERAL = 0
_TAG_COPY_1B = 1
_TAG_COPY_2B = 2

# A decompressed archive stream must stay under this to bound memory use for a
# hostile container. Real Pages documents decompress to a few MB at most.
_MAX_STREAM_BYTES = 256 * 1024 * 1024
_SNAPPY_MAX_EXPANSION = 22

FieldMap = dict[int, list[int | bytes]]


class IWAObject(NamedTuple):
    """One archived object: its identifier, message type and raw payload."""

    identifier: int
    message_type: int
    payload: bytes


def read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    """Read a base-128 varint, returning the value and the new position."""
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise DocumentLoadError("Truncated varint in IWA stream.")
        if shift > 63:
            raise DocumentLoadError("Overlong varint in IWA stream.")
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def read_fields(buf: bytes) -> FieldMap:
    """Decode a protobuf message into ``{field_number: [values]}``.

    Values are ``int`` for varint and fixed-width fields and ``bytes`` for
    length-delimited ones, which the caller re-reads as a nested message, a
    UTF-8 string or a packed value as the field requires. Groups (wire types 3
    and 4) are obsolete and unused by iWork, so they are rejected.

    Every object in a document passes through here, most of them small and almost
    all of their varints one byte long. Such a varint is its own value, so only the
    longer ones are handed to :func:`read_varint`.
    """
    fields: FieldMap = {}
    pos = 0
    size = len(buf)
    try:
        while pos < size:
            key = buf[pos]
            pos += 1
            if key >= _VARINT_CONTINUES:
                key, pos = read_varint(buf, pos - 1)
            wire_type = key & 0x07
            value: int | bytes
            if wire_type == _WIRE_LENGTH_DELIMITED:
                length = buf[pos]
                pos += 1
                if length >= _VARINT_CONTINUES:
                    length, pos = read_varint(buf, pos - 1)
                end = pos + length
                if end > size:
                    raise DocumentLoadError("Truncated length-delimited IWA field.")
                value = buf[pos:end]
                pos = end
            elif wire_type == _WIRE_VARINT:
                value = buf[pos]
                pos += 1
                if value >= _VARINT_CONTINUES:
                    value, pos = read_varint(buf, pos - 1)
            elif wire_type == _WIRE_32BIT:
                value = buf[pos : pos + 4]
                pos += 4
            elif wire_type == _WIRE_64BIT:
                value = buf[pos : pos + 8]
                pos += 8
            else:
                raise DocumentLoadError(
                    f"Unsupported protobuf wire type {wire_type} in IWA stream."
                )
            field_no = key >> 3
            if field_no in fields:
                fields[field_no].append(value)
            else:
                fields[field_no] = [value]
    except IndexError as exc:
        raise DocumentLoadError("Truncated varint in IWA stream.") from exc
    return fields


def read_reference(buf: bytes) -> int | None:
    """Read a ``TSP.Reference``, whose only field is the target object id."""
    target = read_fields(buf).get(1, [None])[0]
    return target if isinstance(target, int) else None


def decompress_snappy_block(block: bytes, limit: int = _MAX_STREAM_BYTES) -> bytes:
    """Decompress one raw Snappy block, emitting at most ``limit`` bytes.

    A block is decoded by pyarrow when it is installed, and by
    :func:`_decode_snappy_elements` otherwise, so iWork documents need no compiled
    dependency. Both give the same bytes. pyarrow does not say what is wrong with a
    block it refuses, so such a block goes through the Python decoder as well, which
    raises the error to report.

    Raw Snappy expands by up to 21.33x — a three-byte copy tag emits 64 bytes —
    and the IWA chunk length field is three bytes wide, so a single chunk may
    declare 16.7 MB and expand to roughly 358 MB. The declared size is therefore
    checked before any work happens: against ``limit``, and, because pyarrow
    allocates that size up front, against what a block this long can reach.

    Args:
        block: The compressed block.
        limit: The largest declared size to accept.

    Returns:
        The decompressed bytes, exactly as many as the block declares.

    Raises:
        DocumentLoadError: If the block is malformed or declares more than
            ``limit`` bytes.
    """
    expected, pos = read_varint(block, 0)
    if expected > limit:
        raise DocumentLoadError(
            f"Snappy block declares {expected} bytes, over the {limit} byte limit."
        )
    if _SNAPPY_CODEC is not None and expected <= _SNAPPY_MAX_EXPANSION * len(block):
        try:
            return _SNAPPY_CODEC.decompress(block, expected, asbytes=True)
        except (OSError, ValueError):
            _log.debug("pyarrow refused a Snappy block of %d bytes.", len(block))
    return _decode_snappy_elements(block, pos, expected)


def _decode_snappy_elements(block: bytes, pos: int, expected: int) -> bytes:
    """Decode the literal and copy elements that follow a Snappy block's preamble.

    iWork needs only the decompressor, and that half of Snappy is small. The copy
    with a two-byte offset is tested for first because it is the most common element
    in iWork documents. A literal whose tag gives a length of 61 to 64 keeps its real
    length in the next one to four bytes. A copy may overlap its own output, which is
    how Snappy encodes repeated runs: the bytes from its start are then repeated until
    they fill its length.

    The output is checked against ``expected`` as it grows, because a hostile block
    can declare a small size and then emit far more.

    Args:
        block: The compressed block.
        pos: Where its elements begin.
        expected: How many bytes the block declares.

    Returns:
        The decompressed bytes.

    Raises:
        DocumentLoadError: If the elements are malformed, or emit more or fewer
            bytes than ``expected``.
    """
    out = bytearray()
    written = 0
    size = len(block)

    while pos < size:
        tag = block[pos]
        pos += 1
        kind = tag & 0x03

        if kind == _TAG_COPY_2B:
            if pos + 2 > size:
                raise DocumentLoadError("Truncated Snappy copy offset.")
            length = (tag >> 2) + 1
            offset = block[pos] | block[pos + 1] << 8
            pos += 2
        elif kind == _TAG_LITERAL:
            length = (tag >> 2) + 1
            if length > 60:
                extra = length - 60
                if pos + extra > size:
                    raise DocumentLoadError("Truncated Snappy literal length.")
                length = int.from_bytes(block[pos : pos + extra], "little") + 1
                pos += extra
            end = pos + length
            if end > size:
                raise DocumentLoadError("Truncated Snappy literal.")
            out += block[pos:end]
            pos = end
            written += length
            if written > expected:
                raise DocumentLoadError(
                    f"Snappy block emitted more than the {expected} bytes it declared."
                )
            continue
        elif kind == _TAG_COPY_1B:
            if pos >= size:
                raise DocumentLoadError("Truncated Snappy copy offset.")
            length = 4 + ((tag >> 2) & 0x07)
            offset = (tag >> 5) << 8 | block[pos]
            pos += 1
        else:
            if pos + 4 > size:
                raise DocumentLoadError("Truncated Snappy copy offset.")
            length = (tag >> 2) + 1
            offset = int.from_bytes(block[pos : pos + 4], "little")
            pos += 4

        start = written - offset
        if offset == 0 or start < 0:
            raise DocumentLoadError("Snappy copy offset outside the output window.")
        if offset >= length:
            out += out[start : start + length]
        else:
            out += (out[start:] * (length // offset + 1))[:length]
        written += length
        if written > expected:
            raise DocumentLoadError(
                f"Snappy block emitted more than the {expected} bytes it declared."
            )

    if written != expected:
        raise DocumentLoadError(
            f"Snappy block decoded to {written} bytes, expected {expected}."
        )
    return bytes(out)


def decompress(data: bytes, budget: int | None = None) -> bytes:
    """Concatenate the decompressed chunks of one ``.iwa`` member.

    Args:
        data: The stored bytes of the member.
        budget: The most bytes the caller can still accept, when the stream is
            one of several that share a limit. The per-stream ceiling applies
            either way.

    Returns:
        The decompressed stream.

    Raises:
        ArchiveLimitError: If the stream would decompress past ``budget``.
        DocumentLoadError: If the stream is malformed or passes the per-stream
            ceiling.
    """
    out = bytearray()
    pos = 0
    while pos < len(data):
        if pos + _HEADER_LEN > len(data):
            raise DocumentLoadError("Truncated IWA chunk header.")
        tag = data[pos]
        length = int.from_bytes(data[pos + 1 : pos + _HEADER_LEN], "little")
        pos += _HEADER_LEN
        if tag != _SNAPPY_TAG:
            raise DocumentLoadError(
                f"Unsupported IWA chunk compression tag 0x{tag:02x}."
            )
        block = data[pos : pos + length]
        if len(block) != length:
            raise DocumentLoadError("Truncated IWA chunk payload.")
        pos += length
        if budget is not None:
            # A block never emits more than it declares, so checking the
            # declared size refuses the block before any work happens.
            expected, _ = read_varint(block, 0)
            if len(out) + expected > budget:
                raise ArchiveLimitError(
                    f"IWA stream decompresses past the {budget} bytes left "
                    "in its budget."
                )
        # Raw Snappy: the chunk carries no stream framing or checksum. Passing the
        # remaining budget makes _MAX_STREAM_BYTES a true ceiling for the stream,
        # rather than the ceiling plus one whole block.
        out += decompress_snappy_block(block, _MAX_STREAM_BYTES - len(out))
    return bytes(out)


def iter_objects(data: bytes) -> Iterator[IWAObject]:
    """Yield every archived object in one stored ``.iwa`` member."""
    yield from iter_stream_objects(decompress(data))


def iter_stream_objects(stream: bytes) -> Iterator[IWAObject]:
    """Yield every archived object in one decompressed ``.iwa`` stream."""
    pos = 0
    while pos < len(stream):
        info_len, pos = read_varint(stream, pos)
        if pos + info_len > len(stream):
            raise DocumentLoadError("Truncated TSP.ArchiveInfo in IWA stream.")
        info = read_fields(stream[pos : pos + info_len])
        pos += info_len

        identifier = info.get(1, [0])[0]
        if not isinstance(identifier, int):
            raise DocumentLoadError("Malformed object identifier in IWA stream.")

        for message_info in info.get(2, []):
            if not isinstance(message_info, bytes):
                continue
            message = read_fields(message_info)
            message_type = message.get(1, [0])[0]
            payload_len = message.get(3, [0])[0]
            if not isinstance(message_type, int) or not isinstance(payload_len, int):
                raise DocumentLoadError("Malformed MessageInfo in IWA stream.")
            if pos + payload_len > len(stream):
                raise DocumentLoadError("Truncated object payload in IWA stream.")
            yield IWAObject(identifier, message_type, stream[pos : pos + payload_len])
            pos += payload_len


READABLE_COMPRESSION_METHODS = frozenset(
    {
        zipfile.ZIP_STORED,
        zipfile.ZIP_DEFLATED,
        zipfile.ZIP_BZIP2,
        zipfile.ZIP_LZMA,
    }
)
"""Compression methods ZIP defines and :mod:`zipfile` can open.

A member using anything else cannot be read, which for iWork means it is
encrypted: Pages writes a compression method outside this set instead of
setting the standard encryption flag.
"""


def is_encrypted(info: zipfile.ZipInfo) -> bool:
    """Report whether an archive member cannot be read because it is encrypted.

    Standard ZIP encryption sets bit 0 of the general-purpose flags. Pages does
    not use that: it leaves the flag clear and writes a compression method
    outside the set ZIP defines, so both signals are needed.

    Args:
        info: The archive member to inspect.

    Returns:
        Whether the member appears to be encrypted.
    """
    if info.flag_bits & 0x1:
        return True
    return info.compress_type not in READABLE_COMPRESSION_METHODS
