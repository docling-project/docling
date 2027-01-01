# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Decoding of plain-text documents that carry no declared encoding."""

import codecs
import logging
import re
from io import BytesIO
from pathlib import Path
from typing import Final, Optional, Union

from docling.exceptions import DocumentLoadError

_log = logging.getLogger(__name__)

# The UTF-8 codec that drops a leading byte-order mark. It decodes exactly as
# ``utf-8`` when no mark is present, so it is the codec to use wherever UTF-8
# content may or may not carry one.
UTF8_BOM_ENCODING: Final[str] = "utf-8-sig"

# A byte-order mark states the encoding, so it settles the question before
# anything is guessed. UTF-32 is tested first because the UTF-32 LE mark starts
# with the UTF-16 LE mark, and the reverse order reads UTF-32 as UTF-16.
_BOM_ENCODINGS: tuple[tuple[bytes, str], ...] = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, UTF8_BOM_ENCODING),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)

# The one encoding guessed after UTF-8. It covers the Windows-codepage files
# this fallback exists for and nothing follows it, so bytes it cannot map are
# an error rather than another guess.
_FALLBACK_ENCODING: str = "cp1252"

# Above this share of well-formed UTF-8 among the non-ASCII bytes, the input
# reads as UTF-8 with damage rather than as a different encoding. Measured on
# document-length samples: UTF-8 with one stray byte scores 0.99 to 1.00,
# cp1252, latin-1 and KOI8-R score 0.00, Shift-JIS and GBK 0.26 to 0.29.
_UTF8_DAMAGE_THRESHOLD: float = 0.5

_SET_ENCODING_HINT = (
    "Set the `encoding` backend option (for example "
    '`MarkdownBackendOptions(encoding="shift_jis")`) to decode it explicitly.'
)


def _utf8_sequence_length(raw: bytes, start: int) -> int:
    """Length of the well-formed UTF-8 sequence at ``start``, or 0 if there is none."""
    lead = raw[start]
    if 0xC2 <= lead <= 0xDF:
        length = 2
    elif 0xE0 <= lead <= 0xEF:
        length = 3
    elif 0xF0 <= lead <= 0xF4:
        length = 4
    else:
        return 0

    chunk = raw[start : start + length]
    if len(chunk) != length:
        return 0
    try:
        # Python's own validator, so overlong forms and surrogates are rejected
        # without restating the rules here.
        chunk.decode("utf-8")
    except UnicodeDecodeError:
        return 0
    return length


def _utf8_high_byte_coverage(raw: bytes) -> float:
    """Share of the non-ASCII bytes that belong to well-formed UTF-8 sequences.

    A file that is UTF-8 apart from a few damaged bytes scores near 1, because
    everything else still validates. A file in a single-byte legacy encoding
    scores near 0, because its high bytes form no sequences at all. That
    separates damage, which must be reported, from an encoding we can guess.
    """
    high = 0
    covered = 0
    index = 0
    while index < len(raw):
        if raw[index] < 0x80:
            index += 1
            continue
        length = _utf8_sequence_length(raw, index)
        if length:
            high += length
            covered += length
            index += length
        else:
            high += 1
            index += 1
    return covered / high if high else 0.0


def _decode_bytes(raw: bytes, encoding: Optional[str] = None) -> str:
    if encoding is not None:
        try:
            text = raw.decode(encoding)
        except (UnicodeDecodeError, LookupError) as error:
            raise DocumentLoadError(
                f"Could not decode the document with the requested encoding "
                f"{encoding!r}: {error}"
            ) from error
        # A leading U+FEFF is a byte-order mark, never content, so it is
        # dropped whatever codec was asked for: ``utf-8-sig`` and the
        # auto-detecting UTF-16/32 codecs strip it on their own, while an
        # explicit-endianness variant such as ``utf-16-le`` keeps it (see
        # issue #4846). Codecs that are not Unicode never decode the mark to
        # U+FEFF -- cp1252 yields "ï»¿" -- so only a real mark is dropped.
        return text.removeprefix("\ufeff")

    for bom, bom_encoding in _BOM_ENCODINGS:
        if raw.startswith(bom):
            try:
                return raw.decode(bom_encoding)
            except UnicodeDecodeError as error:
                raise DocumentLoadError(
                    f"Could not decode the document with the BOM-detected encoding "
                    f"{bom_encoding!r}: {error}"
                ) from error

    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as utf8_error:
        coverage = _utf8_high_byte_coverage(raw)
        if coverage >= _UTF8_DAMAGE_THRESHOLD:
            raise DocumentLoadError(
                f"The document is not valid UTF-8, but {coverage:.0%} of its "
                f"non-ASCII bytes still form well-formed UTF-8 sequences, so it "
                f"reads as damaged UTF-8 rather than as another encoding. "
                f"Decoding it as {_FALLBACK_ENCODING} would turn the damage into "
                f"text that looks fine and is not. {_SET_ENCODING_HINT}"
            ) from utf8_error

        try:
            text = raw.decode(_FALLBACK_ENCODING)
        except UnicodeDecodeError as fallback_error:
            raise _unreliable_encoding_error() from fallback_error

        if _looks_like_non_western_mojibake(text):
            raise _unreliable_encoding_error() from utf8_error

        _log.warning(
            "Document is not UTF-8; decoded it as %s. Text in any other "
            "single-byte or multi-byte encoding will be wrong. %s",
            _FALLBACK_ENCODING,
            _SET_ENCODING_HINT,
        )
        return text


def _unreliable_encoding_error() -> DocumentLoadError:
    return DocumentLoadError(
        f"The document is neither UTF-8 nor {_FALLBACK_ENCODING}, and its "
        f"encoding is not declared, so it cannot be decoded reliably. "
        f"{_SET_ENCODING_HINT}"
    )


_LETTER_WORD_RE: Final = re.compile(r"[^\W\d_]+")


_MIN_MOJIBAKE_WORD_LEN: Final = 3
_MIN_PURE_CHARS_WHEN_ASCII_DOMINATES: Final = 12


def _looks_like_non_western_mojibake(text: str) -> bool:
    """Return True when non-ASCII letter words lack ASCII letters.

    Western European languages encoded in cp1252 almost always pair accented
    letters with ASCII letters in multi-letter words (for example, ``café`` or
    ``Größe``). Non-Western single-byte encodings such as cp1251, KOI8-R,
    cp1253, cp1255, and cp1256 decode under cp1252 to words of 3 or more
    letters consisting solely of non-ASCII letters. Requiring a character floor
    when ASCII words outnumber non-ASCII words prevents short Western tokens
    (such as ``þú``, ``çà``, ``ºª``, or isolated ``äöü``) from failing valid
    cp1252 files.
    """
    ascii_words = 0
    non_ascii_words = 0
    pure_non_ascii_words = 0
    pure_non_ascii_chars = 0
    for match in _LETTER_WORD_RE.finditer(text):
        word = match.group()
        if word.isascii():
            ascii_words += 1
            continue
        if len(word) < _MIN_MOJIBAKE_WORD_LEN:
            continue
        non_ascii_words += 1
        if not any(ch.isascii() for ch in word):
            pure_non_ascii_words += 1
            pure_non_ascii_chars += len(word)
    if non_ascii_words == 0 or pure_non_ascii_words * 2 <= non_ascii_words:
        return False
    if (
        ascii_words > non_ascii_words
        and pure_non_ascii_chars < _MIN_PURE_CHARS_WHEN_ASCII_DOMINATES
    ):
        return False
    return True


def decode_text(
    path_or_stream: Union[BytesIO, Path], encoding: Optional[str] = None
) -> str:
    """Read a plain-text document and decode it.

    With ``encoding`` set, the content is decoded with it and nothing is
    guessed; a leading byte-order mark is dropped either way, whichever
    Unicode codec was asked for. Without it, a byte-order mark is honoured,
    then UTF-8 is tried, then cp1252; input that is none of those raises
    ``DocumentLoadError`` rather than being re-decoded into mojibake.

    Line endings are translated as text-mode ``open()`` does, so a document
    converts the same way whether it arrives as a path or as a stream.

    Raises:
        DocumentLoadError: If the document cannot be decoded with its requested
            or BOM-detected encoding, or the UTF-8/cp1252 fallback fails.
    """
    raw = (
        path_or_stream.getvalue()
        if isinstance(path_or_stream, BytesIO)
        else path_or_stream.read_bytes()
    )
    text = _decode_bytes(raw, encoding)
    return text.replace("\r\n", "\n").replace("\r", "\n")
