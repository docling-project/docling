# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import codecs
import logging
from io import BytesIO
from pathlib import Path
from typing import Union

_log = logging.getLogger(__name__)

# Latin-1 decodes any byte sequence, so it has to be the last resort.
_ENCODINGS = ("utf-8", "cp1252", "latin-1")

# A byte-order mark states the encoding. The UTF-32 LE mark starts with the
# UTF-16 LE mark, so UTF-32 is tested first.
_BOM_ENCODINGS = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


def _encodings(head: bytes) -> tuple[str, ...]:
    """Return the encodings to try, the one a byte-order mark states first."""
    for bom, encoding in _BOM_ENCODINGS:
        if head.startswith(bom):
            return (encoding, *_ENCODINGS)
    return _ENCODINGS


def decode_latex_content(path_or_stream: Union[BytesIO, Path]) -> str:
    latex_text = ""
    if isinstance(path_or_stream, BytesIO):
        raw_bytes = path_or_stream.getvalue()

        for encoding in _encodings(raw_bytes):
            try:
                latex_text = raw_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if not latex_text:
            _log.warning("Failed to decode LaTeX content, using replacement mode")
            latex_text = raw_bytes.decode("utf-8", errors="replace")
    elif isinstance(path_or_stream, Path):
        try:
            with open(path_or_stream, "rb") as f:
                head = f.read(4)
        except OSError:
            head = b""
        for encoding in _encodings(head):
            try:
                with open(path_or_stream, encoding=encoding) as f:
                    latex_text = f.read()
                break
            except UnicodeDecodeError:
                continue
            except FileNotFoundError:
                _log.error(f"LaTeX file not found: {path_or_stream}")
                break
            except OSError as e:
                _log.error(f"Error reading LaTeX file: {e}")
                break
    return latex_text
