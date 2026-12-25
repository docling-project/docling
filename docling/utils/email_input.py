# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Detect an e-mail message from the header block at its start.

Format detection uses it for a message whose name has no known extension, such
as a file in a Maildir folder or an upload saved without its name.
"""

import re
from typing import Final

from docling.datamodel.base_models import (
    FormatToExtensions,
    FormatToMimeType,
    InputFormat,
)

_HEADER_FIELD_RE: Final = re.compile(r"[!-9;-~]+:")
"""The start of an RFC 5322 header line: a field name, then a colon.

A field name is any printable US-ASCII character except the colon.
"""

_ORIGIN_FIELDS: Final = frozenset({"from", "received", "return-path"})
"""Header fields that only an e-mail message starts with.

Every message has a ``From`` field. A delivered message also starts with the
``Received`` and ``Return-Path`` fields that mail servers add, and a long block
of them can push ``From`` past the part of the file that is read.
"""


def email_mime(head: bytes, ext: str | None = None) -> str | None:
    """Return the e-mail mime type if a document starts with a header block.

    Run this check before the HTML check of format detection: the HTML part of
    a message can hold an XHTML doctype, which that check finds anywhere.

    Args:
        head: The first bytes of the document.
        ext: The file extension, if any. A plain-text extension keeps its
          Markdown fallback.

    Returns:
        The e-mail mime type if every line before the first blank line is a
          header field or its folded continuation, and one of the fields is
          ``From``, ``Received`` or ``Return-Path``; otherwise None.
    """
    if (ext or "").lower() in FormatToExtensions[InputFormat.MD]:
        return None
    # Header fields are ASCII. Latin-1 decodes every byte, so an 8-bit value
    # in a header cannot stop the check. The head can end inside a line, so
    # the text after the last line break is left out.
    text = head.decode("latin-1").rpartition("\n")[0]
    fields: set[str] = set()
    for line in text.split("\n"):
        line = line.rstrip("\r")
        if not line:
            break
        if line[0] in " \t":
            if not fields:
                return None
            continue
        match = _HEADER_FIELD_RE.match(line)
        if match is None:
            return None
        fields.add(match.group()[:-1].lower())
    if fields & _ORIGIN_FIELDS:
        return FormatToMimeType[InputFormat.EMAIL][0]
    return None
