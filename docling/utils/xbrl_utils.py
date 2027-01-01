# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Helpers to detect XBRL and inline XBRL (iXBRL) documents.

The helpers do not import Arelle, so format detection works without the XBRL extra.
"""

import re
from typing import Final

_ROOT_TAG_RE: Final = re.compile(
    rb"<(?:[\w.-]+:)?(?:html|xhtml)\b[^>]*>", re.IGNORECASE
)
_IXBRL_NAMESPACE_RE: Final = re.compile(
    rb"""\bxmlns:[\w.-]+\s*=\s*["']http://www\.xbrl\.org/(?:2008|2013)/inlineXBRL["']"""
)


def _strip_xml_prolog(head: bytes) -> bytes:
    """Strip XML comments, processing instructions, and doctypes in O(n) time."""
    if b"<" not in head:
        return head

    parts: list[bytes] = []
    emitted = 0
    pos = 0
    comment_dead = False
    pi_dead = False
    doctype_dead = False

    while (idx := head.find(b"<", pos)) != -1:
        if head.startswith(b"<!--", idx):
            if not comment_dead:
                end = head.find(b"-->", idx + 4)
                if end != -1:
                    parts.append(head[emitted:idx])
                    emitted = end + 3
                    pos = emitted
                    continue
                comment_dead = True
            pos = idx + 4
        elif head.startswith(b"<?", idx):
            if not pi_dead:
                end = head.find(b"?>", idx + 2)
                if end != -1:
                    parts.append(head[emitted:idx])
                    emitted = end + 2
                    pos = emitted
                    continue
                pi_dead = True
            pos = idx + 2
        elif head[idx : idx + 9].lower() == b"<!doctype":
            if not doctype_dead:
                end = head.find(b">", idx + 9)
                if end != -1:
                    parts.append(head[emitted:idx])
                    emitted = end + 1
                    pos = emitted
                    continue
                doctype_dead = True
            pos = idx + 9
        else:
            pos = idx + 1

    if not parts:
        return head
    parts.append(head[emitted:])
    return b"".join(parts)


def is_xbrl(content_str: str) -> bool:
    """Return whether a text contains the markers of an XBRL instance document.

    The markers are the 2003 instance namespace and an element name that starts
    with `<xbrl` (for example `<xbrl` or a prefixed `<xbrli:xbrl`).

    Args:
        content_str: Text to inspect.

    Returns:
        True if both markers are found, False otherwise.
    """
    return (
        "http://www.xbrl.org/2003/instance" in content_str
        and "<xbrl" in content_str.lower()
    )


def is_ixbrl(head: bytes) -> bool:
    """Return whether a document is inline XBRL (iXBRL) from its first bytes.

    A document is iXBRL when its root `html` or `xhtml` element declares the
    inline XBRL namespace (2008 or 2013 version). Comments, processing
    instructions and the doctype before the root element are ignored, so text
    that only mentions the namespace does not match.

    Args:
        head: The first bytes of the document, up to and including its root tag.

    Returns:
        True if the root element declares the inline XBRL namespace.
    """
    root = _ROOT_TAG_RE.search(_strip_xml_prolog(head))
    return root is not None and _IXBRL_NAMESPACE_RE.search(root.group(0)) is not None
