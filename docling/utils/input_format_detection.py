# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Helpers that detect named input formats from a file name or JSON content."""

import json
from collections.abc import Mapping

from docling.datamodel.base_models import InputFormat

_NAMED_INPUT_FORMATS: tuple[tuple[str, InputFormat], ...] = (
    (".oxr.json", InputFormat.JSON_OXR),
    (".dclg.xml", InputFormat.XML_DOCLANG),
    (".dclg", InputFormat.XML_DOCLANG),
    (".dclx", InputFormat.DCLX),
)


def input_format_from_name(name: str) -> InputFormat | None:
    """Return the input format selected by the named suffix of ``name``.

    Args:
        name: File or stream name to inspect.

    Returns:
        The format selected by a known suffix, or ``None`` when no suffix matches.
    """
    lower_name = name.lower()
    for suffix, input_format in _NAMED_INPUT_FORMATS:
        if lower_name.endswith(suffix):
            return input_format
    return None


def json_input_format(content: bytes, formats: list[InputFormat]) -> InputFormat:
    """Select the JSON input format from the content markers.

    Docling JSON and OXR JSON share the ``application/json`` MIME type. Keep
    Docling JSON as the default and select OXR only for one of its markers.

    Args:
        content: Head of the JSON payload.
        formats: JSON formats that the caller can select.

    Returns:
        ``InputFormat.JSON_OXR`` for an OXR payload, or
        ``InputFormat.JSON_DOCLING``.
    """
    if InputFormat.JSON_OXR in formats and _is_oxr_json(content):
        return InputFormat.JSON_OXR
    return InputFormat.JSON_DOCLING


def _is_oxr_json(content: bytes) -> bool:
    """Return whether a JSON payload matches an OXR response.

    The full payload is parsed when the head is complete. A truncated head
    falls back to marker checks.

    Args:
        content: Head of the JSON payload.

    Returns:
        True for an OXR response object without a Docling ``schema_name``.
    """
    json_content = content.removeprefix(b"\xef\xbb\xbf")
    try:
        payload = json.loads(json_content)
    except (json.JSONDecodeError, UnicodeDecodeError):
        payload = None
    else:
        if not isinstance(payload, Mapping):
            return False
        if "schema_name" in payload:
            return False
        if _has_oxr_markers(payload):
            return True
        data = payload.get("data")
        if isinstance(data, Mapping):
            result = data.get("result")
            if isinstance(result, Mapping) and _has_oxr_markers(result):
                return True
        return False

    if b'"schema_name"' in json_content:
        return False
    return b'"outputs"' in json_content and b'"file_name"' in json_content


def _has_oxr_markers(payload: Mapping[str, object]) -> bool:
    """Return whether a mapping has the OXR result markers.

    Args:
        payload: JSON object to inspect.

    Returns:
        True when ``outputs`` and ``file_name`` are present and ``schema_name``
        is absent.
    """
    return (
        "outputs" in payload and "file_name" in payload and "schema_name" not in payload
    )
