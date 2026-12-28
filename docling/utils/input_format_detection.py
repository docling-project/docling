# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Helpers that detect named input formats from a file name or JSON content."""

from docling.datamodel.base_models import InputFormat

_NAMED_INPUT_FORMATS: tuple[tuple[str, InputFormat], ...] = (
    (".oxr.json", InputFormat.JSON_OXR),
    (".dclg.xml", InputFormat.XML_DOCLANG),
    (".dclg", InputFormat.XML_DOCLANG),
    (".dclx", InputFormat.DCLX),
)


def input_format_from_name(name: str) -> InputFormat | None:
    """Return the input format selected by the named suffix of ``name``."""
    lower_name = name.lower()
    for suffix, input_format in _NAMED_INPUT_FORMATS:
        if lower_name.endswith(suffix):
            return input_format
    return None


def json_input_format(content: bytes, formats: list[InputFormat]) -> InputFormat:
    """Select the JSON input format from the content markers.

    Docling JSON and OXR JSON share the ``application/json`` MIME type. Keep
    Docling JSON as the default and select OXR only for one of its markers.
    """
    if InputFormat.JSON_OXR in formats and _is_oxr_json(content):
        return InputFormat.JSON_OXR
    return InputFormat.JSON_DOCLING


def _is_oxr_json(content: bytes) -> bool:
    """Return whether the head of a JSON payload matches an OXR response."""
    if b'"schema_name"' in content:
        return False
    return b'"outputs"' in content and b'"file_name"' in content
