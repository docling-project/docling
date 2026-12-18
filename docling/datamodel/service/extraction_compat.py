# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Server-side downgrade of the extraction result to an older schema version.

A server with a newer Docling can return an extraction result that a client
with an older Docling still parses. The client sends the version that it
accepts in the ``Accept-Docling-Extraction-Version`` header. The server applies
the registered projectors one step at a time, from its own version down to the
accepted version.

This is the same design as ``docling_core.compat`` for ``DoclingDocument``. The
two version lines are independent.

Adding a projector
------------------
When ``EXTRACTION_RESULT_VERSION`` changes from ``1.N.0`` to ``1.(N+1).0``:

1. Append the new version to ``EXTRACTION_RESULT_VERSION_HISTORY``.
2. Add a function with ``@register_projector(from_minor=N + 1, to_minor=N)`` in
   this file. It gets the JSON form of one ``ExtractionDocumentResult`` and
   returns a form that is valid for ``1.N.0``.
3. If a request feature has a result that cannot be downgraded (for example a
   new ``scope`` kind), return its version from
   ``required_extraction_result_version``. The service then rejects the request
   when the client accepts only an older version.
"""

import re
from collections.abc import Callable
from typing import Any

from docling.datamodel.extraction import (
    EXTRACTION_RESULT_VERSION,
    EXTRACTION_RESULT_VERSION_HISTORY,
)
from docling.datamodel.service.options import ExtractDocumentsOptions

ACCEPT_EXTRACTION_VERSION_HEADER = "Accept-Docling-Extraction-Version"

ExtractionProjector = Callable[[dict[str, Any]], dict[str, Any]]

_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")

# Maps (from_minor, to_minor) to a projector. Keys have from_minor == to_minor + 1.
_PROJECTORS: dict[tuple[int, int], ExtractionProjector] = {}


def register_projector(
    *, from_minor: int, to_minor: int
) -> Callable[[ExtractionProjector], ExtractionProjector]:
    """Register a projector that downgrades a result by one minor version."""
    if from_minor != to_minor + 1:
        raise ValueError("A projector must downgrade by exactly one minor version.")

    def decorator(projector: ExtractionProjector) -> ExtractionProjector:
        _PROJECTORS[(from_minor, to_minor)] = projector
        return projector

    return decorator


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version)
    if match is None:
        raise ValueError(f"Cannot parse extraction result version {version!r}.")
    major, minor, patch = match.groups()
    return int(major), int(minor), int(patch)


def check_target_version(target_version: str) -> None:
    """Raise ``ValueError`` if the server cannot return ``target_version``.

    A target that is newer than the server version is accepted: the server
    returns its own version, which the newer client parses.
    """
    target = _parse_version(target_version)
    current = _parse_version(EXTRACTION_RESULT_VERSION)
    oldest = _parse_version(EXTRACTION_RESULT_VERSION_HISTORY[0])
    if target[0] != current[0]:
        raise ValueError(
            f"Cannot project across major versions: the result is "
            f"{EXTRACTION_RESULT_VERSION}, the target is {target_version}."
        )
    if target < oldest:
        raise ValueError(
            f"Target version {target_version!r} is below the oldest supported "
            f"extraction result version {EXTRACTION_RESULT_VERSION_HISTORY[0]!r}."
        )


def required_extraction_result_version(options: ExtractDocumentsOptions) -> str:
    """Return the lowest result version that can represent this request.

    No option needs more than the first version today. An option whose result
    cannot be downgraded must return the version that introduced it.
    """
    return EXTRACTION_RESULT_VERSION_HISTORY[0]


def check_request_version(
    options: ExtractDocumentsOptions, target_version: str | None
) -> None:
    """Raise ``ValueError`` if the accepted version cannot hold the result."""
    if target_version is None:
        return
    check_target_version(target_version)
    required = required_extraction_result_version(options)
    if _parse_version(target_version) < _parse_version(required):
        raise ValueError(
            f"This request needs extraction result version {required} or newer, "
            f"but the client accepts {target_version}. Use a newer client."
        )


def project_extraction_document(
    document: dict[str, Any], target_version: str | None
) -> dict[str, Any]:
    """Return one result document in the JSON form of ``target_version``.

    ``document`` is the JSON form of an ``ExtractionDocumentResult``. Without a
    target, or with a target that is not older than the document, the document
    is returned unchanged.
    """
    if target_version is None:
        return document
    check_target_version(target_version)
    target_minor = _parse_version(target_version)[1]
    major, current_minor, _ = _parse_version(str(document["version"]))
    while current_minor > target_minor:
        projector = _PROJECTORS.get((current_minor, current_minor - 1))
        if projector is None:
            raise ValueError(
                f"No projector is registered for extraction result "
                f"{major}.{current_minor}.0 -> {major}.{current_minor - 1}.0."
            )
        # Copy, so that the version of the caller's document does not change.
        document = dict(projector(document))
        current_minor -= 1
        document["version"] = f"{major}.{current_minor}.0"
    return document


def project_extraction_response(
    response: dict[str, Any], target_version: str | None
) -> dict[str, Any]:
    """Return an in-body extraction response in the JSON form of ``target_version``.

    ``response`` is the JSON form of an ``ExtractDocumentResponse``. Each
    document is projected, and the ``version`` of the response follows.
    """
    if target_version is None:
        return response
    check_target_version(target_version)
    projected = dict(response)
    projected["documents"] = [
        project_extraction_document(document, target_version)
        for document in response["documents"]
    ]
    major, target_minor, _ = _parse_version(target_version)
    if target_minor < _parse_version(str(response["version"]))[1]:
        projected["version"] = f"{major}.{target_minor}.0"
    return projected
