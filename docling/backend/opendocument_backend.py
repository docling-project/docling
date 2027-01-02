# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Backends to parse OpenDocument formats (ODT, ODS, ODP).

The backends leverage the ``odfdo`` library (https://github.com/jdum/odfdo) to
read the underlying XML structure and translate it into a :class:`DoclingDocument`.

The conventions used here mirror the corresponding Microsoft Office backends
(:mod:`docling.backend.msword_backend`, :mod:`docling.backend.mspowerpoint_backend`,
:mod:`docling.backend.msexcel_backend`).
"""

from docling.backend.opendocument import (
    OdpDocumentBackend,
    OdsDocumentBackend,
    OdtDocumentBackend,
)

__all__ = [
    "OdpDocumentBackend",
    "OdsDocumentBackend",
    "OdtDocumentBackend",
]
