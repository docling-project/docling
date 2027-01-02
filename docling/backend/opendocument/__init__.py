# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""OpenDocument format backends (ODT, ODS, ODP)."""

from docling.backend.opendocument.odp import OdpDocumentBackend
from docling.backend.opendocument.ods import OdsDocumentBackend
from docling.backend.opendocument.odt import OdtDocumentBackend

__all__ = [
    "OdpDocumentBackend",
    "OdsDocumentBackend",
    "OdtDocumentBackend",
]
