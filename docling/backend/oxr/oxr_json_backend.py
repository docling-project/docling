# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Document backend for a saved SoMark OXR parse result."""

import logging
from io import BytesIO
from pathlib import Path

from docling_core.types.doc import DoclingDocument
from typing_extensions import override

from docling.backend.abstract_backend import DeclarativeDocumentBackend
from docling.datamodel.backend_options import BackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.exceptions import DocumentLoadError
from docling.utils.oxr_utils import parse_oxr_result

_log = logging.getLogger(__name__)


class OxrJSONBackend(DeclarativeDocumentBackend):
    """Backend for a saved OXR parse response.

    The response is converted by :func:`docling.utils.oxr_utils.parse_oxr_result`
    without a recognition pipeline. ``backend_options.enable_local_fetch``
    controls whether picture files named by the OXR host are read; they are
    skipped by default.
    """

    @override
    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: BytesIO | Path,
        options: BackendOptions | None = None,
    ) -> None:
        """Load the OXR payload into a document.

        Args:
            in_doc: Input document metadata.
            path_or_stream: OXR JSON file or stream.
            options: Backend options.

        Raises:
            DocumentLoadError: If the OXR payload cannot be parsed.
        """
        super().__init__(in_doc, path_or_stream, options)

        # Store the converted document or the conversion error in a mutually
        # exclusive way, so the original failure can chain into DocumentLoadError.
        self._doc_or_err = self._get_doc_or_err()
        if isinstance(self._doc_or_err, Exception):
            _log.warning("%s: %s", self.file.name, self._doc_or_err)
            raise DocumentLoadError(
                str(self._doc_or_err) or "The OXR JSON could not be parsed."
            ) from self._doc_or_err

    @override
    def is_valid(self) -> bool:
        """Return whether the OXR payload was converted into a document.

        Returns:
            True after a successful load.
        """
        return isinstance(self._doc_or_err, DoclingDocument)

    @classmethod
    @override
    def supports_pagination(cls) -> bool:
        """Return whether the backend exposes one page at a time.

        Returns:
            False because the declarative document holds every page.
        """
        # The declarative document already holds every page.
        return False

    @classmethod
    @override
    def supported_formats(cls) -> set[InputFormat]:
        """Return the input formats that this backend accepts.

        Returns:
            The set that contains the OXR JSON format.
        """
        return {InputFormat.JSON_OXR}

    def _get_doc_or_err(self) -> DoclingDocument | Exception:
        """Return the converted document or a load error.

        Returns:
            A document, or an expected load error for the constructor.
        """
        try:
            if isinstance(self.path_or_stream, Path):
                content = self.path_or_stream.read_bytes()
                base_dir: Path | None = self.path_or_stream.parent
            elif isinstance(self.path_or_stream, BytesIO):
                content = self.path_or_stream.getvalue()
                base_dir = None
            else:
                raise RuntimeError(f"Unexpected: {type(self.path_or_stream)=}")
            return parse_oxr_result(
                content,
                load_local_images=self.options.enable_local_fetch,
                base_dir=base_dir,
            )
        except (OSError, ValueError) as e:
            return e

    @override
    def convert(self) -> DoclingDocument:
        """Return the converted document.

        Returns:
            The converted document.

        Raises:
            Exception: The stored load error.
        """
        if isinstance(self._doc_or_err, DoclingDocument):
            return self._doc_or_err
        raise self._doc_or_err
