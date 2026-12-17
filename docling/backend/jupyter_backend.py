# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Backend for Jupyter notebooks (.ipynb files)."""

import json
import logging
import re
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from docling_core.types.doc import (
    CodeLanguageLabel,
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
)
from typing_extensions import override

from docling.backend.abstract_backend import (
    AbstractDocumentBackend,
    DeclarativeDocumentBackend,
)
from docling.backend.html_backend import HTMLDocumentBackend
from docling.backend.md_backend import MarkdownDocumentBackend
from docling.backend.utils.image_resource_loader import ImageResourceLoader
from docling.datamodel.backend_options import (
    BackendOptions,
    HTMLBackendOptions,
    JupyterNotebookBackendOptions,
    MarkdownBackendOptions,
)
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.exceptions import DocumentLoadError
from docling.utils.code_language import normalize_code_language
from docling.utils.text_decoding import UTF8_BOM_ENCODING

_log = logging.getLogger(__name__)

# The oldest notebook format this backend reads. nbformat 3 and older nest the
# cells in "worksheets" and use other field names.
_MIN_NBFORMAT = 4

# The output representations that become a picture, in order of preference.
# SVG is left out: it cannot be decoded into a raster image.
_IMAGE_MIMES = ("image/png", "image/jpeg", "image/gif", "image/webp")

# ANSI escape sequences (colors, cursor moves) that IPython writes into
# tracebacks and that many libraries write into their logs.
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

# A reference to a Markdown cell attachment, as in ![plot](attachment:plot.png).
_ATTACHMENT_REF = re.compile(r"attachment:([^\s)\"'<>]+)")

# A cell magic on the first line of a code cell, such as "%%bash".
_CELL_MAGIC = re.compile(r"\A%%([A-Za-z0-9_+-]+)")

# Cell magics that run the cell in another language than the kernel's.
_CELL_MAGIC_LANGUAGES = {
    "bash": "bash",
    "sh": "bash",
    "html": "html",
    "javascript": "javascript",
    "js": "javascript",
    "latex": "latex",
    "sql": "sql",
    "ruby": "ruby",
    "perl": "perl",
    "python": "python",
    "python3": "python",
}

# Delimiters that a text/latex output can wrap its math in.
_LATEX_DELIMITERS = (("$$", "$$"), ("\\[", "\\]"), ("$", "$"), ("\\(", "\\)"))


def _join_source(value: Any) -> str:
    """Return the text of a notebook multiline string (a string or a list)."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(part for part in value if isinstance(part, str))
    return ""


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE.sub("", text)


def _strip_latex_delimiters(text: str) -> str:
    text = text.strip()
    for start, end in _LATEX_DELIMITERS:
        if len(text) > len(start) + len(end) and (
            text.startswith(start) and text.endswith(end)
        ):
            return text[len(start) : -len(end)].strip()
    return text


class JupyterNotebookDocumentBackend(DeclarativeDocumentBackend):
    """Declarative backend for Jupyter notebooks (.ipynb files, nbformat 4).

    A notebook is JSON. Markdown cells are parsed with the Markdown backend,
    consecutive cells together, and their image attachments are resolved. Code
    cells become code items in the kernel language. The stored outputs of a code
    cell follow it: images become pictures, HTML outputs (such as a pandas
    DataFrame) are parsed with the HTML backend, LaTeX outputs become formulas,
    and text outputs and errors become code blocks. Nothing is executed.
    """

    @override
    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: BytesIO | Path,
        options: BackendOptions | None = None,
    ) -> None:
        super().__init__(
            in_doc,
            path_or_stream,
            options if options is not None else JupyterNotebookBackendOptions(),
        )
        if not isinstance(self.options, JupyterNotebookBackendOptions):
            self.options = JupyterNotebookBackendOptions(
                enable_remote_fetch=self.options.enable_remote_fetch,
            )
        self.nb_options: JupyterNotebookBackendOptions = self.options

        self.notebook: dict[str, Any] = {}
        # UTF8_BOM_ENCODING drops a leading BOM, which json.loads rejects.
        try:
            if isinstance(self.path_or_stream, BytesIO):
                raw = self.path_or_stream.getvalue().decode(UTF8_BOM_ENCODING)
            else:
                raw = self.path_or_stream.read_text(encoding=UTF8_BOM_ENCODING)
            loaded = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
            raise DocumentLoadError(
                f"Could not load Jupyter notebook with hash {self.document_hash}."
            ) from e
        if not isinstance(loaded, dict):
            raise DocumentLoadError("A Jupyter notebook must be a JSON object.")

        nbformat = loaded.get("nbformat")
        if isinstance(nbformat, int) and nbformat < _MIN_NBFORMAT:
            raise DocumentLoadError(
                f"Jupyter notebooks in nbformat {nbformat} are not supported; "
                f"only nbformat {_MIN_NBFORMAT} and later can be converted. "
                "Upgrade the notebook with `jupyter nbconvert --to notebook`."
            )
        self.notebook = loaded

        self._image_loader = ImageResourceLoader(
            enable_local_fetch=False,
            enable_remote_fetch=False,
            max_image_data_base64_bytes=self.nb_options.max_image_data_base64_bytes,
            max_image_pixels=self.nb_options.max_image_pixels,
        )

    @override
    def is_valid(self) -> bool:
        return isinstance(self.notebook.get("cells"), list)

    @classmethod
    @override
    def supports_pagination(cls) -> bool:
        return False

    @classmethod
    @override
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.IPYNB}

    @override
    def convert(self) -> DoclingDocument:
        if not self.is_valid():
            raise RuntimeError(
                f"Cannot convert Jupyter notebook with hash {self.document_hash}: "
                "no 'cells' list found."
            )

        # docling-core does not register the notebook mime type
        # (application/x-ipynb+json), so the origin records the JSON one.
        origin = DocumentOrigin(
            filename=self.file.name or "file.ipynb",
            mimetype="application/json",
            binary_hash=self.document_hash,
        )
        doc = DoclingDocument(name=self.file.stem or "file", origin=origin)
        kernel_language = self._kernel_language()

        markdown_run: list[str] = []
        for cell in self.notebook["cells"]:
            if not isinstance(cell, dict):
                continue
            cell_type = cell.get("cell_type")
            if cell_type == "markdown":
                text = self._resolve_attachments(
                    _join_source(cell.get("source")), cell.get("attachments")
                )
                if text.strip():
                    markdown_run.append(text)
                continue

            # A list or a section can continue in the next Markdown cell, so
            # consecutive Markdown cells are parsed as one text.
            self._flush_markdown(markdown_run, doc)
            if cell_type == "code":
                self._add_code_cell(cell, kernel_language, doc)
            elif cell_type == "raw" and self.nb_options.include_raw_cells:
                text = _join_source(cell.get("source")).strip()
                if text:
                    doc.add_text(label=DocItemLabel.TEXT, text=text)
        self._flush_markdown(markdown_run, doc)

        return doc

    def _kernel_language(self) -> CodeLanguageLabel:
        metadata = self.notebook.get("metadata")
        if not isinstance(metadata, dict):
            return CodeLanguageLabel.UNKNOWN
        for key, field in (("kernelspec", "language"), ("language_info", "name")):
            section = metadata.get(key)
            if isinstance(section, dict) and isinstance(section.get(field), str):
                label = normalize_code_language(section[field])
                if label is not CodeLanguageLabel.UNKNOWN:
                    return label
        return CodeLanguageLabel.UNKNOWN

    def _resolve_attachments(self, text: str, attachments: Any) -> str:
        """Replace references to cell attachments with ``data:`` URIs.

        The Markdown backend decodes ``data:`` URIs with its size and pixel
        limits. A reference to a missing or non-image attachment is kept as
        written and later skipped with a warning.
        """
        if not isinstance(attachments, dict) or "attachment:" not in text:
            return text

        def replace(match: re.Match[str]) -> str:
            bundle = attachments.get(unquote(match.group(1)))
            if not isinstance(bundle, dict):
                return match.group(0)
            for mime in _IMAGE_MIMES:
                data = bundle.get(mime)
                if isinstance(data, str | list):
                    encoded = "".join(_join_source(data).split())
                    return f"data:{mime};base64,{encoded}"
            return match.group(0)

        return _ATTACHMENT_REF.sub(replace, text)

    def _flush_markdown(self, run: list[str], doc: DoclingDocument) -> None:
        if not run:
            return
        text = "\n\n".join(run)
        run.clear()
        self._add_markdown(text, doc)

    def _add_markdown(self, text: str, doc: DoclingDocument) -> bool:
        options = MarkdownBackendOptions(
            fetch_images=True,
            enable_remote_fetch=self.nb_options.enable_remote_fetch,
            max_image_data_base64_bytes=self.nb_options.max_image_data_base64_bytes,
            max_image_pixels=self.nb_options.max_image_pixels,
        )
        return self._add_sub_document(
            text, InputFormat.MD, MarkdownDocumentBackend, options, doc
        )

    def _add_html(self, text: str, doc: DoclingDocument) -> bool:
        options = HTMLBackendOptions(
            add_title=False,
            infer_furniture=False,
            fetch_images=True,
            enable_remote_fetch=self.nb_options.enable_remote_fetch,
            max_image_data_base64_bytes=self.nb_options.max_image_data_base64_bytes,
            max_image_pixels=self.nb_options.max_image_pixels,
        )
        return self._add_sub_document(
            text, InputFormat.HTML, HTMLDocumentBackend, options, doc
        )

    def _add_sub_document(
        self,
        text: str,
        input_format: InputFormat,
        backend_cls: type[AbstractDocumentBackend],
        options: BackendOptions,
        doc: DoclingDocument,
    ) -> bool:
        """Parse ``text`` with another backend and append its body to ``doc``.

        Returns False when the text holds no content for the document, so that
        the caller can fall back to another representation.
        """
        in_doc = InputDocument(
            path_or_stream=BytesIO(text.encode("utf-8")),
            format=input_format,
            filename=f"{self.file.stem or 'cell'}.{input_format.value}",
            backend=backend_cls,
            backend_options=options,
        )
        try:
            backend = in_doc._backend
            if not in_doc.valid or not isinstance(backend, DeclarativeDocumentBackend):
                _log.warning("Skipped a notebook cell that could not be parsed.")
                return False
            sub_doc = backend.convert()
        finally:
            in_doc.release()
        if not sub_doc.body.children:
            return False
        doc.add_document(sub_doc)
        return True

    def _add_code_cell(
        self,
        cell: dict[str, Any],
        kernel_language: CodeLanguageLabel,
        doc: DoclingDocument,
    ) -> None:
        source = _join_source(cell.get("source")).strip("\n")
        if source.strip():
            doc.add_code(
                text=source, code_language=self._cell_language(source, kernel_language)
            )

        outputs = cell.get("outputs")
        if not self.nb_options.include_outputs or not isinstance(outputs, list):
            return

        # The kernel can split one print into several stream outputs, so
        # consecutive outputs of the same stream are joined.
        pending_stream: tuple[str, list[str]] | None = None
        for output in outputs:
            if not isinstance(output, dict):
                continue
            output_type = output.get("output_type")
            if output_type == "stream":
                name = str(output.get("name", "stdout"))
                text = _join_source(output.get("text"))
                if pending_stream is not None and pending_stream[0] == name:
                    pending_stream[1].append(text)
                else:
                    self._add_stream(pending_stream, doc)
                    pending_stream = (name, [text])
                continue

            self._add_stream(pending_stream, doc)
            pending_stream = None
            if output_type in ("execute_result", "display_data"):
                data = output.get("data")
                if isinstance(data, dict):
                    self._add_rich_output(data, doc)
            elif output_type == "error":
                self._add_error(output, doc)
        self._add_stream(pending_stream, doc)

    @staticmethod
    def _cell_language(
        source: str, kernel_language: CodeLanguageLabel
    ) -> CodeLanguageLabel:
        magic = _CELL_MAGIC.match(source)
        if magic is None:
            return kernel_language
        name = magic.group(1)
        if name == "script":
            # %%script <interpreter> runs the cell with that program.
            parts = source.split("\n", 1)[0].split()
            name = parts[1] if len(parts) > 1 else ""
        hint = _CELL_MAGIC_LANGUAGES.get(name, None)
        if hint is None:
            return kernel_language
        label = normalize_code_language(hint)
        return kernel_language if label is CodeLanguageLabel.UNKNOWN else label

    def _add_text_output(self, text: str, doc: DoclingDocument) -> None:
        text = _strip_ansi(text).strip("\n")
        if not text.strip():
            return
        limit = self.nb_options.max_output_chars
        if len(text) > limit:
            text = text[:limit] + "\n[... output truncated ...]"
        doc.add_code(text=text)

    def _add_stream(
        self, stream: tuple[str, list[str]] | None, doc: DoclingDocument
    ) -> None:
        if stream is not None:
            self._add_text_output("".join(stream[1]), doc)

    def _add_error(self, output: dict[str, Any], doc: DoclingDocument) -> None:
        traceback = output.get("traceback")
        lines = (
            [line for line in traceback if isinstance(line, str)]
            if isinstance(traceback, list)
            else []
        )
        text = "\n".join(lines)
        if not _strip_ansi(text).strip():
            text = f"{output.get('ename', 'Error')}: {output.get('evalue', '')}"
        self._add_text_output(text, doc)

    def _add_rich_output(self, data: dict[str, Any], doc: DoclingDocument) -> None:
        """Add the richest representation of a display output that can be used.

        Each representation is tried in order. One that cannot be decoded, or
        that holds no content, falls through to the next.
        """
        for mime in _IMAGE_MIMES:
            if mime in data:
                encoded = "".join(_join_source(data[mime]).split())
                image = self._image_loader.create_image_ref(
                    f"data:{mime};base64,{encoded}", None
                )
                if image is not None:
                    doc.add_picture(image=image)
                    return

        html = _join_source(data.get("text/html"))
        if html.strip() and self._add_html(html, doc):
            return

        markdown = _join_source(data.get("text/markdown"))
        if markdown.strip() and self._add_markdown(markdown, doc):
            return

        latex = _strip_latex_delimiters(_join_source(data.get("text/latex")))
        if latex:
            doc.add_formula(text=latex)
            return

        self._add_text_output(_join_source(data.get("text/plain")), doc)
