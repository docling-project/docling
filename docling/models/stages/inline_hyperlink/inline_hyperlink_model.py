# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Keep the web links of single words in documents converted from PDF.

A text item with links on part of its text keeps its place, and its text moves into an
inline group of runs with their own ``hyperlink``, which the item holds.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
from docling_core.types.doc import DoclingDocument
from docling_core.types.doc.document import Script, TextItem
from pydantic import AnyUrl, ValidationError

from docling.datamodel.backend_options import PdfBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import InlineHyperlinkOptions
from docling.models.stages.script_position.script_position_model import (
    PageChars,
    TextRewrite,
    apply_rewrite,
    is_candidate,
    item_chars,
    referenced_items,
    run_provs,
)
from docling.utils.pdf_char_geometry import (
    PdfLink,
    PdfPageChars,
    open_pdf,
    pypdfium2_available,
    read_page_chars,
    read_page_links,
)
from docling.utils.profiling import ProfilingScope, TimeRecorder
from docling.utils.script_position import ScriptRun, align_text

_log = logging.getLogger(__name__)


class LinkedPage(PageChars):
    """A page's characters, with the URI of the link each one is under."""

    def __init__(self, page: PdfPageChars, links: list[PdfLink]):
        super().__init__(page)
        uris = np.full(len(self.chars), None, dtype=object)
        # Links and characters are in the same space, so no display frame is needed.
        x = np.array([(c.left + c.right) / 2 for c in self.chars], dtype=float)
        y = np.array([(c.bottom + c.top) / 2 for c in self.chars], dtype=float)
        for link in links:
            for left, bottom, right, top in link.boxes:
                inside = (x >= left) & (x <= right) & (y >= bottom) & (y <= top)
                uris[inside] = link.uri
        self.uris: list[str | None] = uris.tolist()


# Returns a 1-based page, or None when it cannot be read.
LinkedPageLookup = Callable[[int], LinkedPage | None]


class InlineHyperlinkModel:
    def __init__(self, options: InlineHyperlinkOptions):
        self.options = options

    def __call__(self, conv_res: ConversionResult) -> DoclingDocument:
        document = conv_res.document
        backend = conv_res.input._backend
        # The PDF pipeline also converts images, which have no PDF links to read.
        if (
            not self.options.enabled
            or conv_res.input.format != InputFormat.PDF
            or backend.path_or_stream is None
        ):
            return document
        if not pypdfium2_available():
            _log.warning(
                "Inline hyperlink recovery needs pypdfium2, which is not installed; "
                "skipping it."
            )
            return document
        password = (
            backend.options.password
            if isinstance(backend.options, PdfBackendOptions)
            else None
        )

        with TimeRecorder(conv_res, "inline_hyperlink", scope=ProfilingScope.DOCUMENT):
            # The step is optional: a failure keeps the document as it is.
            try:
                with open_pdf(
                    backend.path_or_stream,
                    password.get_secret_value() if password else None,
                ) as pdf:
                    pages = _LinkedPageCache(pdf)
                    self.link_items(document, pages.get, pages.has_links)
            except Exception as exc:
                _log.warning(f"Inline hyperlink recovery failed: {exc}")
        return document

    def link_items(
        self,
        document: DoclingDocument,
        page_for: LinkedPageLookup,
        has_links: Callable[[int], bool],
    ) -> None:
        """Put each link on the text it covers, in every body text and list item."""
        referenced = referenced_items(document)
        # Compute first: applying a rewrite adds items to the document.
        found = [
            (item, runs)
            for item, _ in document.iterate_items(with_groups=False)
            if isinstance(item, TextItem)
            and is_candidate(document, item, referenced)
            and any(has_links(prov.page_no) for prov in item.prov)
            and (runs := _linked_runs(document, item, page_for))
        ]
        for item, (runs, links, provs) in found:
            if len(runs) == 1:
                item.hyperlink = links[0]
            else:
                item.hyperlink = None
                apply_rewrite(document, TextRewrite(item, runs, provs, links))


class _LinkedPageCache:
    """Look up pages. Links are quick to read, so they show which characters to read."""

    def __init__(self, pdf):
        self.pdf = pdf
        self.linked: dict[int, bool] = {}
        self.pages: dict[int, LinkedPage | None] = {}

    def has_links(self, page_no: int) -> bool:
        if page_no not in self.linked:
            # PDFium reports a page it cannot read only by raising.
            try:
                self.linked[page_no] = bool(read_page_links(self.pdf, page_no - 1))
            except Exception as exc:
                _log.debug(f"Cannot read links of page {page_no}: {exc}")
                self.linked[page_no] = False
        return self.linked[page_no]

    def get(self, page_no: int) -> LinkedPage | None:
        if page_no not in self.pages:
            try:
                self.pages[page_no] = LinkedPage(
                    read_page_chars(self.pdf, page_no - 1),
                    read_page_links(self.pdf, page_no - 1),
                )
            except Exception as exc:
                _log.debug(f"Cannot read characters of page {page_no}: {exc}")
                self.pages[page_no] = None
        return self.pages[page_no]


def _linked_runs(document: DoclingDocument, item: TextItem, page_for: LinkedPageLookup):
    """Split an item's text where its link changes, or return None without links."""
    chars, owners = item_chars(document, item, page_for)
    char_uris = [
        page.uris[index] if (page := page_for(page_no)) else None
        for page_no, index in owners
    ]
    # Cheap check first: matching the text to the characters costs more.
    if not any(char_uris):
        return None
    mapping = align_text(item.text, chars)
    if mapping is None:
        return None

    # A character that is not matched, such as a space, is linked when the matched
    # characters on both sides are in the same link.
    uris = [
        char_uris[mapping[i]] if i in mapping else None for i in range(len(item.text))
    ]
    if not any(uris):
        # The linked characters are not matched: keep the item's own link, if any.
        return None
    for left, right in itertools.pairwise(sorted(mapping)):
        if uris[left] == uris[right]:
            uris[left:right] = [uris[left]] * (right - left)

    runs, links, provs = [], [], []
    for uri, indexes in itertools.groupby(range(len(item.text)), key=lambda i: uris[i]):
        span = list(indexes)
        # Several text characters can map to one PDF character (a ligature).
        offsets = {mapping[i]: i - span[0] for i in reversed(span) if i in mapping}
        run = ScriptRun(
            item.text[span[0] : span[-1] + 1],
            Script.BASELINE,
            tuple(offsets),
            tuple(offsets.values()),
        )
        runs.append(run)
        links.append(_parse_uri(uri) if uri else None)
        provs.append(run_provs(item, run, owners, page_for))
    return runs, links, provs


def _parse_uri(uri: str) -> AnyUrl | Path:
    try:
        return AnyUrl(uri)
    except ValidationError:
        return Path(uri)
