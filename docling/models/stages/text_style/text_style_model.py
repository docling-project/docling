# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Mark bold, italic and underlined text in documents converted from PDF.

A text item holding such text keeps its place, and its text moves into an inline group of
runs with ``formatting.bold``, ``formatting.italic`` and ``formatting.underline``, which the
item holds. Runs the script-position stage made are split in place and keep their script.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
)
from docling_core.types.doc.document import (
    Formatting,
    InlineGroup,
    ListItem,
    TextItem,
)

from docling.datamodel.backend_options import PdfBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import TextStyleOptions
from docling.utils.pdf_char_geometry import open_pdf, pypdfium2_available
from docling.utils.profiling import ProfilingScope, TimeRecorder
from docling.utils.text_style import (
    PLAIN,
    StyledChar,
    StyledPage,
    StyledRun,
    TextStyle,
    read_styled_page,
    style_runs,
)

_log = logging.getLogger(__name__)

# List items are handled too: they keep their item and get the runs as a child.
_TEXT_LABELS = frozenset(
    {DocItemLabel.TEXT, DocItemLabel.PARAGRAPH, DocItemLabel.FOOTNOTE}
)
# Slack (points) when testing whether a character's centre lies in an item's box.
_BOX_TOLERANCE = 0.5

# Returns the styled characters of a 1-based page, or None when they cannot be read.
PageLookup = Callable[[int], "StyledPage | None"]


@dataclass
class _Rewrite:
    """The runs computed for one text item, applied once every item is computed."""

    item: TextItem
    runs: list[StyledRun]
    # The provenance of each run, one per page it is on.
    provs: list[list[ProvenanceItem]]


class TextStyleModel:
    def __init__(self, options: TextStyleOptions):
        self.options = options

    def __call__(self, conv_res: ConversionResult) -> DoclingDocument:
        document = conv_res.document
        backend = conv_res.input._backend
        # The PDF pipeline also converts images, which have no PDF characters to read.
        if (
            not self.options.enabled
            or conv_res.input.format != InputFormat.PDF
            or backend.path_or_stream is None
        ):
            return document
        if not pypdfium2_available():
            _log.warning(
                "Bold, italic and underline recovery needs pypdfium2, which is not "
                "installed; skipping it."
            )
            return document
        password = (
            backend.options.password
            if isinstance(backend.options, PdfBackendOptions)
            else None
        )

        with TimeRecorder(conv_res, "text_style", scope=ProfilingScope.DOCUMENT):
            # The step is optional: a failure keeps the document as it is.
            try:
                with open_pdf(
                    backend.path_or_stream,
                    password.get_secret_value() if password else None,
                ) as pdf:
                    cache = _PageCache(pdf, _table_boxes(document))
                    rewrites = self.find_styles(document, cache.get)
            except Exception as exc:
                _log.warning(f"Bold, italic and underline recovery failed: {exc}")
                return document
            self.apply_styles(document, rewrites)
        return document

    def apply_styles(self, document: DoclingDocument, rewrites: list[_Rewrite]) -> None:
        """Move the text of each rewritten item into runs of one style each."""
        for rewrite in rewrites:
            _apply(document, rewrite)

    def find_styles(
        self, document: DoclingDocument, page_for: PageLookup
    ) -> list[_Rewrite]:
        """Compute the runs of every text item that holds styled text."""
        referenced = {
            ref.cref
            for item in [*document.tables, *document.pictures]
            for ref in [*item.captions, *item.footnotes, *item.references]
        }
        rewrites = []
        for item, _ in document.iterate_items(with_groups=False):
            if isinstance(item, TextItem) and _is_candidate(document, item, referenced):
                rewrite = _rewrite_for(document, item, page_for)
                if rewrite is not None:
                    rewrites.append(rewrite)
        return rewrites


class _PageCache:
    """Read each page once, when an item on it is first looked at."""

    def __init__(self, pdf, tables: dict[int, list[tuple[float, float, float, float]]]):
        self.pdf = pdf
        self.tables = tables
        self.pages: dict[int, StyledPage | None] = {}

    def get(self, page_no: int) -> StyledPage | None:
        if page_no not in self.pages:
            # PDFium reports a page it cannot read only by raising.
            try:
                self.pages[page_no] = read_styled_page(
                    self.pdf, page_no - 1, self.tables.get(page_no, [])
                )
            except Exception as exc:
                _log.debug(f"Cannot read characters of page {page_no}: {exc}")
                self.pages[page_no] = None
        return self.pages[page_no]


def _table_boxes(
    document: DoclingDocument,
) -> dict[int, list[tuple[float, float, float, float]]]:
    """The bottom-left-origin boxes of the tables on each page: their rules are not
    underlines."""
    boxes: dict[int, list[tuple[float, float, float, float]]] = {}
    for table in document.tables:
        for prov in table.prov:
            if prov.page_no in document.pages:
                height = document.pages[prov.page_no].size.height
                box = prov.bbox.to_bottom_left_origin(height)
                boxes.setdefault(prov.page_no, []).append(box.as_tuple())
    return boxes


def _is_candidate(
    document: DoclingDocument, item: TextItem, referenced: set[str]
) -> bool:
    if not item.prov or not item.text:
        return False
    if item.parent is not None:
        parent = item.parent.resolve(document)
        # A run of the script-position stage: a candidate when the item holding its group
        # is one.
        if isinstance(parent, InlineGroup):
            holder = parent.parent.resolve(document) if parent.parent else None
            return isinstance(holder, TextItem) and _is_block_candidate(
                holder, referenced
            )
    return _is_block_candidate(item, referenced)


def _is_block_candidate(item: TextItem, referenced: set[str]) -> bool:
    # Captions and footnotes of tables and pictures are referenced from them.
    if item.self_ref in referenced:
        return False
    return isinstance(item, ListItem) or item.label in _TEXT_LABELS


def _rewrite_for(
    document: DoclingDocument, item: TextItem, page_for: PageLookup
) -> _Rewrite | None:
    chars, owners = _item_chars(document, item, page_for)
    if not chars:
        return None
    runs = style_runs(item.text, chars)
    if runs is None or "".join(run.text for run in runs) != item.text:
        return None
    return _Rewrite(item, runs, [_run_provs(item, r, owners, page_for) for r in runs])


def _item_chars(
    document: DoclingDocument, item: TextItem, page_for: PageLookup
) -> tuple[list[StyledChar], list[tuple[int, int]]]:
    """Return the PDF characters in the item's boxes, with (page, index) of each."""
    chars: list[StyledChar] = []
    owners: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for prov in item.prov:
        page = page_for(prov.page_no)
        if page is None or prov.page_no not in document.pages:
            continue
        box = prov.bbox.to_bottom_left_origin(document.pages[prov.page_no].size.height)
        for index in _indexes_in(page, box):
            if (prov.page_no, index) not in seen:
                seen.add((prov.page_no, index))
                chars.append(page.chars[index])
                owners.append((prov.page_no, index))
    return chars, owners


def _indexes_in(page: StyledPage, box: BoundingBox) -> list[int]:
    """Return the characters whose centre is in a bottom-left-origin box."""
    t = _BOX_TOLERANCE
    return [
        i
        for i, (left, bottom, right, top) in enumerate(page.boxes)
        if box.l - t <= (left + right) / 2 <= box.r + t
        and box.b - t <= (bottom + top) / 2 <= box.t + t
    ]


def _run_provs(
    item: TextItem,
    run: StyledRun,
    owners: list[tuple[int, int]],
    page_for: PageLookup,
) -> list[ProvenanceItem]:
    """Box the run's characters on each page they are on, else use the item's first box."""
    by_page: dict[int, list[tuple[int, int]]] = {}
    for offset, k in run.chars:
        page_no, index = owners[k]
        by_page.setdefault(page_no, []).append((offset, index))
    pages = sorted(by_page, key=lambda p: min(o for o, _ in by_page[p]))
    provs = []
    for n, page_no in enumerate(pages):
        page = page_for(page_no)
        if page is None:
            continue
        boxes = [page.boxes[i] for _, i in by_page[page_no]]
        start = 0 if n == 0 else min(o for o, _ in by_page[page_no])
        end = (
            len(run.text)
            if n == len(pages) - 1
            else min(o for o, _ in by_page[pages[n + 1]])
        )
        provs.append(
            ProvenanceItem(
                page_no=page_no,
                bbox=BoundingBox(
                    l=min(b[0] for b in boxes),
                    b=min(b[1] for b in boxes),
                    r=max(b[2] for b in boxes),
                    t=max(b[3] for b in boxes),
                    coord_origin=CoordOrigin.BOTTOMLEFT,
                ),
                charspan=(start, end),
            )
        )
    if provs:
        return provs
    return [
        ProvenanceItem(
            page_no=item.prov[0].page_no,
            bbox=item.prov[0].bbox,
            charspan=(0, len(run.text)),
        )
    ]


def _formatting(base: Formatting | None, style: TextStyle) -> Formatting | None:
    if base is None and style == PLAIN:
        return None
    base = base or Formatting()
    return base.model_copy(
        update={
            "bold": base.bold or style.bold,
            "italic": base.italic or style.italic,
            "underline": base.underline or style.underline,
        }
    )


def _apply(document: DoclingDocument, rewrite: _Rewrite) -> None:
    item = rewrite.item
    parent = item.parent.resolve(document) if item.parent else None
    pairs = list(zip(rewrite.runs, rewrite.provs, strict=True))
    if isinstance(parent, InlineGroup):
        # A run of the script-position stage: it becomes the first piece, and the others
        # follow it in the same group, each keeping its script and link. The later pieces
        # go in first (each right after the item, so in reverse), then the item is cut
        # down, so a failure part way never loses text.
        base = item.formatting
        for run, provs in reversed(pairs[1:]):
            piece = document.insert_text(
                sibling=item,
                label=item.label,
                text=run.text,
                orig=run.text,
                prov=provs[0],
                content_layer=item.content_layer,
                formatting=_formatting(base, run.style),
                hyperlink=item.hyperlink,
            )
            piece.prov.extend(provs[1:])
        first, provs = pairs[0]
        item.text = item.orig = first.text
        item.formatting = _formatting(base, first.style)
        item.prov = provs
        return

    # The item keeps its place, so a paragraph stays a paragraph block in the export and a
    # list item keeps its marker, as in the Word backend.
    if item.children:
        group = document.insert_inline_group(
            sibling=item.children[0].resolve(document),
            content_layer=item.content_layer,
            after=False,
        )
    else:
        group = document.add_inline_group(parent=item, content_layer=item.content_layer)
    label = DocItemLabel.TEXT if isinstance(item, ListItem) else item.label
    for run, provs in pairs:
        text_item = document.add_text(
            label=label,
            text=run.text,
            orig=run.text,
            prov=provs[0],
            parent=group,
            formatting=_formatting(item.formatting, run.style),
            hyperlink=item.hyperlink,
            content_layer=item.content_layer,
        )
        text_item.prov.extend(provs[1:])
    item.text = ""
    item.orig = ""
