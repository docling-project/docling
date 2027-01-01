# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import re
from itertools import pairwise

from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    FormulaItem,
    ListItem,
    PictureItem,
    SectionHeaderItem,
    TextItem,
)
from docling_core.types.doc.document import (
    Formatting,
    InlineGroup,
    ListGroup,
    TitleItem,
)
from docling_core.types.doc.page import PdfTextCell

from docling.datamodel.base_models import Page
from docling.models.base_ocr_model import is_invisible
from docling.models.stages.vlm_convert.doclang_hybrid import (
    _insert_inline,
    _paragraph_runs,
)
from docling.utils.font_style import parse_font_style

_MARKER = re.compile(r"^(\d+[.)]|\([a-zA-Z]\))\s+")


def _restore_marker(item: ListItem, first: TextItem, source: str) -> None:
    if not _MARKER.match(source + " "):
        return
    matched = _MARKER.match(first.text)
    if matched and matched[1] == source:
        first.text = first.orig = first.text[matched.end() :]
        if len(first.prov) == 1:
            first.prov[0].charspan = (0, len(first.text))
    if (matched and matched[1] == source) or item.marker == source:
        item.marker = source
        item.enumerated = True


def _body_text(doc: DoclingDocument, item: TextItem) -> TextItem:
    text = TextItem(
        **item.model_dump(include=set(TextItem.model_fields) - {"label"}),
        label=DocItemLabel.TEXT,
    )
    if isinstance(item, ListItem) and item.parent:
        parent = item.parent.resolve(doc)
        if (
            not isinstance(parent, ListGroup)
            or parent.parent != doc.body.get_ref()
            or parent.children[-1] != item.get_ref()
            or len(parent.children) < 2
        ):
            return item
        parent.children.pop()
        text.parent = doc.body.get_ref()
        doc.body.children.insert(
            doc.body.children.index(parent.get_ref()) + 1, text.get_ref()
        )
    doc.texts[int(item.self_ref.rsplit("/", 1)[1])] = text
    return text


def _prefix(
    doc: DoclingDocument,
    host: TextItem,
    first: TextItem,
    label: str,
    formatting: Formatting,
) -> None:
    if first is host:
        _insert_inline(doc, host, [])
        first = _paragraph_runs(doc, host)[0]
    doc.insert_text(
        sibling=first,
        label=DocItemLabel.TEXT,
        text=label,
        formatting=formatting,
        after=False,
    )
    first.text = first.orig = first.text[len(label) :]


def _raised_words(
    doc: DoclingDocument, item: TextItem, words: list[PdfTextCell]
) -> None:
    pairs = set()
    for base, index in pairwise(words):
        if (
            not base.text.isascii()
            or not index.text.isascii()
            or not base.text.isalpha()
            or not index.text.isalpha()
            or len(index.text) < 2
        ):
            continue
        a, b = base.rect.to_bounding_box(), index.rect.to_bounding_box()
        if abs(a.r - b.l) > 1 or not (
            0.45 * a.height < b.height < 0.9 * a.height and b.t < a.t - 1
        ):
            continue
        if all(parse_font_style(w.font_name).weight >= 700 for w in (base, index)):
            pairs.add((base.text, index.text))
    if not pairs:
        return
    for run in _paragraph_runs(doc, item):
        if run.formatting or run.hyperlink:
            continue
        spans = []
        for base, index in sorted(pairs):
            raised = rf"\mathbf{{{base}}}^{{\mathbf{{{index}}}}}"
            if isinstance(run, FormulaItem):
                joined = re.escape(base + index)
                run.text = run.orig = re.sub(
                    r"\\(?:text|mathrm|mathbf)\{"
                    + joined
                    + r"\}|(?<![\\{A-Za-z])"
                    + joined
                    + r"(?![A-Za-z}])",
                    lambda _: raised,
                    run.text,
                )
                continue
            for m in re.finditer(
                r"\b" + re.escape(base) + r"\s*" + re.escape(index) + r"\b", run.text
            ):
                spans.append((m.start(), m.end(), raised))
        if not spans:
            continue
        spans.sort()
        if any(a[1] > b[0] for a, b in pairwise(spans)):
            continue
        for i in range(len(spans) - 1, 0, -1):
            left, right = spans[i - 1 : i + 1]
            if run.text[left[1] : right[0]].strip() == "→":
                spans[i - 1 : i + 1] = [
                    (left[0], right[1], left[2] + r"\to" + right[2])
                ]
        if run is item:
            _insert_inline(doc, item, spans)
            continue
        for left, right, latex in reversed(spans):
            formula = doc.insert_formula(sibling=run, text=latex)
            if right < len(run.text):
                doc.insert_text(
                    sibling=formula, label=DocItemLabel.TEXT, text=run.text[right:]
                )
            run.text = run.orig = run.text[:left]


def _end_mark(lines: list[BoundingBox], end: BoundingBox, width: float) -> bool:
    edges = [
        b
        for b in lines
        if b.l > max(end.r, width * 0.8)
        and abs(b.b - end.b) < end.height
        and end.height * 0.45 < max(b.width, b.height) < 1.25 * end.height
    ]
    if len(edges) != 4:
        return False
    box = BoundingBox.enclosing_bbox(edges)
    return (
        end.t <= (box.t + box.b) / 2 <= end.b
        and abs(box.height - box.width) < 1
        and all(
            any(
                abs(edge - value) < 0.5 and length > side - 1
                for edge, length in segments
            )
            for segments, side, values in (
                (
                    [(b.l, b.height) for b in edges if b.width < 0.5],
                    box.height,
                    (box.l, box.r),
                ),
                (
                    [(b.t, b.width) for b in edges if b.height < 0.5],
                    box.width,
                    (box.t, box.b),
                ),
            )
            for value in values
        )
    )


def restore_doclang_structure(page: Page, document: DoclingDocument) -> None:
    if page._backend is None or page.size is None:
        return
    parsed = page.parsed_page or page._backend.get_segmented_page()
    if parsed is None or not parsed.word_cells:
        return
    words = [
        (w, w.rect.to_bounding_box().to_top_left_origin(page.size.height))
        for w in parsed.word_cells
        if isinstance(w, PdfTextCell) and not is_invisible(w)
    ]
    if not words:
        return
    edges = page._backend.get_shape_lines() or []
    for item in list(document.texts):
        if (
            len(item.prov) != 1
            or item.hyperlink
            or item.formatting
            or item.label
            not in {
                DocItemLabel.TEXT,
                DocItemLabel.LIST_ITEM,
                DocItemLabel.SECTION_HEADER,
                DocItemLabel.CAPTION,
            }
        ):
            continue
        runs = _paragraph_runs(document, item)
        if not runs:
            continue
        box = item.prov[0].bbox.to_top_left_origin(page.size.height)
        region = [w for w, b in words if b.intersection_over_self(box) > 0.65]
        if not region:
            continue
        first = runs[0]
        if isinstance(item, ListItem):
            _restore_marker(item, first, region[0].text)
        if not isinstance(first, FormulaItem) and not first.formatting:
            if (
                page.page_no == 1
                and box.t < page.size.height * 0.1
                and isinstance(item, SectionHeaderItem)
                and abs(box.l + box.r - page.size.width) < 5
                and not item.children
            ):
                document.texts[int(item.self_ref.rsplit("/", 1)[1])] = TitleItem(
                    **item.model_dump(include=set(TextItem.model_fields) - {"label"})
                )
                continue
            if (
                page.page_no == 1
                and box.t < page.size.height * 0.2
                and not item.children
                and item.label == DocItemLabel.TEXT
                and abs(box.l + box.r - page.size.width) < 5
            ):
                lines = [
                    c.text.strip()
                    for c in page._backend.get_visible_text_cells() or []
                    if c.rect.to_bounding_box().intersection_over_self(box) > 0.8
                ]
                if len(lines) > 1 and " ".join(lines) == item.text:
                    item.text = item.orig = "\n".join(lines)
            label = re.match(r"^[^\W\d_]+\s+\d+\.?(?=\s)", first.text)
            if (
                label
                and len(region) > 2
                and " ".join(w.text for w in region[:2]) == label[0]
                and all(parse_font_style(w.font_name).weight >= 700 for w in region[:2])
                and parse_font_style(region[2].font_name).weight < 700
            ):
                if isinstance(item, (ListItem, SectionHeaderItem)):
                    item = _body_text(document, item)
                    first = _paragraph_runs(document, item)[0]
                _prefix(document, item, first, label[0], Formatting(bold=True))
            elif (
                region[0].text.endswith(".")
                and region[0].text[:-1].isalpha()
                and first.text.startswith(region[0].text + " ")
                and parse_font_style(region[0].font_name).italic
            ):
                _prefix(document, item, first, region[0].text, Formatting(italic=True))
        _raised_words(document, item, region)
        if item.label == DocItemLabel.TEXT and region[-1].text.endswith("."):
            end = region[-1].rect.to_bounding_box().to_top_left_origin(page.size.height)
            if (
                edges
                and _end_mark(edges, end, page.size.width)
                and _paragraph_runs(document, item)[-1].text.rstrip().endswith(".")
            ):
                if not item.children:
                    _insert_inline(document, item, [])
                group = item.children[0].resolve(document)
                document.add_text(label=DocItemLabel.TEXT, text=" ", parent=group)
                document.add_formula(text=r"\square", parent=group)


def continue_doclang_notes(doc: DoclingDocument) -> None:
    note = None
    for index, ref in enumerate(doc.body.children):
        item = ref.resolve(doc)
        picture = None
        if isinstance(item, PictureItem) and len(item.footnotes) == 1 and note:
            picture = item
            item = picture.footnotes[0].resolve(doc)
        if not isinstance(item, TextItem) or not item.prov:
            continue
        if item.label == DocItemLabel.FOOTNOTE and picture is None:
            note = item
            continue
        if (
            note is None
            or (item.label != DocItemLabel.TEXT and picture is None)
            or item.prov[0].page_no != note.prov[0].page_no + 1
        ):
            continue
        old, new = note.prov[0], item.prov[0]
        a, b = doc.pages[old.page_no].size, doc.pages[new.page_no].size
        prior, current = (
            old.bbox.to_top_left_origin(a.height),
            new.bbox.to_top_left_origin(b.height),
        )
        if (
            prior.b < a.height * 0.88
            or current.t < b.height * 0.85
            or abs(prior.b / a.height - current.b / b.height) > 0.012
        ):
            continue
        before, after = _paragraph_runs(doc, note), _paragraph_runs(doc, item)
        if (
            before
            and after
            and before[-1].text.strip()[-1:].isalpha()
            and after[0].text[:1].islower()
        ):
            if picture is not None:
                child = picture.footnotes[0]
                if child not in picture.children:
                    continue
                picture.children.remove(child)
                picture.footnotes.clear()
                item.parent = doc.body.get_ref()
                doc.body.children.insert(index + 1, child)
            item.label = DocItemLabel.FOOTNOTE
            note = None
