# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import re
from collections import Counter
from itertools import pairwise

from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    FormulaItem,
    PictureItem,
    TextItem,
)
from PIL import Image

from docling.datamodel.base_models import LayoutPrediction, Page
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import LayoutPostprocessorOptions
from docling.datamodel.vlm_prompts import DocLangTask, doclang_prompt
from docling.models.stages.page_assemble.page_assemble_model import (
    PageAssembleModel,
    PageAssembleOptions,
)
from docling.models.stages.reading_order.readingorder_model import (
    ReadingOrderModel,
    ReadingOrderOptions,
)
from docling.models.stages.script_position.script_position_model import _Page
from docling.models.stages.vlm_convert.doclang_diagrams import DiagramPage
from docling.models.stages.vlm_convert.doclang_hybrid import (
    _confirmed_formula,
    _crop_reply,
    _formula_from_reply,
    _inline_spans,
    _insert_inline,
    _replace_text,
    _script_geometry,
    _script_spans,
)
from docling.models.stages.vlm_convert.doclang_inline import (
    _font_derivation,
    _font_equivalences,
    _font_runs,
    _glyph_cases,
    _glyph_derivation,
    _glyph_display,
    _styled_formula,
)
from docling.models.stages.vlm_convert.vlm_convert_model import VlmConvertModel
from docling.utils.font_style import parse_font_style
from docling.utils.layout_postprocessor import LayoutPostprocessor
from docling.utils.pdf_char_geometry import PdfChar
from docling.utils.text_quality import is_broken_text_layer

_log = logging.getLogger(__name__)
_MATH = re.compile(
    r"[\u0370-\u03ff\u2190-\u22ff\u27c0-\u27ff=<>±∓]|(?<!\w)[A-Za-z][0-9]+\b"
)


def _recognize_math_lines(
    page: Page, regions: list[BoundingBox], model: VlmConvertModel, has_geometry: bool
) -> str:
    assert page.size is not None
    # Isolated variables and simple scripts can be read from PDF glyph positions.
    lines = []
    for cell in page.cells:
        if not _MATH.search(cell.text):
            continue
        if has_geometry and not re.search(
            r"[\u2190-\u22ff\u27c0-\u27ff\u0300-\u036f=<>±∓]|[\u0391-\u03c9]\s*[(]",
            cell.text,
        ):
            continue
        box = cell.rect.to_bounding_box().to_top_left_origin(page.size.height)
        if any(box.intersection_over_self(region) > 0.7 for region in regions):
            lines.append(box)
    if not lines:
        return ""
    image = page.get_image(scale=2)
    if image is None:
        return ""
    # Merge overlapping rows before removing blank space between math lines.
    rows: list[tuple[int, int]] = []
    for box in sorted(lines, key=lambda b: b.t):
        top, bottom = max(0, int(box.t * 2) - 2), min(image.height, int(box.b * 2) + 3)
        if bottom <= top:
            continue
        if rows and top <= rows[-1][1]:
            rows[-1] = (rows[-1][0], max(bottom, rows[-1][1]))
        else:
            rows.append((top, bottom))
    if not rows:
        return ""
    area = BoundingBox.enclosing_bbox(lines).scaled(scale=2)
    left, right = max(0, int(area.l) - 6), min(image.width, int(area.r) + 6)
    if right <= left:
        return ""
    height = sum(end - start + 6 for start, end in rows)
    sheet = Image.new("RGB", (right - left, height), "white")
    y = 3
    for start, end in rows:
        sheet.paste(image.crop((left, start, right, end)), (0, y))
        y += end - start + 6
    request = model._build_engine_inputs([sheet], [doclang_prompt([DocLangTask.OCR])])[
        0
    ]
    return _crop_reply(model, request)


def _recognize_inline(
    page: Page, doc: DoclingDocument, model: VlmConvertModel, result: ConversionResult
) -> int:
    assert page.size is not None
    items = []
    regions = []
    for item, _ in doc.iterate_items():
        if (
            not isinstance(item, TextItem)
            or item.children
            or item.hyperlink
            or len(item.prov) != 1
        ):
            continue
        if item.label not in (
            DocItemLabel.TEXT,
            DocItemLabel.LIST_ITEM,
            DocItemLabel.CAPTION,
            DocItemLabel.FOOTNOTE,
        ) or not _MATH.search(item.text):
            continue
        box = item.prov[0].bbox.to_top_left_origin(page.size.height)
        if box.width < 1 or box.height < 1:
            continue
        items.append(item)
        regions.append(box)
    if not regions:
        return 0
    geometry = _script_geometry(page, result)
    reply = _recognize_math_lines(page, regions, model, geometry is not None)
    spans = (
        _inline_spans("\n".join(item.text for item in items), reply) if reply else []
    )
    cursor = count = 0
    for item in items:
        end = cursor + len(item.text)
        local = [
            (a - cursor, b - cursor, latex)
            for a, b, latex in spans
            if cursor <= a < b <= end
        ]
        if geometry is not None:
            local = _script_spans(item, geometry, local)
        if local:
            _insert_inline(doc, item, local)
            count += len(local)
        cursor = end + 1
    return count


def _predict_formula(model: VlmConvertModel, image: Image.Image) -> str | None:
    request = model._build_engine_inputs(
        [image], [doclang_prompt([DocLangTask.FORMULA])]
    )[0]
    request.response_prefix = "<doclang><formula>"
    request.max_new_tokens = min(request.max_new_tokens, 2048)
    request.extra_generation_config["extra_processor_kwargs"] = {
        **request.extra_generation_config.get("extra_processor_kwargs", {}),
        "max_patches": 8,
    }
    return _formula_from_reply(_crop_reply(model, request))


def _source_display(page: Page, box: BoundingBox, geometry: _Page) -> str | None:
    assert page.size is not None
    if (
        page._backend is None
        or page.parsed_page is None
        or geometry.page.rotation
        or page._backend.has_content_in(bbox=box, chars=False) is not False
    ):
        return None
    height = page.size.height
    cells = [
        (cell.rect.to_bounding_box().to_top_left_origin(height), cell.text)
        for cell in page.cells
        if cell.text.strip()
    ]
    cells = sorted(
        (
            (bounds, text)
            for bounds, text in cells
            if bounds.intersection_over_self(box) >= 0.9
        ),
        key=lambda row: row[0].t,
    )
    centers = [(bounds.l + bounds.r) / 2 for bounds, _ in cells]
    if not centers:
        return None
    words = [
        word
        for word in page.parsed_page.word_cells
        if word.rect.to_bounding_box()
        .to_top_left_origin(height)
        .intersection_over_self(box)
        >= 0.9
        and re.search(r"[A-Za-z\u0391-\u03c9]", word.text)
    ]
    if not words:
        return None
    script_letters: Counter[str] = Counter()
    extension_brace = False
    for word in words:
        font = word.font_name.lower().lstrip("/")
        if re.search(r"(?:^|\+)rsfs\d+$", font):
            if not re.match(r"[A-Z]", word.text):
                return None
            if re.fullmatch(r"[A-Z]", word.text):
                script_letters[word.text] += 1
            elif not any(char.font_name for char in geometry.chars):
                return None
            continue
        if word.text.startswith("{") and (
            "mathextension" in font or re.search(r"(?:^|\+)cmex\d+$", font)
        ):
            extension_brace = True
        style = parse_font_style(word.font_name)
        if (
            not style.known
            or style.weight != 400
            or (
                re.match(r"[A-Za-z]", word.text)
                and not style.italic
                and not re.fullmatch(r"[A-Za-z]{2,}", word.text)
            )
        ):
            return None
    expected = {
        i
        for i in geometry.indexes_in(box.to_bottom_left_origin(height))
        if geometry.chars[i].text.strip()
    }
    used: set[int] = set()
    rows = []
    for bounds, text in cells:
        expanded = BoundingBox(
            l=bounds.l - 2, t=bounds.t - 2, r=bounds.r + 2, b=bounds.b + 2
        )
        indexes = [
            i
            for i in geometry.indexes_in(expanded.to_bottom_left_origin(height))
            if geometry.chars[i].text.strip()
        ]
        if used.intersection(indexes):
            return None
        used.update(indexes)
        rows.append((bounds, text, [geometry.chars[i] for i in indexes]))
    if used != expected:
        return None
    if any(geometry.chars[i].font_name for i in used):
        script_letters = Counter(
            geometry.chars[i].text
            for i in used
            if re.search(
                r"(?:^|\+)rsfs\d+$", geometry.chars[i].font_name.lower().lstrip("/")
            )
        )
        if any(not re.fullmatch(r"[A-Z]", letter) for letter in script_letters):
            return None
    if any(
        sum(text.count(letter) for _, text, _ in rows) != count
        for letter, count in script_letters.items()
    ):
        return None
    cases = _glyph_cases(
        [(text, chars) for _, text, chars in rows], set(script_letters), extension_brace
    )
    if cases or script_letters:
        return cases
    if max(centers) - min(centers) <= 6 and all(
        left[0].b <= right[0].t for left, right in pairwise(rows)
    ):
        return _glyph_display([(text, chars) for _, text, chars in rows])
    grouped = []
    for bounds, text, chars in rows:
        if not grouped or bounds.t >= grouped[-1][0][0].b:
            grouped.append([])
        elif abs(bounds.t - grouped[-1][0][0].t) > 2:
            return None
        grouped[-1].append((bounds, text, chars))
    return _glyph_derivation(
        [
            [
                (text, chars)
                for _, text, chars in sorted(row, key=lambda part: part[0].l)
            ]
            for row in grouped
        ]
    )


def _source_rows(
    page: Page, box: BoundingBox, geometry: _Page
) -> list[list[tuple[str, list[PdfChar]]]]:
    assert page.size is not None
    if (
        page._backend is None
        or page.parsed_page is None
        or geometry.page.rotation
        or page._backend.has_content_in(bbox=box, chars=False) is not False
    ):
        return []
    height = page.size.height
    cells = []
    for cell in page.cells:
        bounds = cell.rect.to_bounding_box().to_top_left_origin(height)
        if cell.text.strip() and bounds.intersection_over_self(box) >= 0.9:
            cells.append((bounds, cell.text.strip()))
    groups: list[list[tuple[BoundingBox, str]]] = []
    for bounds, text in sorted(cells, key=lambda row: (row[0].t, row[0].l)):
        if not groups or bounds.t >= max(b.b for b, _ in groups[-1]):
            groups.append([])
        groups[-1].append((bounds, text))
    rows = []
    used: set[int] = set()
    for group in groups:
        row = []
        group_indexes: set[int] = set()
        overlap = False
        for bounds, text in sorted(group, key=lambda part: part[0].l):
            expanded = BoundingBox(
                l=bounds.l - 2, r=bounds.r + 2, t=bounds.t - 2, b=bounds.b + 2
            )
            indexes = [
                i
                for i in geometry.indexes_in(expanded.to_bottom_left_origin(height))
                if geometry.chars[i].text.strip()
            ]
            overlap |= bool(group_indexes.intersection(indexes))
            group_indexes.update(indexes)
            row.append((text, [geometry.chars[i] for i in indexes]))
        if used.intersection(group_indexes):
            return []
        used.update(group_indexes)
        if overlap:
            chars = [geometry.chars[i] for i in sorted(group_indexes)]
            native = "".join(
                "".join(text.split())
                for _, text in sorted(group, key=lambda part: part[0].l)
            )
            glyphs = "".join(char.text for char in chars)
            if native.replace("/∈", "∈/").replace("-", "\u2212") != glyphs:
                return []
            row = [(glyphs, chars)]
        rows.append(row)
    expected = {
        i
        for i in geometry.indexes_in(box.to_bottom_left_origin(height))
        if geometry.chars[i].text.strip()
    }
    return rows if used == expected else []


def _source_prose(
    rows: list[list[tuple[str, list[PdfChar]]]],
) -> tuple[str, list[tuple[int, int, str]]] | None:
    if len(rows) != 1 or len(rows[0]) != 1:
        return None
    text, chars = rows[0][0]
    if not text.endswith("."):
        return None
    runs = _font_runs(text, chars)
    if (
        not runs
        or sum(
            len(re.findall(r"[A-Za-z]{2,}", text[a:b])) for a, b, prose in runs if prose
        )
        < 3
    ):
        return None
    spans = []
    for start, end, prose in runs:
        first = len("".join(text[:start].split()))
        count = len("".join(text[start:end].split()))
        glyphs = chars[first : first + count]
        if prose:
            if max(c.baseline for c in glyphs) - min(c.baseline for c in glyphs) > 0.5:
                return None
            continue
        latex = _styled_formula(text[start:end], glyphs)
        if latex is None:
            return None
        spans.append((start, end, latex))
    return text, spans


def _display_crop(page: Page, box: BoundingBox) -> BoundingBox:
    assert page.size is not None
    return BoundingBox(
        l=max(0, box.l - 4),
        t=max(0, box.t - 4),
        r=min(page.size.width, box.r + 4),
        b=min(page.size.height, box.b + 4),
    )


def _merge_derivations(
    page: Page, doc: DoclingDocument, result: ConversionResult
) -> set[int]:
    assert page.size is not None
    geometry = None
    recovered: set[int] = set()
    removed = []
    for item in list(doc.texts):
        if not isinstance(item, FormulaItem) or item.children or len(item.prov) != 1:
            continue
        if item in removed or item.parent is None:
            continue
        parent = item.parent.resolve(doc)
        index = parent.children.index(item.get_ref())
        siblings = [ref.resolve(doc) for ref in parent.children[index + 1 : index + 3]]
        if not siblings:
            continue
        if isinstance(siblings[0], FormulaItem):
            siblings = siblings[:1]
        elif not isinstance(siblings[0], TextItem):
            continue
        last = siblings[-1]
        if not isinstance(last, FormulaItem) or any(
            not isinstance(node, TextItem) or node.children or len(node.prov) != 1
            for node in siblings
        ):
            continue
        first_box = item.prov[0].bbox.to_top_left_origin(page.size.height)
        last_box = last.prov[0].bbox.to_top_left_origin(page.size.height)
        if (
            abs(first_box.l - last_box.l) > 2
            or first_box.t >= last_box.t
            or first_box.b >= last_box.b
            or first_box.intersection_over_self(last_box) < 0.25
        ):
            continue
        box = _display_crop(page, BoundingBox.enclosing_bbox([first_box, last_box]))
        if any(
            node.prov[0]
            .bbox.to_top_left_origin(page.size.height)
            .intersection_over_self(box)
            < 0.95
            for node in siblings
        ):
            continue
        if geometry is None:
            geometry = _script_geometry(page, result)
        if geometry is None:
            return set()
        rows = _source_rows(page, box, geometry)
        formula = _font_derivation(rows)
        if not formula:
            continue
        # Every intervening annotation must be a verified row in the merged derivation.
        if any(
            not any(node.orig == text for row in rows for text, _ in row)
            for node in siblings[:-1]
        ):
            continue
        _replace_text(item, formula)
        item.prov[0].bbox = box
        recovered.add(id(item))
        removed.extend(siblings)
    if removed:
        doc.delete_items(node_items=removed)
    return recovered


def _recognize_displays(
    diagrams: DiagramPage,
    doc: DoclingDocument,
    model: VlmConvertModel,
    pictures: bool,
) -> None:
    page, result = diagrams.page, diagrams.result
    assert page.size is not None
    geometry = None
    merged = _merge_derivations(page, doc, result)
    for item in list(doc.texts):
        if (
            not isinstance(item, FormulaItem)
            or len(item.prov) != 1
            or id(item) in merged
        ):
            continue
        native = item.orig
        box = item.prov[0].bbox.to_top_left_origin(page.size.height)
        diagram = diagrams.latex(box)
        if diagram:
            _replace_text(item, diagram)
            continue
        crop = _display_crop(page, box)
        image = page.get_image(scale=2, cropbox=crop)
        if image is None or not native:
            item.text = item.orig
            continue
        candidate = _predict_formula(model, image)
        if _confirmed_formula(item, candidate, native):
            continue
        if geometry is None:
            geometry = _script_geometry(page, result)
        if geometry is not None:
            rows = _source_rows(page, crop, geometry)
            prose = _source_prose(rows)
            if prose is not None and not item.children:
                text, spans = prose
                replacement = TextItem(
                    self_ref=item.self_ref,
                    label=DocItemLabel.TEXT,
                    orig=text,
                    text=text,
                    prov=[item.prov[0].model_copy(update={"charspan": (0, len(text))})],
                    content_layer=item.content_layer,
                )
                doc.replace_item(old_item=item, new_item=replacement)
                if spans:
                    _insert_inline(doc, replacement, spans)
                continue
            recovered = (
                _source_display(page, crop, geometry)
                or _font_derivation(rows)
                or _font_equivalences(rows)
            )
            if recovered:
                _replace_text(item, recovered)
                continue
        if pictures and not item.children:
            _log.info("Page %s: retaining source formula crop", page.page_no)
            prov = item.prov[0].model_copy(update={"bbox": crop, "charspan": (0, 0)})
            doc.replace_item(
                old_item=item,
                new_item=PictureItem(
                    self_ref=f"#/pictures/{len(doc.pictures)}",
                    prov=[prov],
                    content_layer=item.content_layer,
                ),
            )
        else:
            item.text = item.orig


class NativeDocLang:
    def __init__(
        self,
        model: VlmConvertModel,
        pictures: bool,
    ):
        self.model = model
        self.pictures = pictures
        self.assemble = PageAssembleModel(PageAssembleOptions())
        self.order = ReadingOrderModel(ReadingOrderOptions())

    def convert(
        self, diagrams: DiagramPage, prediction: LayoutPrediction
    ) -> DoclingDocument | None:
        page, result = diagrams.page, diagrams.result
        assert page._backend is not None
        visible = page._backend.get_visible_text_cells()
        if not visible:
            return None
        text = "\n".join(cell.text for cell in visible)
        if len(text.strip()) < 40 or is_broken_text_layer(text):
            return None
        parsed = page._backend.get_segmented_page()
        if parsed is None:
            return None
        page.parsed_page = parsed.model_copy(update={"textline_cells": visible})
        clusters = LayoutPostprocessor(
            page,
            prediction.model_copy(deep=True).clusters,
            LayoutPostprocessorOptions(),
        ).postprocess()
        if not clusters or any(
            c.label in (DocItemLabel.TABLE, DocItemLabel.DOCUMENT_INDEX)
            for c in clusters
        ):
            return None
        page.predictions.layout = LayoutPrediction(clusters=clusters)
        next(iter(self.assemble(result, [page])))
        assert page.assembled is not None
        local = result.model_copy(update={"pages": [page], "assembled": page.assembled})
        doc = self.order(local)
        _recognize_displays(diagrams, doc, self.model, self.pictures)
        count = _recognize_inline(page, doc, self.model, result)
        _log.info(
            "Page %s: native text, %s matched inline formulas", page.page_no, count
        )
        return doc
