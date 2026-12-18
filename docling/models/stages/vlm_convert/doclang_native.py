# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import re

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
from docling.models.stages.vlm_convert.doclang_diagrams import diagram_latex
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
from docling.models.stages.vlm_convert.vlm_convert_model import VlmConvertModel
from docling.utils.layout_postprocessor import LayoutPostprocessor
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


def _recognize_displays(
    page: Page,
    doc: DoclingDocument,
    model: VlmConvertModel,
    pictures: bool,
    result: ConversionResult,
) -> None:
    assert page.size is not None
    for item in list(doc.texts):
        if not isinstance(item, FormulaItem) or len(item.prov) != 1:
            continue
        native = item.orig
        box = item.prov[0].bbox.to_top_left_origin(page.size.height)
        diagram = diagram_latex(page, box, result)
        if diagram:
            _replace_text(item, diagram)
            continue
        crop = BoundingBox(
            l=max(0, box.l - 4),
            t=max(0, box.t - 4),
            r=min(page.size.width, box.r + 4),
            b=min(page.size.height, box.b + 4),
        )
        image = page.get_image(scale=2, cropbox=crop)
        if image is None or not native:
            item.text = item.orig
            continue
        candidate = _predict_formula(model, image)
        if _confirmed_formula(item, candidate, native):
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
        self, result: ConversionResult, page: Page, prediction: LayoutPrediction
    ) -> DoclingDocument | None:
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
        _recognize_displays(page, doc, self.model, self.pictures, result)
        count = _recognize_inline(page, doc, self.model, result)
        _log.info(
            "Page %s: native text, %s matched inline formulas", page.page_no, count
        )
        return doc
