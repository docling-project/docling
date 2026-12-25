# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import math
import re
from difflib import SequenceMatcher
from unicodedata import category, name, normalize

from defusedxml.ElementTree import fromstring
from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    FormulaItem,
    ListItem,
    SectionHeaderItem,
    TextItem,
)
from docling_core.types.doc.document import InlineGroup, Script
from docling_core.types.doc.page import TextCell
from latex2mathml.converter import convert

from docling.datamodel.backend_options import (
    DEFAULT_MAX_IMAGE_PIXELS,
    PdfBackendOptions,
)
from docling.datamodel.base_models import Page, VlmStopReason
from docling.datamodel.document import ConversionResult
from docling.datamodel.vlm_prompts import DocLangTask, doclang_prompt
from docling.models.inference_engines.vlm import VlmEngineInput, VlmEngineType
from docling.models.stages.page_assemble.page_assemble_model import PageAssembleModel
from docling.models.stages.script_position.script_position_model import _Page
from docling.models.stages.vlm_convert.vlm_convert_model import VlmConvertModel
from docling.utils.image_utils import check_image_pixels
from docling.utils.pdf_char_geometry import (
    open_pdf,
    pypdfium2_available,
    read_page_chars,
)
from docling.utils.pdf_outline import _PdfOutlineItem
from docling.utils.script_position import _align, script_positions
from docling.utils.stop_reason import normalize_stop_reason
from docling.utils.text_normalization import cell_text_lines
from docling.utils.text_quality import is_broken_text_layer

_log = logging.getLogger(__name__)
_PROSE_LABELS = {
    DocItemLabel.TEXT,
    DocItemLabel.TITLE,
    DocItemLabel.SECTION_HEADER,
    DocItemLabel.CAPTION,
    DocItemLabel.FOOTNOTE,
}
_MATH_TRANSLATION = str.maketrans({"\u25fb": "\u25a1", "\u2223": "|", "\u2212": "-"})


def _native_region_text(cells: list[TextCell], bbox: BoundingBox) -> str:
    selected = [
        cell
        for cell in cells
        if cell.rect.to_bounding_box().intersection_over_self(bbox) >= 0.8
    ]
    return PageAssembleModel.sanitize_text(cell_text_lines(selected))


def _replace_text(item: TextItem, text: str) -> None:
    item.text = text
    item.orig = text
    item.prov[0].charspan = (0, len(text))


def _trusted_prose(original: str, native: str) -> bool:
    if len(native) < 20 or "\ufffd" in native or is_broken_text_layer(native):
        return False
    if not _plain_inline_text(native):
        return False
    matcher = SequenceMatcher(None, original, native, autojunk=False)
    blocks = [block for block in matcher.get_matching_blocks() if block.size]
    if not blocks or matcher.ratio() < 0.93:
        return False
    first, last = blocks[0], blocks[-1]
    return (
        first.a <= 5
        and first.b <= 5
        and len(original) - last.a - last.size <= 5
        and len(native) - last.b - last.size <= 5
    )


def _math_text(text: str) -> str:
    return "".join(normalize("NFKC", text).translate(_MATH_TRANSLATION).split())


def _math_projection(text: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    offsets: list[int] = []
    for index, char in enumerate(text):
        for normalized in normalize("NFKC", char).translate(_MATH_TRANSLATION):
            if not normalized.isspace():
                chars.append(normalized)
                offsets.append(index)
    return "".join(chars), offsets


def _plain_inline_text(text: str) -> bool:
    return (
        text.isprintable()
        and "\ufffd" not in text
        and not re.search(r"[=<>^_\\|{}]", text)
        and all(
            char.isascii()
            or category(char).startswith("P")
            or "LATIN" in name(char, "")
            for char in text
        )
    )


def _malformed_math(latex: str, projected: str | None) -> bool:
    if re.search(r"\\text\{[^{}\\]*[\^_]|[{][\u0300-\u036f]", latex):
        return True
    if projected and any(
        command in latex for command in re.findall(r"\\(?:[A-Za-z]+|\?)", projected)
    ):
        return True
    braces = delimiters = 0
    for token in re.findall(r"\\[a-zA-Z]+|\\.|[{}]", latex):
        if token == "{":
            braces += 1
        elif token == "}":
            braces -= 1
        elif token == r"\left":
            delimiters += 1
        elif token == r"\right":
            delimiters -= 1
        if braces < 0 or delimiters < 0:
            return True
    return braces != 0 or delimiters != 0


def _reconcile_inline_group(
    group: InlineGroup, host: TextItem, native: str, document: DoclingDocument
) -> int | None:
    children = [ref.resolve(document) for ref in group.children]
    if not all(
        isinstance(item, TextItem) and not item.children and not item.hyperlink
        for item in children
    ):
        return 0
    runs = [item for item in children if isinstance(item, TextItem)]
    if isinstance(host, ListItem):
        native = re.sub(r"^\s*[\u2022\u00b7*-]\s*", "", native)
    native_text, offsets = _math_projection(native)
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    damaged = False
    for item in runs:
        text = (
            _latex_text(item.text)
            if isinstance(item, FormulaItem)
            else _math_projection(item.text)[0]
        )
        if isinstance(item, FormulaItem) and _malformed_math(item.text, text):
            damaged = True
            text = text or "\ufffd"
        elif text is None:
            return 0
        parts.append(text)
        spans.append((cursor, cursor + len(text)))
        cursor += len(text)
    projected = "".join(parts)
    if not projected or not native_text:
        return 0
    matcher = SequenceMatcher(None, projected, native_text, autojunk=False)
    if matcher.ratio() < 0.86:
        return 0
    if damaged and len(host.children) == 1 and not host.hyperlink:
        return None
    matches = {
        start + offset: target + offset
        for start, target, length in matcher.get_matching_blocks()
        for offset in range(length)
    }
    anchors: dict[int, tuple[int, int]] = {}
    for index, item in enumerate(runs):
        if not isinstance(item, FormulaItem):
            continue
        start, end = spans[index]
        mapped = matches.get(start)
        if (
            end > start
            and mapped is not None
            and all(
                matches.get(pos) == mapped + pos - start for pos in range(start, end)
            )
        ):
            anchors[index] = (mapped, mapped + end - start)

    corrected = 0
    for index, item in enumerate(runs):
        if isinstance(item, FormulaItem):
            continue
        if (index == 0 or index - 1 in anchors) and (
            index + 1 == len(runs) or index + 1 in anchors
        ):
            left = offsets[anchors[index - 1][1] - 1] + 1 if index else 0
            right = (
                offsets[anchors[index + 1][0]] if index + 1 < len(runs) else len(native)
            )
            candidate = native[left:right]
        else:
            start, end = spans[index]
            if end - start < 16:
                continue
            # Matching characters at each end anchor the prose even when an adjacent formula differs.
            first, last = matches.get(start), matches.get(end - 1)
            if (
                first is None
                or last is None
                or not all(
                    matches.get(start + k) == first + k
                    and matches.get(end - 1 - k) == last - k
                    for k in range(4)
                )
            ):
                continue
            candidate = native[offsets[first] : offsets[last] + 1]
            candidate = (
                item.text[: len(item.text) - len(item.text.lstrip())]
                + candidate
                + item.text[len(item.text.rstrip()) :]
            )
        if (
            not candidate
            or not _plain_inline_text(candidate)
            or _math_text(candidate) == _math_text(item.text)
        ):
            continue
        # A digit next to a formula may be a subscript omitted by the VLM.
        if (
            index > 0
            and candidate.lstrip()[:1].isdigit()
            and not item.text.lstrip()[:1].isdigit()
        ):
            continue
        if (
            index + 1 < len(runs)
            and candidate.rstrip()[-1:].isdigit()
            and not item.text.rstrip()[-1:].isdigit()
        ):
            continue
        if item.text.lstrip().startswith("- ") and not candidate.lstrip().startswith(
            "- "
        ):
            continue
        if (
            SequenceMatcher(
                None, _math_text(item.text), _math_text(candidate), autojunk=False
            ).ratio()
            < 0.84
        ):
            continue
        item.text = candidate
        item.orig = candidate
        corrected += 1
    return corrected


def _latex_text(latex: str, *, native: str = "") -> str | None:
    try:
        root = fromstring(convert(latex))
        if native:
            for over in root.iterfind(".//{*}mover"):
                if len(over) != 2:
                    continue
                base, mark = (_math_text("".join(node.itertext())) for node in over)
                if mark == "→" and "\u20d7" + base in native:
                    over[:] = []
                    over.text = "\u20d7" + base
                elif base in {"→", "←", "⟶", "⟵"} and mark:
                    arrow = r"-+→" if base in {"→", "⟶"} else r"←-+"
                    label = re.search(re.escape(mark) + arrow, native)
                    if label:
                        over[:] = []
                        over.text = label[0]
        return _math_text("".join(root.itertext()))
    except Exception as exc:
        _log.debug("Could not compare formula with native PDF text: %s", exc)
        return None


def _inline_spans(native: str, reply: str) -> list[tuple[int, int, str]]:
    try:
        doc = DocLangDocDeserializer().deserialize_str(
            reply, repair_unescaped_text=True
        )
    except ValueError:
        return []
    return _matched_spans(
        native, [item for item, _ in doc.iterate_items() if isinstance(item, TextItem)]
    )


def _matched_spans(native: str, runs: list[TextItem]) -> list[tuple[int, int, str]]:
    source, offsets = _math_projection(native)
    parts = []
    formulas = []
    cursor = 0
    for item in runs:
        if isinstance(item, FormulaItem):
            latex = re.sub(
                r"\\text\{([A-Za-z]+)([_^])\{([A-Za-z0-9]+)\}\}",
                r"\\text{\1}\2{\\text{\3}}",
                item.text,
            )
            projected = _latex_text(latex, native=source) or "\ufffd"
            if (
                projected != "\ufffd"
                and "$" not in item.text
                and not _malformed_math(latex, projected)
            ):
                formulas.append((cursor, cursor + len(projected), latex))
        else:
            projected = _math_text(item.text)
        parts.append(projected)
        cursor += len(projected)
    matches = SequenceMatcher(
        None, "".join(parts), source, autojunk=False
    ).get_matching_blocks()
    spans = []
    index = 0
    for start, end, latex in formulas:
        while index < len(matches) and matches[index].a + matches[index].size <= start:
            index += 1
        if index == len(matches):
            break
        block = matches[index]
        if block.a > start or block.a + block.size < end or block.size < 4:
            continue
        left = offsets[block.b + start - block.a]
        right = offsets[block.b + end - block.a - 1] + 1
        if (left and native[left - 1].isalnum()) or native[right : right + 1].isalnum():
            continue
        spans.append((left, right, latex))
    return spans


def _script_geometry(page: Page, result: ConversionResult) -> _Page | None:
    backend = result.input._backend
    geometry = None
    if (
        backend is not None
        and backend.path_or_stream is not None
        and pypdfium2_available()
    ):
        password = (
            backend.options.password
            if isinstance(backend.options, PdfBackendOptions)
            else None
        )
        try:
            with open_pdf(
                backend.path_or_stream,
                password.get_secret_value() if password else None,
            ) as pdf:
                geometry = _Page(read_page_chars(pdf, page.page_no - 1))
        except Exception as exc:
            _log.warning("Page %s: script geometry unavailable: %s", page.page_no, exc)
    return geometry


def _script_spans(
    item: TextItem, geometry: _Page, spans: list[tuple[int, int, str]]
) -> list[tuple[int, int, str]]:
    box = item.prov[0].bbox.to_bottom_left_origin(geometry.page.display_size.height)
    chars = [geometry.chars[idx] for idx in geometry.indexes_in(box)]
    mapping = _align(item.text, chars)
    if not mapping:
        return spans
    recovered = []
    for match in re.finditer(
        r"(?<!\w)([A-Za-z\u0391-\u03c9])\s*([+-]?[0-9]+|[+-])", item.text
    ):
        if any(a < match.end() and match.start() < b for a, b, _ in spans):
            continue
        indexes = [match.start(1), *range(match.start(2), match.end())]
        if not all(i in mapping for i in indexes):
            continue
        positions = set(script_positions([chars[mapping[i]] for i in indexes])[1:])
        if positions == {Script.SUB}:
            operator = "_"
        elif positions == {Script.SUPER}:
            operator = "^"
        else:
            continue
        recovered.append(
            (match.start(), match.end(), f"{match[1]}{operator}{{{match[2]}}}")
        )
    for match in re.finditer(r"(?<!\w)[\u0391-\u03c9](?!\w)", item.text):
        if not any(
            a < match.end() and match.start() < b for a, b, _ in spans + recovered
        ):
            recovered.append((match.start(), match.end(), match[0]))
    return sorted(spans + recovered)


def _insert_inline(
    doc: DoclingDocument, item: TextItem, spans: list[tuple[int, int, str]]
) -> None:
    group = doc.add_inline_group(parent=item, content_layer=item.content_layer)
    cursor = 0
    for start, end, latex in spans:
        if start > cursor:
            text = item.text[cursor:start]
            # A trailing backslash escapes the opening math delimiter in Markdown.
            if (len(text) - len(text.rstrip("\\"))) % 2:
                text += " "
            doc.add_text(label=DocItemLabel.TEXT, text=text, parent=group)
        doc.add_formula(text=latex, parent=group)
        cursor = end
    if cursor < len(item.text):
        doc.add_text(label=DocItemLabel.TEXT, text=item.text[cursor:], parent=group)
    item.text = ""
    for prov in item.prov:
        prov.charspan = (0, 0)


def _crop_reply(model: VlmConvertModel, request: VlmEngineInput) -> str:
    outputs = model.engine.predict_batch([request])
    if len(outputs) != 1:
        raise RuntimeError("Expected one DocLang reply for one crop")
    output = outputs[0]
    if output.metadata.get("error") or normalize_stop_reason(
        output.stop_reason
    ) not in {
        VlmStopReason.END_OF_SEQUENCE,
        VlmStopReason.STOP_SEQUENCE,
        VlmStopReason.UNSPECIFIED,
    }:
        _log.warning(
            "Incomplete DocLang crop response (%s), retaining PDF content",
            output.stop_reason,
        )
        return ""
    return output.text


def _formula_from_reply(reply: str) -> str | None:
    start = reply.find("<doclang")
    if start < 0:
        return None
    fragment = reply[start:]
    end = fragment.find("</doclang>")
    fragment = (
        fragment[: end + len("</doclang>")] if end >= 0 else fragment + "</doclang>"
    )
    try:
        doc = DocLangDocDeserializer().deserialize_str(
            fragment, repair_unescaped_text=True
        )
    except ValueError:
        return None
    formulas = [item.text for item in doc.texts if isinstance(item, FormulaItem)]
    return formulas[0] if len(formulas) == 1 else None


def _confirmed_formula(item: FormulaItem, candidate: str | None, native: str) -> bool:
    projected = _math_text(native)
    if (
        not candidate
        or _latex_text(candidate) != projected
        or _malformed_math(candidate, projected)
    ):
        return False
    words = set(re.findall(r"(?<=\s)[a-z]{3,}(?=\s)", native))
    if words:
        candidate = re.sub(
            r"(?<=\})[a-z]{3,}(?=\\)",
            lambda m: rf"\text{{ {m[0]} }}" if m[0] in words else m[0],
            candidate,
        )
    _replace_text(item, candidate)
    return True


def _recover_inline(
    page: Page,
    document: DoclingDocument,
    model: VlmConvertModel,
    regions: list[tuple[TextItem, str]],
    generation_config: dict,
    result: ConversionResult,
) -> int:
    assert page.size is not None
    geometry = _script_geometry(page, result)
    backend = result.input._backend
    max_pixels = (
        backend.options.max_image_pixels
        if backend is not None and isinstance(backend.options, PdfBackendOptions)
        else DEFAULT_MAX_IMAGE_PIXELS
    )
    corrected = 0
    for host, native in regions:
        if isinstance(host, ListItem):
            native = re.sub(r"^\s*[\u2022\u00b7*-]\s*", "", native)
        box = host.prov[0].bbox.to_top_left_origin(page.size.height)
        crop = BoundingBox(
            l=max(0, box.l - 2),
            t=max(0, box.t - 2),
            r=min(page.size.width, box.r + 2),
            b=min(page.size.height, box.b + 2),
        )
        if crop.width < 1 or crop.height < 1:
            continue
        scale = 3
        check_image_pixels(
            (math.ceil(crop.width * scale), math.ceil(crop.height * scale)), max_pixels
        )
        image = page.get_image(scale=scale, cropbox=crop)
        if image is None:
            continue
        request = model._build_engine_inputs(
            [image], [doclang_prompt([DocLangTask.OCR])]
        )[0]
        request.extra_generation_config = generation_config
        request.max_new_tokens = min(request.max_new_tokens, 2048)
        try:
            reply = _crop_reply(model, request)
        except Exception as exc:
            _log.warning("Inline recognition failed on page %s: %s", page.page_no, exc)
            reply = ""
        spans = _inline_spans(native, reply) if reply else []
        if host.children:
            group = host.children[0].resolve(document)
            runs = [ref.resolve(document) for ref in group.children]
            original = _matched_spans(
                native, [run for run in runs if isinstance(run, TextItem)]
            )
            spans = sorted(
                original
                + [
                    (a, b, tex)
                    for a, b, tex in spans
                    if not any(start < b and end > a for start, end, _ in original)
                ]
            )
            document.delete_items(node_items=[group])
        elif not any(r"\begin{cases}" in tex for _, _, tex in spans):
            continue
        _replace_text(host, native)
        if geometry is not None:
            spans = _script_spans(host, geometry, spans)
        if spans:
            _insert_inline(document, host, spans)
        corrected += 1
    return corrected


def promote_doclang_bookmarks(
    document: DoclingDocument, outline: list[_PdfOutlineItem]
) -> None:
    for bookmark in outline:
        if bookmark.page_no is None or bookmark.y_top is None:
            continue
        expected = " ".join(bookmark.title.casefold().split())
        candidates = [
            item
            for item in document.texts
            if item.label == DocItemLabel.TEXT
            and len(item.prov) == 1
            and item.prov[0].page_no == bookmark.page_no
            and abs(
                item.prov[0]
                .bbox.to_top_left_origin(document.pages[bookmark.page_no].size.height)
                .t
                - bookmark.y_top
            )
            <= 12
            and re.match(r"^\d+(?:\.\d+)*\.?\s+", item.text)
            and " ".join(
                re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", item.text).casefold().split()
            )
            == expected
        ]
        if len(candidates) == 1:
            item = candidates[0]
            heading = SectionHeaderItem(
                self_ref=item.self_ref,
                parent=item.parent,
                children=item.children,
                content_layer=item.content_layer,
                prov=item.prov,
                orig=item.orig,
                text=item.text,
                formatting=item.formatting,
                hyperlink=item.hyperlink,
                level=bookmark.level + 1,
            )
            document.replace_item(new_item=heading, old_item=item)


def reconcile_doclang_page(
    page: Page,
    document: DoclingDocument,
    model: VlmConvertModel,
    result: ConversionResult,
) -> None:
    if page._backend is None or page.size is None:
        return
    cells = page._backend.get_visible_text_cells()
    if not cells or is_broken_text_layer("\n".join(cell.text for cell in cells)):
        return
    inputs: list[VlmEngineInput] = []
    formulas: list[tuple[FormulaItem, str]] = []
    model_spec = model.options.model_spec
    engine_type = model._resolve_runtime_engine_type()
    generation_config = model_spec.get_runtime_input_extra_config(engine_type)
    if (
        model_spec.default_repo_id == "ibm-granite/granite-docling-v2-500m"
        and engine_type in {VlmEngineType.MLX, VlmEngineType.TRANSFORMERS}
    ):
        generation_config = {
            **generation_config,
            "extra_processor_kwargs": {
                **generation_config.get("extra_processor_kwargs", {}),
                "max_patches": 8,
            },
        }
    corrected = 0
    regions: list[tuple[TextItem, str]] = []
    for group in document.groups:
        if not isinstance(group, InlineGroup) or group.parent is None:
            continue
        host = group.parent.resolve(document)
        if not isinstance(host, TextItem) or host.text or len(host.prov) != 1:
            continue
        bbox = host.prov[0].bbox.to_top_left_origin(page.size.height)
        native = _native_region_text(cells, bbox)
        if native and "\ufffd" not in native:
            count = _reconcile_inline_group(group, host, native, document)
            if count is None:
                regions.append((host, native))
            else:
                corrected += count
    for item in document.texts:
        if (
            len(item.prov) != 1
            or item.prov[0].charspan != (0, len(item.text))
            or item.children
        ):
            continue
        if item.parent is not None and isinstance(
            item.parent.resolve(document), InlineGroup
        ):
            continue
        bbox = item.prov[0].bbox.to_top_left_origin(page.size.height)
        native = _native_region_text(cells, bbox)
        if (
            isinstance(item, ListItem)
            and not item.hyperlink
            and native.count("{") > native.count("}")
            and "\ufffd" not in native
            and len(_math_text(native)) > len(_math_text(item.text))
            and SequenceMatcher(
                None, _math_text(item.text), _math_text(native), autojunk=False
            ).ratio()
            >= 0.86
        ):
            regions.append((item, native))
        elif (
            item.label in _PROSE_LABELS
            and native != item.text
            and _trusted_prose(item.text, native)
        ):
            _replace_text(item, native)
            corrected += 1
        elif (
            isinstance(item, FormulaItem)
            and native
            and _latex_text(item.text) != _math_text(native)
        ):
            crop = BoundingBox(
                l=max(0, bbox.l - 4),
                t=max(0, bbox.t - 4),
                r=min(page.size.width, bbox.r + 4),
                b=min(page.size.height, bbox.b + 4),
                coord_origin=bbox.coord_origin,
            )
            image = page.get_image(scale=2.0, cropbox=crop)
            if image is None:
                continue
            formulas.append((item, native))
            inputs.append(
                VlmEngineInput(
                    image=image,
                    prompt=doclang_prompt([DocLangTask.FORMULA]),
                    response_prefix="<doclang><formula>",
                    temperature=0.0,
                    max_new_tokens=model_spec.max_new_tokens,
                    stop_strings=list(model_spec.stop_strings),
                    extra_generation_config=generation_config,
                )
            )
    if regions:
        corrected += _recover_inline(
            page,
            document,
            model,
            regions,
            generation_config,
            result,
        )
    if inputs:
        try:
            outputs = model.engine.predict_batch(inputs)
        except Exception as exc:
            _log.warning(
                "Formula crop recognition failed on page %s: %s", page.page_no, exc
            )
            return
        if len(outputs) != len(formulas):
            _log.warning(
                "Formula crop result count differs from request count on page %s",
                page.page_no,
            )
            return
        for (item, native), output in zip(formulas, outputs, strict=True):
            candidate = _formula_from_reply(output.text)
            if _confirmed_formula(item, candidate, native):
                corrected += 1
    if corrected:
        _log.info(
            "Page %s: reconciled %s items against native PDF text",
            page.page_no,
            corrected,
        )
