# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import math
import re
from difflib import SequenceMatcher
from itertools import pairwise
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
from docling_core.types.doc.document import InlineGroup, ListGroup, Script
from docling_core.types.doc.page import PdfTextCell, TextCell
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
from docling.models.stages.vlm_convert.doclang_diagrams import (
    DiagramPage,
    _space_cases,
)
from docling.models.stages.vlm_convert.doclang_inline import (
    _MATH_SIGNAL,
    _glyph_roles,
    _malformed_math,
    _math_fragments,
    _Role,
    _typeset,
)
from docling.models.stages.vlm_convert.vlm_convert_model import VlmConvertModel
from docling.utils.font_style import parse_font_style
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
from docling.utils.vlm_utils import append_text_fragment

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


def _trusted_glyph_text(original: str, native: str) -> bool:
    if (
        "glyph[" not in original
        or not native
        or "glyph[" in native
        or "\ufffd" in native
    ):
        return False
    stripped = re.sub(r"glyph\[[a-zA-Z0-9_.-]+\]", "?", original)
    if stripped == original or is_broken_text_layer(native):
        return False
    words = re.findall(r"[^\W\d_]{3,}", stripped)
    if not words or words[:2] != re.findall(r"[^\W\d_]{3,}", native)[:2]:
        return False
    return (
        SequenceMatcher(
            None, _math_text(stripped), _math_text(native), autojunk=False
        ).ratio()
        >= 0.8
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


def _source_arrow(latex: str, source: str) -> str:
    if "↠" not in source or not re.search(r"\\(?:to|rightarrow)\b", latex):
        return latex
    candidate = re.sub(r"\\(?:to|rightarrow)\b", r"\\twoheadrightarrow", latex)
    projected = _latex_text(candidate)
    original = _latex_text(latex)
    if (
        projected
        and len(projected) >= 3
        and source.count(projected) == 1
        and original
        and original not in source
    ):
        return candidate
    return latex


def _source_set(
    formula: FormulaItem,
    before: str,
    after: str,
    source: str,
    roles: list[Script | None],
) -> None:
    if (
        not before
        or not after
        or not formula.text.startswith(r"\{")
        or not formula.text.endswith(r"\}")
    ):
        return
    left, right = _math_text(before)[-12:], _math_text(after)[:12]
    if len(left) + len(right) < 8:
        return
    matches = list(
        re.finditer(re.escape(left) + r"\{([^{}]+)\}" + re.escape(right), source)
    )
    if len(matches) != 1:
        return
    match = matches[0]
    projected = _latex_text(formula.text)
    if not projected or not any(
        word not in match[1] for word in re.findall("[a-z]{3,}", projected)
    ):
        return
    if (
        not re.fullmatch(r"[\w∈∉∅\u222a\u2229=≠|()·\\,\u0338]+", match[1])
        or "_" in match[1]
    ):
        return
    if SequenceMatcher(None, projected[1:-1], match[1], autojunk=False).ratio() < 0.65:
        return
    pieces = []
    for index in range(match.start(1), match.end(1)):
        char = source[index]
        if char.isalnum() and roles[index] is None:
            return
        if roles[index] in (Script.SUB, Script.SUPER):
            char = ("_" if roles[index] == Script.SUB else "^") + "{" + char + "}"
        pieces.append(char)
    body = (
        "".join(pieces)
        .replace("\\", r"\setminus ")
        .replace("·", r"\bullet ")
        .replace("\u0338=", r"\neq ")
    )
    candidate = r"\{" + body + r"\}"
    if (
        _latex_text(candidate)
        == "{"
        + match[1].replace("\\", "\u29f5").replace("·", "•").replace("\u0338=", "≠")
        + "}"
    ):
        formula.text = formula.orig = candidate


def _restore_mapping_scripts(
    doc: DoclingDocument,
    group: InlineGroup,
    box: BoundingBox,
    native: str,
    geometry: _Page,
) -> None:
    chars = [
        geometry.chars[j]
        for j in geometry.indexes_in(
            box.to_bottom_left_origin(geometry.page.display_size.height)
        )
    ]
    mapping = _align(native, chars)
    if not mapping:
        return
    roles = script_positions(chars)
    source, offsets = _math_projection(native)
    runs = [ref.resolve(doc) for ref in group.children]
    for i, formula in enumerate(runs):
        if (
            isinstance(formula, FormulaItem)
            and formula.text.startswith(r"\{")
            and 0 < i < len(runs) - 1
        ):
            before, after = runs[i - 1], runs[i + 1]
            if isinstance(before, TextItem) and isinstance(after, TextItem):
                _source_set(
                    formula,
                    before.text,
                    after.text,
                    source,
                    [roles[mapping[k]] if k in mapping else None for k in offsets],
                )
        if not isinstance(formula, FormulaItem) or ":" not in formula.text:
            continue
        projected = _latex_text(formula.text)
        if not projected or projected in source:
            continue
        match = re.fullmatch(
            r"([^\W\d_])([^\W\d_])?:([^\W\d_])([→↠])([^\W\d_])(\d+)", projected
        )
        if not match:
            continue
        name, _, domain, arrow, codomain, index = match.groups()
        candidates = list(
            re.finditer(
                rf"{name}([^\W\d_])?:{domain}(\d+){arrow}{codomain}{index}(?!\d)",
                source,
            )
        )
        if len(candidates) != 1:
            continue
        candidate = candidates[0]
        subscripts = [
            *range(*candidate.span(2)),
            *range(candidate.end() - len(index), candidate.end()),
        ]
        if candidate[1]:
            subscripts.append(candidate.start(1))
        if not all(
            offsets[j] in mapping and roles[mapping[offsets[j]]] == Script.SUB
            for j in subscripts
        ):
            continue
        label = name + ("_{" + candidate[1] + "}" if candidate[1] else "")
        operator = r"\rightarrow" if arrow == "→" else r"\twoheadrightarrow"
        replacement = (
            rf"{label}:{domain}_{{{candidate[2]}}}{operator} {codomain}_{{{index}}}"
        )
        if _latex_text(replacement) == candidate[0]:
            formula.text = formula.orig = replacement


def _complete_case(
    group: InlineGroup,
    document: DoclingDocument,
    page_cells: list[TextCell],
    bbox: BoundingBox,
) -> None:
    if not group.children:
        return
    formula = group.children[-1].resolve(document)
    if not isinstance(formula, FormulaItem):
        return
    if formula.text.count(r"=\{") != 1 or r"\}" in formula.text:
        return

    cells = [
        (b, c.text.strip().replace("\u25e6", "\u2218"))
        for c in page_cells
        if bbox.t <= (b := c.rect.to_bounding_box()).t <= bbox.b + 30
        and bbox.l - 1 <= b.l
        and b.r <= bbox.r + 1
    ]
    prefix, row = formula.text.split(r"=\{")
    projected = _latex_text(row)
    original = _latex_text(formula.text)
    if not projected or not original:
        return
    for (first, left), (second, right) in pairwise(cells):
        if not left.startswith("{") or _math_text(left[1:]) != projected:
            continue
        if (
            not 0 < second.t - first.t <= first.height * 2
            or abs(first.l - second.l) > first.height
        ):
            continue
        digits = re.findall(r"\d+", left)
        replacements = re.findall(r"\d+", right)
        if (
            not digits
            or len(digits) != len(replacements)
            or re.sub(r"\d+", "", left[1:]) != re.sub(r"\d+", "", right)
        ):
            continue
        if re.findall(r"\d+", row) != digits or digits == replacements:
            continue
        values = iter(replacements)
        other = re.sub(r"\d+", lambda _: next(values), row)
        if _latex_text(other) != _math_text(right):
            continue
        candidate = prefix + r"=\begin{cases}" + row + r"\\" + other + r"\end{cases}"
        if _latex_text(candidate) == original + _math_text(right):
            formula.text = formula.orig = candidate
            _space_cases(formula, cells)
        return


def _reconcile_words(runs: list[TextItem], native: str) -> int | None:
    words = [
        (item, m)
        for item in runs
        if not isinstance(item, FormulaItem)
        for m in re.finditer(r"[^\W\d_]{3,}", item.text)
    ]
    actual = [m[0] for _, m in words]
    expected = re.findall(r"[^\W\d_]{3,}", native)
    if len(actual) < 3 or len(expected) < 3 or actual == expected:
        return 0
    matcher = SequenceMatcher(None, actual, expected, autojunk=False)
    corrected = 0
    matches = matcher.get_matching_blocks()
    anchored = any(block.size >= 3 for block in matches)
    if (
        len(expected) >= 10
        and 5 <= len(actual) < len(expected)
        and not set(actual).intersection(expected)
    ):
        return None
    for op, i, j, k, stop in reversed(matcher.get_opcodes()):
        if anchored and op != "equal" and stop - k >= 5:
            return None
        if op != "replace" or j - i != 1 or stop - k != 1 or matcher.ratio() < 0.75:
            continue
        terminal = j == len(actual) and stop == len(expected)
        context = 3 if terminal else 1
        if (
            min(i, k) < context
            or actual[i - context : i] != expected[k - context : k]
            or actual[j : j + 1] != expected[stop : stop + 1]
        ):
            continue
        similarity = SequenceMatcher(None, actual[i], expected[k]).ratio()
        if similarity < (0.7 if terminal else 0.6):
            continue
        item, m = words[i]
        if item.formatting or item.hyperlink or (item.prov and len(runs) > 1):
            continue
        if any(
            isinstance(run, FormulaItem)
            and re.search(re.escape(run.text) + r"\d", native)
            for run in runs
            if len(run.text) == 1
        ):
            continue
        replacement = item.text[: m.start()] + expected[k] + item.text[m.end() :]
        if item.prov:
            _replace_text(item, replacement)
        else:
            item.text = item.orig = replacement
        corrected += 1
    return corrected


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
        native = re.sub(r"^\s*(?:[\u2022\u00b7*-]|\d+[.)])\s+", "", native)
    changes = _reconcile_words(runs, native)
    if (
        changes is None
        and native.count("{") <= native.count("}")
        and len(host.children) == 1
        and not host.hyperlink
        and host.label in {DocItemLabel.TEXT, DocItemLabel.LIST_ITEM}
    ):
        return None
    native_text, offsets = _math_projection(native)
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    damaged = False
    for item in runs:
        if isinstance(item, FormulaItem):
            candidate = _source_arrow(item.text, native_text)
            if candidate != item.text:
                item.orig = item.text = candidate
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
    if (
        damaged
        and len(host.children) == 1
        and not host.hyperlink
        and len(native_text) >= len(projected) * 0.95
    ):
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

    corrected = changes or 0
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
            or (index == 0 and not candidate.strip().startswith(item.text.strip()[:4]))
            or (
                index == len(runs) - 1
                and not candidate.strip().endswith(item.text.strip()[-4:])
            )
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
    return _matched_spans(native, _inline_runs(reply))


def _inline_runs(reply: str) -> list[TextItem]:
    try:
        doc = DocLangDocDeserializer().deserialize_str(
            reply, repair_unescaped_text=True
        )
    except ValueError:
        return []
    return [item for item, _ in doc.iterate_items() if isinstance(item, TextItem)]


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
            latex = _source_arrow(latex, source)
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


def _native_math_text(text: str, native: str) -> bool:
    if not native or "\ufffd" in native or not _MATH_SIGNAL.search(native):
        return False
    original_words = re.findall("[A-Za-z]{3,}", text)
    words = re.findall("[A-Za-z]{3,}", native)
    return (
        original_words[:2] == words[:2]
        and (
            original_words[-2:] == words[-2:]
            or (
                len(words) >= 10
                and original_words[:-1] == words[:-1]
                and SequenceMatcher(None, original_words[-1], words[-1]).ratio() >= 0.65
            )
        )
        and SequenceMatcher(None, original_words, words, autojunk=False).ratio() >= 0.90
        and SequenceMatcher(
            None, _math_text(text), _math_text(native), autojunk=False
        ).ratio()
        >= 0.75
    )


def _piecewise_spans(
    text: str, positions: list[_Role], lines: list[str]
) -> list[tuple[int, int, str]]:
    lines = [line.strip() for line in lines]
    if len(lines) == 4 and lines[-1] == "otherwise":
        lines = [*lines[:2], " ".join(lines[2:])]
    if len(lines) != 3 or not lines[0].endswith("=") or not lines[1].startswith("{"):
        return []
    start = text.find("{")
    if start < 0 or text[start + 1 :] != " ".join(lines[1:])[1:]:
        return []
    cursor = start + 1
    rows = []
    for line in (lines[1][1:], lines[2]):
        condition = re.search(r"\b(if|otherwise)\b", line)
        if condition is None or any(c in line for c in "$\\{}#%&_^"):
            return []
        left, right = line[: condition.start()], line[condition.end() :]
        if not left.strip():
            return []
        value = _typeset(left, positions[cursor : cursor + len(left)])
        test = _typeset(right, positions[cursor + condition.end() : cursor + len(line)])
        rows.append(value + r"&\text{" + condition[1] + r"}\ " + test)
        cursor += len(line) + 1
    latex = r"\begin{cases}" + r"\\".join(rows) + r"\end{cases}"
    if _latex_text(latex) != _math_text(text[start:]):
        return []
    return [(start, len(text), latex)]


def _source_math(
    item: TextItem, cells: list[TextCell], bbox: BoundingBox, geometry: _Page
) -> tuple[str, list[tuple[int, int, str]]]:
    lines = cell_text_lines(
        cell
        for cell in cells
        if cell.rect.to_bounding_box().intersection_over_self(bbox) >= 0.6
    )
    native = PageAssembleModel.sanitize_text(lines)
    if isinstance(item, ListItem):
        native = re.sub(r"^\s*(?:[\u2022\u00b7*-]|\d+[.)])\s+", "", native)
    missing_cases = (
        isinstance(item, ListItem)
        and item.text.rstrip().endswith("=")
        and _math_text(native).startswith(_math_text(item.text) + "{")
    )
    if not missing_cases and not _native_math_text(item.text, native):
        return item.text, []
    chars = [
        geometry.chars[j]
        for j in geometry.indexes_in(
            bbox.to_bottom_left_origin(geometry.page.display_size.height)
        )
    ]
    mapping = _align(native, chars)
    if not mapping:
        return item.text, []
    positions = _glyph_roles(native, chars, mapping)
    if missing_cases:
        cases = _piecewise_spans(native, positions, lines)
        if not cases:
            return item.text, []
        end = cases[0][0]
        return native, _math_fragments(native[:end], positions[:end]) + cases
    return native, _math_fragments(native, positions)


def _script_spans(
    item: TextItem, geometry: _Page, spans: list[tuple[int, int, str]]
) -> list[tuple[int, int, str]]:
    box = item.prov[0].bbox.to_bottom_left_origin(geometry.page.display_size.height)
    chars = [geometry.chars[idx] for idx in geometry.indexes_in(box)]
    mapping = _align(item.text, chars)
    if not mapping:
        return spans
    positions = _glyph_roles(item.text, chars, mapping)
    recovered = []
    for start, end, tex in _math_fragments(item.text, positions):
        overlap = [(a, b, val) for a, b, val in spans if a < end and start < b]
        if not overlap:
            recovered.append((start, end, tex))
        elif all(
            a >= start
            and b <= end
            and not re.search(
                r"\\(?:begin|frac|sqrt|text|math\w+|overset|underset|x\w*arrow)\b", val
            )
            and (
                a > start
                or b < end
                or tex.count("^{") > val.count("^")
                or tex.count("_{") > val.count("_")
            )
            for a, b, val in overlap
        ):
            spans = [entry for entry in spans if entry not in overlap]
            recovered.append((start, end, tex))
    for match in re.finditer(
        r"(?<!\w)([A-Za-z\u0391-\u03c9])\s*([+-]?[0-9]+|[+-])", item.text
    ):
        if any(a < match.end() and match.start() < b for a, b, _ in spans + recovered):
            continue
        indexes = [match.start(1), *range(match.start(2), match.end())]
        if not all(i in mapping for i in indexes):
            continue
        local = set(script_positions([chars[mapping[i]] for i in indexes])[1:])
        if local == {Script.SUB}:
            operator = "_"
        elif local == {Script.SUPER}:
            operator = "^"
        else:
            continue
        recovered.append(
            (match.start(), match.end(), f"{match[1]}{operator}{{{match[2]}}}")
        )
    return sorted(spans + recovered)


def _insert_inline(
    doc: DoclingDocument, item: TextItem, spans: list[tuple[int, int, str]]
) -> None:
    group = doc.add_inline_group(parent=item, content_layer=item.content_layer)
    cursor = 0
    for start, end, latex in [*spans, (len(item.text), len(item.text), "")]:
        if start > cursor:
            text = item.text[cursor:start]
            if cursor and text.lstrip()[:1] in {".", ",", ";", ":", ")", "]"}:
                text = text.lstrip()
            # A trailing backslash escapes the opening math delimiter in Markdown.
            if latex and (len(text) - len(text.rstrip("\\"))) % 2:
                text += " "
            doc.add_text(label=DocItemLabel.TEXT, text=text, parent=group)
        if latex:
            doc.add_formula(text=latex, parent=group)
        cursor = end
    item.text = ""
    for prov in item.prov:
        prov.charspan = (0, 0)


def _font_math_spans(
    text: str, words: list[PdfTextCell], *, list_start: bool
) -> list[tuple[int, int, str]]:
    spans = []
    if list_start and re.match(r"^[A-Za-z]\s", text):
        first = next(
            (word for word in words if word.text.strip() not in {"", "•", "·", "-"}),
            None,
        )
        if first and first.text == text[0] and parse_font_style(first.font_name).italic:
            spans.append((0, 1, text[0]))
    for match in re.finditer(r"\b([A-Za-z]+)\s*→\s*([A-Za-z]+)\b", text):
        if any(start < match.end() and end > match.start() for start, end, _ in spans):
            continue
        if any(
            a.text == match[1]
            and b.text == "→"
            and (
                (
                    i > 0
                    and words[i - 1].text.isalpha()
                    and parse_font_style(words[i - 1].font_name).weight >= 700
                )
                or (
                    i + 3 < len(words)
                    and words[i + 3].text.isalpha()
                    and parse_font_style(words[i + 3].font_name).weight >= 700
                )
            )
            for i, (a, b) in enumerate(pairwise(words))
        ):
            continue
        if any(
            (left.text, arrow.text, right.text) == (match[1], "→", match[2])
            and parse_font_style(left.font_name).weight >= 700
            and parse_font_style(right.font_name).weight >= 700
            for left, arrow, right in zip(words, words[1:], words[2:])
        ):
            spans.append(
                (
                    match.start(),
                    match.end(),
                    rf"\mathbf{{{match[1]}}}\to\mathbf{{{match[2]}}}",
                )
            )
    return spans


def restore_inline_math(
    page: Page, document: DoclingDocument, result: ConversionResult
) -> None:
    if page._backend is None or page.size is None:
        return
    parsed = page.parsed_page or page._backend.get_segmented_page()
    if parsed is None or not parsed.word_cells:
        return
    geometry = None
    cells = page._backend.get_visible_text_cells() or []
    for item in list(document.texts):
        if (
            len(item.prov) != 1
            or item.hyperlink
            or item.formatting
            or item.label
            not in {
                DocItemLabel.TEXT,
                DocItemLabel.LIST_ITEM,
                DocItemLabel.FOOTNOTE,
                DocItemLabel.CAPTION,
            }
        ):
            continue
        runs = _paragraph_runs(document, item)
        if not runs or any(
            run.hyperlink or run.formatting or (run.children and run is not item)
            for run in runs
        ):
            continue
        exposed = "".join(run.text for run in runs if not isinstance(run, FormulaItem))
        signals = len(_MATH_SIGNAL.findall(exposed))
        if not signals and not any(
            isinstance(run, FormulaItem)
            and (
                re.search(r"(?<!\^)[+\-](?:_|$)", run.text)
                or (
                    re.search(r"[=<>]|\\neq", run.text)
                    and re.search(r"\b[A-Z][a-z]\b", exposed)
                )
            )
            for run in runs
        ):
            continue
        if any("$" in run.text for run in runs) or runs[0].text.startswith("["):
            continue
        if geometry is None:
            geometry = _script_geometry(page, result)
            if geometry is None:
                break
        box = item.prov[0].bbox.to_top_left_origin(page.size.height)
        if item.children:
            native = _native_region_text(cells, box)
            if isinstance(item, ListItem):
                native = re.sub(r"^\s*(?:[\u2022\u00b7*-]|\d+[.)])\s+", "", native)
            projected = "".join(
                (_latex_text(run.text, native=native) or "")
                if isinstance(run, FormulaItem)
                else run.text
                for run in runs
            )
            if not _native_math_text(projected, native):
                continue
            existing = _matched_spans(native, runs)
            spans = _script_spans(
                item.model_copy(update={"text": native}), geometry, existing
            )
            if not spans or spans == existing:
                continue
            uncovered = len(_MATH_SIGNAL.findall(native)) - sum(
                len(_MATH_SIGNAL.findall(native, a, b)) for a, b, _ in spans
            )
            if uncovered > signals:
                continue
            document.delete_items(node_items=[item.children[0].resolve(document)])
        else:
            native, spans = _source_math(item, cells, box, geometry)
        if spans:
            _replace_text(item, native)
            _insert_inline(document, item, spans)
    for group in list(document.groups):
        if not isinstance(group, InlineGroup) or group.parent is None:
            continue
        host = group.parent.resolve(document)
        if not isinstance(host, TextItem) or len(host.prov) != 1:
            continue
        for index, ref in enumerate(list(group.children)):
            run = ref.resolve(document)
            if (
                not isinstance(run, TextItem)
                or run.label != DocItemLabel.TEXT
                or run.hyperlink
                or run.formatting
            ):
                continue
            list_start = index == 0 and isinstance(host, ListItem)
            if "→" not in run.text and not (
                list_start and re.match(r"^[A-Za-z]\s", run.text)
            ):
                continue
            bbox = host.prov[0].bbox.to_top_left_origin(page.size.height)
            words = [
                word
                for word in parsed.word_cells
                if isinstance(word, PdfTextCell)
                and word.rect.to_bounding_box()
                .to_top_left_origin(page.size.height)
                .intersection_over_self(bbox)
                >= 0.8
            ]
            for start, end, latex in reversed(
                _font_math_spans(run.text, words, list_start=list_start)
            ):
                if start:
                    formula = document.insert_formula(sibling=run, text=latex)
                    if end < len(run.text):
                        document.insert_text(
                            sibling=formula,
                            label=DocItemLabel.TEXT,
                            text=run.text[end:],
                        )
                    run.text = run.orig = run.text[:start]
                else:
                    document.insert_formula(sibling=run, text=latex, after=False)
                    run.text = run.orig = run.text[end:]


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


def _matches_paragraph(native: str, runs: list[TextItem]) -> bool:
    projected = "".join(
        (_latex_text(t.text) or "") if isinstance(t, FormulaItem) else t.text
        for t in runs
    )
    return _native_math_text(projected, native)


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
            native = re.sub(r"^\s*(?:[\u2022\u00b7*-]|\d+[.)])\s+", "", native)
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
        retry = _inline_runs(reply) if reply else []
        spans = _matched_spans(native, retry)
        if host.children:
            group = host.children[0].resolve(document)
            runs = _paragraph_runs(document, host)
            original = _matched_spans(native, runs)
            formulas = [run for run in runs if isinstance(run, FormulaItem)]
            valid = sum(
                not _malformed_math(run.text, _latex_text(run.text)) for run in formulas
            )
            additions = [
                (a, b, tex)
                for a, b, tex in spans
                if not any(start < b and end > a for start, end, _ in original)
            ]
            if len(original) < valid and not _matches_paragraph(native, retry):
                if not (
                    additions
                    and valid < len(formulas)
                    and _matches_paragraph(native, runs)
                ):
                    continue
            spans = sorted(original + additions)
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


def _paragraph_runs(doc: DoclingDocument, item: TextItem) -> list[TextItem]:
    if not item.children:
        return [item]
    if item.text or len(item.children) != 1:
        return []
    group = item.children[0].resolve(doc)
    if not isinstance(group, InlineGroup):
        return []
    runs = [ref.resolve(doc) for ref in group.children]
    return [run for run in runs if isinstance(run, TextItem)]


def _continues_paragraph(doc: DoclingDocument, left: TextItem, right: TextItem) -> bool:
    previous, current = left.prov[-1], right.prov[0]
    page = doc.pages[previous.page_no].size
    following = doc.pages[current.page_no].size
    a = previous.bbox.to_top_left_origin(page.height)
    b = current.bbox.to_top_left_origin(following.height)
    if abs(a.l / page.width - b.l / following.width) > 0.05 or a.width < page.width / 2:
        return False
    if left.label == DocItemLabel.FOOTNOTE:
        if (
            current.page_no != previous.page_no + 1
            or a.b < page.height * 0.75
            or b.t < following.height * 0.75
        ):
            return False
    elif previous.page_no == current.page_no:
        if isinstance(left, ListItem):
            return False
        if not -1 <= b.t - a.b <= 6 or abs(a.l - b.l) > 3:
            return False
    elif (
        current.page_no != previous.page_no + 1
        or a.b < page.height * 0.75
        or b.t > following.height * 0.2
    ):
        return False
    before, after = _paragraph_runs(doc, left), _paragraph_runs(doc, right)
    if not before or not after or isinstance(after[0], FormulaItem):
        return False
    end = before[-1].text.rstrip()
    start = after[0].text.lstrip()
    return bool(
        end
        and (
            start[:1].islower()
            or (
                left.label == DocItemLabel.TEXT
                and previous.page_no != current.page_no
                and re.match(r"[0-9]+\s+[a-z]", start)
            )
        )
        and (
            end[-1].isalnum() or end[-1] in ",)" or isinstance(before[-1], FormulaItem)
        )
    )


def join_doclang_paragraphs(doc: DoclingDocument) -> None:
    pending: dict[DocItemLabel, TextItem] = {}
    consumed = []
    for ref in list(doc.body.children):
        item = ref.resolve(doc)
        if isinstance(item, ListGroup) and item.children:
            last = item.children[-1].resolve(doc)
            if (
                isinstance(last, ListItem)
                and last.prov
                and not last.hyperlink
                and not last.formatting
            ):
                pending[DocItemLabel.TEXT] = last
                continue
        if isinstance(item, TextItem) and item.label in {
            DocItemLabel.PAGE_HEADER,
            DocItemLabel.PAGE_FOOTER,
        }:
            continue
        if (
            not isinstance(item, TextItem)
            or item.label not in {DocItemLabel.TEXT, DocItemLabel.FOOTNOTE}
            or len(item.prov) != 1
            or item.hyperlink
            or item.formatting
        ):
            pending.pop(DocItemLabel.TEXT, None)
            continue
        previous = pending.get(item.label)
        if previous is None or not _continues_paragraph(doc, previous, item):
            pending[item.label] = item
            continue
        if not previous.children and not item.children:
            append_text_fragment(previous, item.text, item.orig, item.prov[0])
        else:
            if not previous.children:
                _insert_inline(doc, previous, [])
            group = previous.children[0].resolve(doc)
            doc.add_text(label=DocItemLabel.TEXT, text=" " + item.text, parent=group)
            if item.children:
                source = item.children[0].resolve(doc)
                for child in source.children:
                    child.resolve(doc).parent = group.get_ref()
                    group.children.append(child)
                source.children.clear()
            previous.orig += " " + item.orig
            previous.prov.append(item.prov[0].model_copy(update={"charspan": (0, 0)}))
        consumed.append(item)
    if consumed:
        doc.delete_items(node_items=consumed)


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


def reconcile_doclang_page(  # noqa: C901
    diagrams: DiagramPage,
    document: DoclingDocument,
    model: VlmConvertModel,
) -> None:
    page, result = diagrams.page, diagrams.result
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
    geometry = None
    for group in document.groups:
        if not isinstance(group, InlineGroup) or group.parent is None:
            continue
        host = group.parent.resolve(document)
        if not isinstance(host, TextItem) or host.text or len(host.prov) != 1:
            continue
        bbox = host.prov[0].bbox.to_top_left_origin(page.size.height)
        native = _native_region_text(cells, bbox)
        _complete_case(group, document, cells, bbox)
        if native and "\ufffd" not in native:
            if re.search(r":\s*[^\W\d_]\s*\d+\s*[→↠]", native) or (
                "{" in native and "}" in native
            ):
                if geometry is None:
                    geometry = _script_geometry(page, result)
                if geometry is not None:
                    _restore_mapping_scripts(document, group, bbox, native, geometry)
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
        if item.label in _PROSE_LABELS and _trusted_glyph_text(item.text, native):
            _replace_text(item, native)
            if geometry is None:
                geometry = _script_geometry(page, result)
            if geometry is not None and (spans := _script_spans(item, geometry, [])):
                _insert_inline(document, item, spans)
            corrected += 1
        elif (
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
            item.label in _PROSE_LABELS
            and native != item.text
            and "\ufffd" not in native
            and not is_broken_text_layer(native)
        ):
            corrected += _reconcile_words([item], native) or 0
        elif (
            isinstance(item, FormulaItem)
            and native
            and _latex_text(item.text) != _math_text(native)
        ):
            diagram = diagrams.latex(bbox)
            if diagram:
                _replace_text(item, diagram)
                corrected += 1
                continue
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
