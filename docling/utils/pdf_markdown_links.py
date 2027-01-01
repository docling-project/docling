# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import ctypes
import logging
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from unicodedata import normalize

from latex2mathml.symbols_parser import convert_symbol

from docling.utils.locks import pypdfium2_lock
from docling.utils.pdf_char_geometry import (
    PdfPageChars,
    open_pdf,
    pypdfium2_available,
    read_page_chars,
)

if TYPE_CHECKING:
    import pypdfium2 as pdfium

_MAX_URI_BYTES = 4096
_MAX_PAGE_ANNOTATIONS = 256
_MAX_DOCUMENT_ANNOTATIONS = 4096
_MAX_PAGE_CHARS = 65536
_MAX_DOCUMENT_CHARS = 1_048_576
_MAX_ROW_CHARS = 1024
_MAX_LABEL_LENGTH = 32
_MAX_CONTEXT_HITS = 128
_CONTEXT_LENGTH = 8
_TARGET_PREFIX_LENGTH = 12
_log = logging.getLogger(__name__)
_HIDDEN_ANNOTATION_FLAGS = 1 | 2 | 32
_ITALIC_FONT_FLAG = 1 << 6
_REFERENCE = re.compile(r"^(?:[-*+] )?\[([0-9]+)\][ \t]+(.+)$", re.MULTILINE)
_NOTE = re.compile(r"^([0-9]+)[.)]?[ \t]+(.+)$", re.MULTILINE)
_SECTION_LABEL = r"(Appendix [A-Z]|[0-9]+\.[0-9.]*[0-9])"
_SECTION = re.compile(rf"^#{{1,6}}[ \t]+{_SECTION_LABEL}\.?[ \t]+(.+)$", re.MULTILINE)
_CITATION = re.compile(r"(?<![\w\[\\])\[([0-9]+(?:\s*,\s*[0-9]+)*)\](?![\[(])")
_MARKDOWN_LINK_OR_MATH = re.compile(r"\[[^\]\n]*\]\([^\n)]*\)|\$[^$\n]*\$|`[^`\n]*`")


@dataclass(frozen=True)
class _PdfLink:
    rect: tuple[float, float, float, float]
    target_page: int
    target_x: float
    target_y: float


_MarkerKind = Literal["citation", "note", "section"]


@dataclass(frozen=True)
class _MarkerEvidence:
    label: str
    target_page: int
    kind: _MarkerKind
    target_prefix: str
    before: str
    after: str
    italics: tuple[str, ...] = ()
    native: str = ""
    urls: tuple[str, ...] = ()

    @property
    def context(self) -> str:
        return self.before + _project(self.label)[0] + self.after


def _page_links(
    pdf: "pdfium.PdfDocument", page_index: int, remaining: int
) -> tuple[list[_PdfLink], int] | None:
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    links: list[_PdfLink] = []
    with pypdfium2_lock:
        page = pdf[page_index]
        try:
            count = raw.FPDFPage_GetAnnotCount(page)
            if count > _MAX_PAGE_ANNOTATIONS or count > remaining:
                scope, limit = (
                    ("page", _MAX_PAGE_ANNOTATIONS)
                    if count > _MAX_PAGE_ANNOTATIONS
                    else ("document", _MAX_DOCUMENT_ANNOTATIONS)
                )
                _log.info(
                    "Skipping PDF link restoration: %s annotation limit (%d) exceeded on page %d",
                    scope,
                    limit,
                    page_index + 1,
                )
                return None
            if count < 0:
                return None
            if not count or page.get_rotation():
                return links, count
            position = ctypes.c_int()
            link = raw.FPDF_LINK()
            while raw.FPDFLink_Enumerate(
                page, ctypes.byref(position), ctypes.byref(link)
            ):
                annotation = raw.FPDFLink_GetAnnot(page, link)
                if not annotation:
                    continue
                try:
                    flags = raw.FPDFAnnot_GetFlags(annotation)
                finally:
                    raw.FPDFPage_CloseAnnot(annotation)
                if flags & _HIDDEN_ANNOTATION_FLAGS:
                    continue
                destination = raw.FPDFLink_GetDest(pdf, link)
                if not destination:
                    action = raw.FPDFLink_GetAction(link)
                    if (
                        not action
                        or raw.FPDFAction_GetType(action) != raw.PDFACTION_GOTO
                    ):
                        continue
                    destination = raw.FPDFAction_GetDest(pdf, action)
                if not destination:
                    continue
                dest = pdfium.PdfDest(destination, pdf)
                target_page = dest.get_index()
                mode, coordinates = dest.get_view()
                if (
                    target_page is None
                    or mode != raw.PDFDEST_VIEW_XYZ
                    or len(coordinates) < 2
                ):
                    continue
                rect = raw.FS_RECTF()
                if raw.FPDFLink_GetAnnotRect(link, rect):
                    links.append(
                        _PdfLink(
                            (rect.left, rect.bottom, rect.right, rect.top),
                            target_page,
                            coordinates[0],
                            coordinates[1],
                        )
                    )
        finally:
            page.close()
    return links, count


def _project(text: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    offsets: list[int] = []
    for index, char in enumerate(text):
        for normalized in normalize("NFKC", char).casefold():
            if normalized.isalnum():
                chars.append(normalized)
                offsets.append(index)
    return "".join(chars), offsets


def _unique_occurrence(text: str, context: str) -> int | None:
    index = text.find(context)
    return index if index >= 0 and text.find(context, index + 1) < 0 else None


class _PageIndex:
    def __init__(self, page: PdfPageChars) -> None:
        self.chars = page.chars
        self.centers = sorted(
            ((char.top + char.bottom) / 2, i)
            for i, char in enumerate(page.chars)
            if char.text.strip()
        )
        self.baselines = sorted(
            (char.baseline, i) for i, char in enumerate(page.chars) if char.horizontal
        )

    def select(self, rect: tuple[float, float, float, float]) -> list[int]:
        left, bottom, right, top = rect
        return sorted(
            i
            for _, i in _rows(self.centers, bottom, top)
            if left <= (self.chars[i].left + self.chars[i].right) / 2 <= right
        )


def _rows(
    points: list[tuple[float, int]], bottom: float, top: float
) -> list[tuple[float, int]]:
    start = bisect_left(points, (bottom, -1))
    stop = bisect_right(points, (top, _MAX_PAGE_CHARS))
    if stop - start > _MAX_ROW_CHARS:
        return []
    return points[start:stop]


class _Contexts:
    def __init__(self, text: str, queries: set[str]) -> None:
        # Index complete matches, even when many markers share a prefix.
        self.positions: dict[str, list[int]] = {q: [] for q in queries}
        lengths: dict[str, set[int]] = defaultdict(set)
        for query in queries:
            lengths[query[:_CONTEXT_LENGTH]].add(len(query))
        for i in range(len(text) - _CONTEXT_LENGTH + 1):
            for size in lengths.get(text[i : i + _CONTEXT_LENGTH], ()):
                if i + size > len(text):
                    continue
                hits = self.positions.get(text[i : i + size])
                if hits is not None and len(hits) <= _MAX_CONTEXT_HITS:
                    hits.append(i)

    def unique(self, value: str) -> int | None:
        hits = self.positions[value]
        return hits[0] if len(hits) == 1 else None


def _target_evidence(
    page: _PageIndex, link: _PdfLink, label: str
) -> tuple[_MarkerKind, str] | None:
    matches: set[tuple[_MarkerKind, str]] = set()
    chars = page.chars
    for _, index in _rows(page.baselines, link.target_y - 22, link.target_y):
        char = chars[index]
        if abs(char.left - link.target_x) > 8:
            continue
        text = "".join(item.text for item in chars[index : index + 80])
        kind: _MarkerKind
        if not label.isdecimal():
            if not text.startswith((f"{label}. ", f"{label} ")):
                continue
            kind, prefix = "section", text[len(label) :].splitlines()[0]
        elif text.startswith(f"[{label}]"):
            kind, prefix = "citation", text[len(label) + 2 :]
        elif text.startswith(label) and not text[len(label) : len(label) + 1].isdigit():
            body = next(
                (c for c in chars[index + len(label) : index + 80] if c.text.strip()),
                None,
            )
            if body is None or char.size >= 0.9 * body.size:
                continue
            kind, prefix = "note", text[len(label) :]
        else:
            continue
        projected = _project(prefix)[0][:_TARGET_PREFIX_LENGTH]
        if len(projected) == _TARGET_PREFIX_LENGTH:
            matches.add((kind, projected))
    return next(iter(matches)) if len(matches) == 1 else None


def _reference_details(
    pdf: "pdfium.PdfDocument", index: int
) -> dict[tuple[str, str], tuple[tuple[str, ...], str, tuple[str, ...]]]:
    import pypdfium2.raw as raw

    chars: list[str] = []
    styled: list[str] = []
    urls: list[tuple[int, str]] = []
    with (
        pypdfium2_lock,
        closing(pdf[index]) as page,
        closing(page.get_textpage()) as text,
    ):
        for position in range(text.count_chars()):
            code = raw.FPDFText_GetUnicode(text, position)
            char = chr(code) if 0 < code <= 0x10FFFF else "\ufffd"
            flags = ctypes.c_int()
            raw.FPDFText_GetFontInfo(text, position, None, 0, ctypes.byref(flags))
            chars.append(char)
            styled.append(
                char if char.isspace() or flags.value & _ITALIC_FONT_FLAG else "|"
            )

        position = ctypes.c_int()
        link = raw.FPDF_LINK()
        while raw.FPDFLink_Enumerate(page, ctypes.byref(position), ctypes.byref(link)):
            action = raw.FPDFLink_GetAction(link)
            if not action or raw.FPDFAction_GetType(action) != raw.PDFACTION_URI:
                continue
            annotation = raw.FPDFLink_GetAnnot(page, link)
            if not annotation:
                continue
            try:
                flags = raw.FPDFAnnot_GetFlags(annotation)
            finally:
                raw.FPDFPage_CloseAnnot(annotation)
            if flags & _HIDDEN_ANNOTATION_FLAGS:
                continue
            length = raw.FPDFAction_GetURIPath(pdf, action, None, 0)
            if not 1 < length <= _MAX_URI_BYTES + 1:
                continue
            rect = raw.FS_RECTF()
            if not raw.FPDFLink_GetAnnotRect(link, rect):
                continue
            at = raw.FPDFText_GetCharIndexAtPos(
                text, (rect.left + rect.right) / 2, (rect.bottom + rect.top) / 2, 2, 2
            )
            if at < 0:
                continue
            buffer = ctypes.create_string_buffer(length)
            raw.FPDFAction_GetURIPath(pdf, action, buffer, length)
            url = buffer.value.decode("utf-8", errors="replace")
            if re.fullmatch(r"https?://[^\s<>\[\]()]+", url):
                urls.append((at, url))

    native = "".join(chars)
    entries = list(_REFERENCE.finditer(native))
    starts = [entry.start(2) for entry in entries]
    entry_urls: dict[int, set[str]] = defaultdict(set)
    for at, url in urls:
        entry_urls[bisect_right(starts, at) - 1].add(url)
    details = {}
    for i, entry in enumerate(entries):
        end = entries[i + 1].start() if i + 1 < len(entries) else len(chars)
        runs = "".join(styled[entry.start(2) : end]).split("|")
        key = entry[1], _project(entry[2])[0][:_TARGET_PREFIX_LENGTH]
        body = native[entry.start(2) : end]
        # PDFium may expose discretionary hyphens as control characters.
        url_text = (
            body.replace("\x02", " ").replace("\ufffe", " ").replace("\u00ad", " ")
        )
        details[key] = (
            tuple(run.strip() for run in runs if run.strip()),
            body,
            tuple(sorted(url for url in entry_urls[i] if _url_span(url_text, url))),
        )
    return details


class _CharacterLimitExceeded(Exception):
    pass


def _read_evidence(pdf_path: Path) -> set[_MarkerEvidence]:
    evidence: set[_MarkerEvidence] = set()
    remaining_chars = _MAX_DOCUMENT_CHARS
    page_sizes: dict[int, int] = {}

    def charge_read(index: int) -> None:
        nonlocal remaining_chars
        remaining_chars -= page_sizes[index]
        if remaining_chars < 0:
            raise _CharacterLimitExceeded

    with open_pdf(pdf_path) as pdf:

        @lru_cache(maxsize=16)
        def page_chars(index: int) -> _PageIndex | None:
            with (
                pypdfium2_lock,
                closing(pdf[index]) as page,
                closing(page.get_textpage()) as text,
            ):
                count = text.count_chars()
                if page.get_rotation() or not 0 < count <= _MAX_PAGE_CHARS:
                    return None
                page_sizes[index] = count
            charge_read(index)
            return _PageIndex(read_page_chars(pdf, index))

        @lru_cache(maxsize=16)
        def page_references(
            index: int,
        ) -> dict[tuple[str, str], tuple[tuple[str, ...], str, tuple[str, ...]]]:
            charge_read(index)
            return _reference_details(pdf, index)

        with pypdfium2_lock:
            page_count = len(pdf)
        by_page = {}
        remaining = _MAX_DOCUMENT_ANNOTATIONS
        for page_index in range(page_count):
            result = _page_links(pdf, page_index, remaining)
            if result is None:
                # Partial evidence could turn an ambiguous citation into a unique one.
                return set()
            links, count = result
            remaining -= count
            if links:
                by_page[page_index] = links
        for page_index, links in by_page.items():
            source = page_chars(page_index)
            if source is None:
                continue
            native = "".join(char.text for char in source.chars)
            projected, offsets = _project(native)
            markers: set[_MarkerEvidence] = set()
            for link in links:
                selected = source.select(link.rect)
                if not selected or selected[-1] - selected[0] >= _MAX_LABEL_LENGTH:
                    continue
                label = native[selected[0] : selected[-1] + 1]
                if ".." in label or not (
                    (label.isascii() and label.isdecimal())
                    or re.fullmatch(_SECTION_LABEL, label)
                ):
                    continue
                if not 0 <= link.target_page < page_count:
                    continue
                target = page_chars(link.target_page)
                if (
                    target is None
                    or (matched := _target_evidence(target, link, label)) is None
                ):
                    continue
                kind, prefix = matched
                start = bisect_left(offsets, selected[0])
                stop = bisect_right(offsets, selected[-1])
                following = native[selected[-1] + 1 : selected[-1] + 81]
                # A paragraph-final reference can precede a relocated footnote.
                if kind == "section" and re.match(r"[.!?][ \t]*[\r\n]", following):
                    before = projected[max(0, start - 2 * _CONTEXT_LENGTH) : start]
                    after = ""
                else:
                    before = projected[max(0, start - _CONTEXT_LENGTH) : start]
                    after = projected[stop : stop + _CONTEXT_LENGTH]
                if len(before) + len(after) < _CONTEXT_LENGTH:
                    continue
                italics, native_body, urls = (
                    page_references(link.target_page).get((label, prefix), ((), "", ()))
                    if kind == "citation"
                    else ((), "", ())
                )
                markers.add(
                    _MarkerEvidence(
                        label,
                        link.target_page + 1,
                        kind,
                        prefix,
                        before,
                        after,
                        italics,
                        native_body,
                        urls,
                    )
                )
            if markers:
                contexts = _Contexts(projected, {m.context for m in markers})
                evidence.update(
                    m for m in markers if contexts.unique(m.context) is not None
                )
    return evidence


def _math_symbols(match: re.Match[str]) -> str:
    def symbol(command: re.Match[str]) -> str:
        code = convert_symbol(command[0])
        if code:
            value = chr(int(code, 16))
        elif command[0] in {r"\text", r"\mathcal", r"\mathrm", r"\mathbf"}:
            value = ""
        else:
            return command[0]
        return value.ljust(len(command[0]))

    return re.sub(r"\\[A-Za-z]+", symbol, match[0])


def _markdown_projection(markdown: str) -> tuple[str, list[int]]:
    parts: list[str] = []
    offsets: list[int] = []
    start = 0
    for line in markdown.splitlines(keepends=True):
        # Embedded images contain arbitrary alphanumeric data and are not prose.
        if "data:image/" not in line:
            text, indices = _project(re.sub(r"\$[^$\n]+\$", _math_symbols, line))
            parts.append(text)
            offsets.extend(start + index for index in indices)
        start += len(line)
    return "".join(parts), offsets


def _emphasize_titles(body: str, titles: tuple[str, ...]) -> str:
    if not titles or re.search(r"[*_`$<>\[\]\\]", body):
        return body
    projected, offsets = _project(body)
    spans = []
    for title in titles:
        text = _project(title)[0]
        if len(text) < _CONTEXT_LENGTH:
            continue
        index = _unique_occurrence(projected, text)
        if index is None:
            continue
        start, end = offsets[index], offsets[index + len(text) - 1] + 1
        suffix = re.search(r"[^\w\s]+$", title)
        if suffix and body.startswith(suffix[0], end):
            end += len(suffix[0])
        if body[max(0, start - 1) : start].isalnum() or body[end : end + 1].isalnum():
            continue
        spans.append((start, end))

    parts = []
    cursor = 0
    for start, end in sorted(spans):
        if start < cursor:
            return body
        parts.extend((body[cursor:start], "*", body[start:end], "*"))
        cursor = end
    return "".join([*parts, body[cursor:]])


def _url_span(body: str, url: str) -> tuple[int, int] | None:
    authority = re.match(r"https?://[^/?#]+", url)
    if authority is None:
        return None
    matches = []
    for scheme in re.finditer(r"(?<!\w)https?://", body):
        if not url.startswith(scheme[0]):
            continue
        position = end = scheme.end()
        missing_hyphen = False
        for index in range(len(scheme[0]), len(url)):
            while position < len(body) and body[position].isspace():
                position += 1
            if position < len(body) and body[position] == url[index]:
                position += 1
                end = position
            elif index >= authority.end() and url[index] == "-":
                missing_hyphen = True
            else:
                break
        else:
            if not re.match(r"(?:$|\s|[.,;!?)](?=\s|$))", body[end:]):
                continue
            if missing_hyphen and not any(
                char.isspace() for char in body[scheme.start() : end]
            ):
                continue
            matches.append((scheme.start(), end))

    return matches[0] if len(matches) == 1 else None


def _format_reference(
    body: str, titles: tuple[str, ...], native: str, urls: tuple[str, ...]
) -> str:
    if re.search(r"[*_`$<>\[\]\\]", body):
        return body
    matches = [
        (*span, url) for url in urls if (span := _url_span(body, url)) is not None
    ]
    for left, right, url in sorted(matches, reverse=True):
        if (
            any(char.isspace() for char in body[left:right])
            and sum(start < right and end > left for start, end, _ in matches) == 1
        ):
            body = body[:left] + url + body[right:]

    url_start = re.search(r"https?://", body)
    end = url_start.start() if url_start else len(body)
    prose, suffix = body[:end], body[end:]
    for match in re.finditer(r"(?<![\w.])(\d+)([\u2013-])(\d+)(?![\w.])", native):
        separated = f"{match[1]} {match[3]}"
        candidates = list(re.finditer(rf"(?<![\w.]){separated}(?![\w.])", prose))
        if len(candidates) == 1:
            candidate = candidates[0]
            prose = prose[: candidate.start()] + match[0] + prose[candidate.end() :]

    for match in re.finditer(r"(\d+)[ \t\r\n]*\((\d+)\):", native):
        spaced = f"{match[1]} ({match[2]}):"
        candidates = list(re.finditer(rf"(?<!\d){re.escape(spaced)}", prose))
        if len(candidates) == 1:
            candidate = candidates[0]
            prose = (
                prose[: candidate.start()]
                + f"{match[1]}({match[2]}):"
                + prose[candidate.end() :]
            )

    if native:
        prose = re.sub(r"(?<=\w)[ \t]+(?=[.,;:](?:\s|$))", "", prose)
    body = prose + suffix
    return _emphasize_titles(body, titles)


def _align_references(markdown: str, evidence: set[_MarkerEvidence]) -> str:
    prefixes: dict[
        tuple[str, str], set[tuple[tuple[str, ...], str, tuple[str, ...]]]
    ] = defaultdict(set)
    for marker in evidence:
        if marker.kind == "citation":
            prefixes[marker.label, marker.target_prefix].add(
                (marker.italics, marker.native, marker.urls)
            )
    if not prefixes:
        return markdown
    entries = list(_REFERENCE.finditer(markdown))
    counts = Counter(entry[1] for entry in entries)

    def reference_details(
        match: re.Match[str],
    ) -> tuple[tuple[str, ...], str, tuple[str, ...]] | None:
        key = match[1], _project(match[2])[0][:_TARGET_PREFIX_LENGTH]
        details = prefixes.get(key)
        if counts[match[1]] == 1 and details and len(details) == 1:
            return next(iter(details))
        return None

    def format_entry(match: re.Match[str]) -> str:
        details = reference_details(match)
        if details is None:
            return match[0]
        body = _format_reference(match[2], *details)
        return match[0][: match.start(2) - match.start()] + body

    edits = []
    start = 0
    for i, entry in enumerate(entries):
        if i + 1 < len(entries):
            following = entries[i + 1]
            if (
                not markdown[entry.end() : following.start()].strip()
                and len(entry[1]) < 10
                and len(following[1]) < 10
                and int(following[1]) == int(entry[1]) + 1
            ):
                continue
        block = entries[start : i + 1]
        start = i + 1
        if any(not m[0].startswith("[") for m in block) and (
            sum(reference_details(m) is not None for m in block) >= 2
        ):
            edits.append(
                (
                    block[0].start(),
                    entry.end(),
                    "\n".join("- " + format_entry(m)[m[0].index("[") :] for m in block),
                )
            )
        else:
            for match in block:
                formatted = format_entry(match)
                if formatted != match[0]:
                    edits.append((match.start(), match.end(), formatted))

    parts = []
    cursor = 0
    for left, right, replacement in edits:
        parts.extend((markdown[cursor:left], replacement))
        cursor = right
    return "".join([*parts, markdown[cursor:]])


def _marker_position(
    markdown: str, contexts: _Contexts, offsets: list[int], marker: _MarkerEvidence
) -> tuple[int, str] | None:
    left = marker.before + _project(marker.label)[0]
    index = contexts.unique(marker.context)
    if index is not None:
        offset = offsets[index + len(marker.before)]
        end = offset + len(marker.label)
        if marker.kind == "section" and (
            markdown[max(0, offset - 1) : offset].isalnum()
            or markdown[max(0, offset - 1) : offset] == "."
            or markdown[end : end + 1].isalnum()
            or re.match(r"\.\d", markdown[end : end + 2])
        ):
            return None
        if (
            markdown.startswith(marker.label, offset)
            and not markdown[max(0, offset - 1) : offset].isdigit()
            and not markdown[end : end + 1].isdigit()
        ):
            return offset, marker.label
        return None
    if marker.kind != "note" or len(marker.before) != _CONTEXT_LENGTH:
        return None
    # Text inside a subsequent figure can be absent from the export.
    trailing = []
    occurrences = contexts.positions[left]
    if len(occurrences) > _MAX_CONTEXT_HITS:
        return None
    for occurrence in occurrences:
        offset = offsets[occurrence + len(marker.before)]
        end = offset + len(marker.label)
        if (
            offset
            and markdown[offset - 1].isspace()
            and markdown.startswith(marker.label, offset)
            and re.match(r"(?:[ \t]+[0-9]+)*[ \t]*\n", markdown[end : end + 32])
        ):
            trailing.append(offset)
    if len(trailing) == 1:
        return trailing[0], marker.label
    if trailing or len(marker.after) != _CONTEXT_LENGTH or occurrences:
        return None
    gap = contexts.unique(marker.before + marker.after)
    if gap is None:
        return None
    right = gap + len(marker.before)
    start, stop = offsets[right - 1], offsets[right]
    if stop - start > 32 or "\n" in markdown[start:stop]:
        return None
    punctuation = re.search(r"[.!?:;](?=\s)", markdown[start:stop])
    if punctuation:
        return start + punctuation.end(), ""
    return None


def _apply_evidence(markdown: str, evidence: set[_MarkerEvidence]) -> str:
    if not evidence:
        return markdown
    markdown = _align_references(markdown, evidence)
    targets: dict[tuple[_MarkerKind, str], list[tuple[int, str]]] = defaultdict(list)
    for kind, pattern in (
        ("citation", _REFERENCE),
        ("note", _NOTE),
        ("section", _SECTION),
    ):
        for match in pattern.finditer(markdown):
            targets[kind, match[1]].append(
                (match.start(), _markdown_projection(match[2])[0])
            )
    citation_offsets = {
        (match.start(1) + number.start(), number.group())
        for match in _CITATION.finditer(markdown)
        for number in re.finditer(r"[0-9]+", match[1])
    }
    projected, offsets = _markdown_projection(markdown)
    queries = {m.context for m in evidence}
    for marker in evidence:
        if marker.kind == "note" and len(marker.before) == _CONTEXT_LENGTH:
            queries.add(marker.before + _project(marker.label)[0])
            queries.add(marker.before + marker.after)
    contexts = _Contexts(projected, queries)
    candidates: dict[int, set[tuple[int, str, str]]] = defaultdict(set)
    existing_anchors = set(re.findall(r'id="([^"]+)"', markdown))
    existing_anchors.update(re.findall(r"\[\^([^\]\s]+)\]", markdown))

    for marker in evidence:
        matching = [
            offset
            for offset, text in targets[marker.kind, marker.label]
            if text.startswith(marker.target_prefix)
        ]
        if len(matching) != 1:
            continue
        located = _marker_position(markdown, contexts, offsets, marker)
        if located is None:
            continue
        offset, label = located
        if ((offset, label) in citation_offsets) != (marker.kind == "citation"):
            continue
        line_start = markdown.rfind("\n", 0, offset) + 1
        line_end = markdown.find("\n", offset)
        line = markdown[line_start : line_end if line_end >= 0 else len(markdown)]
        if any(
            match.start() <= offset - line_start < match.end()
            for match in _MARKDOWN_LINK_OR_MATH.finditer(line)
        ):
            continue
        if marker.kind == "section":
            if _SECTION.match(line):
                continue
            anchor = "section-" + label.lower().replace(" ", "-")
        elif marker.kind == "citation":
            anchor = f"ref-{marker.label}"
        else:
            anchor = f"note-{marker.target_page}-{marker.label}"
        candidates[offset].add((matching[0], anchor, label))

    anchor_targets: dict[str, set[int]] = defaultdict(set)
    target_anchors: dict[int, set[str]] = defaultdict(set)
    for matches in candidates.values():
        if len(matches) == 1:
            target, anchor, _ = next(iter(matches))
            anchor_targets[anchor].add(target)
            target_anchors[target].add(anchor)

    edits: dict[int, tuple[int, str]] = {}
    for offset, matches in candidates.items():
        if len(matches) != 1:
            continue
        target, anchor, label = next(iter(matches))
        if (
            len(anchor_targets[anchor]) != 1
            or len(target_anchors[target]) != 1
            or anchor in existing_anchors
        ):
            continue
        if anchor.startswith("note-"):
            note = _NOTE.match(markdown, target)
            if note is None:
                continue
            edits[offset] = (len(label), f"[^{anchor}]")
            edits[target] = (note.start(2) - target, f"[^{anchor}]: ")
        else:
            edits[offset] = (len(label), f"[{label}](#{anchor})")
            if anchor.startswith("ref-") and markdown[target : target + 2] in {
                "- ",
                "* ",
                "+ ",
            }:
                bullet = markdown[target : target + 2]
                edits[target] = (2, f'{bullet}<a id="{anchor}"></a>')
            else:
                edits[target] = (0, f'<a id="{anchor}"></a>\n')

    parts = []
    start = 0
    for offset, (length, replacement) in sorted(edits.items()):
        parts.extend((markdown[start:offset], replacement))
        start = offset + length
    parts.append(markdown[start:])
    return "".join(parts)


def restore_pdf_markdown_links(pdf_path: Path, markdown: str) -> str:
    if not pypdfium2_available():
        return markdown
    from pypdfium2._helpers.misc import PdfiumError

    try:
        return _apply_evidence(markdown, _read_evidence(pdf_path))
    except _CharacterLimitExceeded:
        _log.info(
            "Skipping PDF link restoration: document character limit (%d) exceeded",
            _MAX_DOCUMENT_CHARS,
        )
        return markdown
    except (OSError, PdfiumError) as exc:
        _log.debug("PDF link evidence unavailable: %s", exc)
        return markdown
