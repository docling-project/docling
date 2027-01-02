# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import html
import logging
import re
import warnings
from copy import deepcopy
from enum import Enum
from html import unescape
from html.entities import html5
from io import BytesIO
from pathlib import Path
from typing import Literal, cast

import yaml
from docling_core.types.doc import (
    CodeItem,
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
    Formatting,
    GroupLabel,
    ImageRef,
    ListItem,
    NodeItem,
    RefItem,
    RichTableCell,
    TableCell,
    TableData,
    TableItem,
    TextItem,
)
from pydantic import AnyUrl, BaseModel, Field
from typing_extensions import Annotated, override

from docling.backend.abstract_backend import (
    DeclarativeDocumentBackend,
)
from docling.backend.utils.hyperlink import parse_hyperlink
from docling.backend.utils.image_resource_loader import ImageResourceLoader
from docling.backend.utils.markdown_html import (
    MarkdownHTMLDocumentBackend,
    serialize_markdown_for_html,
)
from docling.datamodel.backend_options import (
    HTMLBackendOptions,
    MarkdownBackendOptions,
)
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.exceptions import DocumentLoadError
from docling.utils.code_language import detect_code_language
from docling.utils.text_decoding import decode_text

_MARKO_AVAILABLE: bool = False
_MARKO_IMPORT_ERROR: ImportError | None = None
try:  # pragma: no cover - import-time guard
    import marko
    import marko.element
    import marko.ext.gfm as _gfm
    import marko.inline
    from marko import Markdown
    from marko.ext.gfm import elements as _gfm_el
    from marko.helpers import MarkoExtension

    class _GfmParagraph(_gfm_el.Paragraph):
        @classmethod
        def break_paragraph(
            cls, source: marko.source.Source, lazy: bool = False
        ) -> bool:
            if super().break_paragraph(source, lazy):
                return True
            if "Table" in source.parser.block_elements:
                # Paragraph.parse consumes the line through source.match, so the
                # probe must restore it or a lazy continuation line never advances.
                prev_match = source.match
                matched = source.parser.block_elements["Table"].match(source)
                source.match = prev_match
                if matched:
                    source.reset()
                    return True
            return False

    class _GfmStrikethrough(marko.inline.InlineElement):
        """GFM double-tilde strikethrough element matching ``~~text~~``."""

        pattern = re.compile(r"(?<!~)~~([^~]+)~~(?!~)")
        priority = 5
        parse_children = True
        parse_group = 1

    _GFM_EXTENSION = MarkoExtension(
        elements=[
            _GfmParagraph,
            _GfmStrikethrough,
            _gfm_el.Url,
            _gfm_el.Table,
            _gfm_el.TableRow,
            _gfm_el.TableCell,
        ],
        renderer_mixins=_gfm.GFM.renderer_mixins,
    )

    _MARKO_AVAILABLE = True
except ImportError as e:  # pragma: no cover - import-time guard
    _MARKO_IMPORT_ERROR = e

_log = logging.getLogger(__name__)

_INSTALL_HINT = (
    "The 'marko' package is required to process Markdown files. "
    "Install it with `pip install 'docling-slim[format-markdown]'`."
)

_MARKER_BODY = "DOCLING_DOC_MD_HTML_EXPORT"
_START_MARKER = f"#_#_{_MARKER_BODY}_START_#_#"
_STOP_MARKER = f"#_#_{_MARKER_BODY}_STOP_#_#"


class _PendingCreationType(str, Enum):
    """CoordOrigin."""

    HEADING = "heading"
    LIST_ITEM = "list_item"


class _HeadingCreationPayload(BaseModel):
    kind: Literal["heading"] = "heading"
    level: int


class _ListItemCreationPayload(BaseModel):
    kind: Literal["list_item"] = "list_item"
    enumerated: bool
    marker: str = ""


_CreationPayload = Annotated[
    _HeadingCreationPayload | _ListItemCreationPayload,
    Field(discriminator="kind"),
]


def _is_inline_html_break(element: marko.element.Element) -> bool:
    """Recognize an opening HTML br tag already parsed and validated by Marko."""
    return (
        isinstance(element, marko.inline.InlineHTML)
        and re.match(r"<br(?=[\s/>])", element.children, re.IGNORECASE) is not None
    )


def _only_plain_line_breaks(children: list) -> bool:
    """Return True when children consist solely of RawText/Literal runs separated
    by LineBreak nodes or inline HTML br tags, with at least one break present.

    Such content is fully handled by the pending-line-break merge paths and does
    not need an inline_group wrapper.

    Args:
        children: Inline child nodes of a marko Paragraph, Heading, or ListItem
            paragraph to inspect.

    Returns:
        True if all children are plain-text runs joined only by line breaks,
        False otherwise.
    """
    if not _MARKO_AVAILABLE:
        return False
    has_break = any(
        isinstance(c, marko.inline.LineBreak) or _is_inline_html_break(c)
        for c in children
    )
    return has_break and all(
        isinstance(c, (marko.inline.RawText, marko.inline.Literal))
        or isinstance(c, marko.inline.LineBreak)
        or _is_inline_html_break(c)
        for c in children
    )


# As in Pandoc, an opening `---` followed by a blank line is a thematic break,
# not frontmatter.
_FRONTMATTER_PATTERN = re.compile(
    r"\A---[ \t]*\r?\n(?![ \t]*\r?\n)(.*?)^(?:---|\.\.\.)[ \t]*(?:\r?\n|\Z)",
    re.DOTALL | re.MULTILINE,
)


_CHAR_REFERENCE_PATTERN = re.compile(
    r"&(?:#[0-9]{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z][A-Za-z0-9]*);"
)

_BLOCKQUOTE_PREFIX_RE = re.compile(r"^(?:[ \t]*>[ \t]?)+")
_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_AUTOLINK_RE = re.compile(
    r"<(?:[A-Za-z][A-Za-z0-9+.-]{1,31}:[^<>\s]*|[^<>\s@]+@[^<>\s@]+)>"
)


def _strip_blockquote_prefix(line: str) -> str:
    return _BLOCKQUOTE_PREFIX_RE.sub("", line, count=1)


def _match_opening_fence(line: str) -> tuple[str, int] | None:
    content = _strip_blockquote_prefix(line)
    match = _FENCE_OPEN_RE.match(content)
    if match is None:
        return None
    fence_seq, info = match.group(1), match.group(2)
    if fence_seq[0] == "`" and "`" in info:
        return None
    return fence_seq[0], len(fence_seq)


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    content = _strip_blockquote_prefix(line)
    stripped = content.lstrip(" ")
    if len(content) - len(stripped) > 3:
        return False
    count = len(stripped) - len(stripped.lstrip(fence_char))
    return count >= fence_len and stripped[count:].strip() == ""


def _skip_optional_markdown_title(text: str, pos: int) -> int:
    n = len(text)
    ws = pos
    saw_newline = False
    while ws < n and text[ws] in " \t\r\n":
        if text[ws] == "\n":
            if saw_newline:
                return pos
            saw_newline = True
        ws += 1
    if ws >= n or text[ws] not in ('"', "'", "("):
        return pos
    close_ch = ")" if text[ws] == "(" else text[ws]
    i = ws + 1
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == close_ch:
            return i + 1
        if ch == "\n" and i + 1 < n and text[i + 1] == "\n":
            return pos
        i += 1
    return pos


def _skip_ws_up_to_one_newline(text: str, pos: int) -> int:
    n = len(text)
    saw_newline = False
    while pos < n and text[pos] in " \t\r\n":
        if text[pos] == "\n":
            if saw_newline:
                break
            saw_newline = True
        pos += 1
    return pos


def _match_link_destination_end(
    text: str, pos: int, *, require_close_paren: bool
) -> int | None:
    n = len(text)
    dest_start = _skip_ws_up_to_one_newline(text, pos)
    if dest_start >= n:
        return None
    if text[dest_start] == "<":
        i = dest_start + 1
        while i < n and text[i] not in "<>\n\r":
            i += 1
        if i >= n or text[i] != ">" or i == dest_start + 1:
            return None
        dest_end = i + 1
    else:
        i = dest_start
        depth = 0
        while i < n:
            ch = text[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                if depth == 0:
                    break
                depth -= 1
            elif ch == " " or ch in "\t\r\n" or ord(ch) < 0x20:
                break
            i += 1
        if i == dest_start:
            return None
        dest_end = i

    end = _skip_optional_markdown_title(text, dest_end)
    if require_close_paren:
        close_pos = _skip_ws_up_to_one_newline(text, end)
        if close_pos < n and text[close_pos] == ")":
            return close_pos + 1
    return end


def _match_ref_link_def_end(text: str, pos: int) -> int | None:
    n = len(text)
    spaces = 0
    while pos + spaces < n and text[pos + spaces] == " " and spaces < 3:
        spaces += 1
    label_start = pos + spaces
    if label_start >= n or text[label_start] != "[":
        return None
    close_bracket = text.find("]:", label_start + 1)
    if close_bracket == -1 or close_bracket == label_start + 1:
        return None
    if "\n" in text[label_start + 1 : close_bracket]:
        return None
    dest_pos = _skip_ws_up_to_one_newline(text, close_bracket + 2)
    if dest_pos == close_bracket + 2:
        return None
    return _match_link_destination_end(text, dest_pos, require_close_paren=False)


def _match_inline_code_span(text: str, pos: int) -> int | None:
    n = len(text)
    tick_end = pos
    while tick_end < n and text[tick_end] == "`":
        tick_end += 1
    tick_len = tick_end - pos
    needle = "`" * tick_len
    i = tick_end
    while i < n:
        found = text.find(needle, i)
        if found == -1:
            return None
        run_end = found + tick_len
        while run_end < n and text[run_end] == "`":
            run_end += 1
        if run_end - found == tick_len:
            return run_end
        i = run_end
    return None


def _append_segment(
    segments: list[tuple[bool, str]], protected: bool, chunk: str
) -> None:
    if not chunk:
        return
    if segments and segments[-1][0] == protected:
        segments[-1] = (protected, segments[-1][1] + chunk)
    else:
        segments.append((protected, chunk))


def _split_inline_protected_segments(text: str) -> list[tuple[bool, str]]:
    segments: list[tuple[bool, str]] = []
    n = len(text)
    plain_start = 0
    i = 0
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "`":
            span_end = _match_inline_code_span(text, i)
            if span_end is not None:
                _append_segment(segments, False, text[plain_start:i])
                _append_segment(segments, True, text[i:span_end])
                plain_start = span_end
                i = span_end
                continue
        elif ch == "]" and i + 1 < n and text[i + 1] == "(":
            dest_end = _match_link_destination_end(
                text, i + 2, require_close_paren=True
            )
            if dest_end is not None:
                _append_segment(segments, False, text[plain_start : i + 2])
                _append_segment(segments, True, text[i + 2 : dest_end])
                plain_start = dest_end
                i = dest_end
                continue
        elif ch == "[" and (i == 0 or text[i - 1] == "\n"):
            ref_end = _match_ref_link_def_end(text, i)
            if ref_end is not None:
                bracket_end = text.find("]:", i + 1) + 2
                dest_pos = _skip_ws_up_to_one_newline(text, bracket_end)
                _append_segment(segments, False, text[plain_start:dest_pos])
                _append_segment(segments, True, text[dest_pos:ref_end])
                plain_start = ref_end
                i = ref_end
                continue
        elif ch == "<":
            if text.startswith("<!--", i):
                comment_end = text.find("-->", i + 4)
                end = comment_end + 3 if comment_end != -1 else n
                _append_segment(segments, False, text[plain_start:i])
                _append_segment(segments, True, text[i:end])
                plain_start = end
                i = end
                continue
            auto_match = _AUTOLINK_RE.match(text, i)
            if auto_match is not None:
                end = auto_match.end()
                _append_segment(segments, False, text[plain_start:i])
                _append_segment(segments, True, text[i:end])
                plain_start = end
                i = end
                continue
        i += 1
    _append_segment(segments, False, text[plain_start:])
    return segments


def _split_markdown_protected_segments(text: str) -> list[tuple[bool, str]]:
    """Split Markdown into (protected, chunk) pairs in linear time."""
    block_segments: list[tuple[bool, str]] = []
    fence: tuple[str, int] | None = None
    in_indented = False
    can_start_indented = True
    plain_buf: list[str] = []

    def flush_plain() -> None:
        if plain_buf:
            for protected, chunk in _split_inline_protected_segments(
                "".join(plain_buf)
            ):
                _append_segment(block_segments, protected, chunk)
            plain_buf.clear()

    for line in text.splitlines(keepends=True):
        if fence is not None:
            flush_plain()
            _append_segment(block_segments, True, line)
            if _is_closing_fence(line, fence[0], fence[1]):
                fence = None
            continue

        if in_indented:
            if line.strip() == "" or line.startswith(("    ", "\t")):
                flush_plain()
                _append_segment(block_segments, True, line)
                continue
            in_indented = False
            can_start_indented = False

        opened_fence = _match_opening_fence(line)
        if opened_fence is not None:
            flush_plain()
            _append_segment(block_segments, True, line)
            fence = opened_fence
            continue

        content = _strip_blockquote_prefix(line)
        if (
            can_start_indented
            and content.startswith(("    ", "\t"))
            and content.strip()
        ):
            flush_plain()
            _append_segment(block_segments, True, line)
            in_indented = True
            continue

        can_start_indented = content.strip() == ""
        plain_buf.append(line)

    flush_plain()
    return block_segments


def _decode_char_references(text: str) -> str:
    """Decode the HTML character references of a Markdown text, as CommonMark does.

    Only a reference that ends with a semicolon and names a known entity or a
    code point is decoded. `html.unescape` also decodes legacy names without a
    semicolon (`&copy`), the longest legacy prefix of an unknown name
    (`&notit;`) and remaps some numeric references (`&#128;` to `€`, `&#1;` to
    nothing). CommonMark keeps the first two as literal text and maps a number
    directly to its code point, except for 0, surrogates and values out of
    range, which give U+FFFD.

    Args:
        text: Text of a marko `RawText` node or of a title.

    Returns:
        The text with each valid character reference replaced by its characters.
    """

    def replace(match: re.Match[str]) -> str:
        reference = match.group(0)
        if reference[1] != "#":
            return html5.get(reference[1:], reference)
        if reference[2] in "xX":
            code_point = int(reference[3:-1], 16)
        else:
            code_point = int(reference[2:-1])
        if code_point == 0 or code_point > 0x10FFFF or 0xD800 <= code_point <= 0xDFFF:
            return "\ufffd"
        return chr(code_point)

    return _CHAR_REFERENCE_PATTERN.sub(replace, text)


def _strip_frontmatter(text: str) -> str:
    """Drop a leading YAML frontmatter block (a ``---`` fenced YAML mapping)."""
    match = _FRONTMATTER_PATTERN.match(text)
    if match is None:
        return text
    try:
        meta = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return text
    return text[match.end() :] if isinstance(meta, dict) else text


def _text_run_piece(node: marko.inline.RawText | marko.inline.Literal) -> str:
    """Return the final text of a run, with every `&` kept as an entity.

    The character references of a `RawText` are decoded when the item is created.
    Each piece is decoded here and its `&` is escaped again, so that this later
    step returns the merged text unchanged and an escape still protects its
    neighbors.
    """
    text = node.children if isinstance(node.children, str) else ""
    if isinstance(node, marko.inline.RawText):
        text = _decode_char_references(text)
    return text.replace("&", "&amp;")


def _merge_run(
    run: list[marko.inline.RawText | marko.inline.Literal],
) -> list[marko.element.Element]:
    """Return the nodes that replace a run of neighboring text nodes.

    A run of two or more nodes becomes one RawText. A single node stays as it is.
    """
    if len(run) < 2:
        return list(run)
    return [marko.inline.RawText("".join(_text_run_piece(node) for node in run))]


def _merge_adjacent_text_runs(root: marko.element.Element) -> None:
    """Merge neighboring RawText and Literal nodes into one RawText node.

    A backslash escape (``snake\\_case``) is a Literal node between two RawText
    nodes. Merging them keeps the escape in the text run around it.

    Args:
        root: The root of the marko AST. Its descendants are changed in place.
    """
    stack: list[marko.element.Element] = [root]
    while stack:
        element = stack.pop()
        if not isinstance(
            element, marko.block.BlockElement | marko.inline.InlineElement
        ):
            continue
        children = element.children
        if not isinstance(children, list):
            continue
        merged: list[marko.element.Element] = []
        run: list[marko.inline.RawText | marko.inline.Literal] = []
        for child in children:
            if isinstance(child, marko.inline.RawText | marko.inline.Literal):
                run.append(child)
                continue
            merged.extend(_merge_run(run))
            run = []
            merged.append(child)
            stack.append(child)
        merged.extend(_merge_run(run))
        element.children = merged


class MarkdownDocumentBackend(DeclarativeDocumentBackend):
    @staticmethod
    def _apply_formatting(
        current: Formatting | None,
        *,
        bold: bool = False,
        italic: bool = False,
        strikethrough: bool = False,
    ) -> Formatting:
        """Return a copy of `current` with the requested flag(s) set.

        If `current` is `None` a fresh `Formatting` instance is created.
        Always returns a new object so the caller's reference is never mutated
        in place.

        Args:
            current: The inherited `Formatting` state, or `None`.
            bold: Set the bold flag when `True`.
            italic: Set the italic flag when `True`.
            strikethrough: Set the strikethrough flag when `True`.

        Returns:
            A `Formatting` instance with the requested flag(s) applied.
        """
        fmt = deepcopy(current) if current else Formatting()
        if bold:
            fmt.bold = True
        if italic:
            fmt.italic = True
        if strikethrough:
            fmt.strikethrough = True
        return fmt

    @staticmethod
    def _resolve_link_dest(dest: str) -> AnyUrl | Path | None:
        """Parse a link destination string into an `AnyUrl` or `Path`.

        Shared between the paragraph inline-element walker and the table-cell
        inline walker so that link-destination resolution is not duplicated.

        Args:
            dest: The raw destination string from a marko `Link` or
                `AutoLink` element.

        Returns:
            An `AnyUrl` or `Path` instance, or `None` when the destination
            is empty or is a malformed URL.
        """
        return parse_hyperlink(dest)

    def _shorten_underscore_sequences(self, markdown_text: str, max_length: int = 10):
        pattern = r"_+"

        def replace_match(match):
            underscore_sequence = match.group(0)

            if len(underscore_sequence) > max_length:
                return "_" * max_length
            else:
                return underscore_sequence

        segments = _split_markdown_protected_segments(markdown_text)
        shortened_parts: list[str] = []
        changed = False
        for protected, chunk in segments:
            if protected:
                shortened_parts.append(chunk)
                continue
            replaced = re.sub(pattern, replace_match, chunk)
            if len(replaced) != len(chunk):
                changed = True
            shortened_parts.append(replaced)

        if changed:
            warnings.warn("Detected potentially incorrect Markdown, correcting...")

        return "".join(shortened_parts)

    def _shorten_leading_dash_sequences(
        self, markdown_text: str, max_length: int = 10
    ) -> str:
        pattern = re.compile(
            rf"^([ \t]*)(?:-\s+){{{max_length + 1},}}-?(?=\S)", re.MULTILINE
        )
        segments = _split_markdown_protected_segments(markdown_text)
        shortened_parts: list[str] = []
        total_count = 0
        for protected, chunk in segments:
            if protected:
                shortened_parts.append(chunk)
                continue
            replaced, count = pattern.subn(r"\1- ", chunk)
            total_count += count
            shortened_parts.append(replaced)

        if total_count > 0:
            warnings.warn("Detected potentially incorrect Markdown, correcting...")

        return "".join(shortened_parts)

    @override
    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: BytesIO | Path,
        options: MarkdownBackendOptions | None = None,
    ):
        # Raised first so a missing optional dependency gives an actionable
        # message rather than a NameError when marko is dereferenced below.
        if not _MARKO_AVAILABLE:
            raise ImportError(_INSTALL_HINT) from _MARKO_IMPORT_ERROR
        if options is None:
            options = MarkdownBackendOptions()
        super().__init__(in_doc, path_or_stream, options)

        _log.debug("Starting MarkdownDocumentBackend...")

        self.path_or_stream = path_or_stream
        self.valid = True
        self.markdown = ""

        self._pending_hard_line_breaks = 0
        self._pending_soft_line_break = False
        self._html_blocks: int = 0
        self._image_loader: ImageResourceLoader | None = None

        # A leading BOM is dropped. Kept, it prefixes the first line, so a
        # leading "# Title" is parsed as paragraph text and the BOM reaches the
        # output.
        try:
            md_content = decode_text(self.path_or_stream, options.encoding)
            md_content = _strip_frontmatter(md_content)
            # remove invalid sequences
            # very long sequences of underscores will lead to unnecessary long processing times.
            # In any proper Markdown files, underscores have to be escaped,
            # otherwise they represent emphasis (bold or italic)
            self.markdown = self._shorten_underscore_sequences(md_content)
            self.markdown = self._shorten_leading_dash_sequences(self.markdown)
            self.valid = True

            _log.debug(self.markdown)
        except DocumentLoadError:
            # Already carries a message naming what could not be decoded.
            raise
        except Exception as e:
            raise DocumentLoadError(
                f"Could not initialize MD backend for file with hash {self.document_hash}."
            ) from e
        return

    @staticmethod
    def _cell_plain_text(cell: _gfm_el.TableCell) -> str:
        """Return the plain-text content of a GFM `TableCell`.

        Unlike `_inline_text`, this method treats `CodeSpan` nodes as literal
        text (no character reference decoding) and decodes the character
        references of `RawText` and `Literal` nodes only.

        Args:
            cell: A parsed GFM `TableCell` element.

        Returns:
            The plain-text string for the cell, without markup markers.
        """

        def _node_text(node) -> str:
            if isinstance(node, marko.inline.CodeSpan):
                return str(node.children)
            if isinstance(node.children, str):
                return _decode_char_references(node.children)
            return "".join(_node_text(c) for c in node.children)

        return "".join(_node_text(child) for child in cell.children)

    @staticmethod
    def _cell_has_rich_content(cell: _gfm_el.TableCell) -> bool:
        """Return True when a GFM TableCell contains inline formatting.

        A cell is considered rich when it contains any inline element that
        carries formatting (bold, italic, code span, link, image, or
        strikethrough). Plain cells that hold only `RawText` or `Literal`
        nodes are not rich.

        Args:
            cell: A parsed GFM `TableCell` element whose `children` contain
                marko inline nodes.

        Returns:
            `True` when rich inline content is detected, `False` otherwise.
        """
        rich_inline_types = (
            marko.inline.StrongEmphasis,
            marko.inline.Emphasis,
            marko.inline.CodeSpan,
            marko.inline.Link,
            marko.inline.AutoLink,
            marko.inline.Image,
            _GfmStrikethrough,
        )

        def _check(node) -> bool:
            if isinstance(node, rich_inline_types):
                return True
            if isinstance(node.children, list):
                return any(_check(c) for c in node.children)
            return False

        return any(_check(child) for child in cell.children)

    def _parse_gfm_table(
        self,
        table: _gfm_el.Table,
        doc: DoclingDocument,
        parent_item: NodeItem | None,
    ) -> None:
        """Convert a parsed GFM `Table` AST node into a Docling table.

        Each cell whose content is plain text is stored as a `TableCell`.
        Cells that contain inline formatting (bold, italic, code spans, links,
        …) are stored as `RichTableCell` objects. The cell's inline children
        are collected in an `InlineGroup` so that the markdown serializer
        renders them correctly on a single line.

        Args:
            table: The GFM `Table` element produced by the marko GFM extension.
            doc: The `DoclingDocument` being populated.
            parent_item: The docling node that will be the parent of the
                resulting `TableItem`.
        """
        rows = table.children
        num_rows = len(rows)
        if num_rows == 0:
            return
        num_cols = table.num_of_cols

        table_data = TableData(num_rows=num_rows, num_cols=num_cols)
        docling_table: TableItem = doc.add_table(data=table_data, parent=parent_item)

        for row_idx, row in enumerate(rows):
            is_header_row = row_idx == 0  # first row is the header in GFM
            cells = row.children
            for col_idx, cell in enumerate(cells):
                cell_text = MarkdownDocumentBackend._cell_plain_text(cell).strip()

                if MarkdownDocumentBackend._cell_has_rich_content(cell):
                    group_name = (
                        f"rich_cell_group_{len(doc.tables) - 1}_{col_idx}_{row_idx}"
                    )
                    cell_group = doc.add_group(
                        label=GroupLabel.UNSPECIFIED,
                        name=group_name,
                        parent=docling_table,
                    )
                    inline_group = doc.add_inline_group(parent=cell_group)
                    inline_refs: list[RefItem] = []
                    for child in cell.children:
                        self._iterate_cell_inline(
                            element=child,
                            doc=doc,
                            inline_parent=inline_group,
                            collected_refs=inline_refs,
                            formatting=None,
                            hyperlink=None,
                        )

                    if inline_refs:
                        doc.add_table_cell(
                            table_item=docling_table,
                            cell=RichTableCell(
                                text=cell_text,
                                row_span=1,
                                col_span=1,
                                start_row_offset_idx=row_idx,
                                end_row_offset_idx=row_idx + 1,
                                start_col_offset_idx=col_idx,
                                end_col_offset_idx=col_idx + 1,
                                column_header=is_header_row,
                                row_header=False,
                                ref=cell_group.get_ref(),
                            ),
                        )
                    else:
                        # No items created; clean up unused groups.
                        doc.groups.remove(inline_group)
                        doc.groups.remove(cell_group)
                        docling_table.children.pop()
                        doc.add_table_cell(
                            table_item=docling_table,
                            cell=TableCell(
                                text=cell_text,
                                row_span=1,
                                col_span=1,
                                start_row_offset_idx=row_idx,
                                end_row_offset_idx=row_idx + 1,
                                start_col_offset_idx=col_idx,
                                end_col_offset_idx=col_idx + 1,
                                column_header=is_header_row,
                                row_header=False,
                            ),
                        )
                else:
                    doc.add_table_cell(
                        table_item=docling_table,
                        cell=TableCell(
                            text=cell_text,
                            row_span=1,
                            col_span=1,
                            start_row_offset_idx=row_idx,
                            end_row_offset_idx=row_idx + 1,
                            start_col_offset_idx=col_idx,
                            end_col_offset_idx=col_idx + 1,
                            column_header=is_header_row,
                            row_header=False,
                        ),
                    )

    def _iterate_cell_inline(
        self,
        *,
        element,
        doc: DoclingDocument,
        inline_parent: NodeItem,
        collected_refs: list[RefItem],
        formatting: Formatting | None,
        hyperlink: AnyUrl | Path | None,
    ) -> None:
        """Process a single inline element from a GFM table cell.

        Recursively walks the inline AST of a table cell and creates the
        appropriate Docling text or code items as children of `inline_parent`,
        collecting their references in `collected_refs`. Only inline content
        permitted by the GFM specification inside a table cell is processed;
        block-level nodes are ignored.

        Args:
            element: A marko inline AST node.
            doc: The `DoclingDocument` being populated.
            inline_parent: The `InlineGroup` (or other `NodeItem`) to use as
                the parent for newly created text and code items.
            collected_refs: Accumulator for the `RefItem` values of every
                top-level doc item created while processing this cell.
            formatting: Inherited `Formatting` from ancestor inline nodes
                (e.g. bold wrapping a link).
            hyperlink: Inherited hyperlink URL from an ancestor `Link` node.
        """
        if isinstance(element, marko.inline.StrongEmphasis):
            formatting = MarkdownDocumentBackend._apply_formatting(
                formatting, bold=True
            )
            for child in element.children:
                self._iterate_cell_inline(
                    element=child,
                    doc=doc,
                    inline_parent=inline_parent,
                    collected_refs=collected_refs,
                    formatting=formatting,
                    hyperlink=hyperlink,
                )

        elif isinstance(element, marko.inline.Emphasis):
            formatting = MarkdownDocumentBackend._apply_formatting(
                formatting, italic=True
            )
            for child in element.children:
                self._iterate_cell_inline(
                    element=child,
                    doc=doc,
                    inline_parent=inline_parent,
                    collected_refs=collected_refs,
                    formatting=formatting,
                    hyperlink=hyperlink,
                )

        elif isinstance(element, marko.inline.Link | marko.inline.AutoLink):
            # AutoLink covers <https://url> and the GFM bare-URL form (gfm_el.Url
            # subclasses AutoLink).
            link_hyperlink = MarkdownDocumentBackend._resolve_link_dest(element.dest)
            for child in element.children:
                self._iterate_cell_inline(
                    element=child,
                    doc=doc,
                    inline_parent=inline_parent,
                    collected_refs=collected_refs,
                    formatting=formatting,
                    hyperlink=link_hyperlink,
                )

        elif isinstance(element, marko.inline.CodeSpan):
            snippet = str(element.children).strip()
            if snippet:
                item = doc.add_code(
                    parent=inline_parent,
                    text=snippet,
                    formatting=formatting,
                    hyperlink=hyperlink,
                )
                collected_refs.append(item.get_ref())

        elif isinstance(element, marko.inline.RawText | marko.inline.Literal):
            raw = element.children if isinstance(element.children, str) else ""
            # Keep the raw fragment: its edge whitespace is the run boundary. Marko has
            # already trimmed the cell edges, and whitespace-only runs are significant.
            text = _decode_char_references(raw)
            if text:
                item = doc.add_text(
                    label=DocItemLabel.TEXT,
                    parent=inline_parent,
                    text=text,
                    formatting=formatting,
                    hyperlink=hyperlink,
                )
                collected_refs.append(item.get_ref())

        elif isinstance(element, _GfmStrikethrough):
            formatting = MarkdownDocumentBackend._apply_formatting(
                formatting, strikethrough=True
            )
            for child in element.children:
                self._iterate_cell_inline(
                    element=child,
                    doc=doc,
                    inline_parent=inline_parent,
                    collected_refs=collected_refs,
                    formatting=formatting,
                    hyperlink=hyperlink,
                )

        elif isinstance(element, marko.inline.Image):
            image_ref = self._load_image_ref(element.dest)
            pic = doc.add_picture(
                parent=inline_parent,
                image=image_ref,
            )
            if element.title:
                title = _decode_char_references(element.title)
                fig_caption = doc.add_text(
                    label=DocItemLabel.CAPTION,
                    text=title,
                    parent=pic,
                )
                pic.captions.append(fig_caption.get_ref())
            collected_refs.append(pic.get_ref())

        else:
            if isinstance(element.children, list):
                for child in element.children:
                    if not isinstance(child, str):
                        self._iterate_cell_inline(
                            element=child,
                            doc=doc,
                            inline_parent=inline_parent,
                            collected_refs=collected_refs,
                            formatting=formatting,
                            hyperlink=hyperlink,
                        )

    def _create_list_item(
        self,
        doc: DoclingDocument,
        parent_item: NodeItem | None,
        text: str,
        enumerated: bool,
        marker: str = "",
        formatting: Formatting | None = None,
        hyperlink: AnyUrl | Path | None = None,
    ):
        item = doc.add_list_item(
            text=text,
            enumerated=enumerated,
            marker=marker,
            parent=parent_item,
            formatting=formatting,
            hyperlink=hyperlink,
        )
        return item

    def _create_heading_item(
        self,
        doc: DoclingDocument,
        parent_item: NodeItem | None,
        text: str,
        level: int,
        formatting: Formatting | None = None,
        hyperlink: AnyUrl | Path | None = None,
    ):
        if level == 1:
            item = doc.add_title(
                text=text,
                parent=parent_item,
                formatting=formatting,
                hyperlink=hyperlink,
            )
        else:
            item = doc.add_heading(
                text=text,
                level=level - 1,
                parent=parent_item,
                formatting=formatting,
                hyperlink=hyperlink,
            )
        return item

    def _flush_creation_stack(
        self,
        *,
        doc: DoclingDocument,
        creation_stack: list[_CreationPayload],
        snippet_text: str,
        parent_item: NodeItem | None,
        list_ordered_flag_by_ref: dict[str, bool],
        list_start_by_ref: dict[str, int],
        list_item_counter_by_ref: dict[str, int],
        list_last_item_by_ref: dict[str, ListItem],
        formatting: Formatting | None,
        hyperlink: AnyUrl | Path | None,
    ) -> NodeItem | None:
        """Lazily create list items / headings when we first see their inline content.

        Important: Marko list items/headings can contain inline nodes that are NOT RawText
        (e.g. CodeSpan, Link). If we only flush on RawText, pending payloads can leak to
        later nodes and attach to a wrong parent, producing a very deep tree.
        """
        while len(creation_stack) > 0:
            to_create = creation_stack.pop()
            if isinstance(to_create, _ListItemCreationPayload):
                parent_ref = parent_item.self_ref if parent_item else None
                parent_item = self._create_list_item(
                    doc=doc,
                    parent_item=parent_item,
                    text=snippet_text,
                    enumerated=to_create.enumerated,
                    marker=to_create.marker,
                    formatting=formatting,
                    hyperlink=hyperlink,
                )
                if parent_ref:
                    list_last_item_by_ref[parent_ref] = cast(ListItem, parent_item)
                    list_item_counter_by_ref[parent_ref] = (
                        list_item_counter_by_ref.get(parent_ref, 0) + 1
                    )

            elif isinstance(to_create, _HeadingCreationPayload):
                # Not keeping as parent_item as logic for correctly tracking
                # that not implemented yet (section components not captured
                # as heading children in marko)
                self._create_heading_item(
                    doc=doc,
                    parent_item=parent_item,
                    text=snippet_text,
                    level=to_create.level,
                    formatting=formatting,
                    hyperlink=hyperlink,
                )

        return parent_item

    def _iterate_elements(  # noqa: C901
        self,
        *,
        element: marko.element.Element,
        depth: int,
        doc: DoclingDocument,
        visited: set[marko.element.Element],
        creation_stack: list[
            _CreationPayload
        ],  # stack for lazy item creation triggered deep in marko's AST (on RawText)
        list_ordered_flag_by_ref: dict[str, bool],
        list_start_by_ref: dict[str, int],
        list_item_counter_by_ref: dict[str, int],
        list_last_item_by_ref: dict[str, ListItem],
        parent_item: NodeItem | None = None,
        formatting: Formatting | None = None,
        hyperlink: AnyUrl | Path | None = None,
    ):
        if element in visited:
            return

        # The payloads below this size were pushed by enclosing elements.
        creation_stack_size = len(creation_stack)

        # A line break only joins runs of the same paragraph. When no text run
        # follows the break inside it (for example, the paragraph ends in inline
        # HTML or a code span, or the next lines are table rows), the pending
        # flag would otherwise join the first run of a later block onto the
        # last text item.
        if isinstance(element, marko.block.BlockElement):
            self._pending_hard_line_breaks = 0
            self._pending_soft_line_break = False

        # Iterates over all elements in the AST
        # Check for different element types and process relevant details
        if (
            isinstance(element, marko.block.Heading)
            or isinstance(element, marko.block.SetextHeading)
        ) and len(element.children) > 0:
            _log.debug(
                " - Heading level %s, content: %s",
                element.level,
                element.children[0].children,  # type: ignore
            )

            if len(element.children) > 1 and not _only_plain_line_breaks(
                element.children
            ):  # inline group will be created further down
                parent_item = self._create_heading_item(
                    doc=doc,
                    parent_item=parent_item,
                    text="",
                    level=element.level,
                    formatting=formatting,
                    hyperlink=hyperlink,
                )
            else:
                creation_stack.append(_HeadingCreationPayload(level=element.level))

        elif isinstance(element, marko.block.List):
            has_non_empty_list_items = False
            for child in element.children:
                if isinstance(child, marko.block.ListItem) and len(child.children) > 0:
                    has_non_empty_list_items = True
                    break

            _log.debug(" - List %s", "ordered" if element.ordered else "unordered")
            if has_non_empty_list_items:
                parent_item = doc.add_list_group(name="list", parent=parent_item)
                list_ordered_flag_by_ref[parent_item.self_ref] = element.ordered
                if element.ordered:
                    list_start_by_ref[parent_item.self_ref] = element.start

        elif (
            isinstance(element, marko.block.ListItem)
            and len(element.children) > 0
            and isinstance((child := element.children[0]), marko.block.Paragraph)
            and len(child.children) > 0
        ):
            _log.debug(" - List item")

            enumerated = (
                list_ordered_flag_by_ref.get(parent_item.self_ref, False)
                if parent_item
                else False
            )
            parent_ref: str | None = parent_item.self_ref if parent_item else None
            marker = ""
            if enumerated and parent_ref is not None:
                start = list_start_by_ref.get(parent_ref, 1)
                count = list_item_counter_by_ref.get(parent_ref, 0)
                marker = f"{start + count}."
            non_list_children: list[marko.element.Element] = [
                item
                for item in child.children
                if not isinstance(item, marko.block.ListItem)
            ]
            # Skip the inline_group path for items whose children are plain text
            # runs separated by line breaks; the pending-line-break merge paths
            # will produce a single list_item with the correct joined text.
            if len(non_list_children) > 1 and not _only_plain_line_breaks(
                non_list_children
            ):  # inline group will be created further down
                parent_ref: str | None = parent_item.self_ref if parent_item else None
                parent_item = self._create_list_item(
                    doc=doc,
                    parent_item=parent_item,
                    text="",
                    enumerated=enumerated,
                    marker=marker,
                    formatting=formatting,
                    hyperlink=hyperlink,
                )
                if parent_ref:
                    list_last_item_by_ref[parent_ref] = cast(ListItem, parent_item)
                    list_item_counter_by_ref[parent_ref] = (
                        list_item_counter_by_ref.get(parent_ref, 0) + 1
                    )
            else:
                creation_stack.append(
                    _ListItemCreationPayload(enumerated=enumerated, marker=marker)
                )

        elif isinstance(element, marko.inline.Image):
            _log.debug(" - Image with alt: %s, url: %s", element.title, element.dest)

            # An image without alt text emits no RawText. If it is the content of
            # a list item or heading, create that item first, with empty text, so
            # that the picture goes under the list item, as in the HTML backend.
            if creation_stack and not element.children:
                parent_item = self._flush_creation_stack(
                    doc=doc,
                    creation_stack=creation_stack,
                    snippet_text="",
                    parent_item=parent_item,
                    list_ordered_flag_by_ref=list_ordered_flag_by_ref,
                    list_start_by_ref=list_start_by_ref,
                    list_item_counter_by_ref=list_item_counter_by_ref,
                    list_last_item_by_ref=list_last_item_by_ref,
                    formatting=formatting,
                    hyperlink=hyperlink,
                )

            if self._pending_hard_line_breaks:
                doc.add_text(
                    label=DocItemLabel.TEXT,
                    parent=parent_item,
                    text="\n" * self._pending_hard_line_breaks,
                )
                self._pending_hard_line_breaks = 0
                self._pending_soft_line_break = False

            image_ref = self._load_image_ref(element.dest)
            pic = doc.add_picture(parent=parent_item, image=image_ref)
            if element.title is not None and element.title != "":
                title = _decode_char_references(element.title)
                fig_caption = doc.add_text(
                    label=DocItemLabel.CAPTION,
                    text=title,
                    formatting=formatting,
                    hyperlink=hyperlink,
                    parent=pic,
                )
                pic.captions.append(fig_caption.get_ref())

        elif isinstance(element, marko.inline.Emphasis):
            _log.debug(" - Emphasis: %s", element.children)
            formatting = MarkdownDocumentBackend._apply_formatting(
                formatting, italic=True
            )

        elif isinstance(element, marko.inline.StrongEmphasis):
            _log.debug(" - StrongEmphasis: %s", element.children)
            formatting = MarkdownDocumentBackend._apply_formatting(
                formatting, bold=True
            )

        elif isinstance(element, _GfmStrikethrough):
            _log.debug(" - Strikethrough: %s", element.children)
            formatting = MarkdownDocumentBackend._apply_formatting(
                formatting, strikethrough=True
            )

        elif isinstance(element, marko.inline.Link | marko.inline.AutoLink):
            # AutoLink covers <https://url> and the GFM bare-URL form (gfm_el.Url
            # subclasses AutoLink).
            _log.debug(" - Link: %s", element.children)
            hyperlink = MarkdownDocumentBackend._resolve_link_dest(element.dest)

        elif isinstance(element, marko.inline.RawText | marko.inline.Literal):
            _log.debug(" - RawText/Literal: %s", element.children)
            original_text = (
                element.children if isinstance(element.children, str) else ""
            )
            # Keep the raw fragment: whitespace at a `RawText` edge is the boundary between
            # inline runs (`Foo *emph* bar` -> `"Foo "`, `"emph"`, `" bar"`) and the serializers
            # concatenate faithfully. Marko has already trimmed the block edges for us.
            snippet_text = _decode_char_references(original_text)
            stripped_text = _decode_char_references(original_text.strip())
            # A whitespace-only run is kept between runs, but never becomes a heading/list item.
            if snippet_text and (stripped_text or not creation_stack):
                if creation_stack:
                    # Headings and list items become one item's own text, not a run: trim.
                    parent_item = self._flush_creation_stack(
                        doc=doc,
                        creation_stack=creation_stack,
                        snippet_text=stripped_text,
                        parent_item=parent_item,
                        list_ordered_flag_by_ref=list_ordered_flag_by_ref,
                        list_start_by_ref=list_start_by_ref,
                        list_item_counter_by_ref=list_item_counter_by_ref,
                        list_last_item_by_ref=list_last_item_by_ref,
                        formatting=formatting,
                        hyperlink=hyperlink,
                    )
                    self._pending_hard_line_breaks = 0
                    self._pending_soft_line_break = False
                else:
                    # A code span is its own item: text after a break never
                    # joins it (that would type prose as code).
                    last_is_code = bool(doc.texts) and isinstance(
                        doc.texts[-1], CodeItem
                    )
                    # A picture or another child can follow the last text item.
                    # Only adjacent runs, or a container's own text before its
                    # first child, can be joined without changing content order.
                    container = parent_item if parent_item is not None else doc.body
                    last_text_is_adjacent = bool(doc.texts) and (
                        (container is doc.texts[-1] and not container.children)
                        or (
                            bool(container.children)
                            and container.children[-1].cref == doc.texts[-1].self_ref
                        )
                    )
                    if (
                        self._pending_hard_line_breaks
                        and last_text_is_adjacent
                        and not last_is_code
                        and doc.texts[-1].formatting == formatting
                        and doc.texts[-1].hyperlink == hyperlink
                    ):
                        separator = "\n" * self._pending_hard_line_breaks
                        doc.texts[-1].text += separator + snippet_text
                        doc.texts[-1].orig += separator + snippet_text
                    elif (
                        self._pending_soft_line_break
                        and last_text_is_adjacent
                        and not last_is_code
                        and doc.texts[-1].formatting == formatting
                        and doc.texts[-1].hyperlink == hyperlink
                    ):
                        doc.texts[-1].text += " " + snippet_text
                        doc.texts[-1].orig += " " + snippet_text
                    else:
                        # The break still separates the runs when they cannot merge.
                        prefix = (
                            "\n" * self._pending_hard_line_breaks
                            if self._pending_hard_line_breaks
                            else " "
                            if self._pending_soft_line_break
                            else ""
                        )
                        doc.add_text(
                            label=DocItemLabel.TEXT,
                            parent=parent_item,
                            text=prefix + snippet_text,
                            formatting=formatting,
                            hyperlink=hyperlink,
                        )
                    self._pending_hard_line_breaks = 0
                    self._pending_soft_line_break = False

        elif isinstance(element, marko.inline.CodeSpan):
            _log.debug(" - Code Span: %s", element.children)
            snippet_text = str(element.children).strip()
            # If this CodeSpan is the only content of a list item / heading, Marko won't
            # emit RawText. Flush pending creations here to avoid leaking payloads.
            if creation_stack and snippet_text:
                parent_item = self._flush_creation_stack(
                    doc=doc,
                    creation_stack=creation_stack,
                    snippet_text=snippet_text,
                    parent_item=parent_item,
                    list_ordered_flag_by_ref=list_ordered_flag_by_ref,
                    list_start_by_ref=list_start_by_ref,
                    list_item_counter_by_ref=list_item_counter_by_ref,
                    list_last_item_by_ref=list_last_item_by_ref,
                    formatting=formatting,
                    hyperlink=hyperlink,
                )
                self._pending_hard_line_breaks = 0
                self._pending_soft_line_break = False
                # Represent CodeSpan as the container's text; avoid adding a duplicate CodeItem.
                return
            if self._pending_hard_line_breaks or self._pending_soft_line_break:
                # The break separator never goes inside the code run: give it a plain run.
                doc.add_text(
                    label=DocItemLabel.TEXT,
                    parent=parent_item,
                    text="\n" * self._pending_hard_line_breaks
                    if self._pending_hard_line_breaks
                    else " ",
                )
            doc.add_code(
                parent=parent_item,
                text=snippet_text,
                formatting=formatting,
                hyperlink=hyperlink,
            )
            # The code span consumed the break that preceded it, like a
            # text run does.
            self._pending_hard_line_breaks = 0
            self._pending_soft_line_break = False

        elif (
            isinstance(element, marko.block.CodeBlock | marko.block.FencedCode)
            and len(element.children) > 0
            and isinstance((child := element.children[0]), marko.inline.RawText)
            # Drop blank lines around the code but keep the first line's
            # indentation, which is part of the code.
            and len(
                snippet_text := re.sub(
                    r"\A(?:[ \t]*\r?\n)+", "", child.children
                ).rstrip()
            )
            > 0
        ):
            _log.debug(" - Code Block: %s", element.children)
            doc.add_code(
                parent=parent_item,
                text=snippet_text,
                code_language=detect_code_language(snippet_text, hint=element.lang),
                formatting=formatting,
                hyperlink=hyperlink,
            )

        elif isinstance(element, marko.inline.LineBreak) or _is_inline_html_break(
            element
        ):
            if isinstance(element, marko.inline.LineBreak) and element.soft:
                _log.debug("Soft line break")
                self._pending_soft_line_break = True
            else:
                _log.debug("Hard line break")
                self._pending_hard_line_breaks += 1

        elif isinstance(element, marko.block.HTMLBlock):
            self._html_blocks += 1
            _log.debug("HTML Block: %s", element)
            if (
                len(element.body) > 0
            ):  # If Marko doesn't return any content for HTML block, skip it
                html_block = element.body.strip()

                # wrap in markers to enable post-processing in convert()
                text_to_add = f"{_START_MARKER}{html_block}{_STOP_MARKER}"
                doc.add_code(
                    parent=parent_item,
                    text=text_to_add,
                    formatting=formatting,
                    hyperlink=hyperlink,
                )

        elif isinstance(element, _gfm_el.Table):
            _log.debug(" - GFM Table")
            self._parse_gfm_table(
                table=element,
                doc=doc,
                parent_item=parent_item,
            )
            # Mark visited to skip the default child-iteration loop below.
            visited.add(element)
            return

        else:
            if not isinstance(element, str):
                _log.debug("Some other element: %s", type(element).__name__)

        element_children = getattr(element, "children", [])
        if (
            isinstance(element, marko.block.Paragraph | marko.block.Heading)
            and len(element_children) > 1
            and not _only_plain_line_breaks(element_children)
        ):
            parent_item = doc.add_inline_group(parent=parent_item)

        processed_block_types = (
            marko.block.CodeBlock,
            marko.block.FencedCode,
            marko.inline.RawText,
        )

        if hasattr(element, "children") and not isinstance(
            element, processed_block_types
        ):
            for child in element.children:
                if (
                    isinstance(element, marko.block.ListItem)
                    and isinstance(child, marko.block.List)
                    and parent_item
                    and list_last_item_by_ref.get(parent_item.self_ref, None)
                ):
                    _log.debug(
                        "walking into new List hanging from item of parent list %s",
                        parent_item.self_ref,
                    )
                    parent_item = list_last_item_by_ref[parent_item.self_ref]

                self._iterate_elements(
                    element=child,
                    depth=depth + 1,
                    doc=doc,
                    visited=visited,
                    creation_stack=creation_stack,
                    list_ordered_flag_by_ref=list_ordered_flag_by_ref,
                    list_start_by_ref=list_start_by_ref,
                    list_item_counter_by_ref=list_item_counter_by_ref,
                    list_last_item_by_ref=list_last_item_by_ref,
                    parent_item=parent_item,
                    formatting=formatting,
                    hyperlink=hyperlink,
                )

                # The content of a list item or heading had no text run, e.g.
                # only inline HTML. Create the item with empty text now, or the
                # next text run of the document, in a later block, would take it.
                if len(creation_stack) > creation_stack_size and isinstance(
                    element,
                    marko.block.ListItem
                    | marko.block.Heading
                    | marko.block.SetextHeading,
                ):
                    pending = creation_stack[creation_stack_size:]
                    del creation_stack[creation_stack_size:]
                    self._flush_creation_stack(
                        doc=doc,
                        creation_stack=pending,
                        snippet_text="",
                        parent_item=parent_item,
                        list_ordered_flag_by_ref=list_ordered_flag_by_ref,
                        list_start_by_ref=list_start_by_ref,
                        list_item_counter_by_ref=list_item_counter_by_ref,
                        list_last_item_by_ref=list_last_item_by_ref,
                        formatting=formatting,
                        hyperlink=hyperlink,
                    )

    def _get_image_loader(self) -> ImageResourceLoader:
        """Lazily build the shared image-resource loader.

        Resolving and decoding image sources (``data:`` URIs, local files, and
        remote URLs) together with the relevant safety limits is shared with the
        HTML backend through :class:`ImageResourceLoader`, so that logic is not
        duplicated here.
        """
        if self._image_loader is None:
            md_options = cast(MarkdownBackendOptions, self.options)
            self._image_loader = ImageResourceLoader(
                enable_local_fetch=md_options.enable_local_fetch,
                enable_remote_fetch=md_options.enable_remote_fetch,
                max_image_data_base64_bytes=md_options.max_image_data_base64_bytes,
                max_image_pixels=md_options.max_image_pixels,
            )
        return self._image_loader

    def _load_image_ref(self, dest: str) -> ImageRef | None:
        """Resolve and decode a Markdown image source into an ``ImageRef``.

        Returns ``None`` when image loading is disabled, the source is empty, or
        the image cannot be loaded.
        """
        md_options = cast(MarkdownBackendOptions, self.options)
        if not md_options.fetch_images or not dest:
            return None
        base_path = (
            str(md_options.source_uri) if md_options.source_uri is not None else None
        )
        try:
            return self._get_image_loader().load_image_ref(dest, base_path)
        except ValueError as exc:
            # Keep the document usable when a relative image escapes its local
            # source directory. The image is omitted, while the loader still
            # enforces the confinement check.
            warnings.warn(f"Could not process an image from {dest}: {exc}")
            return None

    def is_valid(self) -> bool:
        return self.valid

    def unload(self):
        if isinstance(self.path_or_stream, BytesIO):
            self.path_or_stream.close()
        self.path_or_stream = None

    @classmethod
    def supports_pagination(cls) -> bool:
        return False

    @classmethod
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.MD}

    def convert(self) -> DoclingDocument:
        _log.debug("converting Markdown...")

        origin = DocumentOrigin(
            filename=self.file.name or "file",
            mimetype="text/markdown",
            binary_hash=self.document_hash,
        )

        doc = DoclingDocument(name=self.file.stem or "file", origin=origin)

        if self.is_valid():
            # The GFM extension gives tables a structured AST with inline
            # children per cell, enabling RichTableCell for formatted content.
            marko_parser = Markdown(extensions=[_GFM_EXTENSION])
            parsed_ast = marko_parser.parse(self.markdown)
            _merge_adjacent_text_runs(parsed_ast)
            self._iterate_elements(
                element=parsed_ast,
                depth=0,
                doc=doc,
                parent_item=None,
                visited=set(),
                creation_stack=[],
                list_ordered_flag_by_ref={},
                list_start_by_ref={},
                list_item_counter_by_ref={},
                list_last_item_by_ref={},
            )

            if self._html_blocks > 0:
                html_backend_cls = MarkdownHTMLDocumentBackend
                html_payload = serialize_markdown_for_html(
                    doc, source_hash=self.document_hash
                )
                html_str = html_payload.text

                # Restore only the marked HTML blocks. The HTML serializer
                # escapes code content, so decode each block before parsing it.
                pattern = (
                    rf"<pre>\s*<code>\s*{re.escape(_START_MARKER)}"
                    rf"(.*?){re.escape(_STOP_MARKER)}\s*</code>\s*</pre>"
                )
                html_str, count = re.subn(
                    pattern,
                    lambda match: unescape(match.group(1)),
                    html_str,
                    flags=re.DOTALL,
                )
                if count != self._html_blocks:
                    raise RuntimeError(
                        "An internal error has occurred during Markdown conversion."
                    )
                self._html_blocks = 0
                # delegate to HTML backend
                stream = BytesIO(bytes(html_str, encoding="utf-8"))
                md_options = cast(MarkdownBackendOptions, self.options)
                html_options = HTMLBackendOptions(
                    enable_local_fetch=md_options.enable_local_fetch,
                    enable_remote_fetch=md_options.enable_remote_fetch,
                    fetch_images=md_options.fetch_images,
                    source_uri=md_options.source_uri,
                    infer_furniture=False,
                    add_title=False,
                )
                in_doc = InputDocument(
                    path_or_stream=stream,
                    format=InputFormat.HTML,
                    backend=html_backend_cls,
                    filename=self.file.name,
                    backend_options=html_options,
                )
                html_backend_obj = html_backend_cls(
                    in_doc=in_doc,
                    path_or_stream=stream,
                    options=html_options,
                    picture_refs=html_payload.picture_refs,
                )
                doc = html_backend_obj.convert()
        else:
            raise RuntimeError(
                f"Cannot convert md with {self.document_hash} because the backend failed to init."
            )
        return doc
