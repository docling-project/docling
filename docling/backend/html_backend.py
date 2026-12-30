# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
import math
import ntpath
import posixpath
import re
import warnings
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field as dataclass_field
from email import policy
from email.message import Message
from email.parser import BytesParser
from functools import cache
from io import BytesIO
from itertools import takewhile
from pathlib import Path, PureWindowsPath
from typing import Any, Final, Iterator, Literal, NamedTuple, Optional, Union, cast
from urllib.parse import unquote, urljoin, urlparse
from urllib.request import url2pathname

import requests
import urllib3
from docling_core.types.doc import (
    BoundingBox,
    CodeLanguageLabel,
    CoordOrigin,
    DocItem,
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
    FloatingItem,
    GraphCell,
    GraphCellLabel,
    GraphData,
    GraphLink,
    GraphLinkLabel,
    GroupItem,
    GroupLabel,
    ListGroup,
    NodeItem,
    PictureClassificationLabel,
    PictureClassificationMetaField,
    PictureClassificationPrediction,
    PictureItem,
    PictureMeta,
    ProvenanceItem,
    RefItem,
    RichTableCell,
    Size,
    TableCell,
    TableData,
    TableItem,
    TextItem,
)
from docling_core.types.doc.document import (
    ContentLayer,
    Formatting,
    ImageRef,
    Script,
    SectionHeaderItem,
    TitleItem,
)
from docling_core.utils.settings import settings
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import AnyUrl, BaseModel
from typing_extensions import Self, override

from docling.backend.abstract_backend import (
    DeclarativeDocumentBackend,
)
from docling.backend.utils.captions import add_empty_owner
from docling.backend.utils.hyperlink import parse_hyperlink
from docling.backend.utils.image import normalize_image_for_png
from docling.backend.utils.image_resource_loader import ImageResourceLoader
from docling.backend.utils.table_spans import (
    MAX_COLSPAN,
    MAX_ROWSPAN,
    clamp_span,
    table_width,
)
from docling.datamodel.backend_options import HTMLBackendOptions
from docling.datamodel.base_models import FormatToMimeType, InputFormat
from docling.datamodel.document import InputDocument
from docling.exceptions import DocumentLoadError, OperationNotAllowed
from docling.utils.code_language import (
    _HINT_PREFIXES,
    detect_code_language,
    normalize_code_language,
)
from docling.utils.image_utils import check_image_pixels, open_image

_BS4_AVAILABLE: bool = False
_BS4_IMPORT_ERROR: ImportError | None = None
try:  # pragma: no cover - import-time guard
    from bs4 import BeautifulSoup, NavigableString, PageElement, Tag
    from bs4.dammit import EncodingDetector
    from bs4.element import PreformattedString

    _BS4_AVAILABLE = True
except ImportError as e:  # pragma: no cover - import-time guard
    _BS4_IMPORT_ERROR = e

_INSTALL_HINT = (
    "The 'beautifulsoup4' package is required to process HTML files. "
    "Install it with `pip install 'docling-slim[format-html]'`."
)

_log = logging.getLogger(__name__)

# Response headers not forwarded when serving a fetched resource to the browser:
# the body is already decoded and complete, so encoding/length/range framing
# from the origin server no longer applies.
_BROWSER_DROPPED_RESPONSE_HEADERS: Final = {
    "connection",
    "content-encoding",
    "content-length",
    "content-range",
    "keep-alive",
    "transfer-encoding",
}


@cache
def _warn_headers_without_origin() -> None:
    _log.warning(
        "HTMLBackendOptions.headers are configured but no origin is allowed to "
        "receive them, so they are not sent. Headers go to the source document's "
        "origin by default; set HTMLBackendOptions.headers_allowed_origins to "
        "send them to other origins."
    )


# Sentinel character for explicit line breaks from <br> tags
# Using Unicode Private Use Area to avoid conflicts with actual content
_BR_SENTINEL = "\ue000"

# The quotation marks that the default style sheet of a browser gives <q>
# (`quotes: auto`), from the CLDR data of the language: the outer pair, then
# the pair for a quotation nested in it. The key is the primary language subtag.
_QuotationMarks = tuple[tuple[str, str], tuple[str, str]]
_Q_QUOTATION_MARKS_EN: Final[_QuotationMarks] = (
    ("\u201c", "\u201d"),
    ("\u2018", "\u2019"),
)
_Q_QUOTATION_MARKS_BY_LANG: Final[dict[str, _QuotationMarks]] = {
    "cs": (("\u201e", "\u201c"), ("\u201a", "\u2018")),
    "de": (("\u201e", "\u201c"), ("\u201a", "\u2018")),
    "el": (("\u00ab", "\u00bb"), ("\u201c", "\u201d")),
    "en": _Q_QUOTATION_MARKS_EN,
    "es": (("\u00ab", "\u00bb"), ("\u201c", "\u201d")),
    "fr": (("\u00ab", "\u00bb"), ("\u00ab", "\u00bb")),
    "it": (("\u00ab", "\u00bb"), ("\u201c", "\u201d")),
    "ja": (("\u300c", "\u300d"), ("\u300e", "\u300f")),
    "nl": (("\u2018", "\u2019"), ("\u201c", "\u201d")),
    "pl": (("\u201e", "\u201d"), ("\u00ab", "\u00bb")),
    "pt": (("\u201c", "\u201d"), ("\u2018", "\u2019")),
    "ru": (("\u00ab", "\u00bb"), ("\u201e", "\u201c")),
    "sv": (("\u201d", "\u201d"), ("\u2019", "\u2019")),
    "uk": (("\u00ab", "\u00bb"), ("\u201e", "\u201c")),
    "zh": (("\u201c", "\u201d"), ("\u2018", "\u2019")),
}


def _q_quotation_marks(q: Tag) -> _QuotationMarks:
    """Return the quotation marks for the language of a <q> element.

    The language comes from the nearest `lang` (or `xml:lang`, for XHTML)
    attribute on the element or an ancestor. An unknown or missing language
    gets English marks.
    """
    for element in (q, *q.parents):
        lang = element.get("lang", element.get("xml:lang"))
        if lang is not None:
            primary = str(lang).strip().lower().split("-")[0]
            return _Q_QUOTATION_MARKS_BY_LANG.get(primary, _Q_QUOTATION_MARKS_EN)
    return _Q_QUOTATION_MARKS_EN


def _parse_html(markup: bytes) -> BeautifulSoup:
    """Parse HTML, reading bytes that declare no encoding as UTF-8 when they are UTF-8.

    When the bytes declare no encoding (no ``<meta charset>``), BeautifulSoup asks
    a statistical detector first and tries UTF-8 last. On short text the detector
    can pick another encoding, so valid UTF-8 comes out as garbled text. UTF-8 is
    the likely encoding of such a page. Bytes that are not valid UTF-8 still go to
    the detector. So do bytes with a NUL byte, such as UTF-16 text, which can be
    valid UTF-8 only by accident.
    """
    encoding: Optional[str] = None
    if (
        b"\x00" not in markup
        and EncodingDetector.find_declared_encoding(markup, is_html=True) is None
    ):
        try:
            markup.decode("utf-8")
        except UnicodeDecodeError:
            pass
        else:
            encoding = "utf-8"
    return BeautifulSoup(markup, "html.parser", from_encoding=encoding)


def _resolve_line_breaks(text: str) -> str:
    """Replace the sentinels of <br> tags with a line break.

    For text that is one paragraph (heading, caption, list item): consecutive <br>
    tags give one line break. Never trims: it also runs on single inline runs, whose
    edge whitespace is the run boundary. Callers trim the block edges themselves.
    """
    return re.sub(rf" *{_BR_SENTINEL}[ {_BR_SENTINEL}]*", "\n", text)


# Any run of whitespace in normal HTML flow renders as a single space. The sentinel is not
# whitespace, so an explicit <br> survives the collapse.
_WHITESPACE_RUN: Final = re.compile(r"\s+")

DEFAULT_IMAGE_WIDTH = 128
DEFAULT_IMAGE_HEIGHT = 128
_MHTML_SYNTHETIC_BASE = "thismessage:/"

# Text-bearing block tags whose text is separated from surrounding inline text
_TEXT_BLOCK_TAGS: Final = {"p", "li", "th", "td"}


# Tags that initiate distinct Docling items
_BLOCK_TAGS: Final = {
    "address",
    "details",
    "dl",
    "figure",
    "footer",
    "img",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "ol",
    "p",
    "pre",
    "signature",
    "stamp",
    "summary",
    "table",
    "ul",
}

# Block-level elements that should not appear inside <p>
_PARA_BREAKERS = {
    "address",
    "article",
    "aside",
    "blockquote",
    "div",
    "dl",
    "fieldset",
    "figcaption",
    "figure",
    "footer",
    "form",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "hr",
    "main",
    "nav",
    "ol",
    "ul",
    "li",
    "p",  # <p> inside <p> also forces closing
    "pre",
    "section",
    "table",
    "thead",
    "tbody",
    "tfoot",
    "tr",
    "td",
}

# HTML table row-group elements that wrap <tr> children.
_TABLE_SECTION_TAGS: Final = frozenset({"thead", "tbody", "tfoot"})

# Elements whose end tag may be omitted, mapped to (ancestors that a new
# element implicitly closes, ancestors that stop the search).
_IMPLIED_END_TAGS: Final = {
    "li": ({"li"}, {"ul", "ol", "menu"}),
    "dt": ({"dt", "dd"}, {"dl"}),
    "dd": ({"dt", "dd"}, {"dl"}),
    "td": ({"td", "th"}, {"tr", "table"}),
    "th": ({"td", "th"}, {"tr", "table"}),
    "tr": ({"tr", "td", "th", "colgroup"}, {"table"} | _TABLE_SECTION_TAGS),
    "colgroup": ({"colgroup"}, {"table"}),
    **dict.fromkeys(
        _TABLE_SECTION_TAGS, (_TABLE_SECTION_TAGS | {"colgroup"}, {"table"})
    ),
}

_LIST_TAGS: Final = frozenset({"ul", "ol", "dl"})
_LIST_AND_TABLE_TAGS: Final = _LIST_TAGS | frozenset({"table"})

_CODE_TAG_SET: Final = {"code", "kbd", "samp"}

_FORMAT_TAG_MAP: Final = {
    "b": {"bold": True},
    "strong": {"bold": True},
    "i": {"italic": True},
    "em": {"italic": True},
    "var": {"italic": True},
    # "mark",
    # "small",
    "s": {"strikethrough": True},
    "del": {"strikethrough": True},
    # Not in HTML5, but browsers still render it and old pages use it.
    "strike": {"strikethrough": True},
    "u": {"underline": True},
    "ins": {"underline": True},
    "sub": {"script": Script.SUB},
    "sup": {"script": Script.SUPER},
    **{k: {} for k in _CODE_TAG_SET},
}

_DATA_DOCLING_ID_ATTR: Final = "data-docling-id"
_FORM_CONTAINER_CLASS: Final = "form_region"
_ROW_SECTION_CLASS: Final = "row_section"
_FORM_KEY_ID_RE: Final = re.compile(r"^key(?P<key_id>[A-Za-z0-9]+)$")
_FORM_MARKER_ID_RE: Final = re.compile(r"^key(?P<key_id>[A-Za-z0-9]+)_marker$")
_FORM_VALUE_ID_RE: Final = re.compile(
    r"^key(?P<key_id>[A-Za-z0-9]+)_value(?P<value_id>[A-Za-z0-9]+)$"
)
# The `start` attribute of an `<ol>`, by the HTML rules for parsing integers:
# leading ASCII whitespace, an optional plus sign, and ASCII digits.
_OL_START_RE: Final = re.compile(r"[ \t\n\f\r]*\+?(?P<digits>[0-9]+)")
_OL_START_MAX: Final = 2**31 - 1


def _parse_ol_start(value: str) -> Optional[int]:
    """Parse the `start` attribute of an `<ol>`.

    The value follows the HTML rules for parsing integers: only ASCII digits are
    accepted and any text after the digits is ignored, e.g. `"3."` gives 3.
    Negative numbers are not supported as list markers.

    Args:
        value: The value of the `start` attribute.

    Returns:
        The start number, or `None` if the value is not a valid start number or
        exceeds the 32-bit integer range, as in browsers.
    """
    match = _OL_START_RE.match(value)
    if match is None:
        return None
    digits = match.group("digits").lstrip("0")
    if len(digits) > len(str(_OL_START_MAX)):
        return None
    start = int(digits or "0")
    return start if start <= _OL_START_MAX else None


class _TableRow(NamedTuple):
    """A row of an HTML table that takes part in the table grid.

    Attributes:
        element: The `<tr>` element.
        cells: The `<td>` and `<th>` children of the row.
        column_header: Whether the row holds column headers only.
        row_header: Whether the row holds row headers only.
        grid_row: The row of the grid where the row starts.
    """

    element: Tag
    cells: list[Tag]
    column_header: bool
    row_header: bool
    grid_row: int


def _max_table_columns(num_rows: int) -> int:
    """Return the widest grid that keeps a table within the grid cell limit.

    `TableData` rejects a table that needs more cells than
    `settings.max_table_cells`, so the width of a table is bounded by the rows
    it has.

    Args:
        num_rows: The number of rows of the table.

    Returns:
        The largest number of columns the table can have.
    """
    return max(settings.max_table_cells // max(num_rows, 1), 1)


def _has_descendant_named(tag: Tag, names: set[str]) -> bool:
    """Return whether an element inside `tag` has one of the given names.

    This gives the same answer as `tag.find(list(names)) is not None`, but
    `find()` builds a `SoupStrainer` on every call. On the small subtree of a
    single element that costs more than the search itself, and the backend
    runs such checks once per element.

    Args:
        tag: The element whose descendants are searched.
        names: The tag names to look for.

    Returns:
        True if a descendant element has one of the names.
    """
    return any(isinstance(node, Tag) and node.name in names for node in tag.descendants)


def _mathml_tex(tag: Tag) -> str:
    """Return the TeX of a MathML ``<math>`` element.

    The TeX annotation wins, then the ``alttext`` attribute, then the shown text of
    the MathML without its annotations.
    """
    for annotation in tag.find_all("annotation"):
        encoding = str(annotation.get("encoding", "")).lower()
        if encoding in {"application/x-tex", "application/x-latex", "text/x-tex"}:
            return annotation.get_text().strip()
    alttext = tag.get("alttext")
    if isinstance(alttext, str) and alttext.strip():
        return alttext.strip()
    return "".join(
        text
        for text in tag.find_all(string=True)
        if not any(
            isinstance(parent, Tag) and parent.name in {"annotation", "annotation-xml"}
            for parent in text.parents
        )
    ).strip()


def _formula_tex(tag: Tag) -> Optional[str]:
    """The TeX of a formula tag, or None if the tag is not a formula.

    A formula is a MathML ``<math>`` element, or a ``<span>`` with the TeX in its
    ``data-math-tex`` attribute.
    """
    if tag.name == "math":
        return _mathml_tex(tag)
    tex = tag.get("data-math-tex") if tag.name == "span" else None
    if isinstance(tex, str) and tex.strip():
        return tex.strip()
    return None


_CUSTOM_CHECKBOX_CLASSES: Final = {"checkbox", "checkbox-box", "checkbox-input"}
_CHECKBOX_MARK_TEXTS: Final = {"x", "✓", "✔", "☑"}
_CHECKBOX_CONTAINER_CLASSES: Final = {
    "checkbox-container",
    "checkbox-item",
    "checkbox-option",
    "option",
}
_INLINE_HTML_TAGS: Final = {
    "a",
    "abbr",
    "b",
    "bdi",
    "bdo",
    "cite",
    "code",
    "data",
    "dfn",
    "em",
    "i",
    "kbd",
    "label",
    "mark",
    "math",
    "q",
    "s",
    "samp",
    "small",
    "span",
    "strike",
    "strong",
    "sub",
    "sup",
    "u",
    "var",
}


@dataclass(frozen=True)
class _RenderedBBox:
    page_no: int
    bbox: BoundingBox


@dataclass
class _ExtractedFormValue:
    tag: Tag
    order: int
    orig: str
    text: str
    prov: Optional[ProvenanceItem]
    kind: Literal["read_only", "fillable"] = "read_only"
    checkbox_label: Optional[DocItemLabel] = None
    consumed_label_tag_obj_ids: set[int] = dataclass_field(default_factory=set)
    checkbox_label_tags: list[Tag] = dataclass_field(default_factory=list)


@dataclass
class _ExtractedFormMarker:
    tag: Tag
    order: int
    orig: str
    text: str
    prov: Optional[ProvenanceItem]


@dataclass
class _ExtractedFormText:
    tag: Tag
    order: int
    orig: str
    text: str
    prov: Optional[ProvenanceItem]
    label: DocItemLabel = DocItemLabel.TEXT


@dataclass
class _ExtractedFormField:
    key_tag: Optional[Tag]
    key_order: int
    key_orig: str
    key_text: str
    key_prov: Optional[ProvenanceItem]
    marker: Optional[_ExtractedFormMarker]
    values: list[_ExtractedFormValue]
    extra_texts: list[_ExtractedFormText] = dataclass_field(default_factory=list)


@dataclass
class _ExtractedFormRegion:
    fields: list[_ExtractedFormField]
    consumed_tag_ids: set[str]


class _Context(BaseModel):
    list_ordered_flag_by_ref: dict[str, bool] = {}
    list_start_by_ref: dict[str, int] = {}


class AnnotatedText(BaseModel):
    text: str
    hyperlink: Union[AnyUrl, Path, None] = None
    formatting: Union[Formatting, None] = None
    code: bool = False
    formula: bool = False
    source_tag_id: Optional[str] = None

    @property
    def text_label(self) -> DocItemLabel:
        return DocItemLabel.FORMULA if self.formula else DocItemLabel.TEXT


class AnnotatedTextList(list):
    def to_single_text_element(self) -> AnnotatedText:
        current_text = ""
        current_code = False
        current_source_tag_id = None
        # The single element can only keep a formatting or a hyperlink that
        # applies to all of its text, e.g. not the link of one word in a heading.
        text_runs = [at for at in self if at.text.strip()]
        current_f = text_runs[0].formatting if text_runs else None
        if any(at.formatting != current_f for at in text_runs):
            current_f = None
        current_h = text_runs[0].hyperlink if text_runs else None
        if any(at.hyperlink != current_h for at in text_runs):
            current_h = None
        for at in self:
            t = at.text
            c = at.code
            s = at.source_tag_id
            # Boundary whitespace is already in the run text: concatenate it as it is.
            current_text += t
            if s is not None and current_source_tag_id is None:
                current_source_tag_id = s
            elif (
                s is not None
                and current_source_tag_id is not None
                and s != current_source_tag_id
            ):
                _log.warning(
                    "Clashing provenance tags: "
                    f"'{s}' and '{current_source_tag_id}'! "
                    f"Chose '{current_source_tag_id}'"
                )
            current_code = c if c else current_code

        return AnnotatedText(
            text=_resolve_line_breaks(current_text).strip(),
            hyperlink=current_h,
            formatting=current_f,
            code=current_code,
            source_tag_id=current_source_tag_id,
        )

    def simplify_text_elements(self) -> AnnotatedTextList:
        simplified = AnnotatedTextList()
        if not self:
            return self
        text = self[0].text
        hyperlink = self[0].hyperlink
        formatting = self[0].formatting
        code = self[0].code
        source_tag_id = self[0].source_tag_id
        for i in range(1, len(self)):
            if (
                not self[i - 1].formula
                and not self[i].formula
                and hyperlink == self[i].hyperlink
                and formatting == self[i].formatting
                and code == self[i].code
                and source_tag_id == self[i].source_tag_id
            ):
                # Same-format neighbours merge faithfully: any whitespace between them is
                # already in the run text, so a separator here would duplicate it.
                text += self[i].text
            else:
                simplified.append(
                    AnnotatedText(
                        text=text,
                        hyperlink=hyperlink,
                        formatting=formatting,
                        code=code,
                        formula=self[i - 1].formula,
                        source_tag_id=source_tag_id,
                    )
                )
                text = self[i].text
                hyperlink = self[i].hyperlink
                formatting = self[i].formatting
                code = self[i].code
                source_tag_id = self[i].source_tag_id
        if text:
            simplified.append(
                AnnotatedText(
                    text=text,
                    hyperlink=hyperlink,
                    formatting=formatting,
                    code=code,
                    formula=self[-1].formula,
                    source_tag_id=source_tag_id,
                )
            )
        return simplified

    def normalize_whitespace(self) -> AnnotatedTextList:
        """Collapse boundary whitespace across runs and trim the block edge.

        Whitespace at a run boundary collapses to exactly one space, and the space stays
        where the source has it first: at the end of the run before the boundary, as in
        `<b>scale </b>describes`; in a whitespace-only run, as in `<b>b</b> <i>c</i>`,
        where it is a run of its own; or at the start of the run after it, as in
        `<b>scale</b> describes`. A whitespace-only run between two runs with the same
        formatting and link joins them, as in `<b>All</b> <b>bold</b>`. Code and formula
        runs never get boundary whitespace: the space then goes to the next place in that
        order, or to a plain run of its own.
        The block's outer edges are trimmed once, here, so no downstream emitter needs to
        strip anything. Do not use it for preformatted content, where every space and
        newline is significant.

        Returns:
            A new list with the normalized runs.
        """

        def takes_space(run: AnnotatedText) -> bool:
            return not (run.code or run.formula)

        def same_kind(left: AnnotatedText, right: AnnotatedText) -> bool:
            return (left.formatting, left.hyperlink, left.code, left.formula) == (
                right.formatting,
                right.hyperlink,
                right.code,
                right.formula,
            )

        kept: AnnotatedTextList = AnnotatedTextList()
        # Where the pending boundary space is in the source: "left" (the end of the last
        # kept run), "run" (a whitespace-only run, in `space_run`) or "right".
        space_at: Optional[str] = None
        space_run: Optional[AnnotatedText] = None
        for at in self:
            if not at.text:
                continue
            core = at.text.strip()
            if not core:
                if space_at is None:
                    space_at, space_run = "run", at
                continue
            if space_at is None and at.text[:1].isspace():
                space_at = "right"
            if space_at is not None and kept:
                left = kept[-1]
                sides = {"left": ("left", "right"), "right": ("right", "left")}
                bridges = space_at == "run" and same_kind(left, at)
                for place in (
                    *sides.get(space_at, ("left",) if bridges else ()),
                    "run",
                ):
                    if place == "left" and takes_space(left):
                        kept[-1] = left.model_copy(update={"text": left.text + " "})
                    elif place == "right" and takes_space(at):
                        core = " " + core
                    elif place == "run":
                        if space_run is not None and takes_space(space_run):
                            kept.append(space_run.model_copy(update={"text": " "}))
                        else:
                            kept.append(
                                AnnotatedText(text=" ", source_tag_id=at.source_tag_id)
                            )
                    else:
                        continue
                    break
            # A trailing space is only significant if something follows; the loop ending here
            # leaves it dropped, which is the block-edge trim.
            space_at = "left" if at.text[-1:].isspace() else None
            space_run = None
            kept.append(at.model_copy(update={"text": core}))
        return kept

    def split_by_newline(self) -> list[Self]:
        """Split text elements on multiple consecutive line breaks (from <br> tags).

        Single <br> tags are converted to newline characters (\n) within the same paragraph.
        Multiple consecutive <br> tags (2+) create new paragraphs.
        Regular newlines from HTML source formatting have already been
        normalized to spaces during text extraction.
        """
        super_list: list[Self] = []
        active_annotated_text_list = AnnotatedTextList()
        double_sentinel = _BR_SENTINEL + _BR_SENTINEL

        for el in self:
            if _BR_SENTINEL not in el.text:
                active_annotated_text_list.append(el)
                continue

            # Split on 2+ consecutive sentinels (paragraph breaks)
            sub_texts = el.text.split(double_sentinel)

            for i, text in enumerate(sub_texts):
                # Replace single sentinels with \n and strip spaces around newlines
                text = text.replace(_BR_SENTINEL, "\n")
                text = re.sub(r" *\n *", "\n", text)

                sub_el = deepcopy(el)
                sub_el.text = text
                active_annotated_text_list.append(sub_el)

                # Create new paragraph after each segment except the last
                if i < len(sub_texts) - 1:
                    super_list.append(active_annotated_text_list)
                    active_annotated_text_list = AnnotatedTextList()
        if active_annotated_text_list:
            super_list.append(active_annotated_text_list)
        return super_list


class HTMLDocumentBackend(DeclarativeDocumentBackend):
    @override
    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: Union[BytesIO, Path],
        options: Optional[HTMLBackendOptions] = None,
    ):
        if not _BS4_AVAILABLE:
            raise ImportError(_INSTALL_HINT) from _BS4_IMPORT_ERROR
        if options is None:
            options = HTMLBackendOptions()
        super().__init__(in_doc, path_or_stream, options)
        self.options: HTMLBackendOptions
        self.soup: Optional[BeautifulSoup] = None
        self.path_or_stream: Union[BytesIO, Path] = path_or_stream
        configured_base_path: Optional[str] = (
            str(options.source_uri) if options.source_uri is not None else None
        )
        self.base_path = configured_base_path
        self._mhtml_resources: dict[str, bytes] | None = None
        self._image_loader = ImageResourceLoader(
            enable_local_fetch=options.enable_local_fetch,
            enable_remote_fetch=options.enable_remote_fetch,
            max_image_data_base64_bytes=options.max_image_data_base64_bytes,
            max_remote_image_bytes=options.max_remote_image_bytes,
            max_image_pixels=options.max_image_pixels,
            max_redirects=options.max_redirects,
            headers=options.headers,
            header_origins=self._get_header_origins(options, configured_base_path),
        )

        # Initialize the parents for the hierarchy
        self.max_levels = 10
        self.level = 0
        self.parents: dict[int, Optional[Union[DocItem, GroupItem]]] = {}
        self.ctx = _Context()
        self._disable_inline_group_depth: int = 0
        for i in range(self.max_levels):
            self.parents[i] = None
        self.hyperlink: Union[AnyUrl, Path, None] = None
        self.format_tags: list[str] = []
        self._raw_html_bytes: Optional[bytes] = None
        self._rendered_html: Optional[str] = None
        self._rendered_bbox_by_id: dict[str, _RenderedBBox] = {}
        self._rendered_text_bbox_by_id: dict[str, _RenderedBBox] = {}
        self._rendered_page_images: list[Image.Image] = []
        self._rendered_page_size: Optional[Size] = None
        self._suppressed_tag_ids_stack: list[set[str]] = []
        self._suppressed_tag_obj_ids_stack: list[set[int]] = []
        self._form_fields_by_key_id_stack: list[dict[str, _ExtractedFormField]] = []
        self._tag_name_by_docling_id_cache: dict[str, str] = {}
        self._generated_html_id_counter: int = 0
        self._render_visibility_cache: dict[int, bool] = {}
        self._captioned_figure_ids: set[int] = set()
        self._figure_owners: list[FloatingItem | None] = []

        try:
            raw = (
                path_or_stream.getvalue()
                if isinstance(path_or_stream, BytesIO)
                else Path(path_or_stream).read_bytes()
            )
            if self.input_format == InputFormat.MHTML:
                if options.render_page:
                    raise DocumentLoadError(
                        "Browser rendering is not supported for MHTML input."
                    )
                raw, resources, root_location = self._parse_mhtml(
                    raw, configured_base_path
                )
                self._mhtml_resources = resources
                self.base_path = root_location or configured_base_path
            self._raw_html_bytes = raw
            self.soup = _parse_html(raw)
        except DocumentLoadError:
            raise
        except Exception as e:
            raise DocumentLoadError(
                "Could not initialize HTML backend for file with "
                f"hash {self.document_hash}."
            ) from e

    @override
    def is_valid(self) -> bool:
        return self.soup is not None

    @classmethod
    @override
    def supports_pagination(cls) -> bool:
        return False

    @override
    def unload(self):
        if isinstance(self.path_or_stream, BytesIO):
            self.path_or_stream.close()
        self.path_or_stream = None

    @classmethod
    @override
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.HTML, InputFormat.MHTML}

    @staticmethod
    def _normalize_content_id(value: str) -> str:
        """Normalize a Content-ID value to a canonical ``cid:<id>`` string."""
        content_id = value.strip()
        if content_id.lower().startswith("cid:"):
            content_id = content_id[4:]
        return f"cid:{content_id.strip('<>').casefold()}"

    @staticmethod
    def _mime_children(message: Message) -> list[Message]:
        """Return the direct child parts of a multipart MIME message."""
        payload = message.get_payload()
        if not isinstance(payload, list):
            return []
        return [part for part in payload if isinstance(part, Message)]

    @classmethod
    def _find_html_root(cls, root_entity: Message) -> Message | None:
        """Return the HTML part from a root entity, descending into multipart/alternative."""
        if root_entity.get_content_type().lower() == "text/html":
            return root_entity
        if root_entity.get_content_type().lower() != "multipart/alternative":
            return None

        for part in reversed(cls._mime_children(root_entity)):
            if html_part := cls._find_html_root(part):
                return html_part
        return None

    @classmethod
    def _find_mhtml_root(cls, message: Message) -> tuple[Message, Message]:
        """Locate the multipart/related scope and its HTML root part.

        Returns:
            A tuple of ``(related_scope, html_root_part)``. For bare HTML
            input (no multipart/related wrapper) both elements are the same
            message object.

        Raises:
            ValueError: If no valid HTML root can be identified.
        """
        related_scope = next(
            (
                part
                for part in message.walk()
                if part.get_content_type().lower() == "multipart/related"
            ),
            None,
        )
        if related_scope is None:
            if message.get_content_type().lower() == "text/html":
                return message, message
            raise ValueError("MHTML input has no multipart/related root.")

        children = cls._mime_children(related_scope)
        if not children:
            raise ValueError("The MHTML multipart/related root is empty.")

        start = related_scope.get_param("start", header="content-type")
        if start:
            target_id = cls._normalize_content_id(str(start))
            root_entity = next(
                (
                    part
                    for part in children
                    if part.get("Content-ID") is not None
                    and cls._normalize_content_id(str(part.get("Content-ID")))
                    == target_id
                ),
                None,
            )
            if root_entity is None:
                raise ValueError("The MHTML start part was not found.")
        else:
            root_entity = children[0]

        root_part = cls._find_html_root(root_entity)
        if root_part is None:
            raise ValueError("The MHTML root entity has no HTML representation.")
        return related_scope, root_part

    @staticmethod
    def _decode_mime_payload(part: Message) -> bytes:
        """Decode the transfer encoding of a MIME part and return raw bytes."""
        payload = part.get_payload(decode=True)
        return payload if isinstance(payload, bytes) else b""

    @classmethod
    def _decode_mhtml_html(cls, part: Message) -> bytes:
        """Decode the transfer encoding and re-encode the HTML payload as UTF-8.

        Note:
            Re-encoding to UTF-8 does not strip or update any ``<meta charset>``
            or ``Content-Type`` meta tags inside the HTML. If the document declares
            a non-UTF-8 charset internally, BeautifulSoup may attempt to re-decode
            the already-UTF-8 bytes using that charset, which can produce corrupted
            text. Stripping the meta charset declaration before passing the bytes to
            the parser would fix this but is left as a future improvement.
        """
        payload = cls._decode_mime_payload(part)
        charset = part.get_content_charset()
        if not charset:
            return payload
        try:
            return payload.decode(charset, errors="replace").encode("utf-8")
        except LookupError:
            return payload

    @staticmethod
    def _mhtml_local_path(value: str) -> str | None:
        """Return a filesystem spelling for local paths and file URIs."""
        value = value.strip()
        parsed = urlparse(value)
        if parsed.scheme.lower() == "file":
            path = unquote(parsed.path)
            if parsed.netloc and parsed.netloc.lower() != "localhost":
                path = f"//{parsed.netloc}{path}"
            if re.match(r"^/[A-Za-z]:[/\\]", path):
                path = path[1:]
            return path
        if ImageResourceLoader.is_local_path(value):
            return value
        return None

    @staticmethod
    def _is_windows_absolute_path(value: str) -> bool:
        """Return True if the path string is a Windows absolute path."""
        return PureWindowsPath(value).is_absolute()

    @classmethod
    def _resolve_confined_local_root(
        cls, root_location: str, configured_base: str
    ) -> str | None:
        """Resolve a MIME root without leaving the source document directory."""
        source = cls._mhtml_local_path(configured_base)
        root = cls._mhtml_local_path(root_location)
        if source is None or root is None:
            return None

        if cls._is_windows_absolute_path(source):
            if Path(root).is_absolute() and not cls._is_windows_absolute_path(root):
                return None
            source_dir = ntpath.dirname(ntpath.normpath(source))
            candidate = ntpath.normpath(
                root
                if cls._is_windows_absolute_path(root)
                else ntpath.join(source_dir, root)
            )
            try:
                common = ntpath.commonpath([source_dir, candidate])
            except ValueError:
                return None
            if ntpath.normcase(common) != ntpath.normcase(source_dir):
                return None
            return candidate

        if cls._is_windows_absolute_path(root):
            return None
        source_path = Path(source).resolve()
        source_dir_path = source_path.parent
        root_path = Path(root)
        candidate_path = (
            root_path.resolve()
            if root_path.is_absolute()
            else (source_dir_path / root_path).resolve()
        )
        if not candidate_path.is_relative_to(source_dir_path):
            return None
        return str(candidate_path)

    @staticmethod
    def _join_mhtml_location(base: str, location: str) -> str:
        """Resolve a location relative to base, handling all MHTML URI schemes."""
        location = location.strip()
        location_is_local = HTMLDocumentBackend._mhtml_local_path(location) is not None
        if (not location_is_local and urlparse(location).scheme) or location.startswith(
            "//"
        ):
            return location
        if base.startswith(_MHTML_SYNTHETIC_BASE):
            base_path = urlparse(base).path
            safe_location = location.replace("\\", "/")
            joined_path = posixpath.normpath(
                posixpath.join(posixpath.dirname(base_path), safe_location)
            )
            joined_path = f"/{joined_path.lstrip('/')}"
            return f"thismessage:{joined_path}"

        base_local = HTMLDocumentBackend._mhtml_local_path(base)
        location_local = HTMLDocumentBackend._mhtml_local_path(location)
        if base_local is not None and location_local is not None:
            if HTMLDocumentBackend._is_windows_absolute_path(base_local):
                return ntpath.normpath(
                    ntpath.join(ntpath.dirname(base_local), location_local)
                )
            return posixpath.normpath(
                posixpath.join(posixpath.dirname(base_local), location_local)
            )
        return urljoin(base, location)

    @classmethod
    def _resolve_mhtml_base(
        cls, root_location: str | None, configured_base: str | None
    ) -> str:
        """Derive the effective base URL for resolving MHTML resource references.

        Prefers the root part's Content-Location, falling back to the caller-supplied
        base or the synthetic ``thismessage:/`` origin for archives with no real URL.
        Local roots that would escape the source document's directory are remapped to
        the synthetic base to prevent filesystem traversal.
        """
        if not root_location:
            return configured_base or _MHTML_SYNTHETIC_BASE

        root_location = root_location.strip()
        if root_location.startswith("//"):
            return f"https:{root_location}"
        if ImageResourceLoader.is_remote_url(root_location):
            return root_location

        local_root = cls._mhtml_local_path(root_location)
        if local_root is not None and configured_base:
            if ImageResourceLoader.is_remote_url(configured_base):
                if not ImageResourceLoader.is_absolute_path(local_root):
                    return urljoin(configured_base, local_root)
            elif confined_root := cls._resolve_confined_local_root(
                local_root, configured_base
            ):
                return confined_root

        if local_root is not None:
            return cls._join_mhtml_location(_MHTML_SYNTHETIC_BASE, local_root)
        if urlparse(root_location).scheme:
            return root_location

        return cls._join_mhtml_location(_MHTML_SYNTHETIC_BASE, root_location)

    @classmethod
    def _collect_mhtml_resources(
        cls, related_scope: Message, effective_base: str
    ) -> dict[str, bytes]:
        """Build a lookup map of embedded image resources keyed by location and cid.

        Only image parts are collected; non-image resources (CSS, fonts, scripts)
        are intentionally ignored since the HTML backend strips those tags.
        """
        resources: dict[str, bytes] = {}
        for part in related_scope.walk():
            if part.is_multipart() or part.get_content_maintype().lower() != "image":
                continue
            payload = cls._decode_mime_payload(part)
            if not payload:
                continue

            content_location = part.get("Content-Location")
            if content_location is not None:
                location = str(content_location).strip()
                resources.setdefault(location, payload)
                resources.setdefault(
                    cls._join_mhtml_location(effective_base, location), payload
                )

            content_id = part.get("Content-ID")
            if content_id is not None:
                resources.setdefault(
                    cls._normalize_content_id(str(content_id)), payload
                )
        return resources

    @classmethod
    def _parse_mhtml(
        cls, raw: bytes, configured_base: str | None
    ) -> tuple[bytes, dict[str, bytes], str]:
        """Parse an MHTML archive and extract the HTML root, image resources, and base URL.

        Args:
            raw: Raw bytes of the MHTML archive.
            configured_base: Caller-supplied base path or URL (e.g. from
                ``HTMLBackendOptions.source_uri``), used to resolve local roots.

        Returns:
            A tuple of ``(html_bytes, resources, effective_base)`` where
            ``resources`` maps location keys to raw image bytes and
            ``effective_base`` is the resolved base URL for further reference
            resolution.

        Raises:
            ValueError: If the input cannot be parsed as a valid MHTML document.
        """
        message = BytesParser(policy=policy.default).parsebytes(raw)
        if message.get("Content-Type") is None:
            raise ValueError("MHTML input has no MIME Content-Type header.")

        related_scope, root_part = cls._find_mhtml_root(message)
        html_bytes = cls._decode_mhtml_html(root_part)
        if not html_bytes.strip():
            raise ValueError("The MHTML HTML root part is empty.")

        root_header = root_part.get("Content-Location")
        root_location = str(root_header).strip() if root_header else None
        effective_base = cls._resolve_mhtml_base(root_location, configured_base)
        resources = cls._collect_mhtml_resources(related_scope, effective_base)
        return html_bytes, resources, effective_base

    @override
    def convert(self) -> DoclingDocument:
        _log.debug("Starting HTML conversion...")
        if not self.is_valid():
            raise RuntimeError("Invalid HTML document.")

        origin = DocumentOrigin(
            filename=self.file.name or "file",
            mimetype=FormatToMimeType[self.input_format][0],
            binary_hash=self.document_hash,
        )
        doc = DoclingDocument(name=self.file.stem or "file", origin=origin)

        if cast(HTMLBackendOptions, self.options).render_page:
            self._render_with_browser()
            if self._rendered_html:
                self.soup = BeautifulSoup(self._rendered_html, "html.parser")

        if self._rendered_page_images and self._rendered_page_size:
            render_dpi = cast(HTMLBackendOptions, self.options).render_dpi
            for page_no, page_image in enumerate(self._rendered_page_images, start=1):
                doc.add_page(
                    page_no=page_no,
                    size=self._rendered_page_size,
                    image=ImageRef.from_pil(image=page_image, dpi=render_dpi),
                )

        assert self.soup is not None
        # set the title as furniture, since it is part of the document metadata
        title = self.soup.title
        if title and self.options.add_title:
            title_text = title.get_text(separator=" ", strip=True)
            title_clean = HTMLDocumentBackend._clean_unicode(title_text)
            doc.add_title(
                text=title_clean,
                orig=title_text,
                content_layer=ContentLayer.FURNITURE,
            )
        # remove the tags whose content is never rendered: script and style hold
        # metadata, noscript only applies when scripting is disabled, and the
        # content of a template is an inert fragment until a script clones it. A
        # template that declares a shadow root with `shadowrootmode` is the
        # exception: the parser attaches its content to the host element and
        # browsers render it. Any other value leaves the template inert, and the
        # old `shadowroot` attribute is inert in current browsers.
        for tag in self.soup(["script", "noscript", "style", "template"]):
            if tag.decomposed:
                # A template earlier in the list already removed this tag.
                continue
            if tag.name == "template" and str(
                tag.get("shadowrootmode", "")
            ).lower() in {
                "open",
                "closed",
            }:
                continue
            tag.decompose()
        # remove any hidden tag
        for tag in self.soup(hidden=True):
            tag.decompose()
        HTMLDocumentBackend._close_implied_end_tags(self.soup)
        # fix flow content that is not permitted inside <p>
        HTMLDocumentBackend._fix_invalid_paragraph_structure(self.soup)

        content = self.soup.body or self.soup

        # normalize <br> tags - use sentinel to distinguish from source newlines
        for text_node in content.find_all(string=True):
            if _BR_SENTINEL in text_node:
                text_node.replace_with(text_node.replace(_BR_SENTINEL, ""))
        for br in content("br"):
            br.replace_with(NavigableString(_BR_SENTINEL))

        # A browser renders the quotation marks of <q> from CSS (open-quote and
        # close-quote), so the markup does not hold them. Add them as text.
        for q in content("q"):
            marks = _q_quotation_marks(q)
            depth = min(len(q.find_parents("q")), len(marks) - 1)
            open_mark, close_mark = marks[depth]
            q.insert(0, NavigableString(open_mark))
            q.append(NavigableString(close_mark))

        # Furniture before the first heading rule, except for headers in tables and lists
        self._render_visibility_cache.clear()
        header = None
        # Find all headers first
        all_headers = content.find_all(["h1", "h2", "h3", "h4", "h5", "h6"])
        # Skip headers that become cell or list item text, or that the walk skips
        # as hidden: they never switch the layer back to body. The walk does not
        # check `content` itself or its ancestors, so stop there.
        clean_headers = [
            h
            for h in all_headers
            if not self._is_header_in_cell_or_item(h)
            and not any(
                self._is_suppressed_tag(tag)
                for tag in takewhile(lambda t: t is not content, (h, *h.parents))
            )
        ]
        # Pick the first header from the remaining
        if len(clean_headers):
            header = clean_headers[0]
        # Set starting content layer
        self.content_layer = (
            ContentLayer.BODY
            if (not self.options.infer_furniture) or (header is None)
            else ContentLayer.FURNITURE
        )
        # reset context
        self.ctx = _Context()
        self._captioned_figure_ids.clear()
        self._walk(content, doc)
        return doc

    @staticmethod
    def _is_header_in_cell_or_item(header: Tag) -> bool:
        """Whether a header is emitted as table cell or list item text.

        Headers that are direct children of <ul>/<ol> (or in a <div> there) and
        headers in <menu> items are still emitted as headers."""
        if header.find_parent(["table", "dl"]):
            return True
        item = header.find_parent("li")
        if item is None:
            return False
        parent_list = item.find_parent(["ul", "ol", "menu"])
        return parent_list is not None and parent_list.name in ("ul", "ol")

    @staticmethod
    def _get_header_origins(
        options: HTMLBackendOptions, source_uri: Optional[str]
    ) -> list[str]:
        """Return the origins that receive ``options.headers``."""
        if options.headers_allowed_origins is not None:
            origins = list(options.headers_allowed_origins)
        elif source_uri is not None and ImageResourceLoader.is_remote_url(source_uri):
            origins = [source_uri]
        else:
            origins = []
        if options.headers and not origins:
            _warn_headers_without_origin()
        return origins

    def _get_render_page_size(self) -> tuple[int, int]:
        options = cast(HTMLBackendOptions, self.options)
        width = options.render_page_width
        height = options.render_page_height
        if options.render_page_orientation == "landscape":
            width, height = height, width
        return width, height

    def _coerce_base_url(self, value: str) -> str:
        if ImageResourceLoader.is_remote_url(value) or value.lower().startswith(
            "file://"
        ):
            return value
        return Path(value).resolve().as_uri()

    def _get_browser_local_base_path(self) -> Optional[Path]:
        if isinstance(self.path_or_stream, Path):
            return self.path_or_stream.resolve()

        if self.base_path and ImageResourceLoader.is_local_path(self.base_path):
            return Path(self.base_path).resolve()

        return None

    def _is_allowed_browser_file_request(self, request_url: str) -> bool:
        local_base_path = self._get_browser_local_base_path()
        if local_base_path is not None and request_url == local_base_path.as_uri():
            return True

        if not self.options.enable_local_fetch or local_base_path is None:
            return False

        requested_path = Path(url2pathname(urlparse(request_url).path)).resolve()
        return requested_path.is_relative_to(local_base_path.parent)

    def _get_browser_request_block_reason(self, request_url: str) -> Optional[str]:
        parsed = urlparse(request_url)
        scheme = (parsed.scheme or "").lower()
        if scheme == "file":
            if self._is_allowed_browser_file_request(request_url):
                return None
            if not self.options.enable_local_fetch:
                return (
                    "local fetch is disabled "
                    "(set options.enable_local_fetch=True to allow)"
                )
            return (
                "local file access is limited to the source document directory "
                "during HTML rendering"
            )

        if scheme in {"data", "about", "blob"}:
            return None

        if ImageResourceLoader.is_remote_url(request_url):
            if self.options.enable_remote_fetch:
                return None
            return (
                "remote fetch is disabled "
                "(set options.enable_remote_fetch=True to allow)"
            )

        return f"URL scheme '{scheme or '<empty>'}' is not allowed"

    def _fulfill_remote_browser_request(
        self, route: Any, request: Any
    ) -> Optional[str]:
        """Serve a remote browser request with the image loader.

        The resource is downloaded in Python, so address validation, redirect
        handling, header scoping and the size limit are the same as for image
        fetches. Returns None once the request is fulfilled, or the reason it
        must be aborted.
        """
        if request.method != "GET":
            return f"method {request.method} is not allowed for remote requests"
        try:
            resource = self._image_loader.fetch_remote(request.url)
        except (
            OperationNotAllowed,
            ValueError,
            requests.RequestException,
            urllib3.exceptions.HTTPError,
        ) as exc:
            return str(exc)
        route.fulfill(
            status=resource.status_code,
            headers={
                name: value
                for name, value in resource.headers.items()
                if name.lower() not in _BROWSER_DROPPED_RESPONSE_HEADERS
            },
            body=resource.content,
        )
        return None

    def _is_browser_request_allowed(self, request_url: str) -> bool:
        return self._get_browser_request_block_reason(request_url) is None

    def _get_render_html_text(self) -> str:
        if self._raw_html_bytes is None:
            return ""
        # A browser reads the bytes with the encoding the document declares
        # (``<meta charset>`` or an HTTP header), so the stream we hand to
        # ``page.set_content`` has to be decoded the same way. Reuse the
        # encoding BeautifulSoup already detected for these bytes instead of
        # assuming UTF-8, which garbles every non-ASCII character of a legacy
        # encoded stream.
        encoding = (
            self.soup.original_encoding if self.soup is not None else None
        ) or "utf-8"
        return self._raw_html_bytes.decode(encoding, errors="replace")

    def _inject_base_tag(self, html_text: str, base_url: Optional[str]) -> str:
        if not base_url:
            return html_text
        soup = BeautifulSoup(html_text, "html.parser")
        if soup.head is None:
            return html_text
        if soup.head.find("base") is not None:
            return html_text
        base_tag = soup.new_tag("base", href=base_url)
        soup.head.insert(0, base_tag)
        return str(soup)

    def _pad_image(self, image: Image.Image, width: int, height: int) -> Image.Image:
        if image.width == width and image.height == height:
            return image
        canvas = Image.new("RGB", (width, height), color=(255, 255, 255))
        canvas.paste(image, (0, 0))
        return canvas

    def _render_with_browser(self) -> None:
        options = cast(HTMLBackendOptions, self.options)
        if not options.render_page:
            return

        try:
            from playwright.sync_api import sync_playwright  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Playwright is required for HTML rendering. "
                "Install it with 'pip install \"docling[htmlrender]\"' and run "
                "'playwright install'."
            ) from exc

        width, height = self._get_render_page_size()
        self._rendered_page_size = Size(width=width, height=height)

        render_url: Optional[str] = None
        render_html = self._get_render_html_text()

        if isinstance(self.path_or_stream, Path):
            render_url = self.path_or_stream.resolve().as_uri()
        elif self.base_path:
            render_html = self._inject_base_tag(
                render_html, self._coerce_base_url(self.base_path)
            )

        # Main-frame navigations may only target the source document or the
        # blank/srcdoc placeholders used with set_content.
        allowed_navigation_urls = {"about:blank", "about:srcdoc"}
        if render_url:
            allowed_navigation_urls.add(render_url)

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={"width": width, "height": height},
                device_scale_factor=options.render_device_scale,
                # Disable page JavaScript execution for deterministic static rendering.
                java_script_enabled=False,
                # Chromium never uses the network itself: remote resources are
                # downloaded by the image loader and served from the route below.
                offline=True,
                service_workers="block",
            )

            def _route_request(route, request) -> None:
                # Abort main-frame navigations that leave the source document.
                if (
                    request.is_navigation_request()
                    and request.frame.parent_frame is None
                    and request.url not in allowed_navigation_urls
                ):
                    warnings.warn(
                        "Blocked main-frame navigation during HTML rendering: "
                        f"{request.method} {request.url} "
                        "(navigation away from the source document)"
                    )
                    route.abort("blockedbyclient")
                    return

                block_reason = self._get_browser_request_block_reason(request.url)
                if block_reason is None:
                    if ImageResourceLoader.is_remote_url(request.url):
                        # Remote resources are downloaded in Python and served
                        # to the browser, which stays offline.
                        block_reason = self._fulfill_remote_browser_request(
                            route, request
                        )
                    else:
                        route.continue_()
                if block_reason is not None:
                    warnings.warn(
                        "Blocked browser request during HTML rendering: "
                        f"{request.method} {request.url} ({block_reason})"
                    )
                    route.abort("blockedbyclient")

            context.route("**/*", _route_request)

            page = context.new_page()
            if options.render_print_media:
                page.emulate_media(media="print")

            if render_url:
                page.goto(render_url, wait_until=options.render_wait_until)
            else:
                page.set_content(render_html, wait_until=options.render_wait_until)

            if options.page_padding > 0:
                page.evaluate(
                    """
                    (padding) => {
                      if (!document || !document.body) {
                        return;
                      }
                      document.body.style.padding = `${padding}px`;
                      document.body.style.boxSizing = "border-box";
                    }
                    """,
                    options.page_padding,
                )

            if options.render_wait_ms:
                page.wait_for_timeout(options.render_wait_ms)

            # Some pages settle to their final layout only after first full-page capture.
            # Warm up with a throwaway screenshot so bbox extraction and saved image align.
            page.screenshot(full_page=True)

            render_data = page.evaluate(
                """
                () => {
                  const nodes = Array.from(document.querySelectorAll('*'));
                  const boxes = {};
                  const textBoxes = {};
                  let idx = 0;
                  for (const node of nodes) {
                    idx += 1;
                    const id = String(idx);
                    node.setAttribute('data-docling-id', id);
                    const rect = node.getBoundingClientRect();
                    if (!rect) {
                      continue;
                    }
                    const width = rect.width || 0;
                    const height = rect.height || 0;
                    if (width <= 0 && height <= 0) {
                      continue;
                    }
                    const x = rect.left + window.scrollX;
                    const y = rect.top + window.scrollY;
                    boxes[id] = { x, y, width, height };

                    let textLeft = null;
                    let textTop = null;
                    let textRight = null;
                    let textBottom = null;
                    const textNodes = Array.from(node.childNodes).filter(
                      (child) =>
                        child &&
                        child.nodeType === Node.TEXT_NODE &&
                        child.textContent &&
                        child.textContent.trim()
                    );
                    for (const textNode of textNodes) {
                      const range = document.createRange();
                      range.selectNodeContents(textNode);
                      const rects = Array.from(range.getClientRects());
                      for (const tRect of rects) {
                        const tWidth = tRect.width || 0;
                        const tHeight = tRect.height || 0;
                        if (tWidth <= 0 && tHeight <= 0) {
                          continue;
                        }
                        const tX = tRect.left + window.scrollX;
                        const tY = tRect.top + window.scrollY;
                        const tR = tX + tWidth;
                        const tB = tY + tHeight;
                        textLeft = textLeft === null ? tX : Math.min(textLeft, tX);
                        textTop = textTop === null ? tY : Math.min(textTop, tY);
                        textRight = textRight === null ? tR : Math.max(textRight, tR);
                        textBottom = textBottom === null ? tB : Math.max(textBottom, tB);
                      }
                      range.detach();
                    }
                    if (
                      textLeft !== null &&
                      textTop !== null &&
                      textRight !== null &&
                      textBottom !== null
                    ) {
                      textBoxes[id] = {
                        x: textLeft,
                        y: textTop,
                        width: textRight - textLeft,
                        height: textBottom - textTop
                      };
                    }
                  }
                  const doc = document.documentElement;
                  const body = document.body;
                  const scrollWidth = Math.max(
                    doc ? doc.scrollWidth : 0,
                    body ? body.scrollWidth : 0
                  );
                  const scrollHeight = Math.max(
                    doc ? doc.scrollHeight : 0,
                    body ? body.scrollHeight : 0
                  );
                  return { boxes, textBoxes, scrollWidth, scrollHeight };
                }
                """
            )

            self._rendered_html = page.content()
            scroll_width = int(render_data.get("scrollWidth", width))
            scroll_height = int(render_data.get("scrollHeight", height))
            self._rendered_page_images = self._capture_page_images(
                page=page,
                render_data=render_data,
                page_width=width,
                page_height=height,
                full_page=options.render_full_page,
            )
            if self._rendered_page_images and self._rendered_page_size:
                self._rendered_page_size = Size(
                    width=scroll_width,
                    height=scroll_height if options.render_full_page else height,
                )

            self._rendered_bbox_by_id = self._build_bbox_mapping(
                render_data=render_data,
                page_height=int(self._rendered_page_size.height)
                if self._rendered_page_size
                else height,
                full_page=options.render_full_page,
            )
            self._rendered_text_bbox_by_id = self._build_bbox_mapping(
                render_data={
                    "boxes": render_data.get("textBoxes", {}),
                    "scrollHeight": render_data.get("scrollHeight"),
                },
                page_height=int(self._rendered_page_size.height)
                if self._rendered_page_size
                else height,
                full_page=options.render_full_page,
            )

            context.close()
            browser.close()

    def _capture_page_images(
        self,
        page,
        render_data: dict,
        page_width: int,
        page_height: int,
        full_page: bool,
    ) -> list[Image.Image]:
        scroll_height = int(render_data.get("scrollHeight", page_height))
        if scroll_height <= 0:
            return []

        screenshot_bytes = page.screenshot(full_page=True)
        full_image = Image.open(BytesIO(screenshot_bytes)).convert("RGB")

        if full_page:
            return [full_image]

        page_images: list[Image.Image] = []
        page_count = max(1, math.ceil(scroll_height / page_height))
        scale_y = full_image.height / float(scroll_height)
        target_height = round(page_height * scale_y)

        for page_idx in range(page_count):
            top_css = page_idx * page_height
            bottom_css = min(top_css + page_height, scroll_height)
            top_px = round(top_css * scale_y)
            bottom_px = round(bottom_css * scale_y)
            if bottom_px <= top_px:
                continue
            cropped = full_image.crop((0, top_px, full_image.width, bottom_px))
            cropped = self._pad_image(
                image=cropped, width=full_image.width, height=target_height
            )
            page_images.append(cropped)

        return page_images

    def _build_bbox_mapping(
        self, render_data: dict, page_height: int, full_page: bool
    ) -> dict[str, _RenderedBBox]:
        boxes = render_data.get("boxes", {}) or {}
        scroll_height = float(render_data.get("scrollHeight", page_height))

        if full_page:
            page_count = 1
        else:
            page_count = max(1, math.ceil(scroll_height / page_height))

        mapping: dict[str, _RenderedBBox] = {}
        for tag_id, rect in boxes.items():
            left = float(rect.get("x", 0.0))
            top = float(rect.get("y", 0.0))
            width = float(rect.get("width", 0.0))
            height = float(rect.get("height", 0.0))
            if width <= 0 and height <= 0:
                continue
            right = left + width
            bottom = top + height
            if full_page:
                page_no = 1
                offset = 0.0
            else:
                page_no = int(top // page_height) + 1
                page_no = min(max(page_no, 1), page_count)
                offset = (page_no - 1) * page_height
            bbox = BoundingBox(
                l=left,
                t=top - offset,
                r=right,
                b=bottom - offset,
                coord_origin=CoordOrigin.TOPLEFT,
            )
            mapping[str(tag_id)] = _RenderedBBox(page_no=page_no, bbox=bbox)

        return mapping

    def _get_tag_id(self, tag: Optional[Tag]) -> Optional[str]:
        if tag is None:
            return None
        tag_id = tag.get(_DATA_DOCLING_ID_ATTR)
        if not tag_id:
            return None
        return str(tag_id)

    @staticmethod
    def _get_html_id(tag: Optional[Tag]) -> Optional[str]:
        if tag is None:
            return None
        tag_id = tag.get("id")
        if not isinstance(tag_id, str) or not tag_id:
            return None
        return tag_id

    def _get_rendered_bbox_for_tag(self, tag: Optional[Tag]) -> Optional[_RenderedBBox]:
        tag_id = self._get_tag_id(tag)
        if tag_id is None:
            return None
        return self._rendered_bbox_by_id.get(tag_id)

    def _get_rendered_text_bbox_for_tag(
        self, tag: Optional[Tag]
    ) -> Optional[_RenderedBBox]:
        tag_id = self._get_tag_id(tag)
        if tag_id is None:
            return None
        return self._rendered_text_bbox_by_id.get(tag_id)

    @staticmethod
    def _has_negative_bbox_coordinates(rendered_bbox: Optional[_RenderedBBox]) -> bool:
        if rendered_bbox is None:
            return False
        bbox = rendered_bbox.bbox
        return bbox.l < 0 or bbox.t < 0 or bbox.r < 0 or bbox.b < 0

    def _is_tag_outside_capture_area(self, tag: Tag) -> bool:
        rendered = self._get_rendered_text_bbox_for_tag(
            tag
        ) or self._get_rendered_bbox_for_tag(tag)
        return self._has_negative_bbox_coordinates(rendered)

    @staticmethod
    def _has_inline_hidden_style(tag: Tag) -> bool:
        style = tag.get("style")
        if not isinstance(style, str) or not style.strip():
            return False
        normalized = re.sub(r"\s+", "", style.lower())
        if "display:none" in normalized:
            return True
        if "visibility:hidden" in normalized or "visibility:collapse" in normalized:
            return True
        if re.search(r"opacity:0(?:[;]|$)", normalized):
            return True
        return False

    def _has_rendered_presence(self, tag: Tag) -> bool:
        if not self._rendered_bbox_by_id and not self._rendered_text_bbox_by_id:
            return True

        cache_key = id(tag)
        if cache_key in self._render_visibility_cache:
            return self._render_visibility_cache[cache_key]

        if (
            self._get_rendered_text_bbox_for_tag(tag) is not None
            or self._get_rendered_bbox_for_tag(tag) is not None
        ):
            self._render_visibility_cache[cache_key] = True
            return True

        has_visible_descendant = False
        for descendant in tag.find_all(True):
            if not isinstance(descendant, Tag):
                continue
            if (
                self._get_rendered_text_bbox_for_tag(descendant) is not None
                or self._get_rendered_bbox_for_tag(descendant) is not None
            ):
                has_visible_descendant = True
                break

        self._render_visibility_cache[cache_key] = has_visible_descendant
        return has_visible_descendant

    def _is_invisible_tag(self, tag: Tag) -> bool:
        if tag.has_attr("hidden"):
            return True
        aria_hidden = tag.get("aria-hidden")
        if isinstance(aria_hidden, str) and aria_hidden.strip().lower() in {
            "true",
            "1",
            "yes",
        }:
            return True
        if self._has_inline_hidden_style(tag):
            return True
        if not self._has_rendered_presence(tag):
            return True
        return False

    def _make_prov(
        self,
        text: str,
        tag: Optional[Tag] = None,
        source_tag_id: Optional[str] = None,
    ) -> Optional[ProvenanceItem]:
        if not self._rendered_bbox_by_id:
            return None

        render_box: Optional[_RenderedBBox] = None
        if source_tag_id:
            render_box = self._rendered_bbox_by_id.get(source_tag_id)
        if render_box is None:
            render_box = self._get_rendered_bbox_for_tag(tag)
        if render_box is None:
            return None

        return ProvenanceItem(
            page_no=render_box.page_no,
            bbox=render_box.bbox,
            charspan=(0, len(text)),
        )

    def _make_text_prov(
        self,
        text: str,
        tag: Optional[Tag] = None,
        source_tag_id: Optional[str] = None,
    ) -> Optional[ProvenanceItem]:
        if not self._rendered_text_bbox_by_id:
            return self._make_prov(text=text, tag=tag, source_tag_id=source_tag_id)

        render_box: Optional[_RenderedBBox] = None
        if source_tag_id:
            render_box = self._rendered_text_bbox_by_id.get(source_tag_id)
        if render_box is None:
            render_box = self._get_rendered_text_bbox_for_tag(tag)
        if render_box is None and isinstance(tag, Tag):
            descendant_boxes: list[_RenderedBBox] = []
            for descendant in [tag, *tag.find_all(True)]:
                if not isinstance(descendant, Tag):
                    continue
                descendant_box = self._get_rendered_text_bbox_for_tag(descendant)
                if descendant_box is not None:
                    descendant_boxes.append(descendant_box)
            if descendant_boxes:
                page_no = descendant_boxes[0].page_no
                same_page_boxes = [
                    rendered.bbox
                    for rendered in descendant_boxes
                    if rendered.page_no == page_no
                ]
                if same_page_boxes:
                    render_box = _RenderedBBox(
                        page_no=page_no,
                        bbox=(
                            same_page_boxes[0]
                            if len(same_page_boxes) == 1
                            else BoundingBox.enclosing_bbox(same_page_boxes)
                        ),
                    )
        if render_box is None:
            return self._make_prov(text=text, tag=tag, source_tag_id=source_tag_id)

        return ProvenanceItem(
            page_no=render_box.page_no,
            bbox=render_box.bbox,
            charspan=(0, len(text)),
        )

    def _make_text_prov_for_source_tag_ids(
        self, text: str, tag: Optional[Tag], source_tag_ids: list[str]
    ) -> Optional[ProvenanceItem]:
        unique_ids = list(dict.fromkeys(source_tag_ids))
        if not unique_ids:
            return self._make_text_prov(text=text, tag=tag)

        boxes: list[BoundingBox] = []
        page_no: Optional[int] = None
        for source_id in unique_ids:
            rendered = None
            if self._rendered_text_bbox_by_id:
                rendered = self._rendered_text_bbox_by_id.get(source_id)
            if rendered is None and self._rendered_bbox_by_id:
                rendered = self._rendered_bbox_by_id.get(source_id)
            if rendered is None:
                continue
            if page_no is None:
                page_no = rendered.page_no
            if rendered.page_no != page_no:
                continue
            boxes.append(rendered.bbox)

        if not boxes:
            return self._make_text_prov(text=text, tag=tag, source_tag_id=unique_ids[0])

        bbox = boxes[0] if len(boxes) == 1 else BoundingBox.enclosing_bbox(boxes)
        return ProvenanceItem(
            page_no=page_no if page_no is not None else 1,
            bbox=bbox,
            charspan=(0, len(text)),
        )

    def _get_rendered_bbox_for_source_tag_id(
        self, source_tag_id: str
    ) -> Optional[_RenderedBBox]:
        rendered = None
        if self._rendered_text_bbox_by_id:
            rendered = self._rendered_text_bbox_by_id.get(source_tag_id)
        if rendered is None and self._rendered_bbox_by_id:
            rendered = self._rendered_bbox_by_id.get(source_tag_id)
        return rendered

    def _are_source_tag_ids_inline_neighbors(
        self, left_source_tag_id: str, right_source_tag_id: str
    ) -> bool:
        left = self._get_rendered_bbox_for_source_tag_id(left_source_tag_id)
        right = self._get_rendered_bbox_for_source_tag_id(right_source_tag_id)
        if left is None or right is None:
            return False
        if left.page_no != right.page_no:
            return False

        left_box = left.bbox
        right_box = right.bbox
        min_height = max(1.0, min(left_box.height, right_box.height))
        max_height = max(1.0, max(left_box.height, right_box.height))
        vertical_overlap = min(left_box.b, right_box.b) - max(left_box.t, right_box.t)
        if vertical_overlap <= 0 or (vertical_overlap / min_height) < 0.6:
            return False

        horizontal_gap = right_box.l - left_box.r
        max_gap = max(8.0, 1.5 * max_height)
        min_gap = -0.5 * min(left_box.width, right_box.width)
        return min_gap <= horizontal_gap <= max_gap

    def _compact_adjacent_single_char_parts(
        self, parts: AnnotatedTextList
    ) -> list[tuple[AnnotatedText, list[str]]]:
        def single_char(part: AnnotatedText) -> Optional[str]:
            """Return the lone character of *part*, or None if it cannot be compacted.

            A run carrying edge whitespace is a word boundary in rendered span soup, so
            compacting across it would glue words together. Only bare characters qualify.
            """
            if part.formula:
                return None
            cleaned = HTMLDocumentBackend._clean_unicode(part.text)
            return cleaned if len(cleaned) == 1 and not cleaned.isspace() else None

        compacted: list[tuple[AnnotatedText, list[str]]] = []
        idx = 0
        while idx < len(parts):
            current = parts[idx]
            current_text = single_char(current)

            if current_text is not None and current.source_tag_id is not None:
                run_chars: list[str] = []
                run_source_ids: list[str] = []
                prev_source_id: Optional[str] = None
                run_end = idx
                while run_end < len(parts):
                    candidate = parts[run_end]
                    candidate_text = single_char(candidate)
                    if (
                        candidate_text is None
                        or candidate.hyperlink != current.hyperlink
                        or candidate.formatting != current.formatting
                        or candidate.code != current.code
                    ):
                        break
                    candidate_source_id = candidate.source_tag_id
                    if candidate_source_id is None:
                        break
                    if (
                        prev_source_id is not None
                        and not self._are_source_tag_ids_inline_neighbors(
                            prev_source_id, candidate_source_id
                        )
                    ):
                        break
                    run_chars.append(candidate_text)
                    run_source_ids.append(candidate_source_id)
                    prev_source_id = candidate_source_id
                    run_end += 1

                if len(run_chars) > 1:
                    compacted.append(
                        (
                            AnnotatedText(
                                text="".join(run_chars),
                                hyperlink=current.hyperlink,
                                formatting=current.formatting,
                                code=current.code,
                                source_tag_id=(
                                    run_source_ids[0] if run_source_ids else None
                                ),
                            ),
                            run_source_ids,
                        )
                    )
                    idx = run_end
                    continue

            source_tag_ids = [current.source_tag_id] if current.source_tag_id else []
            compacted.append((current, source_tag_ids))
            idx += 1
        return compacted

    def _make_checkbox_with_label_prov(
        self, text: str, checkbox_tag: Tag, label_tags: list[Tag]
    ) -> Optional[ProvenanceItem]:
        checkbox_rendered = self._get_rendered_bbox_for_tag(checkbox_tag)
        if checkbox_rendered is None:
            return self._make_prov(text=text, tag=checkbox_tag)

        boxes: list[BoundingBox] = [checkbox_rendered.bbox]
        for label_tag in label_tags:
            rendered = self._get_rendered_text_bbox_for_tag(
                label_tag
            ) or self._get_rendered_bbox_for_tag(label_tag)
            if rendered is None:
                continue
            if rendered.page_no != checkbox_rendered.page_no:
                continue
            boxes.append(rendered.bbox)

        bbox = (
            checkbox_rendered.bbox
            if len(boxes) == 1
            else BoundingBox.enclosing_bbox(boxes)
        )
        return ProvenanceItem(
            page_no=checkbox_rendered.page_no,
            bbox=bbox,
            charspan=(0, len(text)),
        )

    @staticmethod
    def _close_implied_end_tags(soup: BeautifulSoup) -> None:
        """Close elements whose end tag was omitted, as a browser would.

        `html.parser` ignores optional end tags, so `<li>a<li>b` nests the
        second item inside the first. Each such element is moved out of the
        element it implicitly closes, together with the content that follows
        it, which in a browser would also come after the closed element.

        Args:
            soup: The HTML document. The DOM may be rewritten.
        """
        for tag in soup.find_all(list(_IMPLIED_END_TAGS)):
            closes, stops = _IMPLIED_END_TAGS[tag.name]
            while True:
                # Same as `tag.find_parent(...)`, without building a
                # `SoupStrainer` for each element.
                open_tag = next(
                    (
                        parent
                        for parent in tag.parents
                        if parent.name in closes or parent.name in stops
                    ),
                    None,
                )
                if open_tag is None or open_tag.name in stops:
                    break
                parent = tag.parent
                while parent is not None and parent is not open_tag.parent:
                    for node in reversed([tag, *tag.next_siblings]):
                        parent.insert_after(node)
                    parent = tag.parent

    @staticmethod
    def _fix_invalid_paragraph_structure(soup: BeautifulSoup) -> None:
        """Rewrite <p> elements that contain block-level breakers.

        This function emulates browser logic when other block-level elements
        are found inside a <p> element.
        When a <p> is open and a block-level breaker (e.g., h1-h6, div, table)
        appears, automatically close the <p>, emit it, then emit the breaker,
        and if needed open a new <p> for trailing text.

        Args:
            soup: The HTML document. The DOM may be rewritten.
        """

        def _start_para():
            nonlocal current_p
            if current_p is None:
                current_p = soup.new_tag("p")
                if p.get(_DATA_DOCLING_ID_ATTR):
                    current_p[_DATA_DOCLING_ID_ATTR] = p.get(_DATA_DOCLING_ID_ATTR)
                new_nodes.append(current_p)

        def _flush_para_if_empty():
            nonlocal current_p
            if current_p is not None and not current_p.get_text(strip=True):
                # remove empty paragraph placeholder
                if current_p in new_nodes:
                    new_nodes.remove(current_p)
            current_p = None

        paragraphs = [
            p
            for p in soup.find_all("p")
            if isinstance(p, Tag) and _has_descendant_named(p, _PARA_BREAKERS)
        ]

        for p in paragraphs:
            parent = p.parent
            if parent is None:
                continue

            new_nodes = []
            current_p = None

            for node in list(p.contents):
                if isinstance(node, NavigableString):
                    text = str(node)
                    node.extract()
                    if text.strip():
                        _start_para()
                        if current_p is not None:
                            current_p.append(NavigableString(text))
                    # skip whitespace-only text
                    continue

                if isinstance(node, Tag):
                    node.extract()

                    if node.name in _PARA_BREAKERS:
                        _flush_para_if_empty()
                        new_nodes.append(node)
                        continue
                    else:
                        _start_para()
                        if current_p is not None:
                            current_p.append(node)
                        continue

            _flush_para_if_empty()

            siblings = list(parent.children)
            try:
                idx = siblings.index(p)
            except ValueError:
                # p might have been removed
                continue

            p.extract()
            for n in reversed(new_nodes):
                parent.insert(idx, n)

    def _resolve_relative_path(self, loc: str, *, decode_url_path: bool = False) -> str:
        if self._mhtml_resources is not None:
            archive_location = loc.strip()
            if archive_location.lower().startswith("cid:"):
                archive_location = self._normalize_content_id(archive_location)
            elif self.base_path:
                archive_location = self._join_mhtml_location(
                    self.base_path, archive_location
                )

            if archive_location in self._mhtml_resources:
                return archive_location
            if self.base_path and self.base_path.startswith(_MHTML_SYNTHETIC_BASE):
                return archive_location
        return self._image_loader.resolve_relative_path(
            loc,
            self.base_path,
            decode_url_path=decode_url_path and self._mhtml_resources is None,
        )

    @staticmethod
    def group_cell_elements(
        group_name: str,
        doc: DoclingDocument,
        provs_in_cell: list[RefItem],
        docling_table: TableItem,
    ) -> RefItem:
        group_element = doc.add_group(
            label=GroupLabel.UNSPECIFIED,
            name=group_name,
            parent=docling_table,
        )
        for prov in provs_in_cell:
            group_element.children.append(prov)
            pr_item = prov.resolve(doc)
            item_parent = pr_item.parent.resolve(doc)
            if pr_item.get_ref() in item_parent.children:
                item_parent.children.remove(pr_item.get_ref())
            pr_item.parent = group_element.get_ref()
        ref_for_rich_cell = group_element.get_ref()
        return ref_for_rich_cell

    @staticmethod
    def process_rich_table_cells(
        provs_in_cell: list[RefItem],
        group_name: str,
        doc: DoclingDocument,
        docling_table: TableItem,
    ) -> tuple[bool, Union[RefItem, None]]:
        rich_table_cell = False
        ref_for_rich_cell = None
        if len(provs_in_cell) >= 1:
            # Cell rich cell has multiple elements, we need to group them
            rich_table_cell = True
            ref_for_rich_cell = HTMLDocumentBackend.group_cell_elements(
                group_name, doc, provs_in_cell, docling_table
            )

        return rich_table_cell, ref_for_rich_cell

    def _is_rich_table_cell(self, table_cell: Tag) -> bool:
        """Determine whether an table cell should be parsed as a Docling RichTableCell.

        A table cell can hold rich content and be parsed with a Docling RichTableCell.
        However, this requires walking through the content elements and creating
        Docling node items. If the cell holds only plain text, the parsing is simpler
        and using a TableCell is preferred.

        Args:
            table_cell: The HTML tag representing a table cell.

        Returns:
            Whether the cell should be parsed as RichTableCell.
        """
        is_rich: bool = True

        children = table_cell.find_all(recursive=True)  # all descendants of type Tag
        has_input = any(child.name == "input" for child in children)
        has_image = any(child.name == "img" for child in children)
        has_custom_checkbox = any(
            self._is_custom_checkbox_tag(child) for child in children
        )
        has_line_break = any(child.name == "br" for child in children)
        direct_block_text_children = [
            child
            for child in table_cell.find_all(recursive=False)
            if isinstance(child, Tag) and child.name in {"p", "div", "li"}
        ]
        has_nested_form_semantic_id = any(
            self._is_form_semantic_tag(child)
            for child in children
            if isinstance(child, Tag)
        )
        if has_nested_form_semantic_id:
            return True
        if has_line_break or len(direct_block_text_children) > 1:
            return True
        if not children:
            content = [
                item
                for item in table_cell.contents
                if isinstance(item, NavigableString)
            ]
            is_rich = len(content) > 1
        else:
            # Normalized, or the inter-tag whitespace of `<td>\n<p>x</p>\n</td>` counts as two
            # extra runs and the cell is misclassified as rich.
            annotations = self._extract_text_and_hyperlink_recursively(
                table_cell, find_parent_annotation=True
            ).normalize_whitespace()
            if not annotations:
                is_rich = bool(
                    item for item in children if item.name in {"img", "input"}
                )
            elif len(annotations) == 1:
                anno: AnnotatedText = annotations[0]
                is_rich = (
                    bool(anno.formatting)
                    or bool(anno.hyperlink)
                    or anno.code
                    or anno.formula
                    or has_input
                    or has_image
                    or has_custom_checkbox
                )

        return is_rich

    @staticmethod
    def _trim_spans_to_free_slots(
        claimed: list[list[bool]],
        row_idx: int,
        col_idx: int,
        row_span: int,
        col_span: int,
    ) -> tuple[int, int]:
        """Shorten the spans of a cell so that they cover no slot of another cell.

        A row header shares its grid rows with the data rows after it, so the
        rowspan of a data cell can reach a slot that a row header holds. Two
        cells on one slot hide the text of one of them in the grid.

        Args:
            claimed: For each slot of the grid, whether a cell holds it.
            row_idx: The grid row where the cell starts.
            col_idx: The grid column where the cell starts.
            row_span: The rows the cell spans, within the grid.
            col_span: The columns the cell spans, within the grid.

        Returns:
            The row span and the column span that fit in the free slots.
        """
        if row_idx >= len(claimed) or col_idx >= len(claimed[row_idx]):
            return row_span, col_span
        free_cols = 1
        while (
            free_cols < col_span
            and col_idx + free_cols < len(claimed[row_idx])
            and not claimed[row_idx][col_idx + free_cols]
        ):
            free_cols += 1
        free_rows = 1
        while (
            free_rows < row_span
            and row_idx + free_rows < len(claimed)
            and not any(claimed[row_idx + free_rows][col_idx : col_idx + free_cols])
        ):
            free_rows += 1
        return free_rows, free_cols

    @staticmethod
    def _table_rows(element: Tag) -> tuple[int, list[_TableRow]]:
        """Return the rows of a table that take part in the grid.

        A row of the grid is a `<tr>` with cells, and a `<tr>` without cells
        while an earlier rowspan covers it. A row without cells holds no
        content, so a table keeps at most as many of them as it has rows with
        cells: without that limit, a small document with one wide row and many
        empty `<tr>` elements makes the grid grow with the product of the two.

        A row of only `<th>` cells that all span several rows is a row header.
        Its cells share the grid row of the next row with cells, with one row
        less of rowspan, and its rowspan covers the empty rows after it.

        Args:
            element: The `<table>` element, with its row groups unwrapped.

        Returns:
            The number of rows of the grid, and the rows that take part in it.
        """
        rows: list[tuple[Tag, list[Tag]]] = []
        for row in element("tr", recursive=False):
            if isinstance(row, Tag):
                cells = cast(list[Tag], row(["td", "th"], recursive=False))
                rows.append((row, cells))
        max_rows_without_cells: int = max(sum(1 for _, cells in rows if cells), 1)

        num_rows: int = 0
        rows_without_cells: int = 0
        # Row after the last one that the rowspans placed so far cover.
        covered_until: int = 0
        header_run: int = 0
        table_rows: list[_TableRow] = []
        for row, cells in rows:
            if not cells:
                # A row without cells holds no content, so it is a row of the
                # grid only when an earlier rowspan covers it and it stays
                # within the number of rows that hold cells.
                if (
                    covered_until > num_rows
                    and rows_without_cells < max_rows_without_cells
                ):
                    rows_without_cells += 1
                    num_rows += 1
                    header_run = 0
                continue
            # Check if cell is in a column header or row header
            column_header = True
            row_header = True
            cell_spans: list[tuple[int, int]] = []
            for cell in cells:
                col_span, row_span = HTMLDocumentBackend._get_cell_spans(cell)
                cell_spans.append((col_span, row_span))
                if cell.name == "td":
                    column_header = False
                    row_header = False
                elif row_span == 1:
                    row_header = False
            grid_row: int
            max_span: int
            if row_header:
                header_run += 1
                grid_row = num_rows - 1 + header_run
                max_span = max(row_span - 1 for _, row_span in cell_spans)
            else:
                # A data row shares the grid row of the last row header before
                # it, so a run of row headers stays above the row it belongs to.
                grid_row = num_rows - 1 + header_run if header_run else num_rows
                num_rows += 1
                header_run = 0
                max_span = max(row_span for _, row_span in cell_spans)
            covered_until = max(covered_until, grid_row + max_span)
            table_rows.append(
                _TableRow(row, cells, column_header, row_header, grid_row)
            )
        # The cells of row headers after the last row with cells need grid rows
        # too, so the grid is as tall as the furthest row it holds.
        num_rows = max(
            num_rows, max((row.grid_row + 1 for row in table_rows), default=0)
        )
        return num_rows, table_rows

    def parse_table_data(
        self,
        element: Tag,
        doc: DoclingDocument,
        docling_table: TableItem,
        num_rows: int,
        num_cols: int,
        table_rows: list[_TableRow] | None = None,
    ) -> TableData:
        """Fill the cells of an HTML table into the table item.

        The cells go in the rows and columns that `get_html_table_row_col`
        sizes: a cell takes the first column of its grid row that no earlier
        cell covers.

        Args:
            element: The `<table>` element, with its row groups unwrapped.
            doc: The document that owns the table.
            docling_table: The table item that receives the cells.
            num_rows: The number of rows of the grid.
            num_cols: The number of columns of the grid.
            table_rows: The rows of the table, when the caller already has them
                from `_table_grid`; the rows are read again otherwise.

        Returns:
            The table data of `docling_table`, with the cells of the table.
        """
        self._unwrap_table_sections(element)

        _log.debug(f"The table has {num_rows} rows and {num_cols} cols.")
        grid: list = [[None for _ in range(num_cols)] for _ in range(num_rows)]
        claimed = [[False] * num_cols for _ in range(num_rows)]

        if table_rows is None:
            _, table_rows = self._table_rows(element)

        for table_row in table_rows:
            row = table_row.element
            row_classes = {
                class_name.lower() for class_name in self._get_tag_classes(row)
            }
            row_is_row_section = _ROW_SECTION_CLASS in row_classes
            col_header = table_row.column_header
            row_header = table_row.row_header
            grid_row = table_row.grid_row

            # Extract the text content of each cell
            col_idx = 0
            for html_cell in table_row.cells:
                cell_classes = {
                    class_name.lower()
                    for class_name in self._get_tag_classes(html_cell)
                }
                row_section = row_is_row_section or (_ROW_SECTION_CLASS in cell_classes)

                # extract inline formulas
                for formula in html_cell("inline-formula"):
                    math_parts = formula.text.split("$$")
                    if len(math_parts) == 3:
                        math_formula = f"$${math_parts[1]}$$"
                        formula.replace_with(NavigableString(math_formula))

                provs_in_cell: list[RefItem] = []
                rich_table_cell = self._is_rich_table_cell(html_cell)
                if rich_table_cell:
                    # Parse table cell sub-tree for Rich Cells content:
                    with self._use_table_cell_context():
                        provs_in_cell = self._walk(html_cell, doc)

                    group_name = (
                        f"rich_cell_group_{len(doc.tables)}_{col_idx}_{grid_row}"
                    )
                    rich_table_cell, ref_for_rich_cell = (
                        HTMLDocumentBackend.process_rich_table_cells(
                            provs_in_cell, group_name, doc, docling_table
                        )
                    )

                # Extracting text
                text = HTMLDocumentBackend._clean_unicode(
                    self.get_text(html_cell).strip()
                )
                col_span, row_span = self._get_cell_spans(html_cell)
                cell_bbox = None
                rendered_cell = self._get_rendered_bbox_for_tag(html_cell)
                if rendered_cell is not None:
                    cell_bbox = rendered_cell.bbox
                if row_header:
                    row_span -= 1
                while (
                    col_idx < num_cols
                    and grid_row < num_rows
                    and grid[grid_row][col_idx] is not None
                ):
                    col_idx += 1
                # Keep the cell within the table so the fill below stays
                # proportional to the table size, not to the declared spans.
                row_span = min(row_span, max(num_rows - grid_row, 1))
                col_span = min(col_span, max(num_cols - col_idx, 1))
                for r in range(row_span):
                    for c in range(col_span):
                        if grid_row + r < num_rows and col_idx + c < num_cols:
                            grid[grid_row + r][col_idx + c] = text
                # The cell record must not cover a slot of another cell, but
                # the slots it covers in the grid above still decide where the
                # next cells go, as get_html_table_row_col assumes.
                row_span, col_span = self._trim_spans_to_free_slots(
                    claimed, grid_row, col_idx, row_span, col_span
                )
                for r in range(row_span):
                    for c in range(col_span):
                        if grid_row + r < num_rows and col_idx + c < num_cols:
                            claimed[grid_row + r][col_idx + c] = True

                is_col_header, is_row_header = self._get_cell_header_flags(
                    html_cell, col_header, row_header
                )
                if rich_table_cell:
                    rich_cell = RichTableCell(
                        text=text,
                        bbox=cell_bbox,
                        row_span=row_span,
                        col_span=col_span,
                        start_row_offset_idx=grid_row,
                        end_row_offset_idx=grid_row + row_span,
                        start_col_offset_idx=col_idx,
                        end_col_offset_idx=col_idx + col_span,
                        column_header=is_col_header,
                        row_header=is_row_header,
                        row_section=row_section,
                        ref=ref_for_rich_cell,  # points to an artificial group around children
                    )
                    doc.add_table_cell(table_item=docling_table, cell=rich_cell)
                else:
                    simple_cell = TableCell(
                        text=text,
                        bbox=cell_bbox,
                        row_span=row_span,
                        col_span=col_span,
                        start_row_offset_idx=grid_row,
                        end_row_offset_idx=grid_row + row_span,
                        start_col_offset_idx=col_idx,
                        end_col_offset_idx=col_idx + col_span,
                        column_header=is_col_header,
                        row_header=is_row_header,
                        row_section=row_section,
                    )
                    doc.add_table_cell(table_item=docling_table, cell=simple_cell)
        return docling_table.data

    def _walk(
        self,
        element: Tag,
        doc: DoclingDocument,
        skip_tags: frozenset[str] = frozenset(),
    ) -> list[RefItem]:
        """Parse an XML tag by recursively walking its content.

        While walking, the method buffers inline text across tags like <b> or <span>,
        emitting text nodes only at block boundaries.

        Args:
            element: The XML tag to parse.
            doc: The Docling document to be updated with the parsed content.
            skip_tags: Names of direct children to leave out of the walk.
        """
        return self._walk_nodes(element, element.contents, doc, skip_tags)

    def _walk_nodes(  # noqa: C901
        self,
        element: Tag,
        nodes: list[PageElement],
        doc: DoclingDocument,
        skip_tags: frozenset[str] = frozenset(),
    ) -> list[RefItem]:
        """Parse some children of an XML tag, like `_walk` does for all of them.

        Args:
            element: The XML tag whose children are parsed.
            nodes: The children of `element` to parse.
            doc: The Docling document to be updated with the parsed content.
            skip_tags: Names of the children to leave out of the walk.
        """
        added_refs: list[RefItem] = []
        buffer: AnnotatedTextList = AnnotatedTextList()

        def _flush_buffer() -> None:
            if not buffer:
                return
            annotated_text_list: AnnotatedTextList = buffer.simplify_text_elements()
            parts = annotated_text_list.split_by_newline()
            buffer.clear()

            if not "".join([el.text for el in annotated_text_list]):
                return

            for annotated_text_list in parts:
                # One normalization per block: resolves boundaries across runs and trims the
                # block edge, so nothing below strips individual runs.
                annotated_text_list = annotated_text_list.normalize_whitespace()
                compacted_parts = self._compact_adjacent_single_char_parts(
                    annotated_text_list
                )
                force_inline_group = (
                    len(annotated_text_list) == 1
                    and bool(annotated_text_list[0].code)
                    and element.name != "pre"
                )
                with self._use_inline_group(
                    annotated_text_list, doc, force=force_inline_group
                ) as inline_ref:
                    for annotated_text, source_tag_ids in compacted_parts:
                        # Keep whitespace-only runs: normalization already trimmed the block
                        # edges, so one that survives is a significant boundary (it carries the
                        # space between two adjacent code spans).
                        if annotated_text.text:
                            seg_clean = HTMLDocumentBackend._clean_unicode(
                                annotated_text.text
                            )
                            if annotated_text.code:
                                prov = self._make_text_prov_for_source_tag_ids(
                                    text=seg_clean,
                                    tag=element,
                                    source_tag_ids=source_tag_ids,
                                )
                                docling_code2 = doc.add_code(
                                    parent=self.parents[self.level],
                                    text=seg_clean,
                                    orig=annotated_text.text,
                                    content_layer=self.content_layer,
                                    formatting=annotated_text.formatting,
                                    hyperlink=annotated_text.hyperlink,
                                    prov=prov,
                                )
                                if inline_ref is None:
                                    added_refs.append(docling_code2.get_ref())
                            else:
                                prov = self._make_text_prov_for_source_tag_ids(
                                    text=seg_clean,
                                    tag=element,
                                    source_tag_ids=source_tag_ids,
                                )
                                docling_text2 = doc.add_text(
                                    parent=self.parents[self.level],
                                    label=annotated_text.text_label,
                                    text=seg_clean,
                                    orig=annotated_text.text,
                                    content_layer=self.content_layer,
                                    formatting=annotated_text.formatting,
                                    hyperlink=annotated_text.hyperlink,
                                    prov=prov,
                                )
                                if inline_ref is None:
                                    added_refs.append(docling_text2.get_ref())
                    if inline_ref is not None:
                        added_refs.append(inline_ref)

        for node in nodes:
            if isinstance(node, Tag):
                name = node.name.lower()
                if name in skip_tags:
                    _flush_buffer()
                    continue
                if form_field := self._consume_form_field_for_tag(node):
                    _flush_buffer()
                    added_refs.extend(
                        self._add_field_item_from_extracted(
                            field=form_field,
                            doc=doc,
                            parent=self.parents[self.level],
                        )
                    )
                    continue
                if self._is_suppressed_tag(node):
                    if name == "br":
                        # Keep explicit line breaks as text boundaries even when
                        # the <br> tag itself has no rendered bbox.
                        _flush_buffer()
                    continue
                # One pass over the subtree instead of three `find()` calls,
                # which each build a `SoupStrainer` first.
                has_block_descendants = any(
                    isinstance(item, Tag)
                    and (
                        item.name in _BLOCK_TAGS
                        or item.name == "input"
                        or self._is_custom_checkbox_tag(item)
                    )
                    for item in node.descendants
                )
                has_pending_form_fields = self._has_pending_form_field_in_subtree(node)
                if self._is_form_container(node):
                    _flush_buffer()
                    form_refs = self._handle_form_container(node, doc)
                    added_refs.extend(form_refs)
                    continue
                if self._should_flatten_info_text(node):
                    _flush_buffer()
                    flattened_ref = self._emit_flattened_text_tag(node, doc)
                    if flattened_ref is not None:
                        added_refs.append(flattened_ref)
                    continue
                if self._is_custom_checkbox_tag(node):
                    _flush_buffer()
                    checkbox_ref = self._emit_custom_checkbox(node, doc)
                    if checkbox_ref is not None:
                        added_refs.append(checkbox_ref)
                    continue
                if name == "img":
                    _flush_buffer()
                    im_ref3 = self._emit_image(node, doc)
                    if im_ref3:
                        added_refs.append(im_ref3)
                elif name == "input":
                    _flush_buffer()
                    input_ref = self._emit_input(node, doc)
                    if input_ref:
                        added_refs.append(input_ref)
                elif name in _FORMAT_TAG_MAP:
                    if has_block_descendants or has_pending_form_fields:
                        _flush_buffer()
                        with self._use_format([name]):
                            wk = self._walk(node, doc)
                            added_refs.extend(wk)
                    else:
                        with self._use_format([name]):
                            buffer.extend(
                                self._extract_text_and_hyperlink_recursively(
                                    node,
                                    find_parent_annotation=True,
                                    keep_newlines=False,
                                )
                            )
                elif name == "a":
                    if has_block_descendants or has_pending_form_fields:
                        _flush_buffer()
                        with self._use_hyperlink(node):
                            wk2 = self._walk(node, doc)
                            added_refs.extend(wk2)
                    else:
                        with self._use_hyperlink(node):
                            buffer.extend(
                                self._extract_text_and_hyperlink_recursively(
                                    node,
                                    find_parent_annotation=True,
                                    keep_newlines=False,
                                )
                            )
                elif name in _BLOCK_TAGS:
                    if name != "table":
                        for field in self._consume_form_fields_in_subtree(node):
                            _flush_buffer()
                            added_refs.extend(
                                self._add_field_item_from_extracted(
                                    field=field,
                                    doc=doc,
                                    parent=self.parents[self.level],
                                )
                            )
                    _flush_buffer()
                    blk = self._handle_block(node, doc)
                    added_refs.extend(blk)
                elif has_block_descendants:
                    _flush_buffer()
                    wk3 = self._walk(node, doc)
                    added_refs.extend(wk3)
                elif has_pending_form_fields:
                    # Preserve DOM reading order: recurse into inline containers
                    # with pending form fields instead of bulk-emitting them.
                    _flush_buffer()
                    wk4 = self._walk(node, doc)
                    added_refs.extend(wk4)
                elif self._should_buffer_tag_text_inline(node):
                    buffer.extend(
                        self._extract_text_and_hyperlink_recursively(
                            node, find_parent_annotation=True, keep_newlines=False
                        )
                    )
                else:
                    _flush_buffer()
                    wk5 = self._walk(node, doc)
                    added_refs.extend(wk5)
            elif isinstance(node, NavigableString) and not isinstance(
                node, PreformattedString
            ):
                node_text = str(node)
                if node_text.strip("\n\r") == "":
                    parent_tag = node.parent if isinstance(node.parent, Tag) else None
                    if (
                        parent_tag is not None
                        and parent_tag.name in {"td", "th"}
                        and "\n" in node_text
                    ):
                        _flush_buffer()
                    continue
                else:
                    buffer.extend(
                        self._extract_text_and_hyperlink_recursively(
                            node, find_parent_annotation=True, keep_newlines=False
                        )
                    )

        _flush_buffer()
        return added_refs

    @staticmethod
    def _collect_parent_format_tags(item: PageElement) -> list[str]:
        tags = []
        for format_tag in _FORMAT_TAG_MAP:
            this_parent = item.parent
            while this_parent is not None:
                if this_parent.name == format_tag:
                    tags.append(format_tag)
                    break
                this_parent = this_parent.parent
        return tags

    @property
    def _formatting(self):
        kwargs = {}
        for t in self.format_tags:
            kwargs.update(_FORMAT_TAG_MAP[t])
        if not kwargs:
            return None
        return Formatting(**kwargs)

    def _extract_text_and_hyperlink_recursively(
        self,
        item: PageElement,
        ignore_list=False,
        find_parent_annotation=False,
        keep_newlines=False,
    ) -> AnnotatedTextList:
        result: AnnotatedTextList = AnnotatedTextList()

        # If find_parent_annotation, make sure that we keep track of
        # any a- or formatting-tag that has been present in the
        # DOM-parents already.
        if find_parent_annotation:
            format_tags = self._collect_parent_format_tags(item)
            this_parent = item.parent
            while this_parent is not None:
                if this_parent.name == "a" and this_parent.get("href"):
                    with self._use_format(format_tags):
                        with self._use_hyperlink(this_parent):
                            return self._extract_text_and_hyperlink_recursively(
                                item, ignore_list
                            )
                this_parent = this_parent.parent

        if isinstance(item, PreformattedString):
            return AnnotatedTextList()

        if isinstance(item, NavigableString):
            if isinstance(item.parent, Tag):
                if self._is_suppressed_tag(item.parent):
                    return AnnotatedTextList()
                if self._is_checkbox_label_container(item.parent):
                    return AnnotatedTextList()

            if keep_newlines:
                # Preformatted content: every space and newline is significant, so take it
                # verbatim.
                text: str = str(item)
            else:
                # For normal content, collapse runs of whitespace to a single space (HTML spec
                # behavior) but preserve the sentinel character for explicit <br> tags.
                # Collapse only, never trim: the edge whitespace of a run is the run boundary,
                # which tells `H<sub>2</sub>O` from `x<sup>2</sup> + y`.
                text = _WHITESPACE_RUN.sub(" ", item)

            code = any(code_tag in self.format_tags for code_tag in _CODE_TAG_SET)
            source_tag_id = (
                self._get_tag_id(item.parent) if isinstance(item.parent, Tag) else None
            )
            if text:
                return AnnotatedTextList(
                    [
                        AnnotatedText(
                            text=text,
                            hyperlink=self.hyperlink,
                            formatting=self._formatting,
                            code=code,
                            source_tag_id=source_tag_id,
                        )
                    ]
                )
            if keep_newlines and item.strip("\n\r") == "":
                return AnnotatedTextList(
                    [
                        AnnotatedText(
                            text="\n",
                            hyperlink=self.hyperlink,
                            formatting=self._formatting,
                            code=code,
                            source_tag_id=source_tag_id,
                        )
                    ]
                )
            return AnnotatedTextList()

        tag = cast(Tag, item)
        if self._is_suppressed_tag(tag):
            return AnnotatedTextList()
        if self._is_checkbox_like_tag(tag):
            return AnnotatedTextList()
        if self._is_checkbox_label_tag(tag):
            return AnnotatedTextList()
        if (
            ignore_list
            and tag.name == "figcaption"
            and isinstance(tag.parent, Tag)
            and tag.parent.name == "figure"
            and tag.parent.find("img") is not None
        ):
            # The nested picture will emit its own caption.
            return AnnotatedTextList()
        # The TeX source is in an attribute or a MathML annotation. The children can
        # show a preview.
        if tex := _formula_tex(tag):
            return AnnotatedTextList(
                [
                    AnnotatedText(
                        text=tex,
                        formula=True,
                        hyperlink=self.hyperlink,
                        formatting=self._formatting,
                        source_tag_id=self._get_tag_id(tag),
                    )
                ]
            )
        # Indexes in `result` where a block child starts or ends: a word boundary.
        block_edges: set[int] = set()
        if not ignore_list or (tag.name not in _LIST_AND_TABLE_TAGS):
            for child in tag:
                if isinstance(child, Tag) and child.name in _FORMAT_TAG_MAP:
                    with self._use_format([child.name]):
                        result.extend(
                            self._extract_text_and_hyperlink_recursively(
                                child, ignore_list, keep_newlines=keep_newlines
                            )
                        )
                elif isinstance(child, Tag) and child.name == "a":
                    with self._use_hyperlink(child):
                        result.extend(
                            self._extract_text_and_hyperlink_recursively(
                                child, ignore_list, keep_newlines=keep_newlines
                            )
                        )
                else:
                    # Recursively get the child's text content
                    child_result = self._extract_text_and_hyperlink_recursively(
                        child, ignore_list, keep_newlines=keep_newlines
                    )
                    if isinstance(child, Tag) and child.name in _PARA_BREAKERS:
                        block_edges.update(
                            (len(result), len(result) + len(child_result))
                        )
                    result.extend(child_result)
        if not keep_newlines:
            # `<li>a<p>para</p>` is "a para": keep the boundary unless the source already
            # has whitespace there (normalize_whitespace() moves it out of code runs).
            for i in sorted(block_edges):
                if (
                    0 < i < len(result)
                    and not result[i - 1].text[-1:].isspace()
                    and not result[i].text[:1].isspace()
                ):
                    result[i - 1] = result[i - 1].model_copy(
                        update={"text": result[i - 1].text + " "}
                    )
        return result

    @contextmanager
    def _use_hyperlink(self, tag: Tag):
        this_href = tag.get("href")
        if this_href is None:
            yield None
        else:
            old_hyperlink: Union[AnyUrl, Path, None] = self.hyperlink
            if isinstance(this_href, str) and this_href:
                try:
                    this_href = self._resolve_relative_path(this_href)
                except ValueError:
                    # A link is not fetched: a target outside the base
                    # directory (e.g. "/about" or "../index.html") is kept
                    # as written instead of failing the conversion.
                    pass
                self.hyperlink = parse_hyperlink(this_href)
            try:
                yield None
            finally:
                self.hyperlink = old_hyperlink

    @contextmanager
    def _use_format(self, tags: list[str]):
        if not tags:
            yield None
        else:
            self.format_tags.extend(tags)
            try:
                yield None
            finally:
                self.format_tags = self.format_tags[: -len(tags)]

    def _get_tag_name_for_docling_id(self, source_tag_id: str) -> Optional[str]:
        if source_tag_id in self._tag_name_by_docling_id_cache:
            tag_name = self._tag_name_by_docling_id_cache[source_tag_id]
            return tag_name or None
        if self.soup is None:
            return None
        tag = self.soup.find(attrs={_DATA_DOCLING_ID_ATTR: source_tag_id})
        tag_name = tag.name if isinstance(tag, Tag) else ""
        self._tag_name_by_docling_id_cache[source_tag_id] = tag_name
        return tag_name or None

    def _should_create_inline_group(
        self, annotated_text_list: AnnotatedTextList
    ) -> bool:
        if len(annotated_text_list) <= 1:
            return False
        # In non-render mode there are no source tag ids. Still keep mixed
        # inline formatting (e.g. <p>...<strong>...</strong>) as one flow.
        if all(
            annotated_text.source_tag_id is None
            for annotated_text in annotated_text_list
        ):
            return True
        # Allow paragraph-like block containers to contribute inline segments
        # when mixed with formatting tags (e.g., <p>text <strong>bold</strong>).
        inline_group_container_tags = {"p", "address", "summary", "td", "th"}
        for annotated_text in annotated_text_list:
            source_tag_id = annotated_text.source_tag_id
            if source_tag_id is None:
                return False
            tag_name = self._get_tag_name_for_docling_id(source_tag_id)
            if tag_name is None:
                return False
            if (
                tag_name not in _INLINE_HTML_TAGS
                and tag_name not in inline_group_container_tags
            ):
                return False
        return True

    @contextmanager
    def _use_inline_group(
        self,
        annotated_text_list: AnnotatedTextList,
        doc: DoclingDocument,
        force: bool = False,
    ) -> Iterator[RefItem | None]:
        """Create an inline group for annotated texts.

        Checks if annotated_text_list has more than one item and if so creates an inline
        group in which the text elements can then be generated. While the context manager
        is active the inline group is set as the current parent.

        Args:
            annotated_text_list (AnnotatedTextList): Annotated text
            doc (DoclingDocument): Currently used document

        Yields:
            The RefItem of the created InlineGroup, or None when the list has only one
                element and no group is created.
        """
        if self._disable_inline_group_depth > 0:
            yield None
            return
        if not force and not self._should_create_inline_group(annotated_text_list):
            yield None
            return
        inline_fmt = doc.add_group(
            label=GroupLabel.INLINE,
            parent=self.parents[self.level],
            content_layer=self.content_layer,
        )
        self.parents[self.level + 1] = inline_fmt
        self.level += 1
        try:
            yield inline_fmt.get_ref()
        finally:
            self.parents[self.level] = None
            self.level -= 1

    @contextmanager
    def _use_details(self, tag: Tag, doc: DoclingDocument):
        """Create a group with the content of a details tag.

        While the context manager is active, the hierarchy level is set one
        level higher as the cuurent parent.

        Args:
            tag: The details tag.
            doc: Currently used document.

        Yields:
            The group created for the details tag.
        """
        group = doc.add_group(
            name=tag.name,
            label=GroupLabel.SECTION,
            parent=self.parents[self.level],
            content_layer=self.content_layer,
        )
        self.parents[self.level + 1] = group
        self.level += 1
        try:
            yield group
        finally:
            self.parents[self.level + 1] = None
            self.level -= 1

    @contextmanager
    def _use_form_container(self, form_item: DocItem):
        """Create a form container group and set it as the current parent."""
        self.parents[self.level + 1] = form_item
        self.level += 1
        try:
            yield None
        finally:
            self.parents[self.level + 1] = None
            self.level -= 1

    @contextmanager
    def _use_footer(self, tag: Tag, doc: DoclingDocument):
        """Create a group with a footer.

        Create a group with the content of a footer tag. While the context manager
        is active, the hierarchy level is set one level higher as the cuurent parent.

        Args:
            tag: The footer tag.
            doc: Currently used document.
        """
        current_layer = self.content_layer
        self.content_layer = ContentLayer.FURNITURE
        self.parents[self.level + 1] = doc.add_group(
            name=tag.name,
            label=GroupLabel.SECTION,
            parent=self.parents[self.level],
            content_layer=self.content_layer,
        )
        self.level += 1
        try:
            yield None
        finally:
            self.parents[self.level + 1] = None
            self.level -= 1
            self.content_layer = current_layer

    @contextmanager
    def _use_table_cell_context(self):
        """Preserve the hierarchy level and parents during table cell processing.

        While the context manager is active, the hierarchy level and parents can be modified.
        When exiting, the original level and parents are restored.
        """
        original_level = self.level
        original_parents = self.parents.copy()
        try:
            yield
        finally:
            self.level = original_level
            self.parents = original_parents

    @contextmanager
    def _use_list_item_context(self, parent_item: RefItem | None) -> Iterator[None]:
        """Set up context for processing nested content within a list item.

        Args:
            parent_item: The list item to use as parent for nested content.
                If None, the context manager does nothing.

        While the context manager is active, the hierarchy level is increased
        and the parent is set. When exiting, the level and parent are restored.
        """
        if parent_item:
            self.parents[self.level + 1] = parent_item
            self.level += 1
            try:
                yield
            finally:
                self.parents[self.level + 1] = None
                self.level -= 1
        else:
            yield

    def _add_inline_runs(
        self,
        *,
        owner: TextItem,
        runs: AnnotatedTextList,
        tag: Tag,
        doc: DoclingDocument,
    ) -> None:
        """Add the runs of a heading, caption or code block in a leading InlineGroup."""
        group = doc.add_inline_group(parent=owner, content_layer=self.content_layer)
        for run in runs:
            text = HTMLDocumentBackend._clean_unicode(run.text)
            if not text:
                continue
            prov = self._make_text_prov_for_source_tag_ids(
                text=text,
                tag=tag,
                source_tag_ids=[run.source_tag_id] if run.source_tag_id else [],
            )
            if run.code:
                doc.add_code(
                    parent=group,
                    text=text,
                    orig=run.text,
                    content_layer=self.content_layer,
                    formatting=run.formatting,
                    hyperlink=run.hyperlink,
                    prov=prov,
                )
            else:
                doc.add_text(
                    parent=group,
                    label=run.text_label,
                    text=text,
                    orig=run.text,
                    content_layer=self.content_layer,
                    formatting=run.formatting,
                    hyperlink=run.hyperlink,
                    prov=prov,
                )

    def _handle_heading(self, tag: Tag, doc: DoclingDocument) -> list[RefItem]:
        added_ref = []
        tag_name = tag.name.lower()
        # set default content layer to BODY as soon as we encounter a heading
        self.content_layer = ContentLayer.BODY
        level = int(tag_name[1])
        annotated_text_list = self._extract_text_and_hyperlink_recursively(
            tag, find_parent_annotation=True
        )
        annotated_text = (
            annotated_text_list.normalize_whitespace().to_single_text_element()
        )
        text_clean = HTMLDocumentBackend._clean_unicode(annotated_text.text)
        prov = self._make_text_prov(
            text=text_clean,
            tag=tag,
            source_tag_id=annotated_text.source_tag_id,
        )
        # A heading with formatting or a link on only part of its text has no text of
        # its own: a leading InlineGroup holds its runs (see AGENTS.md).
        runs = (
            annotated_text_list.simplify_text_elements()
            .normalize_whitespace()
            .simplify_text_elements()
        )
        # A sole code or formula run also goes in the group: the heading keeps its
        # type (see AGENTS.md).
        rich = any(
            run.formatting != runs[0].formatting
            or run.hyperlink != runs[0].hyperlink
            or run.code != runs[0].code
            or run.formula != runs[0].formula
            or run.code
            or run.formula
            for run in runs
        )
        heading: TitleItem | SectionHeaderItem
        # the first level is for the title item
        if level == 1:
            for key in self.parents.keys():
                self.parents[key] = None
            self.level = 0
            heading = doc.add_title(
                "" if rich else text_clean,
                content_layer=self.content_layer,
                formatting=None if rich else annotated_text.formatting,
                hyperlink=None if rich else annotated_text.hyperlink,
                prov=prov,
            )
        # the other levels need to be lowered by 1 if a title was set
        else:
            level -= 1
            if level > self.level:
                # A skipped level has no item: its content stays in the same container.
                for i in range(self.level, level):
                    self.parents[i + 1] = self.parents[i]
                self.level = level
            elif level < self.level:
                # remove the tail
                for key in self.parents.keys():
                    if key > level + 1:
                        _log.debug(f"Remove the tail of level {key}")
                        self.parents[key] = None
                self.level = level
            heading = doc.add_heading(
                parent=self.parents[self.level],
                text="" if rich else text_clean,
                orig=annotated_text.text,
                level=self.level,
                content_layer=self.content_layer,
                formatting=None if rich else annotated_text.formatting,
                hyperlink=None if rich else annotated_text.hyperlink,
                prov=prov,
            )
        if rich:
            self._add_inline_runs(owner=heading, runs=runs, tag=tag, doc=doc)
        added_ref = [heading.get_ref()]
        # The structure is flat: the content of the section follows the heading in
        # the same container, not under the heading.
        self.parents[self.level + 1] = self.parents[self.level]
        self.level += 1
        for img_tag in tag("img"):
            if isinstance(img_tag, Tag):
                im_ref = self._emit_image(img_tag, doc)
                if im_ref:
                    added_ref.append(im_ref)
        return added_ref

    def _has_list_ancestor(self, elem: Tag, boundary: Tag) -> bool:
        """Check if element has a list ancestor between itself and boundary.

        Args:
            elem: The element to check
            boundary: The boundary element (typically the list item)

        Returns:
            True if a list ancestor exists, False otherwise
        """
        parent = elem.parent
        while parent and parent != boundary:
            if isinstance(parent, Tag) and parent.name in _LIST_TAGS:
                return True
            parent = parent.parent
        return False

    def _process_nested_element(
        self,
        elem,
        li: Tag,
        doc: DoclingDocument,
        processed_elements: set,
    ) -> None:
        """Process a single nested element within a list item.

        Args:
            elem: The element to process
            li: The parent list item tag
            doc: The DoclingDocument being built
            processed_elements: Set of element IDs already processed
        """
        if id(elem) in processed_elements:
            return
        processed_elements.add(id(elem))

        if isinstance(elem, Tag):
            if elem.name == "img":
                self._emit_image(elem, doc)
            elif elem.name in _LIST_TAGS:
                # Only process top-level lists (not nested within other lists)
                if not self._has_list_ancestor(elem, li):
                    self._handle_block(elem, doc)
                    self.parents[self.level + 1] = None
            elif elem.name == "table":
                # Dispatch nested tables to the block handler so they are parsed
                # as tables instead of being flattened into the list item text.
                # No _has_list_ancestor-style guard is needed here (unlike the
                # list branch): _handle_block consumes the whole table, so its
                # descendants are never re-walked by _process_nested_element.
                self._handle_block(elem, doc)
                self.parents[self.level + 1] = None
            else:
                # Recursively process children for other elements (like divs)
                for child in elem.children:
                    self._process_nested_element(child, li, doc, processed_elements)

    def _process_list_item_nested_content(
        self,
        li: Tag,
        doc: DoclingDocument,
        processed_elements: set,
    ) -> None:
        """Process nested content (images, lists, etc.) within a list item in DOM order.

        Args:
            li: The list item tag
            doc: The DoclingDocument being built
            processed_elements: Set of element IDs already processed to avoid duplicates
        """
        for child in li.children:
            self._process_nested_element(child, li, doc, processed_elements)

    def _add_list_item_with_content(
        self,
        tag: Tag,
        doc: DoclingDocument,
        parent: RefItem,
        enumerated: bool = False,
        marker: str = "",
        extra_formatting: Optional[Formatting] = None,
    ) -> Optional[RefItem]:
        """Helper method to add a list item with its content.

        Handles both simple and complex content with inline groups.
        Returns the created list item or None if no content.
        """
        # Extract text and hyperlinks
        parts = self._extract_text_and_hyperlink_recursively(
            tag, ignore_list=True, find_parent_annotation=True
        )
        min_parts = parts.simplify_text_elements().normalize_whitespace()
        item_text = _resolve_line_breaks("".join([el.text for el in min_parts])).strip()

        if not item_text:
            return None

        if len(min_parts) > 1 or min_parts[0].formula or min_parts[0].code:
            # Complex content - create list item with inline group. A sole formula
            # or code run is in the group too, so that it keeps its type.
            item_prov = self._make_text_prov(text=item_text, tag=tag)
            list_item = doc.add_list_item(
                text="",
                enumerated=enumerated,
                marker=marker,
                parent=parent,
                content_layer=self.content_layer,
                prov=item_prov,
            )
            self.parents[self.level + 1] = list_item
            self.level += 1

            with self._use_inline_group(min_parts, doc, force=True):
                compacted_parts = self._compact_adjacent_single_char_parts(min_parts)
                # Already normalized as one block above -- no per-run strip. A <br> is not
                # whitespace there, so it can still sit at an edge of the item: trim it.
                text_parts = [
                    _resolve_line_breaks(annotated_text.text)
                    for annotated_text, _ in compacted_parts
                ]
                non_blank = [i for i, text in enumerate(text_parts) if text.strip()]
                first, last = non_blank[0], non_blank[-1]
                text_parts[first] = text_parts[first].lstrip()
                text_parts[last] = text_parts[last].rstrip()
                for i, (annotated_text, source_tag_ids) in enumerate(compacted_parts):
                    text_part = text_parts[i]
                    # A run that only held <br> tags stays as a "\n" run between its
                    # neighbours, so they do not merge (`**Bold***italic*`).
                    if not text_part or not first <= i <= last:
                        continue
                    clean_text = HTMLDocumentBackend._clean_unicode(text_part)

                    # Apply extra formatting if provided
                    formatting = annotated_text.formatting
                    if extra_formatting:
                        if extra_formatting.bold:
                            if formatting is None:
                                formatting = Formatting()
                            formatting.bold = True

                    prov = self._make_text_prov_for_source_tag_ids(
                        text=clean_text,
                        tag=tag,
                        source_tag_ids=source_tag_ids,
                    )

                    if annotated_text.code:
                        doc.add_code(
                            parent=self.parents[self.level],
                            text=clean_text,
                            orig=text_part,
                            content_layer=self.content_layer,
                            formatting=formatting,
                            hyperlink=annotated_text.hyperlink,
                            prov=prov,
                        )
                    else:
                        doc.add_text(
                            parent=self.parents[self.level],
                            label=annotated_text.text_label,
                            text=clean_text,
                            orig=text_part,
                            content_layer=self.content_layer,
                            formatting=formatting,
                            hyperlink=annotated_text.hyperlink,
                            prov=prov,
                        )

            self.parents[self.level] = None
            self.level -= 1
            return list_item
        else:
            # Simple content - single text element
            annotated_text = min_parts[0]
            text = _resolve_line_breaks(
                re.sub(r"\s+|\n+", " ", annotated_text.text)
            ).strip()
            clean_text = HTMLDocumentBackend._clean_unicode(text)
            prov = self._make_text_prov(
                text=clean_text,
                tag=tag,
                source_tag_id=annotated_text.source_tag_id,
            )

            # Apply extra formatting if provided
            formatting = annotated_text.formatting
            if extra_formatting:
                if extra_formatting.bold:
                    if formatting is None:
                        formatting = Formatting()
                    formatting.bold = True

            list_item = doc.add_list_item(
                text=clean_text,
                enumerated=enumerated,
                marker=marker,
                orig=text,
                parent=parent,
                content_layer=self.content_layer,
                formatting=formatting,
                hyperlink=annotated_text.hyperlink,
                prov=prov,
            )
            return list_item

    def _emit_task_list_inputs(
        self, inputs_in_li: list[Tag], doc: DoclingDocument
    ) -> None:
        """Emit the checkbox items of a task-list <li> under the list group."""
        for input_tag in inputs_in_li:
            if isinstance(input_tag, Tag):
                self._emit_input(input_tag, doc)

    def _is_task_list_item(
        self, li: Tag, inputs_in_li: list[Tag], custom_checkboxes_in_li: list[Tag]
    ) -> bool:
        """Whether the <li> is the pure GFM task-list form: bare checkbox
        input(s) plus inline text, with no block content."""
        if not inputs_in_li or custom_checkboxes_in_li:
            return False
        if not all(self._is_input_checkbox_or_radio_tag(t) for t in inputs_in_li):
            return False
        return li.find(_BLOCK_TAGS) is None

    @staticmethod
    def _description_list_children(dl: Tag) -> list[PageElement]:
        """The <dt>/<dd> elements of a <dl>, including those wrapped in a <div>
        (HTML allows wrapping each group of <dt> and <dd> elements in a <div>;
        accordion markup sometimes nests several)."""
        children: list[PageElement] = []
        for child in dl.find_all(["dt", "dd", "div"], recursive=False):
            if isinstance(child, Tag) and child.name == "div":
                children.extend(HTMLDocumentBackend._description_list_children(child))
            else:
                children.append(child)
        return children

    def _handle_list(  # noqa: C901
        self, tag: Tag, doc: DoclingDocument
    ) -> list[RefItem]:
        """Parse a list tag and return the items added at the current level."""
        added_refs: list[RefItem] = []
        tag_name = tag.name.lower()
        start: Optional[int] = None
        name: str = ""
        is_ordered = tag_name == "ol"
        is_description = tag_name == "dl"

        if is_description:
            name = "description list"
        elif is_ordered:
            start_attr = tag.get("start")
            if isinstance(start_attr, str):
                start = _parse_ol_start(start_attr)
            name = "ordered list" + (f" start {start}" if start is not None else "")
        else:
            name = "list"

        # Children of <ul>/<ol> other than <li> are invalid HTML, but common in CMS
        # output. Those before the first <li> precede the list. The others interrupt
        # it, like the interleaved blocks of the DOCX backend (#3896): the list is
        # closed, the content is emitted at the parent level, and the following items
        # open a new list group that continues the numbering.
        leading: list[PageElement] = []
        if not is_description:
            leading = list(
                takewhile(
                    lambda node: not (isinstance(node, Tag) and node.name == "li"),
                    tag.contents,
                )
            )
            added_refs.extend(self._walk_nodes(tag, leading, doc))

        # Create the list container
        def open_list_group(group_start: Optional[int]) -> ListGroup:
            group_name = name
            if is_ordered and group_start is not None:
                group_name = f"ordered list start {group_start}"
            group = doc.add_list_group(
                name=group_name,
                parent=self.parents[self.level],
                content_layer=self.content_layer,
            )
            added_refs.append(group.get_ref())
            self.parents[self.level + 1] = group
            self.ctx.list_ordered_flag_by_ref[group.self_ref] = is_ordered
            if is_ordered and group_start is not None:
                self.ctx.list_start_by_ref[group.self_ref] = group_start
            self.level += 1
            return group

        if (
            not is_ordered
            and not is_description
            and self._is_invisible_wrapper_list(tag)
        ):
            for li in tag.find_all("li", recursive=False):
                if not isinstance(li, Tag):
                    continue
                for sublist in li.find_all(_LIST_TAGS, recursive=False):
                    if isinstance(sublist, Tag):
                        self._handle_block(sublist, doc)
            return added_refs

        list_group: Optional[ListGroup] = open_list_group(start)

        # Track the number of list items added (not all children)
        list_item_counter: int = 0

        # Handle description lists (<dl> with <dt> and <dd>)
        if is_description:
            current_dt_item = None
            dd_group = None  # Group for multiple <dd> under same <dt>

            children = self._description_list_children(tag)

            for i, child in enumerate(children):
                if not isinstance(child, Tag):
                    continue

                child_name = child.name.lower()

                if child_name == "dt":
                    dd_group = None

                    # Add term with bold formatting
                    bold_formatting = Formatting()
                    bold_formatting.bold = True
                    current_dt_item = self._add_list_item_with_content(
                        tag=child,
                        doc=doc,
                        parent=list_group,
                        extra_formatting=bold_formatting,
                    )
                    if current_dt_item:
                        self.parents[self.level + 1] = current_dt_item
                    with self._use_list_item_context(current_dt_item):
                        for nested in child.find_all("dl", recursive=False):
                            self._handle_list(nested, doc)

                elif child_name == "dd":
                    has_nested_dl = child.find("dl", recursive=False) is not None
                    if has_nested_dl and current_dt_item:
                        # Close current descriptions group before processing nested <dl>
                        dd_group = None
                        # If <dd> contains a nested <dl>, process it directly under the term item
                        # Don't create a list item for the <dd> itself to avoid double indentation
                        with self._use_list_item_context(current_dt_item):
                            processed_elements = set()
                            self._process_list_item_nested_content(
                                child, doc, processed_elements
                            )
                    else:
                        # For regular <dd> without nested <dl>, create/use descriptions group
                        if dd_group is None and current_dt_item:
                            dd_group = doc.add_list_group(
                                name="descriptions",
                                parent=current_dt_item,
                                content_layer=self.content_layer,
                            )

                        # dd_group should exist at this point (or fall back to list_group)
                        dd_parent = dd_group or list_group

                        dd_item = self._add_list_item_with_content(
                            tag=child,
                            doc=doc,
                            parent=dd_parent,
                        )

                        # Process nested content (images, lists, etc.) in the description
                        content_parent = dd_item or dd_parent
                        with self._use_list_item_context(content_parent):
                            processed_elements = set()
                            self._process_list_item_nested_content(
                                child, doc, processed_elements
                            )

            self.parents[self.level + 1] = None
            self.level -= 1
            return added_refs

        # For each child of this list (ul/ol) after the leading content
        prev_item: Optional[RefItem] = None
        for li in tag.contents[len(leading) :]:
            if isinstance(li, NavigableString) and (
                isinstance(li, PreformattedString) or not li.strip()
            ):
                continue

            if not (isinstance(li, Tag) and li.name == "li"):
                if isinstance(li, Tag) and li.name in {"ul", "ol"} and prev_item:
                    # A nested list is a sub-list of the preceding list item
                    with self._use_list_item_context(prev_item):
                        self._walk_nodes(tag, [li], doc)
                else:
                    if list_group is not None:
                        self.parents[self.level + 1] = None
                        self.level -= 1
                    parent = self.parents[self.level] or doc.body
                    n_children = len(parent.children)
                    added_refs.extend(self._walk_nodes(tag, [li], doc))
                    if list_group is not None and len(parent.children) == n_children:
                        # Nothing was added, e.g. a <br>: the list stays open
                        self.parents[self.level + 1] = list_group
                        self.level += 1
                    else:
                        list_group = None
                        prev_item = None

            else:
                if list_group is None:
                    if is_ordered and start is None:
                        start = 1
                    list_group = open_list_group(
                        start + list_item_counter if start is not None else None
                    )

                # 1) determine the marker: an explicit marker set on the item
                # wins, otherwise use the counter
                marker: str = self._get_list_style_marker(li) or (
                    f"{start + list_item_counter}."
                    if is_ordered and start is not None
                    else ""
                )

                # 2) Find inputs and checkboxes in this <li>
                inputs_in_li = [
                    input_tag
                    for input_tag in li.find_all("input")
                    if input_tag.find_parent("li") is li
                ]
                custom_checkboxes_in_li = [
                    checkbox_tag
                    for checkbox_tag in li.find_all(
                        lambda item: (
                            isinstance(item, Tag) and self._is_custom_checkbox_tag(item)
                        )
                    )
                    if checkbox_tag.find_parent("li") is li
                ]

                # GFM task-list form: the whole <li> is a bare checkbox input
                # plus inline text (e.g. <li><input checked>done</li>). The text
                # belongs to the checkbox item, so no separate list item is
                # created for it - that used to render the checkbox on its own
                # bullet *after* the text.
                task_list_inputs = self._is_task_list_item(
                    li, inputs_in_li, custom_checkboxes_in_li
                )

                # 3) Add the list item using the helper function
                list_item = None
                if not task_list_inputs:
                    list_item = self._add_list_item_with_content(
                        tag=li,
                        doc=doc,
                        parent=list_group,
                        enumerated=is_ordered,
                        marker=marker,
                    )
                    if list_item is None and any(
                        not self._has_list_ancestor(elem, li)
                        for elem in li.find_all(["table", "img"])
                    ):
                        # An item without text still holds its table or image
                        list_item = doc.add_list_item(
                            text="",
                            enumerated=is_ordered,
                            marker=marker,
                            parent=list_group,
                            content_layer=self.content_layer,
                            prov=self._make_text_prov(text="", tag=li),
                        )

                # Increment counter only when a list item is actually added
                if list_item:
                    list_item_counter += 1
                    prev_item = list_item

                if list_item or inputs_in_li or custom_checkboxes_in_li:
                    if task_list_inputs:
                        self._emit_task_list_inputs(inputs_in_li, doc)
                        continue

                    with self._use_list_item_context(list_item):
                        # Handle inputs and checkboxes
                        if inputs_in_li or custom_checkboxes_in_li:
                            for input_tag in inputs_in_li:
                                if isinstance(input_tag, Tag):
                                    self._emit_input(input_tag, doc)
                            for checkbox_tag in custom_checkboxes_in_li:
                                if isinstance(checkbox_tag, Tag):
                                    self._emit_custom_checkbox(checkbox_tag, doc)

                        # 4) Process nested content (images, lists, etc.) in DOM order
                        processed_elements = set()
                        self._process_list_item_nested_content(
                            li, doc, processed_elements
                        )
                else:
                    # No content, but check for nested lists (including those wrapped in divs)
                    for sublist in li(_LIST_TAGS):
                        if isinstance(sublist, Tag):
                            # Check if this list has a ul/ol/dl ancestor within the current li
                            has_list_ancestor = self._has_list_ancestor(sublist, li)

                            if not has_list_ancestor:
                                self._handle_block(sublist, doc)

        if list_group is not None:
            self.parents[self.level + 1] = None
            self.level -= 1
        return added_refs

    @staticmethod
    def _inline_css_property(style: str, property_name: str) -> str | None:
        """Return the value of a CSS property from an inline style string, or None."""
        name = property_name.lower()
        for declaration in style.split(";"):
            parts = declaration.split(":", 1)
            if len(parts) != 2:
                continue
            prop, value = parts[0].strip().lower(), parts[1].strip()
            if prop == name:
                return value
        return None

    @staticmethod
    def _get_list_style_marker(li: Tag) -> str:
        """Return the CSS string marker set by list-style-type on li, or empty string."""
        style = li.get("style")
        if not isinstance(style, str):
            return ""
        value = HTMLDocumentBackend._inline_css_property(style, "list-style-type")
        if value is None:
            return ""
        # CSS string values are enclosed in matching quotes: `'3. '` or `"3. "`.
        if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
            return value[1:-1].strip()
        return ""

    @staticmethod
    def _has_text_outside_sublists(element: Tag) -> bool:
        """Return True when element has text that is not inside a nested list."""
        for child in element.children:
            if isinstance(child, Tag):
                if child.name in _LIST_TAGS:
                    continue
                if HTMLDocumentBackend._has_text_outside_sublists(child):
                    return True
            elif str(child).strip():
                return True
        return False

    @staticmethod
    def _is_invisible_wrapper_list(ul: Tag) -> bool:
        """Return True when every <li> in ul has list-style-type: none and no visible text."""
        found_li = False
        for child in ul.children:
            if not (isinstance(child, Tag) and child.name == "li"):
                continue
            found_li = True
            style = child.get("style", "")
            if not isinstance(style, str):
                return False
            lst = HTMLDocumentBackend._inline_css_property(style, "list-style-type")
            if lst is None or lst.lower() != "none":
                return False
            if HTMLDocumentBackend._has_text_outside_sublists(child):
                return False
        return found_li

    @staticmethod
    def _get_cell_header_flags(
        html_cell: Tag, col_header: bool, row_header: bool
    ) -> tuple[bool, bool]:
        """Return the `column_header` and `row_header` flags of a table cell.

        The `scope` attribute of a `<th>` names the cells that it is a header
        for (HTML Standard, the th element): `col` and `colgroup` make it a
        column header, `row` and `rowgroup` a row header. Without a valid
        `scope`, the flags come from the cells of the row: `col_header` is set
        when the row has no `<td>`, `row_header` when the row only has `<th>`
        cells that span more than one row.
        """
        if html_cell.name == "th":
            scope = html_cell.get("scope")
            if isinstance(scope, str):
                scope = scope.lower()
                if scope in ("col", "colgroup"):
                    return True, False
                if scope in ("row", "rowgroup"):
                    return False, True
        return (
            col_header and not row_header,
            row_header or ((not col_header) and html_cell.name == "th"),
        )

    @staticmethod
    def _unwrap_table_sections(tag: Tag) -> None:
        """Lift the rows of a table's row groups into the table itself.

        The HTML table model places tfoot rows after all other row groups,
        wherever the tfoot element appears in the source (HTML 4 required it
        before tbody), so tfoot elements move to the end before unwrapping.
        """
        for t in cast(list[Tag], tag.find_all("tfoot", recursive=False)):
            tag.append(t.extract())
        for t in cast(list[Tag], tag.find_all(_TABLE_SECTION_TAGS, recursive=False)):
            t.unwrap()

    @staticmethod
    def _table_grid(tag: Tag) -> tuple[int, int, list[_TableRow]]:
        """Return the size of the grid of a table and the rows it holds.

        `_table_rows` decides which rows take part in the grid and which grid
        row they start in; this method adds the cells and the width. The row
        groups of the table (`thead`, `tbody`, `tfoot`) are unwrapped into the
        table first.

        Args:
            tag: The `<table>` element.

        Returns:
            The number of rows, the number of columns, and the rows of the grid.
        """
        HTMLDocumentBackend._unwrap_table_sections(tag)
        num_rows, table_rows = HTMLDocumentBackend._table_rows(tag)
        grid_row_cell_spans: list[list[tuple[int, int]]] = [[] for _ in range(num_rows)]
        for table_row in table_rows:
            cell_spans: list[tuple[int, int]] = []
            for cell in table_row.cells:
                col_span, row_span = HTMLDocumentBackend._get_cell_spans(cell)
                if table_row.row_header:
                    row_span -= 1
                cell_spans.append((col_span, row_span))
            grid_row_cell_spans[table_row.grid_row].extend(cell_spans)
        num_cols = table_width(
            grid_row_cell_spans, max_width=_max_table_columns(num_rows)
        )
        return num_rows, num_cols, table_rows

    @staticmethod
    def get_html_table_row_col(tag: Tag) -> tuple[int, int]:
        """Compute the size of the grid of an HTML table, taking spans into account.

        The size comes from `_table_grid`, which also returns the rows of the
        table, so a caller that converts the table reads the rows once.

        Args:
            tag: The `<table>` element.

        Returns:
            The number of rows and the number of columns of the grid.
        """
        num_rows, num_cols, _ = HTMLDocumentBackend._table_grid(tag)
        return num_rows, num_cols

    def _handle_block(self, tag: Tag, doc: DoclingDocument) -> list[RefItem]:  # noqa: C901
        added_refs = []
        tag_name = tag.name.lower()

        if tag_name == "figure":
            # Track only blocks in this figure. A nested figure handles its
            # own caption, even when it creates a placeholder for a video.
            self._figure_owners.append(None)
            try:
                added_refs.extend(
                    self._walk(tag, doc, skip_tags=frozenset({"figcaption"}))
                )
            finally:
                owner = self._figure_owners.pop()
            if id(tag) not in self._captioned_figure_ids:
                caption_tag = tag.find("figcaption", recursive=False)
                if isinstance(caption_tag, Tag):
                    cap_item = self._emit_caption(caption_tag, doc)
                    if cap_item is not None:
                        if owner is None:
                            added_refs.append(add_empty_owner(doc, cap_item).get_ref())
                        else:
                            owner.captions.append(cap_item.get_ref())

        elif tag_name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            heading_refs = self._handle_heading(tag, doc)
            added_refs.extend(heading_refs)

        elif tag_name in _LIST_TAGS:
            added_refs.extend(self._handle_list(tag, doc))

        elif tag_name in {"p", "address", "summary"}:
            text_list = self._extract_text_and_hyperlink_recursively(
                tag, find_parent_annotation=True
            )
            annotated_texts: AnnotatedTextList = text_list.simplify_text_elements()
            for part in annotated_texts.split_by_newline():
                part = part.normalize_whitespace()
                compacted_part = self._compact_adjacent_single_char_parts(part)
                # A bare CodeItem would serialize as a code block.
                with self._use_inline_group(
                    part, doc, force=len(part) == 1 and bool(part[0].code)
                ) as inline_ref:
                    for annotated_text, source_tag_ids in compacted_part:
                        # See above: a surviving whitespace-only run is a significant boundary.
                        if annotated_text.text:
                            seg_clean = HTMLDocumentBackend._clean_unicode(
                                annotated_text.text
                            )
                            if annotated_text.code:
                                prov = self._make_text_prov_for_source_tag_ids(
                                    text=seg_clean,
                                    tag=tag,
                                    source_tag_ids=source_tag_ids,
                                )
                                docling_code = doc.add_code(
                                    parent=self.parents[self.level],
                                    text=seg_clean,
                                    orig=annotated_text.text,
                                    content_layer=self.content_layer,
                                    formatting=annotated_text.formatting,
                                    hyperlink=annotated_text.hyperlink,
                                    prov=prov,
                                )
                                if inline_ref is None:
                                    added_refs.append(docling_code.get_ref())
                            else:
                                prov = self._make_text_prov_for_source_tag_ids(
                                    text=seg_clean,
                                    tag=tag,
                                    source_tag_ids=source_tag_ids,
                                )
                                docling_text = doc.add_text(
                                    parent=self.parents[self.level],
                                    label=annotated_text.text_label,
                                    text=seg_clean,
                                    orig=annotated_text.text,
                                    content_layer=self.content_layer,
                                    formatting=annotated_text.formatting,
                                    hyperlink=annotated_text.hyperlink,
                                    prov=prov,
                                )
                                if inline_ref is None:
                                    added_refs.append(docling_text.get_ref())
                    if inline_ref is not None:
                        added_refs.append(inline_ref)

            for img_tag in tag("img"):
                if isinstance(img_tag, Tag):
                    self._emit_image(img_tag, doc)
            for input_tag in tag("input"):
                if isinstance(input_tag, Tag):
                    input_ref = self._emit_input(input_tag, doc)
                    if input_ref is not None:
                        added_refs.append(input_ref)
            for checkbox_tag in tag.find_all(
                lambda item: (
                    isinstance(item, Tag) and self._is_custom_checkbox_tag(item)
                )
            ):
                if isinstance(checkbox_tag, Tag):
                    checkbox_ref = self._emit_custom_checkbox(checkbox_tag, doc)
                    if checkbox_ref is not None:
                        added_refs.append(checkbox_ref)

        elif tag_name == "table":
            num_rows, num_cols, table_rows = self._table_grid(tag)
            data_e = TableData(num_rows=num_rows, num_cols=num_cols)
            table_prov = self._make_prov(text="", tag=tag)
            # A <table> may carry its own <caption>; keep it non-recursive so that
            # a nested table does not steal the caption of its ancestor.
            cap_tag = tag.find("caption", recursive=False)
            cap_item = (
                self._emit_caption(cap_tag, doc) if isinstance(cap_tag, Tag) else None
            )
            docling_table = doc.add_table(
                data=data_e,
                parent=self.parents[self.level],
                prov=table_prov,
                content_layer=self.content_layer,
                caption=cap_item,
            )
            if self._figure_owners and self._figure_owners[-1] is None:
                self._figure_owners[-1] = docling_table
            added_refs.append(docling_table.get_ref())
            self.parse_table_data(
                tag, doc, docling_table, num_rows, num_cols, table_rows=table_rows
            )

        elif tag_name in {"stamp", "signature"}:
            _class_name = PictureClassificationLabel.STAMP.value
            if tag_name == "signature":
                _class_name = PictureClassificationLabel.SIGNATURE.value
            placeholder: PictureItem = doc.add_picture(
                parent=self.parents[self.level],
                content_layer=self.content_layer,
            )
            placeholder.meta = PictureMeta(
                classification=PictureClassificationMetaField(
                    predictions=[
                        PictureClassificationPrediction(
                            class_name=_class_name,
                        )
                    ],
                ),
            )
            text = self.get_text(tag).strip()
            doc.add_text(
                label=DocItemLabel.TEXT,
                text=HTMLDocumentBackend._clean_unicode(text),
                orig=text,
                parent=placeholder,
            )

        elif tag_name in {"pre"}:
            # handle monospace code snippets (pre).
            text_list = self._extract_text_and_hyperlink_recursively(
                tag, find_parent_annotation=True, keep_newlines=True
            )
            # This backend maps <pre> to code, so the code mark of inner <code> tags
            # adds nothing here; clear it so that it does not split the block into runs.
            annotated_texts = AnnotatedTextList(
                part.model_copy(update={"code": False}) for part in text_list
            ).simplify_text_elements()
            # Preformatted content: every interior space is significant, so only the block
            # edges are trimmed (HTML drops the newline right after `<pre>`).
            if annotated_texts:
                head = annotated_texts[0]
                annotated_texts[0] = head.model_copy(
                    update={"text": head.text.lstrip("\n")}
                )
                tail = annotated_texts[-1]
                annotated_texts[-1] = tail.model_copy(
                    update={"text": tail.text.rstrip()}
                )
            language_hint = self._code_language_hint(tag)
            if (
                self._figure_owners
                and self._figure_owners[-1] is None
                and len(annotated_texts) > 1
            ):
                # The caption belongs to the whole block, not to one styled run.
                runs = AnnotatedTextList(
                    part.model_copy(
                        update={"text": part.text.replace(_BR_SENTINEL, "\n")}
                    )
                    for part in annotated_texts
                )
                block = doc.add_code(
                    parent=self.parents[self.level],
                    text="",
                    content_layer=self.content_layer,
                    code_language=detect_code_language(
                        "".join(part.text for part in runs), hint=language_hint
                    ),
                )
                self._add_inline_runs(owner=block, runs=runs, tag=tag, doc=doc)
                self._figure_owners[-1] = block
                return [block.get_ref()]
            with self._use_inline_group(annotated_texts, doc) as inline_ref:
                for i, annotated_text in enumerate(annotated_texts):
                    # In preformatted text, each <br> is a newline. No strip: the block
                    # edges are trimmed above and every interior space is significant.
                    text_orig = annotated_text.text.replace(_BR_SENTINEL, "\n")
                    if not text_orig:
                        continue
                    if _BR_SENTINEL in annotated_text.text and not text_orig.strip():
                        # The run only held <br> tags. Between two runs it is a line break,
                        # as a plain run: whitespace never goes inside a code run.
                        if 0 < i < len(annotated_texts) - 1:
                            doc.add_text(
                                parent=self.parents[self.level],
                                label=DocItemLabel.TEXT,
                                text="\n",
                                content_layer=self.content_layer,
                            )
                        continue
                    text_clean = HTMLDocumentBackend._clean_unicode(text_orig)
                    prov = self._make_prov(
                        text=text_clean,
                        tag=tag,
                        source_tag_id=annotated_text.source_tag_id,
                    )
                    docling_code2 = doc.add_code(
                        parent=self.parents[self.level],
                        text=text_clean,
                        orig=text_orig,
                        code_language=detect_code_language(
                            text_clean, hint=language_hint
                        ),
                        content_layer=self.content_layer,
                        formatting=annotated_text.formatting,
                        hyperlink=annotated_text.hyperlink,
                        prov=prov,
                    )
                    if self._figure_owners and self._figure_owners[-1] is None:
                        self._figure_owners[-1] = docling_code2
                    if inline_ref is None:
                        added_refs.append(docling_code2.get_ref())
            if inline_ref is not None:
                added_refs.append(inline_ref)

        elif tag_name == "footer":
            with self._use_footer(tag, doc):
                self._walk(tag, doc)

        elif tag_name == "details":
            with self._use_details(tag, doc) as details_group:
                self._walk(tag, doc)
            # Return the group so a table cell holding the details can claim it
            # instead of leaving it after the table.
            added_refs.append(details_group.get_ref())
        return added_refs

    @staticmethod
    def _is_form_container(tag: Tag) -> bool:
        classes = tag.get("class")
        if not classes:
            return False
        class_values = [classes] if isinstance(classes, str) else classes
        return _FORM_CONTAINER_CLASS in class_values

    def _nearest_form_container_ancestor(self, tag: Tag) -> Optional[Tag]:
        for parent in tag.parents:
            if isinstance(parent, Tag) and self._is_form_container(parent):
                return parent
        return None

    def _is_tag_in_current_form_scope(self, tag: Tag, form_tag: Tag) -> bool:
        return self._nearest_form_container_ancestor(tag) is form_tag

    @staticmethod
    def _is_form_semantic_id(tag_id: Optional[str]) -> bool:
        if not tag_id:
            return False
        return bool(
            _FORM_KEY_ID_RE.match(tag_id)
            or _FORM_MARKER_ID_RE.match(tag_id)
            or _FORM_VALUE_ID_RE.match(tag_id)
        )

    def _should_flatten_info_text(self, tag: Tag) -> bool:
        if "info-text" not in self._get_tag_classes(tag):
            return False
        return not self._is_form_semantic_id(self._get_html_id(tag))

    def _emit_flattened_text_tag(
        self, tag: Tag, doc: DoclingDocument
    ) -> Optional[RefItem]:
        # Keep full textual payload of info-text blocks even when descendants
        # share ids with key/value tags consumed elsewhere in the same form.
        text_raw = self.get_text(tag)
        _, text_clean = self._normalize_form_text(text_raw)
        if not text_clean:
            return None
        prov = self._make_text_prov(
            text=text_clean,
            tag=tag,
        )
        text_item = doc.add_text(
            parent=self.parents[self.level],
            label=DocItemLabel.TEXT,
            text=text_clean,
            orig=text_raw,
            content_layer=self.content_layer,
            prov=prov,
        )
        return text_item.get_ref()

    def _ensure_tag_html_id(self, tag: Tag) -> str:
        existing = self._get_html_id(tag)
        if existing is not None:
            return existing
        self._generated_html_id_counter += 1
        generated = f"docling_auto_input_{self._generated_html_id_counter}"
        tag["id"] = generated
        return generated

    @staticmethod
    def _is_value_in_key_scope(key_tag: Tag, value_tag: Tag) -> bool:
        if key_tag is value_tag:
            return True
        if any(parent is key_tag for parent in value_tag.parents):
            return True
        key_parent = key_tag.parent
        value_parent = value_tag.parent
        if key_parent is not None and key_parent is value_parent:
            return True
        return False

    @staticmethod
    def _dom_distance_between_tags(left_tag: Tag, right_tag: Tag) -> int:
        if left_tag is right_tag:
            return 0

        left_chain: list[Tag] = [left_tag]
        left_chain.extend(
            parent for parent in left_tag.parents if isinstance(parent, Tag)
        )
        right_chain: list[Tag] = [right_tag]
        right_chain.extend(
            parent for parent in right_tag.parents if isinstance(parent, Tag)
        )

        left_positions = {id(tag): idx for idx, tag in enumerate(left_chain)}
        best_distance: Optional[int] = None
        for right_idx, right_ancestor in enumerate(right_chain):
            left_idx = left_positions.get(id(right_ancestor))
            if left_idx is None:
                continue
            distance = left_idx + right_idx
            if best_distance is None or distance < best_distance:
                best_distance = distance

        return best_distance if best_distance is not None else 10_000

    def _select_form_value_entries(
        self,
        key_tag: Optional[Tag],
        marker_entries: list[tuple[int, Tag]],
        value_entries: list[tuple[Optional[int], int, Tag]],
    ) -> list[tuple[Optional[int], int, Tag]]:
        if not value_entries:
            return []

        anchor_tag: Optional[Tag] = None
        if key_tag is not None:
            anchor_tag = key_tag
        elif marker_entries:
            anchor_tag = marker_entries[0][1]

        grouped_entries: dict[
            tuple[str, int], list[tuple[Optional[int], int, Tag]]
        ] = {}
        for value_index, dom_order, value_tag in value_entries:
            group_key = (
                ("idx", value_index) if value_index is not None else ("dom", dom_order)
            )
            grouped_entries.setdefault(group_key, []).append(
                (value_index, dom_order, value_tag)
            )

        selected_entries: list[tuple[Optional[int], int, Tag]] = []
        for entries in grouped_entries.values():
            ranked_entries = sorted(
                entries,
                key=lambda entry: (
                    (
                        0
                        if (
                            key_tag is not None
                            and self._is_value_in_key_scope(key_tag, entry[2])
                        )
                        else 1
                    )
                    if key_tag is not None
                    else 0,
                    (
                        self._dom_distance_between_tags(anchor_tag, entry[2])
                        if anchor_tag is not None
                        else 0
                    ),
                    (
                        0
                        if (
                            entry[2].name in {"input", "select", "textarea"}
                            or self._is_checkbox_like_tag(entry[2])
                        )
                        else 1
                    ),
                    entry[1],
                ),
            )
            selected_entries.append(ranked_entries[0])

        selected_entries.sort(
            key=lambda entry: (
                entry[0] is None,
                entry[0] if entry[0] is not None else entry[1],
                entry[1],
            )
        )
        return selected_entries

    @staticmethod
    def _get_table_cell(tag: Tag) -> Optional[Tag]:
        parent_cell = tag.find_parent(["td", "th"])
        return parent_cell if isinstance(parent_cell, Tag) else None

    @staticmethod
    def _is_bbox_within_any_table(
        value_bbox: BoundingBox, table_bboxes: list[BoundingBox], threshold: float = 0.9
    ) -> bool:
        for table_bbox in table_bboxes:
            if value_bbox.intersection_over_self(table_bbox) >= threshold:
                return True
        return False

    def _should_ignore_table_kv_link(
        self, key_tag: Tag, value_tag: Tag, table_bboxes: list[BoundingBox]
    ) -> bool:
        key_table = key_tag.find_parent("table")
        value_table = value_tag.find_parent("table")
        key_cell = self._get_table_cell(key_tag)
        value_cell = self._get_table_cell(value_tag)
        if key_table is not None or value_table is not None:
            if key_table is not value_table:
                return True
            if key_cell is None or value_cell is None:
                return True
            if key_cell is value_cell:
                return False
            key_row = key_cell.find_parent("tr")
            value_row = value_cell.find_parent("tr")
            if key_row is not None and key_row is value_row:
                return False
            if key_cell.parent is not None and key_cell.parent is value_cell.parent:
                return False
            if (
                self._dom_distance_between_tags(key_cell, value_cell) <= 4
                and key_table is value_table
            ):
                return False
            if key_cell is not value_cell:
                return True

        if key_table is None and value_table is None and table_bboxes:
            value_rendered = self._get_rendered_bbox_for_tag(value_tag)
            if value_rendered and self._is_bbox_within_any_table(
                value_rendered.bbox, table_bboxes
            ):
                return True

        return False

    @staticmethod
    def _extract_text_excluding_ids(tag: Tag, excluded_ids: set[str]) -> str:
        def _extract(node: PageElement) -> list[str]:
            if isinstance(node, NavigableString):
                return [str(node)]
            if isinstance(node, Tag):
                node_id = node.get("id")
                if node_id and node_id in excluded_ids:
                    return []
                parts: list[str] = []
                for child in node:
                    parts.extend(_extract(child))
                if node.name in {"p", "li"}:
                    parts.append(" ")
                return parts
            return []

        return "".join(_extract(tag))

    @staticmethod
    def _extract_direct_text(tag: Tag) -> str:
        parts: list[str] = []
        for child in tag.contents:
            if isinstance(child, NavigableString):
                parts.append(str(child))
        return "".join(parts)

    @staticmethod
    def _normalize_form_text(text: str) -> tuple[str, str]:
        raw = re.sub(r"\s+", " ", text).strip()
        return raw, HTMLDocumentBackend._clean_unicode(raw)

    @staticmethod
    def _infer_form_value_kind(value_tag: Tag) -> Literal["read_only", "fillable"]:
        if HTMLDocumentBackend._is_checkbox_like_tag(value_tag):
            return "fillable"
        if (
            value_tag.find(
                lambda item: (
                    isinstance(item, Tag)
                    and HTMLDocumentBackend._is_checkbox_like_tag(item)
                )
            )
            is not None
        ):
            return "fillable"

        classes = HTMLDocumentBackend._get_tag_classes(value_tag)
        fillable_class_hints = {
            "input",
            "input-box",
            "input-field",
            "input_field",
            "text-input",
            "text-box",
            "textbox",
            "form-control",
        }
        if classes & fillable_class_hints:
            return "fillable"
        if any(
            class_name.endswith(("-input", "_input", "-input-box"))
            for class_name in classes
        ):
            return "fillable"

        if value_tag.name in {"input", "select", "textarea"}:
            return "fillable"
        if value_tag.find(["input", "select", "textarea"]) is not None:
            return "fillable"
        return "read_only"

    @staticmethod
    def _get_tag_classes(tag: Tag) -> set[str]:
        classes = tag.get("class")
        if not classes:
            return set()
        if isinstance(classes, str):
            return {classes}
        return {str(value) for value in classes if isinstance(value, str)}

    @staticmethod
    def _code_language_hint(tag: Tag) -> str | None:
        """Pick the language class a highlighter set on the ``<pre>`` or ``<code>``.

        A ``language-``/``lang-`` prefixed class is preferred so an unrelated
        utility class on the same element cannot outrank a real hint.
        """
        tokens: set[str] = set()
        for element in (tag, *tag.find_all("code")):
            tokens |= HTMLDocumentBackend._get_tag_classes(element)

        prefixed = sorted(t for t in tokens if t.lower().startswith(_HINT_PREFIXES))
        bare = sorted(tokens - set(prefixed))
        for token in (*prefixed, *bare):
            if normalize_code_language(token) is not CodeLanguageLabel.UNKNOWN:
                return token
        return None

    @staticmethod
    def _has_inline_display_style(tag: Tag) -> bool:
        style_attr = tag.get("style")
        if not isinstance(style_attr, str):
            return False
        display_match = re.search(r"display\s*:\s*([^;]+)", style_attr, flags=re.I)
        if display_match is None:
            return False
        display_value = display_match.group(1).strip().lower()
        return display_value.startswith("inline") or display_value == "contents"

    def _should_buffer_tag_text_inline(self, tag: Tag) -> bool:
        tag_name = tag.name.lower()
        if tag_name in _INLINE_HTML_TAGS:
            return True
        # Treat explicit inline-styled divs like inline wrappers.
        if tag_name == "div" and self._has_inline_display_style(tag):
            return True
        return False

    @staticmethod
    def _is_input_checkbox_or_radio_tag(tag: Tag) -> bool:
        if tag.name != "input":
            return False
        input_type = str(tag.get("type", "")).strip().lower()
        return input_type in {"checkbox", "radio"}

    @staticmethod
    def _is_generic_text_input_candidate(tag: Tag) -> bool:
        if tag.name != "input":
            return False
        input_type = str(tag.get("type", "")).strip().lower()
        if input_type in {
            "hidden",
            "checkbox",
            "radio",
            "submit",
            "button",
            "reset",
            "file",
            "image",
            "color",
            "range",
            "date",
            "datetime-local",
            "month",
            "time",
            "week",
        }:
            return False
        return True

    @staticmethod
    def _is_custom_checkbox_tag(tag: Tag) -> bool:
        return bool(
            HTMLDocumentBackend._get_tag_classes(tag) & _CUSTOM_CHECKBOX_CLASSES
        )

    @staticmethod
    def _is_checkbox_like_tag(tag: Tag) -> bool:
        return HTMLDocumentBackend._is_input_checkbox_or_radio_tag(
            tag
        ) or HTMLDocumentBackend._is_custom_checkbox_tag(tag)

    @staticmethod
    def _extract_text_excluding_tag_obj_ids(
        tag: Tag, excluded_obj_ids: set[int]
    ) -> str:
        def _extract(node: PageElement) -> list[str]:
            if isinstance(node, NavigableString):
                return [str(node).replace(_BR_SENTINEL, "\n")]
            if isinstance(node, Tag):
                if id(node) in excluded_obj_ids:
                    return []
                parts: list[str] = []
                for child in node.contents:
                    parts.extend(_extract(child))
                if node.name in {"p", "li", "div", "label", "span", "td", "th"}:
                    parts.append(" ")
                return parts
            return []

        return "".join(_extract(tag))

    @staticmethod
    def _has_direct_checkbox_like_child(tag: Tag) -> bool:
        for child in tag.find_all(recursive=False):
            if isinstance(child, Tag) and HTMLDocumentBackend._is_checkbox_like_tag(
                child
            ):
                return True
        return False

    def _is_checkbox_label_container(self, tag: Tag) -> bool:
        classes = self._get_tag_classes(tag)
        if not (classes & _CHECKBOX_CONTAINER_CLASSES):
            return False
        return self._has_direct_checkbox_like_child(tag)

    def _is_checkbox_label_tag(self, tag: Tag) -> bool:
        if self._is_checkbox_like_tag(tag):
            return False
        if "checkbox-label" in self._get_tag_classes(tag):
            return True
        parent = tag.parent
        if isinstance(parent, Tag) and self._is_checkbox_label_container(parent):
            return True
        return False

    @staticmethod
    def _normalize_checkbox_text(text: str) -> str:
        compact = re.sub(r"\s+", " ", text).strip()
        if not compact:
            return ""
        if compact.lower() in _CHECKBOX_MARK_TEXTS:
            return ""
        return HTMLDocumentBackend._clean_unicode(compact)

    @staticmethod
    def _is_checkbox_checked(tag: Tag) -> bool:
        if HTMLDocumentBackend._is_input_checkbox_or_radio_tag(tag):
            if tag.has_attr("checked"):
                return True
            aria_checked = str(tag.get("aria-checked", "")).strip().lower()
            return aria_checked in {"true", "1", "yes", "on"}

        classes = HTMLDocumentBackend._get_tag_classes(tag)
        if "checked" in classes:
            return True

        aria_checked = str(tag.get("aria-checked", "")).strip().lower()
        if aria_checked in {"true", "1", "yes", "on"}:
            return True

        data_checked = str(tag.get("data-checked", "")).strip().lower()
        if data_checked in {"true", "1", "yes", "on"}:
            return True

        text = re.sub(r"\s+", "", HTMLDocumentBackend.get_text(tag))
        return text.lower() in _CHECKBOX_MARK_TEXTS

    @staticmethod
    def _get_checkbox_label_for_tag(tag: Tag) -> Optional[DocItemLabel]:
        if not HTMLDocumentBackend._is_checkbox_like_tag(tag):
            return None
        return (
            DocItemLabel.CHECKBOX_SELECTED
            if HTMLDocumentBackend._is_checkbox_checked(tag)
            else DocItemLabel.CHECKBOX_UNSELECTED
        )

    def _extract_checkbox_text_and_consumed_label_obj_ids(  # noqa: C901
        self, checkbox_tag: Tag
    ) -> tuple[str, set[int], list[Tag]]:
        consumed_tag_obj_ids: set[int] = set()
        consumed_label_tags: list[Tag] = []
        parent = checkbox_tag.parent if isinstance(checkbox_tag.parent, Tag) else None
        seen_label_obj_ids: set[int] = set()

        def _add_label_tag(label_tag: Tag) -> None:
            label_obj_id = id(label_tag)
            if label_obj_id in seen_label_obj_ids:
                return
            seen_label_obj_ids.add(label_obj_id)
            consumed_tag_obj_ids.add(label_obj_id)
            consumed_label_tags.append(label_tag)

        def _label_texts(tags: list[Tag]) -> list[str]:
            texts: list[str] = []
            for label_tag in tags:
                raw = self.get_text(label_tag)
                normalized = self._normalize_checkbox_text(raw)
                if normalized:
                    texts.append(normalized)
            return texts

        # Native checkbox/radio with explicit <label for="..."> in the same option container.
        if checkbox_tag.name == "input":
            input_id = self._get_html_id(checkbox_tag)
            if input_id:
                # Collect labels explicitly pointing to this checkbox/radio.
                if self.soup is not None:
                    for label_tag in self.soup.find_all(
                        "label", attrs={"for": input_id}
                    ):
                        if isinstance(label_tag, Tag):
                            _add_label_tag(label_tag)
                # Backward-compatible local search (same parent container).
                if parent is not None:
                    for sibling in parent.find_all("label", recursive=False):
                        if sibling.get("for") == input_id:
                            _add_label_tag(sibling)

            # Input wrapped by a <label> ... <input ...> ... </label>
            wrapping_label = checkbox_tag.find_parent("label")
            if isinstance(wrapping_label, Tag):
                _add_label_tag(wrapping_label)

            # ARIA linkage to label element(s), if present.
            aria_labelledby = checkbox_tag.get("aria-labelledby")
            if isinstance(aria_labelledby, str) and self.soup is not None:
                for labelledby_id in aria_labelledby.split():
                    labelledby_tag = self.soup.find(id=labelledby_id)
                    if isinstance(labelledby_tag, Tag):
                        _add_label_tag(labelledby_tag)

            explicit_texts = _label_texts(consumed_label_tags)
            if explicit_texts:
                return (
                    " ".join(explicit_texts),
                    consumed_tag_obj_ids,
                    consumed_label_tags,
                )

        if parent is not None:
            parent_classes = self._get_tag_classes(parent)

            # Pattern: checkbox + sibling span.checkbox-label inside .checkbox-container
            if "checkbox-container" in parent_classes:
                label_texts: list[str] = []
                for sibling in parent.find_all(recursive=False):
                    if not isinstance(sibling, Tag) or sibling is checkbox_tag:
                        continue
                    if "checkbox-label" not in self._get_tag_classes(sibling):
                        continue
                    text = self._normalize_checkbox_text(self.get_text(sibling))
                    _add_label_tag(sibling)
                    if text:
                        label_texts.append(text)
                if label_texts:
                    return (
                        " ".join(label_texts),
                        consumed_tag_obj_ids,
                        consumed_label_tags,
                    )

            # Pattern: checkbox + neighbour text in .checkbox-item or parent text in .checkbox-option/.option
            if parent_classes & {"checkbox-item", "checkbox-option", "option"}:
                has_direct_label_text = any(
                    isinstance(child, NavigableString)
                    and bool(self._normalize_checkbox_text(str(child)))
                    for child in parent.contents
                )
                for sibling in parent.find_all(recursive=False):
                    if not isinstance(sibling, Tag) or sibling is checkbox_tag:
                        continue
                    if self._is_checkbox_like_tag(sibling):
                        continue
                    _add_label_tag(sibling)
                raw = self._extract_text_excluding_tag_obj_ids(
                    parent, {id(checkbox_tag)}
                )
                text = self._normalize_checkbox_text(raw)
                if text:
                    if has_direct_label_text:
                        _add_label_tag(parent)
                    return text, consumed_tag_obj_ids, consumed_label_tags

        # Last fallback: custom checkbox text inside the element itself.
        if checkbox_tag.name != "input":
            raw = self.get_text(checkbox_tag)
            text = self._normalize_checkbox_text(raw)
            if text:
                return text, consumed_tag_obj_ids, consumed_label_tags

        return "", consumed_tag_obj_ids, consumed_label_tags

    @staticmethod
    def _extract_input_like_text(tag: Tag) -> str:
        if tag.name == "input":
            for attr in ("value", "placeholder", "name"):
                val = tag.get(attr)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            return ""

        if tag.name == "textarea":
            return HTMLDocumentBackend.get_text(tag).strip()

        if tag.name == "select":
            selected_option: Optional[Tag] = None
            for option in tag.find_all("option"):
                if option.has_attr("selected"):
                    selected_option = option
                    break
            if selected_option is None:
                first_option = tag.find("option")
                if isinstance(first_option, Tag):
                    selected_option = first_option
            if selected_option is not None:
                selected_text = HTMLDocumentBackend.get_text(selected_option).strip()
                if selected_text:
                    return selected_text
                selected_value = selected_option.get("value")
                if isinstance(selected_value, str) and selected_value.strip():
                    return selected_value.strip()
            select_value = tag.get("value")
            if isinstance(select_value, str) and select_value.strip():
                return select_value.strip()
            return ""

        return ""

    def _extract_form_value_text(self, value_tag: Tag) -> str:
        # Input elements carry their user-visible content in attributes, not inner text.
        if value_tag.name in {"input", "textarea", "select"}:
            return self._extract_input_like_text(value_tag)

        if value_tag.find(["input", "textarea", "select"]) is None:
            return HTMLDocumentBackend.get_text(value_tag)

        parts: list[str] = []

        def _collect(node: PageElement) -> None:
            if isinstance(node, NavigableString):
                parts.append(str(node))
                return
            if not isinstance(node, Tag):
                return
            if self._is_invisible_tag(node):
                return
            if node.name in {"input", "textarea", "select"}:
                input_text = self._extract_input_like_text(node)
                if input_text:
                    parts.append(input_text)
                parts.append(" ")
                return
            for child in node.contents:
                _collect(child)
            if node.name in {"p", "li", "div", "label", "span", "td", "th", "tr", "br"}:
                parts.append(" ")

        _collect(value_tag)
        return "".join(parts)

    @staticmethod
    def _extract_form_marker_text(marker_tag: Tag) -> str:
        return HTMLDocumentBackend.get_text(marker_tag)

    @staticmethod
    def _is_form_semantic_tag(tag: Tag) -> bool:
        return HTMLDocumentBackend._is_form_semantic_id(
            HTMLDocumentBackend._get_html_id(tag)
        )

    def _merge_adjacent_form_values(
        self, values: list[_ExtractedFormValue]
    ) -> list[_ExtractedFormValue]:
        if len(values) <= 1:
            return values

        merged_values: list[_ExtractedFormValue] = []
        current = values[0]
        current_is_char_run = len(current.text.strip()) == 1
        current_source_tag_ids: list[str] = [
            tag_id for tag_id in [self._get_tag_id(current.tag)] if tag_id is not None
        ]

        def _flush_current() -> None:
            nonlocal current, current_source_tag_ids
            if len(current_source_tag_ids) > 1 or (
                current.prov is None and current_source_tag_ids
            ):
                current.prov = self._make_text_prov_for_source_tag_ids(
                    text=current.text,
                    tag=current.tag,
                    source_tag_ids=current_source_tag_ids,
                )
            merged_values.append(current)

        for next_value in values[1:]:
            next_text = next_value.text.strip()
            next_is_char = len(next_text) == 1
            can_merge_text = (
                current_is_char_run
                and next_is_char
                and current.checkbox_label is None
                and next_value.checkbox_label is None
                and current.kind == next_value.kind
            )
            left_source = self._get_tag_id(current.tag)
            right_source = self._get_tag_id(next_value.tag)
            can_merge_bbox = (
                left_source is not None
                and right_source is not None
                and self._are_source_tag_ids_inline_neighbors(left_source, right_source)
            )
            can_merge_dom = (
                current.tag.parent is next_value.tag.parent
                and current_is_char_run
                and next_is_char
            )

            if can_merge_text and (can_merge_bbox or can_merge_dom):
                current.text = f"{current.text}{next_value.text}"
                current.orig = f"{current.orig}{next_value.orig}"
                current.order = min(current.order, next_value.order)
                if right_source is not None:
                    current_source_tag_ids.append(right_source)
                current_is_char_run = True
            else:
                _flush_current()
                current = next_value
                current_is_char_run = len(current.text.strip()) == 1
                current_source_tag_ids = [
                    tag_id
                    for tag_id in [self._get_tag_id(current.tag)]
                    if tag_id is not None
                ]

        _flush_current()
        return merged_values

    def _emit_custom_checkbox(
        self, checkbox_tag: Tag, doc: DoclingDocument
    ) -> Optional[RefItem]:
        if self._is_suppressed_tag(checkbox_tag):
            return None
        checkbox_label = self._get_checkbox_label_for_tag(checkbox_tag)
        if checkbox_label is None:
            return None
        (
            checkbox_text,
            _,
            checkbox_label_tags,
        ) = self._extract_checkbox_text_and_consumed_label_obj_ids(checkbox_tag)
        prov = self._make_checkbox_with_label_prov(
            text=checkbox_text,
            checkbox_tag=checkbox_tag,
            label_tags=checkbox_label_tags,
        )
        checkbox_item = doc.add_text(
            parent=self.parents[self.level],
            label=checkbox_label,
            text=checkbox_text,
            content_layer=self.content_layer,
            formatting=self._formatting,
            hyperlink=self.hyperlink,
            prov=prov,
        )
        return checkbox_item.get_ref()

    @contextmanager
    def _suppress_tag_ids(self, tag_ids: set[str]):
        if not tag_ids:
            yield None
            return
        self._suppressed_tag_ids_stack.append(tag_ids)
        try:
            yield None
        finally:
            self._suppressed_tag_ids_stack.pop()

    @contextmanager
    def _suppress_tag_obj_ids(self, tag_obj_ids: set[int]):
        if not tag_obj_ids:
            yield None
            return
        self._suppressed_tag_obj_ids_stack.append(tag_obj_ids)
        try:
            yield None
        finally:
            self._suppressed_tag_obj_ids_stack.pop()

    def _is_suppressed_tag(self, tag: Tag) -> bool:
        if self._is_invisible_tag(tag):
            return True
        if self._is_tag_outside_capture_area(tag):
            return True
        tag_obj_id = id(tag)
        if any(tag_obj_id in obj_ids for obj_ids in self._suppressed_tag_obj_ids_stack):
            return True
        tag_ids = set()
        if html_id := self._get_html_id(tag):
            tag_ids.add(html_id)
        if docling_id := self._get_tag_id(tag):
            tag_ids.add(docling_id)
        if not tag_ids:
            return False
        return any(bool(ids & tag_ids) for ids in self._suppressed_tag_ids_stack)

    @contextmanager
    def _use_form_fields_by_key_id(
        self, fields_by_key_id: dict[str, _ExtractedFormField]
    ):
        self._form_fields_by_key_id_stack.append(dict(fields_by_key_id))
        try:
            yield None
        finally:
            self._form_fields_by_key_id_stack.pop()

    def _has_pending_form_field_in_subtree(self, tag: Tag) -> bool:
        if not self._form_fields_by_key_id_stack:
            return False
        field_map = self._form_fields_by_key_id_stack[-1]
        if not field_map:
            return False

        tag_id = self._get_html_id(tag)
        if tag_id is not None and tag_id in field_map:
            return True

        for descendant in tag.find_all(True):
            descendant_id = descendant.get("id")
            if isinstance(descendant_id, str) and descendant_id in field_map:
                return True
        return False

    def _consume_form_field_for_tag(self, tag: Tag) -> Optional[_ExtractedFormField]:
        tag_id = self._get_html_id(tag)
        if tag_id is None:
            return None
        for field_map in reversed(self._form_fields_by_key_id_stack):
            field = field_map.pop(tag_id, None)
            if field is not None:
                for mapped_tag_id, mapped_field in list(field_map.items()):
                    if mapped_field is field:
                        field_map.pop(mapped_tag_id, None)
                return field
        return None

    def _consume_form_fields_in_subtree(self, tag: Tag) -> list[_ExtractedFormField]:
        if not self._form_fields_by_key_id_stack:
            return []
        field_map = self._form_fields_by_key_id_stack[-1]
        extracted_fields: list[_ExtractedFormField] = []
        consumed_field_ids: set[int] = set()
        for _, field in list(field_map.items()):
            field_obj_id = id(field)
            if field_obj_id in consumed_field_ids:
                continue
            field_tags: list[Tag] = []
            if field.key_tag is not None:
                field_tags.append(field.key_tag)
            if field.marker is not None:
                field_tags.append(field.marker.tag)
            field_tags.extend(value.tag for value in field.values)
            if not field_tags:
                continue
            if any(
                field_tag is tag or any(parent is tag for parent in field_tag.parents)
                for field_tag in field_tags
            ):
                extracted_fields.append(field)
                consumed_field_ids.add(field_obj_id)
                for pop_tag_id, pop_field in list(field_map.items()):
                    if pop_field is field:
                        field_map.pop(pop_tag_id, None)
        return extracted_fields

    def _is_lonely_key_covered_by_table(self, key_tag: Tag) -> bool:
        key_tag_id = self._get_html_id(key_tag)
        if key_tag_id is None:
            return False

        table_cell = self._get_table_cell(key_tag)
        if table_cell is None:
            return False

        remaining_raw = self._extract_text_excluding_ids(table_cell, {key_tag_id})
        _, remaining_clean = self._normalize_form_text(remaining_raw)
        if remaining_clean:
            return False

        for descendant in table_cell.descendants:
            if descendant is key_tag:
                continue
            if isinstance(descendant, Tag):
                if any(parent is key_tag for parent in descendant.parents):
                    continue
                return False
            if isinstance(descendant, NavigableString):
                if any(parent is key_tag for parent in descendant.parents):
                    continue
                if str(descendant).strip():
                    return False

        return True

    def _iter_form_scan_parents(self, tag: Tag, max_depth: int = 3) -> list[Tag]:
        parents: list[Tag] = []
        current: Optional[Tag] = tag.parent if isinstance(tag.parent, Tag) else None
        depth = 0
        while current is not None and depth < max_depth:
            parents.append(current)
            if self._is_form_container(current) or current.name in {
                "table",
                "tbody",
                "thead",
                "tfoot",
                "tr",
            }:
                break
            current = current.parent if isinstance(current.parent, Tag) else None
            depth += 1
        return parents

    def _is_simple_extra_text_candidate(self, tag: Tag) -> bool:
        if self._is_invisible_tag(tag):
            return False
        if self._is_form_semantic_id(self._get_html_id(tag)):
            return False
        classes = self._get_tag_classes(tag)
        if any(
            class_name in {"section-title", "grid-header", "line-items-header"}
            or class_name in {"title", "summary-title"}
            or class_name.endswith(("-header", "_header", "-title", "_title"))
            for class_name in classes
        ):
            return False
        if tag.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            return False
        if self._is_checkbox_like_tag(tag):
            return True
        if (
            tag.find(
                lambda item: (
                    isinstance(item, Tag)
                    and item is not tag
                    and self._is_form_semantic_id(self._get_html_id(item))
                )
            )
            is not None
        ):
            return False

        direct_tag_children = [
            child for child in tag.find_all(recursive=False) if isinstance(child, Tag)
        ]
        has_direct_text = any(
            isinstance(child, NavigableString) and bool(str(child).strip())
            for child in tag.contents
        )
        if len(direct_tag_children) > 3 and not has_direct_text:
            return False

        raw = self._extract_text_excluding_tag_obj_ids(tag, set())
        _, clean = self._normalize_form_text(raw)
        if not clean:
            return False
        if len(clean) > 140 and len(direct_tag_children) > 1:
            return False
        return True

    def _add_field_item_from_extracted(
        self,
        field: _ExtractedFormField,
        doc: DoclingDocument,
        parent: Optional[Union[DocItem, GroupItem]],
    ) -> list[RefItem]:
        refs: list[RefItem] = []
        doc_with_fields = cast(Any, doc)
        field_item = doc_with_fields.add_field_item(
            parent=parent,
            content_layer=self.content_layer,
        )
        refs.append(field_item.get_ref())

        parts: list[tuple[int, Literal["key", "marker", "value", "text"], Any]] = []
        if field.key_tag is not None and field.key_text:
            parts.append((field.key_order, "key", field))
        if field.marker is not None:
            parts.append((field.marker.order, "marker", field.marker))
        for value in field.values:
            parts.append((value.order, "value", value))
        for extra_text in field.extra_texts:
            parts.append((extra_text.order, "text", extra_text))

        for _, part_type, payload in sorted(parts, key=lambda part: part[0]):
            if part_type == "key":
                field_key = doc_with_fields.add_field_key(
                    text=field.key_text,
                    orig=field.key_orig,
                    prov=field.key_prov,
                    parent=field_item,
                    content_layer=self.content_layer,
                )
                refs.append(field_key.get_ref())
            elif part_type == "marker":
                marker = cast(_ExtractedFormMarker, payload)
                marker_item = doc.add_text(
                    label=DocItemLabel.MARKER,
                    text=marker.text,
                    orig=marker.orig,
                    prov=marker.prov,
                    parent=field_item,
                    content_layer=self.content_layer,
                )
                refs.append(marker_item.get_ref())
            elif part_type == "text":
                extra_text = cast(_ExtractedFormText, payload)
                text_item = doc.add_text(
                    label=extra_text.label,
                    text=extra_text.text,
                    orig=extra_text.orig,
                    prov=extra_text.prov,
                    parent=field_item,
                    content_layer=self.content_layer,
                )
                refs.append(text_item.get_ref())
            else:
                value = cast(_ExtractedFormValue, payload)
                if value.checkbox_label is not None:
                    checkbox_item = doc.add_text(
                        label=value.checkbox_label,
                        text=value.text,
                        orig=value.orig,
                        prov=value.prov,
                        parent=field_item,
                        content_layer=self.content_layer,
                    )
                    refs.append(checkbox_item.get_ref())
                else:
                    field_value = doc_with_fields.add_field_value(
                        text=value.text,
                        orig=value.orig,
                        prov=value.prov,
                        parent=field_item,
                        content_layer=self.content_layer,
                        kind=value.kind,
                    )
                    refs.append(field_value.get_ref())

        return refs

    def _extract_form_region(self, form_tag: Tag) -> Optional[_ExtractedFormRegion]:  # noqa: C901
        key_tags: dict[str, Tag] = {}
        key_orders: dict[str, int] = {}
        first_order_by_key: dict[str, int] = {}
        markers_by_key: dict[str, list[tuple[int, Tag]]] = {}
        values_by_key: dict[str, list[tuple[Optional[int], int, Tag]]] = {}
        all_tags = [
            tag
            for tag in cast(list[Tag], form_tag.find_all(True))
            if self._is_tag_in_current_form_scope(tag, form_tag)
            and not self._is_invisible_tag(tag)
        ]
        tag_order_by_obj_id: dict[int, int] = {
            id(tag): idx for idx, tag in enumerate(all_tags, start=1)
        }

        for tag in all_tags:
            tag_id = tag.get("id")
            if not isinstance(tag_id, str):
                continue
            dom_order = tag_order_by_obj_id[id(tag)]

            value_match = _FORM_VALUE_ID_RE.match(tag_id)
            if value_match:
                key_id = value_match.group("key_id")
                value_id = value_match.group("value_id")
                value_index = int(value_id) if value_id.isdigit() else None
                values_by_key.setdefault(key_id, []).append(
                    (value_index, dom_order, tag)
                )
                first_order_by_key.setdefault(key_id, dom_order)
                continue

            marker_match = _FORM_MARKER_ID_RE.match(tag_id)
            if marker_match:
                key_id = marker_match.group("key_id")
                markers_by_key.setdefault(key_id, []).append((dom_order, tag))
                first_order_by_key.setdefault(key_id, dom_order)
                continue

            key_match = _FORM_KEY_ID_RE.match(tag_id)
            if key_match:
                key_id = key_match.group("key_id")
                if key_id not in key_tags:
                    key_tags[key_id] = tag
                    key_orders[key_id] = dom_order
                first_order_by_key.setdefault(key_id, dom_order)

        fields: list[_ExtractedFormField] = []
        consumed_tag_ids: set[str] = set()

        table_bboxes: list[BoundingBox] = []
        if self._rendered_bbox_by_id:
            for table_tag in form_tag.find_all("table"):
                if isinstance(table_tag, Tag):
                    rendered = self._get_rendered_bbox_for_tag(table_tag)
                    if rendered is not None:
                        table_bboxes.append(rendered.bbox)

        key_ids_in_order = sorted(
            first_order_by_key.keys(), key=lambda key_id: first_order_by_key[key_id]
        )
        assigned_extra_tag_obj_ids: set[int] = set()

        for key_id in key_ids_in_order:
            key_tag = key_tags.get(key_id)

            marker_entries = list(markers_by_key.get(key_id, []))
            if key_tag is not None:
                in_scope_markers = [
                    entry
                    for entry in marker_entries
                    if self._is_value_in_key_scope(key_tag, entry[1])
                ]
                if in_scope_markers:
                    marker_entries = in_scope_markers
            marker_entries.sort(key=lambda entry: entry[0])

            value_entries = list(values_by_key.get(key_id, []))
            if key_tag is not None:
                value_entries = [
                    entry
                    for entry in value_entries
                    if not self._should_ignore_table_kv_link(
                        key_tag, entry[2], table_bboxes
                    )
                ]
            value_entries = self._select_form_value_entries(
                key_tag=key_tag,
                marker_entries=marker_entries,
                value_entries=value_entries,
            )
            if (
                key_tag is not None
                and self._is_checkbox_like_tag(key_tag)
                and not any(entry[2] is key_tag for entry in value_entries)
            ):
                key_as_value_order = key_orders.get(
                    key_id, first_order_by_key.get(key_id, 0)
                )
                value_entries.append((0, key_as_value_order, key_tag))
                value_entries.sort(
                    key=lambda entry: (
                        entry[0] is None,
                        entry[0] if entry[0] is not None else entry[1],
                        entry[1],
                    )
                )

            marker: Optional[_ExtractedFormMarker] = None
            if marker_entries:
                marker_tag = marker_entries[0][1]
                marker_text_raw = self._extract_form_marker_text(marker_tag)
                marker_orig, marker_text = self._normalize_form_text(marker_text_raw)
                if marker_text:
                    marker = _ExtractedFormMarker(
                        tag=marker_tag,
                        order=marker_entries[0][0],
                        orig=marker_orig,
                        text=marker_text,
                        prov=self._make_text_prov(text=marker_text, tag=marker_tag),
                    )
                    marker_tag_id = self._get_html_id(marker_tag)
                    if marker_tag_id is not None:
                        consumed_tag_ids.add(marker_tag_id)
                else:
                    marker_tag_id = self._get_html_id(marker_tag)
                    if marker_tag_id is not None:
                        consumed_tag_ids.add(marker_tag_id)

            value_tags = [entry[2] for entry in value_entries]
            excluded_ids = {
                tag_id
                for tag_id in (tag.get("id") for tag in value_tags)
                if isinstance(tag_id, str)
            }
            if marker is not None:
                marker_id = self._get_html_id(marker.tag)
                if marker_id is not None:
                    excluded_ids.add(marker_id)

            key_orig = ""
            key_text = ""
            key_prov: Optional[ProvenanceItem] = None
            if key_tag is not None:
                if key_tag.name in {"input", "select", "textarea"}:
                    key_text_raw = self._extract_form_value_text(key_tag)
                else:
                    descendant_value_count = len(
                        [
                            descendant
                            for descendant in key_tag.find_all(True)
                            if self._is_form_semantic_id(self._get_html_id(descendant))
                            and _FORM_VALUE_ID_RE.match(
                                self._get_html_id(descendant) or ""
                            )
                        ]
                    )
                    if descendant_value_count > 3:
                        key_text_raw = self._extract_direct_text(key_tag)
                    else:
                        key_text_raw = self._extract_text_excluding_ids(
                            key_tag, excluded_ids
                        )
                key_orig, key_text = self._normalize_form_text(key_text_raw)
                key_prov = self._make_text_prov(text=key_text, tag=key_tag)
                if len(value_tags) > 8 and len(key_text) > 120:
                    key_orig = ""
                    key_text = ""
                    key_prov = None

            if key_tag is None and marker is None and not value_tags:
                continue
            if (
                key_tag is not None
                and marker is None
                and not key_text
                and not value_tags
            ):
                continue

            values: list[_ExtractedFormValue] = []
            for _, value_order, value_tag in value_entries:
                checkbox_label = self._get_checkbox_label_for_tag(value_tag)
                consumed_label_tag_obj_ids: set[int] = set()
                checkbox_label_tags: list[Tag] = []
                value_kind = self._infer_form_value_kind(value_tag)
                if checkbox_label is not None:
                    (
                        value_text,
                        consumed_label_tag_obj_ids,
                        checkbox_label_tags,
                    ) = self._extract_checkbox_text_and_consumed_label_obj_ids(
                        value_tag
                    )
                    value_orig = value_text
                else:
                    value_text_raw = self._extract_form_value_text(value_tag)
                    value_orig, value_text = self._normalize_form_text(value_text_raw)
                values.append(
                    _ExtractedFormValue(
                        tag=value_tag,
                        order=value_order,
                        orig=value_orig,
                        text=value_text,
                        prov=(
                            self._make_checkbox_with_label_prov(
                                text=value_text,
                                checkbox_tag=value_tag,
                                label_tags=checkbox_label_tags,
                            )
                            if checkbox_label is not None
                            else self._make_text_prov(text=value_text, tag=value_tag)
                        ),
                        kind=value_kind,
                        checkbox_label=checkbox_label,
                        consumed_label_tag_obj_ids=consumed_label_tag_obj_ids,
                        checkbox_label_tags=checkbox_label_tags,
                    )
                )
                value_tag_id = self._get_html_id(value_tag)
                if value_tag_id is not None:
                    consumed_tag_ids.add(value_tag_id)
            values = self._merge_adjacent_form_values(values)

            if key_text and key_prov is None:
                if marker is not None and marker.prov is not None:
                    key_prov = marker.prov
                elif values and values[0].prov is not None:
                    key_prov = values[0].prov

            component_tag_obj_ids: set[int] = {id(value.tag) for value in values}
            component_tag_obj_ids.update(id(tag) for tag in value_tags)
            if key_tag is not None:
                component_tag_obj_ids.add(id(key_tag))
            if marker is not None:
                component_tag_obj_ids.add(id(marker.tag))
            consumed_label_obj_ids: set[int] = set()
            for value in values:
                consumed_label_obj_ids.update(value.consumed_label_tag_obj_ids)
            seen_extra_tag_obj_ids: set[int] = set()
            extra_texts: list[_ExtractedFormText] = []
            parent_tags_to_scan: list[Tag] = []
            if key_tag is not None:
                parent_tags_to_scan.extend(self._iter_form_scan_parents(key_tag))
            if marker is not None:
                parent_tags_to_scan.extend(self._iter_form_scan_parents(marker.tag))
            for value in values:
                parent_tags_to_scan.extend(self._iter_form_scan_parents(value.tag))

            seen_parent_tag_obj_ids: set[int] = set()
            unique_parent_tags_to_scan: list[Tag] = []
            for parent_tag in parent_tags_to_scan:
                parent_tag_obj_id = id(parent_tag)
                if parent_tag_obj_id in seen_parent_tag_obj_ids:
                    continue
                seen_parent_tag_obj_ids.add(parent_tag_obj_id)
                unique_parent_tags_to_scan.append(parent_tag)

            for parent_tag in unique_parent_tags_to_scan:
                component_direct_child_indices: list[int] = []
                direct_children = [
                    child
                    for child in parent_tag.find_all(recursive=False)
                    if isinstance(child, Tag)
                ]
                for idx, child in enumerate(direct_children):
                    child_obj_id = id(child)
                    if child_obj_id in component_tag_obj_ids:
                        component_direct_child_indices.append(idx)
                        continue
                    if any(
                        descendant_obj_id in component_tag_obj_ids
                        for descendant_obj_id in [
                            id(descendant) for descendant in child.find_all(True)
                        ]
                    ):
                        component_direct_child_indices.append(idx)

                if component_direct_child_indices:
                    min_idx = min(component_direct_child_indices)
                    max_idx = max(component_direct_child_indices)
                else:
                    min_idx = 0
                    max_idx = len(direct_children) - 1

                for idx, sibling_tag in enumerate(direct_children):
                    if idx < (min_idx - 1) or idx > (max_idx + 1):
                        continue
                    sibling_obj_id = id(sibling_tag)
                    if sibling_obj_id in component_tag_obj_ids:
                        continue
                    if self._is_invisible_tag(sibling_tag):
                        continue
                    if any(
                        id(descendant) in component_tag_obj_ids
                        for descendant in sibling_tag.find_all(True)
                    ):
                        continue
                    if sibling_obj_id in seen_extra_tag_obj_ids:
                        continue
                    if sibling_obj_id in assigned_extra_tag_obj_ids:
                        continue
                    if sibling_obj_id in consumed_label_obj_ids:
                        continue
                    sibling_html_id = self._get_html_id(sibling_tag)
                    if sibling_html_id is not None and self._is_form_semantic_id(
                        sibling_html_id
                    ):
                        continue
                    if not self._is_simple_extra_text_candidate(sibling_tag):
                        continue
                    sibling_text_raw = self._extract_text_excluding_tag_obj_ids(
                        sibling_tag, component_tag_obj_ids | consumed_label_obj_ids
                    )
                    sibling_orig, sibling_text = self._normalize_form_text(
                        sibling_text_raw
                    )
                    sibling_label = DocItemLabel.TEXT
                    if self._is_custom_checkbox_tag(sibling_tag):
                        sibling_label = (
                            DocItemLabel.CHECKBOX_SELECTED
                            if self._is_checkbox_checked(sibling_tag)
                            else DocItemLabel.CHECKBOX_UNSELECTED
                        )
                        sibling_text = self._normalize_checkbox_text(sibling_text_raw)
                        sibling_orig = sibling_text
                    if not sibling_text and sibling_label == DocItemLabel.TEXT:
                        continue
                    sibling_order = tag_order_by_obj_id.get(sibling_obj_id)
                    if sibling_order is None:
                        continue
                    extra_texts.append(
                        _ExtractedFormText(
                            tag=sibling_tag,
                            order=sibling_order,
                            orig=sibling_orig,
                            text=sibling_text,
                            prov=self._make_text_prov(
                                text=sibling_text, tag=sibling_tag
                            ),
                            label=sibling_label,
                        )
                    )
                    seen_extra_tag_obj_ids.add(sibling_obj_id)
                    assigned_extra_tag_obj_ids.add(sibling_obj_id)

            fields.append(
                _ExtractedFormField(
                    key_tag=key_tag,
                    key_order=key_orders.get(key_id, first_order_by_key.get(key_id, 0)),
                    key_orig=key_orig,
                    key_text=key_text,
                    key_prov=key_prov,
                    marker=marker,
                    values=values,
                    extra_texts=extra_texts,
                )
            )
            key_tag_id = self._get_html_id(key_tag)
            if key_tag_id is not None:
                consumed_tag_ids.add(key_tag_id)

        extracted_value_tag_obj_ids = {
            id(value.tag) for field in fields for value in field.values
        }
        generic_clusters: list[list[tuple[int, Tag]]] = []
        current_cluster: list[tuple[int, Tag]] = []
        current_parent_obj_id: Optional[int] = None
        previous_order: Optional[int] = None
        for tag in all_tags:
            if id(tag) in extracted_value_tag_obj_ids:
                continue
            if not self._is_generic_text_input_candidate(tag):
                continue
            if self._get_html_id(tag) is not None:
                continue
            tag_order = tag_order_by_obj_id.get(id(tag))
            if tag_order is None:
                continue
            parent_obj_id = id(tag.parent) if isinstance(tag.parent, Tag) else None
            if (
                current_cluster
                and parent_obj_id == current_parent_obj_id
                and previous_order is not None
                and tag_order - previous_order <= 3
            ):
                current_cluster.append((tag_order, tag))
            else:
                if current_cluster:
                    generic_clusters.append(current_cluster)
                current_cluster = [(tag_order, tag)]
                current_parent_obj_id = parent_obj_id
            previous_order = tag_order
        if current_cluster:
            generic_clusters.append(current_cluster)

        for cluster in generic_clusters:
            generic_values: list[_ExtractedFormValue] = []
            for order, value_tag in cluster:
                value_text_raw = self._extract_form_value_text(value_tag)
                value_orig, value_text = self._normalize_form_text(value_text_raw)
                generic_values.append(
                    _ExtractedFormValue(
                        tag=value_tag,
                        order=order,
                        orig=value_orig,
                        text=value_text,
                        prov=self._make_text_prov(text=value_text, tag=value_tag),
                        kind="fillable",
                    )
                )
                consumed_tag_ids.add(self._ensure_tag_html_id(value_tag))
            generic_values = self._merge_adjacent_form_values(generic_values)
            if not generic_values:
                continue
            fields.append(
                _ExtractedFormField(
                    key_tag=None,
                    key_order=generic_values[0].order,
                    key_orig="",
                    key_text="",
                    key_prov=None,
                    marker=None,
                    values=generic_values,
                    extra_texts=[],
                )
            )

        if not fields:
            return None
        return _ExtractedFormRegion(fields=fields, consumed_tag_ids=consumed_tag_ids)

    def _extract_form_graph(self, form_tag: Tag) -> Optional[GraphData]:
        extracted = self._extract_form_region(form_tag)
        if extracted is None:
            return None

        cells: list[GraphCell] = []
        links: list[GraphLink] = []
        cell_id_seq = 0
        for field in extracted.fields:
            if not field.key_text:
                continue
            key_cell = GraphCell(
                cell_id=cell_id_seq,
                label=GraphCellLabel.KEY,
                text=field.key_text,
                orig=field.key_orig,
                prov=field.key_prov,
            )
            cells.append(key_cell)
            cell_id_seq += 1

            for value in field.values:
                value_cell = GraphCell(
                    cell_id=cell_id_seq,
                    label=GraphCellLabel.VALUE,
                    text=value.text,
                    orig=value.orig,
                    prov=value.prov,
                )
                cells.append(value_cell)
                links.append(
                    GraphLink(
                        label=GraphLinkLabel.TO_VALUE,
                        source_cell_id=key_cell.cell_id,
                        target_cell_id=value_cell.cell_id,
                    )
                )
                cell_id_seq += 1

        if not cells:
            return None
        return GraphData(cells=cells, links=links)

    def _handle_form_container(self, tag: Tag, doc: DoclingDocument) -> list[RefItem]:
        added_refs: list[RefItem] = []
        supports_field_kv = all(
            hasattr(doc, method_name)
            for method_name in (
                "add_field_region",
                "add_field_item",
                "add_field_key",
                "add_field_value",
            )
        )

        if supports_field_kv:
            doc_with_fields = cast(Any, doc)
            form_region = self._extract_form_region(tag)
            consumed_tag_ids: set[str] = set()
            consumed_tag_obj_ids: set[int] = set()
            fields_by_key_id: dict[str, _ExtractedFormField] = {}
            if form_region is not None:
                consumed_tag_ids.update(form_region.consumed_tag_ids)
                for field in form_region.fields:
                    key_tag_id = self._get_html_id(field.key_tag)
                    if not field.values:
                        if (
                            field.key_tag is not None
                            and key_tag_id is not None
                            and self._is_lonely_key_covered_by_table(field.key_tag)
                        ):
                            consumed_tag_ids.add(key_tag_id)
                        continue

                    anchor_tag_ids: set[str] = set()
                    if key_tag_id is not None:
                        anchor_tag_ids.add(key_tag_id)
                    if field.marker is not None:
                        marker_tag_id = self._get_html_id(field.marker.tag)
                        if marker_tag_id is not None:
                            anchor_tag_ids.add(marker_tag_id)
                    for value in field.values:
                        value_tag_id = self._get_html_id(value.tag)
                        if value_tag_id is not None:
                            anchor_tag_ids.add(value_tag_id)
                    for anchor_tag_id in anchor_tag_ids:
                        consumed_tag_ids.add(anchor_tag_id)
                        fields_by_key_id[anchor_tag_id] = field
                    for extra_text in field.extra_texts:
                        consumed_tag_obj_ids.add(id(extra_text.tag))
                    for value in field.values:
                        consumed_tag_obj_ids.update(value.consumed_label_tag_obj_ids)

            if not fields_by_key_id:
                if tag.name.lower() == "table":
                    added_refs.extend(self._handle_block(tag, doc))
                else:
                    with self._suppress_tag_ids(consumed_tag_ids):
                        with self._suppress_tag_obj_ids(consumed_tag_obj_ids):
                            added_refs.extend(self._walk(tag, doc))
                return added_refs

            region_prov = self._make_prov(text="", tag=tag)
            field_region = doc_with_fields.add_field_region(
                prov=region_prov,
                parent=self.parents[self.level],
            )
            field_region.content_layer = self.content_layer
            added_refs.append(field_region.get_ref())

            with self._use_form_container(field_region):
                with self._use_form_fields_by_key_id(fields_by_key_id):
                    if tag.name.lower() == "table":
                        # For table-form containers, keep cell content visible to rich-cell parsing.
                        added_refs.extend(self._handle_block(tag, doc))
                    else:
                        with self._suppress_tag_ids(consumed_tag_ids):
                            with self._suppress_tag_obj_ids(consumed_tag_obj_ids):
                                added_refs.extend(self._walk(tag, doc))
            return added_refs

        form_graph = self._extract_form_graph(tag)
        form_data = form_graph if form_graph is not None else GraphData()
        form_prov = self._make_prov(text="", tag=tag)
        form_item = doc.add_form(
            graph=deepcopy(form_data),
            prov=form_prov,
            parent=self.parents[self.level],
        )
        form_item.content_layer = self.content_layer
        added_refs.append(form_item.get_ref())

        if form_graph is not None:
            kv_item = doc.add_key_values(
                graph=form_graph,
                prov=None,
                parent=form_item,
            )
            kv_item.content_layer = self.content_layer
            added_refs.append(kv_item.get_ref())

        with self._use_form_container(form_item):
            if tag.name.lower() == "table":
                added_refs.extend(self._handle_block(tag, doc))
            else:
                added_refs.extend(self._walk(tag, doc))
        return added_refs

    def _emit_caption(
        self, caption_tag: Tag, doc: DoclingDocument
    ) -> Optional[TextItem]:
        """Emit a caption element (<caption> or <figcaption>) as a text item."""
        cap_list = self._extract_text_and_hyperlink_recursively(
            caption_tag, find_parent_annotation=True
        )
        return self._add_caption_runs(
            cap_list, caption_tag, doc, self.parents[self.level]
        )

    def _add_caption_runs(
        self,
        parts: AnnotatedTextList,
        tag: Tag,
        doc: DoclingDocument,
        parent: NodeItem | None,
    ) -> TextItem | None:
        runs = (
            parts.simplify_text_elements()
            .normalize_whitespace()
            .simplify_text_elements()
        )
        single = runs.to_single_text_element()
        text = self._clean_unicode(single.text.strip())
        if not text:
            return None
        rich = len(runs) > 1 or runs[0].code or runs[0].formula
        caption = doc.add_text(
            label=DocItemLabel.CAPTION,
            text="" if rich else text,
            orig=single.text,
            content_layer=self.content_layer,
            formatting=None if rich else single.formatting,
            hyperlink=None if rich else single.hyperlink,
            prov=self._make_prov(
                text=text, tag=tag, source_tag_id=single.source_tag_id
            ),
            parent=parent,
        )
        if rich:
            self._add_inline_runs(owner=caption, runs=runs, tag=tag, doc=doc)
        return caption

    def _emit_image(self, img_tag: Tag, doc: DoclingDocument) -> Optional[RefItem]:
        figure = img_tag.find_parent("figure")
        caption: AnnotatedTextList = AnnotatedTextList()
        caption_prov_tag: Optional[Tag] = None

        parent = self.parents[self.level]

        # check if the figure has a link - this is HACK:
        def get_img_hyperlink(img_tag):
            this_parent = img_tag.parent
            while this_parent is not None:
                if this_parent.name == "a" and this_parent.get("href"):
                    return this_parent.get("href")
                this_parent = this_parent.parent
            return None

        if img_hyperlink := get_img_hyperlink(img_tag):
            img_text = img_tag.get("alt") or ""
            caption.append(AnnotatedText(text=img_text, hyperlink=img_hyperlink))
            caption_prov_tag = img_tag

        # The first image that produces a picture claims the <figcaption>, so a
        # figure with several images keeps exactly one caption. Images that are
        # not rendered (for example a hidden first image) claim nothing.
        if isinstance(figure, Tag) and id(figure) not in self._captioned_figure_ids:
            caption_tag = figure.find("figcaption", recursive=False)
            if isinstance(caption_tag, Tag):
                # The image's enclosing link and formatting do not apply
                # to its sibling figcaption. Read the caption's own ancestors.
                hyperlink, formats = self.hyperlink, self.format_tags
                self.hyperlink = None
                self.format_tags = self._collect_parent_format_tags(caption_tag)
                try:
                    caption = self._extract_text_and_hyperlink_recursively(
                        caption_tag, find_parent_annotation=True
                    )
                finally:
                    self.hyperlink, self.format_tags = hyperlink, formats
                caption_prov_tag = caption_tag
                self._captioned_figure_ids.add(id(figure))
        if not caption and img_tag.get("alt"):
            caption = AnnotatedTextList([AnnotatedText(text=img_tag.get("alt"))])
            caption_prov_tag = img_tag

        src_loc: str = self._get_attr_as_string(img_tag, "src")
        img_ref: Optional[ImageRef] = None
        if cast(HTMLBackendOptions, self.options).fetch_images and src_loc:
            try:
                src_loc = self._resolve_relative_path(src_loc, decode_url_path=True)
            except ValueError as e:
                # The source is not loaded, but the picture is kept, as for an
                # image file that cannot be read.
                warnings.warn(f"Could not process an image from {src_loc}: {e}")
            else:
                img_ref = self._create_image_ref(src_loc)

        docling_pic = doc.add_picture(
            image=img_ref,
            parent=parent,
            content_layer=self.content_layer,
            prov=self._make_prov(text="", tag=img_tag),
        )

        # Add the caption as a child of its picture, as the PDF pipeline does,
        # so that it stays with the picture in its section or table cell.
        caption_item = self._add_caption_runs(
            caption, caption_prov_tag or img_tag, doc, docling_pic
        )
        if caption_item is not None:
            docling_pic.captions.append(caption_item.get_ref())

        return docling_pic.get_ref()

    def _emit_input(self, input_tag: Tag, doc: DoclingDocument) -> Optional[RefItem]:
        if self._is_suppressed_tag(input_tag):
            return None
        input_type = self._get_attr_as_string(input_tag, "type").lower()
        if input_type == "hidden":
            return None

        label = DocItemLabel.TEXT
        checkbox_label = self._get_checkbox_label_for_tag(input_tag)
        if checkbox_label is not None:
            label = checkbox_label
            (
                text_clean,
                _,
                checkbox_label_tags,
            ) = self._extract_checkbox_text_and_consumed_label_obj_ids(input_tag)
            if not text_clean:
                # GFM task-list form: a bare <input type="checkbox"> followed by
                # sibling text inside its list item, e.g. <li><input checked>done</li>.
                # That text is the checkbox's label. Only plain-list parents are
                # considered, so nested blocks cannot leak into the label.
                input_parent = input_tag.parent
                if (
                    isinstance(input_parent, Tag)
                    and input_parent.name == "li"
                    and input_parent.find(_BLOCK_TAGS) is None
                ):
                    text_clean = self._normalize_checkbox_text(
                        self._extract_text_excluding_tag_obj_ids(
                            input_parent, {id(input_tag)}
                        )
                    )
        else:
            text = self._get_attr_as_string(input_tag, "value").strip()
            if not text:
                text = self._get_attr_as_string(input_tag, "placeholder").strip()
            if not text:
                text = self._get_attr_as_string(input_tag, "name").strip()
            text_clean = HTMLDocumentBackend._clean_unicode(text) if text else ""
        prov = (
            self._make_checkbox_with_label_prov(
                text=text_clean,
                checkbox_tag=input_tag,
                label_tags=checkbox_label_tags,
            )
            if checkbox_label is not None
            else self._make_prov(text=text_clean, tag=input_tag)
        )
        input_item = doc.add_text(
            parent=self.parents[self.level],
            label=label,
            text=text_clean,
            content_layer=self.content_layer,
            formatting=self._formatting,
            hyperlink=self.hyperlink,
            prov=prov,
        )
        return input_item.get_ref()

    def _create_image_ref(self, src_url: str) -> Optional[ImageRef]:
        if self._mhtml_resources is not None:
            resource_key = (
                self._normalize_content_id(src_url)
                if src_url.lower().startswith("cid:")
                else src_url
            )
            image_data = self._mhtml_resources.get(resource_key)
            if image_data is not None:
                max_bytes = self.options.max_image_data_base64_bytes
                if len(image_data) > max_bytes:
                    warnings.warn(
                        "Could not process an embedded MHTML image: "
                        f"resource exceeds size limit of {max_bytes} bytes."
                    )
                    return None
                try:
                    image = open_image(image_data)
                    check_image_pixels(image.size, self.options.max_image_pixels)
                    image.load()
                    # A camera stores an orientation tag rather than rotated
                    # pixels, and a browser shows the image turned by it.
                    image = ImageOps.exif_transpose(image)
                    # A PNG pHYs chunk with zero pixels per unit reads as (0, 0).
                    dpi = int(image.info.get("dpi", (72,))[0]) or 72
                    return ImageRef.from_pil(
                        normalize_image_for_png(image),
                        dpi=dpi,
                    )
                except (
                    Image.DecompressionBombError,
                    UnidentifiedImageError,
                    OSError,
                    TypeError,
                    ValueError,
                ) as exc:
                    warnings.warn(
                        f"Could not process an embedded MHTML image from {src_url}: "
                        f"{exc}"
                    )
                    return None
            if src_url.lower().startswith("cid:"):
                return None
            if src_url.startswith(_MHTML_SYNTHETIC_BASE):
                return None
        return self._image_loader.create_image_ref(src_url, self.base_path)

    def _load_image_data(self, src_loc: str) -> Optional[bytes]:
        return self._image_loader.load_image_data(src_loc, self.base_path)

    @staticmethod
    def get_text(item: PageElement) -> str:
        """Concatenate all child strings of a PageElement.

        This method is equivalent to `PageElement.get_text()` but also considers
        certain tags. When called on a <p> or <li> tags, it returns the text with a
        trailing space, otherwise the text is concatenated without separators.
        Inline text preceding a block tag gets a separating space, unless it
        already ends with whitespace.
        """

        def _extract_text_recursively(item: PageElement) -> list[str]:
            """Recursively extract text from all child nodes."""
            result: list[str] = []

            # Skip comments, CDATA, doctypes and processing instructions
            if isinstance(item, NavigableString) and not isinstance(
                item, PreformattedString
            ):
                text = str(item).replace(_BR_SENTINEL, "\n")
                result = [text]
            elif isinstance(item, Tag) and (tex := _formula_tex(item)) is not None:
                # The TeX of the formula, not its preview or MathML annotations, as
                # `$...$` like the plain text of a formula in the other backends.
                result = [f"${tex}$" if tex else ""]
            elif isinstance(item, Tag):
                tag = cast(Tag, item)
                parts: list[str] = []
                for child in tag:
                    child_parts = _extract_text_recursively(child)
                    if (
                        isinstance(child, Tag)
                        and child.name in _TEXT_BLOCK_TAGS
                        and parts
                        and parts[-1]
                        and not parts[-1][-1].isspace()
                    ):
                        parts.append(" ")
                    parts.extend(child_parts)
                result.append(
                    "".join(parts) + " "
                    if tag.name in _TEXT_BLOCK_TAGS
                    else "".join(parts)
                )

            return result

        parts: list[str] = _extract_text_recursively(item)

        return "".join(parts)

    @staticmethod
    def _clean_unicode(text: str) -> str:
        """Replace typical Unicode characters in HTML for text processing.

        Several Unicode characters (e.g., non-printable or formatting) are typically
        found in HTML but are worth replacing to sanitize text and ensure consistency
        in text processing tasks.

        Args:
            text: The original text.

        Returns:
            The sanitized text without typical Unicode characters.
        """
        replacements = {
            "\u00a0": " ",  # non-breaking space
            "\u200b": "",  # zero-width space
            "\u200c": "",  # zero-width non-joiner
            "\u200d": "",  # zero-width joiner
            "\u2010": "-",  # hyphen
            "\u2011": "-",  # non-breaking hyphen
            "\u2012": "-",  # dash
            "\u2013": "-",  # dash
            "\u2014": "-",  # dash
            "\u2015": "-",  # horizontal bar
            "\u2018": "'",  # left single quotation mark
            "\u2019": "'",  # right single quotation mark
            "\u201c": '"',  # left double quotation mark
            "\u201d": '"',  # right double quotation mark
            "\u2026": "...",  # ellipsis
            "\u00ad": "",  # soft hyphen
            "\ufeff": "",  # zero width non-break space
            "\u202f": " ",  # narrow non-break space
            "\u2060": "",  # word joiner
        }
        for raw, clean in replacements.items():
            text = text.replace(raw, clean)

        return text

    @staticmethod
    def _get_cell_spans(cell: Tag) -> tuple[int, int]:
        """Extract colspan and rowspan values from a table cell tag.

        This function retrieves the 'colspan' and 'rowspan' attributes from a given
        table cell tag.
        If the attribute does not exist, is not numeric, or is zero, it defaults to 1.
        Values above the HTML limits (1000 columns, 65534 rows) are clamped to them.
        """
        raw_spans: tuple[str, str] = (
            str(cell.get("colspan", "1")),
            str(cell.get("rowspan", "1")),
        )

        def _extract_num(s: str) -> int:
            if s and s[0].isnumeric():
                match = re.search(r"\d+", s)
                if match:
                    # A span of 0 covers no grid position, so the cell drops out
                    # of the table and the cells after it shift. HTML5 reads
                    # rowspan="0" as "span to the end of the row group"; falling
                    # back to 1 keeps the cell without implementing that rule.
                    digits = match.group().lstrip("0")
                    # Any value this long is above both span limits; skip
                    # converting very long digit strings to int.
                    if len(digits) > len(str(MAX_ROWSPAN)):
                        return MAX_ROWSPAN
                    return max(int(digits or "0"), 1)
            return 1

        int_spans: tuple[int, int] = (
            clamp_span(_extract_num(raw_spans[0]), MAX_COLSPAN),
            clamp_span(_extract_num(raw_spans[1]), MAX_ROWSPAN),
        )

        return int_spans

    @staticmethod
    def _get_attr_as_string(tag: Tag, attr: str, default: str = "") -> str:
        """Get attribute value as string, handling list values."""
        value = tag.get(attr)
        if not value:
            return default

        return value[0] if isinstance(value, list) else value
