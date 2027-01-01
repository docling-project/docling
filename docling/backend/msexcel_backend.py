# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import bisect
import collections
import functools
import logging
import posixpath
import re
import shutil
import unicodedata
import warnings
from collections.abc import Iterator
from copy import deepcopy
from datetime import date, datetime, time, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal, localcontext
from io import BytesIO
from pathlib import Path
from tempfile import mkdtemp
from typing import Annotated, Any, Callable, Final, NamedTuple, cast
from zipfile import ZipFile

from docling_core.types.doc import (
    BoundingBox,
    ContentLayer,
    CoordOrigin,
    DescriptionMetaField,
    DocItem,
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
    GroupItem,
    GroupLabel,
    ImageRef,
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
    TabularChartMetaField,
)
from lxml import etree
from PIL import Image as PILImage, UnidentifiedImageError
from pydantic import BaseModel, Field, NonNegativeInt, PositiveInt
from pydantic.dataclasses import dataclass
from typing_extensions import override

from docling.backend.abstract_backend import (
    DeclarativeDocumentBackend,
    PaginatedDocumentBackend,
)
from docling.backend.docx.drawingml.utils import (
    convert_to_modern_format,
    crop_whitespace,
    get_docx_to_pdf_converter,
    render_pdf_page_as_pil,
)
from docling.backend.utils.archive_limits import (
    ArchiveLimitError,
    ArchiveLimits,
    check_archive_limits,
    check_referenced_total,
    read_member,
)
from docling.backend.utils.charts import (
    MAX_CHART_TABLE_CELLS,
    build_category_levels,
    build_chart_grid,
    build_chart_table,
    datetime_to_iso,
)
from docling.backend.utils.image import normalize_image_for_png
from docling.backend.utils.table_spans import clamp_span
from docling.datamodel.backend_options import MsExcelBackendOptions
from docling.datamodel.base_models import FormatToMimeType, InputFormat
from docling.datamodel.document import InputDocument
from docling.exceptions import DocumentLoadError
from docling.utils.image_utils import (
    PICTURE_IMAGE_FORMATS,
    RASTER_IMAGE_FORMATS,
    is_metafile,
    open_image,
)

_log = logging.getLogger(__name__)

_OPENPYXL_AVAILABLE: bool = False
_OPENPYXL_IMPORT_ERROR: ImportError | None = None
try:  # pragma: no cover - import-time guard
    from openpyxl import Workbook
    from openpyxl.cell.cell import Cell, MergedCell
    from openpyxl.chart import DoughnutChart, PieChart, PieChart3D, ProjectedPieChart
    from openpyxl.chart.data_source import AxDataSource, NumDataSource
    from openpyxl.chart.series import SeriesLabel
    from openpyxl.chart.title import Title
    from openpyxl.chartsheet.chartsheet import Chartsheet
    from openpyxl.drawing.image import Image
    from openpyxl.drawing.spreadsheet_drawing import (
        AnchorMarker,
        OneCellAnchor,
        SpreadsheetDrawing,
        TwoCellAnchor,
    )
    from openpyxl.packaging.relationship import (
        Relationship,
        RelationshipList,
        get_dependents,
        get_rels_path,
    )
    from openpyxl.reader.excel import ExcelReader
    from openpyxl.reader.workbook import WorkbookParser
    from openpyxl.styles import PatternFill
    from openpyxl.styles.numbers import is_date_format
    from openpyxl.utils.cell import coordinate_to_tuple, range_boundaries
    from openpyxl.worksheet.merge import MergedCellRange
    from openpyxl.worksheet.worksheet import Worksheet
    from openpyxl.xml.constants import IMAGE_NS

    _OPENPYXL_AVAILABLE = True
except ImportError as e:  # pragma: no cover - import-time guard
    _OPENPYXL_IMPORT_ERROR = e

_INSTALL_HINT = (
    "The 'openpyxl' package is required to process Excel files. "
    "Install it with `pip install 'docling-slim[format-xlsx]'`."
)


# Safe XML parser — prevents XXE, DTD-over-network, and entity-expansion attacks.
_SAFE_XML_PARSER: Final = etree.XMLParser(
    resolve_entities=False,
    load_dtd=False,
    no_network=True,
    dtd_validation=False,
)

_CHART_RENDER_HINT = (
    "LibreOffice is required to render Excel charts as images "
    "(render_chart_images=True). Install LibreOffice and make sure `soffice` is "
    "on PATH. Charts still keep their classification and reconstructed tabular "
    "data without it."
)

_GENERAL_NUMBER_FORMATS: Final[frozenset[str]] = frozenset({"general", "@", ""})
_EXCEL_DATE_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r'"[^"]*"|\\.|am/pm|yyyy|yy|mmmmm|mmmm|mmm|mm|m|dddd|ddd|dd|d|hh|h|ss|s|[ :/.,-]',
    re.IGNORECASE,
)
# An elapsed-time format such as ``[h]:mm:ss``: a bracketed total, then the
# remaining minutes and seconds, with separators and quoted or escaped literals.
_EXCEL_ELAPSED_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r'"[^"]*"|\\.|\[(?:h+|m+|s+)\]|mm?|ss?|[ :/.,-]',
    re.IGNORECASE,
)
_ELAPSED_UNIT_ORDER: Final[str] = "hms"
_ELAPSED_UNIT_SECONDS: Final[dict[str, int]] = {"h": 3600, "m": 60, "s": 1}


# A ``[$<symbol>-<locale id>]`` currency tag, e.g. ``[$€-407]`` or ``[$₹-4009]``.
_LOCALE_CURRENCY_TAG_RE: Final[re.Pattern[str]] = re.compile(
    r"\[\$(?P<symbol>[^\]\-]+)(?:-[0-9a-fA-F]+)?\]"
)
# Quoted and escaped literals pass through; ``_x`` (width of x) is dropped; a
# ``*x`` fill becomes one space; a ``?`` digit placeholder is kept for the
# section parser to reject unless the section is literal-only.
_SECTION_LAYOUT_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r'"[^"]*"|\\.|_.|\*.')
_LITERAL_ONLY_SECTION_RE: Final[re.Pattern[str]] = re.compile(r'(?:"[^"]*"|\\.|[ ?])*')
_SECTION_LITERAL_RE: Final[re.Pattern[str]] = re.compile(r'"([^"]*)"|\\(.)')
# A number with fixed decimals between literals, e.g. ``"AED" #,##0.00`` or
# ``0.0% "p.a."``. Excel also shows the characters in the last class of each
# side without quotes.
_NUMBER_WITH_TEXT_SECTION_RE: Final[re.Pattern[str]] = re.compile(
    r'(?P<prefix>(?:"[^"]*"|\\.|[$€£¥ (+-])*)'
    r"(?P<number>#,##0|0)(?:\.(?P<decimals>0{1,15}))?"
    r'(?P<suffix>(?:"[^"]*"|\\.|[$€£¥% )-])*)'
)
# Office does not accept a longer number format, but a crafted file can declare
# one. Its text would be repeated in each cell that uses it.
_MAX_NUMBER_FORMAT_CHARS: Final[int] = 255


# openpyxl's table of built-in formats lost the section separators of id 44
# (Excel's "Accounting" format), so every cell using it reports this string.
_OPENPYXL_FORMAT_FIXES: Final[dict[str, str]] = {
    '_("$"* #,##0.00_)_("$"* \\(#,##0.00\\)_("$"* "-"??_)_(@_)': (
        '_("$"* #,##0.00_);_("$"* \\(#,##0.00\\);_("$"* "-"??_);_(@_)'
    ),
}


@functools.cache
def _currency_symbols() -> str:
    """Every Unicode currency sign ($, €, £, ¥, ₹, ...), built on first use.

    Scanning all code points takes a noticeable fraction of a second, so it is
    not done at import time, where every ``DocumentConverter`` user would pay
    for it.
    """
    return "".join(
        char for char in map(chr, range(0x110000)) if unicodedata.category(char) == "Sc"
    )


def _strip_section_layout(section: str) -> str:
    """Drop Excel layout codes that only pad the cell, keeping literals."""

    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith("_"):
            return ""
        # An escaped space is a space. Without this, strip() would cut a trailing
        # one in half and leave its backslash.
        if token.startswith("*") or token == r"\ ":
            return " "
        return token

    return _SECTION_LAYOUT_TOKEN_RE.sub(replace, section).strip()


def _literal_section_text(section: str) -> str:
    """Text of a section made only of quoted/escaped literals, e.g. ``"$" "-"``."""
    # Keep quoted and escaped literals; drop bare "?" digit placeholders.
    text = re.sub(r'"([^"]*)"|\\(.)|\?', r"\1\2", section)
    return " ".join(text.split())


def _displayed_cell_text(cell: Cell | MergedCell) -> str:
    """Return the cell text as Excel would display it.

    ``data_only=True`` gives the cached computed value. Applying the stored
    number format keeps currency, percentages, and dates from collapsing to
    ``str(value)`` (``12.5``, ``0.1``, ``2025-02-01 00:00:00``).
    """
    value = cell.value
    if value is None:
        return ""
    return _format_excel_value(value, cell.number_format)


def _format_excel_value(value: Any, number_format: str) -> str:
    """Apply supported Excel formats; leave other formats as ``str(value)``."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, str):
        return value

    if (
        len(number_format) > _MAX_NUMBER_FORMAT_CHARS
        or number_format.lower() in _GENERAL_NUMBER_FORMATS
    ):
        return str(value)
    if isinstance(value, timedelta):
        return _format_excel_elapsed(value, number_format)
    if isinstance(value, (datetime, date, time)):
        return _format_excel_date(value, number_format)
    if isinstance(value, (int, float)):
        if is_date_format(number_format):
            # Workbooks are loaded by openpyxl with their own date epoch. Do not
            # reinterpret a remaining numeric value with an assumed 1900 epoch.
            return str(value)
        return _format_excel_number(value, number_format)
    return str(value)


def _format_excel_number(value: int | float, fmt: str) -> str:
    """Apply simple currency/percent sections, with Excel's rounding rule."""
    fmt = _OPENPYXL_FORMAT_FIXES.get(fmt, fmt)
    # Conditions, unsupported locale markers, optional decimals and scaling
    # must not be silently removed and mistaken for a supported number format.
    without_colors = re.sub(
        r"\[(?:Black|Blue|Cyan|Green|Magenta|Red|White|Yellow)\]",
        "",
        fmt,
        flags=re.IGNORECASE,
    )
    currency_format = _LOCALE_CURRENCY_TAG_RE.sub(
        lambda tag: '"' + tag.group("symbol") + '"', without_colors
    )
    if "[" in currency_format or r"\;" in currency_format:
        return str(value)
    sections = re.split(r';(?=(?:[^"]*"[^"]*")*[^"]*$)', currency_format)
    if len(sections) > 4:
        return str(value)
    section_index = (
        1
        if value < 0 and len(sections) > 1
        else 2
        if value == 0 and len(sections) > 2
        else 0
    )
    section = _strip_section_layout(sections[section_index])
    if not section:
        return ""
    if _LITERAL_ONLY_SECTION_RE.fullmatch(section):
        return _literal_section_text(section)
    with_text = _format_number_with_text(
        value, section, negative=value < 0 and section_index == 0
    )
    if with_text is not None:
        # ``0" kg";[Red]0" kg"`` marks a negative value only with the color, which
        # is not in the text. Keep the value, which has its sign.
        if section_index == 1 and section == _strip_section_layout(sections[0]):
            return str(value)
        return with_text
    if any(
        re.search(r"[0#.,%]", literal) for literal in re.findall(r'"([^"]*)"', section)
    ):
        return str(value)
    currency_symbols = _currency_symbols()
    currency_class = re.escape(currency_symbols)
    normalized = section.replace('"', "")
    normalized = re.sub(rf"\\([()${currency_class} -])", r"\1", normalized)
    match = re.fullmatch(
        rf"(?P<prefix>[{currency_class}( -]*)(?P<number>#,##0|0)"
        rf"(?:\.(?P<decimals>0{{1,15}}))?(?P<suffix>[{currency_class}% )-]*)",
        normalized,
    )
    currency_signs = sum(normalized.count(sign) for sign in currency_symbols)
    if match is None or normalized.count("%") > 1 or currency_signs > 1:
        return str(value)
    if not currency_signs and "%" not in normalized:
        return str(value)
    amount = Decimal(str(abs(value)))
    if not amount.is_finite():
        return str(value)
    if "%" in normalized:
        amount *= 100
    decimals = len(match.group("decimals") or "")
    # A local context also keeps large finite values from failing quantize.
    with localcontext() as context:
        context.prec = max(28, amount.adjusted() + decimals + 2)
        rounded = amount.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    grouping = "," if "," in match.group("number") else ""
    # Excel shows no minus sign for a negative value that is rounded to zero.
    sign = "-" if value < 0 and section_index == 0 and rounded else ""
    return f"{sign}{match.group('prefix')}{rounded:{grouping}.{decimals}f}{match.group('suffix')}"


def _format_number_with_text(
    value: int | float, section: str, *, negative: bool
) -> str | None:
    """Apply a number section that shows text beside the number.

    Currency codes (``[$AED] #,##0.00``), currency signs that contain letters
    (``#,##0.00 "zł"``) and units (``0.0" kg"``) are only in the number format.
    Without them, 5,000 AED and 5,000 USD have the same cell text.

    Returns:
        The displayed text, or None if the section has no such text or has a
        code that is not supported.
    """
    match = _NUMBER_WITH_TEXT_SECTION_RE.fullmatch(section)
    if match is None:
        return None
    literals = "".join(
        quoted or escaped for quoted, escaped in _SECTION_LITERAL_RE.findall(section)
    )
    # Spaces, signs and brackets alone are number layout, and the caller handles
    # single currency signs.
    if all(
        char.isspace() or char in "()-" or unicodedata.category(char) == "Sc"
        for char in literals
    ):
        return None
    prefix = _SECTION_LITERAL_RE.sub(r"\1\2", match.group("prefix"))
    suffix = _SECTION_LITERAL_RE.sub(r"\1\2", match.group("suffix"))
    # Digits next to the number would change it: ``"$0"0.00`` shows 12.5 as
    # ``$012.50``. A period after a letter is safe, as in ``Rs.5,000``.
    if re.search(r"(?:\d[.,]?|(?:^|\W)[.,])$", prefix) or re.match(r"[.,]?\d", suffix):
        return None
    amount = Decimal(str(abs(value)))
    if not amount.is_finite():
        return None
    percent_signs = _SECTION_LITERAL_RE.sub("", match.group("suffix")).count("%")
    if percent_signs > 1:
        return None
    decimals = len(match.group("decimals") or "")
    # The local context keeps the result independent of the caller's precision.
    with localcontext() as context:
        context.prec = max(28, amount.adjusted() + decimals + 4)
        if percent_signs:
            amount *= 100
        rounded = amount.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    grouping = "," if "," in match.group("number") else ""
    sign = "-" if negative and rounded else ""
    text = f"{sign}{prefix}{rounded:{grouping}.{decimals}f}{suffix}"
    return " ".join(text.split())


def _format_excel_date(value: Any, fmt: str) -> str:
    """Render supported date tokens, preserving quoted and escaped literals."""
    if not isinstance(value, (datetime, date, time)):
        return str(value)
    if fmt.lower() == "mm-dd-yy" and isinstance(value, date):
        return value.isoformat().split("T")[0]
    if fmt.lower() == "m/d/yy h:mm" and isinstance(value, datetime):
        return value.isoformat(sep=" ")
    parts = _EXCEL_DATE_TOKEN_RE.findall(fmt)
    if "".join(parts) != fmt:
        return str(value)
    tokens = [part.lower() for part in parts if part[0].isalpha()]
    if isinstance(value, time) and any(
        token.startswith(("y", "d")) for token in tokens
    ):
        return str(value)
    if not isinstance(value, (datetime, time)) and any(
        token.startswith(("h", "s", "a")) for token in tokens
    ):
        return str(value)
    twelve_hour = "am/pm" in tokens
    dt = datetime.combine(date(1900, 1, 1), value) if isinstance(value, time) else value
    # Excel rounds to whole seconds before rendering even the minute and date.
    if isinstance(dt, datetime) and dt.microsecond >= 500_000:
        try:
            dt += timedelta(microseconds=1_000_000 - dt.microsecond)
        except OverflowError:
            return str(value)  # Rounding past the end of year 9999.
    rendered: list[str] = []
    token_index = 0
    for part in parts:
        if part.startswith('"'):
            rendered.append(part[1:-1])
        elif part.startswith("\\"):
            rendered.append(part[1:])
        elif not part[0].isalpha():
            rendered.append(part)
        else:
            token = tokens[token_index]
            before = tokens[token_index - 1] if token_index else ""
            after = tokens[token_index + 1] if token_index + 1 < len(tokens) else ""
            token_index += 1
            if token in ("m", "mm", "d", "dd", "h", "hh", "s", "ss"):
                minute = token in ("m", "mm") and (
                    before in ("h", "hh") or after in ("s", "ss")
                )
                if isinstance(value, time) and token in ("m", "mm") and not minute:
                    return str(value)
                if minute or token.startswith(("h", "s")):
                    if not isinstance(dt, datetime):
                        return str(value)
                    number = (
                        dt.minute
                        if minute
                        else dt.second
                        if token.startswith("s")
                        else dt.hour
                    )
                    if token.startswith("h") and twelve_hour:
                        number = number % 12 or 12
                else:
                    number = dt.day if token.startswith("d") else dt.month
                rendered.append(str(number).zfill(len(token)))
            elif token == "am/pm":
                if not isinstance(dt, datetime):
                    return str(value)
                rendered.append(part[:2] if dt.hour < 12 else part[3:])
            elif token == "mmmmm":
                if isinstance(value, time):
                    return str(value)
                rendered.append(dt.strftime("%B")[:1])
            else:
                directive = {
                    "yyyy": "%Y",
                    "yy": "%y",
                    "mmm": "%b",
                    "mmmm": "%B",
                    "ddd": "%a",
                    "dddd": "%A",
                }[token]
                rendered.append(dt.strftime(directive))
    return "".join(rendered)


def _format_excel_elapsed(value: timedelta, fmt: str) -> str:
    """Render an elapsed-time format such as ``[h]:mm:ss`` as Excel displays it.

    openpyxl loads a cell with an elapsed-time format as a ``timedelta``, whose
    ``str()`` (``1 day, 2:30:00``) is neither the workbook text nor its value.
    The bracketed unit shows the whole duration in that unit, so 26.5 hours
    under ``[h]:mm`` is ``26:30``. Each following ``m`` or ``s`` shows what
    remains of the larger unit, and the number of letters sets the minimum
    number of digits. As in Excel without a fractional-second code, the
    duration is rounded to whole seconds first.

    Negative durations keep ``str(value)``: Excel shows ``#####`` for them in
    the default 1900 date system. So do formats with any other code, such as
    fractional seconds, several sections, colors or a unit out of order.
    """
    parts = _EXCEL_ELAPSED_TOKEN_RE.findall(fmt)
    if "".join(parts) != fmt or value < timedelta(0):
        return str(value)
    units = [part.lower() for part in parts if part[0] == "[" or part[0].isalpha()]
    if not units or not units[0].startswith("["):
        return str(value)
    smaller_units = _ELAPSED_UNIT_ORDER[_ELAPSED_UNIT_ORDER.index(units[0][1]) + 1 :]
    following = "".join(unit[0] for unit in units[1:])
    if following != smaller_units[: len(following)]:
        return str(value)

    remaining = (value // timedelta(microseconds=1) + 500_000) // 1_000_000
    rendered: list[str] = []
    for part in parts:
        if part.startswith('"'):
            rendered.append(part[1:-1])
        elif part.startswith("\\"):
            rendered.append(part[1:])
        elif part[0] == "[" or part[0].isalpha():
            token = part.strip("[]").lower()
            amount, remaining = divmod(remaining, _ELAPSED_UNIT_SECONDS[token[0]])
            rendered.append(str(amount).zfill(len(token)))
        else:
            rendered.append(part)
    return "".join(rendered)


# Maps an openpyxl chart object's ``tagname`` (the DrawingML element name, e.g.
# "barChart") to the docling picture-classification label we tag the emitted
# PictureItem with. Chart types not listed fall back to OTHER_CHART.
_CHART_TAGNAME_TO_CLASSIFICATION: Final[dict[str, PictureClassificationLabel]] = {
    "barChart": PictureClassificationLabel.BAR_CHART,
    "bar3DChart": PictureClassificationLabel.BAR_CHART,
    "lineChart": PictureClassificationLabel.LINE_CHART,
    "line3DChart": PictureClassificationLabel.LINE_CHART,
    "pieChart": PictureClassificationLabel.PIE_CHART,
    "pie3DChart": PictureClassificationLabel.PIE_CHART,
    "doughnutChart": PictureClassificationLabel.PIE_CHART,
    "scatterChart": PictureClassificationLabel.SCATTER_CHART,
    "areaChart": PictureClassificationLabel.OTHER_CHART,
    "area3DChart": PictureClassificationLabel.OTHER_CHART,
}


def _has_unsafe_zip_paths(namelist: list[str]) -> bool:
    """Return True if any ZIP member name is absolute or contains a path traversal."""
    return any(m.startswith("/") or ".." in m for m in namelist)


# Defined here, not imported from openpyxl, because the module must import
# without openpyxl (see the import guard above).
_NS_MAIN: Final = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_NS_REL: Final = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_NS_RICH_DATA: Final = "http://schemas.microsoft.com/office/spreadsheetml/2017/richdata"
_NS_RICH_VALUE_REL: Final = (
    "http://schemas.microsoft.com/office/spreadsheetml/2022/richvaluerel"
)
_NS_WEB_IMAGE: Final = (
    "http://schemas.microsoft.com/office/spreadsheetml/2020/richdatawebimage"
)
_RICH_DATA_NAMESPACES: Final = {
    "m": _NS_MAIN,
    "rd": _NS_RICH_DATA,
    "rvrel": _NS_RICH_VALUE_REL,
    "wi": _NS_WEB_IMAGE,
}
_R_ID: Final = f"{{{_NS_REL}}}id"

_XDR: Final = "{http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing}"
_A: Final = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_MC: Final = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_ANCHOR_TAGS: Final = tuple(
    f"{_XDR}{kind}Anchor" for kind in ("twoCell", "oneCell", "absolute")
)
_COMPAT_EXT: Final = f"{_A}extLst/{_A}ext/{{http://schemas.microsoft.com/office/drawing/2010/main}}compatExt"

# Workbook parts that every kind of image in a cell needs, by the last segment
# of their relationship type: the namespace part differs between Excel versions.
_RICH_DATA_PARTS: Final = frozenset(
    {"sheetMetadata", "rdRichValue", "rdRichValueStructure"}
)


class _RichImageKind(NamedTuple):
    """Describes where a rich value structure stores its images.

    Attributes:
        part: The last segment of the relationship type of the part with the images.
        position_key: The rich value key with the position of the image in the part.
        entry_path: The path to the entries of the part.
        id_path: The path from an entry to the node with the relationship id.
    """

    part: str
    position_key: str
    entry_path: str
    id_path: str


# "Place in Cell" images use the first structure and images from the `IMAGE()`
# function use the second. A workbook has the part of at least one of them.
_RICH_IMAGE_KINDS: Final = {
    "_localImage": _RichImageKind(
        "richValueRel", "_rvRel:LocalImageIdentifier", "rvrel:rel", "."
    ),
    "_webimage": _RichImageKind(
        "rdRichValueWebImage", "WebImageIdentifier", "wi:webImageSrd", "wi:blip"
    ),
}
_RICH_IMAGE_PARTS: Final = frozenset(kind.part for kind in _RICH_IMAGE_KINDS.values())


class ExcelCellImage(NamedTuple):
    """Represents an image placed in a cell ("Place in Cell" or `IMAGE()` in Excel).

    Attributes:
        target: The archive member of the image, e.g. ``xl/media/image1.png``.
        alt_text: The alternative text of the image, if any.
    """

    target: str
    alt_text: str | None


def _read_xml(zip_file: ZipFile, member: str, max_bytes: int) -> etree._Element:
    """Read and parse an XML member of the archive with the safe parser."""
    return etree.fromstring(
        read_member(zip_file, member, max_bytes), parser=_SAFE_XML_PARSER
    )


def _rich_data_parts(
    workbook_rels: RelationshipList | dict[str, Relationship],
) -> dict[str, str] | None:
    """Return the rich-data parts of a workbook, or None if it cannot hold images.

    All of `_RICH_DATA_PARTS` and at least one of `_RICH_IMAGE_PARTS` must exist.

    Args:
        workbook_rels: openpyxl's relationships of the workbook part. At
            runtime `WorkbookParser.rels` is a dict by id, although the
            openpyxl stub names a `RelationshipList`.
    """
    relationships = (
        workbook_rels.values() if isinstance(workbook_rels, dict) else workbook_rels
    )
    parts = {
        name: rel.target
        for rel in relationships
        if (name := rel.Type.rsplit("/", 1)[-1]) in _RICH_DATA_PARTS
        or name in _RICH_IMAGE_PARTS
    }
    if _RICH_DATA_PARTS <= parts.keys() and _RICH_IMAGE_PARTS & parts.keys():
        return parts
    return None


def _image_rels(zip_file: ZipFile, part: str) -> dict[str, str]:
    """Return the image members that a rich-data part refers to, by relationship id."""
    rels_path = get_rels_path(part)
    if rels_path not in zip_file.NameToInfo:
        return {}
    return {
        rel.Id: rel.target
        for rel in get_dependents(zip_file, rels_path)
        if rel.Type == IMAGE_NS and rel.Id is not None
    }


def _rich_image_targets(
    zip_file: ZipFile, parts: dict[str, str], kind: _RichImageKind, max_bytes: int
) -> dict[int, str]:
    """Return the image members of one kind of image, by the position in its part.

    An entry without an image, such as a web image without a blip, still has a
    position.
    """
    part = parts.get(kind.part)
    if part is None:
        return {}
    rels = _image_rels(zip_file, part)
    entries = _read_xml(zip_file, part, max_bytes).iterfind(
        kind.entry_path, _RICH_DATA_NAMESPACES
    )
    return {
        position: target
        for position, entry in enumerate(entries)
        if (node := entry.find(kind.id_path, _RICH_DATA_NAMESPACES)) is not None
        and (target := rels.get(node.get(_R_ID) or "")) is not None
    }


def _rich_value_images(
    zip_file: ZipFile, parts: dict[str, str], max_bytes: int
) -> dict[int, ExcelCellImage]:
    """Return the images placed in cells, by value metadata index.

    Excel stores an image placed in a cell as a rich value, not as a drawing.
    The cell keeps the error value ``#VALUE!`` for older readers and refers to
    the image through its ``vm`` attribute::

        <c vm="1"> -> metadata valueMetadata -> futureMetadata XLRICHVALUE
                   -> rdrichvalue rv -> rdrichvaluestructure "_localImage"
                   -> richValueRel rel -> image member

    An image from the ``IMAGE()`` function has the ``_webimage`` structure. Excel
    stores the downloaded image in the file::

        rdrichvalue rv -> rdrichvaluestructure "_webimage"
                       -> rdRichValueWebImage webImageSrd blip -> image member

    Only rich values with these structures are images. Other rich values, such
    as linked data types, are not returned.

    Args:
        zip_file: The open XLSX archive.
        parts: The rich-data parts, from `_rich_data_parts`.
        max_bytes: The largest decompressed size accepted for each XML part.

    Returns:
        A dict from the 1-based ``vm`` index of a cell to its image.
    """
    ns = _RICH_DATA_NAMESPACES
    metadata = _read_xml(zip_file, parts["sheetMetadata"], max_bytes)
    type_names = [
        node.get("name")
        for node in metadata.iterfind("m:metadataTypes/m:metadataType", ns)
    ]
    if "XLRICHVALUE" not in type_names:
        return {}
    # Metadata types are 1-based in `rc/@t`.
    rich_value_type = str(type_names.index("XLRICHVALUE") + 1)
    future_blocks = [
        rvb.get("i") if (rvb := block.find(".//rd:rvb", ns)) is not None else None
        for block in metadata.iterfind("m:futureMetadata[@name='XLRICHVALUE']/m:bk", ns)
    ]

    structures = [
        (node.get("t"), [key.get("n") for key in node.iterfind("rd:k", ns)])
        for node in _read_xml(
            zip_file, parts["rdRichValueStructure"], max_bytes
        ).iterfind("rd:s", ns)
    ]
    image_targets = {
        kind: _rich_image_targets(zip_file, parts, kind, max_bytes)
        for kind in _RICH_IMAGE_KINDS.values()
    }

    images: dict[int, ExcelCellImage] = {}
    rich_values = _read_xml(zip_file, parts["rdRichValue"], max_bytes)
    for index, node in enumerate(rich_values.iterfind("rd:rv", ns)):
        structure = int(node.get("s", "-1"))
        if not 0 <= structure < len(structures):
            continue
        structure_type, keys = structures[structure]
        kind = _RICH_IMAGE_KINDS.get(structure_type or "")
        if kind is None:
            continue
        fields = dict(zip(keys, (v.text or "" for v in node.iterfind("rd:v", ns))))
        target = image_targets[kind].get(int(fields.get(kind.position_key, "-1")))
        if target is not None:
            images[index] = ExcelCellImage(target, fields.get("Text") or None)

    by_vm: dict[int, ExcelCellImage] = {}
    for vm, record in enumerate(
        metadata.iterfind("m:valueMetadata/m:bk/m:rc", ns), start=1
    ):
        future_index = int(record.get("v", "-1"))
        if record.get("t") != rich_value_type or not (
            0 <= future_index < len(future_blocks)
        ):
            continue
        image = images.get(int(future_blocks[future_index] or "-1"))
        if image is not None:
            by_vm[vm] = image
    return by_vm


def _cells_with_rich_values(
    zip_file: ZipFile, sheet_part: str, max_bytes: int
) -> dict[tuple[int, int], int]:
    """Return the ``vm`` index of each cell that has one, by 0-based (row, col).

    openpyxl does not keep the ``vm`` attribute, so the sheet XML is read again.
    """
    cells: dict[tuple[int, int], int] = {}
    source = BytesIO(read_member(zip_file, sheet_part, max_bytes))
    for _, cell in etree.iterparse(
        source,
        events=("end",),
        tag=f"{{{_NS_MAIN}}}c",
        resolve_entities=False,
        load_dtd=False,
        no_network=True,
    ):
        vm = cell.get("vm")
        coordinate = cell.get("r")
        if vm is not None and coordinate is not None:
            row, col = coordinate_to_tuple(coordinate)
            cells[(row - 1, col - 1)] = int(vm)
        # Drop the parsed cells and rows, so that the tree does not grow with
        # the sheet.
        cell.clear()
        while cell.getprevious() is not None:
            del cell.getparent()[0]
        row_element = cell.getparent()
        if row_element is not None:
            while row_element.getprevious() is not None:
                del row_element.getparent()[0]
    return cells


def _order_comment_thread(
    entries: list[tuple[str | None, str | None, tuple[str, str, datetime | None]]],
) -> list[tuple[str, str, datetime | None]]:
    """Order the (id, parentId, comment) entries of one cell as a thread.

    OOXML does not fix the element order of threaded comments, so the thread
    follows the id/parentId links: each comment comes before its replies, and
    replies to the same comment are sorted by timestamp, then document order.
    A comment whose parent is missing is a root. Comments that no root reaches
    (a parentId cycle) are kept at the end, in document order.
    """

    def sort_key(index: int) -> tuple[bool, datetime, int]:
        timestamp = entries[index][2][2]
        if timestamp is None:
            return (True, datetime.min, index)
        if timestamp.tzinfo is not None:
            timestamp = timestamp.astimezone(timezone.utc).replace(tzinfo=None)
        return (False, timestamp, index)

    ids = {comment_id for comment_id, _, _ in entries if comment_id}
    roots: list[int] = []
    children: dict[str, list[int]] = {}
    for index, (_, parent_id, _) in enumerate(entries):
        if parent_id in ids:
            children.setdefault(parent_id, []).append(index)
        else:
            roots.append(index)

    ordered: list[int] = []
    visited: set[int] = set()
    stack = sorted(roots, key=sort_key, reverse=True)
    while stack:
        index = stack.pop()
        if index in visited:
            continue
        visited.add(index)
        ordered.append(index)
        replies = children.get(entries[index][0] or "", [])
        stack.extend(sorted(replies, key=sort_key, reverse=True))
    ordered.extend(i for i in range(len(entries)) if i not in visited)
    return [entries[i][2] for i in ordered]


@dataclass
class DataRegion:
    """Represents the bounding rectangle of non-empty cells in a worksheet."""

    min_row: Annotated[
        PositiveInt, Field(description="Smallest row index (1-based index).")
    ]
    max_row: Annotated[
        PositiveInt, Field(description="Largest row index (1-based index).")
    ]
    min_col: Annotated[
        PositiveInt, Field(description="Smallest column index (1-based index).")
    ]
    max_col: Annotated[
        PositiveInt, Field(description="Largest column index (1-based index).")
    ]

    def width(self) -> PositiveInt:
        """Number of columns in the data region."""
        return self.max_col - self.min_col + 1

    def height(self) -> PositiveInt:
        """Number of rows in the data region."""
        return self.max_row - self.min_row + 1


# A merged range can reach past the cells with values, for example a section
# label merged across all 16,384 columns of a row. The table detection treats the
# covered cells as content, so such a range widens a table to its own size. The
# covered cells outside the cells with values are kept up to this limit for each
# worksheet; a range that does not fit is clipped to the cells with values, the
# same way ``_RangeBudget`` clips ranges while a workbook loads.
_MAX_MERGED_CELLS_OUTSIDE_DATA: Final[int] = 1_000


class _MergedCellIndex:
    """Index merged-cell anchors without expanding their coordinate ranges."""

    def __init__(self, sheet: Worksheet, value_bounds: DataRegion | None) -> None:
        self._anchor_spans: dict[tuple[int, int], tuple[int, int]] = {}

        min_row: int | None = None
        min_col: int | None = None
        max_row = 0
        max_col = 0
        remaining = _MAX_MERGED_CELLS_OUTSIDE_DATA

        for merged_range in sheet.merged_cells.ranges:
            region = DataRegion(
                merged_range.min_row,
                merged_range.max_row,
                merged_range.min_col,
                merged_range.max_col,
            )
            if value_bounds is not None:
                outside = _cells_outside(region, value_bounds)
                if outside <= remaining:
                    remaining -= outside
                else:
                    region = DataRegion(
                        region.min_row,
                        max(region.min_row, min(region.max_row, value_bounds.max_row)),
                        region.min_col,
                        max(region.min_col, min(region.max_col, value_bounds.max_col)),
                    )
            anchor = (region.min_row - 1, region.min_col - 1)
            self._anchor_spans.setdefault(anchor, (region.height(), region.width()))
            min_row = (
                region.min_row if min_row is None else min(min_row, region.min_row)
            )
            min_col = (
                region.min_col if min_col is None else min(min_col, region.min_col)
            )
            max_row = max(max_row, region.max_row)
            max_col = max(max_col, region.max_col)

        self.bounds = (
            DataRegion(min_row, max_row, min_col, max_col)
            if min_row is not None and min_col is not None
            else None
        )

    def contains(self, cell: Cell | MergedCell) -> bool:
        """Return whether a cell is an anchor or shadow of a merged range."""
        return (
            isinstance(cell, MergedCell)
            or (
                cell.row - 1,
                cell.column - 1,
            )
            in self._anchor_spans
        )

    def contains_at(self, row: int, col: int) -> bool:
        """Return True if (row, col) is a merged-cell anchor."""
        return (row, col) in self._anchor_spans

    @staticmethod
    def is_shadow(cell: Cell | MergedCell) -> bool:
        """Return whether a cell is a non-anchor part of a merged range."""
        return isinstance(cell, MergedCell)

    def span_at(self, row: int, col: int) -> tuple[int, int]:
        """Return the row and column span for a 0-based anchor coordinate."""
        return self._anchor_spans.get((row, col), (1, 1))


# While openpyxl loads a worksheet, it creates one ``MergedCell`` object for
# each covered cell of a merged range, and one cell with its own ``Hyperlink``
# copy for each cell of a hyperlink range. These limit the cells that the ranges
# of one workbook can make it create. A hyperlink also sets its target as the
# value of each empty cell, so these cells become table data: per cell, they
# cost about five times more than merged cells, and their limit is smaller.
_MAX_MERGED_CELLS: Final[int] = 100_000
_MAX_HYPERLINK_CELLS: Final[int] = 10_000


class _RangeBudget:
    """Fit cell ranges of one workbook into a budget of created cells.

    Ranges are kept unchanged while the workbook stays within the budget. A
    range that does not fit is clipped to the cells with values in its
    worksheet, and to its top-left cell if it still does not fit.
    """

    def __init__(self, cells: int) -> None:
        self._remaining = cells
        self.clipped = 0

    def fit(self, region: DataRegion, bounds: DataRegion | None) -> DataRegion:
        """Return the part of a range that fits into the remaining budget."""
        covered = _covered_cells(region)
        if covered <= self._remaining:
            self._remaining -= covered
            return region
        self.clipped += 1
        if bounds is not None:
            region = DataRegion(
                region.min_row,
                max(region.min_row, min(region.max_row, bounds.max_row)),
                region.min_col,
                max(region.min_col, min(region.max_col, bounds.max_col)),
            )
            covered = _covered_cells(region)
        if covered > self._remaining:
            region = DataRegion(
                region.min_row, region.min_row, region.min_col, region.min_col
            )
            covered = 0
        self._remaining -= covered
        return region


def _cells_outside(region: DataRegion, bounds: DataRegion) -> int:
    """Return the number of cells of a range that are outside ``bounds``."""
    rows = min(region.max_row, bounds.max_row) - max(region.min_row, bounds.min_row)
    cols = min(region.max_col, bounds.max_col) - max(region.min_col, bounds.min_col)
    inside = (rows + 1) * (cols + 1) if rows >= 0 and cols >= 0 else 0
    return region.width() * region.height() - inside


def _covered_cells(region: DataRegion) -> int:
    """Return the number of cells of a range after its top-left cell."""
    # An empty range, such as rows past the end of a sheet, covers no cells.
    if region.width() <= 0 or region.height() <= 0:
        return 0
    return region.width() * region.height() - 1


class _SheetRangeClipper:
    """Clip the merged and hyperlink ranges of one worksheet while it loads.

    openpyxl has no option to limit how it expands these ranges. The clipper
    shadows three methods on the worksheet instance and removes them after the
    load; no class or module attribute of openpyxl changes, so concurrent loads
    are not affected.

    - ``_clean_merge_range`` creates the ``MergedCell`` objects of a merged range.
    - ``iter_rows`` and ``iter_cols`` create the cells of a range lookup such as
      ``ws["A1:J10"]``. While a worksheet loads, openpyxl looks up ranges only to
      bind hyperlinks; comments use single-cell lookups.
    """

    def __init__(
        self,
        sheet: Worksheet,
        merged_budget: _RangeBudget,
        hyperlink_budget: _RangeBudget,
    ) -> None:
        self._sheet = sheet
        self._merged_budget = merged_budget
        self._hyperlink_budget = hyperlink_budget
        self._value_bounds: list[DataRegion | None] = []
        self._clean_merge_range = sheet._clean_merge_range  # type: ignore[attr-defined]
        self._iter_rows = sheet.iter_rows
        self._iter_cols = sheet.iter_cols

    def install(self) -> None:
        self._sheet._clean_merge_range = self.clean_merge_range  # type: ignore[attr-defined]
        self._sheet.iter_rows = self.iter_rows  # type: ignore[method-assign]
        self._sheet.iter_cols = self.iter_cols  # type: ignore[method-assign]

    def uninstall(self) -> None:
        del self._sheet._clean_merge_range  # type: ignore[attr-defined]
        del self._sheet.iter_rows
        del self._sheet.iter_cols

    def _bounds(self) -> DataRegion | None:
        # openpyxl binds all cells of a sheet before its ranges, so the first
        # call sees all values of the sheet.
        if not self._value_bounds:
            self._value_bounds.append(_value_bounds(self._sheet))
        return self._value_bounds[0]

    def clean_merge_range(self, merged_range: MergedCellRange) -> None:
        region = self._merged_budget.fit(
            DataRegion(
                merged_range.min_row,
                merged_range.max_row,
                merged_range.min_col,
                merged_range.max_col,
            ),
            self._bounds(),
        )
        merged_range.max_row = region.max_row
        merged_range.max_col = region.max_col
        self._clean_merge_range(merged_range)

    def _fit(
        self,
        min_row: int | None,
        max_row: int | None,
        min_col: int | None,
        max_col: int | None,
    ) -> DataRegion:
        # Same defaults as ``Worksheet.iter_rows`` and ``Worksheet.iter_cols``.
        return self._hyperlink_budget.fit(
            DataRegion(
                min_row or 1,
                max_row or self._sheet.max_row,
                min_col or 1,
                max_col or self._sheet.max_column,
            ),
            self._bounds(),
        )

    def iter_rows(
        self,
        min_row: int | None = None,
        max_row: int | None = None,
        min_col: int | None = None,
        max_col: int | None = None,
        values_only: bool = False,
    ) -> Any:
        if not any((min_row, max_row, min_col, max_col)):
            return self._iter_rows(values_only=values_only)
        region = self._fit(min_row, max_row, min_col, max_col)
        return self._iter_rows(
            region.min_row, region.max_row, region.min_col, region.max_col, values_only
        )

    def iter_cols(
        self,
        min_col: int | None = None,
        max_col: int | None = None,
        min_row: int | None = None,
        max_row: int | None = None,
        values_only: bool = False,
    ) -> Any:
        if not any((min_row, max_row, min_col, max_col)):
            return self._iter_cols(values_only=values_only)
        region = self._fit(min_row, max_row, min_col, max_col)
        return self._iter_cols(
            region.min_col, region.max_col, region.min_row, region.max_row, values_only
        )


def _value_bounds(sheet: Worksheet) -> DataRegion | None:
    """Return the smallest region that holds all cells with a value."""
    coords = [coord for coord, cell in sheet._cells.items() if cell.value is not None]
    if not coords:
        return None
    rows = [row for row, _ in coords]
    cols = [col for _, col in coords]
    return DataRegion(min(rows), max(rows), min(cols), max(cols))


def _read_worksheets_with_clipped_ranges(
    workbook: Workbook, read_worksheets: Callable[[], None]
) -> None:
    """Run ``read_worksheets`` with ranges clipped on each new worksheet."""
    # The worksheet methods can only be shadowed once a worksheet exists, so
    # ``create_sheet`` is shadowed on this workbook instance while its sheets load.
    merged_budget = _RangeBudget(_MAX_MERGED_CELLS)
    hyperlink_budget = _RangeBudget(_MAX_HYPERLINK_CELLS)
    create_sheet = workbook.create_sheet
    clippers: list[_SheetRangeClipper] = []

    def create_bounded_sheet(
        title: str | None = None, index: int | None = None
    ) -> Worksheet:
        sheet = create_sheet(title, index)
        clipper = _SheetRangeClipper(sheet, merged_budget, hyperlink_budget)
        clipper.install()
        clippers.append(clipper)
        return sheet

    workbook.create_sheet = create_bounded_sheet  # type: ignore[method-assign]
    try:
        read_worksheets()
    finally:
        del workbook.create_sheet
        for clipper in clippers:
            clipper.uninstall()
    if merged_budget.clipped:
        _log.warning(
            "Clipped %d merged cell ranges: together they cover more than %d cells",
            merged_budget.clipped,
            _MAX_MERGED_CELLS,
        )
    if hyperlink_budget.clipped:
        _log.warning(
            "Clipped %d hyperlink ranges: together they cover more than %d cells",
            hyperlink_budget.clipped,
            _MAX_HYPERLINK_CELLS,
        )


def _check_sheet_references(reader: ExcelReader, limits: ArchiveLimits) -> None:
    """Count each sheet reference of the workbook part against ``max_total_bytes``.

    openpyxl reads a sheet part once for each ``<sheet>`` entry of the workbook
    part, also when several entries refer to the same part.

    Args:
        reader: The reader, after it has parsed the workbook part.
        limits: The limits to apply.

    Raises:
        ArchiveLimitError: If the archive is larger than ``max_total_bytes``
            when each sheet part counts once for each reference.
    """
    archive = reader.archive
    references = [
        info
        for sheet in reader.parser.sheets
        if sheet.id is not None
        and (rel := reader.parser.rels.get(sheet.id)) is not None
        and (info := archive.NameToInfo.get(rel.target)) is not None
    ]
    check_referenced_total(limits, references, archive.infolist())


def _skip_pivot_caches(parser: WorkbookParser) -> None:
    """Make one workbook parser return no content for its pivot caches.

    A pivot cache is a copy of the source data of a pivot table. The backend
    does not use it, but openpyxl parses all caches again for each worksheet
    and has no option to skip them. ``pivot_caches`` is a property, which an
    instance cannot shadow, so the parser gets a subclass; ``WorkbookParser``
    does not change, so other users of openpyxl are not affected.
    """

    class _ParserWithoutPivotCaches(WorkbookParser):
        @property
        def pivot_caches(self) -> dict[int, None]:
            # Pivot tables look up their cache here by its ID.
            return {cache.cacheId: None for cache in self.caches}

    parser.__class__ = _ParserWithoutPivotCaches


def _load_workbook(filename: str | BytesIO, limits: ArchiveLimits) -> ExcelReader:
    """Load a workbook like ``load_workbook(filename, data_only=True)``.

    Merged cell and hyperlink ranges are clipped so that they cover a bounded
    number of cells. Before the worksheets are read, each sheet reference
    counts against ``max_total_bytes``. Pivot caches are not read.
    """
    reader = ExcelReader(filename, data_only=True)
    read_worksheets = reader.read_worksheets

    def read_bounded_worksheets() -> None:
        _check_sheet_references(reader, limits)
        _skip_pivot_caches(reader.parser)
        _read_worksheets_with_clipped_ranges(reader.wb, read_worksheets)

    # ``reader.wb`` and ``reader.parser`` exist once ``read`` has read the
    # workbook part, which openpyxl does before it reads the worksheets.
    reader.read_worksheets = read_bounded_worksheets  # type: ignore[method-assign]
    reader.read()
    return reader


class _TableRect(NamedTuple):
    """A rectangle of worksheet cells, with 0-based inclusive bounds."""

    min_row: int
    max_row: int
    min_col: int
    max_col: int


# A table holds all positions of its bounding box, so that gaps keep the layout,
# and each empty position becomes a table cell. A region whose empty positions
# are at most this many times its cells with content is kept as one table.
_TABLE_FILL_RATIO: Final[int] = 4
# The empty positions above that ratio, which the tables of one workbook can
# hold. A region that does not fit is split into smaller rectangles, so that a
# sparse region, such as a staircase of values or a long row next to a narrow
# table, cannot make the tables hold one cell for each position of a very large
# bounding box.
_MAX_TABLE_FILL_CELLS: Final[int] = 100_000


class _TableFillBudget:
    """Limit the empty positions that the tables of one workbook hold."""

    def __init__(self, cells: int) -> None:
        self._remaining = cells

    def fit(self, *, empty: int, content: int) -> bool:
        """Return whether a region fits, and take its empty positions if so."""
        extra = empty - _TABLE_FILL_RATIO * content
        if extra <= 0:
            return True
        if extra > self._remaining:
            return False
        self._remaining -= extra
        return True


def _split_table_region(
    cells: set[tuple[int, int]], gap_tolerance: int
) -> list[_TableRect]:
    """Split a region of cells into rectangles with few empty positions.

    Consecutive rows join one rectangle while its empty positions stay within
    ``_TABLE_FILL_RATIO`` times its cells. A single row that does not satisfy
    the ratio is split at its gaps wider than ``gap_tolerance``. The empty
    positions of all rectangles are thus proportional to the cells.
    """
    cols_by_row: dict[int, list[int]] = {}
    for row, col in cells:
        cols_by_row.setdefault(row, []).append(col)

    rects: list[_TableRect] = []
    first_cols: list[int] = []
    band: _TableRect | None = None
    count = 0

    def close() -> None:
        if band is None:
            return
        area = (band.max_row + 1 - band.min_row) * (band.max_col + 1 - band.min_col)
        if area - count <= _TABLE_FILL_RATIO * count:
            rects.append(band)
            return
        # Only a single row can break the ratio: split it into runs of columns.
        start = prev = first_cols[0]
        for col in first_cols[1:]:
            if col - prev > gap_tolerance + 1:
                rects.append(_TableRect(band.min_row, band.max_row, start, prev))
                start = col
            prev = col
        rects.append(_TableRect(band.min_row, band.max_row, start, prev))

    for row in sorted(cols_by_row):
        cols = sorted(cols_by_row[row])
        if band is not None:
            grown = _TableRect(
                band.min_row,
                row,
                min(band.min_col, cols[0]),
                max(band.max_col, cols[-1]),
            )
            grown_count = count + len(cols)
            area = (grown.max_row + 1 - grown.min_row) * (
                grown.max_col + 1 - grown.min_col
            )
            if area - grown_count <= _TABLE_FILL_RATIO * grown_count:
                band, count = grown, grown_count
                continue
            close()
        band = _TableRect(row, row, cols[0], cols[-1])
        count = len(cols)
        first_cols = cols
    close()
    return rects


def _value_cells_in(
    value_cols: dict[int, list[int]], table: ExcelTable
) -> Iterator[tuple[int, int]]:
    """Yield the 0-based cells with a value inside the rectangle of a table."""
    min_col, min_row = table.anchor
    max_col = min_col + table.num_cols - 1
    for row in range(min_row, min_row + table.num_rows):
        cols = value_cols.get(row)
        if not cols:
            continue
        start = bisect.bisect_left(cols, min_col)
        stop = bisect.bisect_right(cols, max_col)
        for col in cols[start:stop]:
            yield row, col


class ExcelCell(BaseModel):
    """Represents an Excel cell.

    Attributes:
        row: The row number of the cell.
        col: The column number of the cell.
        text: The text content of the cell.
        row_span: The number of rows the cell spans.
        col_span: The number of columns the cell spans.
        image: The image placed in the cell, if any.
    """

    row: int
    col: int
    text: str
    row_span: int
    col_span: int
    image: ExcelCellImage | None = None


class ExcelTable(BaseModel):
    """Represents an Excel table on a worksheet.

    Attributes:
        anchor: The column and row indices of the upper-left cell of the table
        (0-based index).
        num_rows: The number of rows in the table.
        num_cols: The number of columns in the table.
        data: The data in the table, represented as a list of ExcelCell objects.
    """

    anchor: tuple[NonNegativeInt, NonNegativeInt]
    num_rows: int
    num_cols: int
    data: list[ExcelCell]


class MsExcelDocumentBackend(DeclarativeDocumentBackend, PaginatedDocumentBackend):
    """Backend for parsing Excel workbooks (XLSX and XLS files).

    The backend converts an Excel workbook into a DoclingDocument object.
    Each worksheet is converted into a separate page.
    The following elements are parsed:
    - Cell contents, parsed as tables. If two groups of cells are disconnected
      between each other, they will be parsed as two different tables.
    - Images, parsed as PictureItem objects.
    - Text of text boxes and other shapes, also in groups, parsed as one TextItem
      for each paragraph.
    - Cell comments (notes), both old-style and Excel 365+ threaded comments.

    The DoclingDocument tables and pictures have their provenance information, including
    the position in their original Excel worksheet. The position is represented by a
    bounding box object with the cell indices as units (0-based index). The size of this
    bounding box is the number of columns and rows that the table or picture spans.
    The text of a hidden shape is in the invisible content layer.

    Legacy ``.xls`` files (binary Excel 97-2004 format) are first converted to
    ``.xlsx`` via LibreOffice before parsing.

    Limitations:
        - Threaded comments (Excel 365+) are only extracted when the file is provided
          as a Path. When provided as a BytesIO stream, threaded comments cannot be
          extracted because the stream is consumed by openpyxl during initialization.
          Old-style cell comments (notes) are always extracted regardless of input type.
        - Legacy ``.xls`` files are always converted to a ``BytesIO`` stream before
          parsing, so threaded comments are not available for that format.
        - The captions of buttons and other form controls, equations and list markers
          in shapes, SmartArt, and shapes drawn inside a chart are not extracted.
    """

    # Maximum decompressed byte sizes accepted when this backend reads drawing XML
    # and image members from the XLSX zip itself (openpyxl reads the rest).
    _MAX_DRAWING_BYTES: Final[int] = 10 * 1024 * 1024  # 10 MB
    _MAX_IMAGE_BYTES: Final[int] = 50 * 1024 * 1024  # 50 MB

    @override
    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: BytesIO | Path,
        options: MsExcelBackendOptions | None = None,
    ) -> None:
        """Initialize the MsExcelDocumentBackend object.

        Parameters:
            in_doc: The input document object.
            path_or_stream: The path or stream to the Excel file.
            options: Backend options for Excel parsing.

        Raises:
            RuntimeError: An error occurred parsing the file.
        """
        if not _OPENPYXL_AVAILABLE:
            raise ImportError(_INSTALL_HINT) from _OPENPYXL_IMPORT_ERROR
        if in_doc.format == InputFormat.XLS:
            path_or_stream = convert_to_modern_format(path_or_stream, "xls", "xlsx")
        if options is None:
            options = MsExcelBackendOptions()
        super().__init__(in_doc, path_or_stream, options)
        self._archive_limits = ArchiveLimits.from_options(options)

        self.page_range = in_doc.limits.page_range

        # Current sheet group; set at the start of each sheet conversion
        self.parent: GroupItem | None = None

        # Lazy-initialized LibreOffice converter for EMF/WMF images
        self.xlsx_to_pdf_converter: Callable | None = None
        self.xlsx_to_pdf_converter_init: bool = False

        # Last used row of each sheet that a chart range reads, by sheet title
        self._chart_sheet_rows: dict[str, int] = {}

        # Images placed in cells, by `vm` index, and the worksheet parts, by
        # sheet name. Both stay empty for a workbook without such images.
        self._rich_value_images: dict[int, ExcelCellImage] = {}
        self._sheet_parts: dict[str, str] = {}
        # Images placed in cells, by archive member, so that an image used in
        # several cells is decoded once.
        self._cell_image_refs: dict[str, ImageRef | None] = {}

        self._shape_text_parts: set[str] = set()
        self._table_fill_budget = _TableFillBudget(_MAX_TABLE_FILL_CELLS)
        self.workbook = None
        try:
            self._check_archive_limits()
            # Suppress the openpyxl warning for WMF/EMF images being dropped:
            # those formats are handled separately via LibreOffice conversion.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r".* image format is not supported so the image is being dropped",
                    category=UserWarning,
                    module=r"openpyxl\.reader\.drawings",
                )
                warnings.filterwarnings(
                    "ignore",
                    message=r"The image .* will be removed because it cannot be read",
                    category=UserWarning,
                    module=r"openpyxl\.reader\.drawings",
                )
                reader: ExcelReader | None = None
                if isinstance(self.path_or_stream, BytesIO):
                    reader = _load_workbook(self.path_or_stream, self._archive_limits)
                elif isinstance(self.path_or_stream, Path):
                    reader = _load_workbook(
                        str(self.path_or_stream), self._archive_limits
                    )
            if reader is not None:
                self.workbook = reader.wb
                self._read_rich_value_images(reader)

            self.valid = self.workbook is not None
        except ArchiveLimitError:
            self.valid = False
            raise
        except Exception as e:
            self.valid = False

            raise DocumentLoadError(
                f"MsExcelDocumentBackend could not load document with hash {self.document_hash}"
            ) from e

    def _check_archive_limits(self) -> None:
        """Check the decompressed sizes the XLSX archive declares.

        openpyxl decompresses the workbook members while it loads them, so the
        check runs before ``load_workbook``.

        Raises:
            ArchiveLimitError: If the archive exceeds the configured limits.
        """
        with ZipFile(self.path_or_stream, "r") as zip_file:
            check_archive_limits(zip_file, self._archive_limits)
        if isinstance(self.path_or_stream, BytesIO):
            self.path_or_stream.seek(0)

    def _parse_threaded_comments(
        self, sheet_name: str
    ) -> dict[str, list[tuple[str, str, datetime | None]]]:
        """Parse threaded comments from Excel XML for a specific sheet.

        Returns a dict mapping cell coordinates to a list of (author, text, timestamp)
        tuples for the thread, in parent-before-child order (roots first, then replies
        ordered by timestamp).
        Only works when path_or_stream is a Path (not BytesIO).

        Security Note:
            Uses secure XML parser configuration to prevent XXE attacks and validates
            ZIP file paths to prevent zip-slip attacks.
        """
        threaded_comments: dict[
            str, list[tuple[str | None, str | None, tuple[str, str, datetime | None]]]
        ] = {}

        # Only extract from Path objects (BytesIO is consumed by load_workbook)
        if not isinstance(self.path_or_stream, Path):
            return {}

        # Namespace for threaded comments XML
        ns = {
            "tc": "http://schemas.microsoft.com/office/spreadsheetml/2018/threadedcomments"
        }

        try:
            if isinstance(self.path_or_stream, BytesIO):
                self.path_or_stream.seek(0)

            with ZipFile(self.path_or_stream, "r") as zip_file:
                if _has_unsafe_zip_paths(zip_file.namelist()):
                    _log.warning("Skipping file with unsafe ZIP paths")
                    return {}

                person_map: dict[str, str] = {}
                try:
                    person_xml = read_member(
                        zip_file,
                        "xl/persons/person.xml",
                        self._archive_limits.max_file_bytes,
                    )
                    person_tree = etree.fromstring(person_xml, parser=_SAFE_XML_PARSER)
                    person_map = {
                        person.get("id"): person.get("displayName")
                        for person in person_tree.findall(".//tc:person", namespaces=ns)
                        if person.get("id") and person.get("displayName")
                    }
                except Exception as e:
                    _log.debug(f"Could not parse person.xml: {e}")

                sheet_num = next(
                    (
                        i
                        for i, ws in enumerate(self.workbook.worksheets, 1)
                        if ws.title == sheet_name
                    ),
                    None,
                )
                if sheet_num is None:
                    return {}

                threaded_file = f"xl/threadedComments/threadedComment{sheet_num}.xml"
                try:
                    threaded_xml = read_member(
                        zip_file, threaded_file, self._archive_limits.max_file_bytes
                    )
                    threaded_tree = etree.fromstring(
                        threaded_xml, parser=_SAFE_XML_PARSER
                    )

                    for comment in threaded_tree.findall(
                        ".//tc:threadedComment", namespaces=ns
                    ):
                        cell_ref = comment.get("ref")
                        text_elem = comment.find("tc:text", namespaces=ns)

                        if cell_ref and text_elem is not None:
                            text = text_elem.text or ""
                            author = person_map.get(comment.get("personId"), "Unknown")

                            timestamp = None
                            if timestamp_str := comment.get("dT"):
                                try:
                                    # Normalize timestamp for Python 3.10 compatibility
                                    # xlsx uses fractional seconds with variable precision
                                    normalized = timestamp_str.replace("Z", "+00:00")
                                    if "." in normalized and "+" in normalized:
                                        parts = normalized.split(".")
                                        frac_and_tz = parts[1].split("+")
                                        frac = frac_and_tz[0].ljust(6, "0")[:6]
                                        normalized = (
                                            f"{parts[0]}.{frac}+{frac_and_tz[1]}"
                                        )
                                    elif "." in normalized:
                                        parts = normalized.split(".")
                                        frac = parts[1].ljust(6, "0")[:6]
                                        normalized = f"{parts[0]}.{frac}"
                                    timestamp = datetime.fromisoformat(normalized)
                                except Exception as e:
                                    _log.debug(
                                        f"Could not parse timestamp '{timestamp_str}': {e}"
                                    )

                            threaded_comments.setdefault(cell_ref, []).append(
                                (
                                    comment.get("id"),
                                    comment.get("parentId"),
                                    (author, text, timestamp),
                                )
                            )

                except Exception as e:
                    _log.debug(f"Could not parse {threaded_file}: {e}")

        except Exception as e:
            _log.debug(f"Could not parse threaded comments: {e}")

        return {
            cell_ref: _order_comment_thread(entries)
            for cell_ref, entries in threaded_comments.items()
        }

    @override
    def is_valid(self) -> bool:
        _log.debug(f"valid: {self.valid}")
        return self.valid

    @classmethod
    @override
    def supports_pagination(cls) -> bool:
        return True

    @override
    def page_count(self) -> int:
        if self.is_valid() and self.workbook:
            sheet_names_filter: list[str] | None = (
                self.options.sheet_names
                if isinstance(self.options, MsExcelBackendOptions)
                else None
            )
            if sheet_names_filter is None:
                return len(self.workbook.sheetnames)
            return sum(
                1 for name in self.workbook.sheetnames if name in sheet_names_filter
            )
        else:
            return 0

    @classmethod
    @override
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.XLSX, InputFormat.XLS}

    @override
    def convert(self) -> DoclingDocument:
        """Parse the Excel workbook into a DoclingDocument object.

        Raises:
            RuntimeError: Unable to run the conversion since the backend object failed to
            initialize.

        Returns:
            The DoclingDocument object representing the Excel workbook.
        """
        origin = DocumentOrigin(
            filename=self.file.name or "file.xlsx",
            mimetype=FormatToMimeType[self.input_format][0],
            binary_hash=self.document_hash,
        )

        doc = DoclingDocument(name=self.file.stem or "file.xlsx", origin=origin)

        if self.is_valid():
            doc = self._convert_workbook(doc)
        else:
            raise RuntimeError(
                f"Cannot convert doc with {self.document_hash} because the backend failed to init."
            )

        return doc

    def _convert_workbook(self, doc: DoclingDocument) -> DoclingDocument:
        """Parse the Excel workbook and attach its structure to a DoclingDocument.

        Args:
            doc: A DoclingDocument object.

        Returns:
            A DoclingDocument object with the parsed items.
        """

        if self.workbook is not None:
            sheet_names_filter: list[str] | None = (
                self.options.sheet_names
                if isinstance(self.options, MsExcelBackendOptions)
                else None
            )

            start_page, end_page = self.page_range
            self._shape_text_parts.clear()

            page_no = 0
            # Iterate over all sheets
            for idx, name in enumerate(self.workbook.sheetnames):
                if sheet_names_filter is not None and name not in sheet_names_filter:
                    _log.debug(f"Skipping sheet {idx}: {name} (filtered out)")
                    continue

                # Page numbers are 1-based positions within the (optionally filtered)
                # set of sheets. Increment before the range check so selected sheets
                # keep their original page numbers (e.g. page_range=(2, 4) -> 2, 3, 4).
                page_no += 1
                if page_no < start_page or page_no > end_page:
                    _log.debug(
                        f"Skipping sheet {idx}: {name} "
                        f"(page {page_no} outside range {start_page}-{end_page})"
                    )
                    continue

                _log.info(f"Processing sheet {idx}: {name} as page {page_no}")

                sheet = self.workbook[name]
                # do not rely on sheet.max_column, sheet.max_row if there are images
                page = doc.add_page(page_no=page_no, size=Size(width=0, height=0))

                self.parent = doc.add_group(
                    parent=None,
                    label=GroupLabel.SHEET,
                    name=name,
                    content_layer=self._get_sheet_content_layer(sheet),
                )
                doc = self._convert_sheet(doc, sheet, page_no)
                width, height = self._find_page_size(doc, page_no)
                page.size = Size(width=width, height=height)

            if sheet_names_filter is not None:
                unmatched = set(sheet_names_filter) - set(self.workbook.sheetnames)
                if unmatched:
                    _log.warning(
                        "sheet_names filter contains names not found in workbook: %s",
                        sorted(unmatched),
                    )
        else:
            _log.error("Workbook is not initialized.")

        return doc

    def _convert_sheet(
        self, doc: DoclingDocument, sheet: Worksheet | Chartsheet, page_no: int
    ) -> DoclingDocument:
        """Parse an Excel worksheet and attach its structure to a DoclingDocument

        Args:
            doc: The DoclingDocument to be updated.
            sheet: The Excel worksheet to be parsed.
            page_no: The dense (1-based) page number for this sheet in the output document.

        Returns:
            The updated DoclingDocument.
        """
        if isinstance(sheet, Worksheet):
            doc = self._find_tables_in_sheet(doc, sheet, page_no)
            doc = self._find_images_in_sheet(doc, sheet, page_no)
        # Charts can be on both Worksheet and Chartsheet objects
        if isinstance(sheet, (Worksheet, Chartsheet)):
            doc = self._find_chart_in_sheet(doc, sheet, page_no)
        self._sort_sheet_children_by_position(doc, page_no)

        return doc

    def _sort_sheet_children_by_position(
        self, doc: DoclingDocument, page_no: int
    ) -> None:
        """Sort the current sheet group's direct children by top-row position.

        Tables are added before images during sheet conversion.  When an image
        sits above a table on the sheet (smaller row index), it would otherwise
        appear after the table in the exported document.  Sorting the sheet
        group's children by their ``bbox.t`` corrects the visual order.

        Children without provenance on the current page sort to the end.

        Args:
            doc: The DoclingDocument whose current sheet group is sorted in place.
            page_no: The 1-based page number of the sheet being processed.
        """
        sheet_group = self.parent
        if sheet_group is None:
            return

        def _top_row(ref: RefItem) -> float:
            item = ref.resolve(doc)
            if not isinstance(item, DocItem):
                return float("inf")
            for prov in item.prov:
                if prov.page_no == page_no:
                    return prov.bbox.t
            return float("inf")

        sheet_group.children.sort(key=_top_row)

    @staticmethod
    def _cell_prov(
        page_no: int, col: int, row: int, col_span: int, row_span: int
    ) -> ProvenanceItem:
        """Return the provenance of a cell range, in 0-based cell units."""
        return ProvenanceItem(
            page_no=page_no,
            charspan=(0, 0),
            bbox=BoundingBox.from_tuple(
                (col, row, col + col_span, row + row_span),
                origin=CoordOrigin.TOPLEFT,
            ),
        )

    def _find_tables_in_sheet(
        self, doc: DoclingDocument, sheet: Worksheet, page_no: int
    ) -> DoclingDocument:
        """Find all tables in an Excel sheet and attach them to a DoclingDocument.

        Also extracts comments from cells and links them to their corresponding table cells.

        Args:
            doc: The DoclingDocument to be updated.
            sheet: The Excel worksheet to be parsed.
            page_no: The dense (1-based) page number for this sheet in the output document.

        Returns:
            The updated DoclingDocument.
        """

        if self.workbook is not None:
            content_layer = self._get_sheet_content_layer(sheet)
            tables, comment_map = self._find_data_tables(sheet)

            treat_singleton_as_text = (
                isinstance(self.options, MsExcelBackendOptions)
                and self.options.treat_singleton_as_text
            )

            for excel_table in tables:
                title_cell, excel_table = self._split_leading_section_label(excel_table)
                origin_col = excel_table.anchor[0]
                origin_row = excel_table.anchor[1]
                num_rows = excel_table.num_rows
                num_cols = excel_table.num_cols
                if title_cell is not None:
                    doc.add_text(
                        text=title_cell.text,
                        label=DocItemLabel.TEXT,
                        parent=self.parent,
                        prov=self._cell_prov(
                            page_no,
                            origin_col + title_cell.col,
                            origin_row - 1,
                            title_cell.col_span,
                            1,
                        ),
                        content_layer=content_layer,
                    )

                table_prov = self._cell_prov(
                    page_no, origin_col, origin_row, num_cols, num_rows
                )
                if treat_singleton_as_text and len(excel_table.data) == 1:
                    single_cell = excel_table.data[0]
                    if single_cell.image is not None:
                        self._add_cell_image(
                            doc,
                            single_cell.image,
                            self.parent,
                            table_prov,
                            content_layer,
                        )
                    else:
                        doc.add_text(
                            text=single_cell.text,
                            label=DocItemLabel.TEXT,
                            parent=self.parent,
                            prov=table_prov,
                            content_layer=content_layer,
                        )
                else:
                    table_item = doc.add_table(
                        data=TableData(
                            num_rows=num_rows, num_cols=num_cols, table_cells=[]
                        ),
                        parent=self.parent,
                        prov=table_prov,
                        content_layer=content_layer,
                    )

                    for excel_cell in excel_table.data:
                        cell = TableCell(
                            text=excel_cell.text,
                            row_span=excel_cell.row_span,
                            col_span=excel_cell.col_span,
                            start_row_offset_idx=excel_cell.row,
                            end_row_offset_idx=excel_cell.row + excel_cell.row_span,
                            start_col_offset_idx=excel_cell.col,
                            end_col_offset_idx=excel_cell.col + excel_cell.col_span,
                            column_header=excel_cell.row == 0,
                            row_header=False,
                        )
                        if excel_cell.image is not None:
                            picture = self._add_cell_image(
                                doc,
                                excel_cell.image,
                                table_item,
                                self._cell_prov(
                                    page_no,
                                    origin_col + excel_cell.col,
                                    origin_row + excel_cell.row,
                                    excel_cell.col_span,
                                    excel_cell.row_span,
                                ),
                                content_layer,
                            )
                            cell = RichTableCell(
                                **cell.model_dump(), ref=picture.get_ref()
                            )
                        doc.add_table_cell(table_item=table_item, cell=cell)

            # Extract comments and link them to cells
            for (row, col), thread in comment_map.items():
                cell_item = self._find_cell_item(doc, page_no, row, col)
                targets = [cell_item] if cell_item else None

                comment_group = doc.add_group(
                    label=GroupLabel.COMMENT_SECTION,
                    name=f"comment-{sheet.title}-{sheet.cell(row=row + 1, column=col + 1).coordinate}",
                    content_layer=ContentLayer.NOTES,
                )
                for author, raw_text, timestamp in thread:
                    metadata_parts = []
                    if author:
                        metadata_parts.append(f"author: {author}")
                    if timestamp:
                        timestamp_str = timestamp.isoformat(timespec="milliseconds")
                        metadata_parts.append(f"time: {timestamp_str}")

                    if metadata_parts and raw_text:
                        full_text = f"[{', '.join(metadata_parts)}]: {raw_text}"
                    elif metadata_parts:
                        full_text = f"[{', '.join(metadata_parts)}]"
                    else:
                        full_text = raw_text

                    doc.add_comment(
                        text=full_text,
                        targets=targets,
                        parent=comment_group,
                    )

                if not targets:
                    _log.debug(
                        f"Comment at {sheet.title}!{sheet.cell(row=row + 1, column=col + 1).coordinate} "
                        f"has no cell item for linking"
                    )

        return doc

    def _split_leading_section_label(
        self, table: ExcelTable
    ) -> tuple[ExcelCell | None, ExcelTable]:
        """Split a merged section label from an adjacent data table."""
        if table.num_rows < 2 or table.num_cols < 2:
            return None, table

        first_row_cells = [cell for cell in table.data if cell.row == 0]
        first_row_text_cells = [
            cell
            for cell in first_row_cells
            if cell.text.strip() or cell.image is not None
        ]
        if len(first_row_text_cells) != 1:
            return None, table

        title_cell = first_row_text_cells[0]
        if (
            title_cell.col != 0
            or title_cell.row_span != 1
            or title_cell.col_span <= 1
            or title_cell.col_span > table.num_cols
        ):
            return None, table

        second_row_header_cells = [
            cell
            for cell in table.data
            if cell.row == 1 and cell.text.strip() and cell.col_span == 1
        ]
        if len(second_row_header_cells) < 2:
            return None, table

        data = [
            cell.model_copy(update={"row": cell.row - 1})
            for cell in table.data
            if cell.row > 0
        ]
        return (
            title_cell,
            ExcelTable(
                anchor=(table.anchor[0], table.anchor[1] + 1),
                num_rows=table.num_rows - 1,
                num_cols=table.num_cols,
                data=data,
            ),
        )

    @staticmethod
    def _find_true_data_bounds(
        value_bounds: DataRegion | None, merged_cell_index: _MergedCellIndex
    ) -> DataRegion:
        """Find the true data boundaries (min/max rows and columns) in a worksheet.

        The boundaries are the smallest rectangle that contains all non-empty
        cells and all merged cell ranges, as the merged-cell index clips them.

        Args:
            value_bounds: The smallest region that holds all cells with a value,
                or None if no cell has a value.
            merged_cell_index: Index containing merged-cell anchors, spans, and
                bounds for the worksheet.

        Returns:
            A data region representing the smallest rectangle that covers all data and merged cells.
            If the sheet is empty, returns (1, 1, 1, 1) by default.
        """
        regions = [
            region
            for region in (value_bounds, merged_cell_index.bounds)
            if region is not None
        ]
        if not regions:
            return DataRegion(1, 1, 1, 1)
        return DataRegion(
            min(region.min_row for region in regions),
            max(region.max_row for region in regions),
            min(region.min_col for region in regions),
            max(region.max_col for region in regions),
        )

    def _find_data_tables(
        self, sheet: Worksheet
    ) -> tuple[
        list[ExcelTable],
        dict[tuple[int, int], list[tuple[str, str, datetime | None]]],
    ]:
        """Find all compact rectangular data tables in an Excel worksheet.

        Also collects comments from cells during the same iteration for efficiency.

        Args:
            sheet: The Excel worksheet to be parsed.

        Returns:
            A tuple containing:
                - A list of ExcelTable objects representing the data tables
                - A dict mapping (row, col) to the (author, comment_text, timestamp)
                  tuples of the comment thread on that cell
        """
        value_bounds = _value_bounds(sheet)
        merged_cell_index = _MergedCellIndex(sheet, value_bounds)
        bounds = self._find_true_data_bounds(value_bounds, merged_cell_index)
        tables: list[ExcelTable] = []  # List to store found tables
        visited: set[tuple[int, int]] = set()  # Track already visited cells
        comment_map: dict[
            tuple[int, int], list[tuple[str, str, datetime | None]]
        ] = {}  # Collect comments

        # Parse threaded comments from XML (Excel 365+ format with proper author names and timestamps)
        threaded_comments = self._parse_threaded_comments(sheet.title)
        cell_images = self._find_cell_images(sheet)

        # Limit scan to actual data bounds
        # Iterate existing cells only: sheet.iter_rows() creates empty cells.
        # sorted() keeps row-major order; its O(N log N) cost is accepted, so keep it.
        coords = sorted(
            coord
            for coord in sheet._cells
            if bounds.min_row <= coord[0] <= bounds.max_row
            and bounds.min_col <= coord[1] <= bounds.max_col
        )
        # The 0-based columns of the cells with a value, by 0-based row, in
        # ascending order. They mark the cells inside a found table as visited
        # without a walk over each position of the table.
        value_cols: dict[int, list[int]] = {}
        for row_1, col_1 in coords:
            if sheet._cells[(row_1, col_1)].value is not None:
                value_cols.setdefault(row_1 - 1, []).append(col_1 - 1)

        for row_1, col_1 in coords:
            cell = sheet._cells[(row_1, col_1)]
            ri, rj = row_1 - 1, col_1 - 1
            # Collect comment if present
            if cell.comment is not None:
                author = cell.comment.author or ""
                raw_text = str(cell.comment.text).strip() if cell.comment.text else ""
                timestamp = None

                # Check if this is a threaded comment with better data in XML
                thread = threaded_comments.get(cell.coordinate)
                if thread is None:
                    if author.startswith("tc={") and "[Threaded comment]" in raw_text:
                        # Fallback: extract from openpyxl's text if XML parsing failed
                        if "Comment:\n" in raw_text:
                            raw_text = raw_text.split("Comment:\n", 1)[1].strip()
                        author = "Threaded comment"
                    thread = [(author, raw_text, timestamp)]

                thread = [entry for entry in thread if entry[1]]
                if thread:
                    comment_map[(ri, rj)] = thread

            if cell.value is None or (ri, rj) in visited:
                continue

            # If the cell starts a new table, find its bounds
            found = self._find_table_bounds(
                sheet,
                start_row=ri,
                start_col=rj,
                max_row=bounds.max_row,
                max_col=bounds.max_col,
                merged_cell_index=merged_cell_index,
                cell_images=cell_images,
            )
            # A table holds all cells of its rectangle, including disconnected
            # cells with a value. Mark them as visited so they are not emitted
            # again as duplicate fragment tables.
            for table in found:
                visited.update(_value_cells_in(value_cols, table))
            tables.extend(found)

        return tables, comment_map

    def _find_table_bounds(
        self,
        sheet: Worksheet,
        *,
        start_row: int,
        start_col: int,
        max_row: int,
        max_col: int,
        merged_cell_index: _MergedCellIndex,
        cell_images: dict[tuple[int, int], ExcelCellImage],
    ) -> list[ExcelTable]:
        """Determine table bounds using a Flood Fill (BFS) strategy.

        This method identifies contiguous regions of non-empty cells in an Excel worksheet
        using a breadth-first search algorithm. It accurately detects non-rectangular tables
        (e.g., L-shapes, staggered columns) by exploring connected cells with optional gap
        tolerance.

        The algorithm operates in two phases:
        1. Flood Fill: Uses BFS to find all connected cells starting from the given position
        2. Data Extraction: Builds a rectangular bounding box and extracts cell data,
           handling merged cells appropriately

        The bounding box holds an empty cell for each gap. If these gaps do not
        fit into the table fill budget of the workbook, the region is split into
        smaller rectangles (see ``_split_table_region``).

        Args:
            sheet: The Excel worksheet to analyze.
            start_row: The starting row index (0-based) for the flood fill.
            start_col: The starting column index (0-based) for the flood fill.
            max_row: The exclusive row bound to consider in the worksheet.
            max_col: The exclusive column bound to consider in the worksheet.
            cell_images: The images placed in cells, by 0-based (row, col).

        Returns:
            The detected tables with their anchor position, dimensions, and cell
            data: one table for the bounding box of the region, or one table for
            each rectangle of a split region.

        Note:
            The method respects the GAP_TOLERANCE option, which allows cells separated by
            empty cells to be considered part of the same table if within tolerance distance.
        """
        GAP_TOLERANCE = cast(MsExcelBackendOptions, self.options).gap_tolerance

        # Queue for BFS: (row, col)
        queue = collections.deque([(start_row, start_col)])

        # Track local visited for this specific table to avoid loops
        # (The caller maintains a global 'visited' set to avoid re-starting tables)
        table_cells: set[tuple[int, int]] = set()
        table_cells.add((start_row, start_col))

        # Track bounds dynamically
        min_r, max_r = start_row, start_row
        min_c, max_c = start_col, start_col

        # Helper: Check if a cell has content
        def has_content(r: int, c: int) -> bool:
            if r < 0 or c < 0 or r >= max_row or c >= max_col:
                return False

            # 1. Check direct value (avoid sheet.cell(): it creates empty cells)
            cell = sheet._cells.get((r + 1, c + 1))
            if cell is None:
                return merged_cell_index.contains_at(r, c)
            if cell.value is not None:
                return True

            # 2. Check the worksheet-level merged-cell index.
            return merged_cell_index.contains(cell)

        # --- Phase 1: Flood Fill (Connectivity Check) ---
        while queue:
            curr_r, curr_c = queue.popleft()

            # Update Bounds
            min_r = min(min_r, curr_r)
            max_r = max(max_r, curr_r)
            min_c = min(min_c, curr_c)
            max_c = max(max_c, curr_c)

            # Check neighbors in 4 directions
            # We respect GAP_TOLERANCE by looking 'k' steps away
            directions = [
                (0, 1),
                (0, -1),
                (1, 0),
                (-1, 0),
            ]

            for dr, dc in directions:
                # Check neighbors up to tolerance distance
                # We prioritize the closest neighbor.
                for step in range(1, GAP_TOLERANCE + 2):
                    nr, nc = curr_r + (dr * step), curr_c + (dc * step)

                    if (nr, nc) in table_cells:
                        break  # Already part of this table, don't jump over it

                    if has_content(nr, nc):
                        table_cells.add((nr, nc))
                        queue.append((nr, nc))
                        # Found a connection in this direction, stop extending 'gap'
                        break

        # --- Phase 2: Extract Data (Semantic Grid) ---
        content = len(table_cells)
        empty = (max_r + 1 - min_r) * (max_c + 1 - min_c) - content
        if self._table_fill_budget.fit(empty=empty, content=content):
            rects = [_TableRect(min_r, max_r, min_c, max_c)]
        else:
            rects = _split_table_region(table_cells, GAP_TOLERANCE)
            _log.warning(
                "Split a table region of %d x %d cells into %d tables: "
                "the tables of the workbook hold more than %d empty cells",
                max_r + 1 - min_r,
                max_c + 1 - min_c,
                len(rects),
                _MAX_TABLE_FILL_CELLS,
            )
        return [
            self._extract_table(sheet, rect, merged_cell_index, cell_images)
            for rect in rects
        ]

    @staticmethod
    def _extract_table(
        sheet: Worksheet,
        rect: _TableRect,
        merged_cell_index: _MergedCellIndex,
        cell_images: dict[tuple[int, int], ExcelCellImage],
    ) -> ExcelTable:
        """Extract the cells of a rectangle of a worksheet as a table.

        Gaps inside the rectangle become empty cells, which keeps the layout.
        The spans of merged cells are clipped to the rectangle.
        """
        data = []
        for ri in range(rect.min_row, rect.max_row + 1):
            for rj in range(rect.min_col, rect.max_col + 1):
                cell = sheet._cells.get((ri + 1, rj + 1))
                if cell is not None and merged_cell_index.is_shadow(cell):
                    continue

                # An image placed in a cell has the error value "#VALUE!" only
                # as a fallback for readers without rich-data support.
                image = (
                    cell_images.get((ri, rj))
                    if cell is not None and cell.data_type == "e"
                    else None
                )
                cell_text = (
                    ""
                    if image is not None or cell is None
                    else _displayed_cell_text(cell)
                )

                row_span, col_span = merged_cell_index.span_at(ri, rj)

                data.append(
                    ExcelCell(
                        row=ri - rect.min_row,
                        col=rj - rect.min_col,
                        text=cell_text,
                        row_span=clamp_span(row_span, rect.max_row + 1 - ri),
                        col_span=clamp_span(col_span, rect.max_col + 1 - rj),
                        image=image,
                    )
                )

        return ExcelTable(
            anchor=(rect.min_col, rect.min_row),
            num_rows=rect.max_row + 1 - rect.min_row,
            num_cols=rect.max_col + 1 - rect.min_col,
            data=data,
        )

    @staticmethod
    def _anchor_to_tuple(anchor: Any) -> tuple[int, int, int, int]:
        """Convert an openpyxl anchor object to a (left_col, top_row, right_col, bottom_row) tuple.

        Args:
            anchor: A TwoCellAnchor, OneCellAnchor, or unknown anchor type.

        Returns:
            A 4-tuple suitable for BoundingBox.from_tuple.
        """
        if isinstance(anchor, TwoCellAnchor):
            return (
                anchor._from.col,
                anchor._from.row,
                anchor.to.col + 1,
                anchor.to.row + 1,
            )
        if isinstance(anchor, OneCellAnchor):
            return (
                anchor._from.col,
                anchor._from.row,
                anchor._from.col + 1,
                anchor._from.row + 1,
            )
        return (0, 0, 0, 0)

    def _get_libreoffice_converter(self) -> Callable | None:
        """Lazily initialize and return a LibreOffice converter callable.

        The converter accepts ``(input_path: Path, output_path: Path)`` and
        converts the input file to PDF at the given output path.

        Returns:
            A converter callable, or None when LibreOffice or docling-parse is
            not available; `get_docx_to_pdf_converter` checks for both.
        """
        if self.xlsx_to_pdf_converter_init:
            return self.xlsx_to_pdf_converter

        self.xlsx_to_pdf_converter_init = True
        self.xlsx_to_pdf_converter = get_docx_to_pdf_converter()
        if self.xlsx_to_pdf_converter is None:
            _log.debug(
                "LibreOffice not found — EMF/WMF images in XLSX will be skipped."
            )
        return self.xlsx_to_pdf_converter

    def _convert_emf_to_pil(self, image_bytes: bytes) -> PILImage.Image | None:
        """Convert a raw EMF or WMF image to a PIL Image via LibreOffice.

        LibreOffice can convert standalone ``.emf``/``.wmf`` files to PDF
        directly — no DOCX or XLSX wrapper is needed.  The raw bytes are
        written to a temp file, converted to PDF, and the first page is
        rendered with docling-parse.

        Args:
            image_bytes: Raw EMF or WMF image data.

        Returns:
            A PIL Image, or None if LibreOffice is unavailable or conversion fails.
        """
        converter = self._get_libreoffice_converter()
        if converter is None:
            return None

        # WMF placeable magic: D7 CD C6 9A; everything else we treat as EMF.
        suffix = ".wmf" if image_bytes[:4] == b"\xd7\xcd\xc6\x9a" else ".emf"
        temp_dir = Path(mkdtemp())
        try:
            input_path = temp_dir / f"image{suffix}"
            output_path = temp_dir / "image.pdf"
            input_path.write_bytes(image_bytes)
            converter(input_path, output_path)
            if not output_path.exists():
                _log.debug("LibreOffice produced no PDF output for %s", input_path.name)
                return None
            pil_image = crop_whitespace(render_pdf_page_as_pil(output_path, scale=2))
            return pil_image
        except Exception as exc:
            _log.debug("EMF/WMF conversion via LibreOffice failed: %s", exc)
            return None
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def _find_unsupported_images_in_sheet(
        self, doc: DoclingDocument, sheet: Worksheet, page_no: int
    ) -> DoclingDocument:
        """Find shape text and EMF/WMF images dropped by openpyxl and add them.

        openpyxl silently drops WMF images and raises ``OSError`` for EMF
        images (which PIL cannot decode natively).  This method re-parses the
        drawing relationships for the sheet directly from the XLSX zip archive
        and converts those unsupported images using LibreOffice.

        Args:
            doc: The DoclingDocument to be updated.
            sheet: The Excel worksheet to be parsed.
            page_no: The dense (1-based) page number for this sheet in the output document.

        Returns:
            The updated DoclingDocument.
        """
        # drawing rels are stored on the worksheet object by openpyxl
        drawing_paths: list[str] = [
            rel.target
            for rel in sheet._rels.find(SpreadsheetDrawing._rel_type)  # type: ignore[attr-defined]
        ]
        if not drawing_paths:
            return doc

        content_layer = self._get_sheet_content_layer(sheet)

        if isinstance(self.path_or_stream, BytesIO):
            self.path_or_stream.seek(0)

        try:
            with ZipFile(self.path_or_stream, "r") as zf:
                if _has_unsafe_zip_paths(zf.namelist()):
                    _log.warning(
                        "Skipping drawing scan: XLSX archive contains unsafe ZIP paths"
                    )
                    return doc

                for drawing_path in drawing_paths:
                    doc = self._process_drawing_for_unsupported_images(
                        doc, zf, drawing_path, page_no, content_layer
                    )
        except Exception as exc:
            _log.debug("Could not scan drawing files for unsupported images: %s", exc)

        return doc

    def _process_drawing_for_unsupported_images(
        self,
        doc: DoclingDocument,
        zf: ZipFile,
        drawing_path: str,
        page_no: int,
        content_layer: ContentLayer | None,
    ) -> DoclingDocument:
        """Scan one drawing XML file for shape text and EMF/WMF blips.

        Args:
            doc: The DoclingDocument to update.
            zf: Open ZipFile for the xlsx archive.
            drawing_path: Absolute path inside the zip to the drawing XML.
            page_no: Page number (1-based) for provenance.
            content_layer: ContentLayer for added pictures.

        Returns:
            The updated DoclingDocument.
        """
        if drawing_path not in zf.namelist():
            return doc

        try:
            drawing_xml = read_member(zf, drawing_path, self._MAX_DRAWING_BYTES)
        except ArchiveLimitError as exc:
            _log.warning("Skipping drawing scan of %s: %s", drawing_path, exc)
            return doc
        tree = etree.fromstring(drawing_xml, parser=_SAFE_XML_PARSER)
        self._add_shape_texts(doc, tree, drawing_path, page_no, content_layer)
        try:
            drawing = SpreadsheetDrawing.from_tree(tree)
        except TypeError:
            return doc

        rels_path = get_rels_path(drawing_path)
        if rels_path not in zf.namelist():
            return doc
        deps = get_dependents(zf, rels_path)

        for rel in drawing._blip_rels:
            dep = deps.get(rel.embed)
            if dep.Type != IMAGE_NS or dep.target not in zf.namelist():
                continue

            try:
                image_bytes = read_member(zf, dep.target, self._MAX_IMAGE_BYTES)
            except ArchiveLimitError as exc:
                _log.warning("Skipping image %s: %s", dep.target, exc)
                continue

            # Only metafiles are left for LibreOffice. openpyxl adds the
            # images that PIL can handle, and other pictures are skipped.
            if not is_metafile(image_bytes):
                continue
            # Skip metafiles PIL can already draw (on Windows only).
            try:
                pil_probe = normalize_image_for_png(
                    open_image(image_bytes, PICTURE_IMAGE_FORMATS)
                )
                probe_buf = BytesIO()
                pil_probe.save(probe_buf, format="PNG")
                continue  # PIL succeeded; openpyxl took care of this one
            except (
                PILImage.DecompressionBombError,
                UnidentifiedImageError,
                OSError,
                ValueError,
            ):
                pass

            pil_image = self._convert_emf_to_pil(image_bytes)
            if pil_image is None:
                _log.warning(
                    "Could not convert unsupported image '%s'. "
                    "Install LibreOffice for EMF/WMF support in XLSX files.",
                    dep.target,
                )
                continue

            doc.add_picture(
                parent=self.parent,
                image=ImageRef.from_pil(image=pil_image, dpi=72),
                caption=None,
                prov=ProvenanceItem(
                    page_no=page_no,
                    charspan=(0, 0),
                    bbox=BoundingBox.from_tuple(
                        self._anchor_to_tuple(rel.anchor),
                        origin=CoordOrigin.TOPLEFT,
                    ),
                ),
                content_layer=content_layer,
            )

        return doc

    def _add_shape_texts(
        self,
        doc: DoclingDocument,
        drawing: etree._Element,
        drawing_path: str,
        page_no: int,
        content_layer: ContentLayer | None,
    ) -> None:
        """Add the text of the shapes in one drawing, a text item per paragraph."""
        # Excel writes one drawing part per sheet. A crafted file can refer to a
        # large part from many sheets, so each part is added once per document.
        if drawing_path in self._shape_text_parts:
            _log.warning("Skipping repeated text of the shapes in %s", drawing_path)
            return
        self._shape_text_parts.add(drawing_path)
        try:
            texts = list(self._iter_shape_texts(drawing, content_layer))
        except Exception as exc:
            _log.warning("Could not read the shapes in %s: %s", drawing_path, exc)
            return
        for bounds, layer, text in sorted(texts, key=lambda t: (t[0][1], t[0][0])):
            doc.add_text(
                label=DocItemLabel.TEXT,
                text=text,
                parent=self.parent,
                prov=ProvenanceItem(
                    page_no=page_no,
                    charspan=(0, len(text)),
                    bbox=BoundingBox.from_tuple(bounds, origin=CoordOrigin.TOPLEFT),
                ),
                content_layer=layer,
            )

    def _iter_shape_texts(
        self,
        node: etree._Element,
        layer: ContentLayer | None,
        bounds: tuple[int, int, int, int] = (0, 0, 0, 0),
    ) -> Iterator[tuple[tuple[int, int, int, int], ContentLayer | None, str]]:
        """Yield the anchor bounds, content layer and text of each paragraph."""
        for child in node:
            if child.tag == f"{_MC}AlternateContent":
                # The Fallback repeats the text of the Choice, or only tells that
                # this Excel version cannot show the object, such as a slicer.
                choice = child.find(f"{_MC}Choice")
                if choice is not None:
                    yield from self._iter_shape_texts(choice, layer, bounds)
            elif child.tag in _ANCHOR_TAGS:
                markers = child.iterchildren(f"{_XDR}from", f"{_XDR}to")
                ends = [AnchorMarker.from_tree(marker) for marker in markers]
                box = bounds
                if ends:  # The same bounds as in _anchor_to_tuple
                    first, last = ends[0], ends[-1]
                    box = (first.col, first.row, last.col + 1, last.row + 1)
                yield from self._iter_shape_texts(child, layer, box)
            elif child.tag in (f"{_XDR}grpSp", f"{_XDR}sp"):
                # Excel stores a copy of each form control as a hidden shape.
                if child.find(f"*/{_XDR}cNvPr/{_COMPAT_EXT}") is not None:
                    continue
                props = child.find(f"*/{_XDR}cNvPr")
                hidden = props is not None and props.get("hidden") in ("1", "true")
                shape_layer = ContentLayer.INVISIBLE if hidden else layer
                yield from self._iter_shape_texts(child, shape_layer, bounds)
                for paragraph in child.iterfind(f"{_XDR}txBody/{_A}p"):
                    runs = paragraph.iterchildren(f"{_A}r", f"{_A}fld", f"{_A}br")
                    text = "".join(
                        "\n" if run.tag == f"{_A}br" else run.findtext(f"{_A}t", "")
                        for run in runs
                    ).strip()
                    if text:
                        yield bounds, shape_layer, text

    def _open_archive(self) -> ZipFile:
        """Open the XLSX archive again, from the start of a stream input."""
        if self.path_or_stream is None:
            raise RuntimeError("The backend was unloaded; the archive is closed.")
        if isinstance(self.path_or_stream, BytesIO):
            self.path_or_stream.seek(0)
        return ZipFile(self.path_or_stream, "r")

    def _read_rich_value_images(self, reader: ExcelReader) -> None:
        """Read the index of the images placed in cells ("Place in Cell" or ``IMAGE()``).

        Excel 365 stores such an image as a rich value in ``xl/richData``,
        which openpyxl does not read: the cell value is only the ``#VALUE!``
        fallback. The archive is opened only when the workbook has rich data.

        Args:
            reader: The openpyxl reader that loaded the workbook.
        """
        parts = _rich_data_parts(reader.parser.rels)
        if parts is None:
            return
        try:
            with self._open_archive() as zip_file:
                if _has_unsafe_zip_paths(zip_file.namelist()):
                    _log.warning(
                        "Skipping images in cells: XLSX archive contains unsafe "
                        "ZIP paths"
                    )
                    return
                self._rich_value_images = _rich_value_images(
                    zip_file, parts, self._archive_limits.max_file_bytes
                )
        except Exception as exc:
            _log.warning("Could not read the images in cells: %s", exc)
            return
        if self._rich_value_images:
            self._sheet_parts = {
                sheet.name: rel.target for sheet, rel in reader.parser.find_sheets()
            }

    def _find_cell_images(
        self, sheet: Worksheet
    ) -> dict[tuple[int, int], ExcelCellImage]:
        """Find the images placed in the cells of a worksheet.

        The images are decoded here, once for each archive member, so that the
        archive is opened once for each sheet.

        Args:
            sheet: The Excel worksheet to be parsed.

        Returns:
            A dict from the 0-based (row, col) of a cell to its image.
        """
        sheet_part = self._sheet_parts.get(sheet.title)
        # An image cell holds an error value, which openpyxl has already read.
        if (
            not self._rich_value_images
            or sheet_part is None
            or not any(cell.data_type == "e" for cell in sheet._cells.values())
        ):
            return {}
        cell_images: dict[tuple[int, int], ExcelCellImage] = {}
        try:
            with self._open_archive() as zip_file:
                cells = _cells_with_rich_values(
                    zip_file, sheet_part, self._archive_limits.max_file_bytes
                )
                for coordinate, vm in cells.items():
                    cell_image = self._rich_value_images.get(vm)
                    if cell_image is None:
                        continue
                    if cell_image.target not in self._cell_image_refs:
                        self._cell_image_refs[cell_image.target] = (
                            self._read_cell_image(zip_file, cell_image.target)
                        )
                    cell_images[coordinate] = cell_image
        except Exception as exc:
            _log.warning(
                "Could not read the images in the cells of %s: %s", sheet.title, exc
            )
            return {}
        return cell_images

    def _read_cell_image(self, zip_file: ZipFile, target: str) -> ImageRef | None:
        """Read and decode an image placed in a cell. A failure loses only this image."""
        try:
            image_bytes = read_member(zip_file, target, self._MAX_IMAGE_BYTES)
            try:
                pil_image: PILImage.Image | None = normalize_image_for_png(
                    open_image(image_bytes, PICTURE_IMAGE_FORMATS)
                )
            except (UnidentifiedImageError, OSError, ValueError):
                if not is_metafile(image_bytes):
                    raise
                pil_image = self._convert_emf_to_pil(image_bytes)
            if pil_image is None:
                _log.warning("Could not decode the image %s in a cell", target)
                return None
            return ImageRef.from_pil(image=pil_image, dpi=72)
        except Exception as exc:
            _log.warning("Skipping image %s in a cell: %s", target, exc)
            return None

    def _add_cell_image(
        self,
        doc: DoclingDocument,
        cell_image: ExcelCellImage,
        parent: NodeItem | None,
        prov: ProvenanceItem,
        content_layer: ContentLayer | None,
    ) -> PictureItem:
        """Add an image placed in a cell as a picture.

        Excel's alternative text of the image becomes the picture description.
        """
        image_ref = self._cell_image_refs.get(cell_image.target)
        picture = doc.add_picture(
            parent=parent,
            image=image_ref.model_copy() if image_ref is not None else None,
            caption=None,
            prov=prov,
            content_layer=content_layer,
        )
        if cell_image.alt_text:
            picture.meta = PictureMeta(
                description=DescriptionMetaField(text=cell_image.alt_text)
            )
        return picture

    def _find_images_in_sheet(
        self, doc: DoclingDocument, sheet: Worksheet, page_no: int
    ) -> DoclingDocument:
        """Find images in the Excel sheet and attach them to the DoclingDocument.

        Args:
            doc: The DoclingDocument to be updated.
            sheet: The Excel worksheet to be parsed.
            page_no: The dense (1-based) page number for this sheet in the output document.

        Returns:
            The updated DoclingDocument.
        """
        if self.workbook is not None:
            content_layer = self._get_sheet_content_layer(sheet)
            # Images that PIL can read are already loaded by openpyxl into sheet._images
            for item in sheet._images:  # type: ignore[attr-defined]
                try:
                    image: Image = cast(Image, item)
                    ref = image.ref
                    if isinstance(ref, PILImage.Image):
                        if ref.format not in RASTER_IMAGE_FORMATS:
                            raise ValueError(f"Unsupported image format {ref.format}")
                        pil_image = normalize_image_for_png(ref)
                    else:
                        # openpyxl selects any Pillow decoder: open the
                        # bytes again with the raster decoders only.
                        pil_image = normalize_image_for_png(open_image(ref))
                    doc.add_picture(
                        parent=self.parent,
                        image=ImageRef.from_pil(image=pil_image, dpi=72),
                        caption=None,
                        prov=ProvenanceItem(
                            page_no=page_no,
                            charspan=(0, 0),
                            bbox=BoundingBox.from_tuple(
                                self._anchor_to_tuple(image.anchor),
                                origin=CoordOrigin.TOPLEFT,
                            ),
                        ),
                        content_layer=content_layer,
                    )
                except Exception:
                    _log.error("could not extract the image from excel sheets")

            # EMF/WMF images are silently dropped by openpyxl; handle them separately
            doc = self._find_unsupported_images_in_sheet(doc, sheet, page_no)

        return doc

    def _find_chart_in_sheet(
        self, doc: DoclingDocument, sheet: Worksheet | Chartsheet, page_no: int
    ) -> DoclingDocument:
        """Find native charts on a sheet and attach them as classified pictures.

        openpyxl parses each embedded chart (bar, line, pie, scatter, ...) into
        ``sheet._charts``.  For every chart we emit a PictureItem whose meta
        carries (a) the chart-type classification and (b) the chart's underlying
        numbers reconstructed as a TableData.  This mirrors the ODF backend so
        XLSX and ODS charts have the same downstream shape.  A combination
        chart gets one prediction per plot type, and the back-most plot gives
        the main one.

        Args:
            doc: The DoclingDocument to update.
            sheet: The worksheet or chart sheet being parsed.
            page_no: The 1-based page number of this sheet, used for provenance.

        Returns:
            The updated DoclingDocument.
        """

        if not (
            isinstance(self.options, MsExcelBackendOptions)
            and self.options.parse_charts
        ):
            return doc
        content_layer = self._get_sheet_content_layer(sheet)

        charts = sheet._charts  # type: ignore[attr-defined]
        if not charts:
            return doc

        # Rendering a chart to an actual image is opt-in and needs LibreOffice.
        render_charts = self.options.render_chart_images
        if render_charts and self._get_libreoffice_converter() is None:
            _log.warning(_CHART_RENDER_HINT)
            render_charts = False

        for chart in charts:
            try:
                labels = self._chart_classifications(chart)
                caption_text = self._title_text(chart.title)
                table_data = self._chart_to_table_data(chart)

                bbox = BoundingBox.from_tuple(
                    self._anchor_to_tuple(chart.anchor),
                    origin=CoordOrigin.TOPLEFT,
                )

                # On any rendering failure fall back to the no-image behavior:
                # the picture still carries its classification and chart data.
                image_ref = None
                if render_charts:
                    try:
                        chart_image = self._render_chart_image(chart)
                        if chart_image is not None:
                            image_ref = ImageRef.from_pil(image=chart_image, dpi=72)
                    except Exception:
                        _log.warning(
                            "could not render a chart image; keeping chart data "
                            "without image",
                            exc_info=True,
                        )

                caption_item = (
                    doc.add_text(
                        label=DocItemLabel.CAPTION,
                        text=caption_text,
                        parent=self.parent,
                        prov=ProvenanceItem(
                            page_no=page_no,
                            charspan=(0, len(caption_text)),
                            bbox=bbox,
                        ),
                        content_layer=content_layer,
                    )
                    if caption_text
                    else None
                )

                picture = doc.add_picture(
                    parent=self.parent,
                    image=image_ref,
                    caption=caption_item,
                    prov=ProvenanceItem(
                        page_no=page_no,
                        charspan=(0, 0),
                        bbox=bbox,
                    ),
                    content_layer=content_layer,
                )

                picture.meta = PictureMeta(
                    classification=PictureClassificationMetaField(
                        predictions=[
                            PictureClassificationPrediction(class_name=label)
                            for label in labels
                        ]
                    ),
                    tabular_chart=(
                        TabularChartMetaField(chart_data=table_data)
                        if table_data is not None
                        else None
                    ),
                )
            except Exception:
                _log.error(
                    "could not extract a chart from the excel sheet", exc_info=True
                )

        return doc

    @staticmethod
    def _chart_plots(chart: Any) -> list[Any]:
        """Return the plots of a chart, back-most first.

        A combination chart has one plot per chart type, for example a column
        plot with a line plot drawn over it. openpyxl returns the first plot as
        the chart, and ``chart.series`` holds only the series of that plot.
        ``chart._charts`` holds every plot in drawing order, the first one
        included.

        Args:
            chart: An openpyxl chart object (BarChart, LineChart, ...).

        Returns:
            The plots, each an openpyxl chart object.
        """
        return list(chart._charts)

    @classmethod
    def _chart_classifications(cls, chart: Any) -> list[PictureClassificationLabel]:
        """Return the classification labels of a chart, one per plot type.

        The labels follow the drawing order, so the back-most plot gives the
        main label. A label is listed once, even when several plots share it.

        Args:
            chart: An openpyxl chart object.

        Returns:
            The labels, or ``[OTHER_CHART]`` when the chart has no plot.
        """
        labels: list[PictureClassificationLabel] = []
        for plot in cls._chart_plots(chart):
            label = _CHART_TAGNAME_TO_CLASSIFICATION.get(
                plot.tagname, PictureClassificationLabel.OTHER_CHART
            )
            if label not in labels:
                labels.append(label)
        return labels or [PictureClassificationLabel.OTHER_CHART]

    @classmethod
    def _category_axis_title(cls, plot: Any) -> str:
        """Return the title of the axis that holds a plot's categories.

        That is the category or date axis, or the x axis of a scatter or bubble
        plot. A pie or doughnut plot has no axis.

        Args:
            plot: An openpyxl chart object.

        Returns:
            The title text, or "" when the axis has no title.
        """
        if isinstance(plot, (PieChart, PieChart3D, DoughnutChart, ProjectedPieChart)):
            return ""
        return cls._title_text(plot.x_axis.title) or ""

    @staticmethod
    def _title_text(title: Title | str | None) -> str | None:
        """Extract the plain text of an openpyxl chart or axis title, if any.

        A title is stored as DrawingML rich text: a Title object whose
        ``.tx.rich.p`` is a list of paragraphs, each with a list of runs
        ``.r``, each run carrying its text in ``.t``.  We flatten all runs into
        a single string.  A title linked to a cell keeps its text in the cell
        cache ``.tx.strRef.strCache`` instead, and openpyxl then gives it an
        empty ``.tx.rich``.

        Args:
            title: The ``title`` of an openpyxl chart or axis.

        Returns:
            The concatenated title text, or None when there is no title.
        """
        if title is None:
            return None

        if isinstance(title, str):
            return title or None
        tx = title.tx
        if tx is None:
            return None

        runs: list[str] = []
        if tx.strRef is not None and tx.strRef.strCache is not None:
            runs = [point.v for point in tx.strRef.strCache.pt if point.v]
        elif tx.rich is not None:
            for paragraph in tx.rich.p:
                for run in paragraph.r or []:
                    if run.t:
                        runs.append(run.t)
        text = "".join(runs).strip()
        return text or None

    def _chart_to_table_data(self, chart: Any) -> TableData | None:
        """Reconstruct a chart's underlying data grid as a TableData.

        Layout produced (categories down the first column, one column per series):

            | <corner> | <series 0 name> | <series 1 name> | ...
            | cat_0    | val_0,0         | val_1,0         | ...
            | cat_1    | val_0,1         | val_1,1         | ...

        Chart data is stored in openpyxl as *references* back into the workbook
        (e.g. "'Sheet1'!$B$2:$B$7"), which we resolve to cached cell values.
        Scatter charts use ``xVal``/``yVal`` instead of ``cat``/``val``.

        The series of every plot become columns in drawing order, so a
        combination chart keeps its line series next to its column series.
        The categories come from the first series that has them, and the title
        of its plot's category axis goes in the top-left cell.

        The table has at most ``MAX_CHART_TABLE_CELLS`` cells, so each column
        reads at most its share of them from the workbook.
        ``build_chart_table`` lays the table out.

        Args:
            chart: An openpyxl chart object.

        Returns:
            A TableData, or None if the chart exposes no usable series or no
            populated data row.
        """
        plot_series = [
            (plot, series)
            for plot in self._chart_plots(chart)
            for series in plot.series
        ]
        if not plot_series:
            return None
        column_cells = max(1, MAX_CHART_TABLE_CELLS // (1 + len(plot_series)))

        category_levels: list[list[str]] = []
        categories: list[str] = []
        corner = ""
        for plot, series in plot_series:
            if series.cat is not None and series.cat.multiLvlStrRef is not None:
                cache = series.cat.multiLvlStrRef.multiLvlStrCache
                if cache is not None:
                    category_levels = build_category_levels(
                        [
                            {point.idx: point.v or "" for point in lvl.pt}
                            for lvl in cache.lvl
                        ],
                        column_cells,
                    )
                    corner = self._category_axis_title(plot)
                    break
            cat_ref = self._ref_formula(series.cat) or self._ref_formula(series.xVal)
            if cat_ref:
                categories = self._resolve_reference(cat_ref, column_cells)
                corner = self._category_axis_title(plot)
                break

        columns: list[tuple[str, list[str]]] = []

        for _, series in plot_series:
            value_ref = self._ref_formula(series.val) or self._ref_formula(series.yVal)
            values = (
                self._resolve_reference(value_ref, column_cells) if value_ref else []
            )

            name_ref = self._ref_formula(series.tx)
            if name_ref:
                resolved = self._resolve_reference(name_ref, 1)
                name = resolved[0] if resolved else ""
            elif series.tx is not None and series.tx.v is not None:
                name = str(series.tx.v)
            else:
                name = ""
            columns.append((name, values))

        if category_levels:
            return build_chart_grid(
                [
                    (corner if idx == 0 else "", level)
                    for idx, level in enumerate(category_levels)
                ],
                columns,
            )
        return build_chart_table(categories, columns, corner)

    @staticmethod
    def _to_float(text: str) -> float | None:
        """Parse a cell string into a float, or None if it is not numeric.

        Cached values arrive as strings; a chart plots them only when they are
        written back as numbers. Non-numeric cells (blank, labels) return None
        so the caller can leave them as text.
        """
        try:
            return float(text)
        except (TypeError, ValueError):
            return None

    def _render_chart_image(self, chart: Any) -> PILImage.Image | None:
        """Render a native chart to an image via LibreOffice.

        XLSX stores charts as vector definitions with no embedded raster.  To
        obtain a picture we isolate the chart into a throwaway single-chart
        workbook (its data copied onto hidden sheets so the series still
        resolve), convert that to PDF with LibreOffice — the same external tool
        already used for EMF/WMF images — and rasterize the first page with
        docling-parse, trimming the surrounding whitespace.

        Args:
            chart: An openpyxl chart object.

        Returns:
            A PIL Image, or None when LibreOffice is unavailable, the chart has
            no resolvable data, or the conversion fails.
        """
        converter = self._get_libreoffice_converter()
        if converter is None:
            return None

        standalone = self._build_standalone_chart_workbook(chart)
        if standalone is None:
            return None

        temp_dir = Path(mkdtemp())
        try:
            input_path = temp_dir / "chart.xlsx"
            output_path = temp_dir / "chart.pdf"
            standalone.save(input_path)
            converter(input_path, output_path)
            if not output_path.exists():
                _log.debug("LibreOffice produced no PDF output for a chart")
                return None
            pil_image = crop_whitespace(render_pdf_page_as_pil(output_path, scale=2))
            return pil_image
        except Exception as exc:
            _log.debug("Chart rendering via LibreOffice failed: %s", exc)
            return None
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def _build_standalone_chart_workbook(self, chart: Any) -> Workbook | None:
        """Build a one-chart workbook with the chart's data on hidden sheets.

        A chart references its data by sheet-qualified ranges (e.g.
        ``"'Sheet1'!$B$2:$B$7"``).  Every referenced range is recreated here —
        same sheet name, same cell coordinates, cached values — on hidden
        sheets, and the chart is anchored alone on a single visible sheet.
        LibreOffice prints only the visible sheet, so the resulting PDF holds
        just the chart.  The ranges share the ``MAX_CHART_TABLE_CELLS`` cap
        equally.

        Args:
            chart: An openpyxl chart object.

        Returns:
            A populated Workbook, or None when the chart exposes no resolvable
            data references.
        """
        if self.workbook is None:
            return None

        references: list[str] = []
        series_list = [
            series for plot in self._chart_plots(chart) for series in plot.series
        ]
        for series in series_list:
            for data_source in (
                series.cat,
                series.xVal,
                series.val,
                series.yVal,
                series.tx,
            ):
                formula = self._ref_formula(data_source)
                if formula:
                    references.append(formula)
        if not references:
            return None

        standalone = Workbook()
        # A fresh Workbook always holds exactly one worksheet; take it directly
        # rather than via ``.active``, which is typed as optional.
        chart_sheet = standalone.worksheets[0]
        chart_sheet.title = "chart_render"

        # Every reference must be copied, so this cannot short-circuit.
        range_cells = max(1, MAX_CHART_TABLE_CELLS // len(references))
        copied = [
            self._copy_reference_into(standalone, ref, range_cells)
            for ref in references
        ]
        if not any(copied):
            return None

        # ``add_chart`` overwrites ``chart.anchor``; copy so the workbook's own
        # chart keeps the anchor its provenance bbox is derived from.
        chart_sheet.add_chart(deepcopy(chart), "A1")
        return standalone

    def _copy_reference_into(self, target: Workbook, ref: str, max_cells: int) -> bool:
        """Copy one chart data range into ``target`` on a hidden sheet.

        Recreates the referenced sheet by name if needed, hides it, and writes
        the cached cell values at their original coordinates.  Numeric-looking
        text is coerced to numbers so the chart plots it as values rather than
        labels.  ``_chart_range`` limits the cells that are copied.

        Args:
            target: The standalone Workbook being assembled.
            ref: A sheet-qualified range reference, e.g. "'Sheet1'!$B$2:$B$7".
            max_cells: The largest number of cells to copy.

        Returns:
            True when the referenced range was resolved and copied.
        """
        if "!" not in ref:
            return False
        chart_range = self._chart_range(ref, max_cells)
        if chart_range is None:
            return False
        source_sheet, min_col, min_row, max_col, max_row = chart_range

        sheet_name = source_sheet.title
        if sheet_name in target.sheetnames:
            dest_sheet = target[sheet_name]
        else:
            dest_sheet = target.create_sheet(sheet_name)
            dest_sheet.sheet_state = "hidden"

        for row in range(min_row, max_row + 1):
            for col in range(min_col, max_col + 1):
                value = source_sheet.cell(row=row, column=col).value
                if isinstance(value, str):
                    numeric = self._to_float(value)
                    if numeric is not None:
                        value = numeric
                dest_sheet.cell(row=row, column=col, value=value)
        return True

    @staticmethod
    def _ref_formula(
        data_source: AxDataSource | NumDataSource | SeriesLabel | None,
    ) -> str | None:
        """Return the cell-range formula string from a chart data source.

        A chart's series title/categories/values are each a small openpyxl
        object that holds a numeric reference (``.numRef``), a string
        reference (``.strRef``) or both: ``AxDataSource`` has both,
        ``NumDataSource`` only ``.numRef`` and ``SeriesLabel`` only
        ``.strRef``.  Each reference exposes the range formula on ``.f``
        (e.g. "'Sheet1'!$B$2:$B$7").

        Args:
            data_source: A chart data-source object, or None.

        Returns:
            The range-formula string, or None if absent.
        """
        if isinstance(data_source, (AxDataSource, NumDataSource)):
            num_ref = data_source.numRef
            if num_ref is not None and num_ref.f:
                return num_ref.f
        if isinstance(data_source, (AxDataSource, SeriesLabel)):
            str_ref = data_source.strRef
            if str_ref is not None and str_ref.f:
                return str_ref.f
        return None

    def _chart_range(
        self, ref: str, max_cells: int
    ) -> tuple[Worksheet, int, int, int, int] | None:
        """Return the sheet and the cell bounds to read for a chart range.

        A chart can refer to far more cells than its sheet uses, for example a
        whole column.  The cells below the last used row of the sheet are
        empty, so a range without an end row, or with more than ``max_cells``
        cells, stops at that row.  When the range still has more than
        ``max_cells`` cells, only its first rows are read, so that a crafted
        range cannot make the backend read millions of cells.

        Args:
            ref: A range reference string, optionally sheet-qualified, e.g.
                "'Sheet1'!$B$2:$B$7".
            max_cells: The largest number of cells to read.

        Returns:
            ``(sheet, min_col, min_row, max_col, max_row)``, or None when the
            sheet is missing (e.g. filtered out) or the reference can't be
            parsed.
        """
        if self.workbook is None:
            return None

        if "!" in ref:
            sheet_part, cell_range = ref.rsplit("!", 1)
            sheet_part = sheet_part.strip()
            if sheet_part.startswith("'") and sheet_part.endswith("'"):
                sheet_part = sheet_part[1:-1].replace("''", "'")
            sheet_name = sheet_part
        else:
            sheet_name, cell_range = self.workbook.active.title, ref
        if sheet_name not in self.workbook.sheetnames:
            _log.debug("Chart references unknown sheet %r", sheet_name)
            return None
        sheet = self.workbook[sheet_name]
        if not isinstance(sheet, Worksheet):
            _log.debug("Chart references chart sheet %r", sheet_name)
            return None

        try:
            min_col, min_row, max_col, max_row = range_boundaries(cell_range)
        except Exception:
            _log.debug("Could not parse chart range %r", cell_range)
            return None
        # A whole column ("B:B") or row ("2:2") has no bounds on the other axis.
        min_col = min_col or 1
        min_row = min_row or 1
        if max_col is None:
            max_col = sheet.max_column
        read_rows = max(1, max_cells // max(1, max_col - min_col + 1))
        if max_row is None or max_row - min_row + 1 > read_rows:
            # Finding the last used row scans every cell of the sheet.
            if sheet_name not in self._chart_sheet_rows:
                self._chart_sheet_rows[sheet_name] = sheet.max_row
            last_row = self._chart_sheet_rows[sheet_name]
            max_row = last_row if max_row is None else min(max_row, last_row)

        num_rows = max_row - min_row + 1
        if read_rows < num_rows:
            _log.warning(
                "Reading only the first %d of %d rows of chart range %r: "
                "the chart may read at most %d cells.",
                read_rows,
                num_rows,
                ref,
                MAX_CHART_TABLE_CELLS,
            )
            max_row = min_row + read_rows - 1
        return sheet, min_col, min_row, max_col, max_row

    def _resolve_reference(self, ref: str, max_cells: int) -> list[str]:
        """Resolve a chart range reference to a flat list of cell-value strings.

        Charts point at their data by reference rather than embedding it, e.g.
        ``"'Duck Observations'!$B$2:$B$7"``.  ``_chart_range`` finds the sheet
        and the bounds to read, and we read the *cached* values from the
        workbook (the backend loads with ``data_only=True``, so we get computed
        numbers, not formulas). Values are returned in row-major order without
        display formatting, so chart data keeps the precision of the cached
        values.

        Args:
            ref: A range reference string, optionally sheet-qualified.
            max_cells: The largest number of cells to read.

        Returns:
            The referenced cell values as strings ("" for empty cells, ISO
            8601 for dates).  Returns an empty list if the sheet is missing
            (e.g. filtered out) or the reference can't be parsed.
        """
        chart_range = self._chart_range(ref, max_cells)
        if chart_range is None:
            return []
        target_sheet, min_col, min_row, max_col, max_row = chart_range

        values: list[str] = []
        for row in range(min_row, max_row + 1):
            for col in range(min_col, max_col + 1):
                value = target_sheet.cell(row=row, column=col).value
                values.append(self._chart_cell_text(value))

        return values

    @staticmethod
    def _chart_cell_text(value: Any) -> str:
        """Format a cell value of chart data as text.

        openpyxl reads a cell with a date format as a ``datetime``, which is
        written in ISO 8601 with ``datetime_to_iso``.

        Args:
            value: A cell value.

        Returns:
            The value as a string ("" for None).
        """
        if value is None:
            return ""
        if isinstance(value, datetime):
            return datetime_to_iso(value)
        return str(value)

    @staticmethod
    def _find_page_size(
        doc: DoclingDocument, page_no: PositiveInt
    ) -> tuple[float, float]:
        """Return (width, height) for the given page in cell-index units.

        Width and height are the maximum ``r`` and ``b`` bbox coordinates seen
        across all items on the page, regardless of content layer.  Because
        bboxes use ``CoordOrigin.TOPLEFT`` with the sheet origin at ``(0, 0)``,
        the page extent equals the largest right/bottom value — not the span
        between the leftmost/topmost and rightmost/bottommost edges.
        """
        width: float = 0.0
        height: float = 0.0
        for item, _ in doc.iterate_items(
            traverse_pictures=True,
            page_no=page_no,
            included_content_layers=set(ContentLayer),
        ):
            if not isinstance(item, DocItem):
                continue
            for provenance in item.prov:
                if provenance.page_no != page_no:
                    continue
                width = max(width, provenance.bbox.r)
                height = max(height, provenance.bbox.b)

        return (width, height)

    def _find_cell_item(
        self, doc: DoclingDocument, page_no: int, row: int, col: int
    ) -> DocItem | None:
        """Find the DocItem (table cell or text) at the given row/col position.

        Args:
            doc: The DoclingDocument to search.
            page_no: The page number to search in.
            row: Row index (0-based).
            col: Column index (0-based).

        Returns:
            The DocItem at that position, or None if not found.
        """
        for item, _ in doc.iterate_items(page_no=page_no):
            if not isinstance(item, DocItem):
                continue

            for prov in item.prov:
                if prov.page_no != page_no:
                    continue

                bbox = prov.bbox
                # Check if cell position is within this item's bounding box
                if bbox.l <= col < bbox.r and bbox.t <= row < bbox.b:
                    return item

        return None

    @staticmethod
    def _get_sheet_content_layer(sheet: Worksheet) -> ContentLayer | None:
        return (
            None
            if sheet.sheet_state == Worksheet.SHEETSTATE_VISIBLE
            else ContentLayer.INVISIBLE
        )
