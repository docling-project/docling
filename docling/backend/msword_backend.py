# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import functools
import logging
import re
import warnings
import zipfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Final, NamedTuple, TypeAlias
from urllib.parse import urlparse

from docling_core.types.doc import (
    CodeItem,
    ContentLayer,
    DocItem,
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
    GroupLabel,
    ImageRef,
    InlineGroup,
    ListGroup,
    ListItem,
    NodeItem,
    PictureClassificationLabel,
    PictureClassificationMetaField,
    PictureClassificationPrediction,
    PictureMeta,
    RefItem,
    RichTableCell,
    TableCell,
    TableData,
    TableItem,
    TabularChartMetaField,
    TextItem,
)
from docling_core.types.doc.document import FineRef, Formatting, Script
from lxml import etree
from PIL import Image, UnidentifiedImageError
from pydantic import AnyUrl, ValidationError
from typing_extensions import override

from docling.backend.abstract_backend import DeclarativeDocumentBackend
from docling.backend.docx.drawingml.utils import (
    convert_to_modern_format,
    get_docx_to_pdf_converter,
    get_pil_from_dml_docx,
)
from docling.backend.docx.latex.omml import OMML_NS, oMath2Latex
from docling.backend.utils.archive_limits import (
    ArchiveLimits,
    check_archive_limits,
    read_member,
)
from docling.backend.utils.charts import (
    build_chart_grid,
    build_chart_table,
    chart_points_to_list,
    max_chart_data_rows,
    read_chart_category_levels,
)
from docling.backend.utils.image import normalize_image_for_png
from docling.backend.utils.symbol_fonts import SYMBOL_FONT_TO_UNICODE
from docling.datamodel.backend_options import MsWordBackendOptions
from docling.datamodel.base_models import FormatToMimeType
from docling.datamodel.document import InputDocument, InputFormat
from docling.exceptions import DocumentLoadError, SecurityError
from docling.utils._inline_runs import trim_run_edges
from docling.utils.code_language import CodeLanguageLabel, detect_code_language
from docling.utils.image_utils import (
    PICTURE_IMAGE_FORMATS,
    is_known_picture,
    open_image,
)

_log = logging.getLogger(__name__)

_DOCX_AVAILABLE: bool = False
_DOCX_IMPORT_ERROR: ImportError | None = None
try:  # pragma: no cover - import-time guard
    from docx import Document
    from docx.document import Document as DocxDocument
    from docx.enum.style import WD_STYLE_TYPE
    from docx.opc.constants import RELATIONSHIP_TYPE as DOCX_RT
    from docx.opc.part import XmlPart
    from docx.oxml import parse_xml as docx_parse_xml
    from docx.oxml.ns import qn
    from docx.oxml.simpletypes import ST_Merge
    from docx.oxml.table import CT_Tc
    from docx.oxml.xmlchemy import BaseOxmlElement
    from docx.styles.style import BaseStyle, CharacterStyle, ParagraphStyle
    from docx.table import Table, _Cell, _Row
    from docx.text.hyperlink import Hyperlink
    from docx.text.paragraph import Paragraph
    from docx.text.run import Run

    _DOCX_AVAILABLE = True
except ImportError as e:  # pragma: no cover - import-time guard
    _DOCX_IMPORT_ERROR = e

_INSTALL_HINT = (
    "The 'python-docx' package is required to process Word files. "
    "Install it with `pip install 'docling-slim[format-docx]'`."
)

_CHART_RENDER_HINT = (
    "LibreOffice is required to render Word charts as images "
    "(render_chart_images=True). Install LibreOffice and make sure `soffice` is "
    "on PATH. Charts still keep their classification and reconstructed tabular "
    "data without it."
)

_SAFE_XML_PARSER: Final = etree.XMLParser(
    resolve_entities=False,
    load_dtd=False,
    no_network=True,
    dtd_validation=False,
)
"""Safe XML parser for chart parts.

Prevents XXE, DTD-over-network, and entity-expansion attacks when parsing
untrusted ``chartN.xml`` payloads.
"""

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
"""Maps a DrawingML chart plot element name to a docling picture-classification label.

The key is the tag-local name of the chart type element (e.g. ``"barChart"``,
the child of ``c:plotArea``). These tag names are shared across OOXML Office
formats. Chart types not listed fall back to ``OTHER_CHART``.
"""

_STRICT_OOXML_NS_PREFIX: Final[str] = "http://purl.oclc.org/ooxml/"
"""Common prefix of all Strict OOXML namespace and relationship URIs."""

_TRANSITIONAL_NS_HOST: Final[str] = "http://schemas.openxmlformats.org/"
"""Host segment of all Transitional OOXML namespace URIs."""

_STRICT_OOXML_MARKER: Final[bytes] = b"purl.oclc.org/ooxml"
"""Byte string present in every Strict OOXML part that carries a Strict namespace URI."""

_OPC_RELS_NS: Final[str] = (
    "http://schemas.openxmlformats.org/package/2006/relationships"
)
"""XML namespace URI for OPC ``*.rels`` relationship parts."""

_W_NS: Final[str] = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_A_NS: Final[str] = "http://schemas.openxmlformats.org/drawingml/2006/main"
_C_NS: Final[str] = "http://schemas.openxmlformats.org/drawingml/2006/chart"
_R_NS: Final[str] = (
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
)
_WP_NS: Final[str] = (
    "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
)
_MC_NS: Final[str] = "http://schemas.openxmlformats.org/markup-compatibility/2006"
_V_NS: Final[str] = "urn:schemas-microsoft-com:vml"
_WPS_NS: Final[str] = (
    "http://schemas.microsoft.com/office/word/2010/wordprocessingShape"
)
_W10_NS: Final[str] = "urn:schemas-microsoft-com:office:word"
_A14_NS: Final[str] = "http://schemas.microsoft.com/office/drawing/2010/main"
_W14_NS: Final[str] = "http://schemas.microsoft.com/office/word/2010/wordml"
_W_NS_CLARK: Final[str] = f"{{{_W_NS}}}"
_MC_NS_CLARK: Final[str] = f"{{{_MC_NS}}}"

_OOXML_NAMESPACES: Final[dict[str, str]] = {
    "a": _A_NS,
    "c": _C_NS,
    "r": _R_NS,
    "w": _W_NS,
    "wp": _WP_NS,
    "mc": _MC_NS,
    "v": _V_NS,
    "wps": _WPS_NS,
    "w10": _W10_NS,
    "a14": _A14_NS,
    "w14": _W14_NS,
}

_OOXML_ROOT_RELS: Final[str] = "_rels/.rels"
"""OPC root relationships part; its ``officeDocument`` type identifies Strict vs Transitional."""

_MAX_ROOT_RELS_SIZE: Final[int] = 64 * 1024
"""Read cap (64 KiB) for ``_rels/.rels`` during Strict detection (the part is typically ~500 bytes)."""

_DEFAULT_ARCHIVE_LIMITS: Final[ArchiveLimits] = ArchiveLimits.from_options(
    MsWordBackendOptions()
)
"""Decompressed size limits for a .docx package, from the ``MsWordBackendOptions`` defaults."""

_STRICT_OOXML_NS_OVERRIDES: Final[dict[str, str]] = {
    "http://purl.oclc.org/ooxml/descriptions/base": "http://descriptions.openxmlformats.org/description/base",
    "http://purl.oclc.org/ooxml/descriptions/full": "http://descriptions.openxmlformats.org/description/full",
    "http://purl.oclc.org/ooxml/officeDocument/relationships/customXml": "http://schemas.openxmlformats.org/officeDocument/2006/customXml",
    "http://purl.oclc.org/ooxml/officeDocument/relationships/metadata/thumbnail": "http://schemas.openxmlformats.org/package/2006/relationships/metadata/thumbnail",
}
"""Strict namespace URIs whose Transitional equivalents are irregular (Open XML SDK NamespaceIdMap)."""

_STRICT_OOXML_NS_RE: Final = re.compile(
    r"http://purl\.oclc\.org/ooxml/[A-Za-z0-9_./-]+"
)
"""Matches Strict OOXML namespace/relationship URIs."""

_MAX_HEADING_LEVEL: Final[int] = 9
"""OOXML headings are 1-9. Values outside that range are clamped."""

_VISIBLE_NUMBERING_FORMATS: Final[frozenset[str]] = frozenset(
    {
        "decimal",
        "lowerRoman",
        "upperRoman",
        "lowerLetter",
        "upperLetter",
        "decimalZero",
        "chineseCounting",
        "chineseCountingThousand",
        "chineseLegalSimplified",
        "ideographDigital",
        "ideographTraditional",
        "ideographZodiac",
        "japaneseCounting",
        "decimalFullWidth",
        "decimalEnclosedCircle",
    }
)
"""OOXML numFmt values that produce visible list/heading markers."""

_NON_DECIMAL_NUMBERING_FORMATS: Final[frozenset[str]] = _VISIBLE_NUMBERING_FORMATS - {
    "decimal"
}
"""numFmt values that cannot be rendered as a raw decimal counter."""

_LEVEL_PLACEHOLDER: Final[re.Pattern[str]] = re.compile(r"%([1-9])")
"""A level placeholder in ``w:lvlText``: ``%`` and one digit. ``%113.1.%2`` is
``%1``, the text ``13.1.`` and ``%2``."""

_HIDDEN_NUMBERING_FORMATS: Final[frozenset[str]] = frozenset({"none", "bullet"})
"""numFmt values of a level that shows no number."""

_ROMAN_NUMERALS: Final[tuple[tuple[int, str], ...]] = (
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
)

_RUN_TEXT_XPATH: Final = etree.XPath(
    "w:br | w:cr | w:noBreakHyphen | w:ptab | w:t | w:tab | w:sym",
    namespaces=_OOXML_NAMESPACES,
)
"""Run children that hold text: python-docx ``Run.text`` plus ``w:sym``."""

# The XPath expressions below run once per body element, paragraph or run.
# `element.xpath(...)` compiles its expression on every call, so they are
# compiled once here.
_RUN_BOLD_XPATH: Final = etree.XPath(".//w:b", namespaces=_OOXML_NAMESPACES)
"""Bold elements in a run's properties."""

_PARAGRAPH_MARK_BOLD_XPATH: Final = etree.XPath(
    "./w:pPr/w:rPr/w:b", namespaces=_OOXML_NAMESPACES
)
"""Bold element of a paragraph mark."""

_ALL_RUNS_XPATH: Final = etree.XPath(".//w:r", namespaces=_OOXML_NAMESPACES)
"""Every run of a paragraph, including runs nested in hyperlinks or insertions."""

_TABLE_CELL_ANCESTOR_XPATH: Final = etree.XPath(
    "ancestor::w:tc", namespaces=_OOXML_NAMESPACES
)
"""Table cells that hold an element."""

_SDT_CONTENT_RUNS_XPATH: Final = etree.XPath(
    ".//w:sdtContent//w:r", namespaces=_OOXML_NAMESPACES
)
"""Runs inside an inline content control."""

_TEXTBOX_XPATH: Final = etree.XPath(
    ".//w:txbxContent|.//v:textbox//w:p", namespaces=_OOXML_NAMESPACES
)
"""Modern Word text boxes."""

_ALT_TEXTBOX_XPATH: Final = etree.XPath(
    ".//wps:txbx//w:p|.//w10:wrap//w:p|.//v:textbox//w:txbxContent//w:p",
    namespaces=_OOXML_NAMESPACES,
)
"""Text box paragraphs in DrawingML and VML formats."""

_SHAPE_TEXT_XPATH: Final = etree.XPath(
    ".//a:bodyPr/ancestor::*//a:t|.//a:txBody//a:t", namespaces=_OOXML_NAMESPACES
)
"""Shape text that is not in a standard text box."""

_ANY_TEXTBOX_XPATH: Final = etree.XPath(
    ".//w:txbxContent|.//v:textbox//w:p|.//wps:txbx//w:p|.//w10:wrap//w:p"
    "|.//a:bodyPr/ancestor::*//a:t|.//a:txBody//a:t",
    namespaces=_OOXML_NAMESPACES,
)
"""Any text box or shape text content."""

_SYMBOL_FONT: Final[str] = "symbol"


def _is_symbol_font(font_name: str | None) -> bool:
    """Return True if ``font_name`` resolves to the Symbol font."""
    return (font_name or "").strip().lower() == _SYMBOL_FONT


def _map_symbol_font_char(char: str) -> str:
    """Map a Symbol font code point to Unicode.

    Word stores the font byte either as is or shifted to ``U+F000``-``U+F0FF``.
    Characters without a mapping are kept unchanged.

    Args:
        char: The character or single code point to map.

    Returns:
        The mapped Unicode character string, or the input character if unmapped.
    """
    code = ord(char)
    if 0xF000 <= code <= 0xF0FF:
        code -= 0xF000
    return SYMBOL_FONT_TO_UNICODE.get(code, char)


def _get_sym_text(sym: BaseOxmlElement) -> str:
    """Return the character of a ``w:sym`` element (Insert > Symbol in Word).

    Args:
        sym: The ``w:sym`` oxml element.

    Returns:
        The extracted (and possibly mapped) character string.
    """
    try:
        char = chr(int(sym.get(f"{_W_NS_CLARK}char", ""), 16))
    except ValueError:
        return ""
    if _is_symbol_font(sym.get(f"{_W_NS_CLARK}font")):
        return _map_symbol_font_char(char)
    return char


def _get_run_text(run: Run) -> str:
    """Return the text of a run, including its ``w:sym`` characters.

    python-docx ``Run.text`` skips ``w:sym``, so these characters are lost.
    Text set in the Symbol font is mapped to Unicode.

    Args:
        run: The docx Run object.

    Returns:
        The full extracted text of the run including symbols.
    """
    symbol_font = _is_symbol_font(run.font.name)
    parts: list[str] = []
    for child in _RUN_TEXT_XPATH(run._r):
        if child.tag == f"{_W_NS_CLARK}sym":
            parts.append(_get_sym_text(child))
        elif symbol_font and child.tag == f"{_W_NS_CLARK}t":
            parts.append("".join(map(_map_symbol_font_char, str(child))))
        else:
            parts.append(str(child))
    return "".join(parts)


def _int_to_letter_marker(value: int) -> str:
    """Map a 1-based counter to OOXML lowerLetter (a, b, ..., z, aa, bb, ...)."""
    if value <= 0:
        return str(value)
    return chr(ord("a") + (value - 1) % 26) * ((value - 1) // 26 + 1)


def _int_to_roman_marker(value: int) -> str:
    """Map a 1-based counter to an upper-roman numeral string."""
    if value <= 0:
        return str(value)
    remaining = value
    parts: list[str] = []
    for amount, numeral in _ROMAN_NUMERALS:
        count, remaining = divmod(remaining, amount)
        if count:
            parts.append(numeral * count)
    return "".join(parts)


# East Asian numFmt rendering. Character sets follow ECMA-376-1:2016 §17.18.59
# (ST_NumberFormat). Where the standard's prose and its examples disagree, or
# are silent, the rules follow the markers rendered by Microsoft Word 16.112
# (macOS) for a probe document, as noted on each helper.
_CJK_DIGITS: Final[str] = "一二三四五六七八九"
_CHINESE_LEGAL_DIGITS: Final[str] = "壹贰叁肆伍陆柒捌玖"
_CHINESE_COUNTING_POSITIONAL_DIGITS: Final[str] = "\u25cb" + _CJK_DIGITS
_IDEOGRAPH_DIGITAL_DIGITS: Final[str] = "\u3007" + _CJK_DIGITS
_FULLWIDTH_DIGITS: Final[str] = "".join(chr(0xFF10 + digit) for digit in range(10))
_HEAVENLY_STEMS: Final[str] = "甲乙丙丁戊己庚辛壬癸"
_EARTHLY_BRANCHES: Final[str] = "子丑寅卯辰巳午未申酉戌亥"
_ENCLOSED_CIRCLE_NUMBERS: Final[str] = "".join(
    chr(code_point) for code_point in range(0x2460, 0x2474)
)
_CJK_GROUPED_NUMBER_LIMIT: Final[int] = 1_000_000
"""Word renders an empty marker from this value on ([MS-OI29500] 2.1.548 j)."""


def _int_to_positional_marker(value: int, digits: str) -> str:
    """Write each decimal digit of ``value`` with ``digits`` (index 0 is zero)."""
    if value < 0:
        return str(value)
    return "".join(digits[int(char)] for char in str(value))


def _int_to_sequence_marker(value: int, symbols: str) -> str:
    """Map 1..len(symbols) to one symbol each; other values stay decimal.

    ECMA-376 specifies the decimal fallback for ideographTraditional,
    ideographZodiac and decimalEnclosedCircle, and Word renders the same.
    """
    if 1 <= value <= len(symbols):
        return symbols[value - 1]
    return str(value)


def _int_to_chinese_grouped_marker(
    value: int,
    digits: str,
    units: tuple[str, str, str, str],
    myriad: str,
    zero: str,
) -> str:
    """Write 1..999,999 with Chinese unit characters (ten, hundred, thousand).

    Every non-zero digit is followed by its unit, the ten-thousands group is
    closed by ``myriad``, and one ``zero`` is written for each run of zero
    digits that is followed by a non-zero digit: 101 -> 一百〇一,
    100010 -> 一十万〇一十, 909090 -> 九十万〇九千〇九十. This matches Word. It
    differs from [MS-OI29500] 2.1.548 e, which says Word omits the zero for
    10,000-100,000.
    """
    parts: list[str] = []
    pending_zero = False
    text = str(value)
    for power, char in zip(range(len(text) - 1, -1, -1), text):
        digit = int(char)
        if digit == 0:
            pending_zero = bool(parts)
        else:
            if pending_zero:
                parts.append(zero)
                pending_zero = False
            parts.append(digits[digit - 1] + units[power % 4])
        if power == 4:
            parts.append(myriad)
    return "".join(parts)


def _int_to_chinese_counting_marker(value: int) -> str:
    """Render chineseCounting: 十 and 二十一 up to 99, then digit by digit.

    ECMA-376 gives 0-10 as U+25CB, 一 ... 十 and the pattern 十, 十一, ..., 九十九,
    一○○, 一○一. Word renders the same, including U+25CB (not U+3007) as zero.
    """
    if value < 0:
        return str(value)
    if value >= 100 or value == 0:
        return _int_to_positional_marker(value, _CHINESE_COUNTING_POSITIONAL_DIGITS)
    tens, ones = divmod(value, 10)
    text = ""
    if tens > 0:
        text = ("" if tens == 1 else _CJK_DIGITS[tens - 1]) + "十"
    if ones > 0:
        text += _CJK_DIGITS[ones - 1]
    return text


def _int_to_chinese_counting_thousand_marker(value: int) -> str:
    """Render chineseCountingThousand the way Word does.

    Word writes 10-19 as 十 ... 十九 and every other ten with its digit
    (110 -> 一百一十, 100000 -> 一十万), and uses U+3007 as the zero
    (101 -> 一百〇一). The ECMA-376 text lists U+96F6 as the zero and its
    example shows 一十 for 10; Word's output is used here because it is what
    document authors see. Values from 1,000,000 render empty, as in Word.
    """
    if value < 0:
        return str(value)
    if value == 0:
        return "\u3007"
    if value >= _CJK_GROUPED_NUMBER_LIMIT:
        return ""
    if 10 <= value <= 19:
        return "十" + (_CJK_DIGITS[value - 11] if value > 10 else "")
    return _int_to_chinese_grouped_marker(
        value,
        digits=_CJK_DIGITS,
        units=("", "十", "百", "千"),
        myriad="万",
        zero="\u3007",
    )


def _int_to_chinese_legal_marker(value: int) -> str:
    """Render chineseLegalSimplified (壹, 贰, ..., 壹拾, 壹佰零壹).

    Digits and units follow ECMA-376; 10 keeps its leading 壹. Ten thousand is
    U+842C as rendered by Word ([MS-OI29500] 2.1.548 q), not the U+4E07 of the
    standard. Values from 1,000,000 render empty, as in Word.
    """
    if value < 0:
        return str(value)
    if value == 0:
        return "零"
    if value >= _CJK_GROUPED_NUMBER_LIMIT:
        return ""
    return _int_to_chinese_grouped_marker(
        value,
        digits=_CHINESE_LEGAL_DIGITS,
        units=("", "拾", "佰", "仟"),
        myriad="萬",
        zero="零",
    )


def _japanese_counting_group(value: int, explicit_one_thousand: bool) -> str:
    """Write 1..9999 with 千, 百, 十; a digit 1 is omitted before its unit."""
    parts: list[str] = []
    for unit_value, unit in ((1000, "千"), (100, "百"), (10, "十")):
        digit, value = divmod(value, unit_value)
        if digit == 0:
            continue
        keep_digit = digit > 1 or (unit == "千" and explicit_one_thousand)
        parts.append((_CJK_DIGITS[digit - 1] if keep_digit else "") + unit)
    if value > 0:
        parts.append(_CJK_DIGITS[value - 1])
    return "".join(parts)


def _int_to_japanese_counting_marker(value: int) -> str:
    """Render japaneseCounting (十, 百一, 千百, 一万一千, 十万).

    ECMA-376 gives the character set and the pattern up to 二十一. The rules
    above that follow Word: no zero character inside a number, 百 and 十
    without a leading 一, 千 without 一 below 10,000 and 一千 after a 万 group.
    Values from 1,000,000 render empty, as in Word.
    """
    if value < 0:
        return str(value)
    if value == 0:
        return "\u3007"
    if value >= _CJK_GROUPED_NUMBER_LIMIT:
        return ""
    myriads, rest = divmod(value, 10_000)
    text = ""
    if myriads > 0:
        text = (
            _CJK_DIGITS[0]
            if myriads == 1
            else _japanese_counting_group(myriads, explicit_one_thousand=False)
        ) + "万"
    if rest > 0:
        text += _japanese_counting_group(rest, explicit_one_thousand=myriads > 0)
    return text


_CJK_ENUM_FORMATTERS: Final[dict[str, Callable[[int], str]]] = {
    "chineseCounting": _int_to_chinese_counting_marker,
    "chineseCountingThousand": _int_to_chinese_counting_thousand_marker,
    "chineseLegalSimplified": _int_to_chinese_legal_marker,
    "ideographDigital": lambda value: _int_to_positional_marker(
        value, _IDEOGRAPH_DIGITAL_DIGITS
    ),
    "ideographTraditional": lambda value: _int_to_sequence_marker(
        value, _HEAVENLY_STEMS
    ),
    # ECMA-376 lists U+620C (戌), the eleventh Earthly Branch; Word 16.112
    # renders U+620D (戍), the adjacent code point, which reads "garrison" and
    # breaks the 子丑寅卯 sequence. Unlike the other deviations followed in this
    # module, this one changes the character a reader sees rather than how a
    # number is spelled, so the standard is kept here on purpose.
    "ideographZodiac": lambda value: _int_to_sequence_marker(value, _EARTHLY_BRANCHES),
    "japaneseCounting": _int_to_japanese_counting_marker,
    "decimalFullWidth": lambda value: _int_to_positional_marker(
        value, _FULLWIDTH_DIGITS
    ),
    "decimalEnclosedCircle": lambda value: _int_to_sequence_marker(
        value, _ENCLOSED_CIRCLE_NUMBERS
    ),
}
"""East Asian ``w:numFmt`` values mapped to their counter renderers."""


def _format_enum_counter(counter: int, num_fmt: str | None) -> str:
    """Render a list counter using an OOXML ``w:numFmt`` value."""
    cjk_formatter = _CJK_ENUM_FORMATTERS.get(num_fmt) if num_fmt is not None else None
    if cjk_formatter is not None and counter >= 0:
        return cjk_formatter(counter)
    if num_fmt == "lowerLetter":
        return _int_to_letter_marker(counter)
    if num_fmt == "upperLetter":
        return _int_to_letter_marker(counter).upper()
    if num_fmt == "lowerRoman":
        return _int_to_roman_marker(counter).lower()
    if num_fmt == "upperRoman":
        return _int_to_roman_marker(counter)
    if num_fmt == "decimalZero":
        return f"{counter:02d}"
    return str(counter)


def _trim_run_edges(runs: list[_GroupedRun]) -> list[_GroupedRun]:
    """Trim the outer edges of a paragraph's runs, leaving interior whitespace intact."""
    return trim_run_edges(runs, get_text=lambda run: run[0], with_text=_with_run_text)


def _strict_ns_to_transitional(strict_ns: str) -> str:
    """Map a single Strict OOXML namespace/relationship URI to its Transitional form."""
    if strict_ns in _STRICT_OOXML_NS_OVERRIDES:
        return _STRICT_OOXML_NS_OVERRIDES[strict_ns]
    rest = strict_ns[len(_STRICT_OOXML_NS_PREFIX) :]
    rest = rest.replace("extendedProperties", "extended-properties")
    rest = rest.replace("customProperties", "custom-properties")
    segment, separator, tail = rest.partition("/")
    if not separator:
        return f"{_TRANSITIONAL_NS_HOST}{segment}/2006"
    return f"{_TRANSITIONAL_NS_HOST}{segment}/2006/{tail}"


def _is_strict_ooxml(archive: zipfile.ZipFile) -> bool:
    """Cheaply decide whether an open .docx archive is a Strict OOXML package.

    Only the small package root relationships part (``_rels/.rels``) is read, so
    the common Transitional case does not pay for decompressing the whole file.
    """
    try:
        with archive.open(_OOXML_ROOT_RELS) as root_rels:
            return _STRICT_OOXML_MARKER in root_rels.read(_MAX_ROOT_RELS_SIZE)
    except KeyError:
        # No root relationships: not a well-formed OOXML package. Let python-docx
        # deal with it on the unchanged path.
        return False


def _is_safe_zip_member(name: str) -> bool:
    """Return whether a zip member name stays inside the archive root.

    Guards against zip-slip: absolute paths, drive-letter paths and ``..``
    traversal are rejected.
    """
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) > 1 and normalized[1] == ":"):
        return False
    return not any(part == ".." for part in normalized.split("/"))


def _has_fragment_only_rels(archive: zipfile.ZipFile, limits: ArchiveLimits) -> bool:
    """Return True if any ``*.rels`` part contains a fragment-only relationship target.

    A fragment-only target (e.g. ``Target="#_Procédures_spéciales"``) is an
    internal bookmark anchor, not a zip member.  ``python-docx`` tries to open it
    as a physical part and raises ``KeyError``.  We detect the problem cheaply
    here before handing the archive to ``python-docx``.
    """
    rels_tag = f"{{{_OPC_RELS_NS}}}Relationship"
    for info in archive.infolist():
        if not info.filename.endswith(".rels"):
            continue
        content = read_member(archive, info, limits.max_file_bytes)
        try:
            root = etree.fromstring(content, _SAFE_XML_PARSER)
            for rel in root.iter(rels_tag):
                target = rel.get("Target", "")
                if target.startswith("#"):
                    return True
        except Exception:
            # Malformed XML is not our problem here; let python-docx handle it.
            pass
    return False


def _remove_fragment_only_rels(content: bytes) -> bytes:
    """Strip ``Relationship`` elements whose ``Target`` is a fragment-only anchor.

    Returns the (possibly unchanged) serialised ``*.rels`` XML bytes.
    """
    rels_tag = f"{{{_OPC_RELS_NS}}}Relationship"
    try:
        root = etree.fromstring(content, _SAFE_XML_PARSER)
    except Exception:
        return content
    to_remove = [
        rel for rel in root.iter(rels_tag) if rel.get("Target", "").startswith("#")
    ]
    if not to_remove:
        return content
    for rel in to_remove:
        parent = rel.getparent()
        if parent is not None:
            parent.remove(rel)
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def _strip_xml_comment_nodes(root: etree._Element) -> None:
    """Remove the XML comment nodes and processing instructions under ``root``.

    The backend walks element children and reads their tag, which a comment does
    not have, so a single one fails the conversion or drops the content of the
    table it sits in. Text following a removed node is kept: lxml moves it, since
    python-docx makes ``text`` read-only on paragraphs and hyperlinks, and clears
    the run when it is set on a run.
    """
    etree.strip_elements(
        root, etree.Comment, etree.ProcessingInstruction, with_tail=False
    )


def _remove_xml_comment_nodes(docx_obj: DocxDocument) -> list[str]:
    """Remove XML comment nodes and processing instructions from every XML part.

    Word comments (``w:comment`` elements) are not affected. Returns the text of
    the XML comments found in the main document part, in document order.

    Some producers write them into the document body (docx4j adds
    ``<!-- Created by docx4j ... -->``). python-docx loads footnotes, endnotes
    and charts as plain parts: the backend parses those itself and strips them
    there.
    """
    texts: list[str] = []
    for part in docx_obj.part.package.iter_parts():
        if not isinstance(part, XmlPart):
            continue
        if part is docx_obj.part:
            for node in part.element.iter(etree.Comment):
                if text := (node.text or "").strip():
                    texts.append(text)
        _strip_xml_comment_nodes(part.element)
    return texts


_CONTENT_TYPES_PART = "[Content_Types].xml"
_DOCX_MAIN_CONTENT_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
)
# Word also writes the same document part under a macro-enabled or template
# content type. python-docx accepts only the plain document one, so a valid
# .docm/.dotx/.dotm is rejected before a single paragraph is read.
_ALT_MAIN_CONTENT_TYPES = frozenset(
    {
        "application/vnd.ms-word.document.macroEnabled.main+xml",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml",
        "application/vnd.ms-word.template.macroEnabledTemplate.main+xml",
    }
)


def _has_alt_main_part(archive: zipfile.ZipFile, limits: ArchiveLimits) -> bool:
    """Return True if the package declares a macro-enabled or template main part.

    ``python-docx`` refuses such a package with ``ValueError: file ... is not a
    Word file, content type is '<type>'``, even though the document part is
    ordinary WordprocessingML. Detecting it here lets the loader rewrite the
    declaration instead of failing the conversion.
    """
    for info in archive.infolist():
        if info.filename != _CONTENT_TYPES_PART:
            continue
        content = read_member(archive, info, limits.max_file_bytes)
        text = content.decode("utf-8", errors="ignore")
        return any(content_type in text for content_type in _ALT_MAIN_CONTENT_TYPES)
    return False


def _normalize_alt_main_part(
    archive: zipfile.ZipFile, limits: ArchiveLimits
) -> BytesIO:
    """Rewrite a macro-enabled or template package as a plain document package.

    Only the ``[Content_Types].xml`` declaration of the main document part is
    changed; the part itself, its relationships and every other member are
    copied through untouched, so the macros or template settings are preserved
    for anything that reads the file afterwards. The archive is validated
    against zip-slip and checked against the decompressed size ``limits`` first.
    """
    for info in archive.infolist():
        if not _is_safe_zip_member(info.filename):
            raise SecurityError(f"ZIP slip attempt: {info.filename}")
    check_archive_limits(archive, limits)
    normalized = BytesIO()
    with zipfile.ZipFile(normalized, "w", zipfile.ZIP_DEFLATED) as target:
        for info in archive.infolist():
            content = read_member(archive, info, limits.max_file_bytes)
            if info.filename == _CONTENT_TYPES_PART:
                text = content.decode("utf-8")
                for content_type in _ALT_MAIN_CONTENT_TYPES:
                    text = text.replace(content_type, _DOCX_MAIN_CONTENT_TYPE)
                content = text.encode("utf-8")
            target.writestr(info, content)
    normalized.seek(0)
    return normalized


def _sanitize_docx(archive: zipfile.ZipFile, limits: ArchiveLimits) -> BytesIO:
    """Rewrite a DOCX archive in memory, removing fragment-only relationship targets.

    Fragment-only targets (``Target="#anchor"``) are internal bookmark references
    that must not be treated as physical zip members.  This pass removes the
    offending ``Relationship`` elements from every ``*.rels`` part so that
    ``python-docx`` can load the document without raising ``KeyError``.

    The archive is validated against zip-slip and checked against the
    decompressed size ``limits`` before it is read.  Non-``.rels`` members are
    copied through unchanged.
    """
    for info in archive.infolist():
        if not _is_safe_zip_member(info.filename):
            raise SecurityError(f"ZIP slip attempt: {info.filename}")
    check_archive_limits(archive, limits)
    sanitized = BytesIO()
    with zipfile.ZipFile(sanitized, "w", zipfile.ZIP_DEFLATED) as target:
        for info in archive.infolist():
            content = read_member(archive, info, limits.max_file_bytes)
            if info.filename.endswith(".rels"):
                content = _remove_fragment_only_rels(content)
            target.writestr(info, content)
    sanitized.seek(0)
    return sanitized


def _normalize_strict_ooxml(archive: zipfile.ZipFile, limits: ArchiveLimits) -> BytesIO:
    """Rewrite an open Strict OOXML package to Transitional namespaces in memory.

    Only XML/relationship parts that actually carry a Strict namespace are
    decoded and rewritten; every other member (images, fonts, ...) is copied
    through with its original compression, avoiding a needless decode pass. Each
    member is decompressed exactly once. The archive is validated against
    zip-slip and checked against the decompressed size ``limits`` before it is
    read.

    Fragment-only relationship targets are also removed in this pass (see
    ``_remove_fragment_only_rels``), so a combined Strict + fragment-only
    document is handled in a single archive traversal.
    """
    for info in archive.infolist():
        if not _is_safe_zip_member(info.filename):
            raise SecurityError(f"ZIP slip attempt: {info.filename}")
    check_archive_limits(archive, limits)
    normalized = BytesIO()
    with zipfile.ZipFile(normalized, "w", zipfile.ZIP_DEFLATED) as target:
        for info in archive.infolist():
            content = read_member(archive, info, limits.max_file_bytes)
            if info.filename.endswith((".xml", ".rels")) and (
                _STRICT_OOXML_MARKER in content
            ):
                content = _STRICT_OOXML_NS_RE.sub(
                    lambda match: _strict_ns_to_transitional(match.group(0)),
                    content.decode("utf-8"),
                ).encode("utf-8")
            if info.filename.endswith(".rels"):
                content = _remove_fragment_only_rels(content)
            target.writestr(info, content)
    normalized.seek(0)
    return normalized


def _normalize_list_style_types(docx_obj: DocxDocument) -> None:
    """Change the style type ``list`` to ``numbering`` in the styles part.

    ``ST_StyleType`` has no ``list`` value; the numbering style type is
    ``WD_STYLE_TYPE.LIST`` in python-docx. python-docx raises ``ValueError``
    when it reads the type ``list``, and it reads the type of every style to
    find a default style, so one such style fails the whole conversion.
    """
    for style in docx_obj.styles.element.findall(qn("w:style")):
        if style.get(qn("w:type")) == "list":
            style.set(qn("w:type"), "numbering")


class _NestedList(NamedTuple):
    """A list opened under an open list's item for its larger left indentation.

    ``slot`` and ``start_ilevel`` locate the nested list's own levels in the
    parents stack; the ``outer_*`` fields describe the item it hangs from, with
    ``outer_left_indent`` being that item's left indentation in twips.
    """

    slot: int
    start_ilevel: int
    outer_numid: int
    outer_ilevel: int | None
    outer_left_indent: int


class _NumberingLevel(NamedTuple):
    """A level of a numbering instance (``w:num``).

    ``lvl`` is the ``w:lvl`` that defines the level: the one in the
    ``w:lvlOverride`` of the instance for this level, else the one of the
    abstract numbering definition. ``start_override`` is the
    ``w:startOverride`` in that ``w:lvlOverride``, if there is one.
    """

    lvl: BaseOxmlElement
    start_override: BaseOxmlElement | None


_MAX_START_OVERRIDE: Final = 32767
"""The largest ``w:startOverride`` value that is applied. Letter and Roman markers
grow with the number, so a larger value would build very long markers. 32767 is
also the largest ``startAt`` that PowerPoint allows (``ST_TextBulletStartAtNum``)."""


@dataclass
class _CachedListState:
    """Snapshot of active list state preserved across empty spacer paragraphs."""

    parents: dict[int, NodeItem | None]
    level_at_new_list: int | None
    level_start_ilevel: int | None
    nested_lists: list[_NestedList]
    last_list_left_indent: int
    prev_numid: int | None
    prev_indent: int | None

    def clone(self) -> _CachedListState:
        return _CachedListState(
            parents=self.parents.copy(),
            level_at_new_list=self.level_at_new_list,
            level_start_ilevel=self.level_start_ilevel,
            nested_lists=self.nested_lists.copy(),
            last_list_left_indent=self.last_list_left_indent,
            prev_numid=self.prev_numid,
            prev_indent=self.prev_indent,
        )


class _BookmarkLink(NamedTuple):
    """A link from a run to a bookmark of the same document.

    It takes the hyperlink place in the ``(text, formatting, hyperlink)`` tuple of
    a run as it is read, so a run has either a destination outside the document
    or a bookmark. The runs of one field result share one instance.
    """

    bookmark: str


class _BookmarkSpan(NamedTuple):
    """A link to a bookmark from a part of the text of a grouped run.

    A link to a bookmark does not split the text: its run is grouped like a run
    with no link. ``start`` is the position of the link text ``text`` in the
    text of the grouped run.
    """

    start: int
    text: str
    bookmark: str

    @property
    def end(self) -> int:
        return self.start + len(self.text)


_RunLink: TypeAlias = AnyUrl | Path | _BookmarkLink | None
"""The link of a run as it is read: a URL, a path, a bookmark, or none."""

_GroupedRunLink: TypeAlias = AnyUrl | Path | tuple[_BookmarkSpan, ...] | None
"""The link of a grouped run: a URL or a path for all of its text, or the links
to bookmarks from parts of its text."""

_GroupedRun: TypeAlias = tuple[str, Formatting | None, _GroupedRunLink]
"""A run of a paragraph after the runs are grouped by format."""


class _PendingTarget(NamedTuple):
    """A link to a bookmark that waits until all items of the document exist.

    ``span`` is the range of the link text in the text of ``item``. It is None
    when the whole text is the link.
    """

    item: TextItem
    bookmark: str
    span: tuple[int, int] | None


@dataclass
class _OpenField:
    """A complex field (``w:fldChar`` begin to end) that is still open.

    ``link`` is set when the result part starts and the instruction points at
    a bookmark. ``runs`` are the runs that get this link when the field ends.
    The instruction can be in many ``w:instrText`` pieces. They are joined once.
    """

    instruction_parts: list[str] = field(default_factory=list)
    in_result: bool = False
    link: _BookmarkLink | None = None
    runs: list[BaseOxmlElement] = field(default_factory=list)


_FIELD_ARGUMENT: Final = re.compile(r'"([^"]*)"|(\S+)')
"""An argument of a field instruction: a quoted string or a word."""

_HYPERLINK_SWITCHES_WITH_ARGUMENT: Final = frozenset({"\\l", "\\o", "\\t"})
"""The ``HYPERLINK`` field switches that take an argument."""

_IGNORED_BOOKMARKS: Final = frozenset({"_GoBack"})
"""Bookmarks that Word sets for itself, such as the last editing position."""


def _get_field_bookmark(instruction: str) -> str | None:
    r"""Return the bookmark that a field instruction points at.

    ``REF name``, ``PAGEREF name`` and ``HYPERLINK \l "name"`` point at a bookmark
    of the same document. All other fields give None, also ``NOTEREF`` (a note
    is not an item that a bookmark names) and a ``HYPERLINK`` with an address
    (its destination is outside the document).
    """
    arguments = [
        (bare or quoted, bare.startswith("\\"))
        for quoted, bare in _FIELD_ARGUMENT.findall(instruction)
    ]
    if not arguments:
        return None
    keyword = arguments[0][0].upper()
    if keyword in {"REF", "PAGEREF"}:
        name, is_switch = arguments[1] if len(arguments) > 1 else ("", True)
        return None if is_switch else name or None
    if keyword != "HYPERLINK":
        return None
    bookmark = ""
    rest = iter(arguments[1:])
    for value, is_switch in rest:
        if not is_switch:
            return None
        if value.lower() in _HYPERLINK_SWITCHES_WITH_ARGUMENT:
            argument, _ = next(rest, ("", False))
            if value.lower() == "\\l":
                bookmark = argument
    return bookmark or None


def _get_external_link(link: _RunLink | _GroupedRunLink) -> AnyUrl | Path | None:
    """Return the destination outside the document that a run links to, if any."""
    return None if isinstance(link, tuple) else link


def _with_run_text(run: _GroupedRun, text: str) -> _GroupedRun:
    """Return ``run`` with a part of its text, and its links to bookmarks moved.

    ``text`` is the text of the run without characters at its start or at its
    end. A link keeps the part of its text that stays. If the text changed in
    another way, the links stay as they are, and ``_find_link_text`` looks for
    their text when the item is made.
    """
    old_text, formatting, link = run
    if not isinstance(link, tuple):
        return (text, formatting, link)
    if old_text.endswith(text):
        offset = len(old_text) - len(text)
    elif old_text.startswith(text):
        offset = 0
    else:
        return (text, formatting, link)
    spans: list[_BookmarkSpan] = []
    for span in link:
        start = max(span.start, offset)
        end = min(span.end, offset + len(text))
        if not old_text.startswith(span.text, span.start):
            spans.append(span)
        elif start < end:
            spans.append(
                _BookmarkSpan(start - offset, old_text[start:end], span.bookmark)
            )
    return (text, formatting, tuple(spans) or None)


def _shift_links(link: _GroupedRunLink, shift: int) -> _GroupedRunLink:
    """Return ``link`` for a run that got ``shift`` characters before its text."""
    if not isinstance(link, tuple):
        return link
    return tuple(span._replace(start=span.start + shift) for span in link)


def _find_link_text(text: str, span: _BookmarkSpan, shift: int) -> int | None:
    """Return the position of the link text of ``span`` in the text of an item.

    The link text is expected at ``span.start + shift``. If it is not there, the
    text of the item changed after the runs were grouped. Then the position is
    known only if the link text occurs exactly once. None means not found.
    """
    start = span.start + shift
    if start >= 0 and text.startswith(span.text, start):
        return start
    if text.count(span.text) == 1:
        return text.find(span.text)
    return None


class MsWordDocumentBackend(DeclarativeDocumentBackend):
    """Backend for parsing Word documents (DOCX and DOC files).

    Both Transitional (ISO/IEC 29500-4) and Strict (ISO/IEC 29500-1) ``.docx``
    packages are supported. Strict packages use ``purl.oclc.org`` namespace URIs
    that ``python-docx`` does not recognise; they are normalised to their
    Transitional equivalents in memory before parsing. Transitional files are
    handed to ``python-docx`` unchanged.

    Legacy ``.doc`` files (binary Word 97-2004 format) are first converted to
    ``.docx`` via LibreOffice before parsing.

    Note:
        Images with a total area (width x height) less than or equal to
        `SPACER_IMAGE_AREA_THRESHOLD` (default: 25 px2) are treated as invisible
        layout spacers and discarded during parsing.
    """

    SPACER_IMAGE_AREA_THRESHOLD: Final[int] = 25
    """Images with an area (w*h) below this are dropped as layout artifacts."""

    _CODE_STYLE_NAMES: Final[frozenset[str]] = frozenset(
        {
            "source code",
            "code",
            "code block",
            "code listing",
            "html preformatted",
            "preformatted text",
            "preformatted",
            "verbatim",
        }
    )
    """Case-folded paragraph style names that mark a paragraph as code.

    Matched exactly, never by substring: ``"Unicode"`` or ``"Area Code"`` must
    not match, and caption styles like ``"Listing"`` are intentionally omitted.
    Mirrors pandoc's docx reader and LibreOffice/HTML equivalents.
    """

    _CODE_STYLE_IDS: Final[frozenset[str]] = frozenset(
        {
            "sourcecode",
            "source_code",
            "code",
            "codeblock",
            "codelisting",
            "htmlpreformatted",
            "preformattedtext",
            "preformatted",
            "verbatim",
        }
    )
    """Case-folded paragraph style IDs that mark a paragraph as code.

    Complements ``_CODE_STYLE_NAMES``; style IDs are the canonical XML
    ``w:styleId`` attribute values, distinct from the human-readable name.
    """

    _MAX_STYLE_INHERITANCE_DEPTH: Final[int] = 10
    """Defensive cap against malformed or cyclic ``base_style`` inheritance chains."""

    _MONOSPACE_FONTS: Final[frozenset[str]] = frozenset(
        {
            "consolas",
            "courier",
            "courier new",
            "lucida console",
            "menlo",
            "monaco",
            "dejavu sans mono",
            "andale mono",
            "liberation mono",
            "sf mono",
        }
    )
    """Case-folded font family names considered monospaced for code detection.

    Used by the font-fallback signal in ``_is_code_by_font``: a paragraph is a
    code candidate when nearly every character resolves to one of these families.
    """

    _MONOSPACE_CHAR_RATIO: Final[float] = 0.9
    """Minimum fraction of characters that must be monospaced for font-based code detection."""

    _CODE_INDICATIVE_CHARS: Final[frozenset[str]] = frozenset("{};=<>")
    """ASCII punctuation that distinguishes code from monospaced prose.

    Parentheses, brackets, and lone semicolons are excluded: phone numbers,
    citations, and legal clauses use them freely.
    """

    _CODE_CALL_PATTERN: Final[re.Pattern[str]] = re.compile(
        r"[A-Za-z_]\((?:\s*\)|[^)\d,._='\"]{0,200}[\d,._='\"][^)]{0,200}\))"
    )
    """Matches a function/method call whose arguments look code-like.

    Accepts an empty call (``set()``) or one whose arguments carry code-ish
    characters (``print(sys.argv)``). Plain ``word(word)`` shapes like
    ``party(ies)`` are intentionally excluded.

    The argument runs are bounded, and the first run stops at the first
    code-ish character, so the search stays linear in time on long paragraphs
    with many unclosed ``(``. Longer argument lists do not count as a call.
    """

    _CODE_DEF_PATTERN: Final[re.Pattern[str]] = re.compile(
        r"^[ \t]*(?:async\s+)?"
        r"(?:def|class|if|elif|while|for|with|except|finally|try"
        r"|catch|switch|function|func|fn|sub|proc)"
        r"\s+\S[^\n]*:[ \t]*$",
        re.MULTILINE,
    )
    """Matches a keyword-led block-header line in two forms.

    - Definition/call form: ``def fib(n):``, ``class Foo(Bar):``, ``for x in range(n):``
    - Bare-expression form: ``while True:``, ``if x == 0:``, ``with open(f) as fh:``

    Prose labels ending in ``:`` (e.g. ``"Note:"``) are excluded by the leading
    keyword anchor combined with requiring at least one non-space character after
    the keyword. Statement keywords that do not produce block headers (``return``,
    ``import``) are omitted to avoid false positives on prose.
    """

    @override
    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: BytesIO | Path,
        options: MsWordBackendOptions | None = None,
    ) -> None:
        if not _DOCX_AVAILABLE:
            raise ImportError(_INSTALL_HINT) from _DOCX_IMPORT_ERROR
        if options is None:
            options = MsWordBackendOptions()
        if in_doc.format in {InputFormat.DOC, InputFormat.RTF}:
            path_or_stream = convert_to_modern_format(
                path_or_stream, in_doc.format.value, "docx"
            )
        super().__init__(in_doc, path_or_stream, options)
        self._archive_limits = ArchiveLimits.from_options(options)
        self.XML_KEY = f"{_W_NS_CLARK}val"
        self.blip_xpath_expr = etree.XPath(".//a:blip", namespaces=_OOXML_NAMESPACES)
        self.vml_imagedata_xpath_expr = etree.XPath(
            ".//v:imagedata", namespaces=_OOXML_NAMESPACES
        )
        # self.initialise(path_or_stream)
        # Word file:
        self.path_or_stream: BytesIO | Path = path_or_stream
        self.valid: bool = False
        # Initialise the parents for the hierarchy
        self.max_levels: int = 10
        self.level_at_new_list: int | None = None
        self.level_start_ilevel: int = 0
        self.parents: dict[int, NodeItem | None] = {}
        self.numbered_headers: dict[int, int] = {}
        # Counter of the last numbered heading, per (numId, ilvl).
        self.heading_counters: dict[tuple[int, int], int] = {}
        self.equation_bookends: str = "<eq>{EQ}</eq>"
        # Track processed textbox elements to avoid duplication
        self.processed_textbox_elements: set[etree._Element] = set()
        self.docx_to_pdf_converter: Callable | None = None
        self.docx_to_pdf_converter_init = False
        self.display_drawingml_warning = True
        self._empty_docx_template: DocxDocument | None = None
        # ``basedOn`` chains keyed by style element. Each ``base_style`` hop is
        # an XPath lookup over the styles part in python-docx, and styles do
        # not change during conversion.
        self._style_chain_cache: dict[Any, tuple[CharacterStyle, ...]] = {}
        self._last_paragraph_content: (
            tuple[Any, list[tuple[str, Formatting | None, _RunLink]]] | None
        ) = None
        self._xml_comments: list[str] = []

        for i in range(-1, self.max_levels):
            self.parents[i] = None

        self.level = 0
        self.listIter = 0
        # Track list counters per numId and ilvl
        self.list_counters: dict[tuple[int, int], int] = {}
        # numIds already opened in this document. Word numbers continuously
        # per numId, so a numId that reappears is a resumed list, not a new one
        self.started_numids: set[int] = set()
        # Track the last numId to handle list continuation after interruptions
        self.last_numid: int | None = None
        # Track the last list group and its parent to reuse only in same context
        self.last_list_group: ListGroup | None = None
        self.last_list_group_numid: int | None = None
        self.last_list_group_parent: NodeItem | None = None
        # Context of the list before empty spacer paragraphs, restored when
        # the list resumes across spacers
        self._cached_list_state: _CachedListState | None = None
        # Empty paragraphs before a resumed list item, deleted at the end of
        # convert(); keyed by reference, as a later resume finds them again
        self._deferred_empty_paragraphs: dict[str, TextItem] = {}
        # Lists nested under an open list's item by left indentation, innermost
        # last, and the last list item's effective left indentation in twips
        self.nested_lists: list[_NestedList] = []
        self.last_list_left_indent: int = 0
        # Set starting content layer
        self.content_layer = ContentLayer.BODY

        self.history: dict[str, Any] = {
            "names": [None],
            "levels": [None],
            "numids": [None],
            "indents": [None],
        }

        # Track comment mappings: comment_id -> comment object
        self.comment_map: dict[str, Any] = {}
        # Track paragraph elements to their comment IDs
        self.paragraph_comment_map: dict[etree._Element, list[str]] = {}
        # Track text items created from each paragraph element
        self.paragraph_to_items: dict[etree._Element, list[RefItem]] = {}
        # Links inside the document. A bookmark belongs to a paragraph, and the
        # item made for that paragraph is filled in while the document is walked.
        self._bookmark_paragraphs: dict[str, etree._Element] = {}
        self._bookmarked_paragraph_items: dict[etree._Element, NodeItem | None] = {}
        self._table_items: dict[etree._Element, TableItem] = {}
        # Runs in the result of a field that points at a bookmark
        self._field_links: dict[etree._Element, _BookmarkLink] = {}
        # A link can precede its bookmark, so links are resolved at the end
        self._pending_targets: list[_PendingTarget] = []
        # True when the previous sibling item is a code block; lets indented,
        # punctuation-free continuation lines stay in the block.
        self._prev_sibling_is_code: bool = False
        # Forces the next code paragraph to start a fresh block; set at
        # boundaries that add no item of their own (1x1 tables, headers).
        self._force_new_code_block: bool = False
        # Blank code paragraphs are buffered so a block never ends in them.
        self._pending_code_blank_lines: int = 0
        # The document default style's font is not evidence of code.
        self._default_paragraph_style: BaseStyle | None = None
        # Whether any part uses w:vanish; most documents do not, and then the
        # per-run hidden checks are skipped.
        self._uses_hidden_text = False
        # The layer around a hidden paragraph while it is added. List groups
        # stay on it, so a hidden item does not hide the shown items with it.
        self._layer_around_hidden: ContentLayer | None = None

        self.docx_obj = self.load_msword_file(
            path_or_stream=self.path_or_stream,
            document_hash=self.document_hash,
            limits=self._archive_limits,
        )
        if self.docx_obj:
            self._xml_comments = _remove_xml_comment_nodes(self.docx_obj)
            self.valid = True
            self.current_part = self.docx_obj.part
            _normalize_list_style_types(self.docx_obj)
            self._uses_hidden_text = any(
                part.element.xpath(".//w:vanish")
                if isinstance(part, XmlPart)
                # python-docx loads footnotes and endnotes as plain parts.
                else part.content_type.endswith("+xml") and b"vanish" in part.blob
                for part in self.docx_obj.part.package.iter_parts()
            )
            self._default_paragraph_style = self.docx_obj.styles.default(
                WD_STYLE_TYPE.PARAGRAPH
            )
            # paragraph.style and run.style go through get_style(), which scans
            # the whole styles part on every call; styles do not change during
            # conversion, so memoize it on the loaded part.
            self.current_part.get_style = functools.cache(  # type: ignore[method-assign]
                self.current_part.get_style
            )
            # Build comment mappings after loading document
            self._extract_comment_ranges()

    @override
    def is_valid(self) -> bool:
        return self.valid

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
        return {InputFormat.DOCX, InputFormat.DOC, InputFormat.RTF}

    @override
    def convert(self) -> DoclingDocument:
        """Parses the DOCX into a structured document model.

        Returns:
            The parsed document.
        """

        origin = DocumentOrigin(
            filename=self.file.name or "file",
            mimetype=FormatToMimeType[self.input_format][0],
            binary_hash=self.document_hash,
        )

        doc = DoclingDocument(name=self.file.stem or "file", origin=origin)
        if self.is_valid():
            assert self.docx_obj is not None
            # Reset mappings for a fresh conversion pass
            self.paragraph_comment_map.clear()
            self.paragraph_to_items.clear()
            self._deferred_empty_paragraphs.clear()
            self._scan_internal_links(self.docx_obj)
            doc, _ = self._walk_linear(self.docx_obj.element.body, doc)
            self._add_header_footer(self.docx_obj, doc)
            # Add comments and link them to annotated paragraphs
            self._add_comments(self.docx_obj, doc)
            for text in self._xml_comments:
                doc.add_text(
                    label=DocItemLabel.TEXT,
                    text=text,
                    content_layer=ContentLayer.NOTES,
                )
            # Add footnotes and endnotes (their body text lives in a separate part;
            # the in-body reference is otherwise silently empty, see docstring below)
            self._add_footnotes_and_endnotes(self.docx_obj, doc)
            # Before the deletion below, which keeps the references in the
            # document valid.
            self._resolve_internal_links(doc)
            self._delete_deferred_empty_paragraphs(doc)

            return doc
        else:
            raise RuntimeError(
                f"Cannot convert doc with {self.document_hash} because the backend failed to init."
            )

    @staticmethod
    def load_msword_file(
        path_or_stream: BytesIO | Path,
        document_hash: str,
        limits: ArchiveLimits = _DEFAULT_ARCHIVE_LIMITS,
    ) -> DocxDocument:
        """Load a .docx package with python-docx.

        The package is checked against the decompressed size ``limits`` before
        any member is read. Strict OOXML packages and packages with
        fragment-only relationship targets are rewritten in memory first.

        Raises:
            ArchiveLimitError: If the package exceeds the ``limits``.
            SecurityError: If a rewritten package has an unsafe member name.
            DocumentLoadError: If python-docx cannot load the package.
        """
        try:
            if isinstance(path_or_stream, Path):
                with zipfile.ZipFile(path_or_stream) as archive:
                    check_archive_limits(archive, limits)
                    is_strict = _is_strict_ooxml(archive)
                    has_fragment_rels = not is_strict and _has_fragment_only_rels(
                        archive, limits
                    )
                    if is_strict:
                        return Document(_normalize_strict_ooxml(archive, limits))
                    if has_fragment_rels:
                        return Document(_sanitize_docx(archive, limits))
                    if _has_alt_main_part(archive, limits):
                        return Document(_normalize_alt_main_part(archive, limits))
                return Document(str(path_or_stream))
            elif isinstance(path_or_stream, BytesIO):
                with zipfile.ZipFile(path_or_stream) as archive:
                    check_archive_limits(archive, limits)
                    is_strict = _is_strict_ooxml(archive)
                    has_fragment_rels = not is_strict and _has_fragment_only_rels(
                        archive, limits
                    )
                    if is_strict:
                        return Document(_normalize_strict_ooxml(archive, limits))
                    if has_fragment_rels:
                        return Document(_sanitize_docx(archive, limits))
                    if _has_alt_main_part(archive, limits):
                        return Document(_normalize_alt_main_part(archive, limits))
                path_or_stream.seek(0)
                return Document(path_or_stream)
            else:
                return None
        except (SecurityError, DocumentLoadError):
            raise
        except Exception as e:
            raise DocumentLoadError(
                f"MsWordDocumentBackend could not load document with hash {document_hash}"
            ) from e

    def _update_history(
        self,
        name: str,
        level: int | None,
        numid: int | None,
        ilevel: int | None,
    ):
        self.history["names"].append(name)
        self.history["levels"].append(level)

        self.history["numids"].append(numid)
        self.history["indents"].append(ilevel)

    def _prev_name(self) -> str | None:
        return self.history["names"][-1]

    def _prev_level(self) -> int | None:
        return self.history["levels"][-1]

    def _prev_numid(self) -> int | None:
        return self.history["numids"][-1]

    def _prev_indent(self) -> int | None:
        return self.history["indents"][-1]

    def _get_level(self) -> int:
        """Return the first None index."""
        for k, v in self.parents.items():
            if k >= 0 and v is None:
                return k
        return 0

    @staticmethod
    def _sub_list_parent(
        doc: DoclingDocument, parent: NodeItem | None
    ) -> NodeItem | None:
        """Return the node that a new list group goes under.

        A sub-list belongs to the list item above it. So when ``parent`` is a
        list group whose last child is a list item, the new group goes under
        that item, as in the HTML, Markdown, PowerPoint and OpenDocument
        backends. A list group directly inside a list group is not valid.

        Args:
            doc: The DoclingDocument being constructed.
            parent: The enclosing node of the new list group.

        Returns:
            The node to add the new list group to.
        """
        if isinstance(parent, ListGroup) and parent.children:
            last_child = parent.children[-1].resolve(doc)
            if isinstance(last_child, ListItem):
                return last_child
        return parent

    def _can_reuse_list_group(self, numid: int, parent: NodeItem | None) -> bool:
        """Check if we can reuse the cached list group.

        Returns True only if we're continuing the same numId in the same parent context.
        """
        return (
            self.last_numid == numid
            and self.last_list_group is not None
            and self.last_list_group_numid == numid
            and self.last_list_group_parent == parent
        )

    def _get_or_create_list_group(
        self,
        doc: DoclingDocument,
        numid: int,
        parent: NodeItem | None,
        elem_ref: list[RefItem],
    ) -> ListGroup:
        """Get existing list group if reusable, otherwise create a new one.

        Args:
            doc: The DoclingDocument being constructed.
            numid: The numbering ID for this list.
            parent: The parent node for the list group.
            elem_ref: List to append new group reference to (if created).

        Returns:
            The list group to use (either reused or newly created).
        """
        if self._can_reuse_list_group(numid, parent):
            # Reuse only if nothing but empty paragraphs (added when the list was
            # closed) follows the cached group in its parent. Otherwise the new
            # items would be placed before the intervening content, e.g. a table.
            container = parent if parent is not None else doc.body
            trailing_empty: list[TextItem] = []
            for ref in reversed(container.children):
                item = ref.resolve(doc)
                if isinstance(item, TextItem) and not item.text.strip():
                    trailing_empty.append(item)
                    continue
                if item.self_ref == self.last_list_group.self_ref:
                    for empty in trailing_empty:
                        self._deferred_empty_paragraphs[empty.self_ref] = empty
                    return self.last_list_group
                break

        list_gr = doc.add_list_group(
            name="list",
            parent=parent,
            content_layer=self._layer_around_hidden or self.content_layer,
        )
        elem_ref.append(list_gr.get_ref())

        # Update cache for potential future reuse
        self.last_list_group = list_gr
        self.last_list_group_numid = numid
        self.last_list_group_parent = parent

        return list_gr

    def _delete_deferred_empty_paragraphs(self, doc: DoclingDocument) -> None:
        """Delete the empty paragraphs before resumed list items.

        This runs last: deleting invalidates the item references that table
        cells and comments collect while the document is walked.
        """
        try:
            doc.delete_items(node_items=list(self._deferred_empty_paragraphs.values()))
        except ValueError as err:
            # delete_items raises ValueError when it cannot find an item in the
            # document tree; keep the paragraphs rather than fail the conversion
            _log.warning(f"Kept the empty paragraphs before resumed list items: {err}")

    def _close_list_before_table(self) -> None:
        """Close a list that is still open when a table starts.

        Without this, a table that directly follows a list item is added as a
        child of the ``ListGroup`` (next to its list items), and the Markdown
        export glues the table onto the last list item.
        """
        if self._prev_numid() is None:
            return
        self.last_numid = (
            self.nested_lists[0].outer_numid
            if self.nested_lists and self.level_at_new_list is not None
            else self._prev_numid()
        )
        self.nested_lists = []
        # A table breaks list continuity, like substantive body text.
        self._clear_list_group_cache()
        if self.level_at_new_list:
            for key in range(len(self.parents)):
                if key >= self.level_at_new_list:
                    self.parents[key] = None
            self.level = self.level_at_new_list - 1
            self.level_at_new_list = None
        else:
            for key in range(len(self.parents)):
                self.parents[key] = None
            self.level = 0
        self._update_history("Table", None, None, None)

    def _clear_list_group_cache(self) -> None:
        """Clear the cached list group to prevent reuse across contexts."""
        self.last_list_group = None
        self.last_list_group_numid = None
        self.last_list_group_parent = None
        self._cached_list_state = None

    def _end_list_on_body_text(self, text: str) -> None:
        """Drop the cached list group once body text follows a list.

        A blank spacer paragraph between a list item and this text closes the
        list but keeps the group cached, so a later item would re-open a group
        that now sits *before* this paragraph and the text would be rendered
        after the whole list.
        """
        if text:
            self._clear_list_group_cache()

    @contextmanager
    def _isolated_list_context(self):
        """Preserve list state during table cell processing.

        This context manager saves the list-related state (history, level_at_new_list,
        and parents) before entering a table cell, and restores it after processing.
        This ensures that lists in different table cells are treated independently,
        even when they share the same numId.
        """
        saved_history = {
            "names": self.history["names"].copy(),
            "levels": self.history["levels"].copy(),
            "numids": self.history["numids"].copy(),
            "indents": self.history["indents"].copy(),
        }
        saved_level_at_new_list = self.level_at_new_list
        saved_level_start_ilevel = self.level_start_ilevel
        saved_nested_lists = self.nested_lists.copy()
        saved_last_list_left_indent = self.last_list_left_indent
        saved_parents = self.parents.copy()
        # Save and clear list group cache to prevent reuse across table cells
        saved_last_list_group = self.last_list_group
        saved_last_list_group_numid = self.last_list_group_numid
        saved_last_list_group_parent = self.last_list_group_parent
        saved_cached_list_state = (
            self._cached_list_state.clone()
            if self._cached_list_state is not None
            else None
        )
        self._clear_list_group_cache()

        try:
            yield
        finally:
            self.history = saved_history
            self.level_at_new_list = saved_level_at_new_list
            self.level_start_ilevel = saved_level_start_ilevel
            self.nested_lists = saved_nested_lists
            self.last_list_left_indent = saved_last_list_left_indent
            self.parents = saved_parents
            self.last_list_group = saved_last_list_group
            self.last_list_group_numid = saved_last_list_group_numid
            self.last_list_group_parent = saved_last_list_group_parent
            self._cached_list_state = saved_cached_list_state

    def _walk_linear(
        self,
        body: BaseOxmlElement,
        doc: DoclingDocument,
        # parent:
    ) -> tuple[DoclingDocument, list[RefItem]]:
        added_elements = []
        for element in body:
            tag_name = etree.QName(element).localname
            # A body-level mc:AlternateContent holds the same blocks twice, in a modern (Choice) and
            # a legacy (Fallback) form. Walk one branch only, and do it before the image and
            # text-box detection below: those run over descendants, so on this element they would
            # read both branches, and again on the chosen branch's own children.
            if tag_name == "AlternateContent":
                added_elements.extend(
                    self._walk_optional_container(
                        self._select_alternate_content_branch(element), doc
                    )
                )
                continue
            # Check for Inline Images (blip elements)
            _raw_drawing_blip = self.blip_xpath_expr(element)
            _raw_drawingml_els = element.findall(
                ".//w:drawing", namespaces=_OOXML_NAMESPACES
            )
            _raw_vml_images = self.vml_imagedata_xpath_expr(element)

            # Filter out images inside textboxes to prevent double-extraction
            # (they will be properly extracted by _handle_textbox_content instead)
            def _in_textbox(elem):
                return any(
                    etree.QName(anc).localname in ["txbxContent", "textbox"]
                    for anc in elem.iterancestors()
                )

            drawing_blip = [x for x in _raw_drawing_blip if not _in_textbox(x)]
            drawingml_els = [x for x in _raw_drawingml_els if not _in_textbox(x)]
            vml_images = [x for x in _raw_vml_images if not _in_textbox(x)]

            # Check for textbox content - check multiple textbox formats.
            # Skip container elements (tbl, sdt) that recursively walk their
            # children, as descendant XPaths would otherwise extract textboxes
            # before the table or SDT is processed and duplicate them later.
            if (
                tag_name not in {"tbl", "sdt"}
                and element not in self.processed_textbox_elements
            ):
                # Modern Word textboxes
                raw_textbox_elements = _TEXTBOX_XPATH(element)

                # No modern textboxes found, check for alternate/legacy textbox formats
                if not raw_textbox_elements:
                    # Additional checks for textboxes in DrawingML and VML formats
                    raw_textbox_elements = _ALT_TEXTBOX_XPATH(element)

                    # Check for shape text that's not in a standard textbox
                    if not raw_textbox_elements:
                        shape_text_elements = [
                            el
                            for el in _SHAPE_TEXT_XPATH(element)
                            if el not in self.processed_textbox_elements
                        ]
                        if shape_text_elements:
                            self.processed_textbox_elements.add(element)
                            for st_element in shape_text_elements:
                                self.processed_textbox_elements.add(st_element)
                            # Create custom text elements from shape text
                            text_content = " ".join(
                                [t.text for t in shape_text_elements if t.text]
                            )
                            if text_content.strip():
                                _log.debug(f"Found shape text: {text_content[:50]}...")
                                # Create a paragraph-like element to process with standard handler
                                level = self._get_level()
                                shape_group = doc.add_group(
                                    label=GroupLabel.SECTION,
                                    parent=self.parents[level - 1],
                                    name="shape-text",
                                    content_layer=self.content_layer,
                                )
                                added_elements.append(shape_group.get_ref())
                                doc.add_text(
                                    label=DocItemLabel.TEXT,
                                    parent=shape_group,
                                    text=text_content,
                                    content_layer=self.content_layer,
                                )

                textbox_elements = [
                    el
                    for el in raw_textbox_elements
                    if el not in self.processed_textbox_elements
                ]
                if textbox_elements:
                    # Mark the parent element as processed
                    self.processed_textbox_elements.add(element)
                    # Also mark all found textbox elements and their paragraphs as processed
                    for tb_element in textbox_elements:
                        self.processed_textbox_elements.add(tb_element)
                        for desc_p in tb_element.findall(
                            ".//w:p", namespaces=_OOXML_NAMESPACES
                        ):
                            self.processed_textbox_elements.add(desc_p)

                    _log.debug(
                        f"Found textbox content with {len(textbox_elements)} elements"
                    )
                    tbc = self._handle_textbox_content(textbox_elements, doc)
                    added_elements.extend(tbc)

            # Check for Tables
            if tag_name == "tbl":
                try:
                    t = self._handle_tables(element, doc)
                    added_elements.extend(t)
                except Exception:
                    _log.debug("could not parse a table, broken docx table")
            # Check for the sdt containers, like table of contents.
            # This must come before the image branches: they are computed with
            # descendant XPaths, so a control holding a picture anywhere inside
            # would match there and its paragraphs would never be walked.
            elif tag_name == "sdt":
                sdt_content = element.find(
                    "./w:sdtContent", namespaces=_OOXML_NAMESPACES
                )
                # Recursively walk the SDT content to catch textboxes, tables, and nested structures
                added_elements.extend(self._walk_optional_container(sdt_content, doc))
            # Check for Image
            elif drawing_blip:
                pics = self._handle_pictures(drawing_blip, doc)
                added_elements.extend(pics)
                # Check for Text after the Image
                if tag_name == "p" and self._has_paragraph_text(element):
                    te1 = self._handle_text_elements(element, doc)
                    added_elements.extend(te1)
            # Check for VML images (legacy format, e.g., embedded Visio drawings)
            elif vml_images:
                vml_pics = self._handle_vml_pictures(vml_images, doc)
                added_elements.extend(vml_pics)
                # Check for Text after the VML Image
                if tag_name == "p" and self._has_paragraph_text(element):
                    te2 = self._handle_text_elements(element, doc)
                    added_elements.extend(te2)
            # Check for DrawingML elements
            elif drawingml_els:
                # Native charts (graphicFrames referencing word/charts/chartN.xml)
                # are parsed into classified pictures carrying their reconstructed
                # data, without LibreOffice. Any remaining DrawingML (shapes,
                # SmartArt, ...) still needs LibreOffice to be rasterized.
                chart_els: list[Any] = []
                other_els: list[Any] = []
                for el in drawingml_els:
                    (chart_els if self._is_chart_drawing(el) else other_els).append(el)

                for chart_el in chart_els:
                    chart_ref = self._handle_chart(doc=doc, chart_el=chart_el)
                    if chart_ref is not None:
                        added_elements.append(chart_ref)

                if other_els:
                    if (
                        self.docx_to_pdf_converter is None
                        and self.docx_to_pdf_converter_init is False
                    ):
                        self.docx_to_pdf_converter = get_docx_to_pdf_converter()
                        self.docx_to_pdf_converter_init = True

                    if self.docx_to_pdf_converter is None:
                        if self.display_drawingml_warning:
                            _log.warning(
                                "Found DrawingML elements in document, but no DOCX to PDF converters. "
                                "If you want these exported, make sure you have "
                                "LibreOffice binary in PATH or specify its path with DOCLING_LIBREOFFICE_CMD."
                            )
                            self.display_drawingml_warning = False
                    else:
                        self._handle_drawingml(doc=doc, drawingml_els=other_els)

                # Always process text in paragraph
                if tag_name == "p" and self._has_paragraph_text(element):
                    te = self._handle_text_elements(element, doc, skip_empty_text=True)
                    added_elements.extend(te)
            # Check for Text
            elif tag_name == "p":
                # "tcPr", "sectPr"
                te = self._handle_text_elements(element, doc)
                added_elements.extend(te)
            else:
                _log.debug(f"Ignoring element in DOCX with tag: {tag_name}")

        return doc, added_elements

    @staticmethod
    def _has_paragraph_text(element: BaseOxmlElement) -> bool:
        """Include symbols and native equations when checking for paragraph text."""
        if element.find(".//w:t", namespaces=_OOXML_NAMESPACES) is not None:
            return True
        # A text box has its own paragraphs, which are walked separately.
        return any(
            next(node.iterancestors(qn("w:p")), None) is element
            for node in element.iter(qn("w:sym"), f"{OMML_NS}oMath")
        )

    def _walk_optional_container(
        self, container: BaseOxmlElement | None, doc: DoclingDocument
    ) -> list[RefItem]:
        """Walk the children of ``container`` and return the added refs.

        A missing container (``None``) adds nothing.
        """
        if container is None:
            return []
        _, refs = self._walk_linear(container, doc)
        return refs

    @staticmethod
    def _select_alternate_content_branch(
        element: BaseOxmlElement,
    ) -> BaseOxmlElement | None:
        """Pick the branch of an ``mc:AlternateContent`` to read.

        Take the first ``mc:Choice`` whose ``Requires`` prefixes all map to
        namespaces this backend understands. If none does, take ``mc:Fallback``.

        "Understands" means the namespaces in ``_OOXML_NAMESPACES``, so a Choice that requires
        another one, such as ``wpg`` or ``w15``, yields to the Fallback.
        """
        supported = set(_OOXML_NAMESPACES.values())
        for choice in element.findall("mc:Choice", namespaces=_OOXML_NAMESPACES):
            prefixes = (choice.get("Requires") or "").split()
            if all(choice.nsmap.get(prefix) in supported for prefix in prefixes):
                return choice
        return element.find("mc:Fallback", namespaces=_OOXML_NAMESPACES)

    def _is_invisible_spacer(self, pil_image: Image.Image | None) -> bool:
        """Check if an image is an invisible layout spacer rather than a meaningful graphic."""
        if pil_image is None:
            return False

        # Filter tiny spacer images
        if pil_image.width * pil_image.height <= self.SPACER_IMAGE_AREA_THRESHOLD:
            return True

        try:
            extrema = pil_image.getextrema()
            if extrema is not None:
                if pil_image.mode in ("RGBA", "LA"):
                    # extrema[-1] is the Alpha channel. If max alpha is 0, it is 100% invisible.
                    if extrema[-1][1] == 0:
                        return True
                elif pil_image.mode == "RGB":
                    # If all channels are exactly 255, it is a pure white spacing box.
                    if extrema == ((255, 255), (255, 255), (255, 255)):
                        return True
        except Exception:
            pass  # pragma: no cover

        return False

    def _str_to_int(self, s: str | None, default: int | None = 0) -> int | None:
        if s is None:
            return None
        try:
            return int(s)
        except ValueError:
            return default

    def _split_text_and_number(self, input_string: str) -> list[str]:
        match = re.match(r"(\D+)(\d+)$|^(\d+)(\D+)", input_string)
        if match:
            parts = list(filter(None, match.groups()))
            return parts
        else:
            return [input_string]

    def _get_numId_and_ilvl(
        self, paragraph: Paragraph
    ) -> tuple[int | None, int | None]:
        # w:numPr is only valid as a child of the paragraph's own w:pPr, so read
        # it from there. A descendant search also reaches the paragraphs nested
        # inside an anchored textbox and would take their numbering as this
        # paragraph's own.
        numPr = paragraph._element.find(
            "w:pPr/w:numPr", namespaces=paragraph._element.nsmap
        )
        if numPr is not None:
            # Get the numId element and extract the value
            numId_elem = numPr.find("w:numId", namespaces=paragraph._element.nsmap)
            ilvl_elem = numPr.find("w:ilvl", namespaces=paragraph._element.nsmap)
            numId = numId_elem.get(self.XML_KEY) if numId_elem is not None else None
            ilvl = ilvl_elem.get(self.XML_KEY) if ilvl_elem is not None else None

            return self._str_to_int(numId, None), self._str_to_int(ilvl, None)

        # If not found directly in paragraph, check if the style defines numbering.
        # A resolved ilvl without a numId is not usable: every consumer of this
        # pair keys off numId, so fall through to (None, None) in that case. A
        # numId without an ilvl is kept -- _is_numbered_heading treats a missing
        # level as 0, matching Word.
        if paragraph.style is not None:
            numId, ilvl = self._style_numbering(paragraph.style)
            if numId is not None:
                return self._str_to_int(numId, None), self._str_to_int(ilvl, None)

        return None, None  # If the paragraph is not part of a list

    def _style_numbering(
        self, style: ParagraphStyle | None
    ) -> tuple[str | None, str | None]:
        """Resolve a style's (numId, ilvl), following the ``basedOn`` chain.

        Word inherits numbering through the style hierarchy, and numId and
        ilvl inherit independently: a heading style may override the level
        (ilvl) while taking the numId from the style it is based on. Word's
        stock ``heading 2`` does exactly this -- it carries only ``ilvl`` and
        inherits ``numId`` from ``heading 1``. Reading a single style element
        misses that inherited numId, leaving the heading unnumbered while its
        siblings at other levels are numbered.
        """
        numId: str | None = None
        ilvl: str | None = None
        for chain_style in self._get_style_chain(style):
            style_numPr = chain_style.element.find(f".//{_W_NS_CLARK}numPr")
            if style_numPr is not None:
                if numId is None:
                    numId_elem = style_numPr.find(f"{_W_NS_CLARK}numId")
                    if numId_elem is not None:
                        numId = numId_elem.get(self.XML_KEY)
                if ilvl is None:
                    ilvl_elem = style_numPr.find(f"{_W_NS_CLARK}ilvl")
                    if ilvl_elem is not None:
                        ilvl = ilvl_elem.get(self.XML_KEY)
            if numId is not None and ilvl is not None:
                break

        # If numId is found but ilvl is not specified, default to level 0
        if numId is not None and ilvl is None:
            ilvl = "0"
        return numId, ilvl

    def _get_level_element(self, numid: int, ilvl: int) -> BaseOxmlElement | None:
        """Find a numbering level, following level overrides and linked styles."""
        level = self._get_numbering_level(numid, ilvl)
        return level.lvl if level is not None else None

    def _get_numbering_level(self, numid: int, ilvl: int) -> _NumberingLevel | None:
        """Find a level of a numbering instance, following linked numbering styles.

        The ``w:lvlOverride`` of the instance for the level can contain a
        ``w:lvl`` and a ``w:startOverride`` (ECMA-376 Part 1, 17.9.9). Its
        ``w:lvl`` replaces the level of the abstract numbering definition. Its
        ``w:startOverride`` is returned with the level.
        """
        try:
            numbering_part = None
            styles_part = None
            for part in self.docx_obj.part.package.parts:
                if "numbering" in part.partname:
                    numbering_part = part
                elif part.partname.endswith("/word/styles.xml"):
                    styles_part = part

            if numbering_part is None:
                return None

            numbering_root = numbering_part.element
            namespaces = _OOXML_NAMESPACES
            num_element = numbering_root.find(
                f".//w:num[@w:numId='{numid}']", namespaces=namespaces
            )
            if num_element is None:
                return None

            start_override = None
            level_override = num_element.find(
                f"w:lvlOverride[@w:ilvl='{ilvl}']", namespaces=namespaces
            )
            if level_override is not None:
                start_override = level_override.find(
                    "w:startOverride", namespaces=namespaces
                )
                override_level = level_override.find("w:lvl", namespaces=namespaces)
                if override_level is not None:
                    return _NumberingLevel(override_level, start_override)

            visited_abstract_ids: set[str] = set()
            for _ in range(self._MAX_STYLE_INHERITANCE_DEPTH):
                abstract_id_elem = num_element.find(
                    "w:abstractNumId", namespaces=namespaces
                )
                if abstract_id_elem is None:
                    return None

                abstract_id = abstract_id_elem.get(self.XML_KEY)
                if abstract_id is None or abstract_id in visited_abstract_ids:
                    return None
                visited_abstract_ids.add(abstract_id)

                abstract_element = numbering_root.find(
                    f".//w:abstractNum[@w:abstractNumId='{abstract_id}']",
                    namespaces=namespaces,
                )
                if abstract_element is None:
                    return None

                level_element = abstract_element.find(
                    f"w:lvl[@w:ilvl='{ilvl}']", namespaces=namespaces
                )
                if level_element is not None:
                    return _NumberingLevel(level_element, start_override)

                style_link = abstract_element.find(
                    "w:numStyleLink", namespaces=namespaces
                )
                if style_link is None or styles_part is None:
                    return None

                style_id = style_link.get(self.XML_KEY)
                if not style_id:
                    return None

                style_element = styles_part.element.find(
                    f".//w:style[@w:styleId='{style_id}']",
                    namespaces=namespaces,
                )
                if style_element is None:
                    return None

                style_num_id = style_element.find(
                    "w:pPr/w:numPr/w:numId", namespaces=namespaces
                )
                if style_num_id is None:
                    return None

                linked_num_id = style_num_id.get(self.XML_KEY)
                if not linked_num_id:
                    return None

                num_element = numbering_root.find(
                    f".//w:num[@w:numId='{linked_num_id}']",
                    namespaces=namespaces,
                )
                if num_element is None:
                    return None

            return None
        except Exception as e:
            _log.debug(f"Error finding level element: {e}")
            return None

    def _get_level_num_fmt(self, numid: int, ilvl: int) -> str | None:
        """Return the OOXML ``w:numFmt`` value for a numbering level, if present."""
        lvl_element = self._get_level_element(numid, ilvl)
        if lvl_element is None:
            return None
        namespaces = _OOXML_NAMESPACES
        num_fmt_element = lvl_element.find(".//w:numFmt", namespaces=namespaces)
        if num_fmt_element is None:
            return None
        return num_fmt_element.get(self.XML_KEY)

    @classmethod
    def _iter_style_chain(cls, style: BaseStyle | None) -> Iterator[CharacterStyle]:
        """Yield ``style`` and its ``basedOn`` ancestors.

        Stops at a style type without ``base_style`` (e.g. a numbering style
        reached through a malformed chain) and at ``_MAX_STYLE_INHERITANCE_DEPTH``
        to guard against cycles.
        """
        depth = 0
        while (
            isinstance(style, CharacterStyle)
            and depth < cls._MAX_STYLE_INHERITANCE_DEPTH
        ):
            yield style
            style = style.base_style
            depth += 1

    def _get_style_chain(self, style: BaseStyle | None) -> tuple[CharacterStyle, ...]:
        """Return ``tuple(_iter_style_chain(style))``, memoized per style."""
        if style is None:
            return ()
        key = style.element
        chain = self._style_chain_cache.get(key)
        if chain is None:
            chain = tuple(self._iter_style_chain(style))
            self._style_chain_cache[key] = chain
        return chain

    def _get_list_left_indent(self, paragraph: Paragraph, numid: int, ilvl: int) -> int:
        """Return a list paragraph's effective left indentation in twips.

        Word takes ``w:ind`` from the paragraph itself, else from its numbering
        level, else from its style's ``basedOn`` chain. ``w:start`` is the
        direction-neutral name of ``w:left``. No value at all means 0.
        """

        def _left(element: BaseOxmlElement | None) -> int | None:
            if element is None:
                return None
            ind = element.find(f"{_W_NS_CLARK}pPr/{_W_NS_CLARK}ind")
            if ind is None:
                return None
            for attr in ("left", "start"):
                value = self._str_to_int(ind.get(f"{_W_NS_CLARK}{attr}"), None)
                if value is not None:
                    return value
            return None

        left = _left(paragraph._p)
        if left is None:
            left = _left(self._get_level_element(numid, ilvl))
        if left is None:
            for style in self._get_style_chain(paragraph.style):
                left = _left(style.element)
                if left is not None:
                    break
        return left or 0

    def _get_start_value(self, numid: int, ilvl: int) -> int:
        """Read the start value of a numbering level.

        The ``w:startOverride`` of the numbering instance has priority over the
        ``w:start`` of the level (ECMA-376 Part 1, 17.9.27). An override without
        an integer value from 0 to ``_MAX_START_OVERRIDE`` is ignored, and the
        ``w:start`` of the level applies.
        """
        level = self._get_numbering_level(numid, ilvl)
        if level is not None:
            if level.start_override is not None:
                start = self._str_to_int(
                    level.start_override.get(self.XML_KEY), default=None
                )
                if start is not None and 0 <= start <= _MAX_START_OVERRIDE:
                    return start
            namespaces = _OOXML_NAMESPACES
            start_element = level.lvl.find(".//w:start", namespaces=namespaces)
            if start_element is not None:
                val = start_element.get(self.XML_KEY)
                if val is not None:
                    return int(val)
        return 1

    def _get_list_counter(self, numid: int, ilvl: int) -> int:
        """Get and increment the counter for a specific numId and ilvl combination."""
        key = (numid, ilvl)
        if key not in self.list_counters:
            start = self._get_start_value(numid, ilvl)
            self.list_counters[key] = start - 1
        self.list_counters[key] += 1
        # Reset sub-level counters since parent level advanced
        for k in [k for k in self.list_counters if k[0] == numid and k[1] > ilvl]:
            self.list_counters[k] = 0
        return self.list_counters[key]

    def _reset_list_counters_for_new_sequence(self, numid: int):
        """Reset counters when starting a new numbering sequence."""
        # Reset all counters for this numid
        keys_to_reset = [key for key in self.list_counters.keys() if key[0] == numid]
        for key in keys_to_reset:
            self.list_counters[key] = 0

    def _build_enum_marker(self, numid: int, ilvl: int) -> str:
        """Build enumeration marker from the lvlText template (e.g. 'Proposal %1:').

        Uses ``lvlText`` when it contains a text prefix/suffix beyond simple
        placeholders and separators. The same path is also taken when the
        level's ``w:numFmt`` is letter/roman/decimalZero even if ``lvlText``
        only has placeholders plus punctuation (e.g. ``%2)`` → ``a)``): without
        that guard those non-decimal levels used to fall through to the
        hierarchical decimal form (``1.a.``). Plain decimal markers still use
        the default ``1.2.3.`` fallback.
        """
        lvl_element = self._get_level_element(numid, ilvl)
        namespaces = _OOXML_NAMESPACES
        lvl_text = None
        num_fmt = None
        if lvl_element is not None:
            lt = lvl_element.find(".//w:lvlText", namespaces=namespaces)
            if lt is not None:
                lvl_text = lt.get(self.XML_KEY)
            nf = lvl_element.find(".//w:numFmt", namespaces=namespaces)
            if nf is not None:
                num_fmt = nf.get(self.XML_KEY)

        # Use lvlText as template when it contains %N placeholders alongside
        # non-trivial text (e.g. "Proposal %1:", "Table %1"), or when numFmt
        # is not plain decimal so the suffix in "%1)" / "(%1)" must be kept.
        # Skip when lvlText is a bare bullet symbol like "o" or "•".
        if lvl_text and re.search(r"%\d+", lvl_text):
            stripped = re.sub(r"%\d+", "", lvl_text)
            stripped = stripped.strip(" .)(:[]")
            if stripped or num_fmt in _NON_DECIMAL_NUMBERING_FORMATS:
                # Resolve each placeholder level's numFmt once. The current
                # level already has ``num_fmt``; other %N levels would otherwise
                # re-traverse numbering.xml inside re.sub via _get_level_num_fmt.
                fmt_by_lvl: dict[int, str | None] = {}
                for match in re.finditer(r"%(\d+)", lvl_text):
                    lvl_idx = int(match.group(1)) - 1
                    if lvl_idx in fmt_by_lvl:
                        continue
                    if lvl_idx == ilvl:
                        fmt_by_lvl[lvl_idx] = num_fmt
                    else:
                        fmt_by_lvl[lvl_idx] = self._get_level_num_fmt(numid, lvl_idx)

                def _replace(match, _fmts=fmt_by_lvl):
                    lvl_idx = int(match.group(1)) - 1
                    counter = self.list_counters.get((numid, lvl_idx))
                    if counter is None:
                        counter = self._get_start_value(numid, lvl_idx)
                    return _format_enum_counter(counter, _fmts.get(lvl_idx))

                return re.sub(r"%(\d+)", _replace, lvl_text)

        # Fallback: default hierarchical '1.2.3.' pattern
        parts = []
        for lvl in range(ilvl + 1):
            counter = self.list_counters.get((numid, lvl))
            if counter is None:
                counter = self._get_start_value(numid, lvl)
            parts.append(
                _format_enum_counter(counter, self._get_level_num_fmt(numid, lvl))
            )
        return ".".join(parts) + "."

    def _set_heading_counter(self, numid: int, ilvl: int, counter: int) -> None:
        """Store the counter of a numbered heading and clear the deeper levels."""
        self.heading_counters = {
            key: value
            for key, value in self.heading_counters.items()
            if key[0] != numid or key[1] < ilvl
        }
        self.heading_counters[(numid, ilvl)] = counter

    def _build_heading_marker(self, numid: int, ilvl: int) -> str | None:
        """Return the heading number that the ``w:lvlText`` of the level gives.

        Each ``%N`` in the template is replaced with the counter of level
        ``N - 1``, in the number format of that level. Other text in the
        template is kept: ``1.1.%2`` gives ``1.1.3`` for the third heading of
        level 1.

        A level without ``w:lvlText``, or with an empty one, shows no number. A
        template without ``%N`` is shown as it is.

        Returns ``None`` for a template that only joins the decimal counters of
        level 0 to ``ilvl``, such as ``%1.%2.``. The caller then writes the
        counters joined with dots (``1.2``).
        """
        lvl_element = self._get_level_element(numid, ilvl)
        if lvl_element is None:
            return None
        lvl_text_element = lvl_element.find("w:lvlText", namespaces=_OOXML_NAMESPACES)
        lvl_text = (
            lvl_text_element.get(self.XML_KEY) if lvl_text_element is not None else None
        ) or ""

        referenced_levels = [
            int(digit) - 1 for digit in _LEVEL_PLACEHOLDER.findall(lvl_text)
        ]
        num_fmts = {
            level: self._get_level_num_fmt(numid, level)
            for level in set(referenced_levels)
        }

        only_separators = not _LEVEL_PLACEHOLDER.sub("", lvl_text).strip(" .)(:[]")
        all_levels_in_order = referenced_levels == list(range(ilvl + 1))
        all_decimal = not any(
            num_fmt in _NON_DECIMAL_NUMBERING_FORMATS for num_fmt in num_fmts.values()
        )
        if only_separators and all_levels_in_order and all_decimal:
            return None

        def _level_number(match: re.Match[str]) -> str:
            level = int(match.group(1)) - 1
            if num_fmts[level] in _HIDDEN_NUMBERING_FORMATS:
                return ""
            # A level with no heading under the current parent heading shows
            # its start value.
            counter = self.heading_counters.get((numid, level))
            if counter is None:
                counter = self._get_start_value(numid, level)
            return _format_enum_counter(counter, num_fmts[level])

        return _LEVEL_PLACEHOLDER.sub(_level_number, lvl_text).strip()

    def _get_caption_numbering_marker(
        self, numid: int, ilevel: int, p_style_id: str
    ) -> str | None:
        """Resolve custom caption numbering that should be part of paragraph text."""
        if p_style_id in ["Title", "Heading", "Code"] or p_style_id.lower().startswith(
            ("list", "normal")
        ):
            return None

        lvl_element = self._get_level_element(numid, ilevel)
        lvl_text_element = (
            lvl_element.find("w:lvlText", namespaces=_OOXML_NAMESPACES)
            if lvl_element is not None
            else None
        )
        lvl_text = (
            lvl_text_element.get(self.XML_KEY) if lvl_text_element is not None else None
        )
        if not lvl_text:
            return None

        referenced_levels = [
            int(match) - 1 for match in re.findall(r"%(\d+)", lvl_text)
        ]
        literal_prefix = re.sub(r"%(\d+)", "", lvl_text)
        if not (
            any(level < ilevel for level in referenced_levels)
            and any(char.isalpha() for char in literal_prefix)
        ):
            return None

        self._get_list_counter(numid, ilevel)
        return self._build_enum_marker(numid, ilevel)

    def _apply_caption_numbering(
        self, paragraph_elements, numid, ilevel, p_style_id
    ) -> bool:
        """Add custom caption numbering to its text instead of creating a list."""
        if numid is None or ilevel is None:
            return False

        marker = self._get_caption_numbering_marker(numid, ilevel, p_style_id)
        if not marker:
            return False

        for index, (run_text, formatting, hyperlink) in enumerate(paragraph_elements):
            if run_text and run_text.strip():
                paragraph_elements[index] = (
                    f"{marker} {run_text}",
                    formatting,
                    _shift_links(hyperlink, len(marker) + 1),
                )
                break

        return True

    @staticmethod
    def _should_handle_as_list(
        numid: int | None, ilevel: int | None, p_style_id: str
    ) -> bool:
        """Return whether a paragraph should be processed as a structural list."""
        return (
            numid is not None
            and ilevel is not None
            and p_style_id not in ["Title", "Heading", "Code"]
        )

    def _has_visible_numbering_format(self, numId: int, ilvl: int) -> bool:
        """Return True when numbering.xml defines a visible marker for numId/ilvl."""
        try:
            lvl_element = self._get_level_element(numId, ilvl)
            if lvl_element is None:
                return False

            namespaces = _OOXML_NAMESPACES
            num_fmt_element = lvl_element.find(".//w:numFmt", namespaces=namespaces)
            if num_fmt_element is None:
                return False

            num_fmt = num_fmt_element.get(self.XML_KEY)

            return num_fmt in _VISIBLE_NUMBERING_FORMATS

        except Exception as e:
            _log.debug(f"Error determining visible numbering format: {e}")
            return False

    def _is_numbered_heading(self, paragraph: Paragraph) -> bool:
        """Return True when heading numbering would render a visible marker."""
        numid, ilvl = self._get_numId_and_ilvl(paragraph)
        return numid is not None and self._has_visible_numbering_format(
            numid, ilvl or 0
        )

    def _get_outline_level_from_paragraph(self, paragraph: Paragraph) -> int | None:
        """Extract outlineLvl from a paragraph's direct formatting.

        In OOXML, outlineLvl is 0-indexed: 0-8 are heading levels 1-9 and 9 is
        the "body text" sentinel. This method returns the 1-indexed value
        (outlineLvl + 1), so heading levels are 1-9 and body text is 10.
        """

        if paragraph is None:
            return None

        p_pr = paragraph._p.pPr
        if p_pr is None:
            return None

        # Look for outlineLvl in the paragraph properties
        outline_elem = p_pr.find(f"{_W_NS_CLARK}outlineLvl")
        val = (
            outline_elem.get(f"{_W_NS_CLARK}val") if outline_elem is not None else None
        )

        if val is not None:
            try:
                # Convert 0-indexed outlineLvl to 1-indexed heading level
                return int(val) + 1
            except ValueError:
                pass

        return None

    def _get_outline_level_from_style(self, style: ParagraphStyle | None) -> int | None:
        """Extract outlineLvl from a paragraph style definition.

        In OOXML, outlineLvl is 0-indexed: 0-8 are heading levels 1-9 and 9 is
        the "body text" sentinel. This method returns the 1-indexed value
        (outlineLvl + 1), so heading levels are 1-9 and body text is 10.
        """
        if style is None:
            return None

        style_elem = style.element
        if style_elem is None:
            return None

        # Look for outlineLvl in the style's paragraph properties
        outline_elem = style_elem.find(f".//{_W_NS_CLARK}outlineLvl")
        if outline_elem is not None:
            val = outline_elem.get(f"{_W_NS_CLARK}val")
            if val is not None:
                try:
                    # Convert 0-indexed outlineLvl to 1-indexed heading level
                    return int(val) + 1
                except ValueError:
                    pass
        return None

    def _get_heading_and_level(self, style_label: str) -> tuple[str, int | None]:
        parts = self._split_text_and_number(style_label)

        if len(parts) == 2:
            parts.sort()
            label_str: str = ""
            label_level: int | None = 0
            if parts[0].strip().lower() == "heading":
                label_str = "Heading"
                label_level = self._str_to_int(parts[1], None)
            if parts[1].strip().lower() == "heading":
                label_str = "Heading"
                label_level = self._str_to_int(parts[0], None)
            # OOXML headings are 1-9. Custom names like Heading 0 or Heading 111
            # are clamped into that range.
            if isinstance(label_level, int):
                label_level = min(max(1, label_level), _MAX_HEADING_LEVEL)
            return label_str, label_level

        return style_label, None

    def _last_child_item(
        self, doc: DoclingDocument, parent: NodeItem | None
    ) -> NodeItem | None:
        """Return the last child of a container.

        Args:
            doc: The document being built.
            parent: The container to inspect; None means the document body.

        Returns:
            The resolved last child item, or None if the container is empty.
        """
        container = parent if parent is not None else doc.body
        if not container.children:
            return None
        return container.children[-1].resolve(doc)

    def _is_code_style(self, style: ParagraphStyle | None) -> bool:
        """Return True if a style marks its paragraphs as code.

        Mirrors pandoc's docx reader: the style itself or any ancestor in its
        ``base_style`` chain may carry the code style name/id.

        Args:
            style: The already-resolved paragraph style (resolving it is
                expensive, so callers do it once).

        Returns:
            True if the style chain marks the paragraph as code.
        """
        for chain_style in self._get_style_chain(style):
            name = (chain_style.name or "").strip().lower()
            style_id = (chain_style.style_id or "").strip().lower()
            if name in self._CODE_STYLE_NAMES or style_id in self._CODE_STYLE_IDS:
                return True
        return False

    def _is_in_table_cell(self, paragraph: Paragraph) -> bool:
        """Return True if the paragraph sits inside a table cell."""
        return bool(_TABLE_CELL_ANCESTOR_XPATH(paragraph._p))

    def _effective_style_font(self, style: ParagraphStyle | None) -> str:
        """Return the case-folded font family a style resolves to.

        Walks the ``base_style`` chain; used as the fallback font for runs
        whose own ``run.font.name`` is None because the typeface is inherited
        from the paragraph style. The document-default style is excluded: a
        paragraph left on it carries no author intent, so a Courier document
        theme is not code evidence.

        Args:
            style: The already-resolved paragraph style to walk.

        Returns:
            The lowercased font family name, or "" if none applies.
        """
        default_style = self._default_paragraph_style
        for chain_style in self._get_style_chain(style):
            if (
                default_style is not None
                and chain_style.element is default_style.element
            ):
                return ""
            font_name = chain_style.font.name
            if font_name:
                return font_name.strip().lower()
        return ""

    def _monospaced_char_counts(
        self, paragraph: Paragraph, style_font: str
    ) -> tuple[int, int]:
        """Count how much of the paragraph text is set in a monospaced font.

        Scans every run in the paragraph element, including runs nested
        inside hyperlinks, tracked insertions, smart tags and field results
        (all omitted by ``paragraph.runs``), so a proportional-font span in
        any of them cannot slip past the all-monospace check.

        Args:
            paragraph: The paragraph to scan.
            style_font: The paragraph style's resolved font, used when a run
                inherits its typeface (``run.font.name`` is None) instead of
                setting it directly.

        Returns:
            A (monospaced_char_count, total_char_count) tuple.
        """
        # Deleted-text runs (w:del) carry w:delText rather than w:t, so their
        # run.text is empty and the filter drops them.
        runs = [
            run
            for r_el in _ALL_RUNS_XPATH(paragraph._p)
            if (run := Run(r_el, paragraph)).text.strip()
        ]
        mono_chars = 0
        total_chars = 0
        for run in runs:
            run_len = len(run.text.strip())
            total_chars += run_len
            font_name = (run.font.name or "").strip().lower() or style_font
            if font_name in self._MONOSPACE_FONTS:
                mono_chars += run_len
        return mono_chars, total_chars

    def _is_code_by_font(
        self, paragraph: Paragraph, style: ParagraphStyle | None
    ) -> bool:
        """Return True if the paragraph reads as code set in a monospaced font.

        Lower-precision fallback used only when the style name doesn't already
        mark the paragraph as code: (nearly) every run must resolve to a
        monospaced font and the text must look code-like.

        Args:
            paragraph: The paragraph to classify.
            style: The already-resolved paragraph style, passed in to avoid
                re-reading the expensive ``paragraph.style`` property.

        Returns:
            True if the font fallback classifies the paragraph as code.
        """
        # Ordered cheapest-first: ordinary prose exits before the numbering
        # lookup and the per-run font scan. In headers/footers only the
        # explicit style tier applies.
        if self.content_layer == ContentLayer.FURNITURE:
            return False

        lowered_style = (style.name or "").lower() if style else ""
        if any(kw in lowered_style for kw in ("caption", "figure", "table", "label")):
            return False

        raw_text = paragraph.text
        stripped_text = raw_text.strip()
        if not stripped_text or re.match(
            r"^(figure|table|listing)\s+\d", stripped_text, re.IGNORECASE
        ):
            return False

        # The text must carry a code signal, or be an indented line directly
        # continuing a block ("    return a" stays inside; isolated
        # monospaced prose does not).
        strong_hits = {ch for ch in stripped_text if ch in self._CODE_INDICATIVE_CHARS}
        # Semicolons alone are prose; statements carry a second signal, and
        # terminator-only lines like "listen 80;" survive via continuation.
        has_code_char = (
            bool(strong_hits - {";"})
            or self._CODE_CALL_PATTERN.search(stripped_text) is not None
            or self._CODE_DEF_PATTERN.search(stripped_text) is not None
            or detect_code_language(stripped_text) is not CodeLanguageLabel.UNKNOWN
        )
        is_code_continuation = self._prev_sibling_is_code and raw_text[:1].isspace()
        if not has_code_char and not is_code_continuation:
            return False

        # Never reclassify a list item; an explicit code style still wins.
        numid, ilevel = self._get_numId_and_ilvl(paragraph)
        if numid and ilevel is not None:
            return False

        style_font = self._effective_style_font(style)
        mono_chars, total_chars = self._monospaced_char_counts(paragraph, style_font)
        if total_chars == 0 or mono_chars / total_chars < self._MONOSPACE_CHAR_RATIO:
            return False

        return not self._is_in_table_cell(paragraph)

    def _get_label_and_level(self, paragraph: Paragraph) -> tuple[str, int | None]:
        """Classify a paragraph as a heading, code block or plain text.

        Heading detection has two independent signals. The style *name* carries
        the level for the usual English styles, while ``w:outlineLvl`` is
        OOXML's own heading marker and is language-independent, which is what
        makes localized styles (e.g. Czech ``Nadpis1``) resolvable at all. The
        outline level therefore wins over name parsing when it denotes a real
        heading, and it is also honoured on its own for styles that are not
        recognizable by name. ``Title`` styles are left out of the latter so
        they keep reaching their own branch; in practice they never carry
        ``w:outlineLvl`` anyway.

        Known limitation: OOXML does not reserve ``w:outlineLvl`` exclusively
        for structural headings. Some paragraph styles carry it solely for
        outline/TOC participation (e.g. numbered clause bodies in legal
        templates). When such a style is encountered, every paragraph that uses
        it will be classified as a heading. Set
        ``MsWordBackendOptions.use_outline_level_for_headings`` to ``False`` to
        disable this behavior for documents where it causes false positives.
        """
        # Resolve the style once: python-docx's ``paragraph.style`` scans all
        # styles on every access, so re-reading it per predicate is costly.
        style = paragraph.style
        if style is None:
            return "Normal", None

        label: str = style.style_id
        name: str = style.name or ""
        base_style_label: str | None = None
        base_style_name: str | None = None
        if isinstance(base_style := style.base_style, ParagraphStyle):
            base_style_label = base_style.style_id
            base_style_name = base_style.name

        if not label:
            return "Normal", None

        if ":" in label:
            parts = label.split(":")
            if len(parts) == 2:
                return parts[0], self._str_to_int(parts[1], None)

        # Check if this is a heading style
        is_heading = (
            "heading" in label.lower()
            or "heading" in name.lower()
            or (base_style_label and "heading" in base_style_label.lower())
            or (base_style_name and "heading" in base_style_name.lower())
        )

        # 1-9 are real heading levels; 10 is the "body text" sentinel.
        outline_level = self._get_outline_level_from_paragraph(paragraph)
        if outline_level is None:
            outline_level = self._get_outline_level_from_style(style)
        if outline_level is not None and not 1 <= outline_level <= 9:
            outline_level = None

        if is_heading:
            # The outline level is authoritative when it denotes a heading.
            if outline_level is not None:
                return "Heading", outline_level

            # Fall back to parsing level from style name
            if "heading" in label.lower():
                return self._get_heading_and_level(label)
            if "heading" in name.lower():
                return self._get_heading_and_level(name)
            if base_style_label and "heading" in base_style_label.lower():
                return self._get_heading_and_level(base_style_label)
            if base_style_name and "heading" in base_style_name.lower():
                return self._get_heading_and_level(base_style_name)

        if self._is_code_style(style) or self._is_code_by_font(paragraph, style):
            return "Code", None

        use_outline_level_for_headings = (
            not isinstance(self.options, MsWordBackendOptions)
            or self.options.use_outline_level_for_headings
        )
        if (
            use_outline_level_for_headings
            and outline_level is not None
            and not self._is_title_style(label, name, base_style_label, base_style_name)
        ):
            return "Heading", outline_level

        return label, None

    @staticmethod
    def _is_title_style(*labels: str | None) -> bool:
        """Whether any of the given style ids/names denotes a title style.

        Matches on the ``"title"`` substring, which reliably covers the
        English built-in ``Title`` style.  Localized equivalents (e.g.
        ``"Titre"``, ``"Titel"``) do not contain the substring and would
        not be excluded — but that gap is acceptable in practice because
        neither Word nor LibreOffice writes ``w:outlineLvl`` on a Title
        style, so the condition this guard protects is unreachable for
        real documents.
        """
        return any("title" in label.lower() for label in labels if label)

    @classmethod
    def _get_format_from_run(
        cls,
        run: Run,
        paragraph: Paragraph | None = None,
        style_chain: Sequence[CharacterStyle] | None = None,
    ) -> Formatting | None:
        """Extract a `Formatting` instance from a python-docx `Run`.

        Bold detection uses a three-step fallback because `run.bold` only
        reports formatting that is set explicitly on the run or its character
        style; it returns `None` (not `False`) when the property is inherited:

        1. `run.bold` — reads `<w:b>` via the python-docx API.
        2. Raw XPath on the run element — catches edge cases where `<w:b>` is
           present in the XML but not surfaced by python-docx.
        3. `<w:pPr><w:rPr><w:b>` — paragraph-mark bold, which Word propagates
           to runs that carry no explicit bold setting of their own.
        4. Paragraph style chain — walks `base_style` links so that a run in a
           bold paragraph style is reported as bold even when the run itself
           carries no `<w:b>`.

        Note:
            `<w:bCs>` (complex-script bold, the OOXML counterpart of `<w:b>`
            for Arabic/Hebrew characters) is intentionally excluded from all
            bold checks. Word also emits `<w:bCs>` as a font-theme artefact
            alongside `<w:szCs>` and `<w:rFonts cstheme="…">` when applying
            complex-script font specifications, even when the user has not
            applied bold formatting. Word writes `<w:b>` even for Arabic text
            when the user explicitly presses Bold, so `<w:b>` alone is the
            reliable signal for user-applied bold. The same reasoning applies
            to `<w:iCs>` (complex-script italic), but the italic path has no
            XPath fallback so `<w:iCs>` is already ignored by construction.
            Unlike bold and italic, the remaining properties (`<w:strike>`,
            `<w:u>`, `<w:vertAlign>`) have no complex-script counterparts in
            OOXML and are read directly from the python-docx API.

        Args:
            run: The python-docx run whose formatting should be extracted.
            paragraph: The paragraph that contains `run`. Required for the
                paragraph-mark and style-chain bold checks; if `None` those
                two steps are skipped.
            style_chain: The already-resolved style chain of `paragraph` (its
                style and ``basedOn`` ancestors). If `None`, it is resolved
                from `paragraph.style`.

        Returns:
            A `Formatting` instance populated from the run's properties, or
            `None` if the run cannot be inspected.
        """
        is_bold = run.bold

        if not is_bold:
            try:
                if run._element is not None:
                    b_tags = _RUN_BOLD_XPATH(run._element)
                    for b in b_tags:
                        val = b.get(f"{_W_NS_CLARK}val")
                        if val not in ["0", "false"]:
                            is_bold = True
                            break

                if not is_bold and run._parent._element is not None:
                    pPr_b = _PARAGRAPH_MARK_BOLD_XPATH(run._parent._element)
                    for b in pPr_b:
                        val = b.get(f"{_W_NS_CLARK}val")
                        if val not in ["0", "false"]:
                            is_bold = True
                            break

                if not is_bold and paragraph is not None:
                    if style_chain is None:
                        style_chain = tuple(cls._iter_style_chain(paragraph.style))
                    for chain_style in style_chain:
                        if chain_style.font.bold:
                            is_bold = True
                            break
            except Exception:
                pass

        is_bold = is_bold or False

        is_italic = run.italic or False
        is_strikethrough = run.font.strike or False
        is_underline = bool(run.underline is not None and run.underline)
        is_sub = run.font.subscript or False
        is_sup = run.font.superscript or False
        script = Script.SUB if is_sub else Script.SUPER if is_sup else Script.BASELINE

        return Formatting(
            bold=is_bold,
            italic=is_italic,
            underline=is_underline,
            strikethrough=is_strikethrough,
            script=script,
        )

    def _get_hyperlink_target(self, hyperlink: Hyperlink) -> AnyUrl | Path | None:
        """Resolve a hyperlink's address and fragment to a URL or a local path.

        The result includes the ``w:anchor`` fragment, which Word stores
        separately from the address, e.g. ``https://example.com/page#section``.

        Addresses without a URL scheme are treated as (relative) filesystem
        paths. Such a ``Path`` can carry a ``#fragment`` suffix, e.g.
        ``Path("manual.docx#Installation")``, which does not point to a real
        file. Addresses with a scheme are parsed as URLs.

        Malformed URLs (e.g. an address containing spaces) are handled
        gracefully: the invalid target is dropped and ``None`` is returned so
        that the link text is still preserved and conversion of the rest of the
        document continues. This avoids a single bad hyperlink aborting the
        whole conversion.

        Args:
            hyperlink: The DOCX hyperlink whose address should be resolved.

        Returns:
            An ``AnyUrl`` for a valid URL, a ``Path`` for a scheme-less address,
            or ``None`` when there is no address, the URL is malformed, or the
            hyperlink's relationship has been removed from the part.
        """
        # Resolve the relationship in the part being read: header, footer and
        # note paragraphs are attached to the document part, but their
        # hyperlink relationships live in their own part.
        rid = hyperlink._hyperlink.rId
        try:
            address = self.current_part.rels[rid].target_ref if rid is not None else ""
        except KeyError:
            # Relationship removed from the part (e.g. by _sanitize_docx); drop target.
            return None
        if address and hyperlink.fragment:
            address = f"{address}#{hyperlink.fragment}"
        if address:
            if not urlparse(address).scheme:
                return Path(address)
            try:
                return AnyUrl(address)
            except ValidationError:
                _log.warning("Skipping malformed hyperlink address: %r", address)
                return None

        return None

    def _scan_internal_links(self, docx_obj: DocxDocument) -> None:
        """Find the bookmarks and the fields that point at them, before the walk.

        A link can precede its bookmark (a table of contents comes before its
        headings), and a field can begin in one paragraph and end in a later
        one. So both are read from the XML parts once, in document order.
        """
        self._bookmark_paragraphs.clear()
        self._bookmarked_paragraph_items.clear()
        self._table_items.clear()
        self._field_links.clear()
        self._pending_targets.clear()
        roots = [
            part.element
            for part in docx_obj.part.package.iter_parts()
            if isinstance(part, XmlPart)
        ]
        for root in roots:
            self._scan_bookmarks(root)
        if self._bookmark_paragraphs:
            for root in roots:
                self._scan_field_links(root)

    def _scan_bookmarks(self, root: BaseOxmlElement) -> None:
        """Record the paragraph that each bookmark under ``root`` belongs to.

        A bookmark inside a paragraph belongs to it. A bookmark between
        paragraphs, in the body or in a table cell, belongs to the next
        paragraph in document order. The part is read once, in that order, so
        the cost does not grow with the number of bookmarks.
        """
        paragraph_tag = f"{_W_NS_CLARK}p"
        # Names of bookmarks that wait for the next paragraph
        waiting: set[str] = set()
        for node in root.iter(paragraph_tag, f"{_W_NS_CLARK}bookmarkStart"):
            if node.tag == paragraph_tag:
                for name in waiting:
                    self._bookmark_paragraphs[name] = node
                if waiting:
                    self._bookmarked_paragraph_items[node] = None
                    waiting = set()
                continue
            name = node.get(f"{_W_NS_CLARK}name")
            if (
                not name
                or name in _IGNORED_BOOKMARKS
                or name in self._bookmark_paragraphs
                or name in waiting
            ):
                continue
            paragraph = next(node.iterancestors(paragraph_tag), None)
            if paragraph is None:
                waiting.add(name)
            else:
                self._bookmark_paragraphs[name] = paragraph
                self._bookmarked_paragraph_items[paragraph] = None

    def _scan_field_links(self, root: BaseOxmlElement) -> None:
        r"""Record the runs under ``root`` that a field links to a bookmark.

        These are the result runs of the ``REF``, ``PAGEREF`` and ``HYPERLINK \l``
        fields, complex (``w:fldChar``) or simple (``w:fldSimple``). A complex
        field can hold other fields and can end in a later paragraph. When a
        linking field holds another one, the outer field gives the link, so an
        entry of a table of contents is one link. A field that does not end
        gives no link.
        """
        run_tag = f"{_W_NS_CLARK}r"
        simple_tag = f"{_W_NS_CLARK}fldSimple"
        char_tag = f"{_W_NS_CLARK}fldChar"
        instruction_tag = f"{_W_NS_CLARK}instrText"
        if next(root.iter(simple_tag, char_tag), None) is None:
            return
        open_fields: list[_OpenField] = []
        # The outermost open field that links to a bookmark. It is kept here, so
        # a part with many open fields is not searched again for each node.
        outer: _OpenField | None = None
        for node in root.iter(run_tag, simple_tag, char_tag, instruction_tag):
            if node.tag == run_tag:
                if outer is not None and node not in self._field_links:
                    outer.runs.append(node)
            elif node.tag == simple_tag:
                link = self._get_bookmark_link(
                    _get_field_bookmark(node.get(f"{_W_NS_CLARK}instr", ""))
                )
                if link is not None and outer is None:
                    for run in node.iter(run_tag):
                        self._field_links.setdefault(run, link)
            elif node.tag == instruction_tag:
                if open_fields and not open_fields[-1].in_result:
                    open_fields[-1].instruction_parts.append(node.text or "")
            elif node.get(f"{_W_NS_CLARK}fldCharType") == "begin":
                open_fields.append(_OpenField())
            elif not open_fields:
                continue
            elif node.get(f"{_W_NS_CLARK}fldCharType") == "separate":
                current = open_fields[-1]
                if current.in_result:
                    continue
                current.in_result = True
                current.link = self._get_bookmark_link(
                    _get_field_bookmark("".join(current.instruction_parts))
                )
                current.instruction_parts = []
                if outer is None and current.link is not None:
                    outer = current
            elif node.get(f"{_W_NS_CLARK}fldCharType") == "end":
                closed = open_fields.pop()
                if closed is outer:
                    outer = None
                if closed.link is not None:
                    self._field_links.update(dict.fromkeys(closed.runs, closed.link))

    def _get_bookmark_link(self, name: str | None) -> _BookmarkLink | None:
        """Return a link to the bookmark ``name``, if the document has it.

        A name with no bookmark gives None, so its text stays a plain run.
        """
        return _BookmarkLink(name) if name in self._bookmark_paragraphs else None

    def _get_bookmark_run_link(
        self,
        paragraph: Paragraph,
        runs: Sequence[Run],
        hyperlink: Hyperlink | None,
    ) -> _BookmarkLink | None:
        """Return the link from ``runs`` of ``paragraph`` to a bookmark.

        The ``w:anchor`` of ``hyperlink``, the ``w:hyperlink`` that holds the runs
        if there is one, names the bookmark. Without it, the runs can be the
        result of a field that points at one. A bookmark of the same paragraph
        gives no link.
        """
        if not self._bookmark_paragraphs:
            return None
        link: _BookmarkLink | None = None
        if hyperlink is not None:
            link = self._get_bookmark_link(hyperlink.fragment)
        if link is None:
            link = next(
                (
                    self._field_links[run._r]
                    for run in runs
                    if run._r in self._field_links
                ),
                None,
            )
        if link is None or self._bookmark_paragraphs[link.bookmark] is paragraph._p:
            return None
        return link

    def _add_pending_targets(
        self, item: TextItem, link: _GroupedRunLink, shift: int
    ) -> None:
        """Remember the links to bookmarks from parts of the text of ``item``.

        A link is stored with the range of its text in the text of the item. A
        link whose text is not found there is left out, so a range always
        covers its link text.

        Args:
            item: The item whose text holds the text of the grouped run.
            link: The link of the grouped run.
            shift: The position of the text of the run in the text of ``item``.
        """
        if not isinstance(link, tuple):
            return
        for span in link:
            start = _find_link_text(item.text, span, shift)
            if start is None or not span.text.strip():
                _log.debug("No place for the link text %r in its item", span.text)
                continue
            found = (start, start + len(span.text))
            whole_text = found == (0, len(item.text))
            self._pending_targets.append(
                _PendingTarget(item, span.bookmark, None if whole_text else found)
            )

    def _add_pending_targets_in_text(
        self, item: TextItem, elements: Sequence[_GroupedRun], start: int
    ) -> None:
        """Remember the links to bookmarks of a paragraph that became one item.

        A heading, a title or a plain note keeps the text of all runs of a
        paragraph in one item.

        Args:
            item: The item that holds the text of the paragraph.
            elements: The grouped runs of the paragraph.
            start: The position of the text of the first run in the text of
                ``item``, e.g. after a heading number.
        """
        for text, _format, link in elements:
            self._add_pending_targets(item, link, start)
            start += len(text)

    def _get_bookmark_item(self, name: str) -> NodeItem | None:
        """Return the item made for the paragraph of the bookmark ``name``.

        A paragraph of a plain table cell has no item, so its table is returned.
        """
        paragraph = self._bookmark_paragraphs.get(name)
        if paragraph is None:
            return None
        item = self._bookmarked_paragraph_items.get(paragraph)
        if item is not None:
            return item
        return next(
            (
                self._table_items[table]
                for table in paragraph.iterancestors(f"{_W_NS_CLARK}tbl")
                if table in self._table_items
            ),
            None,
        )

    def _resolve_internal_links(self, doc: DoclingDocument) -> None:
        """Set ``targets`` on the texts that link to a bookmark of the document.

        The target is the item made for the paragraph of the bookmark. A bookmark
        without an item gives no target. A text does not point at itself.
        """
        for pending in self._pending_targets:
            target = self._get_bookmark_item(pending.bookmark)
            if target is None or target is pending.item:
                continue
            pending.item.targets.append(
                FineRef(cref=target.self_ref, range=pending.span)
            )

    def _is_hidden_run(
        self, run: Run, paragraph_style_chain: Sequence[CharacterStyle]
    ) -> bool:
        """Return True if Word hides ``run`` (the Hidden font property, ``w:vanish``).

        The first explicit setting wins: the run's own formatting, then its
        character style chain, then the paragraph style chain.
        """
        fonts = (
            run.font,
            *(style.font for style in self._get_style_chain(run.style)),
            *(style.font for style in paragraph_style_chain),
        )
        for font in fonts:
            if font.hidden is not None:
                return font.hidden
        return False

    def _is_hidden_paragraph(self, paragraph: Paragraph) -> bool:
        """Return True if ``paragraph`` has text and Word hides all of it.

        An equation counts as shown: its runs are math runs, not ``w:r``.
        """
        if not self._uses_hidden_text or (
            paragraph._p.find(f".//{OMML_NS}oMath") is not None
        ):
            return False
        runs = [
            Run(r_el, paragraph)
            for r_el in paragraph._p.iter(f"{_W_NS_CLARK}r")
            if r_el.find(f"{_W_NS_CLARK}t") is not None
        ]
        style_chain = self._get_style_chain(paragraph.style)
        return bool(runs) and all(self._is_hidden_run(run, style_chain) for run in runs)

    def _iter_paragraph_content(
        self, paragraph: Paragraph, *, with_format: bool = True
    ) -> list[tuple[str, Formatting | None, _RunLink]]:
        """Return the shown text of a paragraph with its formatting and links.

        Args:
            paragraph: The paragraph to read.
            with_format: Whether to resolve the run formatting and the hyperlink
                targets. When False, they are None, which is cheaper for callers
                that only need the text.

        Returns:
            One ``(text, formatting, hyperlink)`` tuple per run or hyperlink. The
            hyperlink is a ``_BookmarkLink`` when the text points at a bookmark
            of the document.
        """
        content: list[tuple[str, Formatting | None, _RunLink]] = []
        # A fully hidden paragraph keeps its text; it goes to the invisible layer.
        show_all = not self._uses_hidden_text or self._is_hidden_paragraph(paragraph)

        def _is_shown(run: Run) -> bool:
            return show_all or not self._is_hidden_run(
                run, self._get_style_chain(paragraph.style)
            )

        def _get_format(run: Run) -> Formatting | None:
            if not with_format:
                return None
            return self._get_format_from_run(
                run, paragraph, self._get_style_chain(paragraph.style)
            )

        def _get_children_recursive(node):
            for child in node:
                tag_name = etree.QName(child).localname
                if tag_name in {"smartTag", "customXml", "ins", "fldSimple"}:
                    yield from _get_children_recursive(child)
                else:
                    yield child

        for child in _get_children_recursive(paragraph._p):
            tag_name = etree.QName(child).localname

            if tag_name == "sdt":
                runs = [
                    run
                    for run in (
                        Run(r_el, paragraph) for r_el in _SDT_CONTENT_RUNS_XPATH(child)
                    )
                    if _is_shown(run)
                ]
                text = "".join(t for run in runs for t in run._r.xpath("./w:t/text()"))
                if len(text) == 0:
                    continue

                content.append((text, _get_format(runs[0]) if runs else None, None))
                continue

            if tag_name not in {"r", "hyperlink"}:
                continue

            item = (
                Run(child, paragraph)
                if tag_name == "r"
                else Hyperlink(child, paragraph)
            )

            if isinstance(item, Hyperlink):
                # Hyperlink.text and Hyperlink.runs only read the direct w:r
                # children, so also read the runs nested in the same wrappers
                # as above (e.g. a tracked insertion inside the link).
                all_runs = [
                    Run(r_el, paragraph)
                    for r_el in _get_children_recursive(child)
                    if r_el.tag == f"{_W_NS_CLARK}r"
                ]
                runs = [run for run in all_runs if _is_shown(run)]
                if all_runs and not runs:
                    continue  # a fully hidden link
                text = "".join(_get_run_text(run) for run in runs)
                link: _RunLink = None
                if with_format:
                    link = self._get_hyperlink_target(item)
                    # A hyperlink with a relationship keeps its address, or no link.
                    if link is None and text and item._hyperlink.rId is None:
                        link = self._get_bookmark_run_link(paragraph, runs, item)
                content.append((text, _get_format(runs[0]) if runs else None, link))
            elif _is_shown(item):
                text = _get_run_text(item)
                content.append(
                    (
                        text,
                        _get_format(item),
                        self._get_bookmark_run_link(paragraph, [item], None)
                        if with_format and text
                        else None,
                    )
                )

        return content

    def _get_paragraph_content(
        self, paragraph: Paragraph
    ) -> list[tuple[str, Formatting | None, _RunLink]]:
        """Return ``_iter_paragraph_content(paragraph)``, reusing the last result.

        A paragraph's text and its grouped elements are both read from its
        content, so remembering the most recent paragraph avoids resolving the
        formatting of every run several times.
        """
        element = paragraph._p
        if self._last_paragraph_content is not None:
            last_element, last_content = self._last_paragraph_content
            if last_element is element:
                return last_content
        content = self._iter_paragraph_content(paragraph)
        self._last_paragraph_content = (element, content)
        return content

    def _get_paragraph_text(self, paragraph: Paragraph) -> str:
        return "".join(
            text for text, _format, _hyperlink in self._get_paragraph_content(paragraph)
        )

    def _get_cell_text(self, cell: _Cell) -> str:
        """Return a table cell's visible text, one line per paragraph.

        ``_Cell.text`` only reads runs and hyperlinks that are direct children
        of a paragraph, so it misses the text nested in content controls, simple
        fields, smart tags and tracked insertions. A cell has no content layer of
        its own, so fully hidden paragraphs are left out.
        """
        return "\n".join(
            "".join(
                text
                for text, _format, _hyperlink in self._iter_paragraph_content(
                    paragraph, with_format=False
                )
            )
            for paragraph in cell.paragraphs
            if not self._is_hidden_paragraph(paragraph)
        )

    def _get_paragraph_elements(self, paragraph: Paragraph) -> list[_GroupedRun]:
        """
        Extract paragraph elements along with their formatting and hyperlink

        A link to a bookmark of the document does not make an element of its
        own. Its text is grouped like text with no link, and the element gets
        the place of the link text in its text.
        """
        content = self._get_paragraph_content(paragraph)

        # for now retain empty paragraphs for backwards compatibility:
        if "".join(text for text, _format, _hyperlink in content).strip() == "":
            return [("", None, None)]

        paragraph_elements: list[_GroupedRun] = []
        group_text = ""
        # The links to bookmarks in the group: [start, end, link]. The link text
        # is cut from the group text once, when the group is complete.
        group_links: list[tuple[int, int, _BookmarkLink]] = []
        previous_format = None

        def _get_group_spans() -> tuple[_BookmarkSpan, ...] | None:
            spans = tuple(
                _BookmarkSpan(start, group_text[start:end], link.bookmark)
                for start, end, link in group_links
            )
            return spans or None

        # Group the runs by format and concatenate them as they are: in DOCX the boundary
        # space very often lives inside a formatted run, and it is the run's own text (see
        # `DoclingDocument.add_inline_group`).
        for text, format, link in content:
            hyperlink = _get_external_link(link)
            if (len(text.strip()) and format != previous_format) or (
                hyperlink is not None
            ):
                # If the style changes for a non empty text, add the previous group
                if group_text:
                    paragraph_elements.append(
                        (group_text, previous_format, _get_group_spans())
                    )
                group_text = ""
                group_links = []

                # If there is a hyperlink, add it immediately
                if hyperlink is not None:
                    paragraph_elements.append((text, format, hyperlink))
                    text = ""
                else:
                    previous_format = format

            if isinstance(link, _BookmarkLink):
                start = len(group_text)
                end = start + len(text)
                if (
                    group_links
                    and group_links[-1][2] is link
                    and group_links[-1][1] == start
                ):
                    # The next run of the same field result
                    group_links[-1] = (group_links[-1][0], end, link)
                else:
                    group_links.append((start, end, link))

            group_text += text

        # Format the last group
        if group_text:
            paragraph_elements.append((group_text, previous_format, _get_group_spans()))

        return _trim_run_edges(paragraph_elements)

    def _has_checkbox(self, element: BaseOxmlElement) -> bool:
        """Check if a paragraph element contains a checkbox.

        Args:
            element: The paragraph element to check for checkbox presence.

        Returns:
            True if the element contains a checkbox, False otherwise.
        """
        try:
            checkboxes = element.findall(f".//{{{_OOXML_NAMESPACES['w14']}}}checkbox")
            return len(checkboxes) > 0
        except (AttributeError, TypeError):
            return False

    def _is_checkbox_checked(self, element: BaseOxmlElement) -> bool:
        """Check if a checkbox in the paragraph is checked.

        Args:
            element: The paragraph element containing the checkbox.

        Returns:
            True if checked (w14:checked val="1"), False if unchecked
                (val="0" or missing).
        """
        w14_ns = _OOXML_NAMESPACES["w14"]
        checkboxes = element.findall(f".//{{{w14_ns}}}checkbox")
        if not checkboxes:
            return False

        checkbox = checkboxes[0]
        checked_elem = checkbox.find(f".//{{{w14_ns}}}checked")

        if checked_elem is not None:
            val = checked_elem.get(f"{{{w14_ns}}}val")
            return val == "1"

        return False

    def _get_checkbox_label(self, element: BaseOxmlElement) -> DocItemLabel | None:
        """Get the appropriate checkbox label for a paragraph element.

        Args:
            element: The paragraph element to check for checkbox.

        Returns:
            DocItemLabel.CHECKBOX_SELECTED if checked, DocItemLabel.CHECKBOX_UNSELECTED
                if unchecked, or None if no checkbox is present.
        """
        if not self._has_checkbox(element):
            return None

        if self._is_checkbox_checked(element):
            return DocItemLabel.CHECKBOX_SELECTED
        else:
            return DocItemLabel.CHECKBOX_UNSELECTED

    def _clean_checkbox_symbols(self, text: str) -> str:
        """Remove checkbox symbols from text.

        Removes common checkbox symbols like ☐, ☑, ☒ from the beginning of text.

        Args:
            text: The text string to clean.

        Returns:
            The text with checkbox symbols removed from the beginning.
        """
        # Common checkbox symbols in docx documents
        checkbox_symbols = ["☐", "☑", "☒", "□", "■", "▪", "▫"]

        # Only the leading edge: the text may be the first of several inline runs.
        text = text.lstrip()
        for symbol in checkbox_symbols:
            if text.startswith(symbol):
                text = text[len(symbol) :].lstrip()
                break

        return text

    def _get_paragraph_position(self, paragraph_element):
        """Extract vertical position information from paragraph element."""
        # First try to directly get the index from w:p element that has an order-related attribute
        if (
            hasattr(paragraph_element, "getparent")
            and paragraph_element.getparent() is not None
        ):
            parent = paragraph_element.getparent()
            # Get all paragraph siblings
            paragraphs = [
                p for p in parent.getchildren() if etree.QName(p).localname == "p"
            ]
            # Find index of current paragraph within its siblings
            try:
                paragraph_index = paragraphs.index(paragraph_element)
                return paragraph_index  # Use index as position for consistent ordering
            except ValueError:
                pass

        # Look for position hints in element attributes and ancestor elements
        for elem in (*[paragraph_element], *paragraph_element.iterancestors()):
            # Check for direct position attributes
            for attr_name in ["y", "top", "positionY", "y-position", "position"]:
                value = elem.get(attr_name)
                if value:
                    # Read the leading number and ignore a unit suffix like
                    # 'pt' or 'px'. The sign is part of it: a drawing anchored
                    # above or left of its reference point carries a legal
                    # negative offset, and dropping the minus turns it into a
                    # position further down. A value with no number at all
                    # falls through to the next candidate.
                    match = re.search(r"-?\d*\.?\d+", value)
                    if match:
                        return float(match.group())

            # Check for position in transform attribute
            transform = elem.get("transform")
            if transform:
                # Extract translation component from transform matrix
                match = re.search(r"translate\([^,]+,\s*([0-9.]+)", transform)
                if match:
                    try:
                        return float(match.group(1))
                    except ValueError:
                        pass

            # Check for anchors or relative position indicators in Word format
            # 'dist' attributes can indicate relative positioning
            for attr_name in ["distT", "distB", "anchor", "relativeFrom"]:
                if elem.get(attr_name) is not None:
                    return elem.sourceline  # Use the XML source line number as fallback

        # For VML shapes, look for specific attributes
        for ns_uri in paragraph_element.nsmap.values():
            if "vml" in ns_uri:
                # Try to extract position from style attribute
                style = paragraph_element.get("style")
                if style:
                    match = re.search(r"top:([0-9.]+)pt", style)
                    if match:
                        try:
                            return float(match.group(1))
                        except ValueError:
                            pass

        # If no better position indicator found, use XML source line number as proxy for order
        return (
            paragraph_element.sourceline
            if hasattr(paragraph_element, "sourceline")
            else None
        )

    @staticmethod
    def _is_in_mc_fallback_with_choice_txbx(element: etree._Element) -> bool:
        """Return True when *element* is inside mc:Fallback whose mc:Choice sibling has a w:txbxContent.

        Word saves a text box under ``mc:AlternateContent`` with two branches:

        - ``mc:Choice`` (DrawingML / ``wps:txbx``) — the preferred branch.
        - ``mc:Fallback`` (VML / ``v:textbox``) — the legacy fallback.

        Both branches carry identical paragraph content.  When a ``mc:Choice``
        sibling exists with its own ``w:txbxContent``, every element inside
        ``mc:Fallback`` is a redundant duplicate and must be skipped during
        collection to prevent paragraphs from appearing twice in the output.

        Args:
            element: Any XML element that may be inside mc:Fallback.

        Returns:
            True if the element is inside mc:Fallback and the enclosing
            mc:AlternateContent has an mc:Choice sibling with a w:txbxContent.
        """
        mc_fallback_tag = f"{_MC_NS_CLARK}Fallback"
        mc_choice_tag = f"{_MC_NS_CLARK}Choice"
        mc_alternate_tag = f"{_MC_NS_CLARK}AlternateContent"
        txbx_content_tag = f"{_W_NS_CLARK}txbxContent"

        fallback = None
        for ancestor in element.iterancestors():
            if ancestor.tag == mc_fallback_tag:
                fallback = ancestor
            if ancestor.tag == mc_alternate_tag:
                if fallback is None:
                    return False
                # Inside Fallback — skip if mc:Choice has a w:txbxContent.
                for choice in ancestor:
                    if choice.tag == mc_choice_tag:
                        if choice.find(f".//{txbx_content_tag}") is not None:
                            return True
                return False
        return False

    def _collect_textbox_paragraphs(
        self, textbox_elements: list[etree._Element]
    ) -> dict[etree._Element | None, list[tuple[etree._Element, int | None]]]:
        """Collect and organize paragraphs from textbox elements.

        Args:
            textbox_elements: List of textbox-related XML elements to process.

        Returns:
            A mapping from container element (or None) to a list of
            ``(paragraph_element, position)`` tuples.
        """
        # Elements, not their ``id()`` -- see ``processed_textbox_elements``.
        processed_paragraphs: set[etree._Element] = set()
        container_paragraphs: dict[
            etree._Element | None, list[tuple[etree._Element, int | None]]
        ] = {}

        for element in textbox_elements:
            # Skip if we've already processed this exact element
            if element in processed_paragraphs:
                continue

            tag_name = etree.QName(element).localname
            processed_paragraphs.add(element)

            # Handle paragraphs directly found (VML textboxes).
            # Skip any element inside mc:Fallback when mc:Choice carries the content.
            if tag_name == "p":
                if self._is_in_mc_fallback_with_choice_txbx(element):
                    continue

                # Find the containing textbox or shape element
                container_id = None
                for ancestor in element.iterancestors():
                    if any(ns in ancestor.tag for ns in ["textbox", "shape", "txbx"]):
                        container_id = ancestor
                        break

                if container_id not in container_paragraphs:
                    container_paragraphs[container_id] = []
                container_paragraphs[container_id].append(
                    (element, self._get_paragraph_position(element))
                )

            # Handle txbxContent elements (Word DrawingML / VML textboxes).
            # When Word saves a textbox under mc:AlternateContent it writes
            # an mc:Choice copy (DrawingML) *and* an mc:Fallback copy (VML)
            # with identical paragraphs.  Skip any element inside the Fallback
            # branch so that paragraphs are not collected twice.
            elif tag_name == "txbxContent":
                if self._is_in_mc_fallback_with_choice_txbx(element):
                    continue
                paragraphs = element.findall(".//w:p", namespaces=element.nsmap)
                container_id = element
                if container_id not in container_paragraphs:
                    container_paragraphs[container_id] = []

                for p in paragraphs:
                    if p not in processed_paragraphs:
                        processed_paragraphs.add(p)
                        container_paragraphs[container_id].append(
                            (p, self._get_paragraph_position(p))
                        )
            else:
                # Try to extract any paragraphs from unknown elements
                paragraphs = element.findall(".//w:p", namespaces=element.nsmap)
                container_id = element
                if container_id not in container_paragraphs:
                    container_paragraphs[container_id] = []

                for p in paragraphs:
                    if p not in processed_paragraphs:
                        processed_paragraphs.add(p)
                        container_paragraphs[container_id].append(
                            (p, self._get_paragraph_position(p))
                        )

        return container_paragraphs

    def _handle_textbox_content(
        self,
        textbox_elements: list[etree._Element],
        doc: DoclingDocument,
    ) -> list[RefItem]:
        """Process textbox content and add it to the document structure."""
        elem_ref: list[RefItem] = []
        level = self._get_level()
        # Create a textbox group to contain all text from the textbox
        textbox_group = doc.add_group(
            label=GroupLabel.SECTION,
            parent=self.parents[level - 1],
            name="textbox",
            content_layer=self.content_layer,
        )
        elem_ref.append(textbox_group.get_ref())
        # Set this as the current parent to ensure textbox content
        # is properly nested in document structure
        original_parent = self.parents[level]
        self.parents[level] = textbox_group

        # Collect and organize paragraphs
        container_paragraphs = self._collect_textbox_paragraphs(textbox_elements)

        # Process all paragraphs
        all_paragraphs = []

        # Sort paragraphs within each container, then process containers
        for paragraphs in container_paragraphs.values():
            # Sort by vertical position within each container
            sorted_container_paragraphs = sorted(
                paragraphs,
                key=lambda x: (
                    x[1] is None,
                    x[1] if x[1] is not None else float("inf"),
                ),
            )

            # Add the sorted paragraphs to our processing list
            all_paragraphs.extend(sorted_container_paragraphs)

        # Process all the paragraphs
        for p, _ in all_paragraphs:
            elem_ref.extend(self._handle_text_elements(p, doc))

            # Extract embedded images inside the text box
            tb_drawing_blip = self.blip_xpath_expr(p)
            tb_vml_images = self.vml_imagedata_xpath_expr(p)
            tb_drawingml_els = p.findall(".//w:drawing", namespaces=_OOXML_NAMESPACES)

            if tb_drawing_blip:
                pics = self._handle_pictures(tb_drawing_blip, doc)
                elem_ref.extend(pics)
            elif tb_vml_images:
                vml_pics = self._handle_vml_pictures(tb_vml_images, doc)
                elem_ref.extend(vml_pics)
            elif tb_drawingml_els:
                self._handle_drawingml(doc=doc, drawingml_els=tb_drawingml_els)

        # Restore original parent
        self.parents[level] = original_parent
        return elem_ref

    def _get_hidden_run_elements(self, element: BaseOxmlElement) -> set[etree._Element]:
        """Return the ``w:r`` elements of the hidden runs in ``element``.

        Only an element with an equation needs them, so for any other element
        the result is empty.
        """
        hidden: set[etree._Element] = set()
        if not self._uses_hidden_text or element.find(f".//{OMML_NS}oMath") is None:
            return hidden
        for p_el in element.iter(f"{_W_NS_CLARK}p"):
            paragraph = Paragraph(p_el, self.docx_obj)
            style_chain = self._get_style_chain(paragraph.style)
            for r_el in p_el.iter(f"{_W_NS_CLARK}r"):
                if self._is_hidden_run(Run(r_el, paragraph), style_chain):
                    hidden.add(r_el)
        return hidden

    def _handle_equations_in_text(self, element, text):
        only_texts = []
        only_equations = []
        texts_and_equations = []
        # ``text`` has no hidden text, so leave it out here too.
        hidden_runs = self._get_hidden_run_elements(element)

        # Collect oMath elements and text runs from the paragraph.
        # Use direct children iteration first; fall back to deep iteration
        # only if no oMath elements are found at the direct level.
        direct_omaths = [
            child
            for child in element
            if "oMath" in child.tag and "oMathPara" not in child.tag
        ]

        if direct_omaths:
            # Iterate direct children to preserve sibling order and avoid
            # processing nested oMath descendants of an already-converted node.
            for child in element:
                if "oMath" in child.tag and "oMathPara" not in child.tag:
                    latex_equation = str(oMath2Latex(child)).strip()
                    if len(latex_equation) > 0:
                        only_equations.append(
                            self.equation_bookends.format(EQ=latex_equation)
                        )
                        texts_and_equations.append(
                            self.equation_bookends.format(EQ=latex_equation)
                        )
                else:
                    # Collect text from non-math children (e.g. <w:r> runs)
                    for run in child.iter(f"{_W_NS_CLARK}r"):
                        if run not in hidden_runs:
                            run_text = _get_run_text(Run(run, None))
                            only_texts.append(run_text)
                            texts_and_equations.append(run_text)
        else:
            # Original deep-iteration fallback for nested oMath (e.g.
            # inside oMathPara or other wrapper elements).
            for subt in element.iter():
                if subt.tag == f"{_W_NS_CLARK}r" and subt not in hidden_runs:
                    run_text = _get_run_text(Run(subt, None))
                    only_texts.append(run_text)
                    texts_and_equations.append(run_text)
                elif "oMath" in subt.tag and "oMathPara" not in subt.tag:
                    latex_equation = str(oMath2Latex(subt)).strip()
                    if len(latex_equation) > 0:
                        only_equations.append(
                            self.equation_bookends.format(EQ=latex_equation)
                        )
                        texts_and_equations.append(
                            self.equation_bookends.format(EQ=latex_equation)
                        )

        if len(only_equations) < 1:
            return text, []

        if (
            re.sub(r"\s+", "", "".join(only_texts)).strip()
            != re.sub(r"\s+", "", text).strip()
        ):
            # If we are not able to reconstruct the initial raw text
            # do not try to parse equations and return the original
            return text, []

        # Insert equations into original text
        # This is done to preserve white space structure
        output_text = ""
        text_pos = 0

        for substr in texts_and_equations:
            if len(substr) == 0:
                continue
            if substr.startswith("<eq>"):
                # This is an equation - insert it directly
                output_text += substr
            else:
                # This is a text fragment - find it in original text
                pos = text.find(substr, text_pos)
                if pos >= 0:
                    output_text += substr
                    text_pos = pos + len(substr)
                else:
                    # Fallback: if not found, just append it
                    output_text += substr

        return output_text, only_equations

    def _create_or_reuse_parent(
        self,
        *,
        doc: DoclingDocument,
        prev_parent: NodeItem | None,
        paragraph_elements: list,
    ) -> NodeItem | None:
        return (
            doc.add_inline_group(parent=prev_parent, content_layer=self.content_layer)
            if len(paragraph_elements) > 1
            else prev_parent
        )

    def _handle_text_elements(
        self,
        element: BaseOxmlElement,
        doc: DoclingDocument,
        skip_empty_text: bool = False,
    ) -> list[RefItem]:
        elem_ref: list[RefItem] = []
        paragraph = Paragraph(element, self.docx_obj)
        if self.content_layer != ContentLayer.INVISIBLE and self._is_hidden_paragraph(
            paragraph
        ):
            # Word does not show it: keep it, like a hidden slide or sheet,
            # but out of the default exports.
            self._layer_around_hidden = self.content_layer
            self.content_layer = ContentLayer.INVISIBLE
            try:
                return self._handle_text_elements(element, doc, skip_empty_text)
            finally:
                self.content_layer = self._layer_around_hidden
                self._layer_around_hidden = None
        first_new_text = len(doc.texts)
        paragraph_elements = self._get_paragraph_elements(paragraph)
        text, equations = self._handle_equations_in_text(
            element=element, text=self._get_paragraph_text(paragraph)
        )

        if text is None:
            return elem_ref
        # Kept unstripped: code blocks preserve leading indentation.
        raw_paragraph_text = text
        text = text.strip()

        # Track the paragraph element for comment linking.
        para_element = element
        comment_ids = self._get_comment_ids_for_element(element)

        # Check if this paragraph contains a checkbox
        checkbox_label = self._get_checkbox_label(element)

        # Common styles for bullet and numbered lists.
        # "List Bullet", "List Number", "List Paragraph"
        # Identify whether list is a numbered list or not
        self._prev_sibling_is_code = isinstance(
            self._last_child_item(doc, self.parents[self._get_level() - 1]), CodeItem
        )
        p_style_id, p_level = self._get_label_and_level(paragraph)
        if not text and "Heading" in p_style_id:
            return elem_ref

        numid, ilevel = self._get_numId_and_ilvl(paragraph)

        if numid == 0:
            numid = None

        if self._apply_caption_numbering(paragraph_elements, numid, ilevel, p_style_id):
            numid = None
            ilevel = None

        # Handle lists
        if self._should_handle_as_list(numid, ilevel, p_style_id):
            # Check if this is actually a numbered list by examining the numFmt
            is_numbered = self._has_visible_numbering_format(numid, ilevel)
            left_indent = self._get_list_left_indent(paragraph, numid, ilevel)

            # If there are equations in the list item, handle them specially
            if len(equations) > 0:
                li = self._add_list_item_with_equations(
                    doc=doc,
                    numid=numid,
                    ilevel=ilevel,
                    left_indent=left_indent,
                    text=text,
                    equations=equations,
                    is_numbered=is_numbered,
                )
            else:
                li = self._add_list_item(
                    doc=doc,
                    numid=numid,
                    ilevel=ilevel,
                    left_indent=left_indent,
                    elements=paragraph_elements,
                    is_numbered=is_numbered,
                )
            elem_ref.extend(li)  # MUST BE REF!!!
            self._update_history(p_style_id, p_level, numid, ilevel)
            self._record_bookmarked_paragraph(element, doc, first_new_text, elem_ref)
            return elem_ref
        elif (
            self._prev_numid() is not None
            and p_style_id not in ["Title", "Heading"]
            and (numid is None or p_style_id == "Code")
        ):  # Close list. A Code paragraph after a list must close it even if it
            # carries a stray/inherited numId, then be re-parented at body level
            # by the Code branch below (otherwise it nests inside the ListGroup).
            # Lists nested by left indentation close with the outermost list,
            # whose group is the one cached below.
            nested_lists_before_clear = self.nested_lists.copy()
            self.last_numid = (
                self.nested_lists[0].outer_numid
                if self.nested_lists and self.level_at_new_list is not None
                else self._prev_numid()
            )
            self.nested_lists = []
            if text and text.strip():
                # Substantive body text breaks list continuity
                self._clear_list_group_cache()
            else:
                # Empty/whitespace paragraph — cache the group for potential reuse
                if (
                    self.level_at_new_list is not None
                    and self.level_at_new_list in self.parents
                ):
                    parent_item = self.parents.get(self.level_at_new_list)
                    if isinstance(parent_item, ListGroup):
                        self.last_list_group = parent_item
                        self.last_list_group_numid = self.last_numid
                        self.last_list_group_parent = self.parents.get(
                            self.level_at_new_list - 1
                        )
                        self._cached_list_state = _CachedListState(
                            parents=self.parents.copy(),
                            level_at_new_list=self.level_at_new_list,
                            level_start_ilevel=self.level_start_ilevel,
                            nested_lists=nested_lists_before_clear,
                            last_list_left_indent=self.last_list_left_indent,
                            prev_numid=self._prev_numid(),
                            prev_indent=self._prev_indent(),
                        )

            if self.level_at_new_list is not None:
                for key in range(len(self.parents)):
                    if key >= self.level_at_new_list:
                        self.parents[key] = None
                self.level = max(0, self.level_at_new_list - 1)
                self.level_at_new_list = None
            else:
                for key in range(len(self.parents)):
                    self.parents[key] = None
                self.level = 0

        if p_style_id in ["Title"]:
            for key in range(len(self.parents)):
                self.parents[key] = None
            # Same reason as for headings below: the parents stack is cleared here.
            self.level_at_new_list = None
            te = doc.add_text(
                parent=None,
                label=DocItemLabel.TITLE,
                text=text,
                content_layer=self.content_layer,
            )
            self.parents[0] = te
            elem_ref.append(te.get_ref())
            self._add_pending_targets_in_text(te, paragraph_elements, 0)
        elif "Heading" in p_style_id:
            # _add_heading clears the parents tail; reset list context so the
            # next list item opens fresh under this heading.
            self.level_at_new_list = None
            is_numbered_style = self._is_numbered_heading(paragraph)
            h1 = self._add_heading(
                doc, p_level, text, is_numbered_style, numid, ilevel, equations
            )
            elem_ref.extend(h1)
            # The heading is the only text item that _add_heading adds. Its
            # text can begin with a number that is not in the runs.
            for heading in doc.texts[first_new_text:]:
                self._add_pending_targets_in_text(
                    heading, paragraph_elements, len(heading.text) - len(text)
                )

        elif len(equations) > 0:
            # The paragraph's text without equations or hidden runs.
            if not self._get_paragraph_text(paragraph).strip() and len(text) > 0:
                # Standalone equation(s) — emit each as a separate formula
                level = self._get_level()
                parent = self.parents[level - 1]
                if len(equations) > 1:
                    for eq in equations:
                        eq_text = eq.replace("<eq>", "").replace("</eq>", "").strip()
                        if len(eq_text) > 0:
                            t1 = doc.add_text(
                                label=DocItemLabel.FORMULA,
                                parent=parent,
                                text=eq_text,
                                content_layer=self.content_layer,
                            )
                            elem_ref.append(t1.get_ref())
                else:
                    t1 = doc.add_text(
                        label=DocItemLabel.FORMULA,
                        parent=parent,
                        text=text.replace("<eq>", "").replace("</eq>", ""),
                        content_layer=self.content_layer,
                    )
                    elem_ref.append(t1.get_ref())
            else:
                # Inline equation
                level = self._get_level()
                inline_equation = doc.add_inline_group(
                    parent=self.parents[level - 1], content_layer=self.content_layer
                )
                elem_ref.append(inline_equation.get_ref())

                self._add_inline_equations_to_parent(
                    doc=doc,
                    parent=inline_equation,
                    text=text,
                    equations=equations,
                    elem_ref=elem_ref,
                )

        elif p_style_id == "Code" and not checkbox_label:
            # Code-styled checkboxes fall through to the text branch,
            # keeping their label.
            level = self._get_level()
            parent = self.parents[level - 1]
            code_text = raw_paragraph_text.rstrip()
            # Merge into the previous code block only when it is the parent's
            # last child (any intervening element breaks the block), the most
            # recent text item (a resumed list adds items without touching
            # this parent), and in the same content layer.
            last_item = self._last_child_item(doc, parent)
            merge_target = None if self._force_new_code_block else last_item
            if (
                isinstance(merge_target, CodeItem)
                and merge_target.content_layer == self.content_layer
                and doc.texts
                and doc.texts[-1] is merge_target
            ):
                if code_text:
                    joiner = "\n" * (self._pending_code_blank_lines + 1)
                    merge_target.text = f"{merge_target.text}{joiner}{code_text}"
                    merge_target.orig = f"{merge_target.orig}{joiner}{code_text}"
                    self._pending_code_blank_lines = 0
                    # Re-detect language on the full accumulated text; a single
                    # paragraph may be ambiguous while the combined block is not.
                    if merge_target.code_language is CodeLanguageLabel.UNKNOWN:
                        merge_target.code_language = detect_code_language(
                            merge_target.text
                        )
                else:
                    # Buffered: written only if more code follows, so a
                    # block never ends in blank lines.
                    self._pending_code_blank_lines += 1
                elem_ref.append(merge_target.get_ref())
                self._force_new_code_block = False
            elif text:
                # Start a new block, but never on a leading blank paragraph.
                self._pending_code_blank_lines = 0
                code_item = doc.add_code(
                    text=code_text,
                    orig=code_text,
                    parent=parent,
                    content_layer=self.content_layer,
                    code_language=detect_code_language(code_text),
                )
                elem_ref.append(code_item.get_ref())
                self._force_new_code_block = False
            # A blank that neither starts nor extends a block leaves the
            # barrier armed.

        else:
            self._end_list_on_body_text(text)
            elem_ref.extend(
                self._add_body_text_items(
                    doc=doc,
                    paragraph_elements=paragraph_elements,
                    checkbox_label=checkbox_label,
                    skip_empty_text=skip_empty_text,
                )
            )

        self._update_history(p_style_id, p_level, numid, ilevel)
        self._record_paragraph_items(para_element, elem_ref, comment_ids)
        self._record_bookmarked_paragraph(element, doc, first_new_text, elem_ref)
        return elem_ref

    def _record_paragraph_items(
        self,
        para_element: BaseOxmlElement,
        elem_ref: list[RefItem],
        comment_ids: set[str],
    ) -> None:
        """Record created items and comment links for a paragraph."""
        if elem_ref:
            self.paragraph_to_items[para_element] = elem_ref
            if comment_ids:
                self.paragraph_comment_map[para_element] = list(comment_ids)

    def _record_bookmarked_paragraph(
        self,
        element: BaseOxmlElement,
        doc: DoclingDocument,
        first_new_text: int,
        elem_ref: Sequence[RefItem],
    ) -> None:
        """Record the item made for a paragraph that holds a bookmark.

        This is the first text item that the paragraph added (a heading, a list
        item, a text), or the inline group around it when the paragraph became
        a group of runs. ``elem_ref`` gives the item that a paragraph extended
        without a new one, which is the code block of a continuation line.

        Args:
            element: The ``w:p`` element.
            doc: The DoclingDocument being constructed.
            first_new_text: The length of ``doc.texts`` before the paragraph.
            elem_ref: The references that the paragraph returns.
        """
        if element not in self._bookmarked_paragraph_items:
            return
        item: NodeItem | None = None
        if first_new_text < len(doc.texts):
            item = doc.texts[first_new_text]
            parent = item.parent.resolve(doc) if item.parent is not None else None
            if isinstance(parent, InlineGroup):
                item = parent
        elif elem_ref and isinstance(extended := elem_ref[-1].resolve(doc), DocItem):
            item = extended
        self._bookmarked_paragraph_items[element] = item

    def _add_body_text_items(
        self,
        doc: DoclingDocument,
        paragraph_elements: list,
        checkbox_label,
        skip_empty_text: bool,
    ) -> list[RefItem]:
        """Add ordinary paragraph text items under the current parent."""
        if checkbox_label and paragraph_elements:
            text, formatting, hyperlink = paragraph_elements[0]
            first = _with_run_text(
                paragraph_elements[0], self._clean_checkbox_symbols(text)
            )
            paragraph_elements = _trim_run_edges([first, *paragraph_elements[1:]]) or [
                ("", formatting, hyperlink)
            ]
        # Runs are already edge-trimmed: whitespace-only runs left are interior and significant.
        if skip_empty_text and not any(
            text.strip() for text, _, _ in paragraph_elements
        ):
            return []

        level = self._get_level()
        parent = self._create_or_reuse_parent(
            doc=doc,
            prev_parent=self.parents.get(level - 1),
            paragraph_elements=paragraph_elements,
        )
        elem_ref: list[RefItem] = []

        for text, formatting, hyperlink in paragraph_elements:
            text_item = doc.add_text(
                label=checkbox_label if checkbox_label else DocItemLabel.TEXT,
                parent=parent,
                text=text,
                formatting=formatting,
                hyperlink=_get_external_link(hyperlink),
                content_layer=self.content_layer,
            )
            self._add_pending_targets(text_item, hyperlink, 0)
            elem_ref.append(text_item.get_ref())

        return elem_ref

    def _add_heading(
        self,
        doc: DoclingDocument,
        curr_level: int | None,
        text: str,
        is_numbered_style: bool = False,
        numid: int | None = None,
        ilevel: int | None = None,
        equations: list[str] | None = None,
    ) -> list[RefItem]:
        elem_ref: list[RefItem] = []
        level = self._get_level()
        if isinstance(curr_level, int):
            if curr_level > level:
                # add invisible group
                for i in range(level, curr_level):
                    gr1 = doc.add_group(
                        parent=self.parents[i - 1],
                        label=GroupLabel.SECTION,
                        name=f"header-{i}",
                    )
                    elem_ref.append(gr1.get_ref())
                    self.parents[i] = gr1

            elif curr_level < level:
                # remove the tail
                for key in range(len(self.parents)):
                    if key >= curr_level:
                        self.parents[key] = None

            # Defense in depth: OOXML headings are 1-9.
            curr_level = min(max(1, curr_level), _MAX_HEADING_LEVEL)
            current_level = curr_level
            parent_level = curr_level - 1
            add_level = curr_level
        else:
            current_level = self.level
            parent_level = self.level - 1
            add_level = 1

        if is_numbered_style:
            unnumbered_text = text
            if add_level in self.numbered_headers:
                self.numbered_headers[add_level] += 1
            else:
                self.numbered_headers[add_level] = 1
            text = f"{self.numbered_headers[add_level]} {text}"

            # Reset deeper levels
            next_level = add_level + 1
            while next_level in self.numbered_headers:
                self.numbered_headers[next_level] = 0
                next_level += 1

            # Scan upper levels
            previous_level = add_level - 1
            while previous_level in self.numbered_headers:
                # MSWord convention: no empty sublevels
                # I.e., sub-sub section (2.0.1) without a sub-section (2.1)
                # is processed as 2.1.1
                if self.numbered_headers[previous_level] == 0:
                    self.numbered_headers[previous_level] += 1

                text = f"{self.numbered_headers[previous_level]}.{text}"
                previous_level -= 1

            # Make the heading counter available to numbering templates that
            # reference this same numId, such as "Table %1.%7". Preserve deeper
            # list counters: a heading between list items must not restart them.
            if numid is not None:
                heading_ilevel = ilevel if ilevel is not None else 0
                self.list_counters[(numid, heading_ilevel)] = self.numbered_headers[
                    add_level
                ]

                # Restart deeper counters whose numbering templates depend on
                # this heading level (e.g. "Tabell %1.%7"). Unrelated list
                # counters sharing the same numId should retain their state.
                heading_placeholder = re.compile(rf"%{heading_ilevel + 1}(?!\d)")
                for counter_numid, counter_ilevel in list(self.list_counters):
                    if counter_numid != numid or counter_ilevel <= heading_ilevel:
                        continue
                    counter_level = self._get_level_element(
                        counter_numid, counter_ilevel
                    )
                    lvl_text_element = (
                        counter_level.find("w:lvlText", namespaces=_OOXML_NAMESPACES)
                        if counter_level is not None
                        else None
                    )
                    lvl_text = (
                        lvl_text_element.get(self.XML_KEY)
                        if lvl_text_element is not None
                        else None
                    )
                    if lvl_text and heading_placeholder.search(lvl_text):
                        self.list_counters[(counter_numid, counter_ilevel)] = 0

                # A heading may seed a counter used by a later list template
                # with the same numId (e.g. "Tabell %1.%7"). Don't let the
                # first list item reset that shared numbering sequence.
                self.started_numids.add(numid)

                self._set_heading_counter(
                    numid, heading_ilevel, self.numbered_headers[add_level]
                )
                # Use the number from the w:lvlText of the level when it gives one.
                marker = self._build_heading_marker(numid, heading_ilevel)
                if marker is not None:
                    text = f"{marker} {unnumbered_text}".strip()

        hd = doc.add_heading(
            parent=self.parents[parent_level],
            text="" if equations else text,
            level=add_level,
            content_layer=self.content_layer,
        )
        self.parents[current_level] = hd
        elem_ref.append(hd.get_ref())
        if equations:
            inline_group = doc.add_inline_group(
                parent=hd, content_layer=self.content_layer
            )
            elem_ref.append(inline_group.get_ref())
            self._add_inline_equations_to_parent(
                doc=doc,
                parent=inline_group,
                text=text,
                equations=equations,
                elem_ref=elem_ref,
            )
        return elem_ref

    def _add_formatted_list_item(
        self,
        doc: DoclingDocument,
        elements: list,
        marker: str,
        enumerated: bool,
        level: int,
    ) -> list[RefItem]:
        elem_ref: list[RefItem] = []
        # This should not happen by construction
        if not isinstance(self.parents[level], ListGroup):
            _log.warning(
                "Parent element of the list item is not a ListGroup. The list item will be ignored."
            )
            return elem_ref
        if not elements:
            return elem_ref

        if len(elements) == 1:
            text, format, hyperlink = elements[0]
            if text:
                list_item = doc.add_list_item(
                    marker=marker,
                    enumerated=enumerated,
                    parent=self.parents[level],
                    text=text,
                    formatting=format,
                    hyperlink=_get_external_link(hyperlink),
                    content_layer=self.content_layer,
                )
                self._add_pending_targets(list_item, hyperlink, 0)
        else:
            new_item = doc.add_list_item(
                marker=marker,
                enumerated=enumerated,
                parent=self.parents[level],
                text="",
                content_layer=self.content_layer,
            )
            new_parent = doc.add_inline_group(
                parent=new_item, content_layer=self.content_layer
            )
            for text, format, hyperlink in elements:
                if text:
                    run_item = doc.add_text(
                        label=DocItemLabel.TEXT,
                        parent=new_parent,
                        text=text,
                        formatting=format,
                        hyperlink=_get_external_link(hyperlink),
                        content_layer=self.content_layer,
                    )
                    self._add_pending_targets(run_item, hyperlink, 0)
        return elem_ref

    def _add_list_item_with_marker(
        self,
        doc: DoclingDocument,
        elements: list,
        numid: int,
        ilevel: int,
        is_numbered: bool,
        level: int,
    ) -> None:
        """Resolve enumeration marker and add a formatted list item."""
        if is_numbered:
            self._get_list_counter(numid, ilevel)
            enum_marker = self._build_enum_marker(numid, ilevel)
        else:
            enum_marker = ""
        self._add_formatted_list_item(doc, elements, enum_marker, is_numbered, level)

    def _add_inline_equations_to_parent(
        self,
        *,
        doc: DoclingDocument,
        parent: NodeItem,
        text: str,
        equations: list[str],
        elem_ref: list[RefItem] | None = None,
    ) -> None:
        """Add text and inline equations as children of a parent element.

        This helper method splits text by equation markers and adds alternating
        TEXT and FORMULA elements as children of the given parent. This logic
        is shared between regular paragraphs, headings and list items with inline equations.

        Args:
            doc: The DoclingDocument being constructed.
            parent: The parent element (inline_group) to add children to.
            text: The paragraph text with equation placeholders (e.g., "<eq>formula</eq>").
            equations: List of equation strings with markers (e.g., ["<eq>A=B</eq>", ...]).
            elem_ref: Optional list to append created element references to.
        """
        runs: list[tuple[DocItemLabel, str]] = []
        text_tmp = text
        for eq in equations:
            if len(text_tmp) == 0:
                break

            split_text_tmp = text_tmp.split(eq.strip(), maxsplit=1)

            pre_eq_text = split_text_tmp[0]
            text_tmp = "" if len(split_text_tmp) == 1 else split_text_tmp[1]

            if len(pre_eq_text) > 0:
                runs.append((DocItemLabel.TEXT, pre_eq_text))
            runs.append(
                (DocItemLabel.FORMULA, eq.replace("<eq>", "").replace("</eq>", ""))
            )

        if len(text_tmp) > 0:
            runs.append((DocItemLabel.TEXT, text_tmp))

        # Trim the paragraph's outer edges only. The whitespace around an inline equation is a
        # significant run boundary (`$A=\pi r^{2}$ is the area formula`).
        if runs and runs[0][0] == DocItemLabel.TEXT:
            runs[0] = (DocItemLabel.TEXT, runs[0][1].lstrip())
        if runs and runs[-1][0] == DocItemLabel.TEXT:
            runs[-1] = (DocItemLabel.TEXT, runs[-1][1].rstrip())

        for label, run_text in runs:
            if label == DocItemLabel.TEXT and not run_text:
                continue
            item = doc.add_text(
                label=label,
                parent=parent,
                text=run_text,
                content_layer=self.content_layer,
            )
            if elem_ref is not None:
                elem_ref.append(item.get_ref())

    def _slot_for(self, word_ilevel: int) -> int:
        """Map a Word ``w:ilvl`` value to the internal parents-slot index.

        When a list starts at ``w:ilvl`` 0, the mapping is simply
        ``level_at_new_list + word_ilevel``.  When it starts at a higher
        level we must subtract the starting level so that the first item
        always lands at ``level_at_new_list``.

        Items shallower than the starting level (``word_ilevel <
        level_start_ilevel``, e.g. a resumed list whose first post-gap item
        sits at level 1 and later returns to level 0) are clamped to the list
        base so they stay inside the current list instead of mapping below it.

        Inside a list nested by left indentation (see
        ``_manage_list_structure``), levels are mapped from that nested list's
        own slot and starting level.
        """
        if self.nested_lists:
            nested = self.nested_lists[-1]
            return nested.slot + max(0, word_ilevel - nested.start_ilevel)
        return self.level_at_new_list + max(0, word_ilevel - self.level_start_ilevel)

    def _manage_list_structure(
        self,
        *,
        doc: DoclingDocument,
        numid: int,
        ilevel: int,
        left_indent: int = 0,
    ) -> tuple[list[RefItem], int]:
        """Manage list structure and return elem_ref and use_level.

        This helper method handles the list group creation and level management
        that is common to both regular list items and list items with equations.
        It determines whether to open a new list, continue an existing one, handle
        indentation changes, or close lists based on the numbering context.

        Contract with interleaved blocks: Word numbers list items continuously
        per ``w:numId``, so items sharing a numId belong to the same list even
        when paragraphs of a different numId (for example a bullet list placed
        between two ordered items) appear in between. Counters are therefore
        reset only the first time a numId is opened -- tracked in
        ``self.started_numids`` -- so a numId that reappears after an
        intervening block resumes its numbering instead of restarting at 1
        (see #3896).

        Word's multi-level list styles ("List Bullet 2", "List Number 2", ...)
        each have their own numId at ``w:ilvl`` 0 and differ only in their left
        indentation. So when an item of another numId follows an open list's
        item and has a larger left indentation, its list is nested under that
        item. A later item of another numId whose left indentation is no larger
        than that item's closes the nested list again and is placed as if it
        came right after that item.

        Args:
            doc: The DoclingDocument being constructed.
            numid: The numbering ID from the DOCX paragraph properties.
            ilevel: The indentation level from the DOCX paragraph properties.
            left_indent: The paragraph's effective left indentation in twips.

        Returns:
            A tuple containing the list of references to created list groups and
            the level at which the list item should be added.
        """
        elem_ref: list[RefItem] = []
        level = self._get_level()
        prev_numid = self._prev_numid()
        prev_indent = self._prev_indent()

        # If resuming a list across empty spacer paragraphs, restore the list hierarchy
        if self._cached_list_state is not None and self._can_reuse_list_group(
            numid, self.parents.get(level - 1)
        ):
            container = (
                self.last_list_group_parent
                if self.last_list_group_parent is not None
                else doc.body
            )
            trailing_empty: list[TextItem] = []
            can_resume = False
            for ref in reversed(container.children):
                item = ref.resolve(doc)
                if isinstance(item, TextItem) and not item.text.strip():
                    trailing_empty.append(item)
                    continue
                if item.self_ref == self.last_list_group.self_ref:
                    can_resume = True
                break
            if can_resume:
                for empty in trailing_empty:
                    self._deferred_empty_paragraphs[empty.self_ref] = empty
                cached = self._cached_list_state
                self.parents = cached.parents.copy()
                self.level_at_new_list = cached.level_at_new_list
                self.level_start_ilevel = cached.level_start_ilevel
                self.nested_lists = cached.nested_lists.copy()
                self.last_list_left_indent = cached.last_list_left_indent
                prev_numid = cached.prev_numid
                prev_indent = cached.prev_indent
                level = self._get_level()
                self._clear_list_group_cache()

        if (
            prev_numid is not None
            and prev_numid != numid
            and self.level_at_new_list is not None
            and isinstance(self.parents.get(level - 1), ListGroup)
        ):
            closed: _NestedList | None = None
            while (
                self.nested_lists
                and left_indent <= self.nested_lists[-1].outer_left_indent
            ):
                closed = self.nested_lists.pop()
            if closed is not None:  # Back out to the item it hangs from
                for k in self.parents:
                    if k >= closed.slot:
                        self.parents[k] = None
                level = self._get_level()
                prev_numid = closed.outer_numid
                prev_indent = closed.outer_ilevel
            elif left_indent > self.last_list_left_indent:  # Nest under the open item
                self.nested_lists.append(
                    _NestedList(
                        slot=level,
                        start_ilevel=ilevel,
                        outer_numid=prev_numid,
                        outer_ilevel=prev_indent,
                        outer_left_indent=self.last_list_left_indent,
                    )
                )

        if prev_numid is None or (
            prev_numid == numid and self.level_at_new_list is None
        ):  # Open new list
            self.level_at_new_list = level
            self.level_start_ilevel = ilevel
            self.nested_lists = []
            # Only reset counters the first time a numId is opened. A numId
            # that reappears after an intervening list of a different numId is
            # the same Word list resuming, and must keep its numbering.
            if numid not in self.started_numids:
                self._reset_list_counters_for_new_sequence(numid)
                self.started_numids.add(numid)

            list_gr = self._get_or_create_list_group(
                doc=doc,
                numid=numid,
                parent=self._sub_list_parent(doc, self.parents[level - 1]),
                elem_ref=elem_ref,
            )

            self.parents[level] = list_gr
            use_level = level
            self.last_numid = numid

        elif (
            prev_numid == numid
            and self.level_at_new_list is not None
            and prev_indent is not None
            and prev_indent < ilevel
        ):  # Open indented list
            for i in range(
                self._slot_for(prev_indent) + 1,
                self._slot_for(ilevel) + 1,
            ):
                list_gr1 = doc.add_list_group(
                    name="list",
                    parent=self._sub_list_parent(doc, self.parents.get(i - 1)),
                    content_layer=self._layer_around_hidden or self.content_layer,
                )
                self.parents[i] = list_gr1
                elem_ref.append(list_gr1.get_ref())
            use_level = self._slot_for(ilevel)

        elif (
            prev_numid == numid
            and self.level_at_new_list is not None
            and prev_indent is not None
            and ilevel < prev_indent
        ):  # Close list
            for k in self.parents:
                if k > self._slot_for(ilevel):
                    self.parents[k] = None
            use_level = self._slot_for(ilevel)

        elif prev_numid == numid and isinstance(self.parents.get(level - 1), ListGroup):
            # Continue existing list
            use_level = level - 1

        elif prev_numid != numid or not isinstance(
            self.parents.get(level - 1), ListGroup
        ):
            # New list sequence
            if self.level_at_new_list is not None:
                use_level = self._slot_for(ilevel)
                for k in list(self.parents.keys()):
                    if k > use_level:
                        self.parents[k] = None
            else:
                use_level = level
                self.level_at_new_list = use_level
                self.level_start_ilevel = ilevel
                self.nested_lists = []

            # Only reset counters the first time a numId is opened. A numId
            # that reappears after an intervening list of a different numId is
            # the same Word list resuming, and must keep its numbering.
            if numid not in self.started_numids:
                self._reset_list_counters_for_new_sequence(numid)
                self.started_numids.add(numid)

            list_gr = self._get_or_create_list_group(
                doc=doc,
                numid=numid,
                parent=self._sub_list_parent(doc, self.parents.get(use_level - 1)),
                elem_ref=elem_ref,
            )

            self.parents[use_level] = list_gr
            self.last_numid = numid
        else:
            use_level = level - 1

        self.last_list_left_indent = left_indent
        return elem_ref, use_level

    def _add_list_item(
        self,
        *,
        doc: DoclingDocument,
        numid: int,
        ilevel: int,
        left_indent: int,
        elements: list,
        is_numbered: bool = False,
    ) -> list[RefItem]:
        """Add a regular list item without inline equations.

        Args:
            doc: The DoclingDocument being constructed.
            numid: The numbering ID from the DOCX paragraph properties.
            ilevel: The indentation level from the DOCX paragraph properties.
            left_indent: The paragraph's effective left indentation in twips.
            elements: List of (text, formatting, hyperlink) tuples representing the paragraph content.
            is_numbered: Whether this is a numbered list (True) or bulleted list (False).

        Returns:
            List of references to created document elements.
        """
        if not elements:
            return []

        elem_ref, use_level = self._manage_list_structure(
            doc=doc, numid=numid, ilevel=ilevel, left_indent=left_indent
        )

        if is_numbered:
            self._get_list_counter(numid, ilevel)
            enum_marker = self._build_enum_marker(numid, ilevel)
        else:
            enum_marker = ""

        self._add_formatted_list_item(
            doc, elements, enum_marker, is_numbered, use_level
        )
        return elem_ref

    def _add_list_item_with_equations(
        self,
        *,
        doc: DoclingDocument,
        numid: int,
        ilevel: int,
        left_indent: int,
        text: str,
        equations: list[str],
        is_numbered: bool = False,
    ) -> list[RefItem]:
        """Add a list item that contains inline equations.

        This method handles list items with inline formulas by creating an inline_group
        structure similar to how non-list paragraphs with equations are handled. The text
        is split by equation markers, and alternating TEXT and FORMULA elements are added
        as children of the inline_group.

        Args:
            doc: The DoclingDocument being constructed.
            numid: The numbering ID from the DOCX paragraph properties.
            ilevel: The indentation level from the DOCX paragraph properties.
            left_indent: The paragraph's effective left indentation in twips.
            text: The paragraph text with equation placeholders (e.g., "<eq>formula</eq>").
            equations: List of equation strings with markers (e.g., ["<eq>A=B</eq>", ...]).
            is_numbered: Whether this is a numbered list (True) or bulleted list (False).

        Returns:
            List of references to created document elements.
        """
        elem_ref, use_level = self._manage_list_structure(
            doc=doc, numid=numid, ilevel=ilevel, left_indent=left_indent
        )

        if is_numbered:
            self._get_list_counter(numid, ilevel)
            enum_marker = self._build_enum_marker(numid, ilevel)
        else:
            enum_marker = ""

        if not isinstance(self.parents[use_level], ListGroup):
            _log.warning(
                "Parent element of the list item is not a ListGroup. The list item will be ignored."
            )
            return elem_ref

        list_item = doc.add_list_item(
            marker=enum_marker,
            enumerated=is_numbered,
            parent=self.parents[use_level],
            text="",
            content_layer=self.content_layer,
        )

        inline_group = doc.add_inline_group(
            parent=list_item,
            content_layer=self.content_layer,
        )

        self._add_inline_equations_to_parent(
            doc=doc,
            parent=inline_group,
            text=text,
            equations=equations,
        )

        return elem_ref

    @staticmethod
    def _group_cell_elements(
        group_name: str,
        doc: DoclingDocument,
        provs_in_cell: list[RefItem],
        docling_table: TableItem,
        content_layer: ContentLayer = ContentLayer.BODY,
    ) -> RefItem:
        group_element = doc.add_group(
            label=GroupLabel.UNSPECIFIED,
            name=group_name,
            parent=docling_table,
            content_layer=content_layer,
        )
        for prov in provs_in_cell:
            pr_item = prov.resolve(doc)
            item_parent = pr_item.parent.resolve(doc)
            # Runs stay in their inline group, which moves into the cell as a whole.
            if isinstance(item_parent, InlineGroup):
                pr_item = item_parent
                item_parent = pr_item.parent.resolve(doc)
            if pr_item.get_ref() in group_element.children:
                continue
            group_element.children.append(pr_item.get_ref())
            if pr_item.get_ref() in item_parent.children:
                item_parent.children.remove(pr_item.get_ref())
            pr_item.parent = group_element.get_ref()
        ref_for_rich_cell = group_element.get_ref()
        return ref_for_rich_cell

    @staticmethod
    def _unwrapped_children(
        parent: BaseOxmlElement, target: str
    ) -> list[BaseOxmlElement]:
        """Return the ``target`` elements under ``parent``, looking through wrappers.

        ``w:customXml`` and content controls (``w:sdt/w:sdtContent``) may wrap
        rows and cells. Elements inside them are returned in document order, as
        if they were direct children. Use this instead of python-docx accessors
        such as ``CT_Tbl.tr_lst`` and ``CT_Row.tc_lst``, which only see direct
        children.

        Args:
            parent: The element to search, or a wrapper inside it.
            target: The local name of the elements to return, e.g. ``"tc"``.

        Returns:
            The matching elements, with the wrappers unwrapped.
        """
        found: list[BaseOxmlElement] = []
        for child in parent:
            tag_name = etree.QName(child).localname
            if tag_name == target:
                found.append(child)
            elif tag_name == "customXml":
                found.extend(MsWordDocumentBackend._unwrapped_children(child, target))
            elif tag_name == "sdt":
                sdt_content = child.find(
                    "./w:sdtContent",
                    namespaces=_OOXML_NAMESPACES,
                )
                if sdt_content is not None:
                    found.extend(
                        MsWordDocumentBackend._unwrapped_children(sdt_content, target)
                    )
        return found

    @staticmethod
    def _row_cells(row_element: BaseOxmlElement) -> list[BaseOxmlElement]:
        """Return a row's ``w:tc`` cells in document order.

        Cells inside ``w:customXml`` or a content control, such as a date
        picker or a field bound to a document property, are included at their
        position in the row.

        Args:
            row_element: The ``w:tr`` element.

        Returns:
            The row's cells, with the wrappers unwrapped.
        """
        return MsWordDocumentBackend._unwrapped_children(row_element, "tc")

    def _handle_tables(
        self,
        element: BaseOxmlElement,
        doc: DoclingDocument,
    ) -> list[RefItem]:
        """Convert a ``w:tbl`` element into a Docling table.

        Cells are emitted in a single pass over the rows. A row may start late
        (``w:gridBefore``) or end early (``w:gridAfter``), so a cell's position
        within its row does not identify its layout-grid column; the grid column
        is therefore tracked explicitly while walking the row. A cell with
        ``vMerge="continue"`` holds no content of its own and instead extends the
        cell still open at the same grid column.

        Args:
            element: The ``w:tbl`` element to convert.
            doc: The DoclingDocument being constructed.

        Returns:
            References to the items created for this table.
        """
        elem_ref: list[RefItem] = []
        table: Table = Table(element, self.docx_obj)
        rows = [
            _Row(tr, table)
            for tr in MsWordDocumentBackend._unwrapped_children(element, "tr")
        ]
        num_rows = len(rows)
        # Some producers omit the grid or declare fewer columns than the rows use.
        grid = element.find(qn("w:tblGrid"))
        declared_cols = len(grid.findall(qn("w:gridCol"))) if grid is not None else 0
        max_row_cols = max(
            (
                row.grid_cols_before
                + sum(tc.grid_span for tc in self._row_cells(row._tr))
                + row.grid_cols_after
                for row in rows
            ),
            default=0,
        )
        num_cols = max(declared_cols, max_row_cols)
        _log.debug(f"Table grid with {num_rows} rows and {num_cols} columns")

        if num_rows == 1 and num_cols == 1:
            single_row_cells = MsWordDocumentBackend._row_cells(rows[0]._tr)
            if not single_row_cells:
                return elem_ref
            cell_element = _Cell(single_row_cells[0], table)
            # In case we have a table of only 1 cell, we consider it furniture
            # And proceed processing the content of the cell as though it's in the document body
            self._clear_list_group_cache()
            # Still a code-block boundary: outside code must not merge with
            # code inside the cell.
            self._force_new_code_block = True
            # Return the items made from the cell so that a container holding
            # this table (a rich table cell, a text box, a content control)
            # groups them inside itself instead of leaving them in the body.
            _, elem_ref = self._walk_linear(cell_element._element, doc)
            self._force_new_code_block = True
            return elem_ref

        data = TableData(num_rows=num_rows, num_cols=num_cols)
        self._close_list_before_table()
        level = self._get_level()
        docling_table = doc.add_table(
            data=data, parent=self.parents[level - 1], content_layer=self.content_layer
        )
        elem_ref.append(docling_table.get_ref())
        self._table_items[element] = docling_table

        open_cells: dict[int, TableCell] = {}
        for row_idx, row in enumerate(rows):
            grid_col = row.grid_cols_before
            for tc in MsWordDocumentBackend._row_cells(row._tr):
                if grid_col >= num_cols:
                    break
                col_span = tc.grid_span

                spanned = open_cells.get(grid_col)
                if tc.vMerge == ST_Merge.CONTINUE and spanned is not None:
                    spanned.end_row_offset_idx = row_idx + 1
                    spanned.row_span = (
                        spanned.end_row_offset_idx - spanned.start_row_offset_idx
                    )
                    grid_col += col_span
                    continue

                cell = _Cell(tc, table)
                cell_text = self._get_cell_text(cell)

                # Detect equations in cell text
                text, equations = self._handle_equations_in_text(
                    element=cell._element, text=cell_text
                )
                if len(equations) > 0:
                    text = text.replace("<eq>", "$").replace("</eq>", "$")

                provs_in_cell: list[RefItem] = []
                ref_for_rich_cell: RefItem | None = None
                rich_table_cell: bool = self._is_rich_table_cell(cell)

                if rich_table_cell:
                    with self._isolated_list_context():
                        _, provs_in_cell = self._walk_linear(cell._element, doc)
                _log.debug(f"Table cell {row_idx},{grid_col} rich? {rich_table_cell}")

                new_cell: TableCell
                if len(provs_in_cell) > 0:
                    # Cell has multiple elements, we need to group them
                    group_name = (
                        f"rich_cell_group_{len(doc.tables)}_{grid_col}_{row_idx}"
                    )
                    ref_for_rich_cell = MsWordDocumentBackend._group_cell_elements(
                        group_name,
                        doc,
                        provs_in_cell,
                        docling_table,
                        content_layer=self.content_layer,
                    )

                if rich_table_cell and ref_for_rich_cell is not None:
                    new_cell = RichTableCell(
                        text=text,
                        row_span=1,
                        col_span=col_span,
                        start_row_offset_idx=row_idx,
                        end_row_offset_idx=row_idx + 1,
                        start_col_offset_idx=grid_col,
                        end_col_offset_idx=grid_col + col_span,
                        column_header=row_idx == 0,
                        row_header=False,
                        ref=ref_for_rich_cell,  # points to an artificial group around children
                    )
                else:
                    new_cell = TableCell(
                        text=text,
                        row_span=1,
                        col_span=col_span,
                        start_row_offset_idx=row_idx,
                        end_row_offset_idx=row_idx + 1,
                        start_col_offset_idx=grid_col,
                        end_col_offset_idx=grid_col + col_span,
                        column_header=row_idx == 0,
                        row_header=False,
                    )

                doc.add_table_cell(table_item=docling_table, cell=new_cell)
                open_cells[grid_col] = new_cell
                grid_col += col_span
        return elem_ref

    def _has_blip(self, element: BaseOxmlElement) -> bool:
        """Check if a docx element holds any BLIP as a child.

        Args:
            element: a docx element

        Returns:
            Whether the element contains a BLIP as a direct child.
        """

        for item in element:
            if self.blip_xpath_expr(item):
                return True
            if item.findall(".//w:drawing", namespaces=_OOXML_NAMESPACES):
                return True

        return False

    def _has_textbox(self, element: BaseOxmlElement) -> bool:
        """Check if a docx element holds any textbox or shape text content."""
        return bool(_ANY_TEXTBOX_XPATH(element))

    def _is_rich_table_cell(self, cell: _Cell) -> bool:
        """Determine whether a docx cell should be parsed as a Docling RichTableCell.

        A docx cell can hold rich content and be parsed with a Docling RichTableCell.
        However, this requires walking through the lxml elements and creating
        node items. If the cell holds only plain text, a TableCell, the parsing
        is simpler and using a TableCell is preferred.

        Plain text means:
        - The cell has only one paragraph
        - The paragraph consists solely of runs with no run properties
          (no need of Docling formatting).
        - No other block-level elements are present inside the cell element.

        Args:
            cell: A docx cell

        Returns:
            Whether the docx cell should be parsed as RichTableCell
        """
        tc = cell._tc

        # must contain only one paragraph
        paragraphs = list(tc.iterchildren(f"{_W_NS_CLARK}p"))
        if len(paragraphs) > 1:
            return True

        # no other content
        allowed_tags = {"p", "tcPr"}  # paragraph or table-cell properties
        for child in tc:
            tag = child.tag.split("}")[-1]
            if tag not in allowed_tags:
                return True
        if self._has_blip(tc) or self._has_textbox(tc):
            return True

        # paragraph must contain runs with no run-properties
        for para in paragraphs:
            runs = list(para.iterchildren(f"{_W_NS_CLARK}r"))
            for rn in runs:
                item: Run = Run(rn, self.docx_obj)
                if item is not None:
                    fm = MsWordDocumentBackend._get_format_from_run(item)
                    if fm != Formatting():
                        return True

        # Walk a non-empty code-styled cell as rich content so it can emit a
        # CodeItem; the font fallback never fires inside cells.
        if paragraphs:
            first_para = Paragraph(paragraphs[0], self.docx_obj)
            if first_para.text.strip() and self._is_code_style(first_para.style):
                return True

        # A link to a bookmark needs a text item that holds its target.
        if any(self._has_bookmark_link(para) for para in paragraphs):
            return True

        # All checks passed: plain text only
        return False

    def _has_bookmark_link(self, element: BaseOxmlElement) -> bool:
        """Return True when text of a paragraph links to a bookmark of the document.

        The bookmark is in another paragraph, so the text gets a target when the
        paragraph becomes an item, see ``_get_bookmark_run_link``. A document
        without such a link in a table cell keeps its plain cells.

        Args:
            element: The ``w:p`` element of the paragraph.
        """
        if not self._bookmark_paragraphs:
            return False
        anchor = f"{_W_NS_CLARK}anchor"
        nodes = element.iter(f"{_W_NS_CLARK}r", f"{_W_NS_CLARK}hyperlink")
        if not any(
            node in self._field_links or node.get(anchor) in self._bookmark_paragraphs
            for node in nodes
        ):
            return False
        # The candidate can still give no link, e.g. a hyperlink with a relationship.
        content = self._get_paragraph_content(Paragraph(element, self.docx_obj))
        return any(
            isinstance(link, _BookmarkLink) and text.strip()
            for text, _format, link in content
        )

    def _get_image_from_relationship(
        self, element: Any, rel_attr: str, image_type: str = "image"
    ) -> bytes | None:
        """Get image data from a relationship ID.

        Args:
            element: The XML element containing the relationship reference
            rel_attr: The attribute name for the relationship ID
            image_type: Type of image for warning messages

        Returns:
            Image data as bytes, or None if not found or external
        """
        image_data: bytes | None = None
        rId = element.get(rel_attr)
        active_part = getattr(self, "current_part", self.docx_obj.part)
        if rId and rId in active_part.rels:
            rel = active_part.rels[rId]
            if rel.is_external:
                warnings.warn(
                    f"Skipping external {image_type} reference: {rel.target_ref}",
                    UserWarning,
                    stacklevel=2,
                )
                return None
            # Access the image part using the relationship ID
            image_part = rel.target_part
            image_data = image_part.blob  # Get the binary image data
        return image_data

    def _add_picture_to_doc(
        self,
        doc: DoclingDocument,
        parent: NodeItem | None,
        pil_image: Image.Image | None,
        is_spacer: bool = False,
    ) -> RefItem:
        """Add a picture element to the document.

        Args:
            doc: The DoclingDocument being constructed
            parent: Parent node for the picture
            pil_image: PIL Image object, or None for placeholder
            is_spacer: Flag indicating whether the parsed image is a layout spacer artifact to be excluded

        Returns:
            Reference to the added picture element
        """
        target_layer = ContentLayer.INVISIBLE if is_spacer else self.content_layer
        if pil_image is not None:
            p = doc.add_picture(
                parent=parent,
                image=ImageRef.from_pil(image=pil_image, dpi=72),
                caption=None,
                content_layer=target_layer,
            )
        else:
            p = doc.add_picture(
                parent=parent,
                caption=None,
                content_layer=target_layer,
            )
        return p.get_ref()

    def _convert_elements_via_docx(
        self, elements: Any | list[Any], element_tag: str | list[str] | None = None
    ) -> Image.Image | None:
        """Convert XML element(s) to image by rendering through DOCX->PDF->PNG.

        This method creates a temporary DOCX with the specified element(s),
        converts it to PDF using LibreOffice, then renders to PNG.

        Args:
            elements: Single XML element or list of elements to convert
            element_tag: Tag name(s) to look for in parent hierarchy when processing a
                single element. If None, elements are added directly without searching
                for parent.

        Returns:
            PIL Image object, or None if conversion failed
        """
        # Initialize converter if needed
        if (
            self.docx_to_pdf_converter is None
            and self.docx_to_pdf_converter_init is False
        ):
            self.docx_to_pdf_converter = get_docx_to_pdf_converter()
            self.docx_to_pdf_converter_init = True

        if self.docx_to_pdf_converter is None:
            return None

        try:
            # Loaded once per backend instance; del body[:] clears cheaply on every call.
            if self._empty_docx_template is None:
                self._empty_docx_template = self.load_msword_file(
                    self.path_or_stream,
                    self.document_hash,
                    self._archive_limits,
                )
            render_doc = self._empty_docx_template
            body = render_doc._element.body
            del body[:]

            # Populate the now-empty body with the element(s) to render.
            new_para = render_doc.add_paragraph()
            new_r = new_para.add_run()

            # Handle list of elements (e.g., multiple DrawingML elements)
            if isinstance(elements, list):
                for elem in elements:
                    new_r._r.append(deepcopy(elem))
            else:
                # Handle single element - find parent if element_tag specified
                if element_tag is not None:
                    if isinstance(element_tag, str):
                        element_tag = [element_tag]

                    parent_elem = elements
                    while parent_elem is not None:
                        tag = etree.QName(parent_elem).localname
                        if tag in element_tag:
                            new_r._r.append(deepcopy(parent_elem))
                            break
                        parent_elem = parent_elem.getparent()

                    if parent_elem is None:
                        return None
                else:
                    # Add element directly
                    new_r._r.append(deepcopy(elements))

            # Convert DOCX->PDF->PNG
            pil_image = get_pil_from_dml_docx(
                render_doc, converter=self.docx_to_pdf_converter
            )
            return pil_image
        except Exception as e:
            _log.debug(f"Element conversion via DOCX failed: {e}")
            return None

    def _handle_pictures(
        self, drawing_blip: Any, doc: DoclingDocument
    ) -> list[RefItem]:
        """Handle DrawingML pictures with blip elements."""
        elem_ref: list[RefItem] = []
        if drawing_blip:
            level = self._get_level()
            parent: NodeItem | None = (
                self.parents[level - 1]
                if len(drawing_blip) == 1
                else doc.add_group(
                    label=GroupLabel.PICTURE_AREA,
                    parent=self.parents[level - 1],
                    content_layer=self.content_layer,
                )
            )
            for image in drawing_blip:
                image_data = self._get_image_from_relationship(
                    image,
                    f"{{{_R_NS}}}embed",
                    "image",
                )
                pil_image: Image.Image | None = None
                # LibreOffice can still draw a metafile, or a known picture
                # format that Pillow cannot decode. Other data, for example
                # PostScript, is skipped.
                can_render = False

                if image_data is None:
                    _log.warning("Warning: image cannot be found")
                else:
                    try:
                        pil_image = normalize_image_for_png(
                            open_image(image_data, PICTURE_IMAGE_FORMATS)
                        )
                        # Try to ensure the image is usable by converting to PNG
                        # This will fail for WMF/EMF files that PIL can't render
                        test_bytes = BytesIO()
                        pil_image.save(test_bytes, format="PNG")
                        test_bytes.seek(0)
                        pil_image = Image.open(test_bytes, formats=["PNG"])
                    except (
                        Image.DecompressionBombError,
                        UnidentifiedImageError,
                        OSError,
                        ValueError,
                    ) as e:
                        # Pillow 13 reports truncated PNG chunks as ValueError.
                        _log.warning(f"Warning: image cannot be loaded by Pillow: {e}")
                        pil_image = None
                        can_render = is_known_picture(image_data) or not isinstance(
                            e, UnidentifiedImageError
                        )

                if pil_image is None and image is not None and can_render:
                    _log.debug(
                        "Direct PIL loading failed, trying DOCX conversion via LibreOffice"
                    )
                    pil_image = self._convert_elements_via_docx(
                        image, ["drawing", "pict"]
                    )

                is_spacer = self._is_invisible_spacer(pil_image)
                elem_ref.append(
                    self._add_picture_to_doc(
                        doc, parent, pil_image, is_spacer=is_spacer
                    )
                )

        return elem_ref

    def _handle_vml_pictures(
        self, vml_imagedatas: Any, doc: DoclingDocument
    ) -> list[RefItem]:
        """Handle VML (Vector Markup Language) images.

        VML images are legacy format images often used for embedded objects like Visio
        drawings, charts, etc. They use v:imagedata elements instead of a:blip
        elements.

        For EMF/WMF formats that PIL cannot render, we use the same approach as
        DrawingML: create a temporary DOCX with the VML element, convert to PDF via
        LibreOffice, then render to PNG.

        Args:
            vml_imagedatas: List of v:imagedata elements
            doc: The DoclingDocument being constructed

        Returns:
            List of RefItem references to the added picture elements
        """
        elem_ref: list[RefItem] = []
        if vml_imagedatas:
            level = self._get_level()
            parent: NodeItem | None = (
                self.parents[level - 1]
                if len(vml_imagedatas) == 1
                else doc.add_group(
                    label=GroupLabel.PICTURE_AREA,
                    parent=self.parents[level - 1],
                    content_layer=self.content_layer,
                )
            )
            for imagedata in vml_imagedatas:
                image_data = self._get_image_from_relationship(
                    imagedata,
                    f"{{{_R_NS}}}id",
                    "VML image",
                )
                pil_image: Image.Image | None = None
                can_render = False

                if image_data is None:
                    _log.warning("Warning: VML image cannot be found")
                else:
                    try:
                        pil_image = normalize_image_for_png(
                            open_image(image_data, PICTURE_IMAGE_FORMATS)
                        )
                        test_bytes = BytesIO()
                        pil_image.save(test_bytes, format="PNG")
                        test_bytes.seek(0)
                        pil_image = Image.open(test_bytes, formats=["PNG"])
                    except Exception as e:
                        _log.debug(f"Direct PIL loading failed: {e}")
                        pil_image = None
                        # LibreOffice can still draw a metafile, or a known
                        # picture format that Pillow cannot decode. Other
                        # data, for example PostScript, is skipped.
                        can_render = is_known_picture(image_data) or not isinstance(
                            e, UnidentifiedImageError
                        )
                        if not can_render:
                            _log.warning(
                                "Warning: VML image cannot be loaded by Pillow."
                            )

                    if pil_image is None and can_render:
                        pil_image = self._convert_elements_via_docx(
                            imagedata, ["object", "pict"]
                        )
                        if pil_image is None:
                            _log.warning(
                                "Warning: VML image cannot be loaded. "
                                "Install LibreOffice for better VML/EMF/WMF support."
                            )

                is_spacer = self._is_invisible_spacer(pil_image)
                elem_ref.append(
                    self._add_picture_to_doc(
                        doc, parent, pil_image, is_spacer=is_spacer
                    )
                )

        return elem_ref

    def _handle_drawingml(self, doc: DoclingDocument, drawingml_els: Any):
        """Handle DrawingML elements by converting to image via DOCX->PDF->PNG.

        Blip-less DrawingML shapes (e.g., SmartArt, WordprocessingML shapes) need
        to be rendered through LibreOffice to extract as images. Native charts are
        handled separately by the _handle_chart method.

        Args:
            doc: The DoclingDocument being constructed
            drawingml_els: List of DrawingML elements to process
        """
        level = self._get_level()
        parent = self.parents[level - 1]

        try:
            pil_image = self._convert_elements_via_docx(drawingml_els, element_tag=None)
            if pil_image is None:
                raise UnidentifiedImageError

            is_spacer = self._is_invisible_spacer(pil_image)
            self._add_picture_to_doc(doc, parent, pil_image, is_spacer=is_spacer)

        except (UnidentifiedImageError, OSError):
            _log.warning("Warning: DrawingML image cannot be loaded by Pillow")
            self._add_picture_to_doc(doc, parent, None)

        return

    def _is_chart_drawing(self, drawing_el: Any) -> bool:
        """Return True when a ``w:drawing`` embeds a native chart.

        A charted drawing holds a graphic frame whose ``c:chart`` element
        references a ``word/charts/chartN.xml`` part (rather than an ``a:blip``
        image or a shape).
        """
        return drawing_el.find(".//c:chart", namespaces=_OOXML_NAMESPACES) is not None

    def _resolve_chart_root(self, drawing_el: Any) -> Any | None:
        """Resolve a charted ``w:drawing`` to the root of its chart part.

        The drawing's ``c:chart@r:id`` is a relationship into the main document
        part; we follow it to the ``chartN.xml`` payload and parse it with the
        hardened XML parser. Returns None when the relationship or payload is
        missing or malformed.
        """
        chart_ref = drawing_el.find(".//c:chart", namespaces=_OOXML_NAMESPACES)
        if chart_ref is None:
            return None
        rid = chart_ref.get(f"{{{_OOXML_NAMESPACES['r']}}}id")
        if not rid:
            return None
        try:
            part = self.docx_obj.part.related_parts[rid]
        except KeyError:
            _log.debug("chart relationship %r not found in document part", rid)
            return None
        try:
            chart_root = etree.fromstring(part.blob, parser=_SAFE_XML_PARSER)
        except etree.XMLSyntaxError:
            _log.debug("could not parse chart part for relationship %r", rid)
            return None
        _strip_xml_comment_nodes(chart_root)
        return chart_root

    def _classify_chart(self, chart_root: Any) -> PictureClassificationLabel:
        """Classify a chart from the first plot element under ``c:plotArea``.

        The plot element name (``barChart``, ``lineChart``, ``pieChart``, ...) is
        mapped to a docling classification label; unknown or combination charts
        fall back to OTHER_CHART.
        """
        plot_area = chart_root.find(".//c:plotArea", namespaces=_OOXML_NAMESPACES)
        if plot_area is not None:
            for child in plot_area:
                label = _CHART_TAGNAME_TO_CLASSIFICATION.get(
                    etree.QName(child).localname
                )
                if label is not None:
                    return label
        return PictureClassificationLabel.OTHER_CHART

    @staticmethod
    def _chart_cell_text(value: str | None) -> str:
        """Format a cached chart value as cell text.

        Numeric cache values (``c:numCache``) round-trip through float so they
        read like the source data (``"4.4000000000000004"`` -> ``"4.4"``,
        ``"2"`` -> ``"2"``). Non-numeric labels are returned unchanged; None
        becomes an empty string.
        """
        if value is None:
            return ""
        try:
            number = float(value)
        except (TypeError, ValueError):
            return value
        if number.is_integer():
            return str(int(number))
        return str(number)

    def _read_chart_cache(
        self, node: Any | None, max_rows: int, *, warn: bool = True
    ) -> list[str]:
        """Read the cached ``c:pt`` values under a chart data source.

        Handles both cached references (``c:numCache``/``c:strCache``) and inline
        literals (``c:numLit``/``c:strLit``). Points are indexed by ``@idx`` and
        gaps are filled with empty strings so every series aligns to the same rows.
        Only numeric caches are normalized; string caches keep their spelling.
        The list is sized by the points that are present and holds at most
        ``max_rows`` entries; the declared ``c:ptCount`` is not used (see
        ``chart_points_to_list``).
        """
        if node is None:
            return []
        ns = _OOXML_NAMESPACES
        cache = None
        for tag in ("numCache", "strCache", "numLit", "strLit"):
            cache = node.find(f".//c:{tag}", namespaces=ns)
            if cache is not None:
                break
        if cache is None:
            return []

        numeric = etree.QName(cache).localname in ("numCache", "numLit")
        points: dict[int, str] = {}
        for pt in cache.findall("c:pt", namespaces=ns):
            try:
                idx = int(pt.get("idx", "0"))
            except ValueError:
                continue
            value = pt.find("c:v", namespaces=ns)
            text = (value.text or "") if value is not None else ""
            points[idx] = self._chart_cell_text(text) if numeric else text
        return chart_points_to_list(points, max_rows, warn=warn)

    def _chart_series_name(self, series: Any) -> str:
        """Return a chart series' name from its ``c:tx`` (cached ref or literal)."""
        tx = series.find("c:tx", namespaces=_OOXML_NAMESPACES)
        if tx is None:
            return ""
        cached = self._read_chart_cache(tx, max_rows=1, warn=False)
        if cached:
            return cached[0]
        literal = tx.find("c:v", namespaces=_OOXML_NAMESPACES)
        return (literal.text or "") if literal is not None else ""

    def _chart_title_text(self, chart_root: Any) -> str | None:
        """Extract the chart's title text, or None when it has no title.

        A chart title is DrawingML rich text (``a:t`` runs) under ``c:chart/
        c:title``; some charts instead reference a cell, cached in a ``c:strRef``.
        """
        ns = _OOXML_NAMESPACES
        chart = chart_root.find("c:chart", namespaces=ns)
        if chart is None:
            return None
        title = chart.find("c:title", namespaces=ns)
        if title is None:
            return None
        runs = [t.text for t in title.findall(".//a:t", namespaces=ns) if t.text]
        text = "".join(runs).strip()
        if not text:
            cached = self._read_chart_cache(title, max_rows=1, warn=False)
            text = cached[0].strip() if cached else ""
        return text or None

    def _chart_to_table_data(self, chart_root: Any) -> TableData | None:
        """Reconstruct a chart's underlying data grid as a TableData.

        Layout produced (categories down the first column, one column per series):

            | <blank> | <series 0 name> | <series 1 name> | ...
            | cat_0   | val_0,0         | val_1,0         | ...
            | cat_1   | val_0,1         | val_1,1         | ...

        The plotted numbers and labels come from each series' inline cache
        (``c:numCache``/``c:strCache``), so no workbook reference resolution is
        needed. Scatter charts use ``c:xVal``/``c:yVal`` in place of ``c:cat``/
        ``c:val``. ``build_chart_table`` lays the table out, so it has the same
        size limit as the charts of the other backends.

        Args:
            chart_root: The parsed root of a ``chartN.xml`` part.

        Returns:
            A TableData, or None if the chart exposes no usable series or no
            populated data row.
        """
        ns = _OOXML_NAMESPACES
        series_list = chart_root.findall(".//c:ser", namespaces=ns)
        if not series_list:
            return None
        max_rows = max_chart_data_rows(1 + len(series_list))

        category_levels: list[list[str]] = []
        categories: list[str] = []
        for series in series_list:
            cat = series.find("c:cat", namespaces=ns)
            category_levels = read_chart_category_levels(cat, max_rows)
            if category_levels:
                break
            if cat is None:
                cat = series.find("c:xVal", namespaces=ns)
            resolved = self._read_chart_cache(cat, max_rows)
            if resolved:
                categories = resolved
                break

        columns: list[tuple[str, list[str]]] = []
        for series in series_list:
            val = series.find("c:val", namespaces=ns)
            if val is None:
                val = series.find("c:yVal", namespaces=ns)
            values = self._read_chart_cache(val, max_rows)
            columns.append((self._chart_series_name(series), values))

        if category_levels:
            return build_chart_grid([("", level) for level in category_levels], columns)
        return build_chart_table(categories, columns)

    def _render_chart_image(self, drawing_el: Any) -> Image.Image | None:
        """Render a charted drawing to an image via LibreOffice.

        Reuses the shared DOCX->PDF->PNG path, isolating just the chart drawing.
        Returns None (and warns once) when LibreOffice is unavailable or the
        render fails, so the chart still keeps its classification and data.
        """
        image = self._convert_elements_via_docx([drawing_el], element_tag=None)
        if image is None and self.display_drawingml_warning:
            _log.warning(_CHART_RENDER_HINT)
            self.display_drawingml_warning = False
        return image

    def _handle_chart(self, doc: DoclingDocument, chart_el: Any) -> RefItem | None:
        """Add a native chart drawing as a classified PictureItem with its data.

        The chart becomes a PictureItem whose meta carries (a) the chart-type
        classification and (b) the chart's plotted numbers reconstructed as a
        TableData — both derived from the chart part without LibreOffice. The
        chart title, if any, becomes the picture caption. When
        ``render_chart_images`` is enabled and LibreOffice is available, a
        rendered image is attached; on any failure the picture keeps its
        classification and data without an image.

        Args:
            doc: The DoclingDocument being constructed.
            chart_el: The ``w:drawing`` element embedding the chart.

        Returns:
            A reference to the added picture, or None if it could not be added.
        """
        level = self._get_level()
        parent = self.parents[level - 1]

        chart_root = self._resolve_chart_root(chart_el)
        classification: PictureClassificationLabel | None = None
        table_data: TableData | None = None
        caption_text: str | None = None
        if chart_root is not None:
            classification = self._classify_chart(chart_root)
            table_data = self._chart_to_table_data(chart_root)
            caption_text = self._chart_title_text(chart_root)

        render_charts = (
            isinstance(self.options, MsWordBackendOptions)
            and self.options.render_chart_images
        )
        image_ref = None
        if render_charts:
            chart_image = self._render_chart_image(chart_el)
            if chart_image is not None:
                image_ref = ImageRef.from_pil(image=chart_image, dpi=72)

        caption_item = (
            doc.add_text(
                label=DocItemLabel.CAPTION,
                text=caption_text,
                parent=parent,
                content_layer=self.content_layer,
            )
            if caption_text
            else None
        )
        picture = doc.add_picture(
            parent=parent,
            image=image_ref,
            caption=caption_item,
            content_layer=self.content_layer,
        )
        if classification is not None:
            picture.meta = PictureMeta(
                classification=PictureClassificationMetaField(
                    predictions=[
                        PictureClassificationPrediction(class_name=classification)
                    ]
                ),
                tabular_chart=(
                    TabularChartMetaField(chart_data=table_data)
                    if table_data is not None
                    else None
                ),
            )
        return picture.get_ref()

    def _add_header_footer(self, docx_obj: DocxDocument, doc: DoclingDocument) -> None:
        """Add section headers and footers.

        Headers and footers are added in the furniture content and only the text paragraphs
        are parsed. The paragraphs are attached to a single group item for the header or the
        footer. Every section is visited; a header/footer definition that is inherited
        ("linked to previous") from an already-emitted section is skipped so it is not
        duplicated. Sections with different_first_page_header_footer contribute both their
        first-page and their regular header/footer, since both are actually used.
        When the document enables even/odd headers (``evenAndOddHeaders``), the
        even-page header/footer of every section is visited as well.

        Args:
            docx_obj: A docx Document object to be parsed.
            doc: A DoclingDocument object to add the header and footer from docx_obj.
        """
        current_layer = self.content_layer
        base_parents = dict(self.parents)
        base_level = self.level
        self.content_layer = ContentLayer.FURNITURE

        txbx_xpath = etree.XPath(
            ".//w:txbxContent|.//v:textbox//w:p|.//wps:txbx//w:p|.//a:p//a:t",
            namespaces=_OOXML_NAMESPACES,
        )
        emitted_partnames: set[str] = set()

        def _add_hdr_ftr_part(part, name: str) -> None:
            resolved_part = part.part
            partname = str(resolved_part.partname)
            if partname in emitted_partnames:
                return
            emitted_partnames.add(partname)

            # python-docx ``Paragraph.text`` skips ``w:sym``, so check for it too
            par = [
                p for p in part.paragraphs if p.text.strip() or p._p.xpath(".//w:sym")
            ]
            tables = part.tables
            has_blip = self._has_blip(part._element)
            has_txbx = len(txbx_xpath(part._element)) > 0

            if not (par or tables or has_blip or has_txbx):
                return

            # A header/footer part is parsed in isolation: reset the whole heading
            # hierarchy first, otherwise a heading left over from the body (whose
            # level is still "open") silently steals this content instead of the
            # group below, since _get_level() picks the first open level, not
            # necessarily level 0.
            for i in range(-1, self.max_levels):
                self.parents[i] = None
            self.level = 0
            # Likewise, lists nested by left indentation in the body end here.
            self.nested_lists = []

            self.parents[0] = doc.add_group(
                label=GroupLabel.SECTION,
                name=name,
                content_layer=self.content_layer,
            )
            # Each header/footer part is its own code-block scope.
            self._force_new_code_block = True
            self._pending_code_blank_lines = 0
            self.current_part = resolved_part
            self._walk_linear(part._element, doc)
            self.current_part = self.docx_obj.part

        # Even-page headers/footers are only used when the document settings enable
        # <w:evenAndOddHeaders/>; otherwise the even part is ignored by Word.
        use_even_pages = docx_obj.settings.odd_and_even_pages_header_footer

        for section in docx_obj.sections:
            if section.different_first_page_header_footer:
                _add_hdr_ftr_part(section.first_page_header, "page header")
            _add_hdr_ftr_part(section.header, "page header")
            if use_even_pages:
                _add_hdr_ftr_part(section.even_page_header, "page header")

            if section.different_first_page_header_footer:
                _add_hdr_ftr_part(section.first_page_footer, "page footer")
            _add_hdr_ftr_part(section.footer, "page footer")
            if use_even_pages:
                _add_hdr_ftr_part(section.even_page_footer, "page footer")

        self._force_new_code_block = True
        self._pending_code_blank_lines = 0
        self.content_layer = current_layer
        self.parents = base_parents
        self.level = base_level

    def _add_footnotes_and_endnotes(
        self, docx_obj: DocxDocument, doc: DoclingDocument
    ) -> None:
        """Add footnote and endnote body text to the furniture layer.

        A footnote/endnote reference in the body (``w:footnoteReference``/
        ``w:endnoteReference``) carries no text of its own - python-docx's
        ``Run.text`` only concatenates ``w:t`` nodes, so a run containing one of
        these references contributes an empty string. The actual body text lives
        in a separate ``word/footnotes.xml``/``word/endnotes.xml`` part that
        python-docx has no high-level model for (unlike headers/footers); without
        reading it directly here, that content is silently dropped.

        Each note's body becomes its own ``FOOTNOTE`` item in the furniture layer,
        the same layer headers/footers use: available to callers, out of the
        reading order by default. Separator/continuation-separator placeholders
        (present in every Word-authored document, holding no user content) are
        skipped.

        The note body is read with the same paragraph reader the body uses, so
        text inside an inline wrapper (a tracked insertion, a content control)
        and text inside a table is kept as well.

        Args:
            docx_obj: A docx Document object to be parsed.
            doc: A DoclingDocument object to add the footnotes/endnotes to.
        """
        skip_types = {"separator", "continuationSeparator", "continuationNotice"}
        note_parts = {
            DOCX_RT.FOOTNOTES: "footnote",
            DOCX_RT.ENDNOTES: "endnote",
        }

        for reltype, tag_name in note_parts.items():
            matches = [
                rel for rel in docx_obj.part.rels.values() if rel.reltype == reltype
            ]
            if not matches:
                continue
            try:
                root = docx_parse_xml(matches[0].target_part.blob)
            except Exception:
                _log.warning(f"Failed to parse {tag_name}s part")
                continue
            _strip_xml_comment_nodes(root)
            # python-docx does not load this part as XML, so it was not scanned.
            self._scan_field_links(root)

            # Hyperlink relationships of a note live in the note part.
            self.current_part = matches[0].target_part
            try:
                for note in root.findall(f"{_W_NS_CLARK}{tag_name}"):
                    if note.get(f"{_W_NS_CLARK}type") not in skip_types:
                        self._add_note(note, docx_obj, doc)
            finally:
                self.current_part = docx_obj.part

    def _add_note(
        self, note: BaseOxmlElement, docx_obj: DocxDocument, doc: DoclingDocument
    ) -> None:
        """Add one footnote/endnote body as a ``FOOTNOTE`` item.

        A note with a hyperlink becomes an inline group of ``FOOTNOTE`` items,
        so that each linked span keeps its target. A link to a bookmark of the
        document does not split the text of a note.
        """
        # A note has no layer per paragraph, so hidden ones are left out.
        paragraphs = [
            paragraph
            for paragraph in (
                Paragraph(p_elm, docx_obj)
                for p_elm in note.findall(f".//{_W_NS_CLARK}p")
            )
            if not self._is_hidden_paragraph(paragraph)
            and self._get_paragraph_text(paragraph).strip()
        ]
        if not paragraphs:
            return
        elements = [self._get_paragraph_elements(p) for p in paragraphs]
        if not any(
            _get_external_link(link) for para in elements for _text, _fmt, link in para
        ):
            texts = [self._get_paragraph_text(p).strip() for p in paragraphs]
            note_item = doc.add_text(
                label=DocItemLabel.FOOTNOTE,
                text=" ".join(texts),
                content_layer=ContentLayer.FURNITURE,
            )
            start = 0
            for text, para in zip(texts, elements):
                self._add_pending_targets_in_text(note_item, para, start)
                start += len(text) + 1
            return

        group = doc.add_inline_group(content_layer=ContentLayer.FURNITURE)
        for p_idx, para in enumerate(elements):
            for e_idx, (text, formatting, hyperlink) in enumerate(para):
                note_item = doc.add_text(
                    label=DocItemLabel.FOOTNOTE,
                    parent=group,
                    # Paragraphs of a note are joined by a space, as above.
                    text=f" {text}" if p_idx and not e_idx else text,
                    formatting=formatting,
                    hyperlink=_get_external_link(hyperlink),
                    content_layer=ContentLayer.FURNITURE,
                )
                # The space that joins the paragraphs moves the text by one.
                self._add_pending_targets(
                    note_item, hyperlink, 1 if p_idx and not e_idx else 0
                )

    def _add_comments(self, docx_obj: DocxDocument, doc: DoclingDocument) -> None:
        """Add document comments (reviewer annotations) and link to annotated items.

        Comments are added in the NOTES content layer using the add_comment API.
        Comments are linked to their annotated text items via the comments field
        (FineRef references).

        The comment text format is:
            [author: Name (initials), time: ISO-timestamp]: comment text

        Examples:
            [author: Jane Editor (JE), time: 2026-01-04T05:48:07.000+00:00]: Review this.
            [author: John Doe]: Simple comment without timestamp.

        Args:
            docx_obj: A docx Document object to be parsed.
            doc: A DoclingDocument object to add the comments from docx_obj.
        """
        # Check if document has any comments
        if len(docx_obj.comments) == 0:
            return

        # Process each comment and link to target items
        for comment in docx_obj.comments:
            # Build comment text with metadata prefix
            metadata_parts = []
            if comment.author:
                author_str = f"author: {comment.author}"
                if comment.initials:
                    author_str += f" ({comment.initials})"
                metadata_parts.append(author_str)
            if comment.timestamp:
                metadata_parts.append(
                    f"time: {comment.timestamp.isoformat(timespec='milliseconds')}"
                )

            metadata_prefix = ", ".join(metadata_parts)
            comment_text = comment.text.strip() if comment.text else ""

            if metadata_prefix and comment_text:
                full_text = f"[{metadata_prefix}]: {comment_text}"
            elif metadata_prefix:
                full_text = f"[{metadata_prefix}]"
            elif comment_text:
                full_text = comment_text
            else:
                # Skip empty comments
                continue

            # Collect target items for this comment
            targets: list[Any] = []
            comment_id = str(comment.comment_id)

            # Find paragraphs that have this comment
            for para_id, comment_ids in self.paragraph_comment_map.items():
                if comment_id in comment_ids:
                    # Get the text items created from this paragraph
                    if para_id in self.paragraph_to_items:
                        for item_ref in self.paragraph_to_items[para_id]:
                            try:
                                item = item_ref.resolve(doc)
                                if item not in targets:
                                    targets.append(item)
                            except Exception as e:
                                _log.debug(f"Error resolving item ref: {e}")

            # Create a group for this comment in NOTES and add the comment there
            comment_group = doc.add_group(
                label=GroupLabel.COMMENT_SECTION,
                name=f"comment-{comment_id}",
                content_layer=ContentLayer.NOTES,
            )
            # Add the comment text without targets first
            doc.add_comment(
                text=full_text,
                targets=None,
                parent=comment_group,
            )

            # Manually link targets to the comment GROUP (not the text item)
            # This allows multiple comment replies to be grouped together
            if targets:
                group_ref = FineRef(cref=comment_group.self_ref)
                for target in targets:
                    # Only DocItem has a 'comments' field; GroupItem does not,
                    # so skip non-DocItem targets (fixes #2955).
                    if isinstance(target, DocItem):
                        target.comments.append(group_ref)

            _log.debug(
                f"Added comment {comment_id} in group with {len(targets)} linked item(s)"
            )

    def _extract_comment_ranges(self) -> None:
        """Extract comment range markers from the document.

        Parses the DOCX XML to find commentRangeStart and commentRangeEnd markers
        and builds a map of paragraph elements to their associated comment IDs.
        """
        if not self.docx_obj:
            return

        # Parse the document body for comment range markers
        namespaces = _OOXML_NAMESPACES

        try:
            # Find all paragraphs with comment ranges
            body = self.docx_obj.element.body
            for paragraph in body.findall(".//w:p", namespaces):
                para_id = paragraph

                # Find comment range start markers in this paragraph
                comment_starts = paragraph.findall(".//w:commentRangeStart", namespaces)
                comment_ends = paragraph.findall(".//w:commentRangeEnd", namespaces)

                # Collect comment IDs from both start and end markers
                comment_ids = set()

                for start_marker in comment_starts:
                    comment_id = start_marker.get(f"{_W_NS_CLARK}id")
                    if comment_id:
                        comment_ids.add(comment_id)

                for end_marker in comment_ends:
                    comment_id = end_marker.get(f"{_W_NS_CLARK}id")
                    if comment_id:
                        comment_ids.add(comment_id)

                # Store the mapping if comments were found
                if comment_ids:
                    self.paragraph_comment_map[para_id] = list(comment_ids)
                    _log.debug(
                        f"Found {len(comment_ids)} comment(s) for paragraph {para_id}"
                    )

        except Exception as e:
            _log.debug(f"Error extracting comment ranges: {e}")

    def _get_comment_ids_for_element(self, element: BaseOxmlElement) -> set[str]:
        """Return the set of comment IDs attached to a paragraph element."""
        namespaces = _OOXML_NAMESPACES
        comment_ids: set[str] = set()

        for marker in element.findall(".//w:commentRangeStart", namespaces):
            comment_id = marker.get(f"{_W_NS_CLARK}id")
            if comment_id:
                comment_ids.add(comment_id)

        for marker in element.findall(".//w:commentRangeEnd", namespaces):
            comment_id = marker.get(f"{_W_NS_CLARK}id")
            if comment_id:
                comment_ids.add(comment_id)

        # Some documents only contain commentReference nodes without range markers
        for marker in element.findall(".//w:commentReference", namespaces):
            comment_id = marker.get(f"{_W_NS_CLARK}id")
            if comment_id:
                comment_ids.add(comment_id)

        return comment_ids
