# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
import math
import posixpath
import re
import shutil
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from tempfile import mkdtemp
from typing import (
    Any,
    Callable,
    Final,
    Iterable,
    Iterator,
    Literal,
    Optional,
    Sequence,
    Union,
    cast,
)
from urllib.parse import urlparse
from zipfile import ZipFile, ZipInfo

from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
    GroupItem,
    GroupLabel,
    ImageRef,
    ListGroup,
    ListItem,
    MediaRef,
    PictureClassificationLabel,
    PictureClassificationMetaField,
    PictureClassificationPrediction,
    PictureMeta,
    ProvenanceItem,
    Size,
    TableCell,
    TableData,
    TabularChartMetaField,
    TextItem,
)
from docling_core.types.doc.document import ContentLayer, Formatting
from lxml import etree
from PIL import Image, UnidentifiedImageError
from pydantic import AnyUrl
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
from docling.backend.docx.latex.omml import oMath2Latex
from docling.backend.utils.archive_limits import (
    ArchiveLimitError,
    ArchiveLimits,
    check_archive_limits,
    check_referenced_total,
    read_member,
)
from docling.backend.utils.chartex import CHARTEX_NAMESPACE, read_chartex
from docling.backend.utils.charts import (
    ChartContent,
    build_chart_grid,
    build_chart_table,
    chart_points_to_list,
    datetime_to_iso,
    max_chart_data_rows,
    read_chart_category_levels,
)
from docling.backend.utils.image import normalize_image_for_png
from docling.backend.utils.media import MediaKind, load_linked_media, media_ref
from docling.backend.utils.symbol_fonts import SYMBOL_FONT_TO_UNICODE
from docling.backend.utils.table_spans import MAX_COLSPAN, MAX_ROWSPAN, clamp_span
from docling.datamodel.backend_options import MsPowerpointBackendOptions
from docling.datamodel.base_models import FormatToMimeType, InputFormat
from docling.datamodel.document import InputDocument
from docling.exceptions import DocumentLoadError
from docling.utils._inline_runs import trim_run_edges
from docling.utils.image_utils import (
    PICTURE_IMAGE_FORMATS,
    WMF_PLACEABLE_MAGIC,
    is_metafile,
    open_image,
)

_log = logging.getLogger(__name__)

_PPTX_AVAILABLE: bool = False
_PPTX_IMPORT_ERROR: ImportError | None = None
try:  # pragma: no cover - import-time guard
    from pptx import Presentation, presentation
    from pptx.action import ActionSetting
    from pptx.chart.series import BarSeries, XySeries
    from pptx.enum.action import PP_ACTION
    from pptx.enum.shapes import MSO_SHAPE_TYPE, PP_PLACEHOLDER
    from pptx.exc import InvalidXmlError
    from pptx.oxml import parse_xml
    from pptx.oxml.ns import qn
    from pptx.oxml.text import CT_TextLineBreak
    from pptx.shapes.autoshape import Shape
    from pptx.shapes.base import BaseShape
    from pptx.shapes.graphfrm import GraphicFrame
    from pptx.shapes.picture import Movie, Picture
    from pptx.text.text import _Paragraph, _Run

    _PPTX_AVAILABLE = True
except ImportError as e:  # pragma: no cover - import-time guard
    _PPTX_IMPORT_ERROR = e

_INSTALL_HINT = (
    "The 'python-pptx' package is required to process PowerPoint files. "
    "Install it with `pip install 'docling-slim[format-pptx]'`."
)

_CHART_RENDER_HINT = (
    "LibreOffice is required to render PowerPoint charts as images "
    "(render_chart_images=True). Install LibreOffice and make sure `soffice` is "
    "on PATH. Charts still keep their classification and reconstructed tabular "
    "data without it."
)

_IMAGE_RENDER_HINT = (
    "LibreOffice is required to rasterize EMF/WMF pictures embedded in slides. "
    "Install LibreOffice and make sure `soffice` is on PATH. Such pictures are "
    "still recorded with their position on the slide without it, but carry no "
    "image data."
)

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
"""Maps the tag-local name of a chart plot element, such as ``"bar3DChart"``, to
a docling picture-classification label. The Word and Excel backends use the same
mapping. Plot types not listed fall back to ``OTHER_CHART``."""

_XY_PLOT_TAGNAMES: Final = frozenset({"scatterChart", "bubbleChart"})
"""Plot types whose series keep their values in ``c:yVal`` instead of ``c:val``."""

_EXCEL_EPOCH: Final = datetime(1899, 12, 30)
_EXCEL_1904_EPOCH: Final = datetime(1904, 1, 1)
"""Day zero of the date serials in a chart's data cache, for the 1900 and the
1904 date systems. ``c:date1904`` on the chart selects the second one."""

_NUMBER_FORMAT_LITERALS: Final = re.compile(r'"[^"]*"|\\.|\[[^\]]*\]|[_*].')
"""Parts of an Excel number format that are not format codes: quoted text,
escaped characters, bracketed colours, locales and conditions, and padding."""


# The markup-compatibility namespace. python-pptx registers this URI under the
# ``ve`` prefix rather than the ``mc`` prefix files actually use, so the tag is
# spelled out here instead of going through ``qn``.
_MC_ALTERNATE_CONTENT: Final = (
    "{http://schemas.openxmlformats.org/markup-compatibility/2006}AlternateContent"
)
_MATH_NAMESPACE: Final = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_DRAWING_2010_NAMESPACE: Final = "http://schemas.microsoft.com/office/drawing/2010/main"
_MC_NAMESPACE: Final = "http://schemas.openxmlformats.org/markup-compatibility/2006"
_MC_CHOICE: Final = f"{{{_MC_NAMESPACE}}}Choice"
_DRAWINGML_NAMESPACE: Final = "http://schemas.openxmlformats.org/drawingml/2006/main"
_CHARTEX_CHART_PATH: Final = (
    f"{{{_DRAWINGML_NAMESPACE}}}graphic/{{{_DRAWINGML_NAMESPACE}}}graphicData"
    f"/{{{CHARTEX_NAMESPACE}}}chart"
)
"""Path from a ``p:graphicFrame`` to the ``cx:chart`` of an Office 2016 chart."""


def _shape_parent(element: etree._Element) -> Optional[etree._Element]:
    """Return the parent of a shape, past an ``mc:AlternateContent`` around it."""
    parent = element.getparent()
    while parent is not None and parent.tag in (_MC_CHOICE, _MC_ALTERNATE_CONTENT):
        parent = parent.getparent()
    return parent


def _chartex_frame(alternate_content: etree._Element) -> Optional[etree._Element]:
    """Return the graphic frame of an Office 2016 chart in ``mc:AlternateContent``.

    Returns:
        The ``p:graphicFrame`` of the ``mc:Choice`` that holds a ``cx:chart``,
        or None when the element holds no such chart.
    """
    for frame in alternate_content.iterfind(f"{_MC_CHOICE}/{qn('p:graphicFrame')}"):
        if frame.find(_CHARTEX_CHART_PATH) is not None:
            return frame
    return None


# The media elements that turn a picture shape into a video or audio shape.
# ``a:audioCd`` is left out: it names CD tracks, not a file.
_MEDIA_FILE_KINDS: Final[dict[str, MediaKind]] = {
    "videoFile": "video",
    "quickTimeFile": "video",
    "audioFile": "audio",
    "wavAudioFile": "audio",
}
# PowerPoint 2010 and later also point at the media file from this extension.
_P14_MEDIA: Final = "{http://schemas.microsoft.com/office/powerpoint/2010/main}media"


def _iter_paragraph_elements(element: etree._Element) -> Iterator[etree._Element]:
    """Read text and OMML in order, selecting one markup-compatibility branch.

    A link under `a:endParaRPr` is not read: the paragraph-end mark has no text of
    its own, so no text item can carry its target.
    """
    for child in element:
        if child.tag == _MC_ALTERNATE_CONTENT:
            branch = child.find(f"{{{_MC_NAMESPACE}}}Fallback")
            for choice in child.findall(f"{{{_MC_NAMESPACE}}}Choice"):
                required = choice.get("Requires", "").split()
                if required and all(
                    choice.nsmap.get(prefix)
                    in {_MATH_NAMESPACE, _DRAWING_2010_NAMESPACE}
                    for prefix in required
                ):
                    branch = choice
                    break
            if branch is not None:
                yield from _iter_paragraph_elements(branch)
        elif child.tag in {
            f"{{{_DRAWING_2010_NAMESPACE}}}m",
            f"{{{_MATH_NAMESPACE}}}oMathPara",
        }:
            yield from _iter_paragraph_elements(child)
        elif child.tag in {
            qn("a:r"),
            qn("a:br"),
            qn("a:fld"),
            f"{{{_MATH_NAMESPACE}}}oMath",
        }:
            yield child


def _run_text(run: etree._Element) -> str:
    """Return the text of an ``a:r`` or ``a:fld`` with Symbol font characters mapped.

    PowerPoint stores a character inserted from a symbol font as a private-use
    code point (U+F000-U+F0FF) and draws it in the ``a:sym`` font of the run.
    """
    text_element = run.find(qn("a:t"))
    if text_element is None or not text_element.text:
        return ""
    text = text_element.text
    sym = run.find(f"{qn('a:rPr')}/{qn('a:sym')}")
    if sym is None or sym.get("typeface", "").strip().lower() != "symbol":
        return text
    return "".join(
        SYMBOL_FONT_TO_UNICODE.get(ord(char) - 0xF000, char)
        if 0xF000 <= ord(char) <= 0xF0FF
        else char
        for char in text
    )


def _text_frame_text(text_frame) -> str:
    """Return ``text_frame.text`` with the Symbol font characters in Unicode."""
    return "\n".join(
        "".join(
            child.text if isinstance(child, CT_TextLineBreak) else _run_text(child)
            for child in paragraph._p.content_children
        )
        for paragraph in text_frame.paragraphs
    )


_ParagraphRun = tuple[
    DocItemLabel, str, Optional[Formatting], Optional[Union[AnyUrl, Path]]
]


def _trim_fragment_edges(runs: list[_ParagraphRun]) -> list[_ParagraphRun]:
    """Trim the outer edges of a run sequence; formulas are already stripped."""
    return trim_run_edges(
        runs,
        get_text=lambda run: run[1],
        with_text=lambda run, text: (run[0], text, run[2], run[3]),
        is_trimmable=lambda run: run[0] != DocItemLabel.FORMULA,
    )


def _block_runs(runs: list[_ParagraphRun]) -> list[_ParagraphRun]:
    """Return the runs to emit for one paragraph.

    Runs keep their source whitespace, including a whitespace-only run between two
    others, because the serializers join the runs of an inline group verbatim. Only
    the outer edges of a block that holds several runs or an equation are trimmed.
    A lone text run is kept as it is.
    """
    non_empty = [run for run in runs if run[1]]
    if len(non_empty) > 1 or any(run[0] == DocItemLabel.FORMULA for run in non_empty):
        return _trim_fragment_edges(non_empty)
    return non_empty


def _shared_hyperlink(runs: list[_ParagraphRun]) -> Optional[Union[AnyUrl, Path]]:
    """Return the link that every text run of a block shares, or `None`.

    Args:
        runs: The runs of one block, after trimming.

    Returns:
        The shared link, or `None` when there is no text run, or when the text
        runs do not all carry the same link.
    """
    links = [run[3] for run in runs if run[1].strip()]
    if not links:
        return None
    return links[0] if all(link == links[0] for link in links) else None


def _hyperlink_target(address: Optional[str]) -> Optional[Union[AnyUrl, Path]]:
    """Return the target of a hyperlink address, or `None`.

    An address without a URL scheme is a (relative) filesystem path, as in the
    DOCX backend. `urlparse` raises ValueError for a bracketed host that is not
    IPv6, before Pydantic gets a chance to reject the address; such an address is
    dropped with a warning.

    Args:
        address: The target reference of the hyperlink, or `None`.

    Returns:
        An `AnyUrl` for an address with a scheme, a `Path` for a scheme-less
        address, or `None` when there is no address or it is malformed.
    """
    if not address:
        return None
    try:
        if not urlparse(address).scheme:
            return Path(address)
        return AnyUrl(address)
    except ValueError:
        _log.warning("Skipping malformed hyperlink address: %r", address)
        return None


_NS_PACKAGE_RELS: Final = "http://schemas.openxmlformats.org/package/2006/relationships"

_SAFE_XML_PARSER: Final = etree.XMLParser(
    resolve_entities=False,
    load_dtd=False,
    no_network=True,
    dtd_validation=False,
)
"""Safe XML parser to prevent XXE, DTD-over-network and entity-expansion attacks."""


def _relationship_targets(
    zip_file: ZipFile, source: str, max_bytes: int
) -> dict[str, tuple[str, str]]:
    """Return the internal relationships of a part, as id to (type, member).

    Args:
        zip_file: The open archive.
        source: The member name of the source part, or "" for the package.
        max_bytes: The largest decompressed size accepted for the rels part.
    """
    folder, name = posixpath.split(source)
    rels_path = posixpath.join(folder, "_rels", f"{name}.rels")
    if rels_path not in zip_file.NameToInfo:
        return {}
    root = etree.fromstring(
        read_member(zip_file, rels_path, max_bytes), parser=_SAFE_XML_PARSER
    )
    targets: dict[str, tuple[str, str]] = {}
    for rel in root.iterfind(f"{{{_NS_PACKAGE_RELS}}}Relationship"):
        rel_id = rel.get("Id")
        target = rel.get("Target")
        if rel_id is None or target is None or rel.get("TargetMode") == "External":
            continue
        member = (
            target.lstrip("/")
            if target.startswith("/")
            else posixpath.normpath(posixpath.join(folder, target))
        )
        targets[rel_id] = (rel.get("Type", ""), member)
    return targets


def _slide_references(zip_file: ZipFile, max_bytes: int) -> list[ZipInfo]:
    """Return the archive member of each entry of the slide list, in order.

    Several entries of ``p:sldIdLst`` can refer to the same slide part.

    Args:
        zip_file: The open archive.
        max_bytes: The largest decompressed size accepted for each XML part.
    """
    main_parts = [
        member
        for rel_type, member in _relationship_targets(zip_file, "", max_bytes).values()
        if rel_type.endswith("/officeDocument") and member in zip_file.NameToInfo
    ]
    if not main_parts:
        return []
    main_part = main_parts[0]
    targets = _relationship_targets(zip_file, main_part, max_bytes)
    root = etree.fromstring(
        read_member(zip_file, main_part, max_bytes), parser=_SAFE_XML_PARSER
    )
    references: list[ZipInfo] = []
    for slide_id in root.iterfind(".//{*}sldIdLst/{*}sldId"):
        # The relationship namespace of r:id differs between Transitional and
        # Strict files, so any namespaced "id" attribute is taken.
        rel_ids = [
            value
            for key, value in slide_id.attrib.items()
            if (name := etree.QName(key)).namespace and name.localname == "id"
        ]
        target = targets.get(rel_ids[0]) if rel_ids else None
        if target is not None and (info := zip_file.NameToInfo.get(target[1])):
            references.append(info)
    return references


@dataclass
class _OpenList:
    """A list group that is still accepting items while a text frame is walked.

    Attributes:
        group: The list group that items at ``level`` are added to.
        level: The paragraph level (``a:pPr/@lvl``) of the group's items.
        counter: The number of enumerated items added to the group so far.
        last_item: The most recent item in the group, which parents any list
            nested below it.
    """

    group: ListGroup
    level: int
    counter: int = 0
    last_item: Optional[ListItem] = None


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


def _int_to_letter_marker(value: int) -> str:
    """Map a 1-based counter to a, ..., z, aa, bb, ..., as the Word backend does."""
    if value <= 0:
        return str(value)
    return chr(ord("a") + (value - 1) % 26) * ((value - 1) // 26 + 1)


def _int_to_roman_marker(value: int) -> str:
    """Map a 1-based counter to an upper-case Roman numeral."""
    if value <= 0:
        return str(value)
    remaining = value
    numeral = ""
    for amount, symbol in _ROMAN_NUMERALS:
        count, remaining = divmod(remaining, amount)
        numeral += symbol * count
    return numeral


_AUTO_NUMBER_SCHEME: Final = re.compile(
    r"(?P<counter>alphaLc|alphaUc|romanLc|romanUc)"
    r"(?P<punctuation>ParenBoth|ParenR|Period)"
)
"""``a:buAutoNum/@type`` schemes that count with Latin letters or Roman numerals,
such as ``alphaLcParenR`` for "a) b) c)". Arabic schemes keep the decimal number
and a period, as numbered lists do in the Word backend."""

_AUTO_NUMBER_COUNTERS: Final[dict[str, Callable[[int], str]]] = {
    "alphaLc": _int_to_letter_marker,
    "alphaUc": lambda value: _int_to_letter_marker(value).upper(),
    "romanLc": lambda value: _int_to_roman_marker(value).lower(),
    "romanUc": _int_to_roman_marker,
}
"""Writes the counter for the start of a scheme name, such as ``alphaLc``."""

_AUTO_NUMBER_PUNCTUATION: Final[dict[str, tuple[str, str]]] = {
    "ParenBoth": ("(", ")"),
    "ParenR": ("", ")"),
    "Period": ("", "."),
}
"""The text before and after the counter for the end of a scheme name, such as
``ParenR``."""

_MAX_AUTO_NUMBER_START: Final = 32767
"""The largest ``a:buAutoNum/@startAt`` value that ``ST_TextBulletStartAtNum``
allows. A larger value is invalid and would build very long letter or Roman
markers."""


def _declared_span(value: str | None, limit: int) -> int:
    """Return a cell's ``gridSpan`` or ``rowSpan`` value, clamped to ``[1, limit]``.

    Args:
        value: The raw attribute value, or ``None`` when the cell has none.
        limit: The largest span the cell can have at its place in the table.

    Returns:
        The span. A missing or non-integer value gives 1.
    """
    if value is None:
        return 1
    digits = value.strip()
    if not (digits.isascii() and digits.isdigit()):
        return 1
    # Any value this long is above the limit; skip converting very long digit
    # strings to int.
    if len(digits.lstrip("0")) > len(str(limit)):
        return max(limit, 1)
    return clamp_span(int(digits), limit)


def _auto_number_marker(value: int, scheme: Optional[str]) -> str:
    """Return the marker that PowerPoint shows for an auto-numbered paragraph.

    Args:
        value: The number of the paragraph in its list.
        scheme: The ``a:buAutoNum/@type`` value, such as ``alphaLcParenR``, or
            None when the element has no type.

    Returns:
        The marker, such as ``"c)"`` for 3 and ``alphaLcParenR``. Other schemes,
            such as ``arabicParenR``, ``circleNumDbPlain`` or ``ea1JpnKorPeriod``,
            give the decimal number and a period.
    """
    match = _AUTO_NUMBER_SCHEME.fullmatch(scheme or "")
    if match is None:
        return f"{value}."
    prefix, suffix = _AUTO_NUMBER_PUNCTUATION[match["punctuation"]]
    return prefix + _AUTO_NUMBER_COUNTERS[match["counter"]](value) + suffix


def _is_date_format(format_code: str) -> bool:
    """Return True when an Excel number format shows a date.

    A ``d`` or ``y`` code marks a date. An ``m`` code marks a month only when
    there is no ``h`` or ``s`` code, because ``m`` also means minutes. Time-only
    formats and ``General`` therefore return False.

    Args:
        format_code: An Excel number format, such as ``mmm d, yy``.

    Returns:
        True when the format shows a date.
    """
    codes = _NUMBER_FORMAT_LITERALS.sub("", format_code).lower()
    if "d" in codes or "y" in codes:
        return True
    return "m" in codes and "h" not in codes and "s" not in codes


def _serial_to_iso(text: str, date1904: bool) -> str:
    """Write an Excel date serial as an ISO 8601 date, or keep the text.

    A chart caches its date categories as serial numbers, such as ``40909``
    for 1 January 2012. A whole serial becomes a date (``2012-01-01``). A
    serial with a time of day becomes a date and time to the second.

    Args:
        text: A category label from the chart's data cache.
        date1904: True when the chart uses the 1904 date system.

    Returns:
        The ISO 8601 text, or ``text`` unchanged when it is not a serial.
    """
    try:
        serial = float(text)
    except ValueError:
        return text
    if not math.isfinite(serial) or serial < 0:
        return text
    if date1904:
        epoch = _EXCEL_1904_EPOCH
    else:
        # Excel counts the nonexistent 1900-02-29 as serial 60.
        epoch = _EXCEL_EPOCH + timedelta(days=1 if serial < 60 else 0)
    try:
        moment = epoch + timedelta(seconds=round(serial * 86400))
    except OverflowError:
        return text
    return datetime_to_iso(moment)


class MsPowerpointDocumentBackend(DeclarativeDocumentBackend, PaginatedDocumentBackend):
    """Backend for parsing PowerPoint presentations (PPTX and PPT files).

    Converts presentations into structured DoclingDocument format, extracting
    text, tables, images, lists, and comments from slides.

    Legacy ``.ppt`` files (binary PowerPoint 97-2003 format) are first converted
    to ``.pptx`` via LibreOffice before parsing.

    Note:
        Comments are extracted and added to the NOTES content layer. Unlike Word documents,
            PPTX comments only contain position coordinates (x, y) and do not directly reference
            specific shapes or text ranges. Therefore, comments are associated with their parent
            slide group rather than specific document elements.
    """

    # XML namespaces for element lookup
    NAMESPACES: Final[dict[str, str]] = {
        "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
        "c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
        "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    }
    _SHAPE_ROW_TOLERANCE_EMU: Final[int] = 45720
    """Row-grouping tolerance used by ``_iter_shapes_by_position``, in EMUs.

    0.05 inch expressed in EMUs (1 inch = 914400 EMUs). This threshold is
    intentionally small — roughly half a typical title line-height — so that
    icon-label pairs and other tightly aligned objects on the same visual row
    are grouped together, while shapes in separate rows (which are normally at
    least one line-height apart) are not.
    """

    # XML relationship types
    COMMENT_REL = (
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/comments"
    )
    COMMENT_AUTHORS_REL = (
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
        "commentAuthors"
    )

    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: Union[BytesIO, Path],
        options: Optional[MsPowerpointBackendOptions] = None,
    ) -> None:
        if not _PPTX_AVAILABLE:
            raise ImportError(_INSTALL_HINT) from _PPTX_IMPORT_ERROR
        # Linked media is resolved against the file the user gave, not against
        # the PPTX that a legacy PPT is converted to.
        self._base_path: Optional[str] = (
            str(path_or_stream) if isinstance(path_or_stream, Path) else None
        )
        if in_doc.format == InputFormat.PPT:
            path_or_stream = convert_to_modern_format(path_or_stream, "ppt", "pptx")
        if options is None:
            options = MsPowerpointBackendOptions()
        super().__init__(in_doc, path_or_stream, options)
        self.path_or_stream: Union[BytesIO, Path] = path_or_stream
        self.page_range = in_doc.limits.page_range
        self._archive_limits = ArchiveLimits.from_options(options)

        self.pptx_to_pdf_converter: Optional[Callable] = None
        self.pptx_to_pdf_converter_init: bool = False
        self._render_charts: bool = False
        self._metafile_hint_emitted: bool = False
        self._layout_placeholder_cache: dict[tuple[Any, int], Any] = {}

        self.pptx_obj: Optional[presentation.Presentation] = None
        self.valid: bool = False
        try:
            self._check_archive_limits()
            if isinstance(self.path_or_stream, BytesIO):
                self.pptx_obj = Presentation(self.path_or_stream)
            elif isinstance(self.path_or_stream, Path):
                self.pptx_obj = Presentation(str(self.path_or_stream))

            self.valid = True
        except ArchiveLimitError:
            self.valid = False
            raise
        except Exception as e:
            raise DocumentLoadError(
                f"MsPowerpointDocumentBackend could not load document with hash {self.document_hash}"
            ) from e

        return

    def _check_archive_limits(self) -> None:
        """Check the decompressed sizes the PPTX archive declares.

        python-pptx decompresses the presentation members while it loads them,
        so the check runs before Presentation is read.

        Raises:
            ArchiveLimitError: If the archive exceeds the configured limits.
        """
        with ZipFile(self.path_or_stream, "r") as zip_file:
            check_archive_limits(zip_file, self._archive_limits)
            # python-pptx returns a slide part once for each entry of the slide
            # list, and the conversion emits the slide content each time.
            check_referenced_total(
                self._archive_limits,
                _slide_references(zip_file, self._archive_limits.max_file_bytes),
                zip_file.infolist(),
            )
        if isinstance(self.path_or_stream, BytesIO):
            self.path_or_stream.seek(0)

    def page_count(self) -> int:
        if self.is_valid():
            assert self.pptx_obj is not None
            return len(self.pptx_obj.slides)
        else:
            return 0

    @override
    def is_valid(self) -> bool:
        return self.valid

    @classmethod
    @override
    def supports_pagination(cls) -> bool:
        return True

    @override
    def unload(self):
        if isinstance(self.path_or_stream, BytesIO):
            self.path_or_stream.close()

        self.path_or_stream = None

    @classmethod
    @override
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.PPTX, InputFormat.PPT}

    @override
    def convert(self) -> DoclingDocument:
        """Parse the PPTX into a structured document model.

        Returns:
            The parsed document.
        """
        origin = DocumentOrigin(
            filename=self.file.name or "file",
            mimetype=FormatToMimeType[self.input_format][0],
            binary_hash=self.document_hash,
        )

        doc = DoclingDocument(name=self.file.stem or "file", origin=origin)
        if self.pptx_obj:
            # Build author map once for all comments
            author_map = self._build_comment_author_map(self.pptx_obj)

            start_page, end_page = self.page_range
            doc = self._walk_linear(
                self.pptx_obj, doc, author_map, start_page=start_page, end_page=end_page
            )

        return doc

    @override
    def load_media(self, location: str) -> Optional[bytes]:
        if self.pptx_obj is not None:
            for part in self.pptx_obj.part.package.iter_parts():
                if part.partname.membername == location:
                    return part.blob
        return load_linked_media(location, self.options, self._base_path)

    def _generate_prov(
        self, shape, slide_ind, text="", slide_size=Size(width=1, height=1)
    ):
        # Each of these walks the layout and master for a placeholder that
        # inherits its position, so read them once.
        left, top, width, height = shape.left, shape.top, shape.width, shape.height
        has_position = None not in (left, top, width, height)
        if not has_position:
            left = 0
            top = 0
            width = slide_size.width
            height = slide_size.height
        shape_bbox = [left, top, left + width, top + height]
        if has_position:
            shape_bbox = self._to_slide_coordinates(shape, shape_bbox)
        # python-pptx reports left and top as EMU from the slide's top-left, with
        # y growing downward, so the tuple above is in TOPLEFT order. Tagging it
        # BOTTOMLEFT does not convert it: BoundingBox.from_tuple unpacks
        # l, b, r, t for that origin, so the top edge lands in b and the bottom
        # edge in t, and a consumer calling to_top_left_origin then computes
        # page_height - t and mirrors the box. html_backend and msexcel_backend
        # tag their own top-left coordinates TOPLEFT for the same reason.
        shape_bbox = BoundingBox.from_tuple(shape_bbox, origin=CoordOrigin.TOPLEFT)
        prov = ProvenanceItem(
            page_no=slide_ind + 1, charspan=[0, len(text)], bbox=shape_bbox
        )

        return prov

    @staticmethod
    def _to_slide_coordinates(shape, bbox: list) -> list:
        """Map a box in a grouped shape's coordinates to slide coordinates.

        python-pptx reports the position of a shape inside a group in the
        group's child coordinate space (``a:chOff``/``a:chExt``), which only
        matches the slide while the group has not been moved, resized or
        flipped since its shapes were grouped. Each enclosing group maps that
        space onto its own box (``a:off``/``a:ext``), so the transforms are
        applied from the innermost group outwards. Group rotation is not
        applied.

        Args:
            shape: The shape the box belongs to.
            bbox: The box as ``[left, top, right, bottom]`` in the shape's own
                coordinate space.

        Returns:
            The box as ``[left, top, right, bottom]`` in slide coordinates.
        """
        left, top, right, bottom = bbox
        parent = _shape_parent(shape._element)
        while parent is not None and parent.tag == qn("p:grpSp"):
            xfrm = parent.find(f"{qn('p:grpSpPr')}/{qn('a:xfrm')}")
            parts = (
                None
                if xfrm is None
                else [
                    xfrm.find(qn(f"a:{name}"))
                    for name in ("off", "ext", "chOff", "chExt")
                ]
            )
            if parts is not None and None not in parts:
                off, ext, ch_off, ch_ext = parts
                try:
                    off_x, off_y = int(off.get("x")), int(off.get("y"))
                    ext_x, ext_y = int(ext.get("cx")), int(ext.get("cy"))
                    ch_x, ch_y = int(ch_off.get("x")), int(ch_off.get("y"))
                    ch_cx, ch_cy = int(ch_ext.get("cx")), int(ch_ext.get("cy"))
                except (TypeError, ValueError):
                    pass
                else:
                    scale_x = ext_x / ch_cx if ch_cx else 1.0
                    scale_y = ext_y / ch_cy if ch_cy else 1.0
                    left = off_x + (left - ch_x) * scale_x
                    right = off_x + (right - ch_x) * scale_x
                    top = off_y + (top - ch_y) * scale_y
                    bottom = off_y + (bottom - ch_y) * scale_y
                    if xfrm.get("flipH") in ("1", "true"):
                        left, right = (
                            2 * off_x + ext_x - right,
                            2 * off_x + ext_x - left,
                        )
                    if xfrm.get("flipV") in ("1", "true"):
                        top, bottom = (
                            2 * off_y + ext_y - bottom,
                            2 * off_y + ext_y - top,
                        )
            parent = _shape_parent(parent)
        return [left, top, right, bottom]

    def _get_paragraph_level(self, paragraph) -> int:
        """Return the indentation level of a paragraph XML element.

        Paragraphs can have different indentation levels (0-8). The level is
        stored in the `lvl` attribute of the `a:pPr` element (paragraph properties).

        Args:
            paragraph: Paragraph XML element whose level should be extracted.

        Returns:
            Paragraph level in the range (0, 8). Returns 0 when no `a:pPr` element is
                found, no `lvl` attribute exists, or the `lvl` attribute value is
                invalid.
        """
        pPr = paragraph.find("a:pPr", namespaces=self.NAMESPACES)
        if pPr is not None and "lvl" in pPr.attrib:
            try:
                return int(pPr.get("lvl"))
            except ValueError:
                pass
        return 0

    def _get_auto_number_start(self, paragraph) -> int:
        """Return the number an auto-numbered paragraph's list starts from.

        PowerPoint records the "Start at" value of a numbered list in the
        `startAt` attribute of the paragraph's `a:buAutoNum` element.

        Args:
            paragraph: Paragraph XML element whose start value should be extracted.

        Returns:
            The `startAt` value, or 1 when the paragraph carries no `a:buAutoNum`
                element, no `startAt` attribute, or an invalid value. Valid values
                are the integers from 1 to 32767 (`ST_TextBulletStartAtNum`).
        """
        bu_auto = paragraph.find("a:pPr/a:buAutoNum", namespaces=self.NAMESPACES)
        if bu_auto is not None and "startAt" in bu_auto.attrib:
            try:
                start = int(bu_auto.get("startAt"))
            except ValueError:
                return 1
            if 1 <= start <= _MAX_AUTO_NUMBER_START:
                return start
        return 1

    def _parse_bullet_from_paragraph_properties(
        self, pPr
    ) -> tuple[Optional[bool], Optional[str], Optional[str]]:
        """Parse bullet or numbering information from a paragraph properties node.

        This inspects the `a:pPr` or `a:lvlXpPr` element and extracts
        information about the bullet character, automatic numbering, picture
        bullets, or explicit `buNone` markers.

        Args:
            pPr: Paragraph properties XML element (`a:pPr` or `a:lvlXpPr`).

        Returns:
            A 3-tuple (`is_list`, `kind`, `detail`) where: `is_list` is True/False/None
                indicating whether this is a list item; `kind` is one of `buChar`,
                `buAutoNum`, `buBlip`, `buNone` or None, describing the marker type;
                `detail` is the bullet character, numbering type string, or None if not
                applicable.
        """
        if pPr is None:
            return (None, None, None)

        # Explicitly no bullet
        if pPr.find("a:buNone", namespaces=self.NAMESPACES) is not None:
            return (False, "buNone", None)

        # Bullet character
        buChar = pPr.find("a:buChar", namespaces=self.NAMESPACES)
        if buChar is not None:
            return (True, "buChar", buChar.get("char"))

        # Auto numbering
        buAuto = pPr.find("a:buAutoNum", namespaces=self.NAMESPACES)
        if buAuto is not None:
            return (True, "buAutoNum", buAuto.get("type"))

        # Picture bullet
        buBlip = pPr.find("a:buBlip", namespaces=self.NAMESPACES)
        if buBlip is not None:
            return (True, "buBlip", "image")

        return (None, None, None)

    def _find_level_properties_in_list_style(self, lstStyle, lvl: int):
        """Find the level-specific paragraph properties node from a list style.

        This looks for an `a:lvl{lvl+1}pPr` node inside an `a:lstStyle` element, where
        `a:lvl1pPr` corresponds to level 0, `a:lvl2pPr` to level 1, and so on.

        Args:
            lstStyle: List style XML element `a:lstStyle`.
            lvl: Paragraph level in the range (0, 8).

        Returns:
            Matching `a:lvl{lvl+1}pPr` XML element, or None if no matching element is
                found.
        """
        if lstStyle is None:
            return None
        tag = f"a:lvl{lvl + 1}pPr"
        return lstStyle.find(tag, namespaces=self.NAMESPACES)

    def _parse_bullet_from_text_body_list_style(
        self, txBody, lvl: int
    ) -> tuple[Optional[bool], Optional[str], Optional[str]]:
        """Parse bullet or numbering information from a text body's list style.

        This searches for `a:lstStyle/a:lvl{lvl+1}pPr` under a `txBody` and uses the
        level-specific paragraph properties to deduce bullet or numbering information.

        Args:
            txBody: Text body XML element `p:txBody`.
            lvl: Paragraph level in the range (0, 8).

        Returns:
            A 3-tuple (`is_list`, `kind`, `detail`) where: `is_list` is True/False/None
                indicating whether this is a list item; `kind` is one of `buChar`,
                `buAutoNum`, `buBlip`, `buNone` or None, describing the marker type;
                `detail` is the bullet character, numbering type string, or None if not
                applicable.
        """
        if txBody is None:
            return (None, None, None)
        lstStyle = txBody.find("a:lstStyle", namespaces=self.NAMESPACES)
        lvl_pPr = self._find_level_properties_in_list_style(lstStyle, lvl)
        is_list, kind, detail = self._parse_bullet_from_paragraph_properties(lvl_pPr)
        return (is_list, kind, detail)

    def _get_master_text_style_node(
        self, slide_master, placeholder_type
    ) -> Optional[etree._Element]:
        """Get the appropriate master text style node for a placeholder.

        Most content placeholders (BODY/OBJECT) use `p:bodyStyle`, while titles use
        `p:titleStyle`. All other placeholders default to `p:otherStyle`.

        Args:
            slide_master: Slide master object associated with the current slide.
            placeholder_type: Placeholder type enum from `PP_PLACEHOLDER`.

        Returns:
            Matching style node from master `p:txStyles` (`p:bodyStyle`, `p:titleStyle`
                or `p:otherStyle`) or None when no styles are defined.
        """
        txStyles = slide_master._element.find(
            ".//p:txStyles", namespaces=self.NAMESPACES
        )
        if txStyles is None:
            return None

        if placeholder_type in (PP_PLACEHOLDER.BODY, PP_PLACEHOLDER.OBJECT):
            return txStyles.find("p:bodyStyle", namespaces=self.NAMESPACES)

        if placeholder_type == PP_PLACEHOLDER.TITLE:
            return txStyles.find("p:titleStyle", namespaces=self.NAMESPACES)

        return txStyles.find("p:otherStyle", namespaces=self.NAMESPACES)

    def _parse_bullet_from_master_text_styles(
        self, slide_master, placeholder_type, lvl: int
    ) -> tuple[Optional[bool], Optional[str], Optional[str]]:
        """Parse bullet or numbering information from the slide master text styles.

        This looks up the appropriate style bucket in the slide master's `p:txStyles`
        (`titleStyle`, `bodyStyle` or `otherStyle`) and extracts bullet or numbering
        information for the given level.

        Args:
            slide_master: Slide master object associated with the current slide.
            placeholder_type: Placeholder type enum from `PP_PLACEHOLDER`.
            lvl: Paragraph level in the range (0, 8).

        Returns:
            A 3-tuple (`is_list`, `kind`, `detail`) where: `is_list` is True/False/None
                indicating whether this is a list item; `kind` is one of `buChar`,
                `buAutoNum`, `buBlip`, `buNone` or None, describing the marker type;
                `detail` is the bullet character, numbering type string, or None if not
                applicable.
        """
        style = self._get_master_text_style_node(slide_master, placeholder_type)
        if style is None:
            return (None, None, None)

        lvl_pPr = style.find(f".//a:lvl{lvl + 1}pPr", namespaces=self.NAMESPACES)
        is_list, kind, detail = self._parse_bullet_from_paragraph_properties(lvl_pPr)
        return (is_list, kind, detail)

    def _is_list_item(self, paragraph) -> tuple[bool, str, Optional[str]]:
        """Determine whether a paragraph should be treated as a list item.

        The method first tries to resolve list style information via the shape that
        owns the paragraph. If that is not possible, it falls back to simpler checks
        based on paragraph properties and level.

        Args:
            paragraph: `python-pptx` paragraph object to inspect.

        Returns:
            A 3-tuple (`is_list`, `bullet_type`, `auto_number_scheme`) where:
                `is_list` is True if the paragraph is considered a list item,
                otherwise False; `bullet_type` is one of `Bullet`, `Numbered` or
                `None`, describing the list marker type; `auto_number_scheme` is the
                numbering type string (`a:buAutoNum/@type`) of a `Numbered` item, or
                None.
        """
        p = paragraph._element

        # Try to get shape from paragraph if possible
        shape = None
        try:
            # This path works for python-pptx paragraphs
            # First get the text_frame (paragraph's parent)
            text_frame = paragraph._parent
            # Then get the shape (text_frame's parent)
            shape = text_frame._parent
        except AttributeError:
            pass

        if shape is not None:
            marker_info = self._get_effective_list_marker(shape, paragraph)

            # Check if it's definitely a list item
            if marker_info["is_list"] is True or marker_info["kind"] in (
                "buChar",
                "buAutoNum",
                "buBlip",
            ):
                if marker_info["kind"] == "buChar":
                    return (True, "Bullet", None)
                elif marker_info["kind"] == "buAutoNum":
                    return (True, "Numbered", marker_info["detail"])
                else:
                    return (True, "None", None)

            # Check if it's definitely not a list item
            if marker_info["is_list"] is False:
                return (False, "None", None)

            # Fallback to paragraph level check
            if paragraph.level > 0:
                return (True, "None", None)

            return (False, "None", None)

        # Fallback to simpler check if shape is not available
        bu_auto = p.find(".//a:buAutoNum", namespaces={"a": self.NAMESPACES["a"]})
        if p.find(".//a:buChar", namespaces={"a": self.NAMESPACES["a"]}) is not None:
            return (True, "Bullet", None)
        elif bu_auto is not None:
            return (True, "Numbered", bu_auto.get("type"))
        elif paragraph.level > 0:
            # Most likely a sub-list
            return (True, "None", None)
        else:
            return (False, "None", None)

    def _get_effective_list_marker(self, shape, paragraph) -> dict:
        """Return a dictionary describing the effective list marker for a paragraph.

        List marker information can come from several sources: direct paragraph
        properties, shape-level list styles, layout placeholders, or slide master text
        styles. This helper resolves all of these layers and returns a unified view of
        the effective marker.

        Args:
            shape: Shape object that contains the paragraph.
            paragraph: `python-pptx` paragraph object to inspect.

        Returns:
            Information about the list marker in a dictionary, where: `is_list` is
                True/False/None indicating if this is a list item; `kind` is one of
                `buChar`, `buAutoNum`, `buBlip`, `buNone` or None, describing the
                marker type; `detail` is the bullet character or numbering type string,
                or None if not applicable; `level` is the paragraph level in the range
                (0, 8).
        """
        p = paragraph._element
        lvl = self._get_paragraph_level(p)

        # 1) Direct paragraph properties
        pPr = p.find("a:pPr", namespaces=self.NAMESPACES)
        is_list, kind, detail = self._parse_bullet_from_paragraph_properties(pPr)
        if is_list is not None:
            return {
                "is_list": is_list,
                "kind": kind,
                "detail": detail,
                "level": lvl,
            }

        # 2) Shape-level lstStyle (txBody/a:lstStyle)
        txBody = shape._element.find(".//p:txBody", namespaces=self.NAMESPACES)
        is_list, kind, detail = self._parse_bullet_from_text_body_list_style(
            txBody, lvl
        )
        if is_list is not None:
            return {
                "is_list": is_list,
                "kind": kind,
                "detail": detail,
                "level": lvl,
            }

        # 3) Layout placeholder lstStyle (if this is a placeholder)
        if shape.is_placeholder:
            idx = shape.placeholder_format.idx
            layout = shape.part.slide.slide_layout
            # python-pptx walks all shapes of the layout to find the placeholder,
            # so find it once for each layout and idx.
            cache_key = (layout.part, idx)
            if cache_key not in self._layout_placeholder_cache:
                try:
                    layout_ph = layout.placeholders.get(idx)
                except Exception:
                    layout_ph = None
                self._layout_placeholder_cache[cache_key] = layout_ph
            layout_ph = self._layout_placeholder_cache[cache_key]

            if layout_ph is not None:
                layout_tx = layout_ph._element.find(
                    ".//p:txBody", namespaces=self.NAMESPACES
                )
                is_list, kind, detail = self._parse_bullet_from_text_body_list_style(
                    layout_tx, lvl
                )

                # Only use layout result if is_list is explicitly True/False
                if is_list is not None:
                    return {
                        "is_list": is_list,
                        "kind": kind,
                        "detail": detail,
                        "level": lvl,
                    }

                # 4) Parse master txStyles
                ph_type = shape.placeholder_format.type
                master = shape.part.slide.slide_layout.slide_master
                is_list, kind, detail = self._parse_bullet_from_master_text_styles(
                    master, ph_type, lvl
                )

                # Check if master has marker information
                if kind in ("buChar", "buAutoNum", "buBlip"):
                    return {
                        "is_list": True,
                        "kind": kind,
                        "detail": detail,
                        "level": lvl,
                    }
                elif is_list is not None:
                    return {
                        "is_list": is_list,
                        "kind": kind,
                        "detail": detail,
                        "level": lvl,
                    }

        return {
            "is_list": None,
            "kind": None,
            "detail": None,
            "level": lvl,
        }

    def _get_shape_position(
        self, shape: BaseShape, attr: Literal["top", "left"]
    ) -> Optional[int]:
        """Return a shape position attribute as an integer for ordering.

        Args:
            shape: A python-pptx shape object. Property getters that raise are
                silently treated as absent.
            attr: The position attribute to read, ``"top"`` or ``"left"``.

        Returns:
            The attribute value cast to ``int``, or ``None`` if the attribute
            is ``None``-valued or its getter raises ``AttributeError``,
            ``ValueError``, or ``TypeError``.
        """
        # python-pptx wraps an element without a registered class, such as a
        # p:contentPart inside a group, in a plain BaseShape whose getters
        # raise AttributeError.
        try:
            value = shape.top if attr == "top" else shape.left
        except (AttributeError, ValueError, TypeError):
            return None

        if value is None:
            return None

        return int(value)

    def _iter_shapes_by_position(
        self, shapes: Iterable[BaseShape]
    ) -> Iterator[BaseShape]:
        """Iterate shapes in visual top-to-bottom, left-to-right order.

        PowerPoint stores shapes in creation/z-order, which can differ from the
        way content is visually read on a slide. Sorting by position keeps split
        text boxes, such as a subheading followed by its bullet text box, adjacent
        in the extracted document.

        Shapes that share a top-edge within ``row_tolerance`` EMUs of their
        immediate predecessor (after sorting by ``top``) are placed in the same
        row and then sorted left-to-right within that row. Adjacency is evaluated
        against the previous shape's ``top``, not the row's first anchor, so that
        a row can span more than one tolerance step when shapes form a contiguous
        band. Shapes whose position attributes are unavailable or raise an
        exception are placed at the end in their original relative order.

        Args:
            shapes: Iterable of python-pptx shape objects to sort. May be a
                slide's top-level shape collection or the children of a group
                shape.

        Yields:
            Shapes from ``shapes`` in visual reading order (top-to-bottom,
            left-to-right).
        """
        from typing import NamedTuple

        class _ShapeInfo(NamedTuple):
            index: int
            shape: BaseShape
            top: int
            left: int

        row_tolerance = self._SHAPE_ROW_TOLERANCE_EMU
        fallback_position = 2**63 - 1

        entries: list[_ShapeInfo] = []
        for index, shape in enumerate(shapes):
            top = self._get_shape_position(shape, "top")
            left = self._get_shape_position(shape, "left")
            entries.append(
                _ShapeInfo(
                    index=index,
                    shape=shape,
                    top=top if top is not None else fallback_position,
                    left=left if left is not None else fallback_position,
                )
            )

        entries.sort(key=lambda si: (si.top, si.index))

        rows: list[list[_ShapeInfo]] = []
        current_row: list[_ShapeInfo] = []
        prev_top = None

        for entry in entries:
            if prev_top is None or entry.top - prev_top <= row_tolerance:
                current_row.append(entry)
                prev_top = entry.top
            else:
                rows.append(current_row)
                current_row = [entry]
                prev_top = entry.top

        if current_row:
            rows.append(current_row)

        for row in rows:
            for si in sorted(row, key=lambda si: (si.left, si.index)):
                yield si.shape

    def _get_run_format(self, run: _Run) -> Formatting:
        """Build a `Formatting` object from the properties that a run sets itself.

        `font.bold`, `font.italic` and `font.underline` are `None` when the run does
        not set them, because PowerPoint can inherit the value from the paragraph,
        the placeholder, the layout or the theme. Such a value is reported as
        `False`, so a run that inherits bold is not reported as bold. Strikethrough
        and script are not read: the public `Font` API of python-pptx does not
        expose them, so they keep the `Formatting` defaults.

        Args:
            run: The run to read.

        Returns:
            The bold, italic and underline state as set on the run.
        """
        font = run.font
        return Formatting(
            bold=bool(font.bold),
            italic=bool(font.italic),
            underline=bool(font.underline),
        )

    def _get_run_hyperlink_target(self, run: _Run) -> Optional[Union[AnyUrl, Path]]:
        """Resolve a run's hyperlink to a URL or local path, or `None`.

        Only a link to a URL or a file is kept. Other click actions, such as a
        jump to another slide, also carry a relationship target (`slide2.xml`),
        but it is not something a reader can follow.

        Args:
            run: The run whose click action is read.

        Returns:
            An `AnyUrl` for an address with a scheme, a `Path` for a scheme-less
            address, or `None` when the run has no link, the action is not a
            link, the relationship is gone, or the address is malformed.
        """
        try:
            # `ActionSetting` reads the click action of a shape or a run; its
            # annotation names `BaseShape`, but only `part` is used.
            click_action = ActionSetting(
                run._r.get_or_add_rPr(), cast("BaseShape", run)
            )
            if click_action.action not in (PP_ACTION.HYPERLINK, PP_ACTION.OPEN_FILE):
                return None
            address = click_action.hyperlink.address
        except (AttributeError, KeyError):
            # No click action on this run kind, or its relationship is gone.
            return None
        return _hyperlink_target(address)

    def _iter_paragraph_runs(self, paragraph: _Paragraph) -> list[_ParagraphRun]:
        """Split a paragraph into `(label, text, formatting, hyperlink)` units.

        Adjacent text runs that carry the same formatting and the same link merge
        into one unit, because PowerPoint often splits a word across runs, for
        example for spell check. An equation becomes a `FORMULA` unit.

        Args:
            paragraph: The paragraph to read.

        Returns:
            The runs and equations of the paragraph, in document order, with
            adjacent equal runs merged. A unit that holds an equation has no
            formatting and no link.
        """
        elements: list[_ParagraphRun] = []
        for e in _iter_paragraph_elements(paragraph._element):
            if e.tag == f"{{{_MATH_NAMESPACE}}}oMath":
                equation = str(oMath2Latex(e)).strip()
                if equation:
                    elements.append((DocItemLabel.FORMULA, equation, None, None))
            elif isinstance(e, CT_TextLineBreak):
                elements.append((DocItemLabel.TEXT, " ", None, None))
            else:
                run = _Run(e, paragraph)
                elements.append(
                    (
                        DocItemLabel.TEXT,
                        _run_text(e),
                        self._get_run_format(run),
                        self._get_run_hyperlink_target(run),
                    )
                )

        # Merge adjacent text runs that share formatting and hyperlink, so a word
        # split across runs doesn't get a spurious space between its parts.
        coalesced: list[_ParagraphRun] = []
        for label, text, format, hyperlink in elements:
            if (
                coalesced
                and label == DocItemLabel.TEXT
                and coalesced[-1][0] == DocItemLabel.TEXT
                and coalesced[-1][2] == format
                and coalesced[-1][3] == hyperlink
            ):
                prev_text = coalesced[-1][1]
                coalesced[-1] = (label, prev_text + text, format, hyperlink)
            else:
                coalesced.append((label, text, format, hyperlink))
        return coalesced

    def _add_list_item_with_formatting(
        self,
        doc: DoclingDocument,
        elements: list[_ParagraphRun],
        marker: str,
        enumerated: bool,
        parent: ListGroup,
        make_prov: Callable[[str], ProvenanceItem],
        content_layer: Optional[ContentLayer] = None,
    ) -> ListItem:
        """Add one list item and keep the formatting and links of its runs.

        A paragraph with one run gives the item its text, formatting and link.
        Several runs, or an equation, go into an inline group under the item,
        which then has empty text.

        Args:
            doc: The document to add the item to.
            elements: The runs of the paragraph, as `_iter_paragraph_runs`
                returns them.
            marker: The bullet or number to show, or an empty string.
            enumerated: Whether the item belongs to a numbered list.
            parent: The list group that holds the item.
            make_prov: Build the provenance of a text from the shape's box.
            content_layer: The layer of the item and of its inline children.

        Returns:
            The new list item.
        """
        non_empty = _block_runs(elements)
        has_equations = any(label == DocItemLabel.FORMULA for label, *_ in non_empty)
        if len(non_empty) <= 1 and not has_equations:
            _, text, format, hyperlink = (
                non_empty[0] if non_empty else (DocItemLabel.TEXT, "", None, None)
            )
            return doc.add_list_item(
                marker=marker,
                enumerated=enumerated,
                parent=parent,
                text=text,
                prov=make_prov(text),
                formatting=format,
                hyperlink=hyperlink,
                content_layer=content_layer,
            )

        item = doc.add_list_item(
            marker=marker,
            enumerated=enumerated,
            parent=parent,
            text="",
            prov=make_prov(""),
            content_layer=content_layer,
        )
        inline_parent = doc.add_inline_group(parent=item, content_layer=content_layer)
        for label, text, format, hyperlink in non_empty:
            doc.add_text(
                label=label,
                parent=inline_parent,
                text=text,
                prov=make_prov(text),
                formatting=format,
                hyperlink=hyperlink,
                content_layer=content_layer,
            )
        return item

    def _handle_text_elements(
        self,
        shape,
        parent_slide,
        slide_ind,
        doc: DoclingDocument,
        slide_size,
        paragraph_runs: list[list[_ParagraphRun]],
    ):
        # Lists that are open, outermost first; a deeper paragraph level opens a
        # list nested under the last item of the enclosing one.
        open_lists: list[_OpenList] = []
        doc_label = DocItemLabel.LIST_ITEM

        # Footer, date and slide-number placeholders are slide chrome, like page
        # headers and footers in a PDF.
        content_layer = None
        if shape.is_placeholder and shape.placeholder_format.type in (
            PP_PLACEHOLDER.FOOTER,
            PP_PLACEHOLDER.DATE,
            PP_PLACEHOLDER.SLIDE_NUMBER,
        ):
            content_layer = ContentLayer.FURNITURE

        # Every paragraph gets the box of its shape. For a placeholder that
        # inherits its position, python-pptx looks up each coordinate in the
        # slide layout and master, so compute the box once for the shape.
        shape_prov = self._generate_prov(shape, slide_ind, "", slide_size)

        def make_prov(text: str) -> ProvenanceItem:
            return ProvenanceItem(
                page_no=shape_prov.page_no,
                charspan=[0, len(text)],
                bbox=shape_prov.bbox.model_copy(),
            )

        # Iterate through paragraphs to build up text
        for paragraph, paragraph_elements in zip(
            shape.text_frame.paragraphs, paragraph_runs, strict=True
        ):
            is_a_list, bullet_type, auto_number_scheme = self._is_list_item(paragraph)
            p = paragraph._element

            has_equations = any(
                label == DocItemLabel.FORMULA for label, *_ in paragraph_elements
            )
            p_text = "".join(text for _, text, _, _ in paragraph_elements)

            prov = make_prov(p_text)

            if is_a_list:
                enum_marker = ""
                enumerated = bullet_type == "Numbered"
                level = self._get_paragraph_level(p)

                while len(open_lists) > 1 and open_lists[-1].level > level:
                    open_lists.pop()
                # PowerPoint shows no bullet or number on an empty paragraph and
                # does not count it, but it still ends the lists nested deeper.
                if not any(run[1] for run in paragraph_elements):
                    continue
                if not open_lists:
                    open_lists.append(
                        _OpenList(
                            group=doc.add_list_group(
                                name="list",
                                parent=parent_slide,
                                content_layer=content_layer,
                            ),
                            level=level,
                        )
                    )
                elif level > open_lists[-1].level:
                    open_lists.append(
                        _OpenList(
                            group=doc.add_list_group(
                                name="list",
                                parent=open_lists[-1].last_item,
                                content_layer=content_layer,
                            ),
                            level=level,
                        )
                    )
                current = open_lists[-1]

                if enumerated:
                    if current.counter == 0:
                        current.counter = self._get_auto_number_start(p) - 1
                    current.counter += 1
                    enum_marker = _auto_number_marker(
                        current.counter, auto_number_scheme
                    )

                current.last_item = self._add_list_item_with_formatting(
                    doc=doc,
                    elements=paragraph_elements,
                    marker=enum_marker,
                    enumerated=enumerated,
                    parent=current.group,
                    make_prov=make_prov,
                    content_layer=content_layer,
                )
            else:  # is paragraph not a list item
                open_lists.clear()
                # A title placeholder gives a TITLE item; the other text is TEXT.
                doc_label = DocItemLabel.TEXT
                if shape.is_placeholder:
                    placeholder_type = shape.placeholder_format.type
                    if placeholder_type in [
                        PP_PLACEHOLDER.CENTER_TITLE,
                        PP_PLACEHOLDER.TITLE,
                    ]:
                        # It's a title
                        doc_label = DocItemLabel.TITLE

                if has_equations:
                    has_text = any(
                        label != DocItemLabel.FORMULA and text.strip()
                        for label, text, _, _ in paragraph_elements
                    )
                    fragment_parent = parent_slide
                    if has_text and doc_label == DocItemLabel.TITLE:
                        fragment_parent = doc.add_text(
                            label=doc_label,
                            parent=parent_slide,
                            text="",
                            prov=prov,
                        )
                    parent = (
                        doc.add_inline_group(
                            parent=fragment_parent, content_layer=content_layer
                        )
                        if has_text
                        else fragment_parent
                    )
                    for label, text, format, hyperlink in _trim_fragment_edges(
                        paragraph_elements
                    ):
                        # Without an inline group the formulas are separate blocks.
                        if has_text or label == DocItemLabel.FORMULA:
                            doc.add_text(
                                label=label,
                                parent=parent,
                                text=text,
                                prov=make_prov(text),
                                content_layer=content_layer,
                                formatting=format,
                                hyperlink=hyperlink,
                            )
                elif doc_label == DocItemLabel.TITLE:
                    # A title is one outline-level item: it keeps a link that all
                    # its runs share, but not run formatting, which comes from the
                    # theme.
                    doc.add_text(
                        label=doc_label,
                        parent=parent_slide,
                        text=p_text,
                        prov=prov,
                        hyperlink=_shared_hyperlink(_block_runs(paragraph_elements)),
                        content_layer=content_layer,
                    )
                else:
                    # One item per run, in an inline group when there are several.
                    non_empty = _block_runs(paragraph_elements)
                    text_parent = (
                        doc.add_inline_group(
                            parent=parent_slide, content_layer=content_layer
                        )
                        if len(non_empty) > 1
                        else parent_slide
                    )
                    for _, text, format, hyperlink in non_empty:
                        doc.add_text(
                            label=doc_label,
                            parent=text_parent,
                            text=text,
                            prov=make_prov(text),
                            formatting=format,
                            hyperlink=hyperlink,
                            content_layer=content_layer,
                        )
        return

    def _rasterize_metafile(self, image_bytes: bytes) -> Optional[Image.Image]:
        """Rasterize a raw EMF or WMF picture via LibreOffice.

        LibreOffice converts a standalone ``.emf``/``.wmf`` to PDF directly, so
        no wrapper document is needed; the first page is then rendered with
        docling-parse. This is the same route ``_render_chart_image`` already
        takes for native charts.

        Args:
            image_bytes: Raw metafile data.

        Returns:
            A PIL Image, or None when LibreOffice is unavailable or the
            conversion fails.
        """
        converter = self._get_libreoffice_converter()
        if converter is None:
            if not self._metafile_hint_emitted:
                self._metafile_hint_emitted = True
                _log.warning(_IMAGE_RENDER_HINT)
            return None

        suffix = ".wmf" if image_bytes[:4] == WMF_PLACEABLE_MAGIC else ".emf"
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
            _log.debug("EMF/WMF rasterization via LibreOffice failed: %s", exc)
            return None
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    @staticmethod
    def _picture_fill_rid(shape) -> Optional[str]:
        """Return the relationship id of a shape's embedded picture fill.

        A shape filled with a picture (Format Shape > Fill > Picture) is a
        ``p:sp`` whose ``p:spPr`` holds an ``a:blipFill``; python-pptx reads it
        as an ``Autoshape``, not a ``Picture``. Other fill kinds give ``None``.
        A picture fill without an embedded image (for example one that only
        links an external file with ``r:link``) also gives ``None``, with a
        warning, because its image is not in the package.
        """
        sp_pr = shape._element.find(qn("p:spPr"))
        if sp_pr is None:
            return None
        blip = sp_pr.find(f"{qn('a:blipFill')}/{qn('a:blip')}")
        if blip is None:
            return None
        rid = blip.get(qn("r:embed"))
        if not rid:
            warnings.warn(
                "Skipping picture fill without an embedded image",
                UserWarning,
                stacklevel=2,
            )
            return None
        return rid

    def _handle_pictures(
        self, shape, parent_slide, slide_ind, doc, slide_size, fill_rid=None
    ):
        # Read the picture out of the package. A shape that slips past other
        # tools' parsers can still fail here, and there is nothing to record.
        try:
            if fill_rid is not None:
                # The picture fill of an ordinary shape lives in the image part
                # its a:blip references.
                image = shape.part.related_part(fill_rid).image
            elif isinstance(shape, Movie):
                # A video shows its poster frame where a picture shows its image.
                image = shape.poster_frame
                if image is None:
                    raise ValueError("video has no poster frame")
            else:
                image = shape.image
            image_bytes = image.blob
            im_dpi, _ = image.dpi
            prov = self._generate_prov(shape, slide_ind, "", slide_size)
        except (
            UnidentifiedImageError,
            InvalidXmlError,
            KeyError,
            AttributeError,
            ValueError,
            OSError,
        ) as e:
            warnings.warn(
                f"Skipping malformed picture shape: {e}",
                UserWarning,
                stacklevel=2,
            )
            return

        try:
            image_ref = self._decode_picture(image_bytes, im_dpi)
        except (
            Image.DecompressionBombError,
            UnidentifiedImageError,
            OSError,
            ValueError,
        ) as e:
            warnings.warn(
                f"Skipping malformed picture shape: {e}",
                UserWarning,
                stacklevel=2,
            )
            return

        if (media := self._media_of(shape)) is not None:
            # A video or audio object: a track, with its picture as the cover.
            kind, ref = media
            doc.add_track(
                parent=parent_slide,
                image=image_ref,
                prov=prov,
                audio=ref if kind == "audio" else None,
                video=ref if kind == "video" else None,
            )
            return
        doc.add_picture(
            parent=parent_slide,
            image=image_ref,
            caption=None,
            prov=prov,
        )
        return

    @staticmethod
    def _media_of(shape) -> Optional[tuple[MediaKind, MediaRef]]:
        """Return the video or audio file that a picture shape plays.

        PowerPoint draws a video or audio object as a picture: its poster frame
        or a speaker icon. A media element in the shape's ``p:nvPr`` gives the
        kind, and its relationship (or the ``p14:media`` one) gives the file:
        a part inside the package, or an external link.
        """
        media_files = [
            element
            for element in shape._element.xpath("./p:nvPicPr/p:nvPr/a:*")
            if etree.QName(element).localname in _MEDIA_FILE_KINDS
        ]
        if not media_files:
            return None
        kind = _MEDIA_FILE_KINDS[etree.QName(media_files[0]).localname]

        rels = shape.part.rels
        r_ids = [
            r_id
            for element in (*shape._element.iter(_P14_MEDIA), media_files[0])
            for attribute in (qn("r:embed"), qn("r:link"))
            if (r_id := element.get(attribute)) is not None and r_id in rels
        ]
        if not r_ids:
            return None
        rel = rels[r_ids[0]]
        location = (
            rel.target_ref if rel.is_external else rel.target_part.partname.membername
        )
        if (ref := media_ref(kind, location)) is None:
            return None
        return kind, ref

    def _decode_picture(self, image_bytes: bytes, dpi: int) -> Optional[ImageRef]:
        """Open the bytes of a picture as an image.

        Args:
            image_bytes: The picture as stored in the package.
            dpi: The resolution the picture declares.

        Returns:
            The image. A metafile that Pillow cannot draw is rasterized with
            LibreOffice, and gives None when that is not possible.

        Raises:
            UnidentifiedImageError, OSError, ValueError: The bytes are neither
                a supported raster image nor a metafile.
        """
        try:
            pil_image = normalize_image_for_png(
                open_image(image_bytes, PICTURE_IMAGE_FORMATS)
            )
            return ImageRef.from_pil(image=pil_image, dpi=dpi)
        except (UnidentifiedImageError, OSError, ValueError) as e:
            if not is_metafile(image_bytes):
                raise
            # A metafile Pillow cannot draw on this platform. Rasterize it
            # externally when possible, and otherwise still record the picture
            # so its place on the slide survives -- only the pixels are lost.
            _log.debug("Pillow cannot render this metafile: %s", e)
        rasterized = self._rasterize_metafile(image_bytes)
        if rasterized is None:
            return None
        # Rendered from a PDF rather than decoded from the original picture, so
        # the metafile's own dpi no longer describes it; 72 matches the other
        # LibreOffice-rendered images.
        return ImageRef.from_pil(image=rasterized, dpi=72)

    def _handle_tables(self, shape, parent_slide, slide_ind, doc, slide_size):
        # Handling tables, images, charts
        if shape.has_table:
            table = shape.table

            prov = self._generate_prov(shape, slide_ind, "", slide_size)

            rows = [list(row.cells) for row in table.rows]
            num_rows = len(rows)
            num_cols = max((len(cells) for cells in rows), default=0)
            tcells = []

            for row_idx, cells in enumerate(rows):
                for col_idx, cell in enumerate(cells):
                    # The cell's own a:tc element: the col_idx-th a:tc child of
                    # the row_idx-th a:tr. Looking it up with an XPath per cell
                    # scans the table each time.
                    cell_xml = cell._tc
                    row_span = _declared_span(
                        cell_xml.get("rowSpan"), min(MAX_ROWSPAN, num_rows - row_idx)
                    )
                    col_span = _declared_span(
                        cell_xml.get("gridSpan"), min(MAX_COLSPAN, num_cols - col_idx)
                    )

                    cell_text = _text_frame_text(cell.text_frame).strip()
                    icell = TableCell(
                        text=cell_text,
                        row_span=row_span,
                        col_span=col_span,
                        start_row_offset_idx=row_idx,
                        end_row_offset_idx=row_idx + row_span,
                        start_col_offset_idx=col_idx,
                        end_col_offset_idx=col_idx + col_span,
                        column_header=row_idx == 0,
                        row_header=False,
                    )
                    if len(cell_text) > 0:
                        tcells.append(icell)
            # Initialize Docling TableData
            data = TableData(num_rows=num_rows, num_cols=num_cols, table_cells=[])
            # Populate
            for tcell in tcells:
                data.table_cells.append(tcell)
            if len(tcells) > 0:
                # If table is not fully empty...
                # Create Docling table
                doc.add_table(parent=parent_slide, data=data, prov=prov)
        return

    @staticmethod
    def _chart_classifications(plots: list[Any]) -> list[PictureClassificationLabel]:
        """Return the classification labels of a chart, one per plot type.

        Each plot is classified by its tag, so a ``c:bar3DChart`` plot is a bar
        chart. The labels follow the drawing order, so the back-most plot gives
        the main label. A label is listed once, even when several plots share
        it.

        Args:
            plots: The chart's plot elements, back-most first.

        Returns:
            The labels, or ``[OTHER_CHART]`` when the chart has no plot.
        """
        labels: list[PictureClassificationLabel] = []
        for x_chart in plots:
            label = _CHART_TAGNAME_TO_CLASSIFICATION.get(
                etree.QName(x_chart).localname, PictureClassificationLabel.OTHER_CHART
            )
            if label not in labels:
                labels.append(label)
        return labels or [PictureClassificationLabel.OTHER_CHART]

    @staticmethod
    def _plot_series(x_chart: Any) -> list[tuple[Any, Any]]:
        """Return the series of a plot, in the order of their ``c:order``.

        python-pptx has no plot class for some plot types (3-D bar, line and
        pie, stock, surface, bar-of-pie) and no series class for 3-D area
        plots. Their ``c:ser`` elements still have the same structure, so a
        python-pptx series class reads the series of every plot type.

        Args:
            x_chart: The plot element, such as ``c:bar3DChart``.

        Returns:
            One ``(c:ser element, python-pptx series)`` pair per series.
        """
        series_class = (
            XySeries
            if etree.QName(x_chart).localname in _XY_PLOT_TAGNAMES
            else BarSeries
        )
        sers = sorted(x_chart.iterchildren(qn("c:ser")), key=lambda ser: ser.order.val)
        return [(ser, series_class(ser)) for ser in sers]

    @staticmethod
    def _chart_title_text(chart: Any) -> Optional[str]:
        """Return the chart's title text, or None when it has no title.

        Args:
            chart: A python-pptx ``Chart`` object.

        Returns:
            The stripped title text, or None.
        """
        if not chart.has_title:
            return None
        title = chart.chart_title
        # text_frame would replace a title linked to a cell with empty rich text.
        text = (
            _text_frame_text(title.text_frame).strip() if title.has_text_frame else ""
        )
        if not text:
            text = "".join(
                chart.element.chart.xpath("./c:title/c:tx/c:strRef//c:v/text()")
            ).strip()
        return text or None

    @staticmethod
    def _cell_text(value: Any) -> str:
        """Format a chart category label or data value as cell text.

        python-pptx returns numeric series values as floats and empty points as
        None. Integer-valued floats are rendered without a trailing ``.0`` so the
        reconstructed table reads like the source data (``120`` not ``120.0``).

        Args:
            value: A category label or data point (str, float, int, or None).

        Returns:
            The value as a string ("" for None).
        """
        if value is None:
            return ""
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)

    @staticmethod
    def _category_axis(chart: Any, x_chart: Any) -> Any:
        """Return the category or date axis that a plot is drawn against.

        The axis is matched by ``c:axId``. ``chart.category_axis`` would return
        the first ``c:catAx`` even when the plot uses a ``c:dateAx``, so it can
        pick the hidden axis of a secondary plot.

        Args:
            chart: A python-pptx ``Chart`` object.
            x_chart: The plot element, such as ``c:barChart``.

        Returns:
            The ``c:catAx`` or ``c:dateAx`` element, or None for a plot without
            one, such as a pie or a scatter plot.
        """
        axis_ids = {
            axis_id.get("val") for axis_id in x_chart.iterchildren(qn("c:axId"))
        }
        for axis in chart.element.chart.plotArea.xpath("./c:catAx | ./c:dateAx"):
            if axis_ids.intersection(axis.xpath("./c:axId/@val")):
                return axis
        return None

    @staticmethod
    def _x_axis(chart: Any, x_chart: Any) -> Any:
        """Return the horizontal value axis of an XY plot by its ``c:axId``.

        A bubble plot has two ``c:valAx`` axes. The first ``c:axId`` of the
        plot names its horizontal axis, as in python-pptx's ``category_axis``
        property. Matching the id keeps the axes of a secondary plot separate.

        Args:
            chart: A python-pptx ``Chart`` object.
            x_chart: The plot element, such as ``c:bubbleChart``.

        Returns:
            The matching ``c:valAx`` element, or None.
        """
        axis_ids = [
            axis_id.get("val") for axis_id in x_chart.iterchildren(qn("c:axId"))
        ]
        if not axis_ids:
            return None
        for axis in chart.element.chart.plotArea.xpath("./c:valAx"):
            if axis_ids[0] in axis.xpath("./c:axId/@val"):
                return axis
        return None

    @staticmethod
    def _categories_are_dates(axis: Any, ser: Any) -> bool:
        """Return True when an axis shows its categories as dates.

        A date axis always does. A text axis does when its number format is a
        date format. That format is the axis's own, unless the axis links it to
        the source data, in which case it is the format of the cached
        categories.

        Args:
            axis: The plot's ``c:catAx`` or ``c:dateAx`` element.
            ser: The first ``c:ser`` element of the plot.

        Returns:
            True when the categories are dates.
        """
        if axis.tag == qn("c:dateAx"):
            return True
        number_format = axis.find(qn("c:numFmt"))
        if number_format is not None and number_format.get("sourceLinked") not in (
            "1",
            "true",
        ):
            format_code = number_format.get("formatCode", "")
        else:
            format_code = "".join(ser.xpath("./c:cat//c:numCache/c:formatCode/text()"))
        return _is_date_format(format_code)

    @staticmethod
    def _axis_title_text(axis: Any) -> str:
        """Return the title text of a chart axis, or "" when it has none.

        The XML is read directly, because python-pptx's ``axis_title`` adds a
        title element to an axis without one. A title linked to a cell keeps its
        text in the cell cache instead of in rich text.

        Args:
            axis: A ``c:catAx``, ``c:dateAx`` or ``c:valAx`` element.

        Returns:
            The title text, with one space between paragraphs.
        """
        paragraphs = [
            "".join(paragraph.xpath(".//a:t/text()")).strip()
            for paragraph in axis.xpath("./c:title/c:tx/c:rich/a:p")
        ]
        text = " ".join(paragraph for paragraph in paragraphs if paragraph)
        if not text:
            text = "".join(axis.xpath("./c:title/c:tx/c:strRef//c:v/text()"))
        return text.strip()

    @staticmethod
    def _declared_points(source: Any, texts: dict[int, str]) -> dict[int, str]:
        """Keep the cached points below the declared ``c:ptCount``.

        python-pptx reads the indexes below the declared ``c:ptCount``, and
        none when the count is missing. The same rule applies here, but the
        count only filters the points that are present. It never sizes a list,
        so a large declared count cannot use much memory.

        Args:
            source: A ``c:cat``, ``c:val`` or ``c:yVal`` element.
            texts: The text of each cached point, keyed by its ``idx``.

        Returns:
            The points with an index below the declared count.
        """
        counts = source.xpath(".//c:ptCount/@val")
        if not counts:
            return {}
        count = int(counts[0])
        return {idx: text for idx, text in texts.items() if idx < count}

    def _series_cache_values(self, source: Any, max_rows: int) -> list[str]:
        """Return one formatted text per cached point of a chart value source.

        Args:
            source: A ``c:xVal``, ``c:val``, ``c:yVal`` or ``c:bubbleSize``
                element, or None when the series has no cache.
            max_rows: The most data rows that the chart table keeps.

        Returns:
            One value per index, up to the last cached value.
        """
        if source is None:
            return []
        texts: dict[int, str] = {}
        for point in source.xpath(".//c:pt"):
            texts.setdefault(point.idx, self._cell_text(point.value))
        return chart_points_to_list(self._declared_points(source, texts), max_rows)

    def _category_labels(
        self, chart: Any, axis: Any, x_chart: Any, max_rows: int
    ) -> list[str]:
        """Return the category labels of a plot, with dates in ISO 8601.

        The labels are read from the first series, as python-pptx's
        ``plot.categories`` reads them, because python-pptx has no plot class
        for some plot types. A multi-level axis gives the labels of its leaf
        level. A category without a cached label gives "".

        Args:
            chart: A python-pptx ``Chart`` object.
            axis: The plot's category axis, or None.
            x_chart: The plot element, such as ``c:barChart``.
            max_rows: The most data rows that the chart table keeps.

        Returns:
            One label per category, up to the last cached label.
        """
        ser = x_chart.find(qn("c:ser"))
        if ser is None:
            return []
        cat = ser.find(qn("c:cat"))
        if cat is None:
            return []
        points = cat.xpath(".//c:lvl[1]/c:pt") or cat.xpath(".//c:pt")
        texts = {point.idx: point.v.text or "" for point in points}
        labels = chart_points_to_list(self._declared_points(cat, texts), max_rows)
        if axis is None or not self._categories_are_dates(axis, ser):
            return labels
        date1904 = bool(chart.element.date_1904)
        return [_serial_to_iso(label, date1904) for label in labels]

    def _series_values(self, ser: Any, x_chart: Any, max_rows: int) -> list[str]:
        """Return the cached values of a chart series, one per point index.

        python-pptx's ``series.values`` runs one XPath query for each index
        below the declared ``c:ptCount``. Here the ``c:pt`` elements that are
        present are read once, so the time and the memory follow the size of
        the chart part. As in python-pptx, the first point with a given index
        gives the value, and an index without a point gives "".

        Args:
            ser: A ``c:ser`` element.
            x_chart: The plot element that holds the series.
            max_rows: The most data rows that the chart table keeps.

        Returns:
            One value per index, up to the last cached value.
        """
        is_xy = etree.QName(x_chart).localname in _XY_PLOT_TAGNAMES
        source = ser.find(qn("c:yVal" if is_xy else "c:val"))
        return self._series_cache_values(source, max_rows)

    def _chart_to_table_data(self, chart: Any, plots: list[Any]) -> Optional[TableData]:
        """Reconstruct a chart's underlying data grid as a TableData.

        Unlike the Excel backend, the chart caches the plotted numbers on each
        series and the category labels with the first series — no workbook
        reference resolution is needed. ``build_chart_table`` lays the table
        out. The lists are limited to the rows that the table can keep before
        they are made, so a large declared point count uses no memory.

        The series of every plot become columns in drawing order, so a
        combination chart keeps its line series next to its column series.
        The categories come from the first plot that has them, and the title of
        that plot's category axis goes in the top-left cell.

        A bubble plot has no categories: each series carries x values in
        ``c:xVal``, y values in ``c:yVal`` and sizes in ``c:bubbleSize``. The
        first series' x values head the table under the x-axis title. A series
        with different x values gets a ``"<name> (X)"`` column immediately
        before its y column, and every series gets a ``"<name> (size)"``
        column. Series with the same x values share the first column.

        Args:
            chart: A python-pptx ``Chart`` object.
            plots: The chart's plot elements, back-most first.

        Returns:
            A TableData, or None if the chart exposes no usable series or no
            populated data row.
        """
        num_columns = 1
        for x_chart in plots:
            series_count = len(x_chart.findall(qn("c:ser")))
            if etree.QName(x_chart).localname == "bubbleChart":
                num_columns += 3 * series_count
            else:
                num_columns += series_count
        max_rows = max_chart_data_rows(num_columns)
        category_levels: list[list[str]] = []
        categories: list[str] = []
        corner = ""
        columns: list[tuple[str, list[str]]] = []
        first_bubble_series = True
        for x_chart in plots:
            is_bubble = etree.QName(x_chart).localname == "bubbleChart"
            if is_bubble:
                if not categories and not category_levels and first_bubble_series:
                    x_axis = self._x_axis(chart, x_chart)
                    corner = self._axis_title_text(x_axis) if x_axis is not None else ""
            elif not categories and not category_levels:
                axis = self._category_axis(chart, x_chart)
                ser = x_chart.find(qn("c:ser"))
                category_levels = read_chart_category_levels(
                    ser.find(qn("c:cat")) if ser is not None else None, max_rows
                )
                if not category_levels:
                    categories = self._category_labels(chart, axis, x_chart, max_rows)
                corner = self._axis_title_text(axis) if axis is not None else ""
            for ser, _ in self._plot_series(x_chart):
                # python-pptx's series.name reads cached references only, not c:tx/c:v.
                names = ser.xpath("./c:tx/c:v/text() | ./c:tx/c:strRef//c:v/text()")
                name = names[0] if names else ""
                values = self._series_values(ser, x_chart, max_rows)
                if is_bubble:
                    x_values = self._series_cache_values(
                        ser.find(qn("c:xVal")), max_rows
                    )
                    if first_bubble_series and not categories and not category_levels:
                        categories = x_values
                    elif x_values != categories:
                        x_name = f"{name} (X)" if name else "X"
                        columns.append((x_name, x_values))
                    first_bubble_series = False
                    columns.append((name, values))
                    size_name = f"{name} (size)" if name else "size"
                    columns.append(
                        (
                            size_name,
                            self._series_cache_values(
                                ser.find(qn("c:bubbleSize")), max_rows
                            ),
                        )
                    )
                    continue
                columns.append((name, values))

        if not columns:
            return None
        if category_levels:
            return build_chart_grid(
                [
                    (corner if idx == 0 else "", level)
                    for idx, level in enumerate(category_levels)
                ],
                columns,
            )
        return build_chart_table(categories, columns, corner)

    def _handle_chart(self, shape, parent_slide, slide_ind, doc, slide_size):
        """Add a native chart shape as a classified PictureItem with its data.

        Each chart becomes a PictureItem whose meta carries (a) the chart-type
        classification and (b) the chart's plotted numbers reconstructed as a
        TableData. A combination chart gets one prediction per plot type, and
        the back-most plot gives the main one. The chart title, if any, becomes
        the picture caption. When ``render_chart_images`` is enabled and
        LibreOffice is available, a rendered image is attached; on any
        rendering failure the picture keeps its classification and data without
        an image.

        Args:
            shape: The python-pptx graphic-frame shape holding the chart.
            parent_slide: The parent slide group.
            slide_ind: Zero-based slide index.
            doc: The DoclingDocument to update.
            slide_size: The slide size, used for provenance.
        """
        try:
            chart = shape.chart
        except (ValueError, KeyError, InvalidXmlError) as exc:
            warnings.warn(
                f"Skipping malformed chart shape: {exc}",
                UserWarning,
                stacklevel=2,
            )
            return

        try:
            plots = list(chart.element.chart.plotArea.xCharts)
        except InvalidXmlError as exc:
            _log.warning("Could not read the plots of a chart: %s", exc)
            plots = []
        labels = self._chart_classifications(plots)
        caption_text = self._chart_title_text(chart)
        try:
            table_data = self._chart_to_table_data(chart, plots)
        except (AttributeError, ValueError, KeyError, InvalidXmlError) as exc:
            _log.warning("Could not extract chart data: %s", exc)
            table_data = None
        content = ChartContent(labels=labels, title=caption_text, table=table_data)

        image_ref = None
        if self._render_charts:
            try:
                chart_image = self._render_chart_image(slide_ind, shape.shape_id)
                if chart_image is not None:
                    image_ref = ImageRef.from_pil(image=chart_image, dpi=72)
            except Exception:
                _log.warning(
                    "could not render a chart image; keeping chart data without image",
                    exc_info=True,
                )

        self._add_chart_picture(
            shape, content, image_ref, parent_slide, slide_ind, doc, slide_size
        )

    def _add_chart_picture(
        self,
        shape,
        content: ChartContent,
        image_ref: Optional[ImageRef],
        parent_slide,
        slide_ind,
        doc,
        slide_size,
    ) -> None:
        """Add a chart as a PictureItem with its classification and data.

        The chart title, if any, becomes the picture caption.

        Args:
            shape: The graphic-frame shape holding the chart.
            content: The chart's classification labels, title and data.
            image_ref: The chart's image, or None.
            parent_slide: The parent slide group.
            slide_ind: Zero-based slide index.
            doc: The DoclingDocument to update.
            slide_size: The slide size, used for provenance.
        """
        prov = self._generate_prov(shape, slide_ind, "", slide_size)
        caption_item = (
            doc.add_text(
                label=DocItemLabel.CAPTION,
                text=content.title,
                parent=parent_slide,
                prov=self._generate_prov(shape, slide_ind, content.title, slide_size),
            )
            if content.title
            else None
        )

        picture = doc.add_picture(
            parent=parent_slide,
            image=image_ref,
            caption=caption_item,
            prov=prov,
        )
        picture.meta = PictureMeta(
            classification=PictureClassificationMetaField(
                predictions=[
                    PictureClassificationPrediction(class_name=label)
                    for label in content.labels
                ]
            ),
            tabular_chart=(
                TabularChartMetaField(chart_data=content.table)
                if content.table is not None
                else None
            ),
        )

    def _handle_chartex(self, shape, parent_slide, slide_ind, doc, slide_size):
        """Add an Office 2016 chart, such as a waterfall or treemap, as a picture.

        The chart is a ``cx:chart`` in the graphic frame, which PowerPoint puts
        in the ``mc:Choice`` of an ``mc:AlternateContent``. Its classification,
        title and data come from the chartex part (see ``read_chartex``). The
        image is the picture that PowerPoint keeps in ``mc:Fallback`` for
        applications that cannot draw the chart, when there is one. LibreOffice
        does not draw these charts, so ``render_chart_images`` does not apply.
        A part that cannot be read still gives a picture, with no data.

        Args:
            shape: The graphic-frame shape holding the chart.
            parent_slide: The parent slide group.
            slide_ind: Zero-based slide index.
            doc: The DoclingDocument to update.
            slide_size: The slide size, used for provenance.
        """
        rid = shape._element.find(_CHARTEX_CHART_PATH).get(qn("r:id"), "")
        try:
            content = read_chartex(parse_xml(shape.part.related_part(rid).blob))
        except (KeyError, ValueError, etree.XMLSyntaxError) as exc:
            _log.warning("Could not read an Office 2016 chart: %s", exc)
            content = ChartContent(
                labels=[PictureClassificationLabel.OTHER_CHART], title=None, table=None
            )

        self._add_chart_picture(
            shape,
            content,
            self._chartex_fallback_image(shape),
            parent_slide,
            slide_ind,
            doc,
            slide_size,
        )

    def _chartex_fallback_image(self, shape) -> Optional[ImageRef]:
        """Return the picture PowerPoint keeps for a chartex chart, if any.

        Args:
            shape: The graphic frame of the chart.

        Returns:
            The image of the ``p:pic`` in the ``mc:Fallback`` next to the
            frame's ``mc:Choice``, or None when there is no such picture or it
            cannot be read.
        """
        choice = shape._element.getparent()
        if choice is None or choice.tag != _MC_CHOICE:
            return None
        blip = choice.getparent().find(
            f"{{{_MC_NAMESPACE}}}Fallback/{qn('p:pic')}/{qn('p:blipFill')}/{qn('a:blip')}"
        )
        if blip is None or not blip.get(qn("r:embed")):
            return None
        try:
            image = shape.part.related_part(blip.get(qn("r:embed"))).image
            return self._decode_picture(image.blob, image.dpi[0])
        except (
            UnidentifiedImageError,
            InvalidXmlError,
            KeyError,
            AttributeError,
            ValueError,
            OSError,
        ) as exc:
            _log.warning("Could not read the fallback image of a chart: %s", exc)
            return None

    def _get_libreoffice_converter(self) -> Optional[Callable]:
        """Lazily initialize and return a LibreOffice converter callable.

        The converter accepts ``(input_path, output_path)`` and converts the
        input file to PDF.

        Returns:
            A converter callable, or None when LibreOffice or docling-parse is
            not available; `get_docx_to_pdf_converter` checks for both.
        """
        if self.pptx_to_pdf_converter_init:
            return self.pptx_to_pdf_converter

        self.pptx_to_pdf_converter_init = True
        self.pptx_to_pdf_converter = get_docx_to_pdf_converter()
        if self.pptx_to_pdf_converter is None:
            _log.debug("LibreOffice not found — PPTX charts will not be rendered.")
        return self.pptx_to_pdf_converter

    @staticmethod
    def _find_chart_frame(sp_tree, chart_shape_id: int):
        """Return the graphic frame of the chart carrying ``chart_shape_id``.

        The lookup is scoped to ``p:graphicFrame`` elements whose own
        ``p:cNvPr`` carries the id, because shape ids are not reliably unique
        within a slide: an ``mc:AlternateContent`` block repeats the same shape
        with the same id in its ``mc:Choice`` and ``mc:Fallback``, and some
        generators emit duplicates outright. Frames inside an
        ``mc:AlternateContent`` are skipped — python-pptx does not treat them as
        slide shapes, so a chart is never reached through one — and a frame
        actually holding a chart wins over any other candidate.

        Args:
            sp_tree: The slide's ``p:spTree`` element.
            chart_shape_id: The ``shape_id`` of the chart's graphic frame.

        Returns:
            The matching ``p:graphicFrame`` element, or None when the slide
            carries no such frame.
        """
        frames = [
            frame
            for frame in sp_tree.xpath(
                f'.//p:graphicFrame[p:nvGraphicFramePr/p:cNvPr/@id="{int(chart_shape_id)}"]'
            )
            if not any(
                ancestor.tag == _MC_ALTERNATE_CONTENT
                for ancestor in frame.iterancestors()
            )
        ]
        if not frames:
            return None

        chart_path = f"./{qn('a:graphic')}/{qn('a:graphicData')}/{qn('c:chart')}"
        for frame in frames:
            if frame.find(chart_path) is not None:
                return frame
        return frames[0]

    @staticmethod
    def _prune_to_shape(sp_tree, shape_element) -> None:
        """Strip a slide down to one shape, keeping the groups that hold it.

        Walks from ``shape_element`` up to ``sp_tree`` and, at every level,
        drops the siblings that are not on that path. A chart nested in a group
        therefore keeps its enclosing ``p:grpSp`` elements, whose ``chOff`` and
        ``chExt`` define the coordinate space its own ``xfrm`` is expressed in;
        re-parenting the chart to the slide instead would move it. The group
        bookkeeping children are never removed, or the file stops being valid.

        Args:
            sp_tree: The slide's ``p:spTree`` element, where pruning stops.
            shape_element: The element of the shape to keep.
        """
        keep_tags = (qn("p:nvGrpSpPr"), qn("p:grpSpPr"))

        node = shape_element
        while node is not sp_tree:
            parent = node.getparent()
            if parent is None:
                return
            for sibling in list(parent):
                if sibling is not node and sibling.tag not in keep_tags:
                    parent.remove(sibling)
            node = parent

    def _isolate_chart_presentation(
        self, slide_ind: int, chart_shape_id: int, out_path: Path
    ) -> bool:
        """Save a copy of the presentation holding only the target chart.

        A fresh copy of the loaded presentation is reopened, every slide except
        the chart's is removed, and on that slide every shape except the chart
        is removed. LibreOffice then renders a single-chart page. The chart's
        graphic frame is looked up anywhere in the shape tree, so one nested in
        a group is found too and only its sibling shapes are dropped.

        Nothing is written when the frame cannot be found: rendering the whole
        untouched slide would attach a slide screenshot as the chart's image,
        which misleads downstream consumers more than having no image at all.

        Args:
            slide_ind: Zero-based index of the slide holding the chart.
            chart_shape_id: The ``shape_id`` of the chart's graphic frame.
            out_path: Destination path for the trimmed ``.pptx``.

        Returns:
            True when the trimmed presentation was written.
        """
        if self.pptx_obj is None:
            return False

        buf = BytesIO()
        self.pptx_obj.save(buf)
        buf.seek(0)
        prs = Presentation(buf)

        slide_id_list = prs.slides._sldIdLst
        slide_ids = list(slide_id_list)
        if slide_ind >= len(slide_ids):
            return False
        target_slide = prs.slides[slide_ind]

        for idx, slide_id in enumerate(slide_ids):
            if idx != slide_ind:
                slide_id_list.remove(slide_id)

        sp_tree = target_slide.shapes._spTree
        chart_frame = self._find_chart_frame(sp_tree, chart_shape_id)
        if chart_frame is None:
            _log.warning(
                "No chart graphic frame with shape id %s on slide %s; "
                "keeping the chart data without an image.",
                chart_shape_id,
                slide_ind + 1,
            )
            return False
        self._prune_to_shape(sp_tree, chart_frame)

        prs.save(str(out_path))
        return True

    def _render_chart_image(
        self, slide_ind: int, chart_shape_id: int
    ) -> Optional[Image.Image]:
        """Render a native chart to an image via LibreOffice.

        PPTX stores charts as vector definitions with no embedded raster. To
        obtain a picture we isolate the chart onto a throwaway single-slide
        presentation, convert that to PDF with LibreOffice — the same external
        tool already used for EMF/WMF images — and rasterize the first page with
        docling-parse, trimming the surrounding whitespace.

        Args:
            slide_ind: Zero-based index of the slide holding the chart.
            chart_shape_id: The ``shape_id`` of the chart's graphic frame.

        Returns:
            A PIL Image, or None when LibreOffice is unavailable or the
            conversion fails.
        """
        converter = self._get_libreoffice_converter()
        if converter is None:
            return None

        temp_dir = Path(mkdtemp())
        try:
            input_path = temp_dir / "chart.pptx"
            output_path = temp_dir / "chart.pdf"
            if not self._isolate_chart_presentation(
                slide_ind, chart_shape_id, input_path
            ):
                return None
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

    def _walk_linear(
        self,
        pptx_obj: presentation.Presentation,
        doc: DoclingDocument,
        author_map: dict[str, tuple[str, str]],
        start_page: int = 1,
        end_page: Optional[int] = None,
    ) -> DoclingDocument:
        # Units of size in PPTX by default are EMU units (English Metric Units)
        slide_width = pptx_obj.slide_width
        slide_height = pptx_obj.slide_height

        self._render_charts = (
            isinstance(self.options, MsPowerpointBackendOptions)
            and self.options.render_chart_images
        )
        if self._render_charts and self._get_libreoffice_converter() is None:
            _log.warning(_CHART_RENDER_HINT)
            self._render_charts = False

        max_levels = 10
        parents = {}  # type: ignore
        for i in range(max_levels):
            parents[i] = None

        # Loop through each slide
        selected_slides = list(enumerate(pptx_obj.slides))[start_page - 1 : end_page]
        for slide_ind, slide in selected_slides:
            parent_slide = doc.add_group(
                name=f"slide-{slide_ind}", label=GroupLabel.CHAPTER, parent=parents[0]
            )

            slide_size = Size(width=slide_width, height=slide_height)
            doc.add_page(page_no=slide_ind + 1, size=slide_size)

            def _safe_shape_type(shape):
                """Return shape.shape_type, or None if unrecognized.

                python-pptx raises NotImplementedError for <p:sp> elements
                that don't match any known shape category (placeholder,
                freeform, autoshape, textbox).
                """
                try:
                    return shape.shape_type
                except NotImplementedError:
                    _log.debug("Skipping shape with unrecognized type: %s", shape.name)
                    return None

            def handle_shapes(shape, parent_slide, slide_ind, doc, slide_size):
                if not self._is_hidden_shape(shape):
                    handle_shape_content(
                        shape, parent_slide, slide_ind, doc, slide_size
                    )
                    return
                # A hidden shape still goes through the normal handlers, so nothing
                # is lost; whatever they add for it (and, for a group, for every
                # shape inside it) is then moved to the invisible layer.
                known = self._body_item_refs(doc, parent_slide)
                handle_shape_content(shape, parent_slide, slide_ind, doc, slide_size)
                self._hide_new_items(doc, parent_slide, known)

            def handle_shape_content(shape, parent_slide, slide_ind, doc, slide_size):
                handle_groups(shape, parent_slide, slide_ind, doc, slide_size)
                if shape.has_table:
                    # Handle Tables
                    self._handle_tables(shape, parent_slide, slide_ind, doc, slide_size)
                if shape.has_chart:
                    self._handle_chart(shape, parent_slide, slide_ind, doc, slide_size)
                if shape._element.find(_CHARTEX_CHART_PATH) is not None:
                    self._handle_chartex(
                        shape, parent_slide, slide_ind, doc, slide_size
                    )
                if isinstance(shape, (Picture, Movie)):
                    # Handle Pictures, including those inserted into a picture
                    # placeholder, and video shapes, shown by their poster frame
                    self._handle_pictures(
                        shape, parent_slide, slide_ind, doc, slide_size
                    )
                # If shape doesn't have any text, move on to the next shape
                if not isinstance(shape, Shape):
                    return
                fill_rid = self._picture_fill_rid(shape)
                if fill_rid is not None:
                    # A shape filled with a picture: keep the image like a p:pic,
                    # then any text the shape also carries.
                    self._handle_pictures(
                        shape,
                        parent_slide,
                        slide_ind,
                        doc,
                        slide_size,
                        fill_rid=fill_rid,
                    )
                if shape.text is None:
                    return
                if not shape.has_text_frame:
                    _log.warning("Warning: shape has text but not text_frame")
                    return
                # Skip shapes without visible content. A whitespace-only run
                # is still a run, so only count an equation or a run with
                # non-blank text.
                paragraph_runs = [
                    self._iter_paragraph_runs(paragraph)
                    for paragraph in shape.text_frame.paragraphs
                ]
                if not shape.text.strip() and not any(
                    label == DocItemLabel.FORMULA or text.strip()
                    for runs in paragraph_runs
                    for label, text, _, _ in runs
                ):
                    return
                # Handle other text elements, including lists (bullet lists, numbered
                # lists)
                first_new_text = len(doc.texts)
                self._handle_text_elements(
                    shape, parent_slide, slide_ind, doc, slide_size, paragraph_runs
                )
                self._apply_shape_hyperlink(shape, doc.texts[first_new_text:])
                return

            def handle_groups(shape, parent_slide, slide_ind, doc, slide_size):
                if _safe_shape_type(shape) == MSO_SHAPE_TYPE.GROUP:
                    for groupedshape in self._iter_shapes_by_position(
                        self._with_chartex_frames(shape.shapes, shape._element)
                    ):
                        handle_shapes(
                            groupedshape, parent_slide, slide_ind, doc, slide_size
                        )

            # Loop through each shape in the slide
            for shape in self._iter_shapes_by_position(
                self._with_chartex_frames(slide.shapes, slide._element.cSld.spTree)
            ):
                handle_shapes(shape, parent_slide, slide_ind, doc, slide_size)

            # Handle notes slide
            if slide.has_notes_slide:
                notes_slide = slide.notes_slide
                if notes_slide.notes_text_frame is not None:
                    notes_text = _text_frame_text(notes_slide.notes_text_frame).strip()
                    if notes_text:
                        bbox = BoundingBox(l=0, t=0, r=0, b=0)
                        prov = ProvenanceItem(
                            page_no=slide_ind + 1,
                            charspan=[0, len(notes_text)],
                            bbox=bbox,
                        )
                        doc.add_text(
                            label=DocItemLabel.TEXT,
                            parent=parent_slide,
                            text=notes_text,
                            prov=prov,
                            content_layer=ContentLayer.NOTES,
                        )

            # Extract comments for this slide
            self._extract_slide_comments(
                slide, slide_ind, author_map, doc, parent_slide
            )

            if slide._element.get("show") in ("0", "false"):
                self._hide_slide(doc, parent_slide)

        return doc

    @staticmethod
    def _with_chartex_frames(shapes, container: etree._Element) -> list[BaseShape]:
        """Return the shapes of a slide or group, with its Office 2016 charts.

        python-pptx skips the ``mc:AlternateContent`` elements of a shape tree.
        PowerPoint puts each Office 2016 chart, such as a waterfall or treemap,
        in one: the chart frame is in ``mc:Choice``, and ``mc:Fallback`` holds a
        picture of the chart or nothing. Each such chart frame is added as a
        ``GraphicFrame``. Other ``mc:AlternateContent`` elements stay skipped.

        Args:
            shapes: The python-pptx shape collection of the slide or group.
            container: The ``p:spTree`` or ``p:grpSp`` element of ``shapes``.

        Returns:
            The shapes in the order of the shape tree.
        """
        by_element = {shape._element: shape for shape in shapes}
        result: list[BaseShape] = []
        for child in container.iterchildren():
            if child in by_element:
                result.append(by_element[child])
            elif child.tag == _MC_ALTERNATE_CONTENT:
                frame = _chartex_frame(child)
                if frame is not None:
                    result.append(GraphicFrame(frame, shapes))
        return result

    @staticmethod
    def _is_hidden_shape(shape) -> bool:
        """Return True if the shape is hidden in PowerPoint's Selection Pane.

        The flag is ``hidden`` on the shape's ``p:cNvPr`` element, which every
        shape kind carries (text boxes, pictures, groups, graphic frames and
        connectors).
        """
        hidden = shape._element.xpath("./*/p:cNvPr/@hidden")
        return bool(hidden) and hidden[0] in ("1", "true")

    @staticmethod
    def _shape_hyperlink(shape) -> Optional[Union[AnyUrl, Path]]:
        """Return the link attached to the whole shape, if it has one.

        PowerPoint stores such a link as ``a:hlinkClick`` under the shape's
        ``p:cNvPr``. Only a link to a URL or a file is returned: other click
        actions, such as a jump to another slide, also carry a relationship
        target (``slide2.xml``), but it is not something a reader can follow.
        """
        try:
            click_action = shape.click_action
            if click_action.action not in (PP_ACTION.HYPERLINK, PP_ACTION.OPEN_FILE):
                return None
            address = click_action.hyperlink.address
        except (AttributeError, KeyError):
            # No click action on this shape kind, or its relationship is gone.
            return None
        return _hyperlink_target(address)

    @classmethod
    def _apply_shape_hyperlink(cls, shape, items: Sequence[TextItem]) -> None:
        """Give the shape's link to its text items that have no link of their own."""
        if not items:
            return
        hyperlink = cls._shape_hyperlink(shape)
        if hyperlink is None:
            return
        for item in items:
            if item.hyperlink is None:
                item.hyperlink = hyperlink

    @staticmethod
    def _body_item_refs(doc: DoclingDocument, parent_slide: GroupItem) -> set[str]:
        return {
            item.self_ref
            for item, _ in doc.iterate_items(
                root=parent_slide,
                with_groups=True,
                traverse_pictures=True,
                included_content_layers={ContentLayer.BODY},
            )
        }

    @staticmethod
    def _hide_new_items(
        doc: DoclingDocument, parent_slide: GroupItem, known: set[str]
    ) -> None:
        """Move the body items added since ``known`` was taken to the invisible layer.

        PowerPoint does not present a hidden shape, so its content is treated
        like the content of a hidden slide: available, but out of the default
        exports.
        """
        items = [
            item
            for item, _ in doc.iterate_items(
                root=parent_slide,
                with_groups=True,
                traverse_pictures=True,
                included_content_layers={ContentLayer.BODY},
            )
            if item.self_ref not in known
        ]
        for item in items:
            item.content_layer = ContentLayer.INVISIBLE

    @staticmethod
    def _hide_slide(doc: DoclingDocument, parent_slide: GroupItem) -> None:
        """Move the content of a hidden slide to the invisible layer.

        PowerPoint does not present a slide marked ``show="0"`` (Hide Slide), so
        it is kept like a hidden Excel sheet: available, but out of the default
        exports. Speaker notes and comments keep the notes layer.
        """
        items = [
            item
            for item, _ in doc.iterate_items(
                root=parent_slide,
                with_groups=True,
                included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE},
            )
        ]
        for item in items:
            item.content_layer = ContentLayer.INVISIBLE

    def _build_comment_author_map(
        self, pptx_obj: presentation.Presentation
    ) -> dict[str, tuple[str, str]]:
        """Build a map of comment author IDs to (name, initials).

        Args:
            pptx_obj: The PowerPoint presentation object.

        Returns:
            Dictionary mapping author ID to (name, initials) tuple.
        """
        author_map: dict[str, tuple[str, str]] = {}
        try:
            for rel in pptx_obj.part.rels.values():
                if rel.reltype == self.COMMENT_AUTHORS_REL:
                    root = etree.fromstring(
                        rel.target_part.blob, parser=_SAFE_XML_PARSER
                    )
                    author_map = {
                        author_el.get("id", ""): (
                            author_el.get("name", ""),
                            author_el.get("initials", ""),
                        )
                        for author_el in root.findall(
                            "p:cmAuthor", namespaces=self.NAMESPACES
                        )
                    }
        except Exception as e:
            _log.debug(f"Could not parse PPTX comment authors: {e}")
        return author_map

    def _extract_slide_comments(
        self,
        slide,
        slide_idx: int,
        author_map: dict[str, tuple[str, str]],
        doc: DoclingDocument,
        parent_slide,
    ) -> None:
        """Extract and add comments for a specific slide.

        Args:
            slide: The slide object to extract comments from.
            slide_idx: Zero-based slide index.
            author_map: Dictionary mapping author ID to (name, initials).
            doc: The DoclingDocument to add comments to.
            parent_slide: The parent slide group to link comments to.
        """
        try:
            slide_part = slide.part
        except Exception as e:
            _log.debug(
                f"Could not access slide part for slide {slide_idx + 1}, "
                f"skipping comment extraction: {e}"
            )
            return

        for rel in slide_part.rels.values():
            if rel.reltype != self.COMMENT_REL:
                continue
            try:
                root = etree.fromstring(rel.target_part.blob, parser=_SAFE_XML_PARSER)
                for cm in root.findall("p:cm", namespaces=self.NAMESPACES):
                    author_id = cm.get("authorId", "")
                    dt = cm.get("dt", "")
                    text_el = cm.find("p:text", namespaces=self.NAMESPACES)
                    raw_text = (
                        (text_el.text or "").strip() if text_el is not None else ""
                    )
                    if not raw_text:
                        continue

                    name, initials = author_map.get(author_id, ("", ""))
                    metadata_parts = []
                    if name:
                        author_str = f"author: {name}"
                        if initials:
                            author_str += f" ({initials})"
                        metadata_parts.append(author_str)
                    if dt:
                        metadata_parts.append(f"time: {dt}")
                    prefix = ", ".join(metadata_parts)
                    full_text = f"[{prefix}]: {raw_text}" if prefix else raw_text

                    comment_idx = cm.get("idx", str(slide_idx))
                    comment_group = doc.add_group(
                        label=GroupLabel.COMMENT_SECTION,
                        name=f"comment-slide{slide_idx + 1}-{comment_idx}",
                        content_layer=ContentLayer.NOTES,
                    )
                    doc.add_comment(
                        text=full_text,
                        targets=None,
                        parent=comment_group,
                    )
                    _log.debug(
                        f"Added PPTX comment slide {slide_idx + 1} idx={comment_idx}"
                    )
            except Exception as e:
                _log.debug(f"Could not parse comments for slide {slide_idx}: {e}")
