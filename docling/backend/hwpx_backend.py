# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Optional, Union

from docling_core.types.doc import (
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
    FloatingItem,
    GroupLabel,
    ImageRef,
    NodeItem,
    RichTableCell,
    TableCell,
    TableData,
)
from lxml import etree
from PIL import Image
from typing_extensions import override

from docling.backend.abstract_backend import DeclarativeDocumentBackend
from docling.backend.utils.archive_limits import (
    ArchiveLimits,
    check_archive_limits,
    read_member,
)
from docling.backend.utils.table_spans import MAX_COLSPAN, clamp_span
from docling.datamodel.backend_options import DEFAULT_MAX_IMAGE_PIXELS
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.exceptions import DocumentLoadError
from docling.utils.image_utils import check_image_pixels, open_image

_log = logging.getLogger(__name__)

# OWPML (Open Word-processor Markup Language, KS X 6101) namespaces. HWPX pins
# these 2011 revisions across every writer version, so binding the prefixes
# statically is safe and avoids re-reading them from each document.
_HP = "http://www.hancom.co.kr/hwpml/2011/paragraph"
_HH = "http://www.hancom.co.kr/hwpml/2011/head"
_HC = "http://www.hancom.co.kr/hwpml/2011/core"

# The value stored (uncompressed, first) in the container's ``mimetype`` entry.
_HWPX_MIMETYPE = "application/hwp+zip"

# DocumentOrigin only accepts MIME types registered with the stdlib ``mimetypes``
# module or docling-core's allow-list, neither of which yet knows the HWPX type;
# fall back to the (valid) container type for the recorded origin.
_ORIGIN_MIMETYPE = "application/zip"

# Outline levels are 0-based in OWPML; DoclingDocument heading levels start at 1.
_MAX_HEADING_LEVEL = 9
_ARCHIVE_LIMITS = ArchiveLimits(
    max_file_bytes=128 * 1024 * 1024,
    max_total_bytes=512 * 1024 * 1024,
    max_member_count=10_000,
)
_SEPARATORS = {"tab": "\t", "lineBreak": "\n", "nbSpace": " ", "fwSpace": " "}


@dataclass
class _Paragraph:
    role: str
    level: int
    text: str
    objects: list[etree._Element]


def _parse_xml(data: bytes) -> etree._Element:
    parser = etree.XMLParser(
        resolve_entities=False,
        load_dtd=False,
        no_network=True,
        remove_comments=True,
        remove_pis=True,
    )
    return etree.fromstring(data, parser=parser)


def _localname(element: etree._Element) -> str:
    return etree.QName(element).localname if isinstance(element.tag, str) else ""


def _auto_number(element: etree._Element) -> str:
    # Page numbers and footnote markers are separate from the body text.
    if element.get("numType") not in {None, "TABLE", "PICTURE", "EQUATION"}:
        return ""
    number = element.get("num", "")
    if not number.isdecimal():
        return ""
    fmt = element.find(f"{{{_HP}}}autoNumFormat")
    if fmt is None:
        return number
    return f"{fmt.get('prefixChar', '')}{number}{fmt.get('suffixChar', '')}"


def _run_parts(container: etree._Element) -> Iterator[str | etree._Element]:
    """Walk inline content without descending into anchored objects."""
    in_text = container.tag == f"{{{_HP}}}t"
    if in_text and container.text:
        yield container.text
    for child in container:
        tag = _localname(child)
        if tag in ("t", "ctrl", "container"):
            yield from _run_parts(child)
        elif tag in _SEPARATORS:
            yield _SEPARATORS[tag]
        elif tag in (
            "tbl",
            "pic",
            "equation",
            "footNote",
            "endNote",
            "deleteBegin",
            "deleteEnd",
        ):
            yield child
        elif tag == "dutmal":
            # Keep the base characters, without duplicating the ruby annotation.
            base = child.find(f"{{{_HP}}}mainText")
            if base is not None:
                yield "".join(base.itertext())
        elif tag == "compose":
            yield child.get("composeText", "")
        elif tag == "autoNum":
            yield _auto_number(child)
        elif in_text and tag:
            yield "".join(child.itertext())
        if in_text and child.tail:
            yield child.tail


def _visible_parts(paragraph: etree._Element) -> Iterator[str | etree._Element]:
    """Suppress only paired deletion ranges within this paragraph.

    Style changes can split a revision across runs. An unmatched marker must
    never hide the rest of the paragraph or content in the next cell.
    """
    parts: list[str | etree._Element] = []
    starts: dict[str, int] = {}
    deletions: dict[int, int] = {}
    for run in paragraph.iterfind(f"{{{_HP}}}run"):
        for part in _run_parts(run):
            if isinstance(part, str) or part.tag not in (
                f"{{{_HP}}}deleteBegin",
                f"{{{_HP}}}deleteEnd",
            ):
                parts.append(part)
                continue
            key = part.get("Id")
            if not key:
                continue
            if _localname(part) == "deleteBegin":
                starts[key] = len(parts)
            elif key in starts:
                deletions[starts.pop(key)] = len(parts)

    skip_until = 0
    for index, part in enumerate(parts):
        skip_until = max(skip_until, deletions.get(index, 0))
        if index >= skip_until:
            yield part


class HwpxDocumentBackend(DeclarativeDocumentBackend):
    """Declarative backend for HWPX (Hangul Word Processor XML / OWPML).

    HWPX is the packaging the Korean Hangul word processor uses for the OWPML
    schema (KS X 6101): a ZIP container, structurally analogous to DOCX, holding
    a ``mimetype`` entry (``application/hwp+zip``), one or more section files
    under ``Contents/``, the shared style table in ``Contents/header.xml``, a
    package manifest in ``Contents/content.hpf``, and embedded binaries under
    ``BinData/``. It is parsed natively here with the standard-library
    ``zipfile`` plus ``lxml`` -- no HWPX-specific third-party dependency.

    The legacy binary ``.hwp`` format is an OLE/CFB compound file, not a ZIP, and
    is not handled by this backend; such inputs are reported as unsupported.
    """

    @override
    def __init__(self, in_doc: InputDocument, path_or_stream: Union[BytesIO, Path]):
        super().__init__(in_doc, path_or_stream)

        # Zip entries are read eagerly into memory so embedded binaries (BinData)
        # stay reachable during conversion without holding the archive open.
        self._entries: dict[str, bytes] = {}
        self._para_roles: dict[str, tuple[str, int]] = {}
        self._bin_items: dict[str, tuple[str, str]] = {}
        self._images: dict[str, ImageRef | None] = {}
        self._section_names: list[str] = []
        self._valid = False

        try:
            with zipfile.ZipFile(path_or_stream) as zf:
                check_archive_limits(zf, _ARCHIVE_LIMITS)
                for member in zf.infolist():
                    self._entries[member.filename] = read_member(
                        zf, member, _ARCHIVE_LIMITS.max_file_bytes
                    )
        except (zipfile.BadZipFile, OSError) as exc:
            raise DocumentLoadError(
                f"Could not read HWPX document with hash {self.document_hash}: "
                "the file is not a valid HWPX (ZIP) container. Binary '.hwp' and "
                "DRM/distribution documents are not supported."
            ) from exc

        mimetype = self._entries.get("mimetype", b"").decode("ascii", "ignore").strip()
        self._section_names = sorted(
            (n for n in self._entries if _is_section_entry(n)),
            key=_section_sort_key,
        )
        if mimetype != _HWPX_MIMETYPE or not self._section_names:
            raise DocumentLoadError(
                f"File with hash {self.document_hash} is not a supported HWPX "
                "document (missing 'application/hwp+zip' marker or section content)."
            )
        self._valid = True

    @override
    def is_valid(self) -> bool:
        return self._valid

    @classmethod
    @override
    def supports_pagination(cls) -> bool:
        return False

    @classmethod
    @override
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.HWPX}

    @override
    def convert(self) -> DoclingDocument:
        if not self._valid:
            raise RuntimeError(
                f"Cannot convert invalid HWPX document with hash {self.document_hash}."
            )

        self._load_header()

        origin = DocumentOrigin(
            filename=self.file.name or "file.hwpx",
            mimetype=_ORIGIN_MIMETYPE,
            binary_hash=self.document_hash,
        )
        doc = DoclingDocument(name=self.file.stem or "file", origin=origin)

        for name in self._section_names:
            try:
                section = _parse_xml(self._entries[name])
            except etree.XMLSyntaxError as exc:
                raise DocumentLoadError(
                    f"Malformed OWPML in '{name}' of HWPX document "
                    f"{self.document_hash}."
                ) from exc
            self._add_paragraphs(self._paragraphs(section), doc, None)

        return doc

    # -- header / manifest ----------------------------------------------------

    def _load_header(self) -> None:
        """Index paragraph outline roles and the binary-item manifest.

        A paragraph's role (heading, numbered/bulleted list item, or plain body
        text) is driven by the ``<hh:heading>`` of its referenced ``paraPr``, and
        embedded pictures resolve through the package manifest in
        ``content.hpf``.
        """
        header_bytes = self._entries.get("Contents/header.xml")
        if header_bytes is not None:
            header = _parse_xml(header_bytes)
            for para_pr in header.iter(f"{{{_HH}}}paraPr"):
                para_id = para_pr.get("id")
                heading = para_pr.find(f"{{{_HH}}}heading")
                if para_id is not None and heading is not None:
                    self._para_roles[para_id] = (
                        heading.get("type") or "NONE",
                        int(heading.get("level") or 0),
                    )

        manifest_bytes = self._entries.get("Contents/content.hpf")
        if manifest_bytes is not None:
            manifest = _parse_xml(manifest_bytes)
            for item in manifest.iter():
                if _localname(item) != "item":
                    continue
                item_id = item.get("id")
                href = item.get("href")
                if item_id is not None and href is not None:
                    self._bin_items[item_id] = (href, item.get("media-type") or "")

    # -- paragraph flow -------------------------------------------------------

    def _paragraphs(self, container: etree._Element) -> Iterator[_Paragraph]:
        for paragraph in container.iterfind(f"{{{_HP}}}p"):
            role, level = self._para_roles.get(
                paragraph.get("paraPrIDRef", ""), ("NONE", 0)
            )
            texts: list[str] = []
            objects: list[etree._Element] = []
            for part in _visible_parts(paragraph):
                if isinstance(part, str):
                    texts.append(part)
                else:
                    objects.append(part)
            yield _Paragraph(role, level, "".join(texts).strip(), objects)

    def _sublist(self, container: etree._Element) -> Iterator[_Paragraph]:
        for sublist in container.iterfind(f"{{{_HP}}}subList"):
            yield from self._paragraphs(sublist)

    def _add_paragraphs(
        self,
        paragraphs: Iterable[_Paragraph],
        doc: DoclingDocument,
        parent: Optional[NodeItem],
    ) -> None:
        # Consecutive list paragraphs are grouped; the stack tracks one open list
        # group per outline depth so nested items land under their parent item.
        list_stack: list[list] = []

        for paragraph in paragraphs:
            role, level, text = paragraph.role, paragraph.level, paragraph.text

            is_list_item = role in ("NUMBER", "BULLET") and bool(text)
            if not is_list_item:
                list_stack.clear()

            if role == "OUTLINE" and text:
                doc.add_heading(
                    text=text,
                    level=min(level + 1, _MAX_HEADING_LEVEL),
                    parent=parent,
                )
            elif is_list_item:
                self._append_list_item(
                    text, role == "NUMBER", level, list_stack, doc, parent
                )
            elif text:
                doc.add_text(label=DocItemLabel.TEXT, text=text, parent=parent)

            for obj in paragraph.objects:
                tag = _localname(obj)
                if tag == "equation":
                    self._add_formula(obj, doc, parent)
                elif tag == "tbl":
                    self._add_table(obj, doc, parent)
                elif tag == "pic":
                    self._add_picture(obj, doc, parent)
                elif tag in ("footNote", "endNote"):
                    self._add_note(obj, doc, parent)

    def _append_list_item(
        self,
        text: str,
        enumerated: bool,
        level: int,
        list_stack: list[list],
        doc: DoclingDocument,
        parent: Optional[NodeItem],
    ) -> None:
        while list_stack and list_stack[-1][0] > level:
            list_stack.pop()
        if not list_stack or list_stack[-1][0] < level:
            group_parent: Optional[NodeItem] = parent
            if list_stack:
                group_parent = list_stack[-1][2] or list_stack[-1][1]
            group = doc.add_group(
                label=GroupLabel.LIST, name="list", parent=group_parent
            )
            list_stack.append([level, group, None])
        item = doc.add_list_item(
            text=text, enumerated=enumerated, parent=list_stack[-1][1]
        )
        list_stack[-1][2] = item

    def _add_caption(
        self, element: etree._Element, doc: DoclingDocument, owner: FloatingItem
    ) -> None:
        caption = element.find(f"{{{_HP}}}caption")
        if caption is None:
            return
        text = "\n".join(p.text for p in self._sublist(caption) if p.text)
        if text:
            item = doc.add_text(label=DocItemLabel.CAPTION, text=text, parent=owner)
            owner.captions.append(item.get_ref())

    # -- tables ---------------------------------------------------------------

    def _add_table(
        self, tbl: etree._Element, doc: DoclingDocument, parent: Optional[NodeItem]
    ) -> None:
        rows = tbl.findall(f"{{{_HP}}}tr")
        if not rows:
            return

        num_rows = len(rows)
        num_cols = int(tbl.get("colCnt") or 0)
        if num_cols <= 0:
            num_cols = max(
                (
                    int(addr.get("colAddr") or 0) + 1
                    for addr in tbl.iterfind(
                        f"{{{_HP}}}tr/{{{_HP}}}tc/{{{_HP}}}cellAddr"
                    )
                ),
                default=1,
            )
        num_cols = clamp_span(num_cols, MAX_COLSPAN)
        table = doc.add_table(
            data=TableData(num_rows=num_rows, num_cols=num_cols), parent=parent
        )
        self._add_caption(tbl, doc, table)
        for tr in rows:
            for tc in tr.iterfind(f"{{{_HP}}}tc"):
                addr = tc.find(f"{{{_HP}}}cellAddr")
                if addr is None:
                    continue
                row = int(addr.get("rowAddr") or 0)
                col = int(addr.get("colAddr") or 0)
                if not (0 <= row < num_rows and 0 <= col < num_cols):
                    continue
                span = tc.find(f"{{{_HP}}}cellSpan")
                row_span = col_span = 1
                if span is not None:
                    row_span = clamp_span(int(span.get("rowSpan") or 1), num_rows - row)
                    col_span = clamp_span(int(span.get("colSpan") or 1), num_cols - col)

                # Only direct paragraphs belong to this cell. A nested table or
                # note has its own subList and must keep its own structure.
                paragraphs = list(self._sublist(tc))
                cell = TableCell(
                    text=" ".join(p.text for p in paragraphs if p.text),
                    row_span=row_span,
                    col_span=col_span,
                    start_row_offset_idx=row,
                    end_row_offset_idx=row + row_span,
                    start_col_offset_idx=col,
                    end_col_offset_idx=col + col_span,
                    column_header=tc.get("header") == "1",
                )
                if any(p.objects for p in paragraphs):
                    group = doc.add_group(
                        label=GroupLabel.UNSPECIFIED,
                        name=f"rich_cell_group_{row}_{col}",
                        parent=table,
                    )
                    self._add_paragraphs(paragraphs, doc, group)
                    cell = RichTableCell(**cell.model_dump(), ref=group.get_ref())
                doc.add_table_cell(table_item=table, cell=cell)

    # -- pictures / equations / notes -----------------------------------------

    def _add_picture(
        self, pic: etree._Element, doc: DoclingDocument, parent: Optional[NodeItem]
    ) -> None:
        image_ref: Optional[ImageRef] = None
        img = pic.find(f"{{{_HC}}}img")
        if img is not None:
            bin_ref = img.get("binaryItemIDRef")
            entry = self._bin_items.get(bin_ref or "")
            if entry is not None:
                href, _ = entry
                if href in self._entries:
                    if href not in self._images:
                        self._images[href] = self._decode_image(self._entries[href])
                    image_ref = self._images[href]

        # Pure vector shapes carry no embedded binary; they still emit a picture
        # placeholder so the anchor is not silently dropped.
        picture = doc.add_picture(image=image_ref, parent=parent)
        self._add_caption(pic, doc, picture)

    @staticmethod
    def _decode_image(data: bytes) -> Optional[ImageRef]:
        try:
            with open_image(data) as pil_image:
                check_image_pixels(pil_image.size, DEFAULT_MAX_IMAGE_PIXELS)
                pil_image.load()
                return ImageRef.from_pil(image=pil_image.convert("RGB"), dpi=72)
        except (Image.DecompressionBombError, OSError, ValueError) as exc:
            # Hancom also embeds vector formats (EMF/WMF) Pillow cannot decode;
            # fall back to a picture without a raster payload.
            _log.debug("Skipping an unsupported or oversized HWPX picture: %s", exc)
            return None

    def _add_formula(
        self, equation: etree._Element, doc: DoclingDocument, parent: Optional[NodeItem]
    ) -> None:
        script = equation.find(f"{{{_HP}}}script")
        text = "".join(script.itertext()).strip() if script is not None else ""
        if text:
            # OWPML stores the Hancom equation script verbatim; v1 emits it as-is
            # without converting to LaTeX.
            doc.add_formula(text=text, parent=parent)

    def _add_note(
        self, note: etree._Element, doc: DoclingDocument, parent: Optional[NodeItem]
    ) -> None:
        text = " ".join(p.text for p in self._sublist(note) if p.text)
        if text:
            doc.add_text(label=DocItemLabel.FOOTNOTE, text=text, parent=parent)


def _is_section_entry(name: str) -> bool:
    return (
        name.startswith("Contents/section")
        and name.endswith(".xml")
        and name[len("Contents/section") : -len(".xml")].isdigit()
    )


def _section_sort_key(name: str) -> int:
    return int(name[len("Contents/section") : -len(".xml")])
