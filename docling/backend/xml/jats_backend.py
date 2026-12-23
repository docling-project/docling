# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Backend to parse articles in JATS (Journal Article Tag Suite) XML format.

JATS is a standard XML format used by publishers and journal archives including
PubMed Central (PMC), bioRxiv, and medRxiv for representing journal articles.

Security Note:
    This module uses lxml.etree.XMLParser with secure configuration to protect
    against XML External Entity (XXE) attacks and XML bombs. The parser is
    configured with:

    - resolve_entities: False (prevents entity resolution attacks)
    - no_network: True (blocks all network access)
    - dtd_validation: False (disables DTD validation)
    - load_dtd: False (prevents loading external DTDs)

    This configuration ensures safe parsing of JATS XML files while blocking
    external entity fetching and preventing XXE attacks.
"""

from __future__ import annotations

import logging
import traceback
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from typing import Final, cast
from urllib.parse import urlsplit

from docling_core.types.doc import (
    ContentLayer,
    DescriptionMetaField,
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
    GroupItem,
    GroupLabel,
    ImageRef,
    NodeItem,
    PictureMeta,
    RichTableCell,
    TableCell,
    TableData,
    TableItem,
    TextItem,
)
from docling_core.types.doc.document import Formatting, Script
from lxml import etree
from pydantic import AnyUrl
from typing_extensions import TypedDict, override

from docling.backend.abstract_backend import DeclarativeDocumentBackend
from docling.backend.html_backend import HTMLDocumentBackend
from docling.backend.utils.hyperlink import parse_hyperlink
from docling.backend.utils.image_resource_loader import ImageResourceLoader
from docling.backend.utils.table_spans import table_width
from docling.datamodel.backend_options import JatsBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.exceptions import DocumentLoadError
from docling.utils._inline_runs import trim_run_edges
from docling.utils.code_language import detect_code_language

_BS4_AVAILABLE: bool = False
_BS4_IMPORT_ERROR: ImportError | None = None
try:  # pragma: no cover - import-time guard
    from bs4 import BeautifulSoup, NavigableString, Tag
    from bs4.element import PreformattedString
    from lxml import etree

    _BS4_AVAILABLE = True
except ImportError as e:  # pragma: no cover - import-time guard
    _BS4_IMPORT_ERROR = e

_INSTALL_HINT = (
    "The 'beautifulsoup4' and 'lxml' packages are required to process JATS files. "
    "Install them with `pip install 'docling-slim[format-xml-jats]'`."
)

_log = logging.getLogger(__name__)

JATS_DTD_URL: Final[list[str]] = ["JATS-journalpublishing", "JATS-archive"]
DEFAULT_HEADER_ACKNOWLEDGMENTS: Final[str] = "Acknowledgments"
DEFAULT_HEADER_ABSTRACT: Final[str] = "Abstract"
DEFAULT_HEADER_FOOTNOTES: Final[str] = "Footnotes"
DEFAULT_HEADER_REFERENCES: Final[str] = "References"
DEFAULT_TEXT_ETAL: Final[str] = "et al."
_XLINK_HREF: Final[str] = "{http://www.w3.org/1999/xlink}href"
_GRAPHIC_XPATH: Final[str] = "graphic | alternatives/graphic"
# `list-type` values that number the items, from the JATS 1.3 tag library.
_ORDERED_LIST_TYPES: Final[frozenset[str]] = frozenset(
    {"order", "alpha-lower", "alpha-upper", "roman-lower", "roman-upper"}
)
# Elements that hold a whole article inside another one, such as a decision
# letter or an author reply, from the JATS 1.3 tag library.
_SUB_ARTICLE_TAGS: Final[tuple[str, ...]] = ("sub-article", "response")
_NOT_IN_SUB_ARTICLE: Final[str] = "not(ancestor::sub-article or ancestor::response)"

_RASTER_IMAGE_SUFFIXES: Final[tuple[str, ...]] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".gif",
)

# Maps JATS formatting tags to docling-core formatting attributes.
_JATS_FORMAT_TAG_MAP: Final[dict[str, dict[str, bool | Script]]] = {
    "bold": {"bold": True},
    "italic": {"italic": True},
    "underline": {"underline": True},
    "strike": {"strikethrough": True},
    "sub": {"script": Script.SUB},
    "sup": {"script": Script.SUPER},
}


@dataclass(slots=True)
class InlineSegment:
    """An ordered inline run of styled text or an inline formula.

    Attributes:
        label: Docling item label that classifies this inline run when it is
            emitted as a text item.
        text: Literal text carried by the run, or the LaTeX body when the run
            is a formula.
        formatting: Emphasis accumulated from the enclosing tags (bold, italic,
            underline, strike, sub, sup), or ``None`` when the run is unstyled.
        hyperlink: External link target inherited from an enclosing ``ext-link``,
            or ``None`` when the run is unlinked.
    """

    label: DocItemLabel
    text: str
    formatting: Formatting | None = None
    hyperlink: AnyUrl | Path | None = None


class AbstractSection(TypedDict):
    """A single titled section inside a structured abstract."""

    title: str
    # Raw <p> nodes are walked at emit time to preserve inline styling.
    paragraphs: list[etree._Element]
    sections: list[AbstractSection]


class Abstract(TypedDict):
    label: str
    paragraphs: list[etree._Element]
    sections: list[AbstractSection]  # structured sub-sections (<sec> children)


class Author(TypedDict):
    name: str
    affiliation_names: list[str]


class Citation(TypedDict):
    author_names: str
    title: str
    source: str
    year: str
    volume: str
    page: str
    pub_id: str
    publisher_name: str
    publisher_loc: str


class Table(TypedDict):
    label: str
    caption: str
    content: str


class XMLComponents(TypedDict):
    # The runs of the title: its formatting, links, code and formulas.
    title: list[InlineSegment]
    authors: list[Author]
    abstract: list[Abstract]
    # Author footnotes, copyright, license and funding nodes, walked at emit time.
    statements: list[etree._Element]


class JatsDocumentBackend(DeclarativeDocumentBackend):
    """Backend to parse articles in XML format tagged according to JATS definition.

    The Journal Article Tag Suite (JATS) is an definition standard for the
    representation of journal articles in XML format. Several publishers and journal
    archives provide content in JATS format, including PubMed Central® (PMC), bioRxiv,
    medRxiv, or Springer Nature.

    Refer to https://jats.nlm.nih.gov for more details on JATS.

    The code from this document backend has been developed by modifying parts of the
    PubMed Parser library (version 0.5.0, released on 12.08.2024):
    Achakulvisut et al., (2020).
    Pubmed Parser: A Python Parser for PubMed Open-Access XML Subset and MEDLINE XML
      Dataset XML Dataset.
    Journal of Open Source Software, 5(46), 1979,
    https://doi.org/10.21105/joss.01979
    """

    @override
    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: BytesIO | Path,
        options: JatsBackendOptions | None = None,
    ) -> None:
        if not _BS4_AVAILABLE:
            raise ImportError(_INSTALL_HINT) from _BS4_IMPORT_ERROR
        if options is None:
            options = JatsBackendOptions()
        super().__init__(in_doc, path_or_stream, options)
        self.options: JatsBackendOptions
        self.path_or_stream = path_or_stream
        self.base_path: str | None = (
            str(options.source_uri)
            if options.source_uri is not None
            else (
                str(path_or_stream)
                if options.enable_local_fetch and isinstance(path_or_stream, Path)
                else None
            )
        )
        self._image_loader = ImageResourceLoader(
            enable_local_fetch=options.enable_local_fetch,
            enable_remote_fetch=options.enable_remote_fetch,
        )

        # Initialize the root of the document hierarchy
        self.root: NodeItem | None = None
        self.hlevel: int = 0
        self.valid: bool = False
        try:
            if isinstance(self.path_or_stream, BytesIO):
                self.path_or_stream.seek(0)
            parser = etree.XMLParser(
                resolve_entities=False,
                load_dtd=False,
                no_network=True,
                dtd_validation=False,
            )
            self.tree: etree._ElementTree = etree.parse(
                self.path_or_stream, parser=parser
            )

            doc_info: etree.DocInfo = self.tree.docinfo
            if doc_info.system_url and any(
                kwd in doc_info.system_url for kwd in JATS_DTD_URL
            ):
                self.valid = True
                return
            for ent in doc_info.internalDTD.iterentities():
                if ent.system_url and any(
                    kwd in ent.system_url for kwd in JATS_DTD_URL
                ):
                    self.valid = True
                    return
        except Exception as exc:
            raise DocumentLoadError(
                f"Could not initialize JATS backend for file with hash {self.document_hash}."
            ) from exc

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
        return {InputFormat.XML_JATS}

    @override
    def convert(self) -> DoclingDocument:
        try:
            # Create empty document
            origin = DocumentOrigin(
                filename=self.file.name or "file",
                mimetype="application/xml",
                binary_hash=self.document_hash,
            )
            doc = DoclingDocument(name=self.file.stem or "file", origin=origin)
            self.hlevel = 0

            # Get metadata XML components
            xml_components: XMLComponents = self._parse_metadata()

            # Add metadata to the document
            self._add_metadata(doc, xml_components)

            # walk over the XML body
            body = self.tree.xpath(f"//body[{_NOT_IN_SUB_ARTICLE}]")
            # The structure is flat: the content is in the body, after the title,
            # not under the title (see AGENTS.md).
            if self.root and len(body) > 0:
                self._walk_linear(doc, doc.body, body[0])

            # walk over the XML back matter
            back = self.tree.xpath(f"//back[{_NOT_IN_SUB_ARTICLE}]")
            if self.root and len(back) > 0:
                self._walk_linear(doc, doc.body, back[0])

            # walk over the sub-articles
            sub_articles = self.tree.xpath(
                " | ".join(
                    f"//{tag}[{_NOT_IN_SUB_ARTICLE}]" for tag in _SUB_ARTICLE_TAGS
                )
            )
            if self.root:
                for sub_article in sub_articles:
                    self._add_sub_article(doc, doc.body, sub_article)
            # add author footnotes and article statements as furniture
            self._add_statements(doc, xml_components)
        except Exception:
            _log.error(traceback.format_exc())

        return doc

    @staticmethod
    def _get_text(node: etree._Element, sep: str | None = None) -> str:
        skip_tags = ["disp-formula", "inline-formula"]
        text: str = (
            node.text.replace("\n", " ")
            if (node.tag not in skip_tags and node.text)
            else ""
        )
        for child in list(node):
            if child.tag not in skip_tags:
                # TODO: apply styling according to child.tag when supported by docling-core
                text += JatsDocumentBackend._get_text(child, sep)
            if sep:
                text = text.rstrip(sep) + sep
            text += child.tail.replace("\n", " ") if child.tail else ""

        return text

    @staticmethod
    def _get_label(node: etree._Element) -> str:
        """Return the text of the `<label>` child of `node`, or an empty string."""
        label = node.find("label")
        return JatsDocumentBackend._get_text(label).strip() if label is not None else ""

    @staticmethod
    def _normalize_whitespace(text: str | None) -> str:
        return " ".join(text.split()) if text else ""

    @staticmethod
    def _get_heading_text(nodes: list[etree._Element]) -> str:
        """Join the text of a heading's label and title, skipping empty parts."""
        texts = (JatsDocumentBackend._get_text(node).strip() for node in nodes)
        return " ".join(filter(None, texts))

    @staticmethod
    def _get_node_text(node: etree._Element) -> str:
        return JatsDocumentBackend._normalize_whitespace(" ".join(node.itertext()))

    @staticmethod
    def _parse_abstract_section(section_node: etree._Element) -> AbstractSection:
        """Parse an abstract section while retaining its paragraph nodes."""
        title_nodes = section_node.xpath("title|label")
        title = " ".join(
            filter(None, map(JatsDocumentBackend._get_node_text, title_nodes))
        )

        paragraphs: list[etree._Element] = [
            child_node
            for child_node in section_node
            if child_node.tag == "p" and "".join(child_node.itertext()).strip()
        ]

        sections: list[AbstractSection] = []
        for child in section_node.iterchildren("sec"):
            section = JatsDocumentBackend._parse_abstract_section(child)
            if section["paragraphs"] or section["sections"]:
                sections.append(section)

        return AbstractSection(title=title, paragraphs=paragraphs, sections=sections)

    @staticmethod
    def _parse_structured_name(
        name_node: etree._Element,
        order: tuple[str, ...] = ("prefix", "given-names", "surname", "suffix"),
    ) -> str:
        name_parts: list[str] = []
        for tag_name in order:
            for part_node in name_node.xpath(tag_name):
                part_text = JatsDocumentBackend._get_node_text(part_node)
                if part_text:
                    name_parts.append(part_text)

        if name_parts:
            return JatsDocumentBackend._normalize_whitespace(" ".join(name_parts))

        return JatsDocumentBackend._get_node_text(name_node)

    @staticmethod
    def _parse_name_alternatives(node: etree._Element) -> str:
        for tag_name in ["name", "string-name", "collab-name", "collab"]:
            for name_node in node.xpath(tag_name):
                if tag_name == "name":
                    name = JatsDocumentBackend._parse_structured_name(name_node)
                else:
                    name = JatsDocumentBackend._get_node_text(name_node)
                if name:
                    return name

        return ""

    @staticmethod
    def _parse_contrib_name(author_node: etree._Element) -> str:
        for name_node in author_node.xpath("name"):
            name = JatsDocumentBackend._parse_structured_name(name_node)
            if name:
                return name

        for name_node in author_node.xpath("string-name"):
            name = JatsDocumentBackend._get_node_text(name_node)
            if name:
                return name

        for alternatives_node in author_node.xpath("name-alternatives"):
            name = JatsDocumentBackend._parse_name_alternatives(alternatives_node)
            if name:
                return name

        for tag_name in ["collab-name", "collab"]:
            for name_node in author_node.xpath(tag_name):
                name = JatsDocumentBackend._get_node_text(name_node)
                if name:
                    return name

        for tag_name in ["collab-name-alternatives", "collab-alternatives"]:
            for alternatives_node in author_node.xpath(tag_name):
                name = JatsDocumentBackend._parse_name_alternatives(alternatives_node)
                if name:
                    return name

        if author_node.xpath("anonymous"):
            return "Anonymous"

        return ""

    def _find_metadata(self) -> etree._Element | None:
        meta_names: list[str] = ["article-meta", "book-part-meta"]
        meta: etree._Element | None = None
        for name in meta_names:
            node = self.tree.xpath(f".//{name}")
            if len(node) > 0:
                meta = node[0]
                break

        return meta

    def _parse_abstract(self) -> list[Abstract]:
        abs_list: list[Abstract] = []

        for abs_node in self.tree.xpath(".//abstract"):
            section = self._parse_abstract_section(abs_node)
            abstract = Abstract(
                label=section["title"],
                paragraphs=section["paragraphs"],
                sections=section["sections"],
            )
            abs_list.append(abstract)

        return abs_list

    def _parse_authors(self) -> list[Author]:
        # Get mapping between affiliation ids and names
        authors: list[Author] = []
        meta: etree._Element | None = self._find_metadata()
        if meta is None:
            return authors

        affiliation_names = []
        for affiliation_node in meta.xpath(".//aff[@id]"):
            aff = ", ".join([t for t in affiliation_node.itertext() if t.strip()])
            aff = aff.replace("\n", " ")
            label = affiliation_node.xpath("label")
            if label:
                # TODO: once superscript is supported, add label with formatting
                aff = aff.removeprefix(f"{label[0].text}, ")
            affiliation_names.append(aff)
        affiliation_ids_names = dict(
            zip(meta.xpath(".//aff[@id]/@id"), affiliation_names)
        )

        # Get author names and affiliation names
        for author_node in meta.xpath(
            './/contrib-group/contrib[@contrib-type="author"]'
        ):
            author: Author = {
                "name": "",
                "affiliation_names": [],
            }

            # Affiliation names. @rid is optional and of type IDREFS, so it can
            # be absent and it can name several affiliations at once.
            affiliation_ids = [
                rid
                for a in author_node.xpath('xref[@ref-type="aff"]')
                for rid in (a.get("rid") or "").split()
            ]
            for id in affiliation_ids:
                if id in affiliation_ids_names:
                    author["affiliation_names"].append(affiliation_ids_names[id])

            # Name
            author["name"] = JatsDocumentBackend._parse_contrib_name(author_node)
            if not author["name"]:
                continue

            authors.append(author)

        return authors

    def _parse_title(self) -> list[InlineSegment]:
        """The runs of the title, with its formatting, links, code and formulas.

        The titles and subtitles of a title group are separated by a space, and
        the title groups by " - ".
        """
        meta_names: list[str] = [
            "article-meta",
            "collection-meta",
            "book-meta",
            "book-part-meta",
        ]
        title_names: list[str] = ["article-title", "subtitle", "title", "label"]
        segments: list[InlineSegment] = []
        for title_node in self.tree.xpath(
            "|".join([f".//{item}/title-group" for item in meta_names])
        ):
            group = JatsDocumentBackend._heading_segments(
                [elem for elem in title_node if elem.tag in title_names]
            )
            if not group:
                continue
            if segments:
                JatsDocumentBackend._append_run(segments, " - ", None)
            JatsDocumentBackend._extend_segments(segments, group)
        return segments

    def _parse_statements(self) -> list[etree._Element]:
        """Return author footnotes and article statements in source order."""
        meta: etree._Element | None = self._find_metadata()
        if meta is None:
            return []

        return meta.xpath(
            "permissions/copyright-statement"
            "|permissions/license/license-p"
            "|funding-group/funding-statement"
            "|author-notes/fn"
        )

    def _parse_metadata(self) -> XMLComponents:
        """Parsing JATS document metadata."""
        xml_components: XMLComponents = {
            "title": self._parse_title(),
            "authors": self._parse_authors(),
            "abstract": self._parse_abstract(),
            "statements": self._parse_statements(),
        }
        return xml_components

    def _add_abstract(
        self, doc: DoclingDocument, xml_components: XMLComponents
    ) -> None:
        for abstract in xml_components["abstract"]:
            sections = abstract["sections"]
            paragraphs = abstract["paragraphs"]
            title = abstract["label"] or DEFAULT_HEADER_ABSTRACT

            # Skip empty abstracts.
            if not paragraphs and not sections:
                continue

            # The structure is flat: the headings and paragraphs of the abstract
            # are siblings in the body (see AGENTS.md).
            doc.add_heading(parent=doc.body, text=title, level=self.hlevel + 1)

            self._add_abstract_content(doc, abstract, self.hlevel + 2)

    def _add_abstract_content(
        self,
        doc: DoclingDocument,
        content: Abstract | AbstractSection,
        level: int,
    ) -> None:
        """Add the paragraphs and the nested sections of an abstract.

        The structure is flat: a section heading and its content are siblings in
        the body, and the heading level gives the depth (see AGENTS.md).
        """
        for paragraph in content["paragraphs"]:
            self._walk_linear(doc, doc.body, paragraph)

        for section in content["sections"]:
            if section["title"]:
                # SectionHeaderItem allows levels 1 through 100.
                doc.add_heading(
                    parent=doc.body, text=section["title"], level=min(level, 100)
                )
                self._add_abstract_content(doc, section, level + 1)
            else:
                self._add_abstract_content(doc, section, level)

    def _add_statements(
        self, doc: DoclingDocument, xml_components: XMLComponents
    ) -> None:
        """Add author footnotes and article statements as furniture.

        Like page headers and footers in other backends, the statements go into
        the furniture layer: available on request, but out of the reading order.
        """
        if self.root is None:
            return
        for statement in xml_components["statements"]:
            segments = (
                JatsDocumentBackend._walk_author_footnote(statement)
                if statement.tag == "fn"
                else self._walk_linear(doc, doc.body, statement)
            )
            JatsDocumentBackend._emit_inline(
                doc,
                doc.body,
                segments,
                content_layer=ContentLayer.FURNITURE,
            )

    @staticmethod
    def _walk_author_footnote(fn: etree._Element) -> list[InlineSegment]:
        """Walk an author ``fn`` into coalesced FOOTNOTE and formula segments."""
        merged: list[InlineSegment] = []
        JatsDocumentBackend._extend_segments(
            merged,
            JatsDocumentBackend._walk_inline_formula(fn, resolve_ext_links=True),
        )
        return JatsDocumentBackend._as_footnote_segments(merged)

    def _add_authors(self, doc: DoclingDocument, xml_components: XMLComponents) -> None:
        # TODO: once docling supports text formatting, add affiliation reference to
        # author names through superscripts
        authors: list = [item["name"] for item in xml_components["authors"]]
        authors_str = ", ".join(authors)
        affiliations: list = [
            item
            for author in xml_components["authors"]
            for item in author["affiliation_names"]
        ]
        affiliations_str = "; ".join(list(dict.fromkeys(affiliations)))
        if authors_str:
            doc.add_text(
                parent=doc.body,
                text=authors_str,
                label=DocItemLabel.PARAGRAPH,
            )
        if affiliations_str:
            doc.add_text(
                parent=doc.body,
                text=affiliations_str,
                label=DocItemLabel.PARAGRAPH,
            )

        return

    def _add_citation(self, doc: DoclingDocument, parent: NodeItem, text: str) -> None:
        if isinstance(parent, GroupItem) and parent.label == GroupLabel.LIST:
            doc.add_list_item(text=text, enumerated=False, parent=parent)
        else:
            doc.add_text(text=text, label=DocItemLabel.TEXT, parent=parent)

        return

    def _add_mixed_citation(
        self, doc: DoclingDocument, parent: NodeItem, node: etree._Element
    ) -> None:
        """Add a `<mixed-citation>` with the styling and links of a paragraph.

        A citation with one text run stays a single list item. A citation with
        more runs, such as text and an `<ext-link>`, becomes an empty list item
        with an inline group of the runs.
        """
        segments = JatsDocumentBackend._trim_segment_edges(
            self._walk_linear(doc, parent, node)
        )
        if not (isinstance(parent, GroupItem) and parent.label == GroupLabel.LIST):
            JatsDocumentBackend._emit_inline(doc, parent, segments)
        elif len(segments) == 1 and segments[0].label == DocItemLabel.TEXT:
            doc.add_list_item(
                text=segments[0].text,
                enumerated=False,
                formatting=segments[0].formatting,
                hyperlink=segments[0].hyperlink,
                parent=parent,
            )
        else:
            list_item = doc.add_list_item(text="", enumerated=False, parent=parent)
            JatsDocumentBackend._emit_inline(doc, list_item, segments)

    def _parse_element_citation(self, node: etree._Element) -> str:
        citation: Citation = {
            "author_names": "",
            "title": "",
            "source": "",
            "year": "",
            "volume": "",
            "page": "",
            "pub_id": "",
            "publisher_name": "",
            "publisher_loc": "",
        }

        _log.debug("Citation parsing started")

        # Author names: surname before given-names (citation format).
        names = []
        for name_node in node.xpath(".//name"):
            name_str = JatsDocumentBackend._parse_structured_name(
                name_node, order=("surname", "given-names")
            )
            if name_str:
                names.append(name_str)
        etal_node = node.xpath(".//etal")
        if len(etal_node) > 0:
            etal_text = etal_node[0].text or DEFAULT_TEXT_ETAL
            names.append(etal_text)
        citation["author_names"] = ", ".join(names)

        titles: list[str] = [
            "article-title",
            "chapter-title",
            "data-title",
            "issue-title",
            "part-title",
            "trans-title",
        ]
        title_node: etree._Element | None = None
        for name in titles:
            name_node = node.xpath(name)
            if len(name_node) > 0:
                title_node = name_node[0]
                break
        citation["title"] = (
            JatsDocumentBackend._get_text(title_node)
            if title_node is not None
            else JatsDocumentBackend._normalize_whitespace(node.text)
        )

        # Journal, year, publisher name, publisher location, volume, elocation
        fields: list[str] = [
            "source",
            "year",
            "publisher-name",
            "publisher-loc",
            "volume",
        ]
        for item in fields:
            item_node = node.xpath(item)
            if len(item_node) > 0:
                citation[item.replace("-", "_")] = (  # type: ignore[literal-required]
                    JatsDocumentBackend._normalize_whitespace(item_node[0].text)
                )

        # Publication identifier
        if len(node.xpath("pub-id")) > 0:
            pub_id: list[str] = []
            for id_node in node.xpath("pub-id"):
                id_type = id_node.get("assigning-authority") or id_node.get(
                    "pub-id-type"
                )
                id_text = id_node.text
                if id_type and id_text:
                    pub_id.append(
                        id_type.replace("\n", " ").strip().upper()
                        + ": "
                        + id_text.replace("\n", " ").strip()
                    )
            if pub_id:
                citation["pub_id"] = ", ".join(pub_id)

        # Pages
        if len(node.xpath("elocation-id")) > 0:
            citation["page"] = JatsDocumentBackend._normalize_whitespace(
                node.xpath("elocation-id")[0].text
            )
        elif len(node.xpath("fpage")) > 0:
            citation["page"] = JatsDocumentBackend._normalize_whitespace(
                node.xpath("fpage")[0].text
            )
            if len(node.xpath("lpage")) > 0:
                lpage = JatsDocumentBackend._normalize_whitespace(
                    node.xpath("lpage")[0].text
                )
                if lpage:
                    citation["page"] += "–" + lpage  # noqa: RUF001

        # Flatten the citation to string

        text = ""
        if citation["author_names"]:
            text += citation["author_names"].rstrip(".") + ". "
        if citation["title"]:
            text += citation["title"] + ". "
        if citation["source"]:
            text += citation["source"] + ". "
        if citation["publisher_name"]:
            if citation["publisher_loc"]:
                text += f"{citation['publisher_loc']}: "
            text += citation["publisher_name"] + ". "
        if citation["volume"]:
            text = text.rstrip(". ")
            text += f" {citation['volume']}. "
        if citation["page"]:
            text = text.rstrip(". ")
            if citation["volume"]:
                text += ":"
            text += citation["page"] + ". "
        if citation["year"]:
            text = text.rstrip(". ")
            text += f" ({citation['year']})."
        if citation["pub_id"]:
            text = text.rstrip(".") + ". "
            text += citation["pub_id"]

        _log.debug("Citation flattened")

        return text

    def _add_equation(
        self, doc: DoclingDocument, parent: NodeItem, node: etree._Element
    ) -> None:
        formula = JatsDocumentBackend._extract_tex_math(node)
        if formula:
            doc.add_text(label=DocItemLabel.FORMULA, text=formula, parent=parent)

        return

    def _add_code_block(
        self, doc: DoclingDocument, parent: NodeItem, node: etree._Element
    ) -> None:
        # <preformat> and <code> hold verbatim text such as code or console
        # output: keep its line breaks and indentation. Only <code> names its
        # language.
        code = "".join(node.itertext()).strip("\n")
        if code.strip():
            doc.add_code(
                text=code,
                code_language=detect_code_language(code, hint=node.get("language")),
                parent=parent,
            )

    @staticmethod
    def _extract_tex_math(node: etree._Element) -> str | None:
        if not node.text:
            return None
        return JatsDocumentBackend._strip_tex_delimiters(node.text)

    @staticmethod
    def _strip_tex_delimiters(tex: str) -> str | None:
        text = tex.strip()
        for delimiter in ("$$", "$"):
            if (
                len(text) > 2 * len(delimiter)
                and text.startswith(delimiter)
                and text.endswith(delimiter)
            ):
                text = text[len(delimiter) : -len(delimiter)].strip()
                break
        return text or None

    @staticmethod
    def _merge_formatting(formatting: Formatting | None, tag: str) -> Formatting | None:
        if tag not in _JATS_FORMAT_TAG_MAP:
            return formatting
        base = formatting if formatting else Formatting()
        return base.model_copy(update=_JATS_FORMAT_TAG_MAP[tag])

    @staticmethod
    def _parse_ext_link_href(href: str | None) -> AnyUrl | Path | None:
        return parse_hyperlink(href.strip()) if href else None

    @staticmethod
    def _section_link(ref_type: str | None, rid: str | None) -> AnyUrl | Path | None:
        """The link of an `<xref>` to a section: `#` and the id of the section."""
        if ref_type != "sec" or not rid or not rid.strip():
            return None
        return parse_hyperlink(f"#{rid.strip()}")

    @staticmethod
    def _code_segment(
        text: str,
        formatting: Formatting | None,
        hyperlink: AnyUrl | Path | None,
    ) -> InlineSegment | None:
        """Inline code: the text of a `<monospace>`, as a CODE run."""
        text = JatsDocumentBackend._normalize_xml_line_breaks(text)
        if not text.strip():
            return None
        return InlineSegment(
            label=DocItemLabel.CODE,
            text=text,
            formatting=formatting,
            hyperlink=hyperlink,
        )

    @staticmethod
    def _add_rich_item(
        doc: DoclingDocument,
        segments: list[InlineSegment],
        add: Callable[..., NodeItem],
    ) -> NodeItem:
        """Add a heading or list item with its runs (see AGENTS.md).

        Plain text, or one run with formatting or a link, is the item itself.
        Two or more runs, or a formula or code, are in a leading `InlineGroup`
        and the text of the item is "".
        """
        segments = JatsDocumentBackend._trim_segment_edges(segments)
        if len(segments) == 1 and segments[0].label == DocItemLabel.TEXT:
            segment = segments[0]
            return add(
                text=segment.text,
                formatting=segment.formatting,
                hyperlink=segment.hyperlink,
            )
        item = add(text="")
        JatsDocumentBackend._emit_inline(doc, item, segments, always_group=True)
        return item

    @staticmethod
    def _heading_segments(nodes: list[etree._Element]) -> list[InlineSegment]:
        """The runs of a heading's label and title, separated by a space."""
        segments: list[InlineSegment] = []
        for node in nodes:
            part = JatsDocumentBackend._trim_segment_edges(
                JatsDocumentBackend._walk_inline_formula(node, resolve_ext_links=True)
            )
            if not part:
                continue
            if segments:
                JatsDocumentBackend._append_run(segments, " ", None)
            JatsDocumentBackend._extend_segments(segments, part)
        return segments

    @staticmethod
    def _trim_segment_edges(segments: list[InlineSegment]) -> list[InlineSegment]:
        """Trim the outer edges of a segment sequence, keeping interior whitespace."""
        return trim_run_edges(
            segments,
            get_text=lambda segment: segment.text,
            with_text=lambda segment, text: replace(segment, text=text),
        )

    @staticmethod
    def _as_footnote_segments(segments: list[InlineSegment]) -> list[InlineSegment]:
        """Label the text runs as FOOTNOTE; formulas keep their own label."""
        return [
            (
                replace(segment, label=DocItemLabel.FOOTNOTE)
                if segment.label == DocItemLabel.TEXT
                else segment
            )
            for segment in segments
        ]

    @staticmethod
    def _walk_inline_formula(
        node: etree._Element,
        formatting: Formatting | None = None,
        hyperlink: AnyUrl | Path | None = None,
        *,
        resolve_ext_links: bool = False,
    ) -> list[InlineSegment]:
        """Walk inline content of ``node`` into text and formula segments.

        With ``resolve_ext_links``, an ``ext-link`` or ``uri`` with a valid
        ``xlink:href`` sets the hyperlink of the runs it contains.
        """
        current = JatsDocumentBackend._merge_formatting(formatting, node.tag)
        if resolve_ext_links and node.tag in {"ext-link", "uri"}:
            ext_link = JatsDocumentBackend._parse_ext_link_href(node.get(_XLINK_HREF))
            if ext_link is not None:
                hyperlink = ext_link
        if resolve_ext_links and node.tag == "xref":
            hyperlink = (
                JatsDocumentBackend._section_link(node.get("ref-type"), node.get("rid"))
                or hyperlink
            )
        segments: list[InlineSegment] = []
        if node.text:
            text = JatsDocumentBackend._normalize_xml_line_breaks(node.text)
            if text:
                segments.append(
                    InlineSegment(
                        label=DocItemLabel.TEXT,
                        text=text,
                        formatting=current,
                        hyperlink=hyperlink,
                    )
                )
        for child in node:
            tag = child.tag
            if not isinstance(tag, str) or tag.endswith("}math"):
                # Skip comments, processing instructions, and MathML.
                pass
            elif tag == "tex-math":
                formula = JatsDocumentBackend._extract_tex_math(child)
                if formula is not None:
                    segments.append(
                        InlineSegment(
                            label=DocItemLabel.FORMULA,
                            text=formula,
                            hyperlink=hyperlink,
                        )
                    )
            elif tag == "monospace":
                code = JatsDocumentBackend._code_segment(
                    "".join(child.itertext()), current, hyperlink
                )
                if code is not None:
                    segments.append(code)
            else:
                child_segments = JatsDocumentBackend._walk_inline_formula(
                    child,
                    current,
                    hyperlink,
                    resolve_ext_links=resolve_ext_links,
                )
                if (
                    tag == "p"
                    and segments
                    and child_segments
                    and not segments[-1].text[-1:].isspace()
                    and not child_segments[0].text[:1].isspace()
                ):
                    # A paragraph is a block: keep the boundary to what precedes it
                    # (`<fn><label>1</label><p>See` reads "1 See").
                    segments.append(InlineSegment(label=DocItemLabel.TEXT, text=" "))
                segments.extend(child_segments)
            if child.tail:
                tail = JatsDocumentBackend._normalize_xml_line_breaks(child.tail)
                if tail:
                    segments.append(
                        InlineSegment(
                            label=DocItemLabel.TEXT,
                            text=tail,
                            formatting=current,
                            hyperlink=hyperlink,
                        )
                    )
        return segments

    @staticmethod
    def _normalize_xml_line_breaks(text: str) -> str:
        """Collapse XML formatting whitespace around line breaks."""
        if "\n" not in text:
            return text

        chunks = text.split("\n")
        middle = [chunk.strip(" \t") for chunk in chunks[1:-1]]
        normalized = [
            chunks[0].rstrip(" \t"),
            *(chunk for chunk in middle if chunk),
            chunks[-1].lstrip(" \t"),
        ]
        return " ".join(normalized)

    @staticmethod
    def _append_run(
        segments: list[InlineSegment],
        text: str,
        formatting: Formatting | None,
        hyperlink: AnyUrl | Path | None = None,
    ) -> None:
        """Append text, coalescing when formatting and hyperlink both match."""
        text = JatsDocumentBackend._normalize_xml_line_breaks(text)
        if not text:
            return
        if (
            segments
            and segments[-1].label == DocItemLabel.TEXT
            and segments[-1].formatting == formatting
            and segments[-1].hyperlink == hyperlink
        ):
            segments[-1] = replace(segments[-1], text=segments[-1].text + text)
        else:
            segments.append(
                InlineSegment(
                    label=DocItemLabel.TEXT,
                    text=text,
                    formatting=formatting,
                    hyperlink=hyperlink,
                )
            )

    @staticmethod
    def _extend_segments(
        segments: list[InlineSegment], more: list[InlineSegment]
    ) -> None:
        """Extend ``segments``, coalescing text with equal formatting and hyperlink."""
        for segment in more:
            if segment.label == DocItemLabel.TEXT:
                JatsDocumentBackend._append_run(
                    segments,
                    segment.text,
                    segment.formatting,
                    segment.hyperlink,
                )
            else:
                segments.append(segment)

    @staticmethod
    def _emit_inline(
        doc: DoclingDocument,
        parent: NodeItem,
        segments: list[InlineSegment],
        content_layer: ContentLayer | None = None,
        *,
        always_group: bool = False,
    ) -> None:
        """Emit inline segments as text items under ``parent``.

        Args:
            doc: The document to add items to.
            parent: The node that receives the emitted items or the inline group.
            segments: Trimmed inline runs to emit.
            content_layer: Content layer applied to the group and all emitted items.
            always_group: When True, wrap segments in an ``InlineGroup`` even if
                there is only one. Set this when ``parent`` is a list item with
                empty text, so the group is recognized as inline content by the
                Markdown serializer rather than rendered as a continuation block.
        """
        segments = JatsDocumentBackend._trim_segment_edges(segments)
        if not segments:
            return
        container = (
            doc.add_inline_group(parent=parent, content_layer=content_layer)
            if len(segments) > 1 or always_group
            else parent
        )
        for segment in segments:
            doc.add_text(
                label=segment.label,
                text=segment.text,
                formatting=segment.formatting,
                hyperlink=segment.hyperlink,
                parent=container,
                content_layer=content_layer,
            )

    def _add_figure_captions(
        self, doc: DoclingDocument, parent: NodeItem, node: etree._Element
    ) -> None:
        label_node = node.xpath("label")
        label: str | None = (
            JatsDocumentBackend._get_text(label_node[0]).strip() if label_node else ""
        )

        caption_node = node.xpath("caption")
        caption: str = ""
        if len(caption_node) > 0:
            for caption_par in list(caption_node[0]):
                if caption_par.xpath(".//supplementary-material"):
                    continue
                caption += JatsDocumentBackend._get_text(caption_par).strip() + " "
            caption = caption.strip()

        # TODO: format label vs caption once styling is supported
        fig_text: str = f"{label}{' ' if label and caption else ''}{caption}"
        fig_caption: TextItem | None = (
            doc.add_text(label=DocItemLabel.CAPTION, text=fig_text)
            if fig_text
            else None
        )

        picture = doc.add_picture(
            parent=parent,
            caption=fig_caption,
            image=self._load_figure_image(node),
        )
        if node.tag == "fig":
            alt_text = node.findall("alt-text")
            description = self._get_node_text(alt_text[0]) if len(alt_text) == 1 else ""
            # Do not select an arbitrary language or image rendition.
            graphics = node.xpath(_GRAPHIC_XPATH)
            if (
                not description
                and len(alt_text) <= 1
                and len(graphics) == 1
                and graphics[0].getparent() == node
            ):
                alt_text = graphics[0].findall("alt-text")
                if len(alt_text) == 1:
                    description = self._get_node_text(alt_text[0])
            if description:
                picture.meta = PictureMeta(
                    description=DescriptionMetaField(text=description)
                )

        return

    def _load_figure_image(self, node: etree._Element) -> ImageRef | None:
        """Load an explicitly enabled local JATS figure image."""
        if not self.options.fetch_images or self.base_path is None:
            return None

        is_file_uri = urlsplit(self.base_path).scheme.lower() == "file"
        if not is_file_uri and not ImageResourceLoader.is_local_path(self.base_path):
            return None
        try:
            local_base = Path(
                self._image_loader.normalize_local_base_path(self.base_path)
            )
            # AnyUrl normalizes empty file URIs to a root directory URI.
            if is_file_uri and local_base.parent == local_base:
                raise ValueError("JATS file URI must identify a source document")
        except ValueError as e:
            warnings.warn(f"Could not process JATS figure images: {e}")
            return None

        graphic_nodes = node.xpath(_GRAPHIC_XPATH)
        if not graphic_nodes:
            return None

        missing_hrefs: list[str] = []
        for graphic_node in graphic_nodes:
            href = graphic_node.get(_XLINK_HREF)
            if href is None or not href.strip():
                continue

            href = href.strip()
            if not ImageResourceLoader.is_local_path(href):
                continue

            # An absolute rendition is invalid for a confined local base, but it
            # must not prevent a later relative rendition from being used.
            if ImageResourceLoader.is_absolute_path(href):
                warnings.warn(
                    "Could not process an image from "
                    f"{href}: Absolute paths are not allowed with local base_path."
                )
                continue

            if Path(href).suffix.lower() == ".svg":
                _log.warning("Skipping unsupported JATS SVG figure image: %s", href)
                continue

            candidate_hrefs = [href]
            if not Path(href).suffix:
                candidate_hrefs.extend(
                    f"{href}{suffix}" for suffix in _RASTER_IMAGE_SUFFIXES
                )

            found_candidate = False
            for candidate_href in candidate_hrefs:
                try:
                    resolved_href = self._image_loader.resolve_relative_path(
                        candidate_href, self.base_path
                    )
                except ValueError as e:
                    warnings.warn(f"Could not process an image from {href}: {e}")
                    return None

                # Extensionless JATS references require probing several conventional
                # suffixes. Check readability first so expected probe misses do not
                # emit one warning per suffix; decoding remains centralized in the
                # loader.
                if Path(resolved_href).is_file():
                    found_candidate = True
                    image_ref = self._image_loader.create_image_ref(
                        resolved_href, self.base_path
                    )
                    if image_ref is not None:
                        return image_ref

            if not found_candidate:
                missing_hrefs.append(href)

        if missing_hrefs:
            warnings.warn(
                "Could not process JATS figure image(s) "
                f"{', '.join(missing_hrefs)}: no matching local file exists."
            )

        return None

    def _add_metadata(
        self, doc: DoclingDocument, xml_components: XMLComponents
    ) -> None:
        self._add_title(doc, xml_components)
        self._add_authors(doc, xml_components)
        self._add_abstract(doc, xml_components)

        return

    @staticmethod
    def _walk_table_cell(
        node: Tag,
        formatting: Formatting | None = None,
        hyperlink: AnyUrl | Path | None = None,
    ) -> list[InlineSegment]:
        """Walk the inline content of a parsed table cell into text segments."""
        segments: list[InlineSegment] = []
        for child in node.children:
            if isinstance(child, PreformattedString):
                continue
            if isinstance(child, NavigableString):
                JatsDocumentBackend._append_run(
                    segments, str(child), formatting, hyperlink
                )
            elif isinstance(child, Tag):
                if child.name == "tex-math":
                    formula = JatsDocumentBackend._strip_tex_delimiters(
                        child.get_text()
                    )
                    if formula is not None:
                        segments.append(
                            InlineSegment(
                                label=DocItemLabel.FORMULA,
                                text=formula,
                                hyperlink=hyperlink,
                            )
                        )
                    continue
                if (
                    child.name.endswith("math")
                    and child.parent is not None
                    and child.parent.find("tex-math", recursive=False) is not None
                ):
                    # The MathML alternative of a formula already kept as tex-math.
                    continue
                if child.name == "monospace":
                    code = JatsDocumentBackend._code_segment(
                        child.get_text(), formatting, hyperlink
                    )
                    if code is not None:
                        segments.append(code)
                    continue
                href = (
                    child.get("xlink:href")
                    if child.name in {"ext-link", "uri"}
                    else None
                )
                child_link = (
                    JatsDocumentBackend._parse_ext_link_href(href)
                    if isinstance(href, str)
                    else None
                )
                if child.name == "xref":
                    ref_type, rid = child.get("ref-type"), child.get("rid")
                    child_link = JatsDocumentBackend._section_link(
                        ref_type if isinstance(ref_type, str) else None,
                        rid if isinstance(rid, str) else None,
                    )
                child_segments = JatsDocumentBackend._walk_table_cell(
                    child,
                    JatsDocumentBackend._merge_formatting(formatting, child.name),
                    child_link or hyperlink,
                )
                if (
                    child.name in {"p", "list-item"}
                    and segments
                    and child_segments
                    and not segments[-1].text[-1:].isspace()
                    and not child_segments[0].text[:1].isspace()
                ):
                    # A block keeps its boundary to what precedes it, as the plain
                    # cell text does (`<p>x</p><p>y</p>` reads "x y").
                    JatsDocumentBackend._append_run(
                        segments, " ", formatting, hyperlink
                    )
                JatsDocumentBackend._extend_segments(segments, child_segments)
        return segments

    @staticmethod
    def parse_table_data(
        element: Tag,
        doc: DoclingDocument | None = None,
        table_item: TableItem | None = None,
    ) -> TableData | None:
        """Parse a table into its data.

        With ``doc`` and ``table_item``, a cell with a subscript or a superscript becomes
        a rich cell that holds its runs under ``table_item``.
        """
        # TODO, see how to implement proper support for rich tables from HTML backend
        nested_tables = element.find("table")
        if nested_tables is not None:
            _log.debug("Skipping nested table.")
            return None

        # Find the number of rows and columns (taking into account spans)
        num_rows = 0
        row_cell_spans: list[list[tuple[int, int]]] = []
        for row in element("tr"):
            cell_spans: list[tuple[int, int]] = []
            is_row_header = True
            if not isinstance(row, Tag):
                continue
            for cell in row(["td", "th"]):
                if not isinstance(row, Tag):
                    continue
                cell_tag = cast(Tag, cell)
                col_span, row_span = HTMLDocumentBackend._get_cell_spans(cell_tag)
                cell_spans.append((col_span, row_span))
                if cell_tag.name == "td" or row_span == 1:
                    is_row_header = False
            row_cell_spans.append(cell_spans)
            if not is_row_header:
                num_rows += 1
        num_cols = table_width(row_cell_spans)

        _log.debug(f"The table has {num_rows} rows and {num_cols} cols.")

        grid: list = [[None for _ in range(num_cols)] for _ in range(num_rows)]

        data = TableData(num_rows=num_rows, num_cols=num_cols, table_cells=[])

        # Iterate over the rows in the table
        start_row_span = 0
        row_idx = -1
        for row in element("tr"):
            if not isinstance(row, Tag):
                continue

            # For each row, find all the column cells (both <td> and <th>)
            cells = row(["td", "th"])

            # Check if cell is in a column header or row header
            col_header = True
            row_header = True
            for html_cell in cells:
                if isinstance(html_cell, Tag):
                    _, row_span = HTMLDocumentBackend._get_cell_spans(html_cell)
                    if html_cell.name == "td":
                        col_header = False
                        row_header = False
                    elif row_span == 1:
                        row_header = False
            if not row_header:
                row_idx += 1
                start_row_span = 0
            else:
                start_row_span += 1

            # Extract the text content of each cell
            col_idx = 0
            for html_cell in cells:
                if not isinstance(html_cell, Tag):
                    continue

                # Walk the runs first: the plain text below replaces the formulas.
                segments = JatsDocumentBackend._trim_segment_edges(
                    JatsDocumentBackend._walk_table_cell(html_cell)
                )

                # extract inline formulas
                for formula in html_cell("inline-formula"):
                    math_parts = formula.text.split("$$")
                    tex = formula.find("tex-math")
                    if len(math_parts) == 3:
                        math_formula = f"$${math_parts[1]}$$"
                        formula.replace_with(NavigableString(math_formula))
                    elif isinstance(tex, Tag) and "$" not in tex.get_text():
                        # The cell text writes an inline formula as $...$, as
                        # the HTML and LaTeX backends do.
                        tex_text = JatsDocumentBackend._strip_tex_delimiters(
                            tex.get_text()
                        )
                        if tex_text is not None:
                            formula.replace_with(NavigableString(f"${tex_text}$"))

                # TODO: extract content correctly from table-cells with lists
                text = HTMLDocumentBackend.get_text(html_cell).strip()
                col_span, row_span = HTMLDocumentBackend._get_cell_spans(html_cell)
                if row_header:
                    row_span -= 1
                while (
                    col_idx < num_cols
                    and row_idx + start_row_span < num_rows
                    and grid[row_idx + start_row_span][col_idx] is not None
                ):
                    col_idx += 1
                # Keep the cell within the table so the fill below stays
                # proportional to the table size, not to the declared spans.
                row_span = min(row_span, max(num_rows - (row_idx + start_row_span), 1))
                col_span = min(col_span, max(num_cols - col_idx, 1))
                for r in range(start_row_span, start_row_span + row_span):
                    for c in range(col_span):
                        if row_idx + r < num_rows and col_idx + c < num_cols:
                            grid[row_idx + r][col_idx + c] = text

                table_cell = TableCell(
                    text=text,
                    row_span=row_span,
                    col_span=col_span,
                    start_row_offset_idx=start_row_span + row_idx,
                    end_row_offset_idx=start_row_span + row_idx + row_span,
                    start_col_offset_idx=col_idx,
                    end_col_offset_idx=col_idx + col_span,
                    column_header=col_header,
                    row_header=(not col_header) and html_cell.name == "th",
                )
                if (
                    doc is not None
                    and table_item is not None
                    and any(
                        segment.label != DocItemLabel.TEXT
                        or segment.formatting is not None
                        or segment.hyperlink is not None
                        for segment in segments
                    )
                ):
                    group = doc.add_group(
                        label=GroupLabel.UNSPECIFIED,
                        name=f"rich_cell_group_{len(doc.tables)}_{col_idx}_{start_row_span + row_idx}",
                        parent=table_item,
                    )
                    JatsDocumentBackend._emit_inline(doc, group, segments)
                    table_cell = RichTableCell(
                        **table_cell.model_dump(), ref=group.get_ref()
                    )
                data.table_cells.append(table_cell)

        return data

    def _add_table(
        self, doc: DoclingDocument, parent: NodeItem, table_xml_component: Table
    ) -> TableItem | None:
        soup = BeautifulSoup(table_xml_component["content"], "html.parser")
        table_tag = soup.find("table")
        if not isinstance(table_tag, Tag):
            return None

        # TODO: format label vs caption once styling is supported
        label = table_xml_component["label"]
        caption = table_xml_component["caption"]
        table_text: str = f"{label}{' ' if label and caption else ''}{caption}"
        table_caption: TextItem | None = (
            doc.add_text(label=DocItemLabel.CAPTION, text=table_text)
            if table_text
            else None
        )
        # Rich cells hold their runs under the table, so it must exist first.
        table_item = doc.add_table(
            data=TableData(num_rows=0, num_cols=0, table_cells=[]),
            parent=parent,
            caption=table_caption,
        )
        data = JatsDocumentBackend.parse_table_data(table_tag, doc, table_item)
        if data is None:
            doc.delete_items(node_items=[table_item])
            return None
        table_item.data = data

        return table_item

    @staticmethod
    def _add_table_footnotes(
        doc: DoclingDocument, table_item: TableItem, node: etree._Element
    ) -> None:
        """Attach direct and grouped table footer notes as table FOOTNOTE items."""
        for fn in node.xpath("table-wrap-foot/fn | table-wrap-foot/fn-group/fn"):
            # Coalesce equivalent text runs (e.g. a literal <xref>) first.
            merged: list[InlineSegment] = []
            JatsDocumentBackend._extend_segments(
                merged,
                JatsDocumentBackend._walk_inline_formula(fn, resolve_ext_links=True),
            )
            segments = JatsDocumentBackend._trim_segment_edges(merged)
            if not segments:
                continue
            # Keep table-note text distinguishable from body text for export
            # filtering and chunk metadata; formulas retain their own label.
            segments = JatsDocumentBackend._as_footnote_segments(segments)
            # The note's rich content lives in inline child runs of an empty
            # FOOTNOTE item, like the items of the article-level footnote list.
            footnote = doc.add_text(
                label=DocItemLabel.FOOTNOTE, text="", parent=table_item
            )
            # _emit_inline groups multiple runs; a single run needs the same
            # inline scope, especially when it is a formula.
            container = (
                doc.add_inline_group(parent=footnote)
                if len(segments) == 1
                else footnote
            )
            JatsDocumentBackend._emit_inline(doc, container, segments)
            table_item.footnotes.append(footnote.get_ref())

    def _add_tables(
        self, doc: DoclingDocument, parent: NodeItem, node: etree._Element
    ) -> None:
        table: Table = {"label": "", "caption": "", "content": ""}

        # Content
        if len(node.xpath("table")) > 0:
            table_content_node = node.xpath("table")[0]
        elif len(node.xpath("alternatives/table")) > 0:
            table_content_node = node.xpath("alternatives/table")[0]
        else:
            # A table published as an image, as PMC often does, is kept as a
            # picture with its label and caption.
            if node.xpath(_GRAPHIC_XPATH):
                self._add_figure_captions(doc, parent, node)
            return
        table["content"] = etree.tostring(table_content_node).decode("utf-8")

        # Caption
        caption_node = node.xpath("caption")
        caption: str | None
        if caption_node:
            caption = ""
            for caption_par in list(caption_node[0]):
                if caption_par.xpath(".//supplementary-material"):
                    continue
                caption += JatsDocumentBackend._get_text(caption_par).strip() + " "
            caption = caption.strip()
        else:
            caption = None
        if caption is not None:
            table["caption"] = caption

        # Label
        if len(node.xpath("label")) > 0:
            # lxml sets .text to None for an empty element; fall back to "".
            table["label"] = node.xpath("label")[0].text or ""

        try:
            table_item = self._add_table(doc, parent, table)
        except Exception:
            _log.warning(f"Skipping unsupported table in {self.file!s}")
            return

        if table_item is not None:
            self._add_table_footnotes(doc, table_item, node)

        return

    def _add_title(self, doc: DoclingDocument, xml_components: XMLComponents) -> None:
        segments = xml_components["title"]
        if not segments:
            self.root = doc.add_title(text="", parent=None)
            return
        self.root = JatsDocumentBackend._add_rich_item(
            doc, segments, lambda **kwargs: doc.add_title(parent=None, **kwargs)
        )

    def _add_footnote_group(
        self,
        doc: DoclingDocument,
        parent: NodeItem,
        node: etree._Element,
    ) -> None:
        footnote_segments: list[list[InlineSegment]] = []
        for fn in node.iterchildren(tag="fn"):
            segments = JatsDocumentBackend._trim_segment_edges(
                JatsDocumentBackend._walk_inline_formula(fn, resolve_ext_links=True)
            )
            if segments:
                footnote_segments.append(
                    JatsDocumentBackend._as_footnote_segments(segments)
                )
        if not footnote_segments:
            return
        title = node.xpath("title")
        title_text = (
            JatsDocumentBackend._get_node_text(title[0]) or DEFAULT_HEADER_FOOTNOTES
            if title
            else DEFAULT_HEADER_FOOTNOTES
        )
        hlevel: int = self.hlevel + 1
        doc.add_heading(text=title_text, parent=parent, level=hlevel)
        footnote_group = doc.add_group(
            label=GroupLabel.LIST,
            name="footnotes",
            parent=parent,
        )
        for segments in footnote_segments:
            list_item = doc.add_list_item(parent=footnote_group, text="")
            JatsDocumentBackend._emit_inline(
                doc, list_item, segments, always_group=True
            )

    def _add_sub_article(
        self,
        doc: DoclingDocument,
        parent: NodeItem,
        node: etree._Element,
    ) -> None:
        """Add the body and back matter of a `<sub-article>` or `<response>`.

        Like a `<sec>`, the content goes under a heading with the title of the
        sub-article, if it has one. A nested sub-article goes under the
        heading of the sub-article that contains it.
        """
        title = node.xpath(
            "front-stub/title-group/article-title"
            " | front/article-meta/title-group/article-title"
        )
        text = (
            JatsDocumentBackend._normalize_whitespace(
                JatsDocumentBackend._get_text(title[0])
            )
            if title
            else ""
        )
        if text:
            self.hlevel += 1
            doc.add_heading(text=text, parent=parent, level=self.hlevel)
        # The structure is flat: the content follows the heading in the same
        # container, not under the heading (see AGENTS.md).
        for child in node.iterchildren("body", "back"):
            self._walk_linear(doc, parent, child)
        for child in node.iterchildren(*_SUB_ARTICLE_TAGS):
            self._add_sub_article(doc, parent, child)
        if text:
            self.hlevel -= 1

    def _walk_linear(  # noqa: C901
        self,
        doc: DoclingDocument,
        parent: NodeItem,
        node: etree._Element,
        formatting: Formatting | None = None,
        hyperlink: AnyUrl | Path | None = None,
    ) -> list[InlineSegment]:
        flush_tags = [
            "ack",
            "sec",
            "list",
            "boxed-text",
            "disp-formula",
            "fig",
            "preformat",
            "code",
        ]
        current = JatsDocumentBackend._merge_formatting(formatting, node.tag)
        current_hyperlink = hyperlink
        if node.tag in {"ext-link", "uri"}:
            ext_link = JatsDocumentBackend._parse_ext_link_href(node.get(_XLINK_HREF))
            if ext_link is not None:
                current_hyperlink = ext_link
        if node.tag == "xref":
            current_hyperlink = (
                JatsDocumentBackend._section_link(node.get("ref-type"), node.get("rid"))
                or current_hyperlink
            )
        inline_segments: list[InlineSegment] = []
        if node.text:
            JatsDocumentBackend._append_run(
                inline_segments, node.text, current, current_hyperlink
            )

        for child in list(node):
            stop_walk: bool = False
            # The group made for a child only holds that child's content, not the
            # siblings after it. A heading holds nothing: the structure is flat,
            # and the content of a section follows its heading (see AGENTS.md).
            new_parent: NodeItem = parent

            # flush pending inline content before a block child in a paragraph
            if node.tag == "p" and child.tag in flush_tags:
                JatsDocumentBackend._emit_inline(doc, parent, inline_segments)
                inline_segments = []

            # add elements and decide whether to stop walking
            if child.tag in ("sec", "ack"):
                header = child.xpath("title|label")
                text: str | None = None
                segments: list[InlineSegment] = []
                if len(header) > 0:
                    # The title keeps its formatting, code, formulas and links.
                    segments = JatsDocumentBackend._heading_segments(header)
                    text = "".join(segment.text for segment in segments).strip()
                elif child.tag == "ack":
                    text = DEFAULT_HEADER_ACKNOWLEDGMENTS
                    segments = [InlineSegment(label=DocItemLabel.TEXT, text=text)]
                # Every section is a level, also one without a title: its
                # subsections keep the depth of the source (see AGENTS.md).
                self.hlevel += 1
                level = self.hlevel
                if text:
                    JatsDocumentBackend._add_rich_item(
                        doc,
                        segments,
                        lambda **kwargs: doc.add_heading(
                            parent=parent, level=level, **kwargs
                        ),
                    )
            elif child.tag == "list":
                new_parent = doc.add_group(
                    label=GroupLabel.LIST, name="list", parent=parent
                )
            elif child.tag == "list-item":
                # TODO: address non-paragraph, non-list content inside list-item
                #       (e.g. disp-formula, fig, table-wrap)
                item_segments: list[InlineSegment] = []
                nested_lists: list[etree._Element] = []

                for elem in child:
                    if elem.tag == "p":
                        # The item keeps its formatting, code, formulas and links.
                        part = JatsDocumentBackend._trim_segment_edges(
                            JatsDocumentBackend._walk_inline_formula(
                                elem, resolve_ext_links=True
                            )
                        )
                        if part and item_segments:
                            JatsDocumentBackend._append_run(item_segments, " ", None)
                        JatsDocumentBackend._extend_segments(item_segments, part)
                    elif elem.tag == "list":
                        nested_lists.append(elem)

                enumerated = (
                    node.get("list-type", "").strip().lower() in _ORDERED_LIST_TYPES
                )
                marker = JatsDocumentBackend._get_label(child)
                list_parent = parent
                new_parent = JatsDocumentBackend._add_rich_item(
                    doc,
                    item_segments,
                    lambda **kwargs: doc.add_list_item(
                        enumerated=enumerated,
                        marker=marker,
                        parent=list_parent,
                        **kwargs,
                    ),
                )

                for nested in nested_lists:
                    nested_group = doc.add_group(
                        label=GroupLabel.LIST, name="list", parent=new_parent
                    )
                    self._walk_linear(doc, nested_group, nested)

                stop_walk = True

            elif child.tag == "fig":
                self._add_figure_captions(doc, parent, child)
                stop_walk = True
            elif child.tag == "table-wrap":
                self._add_tables(doc, parent, child)
                stop_walk = True
            elif child.tag == "suplementary-material":
                stop_walk = True
            elif child.tag == "fn-group":
                self._add_footnote_group(
                    doc,
                    parent,
                    child,
                )
                stop_walk = True
            elif child.tag == "ref-list" and node.tag != "ref-list":
                header = child.xpath("title|label")
                text = (
                    JatsDocumentBackend._get_heading_text(header)
                    if len(header) > 0
                    else DEFAULT_HEADER_REFERENCES
                )
                doc.add_heading(text=text, parent=parent)
                new_parent = doc.add_group(
                    parent=parent, label=GroupLabel.LIST, name="list"
                )
            elif child.tag == "element-citation":
                text = self._parse_element_citation(child)
                self._add_citation(doc, parent, text)
                stop_walk = True
            elif child.tag == "mixed-citation":
                self._add_mixed_citation(doc, parent, child)
                stop_walk = True
            elif child.tag == "tex-math":
                self._add_equation(doc, parent, child)
                stop_walk = True
            elif child.tag in ("preformat", "code"):
                self._add_code_block(doc, parent, child)
                stop_walk = True
            elif child.tag == "monospace":
                code = JatsDocumentBackend._code_segment(
                    "".join(child.itertext()), current, current_hyperlink
                )
                if code is not None:
                    inline_segments.append(code)
                stop_walk = True
            elif child.tag == "inline-formula":
                # Inline formula: tex-math stays inline, unlike block <disp-formula>.
                JatsDocumentBackend._extend_segments(
                    inline_segments,
                    JatsDocumentBackend._walk_inline_formula(
                        child, current, current_hyperlink
                    ),
                )
                stop_walk = True

            # step into child
            if not stop_walk:
                child_segments = self._walk_linear(
                    doc, new_parent, child, current, current_hyperlink
                )
                if not (node.getparent().tag == "p" and node.tag in flush_tags):
                    JatsDocumentBackend._extend_segments(
                        inline_segments, child_segments
                    )
            if child.tag in ("sec", "ack"):
                self.hlevel -= 1

            # pick up the tail text
            if child.tail:
                JatsDocumentBackend._append_run(
                    inline_segments, child.tail, current, current_hyperlink
                )

        # emit the paragraph, or backpropagate inline content to the parent
        if node.tag == "p":
            JatsDocumentBackend._emit_inline(doc, parent, inline_segments)
            return []
        return inline_segments
