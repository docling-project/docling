# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""OpenDocument Text (``.odt``) backend."""

from __future__ import annotations

from typing import Any

from docling_core.types.doc import (
    ContentLayer,
    DoclingDocument,
    DocumentOrigin,
    GroupLabel,
    NodeItem,
)
from typing_extensions import override

from docling.backend.opendocument.common import (
    Element,
    _OdfBaseBackend,
    _OdfComments,
)
from docling.backend.opendocument.content import _add_odf_children
from docling.backend.opendocument.text import _odf_hides_text
from docling.datamodel.base_models import InputFormat


class OdtDocumentBackend(_OdfBaseBackend):
    """Backend for OpenDocument Text (``.odt``) files."""

    _odf_type = "text"

    @classmethod
    @override
    def supports_pagination(cls) -> bool:
        return False

    @classmethod
    @override
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.ODT}

    @override
    def convert(self) -> DoclingDocument:
        origin = DocumentOrigin(
            filename=self.file.name or "file",
            mimetype="application/vnd.oasis.opendocument.text",
            binary_hash=self.document_hash,
        )
        doc = DoclingDocument(name=self.file.stem or "file", origin=origin)
        if not self.is_valid():
            raise RuntimeError(
                f"Cannot convert doc with {self.document_hash} because the backend failed to init."
            )

        comments = self._detach_annotations()
        self._detach_hidden_text()
        self._walk(self.odf_obj.body.children, parent=None, doc=doc, comments=comments)
        self._add_footnotes(doc, comments)
        comments.attach_rest(doc)
        self._add_header_footer(doc)
        return doc

    def _used_master_pages(self) -> list[Element]:
        """Return potentially used page definitions, without laying out pages."""
        if "styles.xml" not in self.odf_obj.container.get_parts():
            return []
        container = self.odf_obj.styles.get_element("office:master-styles")
        if container is None:
            return []
        masters = {
            master.get_attribute("style:name"): master
            for master in container.get_elements("style:master-page")
        }
        if not masters:
            return []

        style_masters: dict[tuple[str, str | None], str | None] = {}

        def master_for_style(family: str, name: str | None) -> str | None:
            key = (family, name)
            if key in style_masters:
                return style_masters[key]
            visited: set[str | None] = set()
            master_name = None
            while name not in visited:
                cached_key = (family, name)
                if cached_key in style_masters:
                    master_name = style_masters[cached_key]
                    break
                visited.add(name)
                style = self.odf_obj.get_style(family, name)
                if style is None:
                    break
                master_name = style.get_attribute("style:master-page-name")
                if master_name:
                    break
                name = style.get_attribute("style:parent-style-name")
                if name is None:
                    break
            # Parent lookup conservatively retains potentially used definitions.
            for visited_name in visited:
                style_masters[(family, visited_name)] = master_name
            return master_name

        selected: list[str] = []
        seen: set[str] = set()

        def select(name: str | None) -> None:
            if name and name in masters and name not in seen:
                seen.add(name)
                selected.append(name)

        first = True
        for block in self.odf_obj.body.get_elements(
            "descendant::text:p | descendant::text:h | descendant::table:table"
        ):
            ancestor = block.parent
            while ancestor is not None and ancestor != self.odf_obj.body:
                if ancestor.tag in (
                    "table:table",
                    "draw:frame",
                    "text:note",
                    "office:annotation",
                    "text:tracked-changes",
                ) or (
                    ancestor.tag == "text:section"
                    and ancestor.get_attribute("text:display") == "none"
                ):
                    break
                ancestor = ancestor.parent
            if ancestor is not None and ancestor != self.odf_obj.body:
                continue
            family = "table" if block.tag == "table:table" else "paragraph"
            name = block.get_attribute(
                "table:style-name" if family == "table" else "text:style-name"
            )
            master_name = master_for_style(family, name)
            if first and not master_name:
                # Non-normative producer fallback: LibreOffice uses Standard.
                select("Standard" if "Standard" in masters else next(iter(masters)))
            first = False
            select(master_name)
        if first:
            select("Standard" if "Standard" in masters else next(iter(masters)))
        # A next style can be used on a subsequent page. No page count is inferred.
        for name in selected:
            select(masters[name].get_attribute("style:next-style-name"))
        return [masters[name] for name in selected]

    def _add_header_footer(self, doc: DoclingDocument) -> None:
        for master in self._used_master_pages():
            for tag in (
                "header",
                "header-left",
                "header-first",
                "footer",
                "footer-left",
                "footer-first",
            ):
                part = master.get_element(f"style:{tag}")
                if part is None or part.attributes.get("style:display") in (
                    "false",
                    "0",
                ):
                    continue
                comments = self._detach_annotations(part)
                self._detach_hidden_text(part)
                if not part.text_content.strip() and not part.get_elements(
                    "descendant::table:table | descendant::draw:image | descendant::draw:object"
                ):
                    comments.attach_rest(doc)
                    continue
                parent = doc.add_group(
                    label=GroupLabel.SECTION,
                    name="page header" if tag.startswith("header") else "page footer",
                    content_layer=ContentLayer.FURNITURE,
                )
                _add_odf_children(
                    doc,
                    part.children,
                    parent=parent,
                    content_layer=ContentLayer.FURNITURE,
                    odf_obj=self.odf_obj,
                    image_loader=self._image_loader,
                    comments=comments,
                )
                comments.attach_rest(doc)

    def _detach_annotations(self, root: Element | None = None) -> _OdfComments:
        """Remove the comments (``office:annotation``) from a body or furniture part.

        The text paths for paragraphs, headings, list items and table cells all
        read an annotation's creator, date and body as inline text, so the
        comment would otherwise be spliced into the text it annotates.

        Returns the comments as threads: a comment, then its replies. Each entry
        uses the '[author: Name (initials), time: date]: text' form of the DOCX
        backend. A thread is keyed by the paragraph or heading around its first
        comment.
        """
        body = self.odf_obj.body if root is None else root
        # The walk drops deleted tracked-change text, so drop its comments too.
        for annotation in body.get_elements(
            "descendant::text:tracked-changes//office:annotation"
        ):
            Element.delete(annotation)
        comments: list[tuple[str | None, str | None, str]] = []
        anchors: list[Element | None] = []
        for annotation in body.get_elements("descendant::office:annotation"):
            anchor = annotation.parent
            while anchor is not None and anchor.tag not in ("text:p", "text:h"):
                anchor = anchor.parent
            metadata: list[str] = []
            creator = annotation.get_element("dc:creator")
            if creator is not None and creator.text:
                author = f"author: {creator.text}"
                # LibreOffice writes loext:sender-initials for ODF 1.2.
                initials = annotation.get_element(
                    "meta:creator-initials | loext:sender-initials"
                )
                if initials is not None and initials.text:
                    author += f" ({initials.text})"
                metadata.append(author)
            date = annotation.get_element("dc:date")
            if date is not None and date.text:
                metadata.append(f"time: {date.text}")
            prefix = ", ".join(metadata)
            text = annotation.text_content.strip()
            name = annotation.attributes.get("office:name")
            parent_name = annotation.attributes.get("loext:parent-name")
            # Not Annotation.delete(): it searches the whole body for the
            # matching office:annotation-end, once per comment.
            Element.delete(annotation)

            if prefix and text:
                comment = f"[{prefix}]: {text}"
            elif prefix:
                comment = f"[{prefix}]"
            elif text:
                comment = text
            else:
                continue
            comments.append((name, parent_name, comment))
            anchors.append(anchor)

        # LibreOffice links a reply to the comment it answers by name. A reply
        # can come before that comment, so build the threads after the pass.
        # As in the XLSX backend, each comment comes before its replies.
        index_by_name: dict[str, int] = {}
        for index, (name, _, _) in enumerate(comments):
            if name:
                index_by_name.setdefault(name, index)
        roots: list[int] = []
        replies: dict[int, list[int]] = {}
        for index, (_, parent_name, _) in enumerate(comments):
            parent = index_by_name.get(parent_name) if parent_name else None
            if parent is None or parent == index:
                roots.append(index)
            else:
                replies.setdefault(parent, []).append(index)
        threads: list[tuple[Element | None, list[str]]] = []
        visited: set[int] = set()
        # A parent-name cycle has no root, so its first comment starts a thread.
        for start in [*roots, *range(len(comments))]:
            if start in visited:
                continue
            thread: list[str] = []
            stack = [start]
            while stack:
                index = stack.pop()
                if index in visited:
                    continue
                visited.add(index)
                thread.append(comments[index][2])
                stack.extend(reversed(replies.get(index, [])))
            threads.append((anchors[start], thread))
        return _OdfComments(threads)

    def _detach_hidden_text(self, root: Element | None = None) -> None:
        """Remove the hidden text that has no content layer of its own.

        The text paths for list items, table cells and notes read text that
        Writer hides (``text:display="none"``) as shown text. A hidden span is
        removed. So is a hidden paragraph or heading in a list item, a table
        cell or a note; any other one is kept and goes to the invisible layer.
        """
        body = self.odf_obj.body if root is None else root
        for paragraph in body.get_elements("descendant::text:p | descendant::text:h"):
            if _odf_hides_text(self.odf_obj, paragraph) and (
                paragraph.get_element(
                    "ancestor::text:list-item | ancestor::table:table-cell"
                    " | ancestor::text:note"
                )
                is not None
            ):
                Element.delete(paragraph)
        for span in body.get_elements("descendant::text:span | descendant::text:a"):
            if not _odf_hides_text(self.odf_obj, span):
                continue
            paragraph = span.get_element(
                "(ancestor::text:p | ancestor::text:h)[last()]"
            )
            # A hidden paragraph keeps all of its text in the invisible layer.
            if paragraph is None or not _odf_hides_text(self.odf_obj, paragraph):
                Element.delete(span)

    def _walk(
        self,
        elements: list[Any],
        parent: NodeItem | None,
        doc: DoclingDocument,
        comments: _OdfComments,
    ) -> None:
        _add_odf_children(
            doc,
            elements,
            parent=parent,
            content_layer=None,
            odf_obj=self.odf_obj,
            image_loader=self._image_loader,
            comments=comments,
        )
