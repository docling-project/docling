# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""OpenDocument Presentation (``.odp``) backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docling_core.types.doc import (
    BoundingBox,
    ContentLayer,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
    GroupLabel,
    NodeItem,
    ProvenanceItem,
    Size,
)
from typing_extensions import override

from docling.backend.abstract_backend import PaginatedDocumentBackend
from docling.backend.opendocument.common import (
    DrawPage,
    Element,
    Frame,
    Header,
    OdfList,
    OdfTable,
    Paragraph,
    _OdfBaseBackend,
    _OdfListState,
)
from docling.backend.opendocument.content import (
    _add_odf_charts,
    _add_table_from_odf,
)
from docling.backend.opendocument.lists import _add_odf_list
from docling.backend.opendocument.media import (
    _add_odf_images,
    _add_odf_media_track,
)
from docling.backend.opendocument.text import (
    _add_odf_heading,
    _add_odf_text_runs,
    _clean_odf_text_lines,
    _odf_text_runs,
)
from docling.backend.utils.media import load_linked_media
from docling.datamodel.base_models import InputFormat

# the slide thumbnail, and the slide number, date, header and footer fields.
_ODP_NOTES_PAGE_FIELD_CLASSES = frozenset(
    {"page", "page-number", "date-time", "header", "footer"}
)


class OdpDocumentBackend(_OdfBaseBackend, PaginatedDocumentBackend):
    """Backend for OpenDocument Presentation (``.odp``) files."""

    _odf_type = "presentation"

    @classmethod
    @override
    def supports_pagination(cls) -> bool:
        return True

    @override
    def page_count(self) -> int:
        if not self.is_valid():
            return 0
        return len(self.odf_obj.body.get_draw_pages())

    @classmethod
    @override
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.ODP}

    @override
    def convert(self) -> DoclingDocument:
        origin = DocumentOrigin(
            filename=self.file.name or "file",
            mimetype="application/vnd.oasis.opendocument.presentation",
            binary_hash=self.document_hash,
        )
        doc = DoclingDocument(name=self.file.stem or "file", origin=origin)
        if not self.is_valid():
            raise RuntimeError(
                f"Cannot convert doc with {self.document_hash} because the backend failed to init."
            )

        start_page, end_page = self.page_range
        for slide_idx, page in enumerate(self.odf_obj.body.get_draw_pages()):
            if not start_page <= slide_idx + 1 <= end_page:
                continue
            slide_name = page.name or f"slide-{slide_idx + 1}"
            slide_group = doc.add_group(
                name=f"slide-{slide_idx}",
                label=GroupLabel.CHAPTER,
                parent=None,
            )
            if not self._slide_has_visible_title(page):
                doc.add_text(
                    label=DocItemLabel.TITLE,
                    parent=slide_group,
                    text=slide_name,
                )
            self._walk_slide(page, parent=slide_group, doc=doc)
            if self._is_slide_hidden(page):
                self._hide_slide(doc, slide_group)
        return doc

    @override
    def load_media(self, location: str) -> bytes | None:
        if location in self.odf_obj.get_parts():
            part = self.odf_obj.get_part(location)
            if isinstance(part, bytes):
                return part
        base_path = (
            str(self.path_or_stream) if isinstance(self.path_or_stream, Path) else None
        )
        return load_linked_media(location, self.options, base_path)

    @staticmethod
    def _hide_slide(doc: DoclingDocument, slide_group: NodeItem) -> None:
        """Move the content of a hidden slide to the invisible layer.

        A hidden slide is not presented, so it is kept like a hidden ODS sheet:
        available, but out of the default exports.
        """
        items = [
            item
            for item, _ in doc.iterate_items(
                root=slide_group,
                with_groups=True,
                included_content_layers={ContentLayer.BODY},
            )
        ]
        for item in items:
            item.content_layer = ContentLayer.INVISIBLE

    def _is_slide_hidden(self, page: DrawPage) -> bool:
        """Return True if the slide is hidden in the presentation.

        Impress marks a hidden slide with ``presentation:visibility="hidden"`` on
        the ``style:drawing-page-properties`` of the slide's style.
        """
        style_name = page.get_attribute("draw:style-name")
        if not isinstance(style_name, str):
            return False
        style = self.odf_obj.get_style("drawing-page", style_name)
        if style is None:
            return False
        properties = style.get_element("style:drawing-page-properties")
        return (
            properties is not None
            and properties.get_attribute("presentation:visibility") == "hidden"
        )

    def _walk_slide(
        self, page: DrawPage, parent: NodeItem, doc: DoclingDocument
    ) -> None:
        seen_text_content = False
        for element in page.children:
            tag = getattr(element, "tag", None)
            if tag == "presentation:notes":
                self._walk_slide_notes(element, parent=parent, doc=doc)
                continue
            if tag == "anim:par":
                continue
            has_text = bool(
                _clean_odf_text_lines(getattr(element, "text_recursive", ""))
            )
            is_title = self._is_slide_title_element(element, not seen_text_content)
            if has_text:
                seen_text_content = True
            self._walk_slide_element(element, parent=parent, doc=doc, is_title=is_title)

    def _walk_slide_element(
        self, element: Any, parent: NodeItem, doc: DoclingDocument, *, is_title: bool
    ) -> None:
        if getattr(element, "tag", None) == "draw:g":
            # Shapes in a group keep their own text; walk them like slide children.
            for child in element.children:
                self._walk_slide_element(child, parent=parent, doc=doc, is_title=False)
        elif isinstance(element, Frame):
            self._walk_slide_frame(
                element,
                parent=parent,
                doc=doc,
                is_title=is_title,
            )
        else:
            self._walk_textbox_children(
                element.children,
                parent=parent,
                doc=doc,
                is_title=is_title,
            )

    def _walk_slide_notes(
        self, notes: Element, parent: NodeItem, doc: DoclingDocument
    ) -> None:
        """Add the speaker notes of a slide to the notes content layer.

        As in the PowerPoint backend, the notes go under the group of their
        slide. A notes page also shows a thumbnail of the slide and can show
        the slide number, date, header and footer, which are not notes.
        """
        for element in notes.children:
            if (
                element.get_attribute("presentation:class")
                in _ODP_NOTES_PAGE_FIELD_CLASSES
            ):
                continue
            textboxes = (
                element.get_elements("descendant::draw:text-box")
                if isinstance(element, Frame)
                else [element]
            )
            for textbox in textboxes:
                self._walk_textbox_children(
                    textbox.children,
                    parent=parent,
                    doc=doc,
                    content_layer=ContentLayer.NOTES,
                )

    @staticmethod
    def _slide_has_visible_title(page: DrawPage) -> bool:
        seen_text_content = False
        for element in page.children:
            if getattr(element, "tag", None) in {"anim:par", "presentation:notes"}:
                continue
            if OdpDocumentBackend._is_slide_title_element(
                element, not seen_text_content
            ):
                return True
            if _clean_odf_text_lines(getattr(element, "text_recursive", "")):
                seen_text_content = True
        return False

    @staticmethod
    def _is_slide_title_element(element: Any, is_first_text_content: bool) -> bool:
        attrs = getattr(element, "attributes", {})
        if attrs.get("presentation:class") == "title":
            return True
        return is_first_text_content and getattr(element, "tag", None) == (
            "draw:custom-shape"
        )

    def _walk_slide_frame(
        self,
        frame: Frame,
        parent: NodeItem,
        doc: DoclingDocument,
        *,
        is_title: bool,
    ) -> None:
        chart_count = _add_odf_charts(
            doc,
            frame,
            parent=parent,
            content_layer=None,
            odf_obj=self.odf_obj,
        )

        for tbl in frame.get_elements("descendant::table:table"):
            _add_table_from_odf(
                doc,
                tbl,
                parent=parent,
                odf_obj=self.odf_obj,
                image_loader=self._image_loader,
            )

        first_picture = len(doc.pictures)
        _add_odf_images(
            doc,
            frame.get_images(),
            parent,
            None,
            self.odf_obj,
            image_loader=self._image_loader,
            skip_object_replacements=chart_count > 0,
        )
        _add_odf_media_track(
            doc, frame, parent, self.odf_obj, doc.pictures[first_picture:]
        )

        for textbox in frame.get_elements("descendant::draw:text-box"):
            self._walk_textbox_children(
                textbox.children,
                parent=parent,
                doc=doc,
                is_title=is_title,
            )

    def _walk_textbox_children(
        self,
        elements: list[Any],
        parent: NodeItem,
        doc: DoclingDocument,
        *,
        is_title: bool = False,
        content_layer: ContentLayer | None = None,
    ) -> None:
        previous_list_state: _OdfListState | None = None
        for el in elements:
            if isinstance(el, Header):
                previous_list_state = None
                _add_odf_heading(
                    doc,
                    el,
                    parent=parent,
                    content_layer=content_layer,
                    odf_obj=self.odf_obj,
                )
            elif isinstance(el, Paragraph):
                previous_list_state = None
                _add_odf_text_runs(
                    doc,
                    _odf_text_runs(el, self.odf_obj),
                    label=DocItemLabel.TITLE if is_title else DocItemLabel.TEXT,
                    parent=parent,
                    content_layer=content_layer,
                )
            elif isinstance(el, OdfList):
                previous_list_state = _add_odf_list(
                    doc,
                    el,
                    parent=parent,
                    content_layer=content_layer,
                    odf_obj=self.odf_obj,
                    enumerated=False,
                    continued_state=previous_list_state,
                    flatten_nested_text=False,
                )
