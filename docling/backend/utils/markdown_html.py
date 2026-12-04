# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Keep Markdown pictures and formulas through the internal HTML round trip."""

import html
import re
from copy import copy
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from docling_core.transforms.serializer.base import (
    BaseDocSerializer,
    SerializationResult,
)
from docling_core.transforms.serializer.common import create_ser_result
from docling_core.transforms.serializer.html import (
    HTMLDocSerializer,
    HTMLInlineSerializer,
    HTMLParams,
    HTMLPictureSerializer,
    HTMLTextSerializer,
)
from docling_core.types.doc import (
    CodeItem,
    DoclingDocument,
    FormulaItem,
    ImageRef,
    InlineGroup,
    ListItem,
    NodeItem,
    PictureItem,
    RefItem,
    SectionHeaderItem,
    TextItem,
    TitleItem,
)
from docling_core.types.doc.common.constants import DOCUMENT_TOKENS_EXPORT_LABELS
from docling_core.types.doc.common.content_layer import DEFAULT_CONTENT_LAYERS
from pydantic import AnyUrl, Field
from typing_extensions import override

from docling.backend.html_backend import AnnotatedTextList, HTMLDocumentBackend
from docling.datamodel.backend_options import HTMLBackendOptions
from docling.datamodel.document import InputDocument

if TYPE_CHECKING:
    from bs4 import PageElement, Tag


@dataclass(frozen=True)
class _FormulaReference:
    formula: FormulaItem
    inline: bool


@dataclass(frozen=True)
class MarkdownHTMLPayload:
    text: str
    picture_refs: dict[str, ImageRef | None]
    formula_refs: dict[str, _FormulaReference]
    line_break_ref: str | None


class _MarkdownTextSerializer(HTMLTextSerializer):
    reference_prefix: str
    line_break_ref: str | None
    formula_refs: dict[str, _FormulaReference] = Field(default_factory=dict)

    @override
    def serialize(
        self,
        *,
        item: TextItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        is_inline_scope: bool = False,
        **kwargs: Any,
    ) -> SerializationResult:
        if not isinstance(item, FormulaItem):
            if (
                self.line_break_ref is not None
                and not isinstance(item, CodeItem)
                and "\n" in item.text
            ):
                # A newline-only run next to a formula must survive HTML's
                # boundary-whitespace normalization as an explicit hard break.
                item = item.model_copy(
                    update={"text": item.text.replace("\n", self.line_break_ref)}
                )
            return super().serialize(
                item=item,
                doc_serializer=doc_serializer,
                doc=doc,
                is_inline_scope=is_inline_scope,
                **kwargs,
            )
        reference = self.reference_prefix + item.self_ref + ":"
        self.formula_refs[reference] = _FormulaReference(item, is_inline_scope)
        escaped = html.escape(reference, quote=True)
        text = f'<code data-docling-md-formula="{escaped}">{escaped}</code>'
        if not is_inline_scope:
            text = f"<pre>{text}</pre>"
        text = doc_serializer.post_process(
            text=text, formatting=item.formatting, hyperlink=item.hyperlink
        )
        return create_ser_result(text=text, span_source=item)


class _MarkdownPictureSerializer(HTMLPictureSerializer):
    def __init__(self, reference_prefix: str) -> None:
        self._reference_prefix = reference_prefix

    @override
    def serialize(
        self,
        *,
        item: PictureItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        # The HTML backend must see an img even when fetching was disabled or
        # failed. Its source is a document-local key, not a new fetch request.
        reference = html.escape(self._reference_prefix + item.self_ref, quote=True)
        parts = [
            doc_serializer.serialize_captions(item=item, tag="figcaption", **kwargs),
            create_ser_result(text=f'<img src="{reference}">', span_source=item),
        ]
        text = "".join(part.text for part in parts)
        return create_ser_result(text=f"<figure>{text}</figure>", span_source=parts)


class _MarkdownInlineSerializer(HTMLInlineSerializer):
    @override
    def serialize(
        self,
        *,
        item: InlineGroup,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        result = super().serialize(
            item=item, doc_serializer=doc_serializer, doc=doc, **kwargs
        )
        if (
            item.parent is not None
            and not isinstance(item.parent.resolve(doc), TextItem | InlineGroup)
            and any(isinstance(ref.resolve(doc), FormulaItem) for ref in item.children)
        ):
            return create_ser_result(text=f"<p>{result.text}</p>", span_source=[result])
        return result


class MarkdownHTMLDocumentBackend(HTMLDocumentBackend):
    def __init__(
        self,
        in_doc: InputDocument,
        *,
        path_or_stream: BytesIO | Path,
        options: HTMLBackendOptions | None,
        picture_refs: dict[str, ImageRef | None] | None = None,
        formula_refs: dict[str, _FormulaReference] | None = None,
        line_break_ref: str | None = None,
    ) -> None:
        # InputDocument constructs a backend to inspect it before conversion;
        # that instance does not yet need the already parsed Markdown pictures.
        super().__init__(in_doc=in_doc, path_or_stream=path_or_stream, options=options)
        self._picture_refs = picture_refs if picture_refs is not None else {}
        self._formula_refs = formula_refs if formula_refs is not None else {}
        self._formula_hyperlinks: dict[str, AnyUrl | Path | None] = {}
        self._line_break_ref = line_break_ref

    @override
    def _extract_text_and_hyperlink_recursively(
        self,
        item: "PageElement",
        ignore_list=False,
        find_parent_annotation=False,
        keep_newlines=False,
    ) -> AnnotatedTextList:
        from bs4 import Tag

        parts = super()._extract_text_and_hyperlink_recursively(
            item, ignore_list, find_parent_annotation, keep_newlines
        )
        if isinstance(item, Tag):
            reference = item.get("data-docling-md-formula")
            if isinstance(reference, str) and reference in self._formula_refs:
                # Distinct temporary links prevent adjacent formula/code runs
                # from merging. Keep real links outside this internal buffer.
                for part in parts:
                    self._formula_hyperlinks[reference] = part.hyperlink
                    part.hyperlink = AnyUrl(reference)
        return parts

    @override
    def _handle_heading(self, tag: "Tag", doc: DoclingDocument) -> list[RefItem]:
        if not any(
            node.get("data-docling-md-formula") in self._formula_refs
            for node in tag.find_all("code", attrs={"data-docling-md-formula": True})
        ):
            return super()._handle_heading(tag, doc)
        # The general HTML heading path flattens inline content. Let it create
        # the heading/section, then walk the original rich content under it.
        plain_tag = copy(tag)
        plain_tag.clear()
        plain_tag.append(tag.get_text())
        refs = super()._handle_heading(plain_tag, doc)
        # The base handler creates a title for h1 and a section header otherwise.
        heading = cast(TitleItem | SectionHeaderItem, refs[0].resolve(doc))
        heading.text = heading.orig = ""
        heading.formatting = None
        heading.hyperlink = None
        self._walk(tag, doc)
        # Core's rich heading owns one InlineGroup. Subsequent blocks stay
        # in the containing section rather than becoming heading text.
        self.parents[self.level] = (
            heading.parent.resolve(doc) if heading.parent is not None else None
        )
        return refs

    @override
    def convert(self) -> DoclingDocument:
        doc = super().convert()
        display_refs: set[str] = set()
        for index, item in enumerate(list(doc.texts)):
            reference = self._formula_refs.get(item.text)
            if reference is None:
                continue
            formatting = item.formatting
            hyperlink = self._formula_hyperlinks.get(item.text)
            if isinstance(item, TitleItem | SectionHeaderItem | ListItem):
                # A formula-only heading/list item may have been folded into
                # its owner's text by the HTML backend. Keep that owner.
                item.text = item.orig = ""
                item.hyperlink = None
                item.formatting = None
                parent = doc.add_inline_group(parent=item) if reference.inline else item
                item = doc.add_formula(text="", parent=parent)
                index = len(doc.texts) - 1
            elif reference.inline and item.parent is not None:
                parent = item.parent.resolve(doc)
                if not isinstance(parent, InlineGroup):
                    # HTML can collapse a one-run paragraph. Restore its inline
                    # scope at the same position in the parsed reading order.
                    position = parent.children.index(item.get_ref())
                    group = doc.add_inline_group(parent=parent)
                    parent.children.remove(group.get_ref())
                    parent.children[position] = group.get_ref()
                    group.children.append(item.get_ref())
                    item.parent = group.get_ref()
            doc.texts[index] = reference.formula.model_copy(
                deep=True,
                update={
                    "self_ref": item.self_ref,
                    "parent": item.parent,
                    "children": item.children,
                    "formatting": formatting,
                    "hyperlink": hyperlink,
                },
            )
            if not reference.inline:
                display_refs.add(item.self_ref)
        # The HTML list path folds all runs into one InlineGroup, including
        # <pre> placeholders. Split that group around each display formula.
        empty_groups: list[NodeItem] = []
        for group in list(doc.groups):
            if (
                not isinstance(group, InlineGroup)
                or group.parent is None
                or not any(ref.cref in display_refs for ref in group.children)
            ):
                continue
            owner = group.parent.resolve(doc)
            position = owner.children.index(group.get_ref())
            replacement: list[RefItem] = []
            inline_group = None
            for ref in group.children:
                child = ref.resolve(doc)
                if ref.cref in display_refs:
                    child.parent = owner.get_ref()
                    replacement.append(ref)
                    inline_group = None
                else:
                    if inline_group is None:
                        inline_group = doc.add_inline_group(
                            parent=owner, content_layer=group.content_layer
                        )
                        owner.children.remove(inline_group.get_ref())
                        replacement.append(inline_group.get_ref())
                    inline_group.children.append(ref)
                    child.parent = inline_group.get_ref()
            owner.children[position:position] = replacement
            group.children = []
            empty_groups.append(group)
        doc.delete_items(node_items=empty_groups)
        if self._line_break_ref is not None:
            for text in doc.texts:
                text.text = text.text.replace(self._line_break_ref, "\n")
                text.orig = text.orig.replace(self._line_break_ref, "\n")

        def restore_formula(match: re.Match[str]) -> str:
            key = match.group()
            reference = self._formula_refs.get(key)
            return reference.formula.orig if reference is not None else key

        for table in doc.tables:
            for cell in table.data.table_cells:
                if self._formula_refs:
                    cell.text = re.sub(
                        r"urn:docling:md-formula:[^:\s]+:#/texts/[0-9]+:",
                        restore_formula,
                        cell.text,
                    )
                if self._line_break_ref is not None:
                    cell.text = cell.text.replace(self._line_break_ref, "\n")
        return doc

    @override
    def _create_image_ref(self, src_url: str) -> ImageRef | None:
        if src_url in self._picture_refs:
            return self._picture_refs[src_url]
        # Images in the original HTML retain the normal loader and its guards.
        return super()._create_image_ref(src_url)


def serialize_markdown_for_html(
    doc: DoclingDocument, *, source_hash: str
) -> MarkdownHTMLPayload:
    # Include the source hash so original HTML cannot collide with a reference
    # merely by using the same picture index. The namespace is deterministic.
    prefix = f"data:application/x-docling-md-picture,{source_hash}/"
    picture_refs = {
        prefix + picture.self_ref: picture.image for picture in doc.pictures
    }
    text_serializer = _MarkdownTextSerializer(
        reference_prefix=f"urn:docling:md-formula:{source_hash}:",
        line_break_ref=(
            f"urn:docling:md-break:{source_hash}:"
            if any(isinstance(item, FormulaItem) for item in doc.texts)
            else None
        ),
    )
    serializer = HTMLDocSerializer(
        doc=doc,
        params=HTMLParams(
            labels=DOCUMENT_TOKENS_EXPORT_LABELS,
            layers=DEFAULT_CONTENT_LAYERS,
        ),
        picture_serializer=_MarkdownPictureSerializer(prefix),
        text_serializer=text_serializer,
        inline_serializer=_MarkdownInlineSerializer(),
    )
    return MarkdownHTMLPayload(
        serializer.serialize().text,
        picture_refs,
        text_serializer.formula_refs,
        text_serializer.line_break_ref,
    )
