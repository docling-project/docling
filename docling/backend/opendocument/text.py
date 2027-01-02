# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Text extraction, inline style resolution, and rich text helpers for ODF."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from docling_core.types.doc import (
    ContentLayer,
    DocItemLabel,
    DoclingDocument,
    Formatting,
    NodeItem,
    Script,
)
from pydantic import AnyUrl

from docling.backend.opendocument.common import (
    Element,
    Header,
    ListItem,
    OdfDocument,
    OdfList,
    Paragraph,
    _odf_hyperlink_from_href,
    _OdfComments,
    _OdfTextRun,
)
from docling.utils._inline_runs import trim_run_edges


def _clean_odf_text_lines(text: str) -> list[str]:
    return [line for line in (line.strip() for line in text.splitlines()) if line]


def _odf_text_without_notes(element: Any) -> str:
    """Return the recursive text of an element without its footnotes and endnotes.

    odfdo reads a ``text:note`` as its citation and body. The body is added as
    its own footnote item (see ``_OdfBaseBackend._add_footnotes``), and the text
    runs of a paragraph skip the note, so it is left out here too.
    """
    if element.get_element("descendant::text:note") is None:
        return element.text_recursive
    clone = element.clone
    for note in clone.get_elements("descendant::text:note"):
        Element.delete(note)
    return clone.text_recursive


def _formatting_or_none(formatting: Formatting) -> Formatting | None:
    return None if formatting == Formatting() else formatting


def _copy_formatting(formatting: Formatting | None) -> Formatting:
    if formatting is None:
        return Formatting()
    return formatting.model_copy()


def _is_bold_weight(value: str) -> bool:
    if value == "bold":
        return True
    if value in {"normal", ""}:
        return False
    try:
        return int(value) >= 600
    except ValueError:
        return False


def _formatting_from_odf_text_style(
    odf_obj: OdfDocument | None,
    style_name: str | None,
    base_formatting: Formatting | None = None,
) -> Formatting | None:
    formatting = _copy_formatting(base_formatting)
    if odf_obj is None or style_name is None:
        return _formatting_or_none(formatting)

    style = odf_obj.get_style("text", style_name)
    if style is None:
        return _formatting_or_none(formatting)

    props = style.get_properties() or {}
    font_weight = next(
        (
            props[name]
            for name in (
                "fo:font-weight",
                "style:font-weight-asian",
                "style:font-weight-complex",
            )
            if name in props
        ),
        None,
    )
    if font_weight is not None:
        formatting.bold = _is_bold_weight(font_weight)

    font_style = next(
        (
            props[name]
            for name in (
                "fo:font-style",
                "style:font-style-asian",
                "style:font-style-complex",
            )
            if name in props
        ),
        None,
    )
    if font_style is not None:
        formatting.italic = font_style in {"italic", "oblique"}

    underline_style = props.get("style:text-underline-style")
    if underline_style is not None:
        formatting.underline = underline_style != "none"

    line_through = props.get("style:text-line-through-style") or props.get(
        "style:text-line-through-type"
    )
    if line_through is not None:
        formatting.strikethrough = line_through != "none"

    text_position = props.get("style:text-position")
    if text_position is not None:
        if text_position.startswith("super"):
            formatting.script = Script.SUPER
        elif text_position.startswith("sub"):
            formatting.script = Script.SUB
        else:
            formatting.script = Script.BASELINE

    return _formatting_or_none(formatting)


# The style family of the text:style-name of the elements that can hide text.
_ODF_TEXT_STYLE_FAMILIES = {
    "text:p": "paragraph",
    "text:h": "paragraph",
    "text:span": "text",
    "text:a": "text",
}


def _odf_hides_text(odf_obj: OdfDocument, element: Any) -> bool:
    """Return True if the style of ``element`` hides its text.

    Writer saves the Hidden font effect as ``text:display="none"`` in the text
    properties of a paragraph or character style. The first style in the
    parent chain that sets it decides.
    """
    family = _ODF_TEXT_STYLE_FAMILIES.get(element.tag)
    style_name = element.attributes.get("text:style-name")
    seen: set[str] = set()
    while family is not None and style_name and style_name not in seen:
        seen.add(style_name)
        style = odf_obj.get_style(family, style_name)
        if style is None:
            break
        properties = style.get_element("style:text-properties")
        display = (
            None if properties is None else properties.get_attribute("text:display")
        )
        if display is not None:
            return display == "none"
        style_name = style.attributes.get("style:parent-style-name")
    return False


def _odf_text_runs(
    element: Any,
    odf_obj: OdfDocument | None,
    inherited_formatting: Formatting | None = None,
    inherited_hyperlink: AnyUrl | Path | None = None,
) -> list[_OdfTextRun]:
    style_name = element.attributes.get("text:style-name")
    formatting = _formatting_from_odf_text_style(
        odf_obj, style_name, inherited_formatting
    )
    tag = element.tag
    hyperlink = (
        _odf_hyperlink_from_href(element.attributes.get("xlink:href"))
        if tag == "text:a"
        else inherited_hyperlink
    )
    if tag == "text:line-break":
        return [
            _OdfTextRun(
                text=element.text or "\n", formatting=formatting, hyperlink=hyperlink
            )
        ]
    if tag == "text:tab":
        return [_OdfTextRun(text="\t", formatting=formatting, hyperlink=hyperlink)]
    if tag == "text:note":
        # A footnote/endnote's citation marker and body live inside this element,
        # but neither belongs in the citing sentence's own text: the body can be
        # arbitrarily long, and splicing it in here would corrupt the reading
        # order instead of just losing content. The body is recovered separately
        # as its own furniture item; see _OdfBaseBackend._add_footnotes.
        return []

    runs: list[_OdfTextRun] = []
    children = element.children
    text = element.text
    if text:
        runs.append(_OdfTextRun(text=text, formatting=formatting, hyperlink=hyperlink))

    for child in children:
        runs.extend(_odf_text_runs(child, odf_obj, formatting, hyperlink))
        if child.tail:
            runs.append(
                _OdfTextRun(text=child.tail, formatting=formatting, hyperlink=hyperlink)
            )

    if not runs and not children:
        inner_text = element.inner_text
        if inner_text:
            runs.append(
                _OdfTextRun(text=inner_text, formatting=formatting, hyperlink=hyperlink)
            )

    return runs


def _normalize_odf_text_runs(runs: list[_OdfTextRun]) -> list[_OdfTextRun]:
    merged_runs: list[_OdfTextRun] = []
    for run in runs:
        if run.text == "":
            continue
        if (
            merged_runs
            and merged_runs[-1].formatting == run.formatting
            and merged_runs[-1].hyperlink == run.hyperlink
        ):
            merged_runs[-1].text += run.text
            continue

        # A hyperlink boundary is not special under the whitespace contract: the
        # boundary space stays in whichever plain run owns it, and the serializer
        # places it outside the link markup. No stripping here.
        merged_runs.append(
            _OdfTextRun(
                text=run.text, formatting=run.formatting, hyperlink=run.hyperlink
            )
        )

    return trim_run_edges(
        merged_runs,
        get_text=lambda run: run.text,
        with_text=lambda run, text: _OdfTextRun(text, run.formatting, run.hyperlink),
    )


def _odf_text_from_runs(runs: list[_OdfTextRun]) -> str:
    runs = _normalize_odf_text_runs(runs)
    return "".join(run.text for run in runs).strip()


def _add_odf_text_runs(
    doc: DoclingDocument,
    runs: list[_OdfTextRun],
    *,
    label: DocItemLabel,
    parent: NodeItem | None,
    content_layer: ContentLayer | None,
) -> NodeItem | None:
    runs = _normalize_odf_text_runs(runs)
    if not runs:
        return None
    if len(runs) == 1:
        return doc.add_text(
            label=label,
            parent=parent,
            text=runs[0].text,
            content_layer=content_layer,
            formatting=runs[0].formatting,
            hyperlink=runs[0].hyperlink,
        )

    inline_group = doc.add_inline_group(parent=parent, content_layer=content_layer)
    for run in runs:
        doc.add_text(
            label=label,
            parent=inline_group,
            text=run.text,
            content_layer=content_layer,
            formatting=run.formatting,
            hyperlink=run.hyperlink,
        )
    return inline_group


def _add_odf_rich_block(
    doc: DoclingDocument,
    runs: list[_OdfTextRun],
    *,
    add_block: Callable[..., NodeItem],
    parent: NodeItem | None,
    content_layer: ContentLayer | None,
) -> NodeItem | None:
    """Add a heading/title-like block from text runs.

    A single run becomes the block directly. Multiple runs (e.g. a heading
    with a hyperlink or mixed formatting in the middle) become one empty
    block wrapping an InlineGroup of TEXT runs, so the block stays a single
    semantic item instead of fragmenting into several headings/titles.
    """
    runs = _normalize_odf_text_runs(runs)
    if not runs:
        return None
    if len(runs) == 1:
        return add_block(
            text=runs[0].text,
            parent=parent,
            content_layer=content_layer,
            formatting=runs[0].formatting,
            hyperlink=runs[0].hyperlink,
        )

    block = add_block(text="", parent=parent, content_layer=content_layer)
    inline_group = doc.add_inline_group(parent=block, content_layer=content_layer)
    for run in runs:
        doc.add_text(
            label=DocItemLabel.TEXT,
            parent=inline_group,
            text=run.text,
            content_layer=content_layer,
            formatting=run.formatting,
            hyperlink=run.hyperlink,
        )
    return block


def _add_odf_heading(
    doc: DoclingDocument,
    element: Header,
    *,
    parent: NodeItem | None,
    content_layer: ContentLayer | None,
    odf_obj: OdfDocument | None,
    comments: _OdfComments | None = None,
) -> None:
    level = max(1, element.get_attribute_integer("text:outline-level") or 1)
    if odf_obj is not None and _odf_hides_text(odf_obj, element):
        content_layer = ContentLayer.INVISIBLE
    runs = _odf_text_runs(element, odf_obj)
    item = _add_odf_rich_block(
        doc,
        runs,
        add_block=lambda **kwargs: doc.add_heading(level=level, **kwargs),
        parent=parent,
        content_layer=content_layer,
    )
    if comments is not None:
        comments.attach(doc, item, [element])


def _odf_paragraph_style_names(
    odf_obj: OdfDocument | None, element: Paragraph
) -> set[str]:
    style_names: set[str] = set()
    style_name = element.attributes.get("text:style-name")
    if style_name is not None:
        style_names.add(style_name)

    if odf_obj is None or style_name is None:
        return style_names

    style = odf_obj.get_style("paragraph", style_name)
    if style is None:
        return style_names

    parent_style_name = style.attributes.get("style:parent-style-name")
    if parent_style_name is not None:
        style_names.add(parent_style_name)
    display_name = style.attributes.get("style:display-name")
    if display_name is not None:
        style_names.add(display_name)
    return style_names


def _odf_element_text_lines(element: Any) -> list[str]:
    if isinstance(element, OdfList):
        lines: list[str] = []
        for child in element.children:
            if isinstance(child, ListItem):
                lines.extend(_odf_element_text_lines(child))
        return lines

    if isinstance(element, ListItem):
        lines: list[str] = []
        for child in element.children:
            lines.extend(_odf_element_text_lines(child))
        if lines:
            return lines
        return _clean_odf_text_lines(_odf_text_without_notes(element))

    if isinstance(element, (Header, Paragraph)):
        return _clean_odf_text_lines(_odf_text_without_notes(element))

    child_lines: list[str] = []
    for child in getattr(element, "children", []):
        child_lines.extend(_odf_element_text_lines(child))
    if child_lines:
        return child_lines

    return _clean_odf_text_lines(_odf_text_without_notes(element))
