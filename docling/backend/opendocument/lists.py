# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""List structure, marker formatting, and nested list helpers for ODF."""

from __future__ import annotations

from typing import Any, Final

from docling_core.types.doc import (
    ContentLayer,
    DocItemLabel,
    DoclingDocument,
    GroupLabel,
    NodeItem,
)

from docling.backend.opendocument.common import (
    ListItem,
    OdfDocument,
    OdfList,
    Paragraph,
    _OdfComments,
    _OdfListState,
    _OdfTextRun,
)
from docling.backend.opendocument.text import (
    _add_odf_rich_block,
    _clean_odf_text_lines,
    _normalize_odf_text_runs,
    _odf_text_from_runs,
    _odf_text_runs,
)


def _odf_list_item_content(
    item: ListItem, *, flatten_nested_text: bool = True
) -> tuple[str, list[OdfList]]:
    text_parts: list[str] = []
    nested: list[OdfList] = []
    for child in item.children:
        if isinstance(child, OdfList):
            nested.append(child)
        elif isinstance(child, Paragraph):
            text_parts.extend(_clean_odf_text_lines(child.text_recursive))
    if not text_parts and (flatten_nested_text or not nested):
        text_parts.extend(_clean_odf_text_lines(item.text_recursive))
    return " ".join(text_parts), nested


def _odf_list_item_text_runs(
    item: ListItem,
    odf_obj: OdfDocument | None,
    *,
    flatten_nested_text: bool = True,
) -> list[_OdfTextRun]:
    runs: list[_OdfTextRun] = []
    has_nested = False
    for child in item.children:
        if isinstance(child, OdfList):
            has_nested = True
        elif isinstance(child, Paragraph):
            runs.extend(_odf_text_runs(child, odf_obj))
    if not runs and (flatten_nested_text or not has_nested):
        text = _odf_text_from_runs(_odf_text_runs(item, odf_obj))
        if text:
            runs.append(_OdfTextRun(text=text))
    return _normalize_odf_text_runs(runs)


def _odf_list_starts_with_empty_nested_item(
    odf_list: OdfList, *, flatten_nested_text: bool
) -> bool:
    for child in odf_list.children:
        if not isinstance(child, ListItem):
            continue
        text, nested = _odf_list_item_content(
            child, flatten_nested_text=flatten_nested_text
        )
        return text == "" and any(
            _odf_list_has_renderable_content(
                item, flatten_nested_text=flatten_nested_text
            )
            for item in nested
        )
    return False


def _odf_list_has_direct_item_text(
    odf_list: OdfList, *, flatten_nested_text: bool
) -> bool:
    for child in odf_list.children:
        if not isinstance(child, ListItem):
            continue
        text, _nested = _odf_list_item_content(
            child, flatten_nested_text=flatten_nested_text
        )
        if text:
            return True
    return False


def _odf_list_has_renderable_content(
    odf_list: OdfList, *, flatten_nested_text: bool = True
) -> bool:
    for child in odf_list.children:
        if not isinstance(child, ListItem):
            continue
        text, nested = _odf_list_item_content(
            child, flatten_nested_text=flatten_nested_text
        )
        if text or any(
            _odf_list_has_renderable_content(
                item, flatten_nested_text=flatten_nested_text
            )
            for item in nested
        ):
            return True
    return False


def _odf_list_level_style(
    odf_obj: OdfDocument | None, odf_list: OdfList, level: int
) -> Any | None:
    if odf_obj is None:
        return None

    style_name = odf_list.attributes.get("text:style-name")
    if style_name is None:
        return None

    style = odf_obj.get_style("list", style_name)
    if style is None:
        return None

    return style.get_level_style(level)


def _odf_list_level_is_enumerated(
    odf_obj: OdfDocument | None,
    odf_list: OdfList,
    level: int,
    fallback: bool,
) -> bool:
    level_style = _odf_list_level_style(odf_obj, odf_list, level)
    if level_style is None:
        return fallback
    return level_style.tag == "text:list-level-style-number"


def _odf_list_start_value(
    odf_obj: OdfDocument | None,
    odf_list: OdfList,
    level: int,
) -> int:
    level_style = _odf_list_level_style(odf_obj, odf_list, level)
    if level_style is None:
        return 1

    start_value = level_style.attributes.get("text:start-value")
    if start_value is None:
        return 1

    try:
        return max(1, int(start_value))
    except ValueError:
        return 1


# Larger counters keep the decimal number: letter and Roman markers grow with
# the counter, and `text:start-value` comes from the document. The limit
# matches _MAX_START_OVERRIDE and _MAX_AUTO_NUMBER_START in the MS Office backends.
_MAX_ODF_FORMATTED_COUNTER: Final = 32767


def _odf_letter_counter(value: int, letter_sync: bool) -> str:
    """Convert a positive list counter to lower-case letters."""
    if value <= 0:
        return str(value)
    if letter_sync:
        quotient, remainder = divmod(value - 1, 26)
        return chr(ord("a") + remainder) * (quotient + 1)

    result = ""
    while value > 0:
        value, remainder = divmod(value - 1, 26)
        result = chr(ord("a") + remainder) + result
    return result


def _odf_roman_counter(value: int) -> str:
    """Convert a positive list counter to lower-case Roman numerals."""
    if value <= 0:
        return str(value)

    numerals = (
        (1000, "m"),
        (900, "cm"),
        (500, "d"),
        (400, "cd"),
        (100, "c"),
        (90, "xc"),
        (50, "l"),
        (40, "xl"),
        (10, "x"),
        (9, "ix"),
        (5, "v"),
        (4, "iv"),
        (1, "i"),
    )
    result = ""
    for number, numeral in numerals:
        count, value = divmod(value, number)
        result += numeral * count
    return result


def _odf_list_marker(
    counter: int,
    odf_obj: OdfDocument | None,
    odf_list: OdfList,
    level: int,
) -> str:
    level_style = _odf_list_level_style(odf_obj, odf_list, level)
    prefix = ""
    suffix = "."
    num_format = "1"
    letter_sync = False
    if level_style is not None:
        prefix = level_style.attributes.get("style:num-prefix", "")
        suffix = level_style.attributes.get("style:num-suffix") or (
            "" if prefix else suffix
        )
        # Not fo:num-format: odfdo's set_level_style writes it, but it is not a
        # list-level attribute in ODF and LibreOffice ignores it.
        num_format = level_style.attributes.get("style:num-format", "1")
        letter_sync = level_style.attributes.get("style:num-letter-sync") == "true"

    if counter <= _MAX_ODF_FORMATTED_COUNTER and num_format in {"a", "A"}:
        number = _odf_letter_counter(counter, letter_sync)
        if num_format == "A":
            number = number.upper()
    elif counter <= _MAX_ODF_FORMATTED_COUNTER and num_format in {"i", "I"}:
        number = _odf_roman_counter(counter)
        if num_format == "I":
            number = number.upper()
    else:
        number = str(counter)
    return f"{prefix}{number}{suffix}"


def _add_odf_list(
    doc: DoclingDocument,
    odf_list: OdfList,
    parent: NodeItem,
    content_layer: ContentLayer | None,
    odf_obj: OdfDocument | None,
    enumerated: bool = False,
    level: int = 1,
    continued_state: _OdfListState | None = None,
    flatten_nested_text: bool = True,
    comments: _OdfComments | None = None,
) -> _OdfListState | None:
    if not _odf_list_has_renderable_content(
        odf_list, flatten_nested_text=flatten_nested_text
    ):
        return None

    style_enumerated = _odf_list_level_is_enumerated(
        odf_obj, odf_list, level, fallback=enumerated
    )
    should_continue = (
        continued_state is not None
        and continued_state.last_item is not None
        and _odf_list_starts_with_empty_nested_item(
            odf_list, flatten_nested_text=flatten_nested_text
        )
    )
    if not should_continue and not _odf_list_has_direct_item_text(
        odf_list, flatten_nested_text=flatten_nested_text
    ):
        for child in odf_list.children:
            if not isinstance(child, ListItem):
                continue
            _text, nested = _odf_list_item_content(
                child, flatten_nested_text=flatten_nested_text
            )
            for nested_list in nested:
                _add_odf_list(
                    doc,
                    nested_list,
                    parent=parent,
                    content_layer=content_layer,
                    odf_obj=odf_obj,
                    enumerated=style_enumerated,
                    level=level + 1,
                    flatten_nested_text=flatten_nested_text,
                    comments=comments,
                )
        return None

    if should_continue and continued_state is not None:
        list_group = continued_state.group
        current_enumerated = continued_state.enumerated
        counter = continued_state.counter
        previous_item = continued_state.last_item
    else:
        list_group = doc.add_list_group(
            name="list", parent=parent, content_layer=content_layer
        )
        current_enumerated = style_enumerated
        counter = _odf_list_start_value(odf_obj, odf_list, level) - 1
        previous_item = None

    for child in odf_list.children:
        if not isinstance(child, ListItem):
            continue
        text, nested = _odf_list_item_content(
            child, flatten_nested_text=flatten_nested_text
        )
        nested = [
            item
            for item in nested
            if _odf_list_has_renderable_content(
                item, flatten_nested_text=flatten_nested_text
            )
        ]
        if not text and not nested:
            continue
        if not text:
            nested_parent = previous_item or list_group
            for nested_list in nested:
                _add_odf_list(
                    doc,
                    nested_list,
                    parent=nested_parent,
                    content_layer=content_layer,
                    odf_obj=odf_obj,
                    enumerated=style_enumerated,
                    level=level + 1,
                    flatten_nested_text=flatten_nested_text,
                    comments=comments,
                )
            continue
        counter += 1
        marker = (
            _odf_list_marker(counter, odf_obj, odf_list, level)
            if current_enumerated
            else ""
        )
        runs = _odf_list_item_text_runs(
            child,
            odf_obj,
            flatten_nested_text=flatten_nested_text,
        )
        if len(runs) <= 1:
            item = doc.add_list_item(
                marker=marker,
                enumerated=current_enumerated,
                parent=list_group,
                # Use only the run-derived text: odfdo's own text_recursive
                # renders hyperlinked children as "[text](href)" markdown, an
                # image or a chart as "(href)" and a footnote as its citation
                # and body, which would otherwise leak into the plain item text.
                text=runs[0].text if runs else "",
                content_layer=content_layer,
                formatting=runs[0].formatting if runs else None,
                hyperlink=runs[0].hyperlink if runs else None,
            )
        else:
            item = doc.add_list_item(
                marker=marker,
                enumerated=current_enumerated,
                parent=list_group,
                text="",
                content_layer=content_layer,
            )
            inline_group = doc.add_inline_group(
                parent=item, content_layer=content_layer
            )
            for run in runs:
                doc.add_text(
                    label=DocItemLabel.TEXT,
                    parent=inline_group,
                    text=run.text,
                    content_layer=content_layer,
                    formatting=run.formatting,
                    hyperlink=run.hyperlink,
                )
        if comments is not None:
            comments.attach(doc, item, child.get_elements("text:p | text:h"))
        previous_item = item
        for nested_list in nested:
            _add_odf_list(
                doc,
                nested_list,
                parent=item,
                content_layer=content_layer,
                odf_obj=odf_obj,
                enumerated=style_enumerated,
                level=level + 1,
                flatten_nested_text=flatten_nested_text,
                comments=comments,
            )
    return _OdfListState(
        group=list_group,
        last_item=previous_item,
        enumerated=current_enumerated,
        counter=counter,
    )
