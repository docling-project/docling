# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Recursive ODF block walking, tables, and embedded charts."""

from __future__ import annotations

import logging
from typing import Any

from docling_core.types.doc import (
    ContentLayer,
    DocItemLabel,
    DoclingDocument,
    GroupLabel,
    NodeItem,
    PictureClassificationLabel,
    PictureClassificationMetaField,
    PictureClassificationPrediction,
    PictureMeta,
    ProvenanceItem,
    RichTableCell,
    TableCell,
    TableData,
    TableItem,
    TabularChartMetaField,
)

from docling.backend.opendocument.common import (
    Element,
    Frame,
    Header,
    OdfDocument,
    OdfList,
    OdfTable,
    Paragraph,
    Section,
    _odf_span,
    _OdfComments,
    _OdfListState,
    _OdfTextRun,
)
from docling.backend.opendocument.lists import (
    _add_odf_list,
    _odf_list_has_renderable_content,
)
from docling.backend.opendocument.media import (
    _add_odf_images,
    _odf_text_is_generated_image_references,
    _strip_odf_image_reference_text,
)
from docling.backend.opendocument.text import (
    _add_odf_heading,
    _add_odf_rich_block,
    _add_odf_text_runs,
    _clean_odf_text_lines,
    _odf_element_text_lines,
    _odf_hides_text,
    _odf_paragraph_style_names,
    _odf_text_from_runs,
    _odf_text_runs,
    _odf_text_without_notes,
)
from docling.backend.utils.image_resource_loader import ImageResourceLoader

_log = logging.getLogger(__name__)

_ODF_CHART_CLASS_TO_PICTURE_CLASSIFICATION = {
    "chart:bar": PictureClassificationLabel.BAR_CHART,
    "chart:line": PictureClassificationLabel.LINE_CHART,
    "chart:circle": PictureClassificationLabel.PIE_CHART,
    "chart:pie": PictureClassificationLabel.PIE_CHART,
    "chart:scatter": PictureClassificationLabel.SCATTER_PLOT,
}


def _find_true_data_bounds(table: OdfTable) -> tuple[int, int, int, int]:
    """Find the true data boundaries (min/max rows and columns) in an ODS table.

    This function scans all cells to find the smallest rectangular region that contains
    all non-empty cells or merged cell ranges, similar to the Excel backend approach.

    Args:
        table: The ODF table to analyze.

    Returns:
        A tuple (min_row, max_row, min_col, max_col) representing the 0-based indices
        of the data region. If the table is empty, returns (0, 0, 0, 0).
    """
    min_row, min_col = None, None
    max_row, max_col = 0, 0
    # Extent of the rows and cells actually present in the table, used to keep
    # merged ranges from reaching past the table.
    last_row, last_col = 0, 0
    span_max_row, span_max_col = 0, 0

    # Scan all rows and cells to find non-empty cells
    for row_idx, row in enumerate(table.traverse()):
        last_row = row_idx
        for col_idx, cell in enumerate(row.traverse()):
            last_col = max(last_col, col_idx)
            # Check if cell has content (value or is part of a span)
            if _odf_cell_has_content(cell) or cell.tag == "table:covered-table-cell":
                if min_row is None:
                    min_row = row_idx
                if min_col is None or col_idx < min_col:
                    min_col = col_idx
                max_row = max(max_row, row_idx)
                max_col = max(max_col, col_idx)

            # Also check for cells with spans (they define data regions)
            if cell.tag != "table:covered-table-cell":
                attrs = cell.attributes
                row_span = _odf_span(attrs, "table:number-rows-spanned")
                col_span = _odf_span(attrs, "table:number-columns-spanned")
                if row_span > 1 or col_span > 1:
                    if min_row is None:
                        min_row = row_idx
                    if min_col is None or col_idx < min_col:
                        min_col = col_idx
                    span_max_row = max(span_max_row, row_idx + row_span - 1)
                    span_max_col = max(span_max_col, col_idx + col_span - 1)

    # If no data found, return empty bounds
    if min_row is None or min_col is None:
        return (0, 0, 0, 0)

    max_row = max(max_row, min(span_max_row, last_row))
    max_col = max(max_col, min(span_max_col, last_col))
    return (min_row, max_row, min_col, max_col)


def _add_odf_paragraph(
    doc: DoclingDocument,
    element: Paragraph,
    *,
    parent: NodeItem | None,
    content_layer: ContentLayer | None,
    odf_obj: OdfDocument | None,
    image_loader: ImageResourceLoader | None = None,
    comments: _OdfComments | None = None,
) -> None:
    if odf_obj is not None and _odf_hides_text(odf_obj, element):
        # Writer does not show it: keep it, like a hidden section, but out of
        # the default exports.
        content_layer = ContentLayer.INVISIBLE
    chart_count = _add_odf_charts(doc, element, parent, content_layer, odf_obj)
    images = element.get_images()
    image_count = _add_odf_images(
        doc,
        images,
        parent,
        content_layer,
        odf_obj,
        image_loader=image_loader,
        skip_object_replacements=chart_count > 0,
    )
    runs = _odf_text_runs(element, odf_obj)
    text = _odf_text_from_runs(runs)
    if images:
        stripped_text = _strip_odf_image_reference_text(text, images).strip()
        if stripped_text != text:
            runs = [_OdfTextRun(text=stripped_text)] if stripped_text else []
            text = stripped_text
    if image_count > 0 and _odf_text_is_generated_image_references(text, images):
        return
    if chart_count > 0 and ("ObjectReplacements" in text or not text):
        return

    style_names = _odf_paragraph_style_names(odf_obj, element)
    if "Title" in style_names:
        item = _add_odf_rich_block(
            doc,
            runs,
            add_block=lambda **kwargs: doc.add_text(label=DocItemLabel.TITLE, **kwargs),
            parent=parent,
            content_layer=content_layer,
        )
    elif "Subtitle" in style_names:
        item = _add_odf_rich_block(
            doc,
            runs,
            add_block=lambda **kwargs: doc.add_heading(level=1, **kwargs),
            parent=parent,
            content_layer=content_layer,
        )
    else:
        item = _add_odf_text_runs(
            doc,
            runs,
            label=DocItemLabel.TEXT,
            parent=parent,
            content_layer=content_layer,
        )
    if comments is not None:
        comments.attach(doc, item, [element])


def _odf_table_has_content(table: OdfTable) -> bool:
    for row in table.traverse():
        for cell in row.traverse():
            if cell.tag == "table:covered-table-cell":
                return True
            if _odf_cell_has_content(cell):
                return True
    return False


def _odf_cell_has_rich_content(cell: Any) -> bool:
    if _odf_cell_has_images(cell):
        return True

    non_empty_paragraphs = 0
    for child in cell.children:
        if isinstance(child, OdfList):
            if _odf_list_has_renderable_content(child):
                return True
        elif isinstance(child, Header):
            if _clean_odf_text_lines(_odf_text_without_notes(child)):
                return True
        elif isinstance(child, Paragraph):
            if _clean_odf_text_lines(_odf_text_without_notes(child)):
                non_empty_paragraphs += 1
            if child.get_images():
                return True
        elif isinstance(child, OdfTable):
            if _odf_table_has_content(child):
                return True

    return non_empty_paragraphs > 1 or (cell.value is None and non_empty_paragraphs > 0)


def _odf_cell_child_text(cell: Any) -> str:
    lines: list[str] = []
    for child in cell.children:
        lines.extend(_odf_element_text_lines(child))
    return "\n".join(lines)


def _odf_cell_text(cell: Any) -> str:
    child_text = _odf_cell_child_text(cell)
    if _odf_cell_has_rich_content(cell):
        return _strip_odf_image_reference_text(child_text, cell.get_images())

    # The text:p content is the text the application displays (a rounded
    # number, a percentage, a currency or date format). The typed value is
    # only a fallback for a cell that stores no text.
    if child_text:
        return child_text
    if cell.value is not None:
        return str(cell.value)
    if cell.children:
        return ""

    return "\n".join(_clean_odf_text_lines(cell.text_recursive))


def _odf_cell_has_images(cell: Any) -> bool:
    return len(cell.get_images()) > 0


def _odf_cell_has_content(cell: Any) -> bool:
    return _odf_cell_text(cell) != "" or _odf_cell_has_images(cell)


def _odf_cell_has_styled_run(cell: Any, odf_obj: OdfDocument | None) -> bool:
    return any(
        run.formatting is not None or run.hyperlink is not None
        for child in cell.children
        if isinstance(child, Paragraph)
        for run in _odf_text_runs(child, odf_obj)
    )


def _odf_cell_is_rich(cell: Any, odf_obj: OdfDocument | None) -> bool:
    return _odf_cell_has_rich_content(cell) or _odf_cell_has_styled_run(cell, odf_obj)


def _add_odf_child(
    doc: DoclingDocument,
    element: Any,
    *,
    parent: NodeItem | None,
    content_layer: ContentLayer | None,
    odf_obj: OdfDocument | None,
    image_loader: ImageResourceLoader | None = None,
    comments: _OdfComments | None = None,
) -> _OdfListState | None:
    if isinstance(element, Header):
        _add_odf_heading(
            doc,
            element,
            parent=parent,
            content_layer=content_layer,
            odf_obj=odf_obj,
            comments=comments,
        )
    elif isinstance(element, Paragraph) and not isinstance(element, Header):
        _add_odf_paragraph(
            doc,
            element,
            parent=parent,
            content_layer=content_layer,
            odf_obj=odf_obj,
            image_loader=image_loader,
            comments=comments,
        )
    elif isinstance(element, OdfList):
        return _add_odf_list(
            doc,
            element,
            parent=parent,
            content_layer=content_layer,
            odf_obj=odf_obj,
            enumerated=False,
            flatten_nested_text=False,
            comments=comments,
        )
    elif isinstance(element, OdfTable):
        _add_table_from_odf(
            doc,
            element,
            parent=parent,
            content_layer=content_layer,
            odf_obj=odf_obj,
            image_loader=image_loader,
            comments=comments,
        )
    elif isinstance(element, Section):
        # Writer saves a section hidden with Format > Sections > Hide as
        # text:display="none", so its content is not shown or printed.
        if element.get_attribute("text:display") == "none":
            content_layer = ContentLayer.INVISIBLE
        _add_odf_children(
            doc,
            element.children,
            parent=parent,
            content_layer=content_layer,
            odf_obj=odf_obj,
            image_loader=image_loader,
            comments=comments,
        )
    elif isinstance(element, Frame):
        chart_count = _add_odf_charts(doc, element, parent, content_layer, odf_obj)
        _add_odf_images(
            doc,
            element.get_images(),
            parent,
            content_layer,
            odf_obj,
            image_loader=image_loader,
            skip_object_replacements=chart_count > 0,
        )
    else:
        get_images = getattr(element, "get_images", None)
        if callable(get_images):
            _add_odf_images(
                doc,
                get_images(),
                parent,
                content_layer,
                odf_obj,
                image_loader=image_loader,
            )
        else:
            _log.debug(
                "Ignoring ODF element with tag: %s", getattr(element, "tag", None)
            )
    return None


def _add_odf_children(
    doc: DoclingDocument,
    elements: list[Any],
    *,
    parent: NodeItem | None,
    content_layer: ContentLayer | None,
    odf_obj: OdfDocument | None,
    image_loader: ImageResourceLoader | None = None,
    comments: _OdfComments | None = None,
) -> None:
    previous_list_state: _OdfListState | None = None
    for element in elements:
        if isinstance(element, OdfList):
            previous_list_state = _add_odf_list(
                doc,
                element,
                parent=parent,
                content_layer=content_layer,
                odf_obj=odf_obj,
                enumerated=False,
                continued_state=previous_list_state,
                flatten_nested_text=False,
                comments=comments,
            )
        else:
            previous_list_state = None
            _add_odf_child(
                doc,
                element,
                parent=parent,
                content_layer=content_layer,
                odf_obj=odf_obj,
                image_loader=image_loader,
                comments=comments,
            )


def _embedded_odf_content_path(href: str) -> str:
    return f"{href.removeprefix('./').rstrip('/')}/content.xml"


def _odf_chart_classification(chart_content: Any) -> PictureClassificationLabel:
    for chart in chart_content.get_elements("descendant::chart:chart"):
        chart_class = chart.attributes.get("chart:class")
        if chart_class in _ODF_CHART_CLASS_TO_PICTURE_CLASSIFICATION:
            return _ODF_CHART_CLASS_TO_PICTURE_CLASSIFICATION[chart_class]

    for series in chart_content.get_elements("descendant::chart:series"):
        chart_class = series.attributes.get("chart:class")
        if chart_class in _ODF_CHART_CLASS_TO_PICTURE_CLASSIFICATION:
            return _ODF_CHART_CLASS_TO_PICTURE_CLASSIFICATION[chart_class]

    return PictureClassificationLabel.OTHER_CHART


def _odf_chart_title(chart_content: Any) -> str | None:
    """Read the chart object's own title, the way the PowerPoint backend emits one."""
    for title in chart_content.get_elements("descendant::chart:title"):
        text = title.text_content.strip()
        if text:
            return text
    return None


def _chart_data_from_frame(
    frame: Frame, odf_obj: OdfDocument | None
) -> tuple[TableData, PictureClassificationLabel, str | None] | None:
    if odf_obj is None:
        return None

    object_href: str | None = None
    for child in frame.children:
        if getattr(child, "tag", None) == "draw:object":
            object_href = child.attributes.get("xlink:href")
            break
    if object_href is None:
        return None

    try:
        chart_content = odf_obj.get_part(_embedded_odf_content_path(object_href))
        # odfdo resolves XML parts lazily, so a reference to a part that is missing
        # from the package only fails once the part is actually read.
        chart_classification = _odf_chart_classification(chart_content)
        chart_tables = chart_content.get_elements("descendant::table:table")
        chart_title = _odf_chart_title(chart_content)
    except Exception as e:
        _log.warning(
            "Could not read embedded OpenDocument object %s: %s", object_href, e
        )
        return None
    for table in chart_tables:
        if isinstance(table, OdfTable) and table.name == "local-table":
            table_data = _table_data_from_odf(table)
            if table_data is not None:
                return table_data, chart_classification, chart_title
    return None


def _add_odf_charts(
    doc: DoclingDocument,
    element: Any,
    parent: NodeItem | None,
    content_layer: ContentLayer | None,
    odf_obj: OdfDocument | None,
) -> int:
    chart_count = 0
    frames = [element] if isinstance(element, Frame) else []
    get_frames = getattr(element, "get_frames", None)
    if callable(get_frames):
        frames.extend(get_frames())
    else:
        frames.extend(
            child
            for child in getattr(element, "children", [])
            if isinstance(child, Frame)
        )
    for frame in frames:
        chart_result = _chart_data_from_frame(frame, odf_obj)
        if chart_result is None:
            continue
        chart_data, chart_classification, chart_title = chart_result
        # A chart's title is the caption of its picture, next to the data in the
        # meta, the shape the PowerPoint/Word/Excel/iWork backends give a chart.
        # A chart showing no title gets no caption; nothing is invented.
        caption = (
            doc.add_text(
                label=DocItemLabel.CAPTION,
                text=chart_title,
                parent=parent,
                content_layer=content_layer,
            )
            if chart_title
            else None
        )
        chart = doc.add_picture(
            parent=parent, content_layer=content_layer, caption=caption
        )
        chart.label = DocItemLabel.PICTURE
        chart.meta = PictureMeta(
            classification=PictureClassificationMetaField(
                predictions=[
                    PictureClassificationPrediction(class_name=chart_classification)
                ]
            ),
            tabular_chart=TabularChartMetaField(
                chart_data=chart_data, title=chart_title
            ),
        )
        chart_count += 1
    return chart_count


def _add_rich_cell_children(
    doc: DoclingDocument,
    cell: Any,
    parent: NodeItem,
    content_layer: ContentLayer | None,
    odf_obj: OdfDocument | None,
    image_loader: ImageResourceLoader | None = None,
    comments: _OdfComments | None = None,
) -> None:
    for child in cell.children:
        _add_odf_child(
            doc,
            child,
            parent=parent,
            content_layer=content_layer,
            odf_obj=odf_obj,
            image_loader=image_loader,
            comments=comments,
        )


def _add_table_from_odf(
    doc: DoclingDocument,
    table: OdfTable,
    parent: NodeItem | None,
    *,
    min_row: int | None = None,
    max_row: int | None = None,
    min_col: int | None = None,
    max_col: int | None = None,
    prov: ProvenanceItem | None = None,
    content_layer: ContentLayer | None = None,
    odf_obj: OdfDocument | None = None,
    image_loader: ImageResourceLoader | None = None,
    comments: _OdfComments | None = None,
) -> TableItem | None:
    if min_row is None or max_row is None or min_col is None or max_col is None:
        min_row, max_row, min_col, max_col = _find_true_data_bounds(table)

    height = max_row - min_row + 1
    width = max_col - min_col + 1
    if width == 0 or height == 0:
        return None

    data = TableData(num_rows=height, num_cols=width, table_cells=[])
    table_item = doc.add_table(
        parent=parent,
        data=data,
        prov=prov,
        content_layer=content_layer,
    )

    for row_idx, row in enumerate(table.traverse()):
        if row_idx < min_row or row_idx > max_row:
            continue

        for col_idx, cell in enumerate(row.traverse()):
            if col_idx < min_col or col_idx > max_col:
                continue

            if cell.tag == "table:covered-table-cell":
                continue

            attrs = cell.attributes
            # Keep merged ranges within the table region.
            row_span = min(
                _odf_span(attrs, "table:number-rows-spanned"), max_row - row_idx + 1
            )
            col_span = min(
                _odf_span(attrs, "table:number-columns-spanned"), max_col - col_idx + 1
            )
            adjusted_row = row_idx - min_row
            adjusted_col = col_idx - min_col
            text = _odf_cell_text(cell)
            cell_kwargs = {
                "text": text,
                "row_span": row_span,
                "col_span": col_span,
                "start_row_offset_idx": adjusted_row,
                "end_row_offset_idx": adjusted_row + row_span,
                "start_col_offset_idx": adjusted_col,
                "end_col_offset_idx": adjusted_col + col_span,
                "column_header": adjusted_row == 0,
                "row_header": False,
            }

            if _odf_cell_is_rich(cell, odf_obj):
                group = doc.add_group(
                    label=GroupLabel.UNSPECIFIED,
                    name=f"rich_cell_group_{len(doc.tables) - 1}_{adjusted_col}_{adjusted_row}",
                    parent=table_item,
                    content_layer=content_layer,
                )
                _add_rich_cell_children(
                    doc,
                    cell,
                    parent=group,
                    content_layer=content_layer,
                    odf_obj=odf_obj,
                    image_loader=image_loader,
                    comments=comments,
                )
                table_cell = RichTableCell(**cell_kwargs, ref=group.get_ref())
            else:
                table_cell = TableCell(**cell_kwargs)
                if comments is not None:
                    comments.attach(
                        doc, table_item, cell.get_elements("text:p | text:h")
                    )

            doc.add_table_cell(table_item=table_item, cell=table_cell)

    return table_item


def _table_region_has_rich_cell(
    table: OdfTable,
    min_row: int,
    max_row: int,
    min_col: int,
    max_col: int,
    odf_obj: OdfDocument | None,
) -> bool:
    for row_idx, row in enumerate(table.traverse()):
        if row_idx < min_row or row_idx > max_row:
            continue
        for col_idx, cell in enumerate(row.traverse()):
            if col_idx < min_col or col_idx > max_col:
                continue
            if cell.tag != "table:covered-table-cell" and _odf_cell_is_rich(
                cell, odf_obj
            ):
                return True
    return False


def _table_data_from_odf(
    table: OdfTable,
    min_row: int | None = None,
    max_row: int | None = None,
    min_col: int | None = None,
    max_col: int | None = None,
) -> TableData | None:
    """Convert an ODF table to a :class:`TableData` object.

    This function finds the true data boundaries and only processes cells within
    that region, avoiding the inclusion of large numbers of empty cells that may
    exist beyond the actual data.

    Args:
        table: The ODF table to convert.
        min_row: Optional minimum row index (0-based). If None, will be computed.
        max_row: Optional maximum row index (0-based). If None, will be computed.
        min_col: Optional minimum column index (0-based). If None, will be computed.
        max_col: Optional maximum column index (0-based). If None, will be computed.

    Returns ``None`` when the table has no rows or columns.
    """
    # Find the actual data boundaries if not provided
    if min_row is None or max_row is None or min_col is None or max_col is None:
        min_row, max_row, min_col, max_col = _find_true_data_bounds(table)

    # Calculate the dimensions of the actual data region
    height = max_row - min_row + 1
    width = max_col - min_col + 1

    if width == 0 or height == 0:
        return None

    cells: list[TableCell] = []

    # Only process rows and columns within the data bounds
    for row_idx, row in enumerate(table.traverse()):
        if row_idx < min_row or row_idx > max_row:
            continue

        for col_idx, cell in enumerate(row.traverse()):
            if col_idx < min_col or col_idx > max_col:
                continue

            if cell.tag == "table:covered-table-cell":
                # Spanned-over cells are skipped; the anchoring cell carries the span.
                continue

            attrs = cell.attributes
            # Keep merged ranges within the table region.
            row_span = min(
                _odf_span(attrs, "table:number-rows-spanned"), max_row - row_idx + 1
            )
            col_span = min(
                _odf_span(attrs, "table:number-columns-spanned"), max_col - col_idx + 1
            )
            text = _odf_cell_text(cell)

            # Adjust cell coordinates to be relative to the data region
            adjusted_row = row_idx - min_row
            adjusted_col = col_idx - min_col

            cells.append(
                TableCell(
                    text=text,
                    row_span=row_span,
                    col_span=col_span,
                    start_row_offset_idx=adjusted_row,
                    end_row_offset_idx=adjusted_row + row_span,
                    start_col_offset_idx=adjusted_col,
                    end_col_offset_idx=adjusted_col + col_span,
                    column_header=adjusted_row == 0,
                    row_header=False,
                )
            )

    return TableData(num_rows=height, num_cols=width, table_cells=cells)
