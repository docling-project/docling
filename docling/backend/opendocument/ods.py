# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""OpenDocument Spreadsheet (``.ods``) backend."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import Any, cast

from docling_core.types.doc import (
    BoundingBox,
    ContentLayer,
    CoordOrigin,
    DocItem,
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
    GroupLabel,
    NodeItem,
    PictureItem,
    ProvenanceItem,
    Size,
    TableData,
)
from typing_extensions import override

from docling.backend.abstract_backend import PaginatedDocumentBackend
from docling.backend.opendocument.common import (
    OdfTable,
    _odf_span,
    _OdfBaseBackend,
    _OdfRepeatBudget,
)
from docling.backend.opendocument.content import (
    _add_table_from_odf,
    _find_true_data_bounds,
    _odf_cell_has_content,
    _table_data_from_odf,
    _table_region_has_rich_cell,
)
from docling.backend.opendocument.media import _image_ref_from_odf_image
from docling.datamodel.backend_options import OdsBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument

_log = logging.getLogger(__name__)


class OdsDocumentBackend(_OdfBaseBackend, PaginatedDocumentBackend):
    """Backend for OpenDocument Spreadsheet (``.ods``) files.

    Each sheet becomes a separate page. The backend can detect multiple disconnected
    tables within a sheet and optionally treat singleton cells as text items (e.g., titles).
    """

    _odf_type = "spreadsheet"

    @override
    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: BytesIO | Path,
        options: OdsBackendOptions | None = None,
    ) -> None:
        if options is None:
            options = OdsBackendOptions()
        super().__init__(in_doc, path_or_stream, options)

    @classmethod
    @override
    def supports_pagination(cls) -> bool:
        return True

    @override
    def page_count(self) -> int:
        if not self.is_valid():
            return 0
        sheet_names_filter: list[str] | None = (
            self.options.sheet_names
            if isinstance(self.options, OdsBackendOptions)
            else None
        )
        if sheet_names_filter is None:
            return len(self.odf_obj.body.tables)
        return sum(
            1 for table in self.odf_obj.body.tables if table.name in sheet_names_filter
        )

    @classmethod
    @override
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.ODS}

    @override
    def convert(self) -> DoclingDocument:
        origin = DocumentOrigin(
            filename=self.file.name or "file",
            mimetype="application/vnd.oasis.opendocument.spreadsheet",
            binary_hash=self.document_hash,
        )
        doc = DoclingDocument(name=self.file.stem or "file", origin=origin)
        if not self.is_valid():
            raise RuntimeError(
                f"Cannot convert doc with {self.document_hash} because the backend failed to init."
            )

        sheet_names_filter: list[str] | None = (
            self.options.sheet_names
            if isinstance(self.options, OdsBackendOptions)
            else None
        )

        max_repeated_cells = cast(OdsBackendOptions, self.options).max_repeated_cells
        repeat_budget = _OdfRepeatBudget(max_repeated_cells)
        start_page, end_page = self.page_range
        page_no = 0
        for sheet_idx, table in enumerate(self.odf_obj.body.tables):
            if sheet_names_filter is not None and table.name not in sheet_names_filter:
                _log.debug(f"Skipping sheet {sheet_idx}: {table.name} (filtered out)")
                continue

            # Page numbers are positions within the filtered sheets, as in XLSX.
            page_no += 1
            if not start_page <= page_no <= end_page:
                continue
            _log.info(f"Processing sheet {sheet_idx}: {table.name} as page {page_no}")

            # LibreOffice pads sheets towards its full grid (16,384 columns and
            # 1,048,576 rows) with repeated empty cells and rows that only carry a
            # style. odfdo expands each repetition when it traverses the sheet, so
            # remove the trailing padding first. Cells with content are kept.
            table.rstrip(aggressive=True)
            removed = repeat_budget.fit(table)
            if removed > 0:
                _log.warning(
                    "Sheet %s repeats more cells than the limit of %s repeated "
                    "cells (max_repeated_cells). %s repeated cells were not "
                    "converted.",
                    table.name,
                    max_repeated_cells,
                    removed,
                )
                # Remove the new trailing empty cells and refresh odfdo's caches.
                table.rstrip(aggressive=True)

            # Add page for this sheet
            page = doc.add_page(page_no=page_no, size=Size(width=0, height=0))

            # Determine content layer based on sheet visibility
            content_layer = self._get_sheet_content_layer(table)

            sheet_group = doc.add_group(
                parent=None,
                label=GroupLabel.SECTION,
                name=f"sheet: {table.name}",
                content_layer=content_layer,
            )

            # Convert table data with provenance
            self._convert_sheet_table(doc, table, sheet_group, page_no, content_layer)

            # Extract images from the sheet
            self._find_images_in_sheet(doc, table, sheet_group, page_no, content_layer)

            # Calculate and set page size based on content
            width, height = self._find_page_size(doc, page_no)
            page.size = Size(width=width, height=height)

            _log.debug("Processed ODS sheet %s as page %s", table.name, page_no)
        return doc

    def _convert_sheet_table(
        self,
        doc: DoclingDocument,
        table: OdfTable,
        parent: NodeItem,
        page_no: int,
        content_layer: ContentLayer | None,
    ) -> None:
        """Convert an ODS table and add it to the document with provenance.

        This method finds all disconnected data regions in the sheet and creates
        separate tables for each. Singleton cells can optionally be treated as text.
        """
        # Find all data tables in the sheet
        data_tables = self._find_data_tables_in_sheet(table)

        treat_singleton_as_text = (
            isinstance(self.options, OdsBackendOptions)
            and self.options.treat_singleton_as_text
        )

        for data_table in data_tables:
            min_row, max_row, min_col, max_col = data_table["bounds"]
            table_data = data_table["data"]
            has_rich_content = _table_region_has_rich_cell(
                table, min_row, max_row, min_col, max_col, self.odf_obj
            )

            # Check if this is a singleton (1x1 table)
            if (
                treat_singleton_as_text
                and len(table_data.table_cells) == 1
                and not has_rich_content
            ):
                # Treat as text item instead of table
                cell = table_data.table_cells[0]
                doc.add_text(
                    text=cell.text,
                    label=DocItemLabel.TEXT,
                    parent=parent,
                    prov=ProvenanceItem(
                        page_no=page_no,
                        charspan=(0, 0),
                        bbox=BoundingBox.from_tuple(
                            (min_col, min_row, max_col + 1, max_row + 1),
                            origin=CoordOrigin.TOPLEFT,
                        ),
                    ),
                    content_layer=content_layer,
                )
            else:
                # Add as table with provenance information
                _add_table_from_odf(
                    doc,
                    table,
                    parent,
                    min_row=min_row,
                    max_row=max_row,
                    min_col=min_col,
                    max_col=max_col,
                    prov=ProvenanceItem(
                        page_no=page_no,
                        charspan=(0, 0),
                        bbox=BoundingBox.from_tuple(
                            (min_col, min_row, max_col + 1, max_row + 1),
                            origin=CoordOrigin.TOPLEFT,
                        ),
                    ),
                    content_layer=content_layer,
                    odf_obj=self.odf_obj,
                    image_loader=self._image_loader,
                )

    def _find_data_tables_in_sheet(
        self, table: OdfTable
    ) -> list[dict[str, tuple[int, int, int, int] | TableData]]:
        """Find all disconnected data tables in an ODS sheet using flood-fill.

        Returns a list of dictionaries, each containing:
        - 'bounds': (min_row, max_row, min_col, max_col)
        - 'data': TableData object
        """
        import collections

        # Get the overall data bounds
        overall_min_row, overall_max_row, overall_min_col, overall_max_col = (
            _find_true_data_bounds(table)
        )

        # Check if we found any data
        if (
            overall_min_row == 0
            and overall_max_row == 0
            and overall_min_col == 0
            and overall_max_col == 0
        ):
            first_cell = table.get_cell("A1")
            if not _odf_cell_has_content(first_cell):
                return []

        GAP_TOLERANCE = cast(OdsBackendOptions, self.options).gap_tolerance
        tables: list[dict[str, tuple[int, int, int, int] | TableData]] = []
        visited: set[tuple[int, int]] = set()

        # Build a map of cell contents for quick lookup
        cell_map: dict[tuple[int, int], bool] = {}
        rows_with_values: set[int] = set()
        blank_spans: list[tuple[int, int, int, int]] = []
        last_row, last_col = 0, 0
        for row_idx, row in enumerate(table.traverse()):
            last_row = row_idx
            for col_idx, cell in enumerate(row.traverse()):
                last_col = max(last_col, col_idx)
                has_value = _odf_cell_has_content(cell)
                if has_value:
                    rows_with_values.add(row_idx)
                elif cell.tag != "table:covered-table-cell":
                    attrs = cell.attributes
                    row_span = _odf_span(attrs, "table:number-rows-spanned")
                    col_span = _odf_span(attrs, "table:number-columns-spanned")
                    if row_span > 1 or col_span > 1:
                        blank_spans.append(
                            (
                                row_idx,
                                row_idx + row_span - 1,
                                col_idx,
                                col_idx + col_span - 1,
                            )
                        )
                cell_map[(row_idx, col_idx)] = (
                    has_value or cell.tag == "table:covered-table-cell"
                )

        # A blank merged range whose rows hold no value is a separator row. It
        # does not connect the tables above and below it.
        for top, bottom, left, right in blank_spans:
            bottom, right = min(bottom, last_row), min(right, last_col)
            if rows_with_values.isdisjoint(range(top, bottom + 1)):
                for r in range(top, bottom + 1):
                    for c in range(left, right + 1):
                        cell_map[(r, c)] = False

        # Helper: Check if a cell has content
        def has_content(r: int, c: int) -> bool:
            if (
                r < overall_min_row
                or r > overall_max_row
                or c < overall_min_col
                or c > overall_max_col
            ):
                return False
            return cell_map.get((r, c), False)

        # Scan for table starts in row-major order. Only cells with content can
        # start a table, so the scan does not walk the empty part of the bounds.
        for ri, ci in sorted(key for key, value in cell_map.items() if value):
            if (ri, ci) in visited:
                continue

            if not has_content(ri, ci):
                continue

            # Found a new table start - use flood fill to find its bounds
            table_cells: set[tuple[int, int]] = set()
            queue = collections.deque([(ri, ci)])
            table_cells.add((ri, ci))

            min_r, max_r = ri, ri
            min_c, max_c = ci, ci

            # Phase 1: Flood Fill
            while queue:
                curr_r, curr_c = queue.popleft()

                # Update bounds
                min_r = min(min_r, curr_r)
                max_r = max(max_r, curr_r)
                min_c = min(min_c, curr_c)
                max_c = max(max_c, curr_c)

                # Check neighbors in 4 directions with gap tolerance
                directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]

                for dr, dc in directions:
                    for step in range(1, GAP_TOLERANCE + 2):
                        nr, nc = curr_r + (dr * step), curr_c + (dc * step)

                        if (nr, nc) in table_cells:
                            break

                        if has_content(nr, nc):
                            table_cells.add((nr, nc))
                            queue.append((nr, nc))
                            break

            # Mark all cells in this table as visited
            visited.update(table_cells)

            # Phase 2: Extract data for this table region
            # Create a sub-table with just this region
            data = _table_data_from_odf(
                table, min_row=min_r, max_row=max_r, min_col=min_c, max_col=max_c
            )

            if data is not None:
                tables.append({"bounds": (min_r, max_r, min_c, max_c), "data": data})

        return tables

    def _find_images_in_sheet(
        self,
        doc: DoclingDocument,
        table: OdfTable,
        parent: NodeItem,
        page_no: int,
        content_layer: ContentLayer | None,
    ) -> None:
        """Find and extract images from an ODS sheet."""
        try:
            # Pictures anchored to a cell are added with that cell. The ones
            # anchored to the sheet itself are in <table:shapes>.
            images = table.get_elements("table:shapes//draw:image")
            for img in images:
                try:
                    image_ref = _image_ref_from_odf_image(
                        self.odf_obj, img, image_loader=self._image_loader
                    )
                    if image_ref is not None:
                        # For now, use a default position
                        anchor = (0, 0, 1, 1)

                        doc.add_picture(
                            parent=parent,
                            image=image_ref,
                            caption=None,
                            prov=ProvenanceItem(
                                page_no=page_no,
                                charspan=(0, 0),
                                bbox=BoundingBox.from_tuple(
                                    anchor, origin=CoordOrigin.TOPLEFT
                                ),
                            ),
                            content_layer=content_layer,
                        )
                except Exception as e:
                    _log.debug(f"Could not extract image from ODS sheet: {e}")
        except Exception as e:
            _log.debug(f"Could not find images in ODS sheet: {e}")

    @staticmethod
    def _find_page_size(doc: DoclingDocument, page_no: int) -> tuple[float, float]:
        """Compute page dimensions from item bounding boxes.

        Width and height are the largest ``r`` and ``b`` bbox values on the
        page, in every content layer. Bboxes count cells from ``(0, 0)``, so
        the extent is the maximum edge.

        Args:
            doc: Document containing converted page items.
            page_no: 1-based page number to measure.

        Returns:
            The (width, height) of the page in cell-index units.
        """
        width: float = 0.0
        height: float = 0.0

        for item, _ in doc.iterate_items(
            traverse_pictures=True,
            page_no=page_no,
            included_content_layers=set(ContentLayer),
        ):
            if not isinstance(item, DocItem):
                continue
            for provenance in item.prov:
                if provenance.page_no != page_no:
                    continue
                width = max(width, provenance.bbox.r)
                height = max(height, provenance.bbox.b)

        return (width, height)

    @staticmethod
    def _get_sheet_content_layer(table: OdfTable) -> ContentLayer | None:
        """Determine if a sheet is hidden and should be marked as invisible."""
        # Check if the table has a display attribute indicating it's hidden
        # ODF uses table:display="false" for hidden sheets
        display = table.get_attribute("table:display")
        if display == "false":
            return ContentLayer.INVISIBLE
        return None
