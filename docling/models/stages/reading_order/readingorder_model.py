# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import re
import time
from collections import defaultdict
from collections.abc import Iterator
from itertools import takewhile
from pathlib import Path
from statistics import median

from docling_core.types.doc import (
    BoundingBox,
    CodeItem,
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
    FieldRegionItem,
    GroupItem,
    GroupLabel,
    InlineGroup,
    NodeItem,
    PictureItem,
    ProvenanceItem,
    RefItem,
    RichTableCell,
    TableData,
    TableItem,
    TextItem,
)
from docling_core.types.doc.document import ContentLayer
from pydantic import BaseModel, ConfigDict

from docling.datamodel.base_models import (
    BasePageElement,
    Cluster,
    ContainerElement,
    DoclingComponentType,
    ErrorItem,
    FailureCategory,
    FieldItemPrediction,
    FieldRegionElement,
    FieldValuePrediction,
    FigureElement,
    PageElement,
    Table,
    TableFieldPrediction,
    TextElement,
    TextRun,
)
from docling.datamodel.document import ConversionResult
from docling.models.postprocessing.list_marker_processor import (
    ListItemMarkerProcessor,
)
from docling.models.postprocessing.reading_order_rb import (
    PageElement as ReadingOrderPageElement,
    ReadingOrderPredictor,
    SeparatorElement,
    build_page_separators,
)
from docling.utils.form_fields import text_slots, without_whitespace
from docling.utils.profiling import ProfilingScope, TimeRecorder
from docling.utils.text_normalization import (
    cell_text_lines,
    normalize_extracted_text,
)

_log = logging.getLogger(__name__)


class ReadingOrderOptions(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_names: str = ""  # e.g. "language;term;reference"
    use_page_separators: bool = False


class ReadingOrderModel:
    _RICH_CELL_PICTURE_COVERAGE_THRESHOLD = 0.8
    _TOKEN_BEFORE_HYPHEN_RE = re.compile(r"(\w+)-$")

    def __init__(self, options: ReadingOrderOptions):
        self.options = options
        self.ro_model = ReadingOrderPredictor()
        self.list_item_processor = ListItemMarkerProcessor()

    def _assembled_to_readingorder_elements(
        self, conv_res: ConversionResult
    ) -> list[ReadingOrderPageElement]:
        elements: list[ReadingOrderPageElement] = []
        page_no_to_pages = {p.page_no: p for p in conv_res.pages}

        for element in conv_res.assembled.elements:
            page_height = page_no_to_pages[element.page_no].size.height  # type: ignore
            bbox = element.cluster.bbox.to_bottom_left_origin(page_height)
            text = element.text or ""

            elements.append(
                ReadingOrderPageElement(
                    cid=len(elements),
                    ref=RefItem(cref=self._element_ref(element)),
                    text=text,
                    page_no=element.page_no,
                    page_size=page_no_to_pages[element.page_no].size,
                    label=element.label,
                    l=bbox.l,
                    r=bbox.r,
                    b=bbox.b,
                    t=bbox.t,
                    coord_origin=bbox.coord_origin,
                )
            )

        return elements

    def _add_child_elements(
        self, element: BasePageElement, doc_item: NodeItem, doc: DoclingDocument
    ) -> None:
        child: Cluster
        for child in element.cluster.children:
            c_label = child.label
            c_bbox = child.bbox.to_bottom_left_origin(
                doc.pages[element.page_no].size.height
            )
            c_text = normalize_extracted_text(
                " ".join(cell_text_lines(child.cells))
            ).strip()

            c_prov = ProvenanceItem(
                page_no=element.page_no, charspan=(0, len(c_text)), bbox=c_bbox
            )
            if c_label == DocItemLabel.LIST_ITEM:
                # TODO: Infer if this is a numbered or a bullet list item
                l_item = doc.add_list_item(parent=doc_item, text=c_text, prov=c_prov)
                self.list_item_processor.process_list_item(l_item)
            elif c_label == DocItemLabel.SECTION_HEADER:
                doc.add_heading(parent=doc_item, text=c_text, prov=c_prov)
            else:
                content_layer = ContentLayer.BODY
                if c_label in (
                    DocItemLabel.PAGE_HEADER,
                    DocItemLabel.PAGE_FOOTER,
                ):
                    content_layer = ContentLayer.FURNITURE
                doc.add_text(
                    parent=doc_item,
                    label=c_label,
                    text=c_text,
                    prov=c_prov,
                    content_layer=content_layer,
                )

    def _add_table_element(
        self,
        element: Table,
        out_doc: DoclingDocument,
        parent: NodeItem | None = None,
    ) -> TableItem:
        table_data = self._table_data_from_table(element)
        page_height = out_doc.pages[element.page_no].size.height
        prov = ProvenanceItem(
            page_no=element.page_no,
            charspan=(0, 0),
            bbox=element.cluster.bbox.to_bottom_left_origin(page_height),
        )
        table_item = out_doc.add_table(
            data=table_data,
            prov=prov,
            label=element.cluster.label,
            parent=parent,
        )

        return table_item

    def _add_table_children(
        self,
        element: Table,
        out_doc: DoclingDocument,
        table_item: TableItem,
        pictures_by_cell: dict[int, list[FigureElement]] | None = None,
    ) -> None:
        if pictures_by_cell:
            self._add_rich_table_pictures(
                table_item=table_item,
                pictures_by_cell=pictures_by_cell,
                doc=out_doc,
                page_height=out_doc.pages[element.page_no].size.height,
            )
        if element.field_cells:
            self._add_rich_table_fields(
                table_item=table_item,
                field_cells=element.field_cells,
                doc=out_doc,
                page_no=element.page_no,
                page_height=out_doc.pages[element.page_no].size.height,
            )
        if element.hyperlink_cells:
            self._add_rich_table_hyperlinks(
                table_item=table_item,
                hyperlink_cells=element.hyperlink_cells,
                doc=out_doc,
                page_height=out_doc.pages[element.page_no].size.height,
            )
        if element.num_rows == 0 and element.num_cols == 0 and element.cluster.children:
            rich_cell_ref = self._create_rich_cell_group(element, out_doc, table_item)
            rich_cell = RichTableCell(
                text="",
                row_span=1,
                col_span=1,
                start_row_offset_idx=0,
                end_row_offset_idx=1,
                start_col_offset_idx=0,
                end_col_offset_idx=1,
                column_header=False,
                row_header=False,
                ref=rich_cell_ref,
            )
            out_doc.add_table_cell(table_item=table_item, cell=rich_cell)

    def _add_picture_element(
        self,
        element: FigureElement,
        out_doc: DoclingDocument,
        parent: NodeItem | None = None,
    ) -> PictureItem:
        page_height = out_doc.pages[element.page_no].size.height
        prov = ProvenanceItem(
            page_no=element.page_no,
            charspan=(0, 0),
            bbox=element.cluster.bbox.to_bottom_left_origin(page_height),
        )
        return out_doc.add_picture(prov=prov, parent=parent)

    def _add_code_element(
        self,
        element: TextElement,
        out_doc: DoclingDocument,
        parent: NodeItem | None = None,
    ) -> CodeItem:
        page_height = out_doc.pages[element.page_no].size.height
        prov = ProvenanceItem(
            page_no=element.page_no,
            charspan=(0, len(element.text)),
            bbox=element.cluster.bbox.to_bottom_left_origin(page_height),
        )
        return out_doc.add_code(
            text=element.text,
            code_language=element.cluster.code_language,
            prov=prov,
            parent=parent,
        )

    def _add_related_text_items(
        self,
        cid: int,
        *,
        item: CodeItem | PictureItem | TableItem,
        out_doc: DoclingDocument,
        id_to_elem: dict[str, PageElement],
        cid_to_rels: dict[int, ReadingOrderPageElement],
        el_to_captions_mapping: dict[int, list[int]],
        el_to_footnotes_mapping: dict[int, list[int]],
    ) -> None:
        page_height = out_doc.pages[cid_to_rels[cid].page_no].size.height
        for caption_cid in el_to_captions_mapping.get(cid, []):
            caption_elem = id_to_elem[cid_to_rels[caption_cid].ref.cref]
            caption_item = self._add_caption_or_footnote(
                caption_elem, out_doc, item, page_height
            )
            item.captions.append(caption_item.get_ref())

        for footnote_cid in el_to_footnotes_mapping.get(cid, []):
            footnote_elem = id_to_elem[cid_to_rels[footnote_cid].ref.cref]
            footnote_item = self._add_caption_or_footnote(
                footnote_elem, out_doc, item, page_height
            )
            item.footnotes.append(footnote_item.get_ref())

    def _create_rich_cell_group(
        self, element: BasePageElement, doc: DoclingDocument, table_item: NodeItem
    ) -> RefItem:
        """Create a group containing all child elements for a rich table cell."""
        group_name = f"rich_cell_group_{len(doc.tables)}_0_0"
        group_element = doc.add_group(
            label=GroupLabel.UNSPECIFIED,
            name=group_name,
            parent=table_item,
        )

        # Add all child elements to the group
        self._add_child_elements(element, group_element, doc)

        return group_element.get_ref()

    @staticmethod
    def _table_data_from_table(element: Table) -> TableData:
        if element.num_rows == 0 and element.num_cols == 0:
            num_rows = 1 if element.cluster.children else 0
            num_cols = 1 if element.cluster.children else 0
            return TableData(
                num_rows=num_rows,
                num_cols=num_cols,
                table_cells=[],
                orientation=element.orientation,
            )

        return TableData(
            num_rows=element.num_rows,
            num_cols=element.num_cols,
            table_cells=element.table_cells,
            orientation=element.orientation,
        )

    @staticmethod
    def _element_ref(element: BasePageElement) -> str:
        return f"#/{element.page_no}/{element.cluster.id}"

    @staticmethod
    def _interleave_fields(
        siblings: list[ReadingOrderPageElement],
        fields: dict[int, list[FieldItemPrediction]],
        id_to_elem: dict[str, PageElement],
    ) -> list[ReadingOrderPageElement | tuple[int, list[FieldItemPrediction]]]:
        """The siblings with each page's fields placed among them by geometry.

        The siblings keep the model's reading order and the fields their native
        widget order; text_slots only chooses how the two interleave, from the
        boxes of the siblings and of each field's key and values. A run of
        fields comes as one (page number, items) entry. Fields after a page's
        last sibling come before the next page's siblings.
        """

        def box(item: FieldItemPrediction) -> BoundingBox:
            return BoundingBox.enclosing_bbox(
                [
                    bbox
                    for bbox in (item.key_bbox, *(v.bbox for v in item.values))
                    if bbox is not None
                ]
            )

        before: dict[int, tuple[int, list[FieldItemPrediction]]] = {}
        trailing: dict[int, list[FieldItemPrediction]] = {}
        for page_no, items in fields.items():
            on_page = [
                rel for rel in siblings if id_to_elem[rel.ref.cref].page_no == page_no
            ]
            slots = text_slots(
                [id_to_elem[rel.ref.cref].cluster.bbox for rel in on_page],
                [box(item) for item in items],
            )
            placed = 0
            for rel, slot in zip(on_page, slots):
                if slot > placed:
                    before[rel.cid] = (page_no, items[placed:slot])
                    placed = slot
            trailing[page_no] = items[placed:]
        pending = sorted(page_no for page_no, items in trailing.items() if items)
        plan: list[ReadingOrderPageElement | tuple[int, list[FieldItemPrediction]]] = []
        for rel in siblings:
            while pending and pending[0] < id_to_elem[rel.ref.cref].page_no:
                page_no = pending.pop(0)
                plan.append((page_no, trailing[page_no]))
            if rel.cid in before:
                plan.append(before[rel.cid])
            plan.append(rel)
        plan.extend((page_no, trailing[page_no]) for page_no in pending)
        return plan

    @staticmethod
    def _merges_without_hosts(
        merges: dict[int, list[int]], host_cids: set[int]
    ) -> dict[int, list[int]]:
        """Drop the merges that join a paragraph hosting form widgets.

        A host becomes a field item, which takes no merged text, and a merged
        element is not emitted on its own: a host source would lose its
        continuation, a host target its widgets. A chain stops before its first
        host, so the host and what follows it stay separate paragraphs.
        """
        kept: dict[int, list[int]] = {}
        for source, targets in merges.items():
            if source in host_cids:
                continue
            chain = list(takewhile(lambda cid: cid not in host_cids, targets))
            if chain:
                kept[source] = chain
        return kept

    @classmethod
    def _match_table_pictures(
        cls,
        elements: list[BasePageElement],
        excluded_picture_refs: set[str],
    ) -> dict[str, dict[int, list[FigureElement]]]:
        tables = [element for element in elements if isinstance(element, Table)]
        matches: dict[str, dict[int, list[FigureElement]]] = {}

        for picture in (
            element for element in elements if isinstance(element, FigureElement)
        ):
            if cls._element_ref(picture) in excluded_picture_refs:
                continue

            best_match: tuple[float, Table, int] | None = None
            for table in tables:
                if table.page_no != picture.page_no:
                    continue
                if (
                    picture.cluster.bbox.intersection_over_self(table.cluster.bbox)
                    < cls._RICH_CELL_PICTURE_COVERAGE_THRESHOLD
                ):
                    continue

                cell_match = cls._match_picture_to_table_cell(table, picture)
                if cell_match is not None and (
                    best_match is None or cell_match[0] > best_match[0]
                ):
                    best_match = (cell_match[0], table, cell_match[1])

            if best_match is None:
                continue

            _, table, cell_index = best_match
            matches.setdefault(cls._element_ref(table), {}).setdefault(
                cell_index, []
            ).append(picture)

        return matches

    @classmethod
    def _match_picture_to_table_cell(
        cls, table: Table, picture: FigureElement
    ) -> tuple[float, int] | None:
        eligible = [
            (
                picture.cluster.bbox.intersection_over_self(cell.bbox),
                cell_index,
                cell,
            )
            for cell_index, cell in enumerate(table.table_cells)
            if cell.bbox is not None
            and picture.cluster.bbox.intersection_over_self(cell.bbox)
            >= cls._RICH_CELL_PICTURE_COVERAGE_THRESHOLD
        ]
        if not eligible:
            return None

        # Cell boxes can overlap across logical rows and columns. Infer the
        # picture's grid position before choosing among containing cells.
        row_centers: dict[int, list[float]] = {}
        column_centers: dict[int, list[float]] = {}
        for cell in table.table_cells:
            if cell.bbox is None:
                continue
            for row in range(cell.start_row_offset_idx, cell.end_row_offset_idx):
                row_centers.setdefault(row, []).append((cell.bbox.t + cell.bbox.b) / 2)
            for column in range(cell.start_col_offset_idx, cell.end_col_offset_idx):
                column_centers.setdefault(column, []).append(
                    (cell.bbox.l + cell.bbox.r) / 2
                )

        picture_x = (picture.cluster.bbox.l + picture.cluster.bbox.r) / 2
        picture_y = (picture.cluster.bbox.t + picture.cluster.bbox.b) / 2
        row = min(
            row_centers,
            key=lambda index: abs(median(row_centers[index]) - picture_y),
        )
        column = min(
            column_centers,
            key=lambda index: abs(median(column_centers[index]) - picture_x),
        )
        logical_matches = [
            match
            for match in eligible
            if match[2].start_row_offset_idx <= row < match[2].end_row_offset_idx
            and match[2].start_col_offset_idx <= column < match[2].end_col_offset_idx
        ]
        coverage, cell_index, _ = max(logical_matches or eligible)
        return coverage, cell_index

    def _add_rich_table_pictures(
        self,
        *,
        table_item: TableItem,
        pictures_by_cell: dict[int, list[FigureElement]],
        doc: DoclingDocument,
        page_height: float,
    ) -> None:
        for cell_index, pictures in pictures_by_cell.items():
            cell = table_item.data.table_cells[cell_index]
            group = doc.add_group(
                label=GroupLabel.UNSPECIFIED,
                name=(
                    f"rich_cell_group_{len(doc.tables)}_"
                    f"{cell.start_col_offset_idx}_{cell.start_row_offset_idx}"
                ),
                parent=table_item,
            )

            if cell.text:
                cell_bbox = (
                    cell.bbox if cell.bbox is not None else pictures[0].cluster.bbox
                )
                doc.add_text(
                    label=DocItemLabel.TEXT,
                    text=cell.text,
                    prov=ProvenanceItem(
                        page_no=pictures[0].page_no,
                        charspan=(0, len(cell.text)),
                        bbox=cell_bbox.to_bottom_left_origin(page_height),
                    ),
                    parent=group,
                )

            for picture in pictures:
                picture_item = doc.add_picture(
                    annotations=picture.annotations,
                    prov=ProvenanceItem(
                        page_no=picture.page_no,
                        charspan=(0, 0),
                        bbox=picture.cluster.bbox.to_bottom_left_origin(page_height),
                    ),
                    parent=group,
                )
                self._add_child_elements(picture, picture_item, doc)

            table_item.data.table_cells[cell_index] = RichTableCell(
                **cell.model_dump(exclude={"ref"}),
                ref=group.get_ref(),
            )

    def _add_rich_table_hyperlinks(
        self,
        *,
        table_item: TableItem,
        hyperlink_cells,
        doc: DoclingDocument,
        page_height: float,
    ) -> None:
        """Replace hyperlinked table cells with rich cells holding inline runs."""
        for cell_runs in hyperlink_cells:
            index = cell_runs.cell_index
            if not 0 <= index < len(table_item.data.table_cells):
                continue
            cell = table_item.data.table_cells[index]
            if isinstance(cell, RichTableCell):
                parent = cell.ref.resolve(doc)
                target = None
                if isinstance(parent, GroupItem):
                    for child_ref in parent.children:
                        child = child_ref.resolve(doc)
                        if (
                            isinstance(child, TextItem)
                            and child.hyperlink is None
                            and child.text == cell.text
                        ):
                            target = child
                            break
                if target is not None:
                    target.text = ""
                    target.orig = ""
                    group_parent = target
                else:
                    group_parent = parent
                group = doc.add_inline_group(parent=group_parent)
                for run in cell_runs.runs:
                    if run.text:
                        doc.add_text(
                            label=DocItemLabel.TEXT,
                            text=run.text,
                            orig=run.text,
                            parent=group,
                            hyperlink=run.hyperlink,
                        )
                continue

            group = doc.add_inline_group(parent=table_item)
            for run in cell_runs.runs:
                if run.text:
                    doc.add_text(
                        label=DocItemLabel.TEXT,
                        text=run.text,
                        orig=run.text,
                        parent=group,
                        hyperlink=run.hyperlink,
                    )
            table_item.data.table_cells[index] = RichTableCell(
                **cell.model_dump(exclude={"ref"}), ref=group.get_ref()
            )

    def _add_rich_table_fields(
        self,
        *,
        table_item: TableItem,
        field_cells: list[TableFieldPrediction],
        doc: DoclingDocument,
        page_no: int,
        page_height: float,
    ) -> None:
        """Put AcroForm field items inside the table cells that hold their widgets.

        Each cell becomes a rich cell pointing to a field region with the cell's
        items. TableFormer emits no cell for an empty grid position, so such a
        cell is added. Printed cell text that is neither a key nor a filled value
        of those items stays, as text ahead of them; a cell already made rich by
        a picture takes the field region into its group instead.
        """

        for cell_fields in field_cells:
            index = next(
                (
                    i
                    for i, cell in enumerate(table_item.data.table_cells)
                    if cell.start_row_offset_idx == cell_fields.start_row_offset_idx
                    and cell.start_col_offset_idx == cell_fields.start_col_offset_idx
                ),
                None,
            )
            existing = None if index is None else table_item.data.table_cells[index]
            values_bbox = BoundingBox.enclosing_bbox(
                [value.bbox for item in cell_fields.items for value in item.values]
            )
            parent: NodeItem = table_item
            if isinstance(existing, RichTableCell):
                parent = existing.ref.resolve(doc)
            region = doc.add_field_region(
                prov=ProvenanceItem(
                    page_no=page_no,
                    charspan=(0, 0),
                    bbox=values_bbox.to_bottom_left_origin(page_height),
                ),
                parent=parent,
            )
            shown = {
                without_whitespace(text)
                for item in cell_fields.items
                for text in (item.key_text, *(value.text for value in item.values))
            }
            if (
                existing is not None
                and not isinstance(existing, RichTableCell)
                and existing.text.strip()
                and without_whitespace(existing.text) not in shown
            ):
                doc.add_text(
                    label=DocItemLabel.TEXT,
                    text=existing.text,
                    prov=None
                    if existing.bbox is None
                    else ProvenanceItem(
                        page_no=page_no,
                        charspan=(0, len(existing.text)),
                        bbox=existing.bbox.to_bottom_left_origin(page_height),
                    ),
                    parent=region,
                )
            for item in cell_fields.items:
                self._add_field_item(
                    item,
                    out_doc=doc,
                    parent=region,
                    page_no=page_no,
                    page_height=page_height,
                )
            if isinstance(existing, RichTableCell):
                continue
            if existing is None:
                rich = RichTableCell(
                    text="",
                    bbox=values_bbox,
                    row_span=cell_fields.end_row_offset_idx
                    - cell_fields.start_row_offset_idx,
                    col_span=cell_fields.end_col_offset_idx
                    - cell_fields.start_col_offset_idx,
                    start_row_offset_idx=cell_fields.start_row_offset_idx,
                    end_row_offset_idx=cell_fields.end_row_offset_idx,
                    start_col_offset_idx=cell_fields.start_col_offset_idx,
                    end_col_offset_idx=cell_fields.end_col_offset_idx,
                    ref=region.get_ref(),
                )
                doc.add_table_cell(table_item=table_item, cell=rich)
            else:
                assert index is not None
                table_item.data.table_cells[index] = RichTableCell(
                    **existing.model_dump(exclude={"ref"}), ref=region.get_ref()
                )

    def _readingorder_elements_to_docling_doc(
        self,
        conv_res: ConversionResult,
        *,
        ordered_siblings: dict[str | None, list[ReadingOrderPageElement]],
        el_to_captions_mapping: dict[int, list[int]],
        el_to_footnotes_mapping: dict[int, list[int]],
        el_merges_mapping: dict[int, list[int]],
    ) -> DoclingDocument:
        id_to_elem = {
            self._element_ref(elem): elem for elem in conv_res.assembled.elements
        }
        ro_elements = [
            rel for siblings in ordered_siblings.values() for rel in siblings
        ]
        cid_to_rels = {rel.cid: rel for rel in ro_elements}
        excluded_picture_refs = {
            rel.ref.cref
            for rel in ro_elements
            if rel.cid in el_to_captions_mapping or rel.cid in el_to_footnotes_mapping
        }
        rich_table_pictures = self._match_table_pictures(
            conv_res.assembled.elements,
            excluded_picture_refs=excluded_picture_refs,
        )
        rich_picture_refs = {
            self._element_ref(picture)
            for cells in rich_table_pictures.values()
            for pictures in cells.values()
            for picture in pictures
        }
        origin = DocumentOrigin(
            mimetype="application/pdf",
            filename=conv_res.input.file.name,
            binary_hash=conv_res.input.document_hash,
        )
        doc_name = Path(origin.filename).stem
        out_doc: DoclingDocument = DoclingDocument(name=doc_name, origin=origin)

        for page in conv_res.pages:
            page_no = page.page_no
            size = page.size

            assert size is not None, "Page size is not initialized."

            out_doc.add_page(page_no=page_no, size=size)

        skippable_cids = {
            cid
            for mapping in (
                el_to_captions_mapping,
                el_to_footnotes_mapping,
                el_merges_mapping,
            )
            for lst in mapping.values()
            for cid in lst
        }
        skippable_cids.update(
            rel.cid for rel in ro_elements if rel.ref.cref in rich_picture_refs
        )
        page_no_to_pages = {p.page_no: p for p in conv_res.pages}
        # Fields that no assembled block carries (no FORM region, no host
        # paragraph) are not in the model's input: they come by page and are
        # placed between the blocks by geometry.
        loose: dict[int, list[FieldItemPrediction]] = defaultdict(list)
        for page in conv_res.pages:
            form_fields = page.predictions.form_fields
            if form_fields is None:
                continue
            placed = [
                *((cid, [item]) for cid, item in form_fields.inline_items.items()),
                *form_fields.form_items.items(),
            ]
            for cluster_id, items in placed:
                source = id_to_elem.get(f"#/{page.page_no}/{cluster_id}")
                if not (
                    isinstance(source, FieldRegionElement)
                    or (
                        isinstance(source, TextElement)
                        and source.field_item is not None
                    )
                ):
                    loose[page.page_no].extend(items)
            if form_fields.loose_items:
                loose[page.page_no].extend(form_fields.loose_items)

        def add_fields(
            page_no: int, items: list[FieldItemPrediction], parent: NodeItem | None
        ) -> None:
            """A run of fields: under a field region as they are, else in one."""
            page_height = page_no_to_pages[page_no].size.height  # type: ignore
            if not isinstance(parent, FieldRegionItem):
                parent = out_doc.add_field_region(
                    prov=ProvenanceItem(
                        page_no=page_no,
                        charspan=(0, 0),
                        bbox=BoundingBox.enclosing_bbox(
                            [value.bbox for item in items for value in item.values]
                        ).to_bottom_left_origin(page_height),
                    ),
                    parent=parent,
                )
            for item in items:
                self._add_field_item(
                    item,
                    out_doc=out_doc,
                    parent=parent,
                    page_no=page_no,
                    page_height=page_height,
                )

        def materialize_siblings(
            parent_ref: str | None,
            parent: NodeItem | None,
            fields: dict[int, list[FieldItemPrediction]] | None = None,
        ) -> None:
            """The siblings in reading order, with each page's fields among them."""
            split_lists_on_non_list = (
                isinstance(parent, GroupItem) and parent.label == GroupLabel.FORM_AREA
            ) or isinstance(parent, FieldRegionItem)
            current_list: GroupItem | None = None
            siblings = [
                rel
                for rel in ordered_siblings[parent_ref]
                if rel.cid not in skippable_cids
            ]
            for entry in self._interleave_fields(siblings, fields or {}, id_to_elem):
                if isinstance(entry, tuple):
                    add_fields(*entry, parent)
                    current_list = None  # a field ends a list
                    continue
                rel = entry
                element = id_to_elem[rel.ref.cref]
                page_height = page_no_to_pages[element.page_no].size.height  # type: ignore
                if split_lists_on_non_list and not (
                    isinstance(element, TextElement)
                    and element.label == DocItemLabel.LIST_ITEM
                ):
                    current_list = None

                if isinstance(element, TextElement):
                    if element.label == DocItemLabel.CODE:
                        code_item = self._add_code_element(element, out_doc, parent)
                        self._add_related_text_items(
                            rel.cid,
                            item=code_item,
                            out_doc=out_doc,
                            id_to_elem=id_to_elem,
                            cid_to_rels=cid_to_rels,
                            el_to_captions_mapping=el_to_captions_mapping,
                            el_to_footnotes_mapping=el_to_footnotes_mapping,
                        )
                        continue

                    new_item, current_list = self._handle_text_element(
                        element,
                        out_doc=out_doc,
                        current_list=current_list,
                        parent=parent,
                        page_height=page_height,
                    )

                    if element.field_item is None:
                        for merged_cid in el_merges_mapping.get(rel.cid, []):
                            merged_elem = id_to_elem[cid_to_rels[merged_cid].ref.cref]
                            self._merge_elements(
                                element,
                                merged_elem,
                                new_item,
                                page_height,
                                out_doc=out_doc,
                            )

                elif isinstance(element, Table):
                    table_item = self._add_table_element(element, out_doc, parent)
                    self._add_related_text_items(
                        rel.cid,
                        item=table_item,
                        out_doc=out_doc,
                        id_to_elem=id_to_elem,
                        cid_to_rels=cid_to_rels,
                        el_to_captions_mapping=el_to_captions_mapping,
                        el_to_footnotes_mapping=el_to_footnotes_mapping,
                    )
                    self._add_table_children(
                        element,
                        out_doc,
                        table_item,
                        rich_table_pictures.get(rel.ref.cref),
                    )

                elif isinstance(element, FigureElement):
                    picture_item = self._add_picture_element(element, out_doc, parent)
                    self._add_related_text_items(
                        rel.cid,
                        item=picture_item,
                        out_doc=out_doc,
                        id_to_elem=id_to_elem,
                        cid_to_rels=cid_to_rels,
                        el_to_captions_mapping=el_to_captions_mapping,
                        el_to_footnotes_mapping=el_to_footnotes_mapping,
                    )
                    self._add_child_elements(element, picture_item, out_doc)

                elif isinstance(element, FieldRegionElement):
                    field_region = out_doc.add_field_region(
                        prov=ProvenanceItem(
                            page_no=element.page_no,
                            charspan=(0, 0),
                            bbox=element.cluster.bbox.to_bottom_left_origin(
                                page_height
                            ),
                        ),
                        parent=parent,
                    )
                    materialize_siblings(
                        rel.ref.cref, field_region, {element.page_no: element.items}
                    )

                elif isinstance(element, ContainerElement):
                    group_label = (
                        GroupLabel.FORM_AREA
                        if element.label == DocItemLabel.FORM
                        else GroupLabel.KEY_VALUE_AREA
                    )
                    container_item = out_doc.add_group(label=group_label, parent=parent)
                    materialize_siblings(rel.ref.cref, container_item)

        materialize_siblings(None, None, loose)

        return out_doc

    def _add_caption_or_footnote(self, elem, out_doc, parent, page_height):
        assert isinstance(elem, TextElement)
        text = elem.text
        prov = ProvenanceItem(
            page_no=elem.page_no,
            charspan=(0, len(text)),
            bbox=elem.cluster.bbox.to_bottom_left_origin(page_height),
        )
        if elem.runs:
            new_item = out_doc.add_text(
                label=elem.label,
                text="",
                prov=prov,
                parent=parent,
            )
            self._add_inline_runs(new_item, elem.runs, out_doc)
            return new_item
        new_item = out_doc.add_text(
            label=elem.label,
            text=text,
            prov=prov,
            parent=parent,
            hyperlink=elem.hyperlink,
        )
        return new_item

    def _add_field_item(
        self,
        item: FieldItemPrediction,
        *,
        out_doc: DoclingDocument,
        parent: NodeItem,
        page_no: int,
        page_height: float,
    ) -> None:
        field_item = out_doc.add_field_item(parent=parent)
        if item.key_text and item.key_bbox is not None:
            out_doc.add_field_key(
                text=item.key_text,
                prov=ProvenanceItem(
                    page_no=page_no,
                    charspan=(0, len(item.key_text)),
                    bbox=item.key_bbox.to_bottom_left_origin(page_height),
                ),
                parent=field_item,
            )
        self._add_field_values(
            item,
            out_doc=out_doc,
            parent=field_item,
            page_no=page_no,
            page_height=page_height,
        )

    def _add_field_values(
        self,
        item: FieldItemPrediction,
        *,
        out_doc: DoclingDocument,
        parent: NodeItem,
        page_no: int,
        page_height: float,
    ) -> None:
        """The item's values, then its field hint."""
        for value in item.values:
            self._add_field_value(
                value,
                out_doc=out_doc,
                parent=parent,
                page_no=page_no,
                page_height=page_height,
            )
        if item.hint_text:
            out_doc.add_field_hint(text=item.hint_text, parent=parent)

    def _add_field_value(
        self,
        value: FieldValuePrediction,
        *,
        out_doc: DoclingDocument,
        parent: NodeItem,
        page_no: int,
        page_height: float,
    ) -> NodeItem:
        prov = ProvenanceItem(
            page_no=page_no,
            charspan=(0, len(value.text)),
            bbox=value.bbox.to_bottom_left_origin(page_height),
        )
        field_value = out_doc.add_field_value(
            text=value.text,
            orig=value.orig,
            prov=prov,
            parent=parent,
            kind="fillable",
        )
        if value.checkbox is not None:
            # State rides on a nested checkbox child; the value text is empty so
            # the token inlines into <value>. No prov on the child: it shares the
            # value's rect, and the serializer flattens child locations into
            # <value>, so a duplicate prov would emit the same location twice.
            out_doc.add_text(label=value.checkbox, text="", parent=field_value)
        return field_value

    @staticmethod
    def _trim_runs(runs: list[TextRun], prefix_len: int) -> list[TextRun]:
        if prefix_len <= 0:
            return runs
        trimmed: list[TextRun] = []
        remaining = prefix_len
        for run in runs:
            text = run.text
            if remaining > 0:
                if len(text) <= remaining:
                    remaining -= len(text)
                    continue
                text = text[remaining:]
                remaining = 0
            trimmed.append(TextRun(text=text, hyperlink=run.hyperlink))
        return trimmed

    def _add_inline_runs(
        self,
        item: NodeItem,
        runs: list[TextRun],
        out_doc: DoclingDocument,
        *,
        content_layer: ContentLayer | None = None,
        prefix_len: int = 0,
    ) -> None:
        trimmed = self._trim_runs(runs, prefix_len)
        if not trimmed:
            return
        group = out_doc.add_inline_group(parent=item, content_layer=content_layer)
        for run in trimmed:
            if not run.text:
                continue
            out_doc.add_text(
                label=DocItemLabel.TEXT,
                text=run.text,
                orig=run.text,
                parent=group,
                hyperlink=run.hyperlink,
                content_layer=content_layer,
            )

    def _handle_text_element(
        self,
        element: TextElement,
        *,
        out_doc: DoclingDocument,
        current_list: GroupItem | None,
        parent: NodeItem | None,
        page_height: float,
    ) -> tuple[NodeItem, GroupItem | None]:
        cap_text = element.text

        prov = ProvenanceItem(
            page_no=element.page_no,
            charspan=(0, len(cap_text)),
            bbox=element.cluster.bbox.to_bottom_left_origin(page_height),
        )
        label = element.label
        if element.field_item is not None:
            # The paragraph inlines widgets: emit a field_item in this paragraph's
            # own place -- in a list item of its list when it is a list item, else
            # under the current parent -- with its text as the key and the widgets
            # as values. No separate field_region: the item stays where the
            # paragraph was. The list item keeps the list made of list items; it
            # carries no text or location of its own, the key does.
            if label == DocItemLabel.LIST_ITEM:
                if current_list is None:
                    current_list = out_doc.add_group(
                        label=GroupLabel.LIST, name="list", parent=parent
                    )
                item_parent: NodeItem | None = out_doc.add_list_item(
                    text="", enumerated=False, parent=current_list
                )
            else:
                current_list = None
                item_parent = parent
            field_item = out_doc.add_field_item(parent=item_parent)
            # A checkbox block also boxes the drawn checkbox, which is where the
            # value is: its key is located by its text alone.
            key_bbox = element.cluster.bbox
            if (
                label
                in {DocItemLabel.CHECKBOX_SELECTED, DocItemLabel.CHECKBOX_UNSELECTED}
                and element.field_item.key_bbox is not None
            ):
                key_bbox = element.field_item.key_bbox
            out_doc.add_field_key(
                text=cap_text,
                prov=ProvenanceItem(
                    page_no=element.page_no,
                    charspan=(0, len(cap_text)),
                    bbox=key_bbox.to_bottom_left_origin(page_height),
                ),
                parent=field_item,
                hyperlink=element.hyperlink,
            )
            self._add_field_values(
                element.field_item,
                out_doc=out_doc,
                parent=field_item,
                page_no=element.page_no,
                page_height=page_height,
            )
            return field_item, current_list
        if label == DocItemLabel.LIST_ITEM:
            if current_list is None:
                current_list = out_doc.add_group(
                    label=GroupLabel.LIST, name="list", parent=parent
                )

            # TODO: Infer if this is a numbered or a bullet list item
            new_item = out_doc.add_list_item(
                text=cap_text,
                enumerated=False,
                prov=prov,
                parent=current_list,
                hyperlink=element.hyperlink,
            )
            self.list_item_processor.process_list_item(new_item)
            if element.runs:
                content_text = new_item.text
                prefix_len = (
                    len(cap_text) - len(content_text)
                    if content_text and cap_text.endswith(content_text)
                    else 0
                )
                new_item.text = ""
                new_item.orig = ""
                self._add_inline_runs(
                    new_item, element.runs, out_doc, prefix_len=prefix_len
                )

        elif label == DocItemLabel.SECTION_HEADER:
            current_list = None

            if element.runs:
                new_item = out_doc.add_heading(
                    text="",
                    prov=prov,
                    parent=parent,
                    hyperlink=element.hyperlink,
                )
                self._add_inline_runs(new_item, element.runs, out_doc)
            else:
                new_item = out_doc.add_heading(
                    text=cap_text,
                    prov=prov,
                    parent=parent,
                    hyperlink=element.hyperlink,
                )
        elif label == DocItemLabel.FORMULA:
            current_list = None

            new_item = out_doc.add_text(
                label=DocItemLabel.FORMULA,
                text="",
                orig=cap_text,
                prov=prov,
                parent=parent,
            )
        else:
            current_list = None

            content_layer = ContentLayer.BODY
            if element.label in [DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER]:
                content_layer = ContentLayer.FURNITURE

            if element.runs:
                new_item = out_doc.add_text(
                    label=element.label,
                    text="",
                    prov=prov,
                    parent=parent,
                    content_layer=content_layer,
                )
                self._add_inline_runs(
                    new_item,
                    element.runs,
                    out_doc,
                    content_layer=content_layer,
                )
            else:
                new_item = out_doc.add_text(
                    label=element.label,
                    text=cap_text,
                    prov=prov,
                    parent=parent,
                    content_layer=content_layer,
                    hyperlink=element.hyperlink,
                )
        return new_item, current_list

    def _merge_inline_runs(
        self,
        new_item: TextItem,
        group: InlineGroup,
        merged_elem: TextElement,
        *,
        page_height: float,
        out_doc: DoclingDocument,
    ) -> None:
        runs = [
            item
            for child in group.children
            if isinstance(item := child.resolve(out_doc), TextItem)
        ]
        current_text = "".join(run.text for run in runs)
        prov = ProvenanceItem(
            page_no=merged_elem.page_no,
            charspan=(
                len(current_text) + 1,
                len(current_text) + 1 + len(merged_elem.text),
            ),
            bbox=merged_elem.cluster.bbox.to_bottom_left_origin(page_height),
        )
        continuation_text = merged_elem.text.lstrip()
        token_before_hyphen = self._TOKEN_BEFORE_HYPHEN_RE.search(current_text)
        token = token_before_hyphen.group(1) if token_before_hyphen else ""
        hyphen_belongs_to_word = token_before_hyphen is not None and (
            len(token) == 1
            or continuation_text[:1].isdigit()
            or (token[-1].isupper() and continuation_text[:1].islower())
        )
        joins_split_word = current_text.endswith("\u00ad") or (
            current_text.endswith("-")
            and not hyphen_belongs_to_word
            and continuation_text
            and continuation_text[0].islower()
        )
        if joins_split_word:
            last_text_run = next((run for run in reversed(runs) if run.text), None)
            if last_text_run is not None:
                last_text_run.text = last_text_run.text[:-1]
                last_text_run.orig = last_text_run.orig[:-1]

        continuation_runs = merged_elem.runs or [
            TextRun(text=merged_elem.text, hyperlink=merged_elem.hyperlink)
        ]
        if hyphen_belongs_to_word and not joins_split_word:
            continuation_runs = self._trim_runs(
                continuation_runs, len(merged_elem.text) - len(continuation_text)
            )
        elif not joins_split_word:
            continuation_runs = [TextRun(text=" "), *continuation_runs]

        last_run = runs[-1] if runs else None
        for run in continuation_runs:
            if not run.text:
                continue
            if last_run is not None and last_run.hyperlink == run.hyperlink:
                last_run.text += run.text
                last_run.orig += run.text
            else:
                last_run = out_doc.add_text(
                    label=DocItemLabel.TEXT,
                    text=run.text,
                    orig=run.text,
                    parent=group,
                    hyperlink=run.hyperlink,
                    content_layer=group.content_layer,
                )
        new_item.prov.append(prov)

    def _merge_elements(
        self, element, merged_elem, new_item, page_height, *, out_doc=None
    ):
        assert isinstance(merged_elem, type(element)), (
            "Merged element must be of same type as element."
        )
        assert merged_elem.label == new_item.label, (
            "Labels of merged elements must match."
        )
        if out_doc is not None:
            group = None
            if not new_item.text and new_item.children:
                first_child = new_item.children[0].resolve(out_doc)
                if isinstance(first_child, InlineGroup):
                    group = first_child
            if group is None and merged_elem.runs:
                # The first fragment may have no links (or one whole-item
                # link), while the continuation needs per-run links.
                group = out_doc.add_inline_group(
                    parent=new_item, content_layer=new_item.content_layer
                )
                if new_item.text:
                    out_doc.add_text(
                        label=DocItemLabel.TEXT,
                        text=new_item.text,
                        orig=new_item.orig,
                        parent=group,
                        hyperlink=new_item.hyperlink,
                        content_layer=group.content_layer,
                    )
                new_item.text = ""
                new_item.orig = ""
                new_item.hyperlink = None
            if group is not None:
                self._merge_inline_runs(
                    new_item,
                    group,
                    merged_elem,
                    page_height=page_height,
                    out_doc=out_doc,
                )
                return
        prov = ProvenanceItem(
            page_no=merged_elem.page_no,
            charspan=(
                len(new_item.text) + 1,
                len(new_item.text) + 1 + len(merged_elem.text),
            ),
            bbox=merged_elem.cluster.bbox.to_bottom_left_origin(page_height),
        )
        continuation_text = merged_elem.text.lstrip()
        token_before_hyphen = self._TOKEN_BEFORE_HYPHEN_RE.search(new_item.text)
        # A hyphen no hyphenation rule could have placed -- after a
        # single-character token, before a digit, or after an uppercase
        # abbreviation with a lowercase continuation -- belongs to the word.
        token = token_before_hyphen.group(1) if token_before_hyphen else ""
        hyphen_belongs_to_word = token_before_hyphen is not None and (
            len(token) == 1
            or continuation_text[:1].isdigit()
            or (token[-1].isupper() and continuation_text[:1].islower())
        )
        if new_item.text.endswith("\u00ad") or (
            new_item.text.endswith("-")
            and not hyphen_belongs_to_word
            and continuation_text
            and continuation_text[0].islower()
        ):
            # A soft hyphen or hard-hyphenated lowercase continuation is a split word.
            new_item.text = new_item.text[:-1] + merged_elem.text
            new_item.orig = (
                new_item.orig[:-1] + merged_elem.text
            )  # TODO: This is incomplete, we don't have the `orig` field of the merged element.
        elif hyphen_belongs_to_word:
            new_item.text += continuation_text
            new_item.orig += continuation_text
        else:
            new_item.text += f" {merged_elem.text}"
            new_item.orig += f" {merged_elem.text}"  # TODO: This is incomplete, we don't have the `orig` field of the merged element.
        new_item.prov.append(prov)

        if new_item.hyperlink != merged_elem.hyperlink:
            new_item.hyperlink = None

    def __call__(
        self,
        conv_res: ConversionResult,
        *,
        time_budget_s: float | None = None,
    ) -> DoclingDocument:
        """Assemble the document in reading order.

        `time_budget_s` is the remaining document processing budget in
        seconds, derived from the pipeline's `document_timeout`. Page
        separator extraction aborts once the budget is exhausted; affected
        pages fall back to the pre-separator reading order and a TIMEOUT
        error is recorded on the conversion result.
        """
        with TimeRecorder(conv_res, "reading_order", scope=ProfilingScope.DOCUMENT):
            page_elements = self._assembled_to_readingorder_elements(conv_res)
            page_separators: list[SeparatorElement] = []
            if self.options.use_page_separators:
                elements_by_page: dict[int, list[ReadingOrderPageElement]] = {}
                for element in page_elements:
                    elements_by_page.setdefault(element.page_no, []).append(element)
                deadline = (
                    time.monotonic() + time_budget_s
                    if time_budget_s is not None
                    else None
                )
                for page in conv_res.pages:
                    if page.size is None:
                        continue
                    time_limit_s = (
                        deadline - time.monotonic() if deadline is not None else None
                    )
                    page_separators.extend(
                        build_page_separators(
                            page_no=page.page_no,
                            page_size=page.size,
                            page_elements=elements_by_page.get(page.page_no, []),
                            shape_lines=page._shape_lines,
                            shape_bounding_boxes=page._shape_bounding_boxes,
                            time_limit_s=time_limit_s,
                        )
                    )
                if deadline is not None and time.monotonic() > deadline:
                    timeout_msg = (
                        "Document processing timeout: reading-order separator "
                        "extraction exceeded its time budget. Pages processed "
                        "after the budget ran out fall back to the "
                        "pre-separator reading order."
                    )
                    _log.warning(timeout_msg)
                    conv_res.errors.append(
                        ErrorItem(
                            component_type=DoclingComponentType.DOC_ASSEMBLER,
                            module_name="ReadingOrderModel",
                            error_message=timeout_msg,
                            category=FailureCategory.TIMEOUT,
                        )
                    )
            assembled_by_ref = {
                self._element_ref(element): element
                for element in conv_res.assembled.elements
            }
            parent_by_child_ref: dict[str, str] = {}
            siblings_by_parent: dict[str | None, list[ReadingOrderPageElement]] = {
                None: []
            }

            for element in conv_res.assembled.elements:
                if not isinstance(element, ContainerElement):
                    continue
                container_ref = self._element_ref(element)
                siblings_by_parent[container_ref] = []
                for child in element.cluster.children:
                    child_ref = f"#/{element.page_no}/{child.id}"
                    assert child_ref in assembled_by_ref, (
                        f"Container child {child_ref} is not an assembled element."
                    )
                    assert child_ref not in parent_by_child_ref, (
                        f"Container child {child_ref} has multiple parents."
                    )
                    parent_by_child_ref[child_ref] = container_ref

            # Preserve assembled order as the predictor's deterministic tie-break input.
            for element in page_elements:
                siblings_by_parent[parent_by_child_ref.get(element.ref.cref)].append(
                    element
                )

            ordered_siblings = {
                parent_ref: (
                    self.ro_model.predict_reading_order(
                        page_elements=siblings,
                        page_separators=(
                            page_separators if parent_ref is None else None
                        ),
                    )
                    if len(siblings) > 1
                    else siblings
                )
                for parent_ref, siblings in siblings_by_parent.items()
            }

            def iterate_leaves(
                parent_ref: str | None,
            ) -> Iterator[ReadingOrderPageElement]:
                for element in ordered_siblings[parent_ref]:
                    if isinstance(assembled_by_ref[element.ref.cref], ContainerElement):
                        yield from iterate_leaves(element.ref.cref)
                    else:
                        yield element

            relation_elements = list(iterate_leaves(None))
            el_to_captions_mapping = self.ro_model.predict_to_captions(
                sorted_elements=relation_elements
            )
            el_to_footnotes_mapping = self.ro_model.predict_to_footnotes(
                sorted_elements=relation_elements
            )
            el_merges_mapping: dict[int, list[int]] = {}
            for siblings in ordered_siblings.values():
                if len(siblings) > 1:
                    el_merges_mapping.update(
                        self.ro_model.predict_merges(sorted_elements=siblings)
                    )
            host_cids = {
                element.cid
                for element in page_elements
                if isinstance(
                    assembled := assembled_by_ref.get(element.ref.cref), TextElement
                )
                and assembled.field_item is not None
            }
            el_merges_mapping = self._merges_without_hosts(el_merges_mapping, host_cids)

            docling_doc: DoclingDocument = self._readingorder_elements_to_docling_doc(
                conv_res,
                ordered_siblings=ordered_siblings,
                el_to_captions_mapping=el_to_captions_mapping,
                el_to_footnotes_mapping=el_to_footnotes_mapping,
                el_merges_mapping=el_merges_mapping,
            )

        return docling_doc
