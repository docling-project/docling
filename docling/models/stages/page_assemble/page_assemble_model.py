# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
from docling_core.types.doc import BoundingBox, DocItemLabel
from pydantic import AnyUrl, BaseModel, ValidationError

from docling.datamodel.base_models import (
    AssembledUnit,
    Cluster,
    ContainerElement,
    FieldRegionElement,
    FigureElement,
    FormFieldPrediction,
    Page,
    PageElement,
    Table,
    TableHyperlinkCell,
    TextElement,
    TextRun,
)
from docling.datamodel.document import ConversionResult
from docling.models.base_layout_model import (
    CONTAINER_LABELS,
    FIGURE_LABEL,
    PAGE_HEADER_LABELS,
    TABLE_LABELS,
    TEXT_ELEM_LABELS,
)
from docling.models.base_model import BasePageModel
from docling.utils.profiling import TimeRecorder
from docling.utils.text_normalization import (
    cell_text_lines,
    normalize_extracted_text,
)

_log = logging.getLogger(__name__)


class PageAssembleOptions(BaseModel):
    pass


class PageAssembleModel(BasePageModel):
    # Minimum fraction of a cluster's area that a hyperlink rect must cover
    # to be considered a match (avoids false positives from adjacent links).
    _HYPERLINK_COVERAGE_THRESHOLD = 0.5
    # Minimum fraction of a word's area that a hyperlink must cover to own it.
    _WORD_HYPERLINK_COVERAGE_THRESHOLD = 0.5

    def __init__(self, options: PageAssembleOptions):
        self.options = options

    @staticmethod
    def _match_hyperlink(
        cluster_bbox: BoundingBox,
        page: Page,
    ) -> Optional[Union[AnyUrl, Path]]:
        """Pick the hyperlink annotation with the highest spatial overlap on cluster_bbox.

        Hyperlink rects are BOTTOMLEFT-origin; cluster bboxes are TOPLEFT-origin.
        """
        if page.parsed_page is None or not page.parsed_page.hyperlinks:
            return None

        if page.size is None:
            return None

        page_height = page.size.height

        # Accumulate coverage per URI — a single hyperlink may span multiple
        # annotation rectangles (e.g. a URL that wraps across lines).
        coverage_by_uri: Dict[str, float] = {}

        for hl in page.parsed_page.hyperlinks:
            if hl.uri is None:
                continue

            uri_str = str(hl.uri)
            hl_bbox = hl.rect.to_bounding_box().to_top_left_origin(page_height)
            coverage_by_uri[uri_str] = coverage_by_uri.get(
                uri_str, 0.0
            ) + cluster_bbox.intersection_over_self(hl_bbox)

        if not coverage_by_uri:
            return None

        best_uri = max(coverage_by_uri.items(), key=lambda x: x[1])[0]
        if coverage_by_uri[best_uri] < PageAssembleModel._HYPERLINK_COVERAGE_THRESHOLD:
            return None

        return PageAssembleModel._parse_hyperlink_uri(best_uri)

    @staticmethod
    def _parse_hyperlink_uri(uri: str) -> Union[AnyUrl, Path]:
        try:
            return AnyUrl(uri)
        except ValidationError:
            return Path(uri)

    @staticmethod
    def _word_bbox(cell, page_height: float) -> BoundingBox:
        bbox = cell.rect.to_bounding_box()
        if bbox.coord_origin.value == "BOTTOMLEFT":
            bbox = bbox.to_top_left_origin(page_height)
        return bbox

    @staticmethod
    def _hyperlink_boxes(
        page: Page, page_height: float
    ) -> list[tuple[str, BoundingBox]]:
        assert page.parsed_page is not None
        boxes: list[tuple[str, BoundingBox]] = []
        for hl in page.parsed_page.hyperlinks:
            if hl.uri is None:
                continue
            hl_bbox = hl.rect.to_bounding_box().to_top_left_origin(page_height)
            boxes.append((str(hl.uri), hl_bbox))
        return boxes

    @staticmethod
    def _cluster_word_lines(
        words: list[tuple[str, BoundingBox]],
    ) -> list[list[tuple[str, BoundingBox]]]:
        ordered = sorted(words, key=lambda item: (item[1].t, item[1].l))
        lines: list[list[tuple[str, BoundingBox]]] = []
        line_bboxes: list[BoundingBox] = []
        for item in ordered:
            word_bbox = item[1]
            placed = False
            for index, line_bbox in enumerate(line_bboxes):
                overlap = min(word_bbox.b, line_bbox.b) - max(word_bbox.t, line_bbox.t)
                height = min(word_bbox.height, line_bbox.height)
                if height > 0 and overlap / height >= 0.5:
                    lines[index].append(item)
                    line_bboxes[index] = BoundingBox.enclosing_bbox(
                        [line_bbox, word_bbox]
                    )
                    placed = True
                    break
            if not placed:
                lines.append([item])
                line_bboxes.append(word_bbox)
        for line in lines:
            line.sort(key=lambda item: item[1].l)
        return lines

    @classmethod
    def _word_segments(
        cls,
        word_text: str,
        word_bbox: BoundingBox,
        hyperlink_boxes: list[tuple[str, BoundingBox]],
    ) -> list[tuple[str, Optional[Union[AnyUrl, Path]]]]:
        word_area = word_bbox.area()
        if word_area <= 0:
            return []
        coverage_by_uri: Dict[str, float] = {}
        right_by_uri: Dict[str, float] = {}
        for uri_str, hl_bbox in hyperlink_boxes:
            overlap = word_bbox.intersection_area_with(hl_bbox)
            if overlap <= 0:
                continue
            coverage_by_uri[uri_str] = (
                coverage_by_uri.get(uri_str, 0.0) + overlap / word_area
            )
            right_by_uri[uri_str] = max(
                right_by_uri.get(uri_str, float("-inf")), hl_bbox.r
            )

        best_uri: Optional[str] = None
        if coverage_by_uri:
            candidate = max(coverage_by_uri.items(), key=lambda x: x[1])
            if candidate[1] >= cls._WORD_HYPERLINK_COVERAGE_THRESHOLD:
                best_uri = candidate[0]
        if best_uri is None:
            return [(word_text, None)]

        link = cls._parse_hyperlink_uri(best_uri)
        segments: list[tuple[str, Optional[Union[AnyUrl, Path]]]] = [(word_text, link)]
        # A trailing punctuation glyph outside the link rectangle is not part
        # of the link text.
        if right_by_uri[best_uri] < word_bbox.r - 0.5:
            match = re.search(r"[.,;:!?\u2026\)\]}\u00bb\u201d\u2019']+$", word_text)
            if match is not None and match.start() > 0:
                prefix = word_text[: match.start()]
                suffix = word_text[match.start() :]
                segments = [(prefix, link), (suffix, None)]
        return segments

    @staticmethod
    def _align_tokens(
        text: str,
        tokens: list[tuple[str, Optional[Union[AnyUrl, Path]]]],
    ) -> Optional[list[tuple[int, int, Optional[Union[AnyUrl, Path]]]]]:
        positions: list[tuple[int, int, Optional[Union[AnyUrl, Path]]]] = []
        cursor = 0
        for token, link in tokens:
            search = token
            pos = text.find(search, cursor)
            if pos < 0 and search.endswith("-") and len(search) > 1:
                search = search[:-1]
                pos = text.find(search, cursor)
            if pos < 0:
                return None
            positions.append((pos, pos + len(search), link))
            cursor = pos + len(search)
        return positions

    @staticmethod
    def _runs_from_positions(
        text: str,
        positions: list[tuple[int, int, Optional[Union[AnyUrl, Path]]]],
    ) -> list[TextRun]:
        runs: list[TextRun] = []

        def add_run(run_text: str, hyperlink: Optional[Union[AnyUrl, Path]]) -> None:
            if not run_text:
                return
            if runs and runs[-1].hyperlink == hyperlink:
                runs[-1].text += run_text
            else:
                runs.append(TextRun(text=run_text, hyperlink=hyperlink))

        position_cursor = 0
        for index, (start, end, link) in enumerate(positions):
            if start > position_cursor:
                gap = text[position_cursor:start]
                previous_link = positions[index - 1][2] if index > 0 else None
                gap_link = (
                    previous_link
                    if previous_link is not None and previous_link == link
                    else None
                )
                add_run(gap, gap_link)
            add_run(text[start:end], link)
            position_cursor = end
        if position_cursor < len(text):
            add_run(text[position_cursor:], None)
        return runs

    @classmethod
    def _word_hyperlink_runs(
        cls,
        bbox: BoundingBox,
        text: str,
        page: Page,
    ) -> Optional[list[TextRun]]:
        """Split text into runs aligned with word cells and hyperlink rectangles."""
        if page.parsed_page is None or page.size is None or not text:
            return None

        page_height = page.size.height
        hyperlink_boxes = cls._hyperlink_boxes(page, page_height)
        if not hyperlink_boxes:
            return None

        words: list[tuple[str, BoundingBox]] = []
        for cell in list(page.parsed_page.word_cells or []):
            word_text = cell.text.replace("\x02", "-").strip()
            if not word_text:
                continue
            word_bbox = cls._word_bbox(cell, page_height)
            if (
                word_bbox.intersection_over_self(bbox) < 0.5
                and bbox.intersection_over_self(word_bbox) < 0.5
            ):
                continue
            words.append((word_text, word_bbox))
        if not words:
            return None

        tokens: list[tuple[str, Optional[Union[AnyUrl, Path]]]] = []
        for line in cls._cluster_word_lines(words):
            for word_text, word_bbox in line:
                for segment_text, segment_link in cls._word_segments(
                    word_text, word_bbox, hyperlink_boxes
                ):
                    token = normalize_extracted_text(
                        segment_text.replace("\x02", "-")
                    ).strip()
                    if token:
                        tokens.append((token, segment_link))
        if not tokens:
            return None

        positions = cls._align_tokens(text, tokens)
        if positions is None:
            return None
        return cls._runs_from_positions(text, positions)

    @classmethod
    def _match_hyperlink_runs(
        cls,
        cluster_bbox: BoundingBox,
        text: str,
        page: Page,
    ) -> Optional[list[TextRun]]:
        if page.parsed_page is None or not page.parsed_page.hyperlinks:
            return None
        if page.size is None:
            return None

        runs = cls._word_hyperlink_runs(cluster_bbox, text, page)
        if runs is not None:
            if any(run.hyperlink is not None and run.text.strip() for run in runs):
                return runs
            return None

        hyperlink = cls._match_hyperlink(cluster_bbox, page)
        if hyperlink is None:
            return None
        return [TextRun(text=text, hyperlink=hyperlink)]

    @classmethod
    def _text_hyperlink(
        cls,
        cluster: Cluster,
        text: str,
        page: Page,
    ) -> tuple[Optional[Union[AnyUrl, Path]], Optional[list[TextRun]]]:
        if cluster.label in {DocItemLabel.CODE, DocItemLabel.FORMULA}:
            return cls._match_hyperlink(cluster.bbox, page), None

        runs = cls._match_hyperlink_runs(cluster.bbox, text, page)
        if runs is None:
            return cls._match_hyperlink(cluster.bbox, page), None

        non_space = [run for run in runs if run.text.strip()]
        if (
            non_space
            and all(run.hyperlink is not None for run in non_space)
            and all(run.hyperlink == non_space[0].hyperlink for run in non_space)
        ):
            return non_space[0].hyperlink, None
        return None, runs

    @classmethod
    def _attach_table_hyperlinks(cls, table: Table, page: Page) -> None:
        if page.parsed_page is None or not page.parsed_page.hyperlinks:
            return
        if page.size is None:
            return

        page_height = page.size.height
        has_words = bool(list(page.parsed_page.word_cells or []))
        cells: list[TableHyperlinkCell] = []
        for index, cell in enumerate(table.table_cells):
            if cell.bbox is None or not cell.text.strip():
                continue
            cell_bbox = cell.bbox
            if cell_bbox.coord_origin.value == "BOTTOMLEFT":
                cell_bbox = cell_bbox.to_top_left_origin(page_height)
            runs = cls._match_hyperlink_runs(cell_bbox, cell.text, page)
            if runs is None and not has_words:
                best_uri: Optional[str] = None
                best_overlap = 0.0
                for hl in page.parsed_page.hyperlinks:
                    if hl.uri is None:
                        continue
                    hl_bbox = hl.rect.to_bounding_box().to_top_left_origin(page_height)
                    overlap = cell_bbox.intersection_area_with(hl_bbox)
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_uri = str(hl.uri)
                if best_uri is not None:
                    runs = [
                        TextRun(
                            text=cell.text,
                            hyperlink=cls._parse_hyperlink_uri(best_uri),
                        )
                    ]
            if runs is not None:
                cells.append(TableHyperlinkCell(cell_index=index, runs=runs))
        if cells:
            table.hyperlink_cells = cells

    def sanitize_text(self, lines: List[str]) -> str:
        """Join the text lines of a cluster into a single normalized string.

        Lines are joined with a space, except across a hyphen that splits a
        word over the line break ("algo-" / "rithms"), which is dropped so
        that the two halves close up. A hyphen only splits a word when it is
        attached to the word it splits; one that follows whitespace is a
        literal character -- a separator dash, a bullet marker, or a wrapped
        hyphen-prefixed token -- so it is kept and its lines are joined like
        any other line break. An attached hyphen is also kept where no
        hyphenation rule could have placed it: after a single-character token
        ("n-" / "octanal"), before a continuation opening on a digit
        ("6-methyl-" / "5-hepten-2-one"), or after an uppercase abbreviation
        when the continuation is lowercase ("DNA-" / "binding"), or after an
        all-lowercase word when the continuation opens on an uppercase letter
        ("non-" / "Hodgkin"). There the hyphen belongs to the word.

        The joined text is then normalized: a few typographic characters are
        replaced by ASCII equivalents and ligatures are expanded.
        """
        if len(lines) == 0:
            return ""

        for ix, line in enumerate(lines[1:]):
            prev_line = lines[ix]

            if prev_line.endswith("-"):
                prev_words = re.findall(r"\b[\w]+\b", prev_line)
                line_words = re.findall(r"\b[\w]+\b", line)

                hyphen_attached_to_word = len(prev_line) > 1 and prev_line[-2].isalnum()
                hyphen_after_uppercase_abbrev = (
                    len(prev_words)
                    and len(line_words)
                    and prev_words[-1][-1].isupper()
                    and line_words[0][0].islower()
                )
                hyphen_before_capitalized_word = (
                    len(prev_words)
                    and len(line_words)
                    and prev_words[-1].islower()
                    and line_words[0][0].isupper()
                )

                if (
                    hyphen_attached_to_word
                    and len(prev_words)
                    and len(line_words)
                    and prev_words[-1].isalnum()
                    and len(prev_words[-1]) > 1
                    and line_words[0].isalnum()
                    and not line_words[0][0].isdigit()
                    and not hyphen_after_uppercase_abbrev
                    and not hyphen_before_capitalized_word
                ):
                    lines[ix] = prev_line[:-1]
                elif not hyphen_attached_to_word:
                    lines[ix] += " "
            else:
                lines[ix] += " "

        sanitized_text = "".join(lines)

        sanitized_text = normalize_extracted_text(sanitized_text)

        return sanitized_text.strip()  # Strip any leading or trailing whitespace

    def __call__(
        self, conv_res: ConversionResult, page_batch: Iterable[Page]
    ) -> Iterable[Page]:
        for page in page_batch:
            assert page._backend is not None
            if not page._backend.is_valid():
                yield page
            else:
                with TimeRecorder(conv_res, "page_assemble"):
                    assert page.predictions.layout is not None

                    # assembles some JSON output page by page.

                    elements: List[PageElement] = []
                    headers: List[PageElement] = []
                    body: List[PageElement] = []
                    form_fields = page.predictions.form_fields or FormFieldPrediction()

                    for cluster in page.predictions.layout.clusters:
                        # _log.info("Cluster label seen:", cluster.label)
                        if cluster.label in TEXT_ELEM_LABELS:
                            text = self.sanitize_text(cell_text_lines(cluster.cells))
                            hyperlink, runs = self._text_hyperlink(cluster, text, page)
                            # A paragraph that inlines AcroForm widgets carries a
                            # single keyed field item; attach it so it materializes
                            # as a field_item in place (see TextElement.field_item)
                            # instead of being pulled into a separate field_region.
                            field_item = form_fields.inline_items.get(cluster.id)
                            text_el = TextElement(
                                label=cluster.label,
                                id=cluster.id,
                                text=text,
                                hyperlink=hyperlink,
                                runs=runs,
                                page_no=page.page_no,
                                cluster=cluster,
                                field_item=field_item,
                            )
                            elements.append(text_el)

                            if cluster.label in PAGE_HEADER_LABELS:
                                headers.append(text_el)
                            else:
                                body.append(text_el)
                        elif cluster.label in TABLE_LABELS:
                            tbl = None
                            if page.predictions.tablestructure:
                                tbl = page.predictions.tablestructure.table_map.get(
                                    cluster.id, None
                                )
                            if not tbl:  # fallback: add table without structure, if it isn't present
                                tbl = Table(
                                    label=cluster.label,
                                    id=cluster.id,
                                    text="",
                                    otsl_seq=[],
                                    table_cells=[],
                                    cluster=cluster,
                                    page_no=page.page_no,
                                )
                            self._attach_table_hyperlinks(tbl, page)
                            elements.append(tbl)
                            body.append(tbl)
                        elif cluster.label == FIGURE_LABEL:
                            fig = None
                            if page.predictions.figures_classification:
                                fig = page.predictions.figures_classification.figure_map.get(
                                    cluster.id, None
                                )
                            if not fig:  # fallback: add figure without classification, if it isn't present
                                fig = FigureElement(
                                    label=cluster.label,
                                    id=cluster.id,
                                    text="",
                                    data=None,
                                    cluster=cluster,
                                    page_no=page.page_no,
                                )
                            elements.append(fig)
                            body.append(fig)
                        elif cluster.label in CONTAINER_LABELS:
                            field_items = form_fields.form_items.get(cluster.id)
                            if field_items is None:
                                container_el = ContainerElement(
                                    label=cluster.label,
                                    id=cluster.id,
                                    page_no=page.page_no,
                                    cluster=cluster,
                                )
                            else:
                                container_el = FieldRegionElement(
                                    label=DocItemLabel.FIELD_REGION,
                                    id=cluster.id,
                                    page_no=page.page_no,
                                    cluster=cluster,
                                    items=field_items,
                                )
                            elements.append(container_el)
                            body.append(container_el)

                    page.assembled = AssembledUnit(
                        elements=elements, headers=headers, body=body
                    )

                yield page
