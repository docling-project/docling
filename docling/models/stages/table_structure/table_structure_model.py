# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import copy
import logging
import warnings
from collections.abc import Iterable, Sequence
from itertools import groupby
from pathlib import Path
from typing import Literal, Optional

import numpy
from docling_core.types.doc import BoundingBox, DocItemLabel, TableCell
from docling_core.types.doc.page import (
    BoundingRectangle,
    TextCell,
    TextCellUnit,
)
from PIL import ImageDraw

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import Page, Table, TableStructurePrediction
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import (
    TableFormerMode,
    TableStructureOptions,
)
from docling.datamodel.settings import settings
from docling.datamodel.spatial import BoundingBoxSpatialIndex
from docling.models.base_table_model import (
    BaseTableStructureModel,
    degenerate_structure_reason,
    keep_table_text_as_child,
)
from docling.models.utils.hf_model_download import download_hf_model
from docling.utils.accelerator_utils import decide_device
from docling.utils.profiling import TimeRecorder
from docling.utils.text_normalization import normalize_extracted_text

_log = logging.getLogger(__name__)


def _uncovered(cells: Sequence[TextCell], covers: Sequence[TextCell]) -> list[TextCell]:
    """The cells that overlap none of `covers`."""
    if not cells or not covers:
        return list(cells)

    idx = BoundingBoxSpatialIndex()
    for i, cover in enumerate(covers):
        idx.insert(i, cover.rect.to_bounding_box())
    return [
        c
        for c in cells
        if not any(True for _ in idx.intersection(c.rect.to_bounding_box()))
    ]


def _words_and_ocr_cells(
    word_cells: Sequence[TextCell], cluster_cells: Sequence[TextCell]
) -> list[TextCell]:
    """Table tokens: the finest cells of the text the OCR merge kept.

    The OCR cells of the table cluster are the OCR lines that survived the
    merge with the native text. Without them, a table with a few native words
    (e.g. a scanned form with filled-in fields) loses all its OCR text.

    - A native cell under a surviving OCR line is dropped, as the merge
      dropped its line.
    - A native line with no covering native word (e.g. from backends such as
      PyPdfiumDocumentBackend that only emit textline cells) is kept unless
      covered by a surviving OCR line.
    - An OCR engine may also report word cells (e.g. third-party OCR plugins).
      An OCR word on kept native text is dropped, as the merge rejected its
      line there. The other OCR words replace the OCR line they sit in.
    """
    native_lines = [c for c in cluster_cells if not c.from_ocr]
    ocr_lines = [c for c in cluster_cells if c.from_ocr]
    non_empty_words = [w for w in word_cells if w.text.strip()]
    native_words = _uncovered([w for w in non_empty_words if not w.from_ocr], ocr_lines)
    native_cells = native_words + _uncovered(native_lines, [*native_words, *ocr_lines])
    ocr_words = _uncovered([w for w in non_empty_words if w.from_ocr], native_cells)
    return native_cells + ocr_words + _uncovered(ocr_lines, ocr_words)


def _restore_merged_header_columns(
    cells: list[TableCell], num_cols: int, otsl_seq: list[str], predict_details: dict
) -> int:
    """Keep empty columns spanned by a matched header in the decoded grid."""
    if not cells or not otsl_seq or otsl_seq[-1] != "nl":
        return num_cols
    rows = [
        list(row)
        for is_break, row in groupby(otsl_seq, lambda tag: tag == "nl")
        if not is_break
    ]
    if not rows:
        return num_cols
    width = len(rows[0])
    if width <= num_cols or any(len(row) != width for row in rows):
        return num_cols

    # TFPredictor keeps the pre-compression offsets in its per-token responses.
    # Its merged response keeps the first match at each position.
    original_spans: dict[tuple[int, int], int] = {}
    for match in predict_details.get("docling_responses", []):
        row = match["start_row_offset_idx"]
        col = match["start_col_offset_idx"]
        original_spans.setdefault((row, col), match["col_span"])
    row_ids = sorted({row for row, _ in original_spans})
    col_ids = sorted({col for _, col in original_spans})
    if len(col_ids) != num_cols or len(original_spans) != len(cells):
        return num_cols

    missing = set(range(width)).difference(col_ids)
    if any(
        row[col] not in {"ecel", "lcel", "ucel", "xcel"}
        for row in rows
        for col in missing
    ):
        # Matching can also drop false-positive columns. Only restore gaps
        # the decoder describes as empty or continuations throughout.
        return num_cols

    restored = []
    header_columns: set[int] = set()
    for cell in cells:
        row = row_ids[cell.start_row_offset_idx]
        col = col_ids[cell.start_col_offset_idx]
        span = original_spans[row, col]
        if not 0 <= col < col + span <= width:
            return num_cols
        restored.append((cell, col, span))
        if cell.column_header and span > cell.col_span:
            header_columns.update(range(col + 1, col + span))
    if not missing.issubset(header_columns):
        return num_cols

    for cell, col, span in restored:
        cell.start_col_offset_idx = col
        cell.end_col_offset_idx = col + span
        cell.col_span = span
    return width


class TableStructureModel(BaseTableStructureModel):
    _model_repo_folder = "docling-project--docling-models"
    _model_path = "model_artifacts/tableformer"

    def __init__(
        self,
        enabled: bool,
        artifacts_path: Optional[Path],
        options: TableStructureOptions,
        accelerator_options: AcceleratorOptions,
        enable_remote_services: Literal[False] = False,
    ):
        self.options = options
        self.do_cell_matching = self.options.do_cell_matching
        self.mode = self.options.mode

        self.enabled = enabled
        if self.enabled:
            if artifacts_path is None:
                artifacts_path = self.download_models() / self._model_path
            else:
                # will become the default in the future
                if (artifacts_path / self._model_repo_folder).exists():
                    artifacts_path = (
                        artifacts_path / self._model_repo_folder / self._model_path
                    )
                elif (artifacts_path / self._model_path).exists():
                    warnings.warn(
                        "The usage of artifacts_path containing directly "
                        f"{self._model_path} is deprecated. Please point "
                        "the artifacts_path to the parent containing "
                        f"the {self._model_repo_folder} folder.",
                        DeprecationWarning,
                        stacklevel=3,
                    )
                    artifacts_path = artifacts_path / self._model_path

            if self.mode == TableFormerMode.ACCURATE:
                artifacts_path = artifacts_path / "accurate"
            else:
                artifacts_path = artifacts_path / "fast"

            # Third Party
            import docling_ibm_models.tableformer.common as c
            from docling_ibm_models.tableformer.data_management.tf_predictor import (
                TFPredictor,
            )

            device = decide_device(accelerator_options.device)

            # Disable MPS here, until we know why it makes things slower.
            if device == AcceleratorDevice.MPS.value:
                device = AcceleratorDevice.CPU.value

            self.tm_config = c.read_config(f"{artifacts_path}/tm_config.json")
            self.tm_config["model"]["save_dir"] = artifacts_path
            self.tm_model_type = self.tm_config["model"]["type"]

            self.tf_predictor = TFPredictor(
                self.tm_config, device, accelerator_options.num_threads
            )
            self.scale = 2.0  # Scale up table input images to 144 dpi

    @classmethod
    def get_options_type(cls) -> type[TableStructureOptions]:
        return TableStructureOptions

    @staticmethod
    def download_models(
        local_dir: Optional[Path] = None, force: bool = False, progress: bool = False
    ) -> Path:
        return download_hf_model(
            repo_id="docling-project/docling-models",
            revision="v2.3.0",
            local_dir=local_dir,
            force=force,
            progress=progress,
        )

    def draw_table_and_cells(
        self,
        conv_res: ConversionResult,
        page: Page,
        tbl_list: Iterable[Table],
        show: bool = False,
    ):
        assert page._backend is not None
        assert page.size is not None

        image = page._backend.get_page_image(
            scale=1.0
        )  # make new image to avoid drawing on the saved ones

        scale_x = image.width / page.size.width
        scale_y = image.height / page.size.height

        draw = ImageDraw.Draw(image)

        for table_element in tbl_list:
            x0, y0, x1, y1 = table_element.cluster.bbox.as_tuple()
            y0 *= scale_y
            y1 *= scale_y
            x0 *= scale_x
            x1 *= scale_x

            draw.rectangle([(x0, y0), (x1, y1)], outline="red")

            for cell in table_element.cluster.cells:
                x0, y0, x1, y1 = cell.rect.to_bounding_box().as_tuple()
                x0 *= scale_x
                x1 *= scale_x
                y0 *= scale_y
                y1 *= scale_y

                draw.rectangle([(x0, y0), (x1, y1)], outline="green")

            for tc in table_element.table_cells:
                if tc.bbox is not None:
                    x0, y0, x1, y1 = tc.bbox.as_tuple()
                    x0 *= scale_x
                    x1 *= scale_x
                    y0 *= scale_y
                    y1 *= scale_y

                    if tc.column_header:
                        width = 3
                    else:
                        width = 1
                    draw.rectangle([(x0, y0), (x1, y1)], outline="blue", width=width)
                    draw.text(
                        (x0 + 3, y0 + 3),
                        text=f"{tc.start_row_offset_idx}, {tc.start_col_offset_idx}",
                        fill="black",
                    )
        if show:
            image.show()
        else:
            out_path: Path = (
                Path(settings.debug.debug_output_path)
                / f"debug_{conv_res.input.file.stem}"
            )
            out_path.mkdir(parents=True, exist_ok=True)

            out_file = out_path / f"table_struct_page_{page.page_no:05}.png"
            image.save(str(out_file), format="png")

    def predict_tables(
        self,
        conv_res: ConversionResult,
        pages: Sequence[Page],
    ) -> Sequence[TableStructurePrediction]:
        pages = list(pages)
        predictions: list[TableStructurePrediction] = []

        for page in pages:
            assert page._backend is not None
            if not page._backend.is_valid():
                existing_prediction = (
                    page.predictions.tablestructure or TableStructurePrediction()
                )
                page.predictions.tablestructure = existing_prediction
                predictions.append(existing_prediction)
                continue

            with TimeRecorder(conv_res, "table_structure"):
                assert page.predictions.layout is not None
                assert page.size is not None

                table_prediction = TableStructurePrediction()
                page.predictions.tablestructure = table_prediction

                in_tables = [
                    (
                        cluster,
                        [
                            round(cluster.bbox.l) * self.scale,
                            round(cluster.bbox.t) * self.scale,
                            round(cluster.bbox.r) * self.scale,
                            round(cluster.bbox.b) * self.scale,
                        ],
                    )
                    for cluster in page.predictions.layout.clusters
                    if cluster.label
                    in [DocItemLabel.TABLE, DocItemLabel.DOCUMENT_INDEX]
                ]
                if not in_tables:
                    predictions.append(table_prediction)
                    continue

                page_input = {
                    "width": page.size.width * self.scale,
                    "height": page.size.height * self.scale,
                    "image": numpy.asarray(page.get_image(scale=self.scale)),
                }

                # Resolved once per page: the segmented page is the same for
                # every table on it, and get_cells_in_bbox already walks all of
                # its cells per call. Use the page's own copy, not the backend's:
                # in full-page OCR mode the native decode is skipped and the
                # backend would re-parse and return native words OCR replaced.
                sp = page.parsed_page

                for table_cluster, tbl_box in in_tables:
                    # Check if word-level cells are available from backend:
                    if sp is not None:
                        tcells = _words_and_ocr_cells(
                            sp.get_cells_in_bbox(
                                cell_unit=TextCellUnit.WORD,
                                bbox=table_cluster.bbox,
                            ),
                            table_cluster.cells,
                        )
                        if len(tcells) == 0:
                            # In case word-level cells yield empty
                            tcells = table_cluster.cells
                    else:
                        # Otherwise - we use normal (line/phrase) cells
                        tcells = table_cluster.cells
                    tokens = []
                    for c in tcells:
                        # Only allow non empty strings (spaces) into the cells of a table
                        if len(c.text.strip()) > 0:
                            new_cell = copy.deepcopy(c)
                            new_cell.rect = BoundingRectangle.from_bounding_box(
                                new_cell.rect.to_bounding_box().scaled(scale=self.scale)
                            )
                            tokens.append(
                                {
                                    # Native word and OCR cell indices can collide,
                                    # and the cell matcher keys tokens by id.
                                    "id": len(tokens),
                                    "text": new_cell.text,
                                    "bbox": new_cell.rect.to_bounding_box().model_dump(),
                                }
                            )
                    if self.do_cell_matching and not tokens:
                        # Cell matching makes cells only from tokens. Without
                        # tokens, the table is empty, thus do not decode it.
                        keep_table_text_as_child(table_cluster, page)
                        table_prediction.table_map[table_cluster.id] = Table(
                            otsl_seq=[],
                            table_cells=[],
                            id=table_cluster.id,
                            page_no=page.page_no,
                            cluster=table_cluster,
                            label=table_cluster.label,
                        )
                        continue

                    page_input["tokens"] = tokens

                    tf_output = self.tf_predictor.multi_table_predict(
                        page_input, [tbl_box], do_matching=self.do_cell_matching
                    )
                    table_out = tf_output[0]
                    table_cells = []
                    for element in table_out["tf_responses"]:
                        if not self.do_cell_matching:
                            the_bbox = BoundingBox.model_validate(
                                element["bbox"]
                            ).scaled(1 / self.scale)
                            text_piece = page._backend.get_text_in_rect(the_bbox)
                            element["bbox"]["token"] = text_piece

                        tc = TableCell.model_validate(element)
                        if tc.bbox is not None:
                            tc.bbox = tc.bbox.scaled(1 / self.scale)
                        tc.text = normalize_extracted_text(tc.text)
                        table_cells.append(tc)

                    assert "predict_details" in table_out

                    # Retrieving cols/rows, after post processing:
                    num_rows = table_out["predict_details"].get("num_rows", 0)
                    num_cols = table_out["predict_details"].get("num_cols", 0)
                    otsl_seq = (
                        table_out["predict_details"]
                        .get("prediction", {})
                        .get("rs_seq", [])
                    )

                    reason = degenerate_structure_reason(
                        otsl_seq, self.tm_config["predict"]["max_steps"]
                    )
                    if reason is not None:
                        _log.warning(
                            "Discarding the %dx%d structure predicted for table "
                            "%d on page %d because %s; its text is kept as a "
                            "single cell.",
                            num_rows,
                            num_cols,
                            table_cluster.id,
                            page.page_no,
                            reason,
                        )
                        num_rows, num_cols, table_cells = 0, 0, []
                        keep_table_text_as_child(table_cluster, page)
                    elif self.do_cell_matching:
                        num_cols = _restore_merged_header_columns(
                            table_cells,
                            num_cols,
                            otsl_seq,
                            table_out["predict_details"],
                        )

                    tbl = Table(
                        otsl_seq=otsl_seq,
                        table_cells=table_cells,
                        num_rows=num_rows,
                        num_cols=num_cols,
                        id=table_cluster.id,
                        page_no=page.page_no,
                        cluster=table_cluster,
                        label=table_cluster.label,
                    )

                    table_prediction.table_map[table_cluster.id] = tbl

                if settings.debug.visualize_tables:
                    self.draw_table_and_cells(
                        conv_res,
                        page,
                        page.predictions.tablestructure.table_map.values(),
                    )

                predictions.append(table_prediction)

        return predictions

    # FIXME: this method is here to test the quality and performance of the
    # bare TableFormer model on crops of tables in the ground-truth. In the near
    # future, we expect this method to be used in `predict_tables`!
    def _do_prediction_on_image_to_table(
        self,
        *,
        table_image,  # PIL.Image.Image - table image cropped out of the page
        table_cluster,  # Cluster - contains bbox and text-cells in page coordinates
        page_no: int,
    ) -> Table:
        img_width = table_image.width
        img_height = table_image.height

        bbox_width = table_cluster.bbox.r - table_cluster.bbox.l
        # Infer scale from the ratio of image width to table bbox width
        scale = img_width / bbox_width if bbox_width > 0 else self.scale

        # The table box spans the entire cropped image
        tbl_box = [0.0, 0.0, float(img_width), float(img_height)]

        # Sanity-check: every non-empty cell must have a unique index so that
        # the predictor's matching dict (keyed by cell id) works correctly.
        # The most common mistake is leaving all indices at the default -1.
        non_empty_cells = [c for c in table_cluster.cells if len(c.text.strip()) > 0]
        cell_ids = [c.index for c in non_empty_cells]
        if len(cell_ids) != len(set(cell_ids)):
            msg = (
                f"_do_prediction_on_image_to_table: duplicate cell indices detected "
                f"({len(cell_ids) - len(set(cell_ids))} duplicates). "
                f"All TextCell.index values must be unique; ensure callers assign "
                f"a distinct index to each cell (default index=-1 causes this)."
            )
            _log.error(msg)
            raise ValueError(msg)

        # Translate cell coordinates from page space to image-local space
        tokens = []
        for c in table_cluster.cells:
            if len(c.text.strip()) > 0:
                new_cell = copy.deepcopy(c)
                cell_bbox = new_cell.rect.to_bounding_box()
                local_bbox = BoundingBox(
                    l=(cell_bbox.l - table_cluster.bbox.l) * scale,
                    t=(cell_bbox.t - table_cluster.bbox.t) * scale,
                    r=(cell_bbox.r - table_cluster.bbox.l) * scale,
                    b=(cell_bbox.b - table_cluster.bbox.t) * scale,
                    coord_origin=cell_bbox.coord_origin,
                )
                new_cell.rect = BoundingRectangle.from_bounding_box(local_bbox)
                tokens.append(
                    {
                        "id": new_cell.index,
                        "text": new_cell.text,
                        "bbox": new_cell.rect.to_bounding_box().model_dump(),
                    }
                )

        page_input = {
            "width": img_width,
            "height": img_height,
            "image": numpy.asarray(table_image),
            "tokens": tokens,
        }

        tf_output = self.tf_predictor.multi_table_predict(
            page_input, [tbl_box], do_matching=self.do_cell_matching
        )
        table_out = tf_output[0]
        table_cells = []
        for element in table_out["tf_responses"]:
            if not self.do_cell_matching:
                # No page backend available to retrieve text; leave token empty
                element["bbox"]["token"] = ""

            tc = TableCell.model_validate(element)
            if tc.bbox is not None:
                # Convert bbox from image-local space back to page coordinates
                tc.bbox = BoundingBox(
                    l=tc.bbox.l / scale + table_cluster.bbox.l,
                    t=tc.bbox.t / scale + table_cluster.bbox.t,
                    r=tc.bbox.r / scale + table_cluster.bbox.l,
                    b=tc.bbox.b / scale + table_cluster.bbox.t,
                    coord_origin=tc.bbox.coord_origin,
                )
            table_cells.append(tc)

        num_rows = table_out["predict_details"].get("num_rows", 0)
        num_cols = table_out["predict_details"].get("num_cols", 0)
        otsl_seq = table_out["predict_details"].get("prediction", {}).get("rs_seq", [])
        if self.do_cell_matching:
            num_cols = _restore_merged_header_columns(
                table_cells, num_cols, otsl_seq, table_out["predict_details"]
            )

        return Table(
            otsl_seq=otsl_seq,
            table_cells=table_cells,
            num_rows=num_rows,
            num_cols=num_cols,
            id=table_cluster.id,
            page_no=page_no,
            cluster=table_cluster,
            label=table_cluster.label,
        )
