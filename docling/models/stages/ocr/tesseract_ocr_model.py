# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Iterable, Optional, Type

from docling_core.types.doc import BoundingBox, CoordOrigin, OcrOrientationDecision
from docling_core.types.doc.page import TextCell

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import Page
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import (
    OcrOptions,
    TesseractOcrOptions,
)
from docling.datamodel.settings import settings
from docling.exceptions import OcrLanguageNotSupportedError
from docling.models.base_ocr_model import BaseOcrModel
from docling.models.stages.ocr.tesseract_utils import (
    choose_orientation,
    installed_tesseract_languages,
    language_to_tesseract_code,
    orientation_decision,
    osd_script_to_tesseract_code,
    parse_tesseract_orientation,
    parse_tesseract_version,
    reading_score,
    tesseract_vocabulary,
)
from docling.utils.ocr_language import (
    OcrLanguage,
    OcrLanguageSupport,
)
from docling.utils.orientation import ocr_box_to_bounding_rectangle
from docling.utils.profiling import TimeRecorder

_log = logging.getLogger(__name__)


class TesseractOcrModel(BaseOcrModel):
    multiple_languages = True

    def __init__(
        self,
        enabled: bool,
        artifacts_path: Optional[Path],
        options: TesseractOcrOptions,
        accelerator_options: AcceleratorOptions,
    ):
        super().__init__(
            enabled=enabled,
            artifacts_path=artifacts_path,
            options=options,
            accelerator_options=accelerator_options,
        )
        self.options: TesseractOcrOptions
        # No languages requested: Tesseract runs orientation and script
        # detection per page and picks a `script/` reader from the result.
        self._auto_script: bool = not self.languages
        # multiplier for 72 dpi; the default 3.0 == 216 dpi.
        self.scale = self.options.scale
        self._reader = None
        self._engine_version: str | None = None
        self._script_readers: dict[str, tesserocr.PyTessBaseAPI] = {}
        # Conversions that run at the same time share this model. A tesserocr
        # reader is not thread-safe, so only one page uses the readers at a time.
        self._readers_lock = threading.Lock()
        self._tesseract_vocabulary: list[str] = []
        self._native_codes: list[str] = []

        if self.enabled:
            install_errmsg = (
                "tesserocr is not correctly installed. "
                "Please install it via `pip install tesserocr` to use this OCR engine. "
                "Note that tesserocr might have to be manually compiled for working with "
                "your Tesseract installation. The Docling documentation provides examples for it. "
                "Alternatively, Docling has support for other OCR engines. See the documentation: "
                "https://docling-project.github.io/docling/installation/"
            )
            missing_langs_errmsg = (
                "tesserocr is not correctly configured. No language models have been detected. "
                "Please ensure that the TESSDATA_PREFIX envvar points to tesseract languages dir. "
                "You can find more information how to setup other OCR engines in Docling "
                "documentation: "
                "https://docling-project.github.io/docling/installation/"
            )

            try:
                import tesserocr
            except ImportError:
                raise ImportError(install_errmsg)
            try:
                tesseract_version = tesserocr.tesseract_version()
            except Exception:
                raise ImportError(install_errmsg)

            if self.options.path is not None:
                _, codes = tesserocr.get_languages(path=self.options.path)
            else:
                _, codes = tesserocr.get_languages()
            self._tesseract_vocabulary = tesseract_vocabulary(codes)
            if not self._tesseract_vocabulary:
                raise ImportError(missing_langs_errmsg)

            # Initialize the tesseractAPI
            _log.debug("Initializing TesserOCR: %s", tesseract_version)
            self._engine_version = parse_tesseract_version(tesseract_version)

            if self._auto_script and "osd" not in self._tesseract_vocabulary:
                raise ImportError(
                    "An empty OCR language list runs Tesseract's orientation and "
                    "script detection, which needs the 'osd' traineddata. Install "
                    "it (e.g. the tesseract-ocr-osd package) or name a language "
                    "explicitly in `ocr_options.lang`."
                )

            # Needs the installed language list and the prefix, so it runs here.
            self._native_codes = self.resolve_ocr_languages()

            tesserocr_kwargs = {
                "init": True,
                "oem": tesserocr.OEM.DEFAULT,
            }

            self._osd_reader = None

            if self.options.path is not None:
                tesserocr_kwargs["path"] = self.options.path

            # Set main OCR reader with configurable PSM
            main_psm = (
                self.options.psm if self.options.psm is not None else tesserocr.PSM.AUTO
            )
            if self._auto_script:
                # No `lang`: the per-page OSD pass picks a script reader instead.
                self._reader = tesserocr.PyTessBaseAPI(psm=main_psm, **tesserocr_kwargs)
            else:
                self._reader = tesserocr.PyTessBaseAPI(
                    lang="+".join(self._native_codes),
                    psm=main_psm,
                    **tesserocr_kwargs,
                )
            # OSD reader must use PSM.OSD_ONLY for orientation detection
            self._osd_reader = tesserocr.PyTessBaseAPI(
                lang="osd", psm=tesserocr.PSM.OSD_ONLY, **tesserocr_kwargs
            )
            self._reader_RIL = tesserocr.RIL

    def supported_ocr_languages(self) -> OcrLanguageSupport:
        return installed_tesseract_languages(self._tesseract_vocabulary)

    def map_ocr_language(self, language: OcrLanguage) -> str | list[str]:
        name = language_to_tesseract_code(language)
        if name not in self._tesseract_vocabulary:
            raise OcrLanguageNotSupportedError(
                self._engine_name,
                language.tag(),
                supported=self.supported_ocr_languages(),
                detail=f"No traineddata file {name!r} is installed.",
            )
        return name

    def __del__(self):
        if self._reader is not None:
            # Finalize the tesseractAPI
            self._reader.End()
        for reader in self._script_readers.values():
            reader.End()

    def __call__(
        self, conv_res: ConversionResult, page_batch: Iterable[Page]
    ) -> Iterable[Page]:
        if not self.enabled:
            yield from page_batch
            return

        for page_i, page in enumerate(page_batch):
            assert page._backend is not None
            if not page._backend.is_valid():
                yield page
            else:
                with self._readers_lock, TimeRecorder(conv_res, "ocr"):
                    assert self._reader is not None
                    assert self._osd_reader is not None
                    assert self._tesseract_vocabulary is not None

                    ocr_rects = self.get_ocr_rects(page)

                    all_ocr_cells = []
                    decisions: list[OcrOrientationDecision] = []
                    for ocr_rect_i, ocr_rect in enumerate(ocr_rects):
                        # Skip zero area boxes
                        if ocr_rect.area() == 0:
                            continue
                        high_res_image = page._backend.get_page_image(
                            scale=self.scale, cropbox=ocr_rect
                        )

                        local_reader = self._reader
                        self._osd_reader.SetImage(high_res_image)

                        doc_orientation = 0
                        reported_orientation = 0
                        reported_angle: int | None = None
                        reported_confidence: float | None = None
                        upright_score: float | None = None
                        turned_score: float | None = None
                        osd = self._osd_reader.DetectOrientationScript()

                        # No text, or Orientation and Script detection failure
                        if osd is None:
                            _log.error(
                                "OSD failed for doc (doc %s, page: %s, "
                                "OCR rectangle: %s)",
                                conv_res.input.file,
                                page_i,
                                ocr_rect_i,
                            )
                            # Skipping if OSD fail when in auto mode, otherwise proceed
                            # to OCR in the hope OCR will succeed while OSD failed
                            if self._auto_script:
                                continue
                        else:
                            reported_orientation = parse_tesseract_orientation(
                                osd["orient_deg"]
                            )
                            reported_angle = reported_orientation
                            orient_conf = osd.get("orient_conf")
                            if orient_conf is not None:
                                reported_confidence = float(orient_conf)
                        if self._auto_script:
                            script = osd["script_name"]
                            lang = osd_script_to_tesseract_code(script)

                            # Check if the detected language is present in the system
                            if lang not in self._tesseract_vocabulary:
                                msg = f"Tesseract detected the script '{script}' and language '{lang}'."
                                msg += " However this language is not installed in your system and will be ignored."
                                _log.warning(msg)
                            else:
                                if lang not in self._script_readers:
                                    import tesserocr

                                    self._script_readers[lang] = (
                                        tesserocr.PyTessBaseAPI(
                                            path=self._reader.GetDatapath(),
                                            lang=lang,
                                            psm=self.options.psm
                                            if self.options.psm is not None
                                            else tesserocr.PSM.AUTO,
                                            init=True,
                                            oem=tesserocr.OEM.DEFAULT,
                                        )
                                    )
                                local_reader = self._script_readers[lang]

                        lines = self._read_lines(local_reader, high_res_image)
                        if reported_orientation != 0:
                            # OSD's confidence is not calibrated across text
                            # density, so read the region turned as well and
                            # keep the better reading.
                            turned_image = high_res_image.rotate(
                                -reported_orientation, expand=True
                            )
                            turned_lines = self._read_lines(local_reader, turned_image)
                            upright_score = reading_score(
                                (text, conf) for _, text, conf in lines
                            )
                            turned_score = reading_score(
                                (text, conf) for _, text, conf in turned_lines
                            )
                            doc_orientation = choose_orientation(
                                reported_orientation, upright_score, turned_score
                            )
                            if doc_orientation != 0:
                                high_res_image = turned_image
                                lines = turned_lines
                        decisions.append(
                            orientation_decision(
                                engine="tesserocr",
                                engine_version=self._engine_version,
                                region=ocr_rect,
                                reported_angle=reported_angle,
                                reported_confidence=reported_confidence,
                                upright_score=upright_score,
                                turned_score=turned_score,
                                applied_angle=doc_orientation,
                            )
                        )

                        cells = []
                        for ix, (box, text, confidence) in enumerate(lines):
                            left, top = box["x"], box["y"]
                            right = left + box["w"]
                            bottom = top + box["h"]
                            bbox = BoundingBox(
                                l=left,
                                t=top,
                                r=right,
                                b=bottom,
                                coord_origin=CoordOrigin.TOPLEFT,
                            )
                            rect = ocr_box_to_bounding_rectangle(
                                bbox,
                                original_offset=ocr_rect,
                                scale=self.scale,
                                orientation=doc_orientation,
                                im_size=high_res_image.size,
                            )
                            cells.append(
                                TextCell(
                                    index=ix,
                                    text=text,
                                    orig=text,
                                    from_ocr=True,
                                    confidence=confidence,
                                    rect=rect,
                                )
                            )

                        # del high_res_image
                        all_ocr_cells.extend(cells)

                    if decisions:
                        page.predictions.ocr_orientation = decisions

                    # Post-process the cells
                    self.post_process_cells(all_ocr_cells, page, conv_res)

                # DEBUG code:
                if settings.debug.visualize_ocr:
                    self.draw_ocr_rects_and_cells(conv_res, page, ocr_rects)

                yield page

    def _read_lines(self, reader, image) -> list[tuple[dict, str, float]]:
        """Each text line of `image`: its box, its text and its confidence (0-1)."""
        reader.SetImage(image)
        boxes = reader.GetComponentImages(self._reader_RIL.TEXTLINE, True)
        lines = []
        for _, box, _, _ in boxes:
            # Set the area of interest. Tesseract uses Bottom-Left for the origin
            reader.SetRectangle(box["x"], box["y"], box["w"], box["h"])
            # Extract text within the bounding box
            text = reader.GetUTF8Text().strip()
            # tesserocr reports 0-100; cell confidences are 0-1
            lines.append((box, text, reader.MeanTextConf() / 100.0))
        return lines

    @classmethod
    def get_options_type(cls) -> Type[OcrOptions]:
        return TesseractOcrOptions
