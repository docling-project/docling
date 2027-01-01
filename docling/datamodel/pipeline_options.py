# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import os
import unicodedata
import warnings
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from docling_core.transforms.serializer.markdown import MarkdownParams
from docling_core.types.doc import PictureClassificationLabel
from docling_core.types.doc.page import TextCellUnit
from pydantic import (
    AnyUrl,
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    SerializeAsAny,
    computed_field,
    field_validator,
    model_validator,
)
from typing_extensions import Self, deprecated

from docling.datamodel import (
    asr_model_specs,
    stage_model_specs,
    vlm_model_specs,
)

# Import the following for backwards compatibility
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.chart_extraction_options import (
    ChartExtractionModelKind,
    ChartExtractionModelOptions,
    ChartExtractionVlmEngineOptions,
)
from docling.datamodel.extraction_options import (
    NU_EXTRACT_2B_TRANSFORMERS,
    ChannelSelection,
    ExtractionPromptStyle,
    ExtractionVlmModelSpec,
    ExtractionVlmOptions,
)
from docling.datamodel.kserve_v2_options import KserveV2OptionsMixin
from docling.datamodel.layout_model_specs import (
    DOCLING_LAYOUT_EGRET_LARGE,
    DOCLING_LAYOUT_EGRET_MEDIUM,
    DOCLING_LAYOUT_EGRET_XLARGE,
    DOCLING_LAYOUT_HERON,
    DOCLING_LAYOUT_HERON_101,
    DOCLING_LAYOUT_V2,
    LayoutModelConfig,
)
from docling.datamodel.object_detection_engine_options import (
    BaseObjectDetectionEngineOptions,
)
from docling.datamodel.picture_classification_options import (
    DocumentPictureClassifierOptions,
)
from docling.datamodel.pipeline_options_asr_model import (
    ApiAsrOptions,
    InlineAsrOptions,
)
from docling.datamodel.pipeline_options_vlm_model import (
    ApiVlmOptions,
    InferenceFramework,
    InlineVlmOptions,
    ResponseFormat,
)
from docling.datamodel.stage_model_specs import (
    ObjectDetectionModelSpec,
    ObjectDetectionStagePresetMixin,
    StagePresetMixin,
    VlmModelSpec,
)
from docling.datamodel.vlm_engine_options import BaseVlmEngineOptions
from docling.datamodel.vlm_model_specs import (
    GRANITE_VISION_4_1_TRANSFORMERS,
    GRANITE_VISION_OLLAMA as granite_vision_vlm_ollama_conversion_options,
    GRANITE_VISION_TRANSFORMERS as granite_vision_vlm_conversion_options,
    SMOLDOCLING_MLX as smoldocling_vlm_mlx_conversion_options,
    SMOLDOCLING_TRANSFORMERS as smoldocling_vlm_conversion_options,
    VlmModelType,
)
from docling.datamodel.vlm_prompts import DocLangTask, doclang_prompt
from docling.models.inference_engines.object_detection.base import (
    ObjectDetectionEngineOptionsMixin,
)
from docling.models.inference_engines.vlm.base import VlmEngineOptionsMixin
from docling.utils.ocr_language import OcrLanguageResolver

_log = logging.getLogger(__name__)


class BaseOptions(BaseModel):
    """Base class for all pipeline option models.

    Every option class in the pipeline configuration hierarchy inherits from
    `BaseOptions`. Subclasses must declare a `kind` ClassVar that serves as
    a discriminator for polymorphic deserialization in Pydantic unions.

    Attributes:
        kind: String discriminator identifying the concrete option type.
            Must be declared as a ``ClassVar[str]`` or
            ``ClassVar[Literal[...]]`` in each subclass.
    """

    kind: ClassVar[str]


class OcrMode(str, Enum):
    r"""
    How to generate the input for the OCR model
    """

    # Force OCR to work on the full page
    FULL_PAGE = "full_page"

    # Layout detections only. No PDF information is needed/used.
    LAYOUT_REGIONS = "layout_regions"

    # Eliminate those clusters that contain exclusively text PDF cells
    PDF_AWARE_LAYOUT_REGIONS = "pdf_aware_layout_regions"

    # Currently DEFAULT is wired to run PDF_AWARE_LAYOUT_REGIONS
    DEFAULT = "default"


class TableFormerMode(str, Enum):
    """Operating modes for TableFormer table structure extraction model.

    Controls the trade-off between processing speed and extraction accuracy.
    Choose based on your performance requirements and document complexity.

    Attributes:
        FAST: Fast mode prioritizes speed over precision. Suitable for simple tables or high-volume
            processing.
        ACCURATE: Accurate mode provides higher quality results with slower processing. Recommended for complex
            tables and production use.
    """

    FAST = "fast"
    ACCURATE = "accurate"


class BaseTableStructureOptions(BaseOptions):
    """Base options for table structure extraction models.

    Serves as the abstract base for all table structure backends. Concrete
    implementations (e.g., `TableStructureOptions` for TableFormer) inherit
    from this class and register their own `kind` discriminator.

    See Also:
        `TableStructureOptions`: Default TableFormer-based implementation.
    """


class TableStructureOptions(BaseTableStructureOptions):
    """Options for the table structure (TableFormer V1)."""

    kind: ClassVar[str] = "docling_tableformer"
    do_cell_matching: Annotated[
        bool,
        Field(
            description=(
                "Enable cell matching to align detected table cells with their content. When enabled, the model "
                "attempts to match table structure predictions with actual cell content for improved accuracy."
            )
        ),
    ] = True
    mode: Annotated[
        TableFormerMode,
        Field(
            description=(
                "Table structure extraction mode. `accurate` provides higher quality results with slower processing, "
                "while `fast` prioritizes speed over precision. Recommended: `accurate` for production use."
            )
        ),
    ] = TableFormerMode.ACCURATE


class TableStructureV2Options(BaseTableStructureOptions):
    """Options for the table structure (TableFormer V2)."""

    kind: ClassVar[str] = "docling_tableformer_v2"
    do_cell_matching: bool = (
        True
        # True:  Matches predictions back to PDF cells. Can break table output if PDF cells
        #        are merged across table columns.
        # False: Let table structure model define the text cells, ignore PDF cells.
    )


class GraniteVisionTableStructureOptions(BaseTableStructureOptions):
    """Options for the table structure model using Granite Vision (VLM-based)."""

    kind: ClassVar[str] = "granite_vision_table"
    scale: Annotated[
        float,
        Field(
            gt=0,
            description=(
                "Render scale for the table crops sent to the model (1.0 = 72 dpi). "
                "Small table text needs a higher scale to be read correctly."
            ),
        ),
    ] = 2.0


class OcrOptions(BaseOptions):
    """Base configuration for Optical Character Recognition engines.

    Defines the common interface shared by all OCR engine implementations.
    Subclasses provide engine-specific parameters while inheriting the shared
    language selection, full-page OCR toggle, and bitmap area threshold.

    See Also:
        `OcrAutoOptions`: Automatic engine selection based on availability.
        `EasyOcrOptions`, `TesseractCliOcrOptions`, `TesseractOcrOptions`,
        `RapidOcrOptions`, `OcrMacOptions`, `NemotronOcrOptions`: Engine-specific
        configurations.
    """

    # Every concrete engine overrides this with its own discriminator
    # The empty default keeps the abstract base instantiable
    kind: ClassVar[str] = ""

    # Whether `lang` is canonicalized, or handed to the engine verbatim
    canonicalize_lang: ClassVar[bool] = True

    mode: Annotated[
        OcrMode,
        Field(
            description="Which document regions to feed as input to the OCR",
            examples=[
                OcrMode.FULL_PAGE,
                OcrMode.LAYOUT_REGIONS,
                OcrMode.PDF_AWARE_LAYOUT_REGIONS,
                OcrMode.DEFAULT,
            ],
        ),
    ] = OcrMode.DEFAULT

    lang: Annotated[
        list[str],
        Field(
            description=(
                "OCR languages, in order of preference."
                " A language is written either as a native code of the OCR engine"
                " (e.g. `deu`, `ch`, `script/Cyrillic`), which is handed to the engine untouched,"
                f" or as a BCP-47 tag prefixed by '{OcrLanguageResolver._ISO_PREFIX}'."
                " A tag is canonicalized to a language-script pair, so `iso:deu`, `iso:ger`,"
                " `iso:de` and `iso:de-DE` are all `iso:de-Latn`."
                " An empty list means the engine's own default, which for Tesseract is per-page"
                " script detection."
                " A language the selected engine has no model for raises an error"
                " rather than falling back silently."
            ),
            examples=[["deu", "eng"], ["iso:zh-Hans"], []],
        ),
    ]

    scale: Annotated[
        float,
        Field(
            description=(
                "Image scale multiplier applied before running OCR. The page is "
                "rendered at 72 DPI times this factor, so the default 3 yields "
                "216 DPI. Lower it when the source image is already high "
                "resolution and upscaling degrades recognition."
            ),
            examples=[1.0, 3.0],
            gt=0.0,
        ),
    ] = 3.0

    replace_broken_text_layer: Annotated[
        bool,
        Field(
            description=(
                "Replace a broken PDF text layer with OCR, page by page. When enabled,"
                " Docling checks the visible text layer of each page. A page whose"
                " text layer is broken, for example from a font whose glyphs were not"
                " mapped to real characters, is read with full-page OCR, and its OCR"
                " text is used instead of its PDF text for that page only. Its"
                " `parse_score` drops to 0 and keeps describing the PDF text layer. A"
                " low `parse_score` alone does not replace a page. Other pages, and"
                " pages without a text layer, keep the usual behavior."
            ),
            examples=[False, True],
        ),
    ] = False

    model_config = ConfigDict(
        validate_assignment=True,
        validate_default=True,
    )

    @field_validator("lang", mode="after")
    @classmethod
    def _canonicalize_lang(cls, value: list[str]) -> list[str]:
        """Rewrite every entry into its canonical form.

        Declared once on the base: pydantic collects field validators by field
        name across the MRO, so it fires for the subclasses that redefine `lang`
        with their own default -- unless they turn `canonicalize_lang` off, which
        leaves `lang` exactly as the user wrote it.
        """
        if not cls.canonicalize_lang:
            return value
        return [
            language.tag()
            for language in OcrLanguageResolver.canonicalize_ocr_languages(value)
        ]

    @model_validator(mode="before")
    @classmethod
    def _accept_force_full_page_ocr(cls, data: Any) -> Any:
        r"""
        Accept the deprecated `force_full_page_ocr` constructor keyword and
        translate it into the `mode` it is an old name for.
        """
        if isinstance(data, dict) and data.pop("force_full_page_ocr", False):
            data["mode"] = OcrMode.FULL_PAGE
        return data

    # Deprecated: superseded by `OcrMode.FULL_PAGE`. Kept for backwards
    # compatibility as a view over `mode`, so the two can never drift apart.
    @computed_field(  # type: ignore[prop-decorator]
        deprecated=(
            "`force_full_page_ocr` is deprecated; set `mode=OcrMode.FULL_PAGE` instead."
        ),
        description="If enabled, a full-page OCR is always applied.",
        examples=[False],
    )
    @property
    def force_full_page_ocr(self) -> bool:
        return self.mode is OcrMode.FULL_PAGE

    @force_full_page_ocr.setter
    def force_full_page_ocr(self, value: bool) -> None:
        if value:
            self.mode = OcrMode.FULL_PAGE


class OcrAutoOptions(OcrOptions):
    """Automatic OCR engine selection based on system availability.

    When this option is used, Docling probes the runtime environment at
    pipeline initialization and selects the first available OCR engine, in
    this order: OcrMac on macOS, Nemotron OCR on Linux with CUDA, RapidOCR
    with onnxruntime, EasyOCR, and RapidOCR with torch. Tesseract is never
    selected automatically; use `TesseractOcrOptions` or
    `TesseractCliOcrOptions` for it. The requested languages are forwarded to
    whichever engine is chosen, and an engine with no model for them is
    skipped in favour of the next candidate.

    Notes:
        `lang` is forwarded to whichever engine is selected. The default empty
        list means "each engine's own default model", so leaving it alone
        reproduces the behaviour of picking that engine by hand. An engine that
        cannot serve the requested language is treated as unavailable and the
        next candidate is probed.
    """

    kind: ClassVar[Literal["auto"]] = "auto"
    lang: Annotated[
        list[str],
        Field(
            description=(
                "OCR languages forwarded to the automatically selected engine. A "
                "bare code is the engine's own, so with no engine picked yet prefer "
                "a BCP-47 tag behind the `iso:` prefix. The default empty list "
                "leaves the choice of model to that engine. Engines with no model "
                "for the requested language are skipped during selection."
            ),
            examples=[[], ["iso:de", "iso:en"]],
        ),
    ] = []


# Inference backends RapidOCR supports
RapidOcrBackend = Literal["onnxruntime", "openvino", "paddle", "torch"]


class RapidOcrOptions(OcrOptions):
    """Configuration for RapidOCR engine with multiple backend support.

    See Also:
        - https://rapidai.github.io/RapidOCRDocs/install_usage/api/RapidOCR/
        - https://rapidai.github.io/RapidOCRDocs/main/install_usage/rapidocr/usage/#__tabbed_3_4
    """

    kind: ClassVar[Literal["rapidocr"]] = "rapidocr"
    lang: Annotated[
        list[str],
        Field(
            description=(
                "Recognition language, written as a PP-OCR code (`ch`, `latin`, "
                "`cyrillic`) or as a BCP-47 tag behind the `iso:` prefix. RapidOCR "
                "runs a single language per run; if more than one is given the "
                "first is used and the rest are ignored with a warning. A tag is "
                "mapped onto a PP-OCR recognizer: PP-OCRv6 covers ~52 languages, "
                "and a language PP-OCR serves only through a script-wide recognizer "
                "routes to PP-OCRv5 (onnxruntime/openvino/paddle) or PP-OCRv4 "
                "(torch). An empty list selects the Simplified Chinese default. "
                "A language the resolved backend cannot serve raises an error "
                "rather than falling back silently. The pre-canonicalization "
                "docling spellings `chinese` and `english` still resolve to `ch` "
                "and `en`, with a warning."
            ),
            examples=[["ch"], ["iso:zh-Hans"], ["cyrillic"]],
        ),
    ] = ["ch"]
    backend: Annotated[
        RapidOcrBackend,
        Field(
            description=(
                "Inference backend for RapidOCR. Options: `onnxruntime` (default, cross-platform), `openvino` (Intel), "
                "`paddle` (PaddlePaddle), `torch` (PyTorch). Choose based on your hardware and available libraries. "
                "Note: for languages outside the PP-OCRv6 set, `torch` is limited to the PP-OCRv4 script models while "
                "the other backends use the wider PP-OCRv5 set (see `lang`)."
            )
        ),
    ] = "onnxruntime"
    model_size: Annotated[
        Literal["tiny", "small", "medium"],
        Field(
            description=(
                "Detection/recognition model size for the PP-OCRv6 backbone. Only affects "
                "languages that resolve to PP-OCRv6 (see `lang`); it has no effect on languages "
                "served by PP-OCRv5/PP-OCRv4, and never affects the classification model. "
                "An unsupported combination (e.g. `tiny` with Japanese) raises "
                "`RapidOcrModelSizeNotSupportedError` rather than falling back silently."
            )
        ),
    ] = "small"
    text_score: Annotated[
        float,
        Field(
            description=(
                "Minimum confidence score for text detection. Text regions with scores below this threshold are "
                "filtered out. Range: 0.0-1.0. Lower values detect more text but may include false positives."
            )
        ),
    ] = 0.5
    use_det: Annotated[
        bool | None,
        Field(
            description="Enable text detection stage. If None, uses RapidOCR default behavior."
        ),
    ] = None
    use_cls: Annotated[
        bool | None,
        Field(
            description="Enable text direction classification stage. If None, uses RapidOCR default behavior."
        ),
    ] = None
    detect_orientation: Annotated[
        bool,
        Field(
            description=(
                "Read an OCR region again at the other three orientations when fewer than half of its "
                "lines are read with confidence, and keep the first orientation that reads well. Unlike "
                "`use_cls`, which flips single text lines by 180 degrees, this also fixes pages turned "
                "by 90 or 270 degrees."
            )
        ),
    ] = False
    use_rec: Annotated[
        bool | None,
        Field(
            description="Enable text recognition stage. If None, uses RapidOCR default behavior."
        ),
    ] = None
    print_verbose: Annotated[
        bool,
        Field(
            description="Enable verbose logging output from RapidOCR for debugging purposes."
        ),
    ] = False
    det_model_path: Annotated[
        str | None,
        Field(
            description="Custom path to text detection model. If None, uses default RapidOCR model."
        ),
    ] = None
    cls_model_path: Annotated[
        str | None,
        Field(
            description="Custom path to text classification model. If None, uses default RapidOCR model."
        ),
    ] = None
    rec_model_path: Annotated[
        str | None,
        Field(
            description="Custom path to text recognition model. If None, uses default RapidOCR model."
        ),
    ] = None
    rec_keys_path: Annotated[
        str | None,
        Field(
            description="Custom path to recognition keys file. If None, uses default RapidOCR keys."
        ),
    ] = None
    rec_font_path: Annotated[
        str | None,
        Field(
            description="Deprecated. Use font_path instead.",
            deprecated=True,
        ),
    ] = None
    font_path: Annotated[
        str | None,
        Field(
            description="Custom path to font file for text rendering in visualization."
        ),
    ] = None
    rapidocr_params: Annotated[
        dict[str, Any],
        Field(
            description=(
                "Additional parameters to pass through to RapidOCR engine. Use this to override or extend "
                "default RapidOCR configuration with engine-specific options."
            )
        ),
    ] = {}
    model_config = ConfigDict(
        extra="forbid",
    )


class NemotronOcrOptions(OcrOptions):
    """Configuration for NVIDIA Nemotron OCR.

    Notes:
        Use the pipeline-level `artifacts_path` to point to pre-downloaded checkpoint artifacts.
    """

    kind: ClassVar[Literal["nemotron-ocr"]] = "nemotron-ocr"
    lang: Annotated[
        list[str],
        Field(
            description=(
                "Recognition language, written as one of nemotron-OCR's own codes "
                "(`english`, `multilingual`) or as a BCP-47 tag behind the `iso:` "
                "prefix. nemotron-OCR-v2 ships two recognizers: `english`, "
                "`iso:en` and an empty list all select the English model, while "
                "`multilingual` and the languages that model covers (`iso:zh-Hans`, "
                "`iso:zh-Hant`, `iso:ja`, `iso:ko`, `iso:ru`) select the "
                "multilingual one. Any other Latin-script language whose alphabet "
                "the English recognizer can spell (`iso:de`, `iso:fr`, `iso:pl`, "
                "`iso:sr-Latn`, ...) is routed to the English model as a best "
                "effort, with a warning: NVIDIA validates none of them. A language "
                "that model cannot spell raises"
            ),
            examples=[["english"], ["multilingual"]],
        ),
    ] = ["english"]
    merge_level: Annotated[
        Literal["word", "sentence", "paragraph"],
        Field(
            description=(
                "Granularity requested from Nemotron OCR. `sentence` is the default "
                "because it maps most directly to Docling OCR cells."
            )
        ),
    ] = "sentence"
    model_config = ConfigDict(
        extra="forbid",
    )
    batch_size: Annotated[
        int,
        Field(
            description=(
                "Number of images within the same page to process. "
                "In practice a batch>1 happens only with PDF inputs with many OCR rectangles."
            )
        ),
    ] = 8


class EasyOcrOptions(OcrOptions):
    """Configuration for EasyOCR engine."""

    kind: ClassVar[Literal["easyocr"]] = "easyocr"
    lang: Annotated[
        list[str],
        Field(
            description=(
                "OCR languages, written as EasyOCR's own codes (`en`, `ch_sim`, "
                "`ang`) or as BCP-47 tags behind the `iso:` prefix. EasyOCR covers "
                "80+ languages and runs several at once, but they must share a "
                "recognition model, so keep the list short and script-consistent. "
                "Each language is routed to the recognition network of its script, "
                "so `ru` reaches the Cyrillic model. EasyOCR has no multilingual "
                "model -- list the languages explicitly."
            ),
            examples=[["en", "es", "fr", "de"], ["ru", "uk"]],
        ),
    ] = ["en", "es", "fr", "de"]
    use_gpu: Annotated[
        bool | None,
        Field(
            description=(
                "Enable GPU acceleration for EasyOCR. If None, automatically detects and uses GPU if available. "
                "Set to False to force CPU-only processing."
            )
        ),
    ] = None
    confidence_threshold: Annotated[
        float,
        Field(
            description=(
                "Minimum confidence score for text recognition. Text with confidence below this threshold is filtered out. "
                "Range: 0.0-1.0. Lower values include more text but may reduce accuracy."
            )
        ),
    ] = 0.5
    model_storage_directory: Annotated[
        str | None,
        Field(
            description=(
                "Directory path for storing downloaded EasyOCR models. If None, uses default EasyOCR cache location. "
                "Useful for offline environments or custom model management."
            )
        ),
    ] = None
    recog_network: Annotated[
        str | None,
        Field(
            description=(
                "Recognition network architecture to use. Options: `standard` (default, balanced), `craft` (higher "
                "accuracy). Different networks may perform better on specific document types."
            )
        ),
    ] = "standard"
    download_enabled: Annotated[
        bool,
        Field(
            description=(
                "Allow automatic download of EasyOCR models on first use. Disable for offline environments "
                "where models must be pre-installed."
            )
        ),
    ] = True
    suppress_mps_warnings: Annotated[
        bool,
        Field(
            description=(
                "Suppress Metal Performance Shaders (MPS) warnings on macOS. Reduces console noise when using "
                "Apple Silicon GPUs with EasyOCR."
            )
        ),
    ] = True
    model_config = ConfigDict(
        extra="forbid",
        protected_namespaces=(),
    )


class TesseractCliOcrOptions(OcrOptions):
    """Configuration for Tesseract OCR via command-line interface."""

    kind: ClassVar[Literal["tesseract"]] = "tesseract"
    lang: Annotated[
        list[str],
        Field(
            description=(
                "OCR languages, written as the stems of the installed tessdata "
                "files (`deu`, `chi_tra`, `script/Cyrillic`, a traineddata file of "
                "your own) or as BCP-47 tags behind the `iso:` prefix, which are "
                "mapped onto those files (`iso:de` becomes `deu`, `iso:zh-Hant` "
                "becomes `chi_tra`). Multiple languages enable multilingual OCR and "
                "are joined in the order given, which Tesseract treats as "
                "preference order. An empty list runs orientation and script "
                "detection per page (requires the `osd` traineddata). Languages "
                "without an installed traineddata file raise at construction time."
            ),
            examples=[["eng", "deu"], ["iso:fr", "iso:de"], []],
        ),
    ] = ["eng", "spa", "fra", "deu"]
    tesseract_cmd: Annotated[
        str,
        Field(
            description=(
                "Command or path to Tesseract executable. Use `tesseract` if in system PATH, or provide full path "
                "for custom installations (e.g., `/usr/local/bin/tesseract`)."
            )
        ),
    ] = "tesseract"
    path: Annotated[
        str | None,
        Field(
            description=(
                "Path to Tesseract data directory containing language files. If None, uses Tesseract's default "
                "TESSDATA_PREFIX location."
            )
        ),
    ] = None
    psm: Annotated[
        int | None,
        Field(
            description=(
                "Page Segmentation Mode for Tesseract. Values 0-13 control how Tesseract segments the page. "
                "Common values: 3 (auto), 6 (uniform block), 11 (sparse text). If None, uses Tesseract default."
            )
        ),
    ] = None
    embed_render_dpi: Annotated[
        bool,
        Field(
            description=(
                "Embed the render resolution (72 * scale DPI) in the images sent to "
                "Tesseract CLI. Set to False to let Tesseract determine the resolution "
                "as in Docling 2.143.0."
            ),
        ),
    ] = True
    model_config = ConfigDict(
        extra="forbid",
    )


class TesseractOcrOptions(OcrOptions):
    """Configuration for Tesseract OCR via Python bindings (tesserocr)."""

    kind: ClassVar[Literal["tesserocr"]] = "tesserocr"
    lang: Annotated[
        list[str],
        Field(
            description=(
                "OCR languages, written as the stems of the installed tessdata "
                "files (`deu`, `chi_tra`, `script/Cyrillic`, a traineddata file of "
                "your own) or as BCP-47 tags behind the `iso:` prefix, which are "
                "mapped onto those files (`iso:de` becomes `deu`, `iso:zh-Hant` "
                "becomes `chi_tra`). Multiple languages enable multilingual OCR and "
                "are joined in the order given, which Tesseract treats as "
                "preference order. An empty list runs orientation and script "
                "detection per page (requires the `osd` traineddata). Languages "
                "without an installed traineddata file raise at construction time."
            ),
            examples=[["eng", "deu"], ["iso:fr", "iso:de"], []],
        ),
    ] = ["eng", "spa", "fra", "deu"]
    path: Annotated[
        str | None,
        Field(
            description=(
                "Path to Tesseract data directory containing language files. If None, uses Tesseract's default "
                "TESSDATA_PREFIX location."
            )
        ),
    ] = None
    psm: Annotated[
        int | None,
        Field(
            description=(
                "Page Segmentation Mode for Tesseract. Values 0-13 control how Tesseract segments the page. "
                "Common values: 3 (auto), 6 (uniform block), 11 (sparse text). If None, uses Tesseract default."
            )
        ),
    ] = None
    model_config = ConfigDict(
        extra="forbid",
    )


class OcrMacOptions(OcrOptions):
    """Configuration for native macOS OCR using Vision framework."""

    kind: ClassVar[Literal["ocrmac"]] = "ocrmac"
    lang: Annotated[
        list[str],
        Field(
            description=(
                "OCR languages, written as the recognition languages the running "
                "macOS reports (`en-US`, `zh-Hans`) or as BCP-47 tags behind the "
                "`iso:` prefix, which are matched against them (`iso:de` becomes "
                "`de-DE`, `iso:pt` becomes `pt-BR`). An empty list hands the choice "
                "to Vision's own automatic behaviour."
            ),
            examples=[["en-US", "de-DE"], ["iso:fr", "iso:de"], []],
        ),
    ] = ["en-US", "es-ES", "fr-FR", "de-DE"]
    recognition: Annotated[
        str,
        Field(
            description=(
                "Recognition accuracy level. Options: `accurate` (higher quality, slower) or `fast` (lower quality, "
                "faster). Choose based on speed vs. accuracy requirements."
            )
        ),
    ] = "accurate"
    framework: Annotated[
        str,
        Field(
            description=(
                "macOS framework to use for OCR. Currently supports `vision` (Apple Vision framework). "
                "Future versions may support additional frameworks."
            )
        ),
    ] = "vision"
    model_config = ConfigDict(
        extra="forbid",
    )


class KserveV2OcrOptions(OcrOptions, KserveV2OptionsMixin):
    """Configuration for KServe v2-based OCR (e.g., Triton Inference Server).

    This OCR engine connects to a remote KServe v2-compatible inference server
    (such as Triton) to perform OCR via gRPC or HTTP. It combines standard OCR
    options with KServe v2 connection settings inherited from KserveV2OptionsMixin.

    The engine handles custom preprocessing (RGB conversion, transpose, batching)
    to match the expected input format of typical OCR models deployed on KServe v2
    endpoints.

    See Also:
        `KserveV2OptionsMixin`: Provides all KServe v2 connection configuration.
        `RapidOcrOptions`: Local OCR engine for comparison.
    """

    kind: ClassVar[Literal["kserve_v2_ocr"]] = "kserve_v2_ocr"

    # The deployed model is the only authority on the languages it serves, and
    # docling cannot inspect it, so `lang` is neither validated nor mapped here.
    canonicalize_lang: ClassVar[bool] = False

    model_name: str = Field(
        default="ocr",
        description="Remote model name registered in the KServe v2 endpoint.",
    )

    lang: Annotated[
        list[str],
        Field(
            description=(
                "List of OCR languages. Note: Language selection depends on the deployed model. "
            ),
            examples=[["english"], ["chinese"]],
        ),
    ] = ["english", "chinese"]

    scale: Annotated[
        float,
        Field(
            description=(
                "Image scale multiplier for OCR processing. Higher values increase resolution "
                "for better text recognition. Default 2.0 converts 72 DPI to 144 DPI."
            ),
            gt=0.0,
        ),
    ] = 2.0

    model_config = ConfigDict(
        extra="forbid",
    )


class PictureDescriptionBaseOptions(BaseOptions):
    """Base configuration for picture description models.

    Provides shared parameters for all picture description backends,
    including batch processing, image scaling, area thresholds, and
    classification-based filtering (allow/deny lists). Concrete
    implementations supply the actual model integration.

    See Also:
        `PictureDescriptionApiOptions`: OpenAI-compatible API backend.
        `PictureDescriptionVlmOptions`: Legacy HuggingFace Transformers
            backend.
        `PictureDescriptionVlmEngineOptions`: New runtime-based backend
            with preset support (recommended).
    """

    # TODO: default should become False in a future release, and this field
    # may be removed entirely once docling-core drops the deprecated
    # `annotations` attribute from DoclingDocument items.
    _keep_deprecated_annotations: bool = True

    batch_size: Annotated[
        int,
        Field(
            ge=1,
            description=(
                "Number of images to process in a single batch during picture description. Higher values improve "
                "throughput but increase memory usage. Adjust based on available GPU/CPU memory."
            ),
        ),
    ] = 8
    scale: Annotated[
        float,
        Field(
            gt=0,
            description=(
                "Scaling factor for image resolution before processing. Higher values (e.g., 2.0) provide more detail "
                "for the vision model but increase processing time and memory. Range: 0.5-4.0 typical."
            ),
        ),
    ] = 2.0
    picture_area_threshold: Annotated[
        float,
        Field(
            description=(
                "Minimum picture area as fraction of page area (0.0-1.0) to trigger description. Pictures smaller than "
                "this threshold are skipped. Use lower values (e.g., 0.01) to describe small images."
            )
        ),
    ] = 0.05
    classification_allow: Annotated[
        list[PictureClassificationLabel] | None,
        Field(
            description=(
                "List of picture classification labels to allow for description. Only pictures classified with these "
                "labels will be processed. If None, all picture types are allowed unless explicitly denied. Use to "
                "focus description on specific image types (e.g., diagrams, charts)."
            )
        ),
    ] = None
    classification_deny: Annotated[
        list[PictureClassificationLabel] | None,
        Field(
            description=(
                "List of picture classification labels to exclude from description. Pictures classified with these "
                "labels will be skipped. If None, no picture types are denied unless not in allow list. Use to "
                "exclude unwanted image types (e.g., decorative images, logos)."
            )
        ),
    ] = None
    classification_min_confidence: Annotated[
        float,
        Field(
            description=(
                "Minimum classification confidence score (0.0-1.0) required for a picture to be processed. Pictures "
                "with classification confidence below this threshold are skipped. Higher values ensure only "
                "confidently classified images are described. Range: 0.0 (no filtering) to 1.0 (maximum confidence)."
            )
        ),
    ] = 0.0


class PictureDescriptionApiOptions(PictureDescriptionBaseOptions):
    """Configuration for API-based picture description services.

    Sends images to an OpenAI-compatible chat completions endpoint for
    description generation. Supports custom headers for authentication,
    configurable timeouts, and concurrent request control.

    Notes:
        Requires ``enable_remote_services=True`` on the parent pipeline
        options to permit external API calls.
    """

    kind: ClassVar[Literal["api"]] = "api"
    url: Annotated[
        AnyUrl,
        Field(
            description=(
                "API endpoint URL for picture description service. Must be OpenAI-compatible chat completions endpoint. "
                "Default points to local server; update for cloud services or custom deployments."
            )
        ),
    ] = AnyUrl("http://localhost:8000/v1/chat/completions")
    headers: Annotated[
        dict[str, str],
        Field(
            description=(
                "HTTP headers to include in API requests. Use for authentication or custom headers required by your API "
                "service."
            ),
            examples=[{"Authorization": "Bearer TOKEN"}],
        ),
    ] = {}
    params: Annotated[
        dict[str, Any],
        Field(
            description=(
                "Additional fields for the JSON body of API requests, for example `model`, `max_completion_tokens` "
                "or `temperature`. They are not sent as URL query parameters. Put query parameters, such as the "
                "`api-version` of Azure OpenAI, in `url`."
            )
        ),
    ] = {}
    timeout: Annotated[
        float,
        Field(
            description=(
                "Maximum time in seconds to wait for API response before timing out. Increase for slow networks or "
                "complex image descriptions. Recommended: 10-60 seconds."
            )
        ),
    ] = 20.0
    concurrency: Annotated[
        int,
        Field(
            description=(
                "Number of concurrent API requests allowed. Higher values improve throughput but may hit API rate limits. "
                "Adjust based on API service quotas and network capacity."
            )
        ),
    ] = 1
    prompt: Annotated[
        str,
        Field(
            description=(
                "Prompt template sent to the vision model for image description. Customize to guide the model's output "
                "style, detail level, or focus."
            ),
            examples=["Provide a technical description of this diagram"],
        ),
    ] = "Describe this image in a few sentences."
    provenance: Annotated[
        str,
        Field(
            description=(
                "Provenance information to track the source or method of picture descriptions. Used for metadata "
                "and auditing purposes in the output document."
            )
        ),
    ] = ""
    usage_response_key: Annotated[
        str | None,
        Field(
            description=(
                "Response JSON key, or dotted path, whose value should be preserved as the raw usage payload "
                "on picture description metadata. The default captures OpenAI-compatible `usage` objects. "
                "Set to None to disable usage payload capture."
            ),
            examples=["usage", "providerUsage", "meta.usage"],
        ),
    ] = "usage"


class PictureDescriptionVlmOptions(PictureDescriptionBaseOptions):
    """Configuration for inline vision-language models for picture description.

    This is the legacy implementation that uses direct HuggingFace Transformers integration.
    For the new runtime-based system with preset support, use PictureDescriptionVlmEngineOptions.
    """

    kind: ClassVar[Literal["vlm"]] = "vlm"
    repo_id: Annotated[
        str,
        Field(
            description=(
                "HuggingFace model repository ID for the vision-language model. "
                "Must be a model capable of image-to-text generation for picture descriptions."
            ),
            examples=[
                "HuggingFaceTB/SmolVLM-256M-Instruct",
                "ibm-granite/granite-vision-3.3-2b",
            ],
        ),
    ]
    prompt: Annotated[
        str,
        Field(
            description=(
                "Prompt template for the vision model. Customize to control description style, detail level, or focus."
            ),
            examples=[
                "What is shown in this image?",
                "Provide a detailed technical description",
            ],
        ),
    ] = "Describe this image in a few sentences."
    generation_config: Annotated[
        dict[str, Any],
        Field(
            description=(
                "HuggingFace generation configuration for text generation. Controls output length, sampling strategy, "
                "temperature, etc. See: "
                "https://huggingface.co/docs/transformers/en/main_classes/text_generation#transformers.GenerationConfig"
            )
        ),
    ] = {"max_new_tokens": 200, "do_sample": False}
    padding_side: Annotated[
        Literal["left", "right"],
        Field(
            description=(
                "Tokenizer padding side used for batched generation. Defaults to left to preserve the legacy "
                "behavior, but can be overridden for models that require right padding."
            )
        ),
    ] = "left"

    @property
    def repo_cache_folder(self) -> str:
        """Return the local cache folder name derived from the HuggingFace repo ID.

        Converts the ``repo_id`` (e.g., ``"org/model"``) to a filesystem-safe
        folder name by replacing ``/`` with ``--``.
        """
        return self.repo_id.replace("/", "--")


class PictureDescriptionVlmEngineOptions(
    StagePresetMixin, VlmEngineOptionsMixin, PictureDescriptionBaseOptions
):
    """Configuration for VLM runtime-based picture description.

    This is the new implementation that uses the pluggable runtime system with preset support.
    Supports all runtime types (Transformers, MLX, API, etc.) through the unified runtime interface.

    Use `from_preset()` to create instances from registered presets.

    Examples:
        # Use preset with default runtime
        options = PictureDescriptionVlmEngineOptions.from_preset("smolvlm")

        # Use preset with runtime override
        from docling.datamodel.vlm_engine_options import MlxVlmEngineOptions, VlmEngineType
        options = PictureDescriptionVlmEngineOptions.from_preset(
            "smolvlm",
            engine_options=MlxVlmEngineOptions(engine_type=VlmEngineType.MLX)
        )
    """

    kind: ClassVar[Literal["picture_description_vlm_engine"]] = (
        "picture_description_vlm_engine"
    )

    model_spec: SerializeAsAny[VlmModelSpec] = Field(
        description="Model specification with runtime-specific overrides"
    )
    prompt: Annotated[
        str,
        Field(
            description=(
                "Prompt template for the vision model. Customize to control description style, detail level, or focus."
            ),
            examples=[
                "What is shown in this image?",
                "Provide a detailed technical description",
            ],
        ),
    ] = "Describe this image in a few sentences."
    generation_config: Annotated[
        dict[str, Any],
        Field(
            description=(
                "Generation configuration for text generation. Controls output length, sampling strategy, "
                "temperature, etc."
            )
        ),
    ] = {"max_new_tokens": 200, "do_sample": False}


# SmolVLM
smolvlm_picture_description = PictureDescriptionVlmOptions(
    repo_id="HuggingFaceTB/SmolVLM-256M-Instruct"
)
"""Pre-configured SmolVLM model options for picture description.

Uses the HuggingFace SmolVLM-256M-Instruct model, a lightweight vision-language model
optimized for generating natural language descriptions of images.
"""

# GraniteVision
granite_picture_description = PictureDescriptionVlmOptions(
    repo_id="ibm-granite/granite-vision-3.3-2b",
    prompt="What is shown in this image?",
)
"""Pre-configured Granite Vision model options for picture description.

Uses IBM's Granite Vision 3.3-2B model with a custom prompt for generating
detailed descriptions of image content.
"""


class NemotronParseOptions(BaseModel):
    """Nemotron 3.5 Parse stages. Single-pass preserves the preset defaults."""

    passes: Literal["single", "double", "triple"] = "single"
    triple_regions: Literal["detector", "union"] = "union"
    crop_batch_size: int = Field(
        default=8, ge=1, description="Maximum crops per engine batch"
    )


class DocLangOptions(BaseModel):
    """What a Granite Docling v2 model extracts from each page."""

    tasks: list[DocLangTask] | None = Field(
        default=None,
        description=(
            "Tasks to do on each page, for example [table, layout]. The model "
            "returns only the requested elements. Without layout the elements have "
            "no bounding boxes. detailed adds picture descriptions. The order has "
            "no effect. None converts the full page."
        ),
    )

    @field_validator("tasks", mode="after")
    @classmethod
    def _unique_non_empty(
        cls, tasks: list[DocLangTask] | None
    ) -> list[DocLangTask] | None:
        if tasks is None:
            return None
        if not tasks:
            raise ValueError(
                "tasks must name at least one task; use None to convert the full page"
            )
        return list(dict.fromkeys(tasks))


class VlmConvertOptions(StagePresetMixin, VlmEngineOptionsMixin, BaseModel):
    """Configuration for VLM-based document conversion.

    This stage uses vision-language models to convert document pages to
    structured formats (DocTags, Markdown, etc.). Supports preset-based
    configuration via StagePresetMixin.

    Examples:
        # Use preset with default runtime
        options = VlmConvertOptions.from_preset("smoldocling")

        # Use preset with runtime override
        from docling.datamodel.vlm_engine_options import ApiVlmEngineOptions, VlmEngineType
        options = VlmConvertOptions.from_preset(
            "smoldocling",
            engine_options=ApiVlmEngineOptions(engine_type=VlmEngineType.API_OLLAMA)
        )
    """

    model_spec: SerializeAsAny[VlmModelSpec] = Field(
        description="Model specification with runtime-specific overrides"
    )

    scale: float = Field(
        default=2.0, description="Image scaling factor for preprocessing"
    )

    max_size: int | None = Field(
        default=None, description="Maximum image dimension (width or height)"
    )

    batch_size: int = Field(
        default=1, description="Batch size for processing multiple pages"
    )

    nemotron_parse: NemotronParseOptions = Field(
        default_factory=NemotronParseOptions,
        description="Multi-pass options for the nemotron_parse_v3_5 response format",
    )

    doclang: DocLangOptions = Field(
        default_factory=DocLangOptions,
        description="Page tasks for presets with the doclang response format",
    )

    force_backend_text: bool = Field(
        default=False, description="Force use of backend text extraction instead of VLM"
    )

    @model_validator(mode="after")
    def _doclang_tasks_need_doclang_model(self) -> "VlmConvertOptions":
        if (
            self.doclang.tasks is not None
            and self.model_spec.response_format != ResponseFormat.DOCLANG
        ):
            raise ValueError(
                "doclang.tasks needs a model with the doclang response format, "
                f"such as granite_docling_v2_2b; {self.model_spec.name} uses "
                f"{self.model_spec.response_format.value}"
            )
        return self

    def page_prompt(self) -> str:
        """The prompt sent with each page image."""
        if self.doclang.tasks is not None:
            return doclang_prompt(self.doclang.tasks)
        return self.model_spec.prompt


class CodeFormulaVlmOptions(StagePresetMixin, VlmEngineOptionsMixin, BaseModel):
    """Configuration for VLM-based code and formula extraction.

    This stage uses vision-language models to extract code blocks and
    mathematical formulas from document images. Supports preset-based
    configuration via StagePresetMixin.

    Examples:
        # Use CodeFormulaV2 preset
        options = CodeFormulaVlmOptions.from_preset("codeformulav2")

        # Use Granite Docling preset
        options = CodeFormulaVlmOptions.from_preset("granite_docling")
    """

    model_spec: SerializeAsAny[VlmModelSpec] = Field(
        description="Model specification with runtime-specific overrides"
    )

    scale: float = Field(
        default=2.0, description="Image scaling factor for preprocessing"
    )

    max_size: int | None = Field(
        default=None, description="Maximum image dimension (width or height)"
    )

    extract_code: bool = Field(default=True, description="Extract code blocks")

    extract_formulas: bool = Field(
        default=True, description="Extract mathematical formulas"
    )

    expansion_factor: float = Field(
        default=0.18,
        ge=0.0,
        description=(
            "Margin added around each code or formula element when it is cropped "
            "from the page, as a fraction of the element's width (left and right) "
            "and height (top and bottom). A wide margin can take in an equation "
            "number or a neighbouring line, which can make the model loop."
        ),
    )

    stop_on_repetition: bool = Field(
        default=True,
        description=(
            "Stop a generation that keeps repeating the same short unit (for "
            "example `\\quad \\quad ...`) instead of running to max_new_tokens, and "
            "remove the repeated tail from the output. Inline engines stop the "
            "looping element early; for API and vLLM engines only the output is "
            "cleaned up."
        ),
    )


# =============================================================================
# PRESET REGISTRATION
# =============================================================================

# Register VlmConvert presets
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_SMOLDOCLING)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_GRANITE_DOCLING)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_GRANITE_DOCLING_V2_500M)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_GRANITE_DOCLING_V2_2B)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_DEEPSEEK_OCR)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_GRANITE_VISION)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_PIXTRAL)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_GOT_OCR)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_PHI4)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_QWEN)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_NANONETS_OCR2)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_NEMOTRON_PARSE_V2)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_NEMOTRON_PARSE_V3_5)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_MINERU2_PRO)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_GEMMA_12B)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_GEMMA_27B)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_DOLPHIN)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_GLMOCR)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_MINICPM_OCR)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_LIGHTONOCR)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_LIGHTONOCR_3_08B)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_LIGHTONOCR_3_4B)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_FALCON_OCR)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_CHANDRA_OCR2)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_SURYA_OCR2_5)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_UNLIMITED_OCR)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_UNLIMITED_OCR2)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_UNLIMITED_OCR2_MLX)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_DOTS_OCR)
VlmConvertOptions.register_preset(stage_model_specs.VLM_CONVERT_DOTS_MOCR)

# Register PictureDescription presets (for new runtime-based implementation)
PictureDescriptionVlmEngineOptions.register_preset(
    stage_model_specs.PICTURE_DESC_SMOLVLM
)
PictureDescriptionVlmEngineOptions.register_preset(
    stage_model_specs.PICTURE_DESC_GRANITE_VISION
)
PictureDescriptionVlmEngineOptions.register_preset(
    stage_model_specs.PICTURE_DESC_PIXTRAL
)
PictureDescriptionVlmEngineOptions.register_preset(stage_model_specs.PICTURE_DESC_QWEN)

# Register CodeFormula presets
CodeFormulaVlmOptions.register_preset(stage_model_specs.CODE_FORMULA_CODEFORMULAV2)
CodeFormulaVlmOptions.register_preset(stage_model_specs.CODE_FORMULA_GRANITE_DOCLING)

# =============================================================================
# MODULE-LEVEL DEFAULTS FOR NEW PRESET SYSTEM
# =============================================================================
# These must be created AFTER preset registration above

# Default VlmConvertOptions using granite_docling_v2_500m preset
_default_vlm_convert_options = VlmConvertOptions.from_preset("granite_docling_v2_500m")
"""Default VLM convert options using granite_docling_v2_500m preset with AUTO_INLINE runtime."""

# Default PictureDescriptionVlmEngineOptions using smolvlm preset
_default_picture_description_options = PictureDescriptionVlmEngineOptions.from_preset(
    "smolvlm"
)
"""Default picture description options using smolvlm preset with AUTO_INLINE runtime."""

# Default picture classification options using document figure classifier preset
_default_picture_classification_options = DocumentPictureClassifierOptions.from_preset(
    "document_figure_classifier_v2"
)
"""Default picture classification options using document_figure_classifier_v2 preset."""

# Default CodeFormulaVlmOptions using codeformulav2 preset
_default_code_formula_options = CodeFormulaVlmOptions.from_preset("codeformulav2")
"""Default code/formula options using codeformulav2 preset with AUTO_INLINE runtime."""

# Default ChartExtractionVlmEngineOptions using granite_vision_v4 preset
_default_chart_extraction_options = ChartExtractionVlmEngineOptions.from_preset(
    "granite_vision_v4"
)
"""Default chart extraction options using granite_vision_v4 with automatic runtime selection."""


# Define an enum for the backend options
class PdfBackend(str, Enum):
    """Available PDF parsing backends for document processing.

    Different backends offer varying levels of text extraction quality, layout
    preservation, and processing speed. Choose based on your document complexity
    and quality requirements.

    Attributes:
        PYPDFIUM2: Standard PDF parser using PyPDFium2 library. Fast and
            reliable for basic text extraction.
        DOCLING_PARSE: Deprecated. Maps to `THREADED_DOCLING_PARSE`.
        THREADED_DOCLING_PARSE: Threaded Docling Parse backend optimized for
            concurrent page parsing in the standard PDF pipeline. This is the
            default and recommended backend for most use cases.
        DLPARSE_V1: Deprecated. Maps to `THREADED_DOCLING_PARSE`.
        DLPARSE_V2: Deprecated. Maps to `THREADED_DOCLING_PARSE`.
        DLPARSE_V4: Deprecated. Maps to `THREADED_DOCLING_PARSE`.
    """

    PYPDFIUM2 = "pypdfium2"
    THREADED_DOCLING_PARSE = "docling_parse"  # we use `docling_parse` as a short hand for the `threaded_docling_parse` (pointing to DoclingThreadedPdfParser). We do not support the single threaded DoclingPdfParser (the original `docling_parse`) from docling-parse!

    # Deprecated - these map to THREADED_DOCLING_PARSE
    DOCLING_PARSE = "_docling_parse"  # deprecated (added _ to name to signal this)
    DLPARSE_V1 = "dlparse_v1"  # deprecated
    DLPARSE_V2 = "dlparse_v2"  # deprecated
    DLPARSE_V4 = "dlparse_v4"  # deprecated


def normalize_pdf_backend(backend: PdfBackend) -> PdfBackend:
    """Normalize deprecated backend enum values to current ones.

    Args:
        backend: The PDF backend enum value to normalize.

    Returns:
        The normalized backend enum value.

    Raises:
        DeprecationWarning: If a deprecated backend value is used.
    """
    import warnings

    deprecated_mapping = {
        PdfBackend.DOCLING_PARSE: PdfBackend.THREADED_DOCLING_PARSE,
        PdfBackend.DLPARSE_V1: PdfBackend.THREADED_DOCLING_PARSE,
        PdfBackend.DLPARSE_V2: PdfBackend.THREADED_DOCLING_PARSE,
        PdfBackend.DLPARSE_V4: PdfBackend.THREADED_DOCLING_PARSE,
    }

    if backend in deprecated_mapping:
        warnings.warn(
            f"PdfBackend.{backend.name} is deprecated; using "
            "PdfBackend.THREADED_DOCLING_PARSE instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        return deprecated_mapping[backend]

    return backend


# Define an enum for the ocr engines
@deprecated(
    "Use get_ocr_factory().registered_kind to get a list of registered OCR engines."
)
class OcrEngine(str, Enum):
    """Available OCR (Optical Character Recognition) engines for text extraction from images.

    Each engine has different characteristics in terms of accuracy, speed, language support,
    and platform compatibility. Choose based on your specific requirements.

    Attributes:
        AUTO: Automatically select the best available OCR engine based on platform and installed libraries.
        EASYOCR: Deep learning-based OCR supporting 80+ languages with GPU acceleration.
        TESSERACT_CLI: Tesseract OCR via command-line interface (requires system installation).
        TESSERACT: Tesseract OCR via Python bindings (tesserocr library).
        OCRMAC: Native macOS Vision framework OCR (Apple platforms only).
        RAPIDOCR: Lightweight OCR with multiple backend options (ONNX, OpenVINO, PaddlePaddle).
    """

    AUTO = "auto"
    EASYOCR = "easyocr"
    TESSERACT_CLI = "tesseract_cli"
    TESSERACT = "tesseract"
    OCRMAC = "ocrmac"
    RAPIDOCR = "rapidocr"


class PipelineOptions(BaseOptions):
    """Base configuration for document processing pipelines.

    Provides the foundational settings shared by every pipeline type:
    document-level timeout, hardware accelerator selection, remote service
    permissions, external plugin control, and model artifact paths. All
    specialized pipeline option classes inherit from this base.

    See Also:
        `ConvertPipelineOptions`: Adds picture classification and description.
        `AsrPipelineOptions`: Audio/speech recognition pipeline.
        `VlmExtractionPipelineOptions`: VLM-based structured extraction.
    """

    document_timeout: Annotated[
        float | None,
        Field(
            description=(
                "Maximum processing time in seconds before aborting document conversion. When exceeded, the pipeline "
                "stops processing and returns partial results with PARTIAL_SUCCESS status. Timeout errors are recorded "
                "in ConversionResult.errors with category=TIMEOUT and descriptive error messages. "
                "Use ConversionResult.has_timeout_errors() to detect timeouts. If None, no timeout is enforced. "
                "Recommended: 90-120 seconds for production systems."
            ),
            examples=[10.0, 20.0],
        ),
    ] = None
    accelerator_options: Annotated[
        AcceleratorOptions,
        Field(
            description=(
                "Hardware acceleration configuration for model inference. Controls GPU device selection, memory "
                "management, and execution optimization settings for layout, OCR, and table structure models."
            )
        ),
    ] = AcceleratorOptions()
    enable_remote_services: Annotated[
        bool,
        Field(
            description=(
                "Allow pipeline to call external APIs or cloud services during processing. Required for API-based "
                "picture description models. Disabled by default for security and offline operation."
            ),
            examples=[False],
        ),
    ] = False
    allow_external_plugins: Annotated[
        bool,
        Field(
            description=(
                "Allow loading external third-party plugins for OCR, layout, table structure, or picture description "
                "models. Enables custom model implementations via plugin system. Disabled by default for security."
            ),
            examples=[False],
        ),
    ] = False
    artifacts_path: Annotated[
        Path | str | None,
        Field(
            description=(
                "Local directory containing pre-downloaded model artifacts (weights, configs). If None, models are "
                "fetched from remote sources on first use. Use `docling-tools models download` to pre-fetch artifacts "
                "for offline operation or faster initialization."
            ),
            examples=["./artifacts", "/tmp/docling_outputs"],
        ),
    ] = None


class ConvertPipelineOptions(PipelineOptions):
    """Base configuration for document conversion pipelines.

    Extends `PipelineOptions` with picture-related features: classification
    (categorizing images by type) and description (generating textual
    captions via vision-language models). Also supports chart data extraction
    from bar, pie, and line charts.

    See Also:
        `PaginatedPipelineOptions`: Adds page image generation for paginated
            formats.
    """

    do_picture_classification: Annotated[
        bool,
        Field(
            description=(
                "Enable picture classification to categorize images by type (photo, diagram, chart, etc.). "
                "Useful for downstream processing that requires image type awareness."
            )
        ),
    ] = False
    picture_classification_options: Annotated[
        DocumentPictureClassifierOptions,
        Field(
            description=(
                "Configuration for picture classification model/runtime. "
                "Supports selecting transformers, onnxruntime, or remote api_kserve_v2 inference engines."
            )
        ),
    ] = _default_picture_classification_options
    do_picture_description: Annotated[
        bool,
        Field(
            description=(
                "Enable automatic generation of textual descriptions for pictures using vision-language models. "
                "Descriptions are added to the document for accessibility and searchability."
            )
        ),
    ] = False
    picture_description_options: Annotated[
        PictureDescriptionBaseOptions,
        Field(
            description=(
                "Configuration for picture description model. Uses new preset system (recommended). "
                "Default: 'smolvlm' preset. Only applicable when `do_picture_description=True`. "
                "Example: PictureDescriptionVlmEngineOptions.from_preset('granite_vision')"
            ),
        ),
    ] = _default_picture_description_options

    do_chart_extraction: Annotated[
        bool,
        Field(
            description=(
                "Enable chart data extraction to convert bar, pie, and line charts into structured tabular data. "
                "Automatically enables picture classification. "
                "Only applicable when `do_chart_extraction=True`."
            )
        ),
    ] = False
    chart_extraction_options: Annotated[
        ChartExtractionVlmEngineOptions,
        Field(
            description=(
                "Configuration for the chart extraction stage. "
                "Use ChartExtractionVlmEngineOptions.from_preset('granite_vision_v4') "
                "(default) or from_preset('granite_vision_v3_3') for the CSV-only model. "
                "Controls which output formats are generated (chart2csv, chart2summary, chart2code)."
            )
        ),
    ] = _default_chart_extraction_options
    do_media_conversion: Annotated[
        bool,
        Field(
            description=(
                "Convert the video and audio files that slides play (PPTX, ODP) with the audio or video "
                "pipeline. The transcript, and the sampled frames of a video, go in the track of each "
                "media object. Needs the `asr` extra and ffmpeg. A linked file "
                "is fetched only when the backend options `enable_remote_fetch` or `enable_local_fetch` "
                "allow it. Only formats that the simple pipeline converts use this option."
            )
        ),
    ] = False
    keep_media: Annotated[
        bool,
        Field(
            description=(
                "Hold the video and audio files that slides play (PPTX, ODP) in the track of each "
                "media object, so that e.g. a DocLang archive stores them. A linked file is fetched "
                "only when the backend options `enable_remote_fetch` or `enable_local_fetch` allow it. "
                "Only formats that the simple pipeline converts use this option."
            )
        ),
    ] = False
    media_asr_options: Annotated[
        InlineAsrOptions,
        Field(
            description=(
                "Speech recognition model for the media files of `do_media_conversion`."
            )
        ),
    ] = asr_model_specs.WHISPER_TINY


class PaginatedPipelineOptions(ConvertPipelineOptions):
    """Configuration for pipelines processing paginated documents.

    Extends `ConvertPipelineOptions` with page-level image generation
    controls for formats that have a concept of discrete pages (PDF, PPTX,
    images). Controls the resolution scaling and whether page/picture images
    are generated during conversion.

    See Also:
        `PdfPipelineOptions`: Full PDF pipeline with OCR, layout, and tables.
        `VlmPipelineOptions`: VLM-based document understanding pipeline.
    """

    images_scale: Annotated[
        float,
        Field(
            description=(
                "Scaling factor for generated images. Higher values produce higher resolution but increase processing time "
                "and storage requirements. Recommended values: 1.0 (standard quality), 2.0 (high resolution), 0.5 (lower "
                "resolution for previews)."
            )
        ),
    ] = 1.0
    generate_page_images: Annotated[
        bool,
        Field(
            description=(
                "Generate rendered page images during extraction. Creates PNG representations of each page for visual "
                "preview, validation, or downstream image-based machine learning tasks."
            )
        ),
    ] = False
    generate_picture_images: Annotated[
        bool,
        Field(
            description=(
                "Extract and save embedded images from the document. Exports individual images (figures, photos, diagrams, "
                "charts) found in the document as separate image files for downstream use."
            )
        ),
    ] = False


class VlmPipelineOptions(PaginatedPipelineOptions):
    """Pipeline configuration for vision-language model based document processing.

    Uses a VLM to understand document pages holistically from rendered page
    images rather than composing results from separate layout, OCR, and
    table-structure models. Page image generation is enabled by default
    since the VLM requires visual input.

    Notes:
        Unlike `PdfPipelineOptions`, this pipeline does not run separate
        layout analysis or OCR stages. Set ``force_backend_text=True`` to
        use the PDF backend's native text instead of VLM-predicted text.
    """

    generate_page_images: Annotated[
        bool,
        Field(
            description=(
                "Generate page images for VLM processing. Required for vision-language models to analyze document pages. "
                "Automatically enabled in VLM pipeline."
            )
        ),
    ] = True
    force_backend_text: Annotated[
        bool,
        Field(
            description=(
                "Force use of backend's native text extraction instead of VLM predictions. When enabled, bypasses VLM "
                "text detection and uses embedded text from the document directly."
            )
        ),
    ] = False
    vlm_options: Annotated[
        VlmConvertOptions | InlineVlmOptions | ApiVlmOptions,
        Field(
            description=(
                "Vision-Language Model configuration for document understanding. Uses new VlmConvertOptions "
                "with preset system (recommended). Legacy InlineVlmOptions/ApiVlmOptions still supported. "
                "Default: 'granite_docling_v2_500m' preset. Example: VlmConvertOptions.from_preset('smoldocling')"
            ),
        ),
    ] = _default_vlm_convert_options


class BaseLayoutOptions(BaseOptions):
    """Base options for document layout analysis models.

    Layout analysis detects the structural regions of a document page
    (text blocks, tables, figures, headers, etc.) and assigns content
    cells to those regions. This base class provides the shared controls
    for empty-cluster retention and cell-assignment skipping.

    See Also:
        `LayoutObjectDetectionOptions`: Default layout options; object-detection
            runtime with preset support.
        `LayoutOptions`: Deprecated predecessor, translated onto the above.
    """

    keep_empty_clusters: Annotated[
        bool,
        Field(
            description=(
                "Retain empty clusters in layout analysis results. When False, clusters without content are removed. "
                "Enable for debugging or when empty regions are semantically important."
            )
        ),
    ] = False
    skip_cell_assignment: Annotated[
        bool,
        Field(
            description=(
                "Skip assignment of cells to table structures during layout analysis. When True, cells are detected "
                "but not associated with tables. Use for performance optimization when table structure is not needed."
            )
        ),
    ] = False
    create_orphan_clusters: Annotated[
        bool,
        Field(
            description=(
                "Create clusters for orphaned elements not assigned to any structure. When True, isolated text or "
                "elements are grouped into their own clusters. Recommended for complete document coverage."
            )
        ),
    ] = True


class LayoutOptions(BaseLayoutOptions):
    """Deprecated. Use `LayoutObjectDetectionOptions` instead.

    Retained so existing code keeps working: it still constructs, still
    selects any of the supported layout models, and is translated onto
    `LayoutObjectDetectionOptions` by the `LayoutModel` shim.

    Notes:
        ``DOCLING_LAYOUT_V2`` is no longer supported and falls back to
        ``DOCLING_LAYOUT_HERON`` with a warning.

        Removing this class also retires `layout_model_specs` (including every
        ``DOCLING_LAYOUT_*`` constant and `LayoutModelConfig`) and the
        `models/stages/layout/layout_model.py` shim, which exist solely to
        serve it.

    Example:
        >>> LayoutObjectDetectionOptions.from_preset("layout_heron_default")
    """

    kind: ClassVar[str] = "docling_layout_default"

    model_spec: Annotated[
        LayoutModelConfig,
        Field(
            description=(
                "Layout model configuration specifying which model to use for document layout analysis. Options include "
                "DOCLING_LAYOUT_HERON (default, balanced), DOCLING_LAYOUT_EGRET_* (higher accuracy), etc."
            )
        ),
    ] = DOCLING_LAYOUT_HERON

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        warnings.warn(
            "LayoutOptions is deprecated and will be removed in a future release. "
            "Use LayoutObjectDetectionOptions, e.g. "
            'LayoutObjectDetectionOptions.from_preset("layout_heron_default").',
            DeprecationWarning,
            stacklevel=2,
        )


class LayoutObjectDetectionOptions(
    ObjectDetectionStagePresetMixin,
    ObjectDetectionEngineOptionsMixin,
    BaseLayoutOptions,
):
    """Options for layout detection using object-detection runtimes.

    The default layout options. Uses the pluggable object-detection engine
    system with preset support via `ObjectDetectionStagePresetMixin`; use
    ``from_preset()`` to create instances from registered model presets.

    Notes:
        The default model is ``layout_heron_default``. For higher accuracy on
        complex documents, consider the ``layout_egret_large`` or
        ``layout_egret_xlarge`` presets.

    Example:
        >>> LayoutObjectDetectionOptions.from_preset("layout_egret_large")
    """

    kind: ClassVar[str] = "layout_object_detection"

    model_spec: ObjectDetectionModelSpec = Field(
        default_factory=lambda: (
            stage_model_specs.OBJECT_DETECTION_LAYOUT_HERON.model_spec.model_copy(
                deep=True
            )
        ),
        description="Object-detection model specification for layout analysis",
    )


LayoutObjectDetectionOptions.register_preset(
    stage_model_specs.OBJECT_DETECTION_LAYOUT_HERON
)
LayoutObjectDetectionOptions.register_preset(
    stage_model_specs.OBJECT_DETECTION_LAYOUT_HERON_101
)
LayoutObjectDetectionOptions.register_preset(
    stage_model_specs.OBJECT_DETECTION_LAYOUT_EGRET_MEDIUM
)
LayoutObjectDetectionOptions.register_preset(
    stage_model_specs.OBJECT_DETECTION_LAYOUT_EGRET_LARGE
)
LayoutObjectDetectionOptions.register_preset(
    stage_model_specs.OBJECT_DETECTION_LAYOUT_EGRET_XLARGE
)


class BaseLayoutPostprocessorOptions(BaseOptions):
    """Algorithm parameters consumed by ``LayoutPostprocessor``.

    These controls drive the post-processing of raw layout clusters
    (cell assignment, empty-cluster handling, orphan-cluster creation).
    They are decoupled from the layout (prediction) options so the
    post-processing stage and the predictor models can evolve
    independently.
    """

    keep_empty_clusters: Annotated[
        bool,
        Field(
            description=(
                "Retain empty clusters in layout analysis results. When False, clusters without content are removed."
            )
        ),
    ] = False
    skip_cell_assignment: Annotated[
        bool,
        Field(
            description=(
                "Skip assignment of cells to clusters during layout post-processing. When True, cells are detected "
                "but not associated with clusters."
            )
        ),
    ] = False
    create_orphan_clusters: Annotated[
        bool,
        Field(
            description=(
                "Create clusters for orphaned elements not assigned to any structure."
            )
        ),
    ] = True


class LayoutPostprocessorOptions(BaseLayoutPostprocessorOptions):
    """Stage options for ``LayoutPostprocessingModel``.

    Extends the algorithm parameters with the stage-level toggle
    ``run_postprocessor``. When disabled, the stage only computes the
    layout confidence score and leaves the raw clusters untouched
    (used by the table-crops layout model).
    """

    kind: ClassVar[str] = "layout_postprocessor"
    run_postprocessor: Annotated[
        bool,
        Field(
            description=(
                "Run the layout post-processor. When False, raw clusters are passed through unchanged and only the "
                "layout confidence score is computed."
            )
        ),
    ] = True


class AsrPipelineOptions(PipelineOptions):
    """Configuration options for the Automatic Speech Recognition (ASR) pipeline.

    This pipeline processes audio files and converts speech to text using Whisper-based models.
    Supports various audio formats (MP3, WAV, FLAC, etc.) and video files with audio tracks.
    """

    asr_options: Annotated[
        InlineAsrOptions | ApiAsrOptions,
        Field(
            description=(
                "Automatic Speech Recognition (ASR) model configuration for audio transcription. Specifies which "
                "ASR model to use (e.g., Whisper variants) and model-specific parameters for speech-to-text conversion. "
                "Use `ApiAsrOptions` (with `enable_remote_services=True`) to transcribe with an OpenAI-compatible "
                "server instead of a model loaded in this process."
            )
        ),
    ] = asr_model_specs.WHISPER_TINY
    keep_media: Annotated[
        bool,
        Field(
            description=(
                "Reference the input file as the audio (or video) of the transcript "
                "track, so that e.g. a DocLang archive stores it. The document then "
                "holds the input's local path. Only file inputs are supported; for a "
                "stream, no media is kept."
            )
        ),
    ] = False


from docling.utils.video_frame_sampling import VideoFrameSamplingMode  # noqa: E402


class VideoPipelineOptions(PipelineOptions):
    """Configuration options for the video pipeline.

    Controls ASR transcription, frame sampling strategy, and optional
    scene description for video documents.

    Recommended configs by use case:
      - Business meetings:  frame_sampling_mode=SCENE_CHANGE, scene_change_prominence=0.03
      - Lecture recordings: frame_sampling_mode=SCENE_CHANGE, cuts_per_minute=2.0
      - General video:      frame_sampling_mode=FIXED_INTERVAL, frame_interval_seconds=10.0
    """

    asr_options: Annotated[
        InlineAsrOptions | ApiAsrOptions,
        Field(description="ASR model configuration for the video audio track."),
    ] = asr_model_specs.WHISPER_TINY
    keep_media: Annotated[
        bool,
        Field(
            description=(
                "Reference the input file as the video of the track, so that e.g. a "
                "DocLang archive stores it. The document then holds the input's local "
                "path. Only file inputs are supported; for a stream, no media is kept."
            )
        ),
    ] = False

    frame_sampling_mode: Annotated[
        VideoFrameSamplingMode,
        Field(description="How representative video frames are selected."),
    ] = VideoFrameSamplingMode.FIXED_INTERVAL

    frame_interval_seconds: Annotated[
        float,
        Field(gt=0, description="Fixed frame sampling interval in seconds."),
    ] = 10.0

    scene_change_prominence: Annotated[
        float | None,
        Field(
            default=None,
            ge=0,
            description="Prominence for local peak detection. None = auto-calibrate.",
        ),
    ] = None

    scene_change_probe_fps: Annotated[
        float,
        Field(gt=0, description="Low frame rate used for scene-change probing."),
    ] = 1.0

    min_scene_duration_seconds: Annotated[
        float,
        Field(ge=0, description="Minimum duration before accepting a new scene."),
    ] = 2.0

    max_sampled_frames: Annotated[
        int | None,
        Field(
            default=200,
            gt=0,
            description=(
                "Maximum number of frames sampled per video; sampling stops once it "
                "is reached. The default of 200 bounds memory and output size "
                "(about 33 minutes at the default 10 s interval). Set to None for "
                "no limit."
            ),
        ),
    ] = 200

    scene_change_smooth_window: Annotated[
        int,
        Field(
            default=2,
            ge=0,
            description=(
                "Smoothing window (in frames) applied when detecting scene-change peaks. "
                "Higher values produce smoother detection."
            ),
        ),
    ] = 2

    cuts_per_minute: Annotated[
        float | None,
        Field(
            default=None,
            gt=0,
            description=(
                "Optional target density of cuts per minute for scene-change sampling. "
                "If set, the sampler will aim to produce approximately this many cuts per minute."
            ),
        ),
    ] = None

    generate_frame_images: Annotated[
        bool,
        Field(
            default=True,
            description=(
                "When True, representative frames are sampled and embedded in the "
                "output DoclingDocument as picture items."
            ),
        ),
    ] = True

    enable_diarization: Annotated[
        bool,
        Field(
            default=False,
            description=("Enable speaker diarization on audio tracks when available."),
        ),
    ] = False


class VlmExtractionPipelineOptions(PipelineOptions):
    """Options for VLM-based structured information extraction pipeline.

    Configures a pipeline that uses a vision-language model (default:
    NuExtract-2B) to extract structured data fields from document images.
    Unlike `VlmPipelineOptions` which converts pages to document format,
    this pipeline targets extraction of specific entities or key-value pairs.

    The model spec, prompt style, and channel capability travel with
    ``vlm_options`` (an ``ExtractionVlmOptions``); the engine type selects the
    execution path. Use a preset for the common case::

        ExtractionVlmOptions.from_preset("nuextract_2b")   # or "granite_vision_4_1"

    Named specs: ``NU_EXTRACT_2B_TRANSFORMERS`` (default),
    ``GRANITE_VISION_4_1_TRANSFORMERS``, ``GRANITE_VISION_4_1_API``,
    ``NU_EXTRACT_API``.

    Deprecated: passing a plain ``InlineVlmOptions`` as ``vlm_options`` together
    with the pipeline-level ``extraction_prompt_style`` field (the previous
    release's shape) still works but warns and will be unsupported in a future
    release.
    """

    vlm_options: Annotated[
        ExtractionVlmOptions,
        Field(
            description=(
                "VLM configuration for structured extraction: an "
                "`ExtractionVlmOptions` pairing a model spec (repo, prompt style, "
                "channel capability) with an engine (local transformers or a "
                "remote OpenAI-conformant endpoint; the latter requires "
                "`enable_remote_services=True`)."
            )
        ),
    ] = NU_EXTRACT_2B_TRANSFORMERS

    extraction_prompt_style: Annotated[
        ExtractionPromptStyle | None,
        Field(
            description=(
                "Deprecated. Only consulted when `vlm_options` is a legacy plain "
                "`InlineVlmOptions`; the prompt style now lives on the model spec. "
                "Will be removed in a future release."
            )
        ),
    ] = None

    input_channels: Annotated[
        ChannelSelection,
        Field(
            description=(
                "Which payload channel(s) to send the model. `AUTO` uses "
                "the page image if the format has one, otherwise the document text. "
                "`IMAGE` / `TEXT` force a single channel (requesting one a format "
                "cannot provide is a loud error). `IMAGE_AND_TEXT` is an explicit "
                "opt-in and never chosen by `AUTO`."
            )
        ),
    ] = ChannelSelection.AUTO

    markdown_params: Annotated[
        MarkdownParams | None,
        Field(
            description=(
                "docling-core markdown serialization options for the text channel "
                "of serialized formats (DOCX, HTML). `None` uses convert's defaults. "
                "Ignored for Markdown input, which passes through as-is."
            )
        ),
    ] = None

    strip_schema_annotations: Annotated[
        bool,
        Field(
            description=(
                "Remove the annotations `title`, `description`, `examples`, "
                "`default` and `$comment` from the `json_schema` text that a "
                "generic chat model gets in its prompt. The validation always "
                "uses the full schema. Use it to limit caller text in the prompt."
            )
        ),
    ] = False

    @model_validator(mode="before")
    @classmethod
    def _coerce_legacy_vlm_options(cls, data):
        """Adapt deprecated flat extraction options."""
        if not isinstance(data, dict):
            return data
        vlm = data.get("vlm_options")
        if vlm is None or isinstance(vlm, ExtractionVlmOptions):
            return data

        if isinstance(vlm, dict) and vlm.get("kind") == "inline_model_options":
            vlm = InlineVlmOptions.model_validate(vlm)

        style = data.get("extraction_prompt_style") or ExtractionPromptStyle.NUEXTRACT
        if isinstance(vlm, InlineVlmOptions):
            warnings.warn(
                "Passing a plain InlineVlmOptions as `vlm_options` (with "
                "`extraction_prompt_style`) is deprecated and will be unsupported "
                "in a future release. Use ExtractionVlmOptions.from_preset(...) or "
                "one of the named extraction specs.",
                DeprecationWarning,
                stacklevel=2,
            )
            data = {
                **data,
                "vlm_options": ExtractionVlmOptions.from_legacy_inline_options(
                    vlm, style
                ),
            }
        return data

    @model_validator(mode="after")
    def _validate_channel_capability(self) -> "VlmExtractionPipelineOptions":
        """Reject channel choices unsupported by the model."""
        spec = self.vlm_options.model_spec
        channel = self.input_channels
        if channel in (ChannelSelection.IMAGE, ChannelSelection.IMAGE_AND_TEXT):
            if not spec.accepts_image:
                raise ValueError(
                    f"input_channels={channel.value} but model '{spec.name}' does "
                    f"not accept an image payload."
                )
        if channel in (ChannelSelection.TEXT, ChannelSelection.IMAGE_AND_TEXT):
            if not spec.accepts_text:
                raise ValueError(
                    f"input_channels={channel.value} but model '{spec.name}' does "
                    f"not accept a text payload."
                )
        return self


# Keyword families of the heading numbering signal, highest hierarchy level first.
NUMBERING_KEYWORD_FAMILIES: tuple[str, ...] = (
    "part",  # PART I / TITLE I / BOOK I
    "chapter",  # CHAPTER 1
    "division",  # DIVISION I / Division 1 / Division A
    "subdivision",  # SUBDIVISION A / Subdivision a
    "article",  # ARTICLE 1 / SECTION 1 / Clause / § 1
)
# Numeral schemes, which follow the keyword families. ``dotted`` shares the ``arabic``
# rank and is ordered below it by its segment depth (1.1 below 1.).
NUMBERING_NUMERAL_SCHEMES: tuple[str, ...] = (
    "roman_u",  # I. II. III.
    "arabic",  # 1. 2. 3.  (and dotted 1.1, 1.1.1 by depth)
    "alpha_u",  # A. B. C.
    "alpha_l",  # (a) (b) (c)
    "roman_l",  # (i) (ii) (iii)
)
DEFAULT_NUMBERING_SCHEMES: tuple[str, ...] = (
    NUMBERING_KEYWORD_FAMILIES + NUMBERING_NUMERAL_SCHEMES
)


class HeadingHierarchyOptions(BaseModel):
    """Options for inferring section-header levels in the PDF/image pipeline.

    The layout model only flags regions as ``SECTION_HEADER`` without a level, so every
    heading produced by the PDF path defaults to ``level=1`` and the document hierarchy is
    flattened. When ``enabled``, :class:`HeadingHierarchyModel` runs right after the
    reading-order model and assigns ``SectionHeaderItem.level`` from (in precedence order)
    PDF bookmarks/ToC, numbering and font style. The step changes heading levels and may
    promote a heading mis-classified as a list-item when it confidently matches a bookmark;
    with ``demote_unmatched_headings`` it may also demote headings that a complete outline
    does not list. Otherwise it never adds, removes or reorders items, and headings for which
    no signal applies keep their current level.

    Notes:
        - ``use_bookmarks`` reads the PDF outline surfaced on ``ConversionResult._pdf_outline``.
          When a bookmark confidently matches a detected heading it is authoritative; entries
          that match nothing fall back to numbering/style, so partial/noisy outlines never
          degrade the numbering result (except with ``demote_unmatched_headings``).
        - ``use_style`` reads the text lines of the headings from the parsed PDF cells. The PDF
          pipeline keeps those lines until the heading-hierarchy step has run, so
          ``PdfPipelineOptions.generate_parsed_pages`` is not needed.
        - ``demote_unmatched_headings`` compares the headings with the body text, so with it the
          PDF pipeline keeps all text lines of each page (not the characters or words) until the
          heading-hierarchy step has run. Without parsed pages, no heading is demoted.
    """

    enabled: Annotated[
        bool,
        Field(
            description=(
                "Enable inference of section-header levels for the PDF/image pipeline. When "
                "disabled (default), all detected headings remain at level 1 (unchanged "
                "behavior)."
            )
        ),
    ] = False
    use_bookmarks: Annotated[
        bool,
        Field(
            description=(
                "Use the PDF bookmarks / table-of-contents (when present) as the authoritative "
                "heading signal. Bookmarks are fuzzily matched to detected headings by title "
                "and page; confident matches win over numbering and style, and a confidently "
                "matched list-item is promoted to a heading. Unmatched entries fall back to "
                "numbering/style."
            )
        ),
    ] = True
    use_numbering: Annotated[
        bool,
        Field(
            description=(
                "Use legal/outline numbering (e.g. PART I -> 1. -> 1.1 -> (a) -> (i), Roman "
                "vs Arabic numerals) as the primary signal for headings without a bookmark match."
            )
        ),
    ] = True
    use_style: Annotated[
        bool,
        Field(
            description=(
                "Use the visual style of the heading (font size, and with `use_font_style` also "
                "weight, slant and letter case) as a fallback for headings without recognizable "
                "numbering. Such a heading is placed relative to the numbered headings: it takes "
                "the level of the numbered headings that have its style, or the upper of two "
                "numbering levels when its style falls between theirs."
            )
        ),
    ] = True
    use_font_style: Annotated[
        bool,
        Field(
            description=(
                "Refine the style fallback with the font weight and slant read from the embedded "
                "PDF font names, plus all-caps detection, so that headings sharing a font size "
                "are still ranked (bold above regular, upright above italic, all-caps above "
                "mixed case). Ignored when `use_style` is disabled; font names that carry no "
                "recognizable styling fall back to font size alone."
            )
        ),
    ] = True
    style_size_tolerance: Annotated[
        float,
        Field(
            ge=0.0,
            le=1.0,
            description=(
                "Relative difference below which two heading font sizes are treated as one size "
                "by the style fallback. The size of a heading is measured from its cells, so the "
                "same font measures a little taller on a heading that has descenders; without "
                "this tolerance such headings would land on different levels. Higher = more "
                "sizes collapse into one level."
            ),
        ),
    ] = 0.05
    numbering_schemes: Annotated[
        list[str] | None,
        Field(
            description=(
                "Optional override of the numbering-scheme precedence (highest level first). "
                "Known schemes: 'part', 'chapter', 'division', 'subdivision', 'article', "
                "'roman_u', 'arabic', 'alpha_u', 'alpha_l', 'roman_l', plus any family that "
                "`numbering_keywords` defines. When None, a default legal/regulatory ordering "
                "is used."
            )
        ),
    ] = None
    numbering_keywords: Annotated[
        dict[str, list[str]],
        Field(
            description=(
                "Extra keyword markers for the numbering signal, as a mapping from a scheme "
                "family to its words, for documents that are not in English. A key is one of "
                "'part', 'chapter', 'division', 'subdivision', 'article', or a new family "
                "name that `numbering_schemes` must then list. A word given here replaces "
                "the built-in family of that word. Matching ignores letter case. Words in "
                "'division' and 'subdivision' count only when an enumerator follows; words "
                "in every other family also count when they stand alone. Write the dot of "
                "an abbreviation as part of the word ('art.'). Empty by default."
            ),
            examples=[
                {"chapter": ["rozdział"], "article": ["art.", "artykuł"]},
            ],
        ),
    ] = {}
    numbering_number_words: Annotated[
        list[str],
        Field(
            description=(
                "Extra number words that count as the enumerator after a keyword marker, in "
                "addition to the English ones ('one', 'first', ...). For example "
                "['pierwszy', 'drugi'] lets 'DZIAŁ PIERWSZY' count as a marker. Matching "
                "ignores letter case. Empty by default."
            ),
            examples=[["premier", "deuxième"]],
        ),
    ] = []
    max_level: Annotated[
        int,
        Field(
            ge=1,
            le=100,
            description="Maximum heading level to assign. Deeper levels are clamped.",
        ),
    ] = 6
    bookmark_match_threshold: Annotated[
        float,
        Field(
            ge=0.0,
            le=1.0,
            description=(
                "Minimum normalized title-similarity (0..1) for a bookmark to be considered a "
                "match to a detected heading/list-item. Below this, the bookmark is ignored and "
                "the heading falls back to numbering/style. Higher = stricter."
            ),
        ),
    ] = 0.8
    demote_unmatched_headings: Annotated[
        bool,
        Field(
            description=(
                "When the PDF bookmarks look complete, demote detected section headers that "
                "match no bookmark to plain text, except standard unnumbered headings "
                "(Abstract, Keywords, Acknowledgements, References, Bibliography, Appendix). "
                "The outline counts as complete only when it has more than one level, every "
                "detected dotted-numbered heading (e.g. '2.1 ...') matches a bookmark, at least "
                "half of the detected headings match a bookmark, and no two of the headings to "
                "demote share a heading-like font style (larger than body text, bold, or in a "
                "font face other than the body text's); otherwise nothing is demoted. Requires "
                "`use_bookmarks`."
            )
        ),
    ] = False

    @field_validator("numbering_keywords", mode="after")
    @classmethod
    def _validate_numbering_keywords(
        cls, value: dict[str, list[str]]
    ) -> dict[str, list[str]]:
        reserved = {*NUMBERING_NUMERAL_SCHEMES, "dotted"}
        owner: dict[str, str] = {}
        cleaned: dict[str, list[str]] = {}
        for family, words in value.items():
            if not family.strip():
                raise ValueError("numbering_keywords has an empty family name")
            if family in reserved:
                raise ValueError(
                    f"numbering_keywords cannot add words to the numeral scheme {family!r}"
                )
            cleaned[family] = [word.strip() for word in words]
            for word in cleaned[family]:
                if not word:
                    raise ValueError(
                        f"numbering_keywords[{family!r}] contains an empty word"
                    )
                key = unicodedata.normalize("NFC", word).casefold()
                if owner.setdefault(key, family) != family:
                    raise ValueError(
                        f"numbering_keywords lists {word!r} in the families "
                        f"{owner[key]!r} and {family!r}"
                    )
        return cleaned

    @field_validator("numbering_number_words", mode="after")
    @classmethod
    def _validate_numbering_number_words(cls, value: list[str]) -> list[str]:
        cleaned = [word.strip() for word in value]
        if not all(cleaned):
            raise ValueError("numbering_number_words contains an empty word")
        return cleaned

    @model_validator(mode="after")
    def _validate_keyword_families_are_ordered(self) -> Self:
        known = {*NUMBERING_KEYWORD_FAMILIES, *(self.numbering_schemes or ())}
        unplaced = [family for family in self.numbering_keywords if family not in known]
        if unplaced:
            raise ValueError(
                f"numbering_keywords defines the new families {unplaced}; list them in "
                "numbering_schemes to give them a place in the hierarchy"
            )
        return self


class ScriptPositionOptions(BaseModel):
    """Options for recovering superscript and subscript text in the PDF pipeline.

    When ``enabled``, characters drawn smaller than their line and raised or lowered against
    it (footnote markers, "1st", "mc2", "H2O") are marked with ``formatting.script``. A text
    item holding them keeps its place, and its text moves into an inline group of runs.

    Notes:
        - Character positions are read with pypdfium2 whichever backend parsed the page; the
          step is skipped with a warning when pypdfium2 is not installed.
        - Body text, list items and footnotes are handled; headings, captions, tables, code,
          formulas, OCR text and invisible text (such as an OCR layer over a scan) are left
          unchanged.
    """

    enabled: Annotated[
        bool,
        Field(
            description=(
                "Enable recovery of superscript and subscript text for the PDF pipeline. "
                "When disabled (default), raised and lowered text stays part of its plain "
                "text item (unchanged behavior)."
            )
        ),
    ] = False


class TableContinuationOptions(BaseModel):
    """Options for merging tables that continue across a page break.

    Table detection works one page at a time, so a table that runs over a page break comes out
    as one ``TableItem`` per page. When ``enabled``, :class:`TableContinuationModel` runs right
    after the reading-order model and joins a table into the table right before it when the two
    are on consecutive pages with nothing in between, have the same columns, and the left edges
    of their columns line up. The merged table has one ``prov`` entry per page, and its cells
    keep their bounding boxes in the coordinates of the page they came from.
    """

    enabled: Annotated[
        bool,
        Field(
            description=(
                "Merge tables that continue across a page break into one table. When disabled "
                "(default), each page fragment stays a separate table (unchanged behavior)."
            )
        ),
    ] = False
    max_column_shift: Annotated[
        float,
        Field(
            ge=0.0,
            le=1.0,
            description=(
                "Largest allowed shift of a column's left edge between two fragments, as a "
                "fraction of the page width. Higher values merge more tables but risk joining "
                "two different tables that happen to sit on consecutive pages."
            ),
        ),
    ] = 0.02
    repair_split_rows: Annotated[
        bool,
        Field(
            description=(
                "Join a record that the page break cut in two. The first row of a continuation "
                "is appended to the last row of the previous fragment when its leading column "
                "is empty and the leading column of that last row is filled."
            )
        ),
    ] = True


class PdfPipelineOptions(PaginatedPipelineOptions):
    """Configuration options for the PDF document processing pipeline.

    Notes:
        - Enabling multiple features (OCR, table structure, formulas) increases the processing time significantly.
            Enable only necessary features for your use case.
        - For production systems processing large document volumes, implement a timeout protection (for instance, 90-120
            seconds via `document_timeout` parameter).
        - OCR requires a system installation of engines (Tesseract, EasyOCR). Verify the installation before enabling
            OCR via `do_ocr=True`.
        - RapidOCR has known issues with read-only filesystems (e.g., Databricks). Consider Tesseract or alternative
            backends for distributed systems.

    See Also:
        - `examples/pipeline_options_advanced.py`: Comprehensive configuration examples.
    """

    do_table_structure: Annotated[
        bool,
        Field(
            description=(
                "Enable table structure extraction and reconstruction. Detects table regions, extracts cell content with "
                "row/column relationships, and reconstructs the logical table structure for downstream processing."
            )
        ),
    ] = True
    extract_form_fields: Annotated[
        bool,
        Field(
            description=(
                "Extract native interactive PDF widgets (AcroForm) as format-neutral fillable field values, "
                "each with a field key from printed text associated by page geometry: text in or beside "
                "its cell, or a whole paragraph that inlines the widget. A widget in a detected table goes "
                "into its table cell, keyed only by text printed in that same cell; row and column "
                "headers are not used as keys or hints. Requires the docling-parse backend, which supplies "
                "page widgets; table cells need table structure. Raw widget metadata remains available only "
                "on retained parsed pages. Scanned or flattened forms and backends without page widgets are "
                "unaffected."
            )
        ),
    ] = False
    form_field_keying: Annotated[
        Literal["geometric", "classifier"],
        Field(
            description=(
                "How extract_form_fields chooses the key of each widget outside detected tables. "
                "'classifier' (default): a gradient-boosted tree model, evaluated with numpy on the "
                "CPU, scores geometric key candidates together with candidates from the page's words "
                "(a part of a text line, stacked lines, a caption along the row, a column header) and "
                "keeps the best per widget. Its model is downloaded from Hugging Face (docling-project/"
                "docling-form-field-classifier), or read from artifacts_path. 'geometric': a small "
                "integer program over the geometric candidates, with no model. Widgets in detected "
                "tables are keyed from their own cell in both modes, and a page without word cells "
                "uses 'geometric'."
            )
        ),
    ] = "classifier"
    do_ocr: Annotated[
        bool,
        Field(
            description=(
                "Enable Optical Character Recognition for scanned or image-based PDFs. Replaces or supplements "
                "programmatic text extraction with OCR-detected text. Required for scanned documents with no embedded "
                "text layer. Note: OCR significantly increases processing time."
            )
        ),
    ] = True
    do_code_enrichment: Annotated[
        bool,
        Field(
            description=(
                "Enable specialized processing for code blocks. Applies code-aware OCR and formatting to improve accuracy "
                "of programming language snippets, terminal output, and structured code content."
            )
        ),
    ] = False
    do_formula_enrichment: Annotated[
        bool,
        Field(
            description=(
                "Enable mathematical formula recognition and LaTeX conversion. Uses specialized models to detect and "
                "extract mathematical expressions, converting them to LaTeX format for accurate representation."
            )
        ),
    ] = False
    force_backend_text: Annotated[
        bool,
        Field(
            description=(
                "Force use of PDF backend's native text extraction instead of layout model predictions. When enabled, "
                "bypasses the layout model's text detection and uses the embedded text from the PDF file directly. Useful "
                "for PDFs with reliable programmatic text layers."
            )
        ),
    ] = False
    table_structure_options: Annotated[
        BaseTableStructureOptions,
        Field(
            description=(
                "Configuration for table structure extraction. Controls table detection accuracy, cell matching behavior, "
                "and table formatting. Only applicable when `do_table_structure=True`."
            )
        ),
    ] = TableStructureOptions()
    ocr_options: Annotated[
        OcrOptions,
        Field(
            description=(
                "Configuration for OCR engine. Specifies which OCR engine to use (Tesseract, EasyOCR, RapidOCR, etc.) "
                "and engine-specific settings. Only applicable when `do_ocr=True`."
            )
        ),
    ] = OcrAutoOptions()
    layout_options: Annotated[
        BaseLayoutOptions,
        Field(
            description=(
                "Configuration for document layout analysis model. Controls layout detection behavior including cluster "
                "creation for orphaned elements, cell assignment to table structures, and handling of empty regions. "
                "Specifies which layout model to use (default: Heron)."
            )
        ),
    ] = Field(default_factory=LayoutObjectDetectionOptions)
    code_formula_options: Annotated[
        CodeFormulaVlmOptions,
        Field(
            description=(
                "Configuration for code and formula extraction using VLM. Uses new preset system (recommended). "
                "Default: 'default' preset. Only applicable when `do_code_enrichment=True` or `do_formula_enrichment=True`. "
                "Example: CodeFormulaVlmOptions.from_preset('granite_vision')"
            ),
        ),
    ] = _default_code_formula_options
    images_scale: Annotated[
        float,
        Field(
            description=(
                "Scaling factor for generated images. Higher values produce higher resolution but increase processing time "
                "and storage requirements. Recommended values: 1.0 (standard quality), 2.0 (high resolution), 0.5 (lower "
                "resolution for previews)."
            )
        ),
    ] = 1.0
    generate_page_images: Annotated[
        bool,
        Field(
            description=(
                "Generate rendered page images during extraction. Creates PNG representations of each page for visual "
                "preview, validation, or downstream image-based machine learning tasks."
            )
        ),
    ] = False
    generate_picture_images: Annotated[
        bool,
        Field(
            description=(
                "Extract and save embedded images from the PDF. Exports individual images (figures, photos, diagrams, "
                "charts) found in the document as separate image files for downstream use."
            )
        ),
    ] = False
    use_embedded_picture_images: Annotated[
        bool,
        Field(
            description=(
                "Use a directly extracted embedded PDF image for a picture when its region contains exactly one safe "
                "image. Falls back to the rendered page crop for all other cases."
            )
        ),
    ] = False
    generate_table_images: Annotated[
        bool,
        Field(
            deprecated=(
                "This field is deprecated. Use `generate_page_images=True` and call `TableItem.get_image()` to extract "
                "table images from page images."
            )
        ),
    ] = False
    generate_parsed_pages: Annotated[
        bool,
        Field(
            description=(
                "Retain intermediate parsed page representations after processing. When enabled, keeps detailed page-level "
                "parsing data structures for debugging or advanced post-processing. Increases memory usage. Automatically "
                "disabled after document assembly unless explicitly enabled."
            )
        ),
    ] = False
    use_reading_order_separators: Annotated[
        bool,
        Field(
            description=(
                "Use visible horizontal and vertical PDF rules as structural signals "
                "for rule-based reading order. This only affects PDF backends that "
                "expose visible shape geometry."
            )
        ),
    ] = True
    heading_hierarchy_options: Annotated[
        HeadingHierarchyOptions,
        Field(
            description=(
                "Configuration for inferring section-header levels from PDF bookmarks, "
                "numbering and font style. Disabled by default; when enabled, the "
                "reading-order stage assigns SectionHeaderItem.level instead of leaving every "
                "heading at level 1."
            )
        ),
    ] = HeadingHierarchyOptions()
    script_position_options: Annotated[
        ScriptPositionOptions,
        Field(
            description=(
                "Configuration for recovering superscript and subscript text, such as "
                "footnote markers, ordinals and chemical formulas. Disabled by default; when "
                "enabled, text items holding raised or lowered characters become inline "
                "groups whose runs carry formatting.script."
            )
        ),
    ] = ScriptPositionOptions()
    table_continuation_options: Annotated[
        TableContinuationOptions,
        Field(
            description=(
                "Configuration for merging tables that continue across a page break. Disabled "
                "by default; when enabled, a table split over consecutive pages becomes one "
                "TableItem with one provenance entry per page."
            )
        ),
    ] = TableContinuationOptions()

    ### Arguments for threaded PDF pipeline with batching and backpressure control

    # Batch sizes for different stages
    ocr_batch_size: Annotated[
        int,
        Field(
            description=(
                "Batch size for OCR processing stage in threaded pipeline. Pages are grouped and processed together to "
                "improve throughput. Higher values increase GPU/CPU utilization but require more memory. Only used by "
                "`StandardPdfPipeline` (threaded mode)."
            )
        ),
    ] = 4
    layout_batch_size: Annotated[
        int,
        Field(
            description=(
                "Batch size for layout analysis stage in threaded pipeline. Pages are grouped and processed together by "
                "the layout model. Higher values improve throughput but increase memory usage. Only used by "
                "`StandardPdfPipeline` (threaded mode)."
            )
        ),
    ] = 4
    table_batch_size: Annotated[
        int,
        Field(
            description=(
                "Batch size for table structure extraction stage in threaded pipeline. Tables from multiple pages are "
                "processed together. Higher values improve throughput but increase memory usage. Only used by "
                "`StandardPdfPipeline` (threaded mode)."
            )
        ),
    ] = 4

    # Timing control
    batch_polling_interval_seconds: Annotated[
        float,
        Field(
            description=(
                "Polling interval in seconds for batch collection in threaded pipeline stages. Each stage waits up to "
                "this duration to accumulate items before processing. Lower values reduce latency but may decrease "
                "batching efficiency. Only used by `StandardPdfPipeline` (threaded mode)."
            )
        ),
    ] = 0.5
    # Backpressure and queue control
    queue_max_size: Annotated[
        int,
        Field(
            description=(
                "Maximum queue size for inter-stage communication in threaded pipeline. Limits the number of items "
                "buffered between processing stages to prevent memory overflow. When full, upstream stages block until "
                "space is available. Only used by `StandardPdfPipeline` (threaded mode)."
            )
        ),
    ] = 100
    max_pages_in_flight: Annotated[
        int | None,
        Field(
            ge=1,
            description=(
                "Maximum number of pages of one document that are inside the threaded pipeline at the same time. "
                "Each page holds its rendered image until the last stage, so this bounds peak memory independently "
                "of the document length. When not set, twice the largest of `ocr_batch_size`, `layout_batch_size` "
                "and `table_batch_size` is used, at least 8, so each stage can fill a batch. A value below the largest batch "
                "size makes stages run partial batches. Only used by `StandardPdfPipeline` (threaded mode)."
            ),
        ),
    ] = None
    # Shutdown control
    stage_shutdown_timeout_seconds: Annotated[
        float,
        Field(
            description=(
                "Seconds to wait for each pipeline stage thread to terminate during shutdown before it is "
                "abandoned as stuck (its resources may then leak for the rest of the process lifetime). Only "
                "used by `StandardPdfPipeline` (threaded mode)."
            )
        ),
    ] = 15.0


class ProcessingPipeline(str, Enum):
    """Available document processing pipeline types for different use cases.

    Each pipeline is optimized for specific document types and processing requirements.
    Select the appropriate pipeline based on your input format and desired output.

    Attributes:
        LEGACY: Legacy pipeline for backward compatibility with older document processing workflows.
        STANDARD: Standard pipeline for general document processing (PDF, DOCX, images, etc.) with layout analysis.
        NATIVE: Model-free pipeline extracting the native text and images of a PDF with docling-parse.
        VLM: Vision-Language Model pipeline for advanced document understanding using multimodal AI models.
        ASR: Automatic Speech Recognition pipeline for audio and video transcription to text.
    """

    LEGACY = "legacy"
    STANDARD = "standard"
    NATIVE = "native"
    VLM = "vlm"
    ASR = "asr"


class ThreadedPdfPipelineOptions(PdfPipelineOptions):
    """Pipeline options for the threaded PDF pipeline with batching and backpressure control.

    Inherits all settings from `PdfPipelineOptions`. The threaded pipeline
    processes pages through concurrent stages (OCR, layout analysis, table
    structure extraction) connected by bounded queues, enabling pipelined
    parallelism within a single document. Batch sizes, polling intervals,
    and queue limits are inherited from the parent class.

    See Also:
        `PdfPipelineOptions`: Base class with all batch and queue settings.
    """


def default_parser_threads() -> int:
    """All but one of the machine's CPU threads, so the machine stays responsive."""
    return max(1, (os.cpu_count() or 2) - 1)


class NativePdfPipelineOptions(PaginatedPipelineOptions):
    """Pipeline options for the native (model-free) PDF pipeline.

    The native pipeline reads what is already encoded in the PDF: the text cells
    and the embedded bitmap images reported by docling-parse. It runs no layout,
    OCR or table-structure model, so conversion is fast but the resulting
    `DoclingDocument` carries one plain `TextItem` per text cell in the parser's
    order, without reading order, headings or tables.

    Note:
        Native picture images additionally require the PDF backend to decode the
        embedded bitmaps (`PdfBackendOptions.include_bitmap_images=True`);
        without it, pictures are still emitted, but only with their bounding box.

    See Also:
        `PdfPipelineOptions`: Full PDF pipeline with layout, OCR and tables.
    """

    text_cell_unit: Annotated[
        TextCellUnit,
        Field(
            description=(
                "Granularity of the native text cells emitted as text items: one item per line "
                "(default), per word, or per character. The PDF backend must materialize the "
                "requested cell unit; the docling-parse backends materialize words and lines."
            )
        ),
    ] = TextCellUnit.LINE
    parser_threads: Annotated[
        PositiveInt,
        Field(
            description=(
                "Number of PDF parser worker threads. This is the only parallelism this "
                "pipeline has, since it runs no model: `accelerator_options` governs model "
                "inference and is unused here. Defaults to all but one of the machine's "
                "CPU threads."
            ),
        ),
    ] = Field(default_factory=default_parser_threads)
    generate_picture_images: Annotated[
        bool,
        Field(
            description=(
                "Attach the embedded bitmap images of the PDF to the picture items. Requires a "
                "PDF backend configured with `include_bitmap_images=True`."
            )
        ),
    ] = True
    generate_page_images: Annotated[
        bool,
        Field(
            description=(
                "Attach a rendered image of every page to the document. Page images are produced "
                "by rasterizing the page, so the pipeline parses *and* renders each page, at "
                "`images_scale` pixels per point. Disable it to parse only, which is faster."
            )
        ),
    ] = True
