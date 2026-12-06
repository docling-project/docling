# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import datetime
import json
import logging
import re
import sys
import tempfile
import time
import warnings
from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast
from urllib.parse import urlparse

from docling.datamodel.service.responses import ChunkedDocumentResultItem
from docling.utils.ocr_language import OcrLanguageResolver

# Check for CLI dependencies
try:
    import rich.markup
    import rich.table
    import typer
except ImportError as e:
    missing_package = str(e).split("'")[1] if "'" in str(e) else "typer or rich"
    print(
        f"Error: Missing required CLI dependency '{missing_package}'", file=sys.stderr
    )
    print("\nThe docling CLI requires additional dependencies.", file=sys.stderr)
    print("Please install them using one of the following options:\n", file=sys.stderr)
    print("  1. Install the full docling package (recommended):", file=sys.stderr)
    print("     pip install docling\n", file=sys.stderr)
    print("  2. Install docling-slim with CLI support:", file=sys.stderr)
    print("     pip install docling-slim[cli]\n", file=sys.stderr)
    print("  3. Install just the missing dependencies:", file=sys.stderr)
    print("     pip install typer rich\n", file=sys.stderr)
    sys.exit(1)

from docling_core.transforms.serializer.html import (
    HTMLDocSerializer,
    HTMLOutputStyle,
    HTMLParams,
)
from docling_core.transforms.serializer.latex import LaTeXDocSerializer
from docling_core.transforms.visualizer.layout_visualizer import LayoutVisualizer
from docling_core.types.doc import ImageRefMode
from docling_core.utils.file import resolve_source_to_path
from pydantic import SecretStr, TypeAdapter, ValidationError
from rich.console import Console
from tqdm.contrib.logging import logging_redirect_tqdm

from docling.cli.engine_options import (
    create_engine_options,
    describe_options_class,
    find_options_class,
)
from docling.cli.export_utils import (
    _export_flags_from_formats,
    _is_empty_output,
    _parse_page_range,
    _should_generate_export_images,
    _split_list,
    _unique_output_stem,
)
from docling.cli.model_table import (
    ASR_BACKENDS,
    ASR_FEATURES,
    VLM_BACKENDS,
    VLM_FEATURES,
    BackendState,
    ModelTable,
    asr_rows,
    vlm_rows,
)
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.asr_model_specs import (
    ADDITIONAL_ASR_PRESETS,
    GRANITE_4_0_1B_SPEECH,
    GRANITE_SPEECH_4_1_2B_PLUS_MLX_AUDIO,
    GRANITE_SPEECH_4_1_2B_PLUS_TRANSFORMERS,
    GRANITE_SPEECH_5_0_2B_MLX_AUDIO,
    GRANITE_SPEECH_5_0_2B_TRANSFORMERS,
    GRANITE_SPEECH_5_0_470M_TURBOCTC_MLX_AUDIO,
    GRANITE_SPEECH_5_0_470M_TURBOCTC_TRANSFORMERS,
    NEMOTRON_3_5_ASR_STREAMING_MLX_AUDIO,
    NEMOTRON_3_5_ASR_STREAMING_PRESET,
    NEMOTRON_3_5_ASR_STREAMING_TRANSFORMERS,
    NEMOTRON_SPEECH_STREAMING_EN_0_6B_MLX_AUDIO,
    NEMOTRON_SPEECH_STREAMING_EN_0_6B_TRANSFORMERS,
    PARAKEET_CTC_1_1B_MLX_AUDIO,
    PARAKEET_CTC_1_1B_TRANSFORMERS,
    WHISPER_BASE,
    WHISPER_BASE_EN_NATIVE,
    WHISPER_BASE_EN_S2T,
    WHISPER_BASE_MLX,
    WHISPER_BASE_MLX_WHISPER,
    WHISPER_BASE_NATIVE,
    WHISPER_BASE_S2T,
    WHISPER_BASE_TRANSFORMERS,
    WHISPER_DISTIL_LARGE_V3_5_NATIVE,
    WHISPER_DISTIL_LARGE_V3_5_S2T,
    WHISPER_DISTIL_LARGE_V3_NATIVE,
    WHISPER_DISTIL_LARGE_V3_S2T,
    WHISPER_DISTIL_MEDIUM_EN_NATIVE,
    WHISPER_DISTIL_MEDIUM_EN_S2T,
    WHISPER_DISTIL_SMALL_EN_NATIVE,
    WHISPER_DISTIL_SMALL_EN_S2T,
    WHISPER_LARGE,
    WHISPER_LARGE_MLX,
    WHISPER_LARGE_MLX_WHISPER,
    WHISPER_LARGE_NATIVE,
    WHISPER_LARGE_TRANSFORMERS,
    WHISPER_LARGE_V3_S2T,
    WHISPER_LARGE_V3_TURBO_S2T,
    WHISPER_MEDIUM,
    WHISPER_MEDIUM_EN_NATIVE,
    WHISPER_MEDIUM_EN_S2T,
    WHISPER_MEDIUM_MLX,
    WHISPER_MEDIUM_MLX_WHISPER,
    WHISPER_MEDIUM_NATIVE,
    WHISPER_MEDIUM_S2T,
    WHISPER_MEDIUM_TRANSFORMERS,
    WHISPER_SMALL,
    WHISPER_SMALL_EN_NATIVE,
    WHISPER_SMALL_EN_S2T,
    WHISPER_SMALL_MLX,
    WHISPER_SMALL_MLX_WHISPER,
    WHISPER_SMALL_NATIVE,
    WHISPER_SMALL_S2T,
    WHISPER_SMALL_TRANSFORMERS,
    WHISPER_TINY,
    WHISPER_TINY_EN_NATIVE,
    WHISPER_TINY_EN_S2T,
    WHISPER_TINY_MLX,
    WHISPER_TINY_MLX_AUDIO,
    WHISPER_TINY_MLX_WHISPER,
    WHISPER_TINY_NATIVE,
    WHISPER_TINY_S2T,
    WHISPER_TINY_TRANSFORMERS,
    WHISPER_TURBO,
    WHISPER_TURBO_MLX,
    WHISPER_TURBO_MLX_WHISPER,
    WHISPER_TURBO_NATIVE,
    WHISPER_TURBO_TRANSFORMERS,
    AsrModelType,
)
from docling.datamodel.backend_options import (
    EpubBackendOptions,
    HTMLBackendOptions,
    LatexBackendOptions,
    PdfBackendOptions,
    ThreadedDoclingParseBackendOptions,
)
from docling.datamodel.base_models import (
    ConversionStatus,
    DoclingComponentType,
    ErrorItem,
    FormatToExtensions,
    InputFormat,
    OutputFormat,
)
from docling.datamodel.chart_extraction_options import ChartExtractionVlmEngineOptions
from docling.datamodel.document import ConversionResult, DoclingVersion
from docling.datamodel.pipeline_options import (
    AsrPipelineOptions,
    BaseLayoutOptions,
    BaseTableStructureOptions,
    ConvertPipelineOptions,
    DocLangOptions,
    HeadingHierarchyOptions,
    LayoutObjectDetectionOptions,
    LayoutOptions,
    NativePdfPipelineOptions,
    OcrAutoOptions,
    OcrMode,
    OcrOptions,
    PdfBackend,
    PdfPipelineOptions,
    PipelineOptions,
    ProcessingPipeline,
    TableFormerMode,
    TableStructureOptions,
    TesseractCliOcrOptions,
    TesseractOcrOptions,
    VlmConvertOptions,
    VlmPipelineOptions,
    normalize_pdf_backend,
)
from docling.datamodel.pipeline_options_asr_model import (
    InlineAsrMlxAudioOptions,
    InlineAsrOptions,
    InlineAsrTransformersOptions,
)
from docling.datamodel.pipeline_options_vlm_model import ResponseFormat
from docling.datamodel.settings import DEFAULT_PAGE_RANGE, settings
from docling.datamodel.vlm_engine_options import (
    AutoInlineVlmEngineOptions,
    MlxVlmEngineOptions,
    TransformersVlmEngineOptions,
    VllmVlmEngineOptions,
)
from docling.datamodel.vlm_prompts import DocLangTask
from docling.utils.mediawiki_input import is_mediawiki_xml_file
from docling.utils.profiling import ProfilingItem
from docling.utils.progress import ProgressPrinter

# The local model stack (scipy, torch, packaging, …) is absent on lightweight
# installs (docling-slim[service-client] / docling-client). Importing the
# factories is not enough to detect this: building them loads the built-in
# plugins, which import the engine modules. Guard both steps so the CLI module
# — and `convert-remote` — remain importable without the local model stack.
_local_model_stack_error: ImportError | None = None
try:
    from docling.models.factories import (
        get_layout_factory,
        get_ocr_factory,
        get_table_structure_factory,
    )

    ocr_engines_enum_internal = list(
        get_ocr_factory(allow_external_plugins=False).get_enum()
    )
    layout_engines_enum_internal = list(
        get_layout_factory(allow_external_plugins=False).get_enum()
    )
    table_structure_engines_enum_internal = list(
        get_table_structure_factory(allow_external_plugins=False).get_enum()
    )
except ImportError as exc:
    _local_model_stack_error = exc
    ocr_engines_enum_internal = []
    layout_engines_enum_internal = []
    table_structure_engines_enum_internal = []

if TYPE_CHECKING:
    from docling.models.factories.base_factory import BaseFactory


warnings.filterwarnings(action="ignore", category=UserWarning, module="pydantic|torch")
warnings.filterwarnings(action="ignore", category=FutureWarning, module="easyocr")

_log = logging.getLogger(__name__)

console = Console()
err_console = Console(stderr=True)


class HtmlImageFetchMode(str, Enum):
    NONE = "none"
    LOCAL = "local"
    REMOTE = "remote"
    ALL = "all"


class ChunkerType(str, Enum):
    HYBRID = "hybrid"
    HIERARCHICAL = "hierarchical"


class FailOn(str, Enum):
    """Which conversion outcome makes the CLI exit with a non-zero code."""

    NEVER = "never"  # always exit 0 once the run completes (old behaviour)
    FAILURE = "failure"  # exit 1 if any document has status FAILURE (default)
    PARTIAL = "partial"  # also exit 1 if any document is PARTIAL_SUCCESS


FAIL_ON_HELP = (
    "Which outcome makes docling exit with code 1: 'failure' (default) "
    "if any document fails, 'partial' also if any document is only "
    "partially converted, 'never' to always exit 0."
)


@dataclass(frozen=True)
class ExportSummary:
    """How many documents of a run were converted, partially converted or failed."""

    success: int
    partial_success: int
    failure: int

    def should_fail(self, fail_on: FailOn) -> bool:
        if fail_on == FailOn.NEVER:
            return False
        if fail_on == FailOn.PARTIAL:
            return self.failure > 0 or self.partial_success > 0
        return self.failure > 0


def _is_http_url(source: str) -> bool:
    parsed = urlparse(source)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


DEFAULT_VLM_PRESET = "granite_docling_v2_500m"
DEFAULT_ASR_MODEL = AsrModelType.WHISPER_TINY


def _resolve_pipeline(
    pipeline: ProcessingPipeline | None, vlm_model: str | None
) -> ProcessingPipeline:
    """Select the pipeline from the --pipeline and --vlm-model options."""
    if vlm_model is None:
        return pipeline if pipeline is not None else ProcessingPipeline.STANDARD
    if pipeline is not None and pipeline != ProcessingPipeline.VLM:
        raise typer.BadParameter(
            f"--vlm-model selects the vlm pipeline. It cannot be combined with "
            f"--pipeline {pipeline.value}.",
            param_hint="--vlm-model",
        )
    return ProcessingPipeline.VLM


def _parse_doclang_tasks(value: str) -> list[DocLangTask]:
    """Parse the comma-separated --doclang-tasks value."""
    names = [name.strip().lower() for name in value.split(",") if name.strip()]
    if not names:
        raise typer.BadParameter(
            "Give at least one task, or leave out the option to convert the full page.",
            param_hint="--doclang-tasks",
        )
    valid = [task.value for task in DocLangTask]
    unknown = [name for name in names if name not in valid]
    if unknown:
        raise typer.BadParameter(
            f"Unknown task(s): {', '.join(unknown)}. Valid tasks: {', '.join(valid)}.",
            param_hint="--doclang-tasks",
        )
    return [DocLangTask(name) for name in names]


def _name_matches_format(name: str, format: InputFormat) -> bool:
    name_lower = name.lower()
    return any(
        name_lower.endswith(f".{extension.lower()}")
        for extension in FormatToExtensions[format]
    )


def _is_html_source(source: str, from_formats: list[InputFormat]) -> bool:
    if InputFormat.HTML not in from_formats:
        return False
    if len(from_formats) == 1:
        return True

    source_name = urlparse(source).path if _is_http_url(source) else source
    return _name_matches_format(source_name, InputFormat.HTML)


def _is_latex_source(path: Path, from_formats: list[InputFormat]) -> bool:
    if InputFormat.LATEX not in from_formats:
        return False
    if len(from_formats) == 1:
        return True

    return _name_matches_format(path.name, InputFormat.LATEX)


# Office writes a ~$ lock file next to an open document. Word, Excel, and
# PowerPoint all use the same prefix; the suffixes are those of the Office
# formats, taken from FormatToExtensions so a new extension there is covered.
_OFFICE_LOCK_FORMATS = {
    InputFormat.DOC,
    InputFormat.DOCX,
    InputFormat.XLS,
    InputFormat.XLSX,
    InputFormat.PPT,
    InputFormat.PPTX,
}

_OFFICE_LOCK_SUFFIXES: frozenset[str] = frozenset(
    f".{ext}" for fmt in _OFFICE_LOCK_FORMATS for ext in FormatToExtensions[fmt]
)


def _is_office_lock_file(path: Path) -> bool:
    return path.name.startswith("~$") and path.suffix.lower() in _OFFICE_LOCK_SUFFIXES


def _iter_input_paths_from_directory(
    local_path: Path, from_formats: list[InputFormat]
) -> Iterable[Path]:
    seen_paths: set[Path] = set()
    for path in sorted(local_path.rglob("*")):
        if not path.is_file():
            continue
        if not any(
            _name_matches_format(path.name, fmt) for fmt in from_formats
        ) and not (
            InputFormat.MEDIAWIKI in from_formats
            and path.suffix.lower() == ".xml"
            and is_mediawiki_xml_file(path)
        ):
            continue
        if _is_office_lock_file(path):
            _log.info(f"Ignoring temporary Office file: {path}")
            continue
        if path not in seen_paths:
            seen_paths.add(path)
            yield path


def _choices_metavar(choices: Iterable[str]) -> str:
    values = list(choices)
    return f"[{'|'.join(values)}]" if values else "TEXT"


def _expand_from_formats(from_formats: list[str] | None) -> list[InputFormat]:
    if from_formats is None:
        return list(InputFormat)

    expanded_formats: list[InputFormat] = []
    for from_format in from_formats:
        normalized_format = from_format.lower()
        if normalized_format == "odf":
            expanded_formats.extend([InputFormat.ODT, InputFormat.ODS, InputFormat.ODP])
            continue
        try:
            expanded_formats.append(InputFormat(normalized_format))
        except ValueError:
            choices = ", ".join([format.value for format in InputFormat] + ["odf"])
            raise typer.BadParameter(
                f"{from_format!r} is not one of {choices}"
            ) from None

    return list(dict.fromkeys(expanded_formats))


# Get available VLM presets from the registry
vlm_preset_ids = VlmConvertOptions.list_preset_ids()
chart_extraction_preset_ids = ChartExtractionVlmEngineOptions.list_preset_ids()

DOCLING_ASCII_ART = r"""
                             ████ ██████
                           ███░░██░░░░░██████
                      ████████░░░░░░░░████████████
                   ████████░░░░░░░░░░░░░░░░░░████████
                 ██████░░░░░░░░░░░░░░░░░░░░░░░░░░██████
              ██████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░█████
            ██████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░█████
          ██████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░██████
         ██████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░██████
        ██████░░░░░░░   ░░░░░░░░░░░░░░░░░░░░░░   ░░░░░░░██████
       ██████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░██████
      ██████░░░░░░         ░░░░░░░░░░░░░░░          ░░░░░░██████
      ███▒██░░░░░   ████     ░░░░░░░░░░░░   ████     ░░░░░██▒███
     ███▒██░░░░░░  ████      ░░░░░░░░░░░░  ████      ░░░░░██▒████
     ███▒██░░░░░░  ██     ██ ░░░░░░░░░░░░  ██     ██ ░░░░░██▒▒███
     ███▒███░░░░░        ██  ░░░░████░░░░        ██  ░░░░░██▒▒███
    ████▒▒██░░░░░░         ░░░███▒▒▒▒███░░░        ░░░░░░░██▒▒████
    ████▒▒██░░░░░░░░░░░░░░░░░█▒▒▒▒▒▒▒▒▒▒█░░░░░░░░░░░░░░░░███▒▒████
    ████▒▒▒██░░░░░░░░░░░░█████  ▒▒▒▒▒▒  ██████░░░░░░░░░░░██▒▒▒████
     ███▒▒▒▒██░░░░░░░░███▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒███░░░░░░░░██▒▒▒▒███
     ███▒▒▒▒▒███░░░░░░██▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒██░░░░░░███▒▒▒▒▒███
     ████▒▒▒▒▒████░░░░░░██████████████████████░░░░░░████▒▒▒▒▒████
      ███▒▒▒▒▒▒▒▒████░░░░░░░░░░░░░░░░░░░░░░░░░░░████▒▒▒▒▒▒▒▒▒███
      ████▒▒▒▒▒▒▒▒███░░░░░████████████████████████▒▒▒▒▒▒▒▒▒████
       ████▒▒▒▒▒▒██░░░░░░█                   █░░░░░██▒▒▒▒▒▒████
        ████▒▒▒▒█░░░░░░░█   D O C L I N G   █░░░░░░░░██▒▒▒████
         ████▒▒██░░░░░░█                   █░░░░░░░░░░█▒▒████
          ██████░░░░░░█   D O C L I N G   █░░░░░░░░░░░██████
            ████░░░░░█                   █░░░░░░░░░░░░████
             █████░░█   D O C L I N G   █░░░░░░░░░░░█████
               █████                   █░░░░░░░░████████
                 ██   D O C L I N G   █░░░░░░░░█████
                 █                   █░░░████████
                █████████████████████████████
"""


class _DefaultCommandGroup(typer.core.TyperGroup):
    """Route a bare ``docling <source>`` invocation to the ``convert`` command.

    Historically the CLI exposed a single command, so Typer let users run
    ``docling report.pdf`` without naming it. Adding a second command
    (``convert-remote``) would otherwise force ``docling convert report.pdf``
    on everyone. This group preserves the old behavior: when the first token is
    not a known subcommand (nor the top-level ``--help``), it is treated as
    arguments to ``convert``. ``docling --help`` still shows the command list.
    """

    default_command = "convert"

    def parse_args(self, ctx, args):
        if args and args[0] not in self.commands and args[0] not in ("--help", "-h"):
            args = [self.default_command, *args]
        return super().parse_args(ctx, args)


def _resolve_asr_options(
    asr_model: AsrModelType, device: AcceleratorDevice | str = AcceleratorDevice.AUTO
) -> InlineAsrOptions:
    """Map an AsrModelType enum member to its preset InlineAsrOptions.

    Shared mapping so both audio and (later) video CLI setup resolve
    ASR presets the same way.
    """
    if asr_model == AsrModelType.NEMOTRON_3_5_ASR_STREAMING:
        return NEMOTRON_3_5_ASR_STREAMING_PRESET.to_auto_options(device)
    if asr_model.value in ADDITIONAL_ASR_PRESETS:
        return ADDITIONAL_ASR_PRESETS[asr_model.value].to_auto_options(device)
    mapping: dict[AsrModelType, InlineAsrOptions] = {
        AsrModelType.GRANITE_4_0_1B_SPEECH: GRANITE_4_0_1B_SPEECH,
        AsrModelType.WHISPER_TINY: WHISPER_TINY,
        AsrModelType.WHISPER_SMALL: WHISPER_SMALL,
        AsrModelType.WHISPER_MEDIUM: WHISPER_MEDIUM,
        AsrModelType.WHISPER_BASE: WHISPER_BASE,
        AsrModelType.WHISPER_LARGE: WHISPER_LARGE,
        AsrModelType.WHISPER_TURBO: WHISPER_TURBO,
        AsrModelType.WHISPER_TINY_TRANSFORMERS: WHISPER_TINY_TRANSFORMERS,
        AsrModelType.WHISPER_BASE_TRANSFORMERS: WHISPER_BASE_TRANSFORMERS,
        AsrModelType.WHISPER_SMALL_TRANSFORMERS: WHISPER_SMALL_TRANSFORMERS,
        AsrModelType.WHISPER_MEDIUM_TRANSFORMERS: WHISPER_MEDIUM_TRANSFORMERS,
        AsrModelType.WHISPER_LARGE_TRANSFORMERS: WHISPER_LARGE_TRANSFORMERS,
        AsrModelType.WHISPER_TURBO_TRANSFORMERS: WHISPER_TURBO_TRANSFORMERS,
        AsrModelType.WHISPER_TINY_MLX: WHISPER_TINY_MLX,
        AsrModelType.WHISPER_SMALL_MLX: WHISPER_SMALL_MLX,
        AsrModelType.WHISPER_MEDIUM_MLX: WHISPER_MEDIUM_MLX,
        AsrModelType.WHISPER_BASE_MLX: WHISPER_BASE_MLX,
        AsrModelType.WHISPER_LARGE_MLX: WHISPER_LARGE_MLX,
        AsrModelType.WHISPER_TURBO_MLX: WHISPER_TURBO_MLX,
        AsrModelType.WHISPER_TINY_MLX_WHISPER: WHISPER_TINY_MLX_WHISPER,
        AsrModelType.WHISPER_SMALL_MLX_WHISPER: WHISPER_SMALL_MLX_WHISPER,
        AsrModelType.WHISPER_MEDIUM_MLX_WHISPER: WHISPER_MEDIUM_MLX_WHISPER,
        AsrModelType.WHISPER_BASE_MLX_WHISPER: WHISPER_BASE_MLX_WHISPER,
        AsrModelType.WHISPER_LARGE_MLX_WHISPER: WHISPER_LARGE_MLX_WHISPER,
        AsrModelType.WHISPER_TURBO_MLX_WHISPER: WHISPER_TURBO_MLX_WHISPER,
        AsrModelType.WHISPER_TINY_MLX_AUDIO: WHISPER_TINY_MLX_AUDIO,
        AsrModelType.GRANITE_SPEECH_4_1_2B_PLUS_MLX_AUDIO: GRANITE_SPEECH_4_1_2B_PLUS_MLX_AUDIO,
        AsrModelType.GRANITE_SPEECH_4_1_2B_PLUS_TRANSFORMERS: GRANITE_SPEECH_4_1_2B_PLUS_TRANSFORMERS,
        AsrModelType.GRANITE_SPEECH_5_0_2B_MLX_AUDIO: GRANITE_SPEECH_5_0_2B_MLX_AUDIO,
        AsrModelType.GRANITE_SPEECH_5_0_470M_TURBOCTC_MLX_AUDIO: GRANITE_SPEECH_5_0_470M_TURBOCTC_MLX_AUDIO,
        AsrModelType.NEMOTRON_3_5_ASR_STREAMING_MLX_AUDIO: NEMOTRON_3_5_ASR_STREAMING_MLX_AUDIO,
        AsrModelType.NEMOTRON_SPEECH_STREAMING_EN_0_6B_MLX_AUDIO: NEMOTRON_SPEECH_STREAMING_EN_0_6B_MLX_AUDIO,
        AsrModelType.PARAKEET_CTC_1_1B_MLX_AUDIO: PARAKEET_CTC_1_1B_MLX_AUDIO,
        AsrModelType.GRANITE_SPEECH_5_0_2B_TRANSFORMERS: GRANITE_SPEECH_5_0_2B_TRANSFORMERS,
        AsrModelType.GRANITE_SPEECH_5_0_470M_TURBOCTC_TRANSFORMERS: GRANITE_SPEECH_5_0_470M_TURBOCTC_TRANSFORMERS,
        AsrModelType.NEMOTRON_3_5_ASR_STREAMING_TRANSFORMERS: NEMOTRON_3_5_ASR_STREAMING_TRANSFORMERS,
        AsrModelType.NEMOTRON_SPEECH_STREAMING_EN_0_6B_TRANSFORMERS: NEMOTRON_SPEECH_STREAMING_EN_0_6B_TRANSFORMERS,
        AsrModelType.PARAKEET_CTC_1_1B_TRANSFORMERS: PARAKEET_CTC_1_1B_TRANSFORMERS,
        AsrModelType.WHISPER_TINY_NATIVE: WHISPER_TINY_NATIVE,
        AsrModelType.WHISPER_SMALL_NATIVE: WHISPER_SMALL_NATIVE,
        AsrModelType.WHISPER_MEDIUM_NATIVE: WHISPER_MEDIUM_NATIVE,
        AsrModelType.WHISPER_BASE_NATIVE: WHISPER_BASE_NATIVE,
        AsrModelType.WHISPER_LARGE_NATIVE: WHISPER_LARGE_NATIVE,
        AsrModelType.WHISPER_TURBO_NATIVE: WHISPER_TURBO_NATIVE,
        AsrModelType.WHISPER_TINY_EN_NATIVE: WHISPER_TINY_EN_NATIVE,
        AsrModelType.WHISPER_BASE_EN_NATIVE: WHISPER_BASE_EN_NATIVE,
        AsrModelType.WHISPER_SMALL_EN_NATIVE: WHISPER_SMALL_EN_NATIVE,
        AsrModelType.WHISPER_MEDIUM_EN_NATIVE: WHISPER_MEDIUM_EN_NATIVE,
        AsrModelType.WHISPER_DISTIL_SMALL_EN_NATIVE: WHISPER_DISTIL_SMALL_EN_NATIVE,
        AsrModelType.WHISPER_DISTIL_MEDIUM_EN_NATIVE: WHISPER_DISTIL_MEDIUM_EN_NATIVE,
        AsrModelType.WHISPER_DISTIL_LARGE_V3_NATIVE: WHISPER_DISTIL_LARGE_V3_NATIVE,
        AsrModelType.WHISPER_DISTIL_LARGE_V3_5_NATIVE: WHISPER_DISTIL_LARGE_V3_5_NATIVE,
        AsrModelType.WHISPER_TINY_S2T: WHISPER_TINY_S2T,
        AsrModelType.WHISPER_TINY_EN_S2T: WHISPER_TINY_EN_S2T,
        AsrModelType.WHISPER_BASE_S2T: WHISPER_BASE_S2T,
        AsrModelType.WHISPER_BASE_EN_S2T: WHISPER_BASE_EN_S2T,
        AsrModelType.WHISPER_SMALL_S2T: WHISPER_SMALL_S2T,
        AsrModelType.WHISPER_SMALL_EN_S2T: WHISPER_SMALL_EN_S2T,
        AsrModelType.WHISPER_DISTIL_SMALL_EN_S2T: WHISPER_DISTIL_SMALL_EN_S2T,
        AsrModelType.WHISPER_MEDIUM_S2T: WHISPER_MEDIUM_S2T,
        AsrModelType.WHISPER_MEDIUM_EN_S2T: WHISPER_MEDIUM_EN_S2T,
        AsrModelType.WHISPER_DISTIL_MEDIUM_EN_S2T: WHISPER_DISTIL_MEDIUM_EN_S2T,
        AsrModelType.WHISPER_LARGE_V3_S2T: WHISPER_LARGE_V3_S2T,
        AsrModelType.WHISPER_DISTIL_LARGE_V3_S2T: WHISPER_DISTIL_LARGE_V3_S2T,
        AsrModelType.WHISPER_DISTIL_LARGE_V3_5_S2T: WHISPER_DISTIL_LARGE_V3_5_S2T,
        AsrModelType.WHISPER_LARGE_V3_TURBO_S2T: WHISPER_LARGE_V3_TURBO_S2T,
    }
    try:
        return mapping[asr_model]
    except KeyError:
        _log.error(f"{asr_model} is not known")
        raise ValueError(f"{asr_model} is not known")


def _cli_asr_options(
    asr_model: AsrModelType | None,
    device: AcceleratorDevice | str,
    language: str | None,
    timestamps: bool,
    speakers: bool,
) -> InlineAsrOptions:
    """The ASR options of the CLI's ``--asr-*`` options, for audio and video inputs and slide media."""
    # Auto-selecting models (choose best implementation for hardware)
    options = _resolve_asr_options(
        asr_model if asr_model is not None else DEFAULT_ASR_MODEL, device
    )
    if isinstance(options, (InlineAsrMlxAudioOptions, InlineAsrTransformersOptions)):
        options = options.model_copy(update={"language": language})
        if options.model_family == "granite_plus":
            options = options.model_copy(
                update={"word_timestamps": timestamps, "speaker_attribution": speakers}
            )
    return options


app = typer.Typer(
    name="Docling",
    cls=_DefaultCommandGroup,
    context_settings={"help_option_names": ["-h", "--help"]},
    help=(
        "Convert documents with Docling. At default verbosity a per-file "
        "progress line is logged; pass -q/--quiet for fully silent output "
        "(useful when calling docling from an AI agent or script)."
    ),
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
    epilog=(
        "Remote conversion: when installed with the `service-client` extra, "
        "use `docling convert-remote` and read `docling convert-remote --help` "
        "for authentication (DOCLING_SERVICE_URL / DOCLING_SERVICE_API_KEY), "
        "supported options, and exit codes before invoking it."
    ),
)


def _require_local_model_stack(command: str) -> None:
    """Exit with an install hint when the local model stack is missing."""
    if _local_model_stack_error is None:
        return
    err_console.print(
        f"[red]Error: `{command}` needs the local conversion stack, "
        f"which is not installed ({_local_model_stack_error}).[/red]\n\n"
        "Install the full docling package for local conversion:\n"
        "    pip install docling\n\n"
        "To convert with a Docling Serve endpoint instead, use:\n"
        "    docling convert-remote --help",
        highlight=False,
    )
    raise typer.Exit(1)


def logo_callback(value: bool):
    if value:
        print(DOCLING_ASCII_ART)
        raise typer.Exit()


def version_callback(value: bool):
    if value:
        v = DoclingVersion()
        docling_version = (
            v.docling_version
            if v.docling_version != "unknown"
            else v.docling_slim_version
        )
        print(f"Docling version: {docling_version}")
        print(f"Docling Core version: {v.docling_core_version}")
        print(f"Docling IBM Models version: {v.docling_ibm_models_version}")
        print(f"Docling Parse version: {v.docling_parse_version}")
        print(f"Python: {v.py_impl_version} ({v.py_lang_version})")
        print(f"Platform: {v.platform_str}")
        raise typer.Exit()


def show_external_plugins_callback(value: bool):
    if value:
        _require_local_model_stack("--show-external-plugins")
        ocr_factory_all = get_ocr_factory(allow_external_plugins=True)
        layout_factory_all = get_layout_factory(allow_external_plugins=True)
        table_factory_all = get_table_structure_factory(allow_external_plugins=True)

        def print_external_plugins(factory: BaseFactory, factory_name: str):
            table = rich.table.Table(title=f"Available {factory_name} engines")
            table.add_column("Name", justify="right")
            table.add_column("Plugin")
            table.add_column("Package")
            for meta in factory.registered_meta.values():
                if not meta.module.startswith("docling."):
                    table.add_row(
                        f"[bold]{meta.kind}[/bold]",
                        meta.plugin_name,
                        meta.module.split(".")[0],
                    )
            rich.print(table)

        print_external_plugins(ocr_factory_all, "OCR")
        print_external_plugins(layout_factory_all, "layout")
        print_external_plugins(table_factory_all, "table")

        raise typer.Exit()


def _write_native_vlm_output(conv_res: ConversionResult) -> None:
    native_responses = [
        (page.page_no, page.predictions.vlm_response)
        for page in conv_res.pages
        if page.predictions.vlm_response is not None
    ]
    if not native_responses:
        return

    debug_output_dir = (
        Path(settings.debug.debug_output_path) / f"debug_{conv_res.input.file.stem}"
    )
    debug_output_dir.mkdir(parents=True, exist_ok=True)
    for page_no, response in native_responses:
        filename = debug_output_dir / f"vlm_response_page_{page_no:05d}.txt"
        filename.write_text(response.text, encoding="utf-8")
        _log.info("writing native VLM output to %s", filename)


def _archive_source(conv_res: ConversionResult) -> Path | None:
    """The input file of a conversion, to store as the source of its archive.

    Only a local file qualifies: a stream input has no file to read.
    """
    file = conv_res.input.file
    if isinstance(file, Path) and file.is_file():
        return file.resolve()
    _log.warning(f"Not storing the source of {file.name}: it is not a local file")
    return None


def export_documents(
    conv_results: Iterable[ConversionResult],
    output_dir: Path,
    export_json: bool,
    export_yaml: bool,
    export_html: bool,
    export_html_split_page: bool,
    show_layout: bool,
    export_md: bool,
    export_txt: bool,
    export_doctags: bool,
    export_vtt: bool,
    export_doclang: bool,
    print_timings: bool,
    export_timings: bool,
    image_export_mode: ImageRefMode,
    export_dclx: bool = False,
    keep_source: bool = False,
    export_chunks: bool = False,
    export_latex: bool = False,
    chunker_type: ChunkerType = ChunkerType.HYBRID,
    chunk_max_tokens: int | None = None,
    chunk_tokenizer: str = "sentence-transformers/all-MiniLM-L6-v2",
    debug_vlm_native_output: bool = False,
    output_file: Path | None = None,
) -> ExportSummary:
    """Export the conversion results and count the documents per outcome.

    ``SUCCESS`` and ``PARTIAL_SUCCESS`` documents are exported. ``SKIPPED``
    documents count as neither a failure nor a partial success.
    """
    success_count = 0
    partial_success_count = 0
    failure_count = 0
    used_output_stems: set[str] = set()

    # Initialize chunker once for all documents
    chunker_obj = None
    if export_chunks:
        import json as _json

        from docling_core.transforms.chunker.hierarchical_chunker import (
            DocChunk,
            HierarchicalChunker,
        )
        from docling_core.transforms.chunker.hybrid_chunker import (
            HybridChunker,
        )
        from docling_core.transforms.chunker.tokenizer.huggingface import (
            HuggingFaceTokenizer,
        )

        if chunker_type == ChunkerType.HIERARCHICAL:
            chunker_obj = HierarchicalChunker()
        else:  # default: hybrid
            hf_tok = HuggingFaceTokenizer.from_pretrained(
                model_name=chunk_tokenizer,
                max_tokens=chunk_max_tokens,
            )
            chunker_obj = HybridChunker(tokenizer=hf_tok)

    for conv_res in conv_results:
        if debug_vlm_native_output:
            _write_native_vlm_output(conv_res)

        if conv_res.status == ConversionStatus.SKIPPED:
            _log.info(f"Document {conv_res.input.file} was skipped.")
            continue

        doc_failed = conv_res.status not in {
            ConversionStatus.SUCCESS,
            ConversionStatus.PARTIAL_SUCCESS,
        }
        if not doc_failed:
            source_stem = conv_res.input.file.stem
            doc_filename = _unique_output_stem(source_stem, used_output_stems)

            if doc_filename != source_stem:
                _log.warning(
                    f"Output filename collision for {conv_res.input.file}; "
                    f"using stem {doc_filename!r}"
                )

            # Export JSON format:
            if export_json:
                fname = output_file or output_dir / f"{doc_filename}.json"
                _log.info(f"writing JSON output to {fname}")
                conv_res.document.save_as_json(
                    filename=fname, image_mode=image_export_mode
                )

            # Export YAML format:
            if export_yaml:
                fname = output_file or output_dir / f"{doc_filename}.yaml"
                _log.info(f"writing YAML output to {fname}")
                conv_res.document.save_as_yaml(
                    filename=fname, image_mode=image_export_mode
                )

            # Export HTML format:
            if export_html:
                fname = output_file or output_dir / f"{doc_filename}.html"
                _log.info(f"writing HTML output to {fname}")
                conv_res.document.save_as_html(
                    filename=fname,
                    image_mode=image_export_mode,
                    split_page_view=False,
                )

            # Export HTML format:
            if export_html_split_page:
                fname = output_file or output_dir / f"{doc_filename}.html"
                _log.info(f"writing HTML output to {fname}")
                if show_layout:
                    ser = HTMLDocSerializer(
                        doc=conv_res.document,
                        params=HTMLParams(
                            image_mode=image_export_mode,
                            output_style=HTMLOutputStyle.SPLIT_PAGE,
                        ),
                    )
                    visualizer = LayoutVisualizer()
                    visualizer.params.show_label = False
                    ser_res = ser.serialize(
                        visualizer=visualizer,
                    )
                    with open(fname, "w", encoding="utf-8") as fw:
                        fw.write(ser_res.text)
                else:
                    conv_res.document.save_as_html(
                        filename=fname,
                        image_mode=image_export_mode,
                        split_page_view=True,
                    )

            # Export Text format:
            if export_txt:
                fname = output_file or output_dir / f"{doc_filename}.txt"
                _log.info(f"writing TXT output to {fname}")
                with fname.open("w", encoding="utf-8") as fp:
                    fp.write(conv_res.document.export_to_text())

            # Export Markdown format:
            if export_md:
                fname = output_file or output_dir / f"{doc_filename}.md"
                _log.info(f"writing Markdown output to {fname}")
                conv_res.document.save_as_markdown(
                    filename=fname, image_mode=image_export_mode
                )
                if _is_empty_output(fname):
                    error_message = (
                        "Markdown export produced empty output for "
                        f"{conv_res.input.file.name}"
                    )
                    _log.error(error_message)
                    conv_res.errors.append(
                        ErrorItem(
                            component_type=DoclingComponentType.DOC_ASSEMBLER,
                            module_name="export_documents",
                            error_message=error_message,
                        )
                    )
                    conv_res.status = ConversionStatus.FAILURE
                    doc_failed = True

            # Export Document Tags format:
            if export_doctags:
                fname = output_file or output_dir / f"{doc_filename}.doctags"
                _log.info(f"writing Doc Tags output to {fname}")
                conv_res.document.save_as_doctags(filename=fname)

            # Export WebVTT format:
            if export_vtt:
                fname = output_file or output_dir / f"{doc_filename}.vtt"
                _log.info(f"writing WebVTT output to {fname}")
                conv_res.document.save_as_vtt(filename=fname)

            # Export DocLang format:
            if export_doclang:
                fname = output_file or output_dir / f"{doc_filename}.dclg.xml"
                _log.info(f"writing DocLang output to {fname}")
                with fname.open("w", encoding="utf-8") as fp:
                    fp.write(conv_res.document.export_to_doclang())

            # Export DCLX format:
            if export_dclx:
                fname = output_file or output_dir / f"{doc_filename}.dclx"
                _log.info(f"writing DCLX output to {fname}")
                conv_res.document.save_as_doclang_archive(
                    filename=fname,
                    source=_archive_source(conv_res) if keep_source else None,
                )

            # Export LaTeX format:
            if export_latex:
                fname = output_file or output_dir / f"{doc_filename}.tex"
                _log.info(f"writing LaTeX output to {fname}")
                ser_res = LaTeXDocSerializer(doc=conv_res.document).serialize()
                with fname.open("w", encoding="utf-8") as fp:
                    fp.write(ser_res.text)

            # Export Chunks format:
            if export_chunks and chunker_obj is not None:
                fname = output_file or output_dir / f"{doc_filename}.chunks.jsonl"
                _log.info(f"writing Chunks output to {fname}")
                with fname.open("w", encoding="utf-8") as fp:
                    for i, chunk in enumerate(
                        chunker_obj.chunk(dl_doc=conv_res.document)
                    ):
                        doc_chunk = cast(DocChunk, chunk)
                        page_numbers = sorted(
                            {
                                prov.page_no
                                for item in doc_chunk.meta.doc_items
                                for prov in item.prov
                            }
                        )
                        metadata = {}
                        if doc_chunk.meta.origin:
                            metadata["origin"] = doc_chunk.meta.origin.model_dump(
                                mode="json"
                            )

                        contextualized = chunker_obj.contextualize(doc_chunk)
                        num_tokens: int | None = None
                        if isinstance(chunker_obj, HybridChunker):
                            num_tokens = chunker_obj.tokenizer.count_tokens(
                                contextualized
                            )
                        chunk_record = ChunkedDocumentResultItem(
                            filename=doc_filename,
                            chunk_index=i,
                            text=contextualized,
                            raw_text=doc_chunk.text,
                            num_tokens=num_tokens,
                            headings=doc_chunk.meta.headings,
                            captions=doc_chunk.meta.captions,
                            doc_items=[
                                item.self_ref for item in doc_chunk.meta.doc_items
                            ],
                            page_numbers=page_numbers,
                            metadata=metadata,
                        )
                        fp.write(
                            _json.dumps(
                                chunk_record.model_dump(mode="json"),
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
            # Print profiling timings
            if print_timings:
                table = rich.table.Table(title=f"Profiling Summary, {doc_filename}")
                metric_columns = [
                    "Stage",
                    "count",
                    "total",
                    "mean",
                    "median",
                    "min",
                    "max",
                    "0.1 percentile",
                    "0.9 percentile",
                ]
                for col in metric_columns:
                    table.add_column(col, style="bold")
                for stage_key, item in conv_res.timings.items():
                    col_dict = {
                        "Stage": stage_key,
                        "count": item.count,
                        "total": item.total(),
                        "mean": item.avg(),
                        "median": item.percentile(0.5),
                        "min": item.percentile(0.0),
                        "max": item.percentile(1.0),
                        "0.1 percentile": item.percentile(0.1),
                        "0.9 percentile": item.percentile(0.9),
                    }
                    row_values = [str(col_dict[col]) for col in metric_columns]
                    table.add_row(*row_values)

                console.print(table)

            # Export profiling timings
            if export_timings:
                TimingsT = TypeAdapter(dict[str, ProfilingItem])
                now = datetime.datetime.now()
                timings_file = Path(
                    output_dir / f"{doc_filename}-timings-{now:%Y-%m-%d_%H-%M-%S}.json"
                )
                with timings_file.open("wb") as fp:
                    r = TimingsT.dump_json(conv_res.timings, indent=2)
                    fp.write(r)

        if doc_failed:
            _log.warning(f"Document {conv_res.input.file} failed to convert.")
            _log_failure_details(conv_res)
            failure_count += 1
        elif conv_res.status == ConversionStatus.PARTIAL_SUCCESS:
            _log.warning(
                f"Document {conv_res.input.file} was only partially converted."
            )
            _log_failure_details(conv_res)
            partial_success_count += 1
        else:
            success_count += 1

    processed_count = success_count + partial_success_count + failure_count
    _log.info(
        f"Processed {processed_count} docs, of which {failure_count} failed"
        f" and {partial_success_count} were partially converted"
    )
    return ExportSummary(
        success=success_count,
        partial_success=partial_success_count,
        failure=failure_count,
    )


def _log_failure_details(conv_res: ConversionResult) -> None:
    if _log.isEnabledFor(logging.INFO):
        for err in conv_res.errors:
            _log.info(
                f"  [Failure Detail] Component: {err.component_type}, "
                f"Module: {err.module_name}, Message: {err.error_message}"
            )


_CONVERT_EPILOG = """\
Exit codes:
  0  success; partially converted documents are written too (see --fail-on)
  1  a document failed to convert (see --fail-on), or another runtime error
  2  usage error
"""


@app.command(no_args_is_help=True, epilog=_CONVERT_EPILOG)
def convert(  # noqa: C901
    source: Annotated[
        list[str],
        typer.Argument(
            ...,
            metavar="source",
            help="PDF files to convert. Can be local file / directory paths or URL.",
        ),
    ],
    from_formats: list[str] = typer.Option(
        None,
        "--from",
        metavar=_choices_metavar([*(fmt.value for fmt in InputFormat), "odf"]),
        help="Input formats to accept. Use 'odf' for odt, ods, and odp. Defaults to all.",
    ),
    to_formats: list[OutputFormat] = typer.Option(
        None, "--to", help="Specify output formats. Defaults to Markdown."
    ),
    chunker_type: ChunkerType = typer.Option(
        ChunkerType.HYBRID,
        "--chunks-type",
        help="Chunker type for '--to chunks'.",
    ),
    chunk_max_tokens: int | None = typer.Option(
        None,
        "--chunks-max-tokens",
        help="Max tokens per chunk. Defaults to the tokenizer's own limit.",
    ),
    chunk_tokenizer: str = typer.Option(
        "sentence-transformers/all-MiniLM-L6-v2",
        "--chunks-tokenizer",
        help="HuggingFace tokenizer model name/path. Used only with --chunks-type hybrid.",
    ),
    show_layout: Annotated[
        bool,
        typer.Option(
            ...,
            help="If enabled, the page images will show the bounding-boxes of the items.",
        ),
    ] = False,
    headers: str = typer.Option(
        None,
        "--headers",
        help="Specify http request headers used when fetching url input sources in the form of a JSON string",
    ),
    html_image_headers: str = typer.Option(
        None,
        "--html-image-headers",
        help="Specify http request headers used when fetching HTML and EPUB image resources in the form of a JSON string. They are only sent to the source document's origin, or to the origins given with --html-image-headers-origin.",
    ),
    html_image_headers_origins: list[str] = typer.Option(
        None,
        "--html-image-headers-origin",
        help="Origin (e.g. https://cdn.example.com) allowed to receive --html-image-headers. Can be repeated. Replaces the default, which is the source document's origin.",
    ),
    image_export_mode: Annotated[
        ImageRefMode,
        typer.Option(
            ...,
            help="Image export mode for image-capable document outputs (JSON, YAML, HTML, HTML split-page, and Markdown). Text, DocTags, and WebVTT outputs do not export images. With `placeholder`, only the position of the image is marked in the output. In `embedded` mode, the image is embedded as base64 encoded string. In `referenced` mode, the image is exported in PNG format and referenced from the main exported document.",
        ),
    ] = ImageRefMode.EMBEDDED,
    html_image_fetch: Annotated[
        HtmlImageFetchMode,
        typer.Option(
            ...,
            "--html-image-fetch",
            help="Fetch image resources referenced by HTML and EPUB inputs. Choose none, local, remote, or all.",
        ),
    ] = HtmlImageFetchMode.NONE,
    pipeline: Annotated[
        ProcessingPipeline | None,
        typer.Option(
            ...,
            help=(
                "Choose the pipeline to process PDF or image files. The default is "
                "standard, or vlm when --vlm-model is given. The asr pipeline accepts "
                "only audio and video files."
            ),
        ),
    ] = None,
    vlm_model: Annotated[
        str | None,
        typer.Option(
            ...,
            metavar="NAME",
            help=(
                "Choose the VLM preset to use with PDF or image files. This selects "
                f"the vlm pipeline. With --pipeline vlm, the default is {DEFAULT_VLM_PRESET}. "
                "Run 'docling models --vlm' to list the presets."
            ),
        ),
    ] = None,
    vlm_max_new_tokens: Annotated[
        int | None,
        typer.Option(
            "--vlm-max-new-tokens",
            help="Override max_new_tokens for VLM conversion generation.",
        ),
    ] = None,
    doclang_tasks: Annotated[
        str | None,
        typer.Option(
            "--doclang-tasks",
            help=(
                "Comma-separated tasks for a doclang --vlm-model such as "
                "granite_docling_v2_2b, for example 'table,layout'. The model "
                "returns only these elements. Without layout the elements have no "
                "bounding boxes. detailed adds picture descriptions. Valid tasks: "
                + ", ".join(task.value for task in DocLangTask)
                + ". By default the model converts the full page."
            ),
        ),
    ] = None,
    trust_remote_code: Annotated[
        bool,
        typer.Option(
            "--trust-remote-code",
            help=(
                "Allow the local VLM engine to run code from the model "
                "repository. Some --vlm-model presets require it. Review the "
                "model's code at the preset's pinned revision first."
            ),
        ),
    ] = False,
    debug_vlm_native_output: Annotated[
        bool,
        typer.Option(
            "--debug-vlm-native-output",
            help=(
                "Write each page's unparsed VLM response to the document's "
                "debug output directory."
            ),
        ),
    ] = False,
    asr_model: Annotated[
        AsrModelType | None,
        typer.Option(
            ...,
            metavar="NAME",
            help=(
                "Choose the ASR model to use with audio/video files. These files use "
                f"the ASR model without --pipeline. The default is {DEFAULT_ASR_MODEL.value}. "
                "Run 'docling models --asr' to list the models."
            ),
        ),
    ] = None,
    asr_language: Annotated[
        str | None,
        typer.Option(
            "--asr-language",
            help="Source language for Transformers and mlx-audio ASR.",
        ),
    ] = None,
    asr_timestamps: Annotated[
        bool,
        typer.Option(
            "--asr-timestamps/--no-asr-timestamps",
            help=(
                "Give real phrase times with Granite Speech Plus. Each option costs one "
                "decoding pass. Other models ignore it."
            ),
        ),
    ] = True,
    asr_speakers: Annotated[
        bool,
        typer.Option(
            "--asr-speakers/--no-asr-speakers",
            help=(
                "Add speaker labels with Granite Speech Plus. Each option costs one "
                "decoding pass. Other models ignore it."
            ),
        ),
    ] = True,
    keep_media: Annotated[
        bool,
        typer.Option(
            "--keep-media/--no-keep-media",
            help=(
                "Reference audio and video inputs from their transcript, so that "
                "--to dclx stores them in the archive. The document then holds the "
                "input's local path. The video and audio that slides play (PPTX, "
                "ODP) are kept as well."
            ),
        ),
    ] = False,
    convert_media: Annotated[
        bool,
        typer.Option(
            "--convert-media/--no-convert-media",
            help=(
                "Transcribe the video and audio that slides play (PPTX, ODP), and "
                "sample the frames of their videos, into the track of each media "
                "object. Uses the --asr-* options like audio and video inputs."
            ),
        ),
    ] = False,
    keep_source: Annotated[
        bool,
        typer.Option(
            "--keep-source/--no-keep-source",
            help=(
                "Store the input file unchanged in the archive written by --to dclx, "
                "with its file name and media type."
            ),
        ),
    ] = False,
    video_sampling_mode: Annotated[
        Literal["fixed", "scene"],
        typer.Option(..., help="frame sampling mode."),
    ] = "fixed",
    video_frame_interval: Annotated[
        float,
        typer.Option(..., help="Seconds between frames in fixed interval mode."),
    ] = 10.0,
    video_cuts_per_minute: Annotated[
        float,
        typer.Option(
            ..., help="Target cuts per minute in scene mode (overrides prominence)."
        ),
    ] = 0.0,
    video_prominence: Annotated[
        float,
        typer.Option(
            ...,
            help="Scene change prominence threshold. 0 = auto (adapts sensitivity to video motion; recommended). Set a fixed value (e.g. 0.01) only to override.",
        ),
    ] = 0.0,
    video_diarization: Annotated[
        bool,
        typer.Option(
            ...,
            help="Enable speaker diarization (who said what). Requires resemblyzer.",
        ),
    ] = False,
    ocr: Annotated[
        bool,
        typer.Option(
            ..., help="If enabled, the bitmap content will be processed using OCR."
        ),
    ] = True,
    force_ocr: Annotated[
        bool,
        typer.Option(
            ...,
            help=(
                "DEPRECATED: use `--ocr-mode full_page` instead. "
                "Replace any existing text with OCR generated text over the full content."
            ),
        ),
    ] = False,
    ocr_mode: Annotated[
        OcrMode,
        typer.Option(
            ...,
            help="Which document regions are fed to the OCR engine.",
        ),
    ] = OcrMode.DEFAULT,
    replace_broken_text_layer: Annotated[
        bool,
        typer.Option(
            ...,
            help=(
                "Replace a page's PDF text with OCR when its text layer is broken, "
                "e.g. from a font whose glyphs were not mapped to real characters."
            ),
        ),
    ] = False,
    tables: Annotated[
        bool,
        typer.Option(
            ...,
            help="If enabled, the table structure model will be used to extract table information.",
        ),
    ] = True,
    extract_form_fields: Annotated[
        bool,
        typer.Option(
            ...,
            help=(
                "If enabled, native PDF form widgets (AcroForm) become fillable field "
                "values with field keys from printed text. Standard and legacy pipelines "
                "with the docling-parse backend only."
            ),
        ),
    ] = False,
    reading_order_separators: Annotated[
        bool,
        typer.Option(
            "--reading-order-separators/--no-reading-order-separators",
            help=(
                "Use visible horizontal and vertical PDF rules as structural "
                "signals for reading order."
            ),
        ),
    ] = True,
    heading_hierarchy: Annotated[
        bool,
        typer.Option(
            "--heading-hierarchy/--no-heading-hierarchy",
            help=(
                "Infer section-header levels for PDF and image inputs from the PDF "
                "bookmarks, the heading numbering and the font style. Standard and "
                "legacy pipelines only."
            ),
        ),
    ] = False,
    layout_engine: Annotated[
        str,
        typer.Option(
            ...,
            metavar=_choices_metavar(o.value for o in layout_engines_enum_internal),
            help=(
                f"The layout engine to use. When --allow-external-plugins is *not* set, the available values are: "
                f"{', '.join(o.value for o in layout_engines_enum_internal)}. "
                f"Use the option --show-external-plugins to see the options allowed with external plugins."
            ),
        ),
    ] = LayoutObjectDetectionOptions.kind,
    table_structure_engine: Annotated[
        str,
        typer.Option(
            ...,
            metavar=_choices_metavar(
                o.value for o in table_structure_engines_enum_internal
            ),
            help=(
                f"The table structure engine to use. When --allow-external-plugins is *not* set, the available values are: "
                f"{', '.join(o.value for o in table_structure_engines_enum_internal)}. "
                f"Use the option --show-external-plugins to see the options allowed with external plugins."
            ),
        ),
    ] = TableStructureOptions.kind,
    ocr_engine: Annotated[
        str,
        typer.Option(
            ...,
            metavar=_choices_metavar(o.value for o in ocr_engines_enum_internal),
            help=(
                f"The OCR engine to use. When --allow-external-plugins is *not* set, the available values are: "
                f"{', '.join(o.value for o in ocr_engines_enum_internal)}. "
                f"Use the option --show-external-plugins to see the options allowed with external plugins."
            ),
        ),
    ] = OcrAutoOptions.kind,
    ocr_option: Annotated[
        list[str] | None,
        typer.Option(
            "--ocr-option",
            metavar="KEY=VALUE",
            help=(
                "Set an option of the selected OCR engine, e.g. "
                "'--ocr-engine rapidocr --ocr-option model_size=tiny'. Repeatable. "
                'VALUE is read as JSON when possible (0.6, false, ["en","de"]), '
                "else as a string. Run 'docling options ocr <engine>' to list the keys."
            ),
        ),
    ] = None,
    layout_option: Annotated[
        list[str] | None,
        typer.Option(
            "--layout-option",
            metavar="KEY=VALUE",
            help=(
                "Set an option of the selected layout engine. Repeatable, same "
                "format as --ocr-option. Run 'docling options layout <engine>' to "
                "list the keys."
            ),
        ),
    ] = None,
    table_structure_option: Annotated[
        list[str] | None,
        typer.Option(
            "--table-structure-option",
            metavar="KEY=VALUE",
            help=(
                "Set an option of the selected table structure engine, e.g. "
                "'--table-structure-option mode=fast'. Repeatable, same format as "
                "--ocr-option. Run 'docling options table-structure <engine>' to "
                "list the keys."
            ),
        ),
    ] = None,
    ocr_lang: Annotated[
        str | None,
        typer.Option(
            ...,
            help=(
                "Comma-separated list of OCR languages. The OCR language can be provided in 2 ways:"
                " As a 'native' tag, which is specific to the selected OCR engine/backend, or as a"
                " canonicalized BCP-47 tag (e.g. 'en,de' or 'zh-Hant')."
                " By default the language is handled as a native tag and is passed through verbatim"
                " to the OCR engine. For example '--ocr-engine rapidocr --ocr-lang ch' is PP-OCR's"
                " Simplified Chinese, and '--ocr-engine tesseract --ocr-lang deu' is the deu.traineddata."
                f" A BCP-47 tag must be prefixed with '{OcrLanguageResolver._ISO_PREFIX}', e.g."
                f" '--ocr-engine rapidocr --ocr-lang {OcrLanguageResolver._ISO_PREFIX}zh-Hans'."
                " When an empty language is provided (--ocr-lang ''), the OCR engine chooses the language."
                " An empty language triggers the OSD script detection for Tesseract and selects a "
                " default language for the other engines."
                " In case of the Kserve engine, there is zero language validation. The entire input"
                " is pass through verbatim to the remote OCR engine."
                " To skip OCR entirely use --no-ocr."
            ),
        ),
    ] = None,
    psm: Annotated[
        int | None,
        typer.Option(
            ...,
            help=(
                "DEPRECATED: use `--ocr-option psm=N` instead. "
                "Page Segmentation Mode for the Tesseract OCR engines (0-13)."
            ),
        ),
    ] = None,
    pdf_backend: Annotated[
        PdfBackend,
        typer.Option(
            ...,
            help="The PDF backend to use.",
            metavar="[pypdfium2|docling_parse]",
        ),
    ] = PdfBackend.THREADED_DOCLING_PARSE,
    pdf_password: Annotated[
        str | None, typer.Option(..., help="Password for protected PDF documents")
    ] = None,
    page_range: Annotated[
        str | None,
        typer.Option(
            "--page-range",
            help="Only convert a range of pages, e.g. 1-4 (page numbers start at 1). "
            "Honored by the PDF, XLSX and PPTX backends.",
        ),
    ] = None,
    table_mode: Annotated[
        TableFormerMode,
        typer.Option(..., help="The mode to use in the table structure model."),
    ] = TableFormerMode.ACCURATE,
    enrich_code: Annotated[
        bool,
        typer.Option(..., help="Enable the code enrichment model in the pipeline."),
    ] = False,
    enrich_formula: Annotated[
        bool,
        typer.Option(..., help="Enable the formula enrichment model in the pipeline."),
    ] = False,
    enrich_picture_classes: Annotated[
        bool,
        typer.Option(
            ...,
            help="Enable the picture classification enrichment model in the pipeline.",
        ),
    ] = False,
    enrich_picture_description: Annotated[
        bool,
        typer.Option(..., help="Enable the picture description model in the pipeline."),
    ] = False,
    use_embedded_picture_images: Annotated[
        bool,
        typer.Option(
            ...,
            help=(
                "Use a directly extracted embedded PDF image when a picture region "
                "contains one safe image. Falls back to a rendered crop otherwise."
            ),
        ),
    ] = False,
    picture_description_max_new_tokens: Annotated[
        int | None,
        typer.Option(
            "--picture-description-max-new-tokens",
            help="Override max_new_tokens for picture description generation.",
        ),
    ] = None,
    enrich_chart_extraction: Annotated[
        bool,
        typer.Option(
            ..., help="Enable chart data extraction from bar, pie, and line charts."
        ),
    ] = False,
    chart_extraction_preset: Annotated[
        str,
        typer.Option(
            "--chart-extraction-preset",
            help=(
                "Choose the chart extraction preset. Available presets: "
                f"{', '.join(chart_extraction_preset_ids)}"
            ),
        ),
    ] = "granite_vision_v4",
    artifacts_path: Annotated[
        Path | None,
        typer.Option(..., help="If provided, the location of the model artifacts."),
    ] = None,
    enable_remote_services: Annotated[
        bool,
        typer.Option(
            ..., help="Must be enabled when using models connecting to remote services."
        ),
    ] = False,
    allow_external_plugins: Annotated[
        bool,
        typer.Option(
            ..., help="Must be enabled for loading modules from third-party plugins."
        ),
    ] = False,
    show_external_plugins: Annotated[
        bool,
        typer.Option(
            ...,
            help="List the third-party plugins which are available when the option --allow-external-plugins is set.",
            callback=show_external_plugins_callback,
            is_eager=True,
        ),
    ] = False,
    abort_on_error: Annotated[
        bool,
        typer.Option(
            ...,
            "--abort-on-error/--no-abort-on-error",
            help="If enabled, the processing will be aborted when the first error is encountered.",
        ),
    ] = False,
    fail_on: Annotated[
        FailOn,
        typer.Option("--fail-on", help=FAIL_ON_HELP),
    ] = FailOn.FAILURE,
    output: Annotated[
        Path, typer.Option(..., help="Output directory where results are saved.")
    ] = Path("."),
    output_file: Annotated[
        Path | None,
        typer.Option(
            "--output-file",
            help=(
                "Write the primary result to this exact path. Requires one input "
                "document and one output format."
            ),
        ),
    ] = None,
    verbose: Annotated[
        int,
        typer.Option(
            "--verbose",
            "-v",
            count=True,
            help="Set the verbosity level. -v for info logging, -vv for debug logging.",
        ),
    ] = 0,
    quiet: Annotated[
        bool,
        typer.Option(
            "--quiet",
            "-q",
            help="Suppress the per-file progress log emitted at default verbosity, "
            "restoring fully silent output (warnings and errors only). Has no "
            "effect when -v/--verbose is given.",
        ),
    ] = False,
    debug_visualize_cells: Annotated[
        bool,
        typer.Option(..., help="Enable debug output which visualizes the PDF cells"),
    ] = False,
    debug_visualize_ocr: Annotated[
        bool,
        typer.Option(..., help="Enable debug output which visualizes the OCR cells"),
    ] = False,
    debug_visualize_layout: Annotated[
        bool,
        typer.Option(
            ..., help="Enable debug output which visualizes the layout clusters"
        ),
    ] = False,
    debug_visualize_tables: Annotated[
        bool,
        typer.Option(..., help="Enable debug output which visualizes the table cells"),
    ] = False,
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            callback=version_callback,
            is_eager=True,
            help="Show version information.",
        ),
    ] = None,
    document_timeout: Annotated[
        float | None,
        typer.Option(
            ...,
            help="The timeout for processing each document, in seconds.",
        ),
    ] = None,
    num_threads: Annotated[
        int, typer.Option(..., help="Number of threads for model inference")
    ] = 4,
    parser_threads: Annotated[
        int | None,
        typer.Option(
            ...,
            help=(
                "Number of PDF parser threads used by `--pipeline native`. "
                "Defaults to all but one of the machine's CPU threads."
            ),
        ),
    ] = None,
    release_native_memory_every_n_pages: Annotated[
        int,
        typer.Option(
            ...,
            help=(
                "Release native parser memory after every N decoded pages when "
                "using the threaded docling-parse backend."
            ),
        ),
    ] = 128,
    device: Annotated[
        AcceleratorDevice, typer.Option(..., help="Accelerator device")
    ] = AcceleratorDevice.AUTO,
    docling_logo: Annotated[
        bool | None,
        typer.Option(
            "--logo", callback=logo_callback, is_eager=True, help="Docling logo"
        ),
    ] = None,
    page_batch_size: Annotated[
        int,
        typer.Option(
            "--page-batch-size",
            help=f"Number of pages processed in one batch. Default: {settings.perf.page_batch_size}",
        ),
    ] = settings.perf.page_batch_size,
    profiling: Annotated[
        bool,
        typer.Option(
            ...,
            help="If enabled, it summarizes profiling details for all conversion stages.",
        ),
    ] = False,
    save_profiling: Annotated[
        bool,
        typer.Option(
            ...,
            help="If enabled, it saves the profiling summaries to json.",
        ),
    ] = False,
    progress: Annotated[
        bool | None,
        typer.Option(
            "--progress/--no-progress",
            help="Show progress bars for pages and enrichment on stderr. On by "
            "default when stderr is a terminal and --quiet is not given.",
        ),
    ] = None,
):
    _require_local_model_stack("docling convert")

    # Heavy backend/converter/pipeline imports are deferred to here so the CLI
    # (and `convert-remote`) stay importable without the local PDF stack
    # (pypdfium2 / docling_parse). Only local `convert` needs them.
    from docling.backend.docling_parse_backend import (
        ThreadedDoclingParseDocumentBackend,
    )
    from docling.backend.image_backend import ImageDocumentBackend
    from docling.backend.mets_gbs_backend import MetsGbsDocumentBackend
    from docling.backend.pdf_backend import PdfDocumentBackend
    from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
    from docling.document_converter import (
        AudioFormatOption,
        DocumentConverter,
        EpubFormatOption,
        ExcelFormatOption,
        FormatOption,
        HTMLFormatOption,
        IWorkKeynoteFormatOption,
        IWorkNumbersFormatOption,
        IWorkPagesFormatOption,
        LatexFormatOption,
        MarkdownFormatOption,
        MediaWikiFormatOption,
        NativePdfFormatOption,
        OdpFormatOption,
        OdsFormatOption,
        OdtFormatOption,
        PdfFormatOption,
        PowerpointFormatOption,
        WordFormatOption,
    )
    from docling.pipeline.asr_pipeline import AsrPipeline
    from docling.pipeline.legacy_standard_pdf_pipeline import LegacyStandardPdfPipeline
    from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline
    from docling.pipeline.vlm_pipeline import VlmPipeline

    def _resolve_pdf_backend() -> tuple[type[PdfDocumentBackend], PdfBackendOptions]:
        selected_backend = normalize_pdf_backend(pdf_backend)
        password = SecretStr(pdf_password) if pdf_password is not None else None
        if selected_backend == PdfBackend.THREADED_DOCLING_PARSE:
            return (
                ThreadedDoclingParseDocumentBackend,
                ThreadedDoclingParseBackendOptions(
                    password=password,
                    parser_threads=num_threads,
                    release_native_memory_every_n_pages=(
                        release_native_memory_every_n_pages
                    ),
                ),
            )
        if selected_backend == PdfBackend.PYPDFIUM2:
            return PyPdfiumDocumentBackend, PdfBackendOptions(password=password)
        raise RuntimeError(f"Unexpected PDF backend type {selected_backend}")

    log_format = "%(asctime)s\t%(levelname)s\t%(name)s: %(message)s"

    if progress is None:
        progress = not quiet and ProgressPrinter.is_terminal(sys.stderr)

    if verbose == 0:
        logging.basicConfig(level=logging.WARNING, format=log_format)
        if not quiet:
            # Keep per-file progress visible at default verbosity so users running
            # long-running conversions (e.g. directories of audio files) can see
            # which input is currently in flight. --quiet opts back out for callers
            # (e.g. AI agents) that need fully silent output.
            # The progress printer shows the same per-file lines, and more.
            if not progress:
                logging.getLogger("docling.pipeline.base_pipeline").setLevel(
                    logging.INFO
                )
                logging.getLogger("docling.document_converter").setLevel(logging.INFO)
            # Model download, load and inference are the other long-running steps
            # with no output of their own: without these a multi-gigabyte fetch or
            # a slow first inference looks like the CLI has hung.
            logging.getLogger("docling.models.utils.hf_model_download").setLevel(
                logging.INFO
            )
            logging.getLogger("docling.models.inference_engines.vlm").setLevel(
                logging.INFO
            )
            logging.getLogger("docling.models.stages.vlm_convert").setLevel(
                logging.INFO
            )
    elif verbose == 1:
        logging.basicConfig(level=logging.INFO, format=log_format)
    else:
        logging.basicConfig(level=logging.DEBUG, format=log_format)

    settings.debug.visualize_cells = debug_visualize_cells
    settings.debug.visualize_layout = debug_visualize_layout
    settings.debug.visualize_tables = debug_visualize_tables
    settings.debug.visualize_ocr = debug_visualize_ocr
    settings.perf.page_batch_size = page_batch_size

    requested_from_formats = from_formats
    from_formats = _expand_from_formats(from_formats)

    pipeline = _resolve_pipeline(pipeline, vlm_model)
    parsed_doclang_tasks = (
        _parse_doclang_tasks(doclang_tasks) if doclang_tasks is not None else None
    )
    if parsed_doclang_tasks is not None and pipeline != ProcessingPipeline.VLM:
        raise typer.BadParameter(
            "--doclang-tasks needs a doclang --vlm-model, such as "
            "granite_docling_v2_2b.",
            param_hint="--doclang-tasks",
        )

    if pipeline == ProcessingPipeline.ASR:
        # Only audio and video have a transcription route. Other formats would
        # otherwise fall through to their default pipelines without notice.
        if requested_from_formats is None:
            from_formats = [InputFormat.AUDIO, InputFormat.VIDEO]
        elif not set(from_formats) <= {InputFormat.AUDIO, InputFormat.VIDEO}:
            raise typer.BadParameter(
                "--pipeline asr is only available for --from audio and --from video.",
                param_hint="--pipeline",
            )

    if pipeline == ProcessingPipeline.NATIVE:
        # The native pipeline reads the native content of a PDF; it has nothing to
        # offer for the other input formats, so it never silently handles them.
        if requested_from_formats is None:
            from_formats = [InputFormat.PDF]
        elif set(from_formats) != {InputFormat.PDF}:
            err_console.print(
                "[red]Error: --pipeline native is only available for --from pdf.[/red]"
            )
            raise typer.Abort()

    parsed_headers: dict[str, str] | None = None
    if headers is not None:
        headers_t = TypeAdapter(dict[str, str])
        parsed_headers = headers_t.validate_json(headers)

    parsed_page_range = _parse_page_range(page_range) or DEFAULT_PAGE_RANGE

    parsed_html_image_headers: dict[str, str] | None = None
    if html_image_headers is not None:
        headers_t = TypeAdapter(dict[str, str])
        parsed_html_image_headers = headers_t.validate_json(html_image_headers)

    html_fetch_images = html_image_fetch != HtmlImageFetchMode.NONE
    html_enable_local_fetch = html_image_fetch in {
        HtmlImageFetchMode.LOCAL,
        HtmlImageFetchMode.ALL,
    }
    html_enable_remote_fetch = html_image_fetch in {
        HtmlImageFetchMode.REMOTE,
        HtmlImageFetchMode.ALL,
    }
    if parsed_html_image_headers is not None and not html_enable_remote_fetch:
        err_console.print(
            "[red]Error: --html-image-headers requires --html-image-fetch remote or all.[/red]"
        )
        raise typer.Abort()
    if html_image_headers_origins and parsed_html_image_headers is None:
        err_console.print(
            "[red]Error: --html-image-headers-origin requires --html-image-headers.[/red]"
        )
        raise typer.Abort()

    if to_formats is None:
        to_formats = [OutputFormat.MARKDOWN]
    if (
        extract_form_fields
        and pipeline in {ProcessingPipeline.STANDARD, ProcessingPipeline.LEGACY}
        and OutputFormat.DOCTAGS in to_formats
    ):
        # DocTags has no tokens for form fields; the export raises on them.
        raise typer.BadParameter(
            "--extract-form-fields cannot be combined with `--to doctags`."
        )

    if profiling or save_profiling:
        settings.debug.profile_pipeline_timings = True

    with tempfile.TemporaryDirectory() as tempdir:
        input_doc_paths: list[Path | str] = []
        for source_index, src in enumerate(source):
            source_workdir = Path(tempdir) / f"source_{source_index}"
            try:
                if _is_http_url(src) and _is_html_source(src, from_formats):
                    input_doc_paths.append(src)
                    continue

                local_path = TypeAdapter(Path).validate_python(src)
                if local_path.exists():
                    if local_path.is_dir():
                        input_doc_paths.extend(
                            _iter_input_paths_from_directory(local_path, from_formats)
                        )
                    elif _is_office_lock_file(local_path):
                        _log.info(f"Ignoring temporary Office file: {local_path}")
                    elif _is_html_source(src, from_formats) or _is_latex_source(
                        local_path, from_formats
                    ):
                        # Keep the file in place: these backends resolve images
                        # and included files relative to the document.
                        input_doc_paths.append(local_path)
                    elif keep_media and any(
                        _name_matches_format(str(local_path), input_format)
                        for input_format in (InputFormat.AUDIO, InputFormat.VIDEO)
                    ):
                        # Keep the file in place: the transcript references it.
                        input_doc_paths.append(local_path)
                    else:
                        resolved_source = resolve_source_to_path(
                            source=src,
                            headers=parsed_headers,
                            workdir=source_workdir,
                        )
                        input_doc_paths.append(resolved_source)
                    continue

                # check if we can fetch some remote url
                resolved_source = resolve_source_to_path(
                    source=src,
                    headers=parsed_headers,
                    workdir=source_workdir,
                )
                input_doc_paths.append(resolved_source)
            except FileNotFoundError:
                err_console.print(
                    f"[red]Error: The input file {src} does not exist.[/red]"
                )
                raise typer.Abort()
            except (IsADirectoryError, PermissionError):
                # if the input matches to a file or a folder
                try:
                    local_path = TypeAdapter(Path).validate_python(src)
                    if local_path.exists() and local_path.is_dir():
                        input_doc_paths.extend(
                            _iter_input_paths_from_directory(local_path, from_formats)
                        )
                    elif local_path.exists():
                        if _is_office_lock_file(local_path):
                            _log.info(f"Ignoring temporary Office file: {local_path}")
                        else:
                            input_doc_paths.append(local_path)
                    else:
                        err_console.print(
                            f"[red]Error: The input file {src} does not exist.[/red]"
                        )
                        raise typer.Abort()
                except Exception as err:
                    err_console.print(f"[red]Error: Cannot read the input {src}.[/red]")
                    _log.info(err)  # will print more details if verbose is activated
                    raise typer.Abort()

        if output_file is not None:
            if len(input_doc_paths) != 1:
                err_console.print(
                    "[red]Error: --output-file requires exactly one input document.[/red]"
                )
                raise typer.Abort()
            if len(to_formats) != 1:
                err_console.print(
                    "[red]Error: --output-file requires exactly one output format.[/red]"
                )
                raise typer.Abort()

        export_flags = _export_flags_from_formats(to_formats)

        ocr_factory = get_ocr_factory(allow_external_plugins=allow_external_plugins)
        # Deprecated --force-ocr wins over --ocr-mode; warn when used.
        if force_ocr:
            warnings.warn(
                "`--force-ocr` is deprecated; use "
                f"`--ocr-mode {OcrMode.FULL_PAGE.value}` instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            resolved_ocr_mode = OcrMode.FULL_PAGE
        else:
            resolved_ocr_mode = ocr_mode
        ocr_kwargs: dict[str, Any] = {"mode": resolved_ocr_mode}
        ocr_flag_names = {
            "mode": "--ocr-mode",
            "lang": "--ocr-lang",
            "psm": "--psm",
            "replace_broken_text_layer": "--replace-broken-text-layer",
        }
        # `--ocr-mode` always has a value; count it as set only when it differs
        # from the default, so `--ocr-option mode=...` works on its own.
        explicit_ocr_fields = (
            {"mode"} if force_ocr or ocr_mode != OcrMode.DEFAULT else set()
        )
        # Like `--ocr-mode`, count the flag as set only when it is on, so
        # `--ocr-option replace_broken_text_layer=true` works on its own.
        if replace_broken_text_layer:
            ocr_kwargs["replace_broken_text_layer"] = True
            explicit_ocr_fields.add("replace_broken_text_layer")
        ocr_lang_list = _split_list(ocr_lang)
        # `_split_list` returns None only when the option was not given, so an
        # explicitly empty value reaches the engine as `lang=[]`: "your default".
        if ocr_lang_list is not None:
            ocr_kwargs["lang"] = ocr_lang_list
            explicit_ocr_fields.add("lang")
        if psm is not None:
            warnings.warn(
                "`--psm` is deprecated; use `--ocr-option psm=N` instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            # Only the Tesseract engines know `psm`; the other engines ignore it.
            if ocr_engine in (TesseractOcrOptions.kind, TesseractCliOcrOptions.kind):
                ocr_kwargs["psm"] = psm
                explicit_ocr_fields.add("psm")
        ocr_options = cast(
            OcrOptions,
            create_engine_options(
                ocr_factory,
                ocr_engine,
                flag_kwargs=ocr_kwargs,
                flag_names=ocr_flag_names,
                explicit_flag_fields=explicit_ocr_fields,
                option_values=ocr_option,
                param_hint="--ocr-option",
            ),
        )
        accelerator_options = AcceleratorOptions(num_threads=num_threads, device=device)
        pipeline_options: PipelineOptions
        format_options: dict[InputFormat, FormatOption] = {}
        backend, pdf_backend_options = _resolve_pdf_backend()

        layout_factory = get_layout_factory(
            allow_external_plugins=allow_external_plugins
        )
        layout_options = cast(
            BaseLayoutOptions,
            create_engine_options(
                layout_factory,
                layout_engine,
                flag_kwargs={},
                flag_names={},
                explicit_flag_fields=set(),
                option_values=layout_option,
                param_hint="--layout-option",
            ),
        )

        table_structure_factory = get_table_structure_factory(
            allow_external_plugins=allow_external_plugins
        )
        # Only TableFormer V1 has a `mode`; the other engines ignore --table-mode.
        table_kwargs: dict[str, Any] = (
            {"mode": table_mode}
            if table_structure_engine == TableStructureOptions.kind
            else {}
        )
        table_structure_options = cast(
            BaseTableStructureOptions,
            create_engine_options(
                table_structure_factory,
                table_structure_engine,
                flag_kwargs=table_kwargs,
                flag_names={"mode": "--table-mode"},
                explicit_flag_fields=(
                    {"mode"} if table_mode != TableFormerMode.ACCURATE else set()
                ),
                option_values=table_structure_option,
                param_hint="--table-structure-option",
            ),
        )

        try:
            chart_extraction_options = ChartExtractionVlmEngineOptions.from_preset(
                chart_extraction_preset
            )
        except KeyError as exc:
            raise typer.BadParameter(
                f"Unknown chart extraction preset {chart_extraction_preset!r}. "
                f"Available presets: {', '.join(chart_extraction_preset_ids)}",
                param_hint="--chart-extraction-preset",
            ) from exc

        if pipeline in {ProcessingPipeline.STANDARD, ProcessingPipeline.LEGACY}:
            pipeline_cls = (
                LegacyStandardPdfPipeline
                if pipeline == ProcessingPipeline.LEGACY
                else StandardPdfPipeline
            )
            pipeline_options = PdfPipelineOptions(
                allow_external_plugins=allow_external_plugins,
                enable_remote_services=enable_remote_services,
                accelerator_options=accelerator_options,
                do_ocr=ocr,
                ocr_options=ocr_options,
                do_table_structure=tables,
                extract_form_fields=extract_form_fields,
                use_reading_order_separators=reading_order_separators,
                heading_hierarchy_options=HeadingHierarchyOptions(
                    enabled=heading_hierarchy
                ),
                layout_options=layout_options,
                table_structure_options=table_structure_options,
                do_code_enrichment=enrich_code,
                do_formula_enrichment=enrich_formula,
                do_picture_description=enrich_picture_description,
                do_picture_classification=enrich_picture_classes,
                generate_picture_images=use_embedded_picture_images,
                use_embedded_picture_images=use_embedded_picture_images,
                do_chart_extraction=enrich_chart_extraction,
                chart_extraction_options=chart_extraction_options,
                document_timeout=document_timeout,
            )
            if picture_description_max_new_tokens is not None:
                pipeline_options.picture_description_options.generation_config[
                    "max_new_tokens"
                ] = picture_description_max_new_tokens

            if _should_generate_export_images(
                image_export_mode,
                to_formats,
            ):
                pipeline_options.generate_page_images = True
                pipeline_options.generate_picture_images = (
                    True  # FIXME: to be deprecated in version 3
                )
                pipeline_options.images_scale = 2
            pdf_format_option = PdfFormatOption(
                pipeline_cls=pipeline_cls,
                pipeline_options=pipeline_options,
                backend=backend,
                backend_options=pdf_backend_options,
            )
            mets_gbs_options = pipeline_options.model_copy()
            mets_gbs_options.do_ocr = False
            mets_gbs_format_option = PdfFormatOption(
                pipeline_options=mets_gbs_options,
                backend=MetsGbsDocumentBackend,
            )
            simple_format_option = ConvertPipelineOptions(
                do_picture_description=enrich_picture_description,
                do_picture_classification=enrich_picture_classes,
                do_chart_extraction=enrich_chart_extraction,
                chart_extraction_options=chart_extraction_options,
                keep_media=keep_media,
                do_media_conversion=convert_media,
            )
            if convert_media:
                simple_format_option.media_asr_options = _cli_asr_options(
                    asr_model, device, asr_language, asr_timestamps, asr_speakers
                )
            if artifacts_path is not None:
                simple_format_option.artifacts_path = artifacts_path
            if picture_description_max_new_tokens is not None:
                simple_format_option.picture_description_options.generation_config[
                    "max_new_tokens"
                ] = picture_description_max_new_tokens

            html_backend_options: HTMLBackendOptions | None = None
            if (
                html_fetch_images
                or html_enable_local_fetch
                or html_enable_remote_fetch
                or parsed_html_image_headers is not None
            ):
                html_backend_options = HTMLBackendOptions(
                    fetch_images=html_fetch_images,
                    enable_local_fetch=html_enable_local_fetch,
                    enable_remote_fetch=html_enable_remote_fetch,
                    headers=parsed_html_image_headers,
                    headers_allowed_origins=html_image_headers_origins or None,
                )

            # Use image-native backend for IMAGE to avoid pypdfium2 locking
            image_format_option = PdfFormatOption(
                pipeline_cls=pipeline_cls,
                pipeline_options=pipeline_options,
                backend=ImageDocumentBackend,
                backend_options=pdf_backend_options,
            )

            format_options = {
                InputFormat.PDF: pdf_format_option,
                InputFormat.IMAGE: image_format_option,
                InputFormat.METS_GBS: mets_gbs_format_option,
                InputFormat.IWORK_PAGES: IWorkPagesFormatOption(
                    pipeline_options=simple_format_option
                ),
                InputFormat.IWORK_KEYNOTE: IWorkKeynoteFormatOption(
                    pipeline_options=simple_format_option
                ),
                InputFormat.IWORK_NUMBERS: IWorkNumbersFormatOption(
                    pipeline_options=simple_format_option
                ),
                InputFormat.DOCX: WordFormatOption(
                    pipeline_options=simple_format_option
                ),
                InputFormat.PPTX: PowerpointFormatOption(
                    pipeline_options=simple_format_option
                ),
                InputFormat.XLSX: ExcelFormatOption(
                    pipeline_options=simple_format_option
                ),
                InputFormat.ODT: OdtFormatOption(pipeline_options=simple_format_option),
                InputFormat.ODP: OdpFormatOption(pipeline_options=simple_format_option),
                InputFormat.ODS: OdsFormatOption(pipeline_options=simple_format_option),
                InputFormat.HTML: HTMLFormatOption(
                    pipeline_options=simple_format_option,
                    backend_options=html_backend_options,
                ),
                InputFormat.EPUB: EpubFormatOption(
                    pipeline_options=simple_format_option,
                    backend_options=EpubBackendOptions(
                        fetch_images=html_fetch_images,
                        enable_local_fetch=html_enable_local_fetch,
                        enable_remote_fetch=html_enable_remote_fetch,
                    )
                    if (
                        html_fetch_images
                        or html_enable_local_fetch
                        or html_enable_remote_fetch
                    )
                    else None,
                ),
                InputFormat.MD: MarkdownFormatOption(
                    pipeline_options=simple_format_option
                ),
                InputFormat.MEDIAWIKI: MediaWikiFormatOption(
                    pipeline_options=simple_format_option
                ),
                InputFormat.LATEX: LatexFormatOption(
                    pipeline_options=simple_format_option,
                    backend_options=LatexBackendOptions(),
                ),
            }

        elif pipeline == ProcessingPipeline.NATIVE:
            normalized_pdf_backend = normalize_pdf_backend(pdf_backend)
            if normalized_pdf_backend not in (PdfBackend.THREADED_DOCLING_PARSE,):
                err_console.print(
                    f"[red]Error: --pipeline native requires a docling-parse PDF backend, "
                    f"got '{normalized_pdf_backend.value}'.[/red]"
                )
                raise typer.Abort()

            native_pipeline_options = NativePdfPipelineOptions(
                allow_external_plugins=allow_external_plugins,
                enable_remote_services=enable_remote_services,
                accelerator_options=accelerator_options,
                do_picture_description=enrich_picture_description,
                do_picture_classification=enrich_picture_classes,
                do_chart_extraction=enrich_chart_extraction,
                chart_extraction_options=chart_extraction_options,
                document_timeout=document_timeout,
            )
            if parser_threads is not None:
                native_pipeline_options.parser_threads = parser_threads
            # Rasterizing and encoding a page image costs more than parsing the
            # page, so only pay for it when an output actually carries images.
            if _should_generate_export_images(image_export_mode, to_formats):
                native_pipeline_options.images_scale = 2
            else:
                native_pipeline_options.generate_page_images = False
            pipeline_options = native_pipeline_options

            format_options = {
                InputFormat.PDF: NativePdfFormatOption(
                    pipeline_options=native_pipeline_options,
                    backend_options=ThreadedDoclingParseBackendOptions(
                        password=pdf_password,
                        parser_threads=native_pipeline_options.parser_threads,
                        release_native_memory_every_n_pages=(
                            release_native_memory_every_n_pages
                        ),
                        include_bitmap_images=(
                            native_pipeline_options.generate_picture_images
                        ),
                        render_pages=native_pipeline_options.generate_page_images,
                        render_scale=native_pipeline_options.images_scale,
                    ),
                )
            }

        elif pipeline == ProcessingPipeline.VLM:
            pipeline_options = VlmPipelineOptions(
                accelerator_options=accelerator_options,
                enable_remote_services=enable_remote_services,
                do_picture_classification=enrich_picture_classes,
                do_picture_description=enrich_picture_description,
                do_chart_extraction=enrich_chart_extraction,
                chart_extraction_options=chart_extraction_options,
            )
            if picture_description_max_new_tokens is not None:
                pipeline_options.picture_description_options.generation_config[
                    "max_new_tokens"
                ] = picture_description_max_new_tokens
            if _should_generate_export_images(image_export_mode, to_formats):
                pipeline_options.generate_page_images = True
                pipeline_options.generate_picture_images = True
                pipeline_options.images_scale = 2

            if vlm_model is None:
                vlm_model = DEFAULT_VLM_PRESET

            # Use the new preset system
            try:
                if (
                    parsed_doclang_tasks is not None
                    and VlmConvertOptions.get_preset(
                        vlm_model
                    ).model_spec.response_format
                    != ResponseFormat.DOCLANG
                ):
                    raise typer.BadParameter(
                        f"--vlm-model {vlm_model} does not use the doclang format. "
                        "Use a doclang preset, such as granite_docling_v2_2b.",
                        param_hint="--doclang-tasks",
                    )
                pipeline_options.vlm_options = VlmConvertOptions.from_preset(
                    vlm_model,
                    doclang=DocLangOptions(tasks=parsed_doclang_tasks),
                )
                if vlm_max_new_tokens is not None:
                    pipeline_options.vlm_options.model_spec.max_new_tokens = (
                        vlm_max_new_tokens
                    )
                vlm_engine_options = pipeline_options.vlm_options.engine_options
                if trust_remote_code and isinstance(
                    vlm_engine_options,
                    (
                        AutoInlineVlmEngineOptions,
                        TransformersVlmEngineOptions,
                        MlxVlmEngineOptions,
                        VllmVlmEngineOptions,
                    ),
                ):
                    vlm_engine_options.trust_remote_code = True
                _log.info(f"Using VLM preset: {vlm_model}")
            except KeyError:
                err_console.print(
                    f"[red]Error: VLM preset '{vlm_model}' not found.[/red]"
                )
                err_console.print(
                    f"[yellow]Available presets: {', '.join(vlm_preset_ids)}[/yellow]"
                )
                raise typer.Abort()

            pdf_format_option = PdfFormatOption(
                pipeline_cls=VlmPipeline,
                pipeline_options=pipeline_options,
                backend=backend,
                backend_options=pdf_backend_options,
            )
            image_format_option = PdfFormatOption(
                pipeline_cls=VlmPipeline,
                pipeline_options=pipeline_options,
                backend=ImageDocumentBackend,
            )

            format_options = {
                InputFormat.PDF: pdf_format_option,
                InputFormat.IMAGE: image_format_option,
            }

        # Set ASR options
        asr_pipeline_options = AsrPipelineOptions(
            accelerator_options=AcceleratorOptions(
                device=device,
                num_threads=num_threads,
            ),
            allow_external_plugins=allow_external_plugins,
            enable_remote_services=enable_remote_services,
            keep_media=keep_media,
            # artifacts_path = artifacts_path
        )

        transcribed_formats = (InputFormat.AUDIO, InputFormat.VIDEO) + (
            (InputFormat.PPTX, InputFormat.ODP) if convert_media else ()
        )
        if asr_model is not None and not any(
            _name_matches_format(str(path), input_format)
            for path in input_doc_paths
            for input_format in transcribed_formats
        ):
            _log.warning(
                "--asr-model has no effect because no input has an audio or "
                "video file extension, nor is a presentation with --convert-media."
            )

        asr_pipeline_options.asr_options = _cli_asr_options(
            asr_model, device, asr_language, asr_timestamps, asr_speakers
        )

        _log.debug(f"ASR pipeline_options: {asr_pipeline_options}")

        audio_format_option = AudioFormatOption(
            pipeline_cls=AsrPipeline,
            pipeline_options=asr_pipeline_options,
        )
        format_options[InputFormat.AUDIO] = audio_format_option

        # Video pipeline options
        # Deferred like the AsrPipeline/VlmPipeline
        # imports above: docling.pipeline.video_pipeline transitively pulls
        # in the ASR/diarization ML stack and video_frame_sampling pulls in
        # scipy, so we avoid paying that cost unless video input is used.
        # Check the expanded inputs, not the raw sources, so that videos found
        # in a directory or downloaded from a URL get these options too.
        has_video_source = InputFormat.VIDEO in from_formats and any(
            _name_matches_format(str(path), InputFormat.VIDEO)
            for path in input_doc_paths
        )
        if has_video_source:
            from docling.datamodel.pipeline_options import VideoPipelineOptions
            from docling.document_converter import VideoFormatOption
            from docling.pipeline.video_pipeline import VideoPipeline
            from docling.utils.video_frame_sampling import VideoFrameSamplingMode

            # Both sampling modes are usable with their defaults: fixed-interval
            # uses video_frame_interval, and scene-change auto-calibrates its
            # prominence threshold when neither --video-prominence nor
            # --video-cuts-per-minute is given (see _auto_prominence).
            video_pipeline_options = VideoPipelineOptions()
            video_pipeline_options.enable_diarization = video_diarization
            video_pipeline_options.keep_media = keep_media
            video_pipeline_options.document_timeout = document_timeout
            video_pipeline_options.asr_options = (
                asr_pipeline_options.asr_options.model_copy(deep=True)
            )
            if video_sampling_mode == "scene":
                video_pipeline_options.frame_sampling_mode = (
                    VideoFrameSamplingMode.SCENE_CHANGE
                )
                video_pipeline_options.cuts_per_minute = (
                    video_cuts_per_minute if video_cuts_per_minute > 0 else None
                )
                video_pipeline_options.scene_change_prominence = (
                    video_prominence if video_prominence > 0 else None
                )
            else:
                video_pipeline_options.frame_sampling_mode = (
                    VideoFrameSamplingMode.FIXED_INTERVAL
                )
                video_pipeline_options.frame_interval_seconds = video_frame_interval
            video_format_option = VideoFormatOption(
                pipeline_cls=VideoPipeline,
                pipeline_options=video_pipeline_options,
            )
            format_options[InputFormat.VIDEO] = video_format_option

        # Common options for all pipelines
        if artifacts_path is not None:
            # The asr pipeline has only asr_pipeline_options.
            if pipeline != ProcessingPipeline.ASR:
                pipeline_options.artifacts_path = artifacts_path
            asr_pipeline_options.artifacts_path = artifacts_path

        doc_converter = DocumentConverter(
            allowed_formats=from_formats,
            format_options=format_options,
        )
        if progress:
            doc_converter.progress_printer = ProgressPrinter(len(input_doc_paths))

        start_time = time.time()

        _log.info(f"paths: {input_doc_paths}")
        # Log records go through tqdm while the bars are shown, so they print
        # above the bars instead of tearing them.
        with logging_redirect_tqdm() if progress else nullcontext():
            conv_results = doc_converter.convert_all(
                input_doc_paths,
                headers=parsed_headers,
                raises_on_error=abort_on_error,
                page_range=parsed_page_range,
            )

            export_output_dir = (
                output_file.parent if output_file is not None else output
            )
            export_output_dir.mkdir(parents=True, exist_ok=True)
            summary = export_documents(
                conv_results,
                output_dir=export_output_dir,
                **export_flags,
                show_layout=show_layout,
                print_timings=profiling,
                export_timings=save_profiling,
                image_export_mode=image_export_mode,
                chunker_type=chunker_type,
                chunk_max_tokens=chunk_max_tokens,
                chunk_tokenizer=chunk_tokenizer,
                debug_vlm_native_output=debug_vlm_native_output,
                output_file=output_file,
                keep_source=keep_source,
            )

        end_time = time.time() - start_time

    _log.info(f"All documents were converted in {end_time:.2f} seconds.")

    if summary.should_fail(fail_on):
        raise typer.Exit(1)


class EngineStage(str, Enum):
    OCR = "ocr"
    LAYOUT = "layout"
    TABLE_STRUCTURE = "table-structure"


@app.command("options")
def show_engine_options(
    stage: Annotated[
        EngineStage,
        typer.Argument(help="The pipeline stage of the engine."),
    ],
    engine: Annotated[
        str | None,
        typer.Argument(
            help="The engine to describe. Omit it to list the engines of the stage."
        ),
    ] = None,
    allow_external_plugins: Annotated[
        bool,
        typer.Option(
            ..., help="Must be enabled for loading modules from third-party plugins."
        ),
    ] = False,
) -> None:
    """Show the KEY=VALUE options that `docling convert` accepts for an engine.

    The keys go to --ocr-option, --layout-option or --table-structure-option.
    """
    _require_local_model_stack("docling options")
    factory: BaseFactory
    if stage == EngineStage.OCR:
        factory = get_ocr_factory(allow_external_plugins=allow_external_plugins)
    elif stage == EngineStage.LAYOUT:
        factory = get_layout_factory(allow_external_plugins=allow_external_plugins)
    else:
        factory = get_table_structure_factory(
            allow_external_plugins=allow_external_plugins
        )

    if engine is None:
        for kind in factory.registered_kind:
            console.print(kind, highlight=False)
        return

    try:
        options_cls = find_options_class(factory, engine)
    except typer.BadParameter as err:
        err.param_hint = "ENGINE"
        raise
    table = rich.table.Table(title=f"Options of the {stage.value} engine {engine!r}")
    table.add_column("Key", style="bold", no_wrap=True)
    table.add_column("Type")
    table.add_column("Default")
    table.add_column("Description")
    for row in describe_options_class(options_cls):
        table.add_row(*(rich.markup.escape(cell) for cell in row))
    console.print(table)


class ModelListFormat(str, Enum):
    TABLE = "table"
    JSON = "json"


# Symbols for a terminal that can show them, and for one that cannot.
_BACKEND_SYMBOLS = {
    BackendState.SELECTED: "◉",
    BackendState.SUPPORTED: "●",
    BackendState.ALLOWED: "○",
}
_ASCII_BACKEND_SYMBOLS = {
    BackendState.SELECTED: "S",
    BackendState.SUPPORTED: "+",
    BackendState.ALLOWED: "o",
}
_BACKEND_LEGEND = {
    BackendState.SELECTED: "selected on this machine when you use the name of the row",
    BackendState.SUPPORTED: (
        "supported: the preset declares it. It can need other hardware or an extra"
    ),
    BackendState.ALLOWED: (
        "allowed: the preset does not restrict it and does not declare it. It can fail"
    ),
}


def _backend_symbols() -> dict[BackendState, str]:
    if (console.encoding or "").lower().startswith("utf"):
        return _BACKEND_SYMBOLS
    return _ASCII_BACKEND_SYMBOLS


def _print_model_table(model_table: ModelTable) -> None:
    symbols = _backend_symbols()
    table = rich.table.Table(
        title=model_table.title,
        title_justify="left",
        box=None,
        pad_edge=False,
        padding=(0, 1, 0, 0),
    )
    table.add_column("Model", no_wrap=True)
    for label in model_table.backends.values():
        table.add_column(label, justify="center", no_wrap=True)
    for label in model_table.features.values():
        table.add_column(label, justify="center", no_wrap=True)
    family = None
    for row in model_table.rows:
        if row.family != family:
            family = row.family
            table.add_row(f"[bold]{rich.markup.escape(family)}[/bold]")
        table.add_row(
            f"  {row.name}{' *' if row.name == model_table.default_model else ''}",
            *(
                symbols[row.backends[column]] if column in row.backends else ""
                for column in model_table.backends
            ),
            *("yes" if row.features[key] else "-" for key in model_table.features),
        )
    console.print(table, highlight=False)
    console.print()


@app.command("models")
def list_models(
    asr: Annotated[
        bool, typer.Option("--asr", help="List only the ASR models.")
    ] = False,
    vlm: Annotated[
        bool, typer.Option("--vlm", help="List only the VLM presets.")
    ] = False,
    family: Annotated[
        str | None,
        typer.Option(
            "--family", help="List only the models of a family, for example 'granite'."
        ),
    ] = None,
    output_format: Annotated[
        ModelListFormat, typer.Option("--format", help="The output format.")
    ] = ModelListFormat.TABLE,
) -> None:
    """List the VLM and ASR models, and the backends that can run them.

    Use a name with `docling convert --vlm-model` or `--asr-model`. To download a
    model, use `docling-tools models`.
    """
    show_all = asr == vlm
    tables: list[ModelTable] = []
    if asr or show_all:
        tables.append(
            ModelTable(
                kind="asr",
                title="ASR models",
                backends=ASR_BACKENDS,
                features=ASR_FEATURES,
                rows=asr_rows(_resolve_asr_options),
                default_model=AsrModelType.WHISPER_TINY.value,
            )
        )
    if vlm or show_all:
        tables.append(
            ModelTable(
                kind="vlm",
                title="VLM models",
                backends=VLM_BACKENDS,
                features=VLM_FEATURES,
                rows=vlm_rows(),
                default_model=DEFAULT_VLM_PRESET,
            )
        )
    if family is not None:
        needle = family.lower()
        tables = [
            replace(
                table,
                rows=[row for row in table.rows if needle in row.family.lower()],
            )
            for table in tables
        ]
        if not any(table.rows for table in tables):
            raise typer.BadParameter(
                f"No model has the family {family!r}.", param_hint="--family"
            )

    if output_format == ModelListFormat.JSON:
        typer.echo(
            json.dumps(
                [
                    {
                        "kind": table.kind,
                        "name": row.name,
                        "family": row.family,
                        "default": row.name == table.default_model,
                        "features": row.features,
                        "backends": {
                            column: row.backends[column].value
                            for column in table.backends
                            if column in row.backends
                        },
                    }
                    for table in tables
                    for row in table.rows
                ],
                indent=2,
            )
        )
        return

    for table in tables:
        if table.rows:
            _print_model_table(table)
    symbols = _backend_symbols()
    for state, meaning in _BACKEND_LEGEND.items():
        console.print(f"{symbols[state]}  {meaning}", highlight=False)
    console.print("*  default model", highlight=False)
    if any(table.kind == "asr" and table.rows for table in tables):
        console.print(
            "Times: real time ranges for speech on the selected backend. '-' gives "
            "one range for each decoding window or for the full audio.",
            highlight=False,
        )
        console.print(
            "Spk: speaker labels from the model. The video pipeline also has "
            "--video-diarization for every model.",
            highlight=False,
        )
    if any(table.kind == "vlm" and table.rows for table in tables):
        console.print(
            "Bbox: each item in the document has the page box that the model gives.",
            highlight=False,
        )
    if any(table.kind == "asr" and table.rows for table in tables):
        console.print(
            "ASR: add a suffix to a name to force one backend: _native, _mlx_whisper "
            "(or _mlx), _mlx_audio, _transformers, _s2t. For example, "
            "granite_speech_5_0_2b_transformers. A row without the selected symbol "
            "needs a suffix.",
            highlight=False,
        )


# Register `convert-remote` only when the service-client extra is installed.
# Imported here (after `app`, `export_documents`, and the source-collection
# helpers are defined) so the command is attached before the click app is built
# below.
try:
    from docling.cli.remote import register as _register_remote
except ImportError:
    _log.debug(
        "Skipping `convert-remote` registration because service-client dependencies are unavailable."
    )
else:
    _register_remote(app)

click_app = typer.main.get_command(app)

if __name__ == "__main__":
    app()
