# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
from enum import Enum
from importlib.util import find_spec
from typing import NamedTuple

from pydantic import (
    AnyUrl,
)

from docling.datamodel.accelerator_options import AcceleratorDevice
from docling.datamodel.asr_presets import (
    AsrEngineConfig,
    AsrModelPreset,
    AsrModelSpec,
)
from docling.datamodel.pipeline_options_asr_model import (
    # AsrResponseFormat,
    # ApiAsrOptions,
    InferenceAsrFramework,
    InlineAsrMlxWhisperOptions,
    InlineAsrNativeWhisperOptions,
    InlineAsrOptions,
    InlineAsrWhisperS2TOptions,
    TransformersModelType,
)

_log = logging.getLogger(__name__)


def _detect_hardware_and_libraries() -> tuple[bool, bool]:
    """
    Detect Apple Silicon MPS availability and whether mlx-whisper is installed.

    Returns:
        tuple: (has_mps, has_mlx_whisper)
            - has_mps: True if Apple Silicon MPS is available
            - has_mlx_whisper: True if mlx-whisper package is installed
    """
    # Check for Apple Silicon MPS
    try:
        import torch

        has_mps = torch.backends.mps.is_built() and torch.backends.mps.is_available()
    except ImportError:
        has_mps = False

    # Importing mlx_whisper initializes Metal; only the ASR model should do that.
    has_mlx_whisper = find_spec("mlx_whisper") is not None

    return has_mps, has_mlx_whisper


def _get_whisper_tiny_model():
    """
    Get the best Whisper Tiny model for the current hardware.

    Auto-selection:
    - MLX Whisper on Apple Silicon (if MPS available + mlx-whisper installed)
    - Native Whisper otherwise

    WhisperS2T is never auto-selected; use the explicit *_S2T model options to
    opt into the experimental WhisperS2T backend.
    """
    has_mps, has_mlx_whisper = _detect_hardware_and_libraries()

    # MLX on Apple Silicon
    if has_mps and has_mlx_whisper:
        return InlineAsrMlxWhisperOptions(
            repo_id="mlx-community/whisper-tiny-mlx",
            inference_framework=InferenceAsrFramework.MLX,
            task="transcribe",
            word_timestamps=True,
            no_speech_threshold=0.6,
            logprob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )

    # Native Whisper (default)
    return InlineAsrNativeWhisperOptions(
        repo_id="tiny",
        inference_framework=InferenceAsrFramework.WHISPER,
        verbose=True,
        timestamps=True,
        word_timestamps=True,
        temperature=0.0,
        max_new_tokens=256,
        max_time_chunk=30.0,
    )


# Create the model instance
WHISPER_TINY = _get_whisper_tiny_model()


def _get_whisper_small_model():
    """
    Get the best Whisper Small model for the current hardware.

    Auto-selection:
    - MLX Whisper on Apple Silicon (if MPS available + mlx-whisper installed)
    - Native Whisper otherwise

    WhisperS2T is never auto-selected; use the explicit *_S2T model options to
    opt into the experimental WhisperS2T backend.
    """
    has_mps, has_mlx_whisper = _detect_hardware_and_libraries()

    # MLX on Apple Silicon
    if has_mps and has_mlx_whisper:
        return InlineAsrMlxWhisperOptions(
            repo_id="mlx-community/whisper-small-mlx",
            inference_framework=InferenceAsrFramework.MLX,
            task="transcribe",
            word_timestamps=True,
            no_speech_threshold=0.6,
            logprob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )

    # Native Whisper (default)
    return InlineAsrNativeWhisperOptions(
        repo_id="small",
        inference_framework=InferenceAsrFramework.WHISPER,
        verbose=True,
        timestamps=True,
        word_timestamps=True,
        temperature=0.0,
        max_new_tokens=256,
        max_time_chunk=30.0,
    )


# Create the model instance
WHISPER_SMALL = _get_whisper_small_model()


def _get_whisper_medium_model():
    """
    Get the best Whisper Medium model for the current hardware.

    Auto-selection:
    - MLX Whisper on Apple Silicon (if MPS available + mlx-whisper installed)
    - Native Whisper otherwise

    WhisperS2T is never auto-selected; use the explicit *_S2T model options to
    opt into the experimental WhisperS2T backend.
    """
    has_mps, has_mlx_whisper = _detect_hardware_and_libraries()

    # MLX on Apple Silicon
    if has_mps and has_mlx_whisper:
        return InlineAsrMlxWhisperOptions(
            repo_id="mlx-community/whisper-medium-mlx-8bit",
            inference_framework=InferenceAsrFramework.MLX,
            task="transcribe",
            word_timestamps=True,
            no_speech_threshold=0.6,
            logprob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )

    # Native Whisper (default)
    return InlineAsrNativeWhisperOptions(
        repo_id="medium",
        inference_framework=InferenceAsrFramework.WHISPER,
        verbose=True,
        timestamps=True,
        word_timestamps=True,
        temperature=0.0,
        max_new_tokens=256,
        max_time_chunk=30.0,
    )


# Create the model instance
WHISPER_MEDIUM = _get_whisper_medium_model()


def _get_whisper_base_model():
    """
    Get the best Whisper Base model for the current hardware.

    Auto-selection:
    - MLX Whisper on Apple Silicon (if MPS available + mlx-whisper installed)
    - Native Whisper otherwise

    WhisperS2T is never auto-selected; use the explicit *_S2T model options to
    opt into the experimental WhisperS2T backend.
    """
    has_mps, has_mlx_whisper = _detect_hardware_and_libraries()

    # MLX on Apple Silicon
    if has_mps and has_mlx_whisper:
        return InlineAsrMlxWhisperOptions(
            repo_id="mlx-community/whisper-base-mlx",
            inference_framework=InferenceAsrFramework.MLX,
            task="transcribe",
            word_timestamps=True,
            no_speech_threshold=0.6,
            logprob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )

    # Native Whisper (default)
    return InlineAsrNativeWhisperOptions(
        repo_id="base",
        inference_framework=InferenceAsrFramework.WHISPER,
        verbose=True,
        timestamps=True,
        word_timestamps=True,
        temperature=0.0,
        max_new_tokens=256,
        max_time_chunk=30.0,
    )


# Create the model instance
WHISPER_BASE = _get_whisper_base_model()


def _get_whisper_large_model():
    """
    Get the best Whisper Large model for the current hardware.

    Auto-selection:
    - MLX Whisper on Apple Silicon (if MPS available + mlx-whisper installed)
    - Native Whisper otherwise

    WhisperS2T is never auto-selected; use the explicit *_S2T model options to
    opt into the experimental WhisperS2T backend.
    """
    has_mps, has_mlx_whisper = _detect_hardware_and_libraries()

    # MLX on Apple Silicon
    if has_mps and has_mlx_whisper:
        return InlineAsrMlxWhisperOptions(
            repo_id="mlx-community/whisper-large-mlx-8bit",
            inference_framework=InferenceAsrFramework.MLX,
            task="transcribe",
            word_timestamps=True,
            no_speech_threshold=0.6,
            logprob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )

    # Native Whisper (default)
    return InlineAsrNativeWhisperOptions(
        repo_id="large",
        inference_framework=InferenceAsrFramework.WHISPER,
        verbose=True,
        timestamps=True,
        word_timestamps=True,
        temperature=0.0,
        max_new_tokens=256,
        max_time_chunk=30.0,
    )


# Create the model instance
WHISPER_LARGE = _get_whisper_large_model()


def _get_whisper_turbo_model():
    """
    Get the best Whisper Turbo model for the current hardware.

    Auto-selection:
    - MLX Whisper on Apple Silicon (if MPS available + mlx-whisper installed)
    - Native Whisper otherwise

    WhisperS2T is never auto-selected; use the explicit *_S2T model options to
    opt into the experimental WhisperS2T backend.
    """
    has_mps, has_mlx_whisper = _detect_hardware_and_libraries()

    # MLX on Apple Silicon
    if has_mps and has_mlx_whisper:
        return InlineAsrMlxWhisperOptions(
            repo_id="mlx-community/whisper-turbo",
            inference_framework=InferenceAsrFramework.MLX,
            task="transcribe",
            word_timestamps=True,
            no_speech_threshold=0.6,
            logprob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )

    # Native Whisper (default)
    return InlineAsrNativeWhisperOptions(
        repo_id="turbo",
        inference_framework=InferenceAsrFramework.WHISPER,
        verbose=True,
        timestamps=True,
        word_timestamps=True,
        temperature=0.0,
        max_new_tokens=256,
        max_time_chunk=30.0,
    )


# Create the model instance
WHISPER_TURBO = _get_whisper_turbo_model()

# =============================================================================
# Explicit MLX Whisper model options for users who want to force MLX usage
# =============================================================================

WHISPER_TINY_MLX = InlineAsrMlxWhisperOptions(
    repo_id="mlx-community/whisper-tiny-mlx",
    inference_framework=InferenceAsrFramework.MLX,
    task="transcribe",
    word_timestamps=True,
    no_speech_threshold=0.6,
    logprob_threshold=-1.0,
    compression_ratio_threshold=2.4,
)

WHISPER_SMALL_MLX = InlineAsrMlxWhisperOptions(
    repo_id="mlx-community/whisper-small-mlx",
    inference_framework=InferenceAsrFramework.MLX,
    task="transcribe",
    word_timestamps=True,
    no_speech_threshold=0.6,
    logprob_threshold=-1.0,
    compression_ratio_threshold=2.4,
)

WHISPER_MEDIUM_MLX = InlineAsrMlxWhisperOptions(
    repo_id="mlx-community/whisper-medium-mlx-8bit",
    inference_framework=InferenceAsrFramework.MLX,
    task="transcribe",
    word_timestamps=True,
    no_speech_threshold=0.6,
    logprob_threshold=-1.0,
    compression_ratio_threshold=2.4,
)

WHISPER_BASE_MLX = InlineAsrMlxWhisperOptions(
    repo_id="mlx-community/whisper-base-mlx",
    inference_framework=InferenceAsrFramework.MLX,
    task="transcribe",
    word_timestamps=True,
    no_speech_threshold=0.6,
    logprob_threshold=-1.0,
    compression_ratio_threshold=2.4,
)

WHISPER_LARGE_MLX = InlineAsrMlxWhisperOptions(
    repo_id="mlx-community/whisper-large-mlx-8bit",
    inference_framework=InferenceAsrFramework.MLX,
    task="transcribe",
    word_timestamps=True,
    no_speech_threshold=0.6,
    logprob_threshold=-1.0,
    compression_ratio_threshold=2.4,
)

WHISPER_TURBO_MLX = InlineAsrMlxWhisperOptions(
    repo_id="mlx-community/whisper-turbo",
    inference_framework=InferenceAsrFramework.MLX,
    task="transcribe",
    word_timestamps=True,
    no_speech_threshold=0.6,
    logprob_threshold=-1.0,
    compression_ratio_threshold=2.4,
)

# =============================================================================
# Explicit Native Whisper model options for users who want to force native usage
# =============================================================================

WHISPER_TINY_NATIVE = InlineAsrNativeWhisperOptions(
    repo_id="tiny",
    inference_framework=InferenceAsrFramework.WHISPER,
    verbose=True,
    timestamps=True,
    word_timestamps=True,
    temperature=0.0,
    max_new_tokens=256,
    max_time_chunk=30.0,
)

WHISPER_SMALL_NATIVE = InlineAsrNativeWhisperOptions(
    repo_id="small",
    inference_framework=InferenceAsrFramework.WHISPER,
    verbose=True,
    timestamps=True,
    word_timestamps=True,
    temperature=0.0,
    max_new_tokens=256,
    max_time_chunk=30.0,
)

WHISPER_MEDIUM_NATIVE = InlineAsrNativeWhisperOptions(
    repo_id="medium",
    inference_framework=InferenceAsrFramework.WHISPER,
    verbose=True,
    timestamps=True,
    word_timestamps=True,
    temperature=0.0,
    max_new_tokens=256,
    max_time_chunk=30.0,
)

WHISPER_BASE_NATIVE = InlineAsrNativeWhisperOptions(
    repo_id="base",
    inference_framework=InferenceAsrFramework.WHISPER,
    verbose=True,
    timestamps=True,
    word_timestamps=True,
    temperature=0.0,
    max_new_tokens=256,
    max_time_chunk=30.0,
)

WHISPER_LARGE_NATIVE = InlineAsrNativeWhisperOptions(
    repo_id="large",
    inference_framework=InferenceAsrFramework.WHISPER,
    verbose=True,
    timestamps=True,
    word_timestamps=True,
    temperature=0.0,
    max_new_tokens=256,
    max_time_chunk=30.0,
)

WHISPER_TURBO_NATIVE = InlineAsrNativeWhisperOptions(
    repo_id="turbo",
    inference_framework=InferenceAsrFramework.WHISPER,
    verbose=True,
    timestamps=True,
    word_timestamps=True,
    temperature=0.0,
    max_new_tokens=256,
    max_time_chunk=30.0,
)

# English-only OpenAI Whisper checkpoints (part of openai-whisper's registry)

WHISPER_TINY_EN_NATIVE = InlineAsrNativeWhisperOptions(
    repo_id="tiny.en",
    inference_framework=InferenceAsrFramework.WHISPER,
    verbose=True,
    timestamps=True,
    word_timestamps=True,
    temperature=0.0,
    max_new_tokens=256,
    max_time_chunk=30.0,
)

WHISPER_BASE_EN_NATIVE = InlineAsrNativeWhisperOptions(
    repo_id="base.en",
    inference_framework=InferenceAsrFramework.WHISPER,
    verbose=True,
    timestamps=True,
    word_timestamps=True,
    temperature=0.0,
    max_new_tokens=256,
    max_time_chunk=30.0,
)

WHISPER_SMALL_EN_NATIVE = InlineAsrNativeWhisperOptions(
    repo_id="small.en",
    inference_framework=InferenceAsrFramework.WHISPER,
    verbose=True,
    timestamps=True,
    word_timestamps=True,
    temperature=0.0,
    max_new_tokens=256,
    max_time_chunk=30.0,
)

WHISPER_MEDIUM_EN_NATIVE = InlineAsrNativeWhisperOptions(
    repo_id="medium.en",
    inference_framework=InferenceAsrFramework.WHISPER,
    verbose=True,
    timestamps=True,
    word_timestamps=True,
    temperature=0.0,
    max_new_tokens=256,
    max_time_chunk=30.0,
)

# Distil-Whisper models (English-only). These are not part of openai-whisper's
# registry; the ASR pipeline loads them from the OpenAI-format checkpoints
# published in the distil-whisper Hugging Face repos.

WHISPER_DISTIL_SMALL_EN_NATIVE = InlineAsrNativeWhisperOptions(
    repo_id="distil-small.en",
    inference_framework=InferenceAsrFramework.WHISPER,
    language="en",
    verbose=True,
    timestamps=True,
    word_timestamps=True,
    temperature=0.0,
    max_new_tokens=256,
    max_time_chunk=30.0,
)

WHISPER_DISTIL_MEDIUM_EN_NATIVE = InlineAsrNativeWhisperOptions(
    repo_id="distil-medium.en",
    inference_framework=InferenceAsrFramework.WHISPER,
    language="en",
    verbose=True,
    timestamps=True,
    word_timestamps=True,
    temperature=0.0,
    max_new_tokens=256,
    max_time_chunk=30.0,
)

WHISPER_DISTIL_LARGE_V3_NATIVE = InlineAsrNativeWhisperOptions(
    repo_id="distil-large-v3",
    inference_framework=InferenceAsrFramework.WHISPER,
    language="en",
    verbose=True,
    timestamps=True,
    word_timestamps=True,
    temperature=0.0,
    max_new_tokens=256,
    max_time_chunk=30.0,
)

WHISPER_DISTIL_LARGE_V3_5_NATIVE = InlineAsrNativeWhisperOptions(
    repo_id="distil-large-v3.5",
    inference_framework=InferenceAsrFramework.WHISPER,
    language="en",
    verbose=True,
    timestamps=True,
    word_timestamps=True,
    temperature=0.0,
    max_new_tokens=256,
    max_time_chunk=30.0,
)

# Distil-Whisper models are not part of openai-whisper's model registry, but
# their Hugging Face repos publish the checkpoint in the original OpenAI
# format, which whisper.load_model() accepts as a local file path.
_DISTIL_WHISPER_OPENAI_CHECKPOINTS: dict[str, tuple[str, str, str]] = {
    "distil-small.en": (
        "distil-whisper/distil-small.en",
        "original-model.bin",
        "9e4a67ca4569c30be43a3fe7fba1621e504f0093",
    ),
    "distil-medium.en": (
        "distil-whisper/distil-medium.en",
        "original-model.bin",
        "6e61418885eaf4d5cc9f64e508e80ac5b4c052b7",
    ),
    "distil-large-v3": (
        "distil-whisper/distil-large-v3-openai",
        "model.bin",
        "81941037893cb90dc82af45bc5dc5146ab0a818f",
    ),
    "distil-large-v3.5": (
        "distil-whisper/distil-large-v3.5-openai",
        "model.bin",
        "24c117e115e74a9979c49f65cff75c5552dc3652",
    ),
}


def _distil_whisper_prefetch_name(model_name: str) -> str:
    return "whisper_" + model_name.replace("-", "_").replace(".", "_")


# =============================================================================
# WhisperS2T Models (CTranslate2 backend - fastest option for CPU/CUDA)
# =============================================================================

# Tiny models
WHISPER_TINY_S2T = InlineAsrWhisperS2TOptions(
    repo_id="tiny",
    inference_framework=InferenceAsrFramework.WHISPER_S2T,
    language="en",
    task="transcribe",
    torch_dtype="float16",
    batch_size=16,
    beam_size=1,
)

WHISPER_TINY_EN_S2T = InlineAsrWhisperS2TOptions(
    repo_id="tiny.en",
    inference_framework=InferenceAsrFramework.WHISPER_S2T,
    language="en",
    task="transcribe",
    torch_dtype="float16",
    batch_size=16,
    beam_size=1,
)

# Base models
WHISPER_BASE_S2T = InlineAsrWhisperS2TOptions(
    repo_id="base",
    inference_framework=InferenceAsrFramework.WHISPER_S2T,
    language="en",
    task="transcribe",
    torch_dtype="float16",
    batch_size=12,
    beam_size=1,
)

WHISPER_BASE_EN_S2T = InlineAsrWhisperS2TOptions(
    repo_id="base.en",
    inference_framework=InferenceAsrFramework.WHISPER_S2T,
    language="en",
    task="transcribe",
    torch_dtype="float16",
    batch_size=12,
    beam_size=1,
)

# Small models
WHISPER_SMALL_S2T = InlineAsrWhisperS2TOptions(
    repo_id="small",
    inference_framework=InferenceAsrFramework.WHISPER_S2T,
    language="en",
    task="transcribe",
    torch_dtype="float16",
    batch_size=8,
    beam_size=1,
)

WHISPER_SMALL_EN_S2T = InlineAsrWhisperS2TOptions(
    repo_id="small.en",
    inference_framework=InferenceAsrFramework.WHISPER_S2T,
    language="en",
    task="transcribe",
    torch_dtype="float16",
    batch_size=8,
    beam_size=1,
)

WHISPER_DISTIL_SMALL_EN_S2T = InlineAsrWhisperS2TOptions(
    repo_id="distil-small.en",
    inference_framework=InferenceAsrFramework.WHISPER_S2T,
    language="en",
    task="transcribe",
    torch_dtype="float16",
    batch_size=10,
    beam_size=1,
)

# Medium models
WHISPER_MEDIUM_S2T = InlineAsrWhisperS2TOptions(
    repo_id="medium",
    inference_framework=InferenceAsrFramework.WHISPER_S2T,
    language="en",
    task="transcribe",
    torch_dtype="float16",
    batch_size=6,
    beam_size=1,
)

WHISPER_MEDIUM_EN_S2T = InlineAsrWhisperS2TOptions(
    repo_id="medium.en",
    inference_framework=InferenceAsrFramework.WHISPER_S2T,
    language="en",
    task="transcribe",
    torch_dtype="float16",
    batch_size=6,
    beam_size=1,
)

WHISPER_DISTIL_MEDIUM_EN_S2T = InlineAsrWhisperS2TOptions(
    repo_id="distil-medium.en",
    inference_framework=InferenceAsrFramework.WHISPER_S2T,
    language="en",
    task="transcribe",
    torch_dtype="float16",
    batch_size=8,
    beam_size=1,
)

# Large models
WHISPER_LARGE_V3_S2T = InlineAsrWhisperS2TOptions(
    repo_id="large-v3",
    inference_framework=InferenceAsrFramework.WHISPER_S2T,
    language="en",
    task="transcribe",
    torch_dtype="float16",
    batch_size=4,
    beam_size=1,
)

WHISPER_DISTIL_LARGE_V3_S2T = InlineAsrWhisperS2TOptions(
    repo_id="distil-large-v3",
    inference_framework=InferenceAsrFramework.WHISPER_S2T,
    language="en",
    task="transcribe",
    torch_dtype="float16",
    batch_size=6,
    beam_size=1,
)

WHISPER_DISTIL_LARGE_V3_5_S2T = InlineAsrWhisperS2TOptions(
    repo_id="distil-large-v3.5",
    inference_framework=InferenceAsrFramework.WHISPER_S2T,
    language="en",
    task="transcribe",
    torch_dtype="float16",
    batch_size=6,
    beam_size=1,
)

WHISPER_LARGE_V3_TURBO_S2T = InlineAsrWhisperS2TOptions(
    repo_id="large-v3-turbo",
    inference_framework=InferenceAsrFramework.WHISPER_S2T,
    language="en",
    task="transcribe",
    torch_dtype="float16",
    batch_size=6,
    beam_size=1,
)

_WHISPER_S2T_PRESETS: dict[str, InlineAsrWhisperS2TOptions] = {
    preset.repo_id: preset
    for preset in (
        WHISPER_TINY_S2T,
        WHISPER_TINY_EN_S2T,
        WHISPER_BASE_S2T,
        WHISPER_BASE_EN_S2T,
        WHISPER_SMALL_S2T,
        WHISPER_SMALL_EN_S2T,
        WHISPER_DISTIL_SMALL_EN_S2T,
        WHISPER_MEDIUM_S2T,
        WHISPER_MEDIUM_EN_S2T,
        WHISPER_DISTIL_MEDIUM_EN_S2T,
        WHISPER_LARGE_V3_S2T,
        WHISPER_DISTIL_LARGE_V3_S2T,
        WHISPER_DISTIL_LARGE_V3_5_S2T,
        WHISPER_LARGE_V3_TURBO_S2T,
    )
}

_WHISPER_S2T_COMPUTE_TYPES = ("float32", "float16", "bfloat16")


def _whisper_s2t_compute_type(torch_dtype: str | None, device: str) -> str:
    if (
        device == "cpu"
        or torch_dtype is None
        or torch_dtype not in _WHISPER_S2T_COMPUTE_TYPES
    ):
        return "float32"
    return torch_dtype


def _whisper_s2t_prefetch_name(model_name: str) -> str:
    return "whisper_" + model_name.replace("-", "_").replace(".", "_") + "_s2t"


# =============================================================================
# Note on auto-selecting models
# =============================================================================
# The main WHISPER_* models (WHISPER_TURBO, WHISPER_BASE, etc.) automatically
# select the best implementation based on available hardware and libraries:
#
# Priority order:
#   1. MLX Whisper - Used on Apple Silicon when mlx-whisper is installed
#   2. Native Whisper - Default on all other hardware
#
# WhisperS2T is an optional, experimental backend and is never auto-selected.
# Use the explicit _MLX, _NATIVE, or _S2T variants if you need to force a
# specific implementation regardless of hardware detection.
# =============================================================================


_WHISPER_EXPORTS = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx-8bit",
    "large": "mlx-community/whisper-large-mlx-8bit",
    "turbo": "mlx-community/whisper-turbo",
}

# mlx-audio needs a WhisperProcessor, so it cannot load the `_WHISPER_EXPORTS`
# checkpoints, which hold only a config and weights.
_WHISPER_MLX_AUDIO_EXPORTS = {
    "tiny": AsrEngineConfig(
        repo_id="mlx-community/whisper-tiny-asr-fp16",
        revision="77fa3f52b482ec80d086df55f893065a9baab172",
    ),
}


def _whisper_engine_overrides(
    size: str, mlx_whisper_repo_id: str
) -> dict[InferenceAsrFramework, AsrEngineConfig]:
    overrides = {
        InferenceAsrFramework.MLX_WHISPER: AsrEngineConfig(repo_id=mlx_whisper_repo_id),
    }
    if size in _WHISPER_MLX_AUDIO_EXPORTS:
        overrides[InferenceAsrFramework.MLX_AUDIO] = _WHISPER_MLX_AUDIO_EXPORTS[size]
    return overrides


WHISPER_ASR_PRESETS: dict[str, AsrModelPreset] = {
    size: AsrModelPreset(
        preset_id=f"whisper_{size}",
        default_engine_type=InferenceAsrFramework.TRANSFORMERS,
        model_spec=AsrModelSpec(
            name=f"Whisper {size}",
            default_repo_id=(
                "openai/whisper-large-v3-turbo"
                if size == "turbo"
                else f"openai/whisper-{size}"
            ),
            supported_engines={
                InferenceAsrFramework.TRANSFORMERS,
                InferenceAsrFramework.MLX_WHISPER,
                *(
                    {InferenceAsrFramework.MLX_AUDIO}
                    if size in _WHISPER_MLX_AUDIO_EXPORTS
                    else set()
                ),
            },
            engine_overrides=_whisper_engine_overrides(size, mlx_repo_id),
        ),
    )
    for size, mlx_repo_id in _WHISPER_EXPORTS.items()
}

WHISPER_TINY_TRANSFORMERS = WHISPER_ASR_PRESETS["tiny"].to_options()
WHISPER_BASE_TRANSFORMERS = WHISPER_ASR_PRESETS["base"].to_options()
WHISPER_SMALL_TRANSFORMERS = WHISPER_ASR_PRESETS["small"].to_options()
WHISPER_MEDIUM_TRANSFORMERS = WHISPER_ASR_PRESETS["medium"].to_options()
WHISPER_LARGE_TRANSFORMERS = WHISPER_ASR_PRESETS["large"].to_options()
WHISPER_TURBO_TRANSFORMERS = WHISPER_ASR_PRESETS["turbo"].to_options()

# Explicit mlx-whisper presets. `*_MLX` use the same backend through the `mlx` alias.
WHISPER_TINY_MLX_WHISPER = WHISPER_ASR_PRESETS["tiny"].to_options(
    InferenceAsrFramework.MLX_WHISPER
)
WHISPER_BASE_MLX_WHISPER = WHISPER_ASR_PRESETS["base"].to_options(
    InferenceAsrFramework.MLX_WHISPER
)
WHISPER_SMALL_MLX_WHISPER = WHISPER_ASR_PRESETS["small"].to_options(
    InferenceAsrFramework.MLX_WHISPER
)
WHISPER_MEDIUM_MLX_WHISPER = WHISPER_ASR_PRESETS["medium"].to_options(
    InferenceAsrFramework.MLX_WHISPER
)
WHISPER_LARGE_MLX_WHISPER = WHISPER_ASR_PRESETS["large"].to_options(
    InferenceAsrFramework.MLX_WHISPER
)
WHISPER_TURBO_MLX_WHISPER = WHISPER_ASR_PRESETS["turbo"].to_options(
    InferenceAsrFramework.MLX_WHISPER
)

GRANITE_4_0_1B_SPEECH_PRESET = AsrModelPreset(
    preset_id="granite_4_0_1b_speech",
    default_engine_type=InferenceAsrFramework.TRANSFORMERS,
    model_spec=AsrModelSpec(
        name="Granite 4.0 1B Speech",
        default_repo_id="ibm-granite/granite-4.0-1b-speech",
        model_family="granite",
        supported_engines={InferenceAsrFramework.TRANSFORMERS},
    ),
)
NEMOTRON_3_5_ASR_STREAMING_PRESET = AsrModelPreset(
    preset_id="nemotron_3_5_asr_streaming_0_6b",
    default_engine_type=InferenceAsrFramework.TRANSFORMERS,
    model_spec=AsrModelSpec(
        name="Nemotron 3.5 ASR Streaming 0.6B",
        default_repo_id="nvidia/nemotron-3.5-asr-streaming-0.6b",
        model_family="nemotron",
        supported_engines={
            InferenceAsrFramework.TRANSFORMERS,
            InferenceAsrFramework.MLX_AUDIO,
        },
        engine_overrides={
            InferenceAsrFramework.MLX_AUDIO: AsrEngineConfig(
                repo_id="mlx-community/nemotron-3.5-asr-streaming-0.6b",
                revision="e550040c0478027ed679b2b6b0d055502c103663",
            )
        },
    ),
)

GRANITE_4_0_1B_SPEECH = GRANITE_4_0_1B_SPEECH_PRESET.to_options()
NEMOTRON_3_5_ASR_STREAMING = NEMOTRON_3_5_ASR_STREAMING_PRESET.to_auto_options()


GRANITE_SPEECH_5_0_2B_PRESET = AsrModelPreset(
    preset_id="granite_speech_5_0_2b",
    default_engine_type=InferenceAsrFramework.TRANSFORMERS,
    model_spec=AsrModelSpec(
        name="Granite Speech 5.0 2B",
        default_repo_id="ibm-granite/granite-speech-5.0-2b",
        revision="f4e68169fa2a5751acc4b5da9957855e5e8fc3f1",
        model_family="granite",
        supported_engines={
            InferenceAsrFramework.TRANSFORMERS,
            InferenceAsrFramework.MLX_AUDIO,
        },
    ),
)
GRANITE_SPEECH_5_0_2B = GRANITE_SPEECH_5_0_2B_PRESET.to_auto_options()

GRANITE_SPEECH_5_0_470M_TURBOCTC_PRESET = AsrModelPreset(
    preset_id="granite_speech_5_0_470m_turboctc",
    default_engine_type=InferenceAsrFramework.TRANSFORMERS,
    model_spec=AsrModelSpec(
        name="Granite Speech 5.0 470M TurboCTC",
        default_repo_id="ibm-granite/granite-speech-5.0-470m-turboctc",
        revision="1dd23f46f6d4e6eae2531982ba2e33220086dd97",
        model_family="granite_ctc",
        supported_engines={
            InferenceAsrFramework.TRANSFORMERS,
            InferenceAsrFramework.MLX_AUDIO,
        },
    ),
)
GRANITE_SPEECH_5_0_470M_TURBOCTC = (
    GRANITE_SPEECH_5_0_470M_TURBOCTC_PRESET.to_auto_options()
)

GRANITE_SPEECH_5_0_470M_TURBOCTC_NC_PRESET = AsrModelPreset(
    preset_id="granite_speech_5_0_470m_turboctc_nc",
    default_engine_type=InferenceAsrFramework.TRANSFORMERS,
    model_spec=AsrModelSpec(
        name="Granite Speech 5.0 470M TurboCTC NC",
        default_repo_id="ibm-granite/granite-speech-5.0-470m-turboctc-nc",
        revision="af0a8e8663defc902944ebdae0d29a5219be11a3",
        model_family="granite_ctc",
        supported_engines={InferenceAsrFramework.TRANSFORMERS},
    ),
)
GRANITE_SPEECH_5_0_470M_TURBOCTC_NC = (
    GRANITE_SPEECH_5_0_470M_TURBOCTC_NC_PRESET.to_options()
)

GRANITE_SPEECH_4_1_2B_PRESET = AsrModelPreset(
    preset_id="granite_speech_4_1_2b",
    default_engine_type=InferenceAsrFramework.TRANSFORMERS,
    model_spec=AsrModelSpec(
        name="Granite Speech 4.1 2B",
        default_repo_id="ibm-granite/granite-speech-4.1-2b",
        revision="de575db64086f84fdc79da4932d1076e965bc546",
        model_family="granite",
        supported_engines={InferenceAsrFramework.TRANSFORMERS},
    ),
)
GRANITE_SPEECH_4_1_2B = GRANITE_SPEECH_4_1_2B_PRESET.to_options()

GRANITE_SPEECH_4_1_2B_PLUS_PRESET = AsrModelPreset(
    preset_id="granite_speech_4_1_2b_plus",
    default_engine_type=InferenceAsrFramework.TRANSFORMERS,
    model_spec=AsrModelSpec(
        name="Granite Speech 4.1 2B Plus",
        default_repo_id="ibm-granite/granite-speech-4.1-2b-plus",
        revision="e69efe37f97b6283c61f5a8dadda2b3eb67765d6",
        model_family="granite_plus",
        supported_engines={
            InferenceAsrFramework.TRANSFORMERS,
            InferenceAsrFramework.MLX_AUDIO,
        },
    ),
)
GRANITE_SPEECH_4_1_2B_PLUS = GRANITE_SPEECH_4_1_2B_PLUS_PRESET.to_auto_options()


NEMOTRON_SPEECH_STREAMING_EN_0_6B_PRESET = AsrModelPreset(
    preset_id="nemotron_speech_streaming_en_0_6b",
    default_engine_type=InferenceAsrFramework.TRANSFORMERS,
    model_spec=AsrModelSpec(
        name="Nemotron Speech Streaming English 0.6B",
        default_repo_id="nvidia/nemotron-speech-streaming-en-0.6b",
        revision="ebe59e5a817142986528bbbee5dba8db7b38ed50",
        model_family="nemotron",
        supported_engines={
            InferenceAsrFramework.TRANSFORMERS,
            InferenceAsrFramework.MLX_AUDIO,
        },
    ),
)
NEMOTRON_SPEECH_STREAMING_EN_0_6B = (
    NEMOTRON_SPEECH_STREAMING_EN_0_6B_PRESET.to_auto_options()
)

PARAKEET_CTC_1_1B_PRESET = AsrModelPreset(
    preset_id="parakeet_ctc_1_1b",
    default_engine_type=InferenceAsrFramework.TRANSFORMERS,
    model_spec=AsrModelSpec(
        name="Parakeet CTC 1.1B",
        default_repo_id="nvidia/parakeet-ctc-1.1b",
        revision="20e63a0fed6aedba145b74b826dbd41df0941730",
        model_family="parakeet",
        supported_engines={
            InferenceAsrFramework.TRANSFORMERS,
            InferenceAsrFramework.MLX_AUDIO,
        },
        engine_overrides={
            InferenceAsrFramework.MLX_AUDIO: AsrEngineConfig(
                repo_id="mlx-community/parakeet-ctc-1.1b",
                revision="295d0c0557aef0c445db79b3d09c9a94a69ffeaf",
            )
        },
    ),
)
PARAKEET_CTC_1_1B = PARAKEET_CTC_1_1B_PRESET.to_auto_options()


ADDITIONAL_ASR_PRESETS: dict[str, AsrModelPreset] = {
    preset.preset_id: preset
    for preset in (
        GRANITE_SPEECH_5_0_2B_PRESET,
        GRANITE_SPEECH_5_0_470M_TURBOCTC_PRESET,
        GRANITE_SPEECH_5_0_470M_TURBOCTC_NC_PRESET,
        GRANITE_SPEECH_4_1_2B_PRESET,
        GRANITE_SPEECH_4_1_2B_PLUS_PRESET,
        NEMOTRON_SPEECH_STREAMING_EN_0_6B_PRESET,
        PARAKEET_CTC_1_1B_PRESET,
    )
}

# Explicit mlx-audio presets. Each one pins a commit SHA.
WHISPER_TINY_MLX_AUDIO = WHISPER_ASR_PRESETS["tiny"].to_options(
    InferenceAsrFramework.MLX_AUDIO
)
GRANITE_SPEECH_4_1_2B_PLUS_MLX_AUDIO = GRANITE_SPEECH_4_1_2B_PLUS_PRESET.to_options(
    InferenceAsrFramework.MLX_AUDIO
)
GRANITE_SPEECH_5_0_2B_MLX_AUDIO = GRANITE_SPEECH_5_0_2B_PRESET.to_options(
    InferenceAsrFramework.MLX_AUDIO
)
GRANITE_SPEECH_5_0_470M_TURBOCTC_MLX_AUDIO = (
    GRANITE_SPEECH_5_0_470M_TURBOCTC_PRESET.to_options(InferenceAsrFramework.MLX_AUDIO)
)
NEMOTRON_3_5_ASR_STREAMING_MLX_AUDIO = NEMOTRON_3_5_ASR_STREAMING_PRESET.to_options(
    InferenceAsrFramework.MLX_AUDIO
)
NEMOTRON_SPEECH_STREAMING_EN_0_6B_MLX_AUDIO = (
    NEMOTRON_SPEECH_STREAMING_EN_0_6B_PRESET.to_options(InferenceAsrFramework.MLX_AUDIO)
)
PARAKEET_CTC_1_1B_MLX_AUDIO = PARAKEET_CTC_1_1B_PRESET.to_options(
    InferenceAsrFramework.MLX_AUDIO
)

# Explicit Transformers presets. The names without a suffix select the engine by machine.
GRANITE_SPEECH_4_1_2B_PLUS_TRANSFORMERS = GRANITE_SPEECH_4_1_2B_PLUS_PRESET.to_options(
    InferenceAsrFramework.TRANSFORMERS
)
GRANITE_SPEECH_5_0_2B_TRANSFORMERS = GRANITE_SPEECH_5_0_2B_PRESET.to_options(
    InferenceAsrFramework.TRANSFORMERS
)
GRANITE_SPEECH_5_0_470M_TURBOCTC_TRANSFORMERS = (
    GRANITE_SPEECH_5_0_470M_TURBOCTC_PRESET.to_options(
        InferenceAsrFramework.TRANSFORMERS
    )
)
NEMOTRON_3_5_ASR_STREAMING_TRANSFORMERS = NEMOTRON_3_5_ASR_STREAMING_PRESET.to_options(
    InferenceAsrFramework.TRANSFORMERS
)
NEMOTRON_SPEECH_STREAMING_EN_0_6B_TRANSFORMERS = (
    NEMOTRON_SPEECH_STREAMING_EN_0_6B_PRESET.to_options(
        InferenceAsrFramework.TRANSFORMERS
    )
)
PARAKEET_CTC_1_1B_TRANSFORMERS = PARAKEET_CTC_1_1B_PRESET.to_options(
    InferenceAsrFramework.TRANSFORMERS
)


class AsrModelType(str, Enum):
    GRANITE_SPEECH_5_0_2B = "granite_speech_5_0_2b"
    GRANITE_SPEECH_5_0_470M_TURBOCTC = "granite_speech_5_0_470m_turboctc"
    GRANITE_SPEECH_5_0_470M_TURBOCTC_NC = "granite_speech_5_0_470m_turboctc_nc"
    GRANITE_SPEECH_4_1_2B = "granite_speech_4_1_2b"
    GRANITE_SPEECH_4_1_2B_PLUS = "granite_speech_4_1_2b_plus"
    NEMOTRON_SPEECH_STREAMING_EN_0_6B = "nemotron_speech_streaming_en_0_6b"
    PARAKEET_CTC_1_1B = "parakeet_ctc_1_1b"
    GRANITE_4_0_1B_SPEECH = "granite_4_0_1b_speech"
    NEMOTRON_3_5_ASR_STREAMING = "nemotron_3_5_asr_streaming"
    # Auto-selecting models (choose best implementation for hardware)
    WHISPER_TINY = "whisper_tiny"
    WHISPER_BASE = "whisper_base"
    WHISPER_SMALL = "whisper_small"
    WHISPER_MEDIUM = "whisper_medium"
    WHISPER_LARGE = "whisper_large"
    WHISPER_TURBO = "whisper_turbo"

    # Transformers-format Whisper checkpoints
    WHISPER_TINY_TRANSFORMERS = "whisper_tiny_transformers"
    WHISPER_BASE_TRANSFORMERS = "whisper_base_transformers"
    WHISPER_SMALL_TRANSFORMERS = "whisper_small_transformers"
    WHISPER_MEDIUM_TRANSFORMERS = "whisper_medium_transformers"
    WHISPER_LARGE_TRANSFORMERS = "whisper_large_transformers"
    WHISPER_TURBO_TRANSFORMERS = "whisper_turbo_transformers"

    # Explicit MLX models (force MLX implementation)
    WHISPER_TINY_MLX = "whisper_tiny_mlx"
    WHISPER_SMALL_MLX = "whisper_small_mlx"
    WHISPER_MEDIUM_MLX = "whisper_medium_mlx"
    WHISPER_BASE_MLX = "whisper_base_mlx"
    WHISPER_LARGE_MLX = "whisper_large_mlx"
    WHISPER_TURBO_MLX = "whisper_turbo_mlx"

    # Explicit mlx-whisper models (`*_MLX` select the same backend through the alias)
    WHISPER_TINY_MLX_WHISPER = "whisper_tiny_mlx_whisper"
    WHISPER_SMALL_MLX_WHISPER = "whisper_small_mlx_whisper"
    WHISPER_MEDIUM_MLX_WHISPER = "whisper_medium_mlx_whisper"
    WHISPER_BASE_MLX_WHISPER = "whisper_base_mlx_whisper"
    WHISPER_LARGE_MLX_WHISPER = "whisper_large_mlx_whisper"
    WHISPER_TURBO_MLX_WHISPER = "whisper_turbo_mlx_whisper"

    # Explicit mlx-audio models (Apple Silicon, no torch)
    WHISPER_TINY_MLX_AUDIO = "whisper_tiny_mlx_audio"
    GRANITE_SPEECH_4_1_2B_PLUS_MLX_AUDIO = "granite_speech_4_1_2b_plus_mlx_audio"
    GRANITE_SPEECH_5_0_2B_MLX_AUDIO = "granite_speech_5_0_2b_mlx_audio"
    GRANITE_SPEECH_5_0_470M_TURBOCTC_MLX_AUDIO = (
        "granite_speech_5_0_470m_turboctc_mlx_audio"
    )
    NEMOTRON_3_5_ASR_STREAMING_MLX_AUDIO = "nemotron_3_5_asr_streaming_mlx_audio"
    NEMOTRON_SPEECH_STREAMING_EN_0_6B_MLX_AUDIO = (
        "nemotron_speech_streaming_en_0_6b_mlx_audio"
    )
    PARAKEET_CTC_1_1B_MLX_AUDIO = "parakeet_ctc_1_1b_mlx_audio"

    # Explicit Transformers models (the names without a suffix select by machine)
    GRANITE_SPEECH_4_1_2B_PLUS_TRANSFORMERS = "granite_speech_4_1_2b_plus_transformers"
    GRANITE_SPEECH_5_0_2B_TRANSFORMERS = "granite_speech_5_0_2b_transformers"
    GRANITE_SPEECH_5_0_470M_TURBOCTC_TRANSFORMERS = (
        "granite_speech_5_0_470m_turboctc_transformers"
    )
    NEMOTRON_3_5_ASR_STREAMING_TRANSFORMERS = "nemotron_3_5_asr_streaming_transformers"
    NEMOTRON_SPEECH_STREAMING_EN_0_6B_TRANSFORMERS = (
        "nemotron_speech_streaming_en_0_6b_transformers"
    )
    PARAKEET_CTC_1_1B_TRANSFORMERS = "parakeet_ctc_1_1b_transformers"

    # Explicit Native models (force native implementation)
    WHISPER_TINY_NATIVE = "whisper_tiny_native"
    WHISPER_SMALL_NATIVE = "whisper_small_native"
    WHISPER_MEDIUM_NATIVE = "whisper_medium_native"
    WHISPER_BASE_NATIVE = "whisper_base_native"
    WHISPER_LARGE_NATIVE = "whisper_large_native"
    WHISPER_TURBO_NATIVE = "whisper_turbo_native"
    WHISPER_TINY_EN_NATIVE = "whisper_tiny_en_native"
    WHISPER_BASE_EN_NATIVE = "whisper_base_en_native"
    WHISPER_SMALL_EN_NATIVE = "whisper_small_en_native"
    WHISPER_MEDIUM_EN_NATIVE = "whisper_medium_en_native"
    WHISPER_DISTIL_SMALL_EN_NATIVE = "whisper_distil_small_en_native"
    WHISPER_DISTIL_MEDIUM_EN_NATIVE = "whisper_distil_medium_en_native"
    WHISPER_DISTIL_LARGE_V3_NATIVE = "whisper_distil_large_v3_native"
    WHISPER_DISTIL_LARGE_V3_5_NATIVE = "whisper_distil_large_v3_5_native"

    # Explicit WhisperS2T models (CTranslate2 backend - fastest)
    WHISPER_TINY_S2T = "whisper_tiny_s2t"
    WHISPER_TINY_EN_S2T = "whisper_tiny_en_s2t"
    WHISPER_BASE_S2T = "whisper_base_s2t"
    WHISPER_BASE_EN_S2T = "whisper_base_en_s2t"
    WHISPER_SMALL_S2T = "whisper_small_s2t"
    WHISPER_SMALL_EN_S2T = "whisper_small_en_s2t"
    WHISPER_DISTIL_SMALL_EN_S2T = "whisper_distil_small_en_s2t"
    WHISPER_MEDIUM_S2T = "whisper_medium_s2t"
    WHISPER_MEDIUM_EN_S2T = "whisper_medium_en_s2t"
    WHISPER_DISTIL_MEDIUM_EN_S2T = "whisper_distil_medium_en_s2t"
    WHISPER_LARGE_V3_S2T = "whisper_large_v3_s2t"
    WHISPER_DISTIL_LARGE_V3_S2T = "whisper_distil_large_v3_s2t"
    WHISPER_DISTIL_LARGE_V3_5_S2T = "whisper_distil_large_v3_5_s2t"
    WHISPER_LARGE_V3_TURBO_S2T = "whisper_large_v3_turbo_s2t"


class _AsrPresetEntry(NamedTuple):
    """A built-in ASR preset with its human-readable name and description."""

    options: InlineAsrOptions | AsrModelPreset
    name: str
    description: str


# The public ASR presets, by ID: one per model, without an engine suffix.
# `InlineAsrOptions.from_preset()` resolves them. An `AsrModelPreset` selects its
# engine for the device when it is resolved.
_ASR_PRESETS: dict[AsrModelType, _AsrPresetEntry] = {
    AsrModelType.GRANITE_SPEECH_5_0_2B: _AsrPresetEntry(
        GRANITE_SPEECH_5_0_2B_PRESET,
        "Granite Speech 5.0 2B",
        "Granite Speech 5.0 2B (ibm-granite/granite-speech-5.0-2b) with Transformers, or mlx-audio on Apple Silicon when it is available.",
    ),
    AsrModelType.GRANITE_SPEECH_5_0_470M_TURBOCTC: _AsrPresetEntry(
        GRANITE_SPEECH_5_0_470M_TURBOCTC_PRESET,
        "Granite Speech 5.0 470M TurboCTC",
        "Granite Speech 5.0 470M TurboCTC (ibm-granite/granite-speech-5.0-470m-turboctc) with Transformers, or mlx-audio on Apple Silicon when it is available.",
    ),
    AsrModelType.GRANITE_SPEECH_5_0_470M_TURBOCTC_NC: _AsrPresetEntry(
        GRANITE_SPEECH_5_0_470M_TURBOCTC_NC_PRESET,
        "Granite Speech 5.0 470M TurboCTC NC",
        "Granite Speech 5.0 470M TurboCTC NC (ibm-granite/granite-speech-5.0-470m-turboctc-nc) with Transformers.",
    ),
    AsrModelType.GRANITE_SPEECH_4_1_2B: _AsrPresetEntry(
        GRANITE_SPEECH_4_1_2B_PRESET,
        "Granite Speech 4.1 2B",
        "Granite Speech 4.1 2B (ibm-granite/granite-speech-4.1-2b) with Transformers.",
    ),
    AsrModelType.GRANITE_SPEECH_4_1_2B_PLUS: _AsrPresetEntry(
        GRANITE_SPEECH_4_1_2B_PLUS_PRESET,
        "Granite Speech 4.1 2B Plus",
        "Granite Speech 4.1 2B Plus (ibm-granite/granite-speech-4.1-2b-plus) with Transformers, or mlx-audio on Apple Silicon when it is available.",
    ),
    AsrModelType.NEMOTRON_SPEECH_STREAMING_EN_0_6B: _AsrPresetEntry(
        NEMOTRON_SPEECH_STREAMING_EN_0_6B_PRESET,
        "Nemotron Speech Streaming English 0.6B",
        "Nemotron Speech Streaming English 0.6B (nvidia/nemotron-speech-streaming-en-0.6b) with Transformers, or mlx-audio on Apple Silicon when it is available.",
    ),
    AsrModelType.PARAKEET_CTC_1_1B: _AsrPresetEntry(
        PARAKEET_CTC_1_1B_PRESET,
        "Parakeet CTC 1.1B",
        "Parakeet CTC 1.1B (nvidia/parakeet-ctc-1.1b) with Transformers, or mlx-audio on Apple Silicon when it is available.",
    ),
    AsrModelType.GRANITE_4_0_1B_SPEECH: _AsrPresetEntry(
        GRANITE_4_0_1B_SPEECH,
        "Granite 4.0 1B Speech",
        "Granite 4.0 1B Speech (ibm-granite/granite-4.0-1b-speech) with Transformers.",
    ),
    AsrModelType.NEMOTRON_3_5_ASR_STREAMING: _AsrPresetEntry(
        NEMOTRON_3_5_ASR_STREAMING_PRESET,
        "Nemotron 3.5 ASR Streaming 0.6B",
        "Nemotron 3.5 ASR Streaming 0.6B (nvidia/nemotron-3.5-asr-streaming-0.6b) with Transformers, or mlx-audio on Apple Silicon when it is available.",
    ),
    AsrModelType.WHISPER_TINY: _AsrPresetEntry(
        WHISPER_TINY,
        "Whisper tiny",
        "Whisper tiny with MLX Whisper on Apple Silicon and native Whisper otherwise.",
    ),
    AsrModelType.WHISPER_BASE: _AsrPresetEntry(
        WHISPER_BASE,
        "Whisper base",
        "Whisper base with MLX Whisper on Apple Silicon and native Whisper otherwise.",
    ),
    AsrModelType.WHISPER_SMALL: _AsrPresetEntry(
        WHISPER_SMALL,
        "Whisper small",
        "Whisper small with MLX Whisper on Apple Silicon and native Whisper otherwise.",
    ),
    AsrModelType.WHISPER_MEDIUM: _AsrPresetEntry(
        WHISPER_MEDIUM,
        "Whisper medium",
        "Whisper medium with MLX Whisper on Apple Silicon and native Whisper otherwise.",
    ),
    AsrModelType.WHISPER_LARGE: _AsrPresetEntry(
        WHISPER_LARGE,
        "Whisper large",
        "Whisper large with MLX Whisper on Apple Silicon and native Whisper otherwise.",
    ),
    AsrModelType.WHISPER_TURBO: _AsrPresetEntry(
        WHISPER_TURBO,
        "Whisper turbo",
        "Whisper turbo with MLX Whisper on Apple Silicon and native Whisper otherwise.",
    ),
}

# The CLI `--asr-model` names: the public presets and the engine-specific names.
_CLI_ASR_PRESETS: dict[AsrModelType, _AsrPresetEntry] = {
    **_ASR_PRESETS,
    AsrModelType.WHISPER_TINY_TRANSFORMERS: _AsrPresetEntry(
        WHISPER_TINY_TRANSFORMERS,
        "Whisper tiny (Transformers)",
        "Whisper tiny (openai/whisper-tiny) with Transformers.",
    ),
    AsrModelType.WHISPER_BASE_TRANSFORMERS: _AsrPresetEntry(
        WHISPER_BASE_TRANSFORMERS,
        "Whisper base (Transformers)",
        "Whisper base (openai/whisper-base) with Transformers.",
    ),
    AsrModelType.WHISPER_SMALL_TRANSFORMERS: _AsrPresetEntry(
        WHISPER_SMALL_TRANSFORMERS,
        "Whisper small (Transformers)",
        "Whisper small (openai/whisper-small) with Transformers.",
    ),
    AsrModelType.WHISPER_MEDIUM_TRANSFORMERS: _AsrPresetEntry(
        WHISPER_MEDIUM_TRANSFORMERS,
        "Whisper medium (Transformers)",
        "Whisper medium (openai/whisper-medium) with Transformers.",
    ),
    AsrModelType.WHISPER_LARGE_TRANSFORMERS: _AsrPresetEntry(
        WHISPER_LARGE_TRANSFORMERS,
        "Whisper large (Transformers)",
        "Whisper large (openai/whisper-large) with Transformers.",
    ),
    AsrModelType.WHISPER_TURBO_TRANSFORMERS: _AsrPresetEntry(
        WHISPER_TURBO_TRANSFORMERS,
        "Whisper turbo (Transformers)",
        "Whisper turbo (openai/whisper-large-v3-turbo) with Transformers.",
    ),
    AsrModelType.WHISPER_TINY_MLX: _AsrPresetEntry(
        WHISPER_TINY_MLX,
        "Whisper tiny (MLX Whisper)",
        "Whisper tiny (mlx-community/whisper-tiny-mlx) with MLX Whisper.",
    ),
    AsrModelType.WHISPER_SMALL_MLX: _AsrPresetEntry(
        WHISPER_SMALL_MLX,
        "Whisper small (MLX Whisper)",
        "Whisper small (mlx-community/whisper-small-mlx) with MLX Whisper.",
    ),
    AsrModelType.WHISPER_MEDIUM_MLX: _AsrPresetEntry(
        WHISPER_MEDIUM_MLX,
        "Whisper medium (MLX Whisper)",
        "Whisper medium (mlx-community/whisper-medium-mlx-8bit) with MLX Whisper.",
    ),
    AsrModelType.WHISPER_BASE_MLX: _AsrPresetEntry(
        WHISPER_BASE_MLX,
        "Whisper base (MLX Whisper)",
        "Whisper base (mlx-community/whisper-base-mlx) with MLX Whisper.",
    ),
    AsrModelType.WHISPER_LARGE_MLX: _AsrPresetEntry(
        WHISPER_LARGE_MLX,
        "Whisper large (MLX Whisper)",
        "Whisper large (mlx-community/whisper-large-mlx-8bit) with MLX Whisper.",
    ),
    AsrModelType.WHISPER_TURBO_MLX: _AsrPresetEntry(
        WHISPER_TURBO_MLX,
        "Whisper turbo (MLX Whisper)",
        "Whisper turbo (mlx-community/whisper-turbo) with MLX Whisper.",
    ),
    AsrModelType.WHISPER_TINY_MLX_WHISPER: _AsrPresetEntry(
        WHISPER_TINY_MLX_WHISPER,
        "Whisper tiny (MLX Whisper)",
        "Whisper tiny (mlx-community/whisper-tiny-mlx) with MLX Whisper.",
    ),
    AsrModelType.WHISPER_SMALL_MLX_WHISPER: _AsrPresetEntry(
        WHISPER_SMALL_MLX_WHISPER,
        "Whisper small (MLX Whisper)",
        "Whisper small (mlx-community/whisper-small-mlx) with MLX Whisper.",
    ),
    AsrModelType.WHISPER_MEDIUM_MLX_WHISPER: _AsrPresetEntry(
        WHISPER_MEDIUM_MLX_WHISPER,
        "Whisper medium (MLX Whisper)",
        "Whisper medium (mlx-community/whisper-medium-mlx-8bit) with MLX Whisper.",
    ),
    AsrModelType.WHISPER_BASE_MLX_WHISPER: _AsrPresetEntry(
        WHISPER_BASE_MLX_WHISPER,
        "Whisper base (MLX Whisper)",
        "Whisper base (mlx-community/whisper-base-mlx) with MLX Whisper.",
    ),
    AsrModelType.WHISPER_LARGE_MLX_WHISPER: _AsrPresetEntry(
        WHISPER_LARGE_MLX_WHISPER,
        "Whisper large (MLX Whisper)",
        "Whisper large (mlx-community/whisper-large-mlx-8bit) with MLX Whisper.",
    ),
    AsrModelType.WHISPER_TURBO_MLX_WHISPER: _AsrPresetEntry(
        WHISPER_TURBO_MLX_WHISPER,
        "Whisper turbo (MLX Whisper)",
        "Whisper turbo (mlx-community/whisper-turbo) with MLX Whisper.",
    ),
    AsrModelType.WHISPER_TINY_MLX_AUDIO: _AsrPresetEntry(
        WHISPER_TINY_MLX_AUDIO,
        "Whisper tiny (mlx-audio)",
        "Whisper tiny (mlx-community/whisper-tiny-asr-fp16) with mlx-audio.",
    ),
    AsrModelType.GRANITE_SPEECH_4_1_2B_PLUS_MLX_AUDIO: _AsrPresetEntry(
        GRANITE_SPEECH_4_1_2B_PLUS_MLX_AUDIO,
        "Granite Speech 4.1 2B Plus (mlx-audio)",
        "Granite Speech 4.1 2B Plus (ibm-granite/granite-speech-4.1-2b-plus) with mlx-audio.",
    ),
    AsrModelType.GRANITE_SPEECH_5_0_2B_MLX_AUDIO: _AsrPresetEntry(
        GRANITE_SPEECH_5_0_2B_MLX_AUDIO,
        "Granite Speech 5.0 2B (mlx-audio)",
        "Granite Speech 5.0 2B (ibm-granite/granite-speech-5.0-2b) with mlx-audio.",
    ),
    AsrModelType.GRANITE_SPEECH_5_0_470M_TURBOCTC_MLX_AUDIO: _AsrPresetEntry(
        GRANITE_SPEECH_5_0_470M_TURBOCTC_MLX_AUDIO,
        "Granite Speech 5.0 470M TurboCTC (mlx-audio)",
        "Granite Speech 5.0 470M TurboCTC (ibm-granite/granite-speech-5.0-470m-turboctc) with mlx-audio.",
    ),
    AsrModelType.NEMOTRON_3_5_ASR_STREAMING_MLX_AUDIO: _AsrPresetEntry(
        NEMOTRON_3_5_ASR_STREAMING_MLX_AUDIO,
        "Nemotron 3.5 ASR Streaming 0.6B (mlx-audio)",
        "Nemotron 3.5 ASR Streaming 0.6B (mlx-community/nemotron-3.5-asr-streaming-0.6b) with mlx-audio.",
    ),
    AsrModelType.NEMOTRON_SPEECH_STREAMING_EN_0_6B_MLX_AUDIO: _AsrPresetEntry(
        NEMOTRON_SPEECH_STREAMING_EN_0_6B_MLX_AUDIO,
        "Nemotron Speech Streaming English 0.6B (mlx-audio)",
        "Nemotron Speech Streaming English 0.6B (nvidia/nemotron-speech-streaming-en-0.6b) with mlx-audio.",
    ),
    AsrModelType.PARAKEET_CTC_1_1B_MLX_AUDIO: _AsrPresetEntry(
        PARAKEET_CTC_1_1B_MLX_AUDIO,
        "Parakeet CTC 1.1B (mlx-audio)",
        "Parakeet CTC 1.1B (mlx-community/parakeet-ctc-1.1b) with mlx-audio.",
    ),
    AsrModelType.GRANITE_SPEECH_4_1_2B_PLUS_TRANSFORMERS: _AsrPresetEntry(
        GRANITE_SPEECH_4_1_2B_PLUS_TRANSFORMERS,
        "Granite Speech 4.1 2B Plus (Transformers)",
        "Granite Speech 4.1 2B Plus (ibm-granite/granite-speech-4.1-2b-plus) with Transformers.",
    ),
    AsrModelType.GRANITE_SPEECH_5_0_2B_TRANSFORMERS: _AsrPresetEntry(
        GRANITE_SPEECH_5_0_2B_TRANSFORMERS,
        "Granite Speech 5.0 2B (Transformers)",
        "Granite Speech 5.0 2B (ibm-granite/granite-speech-5.0-2b) with Transformers.",
    ),
    AsrModelType.GRANITE_SPEECH_5_0_470M_TURBOCTC_TRANSFORMERS: _AsrPresetEntry(
        GRANITE_SPEECH_5_0_470M_TURBOCTC_TRANSFORMERS,
        "Granite Speech 5.0 470M TurboCTC (Transformers)",
        "Granite Speech 5.0 470M TurboCTC (ibm-granite/granite-speech-5.0-470m-turboctc) with Transformers.",
    ),
    AsrModelType.NEMOTRON_3_5_ASR_STREAMING_TRANSFORMERS: _AsrPresetEntry(
        NEMOTRON_3_5_ASR_STREAMING_TRANSFORMERS,
        "Nemotron 3.5 ASR Streaming 0.6B (Transformers)",
        "Nemotron 3.5 ASR Streaming 0.6B (nvidia/nemotron-3.5-asr-streaming-0.6b) with Transformers.",
    ),
    AsrModelType.NEMOTRON_SPEECH_STREAMING_EN_0_6B_TRANSFORMERS: _AsrPresetEntry(
        NEMOTRON_SPEECH_STREAMING_EN_0_6B_TRANSFORMERS,
        "Nemotron Speech Streaming English 0.6B (Transformers)",
        "Nemotron Speech Streaming English 0.6B (nvidia/nemotron-speech-streaming-en-0.6b) with Transformers.",
    ),
    AsrModelType.PARAKEET_CTC_1_1B_TRANSFORMERS: _AsrPresetEntry(
        PARAKEET_CTC_1_1B_TRANSFORMERS,
        "Parakeet CTC 1.1B (Transformers)",
        "Parakeet CTC 1.1B (nvidia/parakeet-ctc-1.1b) with Transformers.",
    ),
    AsrModelType.WHISPER_TINY_NATIVE: _AsrPresetEntry(
        WHISPER_TINY_NATIVE,
        "Whisper tiny (native Whisper)",
        "Whisper tiny with native Whisper.",
    ),
    AsrModelType.WHISPER_SMALL_NATIVE: _AsrPresetEntry(
        WHISPER_SMALL_NATIVE,
        "Whisper small (native Whisper)",
        "Whisper small with native Whisper.",
    ),
    AsrModelType.WHISPER_MEDIUM_NATIVE: _AsrPresetEntry(
        WHISPER_MEDIUM_NATIVE,
        "Whisper medium (native Whisper)",
        "Whisper medium with native Whisper.",
    ),
    AsrModelType.WHISPER_BASE_NATIVE: _AsrPresetEntry(
        WHISPER_BASE_NATIVE,
        "Whisper base (native Whisper)",
        "Whisper base with native Whisper.",
    ),
    AsrModelType.WHISPER_LARGE_NATIVE: _AsrPresetEntry(
        WHISPER_LARGE_NATIVE,
        "Whisper large (native Whisper)",
        "Whisper large with native Whisper.",
    ),
    AsrModelType.WHISPER_TURBO_NATIVE: _AsrPresetEntry(
        WHISPER_TURBO_NATIVE,
        "Whisper turbo (native Whisper)",
        "Whisper turbo with native Whisper.",
    ),
    AsrModelType.WHISPER_TINY_EN_NATIVE: _AsrPresetEntry(
        WHISPER_TINY_EN_NATIVE,
        "Whisper tiny.en (native Whisper)",
        "Whisper tiny.en with native Whisper.",
    ),
    AsrModelType.WHISPER_BASE_EN_NATIVE: _AsrPresetEntry(
        WHISPER_BASE_EN_NATIVE,
        "Whisper base.en (native Whisper)",
        "Whisper base.en with native Whisper.",
    ),
    AsrModelType.WHISPER_SMALL_EN_NATIVE: _AsrPresetEntry(
        WHISPER_SMALL_EN_NATIVE,
        "Whisper small.en (native Whisper)",
        "Whisper small.en with native Whisper.",
    ),
    AsrModelType.WHISPER_MEDIUM_EN_NATIVE: _AsrPresetEntry(
        WHISPER_MEDIUM_EN_NATIVE,
        "Whisper medium.en (native Whisper)",
        "Whisper medium.en with native Whisper.",
    ),
    AsrModelType.WHISPER_DISTIL_SMALL_EN_NATIVE: _AsrPresetEntry(
        WHISPER_DISTIL_SMALL_EN_NATIVE,
        "Whisper distil-small.en (native Whisper)",
        "Whisper distil-small.en with native Whisper.",
    ),
    AsrModelType.WHISPER_DISTIL_MEDIUM_EN_NATIVE: _AsrPresetEntry(
        WHISPER_DISTIL_MEDIUM_EN_NATIVE,
        "Whisper distil-medium.en (native Whisper)",
        "Whisper distil-medium.en with native Whisper.",
    ),
    AsrModelType.WHISPER_DISTIL_LARGE_V3_NATIVE: _AsrPresetEntry(
        WHISPER_DISTIL_LARGE_V3_NATIVE,
        "Whisper distil-large-v3 (native Whisper)",
        "Whisper distil-large-v3 with native Whisper.",
    ),
    AsrModelType.WHISPER_DISTIL_LARGE_V3_5_NATIVE: _AsrPresetEntry(
        WHISPER_DISTIL_LARGE_V3_5_NATIVE,
        "Whisper distil-large-v3.5 (native Whisper)",
        "Whisper distil-large-v3.5 with native Whisper.",
    ),
    AsrModelType.WHISPER_TINY_S2T: _AsrPresetEntry(
        WHISPER_TINY_S2T,
        "Whisper tiny (WhisperS2T)",
        "Whisper tiny with WhisperS2T.",
    ),
    AsrModelType.WHISPER_TINY_EN_S2T: _AsrPresetEntry(
        WHISPER_TINY_EN_S2T,
        "Whisper tiny.en (WhisperS2T)",
        "Whisper tiny.en with WhisperS2T.",
    ),
    AsrModelType.WHISPER_BASE_S2T: _AsrPresetEntry(
        WHISPER_BASE_S2T,
        "Whisper base (WhisperS2T)",
        "Whisper base with WhisperS2T.",
    ),
    AsrModelType.WHISPER_BASE_EN_S2T: _AsrPresetEntry(
        WHISPER_BASE_EN_S2T,
        "Whisper base.en (WhisperS2T)",
        "Whisper base.en with WhisperS2T.",
    ),
    AsrModelType.WHISPER_SMALL_S2T: _AsrPresetEntry(
        WHISPER_SMALL_S2T,
        "Whisper small (WhisperS2T)",
        "Whisper small with WhisperS2T.",
    ),
    AsrModelType.WHISPER_SMALL_EN_S2T: _AsrPresetEntry(
        WHISPER_SMALL_EN_S2T,
        "Whisper small.en (WhisperS2T)",
        "Whisper small.en with WhisperS2T.",
    ),
    AsrModelType.WHISPER_DISTIL_SMALL_EN_S2T: _AsrPresetEntry(
        WHISPER_DISTIL_SMALL_EN_S2T,
        "Whisper distil-small.en (WhisperS2T)",
        "Whisper distil-small.en with WhisperS2T.",
    ),
    AsrModelType.WHISPER_MEDIUM_S2T: _AsrPresetEntry(
        WHISPER_MEDIUM_S2T,
        "Whisper medium (WhisperS2T)",
        "Whisper medium with WhisperS2T.",
    ),
    AsrModelType.WHISPER_MEDIUM_EN_S2T: _AsrPresetEntry(
        WHISPER_MEDIUM_EN_S2T,
        "Whisper medium.en (WhisperS2T)",
        "Whisper medium.en with WhisperS2T.",
    ),
    AsrModelType.WHISPER_DISTIL_MEDIUM_EN_S2T: _AsrPresetEntry(
        WHISPER_DISTIL_MEDIUM_EN_S2T,
        "Whisper distil-medium.en (WhisperS2T)",
        "Whisper distil-medium.en with WhisperS2T.",
    ),
    AsrModelType.WHISPER_LARGE_V3_S2T: _AsrPresetEntry(
        WHISPER_LARGE_V3_S2T,
        "Whisper large-v3 (WhisperS2T)",
        "Whisper large-v3 with WhisperS2T.",
    ),
    AsrModelType.WHISPER_DISTIL_LARGE_V3_S2T: _AsrPresetEntry(
        WHISPER_DISTIL_LARGE_V3_S2T,
        "Whisper distil-large-v3 (WhisperS2T)",
        "Whisper distil-large-v3 with WhisperS2T.",
    ),
    AsrModelType.WHISPER_DISTIL_LARGE_V3_5_S2T: _AsrPresetEntry(
        WHISPER_DISTIL_LARGE_V3_5_S2T,
        "Whisper distil-large-v3.5 (WhisperS2T)",
        "Whisper distil-large-v3.5 with WhisperS2T.",
    ),
    AsrModelType.WHISPER_LARGE_V3_TURBO_S2T: _AsrPresetEntry(
        WHISPER_LARGE_V3_TURBO_S2T,
        "Whisper large-v3-turbo (WhisperS2T)",
        "Whisper large-v3-turbo with WhisperS2T.",
    ),
}


def _resolve_asr_preset(
    entry: _AsrPresetEntry, device: AcceleratorDevice | str = AcceleratorDevice.AUTO
) -> InlineAsrOptions:
    """Return a new copy of the options of a preset entry."""
    if isinstance(entry.options, AsrModelPreset):
        return entry.options.to_auto_options(device)
    return entry.options.model_copy(deep=True)
