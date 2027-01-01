# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for the built-in ASR preset registry and the ASR request option."""

import pytest

from docling.cli.main import _resolve_asr_options
from docling.datamodel.accelerator_options import AcceleratorDevice
from docling.datamodel.asr_model_specs import (
    WHISPER_TINY,
    WHISPER_TURBO_NATIVE,
    AsrModelType,
)
from docling.datamodel.asr_preset_registry import _CLI_ASR_PRESETS
from docling.datamodel.pipeline_options import AsrPipelineOptions
from docling.datamodel.pipeline_options_asr_model import (
    InlineAsrMlxAudioOptions,
    InlineAsrOptions,
    InlineAsrTransformersOptions,
)
from docling.datamodel.service.options import ConvertDocumentsOptions


def test_cli_names_are_the_asr_model_types():
    assert list(_CLI_ASR_PRESETS) == list(AsrModelType)


def test_public_presets_are_the_model_level_ids():
    assert InlineAsrOptions.list_preset_ids() == [
        "granite_speech_5_0_2b",
        "granite_speech_5_0_470m_turboctc",
        "granite_speech_5_0_470m_turboctc_nc",
        "granite_speech_4_1_2b",
        "granite_speech_4_1_2b_plus",
        "nemotron_speech_streaming_en_0_6b",
        "parakeet_ctc_1_1b",
        "granite_4_0_1b_speech",
        "nemotron_3_5_transcribe_30b_a4b",
        "nemotron_3_5_asr_streaming",
        "whisper_tiny",
        "whisper_base",
        "whisper_small",
        "whisper_medium",
        "whisper_large",
        "whisper_turbo",
    ]


def test_engine_specific_names_are_cli_only():
    with pytest.raises(KeyError, match="not found"):
        InlineAsrOptions.from_preset("whisper_turbo_native")
    with pytest.raises(KeyError, match="not found"):
        InlineAsrOptions.get_preset("whisper_turbo_native")


@pytest.mark.parametrize("asr_model", list(AsrModelType))
def test_every_cli_name_resolves_to_inline_options(asr_model: AsrModelType):
    assert isinstance(_resolve_asr_options(asr_model), InlineAsrOptions)


def test_whisper_tiny_preset_is_the_pipeline_default():
    options = InlineAsrOptions.from_preset("whisper_tiny")

    assert options == AsrPipelineOptions().asr_options
    assert options == WHISPER_TINY


@pytest.mark.parametrize("preset_id", InlineAsrOptions.list_preset_ids())
def test_every_preset_resolves_to_inline_options(preset_id: str):
    options = InlineAsrOptions.from_preset(preset_id)

    assert isinstance(options, InlineAsrOptions)


def test_cli_options_do_not_change_the_module_constant():
    options = _resolve_asr_options(AsrModelType.WHISPER_TURBO_NATIVE)
    options.temperature = 0.5

    assert WHISPER_TURBO_NATIVE.temperature == 0.0


def test_model_family_preset_selects_the_engine_for_the_device(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        "docling.datamodel.asr_presets._mlx_audio_is_usable", lambda: True
    )

    auto = InlineAsrOptions.from_preset("parakeet_ctc_1_1b")
    on_cpu = InlineAsrOptions.from_preset("parakeet_ctc_1_1b", AcceleratorDevice.CPU)

    assert isinstance(auto, InlineAsrMlxAudioOptions)
    assert isinstance(on_cpu, InlineAsrTransformersOptions)


def test_unknown_preset_lists_the_available_presets():
    with pytest.raises(KeyError, match=r"Available presets:.*whisper_tiny"):
        InlineAsrOptions.from_preset("whisper_nonexistent")


def test_request_options_accept_asr_preset():
    assert ConvertDocumentsOptions(asr_preset="whisper_turbo").asr_preset == (
        "whisper_turbo"
    )


@pytest.mark.parametrize("preset_id", InlineAsrOptions.list_preset_ids())
def test_every_preset_has_a_name_and_description(preset_id: str):
    info = InlineAsrOptions.get_preset(preset_id)

    assert info.preset_id == preset_id
    assert info.name
    assert info.description


def test_preset_names_are_the_model_names():
    assert InlineAsrOptions.get_preset("whisper_tiny").name == "Whisper tiny"
    assert InlineAsrOptions.get_preset("parakeet_ctc_1_1b").name == "Parakeet CTC 1.1B"


def test_get_preset_rejects_unknown_ids():
    with pytest.raises(KeyError, match="not found"):
        InlineAsrOptions.get_preset("whisper_huge")
