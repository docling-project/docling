# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from typing import Any

import pytest
from PIL import Image

from docling.datamodel.base_models import ApiImageRequestResult, VlmStopReason
from docling.datamodel.stage_model_specs import EngineModelConfig
from docling.datamodel.vlm_engine_options import ApiVlmEngineOptions
from docling.models.inference_engines.vlm.api_openai_compatible_engine import (
    ApiVlmEngine,
)
from docling.models.inference_engines.vlm.base import VlmEngineInput, VlmEngineType

_API_URL = "http://localhost:11434/v1/chat/completions"


@pytest.fixture
def captured_api_call(monkeypatch) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def _fake_api_image_request(**kwargs):
        captured.update(kwargs)
        return ApiImageRequestResult("ok", 1, VlmStopReason.END_OF_SEQUENCE)

    monkeypatch.setattr(
        "docling.models.inference_engines.vlm.api_openai_compatible_engine.api_image_request",
        _fake_api_image_request,
    )
    return captured


def _make_input(**overrides) -> VlmEngineInput:
    params: dict[str, Any] = {
        "image": Image.new("RGB", (8, 8), "white"),
        "prompt": "Prompt",
    }
    params.update(overrides)
    return VlmEngineInput(**params)


def test_api_vlm_engine_uses_request_generation_settings_over_model_defaults(
    captured_api_call,
) -> None:
    engine = ApiVlmEngine(
        enable_remote_services=True,
        options=ApiVlmEngineOptions(
            engine_type=VlmEngineType.API_OPENAI,
            url=_API_URL,
        ),
        model_config=EngineModelConfig(
            extra_config={
                "api_params": {
                    "model": "test-model",
                    "max_tokens": 4096,
                    "temperature": 0.0,
                }
            }
        ),
    )

    outputs = engine.predict_batch(
        [
            _make_input(
                temperature=0.4,
                max_new_tokens=128,
                stop_strings=["</doctag>"],
            )
        ]
    )

    assert [output.text for output in outputs] == ["ok"]
    assert captured_api_call["model"] == "test-model"
    assert captured_api_call["temperature"] == 0.4
    assert captured_api_call["max_tokens"] == 128
    assert captured_api_call["stop"] == ["</doctag>"]


def test_api_vlm_engine_allows_explicit_user_params_to_override_request_settings(
    captured_api_call,
) -> None:
    engine = ApiVlmEngine(
        enable_remote_services=True,
        options=ApiVlmEngineOptions(
            engine_type=VlmEngineType.API_OPENAI,
            url=_API_URL,
            params={
                "model": "override-model",
                "temperature": 0.8,
                "max_completion_tokens": 256,
            },
        ),
        model_config=EngineModelConfig(
            extra_config={"api_params": {"model": "default-model", "max_tokens": 4096}}
        ),
    )

    outputs = engine.predict_batch([_make_input(temperature=0.4, max_new_tokens=128)])

    assert [output.text for output in outputs] == ["ok"]
    assert captured_api_call["model"] == "override-model"
    assert captured_api_call["temperature"] == 0.8
    assert captured_api_call["max_completion_tokens"] == 256
    assert "max_tokens" not in captured_api_call


def test_api_vlm_engine_user_stop_overrides_request_stop_strings(
    captured_api_call,
) -> None:
    """User-provided ``stop`` wins over per-request ``stop_strings`` (#3321)."""
    engine = ApiVlmEngine(
        enable_remote_services=True,
        options=ApiVlmEngineOptions(
            engine_type=VlmEngineType.API_OPENAI,
            url=_API_URL,
            params={"model": "m", "stop": ["USER_STOP"]},
        ),
    )

    engine.predict_batch([_make_input(stop_strings=["MODEL_STOP"])])

    assert captured_api_call["stop"] == ["USER_STOP"]


def test_api_vlm_engine_preserves_user_params_exclusivity(
    captured_api_call,
) -> None:
    """Vendor-specific user params (e.g. watsonx ``model_id``) are not mixed
    with model-spec defaults, so no conflicting ``model`` key leaks through."""
    engine = ApiVlmEngine(
        enable_remote_services=True,
        options=ApiVlmEngineOptions(
            engine_type=VlmEngineType.API,
            url=_API_URL,
            params={"model_id": "vendor-model", "project_id": "proj"},
        ),
        model_config=EngineModelConfig(
            extra_config={"api_params": {"model": "default-model"}}
        ),
    )

    engine.predict_batch([_make_input()])

    assert captured_api_call["model_id"] == "vendor-model"
    assert captured_api_call["project_id"] == "proj"
    assert "model" not in captured_api_call


@pytest.mark.parametrize("response_prefix", [None, "<doclang>"])
def test_api_vlm_engine_forwards_a_failed_request_as_inference_error(
    monkeypatch: pytest.MonkeyPatch,
    response_prefix: str | None,
) -> None:
    """The engine must not turn a failed call back into a plain empty output:
    stop_reason and the reason travel on to the prediction (#4009)."""

    def _failing_api_image_request(**kwargs):
        return ApiImageRequestResult(
            "",
            0,
            VlmStopReason.INFERENCE_ERROR,
            error="HTTP 404: model not found",
        )

    monkeypatch.setattr(
        "docling.models.inference_engines.vlm.api_openai_compatible_engine.api_image_request",
        _failing_api_image_request,
    )
    engine = ApiVlmEngine(
        enable_remote_services=True,
        options=ApiVlmEngineOptions(engine_type=VlmEngineType.API_OPENAI, url=_API_URL),
    )

    (output,) = engine.predict_batch([_make_input(response_prefix=response_prefix)])

    assert output.text == ""
    assert output.stop_reason == VlmStopReason.INFERENCE_ERROR
    assert output.metadata["error"] == "HTTP 404: model not found"


def test_api_vlm_engine_keeps_the_prefix_when_the_model_stops_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _completed_api_image_request(**kwargs) -> ApiImageRequestResult:
        return ApiImageRequestResult("", 0, VlmStopReason.END_OF_SEQUENCE)

    monkeypatch.setattr(
        "docling.models.inference_engines.vlm.api_openai_compatible_engine.api_image_request",
        _completed_api_image_request,
    )
    engine = ApiVlmEngine(
        enable_remote_services=True,
        options=ApiVlmEngineOptions(engine_type=VlmEngineType.API_OPENAI, url=_API_URL),
    )

    (output,) = engine.predict_batch([_make_input(response_prefix="<doclang>")])

    assert output.text == "<doclang>"
    assert output.stop_reason == VlmStopReason.END_OF_SEQUENCE


@pytest.mark.parametrize(
    "user_params,expected_penalty", [({}, 1.0), ({"repetition_penalty": 1.2}, 1.2)]
)
def test_api_vlm_engine_forwards_per_stage_sampling(
    captured_api_call, user_params, expected_penalty
) -> None:
    engine = ApiVlmEngine(
        enable_remote_services=True,
        options=ApiVlmEngineOptions(
            engine_type=VlmEngineType.API, url=_API_URL, params=user_params
        ),
        model_config=EngineModelConfig(
            extra_config={
                "api_params": {
                    "model": "nemotron-parse",
                    "repetition_penalty": 1.1,
                    "top_k": 1,
                }
            }
        ),
    )
    engine.predict_batch(
        [
            _make_input(
                temperature=0.1,
                extra_generation_config={
                    "api_params": {
                        "repetition_penalty": 1.0,
                        "top_k": 50,
                        "skip_special_tokens": False,
                    }
                },
            )
        ]
    )
    assert captured_api_call["temperature"] == 0.1
    assert captured_api_call["repetition_penalty"] == expected_penalty
    assert captured_api_call["top_k"] == 50
    assert captured_api_call["skip_special_tokens"] is False
