# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import json
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import AnyUrl, BaseModel, Field

from docling.datamodel.extraction_options import (
    GRANITE_VISION_4_1_API,
    NU_EXTRACT_2B_TRANSFORMERS,
    ExtractionPromptStyle,
    ExtractionVlmOptions,
)
from docling.datamodel.pipeline_options import VlmExtractionPipelineOptions
from docling.datamodel.pipeline_options_vlm_model import (
    InferenceFramework,
    InlineVlmOptions,
    ResponseFormat,
)
from docling.datamodel.vlm_engine_options import (
    ApiVlmEngineOptions,
    MlxVlmEngineOptions,
    TransformersVlmEngineOptions,
)
from docling.exceptions import OperationNotAllowed
from docling.models.extraction.api_extraction_model import ApiExtractionVlmModel
from docling.models.inference_engines.vlm.base import VlmEngineType
from docling.pipeline.extraction_vlm_pipeline import ExtractionVlmPipeline


class _Invoice(BaseModel):
    invoice_date: str = Field(description="The date the invoice was issued")
    total: float = Field(description="The invoice total")


def test_api_options_dispatch_to_extraction_model() -> None:
    pipeline = ExtractionVlmPipeline(
        VlmExtractionPipelineOptions(
            vlm_options=GRANITE_VISION_4_1_API,
            enable_remote_services=True,
        )
    )
    assert isinstance(pipeline.vlm_model, ApiExtractionVlmModel)
    assert pipeline.vlm_model.params["model"] == ("ibm-granite/granite-vision-4.1-4b")
    assert pipeline.vlm_model.params["max_tokens"] == (
        GRANITE_VISION_4_1_API.model_spec.max_new_tokens
    )


def test_api_engine_requires_enable_remote_services() -> None:
    with pytest.raises(OperationNotAllowed):
        ExtractionVlmPipeline(
            VlmExtractionPipelineOptions(
                vlm_options=GRANITE_VISION_4_1_API,
                enable_remote_services=False,
            )
        )


def test_api_engine_uses_model_spec_defaults() -> None:
    options = ExtractionVlmOptions.from_preset(
        "nuextract_2b",
        engine_options=ApiVlmEngineOptions(
            engine_type=VlmEngineType.API,
            url=AnyUrl("https://example.test/v1/chat/completions"),
        ),
    )

    assert options.get_api_params() == {"model": "numind/NuExtract-2.0-2B"}


def test_unsupported_local_engine_is_rejected() -> None:
    with pytest.raises(ValueError, match="does not support the mlx VLM engine"):
        ExtractionVlmOptions.from_preset(
            "nuextract_2b", engine_options=MlxVlmEngineOptions()
        )


@pytest.mark.parametrize(
    "engine_type",
    [VlmEngineType.API_LMSTUDIO, VlmEngineType.API_OLLAMA, VlmEngineType.API_OPENAI],
)
@pytest.mark.parametrize("preset", ["nuextract_3", "lift"])
def test_models_reject_transports_without_documented_contract(engine_type, preset):
    with pytest.raises(ValueError, match="does not support"):
        ExtractionVlmOptions.from_preset(
            preset, engine_options=ApiVlmEngineOptions(engine_type=engine_type)
        )


def _prompt_only_pipeline(style: ExtractionPromptStyle) -> ExtractionVlmPipeline:
    spec = {
        ExtractionPromptStyle.NUEXTRACT: NU_EXTRACT_2B_TRANSFORMERS,
        ExtractionPromptStyle.GRANITE_VISION: GRANITE_VISION_4_1_API,
    }[style]
    pipeline = ExtractionVlmPipeline.__new__(ExtractionVlmPipeline)
    pipeline.pipeline_options = cast(
        VlmExtractionPipelineOptions, SimpleNamespace(vlm_options=spec)
    )
    return pipeline


def test_granite_prompt_is_schema_plus_instruction() -> None:
    pipeline = _prompt_only_pipeline(ExtractionPromptStyle.GRANITE_VISION)
    prompt = pipeline._prepare_target(_Invoice).prompt

    assert "Extract structured data" in prompt
    assert "Return ONLY valid JSON" in prompt
    body_start = prompt.index("{")
    body = json.loads(prompt[body_start : prompt.rindex("}") + 1])
    assert set(body["properties"]) == {"invoice_date", "total"}
    assert body["properties"]["invoice_date"]["description"] == (
        "The date the invoice was issued"
    )


def test_nuextract_prompt_is_passthrough_instance() -> None:
    pipeline = _prompt_only_pipeline(ExtractionPromptStyle.NUEXTRACT)
    prompt = pipeline._prepare_target(
        '{"invoice_date": "string"}'
    ).chat_template_kwargs["template"]

    assert prompt == '{"invoice_date": "string"}'
    assert "Extract structured data" not in prompt


@pytest.mark.parametrize("serialized", [False, True])
def test_legacy_inline_options_are_adapted(serialized: bool) -> None:
    legacy = InlineVlmOptions(
        repo_id="numind/NuExtract-2.0-2B",
        prompt="",
        inference_framework=InferenceFramework.TRANSFORMERS,
        response_format=ResponseFormat.PLAINTEXT,
        quantized=True,
        torch_dtype="float16",
        trust_remote_code=True,
        use_kv_cache=False,
    )
    value: Any = legacy.model_dump(mode="json") if serialized else legacy

    with pytest.warns(DeprecationWarning):
        options = VlmExtractionPipelineOptions(vlm_options=value)

    engine = options.vlm_options.engine_options
    assert isinstance(engine, TransformersVlmEngineOptions)
    assert engine.quantized is True
    assert engine.torch_dtype == "float16"
    assert engine.trust_remote_code is True
    assert engine.use_kv_cache is False


@pytest.fixture
def extraction_http(monkeypatch):
    """Capture the shared transport's HTTP boundary without calling a service."""
    from unittest.mock import MagicMock

    from docling.utils import api_image_request

    session = MagicMock()
    response = session.__enter__.return_value.post.return_value
    response.ok = True
    response.text = json.dumps(
        {
            "id": "test",
            "created": 1,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "{}"},
                    "finish_reason": "length",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        }
    )
    monkeypatch.setattr(api_image_request, "_make_retry_session", lambda: session)
    return session.__enter__.return_value.post, response


def _api_model(
    *,
    preparation="generic_chat",
    output_mode="prompt_only",
    params=None,
    engine_type=VlmEngineType.API,
    api_defaults=None,
    preset=None,
):
    from docling.datamodel.extraction_options import (
        GRANITE_VISION_4_1_SPEC,
        NUEXTRACT_2B_SPEC,
    )
    from docling.datamodel.stage_model_specs import ApiModelConfig

    spec = (
        ExtractionVlmOptions.from_preset(preset).model_spec
        if preset is not None
        else NUEXTRACT_2B_SPEC
        if preparation == "nuextract"
        else GRANITE_VISION_4_1_SPEC
    ).model_copy(
        update={
            "extra_chat_template_kwargs": {
                "enable_thinking": True,
                "nested": {"model": True},
            },
            "api_overrides": {engine_type: ApiModelConfig(params=api_defaults or {})},
        }
    )
    options = ExtractionVlmOptions(
        model_spec=spec,
        engine_options=ApiVlmEngineOptions(
            engine_type=engine_type,
            params=params or {},
            headers={"Authorization": "Bearer test"},
            timeout=13,
        ),
        output_mode=output_mode,
    )
    return ApiExtractionVlmModel(True, True, options)


@pytest.mark.parametrize("preparation", ["generic_chat", "nuextract"])
def test_ordered_api_payload_and_cached_call_isolation(extraction_http, preparation):
    from copy import deepcopy

    from PIL import Image

    from docling.datamodel.extraction import (
        ExtractionSpec,
        ImageContentItem,
        TextContentItem,
    )
    from docling.models.extraction.prompt_utils import prepare_target

    post, _ = extraction_http
    model = _api_model(
        preparation=preparation,
        params={
            "model": "override",
            "temperature": 0.2,
            "max_tokens": 99,
            "chat_template_kwargs": {
                "enable_thinking": False,
                "nested": {"engine": True},
            },
        },
        api_defaults={
            "chat_template_kwargs": {"mode": "structured", "model_default": True}
        },
    )
    saved = deepcopy(model.params)
    with Image.new("RGB", (2, 3), "red") as image:
        contents = [
            TextContentItem(text="before"),
            ImageContentItem(image=image),
            TextContentItem(text="after"),
        ]
        for field in ("total", "date"):
            target = (
                ExtractionSpec(
                    native_template={field: "string"},
                    instructions=f"Extract {field}",
                )
                if preparation == "nuextract"
                else ExtractionSpec(
                    json_schema={
                        "type": "object",
                        "properties": {field: {"type": "string"}},
                    },
                    instructions=f"Extract {field}",
                )
            )
            prepared = prepare_target(target, model.model_spec)
            prediction = next(iter(model.process([contents], prepared)))
            payload = post.call_args.kwargs["json"]
            content = payload["messages"][0]["content"]
            assert [item["type"] for item in content[:3]] == [
                "text",
                "image_url",
                "text",
            ]
            assert content[0]["text"] == "before" and content[2]["text"] == "after"
            assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
            chat = payload["chat_template_kwargs"]
            assert chat["enable_thinking"] is False and chat["nested"] == {
                "engine": True
            }
            assert chat["mode"] == "structured" and chat["model_default"] is True
            if preparation == "nuextract":
                assert json.loads(chat["template"]) == {field: "string"}
                assert f"Extract {field}" in chat["instructions"] and len(content) == 3
            else:
                assert (
                    content[3]["text"] == prepared.prompt
                    and f"Extract {field}" in prepared.prompt
                )
            assert "response_format" not in payload
            assert (
                payload["model"] == "override"
                and payload["max_tokens"] == 99
                and payload["temperature"] == 0.2
            )
            assert post.call_args.kwargs["headers"] == {"Authorization": "Bearer test"}
            assert post.call_args.kwargs["timeout"] == 13
            assert prediction.num_tokens == 7 and prediction.usage["total_tokens"] == 7
            assert prediction.stop_reason.value == "length"
            chat["nested"]["engine"] = "mutated"
    assert model.params == saved
    assert model.engine_options.params["chat_template_kwargs"]["nested"] == {
        "engine": True
    }
    assert "template" not in model.model_spec.extra_chat_template_kwargs


@pytest.mark.parametrize("preset", [None, "lift"])
def test_dynamic_vllm_constraints_and_provider_rejection_without_fallback(
    extraction_http,
    preset,
):
    from copy import deepcopy

    import requests

    from docling.datamodel.extraction import ExtractionSpec, TextContentItem
    from docling.models.extraction.prompt_utils import prepare_target

    post, response = extraction_http
    model = _api_model(output_mode="schema_constrained", preset=preset)
    schema = {
        "type": "object",
        "$defs": {
            "entry": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["paid", "due"]},
                    "total": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                },
                "required": ["status"],
                "additionalProperties": False,
            }
        },
        "properties": {
            "entries": {"type": "array", "items": {"$ref": "#/$defs/entry"}}
        },
        "required": ["entries"],
    }
    original = deepcopy(schema)
    prepared = prepare_target(ExtractionSpec(json_schema=schema), model.model_spec)
    next(iter(model.process([[TextContentItem(text="invoice")]], prepared)))
    constraint = post.call_args.kwargs["json"]["response_format"]
    assert constraint["type"] == "json_schema"
    sent = constraint["json_schema"]["schema"]
    assert sent["properties"]["entries"]["items"] == schema["$defs"]["entry"]
    assert "$defs" not in sent and schema == original
    assert prepared.constraint_schema is None and prepared.validator.schema == schema
    response.ok = False
    response.status_code = 400
    response.text = "schema compilation rejected"
    response.raise_for_status.side_effect = requests.HTTPError(
        "400 schema compilation rejected"
    )
    other = prepare_target(
        ExtractionSpec(
            json_schema={"type": "object", "properties": {"date": {"type": "string"}}}
        ),
        model.model_spec,
    )
    with pytest.raises(RuntimeError, match="status 400") as exc_info:
        list(model.process([[TextContentItem(text="invoice")]], other))
    assert "compilation rejected" not in str(exc_info.value)
    assert post.call_count == 2
    assert (
        post.call_args.kwargs["json"]["response_format"]["json_schema"]["schema"]
        == other.target.json_schema
    )


def test_constrained_native_template_prompt_and_schema_constraint(extraction_http):
    from docling.datamodel.extraction import ExtractionSpec, TextContentItem
    from docling.models.extraction.prompt_utils import prepare_target

    post, _ = extraction_http
    model = _api_model(output_mode="schema_constrained", preparation="nuextract")
    schema = {"type": "object", "properties": {"note": {"type": "string"}}}
    prepared = prepare_target(
        ExtractionSpec(json_schema=schema, native_template={"note": "verbatim-string"}),
        model.model_spec,
    )
    next(iter(model.process([[TextContentItem(text="invoice")]], prepared)))
    payload = post.call_args.kwargs["json"]
    assert json.loads(payload["chat_template_kwargs"]["template"]) == {
        "note": "verbatim-string"
    }
    assert payload["response_format"]["json_schema"]["schema"] == schema


@pytest.mark.parametrize(
    "keyword,value",
    [
        ("pattern", "[a-z]+"),
        ("minimum", 1),
        ("oneOf", [{"type": "string"}, {"type": "number"}]),
        ("allOf", [{"type": "string"}]),
        ("uniqueItems", True),
        ("format", "date"),
    ],
)
@pytest.mark.parametrize("preset", [None, "lift"])
def test_constrained_subset_fails_before_http(extraction_http, keyword, value, preset):
    from docling.datamodel.extraction import ExtractionSpec, TextContentItem
    from docling.models.extraction.prompt_utils import prepare_target

    post, _ = extraction_http
    model = _api_model(output_mode="schema_constrained", preset=preset)
    prepared = prepare_target(
        ExtractionSpec(
            json_schema={"type": "object", "properties": {"value": {keyword: value}}}
        ),
        model.model_spec,
    )
    with pytest.raises(ValueError, match=f"#/properties/value/{keyword}"):
        list(model.process([[TextContentItem(text="text")]], prepared))
    post.assert_not_called()


def test_constrained_requires_schema_and_prompt_only_is_explicit(extraction_http):
    from docling.datamodel.extraction import (
        ExtractionSpec,
        TextContentItem,
    )
    from docling.models.extraction.prompt_utils import (
        prepare_legacy_target,
        prepare_target,
    )

    post, _ = extraction_http
    model = _api_model(output_mode="schema_constrained", preparation="nuextract")
    targets = [
        prepare_legacy_target("{}", model.model_spec),
        prepare_target(
            ExtractionSpec(native_template={"total": "number"}),
            model.model_spec,
        ),
    ]
    for target in targets:
        with pytest.raises(ValueError, match="requires a json_schema"):
            list(model.process([[TextContentItem(text="text")]], target))
    post.assert_not_called()
    model = _api_model()
    schema = {"type": "object", "properties": {"x": {"type": "number", "minimum": 1}}}
    target = prepare_target(ExtractionSpec(json_schema=schema), model.model_spec)
    next(iter(model.process([[TextContentItem(text="text")]], target)))
    assert "response_format" not in post.call_args.kwargs["json"]
    assert target.validator.schema == schema


@pytest.mark.parametrize(
    "engine_type",
    [
        VlmEngineType.TRANSFORMERS,
        VlmEngineType.API_OLLAMA,
        VlmEngineType.API_LMSTUDIO,
        VlmEngineType.API_OPENAI,
    ],
)
def test_unverified_constrained_engines_rejected(engine_type):
    engine = (
        TransformersVlmEngineOptions()
        if engine_type == VlmEngineType.TRANSFORMERS
        else ApiVlmEngineOptions(engine_type=engine_type)
    )
    with pytest.raises(ValueError, match="explicitly configured vLLM"):
        ExtractionVlmOptions.from_preset(
            "nuextract_2b", engine_options=engine, output_mode="schema_constrained"
        )


@pytest.mark.parametrize(
    "owner", ["model_chat", "api_defaults", "api_chat_defaults", "engine", "engine_top"]
)
@pytest.mark.parametrize(
    "key",
    [
        "messages",
        "template",
        "instructions",
        "response_format",
        "structured_outputs",
        "guided_json",
    ],
)
def test_static_request_field_collisions_rejected(extraction_http, owner, key):
    from docling.datamodel.extraction import TextContentItem
    from docling.models.extraction.prompt_utils import prepare_legacy_target

    post, _ = extraction_http
    model = _api_model(
        params={"chat_template_kwargs": {key: "static"}}
        if owner == "engine"
        else {key: "static"}
        if owner == "engine_top"
        else {},
        api_defaults={key: "static"}
        if owner == "api_defaults"
        else {"chat_template_kwargs": {key: "static"}}
        if owner == "api_chat_defaults"
        else {},
    )
    if owner == "model_chat":
        model.model_spec.extra_chat_template_kwargs[key] = "static"
    with pytest.raises(ValueError, match="request-owned"):
        target = prepare_legacy_target("{}", model.model_spec)
        list(model.process([[TextContentItem(text="text")]], target))
    post.assert_not_called()


def test_api_image_wrapper_uses_final_prompt_once(extraction_http):
    import numpy as np

    post, _ = extraction_http
    model = _api_model()
    predictions = list(
        model.process_images(
            [np.zeros((2, 2, 3), dtype=np.uint8)] * 2, ["final one", "final two"]
        )
    )
    assert len(predictions) == 2
    assert [
        call.kwargs["json"]["messages"][0]["content"][1]["text"]
        for call in post.call_args_list
    ] == ["final one", "final two"]
    with pytest.raises(ValueError, match="must match"):
        list(model.process_images([np.zeros((2, 2))], ["one", "two"]))


@pytest.mark.parametrize(
    "engine_type",
    [VlmEngineType.API_OLLAMA, VlmEngineType.API_LMSTUDIO, VlmEngineType.API_OPENAI],
)
def test_named_api_prompt_only_omits_vllm_options(extraction_http, engine_type):
    from docling.datamodel.extraction import TextContentItem
    from docling.models.extraction.prompt_utils import prepare_legacy_target

    post, _ = extraction_http
    model = _api_model(engine_type=engine_type)
    model.model_spec.extra_chat_template_kwargs.clear()
    next(
        iter(
            model.process(
                [[TextContentItem(text="text")]],
                prepare_legacy_target("{}", model.model_spec),
            )
        )
    )
    assert "chat_template_kwargs" not in post.call_args.kwargs["json"]
    assert "response_format" not in post.call_args.kwargs["json"]
    model.model_spec.extra_chat_template_kwargs["enable_thinking"] = False
    with pytest.raises(ValueError, match="explicitly configured vLLM"):
        list(
            model.process(
                [[TextContentItem(text="text")]],
                prepare_legacy_target("{}", model.model_spec),
            )
        )
    assert post.call_count == 1


@pytest.mark.parametrize("owner", ["params", "api_defaults"])
def test_max_completion_tokens_replaces_max_tokens(extraction_http, owner):
    """OpenAI reasoning models reject a request that contains `max_tokens`."""
    from docling.datamodel.extraction import TextContentItem
    from docling.models.extraction.prompt_utils import prepare_legacy_target

    post, _ = extraction_http
    model = _api_model(**{owner: {"max_completion_tokens": 256}})
    next(
        iter(
            model.process(
                [[TextContentItem(text="text")]],
                prepare_legacy_target("{}", model.model_spec),
            )
        )
    )
    payload = post.call_args.kwargs["json"]
    assert payload["max_completion_tokens"] == 256
    assert "max_tokens" not in payload


@pytest.mark.parametrize(
    "text,reason,stop",
    [
        ("", "stop", "end_of_sequence"),
        ("", "content_filter", "content_filter"),
        ("{}", "content_filter", "content_filter"),
    ],
)
def test_api_model_returns_empty_and_filtered_predictions(
    extraction_http, text, reason, stop
):
    from docling.datamodel.extraction import TextContentItem
    from docling.models.extraction.prompt_utils import prepare_legacy_target

    post, response = extraction_http
    _answer(response, text, reason)
    model = _api_model()
    [prediction] = model.process(
        [[TextContentItem(text="text")]], prepare_legacy_target("{}", model.model_spec)
    )
    assert prediction.text == text and prediction.stop_reason.value == stop
    assert prediction.usage["total_tokens"] == 7
    assert post.call_count == 1


def _answer(response, text: str, reason: str) -> None:
    payload = json.loads(response.text)
    payload["choices"][0]["message"]["content"] = text
    payload["choices"][0]["finish_reason"] = reason
    response.text = json.dumps(payload)


def _extract_pages(tmp_path, options=GRANITE_VISION_4_1_API, **kwargs):
    """Extract a three-page DoclingDocument archive with a fake HTTP service."""
    from docling_core.types.doc import (
        BoundingBox,
        DocItemLabel,
        DoclingDocument,
        ImageRef,
        PageItem,
        ProvenanceItem,
        Size,
    )
    from PIL import Image

    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.extraction import ExtractionSpec
    from docling.document_extractor import DocumentExtractor, ExtractionFormatOption

    doc = DoclingDocument(name="source")
    for n in (1, 2, 3):
        doc.pages[n] = PageItem(
            page_no=n,
            size=Size(width=32, height=24),
            image=ImageRef.from_pil(Image.new("RGB", (32, 24)), dpi=72),
        )
        text = f"Page {n} total {n * 10}"
        doc.add_text(
            label=DocItemLabel.TEXT,
            text=text,
            prov=ProvenanceItem(
                page_no=n,
                bbox=BoundingBox(l=0, t=0, r=32, b=24),
                charspan=(0, len(text)),
            ),
        )
    source = tmp_path / "source.dclx"
    doc.save_as_doclang_archive(source)
    extractor = DocumentExtractor(
        extraction_format_options={
            InputFormat.DCLX: ExtractionFormatOption(
                pipeline_cls=ExtractionVlmPipeline,
                pipeline_options=VlmExtractionPipelineOptions(
                    vlm_options=options, enable_remote_services=True
                ),
            )
        }
    )
    spec = ExtractionSpec(
        json_schema={"type": "object", "properties": {"total": {"type": "number"}}}
    )
    return extractor.extract(source, spec=spec, raises_on_error=False, **kwargs)


def test_billed_empty_answer_keeps_usage_and_length_stop(tmp_path, extraction_http):
    """A billed call without content still counts as a failed prediction."""
    from docling.datamodel.base_models import ConversionStatus, VlmStopReason
    from docling.datamodel.extraction import PageScope

    post, response = extraction_http
    _answer(response, "", "length")
    result = _extract_pages(tmp_path, page_range=(2, 2))
    [item] = result.items
    assert post.call_count == 1 and result.status == ConversionStatus.FAILURE
    assert item.scope == PageScope(page_no=2) and item.extracted_data is None
    metadata = item.inference_metadata
    assert metadata is not None and metadata.stop_reason == VlmStopReason.LENGTH
    assert (metadata.input_tokens, metadata.output_tokens) == (3, 4)
    [error] = item.errors
    assert error.page_no == 2
    assert "no content" in error.error_message and "length" in error.error_message


@pytest.mark.parametrize("text", ["", "not json", '{"total": 42}'])
def test_filtered_answer_reports_filter_before_parsing(tmp_path, extraction_http, text):
    from docling.datamodel.base_models import VlmStopReason

    _, response = extraction_http
    _answer(response, text, "content_filter")
    [item] = _extract_pages(tmp_path, page_range=(2, 2)).items
    assert item.inference_metadata.stop_reason == VlmStopReason.CONTENT_FILTERED
    assert item.extracted_data is None
    assert [error.error_message for error in item.errors] == [
        "Model output was filtered by the API provider"
    ]


def test_constraint_schema_is_built_once_per_document(
    tmp_path, monkeypatch, extraction_http
):
    from docling.models.extraction import prompt_utils

    post, response = extraction_http
    _answer(response, '{"total": 42}', "stop")
    built = []
    build = prompt_utils._vllm_constraint_schema

    def counting_build(schema):
        built.append(schema)
        return build(schema)

    monkeypatch.setattr(prompt_utils, "_vllm_constraint_schema", counting_build)
    options = ExtractionVlmOptions.from_preset(
        "lift", engine_options=ApiVlmEngineOptions(), output_mode="schema_constrained"
    )
    result = _extract_pages(tmp_path, options=options)
    assert [item.extracted_data for item in result.items] == [{"total": 42}] * 3
    assert post.call_count == 3 and len(built) == 1
    assert all(
        call.kwargs["json"]["response_format"]["json_schema"]["schema"]
        == {"type": "object", "properties": {"total": {"type": "number"}}}
        for call in post.call_args_list
    )


@pytest.mark.parametrize("output_mode", ["prompt_only", "schema_constrained"])
def test_lift_schema_and_template_preflight_before_http(extraction_http, output_mode):
    from docling.datamodel.extraction import ExtractionSpec
    from docling.models.extraction.prompt_utils import (
        prepare_legacy_target,
        prepare_target,
    )

    post, _ = extraction_http
    options = ExtractionVlmOptions.from_preset(
        "lift", engine_options=ApiVlmEngineOptions(), output_mode=output_mode
    )
    with pytest.raises(ValueError, match="requires a json_schema"):
        prepare_target(
            ExtractionSpec(native_template={"total": "number"}),
            options.model_spec,
        )
    with pytest.raises(ValueError, match="requires spec="):
        prepare_legacy_target('{"total": 42}', options.model_spec)
    with pytest.raises(ValueError, match="native_template is not supported"):
        prepare_target(
            ExtractionSpec(
                json_schema={
                    "type": "object",
                    "properties": {"total": {"type": "number"}},
                },
                native_template={"total": "number"},
            ),
            options.model_spec,
        )
    post.assert_not_called()


def test_api_preflight_matches_adapter_and_owns_per_call_options():
    from copy import deepcopy

    from docling.datamodel.extraction import ExtractionSpec
    from docling.models.extraction.prompt_utils import (
        prepare_api_request_options,
        prepare_target,
    )

    model = _api_model(
        preparation="nuextract",
        params={"chat_template_kwargs": {"nested": {"engine": True}}},
    )
    prepared = prepare_target(
        ExtractionSpec(
            native_template={"total": "number"},
            instructions="Extract only total.",
        ),
        model.model_spec,
    )
    original_params = deepcopy(model.params)
    original_chat = deepcopy(prepared.chat_template_kwargs)
    params, chat = prepare_api_request_options(
        prepared, model.model_spec, model.engine_options
    )
    assert (params, chat) == model._request_options(prepared)
    assert "Extract only total." in chat["instructions"]
    assert chat["nested"] == {"engine": True}
    chat["nested"]["engine"] = False
    params["max_tokens"] = 1
    assert model.params == original_params
    assert prepared.chat_template_kwargs == original_chat
    assert (
        model.engine_options.params["chat_template_kwargs"]["nested"]["engine"] is True
    )
