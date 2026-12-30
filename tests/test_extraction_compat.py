# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Version rules and downgrade of the extraction result."""

from itertools import pairwise

import pytest

from docling.datamodel import extraction
from docling.datamodel.base_models import (
    OpenAiResponseUsage,
    VlmPrediction,
)
from docling.datamodel.extraction import VlmInferenceMetadata
from docling.datamodel.service import extraction_compat
from docling.datamodel.service.callbacks import (
    DocumentCompletedItem,
    ModelUsageItem,
    ModelUsageStep,
)
from docling.datamodel.service.extraction_compat import (
    check_request_version,
    check_target_version,
    project_extraction_document,
    project_extraction_response,
    register_projector,
)
from docling.datamodel.service.options import ExtractDocumentsOptions


def _minor(version: str) -> int:
    return int(version.split(".")[1])


def test_each_version_step_has_a_projector():
    """A version bump without a projector would break every older client."""
    history = extraction.EXTRACTION_RESULT_VERSION_HISTORY
    assert history[-1] == extraction.EXTRACTION_RESULT_VERSION
    for older, newer in pairwise(history):
        assert _minor(newer) == _minor(older) + 1
        assert (_minor(newer), _minor(older)) in extraction_compat._PROJECTORS


@pytest.mark.parametrize("target", ["latest", "1.0", "2.0.0", "0.9.0"])
def test_unsupported_target_version_is_rejected(target):
    with pytest.raises(ValueError):
        check_target_version(target)
    with pytest.raises(ValueError):
        project_extraction_document({"version": "1.0.0"}, target)


def test_target_newer_than_the_server_gets_the_server_version():
    document = {"version": extraction.EXTRACTION_RESULT_VERSION, "items": []}
    assert project_extraction_document(document, "1.99.0") == document
    assert project_extraction_document(document, None) == document


@pytest.fixture
def two_newer_versions(monkeypatch):
    """Simulate a server that is two schema versions ahead of the first one."""
    monkeypatch.setattr(extraction_compat, "_PROJECTORS", {})
    monkeypatch.setattr(
        extraction_compat,
        "EXTRACTION_RESULT_VERSION_HISTORY",
        ("1.0.0", "1.1.0", "1.2.0"),
    )
    monkeypatch.setattr(extraction_compat, "EXTRACTION_RESULT_VERSION", "1.2.0")

    @register_projector(from_minor=2, to_minor=1)
    def _drop_field_b(document):
        return {key: value for key, value in document.items() if key != "b"}

    @register_projector(from_minor=1, to_minor=0)
    def _drop_field_a(document):
        return {key: value for key, value in document.items() if key != "a"}


def test_projection_applies_each_step_down_to_the_target(two_newer_versions):
    document = {"version": "1.2.0", "a": 1, "b": 2, "items": []}

    assert project_extraction_document(document, "1.1.0") == {
        "version": "1.1.0",
        "a": 1,
        "items": [],
    }
    assert project_extraction_document(document, "1.0.0") == {
        "version": "1.0.0",
        "items": [],
    }
    assert document["version"] == "1.2.0"


def test_response_projection_covers_each_document_and_the_envelope(
    two_newer_versions,
):
    response = {
        "version": "1.2.0",
        "num_converted": 2,
        "documents": [
            {"version": "1.2.0", "a": 1, "b": 2},
            {"version": "1.2.0", "a": 3, "b": 4},
        ],
    }

    assert project_extraction_response(response, "1.1.0") == {
        "version": "1.1.0",
        "num_converted": 2,
        "documents": [{"version": "1.1.0", "a": 1}, {"version": "1.1.0", "a": 3}],
    }
    assert project_extraction_response(response, "1.7.0") == response
    assert project_extraction_response(response, None) == response
    assert response["version"] == "1.2.0"


def test_missing_projector_fails_instead_of_returning_a_newer_result(monkeypatch):
    monkeypatch.setattr(extraction_compat, "_PROJECTORS", {})
    with pytest.raises(ValueError, match="No projector"):
        project_extraction_document({"version": "1.1.0"}, "1.0.0")


def test_projector_must_downgrade_one_step():
    with pytest.raises(ValueError):
        register_projector(from_minor=3, to_minor=1)


def test_request_that_needs_a_newer_result_version_is_rejected(
    two_newer_versions, monkeypatch
):
    """A result that cannot be downgraded must be refused at admission."""
    options = ExtractDocumentsOptions()
    monkeypatch.setattr(
        extraction_compat, "required_extraction_result_version", lambda _: "1.1.0"
    )

    check_request_version(options, None)
    check_request_version(options, "1.1.0")
    check_request_version(options, "1.2.0")
    with pytest.raises(ValueError, match=r"needs extraction result version 1\.1\.0"):
        check_request_version(options, "1.0.0")


def test_api_usage_gives_input_and_output_tokens():
    prediction = VlmPrediction(
        num_tokens=326,
        usage=OpenAiResponseUsage(
            prompt_tokens=70, completion_tokens=256, total_tokens=326
        ),
    )
    metadata = VlmInferenceMetadata.from_prediction(prediction)
    assert (metadata.input_tokens, metadata.output_tokens) == (70, 256)
    assert metadata.num_tokens == 326


def test_local_engine_gives_input_and_output_tokens():
    prediction = VlmPrediction(num_tokens=40, num_input_tokens=900)
    metadata = VlmInferenceMetadata.from_prediction(prediction)
    assert (metadata.input_tokens, metadata.output_tokens) == (900, 40)
    assert metadata.usage is None


@pytest.mark.parametrize("bad", [-5, True, "12", 1.5, None, [3]])
def test_provider_usage_values_that_are_not_counts_are_dropped(bad):
    """The usage mapping comes from a remote provider and is not trusted."""
    prediction = VlmPrediction(
        num_input_tokens=900,
        usage={"prompt_tokens": bad, "completion_tokens": bad},
    )
    metadata = VlmInferenceMetadata.from_prediction(prediction)
    assert metadata.input_tokens is None
    assert metadata.output_tokens is None


def test_model_usage_step_is_a_plain_string_in_the_callback_payload():
    item = DocumentCompletedItem(
        source="a.pdf",
        status="success",
        model_usage=[ModelUsageItem(step=ModelUsageStep.EXTRACTION, num_predictions=3)],
    )
    payload = item.model_dump(mode="json")
    assert payload["model_usage"][0]["step"] == "extraction"

    # A receiver with this model parses a step that a newer service added.
    payload["model_usage"][0]["step"] = "a_step_added_later"
    restored = DocumentCompletedItem.model_validate(payload)
    assert restored.model_usage[0].step == "a_step_added_later"
