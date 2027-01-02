# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for api_image_request module."""

import json
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest.mock import MagicMock, patch

import pytest
import requests
from PIL import Image
from requests.adapters import HTTPAdapter

from docling.datamodel.base_models import VlmStopReason
from docling.models.utils.generation_utils import GenerationStopper
from docling.utils.api_image_request import (
    _make_retry_session,
    _post_openai_chat_completion,
    api_image_request,
    api_image_request_streaming,
)

pytestmark = pytest.mark.cross_platform


class TestApiImageRequest:
    """Test cases for api_image_request function."""

    @pytest.fixture
    def sample_image(self):
        """Create a simple test image."""
        return Image.new("RGB", (100, 100), color="red")

    @pytest.fixture
    def mock_response_factory(self):
        """Factory to create mock API responses."""

        def _create_mock_response(
            content="Test response",
            finish_reason="stop",
            total_tokens=100,
            status_ok=True,
            message=None,
        ):
            mock_resp = MagicMock()
            mock_resp.ok = status_ok
            mock_resp.text = json.dumps(
                {
                    "id": "test-id",
                    "created": 1234567890,
                    "choices": [
                        {
                            "index": 0,
                            "message": message
                            or {"role": "assistant", "content": content},
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 50,
                        "completion_tokens": 50,
                        "total_tokens": total_tokens,
                    },
                }
            )
            return mock_resp

        return _create_mock_response

    @patch("docling.utils.api_image_request._make_retry_session")
    def test_content_filter_finish_reason(
        self, mock_session_factory, sample_image, mock_response_factory
    ):
        """Test that content_filter finish reason returns CONTENT_FILTERED."""
        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            mock_response_factory(
                content="Filtered content", finish_reason="content_filter"
            )
        )

        response = api_image_request(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
        )

        assert response.text == "Filtered content"
        assert response.stop_reason == VlmStopReason.CONTENT_FILTERED

    @patch("docling.utils.api_image_request._make_retry_session")
    def test_length_finish_reason(
        self, mock_session_factory, sample_image, mock_response_factory
    ):
        """Test that length finish reason returns LENGTH."""
        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            mock_response_factory(content="Truncated content", finish_reason="length")
        )

        response = api_image_request(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
        )

        assert response.text == "Truncated content"
        assert response.stop_reason == VlmStopReason.LENGTH

    @patch("docling.utils.api_image_request._make_retry_session")
    def test_stop_finish_reason(
        self, mock_session_factory, sample_image, mock_response_factory
    ):
        """Test that stop finish reason returns END_OF_SEQUENCE."""
        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            mock_response_factory(content="Normal completion", finish_reason="stop")
        )

        response = api_image_request(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
        )

        assert response.text == "Normal completion"
        assert response.stop_reason == VlmStopReason.END_OF_SEQUENCE

    @pytest.mark.parametrize("content", [None, "", " ", "Content answer"])
    @patch("docling.utils.api_image_request._make_retry_session")
    def test_tool_calls_response(
        self, mock_session_factory, sample_image, mock_response_factory, content
    ):
        """Keep raw tool arguments when content is empty; do not scan for text."""
        arguments = '[{"text": "Extracted text", "type": "Title"}]'
        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            mock_response_factory(
                message={
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "markdown_no_bbox",
                                "arguments": arguments,
                            },
                        }
                    ],
                }
            )
        )
        response = api_image_request(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
        )
        assert response.text == (
            content.strip() if content and content.strip() else arguments
        )
        assert response.stop_reason == VlmStopReason.END_OF_SEQUENCE
        assert response.error is None
        assert response.tool_calls[0].function.name == "markdown_no_bbox"
        assert response.tool_calls[0].function.arguments == arguments

    @pytest.mark.parametrize("wire_name", ["reasoning", "reasoning_content"])
    @pytest.mark.parametrize("content", ["answer", ""])
    @patch("docling.utils.api_image_request._make_retry_session")
    def test_content_or_reasoning(
        self,
        mock_session_factory,
        sample_image,
        mock_response_factory,
        wire_name,
        content,
    ):
        """Ignore non-answer fields, including text that looks like page output."""
        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            mock_response_factory(
                message={
                    "role": "assistant",
                    "content": content,
                    wire_name: "<div>hello</div>",
                }
            )
        )
        response = api_image_request(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
        )
        assert response.text == content
        assert response.stop_reason == VlmStopReason.END_OF_SEQUENCE
        assert response.error is None

    @patch("docling.utils.api_image_request._make_retry_session")
    def test_thinking_cut_at_the_token_limit_is_not_page_text(
        self, mock_session_factory, sample_image, mock_response_factory
    ):
        """A thinking model that hits max_tokens before it answers gives an
        incomplete page, not its chain-of-thought."""
        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            mock_response_factory(
                message={
                    "role": "assistant",
                    "content": None,
                    "reasoning": "The user wants OCR. Let me look at the page...",
                },
                finish_reason="length",
            )
        )

        response = api_image_request(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
        )

        assert response.text == ""
        assert response.stop_reason == VlmStopReason.LENGTH
        assert response.error is None

    @patch("docling.utils.api_image_request._make_retry_session")
    def test_refusal_is_reported_as_an_error(
        self, mock_session_factory, sample_image, mock_response_factory
    ):
        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            mock_response_factory(
                message={
                    "role": "assistant",
                    "content": None,
                    "refusal": "I cannot help with that.",
                }
            )
        )

        response = api_image_request(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
        )

        assert response.text == ""
        assert response.stop_reason == VlmStopReason.INFERENCE_ERROR
        assert response.error == "The model refused: I cannot help with that."

    @patch("docling.utils.api_image_request._make_retry_session")
    def test_exposes_full_usage_payload(
        self, mock_session_factory, sample_image, mock_response_factory
    ):
        """Test that callers can access raw usage metadata."""
        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            mock_response_factory(total_tokens=123)
        )

        response = api_image_request(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
        )

        assert response.text == "Test response"
        assert response.num_tokens == 123
        assert response.stop_reason == VlmStopReason.END_OF_SEQUENCE
        assert response.usage == {
            "prompt_tokens": 50,
            "completion_tokens": 50,
            "total_tokens": 123,
        }

    @patch("docling.utils.api_image_request._make_retry_session")
    def test_exposes_custom_usage_payload_key(self, mock_session_factory, sample_image):
        """Test that non-OpenAI usage payload keys can be preserved."""
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.text = json.dumps(
            {
                "id": "test-id",
                "created": 1234567890,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Test response"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
                "providerUsage": {
                    "input_tokens": 10,
                    "output_tokens": 20,
                    "cache_read_tokens": 5,
                },
            }
        )
        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            mock_resp
        )

        response = api_image_request(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
            usage_response_key="providerUsage",
        )

        assert response.usage == {
            "input_tokens": 10,
            "output_tokens": 20,
            "cache_read_tokens": 5,
        }
        assert response.num_tokens == 30

    @patch("docling.utils.api_image_request._make_retry_session")
    def test_token_extract_key_alias_selects_usage_payload(
        self, mock_session_factory, sample_image
    ):
        """Test the plugin-style token_extract_key alias for usage extraction."""
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.text = json.dumps(
            {
                "id": "test-id",
                "created": 1234567890,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Test response"},
                        "finish_reason": "stop",
                    }
                ],
                "providerUsage": {"input_tokens": 1, "output_tokens": 2},
            }
        )
        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            mock_resp
        )

        response = api_image_request(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
            token_extract_key="providerUsage",
        )

        assert response.usage == {"input_tokens": 1, "output_tokens": 2}

    @patch("docling.utils.api_image_request._make_retry_session")
    def test_nested_usage_key_supplies_token_count_when_openai_usage_is_absent(
        self, mock_session_factory, sample_image
    ):
        """Test dotted usage paths for providers that do not return OpenAI usage."""
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.text = json.dumps(
            {
                "id": "test-id",
                "created": 1234567890,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Test response"},
                        "finish_reason": "stop",
                    }
                ],
                "meta": {"usage": {"total_tokens": 44, "cache_read_tokens": 5}},
            }
        )
        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            mock_resp
        )

        response = api_image_request(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
            usage_response_key="meta.usage",
        )

        assert response.num_tokens == 44
        assert response.usage == {"total_tokens": 44, "cache_read_tokens": 5}

    @patch("docling.utils.api_image_request._make_retry_session")
    def test_invalid_json_response_logs_preview_and_returns_inference_error(
        self, mock_session_factory, sample_image, caplog
    ):
        """Test that malformed provider responses include useful diagnostics."""
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.text = "not-json" * 100
        mock_resp.status_code = 200
        mock_resp.headers = {"content-type": "text/plain"}
        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            mock_resp
        )

        response = api_image_request(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
        )

        assert response.text == ""
        assert response.num_tokens == 0
        assert response.stop_reason == VlmStopReason.INFERENCE_ERROR
        assert response.error == "HTTP 200: response body was empty or not JSON"
        assert "API response body was not JSON" in caplog.text
        assert "not-json" in caplog.text

    @patch("docling.utils.api_image_request._make_retry_session")
    def test_empty_api_response_logs_status_and_returns_inference_error(
        self, mock_session_factory, sample_image, caplog
    ):
        """Test that empty provider responses include useful diagnostics."""
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.text = ""
        mock_resp.status_code = 200
        mock_resp.headers = {"content-type": "text/plain"}
        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            mock_resp
        )

        response = api_image_request(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
        )

        assert response.text == ""
        assert response.num_tokens == 0
        assert response.stop_reason == VlmStopReason.INFERENCE_ERROR
        assert response.error == "HTTP 200: response body was empty or not JSON"
        assert "API response body was empty" in caplog.text
        assert "status=200" in caplog.text

    @patch("docling.utils.api_image_request._make_retry_session")
    def test_http_error_status_returns_inference_error_with_the_reason(
        self, mock_session_factory, sample_image
    ):
        """A rejected request is a failure the caller can see, not an empty page:
        stop_reason is INFERENCE_ERROR and ``error`` keeps the provider's status and
        safe context (docling#4009); raw provider detail requires debug opt-in."""
        mock_resp = MagicMock()
        mock_resp.ok = False
        mock_resp.status_code = 400
        mock_resp.text = '{"error": {"message": "Unsupported parameter: temperature"}}'
        mock_resp.headers = {"content-type": "application/json"}
        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            mock_resp
        )

        response = api_image_request(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
        )

        assert response.text == ""
        assert response.stop_reason == VlmStopReason.INFERENCE_ERROR
        assert response.error is not None
        assert response.error == "API request failed with status 400"
        assert "Unsupported parameter: temperature" not in response.error

    def test_retry_session_retries_transient_api_errors(self):
        """Test that remote API calls retry common transient failures."""
        with _make_retry_session() as session:
            adapter = session.get_adapter("https://")

            assert isinstance(adapter, HTTPAdapter)

            retry_config = adapter.max_retries
            assert retry_config.total == 5
            assert retry_config.connect == 5
            assert retry_config.read == 0
            assert retry_config.status == 5
            assert retry_config.backoff_factor == 0.1
            assert set(retry_config.status_forcelist) == {429, 500, 502, 503, 504}
            assert retry_config.allowed_methods == {"POST"}
            assert retry_config.respect_retry_after_header is True

    @patch("docling.utils.api_image_request._make_retry_session")
    def test_streaming_response_preserves_usage_payload(
        self, mock_session_factory, sample_image
    ):
        """Test usage extraction from OpenAI-compatible SSE chunks."""

        class _StreamingResponse:
            ok = True
            text = ""

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def raise_for_status(self):
                return None

            def iter_lines(self, decode_unicode=True):
                yield ""
                yield "event: keepalive"
                yield "data: not-json"
                yield 'data: {"choices": [{"delta": {"content": "hel"}}]}'
                yield (
                    'data: {"choices": [{"delta": {"content": "lo"}}], '
                    '"usage": {"total_tokens": 8}}'
                )
                yield "data: [DONE]"

        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            _StreamingResponse()
        )

        response = api_image_request_streaming(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
        )

        assert response.text == "hello"
        assert response.num_tokens == 8
        assert response.usage == {"total_tokens": 8}

    @patch("docling.utils.api_image_request._make_retry_session")
    def test_streaming_response_returns_usage_when_stopper_triggers(
        self, mock_session_factory, sample_image
    ):
        """Test early streaming abort still returns usage seen so far."""

        class _StopOnDone(GenerationStopper):
            def lookback_tokens(self):
                return 4

            def should_stop(self, s: str) -> bool:
                return "done" in s

        class _StreamingResponse:
            ok = True
            text = ""

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def raise_for_status(self):
                return None

            def iter_lines(self, decode_unicode=True):
                yield (
                    'data: {"choices": [{"delta": {"content": "done"}}], '
                    '"meta": {"usage": {"total_tokens": 3}}}'
                )
                yield 'data: {"choices": [{"delta": {"content": " ignored"}}]}'

        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            _StreamingResponse()
        )

        response = api_image_request_streaming(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
            generation_stoppers=[_StopOnDone()],
            usage_response_key="meta.usage",
        )

        assert response.text == "done"
        assert response.num_tokens == 3
        assert response.usage == {"total_tokens": 3}

    @patch("docling.utils.api_image_request._make_retry_session")
    def test_streaming_request_includes_usage_option(
        self, mock_session_factory, sample_image
    ):
        """Streaming payload must carry stream_options={"include_usage": True}."""

        class _StreamingResponse:
            ok = True
            text = ""

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def raise_for_status(self):
                return None

            def iter_lines(self, decode_unicode=True):
                yield 'data: {"choices": [{"delta": {"content": "hi"}}]}'
                yield "data: [DONE]"

        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            _StreamingResponse()
        )

        api_image_request_streaming(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
        )

        call_kwargs = (
            mock_session_factory.return_value.__enter__.return_value.post.call_args
        )
        sent_payload = call_kwargs.kwargs.get("json") or call_kwargs.args[1]
        assert sent_payload.get("stream_options") == {"include_usage": True}

    @patch("docling.utils.api_image_request._make_retry_session")
    def test_streaming_request_suppresses_stream_options_when_none(
        self, mock_session_factory, sample_image
    ):
        """Passing stream_options=None must omit the field for incompatible servers."""

        class _StreamingResponse:
            ok = True
            text = ""

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def raise_for_status(self):
                return None

            def iter_lines(self, decode_unicode=True):
                yield 'data: {"choices": [{"delta": {"content": "hi"}}]}'
                yield "data: [DONE]"

        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            _StreamingResponse()
        )

        api_image_request_streaming(
            image=sample_image,
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
            stream_options=None,
        )

        call_kwargs = (
            mock_session_factory.return_value.__enter__.return_value.post.call_args
        )
        sent_payload = call_kwargs.kwargs.get("json") or call_kwargs.args[1]
        assert "stream_options" not in sent_payload, (
            f"stream_options should be absent when stream_options=None, "
            f"got: {sent_payload.get('stream_options')}"
        )


class TestApiImageRequestStreamingErrors:
    """An error the server sends inside the SSE stream is reported, not read as an empty answer."""

    @staticmethod
    def _run(mock_session_factory, lines):
        class _StreamingResponse:
            ok = True
            text = ""

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def iter_lines(self, decode_unicode=True):
                yield from lines

        mock_session_factory.return_value.__enter__.return_value.post.return_value = (
            _StreamingResponse()
        )
        return api_image_request_streaming(
            image=Image.new("RGB", (10, 10), color="red"),
            prompt="Test prompt",
            url="http://test.api/v1/chat/completions",
        )

    @patch("docling.utils.api_image_request._make_retry_session")
    def test_error_chunk_without_choices_is_reported_as_a_failure(
        self, mock_session_factory
    ):
        response = self._run(
            mock_session_factory,
            [
                'data: {"choices": [{"delta": {"content": "partial"}}]}',
                'data: {"error": {"message": "context length exceeded", "type": "bad"}}',
            ],
        )

        assert response.stop_reason == VlmStopReason.INFERENCE_ERROR
        assert response.error is not None
        assert "context length exceeded" in response.error


@pytest.mark.parametrize("debug_enabled", [False, True])
@patch("docling.utils.api_image_request._make_retry_session")
def test_http_error_body_follows_debug_setting(
    mock_session_factory, monkeypatch, debug_enabled
):
    from docling.datamodel.settings import settings

    monkeypatch.setattr(settings.debug, "error_details", debug_enabled)
    response = (
        mock_session_factory.return_value.__enter__.return_value.post.return_value
    )
    response.ok = False
    response.status_code = 500
    response.text = "upstream private-backend.internal:8080 failed"
    with pytest.raises(RuntimeError, match="status 500") as exc_info:
        _post_openai_chat_completion(
            payload={},
            url="https://model.example/v1/chat/completions",
            timeout=1,
            headers=None,
            usage_response_key=None,
            token_extract_key=None,
        )
    assert (response.text in str(exc_info.value)) is debug_enabled


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (requests.ReadTimeout, TimeoutError),
        (requests.ConnectionError, ConnectionError),
    ],
)
@patch("docling.utils.api_image_request._make_retry_session")
def test_transport_errors_do_not_leak_backend_host(
    mock_session_factory, raised, expected
):
    host = "vlm-inference-predictor.vlm-inference.svc.cluster.local"
    mock_session_factory.return_value.__enter__.return_value.post.side_effect = raised(
        f"HTTPConnectionPool(host='{host}', port=8080): Max retries exceeded"
    )

    with pytest.raises(expected) as exc_info:
        _post_openai_chat_completion(
            payload={},
            url=f"http://{host}:8080/v1/chat/completions",
            timeout=1,
            headers=None,
            usage_response_key=None,
            token_extract_key=None,
        )

    assert host not in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, raised)


@patch("docling.utils.api_image_request._make_retry_session")
def test_debug_error_details_appends_raw_transport_error(
    mock_session_factory, monkeypatch
):
    from docling.datamodel.settings import settings

    monkeypatch.setattr(settings.debug, "error_details", True)
    host = "vlm-inference-predictor.vlm-inference.svc.cluster.local"
    mock_session_factory.return_value.__enter__.return_value.post.side_effect = (
        requests.ReadTimeout(f"HTTPConnectionPool(host='{host}', port=8080)")
    )

    with pytest.raises(TimeoutError, match=host):
        _post_openai_chat_completion(
            payload={},
            url=f"http://{host}:8080/v1/chat/completions",
            timeout=1,
            headers=None,
            usage_response_key=None,
            token_extract_key=None,
        )


def test_grpc_errors_do_not_leak_backend_address():
    pytest.importorskip("tritonclient.grpc")
    import socket

    from docling.models.inference_engines.common.kserve_v2_grpc import (
        KserveV2GrpcClient,
    )

    with socket.socket() as sock:  # grab a free port, then leave it closed
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    client = KserveV2GrpcClient(
        base_url=f"127.0.0.1:{port}",
        model_name="m",
        model_version=None,
        timeout=2,
        metadata={},
        use_tls=False,
        max_message_bytes=1024,
    )

    with pytest.raises(RuntimeError, match="UNAVAILABLE") as exc_info:
        client.get_model_metadata()

    assert str(port) not in str(exc_info.value)


@pytest.fixture
def redirecting_api() -> Iterator[tuple[str, list[dict[str, str]]]]:
    """An API endpoint that answers 307 to a second server on another port."""
    received: list[dict[str, str]] = []

    class OtherHost(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            received.append(dict(self.headers))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"choices": []}')

        def log_message(self, *args) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), OtherHost) as other:
        other_url = f"http://127.0.0.1:{other.server_port}/collect"

        class Endpoint(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(307)
                self.send_header("Location", other_url)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args) -> None:
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as endpoint:
            threads = [
                Thread(target=server.serve_forever, daemon=True)
                for server in (other, endpoint)
            ]
            for thread in threads:
                thread.start()
            try:
                yield (
                    f"http://127.0.0.1:{endpoint.server_port}/v1/chat/completions",
                    received,
                )
            finally:
                other.shutdown()
                endpoint.shutdown()
                for thread in threads:
                    thread.join()


@pytest.mark.parametrize("request_fn", [api_image_request, api_image_request_streaming])
def test_redirect_does_not_forward_api_key_to_another_host(redirecting_api, request_fn):
    url, received = redirecting_api

    response = request_fn(
        image=Image.new("RGB", (8, 8)),
        prompt="Describe",
        url=url,
        timeout=5,
        headers={"api-key": "secret-key"},
    )

    assert received == []
    assert response.stop_reason == VlmStopReason.INFERENCE_ERROR
    assert response.error is not None
