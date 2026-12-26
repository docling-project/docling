# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""API-based VLM inference engine for remote services."""

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, List, Optional

from PIL.Image import Image

from docling.datamodel.vlm_engine_options import ApiVlmEngineOptions
from docling.exceptions import OperationNotAllowed
from docling.models.inference_engines.vlm._utils import (
    extract_generation_stoppers,
    preprocess_image_batch,
)
from docling.models.inference_engines.vlm.base import (
    BaseVlmEngine,
    VlmEngineInput,
    VlmEngineOutput,
)
from docling.models.utils.generation_utils import GenerationStopper
from docling.utils.api_image_request import (
    api_image_request,
    api_image_request_streaming,
)

if TYPE_CHECKING:
    from docling.datamodel.stage_model_specs import EngineModelConfig

_log = logging.getLogger(__name__)

# Stop strings that are also part of the expected document. OpenAI-compatible
# servers leave the matched stop sequence out of the reply, so sending these
# would cut off the closing tag that the response parser requires.
_DOCUMENT_CLOSING_TAGS = frozenset({"</doclang>"})


class ApiVlmEngine(BaseVlmEngine):
    """API engine for VLM inference via remote services.

    This runtime supports OpenAI-compatible API endpoints including:
    - Generic OpenAI-compatible APIs
    - Ollama
    - LM Studio
    - OpenAI
    """

    def __init__(
        self,
        enable_remote_services: bool,
        options: ApiVlmEngineOptions,
        model_config: Optional["EngineModelConfig"] = None,
    ):
        """Initialize the API engine.

        Args:
            options: API-specific runtime options
            model_config: Model configuration (repo_id, revision, extra_config)
        """
        super().__init__(options, model_config=model_config)
        self._initialized: bool = False
        self.enable_remote_services = enable_remote_services
        self.options: ApiVlmEngineOptions = options
        self.model_api_params: dict[str, object] = {}
        self.user_params: dict[str, object] = self.options.params.copy()

        if not self.enable_remote_services:
            raise OperationNotAllowed(
                "Connections to remote services is only allowed when set explicitly. "
                "pipeline_options.enable_remote_services=True."
            )

        # Store model-spec api_params and user params separately so that the
        # correct priority order can be applied in predict_batch:
        #   model_spec defaults < request-level generation settings < user params
        if model_config and "api_params" in model_config.extra_config:
            self.model_api_params: dict = model_config.extra_config["api_params"].copy()
        else:
            self.model_api_params = {}

        # User-supplied params always win; if provided, model-spec defaults are
        # not mixed in (prevents conflicts for vendor-specific keys like model_id).
        self.user_params: dict = self.options.params.copy()

        # The model spec may set a timeout and a concurrency; the values the user
        # sets on the options win.
        extra_config = model_config.extra_config if model_config else {}
        self.timeout: float = self.options.timeout
        if "timeout" not in self.options.model_fields_set:
            self.timeout = extra_config.get("api_timeout", self.options.timeout)
        self.concurrency: int = self.options.concurrency
        if "concurrency" not in self.options.model_fields_set:
            self.concurrency = extra_config.get(
                "api_concurrency", self.options.concurrency
            )

    def initialize(self) -> None:
        """Initialize the API engine.

        For API runtimes, initialization is minimal - just validate options.
        """
        if self._initialized:
            return

        _log.info(
            f"Initializing API VLM inference engine (endpoint: {self.options.url})"
        )

        # Validate that we have a URL
        if not self.options.url:
            raise ValueError("API runtime requires a URL")

        self._initialized = True
        _log.info("API runtime initialized")

    def predict_batch(self, input_batch: List[VlmEngineInput]) -> List[VlmEngineOutput]:
        """Run inference on a batch of inputs using concurrent API requests.

        This method processes multiple images concurrently using a thread pool,
        which can significantly improve throughput for API-based runtimes.

        Args:
            input_batch: List of inputs to process

        Returns:
            List of outputs, one per input
        """
        if not self._initialized:
            self.initialize()

        if not input_batch:
            return []

        def _process_single_input(input_data: VlmEngineInput) -> VlmEngineOutput:
            """Process a single input via API."""
            # Prepare image using shared utility
            images = preprocess_image_batch([input_data.image])
            image = images[0]

            # Prepare API parameters: engine defaults first, then user/model
            # params override. This allows users to set Azure-specific params
            # like max_completion_tokens or override temperature (#3112).

            # Priority: model_spec defaults < request generation settings < user params
            api_params: dict[str, object] = {}

            # 1. Start with model-spec defaults (lowest priority)
            if not self.user_params:
                api_params.update(self.model_api_params)

            # 2. Request-level generation settings override model defaults
            api_params["temperature"] = input_data.temperature
            if input_data.max_new_tokens:
                api_params["max_tokens"] = input_data.max_new_tokens

            # Per-request API settings can differ between multi-pass stages.
            api_params.update(input_data.extra_generation_config.get("api_params", {}))

            # 3. User params override everything
            api_params.update(self.user_params)

            # Azure OpenAI compatibility: max_completion_tokens excludes max_tokens
            if "max_completion_tokens" in api_params:
                api_params.pop("max_tokens", None)

            # Add stop strings only if user hasn't provided a stop param
            stop_strings = [
                stop
                for stop in input_data.stop_strings
                if stop not in _DOCUMENT_CLOSING_TAGS
            ]
            if stop_strings and "stop" not in self.user_params:
                api_params["stop"] = stop_strings
            # Extract custom stopping criteria using shared utility
            custom_stoppers = extract_generation_stoppers(
                input_data.extra_generation_config
            )
            request_start_time = time.time()
            stop_reason = "unspecified"
            error = None

            if custom_stoppers:
                # Streaming path with early abort support
                api_response = api_image_request_streaming(
                    url=self.options.url,  # type: ignore[arg-type]
                    image=image,
                    prompt=input_data.prompt,
                    headers=self.options.headers,
                    generation_stoppers=custom_stoppers,
                    timeout=self.timeout,
                    response_prefix=input_data.response_prefix,
                    **api_params,
                )
                generated_text = api_response.text
                num_tokens = api_response.num_tokens
                stop_reason = api_response.stop_reason
                error = api_response.error
            else:
                # Non-streaming path
                api_response = api_image_request(
                    url=self.options.url,  # type: ignore[arg-type]
                    image=image,
                    prompt=input_data.prompt,
                    headers=self.options.headers,
                    timeout=self.timeout,
                    response_prefix=input_data.response_prefix,
                    **api_params,
                )
                generated_text = api_response.text
                num_tokens = api_response.num_tokens
                stop_reason = api_response.stop_reason
                error = api_response.error

            generation_time = time.time() - request_start_time

            # The server returns only the continuation of a prefilled reply. A
            # failed request has no stop reason and stays empty, so callers can
            # tell it from a reply the model ended right after the prefix.
            request_completed = bool(generated_text) or stop_reason != "unspecified"
            if input_data.response_prefix and request_completed:
                generated_text = input_data.response_prefix + generated_text

            return VlmEngineOutput(
                text=generated_text,
                stop_reason=stop_reason,
                metadata={
                    "generation_time": generation_time,
                    "num_tokens": num_tokens,
                    "usage": api_response.usage,
                    "logprobs": api_response.logprobs,
                    "error": error,
                },
            )

        # Use ThreadPoolExecutor for concurrent API requests
        max_workers = min(self.concurrency, len(input_batch))

        _log.info(
            f"Processing batch of {len(input_batch)} images with "
            f"{max_workers} concurrent requests"
        )

        start_time = time.time()

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all requests
            futures = [
                executor.submit(_process_single_input, input_data)
                for input_data in input_batch
            ]

            # Collect results in order
            outputs = [future.result() for future in futures]

        total_time = time.time() - start_time

        _log.info(
            f"Batch processed {len(input_batch)} images in {total_time:.2f}s "
            f"({total_time / len(input_batch):.2f}s per image, "
            f"{max_workers} concurrent requests)"
        )

        return outputs

    def cleanup(self) -> None:
        """Clean up API runtime resources.

        For API runtimes, there's nothing to clean up.
        """
        _log.info("API runtime cleaned up")
