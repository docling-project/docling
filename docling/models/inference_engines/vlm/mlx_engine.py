# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""MLX-based VLM inference engine for Apple Silicon."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, List, Union

from PIL.Image import Image

from docling.datamodel.base_models import VlmStopReason
from docling.datamodel.vlm_engine_options import MlxVlmEngineOptions
from docling.models.inference_engines.vlm._utils import (
    check_min_engine_version,
    extract_generation_stoppers,
    generation_stopper_stop_reason,
    preprocess_image_batch,
)
from docling.models.inference_engines.vlm.base import (
    BaseVlmEngine,
    VlmEngineInput,
    VlmEngineOutput,
    VlmEngineType,
)
from docling.models.utils.generation_utils import (
    EmptyPictureRunStopper,
    GenerationStopper,
)
from docling.models.utils.hf_model_download import HuggingFaceModelDownloadMixin
from docling.models.utils.mlx_lock import MLX_GLOBAL_LOCK

if TYPE_CHECKING:
    from mlx_vlm.models.granite_docling import Model as GraniteDoclingModel

    from docling.datamodel.stage_model_specs import EngineModelConfig

_log = logging.getLogger(__name__)


def _density_router_model(model: Any) -> GraniteDoclingModel | None:
    """Return the model when it is a Granite Docling model with a density router.

    With fine_route="auto", this router chooses the connector path of each
    page. For other models, and for Granite Docling checkpoints without a
    router (the 2B model), the result is None and the pages use the default
    path.
    """
    try:
        from mlx_vlm.models.granite_docling import Model as GraniteDoclingModel
    except ImportError:  # mlx-vlm < 0.8.1 has no Granite Docling
        return None
    if not isinstance(model, GraniteDoclingModel):
        return None
    if model.config.density_router_hidden_size is None:
        return None
    return model


# mlx-vlm injects enable_thinking=False into processor.apply_chat_template for any
# processor whose signature accepts **kwargs. Models whose chat template does not
# reference that variable (e.g. chandra-ocr-2) make transformers>=5.16 log a
# warning about it. The kwarg only reaches the processor when tokenize=True, and
# mlx-vlm calls with tokenize=False, so it is inert here -- drop just that record
# rather than let it imply something went wrong. Remove once mlx-vlm stops
# passing the kwarg unconditionally.
_PROCESSOR_KWARGS_WARNING = "have to be in `processor_kwargs` dict"


class _ProcessorKwargsWarningFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return _PROCESSOR_KWARGS_WARNING not in record.getMessage()


@contextmanager
def _suppressed_processor_kwargs_warning():
    logger = logging.getLogger("transformers.processing_utils")
    log_filter = _ProcessorKwargsWarningFilter()
    logger.addFilter(log_filter)
    try:
        yield
    finally:
        logger.removeFilter(log_filter)


class MlxVlmEngine(BaseVlmEngine, HuggingFaceModelDownloadMixin):
    """MLX engine for VLM inference on Apple Silicon.

    This engine uses the mlx-vlm library to run vision-language models
    efficiently on Apple Silicon (M1/M2/M3) using the Metal Performance Shaders.

    A page whose generation loops is generated once more when
    `extra_generation_config` sets `retry_repetition_penalty`. The loop is
    detected by an `EmptyPictureRunStopper` and by the `custom_stopping_criteria`
    that cut the output, and the retry uses this penalty in place of
    `MlxVlmEngineOptions.repetition_penalty`. Only this engine reads the key.

    Note: MLX models are not thread-safe and use a global lock.
    """

    def __init__(
        self,
        options: MlxVlmEngineOptions,
        artifacts_path: Union[Path, str] | None,
        model_config: EngineModelConfig | None = None,
    ):
        """Initialize the MLX engine.

        Args:
            options: MLX-specific runtime options
            artifacts_path: Path to cached model artifacts
            model_config: Model configuration (repo_id, revision, extra_config)
        """
        super().__init__(options, model_config=model_config)
        self.options: MlxVlmEngineOptions = options
        self.artifacts_path = (
            artifacts_path if artifacts_path is None else Path(artifacts_path)
        )

        # These will be set during initialization
        # MLX types are complex and external, using Any with type: ignore
        self.vlm_model: Any = None
        self.density_router_model: GraniteDoclingModel | None = None
        self.draft_model: Any = None
        self.draft_kind: str | None = None
        self.processor: Any = None
        self.config: Any = None
        self.apply_chat_template: Any = None
        self.stream_generate: Any = None

        # Initialize immediately if model_config is provided
        if self.model_config is not None:
            self.initialize()

    def initialize(self) -> None:
        """Initialize the MLX model and processor."""
        if self._initialized:
            return

        _log.info("Initializing MLX VLM inference engine...")

        try:
            from mlx_vlm import load, stream_generate
            from mlx_vlm.prompt_utils import apply_chat_template
            from mlx_vlm.utils import load_config
        except ImportError:
            raise ImportError(
                "mlx-vlm is not installed. Please install it via `pip install mlx-vlm` "
                "to use MLX VLM models on Apple Silicon."
            )

        check_min_engine_version(
            VlmEngineType.MLX,
            self.model_config.min_engine_version if self.model_config else None,
        )

        self.apply_chat_template = apply_chat_template  # type: ignore[assignment]
        self.stream_generate = stream_generate  # type: ignore[assignment]

        # Load model if model_config is provided
        if self.model_config is not None and self.model_config.repo_id is not None:
            repo_id = self.model_config.repo_id
            revision = self.model_config.revision or "main"

            _log.info(f"Loading MLX model {repo_id} (revision: {revision})")
            self._load_model_for_repo(repo_id, revision=revision)

        self._initialized = True
        _log.info("MLX runtime initialized")

    def _load_model_for_repo(self, repo_id: str, revision: str = "main") -> None:
        """Load model and processor for a specific repository.

        Args:
            repo_id: HuggingFace repository ID
            revision: Model revision
        """
        from mlx_vlm import load
        from mlx_vlm.utils import load_config

        # Download or locate model artifacts
        repo_cache_folder = repo_id.replace("/", "--")
        if self.artifacts_path is None:
            artifacts_path = self.download_models(
                repo_id,
                revision=revision,
                trust_remote_code=self.options.trust_remote_code,
            )
        elif (self.artifacts_path / repo_cache_folder).exists():
            artifacts_path = self.artifacts_path / repo_cache_folder
        else:
            # Model not found in artifacts_path - raise clear error
            available_models = []
            if self.artifacts_path.exists():
                available_models = [
                    p.name for p in self.artifacts_path.iterdir() if p.is_dir()
                ]

            raise FileNotFoundError(
                f"Model '{repo_id}' not found in artifacts_path.\n"
                f"Expected location: {self.artifacts_path / repo_cache_folder}\n"
                f"Available models in {self.artifacts_path}: "
                f"{', '.join(available_models) if available_models else 'none'}\n\n"
                f"To fix this issue:\n"
                f"  1. Download the model: docling-tools models download-hf-repo {repo_id}\n"
                f"  2. Or remove --artifacts-path to enable auto-download\n"
                f"  3. Or use a different model that exists in your artifacts_path"
            )

        # Some converted checkpoints omit lm_head because it is tied to the token
        # embeddings, but mlx-vlm may miss a nested tie_word_embeddings setting and
        # instantiate a separate head. Load those checkpoints non-strictly, then
        # switch the language model to its embedding-backed output projection.
        tied_word_embeddings = bool(
            self.model_config
            and self.model_config.extra_config.get("mlx_tied_word_embeddings", False)
        )

        # Load the model
        start_time = time.monotonic()
        self.vlm_model, self.processor = load(
            artifacts_path, strict=not tied_word_embeddings
        )
        if tied_word_embeddings:
            language_model = self.vlm_model.language_model
            language_model.args.tie_word_embeddings = True
            del language_model.lm_head
        self.config = load_config(artifacts_path)
        self.density_router_model = _density_router_model(self.vlm_model)
        if self.model_config and self.model_config.extra_config.get(
            "mlx_mtp_drafter", False
        ):
            self._load_mtp_drafter(artifacts_path, repo_id)
        load_time = time.monotonic() - start_time

        _log.info(
            f"Loaded MLX model {repo_id} (revision: {revision}) in {load_time:.2f} sec."
        )

    def _load_mtp_drafter(self, artifacts_path: Path, repo_id: str) -> None:
        """Load the multi-token prediction heads of the checkpoint as a drafter.

        The model verifies each draft token, so greedy output does not change.
        """
        from mlx_vlm.speculative.drafters import load_drafter
        from mlx_vlm.speculative.drafters.mtp_split import get_mtp_splitter

        # Without a splitter for this model, load_drafter would load the full
        # model as the drafter.
        if get_mtp_splitter(source_config=self.config) is None:
            _log.info(
                "The installed mlx-vlm cannot load the MTP heads of %s. "
                "Update mlx-vlm for faster decoding.",
                repo_id,
            )
            return
        self.draft_model, self.draft_kind = load_drafter(
            str(artifacts_path), kind="mtp"
        )

    def predict_batch(self, input_batch: List[VlmEngineInput]) -> List[VlmEngineOutput]:
        """Run inference on a batch of inputs.

        Note: MLX models are not thread-safe and use a global lock, so batch
        processing is done sequentially. This method is provided for API
        consistency but does not provide performance benefits over sequential
        processing.

        Args:
            input_batch: List of inputs to process

        Returns:
            List of outputs, one per input
        """
        if not self._initialized:
            self.initialize()

        if not input_batch:
            return []

        # Model should already be loaded via initialize()
        if self.vlm_model is None or self.processor is None or self.config is None:
            raise RuntimeError(
                "Model not loaded. Ensure EngineModelConfig was provided during initialization."
            )

        _log.debug(
            f"MLX runtime processing batch of {len(input_batch)} images sequentially "
            "(MLX does not support batched inference)"
        )

        outputs: List[VlmEngineOutput] = []

        _log.info(
            "Running MLX inference on %s image(s) (max_new_tokens=%s)...",
            len(input_batch),
            input_batch[0].max_new_tokens,
        )

        # MLX models are not thread-safe - use global lock to serialize access
        with MLX_GLOBAL_LOCK:
            _log.debug("MLX model: Acquired global lock for thread safety")

            for input_data in input_batch:
                # Preprocess image
                images = preprocess_image_batch([input_data.image])
                image = images[0]

                # Format prompt using MLX's chat template
                with _suppressed_processor_kwargs_warning():
                    formatted_prompt = self.apply_chat_template(
                        self.processor, self.config, input_data.prompt, num_images=1
                    )

                # Prefill the reply: the model continues from the prefix.
                response_prefix = input_data.response_prefix or ""
                formatted_prompt += response_prefix

                retry_penalty = input_data.extra_generation_config.get(
                    "retry_repetition_penalty"
                )
                stoppers = extract_generation_stoppers(
                    input_data.extra_generation_config
                )
                if retry_penalty:
                    stoppers.append(EmptyPictureRunStopper())

                start_time = time.time()
                _log.debug("Starting MLX generation...")
                # mlx-vlm forwards these to the processor, for example
                # fine_route for Granite Docling v2.
                processor_kwargs = dict(
                    input_data.extra_generation_config.get("extra_processor_kwargs", {})
                )
                if processor_kwargs.get("fine_route") == "auto":
                    del processor_kwargs["fine_route"]
                    processor_kwargs["fine_route"] = self._predict_fine_route(
                        image, formatted_prompt, processor_kwargs
                    )
                fine_route = processor_kwargs.get("fine_route")
                output_text, num_tokens, stop_reason = self._generate(
                    input_data, formatted_prompt, image, stoppers, processor_kwargs
                )

                # A looping generation (e.g. runs of empty pictures) is retried
                # once with a repetition penalty, which a plain run does not need.
                if retry_penalty and self._looped(stoppers, output_text, stop_reason):
                    _log.warning(
                        "MLX generation looped after %s tokens, retrying with "
                        "repetition_penalty=%s",
                        num_tokens,
                        retry_penalty,
                    )
                    valid_end_stoppers = [s for s in stoppers if s.is_valid_end()]
                    output_text, retry_tokens, stop_reason = self._generate(
                        input_data,
                        formatted_prompt,
                        image,
                        valid_end_stoppers,
                        processor_kwargs,
                        retry_penalty,
                    )
                    num_tokens += retry_tokens

                generation_time = time.time() - start_time

                _log.info(
                    "MLX generated %s tokens in %.2f sec. (%.2f tok/s, "
                    "stop_reason: %s)",
                    num_tokens,
                    generation_time,
                    num_tokens / generation_time if generation_time > 0 else 0.0,
                    stop_reason,
                )

                # Create output
                outputs.append(
                    VlmEngineOutput(
                        text=output_text,
                        stop_reason=stop_reason,
                        metadata={
                            "generation_time": generation_time,
                            "num_tokens": num_tokens,
                            "model": self.model_config.repo_id
                            if self.model_config
                            else "unknown",
                            **(
                                {"fine_route": bool(fine_route)}
                                if fine_route is not None
                                else {}
                            ),
                        },
                    )
                )

            _log.debug("MLX model: Released global lock")

        return outputs

    def _looped(
        self, stoppers: List[GenerationStopper], output_text: str, stop_reason: str
    ) -> bool:
        """Check whether a generation looped and needs a retry.

        A generation looped when a stopper cut it, or when a stopper that cuts
        the output matches the finished text. A stopper that marks the valid end
        of the output does not detect a loop.

        Args:
            stoppers: The stoppers that ran during the generation.
            output_text: The finished output of the generation.
            stop_reason: The stop reason of the generation.

        Returns:
            True if the generation looped, False otherwise.
        """
        if stop_reason == VlmStopReason.STOP_SEQUENCE.value:
            return True
        # The streaming detokenizer can hold text back until generation ends, so a
        # stopper may only see the loop in the finished output.
        for stopper in stoppers:
            if stopper.is_valid_end():
                continue
            try:
                if stopper.should_stop(output_text):
                    return True
            except Exception as e:
                _log.warning(f"Error in GenerationStopper.should_stop: {e}")
        return False

    def _generate(
        self,
        input_data: VlmEngineInput,
        formatted_prompt: str,
        image: Image,
        custom_stoppers: List[GenerationStopper],
        processor_kwargs: dict[str, Any],
        repetition_penalty: float | None = None,
    ) -> tuple[str, int, str]:
        """Stream one generation with stop string and stopper support.

        Args:
            input_data: The engine input with the generation settings.
            formatted_prompt: The prompt after the chat template.
            image: The preprocessed page image.
            custom_stoppers: The stoppers checked after each token.
            processor_kwargs: The resolved processor settings for the page.
            repetition_penalty: A penalty that replaces the engine-level
                `repetition_penalty` for this generation only.

        Returns:
            The output text, the number of generated tokens, and the stop reason.
        """
        generation_kwargs: dict[str, Any] = {
            "max_tokens": input_data.max_new_tokens,
            "verbose": False,
            "temperature": input_data.temperature,
        }
        generation_kwargs.update(processor_kwargs)
        for key in ("repetition_penalty", "repetition_context_size"):
            if key in input_data.extra_generation_config:
                generation_kwargs[key] = input_data.extra_generation_config[key]
        generation_kwargs.update(
            self.options.model_dump(
                include={"repetition_penalty", "repetition_context_size"},
                exclude_none=True,
            )
        )
        if repetition_penalty is not None:
            generation_kwargs["repetition_penalty"] = repetition_penalty
        # Speculative decoding skips the logits processors, so a
        # repetition penalty turns it off.
        if (
            self.draft_model is not None
            and "repetition_penalty" not in generation_kwargs
        ):
            generation_kwargs["draft_model"] = self.draft_model
            generation_kwargs["draft_kind"] = self.draft_kind

        output_text = input_data.response_prefix or ""
        num_tokens = 0
        stop_reason = "unspecified"

        # Use stream_generate for proper stop string handling
        for token in self.stream_generate(
            self.vlm_model,
            self.processor,
            formatted_prompt,
            [image],  # MLX stream_generate expects list of images
            **generation_kwargs,
        ):
            output_text += token.text
            num_tokens += 1

            # Check for configured stop strings
            if input_data.stop_strings:
                if any(stop_str in output_text for stop_str in input_data.stop_strings):
                    _log.debug("Stopping generation due to stop string match")
                    stop_reason = "stop_string"
                    break

            # Check for custom stopping criteria
            if custom_stoppers:
                for stopper in custom_stoppers:
                    # Determine the text window to check based on lookback_tokens
                    lookback_tokens = stopper.lookback_tokens()
                    text_to_check = (
                        output_text[-lookback_tokens:]
                        if len(output_text) > lookback_tokens
                        else output_text
                    )

                    try:
                        if stopper.should_stop(text_to_check):
                            _log.info(
                                f"Stopping generation due to GenerationStopper: {type(stopper).__name__}"
                            )
                            stop_reason = generation_stopper_stop_reason(stopper).value
                            break
                    except Exception as e:
                        _log.warning(f"Error in GenerationStopper.should_stop: {e}")
                        continue
                else:
                    # for-else: only executed if inner loop didn't break
                    continue
                # Break outer loop if any stopper triggered
                break

        return output_text, num_tokens, stop_reason

    def _predict_fine_route(
        self, image: Any, formatted_prompt: str, processor_kwargs: dict[str, Any]
    ) -> bool:
        """Ask the model's density router whether a page needs the fine path.

        Args:
            image: The page image
            formatted_prompt: The prompt with its image placeholder
            processor_kwargs: Processor settings of the page, without fine_route

        Returns:
            True for the fine connector path; False when the model has no router
        """
        if self.density_router_model is None:
            return False

        import mlx.core as mx
        import numpy as np

        # The same processor call as for generation, on the default path.
        inputs = self.processor(
            images=[image], text=formatted_prompt, **processor_kwargs
        )
        needs_fine = self.density_router_model.predict_fine_route(
            mx.array(np.asarray(inputs["pixel_values"])),
            mx.array(np.asarray(inputs["pixel_attention_mask"])),
        )
        return bool(np.asarray(needs_fine).reshape(-1)[0])

    def cleanup(self) -> None:
        """Clean up model resources."""
        self.density_router_model = None
        self.draft_model = None
        if self.vlm_model is not None:
            del self.vlm_model
            self.vlm_model = None
        if self.processor is not None:
            del self.processor
            self.processor = None

        _log.info("MLX runtime cleaned up")
