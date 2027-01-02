# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Code and formula extraction stage using the new VLM runtime system.

This module provides a runtime-agnostic code and formula extraction stage that can use
any VLM runtime (Transformers, MLX, API, etc.) through the unified runtime interface.
"""

import logging
import re
from collections.abc import Iterable
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
from docling_core.types.doc import (
    CodeItem,
    DocItemLabel,
    DoclingDocument,
    NodeItem,
    TextItem,
)
from docling_core.types.doc.labels import CodeLanguageLabel
from PIL import Image

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import (
    ItemAndImageEnrichmentElement,
    VlmStopReason,
)
from docling.datamodel.pipeline_options import CodeFormulaVlmOptions
from docling.datamodel.progress import EnrichmentStep
from docling.models.base_model import BaseItemAndImageEnrichmentModel
from docling.models.inference_engines.vlm import (
    BaseVlmEngine,
    VlmEngineInput,
    VlmEngineType,
    create_vlm_engine,
)
from docling.models.utils.generation_utils import TailRepetitionStopper
from docling.utils.stop_reason import normalize_stop_reason

_log = logging.getLogger(__name__)


class CodeFormulaVlmModel(BaseItemAndImageEnrichmentModel):
    """Code and formula extraction stage using the new runtime system.

    This stage uses the unified VLM runtime interface to extract code and formulas
    from document elements. It supports all runtime types (Transformers, MLX,
    API, etc.) through the runtime factory.

    The stage:
    1. Filters code and formula elements
    2. Uses the runtime to extract text content
    3. Post-processes outputs (language detection for code, cleanup)
    4. Updates element text and metadata

    Example:
        ```python
        from docling.datamodel.pipeline_options import CodeFormulaVlmOptions

        # Use preset with default runtime
        options = CodeFormulaVlmOptions.from_preset("codeformulav2")

        # Create stage
        stage = CodeFormulaVlmModel(
            enabled=True,
            artifacts_path=None,
            options=options,
            accelerator_options=AcceleratorOptions(),
        )
        ```
    """

    progress_step = EnrichmentStep.CODE_FORMULA

    elements_batch_size = 5
    images_scale = 1.67  # = 120 dpi, aligned with training data resolution
    expansion_factor = 0.18

    def __init__(
        self,
        enabled: bool,
        enable_remote_services: bool,
        artifacts_path: Optional[Union[Path, str]],
        options: CodeFormulaVlmOptions,
        accelerator_options: AcceleratorOptions,
    ):
        """Initialize the code/formula extraction stage.

        Args:
            enabled: Whether this stage is enabled
            artifacts_path: Path to model artifacts (optional)
            options: Configuration options including model spec and runtime options
            accelerator_options: Hardware acceleration options
        """
        self.enabled = enabled
        self.options = options
        self.engine: Optional[BaseVlmEngine] = None
        self.expansion_factor = options.expansion_factor
        self._repetition_stopper: Optional[TailRepetitionStopper] = (
            TailRepetitionStopper() if options.stop_on_repetition else None
        )

        if self.enabled:
            # New runtime system path
            engine_type = self.options.engine_options.engine_type

            # Get model configuration for this engine
            self.repo_id = self.options.model_spec.get_repo_id(engine_type)
            self.revision = self.options.model_spec.get_revision(engine_type)

            _log.info(
                f"Initializing CodeFormulaVlmModel with runtime system: "
                f"model={self.repo_id}, "
                f"engine={engine_type.value}"
            )

            # Create engine using factory
            self.engine = create_vlm_engine(
                options=self.options.engine_options,
                model_spec=self.options.model_spec,
                accelerator_options=accelerator_options,
                artifacts_path=artifacts_path,
                enable_remote_services=enable_remote_services,
            )

            _log.info("CodeFormulaVlmModel initialized successfully")

    def is_processable(self, doc: DoclingDocument, element: NodeItem) -> bool:
        """Determine if an element can be processed by this stage.

        Args:
            doc: The document being processed
            element: The element to check

        Returns:
            True if the element is a code block or formula that should be processed
        """
        return self.enabled and (
            (isinstance(element, CodeItem) and self.options.extract_code)
            or (
                isinstance(element, TextItem)
                and element.label == DocItemLabel.FORMULA
                and self.options.extract_formulas
            )
        )

    def _get_prompt(self, label: str) -> str:
        """Construct the prompt for the model based on the element type.

        Args:
            label: The type of input, either 'code' or 'formula'

        Returns:
            The prompt string

        Raises:
            NotImplementedError: If the label is not 'code' or 'formula'
        """
        if label == "code":
            return "<code>"
        elif label == "formula":
            return "<formula>"
        else:
            raise NotImplementedError("Label must be either code or formula")

    def _extract_code_language(self, input_string: str) -> Tuple[str, Optional[str]]:
        """Extract programming language from the beginning of a string.

        Checks if the input string starts with a pattern of the form
        ``<_some_language_>``. If it does, extracts the language string.

        Args:
            input_string: The input string, which may start with ``<_language_>``

        Returns:
            Tuple of (remainder, language) where:
            - remainder is the string after the language tag (or original if no match)
            - language is the extracted language if found, otherwise None
        """
        pattern = r"^<_([^_>]+)_>\s*(.*)"
        match = re.match(pattern, input_string, flags=re.DOTALL)
        if match:
            language = str(match.group(1))
            remainder = str(match.group(2))
            return remainder, language
        else:
            return input_string, None

    def _get_code_language_enum(self, value: Optional[str]) -> CodeLanguageLabel:
        """Convert a string to a CodeLanguageLabel enum member.

        Args:
            value: The string representation of the code language or None

        Returns:
            The corresponding enum member if valid, otherwise CodeLanguageLabel.UNKNOWN
        """
        if not isinstance(value, str):
            return CodeLanguageLabel.UNKNOWN

        try:
            return CodeLanguageLabel(value)
        except ValueError:
            return CodeLanguageLabel.UNKNOWN

    def _post_process(self, texts: list[str]) -> list[str]:
        """Post-process model outputs by removing unwanted tokens.

        Args:
            texts: List of strings to be post-processed

        Returns:
            List of cleaned strings with specified substrings removed
        """
        to_remove = ["</code>", "</formula>", "<loc_0><loc_0><loc_500><loc_500>"]

        def clean_text(text: str) -> str:
            # Handle both <end_of_utterance> and <end_of_utterance (without closing >)
            # The tokenizer may decode it differently depending on skip_special_tokens setting
            idx = text.find("<end_of_utterance>")
            if idx == -1:
                idx = text.find("<end_of_utterance")
            if idx != -1:
                text = text[:idx]

            for token in to_remove:
                if token in text:
                    text = text.replace(token, "")
            return text.lstrip()

        return [clean_text(t) for t in texts]

    def __call__(
        self,
        doc: DoclingDocument,
        element_batch: Iterable[ItemAndImageEnrichmentElement],
    ) -> Iterable[NodeItem]:
        """Process a batch of code/formula elements.

        Args:
            doc: The document being processed
            element_batch: Batch of elements to process

        Yields:
            Enriched elements with extracted text
        """
        if not self.enabled:
            for element in element_batch:
                yield element.item
            return

        if self.engine is None:
            raise RuntimeError("Engine not initialized")

        labels: List[str] = []
        images: List[Union[Image.Image, np.ndarray]] = []
        elements: List[Union[CodeItem, TextItem]] = []

        for el in element_batch:
            assert isinstance(el.item, CodeItem | TextItem)
            elements.append(el.item)
            labels.append(el.item.label)
            images.append(el.image)

        extra_generation_config: dict = {
            "skip_special_tokens": False,  # Keep special tokens for post-processing
        }
        # API engines switch to streaming when given a stopper, so they only get
        # the repeated tail removed from their output below.
        if self._repetition_stopper is not None and not VlmEngineType.is_api_variant(
            self.options.engine_options.engine_type
        ):
            extra_generation_config["custom_stopping_criteria"] = [
                self._repetition_stopper
            ]

        # Process batch through engine
        try:
            # Prepare batch of engine inputs
            engine_inputs = [
                VlmEngineInput(
                    image=image
                    if isinstance(image, Image.Image)
                    else Image.fromarray(image),
                    prompt=self._get_prompt(label),
                    temperature=0.0,
                    max_new_tokens=2048,
                    extra_generation_config=extra_generation_config,
                )
                for image, label in zip(images, labels)
            ]

            # Run batch inference
            batch_outputs = self.engine.predict_batch(engine_inputs)
            outputs = [output.text for output in batch_outputs]

        except Exception as e:
            _log.error(f"Error processing code/formula batch: {e}")
            # Keep the text the backend already extracted instead of erasing it.
            yield from elements
            return

        # Post-process outputs
        outputs = self._post_process(outputs)
        if self._repetition_stopper is not None:
            outputs = [self._repetition_stopper.strip(text) for text in outputs]

        if len(outputs) != len(elements):
            _log.warning(
                "Code/formula output count (%d) does not match input count (%d); "
                "keeping extracted text for unmatched items.",
                len(outputs),
                len(elements),
            )

        # Update elements with extracted text, preserving existing text on failure.
        for idx, item in enumerate(elements):
            if idx >= len(batch_outputs):
                yield item
                continue

            engine_output = batch_outputs[idx]
            if (
                normalize_stop_reason(engine_output.stop_reason)
                == VlmStopReason.INFERENCE_ERROR
            ):
                error_detail = (engine_output.metadata or {}).get("error")
                _log.warning(
                    "Code/formula inference failed for element; keeping extracted text%s.",
                    f": {error_detail}" if error_detail else "",
                )
                yield item
                continue

            output_text = outputs[idx]
            if isinstance(item, CodeItem):
                output_text, code_language = self._extract_code_language(output_text)
                item.code_language = self._get_code_language_enum(code_language)
            item.text = output_text

            yield item

    def __del__(self):
        """Cleanup engine resources."""
        if self.engine is not None:
            try:
                self.engine.cleanup()
            except Exception as e:
                # _log may be None during interpreter shutdown
                if _log is not None:
                    _log.warning(f"Error cleaning up engine: {e}")
