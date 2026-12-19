# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Model specifications and presets for stage models.

This module defines:
1. VlmModelSpec - Model configuration with engine-specific overrides
2. StageModelPreset - Preset combining model, engine, and stage config
3. StagePresetMixin - Mixin for stage options to manage presets
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Set

from pydantic import BaseModel, Field

from docling.datamodel.pipeline_options_vlm_model import (
    ResponseFormat,
    TransformersModelType,
    TransformersPromptStyle,
)
from docling.datamodel.vlm_engine_options import BaseVlmEngineOptions
from docling.datamodel.vlm_prompts import (
    CHANDRA_OCR_LAYOUT_PROMPT,
    DOCLANG_PAGE_PROMPT,
    DOCLING_BASE_PAGE_PROMPT,
    DOTS_LAYOUT_PROMPT,
    SURYA_OCR_PROMPT,
    UNLIMITED_OCR2_PROMPT,
    UNLIMITED_OCR_GROUNDING_PROMPT,
)
from docling.models.inference_engines.image_classification.base import (
    ImageClassificationEngineType,
)
from docling.models.inference_engines.object_detection.base import (
    ObjectDetectionEngineType,
)
from docling.models.inference_engines.vlm.base import VlmEngineType

if TYPE_CHECKING:
    from docling.datamodel.image_classification_engine_options import (
        BaseImageClassificationEngineOptions,
    )
    from docling.datamodel.object_detection_engine_options import (
        BaseObjectDetectionEngineOptions,
    )

_log = logging.getLogger(__name__)


# =============================================================================
# ENGINE-SPECIFIC MODEL CONFIGURATION
# =============================================================================


class EngineModelConfig(BaseModel):
    """Engine-specific model configuration.

    Allows overriding model settings for specific engines.
    For example, MLX might use a different repo_id than Transformers.
    """

    repo_id: str | None = Field(
        default=None, description="Override model repository ID for this engine"
    )

    revision: str | None = Field(
        default=None, description="Override model revision for this engine"
    )

    torch_dtype: str | None = Field(
        default=None,
        description="Override torch dtype for this engine (e.g., 'bfloat16')",
    )

    min_engine_version: str | None = Field(
        default=None,
        description=(
            "Minimum version of the engine's backing library required to run this "
            "model (e.g. '0.6.17' for mlx-vlm). Auto-inline skips the engine when "
            "the installed version is older."
        ),
    )

    extra_config: Dict[str, Any] = Field(
        default_factory=dict, description="Additional engine-specific configuration"
    )

    def merge_with(
        self, base_repo_id: str, base_revision: str = "main"
    ) -> EngineModelConfig:
        """Merge with base configuration.

        Args:
            base_repo_id: Base repository ID
            base_revision: Base revision

        Returns:
            Merged configuration with overrides applied
        """
        return EngineModelConfig(
            repo_id=self.repo_id or base_repo_id,
            revision=self.revision or base_revision,
            torch_dtype=self.torch_dtype,
            min_engine_version=self.min_engine_version,
            extra_config=self.extra_config,
        )


class ApiModelConfig(BaseModel):
    """API-specific model configuration.

    For API engines, configuration is simpler - just params to send.
    """

    params: Dict[str, Any] = Field(
        default_factory=dict,
        description="API parameters (model name, max_tokens, etc.)",
    )

    timeout: float | None = Field(
        default=None,
        description=(
            "Request timeout in seconds for this model. Applies when the user "
            "does not set ApiVlmEngineOptions.timeout."
        ),
    )

    concurrency: int | None = Field(
        default=None,
        description=(
            "Number of concurrent requests for this model. Applies when the user "
            "does not set ApiVlmEngineOptions.concurrency."
        ),
    )

    def merge_with(self, base_params: Dict[str, Any]) -> ApiModelConfig:
        """Merge with base parameters.

        Args:
            base_params: Base API parameters

        Returns:
            Merged configuration with overrides applied
        """
        merged_params = {**base_params, **self.params}
        return ApiModelConfig(
            params=merged_params, timeout=self.timeout, concurrency=self.concurrency
        )


# =============================================================================
# VLM MODEL SPECIFICATION
# =============================================================================


class VlmModelSpec(BaseModel):
    """Specification for a VLM model.

    This defines the model configuration that is independent of the engine.
    It includes:
    - Default model repository ID
    - Prompt template
    - Response format
    - Engine-specific overrides
    """

    name: str = Field(description="Human-readable model name")

    default_repo_id: str = Field(description="Default HuggingFace repository ID")

    revision: str = Field(default="main", description="Default model revision")

    prompt: str = Field(description="Prompt template for this model")

    response_format: ResponseFormat = Field(
        description="Expected response format from the model"
    )

    supported_engines: Set[VlmEngineType] | None = Field(
        default=None, description="Set of supported engines (None = all supported)"
    )

    engine_overrides: Dict[VlmEngineType, EngineModelConfig] = Field(
        default_factory=dict, description="Engine-specific configuration overrides"
    )

    api_overrides: Dict[VlmEngineType, ApiModelConfig] = Field(
        default_factory=dict, description="API-specific configuration overrides"
    )

    trust_remote_code: bool = Field(
        default=False, description="Whether to trust remote code for this model"
    )

    stop_strings: List[str] = Field(
        default_factory=list, description="Stop strings for generation"
    )

    temperature: float = Field(
        default=0.0, description="Sampling temperature for generation"
    )

    max_new_tokens: int = Field(
        default=4096, description="Maximum number of new tokens to generate"
    )

    extra_generation_config: Dict[str, Any] = Field(
        default_factory=dict, description="Additional generation configuration"
    )

    _RUNTIME_INPUT_OVERRIDE_KEYS: ClassVar[Set[str]] = {
        "transformers_prompt_style",
        "extra_processor_kwargs",
        "custom_stopping_criteria",
    }

    def get_repo_id(self, engine_type: VlmEngineType) -> str:
        """Get the repository ID for a specific engine.

        Args:
            engine_type: The engine type

        Returns:
            Repository ID (with engine override if applicable)
        """
        if engine_type in self.engine_overrides:
            override = self.engine_overrides[engine_type]
            return override.repo_id or self.default_repo_id
        return self.default_repo_id

    def get_revision(self, engine_type: VlmEngineType) -> str:
        """Get the model revision for a specific engine.

        Args:
            engine_type: The engine type

        Returns:
            Model revision (with engine override if applicable)
        """
        if engine_type in self.engine_overrides:
            override = self.engine_overrides[engine_type]
            return override.revision or self.revision
        return self.revision

    def get_api_params(self, engine_type: VlmEngineType) -> Dict[str, Any]:
        """Get API parameters for a specific engine.

        Args:
            engine_type: The engine type

        Returns:
            API parameters (with engine override if applicable)
        """
        base_params = {"model": self.default_repo_id}

        if engine_type in self.api_overrides:
            override = self.api_overrides[engine_type]
            return override.merge_with(base_params).params

        return base_params

    def get_api_config(self, engine_type: VlmEngineType) -> ApiModelConfig:
        """Get the API configuration (params, timeout, concurrency) for an engine.

        Args:
            engine_type: The engine type

        Returns:
            API configuration with the params of get_api_params
        """
        override = self.api_overrides.get(engine_type, ApiModelConfig())
        return override.merge_with({"model": self.default_repo_id})

    def is_engine_supported(self, engine_type: VlmEngineType) -> bool:
        """Check if an engine is supported by this model.

        Args:
            engine_type: The engine type to check

        Returns:
            True if supported, False otherwise
        """
        if self.supported_engines is None:
            return True
        return engine_type in self.supported_engines

    def get_engine_config(self, engine_type: VlmEngineType) -> EngineModelConfig:
        """Get EngineModelConfig for a specific engine type.

        This is the single source of truth for generating engine-specific
        configuration from the model spec.

        Args:
            engine_type: The engine type to get config for

        Returns:
            EngineModelConfig with repo_id, revision, and engine-specific extra_config
        """
        # Get repo_id and revision (with engine-specific overrides if present)
        repo_id = self.get_repo_id(engine_type)
        revision = self.get_revision(engine_type)

        # Get engine-specific extra_config, torch_dtype and version requirement
        extra_config = {}
        torch_dtype = None
        min_engine_version = None
        if engine_type in self.engine_overrides:
            override = self.engine_overrides[engine_type]
            extra_config = override.extra_config.copy()
            torch_dtype = override.torch_dtype
            min_engine_version = override.min_engine_version

        return EngineModelConfig(
            repo_id=repo_id,
            revision=revision,
            torch_dtype=torch_dtype,
            min_engine_version=min_engine_version,
            extra_config=extra_config,
        )

    def get_runtime_input_extra_config(
        self, engine_type: VlmEngineType
    ) -> Dict[str, Any]:
        """Build runtime input config for a specific engine.

        This returns only the subset of model/engine configuration that should
        flow into ``VlmEngineInput.extra_generation_config``. Load-time engine
        options such as ``torch_dtype`` or ``transformers_model_type`` remain in
        ``EngineModelConfig.extra_config`` and are intentionally excluded.
        """

        runtime_config: Dict[str, Any] = deepcopy(self.extra_generation_config)

        if engine_type not in self.engine_overrides:
            return runtime_config

        override_config = self.engine_overrides[engine_type].extra_config
        nested_generation_config = override_config.get("extra_generation_config")

        if isinstance(nested_generation_config, dict):
            runtime_config.update(deepcopy(nested_generation_config))

        for key in self._RUNTIME_INPUT_OVERRIDE_KEYS:
            if key in override_config:
                runtime_config[key] = deepcopy(override_config[key])

        return runtime_config

    def has_explicit_engine_export(self, engine_type: VlmEngineType) -> bool:
        """Check if this model has an explicit export for the given engine.

        An explicit export means either:
        1. The engine has an entry in engine_overrides, OR
        2. The engine is explicitly listed in supported_engines (not None)

        This is used by auto_inline to determine if it should attempt to use
        a specific engine. For example, MLX should only be used if the model
        explicitly declares MLX support, either via engine_overrides or
        supported_engines.

        Args:
            engine_type: The engine type to check

        Returns:
            True if there's an explicit export, False otherwise

        Examples:
            >>> # Model with MLX export (different repo_id)
            >>> spec = VlmModelSpec(
            ...     name="Test",
            ...     default_repo_id="org/model",
            ...     engine_overrides={
            ...         VlmEngineType.MLX: EngineModelConfig(repo_id="org/model-mlx")
            ...     }
            ... )
            >>> spec.has_explicit_engine_export(VlmEngineType.MLX)
            True

            >>> # Model with same-repo MLX support (native handler, no separate weights)
            >>> spec = VlmModelSpec(
            ...     name="Test",
            ...     default_repo_id="org/model",
            ...     engine_overrides={VlmEngineType.MLX: EngineModelConfig()}
            ... )
            >>> spec.has_explicit_engine_export(VlmEngineType.MLX)
            True

            >>> # Model without MLX export
            >>> spec = VlmModelSpec(name="Test", default_repo_id="org/model")
            >>> spec.has_explicit_engine_export(VlmEngineType.MLX)
            False

            >>> # Model with explicit supported_engines
            >>> spec = VlmModelSpec(
            ...     name="Test",
            ...     default_repo_id="org/model",
            ...     supported_engines={VlmEngineType.MLX}
            ... )
            >>> spec.has_explicit_engine_export(VlmEngineType.MLX)
            True
        """
        # If supported_engines is explicitly set and includes this engine
        if self.supported_engines is not None:
            return engine_type in self.supported_engines

        return engine_type in self.engine_overrides


# =============================================================================
# OBJECT DETECTION MODEL SPECIFICATION
# =============================================================================


class ObjectDetectionModelSpec(BaseModel):
    """Specification for an object detection model.

    Simpler than VlmModelSpec - no prompts, no preprocessing params.
    Preprocessing comes from HuggingFace preprocessor configs.
    Model files are assumed to be at the root of the HuggingFace repo.
    """

    name: str = Field(description="Human-readable model name")

    repo_id: str = Field(description="Default HuggingFace repository ID")

    revision: str = Field(default="main", description="Default model revision")

    engine_overrides: Dict[ObjectDetectionEngineType, EngineModelConfig] = Field(
        default_factory=dict,
        description="Engine-specific configuration overrides",
    )

    def get_engine_config(
        self, engine_type: ObjectDetectionEngineType
    ) -> EngineModelConfig:
        """Get EngineModelConfig for a specific object-detection engine.

        Args:
            engine_type: The engine type being requested

        Returns:
            EngineModelConfig populated with repo/revision and engine overrides
        """
        override = self.engine_overrides.get(engine_type)
        if override is not None:
            return override.merge_with(self.repo_id, self.revision)
        return EngineModelConfig(repo_id=self.repo_id, revision=self.revision)

    def get_repo_id(self, engine_type: ObjectDetectionEngineType) -> str:
        """Get repository ID for specific engine.

        Args:
            engine_type: The engine type

        Returns:
            Repository ID (with engine override if applicable)
        """
        override = self.engine_overrides.get(engine_type)
        if override and override.repo_id:
            return override.repo_id
        return self.repo_id

    def get_revision(self, engine_type: ObjectDetectionEngineType) -> str:
        """Get revision for specific engine.

        Args:
            engine_type: The engine type

        Returns:
            Model revision (with engine override if applicable)
        """
        override = self.engine_overrides.get(engine_type)
        if override and override.revision:
            return override.revision
        return self.revision


# =============================================================================
# IMAGE CLASSIFICATION MODEL SPECIFICATION
# =============================================================================


class ImageClassificationModelSpec(BaseModel):
    """Specification for an image-classification model."""

    name: str = Field(description="Human-readable model name")

    repo_id: str = Field(description="Default HuggingFace repository ID")

    revision: str = Field(default="main", description="Default model revision")

    engine_overrides: Dict[ImageClassificationEngineType, EngineModelConfig] = Field(
        default_factory=dict,
        description="Engine-specific configuration overrides",
    )

    def get_engine_config(
        self, engine_type: ImageClassificationEngineType
    ) -> EngineModelConfig:
        """Get EngineModelConfig for a specific image-classification engine."""
        override = self.engine_overrides.get(engine_type)
        if override is not None:
            return override.merge_with(self.repo_id, self.revision)
        return EngineModelConfig(repo_id=self.repo_id, revision=self.revision)

    def get_repo_id(self, engine_type: ImageClassificationEngineType) -> str:
        """Get repository ID for specific engine."""
        override = self.engine_overrides.get(engine_type)
        if override and override.repo_id:
            return override.repo_id
        return self.repo_id

    def get_revision(self, engine_type: ImageClassificationEngineType) -> str:
        """Get revision for specific engine."""
        override = self.engine_overrides.get(engine_type)
        if override and override.revision:
            return override.revision
        return self.revision


# =============================================================================
# STAGE PRESET SYSTEM
# =============================================================================


class StageModelPreset(BaseModel):
    """A preset configuration combining stage, model, and prompt.

    Presets provide convenient named configurations that users can
    reference by ID instead of manually configuring everything.
    """

    preset_id: str = Field(
        description="Simple preset identifier (e.g., 'smolvlm', 'granite')"
    )

    name: str = Field(description="Human-readable preset name")

    description: str = Field(description="Description of what this preset does")

    model_spec: VlmModelSpec = Field(description="Model specification for this preset")

    scale: float = Field(default=2.0, description="Image scaling factor")

    max_size: int | None = Field(default=None, description="Maximum image dimension")

    default_engine_type: VlmEngineType = Field(
        default=VlmEngineType.AUTO_INLINE,
        description="Default engine to use with this preset",
    )

    stage_options: Dict[str, Any] = Field(
        default_factory=dict, description="Additional stage-specific options"
    )

    @property
    def supported_engines(self) -> Set[VlmEngineType]:
        """Get supported engines from model spec."""
        if self.model_spec.supported_engines is None:
            return set(VlmEngineType)
        return self.model_spec.supported_engines


class StagePresetMixin:
    """Mixin for stage options classes that support presets.

    Each stage options class that uses this mixin manages its own presets.
    This is more decentralized than a global registry.

    Usage:
        class MyStageOptions(StagePresetMixin, BaseModel):
            ...

        # Register presets
        MyStageOptions.register_preset(preset1)
        MyStageOptions.register_preset(preset2)

        # Use presets
        options = MyStageOptions.from_preset("preset1")
    """

    # Class variable to store presets for this specific stage
    # Note: Each subclass gets its own _presets dict via __init_subclass__
    _presets: ClassVar[Dict[str, StageModelPreset]]

    def __init_subclass__(cls, **kwargs):
        """Initialize each subclass with its own preset registry.

        This ensures that each stage options class has an isolated preset
        registry, preventing namespace collisions across different stages.
        """
        super().__init_subclass__(**kwargs)
        # Each subclass gets its own _presets dictionary
        cls._presets = {}

    @classmethod
    def register_preset(cls, preset: StageModelPreset) -> None:
        """Register a preset for this stage options class.

        Args:
            preset: The preset to register

        Note:
            If preset ID already registered, it will be silently skipped.
            This allows for idempotent registration at module import time.
        """
        if preset.preset_id not in cls._presets:
            cls._presets[preset.preset_id] = preset
        else:
            _log.error(
                f"Preset '{preset.preset_id}' already registered for {cls.__name__}"
            )

    @classmethod
    def get_preset(cls, preset_id: str) -> StageModelPreset:
        """Get a specific preset.

        Args:
            preset_id: The preset identifier

        Returns:
            The requested preset

        Raises:
            KeyError: If preset not found
        """
        if preset_id not in cls._presets:
            raise KeyError(
                f"Preset '{preset_id}' not found for {cls.__name__}. "
                f"Available presets: {list(cls._presets.keys())}"
            )
        return cls._presets[preset_id]

    @classmethod
    def list_presets(cls) -> List[StageModelPreset]:
        """List all presets for this stage.

        Returns:
            List of presets
        """
        return list(cls._presets.values())

    @classmethod
    def list_preset_ids(cls) -> List[str]:
        """List all preset IDs for this stage.

        Returns:
            List of preset IDs
        """
        return list(cls._presets.keys())

    @classmethod
    def get_preset_info(cls) -> List[Dict[str, str]]:
        """Get summary info for all presets (useful for CLI).

        Returns:
            List of dicts with preset_id, name, description, model
        """
        return [
            {
                "preset_id": p.preset_id,
                "name": p.name,
                "description": p.description,
                "model": p.model_spec.name,
                "default_engine": p.default_engine_type.value,
            }
            for p in cls._presets.values()
        ]

    @classmethod
    def from_preset(
        cls,
        preset_id: str,
        engine_options: BaseVlmEngineOptions | None = None,
        **overrides,
    ):
        """Create options from a registered preset.

        Args:
            preset_id: The preset identifier
            engine_options: Optional engine override
            **overrides: Additional option overrides

        Returns:
            Instance of the stage options class
        """
        from docling.datamodel.vlm_engine_options import (
            ApiVlmEngineOptions,
            AutoInlineVlmEngineOptions,
            MlxVlmEngineOptions,
            TransformersVlmEngineOptions,
            VllmVlmEngineOptions,
        )

        preset = cls.get_preset(preset_id)

        # Create engine options if not provided
        trust_remote = preset.model_spec.trust_remote_code
        if engine_options is None:
            if preset.default_engine_type == VlmEngineType.AUTO_INLINE:
                engine_options = AutoInlineVlmEngineOptions()
            elif VlmEngineType.is_api_variant(preset.default_engine_type):
                engine_options = ApiVlmEngineOptions(
                    engine_type=preset.default_engine_type
                )
            elif preset.default_engine_type == VlmEngineType.TRANSFORMERS:
                engine_options = TransformersVlmEngineOptions(
                    trust_remote_code=trust_remote,
                )
            elif preset.default_engine_type == VlmEngineType.MLX:
                engine_options = MlxVlmEngineOptions(
                    trust_remote_code=trust_remote,
                )
            elif preset.default_engine_type == VlmEngineType.VLLM:
                engine_options = VllmVlmEngineOptions(
                    trust_remote_code=trust_remote,
                )
            else:
                engine_options = AutoInlineVlmEngineOptions()

        # Build a merged dict of preset values + caller overrides, then construct
        # a single validated instance so that model_validators (e.g. "at least one
        # output") run against the final merged state rather than the pre-override
        # state.
        preset_data: dict = dict(
            # A copy: changes to the options must not reach the registered preset.
            model_spec=preset.model_spec.model_copy(deep=True),
            engine_options=engine_options,
            scale=preset.scale,
            max_size=preset.max_size,
            **preset.stage_options,
        )
        preset_data.update(overrides)

        # Type ignore because cls is the concrete options class, not the mixin
        instance = cls(**preset_data)  # type: ignore[call-arg]

        return instance


class ObjectDetectionStagePreset(BaseModel):
    """Preset definition for object detection-powered stages."""

    preset_id: str = Field(description="Preset identifier")
    name: str = Field(description="Human-readable preset name")
    description: str = Field(description="Description of this preset")
    model_spec: ObjectDetectionModelSpec = Field(
        description="Object detection model specification"
    )
    default_engine_type: ObjectDetectionEngineType = Field(
        default=ObjectDetectionEngineType.ONNXRUNTIME,
        description="Default inference engine to use",
    )
    stage_options: Dict[str, Any] = Field(
        default_factory=dict, description="Additional stage-specific defaults"
    )


class ObjectDetectionStagePresetMixin:
    """Mixin to enable preset loading for object detection stages."""

    _presets: ClassVar[Dict[str, ObjectDetectionStagePreset]]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._presets = {}

    @classmethod
    def register_preset(cls, preset: ObjectDetectionStagePreset) -> None:
        if preset.preset_id not in cls._presets:
            cls._presets[preset.preset_id] = preset
        else:
            _log.error(
                f"Preset '{preset.preset_id}' already registered for {cls.__name__}"
            )

    @classmethod
    def get_preset(cls, preset_id: str) -> ObjectDetectionStagePreset:
        if preset_id not in cls._presets:
            raise KeyError(
                f"Preset '{preset_id}' not found for {cls.__name__}. "
                f"Available presets: {list(cls._presets.keys())}"
            )
        return cls._presets[preset_id]

    @classmethod
    def list_presets(cls) -> List[ObjectDetectionStagePreset]:
        return list(cls._presets.values())

    @classmethod
    def list_preset_ids(cls) -> List[str]:
        return list(cls._presets.keys())

    @classmethod
    def get_preset_info(cls) -> List[Dict[str, str]]:
        return [
            {
                "preset_id": p.preset_id,
                "name": p.name,
                "description": p.description,
                "model": p.model_spec.name,
                "default_engine": p.default_engine_type.value,
            }
            for p in cls._presets.values()
        ]

    @classmethod
    def from_preset(
        cls,
        preset_id: str,
        engine_options: BaseObjectDetectionEngineOptions | None = None,
        **overrides: Any,
    ):
        from docling.datamodel.object_detection_engine_options import (
            ApiKserveV2ObjectDetectionEngineOptions,
            OnnxRuntimeObjectDetectionEngineOptions,
            TransformersObjectDetectionEngineOptions,
        )

        preset = cls.get_preset(preset_id)

        if engine_options is None:
            if preset.default_engine_type == ObjectDetectionEngineType.ONNXRUNTIME:
                engine_options = OnnxRuntimeObjectDetectionEngineOptions()
            elif preset.default_engine_type == ObjectDetectionEngineType.TRANSFORMERS:
                engine_options = TransformersObjectDetectionEngineOptions()
            elif preset.default_engine_type == ObjectDetectionEngineType.API_KSERVE_V2:
                raise ValueError(
                    f"Preset '{preset_id}' uses API_KSERVE_V2 engine which requires explicit "
                    "engine_options with a 'url' parameter. Please provide "
                    "engine_options=ApiKserveV2ObjectDetectionEngineOptions(url='...') "
                    "when calling from_preset()."
                )
            else:
                raise ValueError(
                    f"Unsupported engine type {preset.default_engine_type} for presets"
                )

        instance = cls(  # type: ignore[call-arg]
            # A copy: changes to the options must not reach the registered preset.
            model_spec=preset.model_spec.model_copy(deep=True),
            engine_options=engine_options,
            **preset.stage_options,
        )

        for key, value in overrides.items():
            setattr(instance, key, value)

        return instance


class ImageClassificationStagePreset(BaseModel):
    """Preset definition for image classification-powered stages."""

    preset_id: str = Field(description="Preset identifier")
    name: str = Field(description="Human-readable preset name")
    description: str = Field(description="Description of this preset")
    model_spec: ImageClassificationModelSpec = Field(
        description="Image classification model specification"
    )
    default_engine_type: ImageClassificationEngineType = Field(
        default=ImageClassificationEngineType.TRANSFORMERS,
        description="Default inference engine to use",
    )
    stage_options: Dict[str, Any] = Field(
        default_factory=dict, description="Additional stage-specific defaults"
    )


class ImageClassificationStagePresetMixin:
    """Mixin to enable preset loading for image-classification stages."""

    _presets: ClassVar[Dict[str, ImageClassificationStagePreset]]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._presets = {}

    @classmethod
    def register_preset(cls, preset: ImageClassificationStagePreset) -> None:
        if preset.preset_id not in cls._presets:
            cls._presets[preset.preset_id] = preset
        else:
            _log.error(
                f"Preset '{preset.preset_id}' already registered for {cls.__name__}"
            )

    @classmethod
    def get_preset(cls, preset_id: str) -> ImageClassificationStagePreset:
        if preset_id not in cls._presets:
            raise KeyError(
                f"Preset '{preset_id}' not found for {cls.__name__}. "
                f"Available presets: {list(cls._presets.keys())}"
            )
        return cls._presets[preset_id]

    @classmethod
    def list_presets(cls) -> List[ImageClassificationStagePreset]:
        return list(cls._presets.values())

    @classmethod
    def list_preset_ids(cls) -> List[str]:
        return list(cls._presets.keys())

    @classmethod
    def get_preset_info(cls) -> List[Dict[str, str]]:
        return [
            {
                "preset_id": p.preset_id,
                "name": p.name,
                "description": p.description,
                "model": p.model_spec.name,
                "default_engine": p.default_engine_type.value,
            }
            for p in cls._presets.values()
        ]

    @classmethod
    def from_preset(
        cls,
        preset_id: str,
        engine_options: BaseImageClassificationEngineOptions | None = None,
        **overrides: Any,
    ):
        from docling.datamodel.image_classification_engine_options import (
            ApiKserveV2ImageClassificationEngineOptions,
            OnnxRuntimeImageClassificationEngineOptions,
            TransformersImageClassificationEngineOptions,
        )

        preset = cls.get_preset(preset_id)

        if engine_options is None:
            if preset.default_engine_type == ImageClassificationEngineType.ONNXRUNTIME:
                engine_options = OnnxRuntimeImageClassificationEngineOptions()
            elif (
                preset.default_engine_type == ImageClassificationEngineType.TRANSFORMERS
            ):
                engine_options = TransformersImageClassificationEngineOptions()
            elif (
                preset.default_engine_type
                == ImageClassificationEngineType.API_KSERVE_V2
            ):
                raise ValueError(
                    f"Preset '{preset_id}' uses API_KSERVE_V2 engine which requires explicit "
                    "engine_options with a 'url' parameter. Please provide "
                    "engine_options=ApiKserveV2ImageClassificationEngineOptions(url='...') "
                    "when calling from_preset()."
                )
            else:
                raise ValueError(
                    f"Unsupported engine type {preset.default_engine_type} for presets"
                )

        instance = cls(  # type: ignore[call-arg]
            # A copy: changes to the options must not reach the registered preset.
            model_spec=preset.model_spec.model_copy(deep=True),
            engine_options=engine_options,
            **preset.stage_options,
        )

        for key, value in overrides.items():
            setattr(instance, key, value)

        return instance


# =============================================================================
# PRESET DEFINITIONS
# =============================================================================

# -----------------------------------------------------------------------------
# SHARED MODEL SPECS (for reuse across multiple stages)
# -----------------------------------------------------------------------------

# Shared Granite Docling model spec used across VLM_CONVERT and CODE_FORMULA stages
# Note: prompt and response_format are intentionally excluded here as they vary per stage
GRANITE_DOCLING_MODEL_SPEC_BASE = {
    "name": "Granite-Docling-258M",
    "default_repo_id": "ibm-granite/granite-docling-258M",
    "stop_strings": ["</doctag>", "<|end_of_text|>"],
    "max_new_tokens": 8192,
    "engine_overrides": {
        VlmEngineType.MLX: EngineModelConfig(
            repo_id="ibm-granite/granite-docling-258M-mlx"
        ),
        VlmEngineType.TRANSFORMERS: EngineModelConfig(
            extra_config={
                "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                "extra_generation_config": {"skip_special_tokens": False},
            }
        ),
    },
    "api_overrides": {
        VlmEngineType.API_OLLAMA: ApiModelConfig(
            params={"model": "ibm/granite-docling:258m"}
        ),
    },
}


# Shared Granite Docling v2 specs (doclang-native architecture).
# Transformers ships the architecture natively as ``granite_docling``
# (GraniteDoclingForConditionalGeneration) from 5.23.0, so no remote code
# runs on load.
# Hub IDs match the Transformers model card.
# mlx-vlm supports the architecture from 0.8.1 and loads the Transformers
# checkpoint directly, so MLX uses the same repository. The MLX override makes
# auto-inline select MLX on Apple Silicon. With an older mlx-vlm, auto-inline
# uses Transformers. On MLX, the multi-token prediction (MTP) heads of the
# checkpoint draft tokens for speculative decoding. The model verifies them, so
# greedy output changes only where two tokens are almost equally likely. An
# mlx-vlm without the Granite Docling MTP drafter decodes without it.
# The presets use the coarse connector path. fine_route=True selects the
# 4x-token fine connector path (the 500M model; the 2B model has no fine path):
# as extra_processor_kwargs for Transformers, MLX and in-process vLLM, and as
# mm_processor_kwargs in the request params of an API server. With
# fine_route="auto", the Transformers and MLX engines let the model's density
# router choose the path of each page.
# vLLM runs GraniteDoclingForConditionalGeneration through its Transformers
# modeling backend, so the vLLM environment also needs transformers>=5.23.0.
# That backend supports DeepStack only in vLLM versions later than 0.34.0. The
# override has no min_engine_version, because a build from the vLLM main branch
# that has the support reports a version such as 0.34.0rc1.dev1171.
# vLLM and OpenAI-compatible servers drop a matched stop string from the reply
# by default; include_stop_str_in_output keeps the closing </doclang> that the
# DocLang parser needs. For the API engines these settings go with each request
# (extra_generation_config["api_params"]), not with the model-spec API params:
# the engine drops the latter as soon as the user sets their own params.
def _granite_docling_v2_model_spec_base(
    *, name: str, repo_id: str, max_new_tokens: int, api_timeout: float
) -> dict[str, Any]:
    api_request_config = EngineModelConfig(
        extra_config={
            "extra_generation_config": {
                "api_params": {
                    "skip_special_tokens": False,
                    "include_stop_str_in_output": True,
                }
            }
        }
    )
    return {
        "name": name,
        "default_repo_id": repo_id,
        "stop_strings": ["</doclang>", "<|end_of_text|>"],
        "max_new_tokens": max_new_tokens,
        "extra_generation_config": {"skip_special_tokens": False},
        "supported_engines": {
            VlmEngineType.MLX,
            VlmEngineType.TRANSFORMERS,
            VlmEngineType.VLLM,
            VlmEngineType.AUTO_INLINE,
            VlmEngineType.API,
        },
        "engine_overrides": {
            VlmEngineType.MLX: EngineModelConfig(
                min_engine_version="0.8.1",
                extra_config={"mlx_mtp_drafter": True},
            ),
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                torch_dtype="bfloat16",
                min_engine_version="5.23.0",
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                    "transformers_prompt_style": TransformersPromptStyle.CHAT,
                    "torch_dtype": "bfloat16",
                    "extra_generation_config": {"skip_special_tokens": False},
                },
            ),
            # 32768 tokens hold the largest page (a 55-tile spread is about
            # 14.2k prompt tokens on the 2B model) plus the reply.
            VlmEngineType.VLLM: EngineModelConfig(
                extra_config={
                    "dtype": "bfloat16",
                    "max_model_len": 32768,
                    "transformers_prompt_style": TransformersPromptStyle.CHAT,
                    "extra_generation_config": {
                        "skip_special_tokens": False,
                        "include_stop_str_in_output": True,
                    },
                }
            ),
            VlmEngineType.API: api_request_config,
        },
        # A long page takes longer than the default 60 s timeout, and one
        # request at a time leaves the server's batching unused.
        "api_overrides": {
            VlmEngineType.API: ApiModelConfig(timeout=api_timeout, concurrency=4),
        },
    }


GRANITE_DOCLING_V2_500M_MODEL_SPEC_BASE = _granite_docling_v2_model_spec_base(
    name="Granite-Docling-v2-500M",
    repo_id="ibm-granite/granite-docling-v2-500m",
    max_new_tokens=8192,
    api_timeout=90.0,
)

# The 2B model is trained to continue long pages (newspapers, exams), so it gets
# a larger reply budget, as its model card suggests.
GRANITE_DOCLING_V2_2B_MODEL_SPEC_BASE = _granite_docling_v2_model_spec_base(
    name="Granite-Docling-v2-2B",
    repo_id="ibm-granite/granite-docling-v2-2b",
    max_new_tokens=16384,
    api_timeout=180.0,
)

# Shared Pixtral model spec used across VLM_CONVERT and PICTURE_DESCRIPTION stages
PIXTRAL_MODEL_SPEC_BASE = {
    "name": "Pixtral-12B",
    "default_repo_id": "mistral-community/pixtral-12b",
    "engine_overrides": {
        VlmEngineType.MLX: EngineModelConfig(repo_id="mlx-community/pixtral-12b-bf16"),
        VlmEngineType.TRANSFORMERS: EngineModelConfig(
            extra_config={
                "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
            }
        ),
    },
}

# Shared Granite Vision 3.3-2B model spec used across VLM_CONVERT and PICTURE_DESCRIPTION stages
GRANITE_VISION_V3_3_MODEL_SPEC_BASE = {
    "name": "Granite-Vision-3.3-2B",
    "default_repo_id": "ibm-granite/granite-vision-3.3-2b",
    "supported_engines": {
        VlmEngineType.TRANSFORMERS,
        VlmEngineType.VLLM,
        VlmEngineType.API_OLLAMA,
        VlmEngineType.API_LMSTUDIO,
    },
    "engine_overrides": {
        VlmEngineType.TRANSFORMERS: EngineModelConfig(
            extra_config={
                "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
            }
        ),
    },
    "api_overrides": {
        VlmEngineType.API_OLLAMA: ApiModelConfig(
            params={"model": "granite3.3-vision:2b"}
        ),
    },
}

# Shared Granite Vision 4.1-4B model spec used across VLM_CONVERT and PICTURE_DESCRIPTION stages
GRANITE_VISION_V4_MODEL_SPEC_BASE = {
    "name": "Granite-Vision-4.1-4B",
    "default_repo_id": "ibm-granite/granite-vision-4.1-4b",
    "revision": "dd48e97503de471803850df70843cf9eb5da8712",
    "trust_remote_code": True,
    "supported_engines": {
        VlmEngineType.TRANSFORMERS,
        VlmEngineType.MLX,
        VlmEngineType.VLLM,
        VlmEngineType.API_OLLAMA,
        VlmEngineType.API_LMSTUDIO,
        VlmEngineType.API_OPENAI,
    },
    "engine_overrides": {
        VlmEngineType.TRANSFORMERS: EngineModelConfig(
            torch_dtype="bfloat16",
            extra_config={
                "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
            },
        ),
        VlmEngineType.MLX: EngineModelConfig(min_engine_version="0.7.0"),
    },
    "api_overrides": {
        VlmEngineType.API_OLLAMA: ApiModelConfig(
            params={"model": "granite-vision-4.1-4b"}
        ),
        VlmEngineType.API_LMSTUDIO: ApiModelConfig(
            params={"model": "granite-vision-4.1-4b"}
        ),
        VlmEngineType.API_OPENAI: ApiModelConfig(
            params={"model": "granite-vision-4.1-4b"}
        ),
    },
}

# Points to v4 by default; swap to GRANITE_VISION_V3_3_MODEL_SPEC_BASE for the 3.3-2B model.
GRANITE_VISION_MODEL_SPEC_BASE = GRANITE_VISION_V4_MODEL_SPEC_BASE

# -----------------------------------------------------------------------------
# OBJECT DETECTION PRESETS
# -----------------------------------------------------------------------------

OBJECT_DETECTION_LAYOUT_HERON = ObjectDetectionStagePreset(
    preset_id="layout_heron_default",
    name="Layout Heron",
    description="RT-DETR layout-heron model (ResNet50)",
    model_spec=ObjectDetectionModelSpec(
        name="layout_heron",
        repo_id="docling-project/docling-layout-heron",
        revision="main",
        engine_overrides={
            ObjectDetectionEngineType.ONNXRUNTIME: EngineModelConfig(
                repo_id="docling-project/docling-layout-heron-onnx",
                extra_config={"model_filename": "model.onnx"},
            )
        },
    ),
    default_engine_type=ObjectDetectionEngineType.TRANSFORMERS,
)

# Only Heron has an ONNX export, hence no engine_overrides on the variants below.
OBJECT_DETECTION_LAYOUT_HERON_101 = ObjectDetectionStagePreset(
    preset_id="layout_heron_101",
    name="Layout Heron 101",
    description="RT-DETR layout-heron model (ResNet101)",
    model_spec=ObjectDetectionModelSpec(
        name="layout_heron_101",
        repo_id="docling-project/docling-layout-heron-101",
        revision="main",
    ),
    default_engine_type=ObjectDetectionEngineType.TRANSFORMERS,
)

OBJECT_DETECTION_LAYOUT_EGRET_MEDIUM = ObjectDetectionStagePreset(
    preset_id="layout_egret_medium",
    name="Layout Egret Medium",
    description="D-FINE layout-egret model (medium)",
    model_spec=ObjectDetectionModelSpec(
        name="layout_egret_medium",
        repo_id="docling-project/docling-layout-egret-medium",
        revision="main",
    ),
    default_engine_type=ObjectDetectionEngineType.TRANSFORMERS,
)

OBJECT_DETECTION_LAYOUT_EGRET_LARGE = ObjectDetectionStagePreset(
    preset_id="layout_egret_large",
    name="Layout Egret Large",
    description="D-FINE layout-egret model (large)",
    model_spec=ObjectDetectionModelSpec(
        name="layout_egret_large",
        repo_id="docling-project/docling-layout-egret-large",
        revision="main",
    ),
    default_engine_type=ObjectDetectionEngineType.TRANSFORMERS,
)

OBJECT_DETECTION_LAYOUT_EGRET_XLARGE = ObjectDetectionStagePreset(
    preset_id="layout_egret_xlarge",
    name="Layout Egret XLarge",
    description="D-FINE layout-egret model (xlarge)",
    model_spec=ObjectDetectionModelSpec(
        name="layout_egret_xlarge",
        repo_id="docling-project/docling-layout-egret-xlarge",
        revision="main",
    ),
    default_engine_type=ObjectDetectionEngineType.TRANSFORMERS,
)


# -----------------------------------------------------------------------------
# IMAGE CLASSIFICATION PRESETS
# -----------------------------------------------------------------------------

IMAGE_CLASSIFICATION_DOCUMENT_FIGURE = ImageClassificationStagePreset(
    preset_id="document_figure_classifier_v2",
    name="Document Figure Classifier v2",
    description="EfficientNet model for classifying document pictures",
    model_spec=ImageClassificationModelSpec(
        name="document_figure_classifier_v2",
        repo_id="docling-project/DocumentFigureClassifier-v2.5",
        revision="main",
    ),
    default_engine_type=ImageClassificationEngineType.TRANSFORMERS,
)


# -----------------------------------------------------------------------------
# VLM_CONVERT PRESETS (for full page conversion)
# -----------------------------------------------------------------------------

VLM_CONVERT_SMOLDOCLING = StageModelPreset(
    preset_id="smoldocling",
    name="SmolDocling",
    description="Lightweight DocTags model optimized for document conversion (256M parameters)",
    model_spec=VlmModelSpec(
        name="SmolDocling-256M",
        default_repo_id="docling-project/SmolDocling-256M-preview",
        prompt=DOCLING_BASE_PAGE_PROMPT,
        response_format=ResponseFormat.DOCTAGS,
        stop_strings=["</doctag>", "<end_of_utterance>"],
        engine_overrides={
            VlmEngineType.MLX: EngineModelConfig(
                repo_id="docling-project/SmolDocling-256M-preview-mlx-bf16"
            ),
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                torch_dtype="bfloat16",
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                },
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

VLM_CONVERT_GRANITE_DOCLING = StageModelPreset(
    preset_id="granite_docling",
    name="Granite-Docling",
    description="IBM Granite DocTags model for document conversion (258M parameters)",
    model_spec=VlmModelSpec(
        **GRANITE_DOCLING_MODEL_SPEC_BASE,
        prompt=DOCLING_BASE_PAGE_PROMPT,
        response_format=ResponseFormat.DOCTAGS,
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

VLM_CONVERT_GRANITE_DOCLING_V2_500M = StageModelPreset(
    preset_id="granite_docling_v2_500m",
    name="Granite-Docling-v2-500M",
    description=(
        "IBM Granite Docling v2 500M doclang model for document conversion "
        "(494M parameters)"
    ),
    model_spec=VlmModelSpec(
        **GRANITE_DOCLING_V2_500M_MODEL_SPEC_BASE,
        prompt=DOCLANG_PAGE_PROMPT,
        response_format=ResponseFormat.DOCLANG,
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

VLM_CONVERT_GRANITE_DOCLING_V2_2B = StageModelPreset(
    preset_id="granite_docling_v2_2b",
    name="Granite-Docling-v2-2B",
    description=(
        "IBM Granite Docling v2 2B doclang model for document conversion "
        "(2.2B parameters)"
    ),
    model_spec=VlmModelSpec(
        **GRANITE_DOCLING_V2_2B_MODEL_SPEC_BASE,
        prompt=DOCLANG_PAGE_PROMPT,
        response_format=ResponseFormat.DOCLANG,
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

VLM_CONVERT_DEEPSEEK_OCR = StageModelPreset(
    preset_id="deepseek_ocr",
    name="DeepSeek-OCR",
    description="DeepSeek OCR model via Ollama/LM Studio for document conversion (3B parameters)",
    model_spec=VlmModelSpec(
        name="DeepSeek-OCR-3B",
        default_repo_id="deepseek-ocr:3b",  # Ollama model name
        prompt="<|grounding|>Convert the document to markdown. ",
        response_format=ResponseFormat.DEEPSEEKOCR_MARKDOWN,
        supported_engines={VlmEngineType.API_OLLAMA, VlmEngineType.API_LMSTUDIO},
        api_overrides={
            VlmEngineType.API_OLLAMA: ApiModelConfig(
                params={"model": "deepseek-ocr:3b", "max_tokens": 4096}
            ),
            VlmEngineType.API_LMSTUDIO: ApiModelConfig(
                params={"model": "deepseek-ocr", "max_tokens": 4096}
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.API_OLLAMA,
)

VLM_CONVERT_GRANITE_VISION = StageModelPreset(
    preset_id="granite_vision",
    name="Granite-Vision",
    description="IBM Granite Vision model for markdown conversion (4B parameters)",
    model_spec=VlmModelSpec(
        **GRANITE_VISION_MODEL_SPEC_BASE,
        prompt="Convert this page to markdown. Do not miss any text and only output the bare markdown!",
        response_format=ResponseFormat.MARKDOWN,
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

VLM_CONVERT_PIXTRAL = StageModelPreset(
    preset_id="pixtral",
    name="Pixtral-12B",
    description="Mistral Pixtral model for markdown conversion (12B parameters)",
    model_spec=VlmModelSpec(
        **PIXTRAL_MODEL_SPEC_BASE,
        prompt="Convert this page to markdown. Do not miss any text and only output the bare markdown!",
        response_format=ResponseFormat.MARKDOWN,
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

VLM_CONVERT_GOT_OCR = StageModelPreset(
    preset_id="got_ocr",
    name="GOT-OCR-2.0",
    description="GOT OCR 2.0 model for markdown conversion",
    model_spec=VlmModelSpec(
        name="GOT-OCR-2.0",
        default_repo_id="stepfun-ai/GOT-OCR-2.0-hf",
        prompt="",
        response_format=ResponseFormat.MARKDOWN,
        supported_engines={VlmEngineType.TRANSFORMERS},
        stop_strings=["<|im_end|>"],
        engine_overrides={
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                    "transformers_prompt_style": TransformersPromptStyle.NONE,
                    "extra_processor_kwargs": {"format": True},
                }
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.TRANSFORMERS,
)

# All presets in this module that set trust_remote_code=True execute Python
# code from their Hugging Face repo on model load, so each one is pinned to a
# commit SHA, including engine overrides that point at a different repo. A pin
# is bumped only after reviewing the remote code at the new commit.
VLM_CONVERT_PHI4 = StageModelPreset(
    preset_id="phi4",
    name="Phi-4",
    description="Microsoft Phi-4 multimodal model for markdown conversion",
    model_spec=VlmModelSpec(
        name="Phi-4-Multimodal-Instruct",
        default_repo_id="microsoft/Phi-4-multimodal-instruct",
        revision="93f923e1a7727d1c4f446756212d9d3e8fcc5d81",
        prompt="Convert this page to MarkDown. Do not miss any text and only output the bare markdown",
        response_format=ResponseFormat.MARKDOWN,
        trust_remote_code=True,
        supported_engines={
            VlmEngineType.TRANSFORMERS,
            VlmEngineType.VLLM,
        },
        engine_overrides={
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_CAUSALLM,
                    "extra_generation_config": {"num_logits_to_keep": 0},
                }
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

VLM_CONVERT_QWEN = StageModelPreset(
    preset_id="qwen",
    name="Qwen2.5-VL-3B",
    description="Qwen vision-language model for markdown conversion (3B parameters)",
    model_spec=VlmModelSpec(
        name="Qwen2.5-VL-3B-Instruct",
        default_repo_id="Qwen/Qwen2.5-VL-3B-Instruct",
        prompt="Convert this page to markdown. Do not miss any text and only output the bare markdown!",
        response_format=ResponseFormat.MARKDOWN,
        engine_overrides={
            VlmEngineType.MLX: EngineModelConfig(
                repo_id="mlx-community/Qwen2.5-VL-3B-Instruct-bf16"
            ),
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                }
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

VLM_CONVERT_NANONETS_OCR2 = StageModelPreset(
    preset_id="nanonets_ocr2",
    name="Nanonets-OCR2-3B",
    description="Nanonets OCR2 model for text recognition and markdown conversion (3B parameters)",
    model_spec=VlmModelSpec(
        name="Nanonets-OCR2-3B",
        default_repo_id="nanonets/Nanonets-OCR2-3B",
        prompt=(
            "Extract the text from the above document as if you were reading it naturally. "
            "Return the tables in html format. Return the equations in LaTeX representation. "
            "If there is an image in the document and image caption is not present, add a "
            "small description of the image inside the <img></img> tag; otherwise, add the "
            "image caption inside <img></img>. Watermarks should be wrapped in brackets. "
            "Ex: <watermark>OFFICIAL COPY</watermark>. Page numbers should be wrapped in "
            "brackets. Ex: <page_number>14</page_number> or <page_number>9/22</page_number>. "
            "Prefer using ☐ and ☑ for check boxes."
        ),
        response_format=ResponseFormat.MARKDOWN,
        max_new_tokens=15000,
        engine_overrides={
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                torch_dtype="bfloat16",
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                    "transformers_prompt_style": TransformersPromptStyle.CHAT,
                    "torch_dtype": "bfloat16",
                },
            ),
            # MLX uses a qwen2_5_vl-compatible converted checkpoint.
            VlmEngineType.MLX: EngineModelConfig(
                repo_id="mlx-community/Nanonets-OCR2-3B-bf16"
            ),
        },
        api_overrides={
            VlmEngineType.API: ApiModelConfig(
                params={"model": "nanonets/Nanonets-OCR2-3B", "max_tokens": 15000}
            ),
            VlmEngineType.API_LMSTUDIO: ApiModelConfig(
                params={"model": "nanonets-ocr2-3b", "max_tokens": 15000}
            ),
            VlmEngineType.API_OPENAI: ApiModelConfig(
                params={"model": "nanonets-ocr2-3b", "max_tokens": 15000}
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

VLM_CONVERT_NEMOTRON_PARSE_V2 = StageModelPreset(
    preset_id="nemotron_parse_v2",
    name="Nemotron Parse 2.0",
    description=(
        "NVIDIA Nemotron Parse 2.0 model for multilingual document parsing "
        "with semantic classes and bounding boxes (0.9B parameters)"
    ),
    model_spec=VlmModelSpec(
        name="NVIDIA-Nemotron-Parse-2.0",
        default_repo_id="nvidia/NVIDIA-Nemotron-Parse-2.0",
        revision="b6742064f4a8cf22a10383ece5e7fbead355ac04",
        prompt=(
            "</s><s><predict_bbox><predict_classes><output_markdown>"
            "<predict_no_text_in_pic>"
        ),
        response_format=ResponseFormat.NEMOTRON_PARSE_V2,
        supported_engines={
            VlmEngineType.TRANSFORMERS,
            VlmEngineType.MLX,
            VlmEngineType.VLLM,
        },
        trust_remote_code=True,
        max_new_tokens=9000,
        engine_overrides={
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                torch_dtype="bfloat16",
                min_engine_version="5.6.1",
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL,
                    "transformers_prompt_style": TransformersPromptStyle.RAW,
                    "extra_processor_kwargs": {"add_special_tokens": False},
                    "extra_generation_config": {
                        "repetition_penalty": 1.1,
                        "skip_special_tokens": True,
                    },
                },
            ),
            VlmEngineType.MLX: EngineModelConfig(
                repo_id="mlx-community/Nemotron-Parse-2.0-8bit",
                revision="e7e89479657fb3631028ac12b6bc0d5a59ceafe4",
                min_engine_version="0.6.17",
            ),
            VlmEngineType.VLLM: EngineModelConfig(
                min_engine_version="0.20.0",
                extra_config={
                    "dtype": "bfloat16",
                    "transformers_prompt_style": TransformersPromptStyle.RAW,
                    "extra_generation_config": {
                        "repetition_penalty": 1.1,
                        "top_k": 1,
                        "skip_special_tokens": False,
                    },
                },
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

# The model needs its own repository code; pin the commit the user reviews and trusts.
_NEMOTRON_PARSE_V3_5_REVISION = "e7ea79242a87ea0ad3919b672bfedb429a683206"
_NEMOTRON_PARSE_V3_5_MLX_REVISION = "d6a6b5386601e04706e36268e0c003fca9671ade"
_NEMOTRON_PARSE_V3_5_MAX_TOKENS = 8744

VLM_CONVERT_NEMOTRON_PARSE_V3_5 = StageModelPreset(
    preset_id="nemotron_parse_v3_5",
    name="Nemotron 3.5 Parse",
    description=(
        "NVIDIA Nemotron 3.5 Parse model for document parsing with semantic "
        "classes, bounding boxes, tables and charts (0.6B parameters). "
        "Transformers requires trust_remote_code=True; MLX uses a native port."
    ),
    model_spec=VlmModelSpec(
        name="Nemotron-3.5-Parse",
        default_repo_id="nvidia/Nemotron-3.5-Parse",
        revision=_NEMOTRON_PARSE_V3_5_REVISION,
        prompt=(
            "</s><s><predict_bbox><predict_classes><output_markdown>"
            "<predict_text_in_pic>"
        ),
        response_format=ResponseFormat.NEMOTRON_PARSE_V3_5,
        # In-process vLLM needs NVIDIA's out-of-tree plugin; use its server via API.
        supported_engines={
            VlmEngineType.TRANSFORMERS,
            VlmEngineType.MLX,
            VlmEngineType.API,
        },
        # Never trusted implicitly: the user opts in on the engine options.
        trust_remote_code=False,
        max_new_tokens=_NEMOTRON_PARSE_V3_5_MAX_TOKENS,
        engine_overrides={
            VlmEngineType.MLX: EngineModelConfig(
                repo_id="geoHeil/Nemotron-3.5-Parse-MLX-bf16",
                revision=_NEMOTRON_PARSE_V3_5_MLX_REVISION,
                min_engine_version="0.7.11",
                extra_config={
                    "extra_generation_config": {
                        "repetition_penalty": 1.1,
                        # mlx-vlm uses tokens[-context_size:]; 0 includes all tokens.
                        "repetition_context_size": 0,
                    },
                },
            ),
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                torch_dtype="bfloat16",
                min_engine_version="5.14.1",
                extra_config={
                    "requires_trust_remote_code": True,
                    "transformers_model_type": TransformersModelType.AUTOMODEL,
                    "transformers_prompt_style": TransformersPromptStyle.RAW,
                    "extra_processor_kwargs": {"add_special_tokens": False},
                    "extra_generation_config": {
                        "repetition_penalty": 1.1,
                        "skip_special_tokens": True,
                    },
                },
            ),
        },
        api_overrides={
            # Matches NVIDIA's `vllm serve --served-model-name nemotron-parse`.
            VlmEngineType.API: ApiModelConfig(
                params={
                    "model": "nemotron-parse",
                    "max_tokens": _NEMOTRON_PARSE_V3_5_MAX_TOKENS,
                    "top_k": 1,
                    "repetition_penalty": 1.1,
                    "skip_special_tokens": False,
                }
            ),
        },
    ),
    scale=2.0,
    max_size=2048,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

VLM_CONVERT_MINERU2_PRO = StageModelPreset(
    preset_id="mineru2_pro",
    name="MinerU2.5-Pro",
    description=(
        "OpenDataLab MinerU2.5-Pro model for two-step document layout and "
        "content recognition (1.2B parameters)"
    ),
    model_spec=VlmModelSpec(
        name="MinerU2.5-Pro-2604-1.2B",
        default_repo_id="opendatalab/MinerU2.5-Pro-2604-1.2B",
        prompt="\nLayout Detection:",
        response_format=ResponseFormat.MINERU2,
        supported_engines={
            VlmEngineType.TRANSFORMERS,
            VlmEngineType.MLX,
            VlmEngineType.API,
            VlmEngineType.API_OPENAI,
            VlmEngineType.API_LMSTUDIO,
        },
        max_new_tokens=4096,
        stop_strings=["<|im_end|>", "<|endoftext|>"],
        extra_generation_config={
            "top_k": 1,
            "top_p": 0.01,
            "repetition_penalty": 1.0,
            "no_repeat_ngram_size": 20,
            "skip_special_tokens": False,
        },
        engine_overrides={
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                torch_dtype="bfloat16",
                min_engine_version="4.56.0",
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                    "transformers_prompt_style": TransformersPromptStyle.CHAT,
                    # Layout markers are special tokens, so they must survive decoding;
                    # strip the end-of-turn tokens explicitly instead.
                    "transformers_strip_stop_strings": True,
                },
            ),
            VlmEngineType.MLX: EngineModelConfig(
                repo_id="carlesonielfa/MinerU2.5-Pro-2604-1.2B-mlx-bf16",
                extra_config={"mlx_tied_word_embeddings": True},
            ),
        },
        api_overrides={
            VlmEngineType.API: ApiModelConfig(
                params={
                    "model": "opendatalab/MinerU2.5-Pro-2604-1.2B",
                    "max_tokens": 4096,
                    "skip_special_tokens": False,
                }
            ),
            VlmEngineType.API_OPENAI: ApiModelConfig(
                params={
                    "model": "opendatalab/MinerU2.5-Pro-2604-1.2B",
                    "max_tokens": 4096,
                    "skip_special_tokens": False,
                }
            ),
            VlmEngineType.API_LMSTUDIO: ApiModelConfig(
                params={
                    "model": "mineru2.5-pro-2604-1.2b",
                    "max_tokens": 4096,
                    "skip_special_tokens": False,
                }
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

VLM_CONVERT_GEMMA_12B = StageModelPreset(
    preset_id="gemma_12b",
    name="Gemma-3-12B",
    description="Google Gemma-3 vision model for markdown conversion (12B parameters)",
    model_spec=VlmModelSpec(
        name="Gemma-3-12B-IT",
        default_repo_id="google/gemma-3-12b-it",
        prompt="Convert this page to markdown. Do not miss any text and only output the bare markdown!",
        response_format=ResponseFormat.MARKDOWN,
        supported_engines={VlmEngineType.MLX},
        engine_overrides={
            VlmEngineType.MLX: EngineModelConfig(
                repo_id="mlx-community/gemma-3-12b-it-bf16"
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.MLX,
)

VLM_CONVERT_GEMMA_27B = StageModelPreset(
    preset_id="gemma_27b",
    name="Gemma-3-27B",
    description="Google Gemma-3 vision model for markdown conversion (27B parameters)",
    model_spec=VlmModelSpec(
        name="Gemma-3-27B-IT",
        default_repo_id="google/gemma-3-27b-it",
        prompt="Convert this page to markdown. Do not miss any text and only output the bare markdown!",
        response_format=ResponseFormat.MARKDOWN,
        supported_engines={VlmEngineType.MLX},
        engine_overrides={
            VlmEngineType.MLX: EngineModelConfig(
                repo_id="mlx-community/gemma-3-27b-it-bf16"
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.MLX,
)

VLM_CONVERT_DOLPHIN = StageModelPreset(
    preset_id="dolphin",
    name="Dolphin",
    description="ByteDance Dolphin OCR model for markdown conversion",
    model_spec=VlmModelSpec(
        name="Dolphin",
        default_repo_id="ByteDance/Dolphin",
        prompt="<s>Read text in the image. <Answer/>",
        response_format=ResponseFormat.MARKDOWN,
        engine_overrides={
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                    "transformers_prompt_style": TransformersPromptStyle.RAW,
                }
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

VLM_CONVERT_GLMOCR = StageModelPreset(
    preset_id="glm_ocr",
    name="GLM-OCR",
    description="Zhipu GLM-OCR model for text recognition and markdown conversion (0.9B parameters)",
    model_spec=VlmModelSpec(
        name="GLM-OCR-0.9B",
        default_repo_id="zai-org/GLM-OCR",
        # GLM-OCR supports three prompts: "Text Recognition:", "Formula Recognition:",
        # "Table Recognition:". We use text-only for full-page document conversion.
        prompt="Text Recognition:",
        response_format=ResponseFormat.MARKDOWN,
        stop_strings=["<|user|>", "<|endoftext|>"],
        engine_overrides={
            # Native GLM-OCR support was added to mlx-vlm in v0.3.11.
            VlmEngineType.MLX: EngineModelConfig(repo_id="mlx-community/GLM-OCR-bf16"),
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                torch_dtype="bfloat16",
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                    "transformers_prompt_style": TransformersPromptStyle.CHAT,
                    "transformers_strip_stop_strings": True,
                    "torch_dtype": "bfloat16",
                },
            ),
            VlmEngineType.VLLM: EngineModelConfig(
                extra_config={
                    "enforce_eager": True,
                },
            ),
        },
        api_overrides={
            VlmEngineType.API: ApiModelConfig(
                params={"model": "zai-org/GLM-OCR", "max_tokens": 4096}
            ),
            VlmEngineType.API_OPENAI: ApiModelConfig(
                params={"model": "glm-ocr", "max_tokens": 4096}
            ),
            VlmEngineType.API_OLLAMA: ApiModelConfig(
                params={"model": "glm-ocr", "max_tokens": 4096}
            ),
            VlmEngineType.API_LMSTUDIO: ApiModelConfig(
                params={"model": "glm-ocr", "max_tokens": 4096}
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

VLM_CONVERT_MINICPM_OCR = StageModelPreset(
    preset_id="minicpm_ocr",
    name="MiniCPM-OCR",
    description="OpenBMB MiniCPM-OCR 1.0 model for document conversion (1.3B parameters)",
    model_spec=VlmModelSpec(
        name="MiniCPM-OCR-1.0",
        default_repo_id="openbmb/MiniCPM-OCR-1.0",
        revision="c5833cddb363aa62f1cb60ddde48c832e8f1a92c",
        prompt="Convert this page to markdown.",
        response_format=ResponseFormat.MARKDOWN,
        max_new_tokens=4096,
        stop_strings=["<|im_end|>", "<|endoftext|>"],
        extra_generation_config={"skip_special_tokens": True},
        supported_engines={
            VlmEngineType.TRANSFORMERS,
            VlmEngineType.API,
            VlmEngineType.API_OPENAI,
            VlmEngineType.API_OLLAMA,
            VlmEngineType.API_LMSTUDIO,
        },
        engine_overrides={
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                torch_dtype="bfloat16",
                min_engine_version="5.21.0",
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                    "transformers_prompt_style": TransformersPromptStyle.CHAT,
                    "transformers_strip_stop_strings": True,
                    "extra_processor_kwargs": {"downsample_mode": "4x"},
                    "extra_generation_config": {"no_repeat_ngram_size": 100},
                },
            ),
        },
        api_overrides={
            VlmEngineType.API: ApiModelConfig(
                params={"model": "minicpm-ocr", "max_tokens": 4096}
            ),
            VlmEngineType.API_OPENAI: ApiModelConfig(
                params={"model": "minicpm-ocr", "max_tokens": 4096}
            ),
            VlmEngineType.API_OLLAMA: ApiModelConfig(
                params={"model": "minicpm-ocr", "max_tokens": 4096}
            ),
            VlmEngineType.API_LMSTUDIO: ApiModelConfig(
                params={"model": "minicpm-ocr", "max_tokens": 4096}
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

VLM_CONVERT_FALCON_OCR = StageModelPreset(
    preset_id="falcon_ocr",
    name="Falcon-OCR",
    description="TII Falcon-OCR model for text recognition and markdown conversion (0.3B parameters)",
    model_spec=VlmModelSpec(
        name="Falcon-OCR",
        default_repo_id="tiiuae/Falcon-OCR",
        revision="42ec56b72a23984ac059e7c8a6d397a8529423fe",
        prompt="",
        response_format=ResponseFormat.MARKDOWN,
        trust_remote_code=True,
        engine_overrides={
            # Native Falcon-OCR support was added to mlx-vlm in v0.4.3.
            # A dedicated mlx-community checkpoint is now available for MLX.
            VlmEngineType.MLX: EngineModelConfig(
                repo_id="mlx-community/Falcon-OCR-bf16",
                revision="28ccccd3f7cf68a266547ae035b3e0af544cf153",
            ),
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                torch_dtype="bfloat16",
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_CAUSALLM,
                    "transformers_prompt_style": TransformersPromptStyle.CHAT,
                    "torch_dtype": "bfloat16",
                },
            ),
        },
        api_overrides={
            VlmEngineType.API_LMSTUDIO: ApiModelConfig(
                params={"model": "falcon-ocr", "max_tokens": 4096}
            ),
            VlmEngineType.API_OPENAI: ApiModelConfig(
                params={"model": "falcon-ocr", "max_tokens": 4096}
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

VLM_CONVERT_LIGHTONOCR = StageModelPreset(
    preset_id="lightonocr",
    name="LightOnOCR-2-1B",
    description="LightOn LightOnOCR-2 model for OCR and markdown conversion (1B parameters)",
    model_spec=VlmModelSpec(
        name="LightOnOCR-2-1B",
        default_repo_id="lightonai/LightOnOCR-2-1B",
        prompt="",
        response_format=ResponseFormat.MARKDOWN,
        max_new_tokens=4096,
        engine_overrides={
            # LightOnOCR currently runs on mlx-vlm via the generic mistral3 handler.
            VlmEngineType.MLX: EngineModelConfig(
                repo_id="mlx-community/LightOnOCR-2-1B-bf16"
            ),
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                torch_dtype="bfloat16",
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                    "transformers_prompt_style": TransformersPromptStyle.CHAT,
                    "torch_dtype": "bfloat16",
                },
            ),
        },
        api_overrides={
            VlmEngineType.API: ApiModelConfig(
                params={"model": "lightonai/LightOnOCR-2-1B", "max_tokens": 4096}
            ),
            VlmEngineType.API_OPENAI: ApiModelConfig(
                params={"model": "lightonocr-2-1b", "max_tokens": 4096}
            ),
        },
    ),
    scale=2.0,
    max_size=1540,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)


def _lightonocr3_preset(size: str, preset_id: str, revision: str) -> StageModelPreset:
    name = f"LightOnOCR-3-{size}"
    repo_id = f"lightonai/{name}"
    max_new_tokens = 12288
    return StageModelPreset(
        preset_id=preset_id,
        name=name,
        description=f"LightOnOCR-3 OCR with block grounding ({size} parameters)",
        model_spec=VlmModelSpec(
            name=name,
            default_repo_id=repo_id,
            revision=revision,
            prompt="grounding",
            response_format=ResponseFormat.LIGHTONOCR_MARKDOWN,
            # Upstream advises against greedy decoding for these models.
            temperature=0.1,
            max_new_tokens=max_new_tokens,
            engine_overrides={
                VlmEngineType.TRANSFORMERS: EngineModelConfig(
                    min_engine_version="5.5.4",
                    torch_dtype="bfloat16",
                    extra_config={
                        "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                        "transformers_prompt_style": TransformersPromptStyle.CHAT,
                        # Transformers otherwise applies its own top_k default.
                        "extra_generation_config": {
                            "skip_special_tokens": True,
                            "top_k": 0,
                        },
                    },
                ),
                # Upstream tests vLLM 0.30.0 and reports loops on 0.27.1.
                VlmEngineType.VLLM: EngineModelConfig(
                    min_engine_version="0.30.0",
                    extra_config={"max_model_len": 18000},
                ),
            },
            api_overrides={
                VlmEngineType.API: ApiModelConfig(
                    params={"model": repo_id, "max_tokens": max_new_tokens}
                ),
                VlmEngineType.API_OPENAI: ApiModelConfig(
                    params={"model": repo_id, "max_tokens": max_new_tokens}
                ),
            },
        ),
        scale=2.0,
        max_size=2048,
        default_engine_type=VlmEngineType.AUTO_INLINE,
    )


VLM_CONVERT_LIGHTONOCR_3_08B = _lightonocr3_preset(
    "0.8B", "lightonocr3_08b", "36d8636925327c671bd8e479c517a004f7566bd9"
)
VLM_CONVERT_LIGHTONOCR_3_4B = _lightonocr3_preset(
    "4B", "lightonocr3_4b", "b71010f095dc3735de7ee6b9969bff8f8f50b39a"
)

# -----------------------------------------------------------------------------
# PICTURE_DESCRIPTION PRESETS (for image captioning/description)
# -----------------------------------------------------------------------------

PICTURE_DESC_SMOLVLM = StageModelPreset(
    preset_id="smolvlm",
    name="SmolVLM-256M",
    description="Lightweight vision-language model for image descriptions (256M parameters)",
    model_spec=VlmModelSpec(
        name="SmolVLM-256M-Instruct",
        default_repo_id="HuggingFaceTB/SmolVLM-256M-Instruct",
        prompt="Describe this image in a few sentences.",
        response_format=ResponseFormat.PLAINTEXT,
        engine_overrides={
            VlmEngineType.MLX: EngineModelConfig(
                repo_id="moot20/SmolVLM-256M-Instruct-MLX"
            ),
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                torch_dtype="bfloat16",
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                },
            ),
        },
        api_overrides={
            VlmEngineType.API_LMSTUDIO: ApiModelConfig(
                params={"model": "smolvlm-256m-instruct"}
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
    stage_options={
        "picture_area_threshold": 0.05,
    },
)

PICTURE_DESC_GRANITE_VISION = StageModelPreset(
    preset_id="granite_vision",
    name="Granite-Vision-4.1-4B",
    description="IBM Granite Vision model for detailed image descriptions (4B parameters)",
    model_spec=VlmModelSpec(
        **GRANITE_VISION_MODEL_SPEC_BASE,
        prompt="What is shown in this image?",
        response_format=ResponseFormat.PLAINTEXT,
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
    stage_options={
        "picture_area_threshold": 0.05,
    },
)

PICTURE_DESC_PIXTRAL = StageModelPreset(
    preset_id="pixtral",
    name="Pixtral-12B",
    description="Mistral Pixtral model for detailed image descriptions (12B parameters)",
    model_spec=VlmModelSpec(
        **PIXTRAL_MODEL_SPEC_BASE,
        prompt="Describe this image in detail.",
        response_format=ResponseFormat.PLAINTEXT,
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
    stage_options={
        "picture_area_threshold": 0.05,
    },
)

PICTURE_DESC_QWEN = StageModelPreset(
    preset_id="qwen",
    name="Qwen2.5-VL-3B",
    description="Qwen vision-language model for image descriptions (3B parameters)",
    model_spec=VlmModelSpec(
        name="Qwen2.5-VL-3B-Instruct",
        default_repo_id="Qwen/Qwen2.5-VL-3B-Instruct",
        prompt="Describe this image.",
        response_format=ResponseFormat.PLAINTEXT,
        engine_overrides={
            VlmEngineType.MLX: EngineModelConfig(
                repo_id="mlx-community/Qwen2.5-VL-3B-Instruct-bf16"
            ),
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                }
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
    stage_options={
        "picture_area_threshold": 0.05,
    },
)

# -----------------------------------------------------------------------------
# CODE_FORMULA PRESETS (for code and formula extraction)
# -----------------------------------------------------------------------------

CODE_FORMULA_CODEFORMULAV2 = StageModelPreset(
    preset_id="codeformulav2",
    name="CodeFormulaV2",
    description="Specialized model for code and formula extraction",
    model_spec=VlmModelSpec(
        name="CodeFormulaV2",
        default_repo_id="docling-project/CodeFormulaV2",
        prompt="",
        response_format=ResponseFormat.PLAINTEXT,
        stop_strings=["</doctag>", "<end_of_utterance>"],
        engine_overrides={
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                    "extra_generation_config": {"skip_special_tokens": False},
                    "torch_dtype": "bfloat16",
                },
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

CODE_FORMULA_GRANITE_DOCLING = StageModelPreset(
    preset_id="granite_docling",
    name="Granite-Docling-CodeFormula",
    description="IBM Granite Docling model for code and formula extraction (258M parameters)",
    model_spec=VlmModelSpec(
        **GRANITE_DOCLING_MODEL_SPEC_BASE,
        prompt="",
        response_format=ResponseFormat.PLAINTEXT,
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

# -----------------------------------------------------------------------------
# CHANDRA / DOTS VLM_CONVERT PRESETS
# -----------------------------------------------------------------------------

# The model has no chat template, and its grounding markers are special tokens:
# without skip_special_tokens=False the layout annotations are stripped from the
# completion and the page comes back as flat text.
_UNLIMITED_OCR_API = ApiModelConfig(
    params={
        "model": "unlimited-ocr",
        "max_tokens": 8192,
        "skip_special_tokens": False,
    }
)

VLM_CONVERT_UNLIMITED_OCR = StageModelPreset(
    preset_id="unlimited_ocr",
    name="Unlimited-OCR",
    description="Unlimited-OCR model for document layout parsing with bounding boxes (3.34B MoE)",
    model_spec=VlmModelSpec(
        name="Unlimited-OCR",
        default_repo_id="baidu/Unlimited-OCR",
        prompt=UNLIMITED_OCR_GROUNDING_PROMPT,
        response_format=ResponseFormat.UNLIMITED_OCR_MARKDOWN,
        max_new_tokens=8192,
        api_overrides={
            VlmEngineType.API: _UNLIMITED_OCR_API,
            VlmEngineType.API_OPENAI: _UNLIMITED_OCR_API,
        },
    ),
    scale=2.0,
    # A self-hosted OpenAI-compatible server: the generic API engine defaults to
    # a local address, as for the other self-hosted presets.
    default_engine_type=VlmEngineType.API,
)

_UNLIMITED_OCR2_API = ApiModelConfig(
    params={
        # Matches `--served-model-name Unlimited-OCR-2` on the vendor server.
        "model": "Unlimited-OCR-2",
        "max_tokens": 8000,
        # `<td>` and `<tr>` are special tokens, so tables need them kept.
        "skip_special_tokens": False,
    }
)

VLM_CONVERT_UNLIMITED_OCR2 = StageModelPreset(
    preset_id="unlimited_ocr2",
    name="Unlimited-OCR 2",
    description="Unlimited-OCR 2 model for document layout parsing with bounding boxes, one page per request (3.34B MoE)",
    model_spec=VlmModelSpec(
        name="Unlimited-OCR-2",
        default_repo_id="baidu/Unlimited-OCR-2",
        revision="c14071b549f4fcab10909f3c4acc6a2edb366947",
        prompt=UNLIMITED_OCR2_PROMPT,
        response_format=ResponseFormat.UNLIMITED_OCR2,
        supported_engines={VlmEngineType.API, VlmEngineType.API_OPENAI},
        max_new_tokens=8000,
        api_overrides={
            VlmEngineType.API: _UNLIMITED_OCR2_API,
            VlmEngineType.API_OPENAI: _UNLIMITED_OCR2_API,
        },
    ),
    scale=2.0,
    # A self-hosted OpenAI-compatible server: the generic API engine defaults to
    # a local address, as for the other self-hosted presets.
    default_engine_type=VlmEngineType.API,
)

# The MLX chat template adds the image token, so the prompt keeps only the instruction.
# The model writes the page marker itself. This is a separate preset because
# `EngineModelConfig` has no prompt field. mlx-vlm 0.7.11 added the model.
VLM_CONVERT_UNLIMITED_OCR2_MLX = StageModelPreset(
    preset_id="unlimited_ocr2_mlx",
    name="Unlimited-OCR 2 (MLX)",
    description="Unlimited-OCR 2 on Apple Silicon, with bounding boxes, one page per request (3.34B MoE)",
    model_spec=VlmModelSpec(
        name="Unlimited-OCR-2",
        default_repo_id="mlx-community/Unlimited-OCR-2-bf16",
        revision="850d1e483f5a82a0597f0a45aac31b07ba840df2",
        prompt="Multi page parsing.",
        response_format=ResponseFormat.UNLIMITED_OCR2,
        supported_engines={VlmEngineType.MLX},
        max_new_tokens=8000,
        engine_overrides={
            VlmEngineType.MLX: EngineModelConfig(
                repo_id="mlx-community/Unlimited-OCR-2-bf16",
                revision="850d1e483f5a82a0597f0a45aac31b07ba840df2",
                min_engine_version="0.7.11",
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.MLX,
)

VLM_CONVERT_CHANDRA_OCR2 = StageModelPreset(
    preset_id="chandra_ocr2",
    name="Chandra-OCR-2",
    description="Chandra OCR 2 model for document layout parsing with bounding boxes (5.3B parameters)",
    model_spec=VlmModelSpec(
        name="Chandra-OCR-2-5.3B",
        default_repo_id="datalab-to/chandra-ocr-2",
        revision="af93b47dba1b47b6640c86ccf487ed2260ab9a09",
        prompt=CHANDRA_OCR_LAYOUT_PROMPT,
        response_format=ResponseFormat.CHANDRA_HTML,
        max_new_tokens=12384,
        trust_remote_code=True,
        stop_strings=["<|im_end|>", "<|endoftext|>"],
        engine_overrides={
            # The Qwen3-VL vision tower needs mlx-vlm>=0.6.17; older releases
            # raise a TypeError inside mlx_vlm/models/qwen3_vl/vision.py. The
            # models-vlm-inline extra pins that floor, but the declaration here
            # keeps auto-inline from picking MLX in an environment that does
            # not. No bf16 MLX export is published; this is the 8-bit conversion.
            VlmEngineType.MLX: EngineModelConfig(
                repo_id="mlx-community/chandra-ocr-2-oQ8",
                revision="eafcb4c79468ff6cf8b76ecc3aedbffe0dd82282",
                min_engine_version="0.6.17",
            ),
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                torch_dtype="bfloat16",
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                    "transformers_prompt_style": TransformersPromptStyle.CHAT,
                    "transformers_strip_stop_strings": True,
                },
            ),
            VlmEngineType.VLLM: EngineModelConfig(
                extra_config={
                    "enforce_eager": True,
                },
            ),
        },
        api_overrides={
            VlmEngineType.API_OPENAI: ApiModelConfig(
                params={"model": "datalab-to/chandra-ocr-2", "max_tokens": 12384}
            ),
            VlmEngineType.API_OLLAMA: ApiModelConfig(
                params={"model": "chandra-ocr-2", "max_tokens": 12384}
            ),
            VlmEngineType.API_LMSTUDIO: ApiModelConfig(
                params={"model": "chandra-ocr-2", "max_tokens": 12384}
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

# Surya 2.5 writes compact block headers, which the SURYA_HTML parser decodes.
# The header tokens are not special tokens, so engines keep them with the default
# skip_special_tokens=True. Upstream reads pages at 192 DPI with greedy decoding
# and a 12288-token cap. mlx-vlm loads the safetensors of the Hugging Face repo
# directly. A stock `mlx_vlm convert` rewrites the character-level tokenizer and
# breaks it, so no converted MLX checkpoint is used.
VLM_CONVERT_SURYA_OCR2_5 = StageModelPreset(
    preset_id="surya_ocr2_5",
    name="Surya-OCR-2.5",
    description="Surya OCR 2.5 model for document layout parsing with bounding boxes (689M parameters)",
    model_spec=VlmModelSpec(
        name="Surya-OCR-2.5-689M",
        default_repo_id="datalab-to/surya-ocr-2.5",
        revision="00c843e9cae45611dca0a6dc2c9bbbf2dadaaed3",
        prompt=SURYA_OCR_PROMPT,
        response_format=ResponseFormat.SURYA_HTML,
        max_new_tokens=12288,
        stop_strings=["<|im_end|>", "<|endoftext|>"],
        engine_overrides={
            # 0.7.6 is the oldest mlx-vlm release tested with this checkpoint.
            VlmEngineType.MLX: EngineModelConfig(min_engine_version="0.7.6"),
            # The Qwen3.5 architecture needs the transformers floor of surya-ocr.
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                torch_dtype="bfloat16",
                min_engine_version="5.12.1",
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                    "transformers_prompt_style": TransformersPromptStyle.CHAT,
                    "transformers_strip_stop_strings": True,
                },
            ),
            # 0.25.1 is the vLLM release that upstream tests.
            VlmEngineType.VLLM: EngineModelConfig(
                min_engine_version="0.25.1",
                extra_config={
                    # Upstream default: the largest page image, the prompt and the
                    # full-page token cap. The config allows 262144 positions.
                    "max_model_len": 24576,
                },
            ),
        },
    ),
    scale=192 / 72,
    max_size=3072,
    default_engine_type=VlmEngineType.AUTO_INLINE,
)

# NOTE: dots.ocr/mocr require transformers<=4.57.x for the transformers engine.
# Under transformers 5.x, generation produces incorrect coordinates (single fullpage
# bbox). The vllm engine path is unaffected.
VLM_CONVERT_DOTS_OCR = StageModelPreset(
    preset_id="dots_ocr",
    name="Dots-OCR",
    description="dots.ocr model for multilingual document layout parsing with bounding boxes (3B parameters)",
    model_spec=VlmModelSpec(
        name="dots.ocr-3B",
        default_repo_id="rednote-hilab/dots.ocr",
        revision="c0111ce6bc07803dbc267932ffef0ae3a51dc951",
        prompt=DOTS_LAYOUT_PROMPT,
        response_format=ResponseFormat.DOTS_JSON,
        max_new_tokens=24000,
        trust_remote_code=True,
        engine_overrides={
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                torch_dtype="bfloat16",
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_CAUSALLM,
                    "transformers_prompt_style": TransformersPromptStyle.CHAT,
                },
            ),
            VlmEngineType.VLLM: EngineModelConfig(
                extra_config={
                    "enforce_eager": True,
                },
            ),
        },
        api_overrides={
            VlmEngineType.API_OPENAI: ApiModelConfig(
                params={"model": "rednote-hilab/dots.ocr", "max_tokens": 24000}
            ),
            VlmEngineType.API_OLLAMA: ApiModelConfig(
                params={"model": "dots.ocr", "max_tokens": 24000}
            ),
            VlmEngineType.API_LMSTUDIO: ApiModelConfig(
                params={"model": "dots.ocr", "max_tokens": 24000}
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.VLLM,
)

VLM_CONVERT_DOTS_MOCR = StageModelPreset(
    preset_id="dots_mocr",
    name="Dots-MOCR",
    description="dots.mocr multimodal OCR model for document layout parsing with bounding boxes (3B parameters)",
    model_spec=VlmModelSpec(
        name="dots.mocr-3B",
        default_repo_id="rednote-hilab/dots.mocr",
        revision="e539fbb52280393adc081b289ec597430a0f9031",
        prompt=DOTS_LAYOUT_PROMPT,
        response_format=ResponseFormat.DOTS_JSON,
        max_new_tokens=24000,
        trust_remote_code=True,
        engine_overrides={
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                torch_dtype="bfloat16",
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_CAUSALLM,
                    "transformers_prompt_style": TransformersPromptStyle.CHAT,
                },
            ),
            VlmEngineType.VLLM: EngineModelConfig(
                extra_config={
                    "enforce_eager": True,
                },
            ),
        },
        api_overrides={
            VlmEngineType.API_OPENAI: ApiModelConfig(
                params={"model": "rednote-hilab/dots.mocr", "max_tokens": 24000}
            ),
            VlmEngineType.API_OLLAMA: ApiModelConfig(
                params={"model": "dots.mocr", "max_tokens": 24000}
            ),
            VlmEngineType.API_LMSTUDIO: ApiModelConfig(
                params={"model": "dots.mocr", "max_tokens": 24000}
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.VLLM,
)

# -----------------------------------------------------------------------------
# CHART_EXTRACTION PRESETS
# -----------------------------------------------------------------------------

CHART_EXTRACTION_GRANITE_VISION = StageModelPreset(
    preset_id="granite_vision_v3_3",
    name="Granite-Vision-3.3-2B-Chart2CSV",
    description="IBM Granite Vision chart extraction model (3.3-2B preview, CSV output only)",
    model_spec=VlmModelSpec(
        name="Granite-Vision-3.3-2B-chart2csv-preview",
        default_repo_id="ibm-granite/granite-vision-3.3-2b-chart2csv-preview",
        revision="6e1fbaae4604ecc85f4f371416d82154ca49ad67",
        prompt="Convert the information in this chart into a data table in CSV format.",
        response_format=ResponseFormat.PLAINTEXT,
        trust_remote_code=True,
        supported_engines={VlmEngineType.TRANSFORMERS},
        engine_overrides={
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                }
            ),
        },
    ),
    scale=2.0,
    default_engine_type=VlmEngineType.TRANSFORMERS,
    stage_options={"output_format": "granite_vision_chart2csv"},
)

CHART_EXTRACTION_GRANITE_VISION_V4 = StageModelPreset(
    preset_id="granite_vision_v4",
    name="Granite-Vision-4.1-4B",
    description="IBM Granite Vision 4.1-4B chart extraction model (CSV, code, and summary output)",
    model_spec=VlmModelSpec(
        name="Granite-Vision-4.1-4B",
        default_repo_id="ibm-granite/granite-vision-4.1-4b",
        revision="dd48e97503de471803850df70843cf9eb5da8712",
        # The active prompt tokens (<chart2csv>, <chart2summary>, <chart2code>) are
        # assembled at call time from ChartExtractionVlmEngineOptions; this is the
        # default used when no options override is present.
        prompt="<chart2csv>",
        response_format=ResponseFormat.PLAINTEXT,
        trust_remote_code=True,
        supported_engines={
            VlmEngineType.TRANSFORMERS,
            VlmEngineType.MLX,
            VlmEngineType.API_LMSTUDIO,
            VlmEngineType.API_OLLAMA,
            VlmEngineType.API_OPENAI,
        },
        engine_overrides={
            VlmEngineType.TRANSFORMERS: EngineModelConfig(
                torch_dtype="bfloat16",
                extra_config={
                    "transformers_model_type": TransformersModelType.AUTOMODEL_IMAGETEXTTOTEXT,
                },
            ),
            VlmEngineType.MLX: EngineModelConfig(min_engine_version="0.7.0"),
        },
        api_overrides={
            VlmEngineType.API_LMSTUDIO: ApiModelConfig(
                params={"model": "granite-vision-4.1-4b"}
            ),
            VlmEngineType.API_OLLAMA: ApiModelConfig(
                params={"model": "granite-vision-4.1-4b"}
            ),
            VlmEngineType.API_OPENAI: ApiModelConfig(
                params={"model": "granite-vision-4.1-4b"}
            ),
        },
    ),
    # Small chart text needs about 288 dpi; at 144 dpi the model invents values.
    scale=4.0,
    default_engine_type=VlmEngineType.AUTO_INLINE,
    stage_options={"output_format": "granite_vision_charts"},
)

CHART_EXTRACTION_GRANITE_VISION_V4_MLX = StageModelPreset(
    preset_id="granite_vision_v4_mlx",
    name="Granite-Vision-4.1-4B (MLX)",
    description="IBM Granite Vision 4.1-4B chart extraction on Apple Silicon",
    model_spec=CHART_EXTRACTION_GRANITE_VISION_V4.model_spec,
    scale=CHART_EXTRACTION_GRANITE_VISION_V4.scale,
    default_engine_type=VlmEngineType.MLX,
    stage_options=CHART_EXTRACTION_GRANITE_VISION_V4.stage_options,
)
