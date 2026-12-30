# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Picture classification must not squeeze wide pictures to a square.

The DocumentFigureClassifier image processor resizes every crop to 224x224.
That resize squeezes a wide picture, for example a signature, to a square.
The engines must fit a picture into the processor input with its aspect
ratio intact before the processor sees it.
"""

import numpy as np
import pytest
from PIL import Image, ImageDraw
from transformers import ViTImageProcessor

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.image_classification_engine_options import (
    TransformersImageClassificationEngineOptions,
)
from docling.datamodel.stage_model_specs import EngineModelConfig
from docling.models.inference_engines.image_classification import (
    ImageClassificationEngineInput,
)
from docling.models.inference_engines.image_classification.transformers_engine import (
    TransformersImageClassificationEngine,
)

_PROCESSOR_SIZE = {"height": 224, "width": 224}


def _picture(width: int, height: int) -> Image.Image:
    image = Image.new("RGB", (width, height), "white")
    ImageDraw.Draw(image).rectangle([0, 0, width - 1, height - 1], fill="black")
    return image


def _engine_with_processor() -> TransformersImageClassificationEngine:
    """Build an engine that has the real preprocessor but no model weights."""
    engine = TransformersImageClassificationEngine(
        options=TransformersImageClassificationEngineOptions(),
        model_config=EngineModelConfig(repo_id="test/picture-classifier"),
        accelerator_options=AcceleratorOptions(),
    )
    engine._processor = ViTImageProcessor(
        size=_PROCESSOR_SIZE,
        do_resize=True,
        do_rescale=True,
        do_normalize=True,
    )
    return engine


def _content_aspect(pixels: np.ndarray) -> float:
    """Return the width/height ratio of the dark content of a CHW tensor."""
    rows, columns = np.where(pixels[0] < 0)
    return (columns.max() - columns.min() + 1) / (rows.max() - rows.min() + 1)


def test_prepare_images_keeps_aspect_ratio_of_wide_picture() -> None:
    engine = _engine_with_processor()
    image = _picture(300, 50)

    prepared = engine._prepare_images([ImageClassificationEngineInput(image=image)])

    assert len(prepared) == 1
    assert prepared[0].size == (224, 224)
    # The picture is centered and the padding is white.
    assert prepared[0].getpixel((0, 0)) == (255, 255, 255)
    pixels = engine._processor(images=prepared, return_tensors="np")["pixel_values"][0]
    # The bare processor turns this 6:1 picture into a square. The prepared
    # picture must keep its shape through the processor.
    assert _content_aspect(pixels) == pytest.approx(image.width / image.height, abs=0.5)


@pytest.mark.parametrize("size", [(300, 300), (50, 300)])
def test_prepare_images_keeps_shape_of_square_and_tall_pictures(
    size: tuple[int, int],
) -> None:
    engine = _engine_with_processor()
    image = _picture(*size)

    prepared = engine._prepare_images([ImageClassificationEngineInput(image=image)])

    assert prepared[0].size == (224, 224)
    pixels = engine._processor(images=prepared, return_tensors="np")["pixel_values"][0]
    assert _content_aspect(pixels) == pytest.approx(image.width / image.height, abs=0.5)
