# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT
"""``__del__`` of VLM stage models must not raise during interpreter shutdown.

At shutdown, module globals such as ``_log`` may already be cleared to ``None``
while the engine's own ``cleanup()`` fails for the same reason.
"""

import importlib

import pytest

from docling.experimental.models.layout_crop_vlm_model import LayoutCropVlmModel
from docling.models.stages.chart_extraction.granite_vision import (
    ChartExtractionVlmEngineModel,
)
from docling.models.stages.code_formula.code_formula_vlm_model import (
    CodeFormulaVlmModel,
)
from docling.models.stages.picture_description.picture_description_vlm_engine_model import (
    PictureDescriptionVlmEngineModel,
)
from docling.models.stages.vlm_convert.vlm_convert_model import VlmConvertModel

MODEL_CLASSES = [
    VlmConvertModel,
    PictureDescriptionVlmEngineModel,
    ChartExtractionVlmEngineModel,
    CodeFormulaVlmModel,
    LayoutCropVlmModel,
]


class _FailingEngine:
    def __init__(self) -> None:
        self.cleanup_calls = 0

    def cleanup(self) -> None:
        self.cleanup_calls += 1
        raise AttributeError("'NoneType' object has no attribute 'info'")


@pytest.mark.parametrize("model_cls", MODEL_CLASSES, ids=lambda c: c.__name__)
def test_del_is_safe_when_module_logger_is_cleared(model_cls, monkeypatch):
    module = importlib.import_module(model_cls.__module__)
    model = model_cls.__new__(model_cls)
    engine = _FailingEngine()
    model.engine = engine
    monkeypatch.setattr(module, "_log", None)

    model.__del__()

    assert engine.cleanup_calls == 1
    model.engine = None


@pytest.mark.parametrize("model_cls", MODEL_CLASSES, ids=lambda c: c.__name__)
def test_del_logs_engine_cleanup_failure(model_cls, caplog):
    model = model_cls.__new__(model_cls)
    model.engine = _FailingEngine()

    with caplog.at_level("WARNING", logger=model_cls.__module__):
        model.__del__()

    assert "Error cleaning up" in caplog.text
    model.engine = None


@pytest.mark.parametrize("model_cls", MODEL_CLASSES, ids=lambda c: c.__name__)
def test_del_without_engine_attribute_does_not_raise(model_cls):
    model = model_cls.__new__(model_cls)

    model.__del__()
