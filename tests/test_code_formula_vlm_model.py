# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging

import pytest
from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
)
from docling_core.types.doc.labels import CodeLanguageLabel
from PIL import Image

from docling.backend.image_backend import ImageDocumentBackend
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import (
    InputFormat,
    ItemAndImageEnrichmentElement,
    Page,
)
from docling.datamodel.document import ConversionResult, InputDocument
from docling.datamodel.pipeline_options import CodeFormulaVlmOptions
from docling.datamodel.vlm_engine_options import (
    ApiVlmEngineOptions,
    TransformersVlmEngineOptions,
)
from docling.models.inference_engines.vlm import (
    BaseVlmEngine,
    VlmEngineInput,
    VlmEngineOutput,
    VlmEngineType,
)
from docling.models.stages.code_formula.code_formula_vlm_model import (
    CodeFormulaVlmModel,
)
from docling.models.utils.generation_utils import TailRepetitionStopper


class _FailingEngine(BaseVlmEngine):
    def initialize(self) -> None:
        self._initialized = True

    def predict_batch(self, input_batch: list[VlmEngineInput]) -> list[VlmEngineOutput]:
        raise RuntimeError("CUDA out of memory")


def test_failed_batch_keeps_the_extracted_text():
    options = CodeFormulaVlmOptions.from_preset("codeformulav2")
    model = CodeFormulaVlmModel(
        enabled=False,
        enable_remote_services=False,
        artifacts_path=None,
        options=options,
        accelerator_options=AcceleratorOptions(),
    )
    model.enabled = True
    model.engine = _FailingEngine(options=options.engine_options)

    doc = DoclingDocument(name="test")
    formula = doc.add_text(label=DocItemLabel.FORMULA, text="E = mc^2")
    code = doc.add_code(text="print('hi')", code_language=CodeLanguageLabel.PYTHON)
    image = Image.new("RGB", (32, 16))
    batch = [
        ItemAndImageEnrichmentElement(item=item, image=image)
        for item in (formula, code)
    ]

    enriched = list(model(doc, batch))

    assert enriched == [formula, code]
    assert formula.text == "E = mc^2"
    assert code.text == "print('hi')"
    assert code.code_language == CodeLanguageLabel.PYTHON


class _ScriptedEngine(BaseVlmEngine):
    """Answers each batch with the given texts and keeps the inputs it was sent."""

    def __init__(self, options, texts: list[str]):
        super().__init__(options)
        self.texts = texts
        self.inputs: list[VlmEngineInput] = []

    def initialize(self) -> None:
        self._initialized = True

    def predict_batch(self, input_batch: list[VlmEngineInput]) -> list[VlmEngineOutput]:
        self.inputs.extend(input_batch)
        return [VlmEngineOutput(text=text) for text in self.texts]


LOOPED = r"A y = \lambda x , \quad ( 9 4 ) " + r"\ " * 300
HEALTHY = r"E = m c ^ { 2 }"


def _enrich(options: CodeFormulaVlmOptions, texts: list[str]):
    """Run the stage on two formulas whose model output is `texts`."""
    model = CodeFormulaVlmModel(
        enabled=False,
        enable_remote_services=False,
        artifacts_path=None,
        options=options,
        accelerator_options=AcceleratorOptions(),
    )
    model.enabled = True
    engine = _ScriptedEngine(options.engine_options, texts)
    model.engine = engine

    doc = DoclingDocument(name="test")
    formulas = [doc.add_text(label=DocItemLabel.FORMULA, text="?") for _ in texts]
    image = Image.new("RGB", (32, 16))
    list(
        model(
            doc,
            [ItemAndImageEnrichmentElement(item=f, image=image) for f in formulas],
        )
    )
    return [f.text for f in formulas], engine.inputs


def _stoppers(engine_input: VlmEngineInput) -> list:
    return engine_input.extra_generation_config.get("custom_stopping_criteria", [])


def test_a_looping_formula_is_cut_back_and_its_neighbour_kept():
    options = CodeFormulaVlmOptions.from_preset("codeformulav2")

    texts, inputs = _enrich(options, [LOOPED, HEALTHY])

    assert texts == [r"A y = \lambda x , \quad ( 9 4 )", HEALTHY]
    assert all(
        any(isinstance(s, TailRepetitionStopper) for s in _stoppers(engine_input))
        for engine_input in inputs
    )


def test_api_engines_are_not_sent_a_stopper_but_their_output_is_cleaned():
    """A stopper would switch the API engine to a streaming request."""
    options = CodeFormulaVlmOptions.from_preset(
        "codeformulav2",
        engine_options=ApiVlmEngineOptions(engine_type=VlmEngineType.API),
    )

    texts, inputs = _enrich(options, [LOOPED, HEALTHY])

    assert texts == [r"A y = \lambda x , \quad ( 9 4 )", HEALTHY]
    assert all(_stoppers(engine_input) == [] for engine_input in inputs)


def test_repetition_handling_can_be_turned_off():
    options = CodeFormulaVlmOptions.from_preset(
        "codeformulav2", stop_on_repetition=False
    )

    texts, inputs = _enrich(options, [LOOPED, HEALTHY])

    assert texts == [LOOPED, HEALTHY]
    assert all(_stoppers(engine_input) == [] for engine_input in inputs)


@pytest.mark.parametrize("expansion_factor", [0.0, 0.08, 0.18])
def test_the_crop_margin_follows_the_option(tmp_path, expansion_factor):
    page_path = tmp_path / "page.png"
    Image.new("RGB", (600, 400), "white").save(page_path)
    in_doc = InputDocument(
        path_or_stream=page_path,
        format=InputFormat.IMAGE,
        backend=ImageDocumentBackend,
    )
    conv_res = ConversionResult(input=in_doc)
    page_backend = in_doc._backend.load_page(0)
    page = Page(page_no=1, size=page_backend.get_size())
    page._backend = page_backend
    conv_res.pages = [page]

    formula = conv_res.document.add_text(
        label=DocItemLabel.FORMULA,
        text="x",
        prov=ProvenanceItem(
            page_no=1,
            bbox=BoundingBox(
                l=100, t=300, r=500, b=250, coord_origin=CoordOrigin.BOTTOMLEFT
            ),
            charspan=(0, 1),
        ),
    )
    options = CodeFormulaVlmOptions.from_preset(
        "codeformulav2", expansion_factor=expansion_factor
    )
    model = CodeFormulaVlmModel(
        enabled=False,
        enable_remote_services=False,
        artifacts_path=None,
        options=options,
        accelerator_options=AcceleratorOptions(),
    )
    model.enabled = True

    element = model.prepare_element(conv_res, formula)

    assert element is not None
    width, height = element.image.size
    scale = model.images_scale
    assert width == pytest.approx(400 * (1 + 2 * expansion_factor) * scale, abs=2)
    assert height == pytest.approx(50 * (1 + 2 * expansion_factor) * scale, abs=2)


@pytest.mark.parametrize("preset", ["codeformulav2", "granite_docling"])
def test_transformers_preset_forwards_channels_last_for_narrow_crop_batches(
    preset, caplog
):
    from transformers.models.idefics3.image_processing_idefics3 import (
        Idefics3ImageProcessor,
    )

    options = CodeFormulaVlmOptions.from_preset(
        preset,
        engine_options=TransformersVlmEngineOptions(),
    )
    model = CodeFormulaVlmModel(
        enabled=False,
        enable_remote_services=False,
        artifacts_path=None,
        options=options,
        accelerator_options=AcceleratorOptions(),
    )
    model.enabled = True
    engine = _ScriptedEngine(options.engine_options, ["a", "b"])
    model.engine = engine

    doc = DoclingDocument(name="narrow-batch")
    narrow_formula = doc.add_text(label=DocItemLabel.FORMULA, text="1")
    regular_formula = doc.add_text(label=DocItemLabel.FORMULA, text="2")
    batch = [
        ItemAndImageEnrichmentElement(
            item=narrow_formula, image=Image.new("RGB", (10, 1))
        ),
        ItemAndImageEnrichmentElement(
            item=regular_formula, image=Image.new("RGB", (100, 26))
        ),
    ]

    enriched = list(model(doc, batch))

    assert [item.text for item in enriched] == ["a", "b"]
    processor_kwargs = engine.inputs[0].extra_generation_config.get(
        "extra_processor_kwargs", {}
    )
    assert processor_kwargs.get("input_data_format") == "channels_last"

    image_processor = Idefics3ImageProcessor()
    with caplog.at_level(logging.WARNING, logger="transformers"):
        processed = image_processor(
            images=[[engine_input.image] for engine_input in engine.inputs],
            return_tensors="pt",
            **processor_kwargs,
        )
    assert processed["pixel_values"].shape[0] == 2
    assert "channel dimension is ambiguous" not in caplog.text


def test_prepare_element_skips_degenerate_or_missing_crops(tmp_path):
    page_path = tmp_path / "page.png"
    Image.new("RGB", (600, 400), "white").save(page_path)
    in_doc = InputDocument(
        path_or_stream=page_path,
        format=InputFormat.IMAGE,
        backend=ImageDocumentBackend,
    )
    conv_res = ConversionResult(input=in_doc)
    page_backend = in_doc._backend.load_page(0)
    page = Page(page_no=1, size=page_backend.get_size())
    page._backend = page_backend
    conv_res.pages = [page]

    no_prov = conv_res.document.add_text(label=DocItemLabel.FORMULA, text="no-prov")
    zero_height = conv_res.document.add_text(
        label=DocItemLabel.FORMULA,
        text="zero-h",
        prov=ProvenanceItem(
            page_no=1,
            bbox=BoundingBox(
                l=100, t=250, r=300, b=250, coord_origin=CoordOrigin.BOTTOMLEFT
            ),
            charspan=(0, 1),
        ),
    )
    zero_width = conv_res.document.add_text(
        label=DocItemLabel.FORMULA,
        text="zero-w",
        prov=ProvenanceItem(
            page_no=1,
            bbox=BoundingBox(
                l=100, t=300, r=100, b=250, coord_origin=CoordOrigin.BOTTOMLEFT
            ),
            charspan=(0, 1),
        ),
    )
    missing_page = conv_res.document.add_text(
        label=DocItemLabel.FORMULA,
        text="bad-page",
        prov=ProvenanceItem(
            page_no=99,
            bbox=BoundingBox(
                l=100, t=300, r=300, b=250, coord_origin=CoordOrigin.BOTTOMLEFT
            ),
            charspan=(0, 1),
        ),
    )
    valid = conv_res.document.add_text(
        label=DocItemLabel.FORMULA,
        text="valid",
        prov=ProvenanceItem(
            page_no=1,
            bbox=BoundingBox(
                l=100, t=300, r=300, b=250, coord_origin=CoordOrigin.BOTTOMLEFT
            ),
            charspan=(0, 1),
        ),
    )

    options = CodeFormulaVlmOptions.from_preset("codeformulav2")
    model = CodeFormulaVlmModel(
        enabled=False,
        enable_remote_services=False,
        artifacts_path=None,
        options=options,
        accelerator_options=AcceleratorOptions(),
    )
    model.enabled = True

    assert model.prepare_element(conv_res, no_prov) is None
    assert model.prepare_element(conv_res, zero_height) is None
    assert model.prepare_element(conv_res, zero_width) is None
    assert model.prepare_element(conv_res, missing_page) is None
    prepared_valid = model.prepare_element(conv_res, valid)
    assert prepared_valid is not None
    assert prepared_valid.image.width > 0 and prepared_valid.image.height > 0


def test_non_rgb_pil_crops_are_normalized_to_rgb():
    options = CodeFormulaVlmOptions.from_preset("codeformulav2")
    model = CodeFormulaVlmModel(
        enabled=False,
        enable_remote_services=False,
        artifacts_path=None,
        options=options,
        accelerator_options=AcceleratorOptions(),
    )
    model.enabled = True
    engine = _ScriptedEngine(options.engine_options, ["gray", "la", "rgba", "pal"])
    model.engine = engine

    doc = DoclingDocument(name="non-rgb-crops")
    items = [doc.add_text(label=DocItemLabel.FORMULA, text=str(i)) for i in range(4)]
    images = [
        Image.new("L", (32, 16), 200),
        Image.new("LA", (32, 16), (200, 128)),
        Image.new("RGBA", (32, 16), (200, 100, 50, 128)),
        Image.new("P", (32, 16)),
    ]
    batch = [
        ItemAndImageEnrichmentElement(item=item, image=image)
        for item, image in zip(items, images)
    ]

    enriched = list(model(doc, batch))

    assert [item.text for item in enriched] == ["gray", "la", "rgba", "pal"]
    assert all(
        isinstance(inp.image, Image.Image) and inp.image.mode == "RGB"
        for inp in engine.inputs
    )


def test_auto_inline_engine_resolves_transformers_extra_processor_kwargs():
    from docling.datamodel.vlm_engine_options import AutoInlineVlmEngineOptions
    from docling.models.inference_engines.vlm.auto_inline_engine import (
        AutoInlineVlmEngine,
    )

    options = CodeFormulaVlmOptions.from_preset("codeformulav2")
    model = CodeFormulaVlmModel(
        enabled=False,
        enable_remote_services=False,
        artifacts_path=None,
        options=options,
        accelerator_options=AcceleratorOptions(),
    )
    model.enabled = True

    auto_engine = AutoInlineVlmEngine(
        options=AutoInlineVlmEngineOptions(),
        accelerator_options=AcceleratorOptions(),
        artifacts_path=None,
        model_spec=None,
    )
    scripted = _ScriptedEngine(options.engine_options, ["f1", "f2"])
    auto_engine.selected_engine_type = VlmEngineType.TRANSFORMERS
    auto_engine.actual_engine = scripted
    auto_engine._initialized = True
    model.engine = auto_engine

    doc = DoclingDocument(name="auto-inline")
    f1 = doc.add_text(label=DocItemLabel.FORMULA, text="1")
    f2 = doc.add_text(label=DocItemLabel.FORMULA, text="2")
    batch = [
        ItemAndImageEnrichmentElement(item=f1, image=Image.new("RGB", (10, 1))),
        ItemAndImageEnrichmentElement(item=f2, image=Image.new("RGB", (100, 26))),
    ]

    enriched = list(model(doc, batch))

    assert [item.text for item in enriched] == ["f1", "f2"]
    assert len(scripted.inputs) == 2
    assert (
        scripted.inputs[0].extra_generation_config
        is not scripted.inputs[1].extra_generation_config
    )
    assert scripted.inputs[0].extra_generation_config["extra_processor_kwargs"] == {
        "input_data_format": "channels_last"
    }


def test_legacy_code_formula_model_normalizes_images_and_passes_channels_last():
    import torch

    from docling.models.stages.code_formula.code_formula_model import (
        CodeFormulaModel,
        CodeFormulaModelOptions,
    )

    class _FakeInputs(dict):
        def __init__(self) -> None:
            super().__init__(input_ids=torch.zeros((2, 3), dtype=torch.long))
            self.input_ids = self["input_ids"]

        def to(self, device):
            return self

    class _RecordingProcessor:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def apply_chat_template(self, messages, add_generation_prompt: bool = True):
            return "<prompt>"

        def __call__(self, **kwargs):
            self.calls.append(kwargs)
            return _FakeInputs()

        def batch_decode(self, token_ids, skip_special_tokens: bool = False):
            return ["x + y<end_of_utterance>", "z<end_of_utterance>"]

    class _FakeModel:
        def generate(self, **kwargs):
            return torch.zeros((2, 6), dtype=torch.long)

    model = CodeFormulaModel(
        enabled=False,
        artifacts_path=None,
        options=CodeFormulaModelOptions(),
        accelerator_options=AcceleratorOptions(),
    )
    model.enabled = True
    model.device = "cpu"
    model._model_max_length = 16
    processor = _RecordingProcessor()
    model._processor = processor
    model._model = _FakeModel()

    doc = DoclingDocument(name="legacy")
    f1 = doc.add_text(label=DocItemLabel.FORMULA, text="1")
    f2 = doc.add_text(label=DocItemLabel.FORMULA, text="2")
    batch = [
        ItemAndImageEnrichmentElement(item=f1, image=Image.new("L", (10, 1))),
        ItemAndImageEnrichmentElement(item=f2, image=Image.new("RGBA", (100, 26))),
    ]

    enriched = list(model(doc, batch))

    assert [item.text for item in enriched] == ["x + y", "z"]
    assert len(processor.calls) == 1
    assert processor.calls[0]["input_data_format"] == "channels_last"
    assert all(img.mode == "RGB" for img in processor.calls[0]["images"])


def test_code_formula_vlm_preserves_explicit_input_data_format_and_skips_api_engine():
    from docling.datamodel.vlm_engine_options import ApiVlmEngineOptions

    options = CodeFormulaVlmOptions.from_preset(
        "granite_docling",
        engine_options=TransformersVlmEngineOptions(),
    )
    override = options.model_spec.engine_overrides.get(VlmEngineType.TRANSFORMERS)
    assert override is not None
    override.extra_config["extra_processor_kwargs"] = {
        "input_data_format": "channels_first"
    }
    model = CodeFormulaVlmModel(
        enabled=False,
        enable_remote_services=False,
        artifacts_path=None,
        options=options,
        accelerator_options=AcceleratorOptions(),
    )
    model.enabled = True
    engine = _ScriptedEngine(options.engine_options, ["ok"])
    model.engine = engine

    doc = DoclingDocument(name="explicit-override")
    item = doc.add_text(label=DocItemLabel.FORMULA, text="1")
    list(
        model(
            doc,
            [ItemAndImageEnrichmentElement(item=item, image=Image.new("RGB", (10, 1)))],
        )
    )
    assert (
        engine.inputs[0].extra_generation_config["extra_processor_kwargs"][
            "input_data_format"
        ]
        == "channels_first"
    )

    api_options = CodeFormulaVlmOptions.from_preset(
        "codeformulav2",
        engine_options=ApiVlmEngineOptions(
            runtime_type=VlmEngineType.API,
            url="http://localhost:8000/v1/chat/completions",
        ),
    )
    api_model = CodeFormulaVlmModel(
        enabled=False,
        enable_remote_services=True,
        artifacts_path=None,
        options=api_options,
        accelerator_options=AcceleratorOptions(),
    )
    api_model.enabled = True
    api_engine = _ScriptedEngine(api_options.engine_options, ["api-ok"])
    api_model.engine = api_engine
    list(
        api_model(
            doc,
            [ItemAndImageEnrichmentElement(item=item, image=Image.new("RGB", (10, 1)))],
        )
    )
    assert "extra_processor_kwargs" not in api_engine.inputs[0].extra_generation_config
