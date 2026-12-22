# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import pickle
import zipfile
from io import BytesIO
from pathlib import Path

import pytest

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.pipeline_options import RapidOcrOptions
from docling.models.stages.ocr.rapid_ocr_model import RapidOcrModel

pytestmark = pytest.mark.ml_ocr


def _capture_params(
    monkeypatch: pytest.MonkeyPatch,
    options: RapidOcrOptions,
    artifacts_path: Path,
    resolved_device: str = "cpu",
) -> dict[str, object]:
    """Build a RapidOcrModel with real rapidocr resolution but faked inference
    and downloading, returning the params dict handed to RapidOCR.

    artifacts_path is strictly offline, so the checkpoints are prefetched first.
    """
    import rapidocr

    captured: dict[str, object] = {}

    class FakeRapidOCR:
        def __init__(self, *, params):
            captured["params"] = params

    monkeypatch.setattr(rapidocr, "RapidOCR", FakeRapidOCR)
    monkeypatch.setattr(
        "docling.models.stages.ocr.rapid_ocr_model.decide_device",
        lambda device: resolved_device,
    )
    monkeypatch.setattr(
        "docling.models.stages.ocr.rapid_ocr_model.download_url_with_progress",
        lambda url, *, progress: BytesIO(b"dummy content"),
    )
    RapidOcrModel.download_models(
        backend=options.backend,
        lang=options.lang[0],
        local_dir=artifacts_path / RapidOcrModel._model_repo_folder,
    )

    RapidOcrModel(
        enabled=True,
        artifacts_path=artifacts_path,
        options=options,
        accelerator_options=AcceleratorOptions(device="cpu", num_threads=4),
    )
    return captured["params"]


@pytest.mark.parametrize(
    ("backend", "engine_key"),
    [
        ("onnxruntime", "EngineConfig.onnxruntime.intra_op_num_threads"),
        ("openvino", "EngineConfig.openvino.inference_num_threads"),
        ("paddle", "EngineConfig.paddle.cpu_math_library_num_threads"),
    ],
)
def test_rapidocr_num_threads_propagated_per_engine(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend: str,
    engine_key: str,
):
    params = _capture_params(monkeypatch, RapidOcrOptions(backend=backend), tmp_path)
    # num_threads must reach the engine actually in use, not only ONNXRuntime.
    assert params[engine_key] == 4


@pytest.mark.parametrize("backend", ["onnxruntime", "paddle", "torch"])
def test_rapidocr_gpu_device_uses_cuda_ep_cfg_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend: str,
):
    params = _capture_params(
        monkeypatch,
        RapidOcrOptions(backend=backend),
        tmp_path,
        resolved_device="cuda:2",
    )
    # The GPU device id must use the engine's real key; the legacy top-level
    # `gpu_id` key is not read by RapidOCR (see #3049 for the torch fix).
    assert f"EngineConfig.{backend}.cuda_ep_cfg.device_id" in params
    assert params[f"EngineConfig.{backend}.cuda_ep_cfg.device_id"] == 2
    assert params[f"EngineConfig.{backend}.use_cuda"] is True
    assert f"EngineConfig.{backend}.gpu_id" not in params


def test_rapidocr_pins_explicit_model_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    params = _capture_params(
        monkeypatch, RapidOcrOptions(backend="onnxruntime"), tmp_path
    )
    # Paths are always pinned now, so rapidocr never lazy-resolves models.
    assert params["Det.model_path"] is not None
    assert params["Rec.model_path"] is not None
    assert "Det.lang_type" not in params
    assert "Rec.lang_type" not in params


def _build_torch_model_with_fake_rapidocr(monkeypatch: pytest.MonkeyPatch) -> None:
    import rapidocr

    class FakeRapidOCR:
        def __init__(self, *, params):
            self.params = params

    monkeypatch.setattr(rapidocr, "RapidOCR", FakeRapidOCR)
    monkeypatch.setattr(
        "docling.models.stages.ocr.rapid_ocr_model.decide_device",
        lambda device: "cpu",
    )
    RapidOcrModel(
        enabled=True,
        artifacts_path=None,
        options=RapidOcrOptions(backend="torch"),
        accelerator_options=AcceleratorOptions(device="cpu", num_threads=4),
    )


def _refuse_legacy_weights_only_like_torch_216(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    real_load = torch.load

    def load(f, *args, weights_only=None, **kwargs):
        if weights_only and isinstance(f, (str, Path)) and not zipfile.is_zipfile(f):
            raise pickle.UnpicklingError(
                "Cannot use ``weights_only=True`` with a checkpoint that is not "
                "in the zipfile format"
            )
        return real_load(f, *args, weights_only=weights_only, **kwargs)

    monkeypatch.setattr(torch, "load", load)


def _load_checkpoint_with_rapidocr_loader(monkeypatch, model_path: Path) -> dict:
    import torch
    from rapidocr.inference_engine.pytorch.networks import main as loader_main

    class FakeModel:
        def __init__(self, arch_config):
            self.arch_config = arch_config
            self.state_dict = None

        def load_state_dict(self, state_dict):
            self.state_dict = state_dict

    monkeypatch.setattr(loader_main, "BaseModel", FakeModel)
    loader = loader_main.ModelLoader.__new__(loader_main.ModelLoader)
    model = loader._build_and_load_model({"legacy": {}}, model_path)
    assert isinstance(model, FakeModel)
    return model.state_dict


def test_rapidocr_torch_loads_legacy_checkpoint(monkeypatch, tmp_path: Path) -> None:
    """torch 2.16 rejects legacy .pth RapidOCR models under weights_only=True."""
    import torch

    _refuse_legacy_weights_only_like_torch_216(monkeypatch)
    model_path = tmp_path / "legacy_model.pth"
    expected = {"weight": torch.arange(3.0)}
    torch.save(expected, model_path, _use_new_zipfile_serialization=False)
    assert not zipfile.is_zipfile(model_path)

    _build_torch_model_with_fake_rapidocr(monkeypatch)
    loaded = _load_checkpoint_with_rapidocr_loader(monkeypatch, model_path)

    assert set(loaded) == set(expected)
    assert torch.equal(loaded["weight"], expected["weight"])


def test_rapidocr_torch_loads_zipfile_checkpoint(monkeypatch, tmp_path: Path) -> None:
    import torch

    _refuse_legacy_weights_only_like_torch_216(monkeypatch)
    model_path = tmp_path / "zip_model.pth"
    expected = {"weight": torch.arange(3.0)}
    torch.save(expected, model_path)
    assert zipfile.is_zipfile(model_path)

    _build_torch_model_with_fake_rapidocr(monkeypatch)
    loaded = _load_checkpoint_with_rapidocr_loader(monkeypatch, model_path)

    assert torch.equal(loaded["weight"], expected["weight"])
