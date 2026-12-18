# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from importlib.util import find_spec as _real_find_spec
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
    # The tests fake RapidOCR itself, so the backend runtime it would need
    # is faked too -- otherwise constructing a model for an uninstalled
    # backend (openvino, paddle) fails the runtime check below.
    monkeypatch.setattr(
        "docling.models.stages.ocr.rapid_ocr_model.find_spec",
        lambda name: (
            object()
            if name in {"onnxruntime", "openvino", "paddle", "torch"}
            else _real_find_spec(name)
        ),
    )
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


def test_rapidocr_default_backend_follows_installed_runtime(
    monkeypatch: pytest.MonkeyPatch,
):
    # The default backend is what `auto` would pick: onnxruntime when it is
    # installed, torch otherwise (#5851). The default install ships torch
    # but not onnxruntime, so a static onnxruntime default fails there.
    monkeypatch.setattr(
        "docling.datamodel.pipeline_options.find_spec",
        lambda name: object() if name == "onnxruntime" else None,
    )
    assert RapidOcrOptions().backend == "onnxruntime"

    monkeypatch.setattr(
        "docling.datamodel.pipeline_options.find_spec",
        lambda name: None,
    )
    assert RapidOcrOptions().backend == "torch"


def test_rapidocr_explicit_backend_not_overridden(
    monkeypatch: pytest.MonkeyPatch,
):
    # An explicit backend stays as given even when its runtime is missing;
    # only the default resolves dynamically.
    monkeypatch.setattr(
        "docling.datamodel.pipeline_options.find_spec",
        lambda name: None,
    )
    assert RapidOcrOptions(backend="onnxruntime").backend == "onnxruntime"
    assert RapidOcrOptions(backend="torch").backend == "torch"


def test_rapidocr_missing_backend_runtime_errors_before_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    # With onnxruntime missing, an explicit onnxruntime backend must fail
    # with an ImportError naming the package and the install that provides
    # it -- not with a FileNotFoundError suggesting a weights download that
    # cannot help (#5851).
    monkeypatch.setattr(
        "docling.models.stages.ocr.rapid_ocr_model.find_spec",
        lambda name: None if name == "onnxruntime" else _real_find_spec(name),
    )
    with pytest.raises(ImportError) as exc_info:
        RapidOcrModel(
            enabled=True,
            artifacts_path=tmp_path,
            options=RapidOcrOptions(backend="onnxruntime"),
            accelerator_options=AcceleratorOptions(device="cpu", num_threads=4),
        )
    assert "onnxruntime" in str(exc_info.value)
    assert "docling[rapidocr]" in str(exc_info.value)


def test_rapidocr_default_backend_resolves_artifacts_for_torch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    # With onnxruntime missing, default options resolve to torch, so an
    # empty artifacts_path reports missing *torch* weights (#5851).
    monkeypatch.setattr(
        "docling.datamodel.pipeline_options.find_spec",
        lambda name: None,
    )
    options = RapidOcrOptions()
    assert options.backend == "torch"
    with pytest.raises(FileNotFoundError) as exc_info:
        RapidOcrModel(
            enabled=True,
            artifacts_path=tmp_path,
            options=options,
            accelerator_options=AcceleratorOptions(device="cpu", num_threads=4),
        )
    assert "backend=torch" in str(exc_info.value)
