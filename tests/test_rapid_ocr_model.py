# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import threading
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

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


@pytest.mark.parametrize(
    ("num_workers", "threads_per_worker"), [(1, 4), (2, 2), (3, 1), (8, 1)]
)
def test_rapidocr_workers_share_the_thread_budget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    num_workers: int,
    threads_per_worker: int,
):
    params = _capture_params(
        monkeypatch, RapidOcrOptions(num_workers=num_workers), tmp_path
    )
    key = "EngineConfig.onnxruntime.intra_op_num_threads"
    assert params[key] == threads_per_worker


def test_rapidocr_num_workers_must_be_positive():
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        RapidOcrOptions(num_workers=0)


def _model_with_fake_readers(
    monkeypatch: pytest.MonkeyPatch, num_workers: int, device: str = "cpu"
) -> tuple[RapidOcrModel, list]:
    import rapidocr

    readers: list = []

    class FakeRapidOCR:
        def __init__(self, *, params):
            self.busy = threading.Lock()
            self.loaded: list[str] = []
            readers.append(self)

        def _load_det_model(self):
            self.loaded.append("det")

        def _load_cls_model(self):
            self.loaded.append("cls")

        def _load_rec_model(self):
            self.loaded.append("rec")

        def __call__(self, image, **kwargs):
            assert self.busy.acquire(blocking=False), "reader used by two threads"
            try:
                all_reading.wait()
            finally:
                self.busy.release()
            text = str(image[0, 0, 0])
            box = [[0, 0], [1, 0], [1, 1], [0, 1]]
            return SimpleNamespace(boxes=np.array([box]), txts=(text,), scores=(1.0,))

    all_reading = threading.Barrier(num_workers, timeout=30)
    monkeypatch.setattr(rapidocr, "RapidOCR", FakeRapidOCR)
    monkeypatch.setattr(
        "docling.models.stages.ocr.rapid_ocr_model.decide_device", lambda _: device
    )
    model = RapidOcrModel(
        enabled=True,
        artifacts_path=None,
        options=RapidOcrOptions(num_workers=num_workers),
        accelerator_options=AcceleratorOptions(device="cpu", num_threads=4),
    )
    return model, readers


def test_rapidocr_workers_use_separate_readers(monkeypatch: pytest.MonkeyPatch):
    model, readers = _model_with_fake_readers(monkeypatch, num_workers=4)
    assert model.num_workers == 4
    # The models are loaded up front, so that workers do not download them at once.
    assert [reader.loaded for reader in readers] == [["det", "cls", "rec"]]

    images = [Image.new("RGB", (4, 4), (value,) * 3) for value in range(20)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        lines = list(executor.map(model._read, images))

    assert [line[0][1] for line in lines] == [str(value) for value in range(20)]
    assert len(readers) == 4


def test_rapidocr_ignores_num_workers_on_cuda(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    model, readers = _model_with_fake_readers(
        monkeypatch, num_workers=4, device="cuda:0"
    )
    assert model.num_workers == 1
    assert len(readers) == 1
    assert "num_workers is only used on the CPU" in caplog.text
