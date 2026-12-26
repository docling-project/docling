# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from docling_core.types.doc import CoordOrigin
from PIL import Image

from docling.backend.image_backend import ImageDocumentBackend
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import InputFormat, Page
from docling.datamodel.document import ConversionResult, InputDocument
from docling.datamodel.pipeline_options import OcrMode, RapidOcrOptions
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


def _run_rapidocr_cells(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    reader_fn,
    *,
    scale: float = 1.0,
    page_size: tuple[int, int] = (612, 792),
    detect_orientation: bool = False,
):
    """Run RapidOcrModel.__call__ on a blank page with a deterministic reader."""
    import rapidocr

    class FakeRapidOCR:
        def __init__(self, *, params):
            self.params = params

        def __call__(self, image, **kwargs):
            return reader_fn(image, **kwargs)

    monkeypatch.setattr(rapidocr, "RapidOCR", FakeRapidOCR)
    monkeypatch.setattr(
        "docling.models.stages.ocr.rapid_ocr_model.decide_device",
        lambda device: "cpu",
    )
    monkeypatch.setattr(
        "docling.models.stages.ocr.rapid_ocr_model.download_url_with_progress",
        lambda url, *, progress: BytesIO(b"dummy content"),
    )
    artifacts_path = tmp_path / "artifacts"
    options = RapidOcrOptions(
        backend="onnxruntime",
        mode=OcrMode.FULL_PAGE,
        scale=scale,
        detect_orientation=detect_orientation,
    )
    RapidOcrModel.download_models(
        backend=options.backend,
        lang=options.lang[0],
        local_dir=artifacts_path / RapidOcrModel._model_repo_folder,
    )
    model = RapidOcrModel(
        enabled=True,
        artifacts_path=artifacts_path,
        options=options,
        accelerator_options=AcceleratorOptions(device="cpu"),
    )

    image_path = tmp_path / "page.png"
    Image.new("RGB", page_size, "white").save(image_path)
    in_doc = InputDocument(
        path_or_stream=image_path,
        format=InputFormat.IMAGE,
        backend=ImageDocumentBackend,
    )
    conv_res = ConversionResult(input=in_doc)
    assert isinstance(in_doc._backend, ImageDocumentBackend)
    page_backend = in_doc._backend.load_page(0)
    page = Page(page_no=0, size=page_backend.get_size())
    page._backend = page_backend

    list(model(conv_res, [page]))
    assert page.parsed_page is not None
    return page.parsed_page.textline_cells


def test_rapidocr_preserves_slanted_line_angle_and_extent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """All four corners of RapidOCR's quad are kept so slanted lines retain angle and extent."""
    # Exact quadrilateral coordinates reported in #6329 for a +20 deg slanted line,
    # alongside a -20 deg downward-slanted line and a level horizontal line.
    boxes = np.array(
        [
            [[157.0, 641.0], [374.0, 563.0], [380.0, 581.0], [163.0, 658.0]],
            [[163.0, 563.0], [380.0, 641.0], [374.0, 658.0], [157.0, 581.0]],
            [[110.0, 90.0], [410.0, 90.0], [410.0, 108.0], [110.0, 108.0]],
        ],
        dtype=float,
    )
    txts = (
        "A slanted line that climbs to the right",
        "A slanted line that falls to the right",
        "Horizontal body line",
    )
    scores = (0.99, 0.98, 0.99)

    cells = _run_rapidocr_cells(
        monkeypatch,
        tmp_path,
        lambda image, **kwargs: SimpleNamespace(boxes=boxes, txts=txts, scores=scores),
        scale=1.0,
    )
    assert len(cells) == 3

    climbing, falling, level = cells
    assert climbing.rect.coord_origin == CoordOrigin.TOPLEFT
    assert climbing.rect.angle_360 == 20
    assert climbing.rect.width > climbing.rect.height
    climbing_bbox = climbing.rect.to_bounding_box()
    assert (climbing_bbox.l, climbing_bbox.t, climbing_bbox.r, climbing_bbox.b) == (
        157.0,
        563.0,
        380.0,
        658.0,
    )
    assert [(p.x, p.y) for p in climbing.rect.to_polygon()] == [
        (163.0, 658.0),
        (380.0, 581.0),
        (374.0, 563.0),
        (157.0, 641.0),
    ]

    assert falling.rect.angle_360 == 340
    assert falling.rect.width > falling.rect.height
    falling_bbox = falling.rect.to_bounding_box()
    assert (falling_bbox.l, falling_bbox.t, falling_bbox.r, falling_bbox.b) == (
        157.0,
        563.0,
        380.0,
        658.0,
    )

    assert level.rect.angle_360 == 0
    assert level.rect.width == pytest.approx(300.0)
    assert level.rect.height == pytest.approx(18.0)


def test_rapidocr_orients_upright_line_along_its_long_edge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Tall boxes (height >= 1.5 * width) follow RapidOCR's 90-degree crop rotation."""
    boxes = np.array(
        [
            # Left and right margin notes from #6329 (tall upright strips).
            [[32.0, 237.0], [49.0, 237.0], [49.0, 455.0], [32.0, 455.0]],
            [[559.0, 237.0], [578.0, 237.0], [580.0, 483.0], [560.0, 483.0]],
            # Exact 1.5x boundary: height 30 / width 20 = 1.5 -> upright.
            [[100.0, 100.0], [120.0, 100.0], [120.0, 130.0], [100.0, 130.0]],
            # Just below 1.5x boundary: height 29 / width 20 = 1.45 -> horizontal.
            [[200.0, 100.0], [220.0, 100.0], [220.0, 129.0], [200.0, 129.0]],
        ],
        dtype=float,
    )
    txts = (
        "Left margin note",
        "Right margin note",
        "At threshold",
        "Below threshold",
    )
    scores = (0.99, 0.99, 0.99, 0.99)

    cells = _run_rapidocr_cells(
        monkeypatch,
        tmp_path,
        lambda image, **kwargs: SimpleNamespace(boxes=boxes, txts=txts, scores=scores),
        scale=1.0,
    )
    assert len(cells) == 4
    left_note, right_note, at_threshold, below_threshold = cells

    assert left_note.rect.angle_360 == 270
    assert left_note.rect.width == pytest.approx(218.0)
    assert left_note.rect.height == pytest.approx(17.0)
    assert left_note.rect.to_bounding_box().as_tuple() == (32.0, 237.0, 49.0, 455.0)

    assert right_note.rect.angle_360 == 270
    assert right_note.rect.width > right_note.rect.height
    assert right_note.rect.height == pytest.approx(19.0)

    assert at_threshold.rect.angle_360 == 270
    assert at_threshold.rect.width == pytest.approx(30.0)
    assert at_threshold.rect.height == pytest.approx(20.0)

    assert below_threshold.rect.angle_360 == 0
    assert below_threshold.rect.width == pytest.approx(20.0)
    assert below_threshold.rect.height == pytest.approx(29.0)


def test_rapidocr_preserves_slanted_line_angle_with_detect_orientation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """A slanted line found on a 90-degree-turned crop maps back to its true page angle."""
    call_count = 0

    def reader(image, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # Low confidence on the upright pass triggers _read_upright(turn=90).
            return SimpleNamespace(
                boxes=np.array(
                    [
                        [[10.0, 10.0], [50.0, 10.0], [50.0, 20.0], [10.0, 20.0]],
                        [[10.0, 30.0], [50.0, 30.0], [50.0, 40.0], [10.0, 40.0]],
                        [[10.0, 50.0], [50.0, 50.0], [50.0, 60.0], [10.0, 60.0]],
                    ],
                    dtype=float,
                ),
                txts=("a", "b", "c"),
                scores=(0.2, 0.2, 0.2),
            )
        # First retry is turn=90: return 3 confident lines, including a +20 deg slant.
        return SimpleNamespace(
            boxes=np.array(
                [
                    [[100.0, 100.0], [300.0, 100.0], [300.0, 120.0], [100.0, 120.0]],
                    [[100.0, 140.0], [300.0, 140.0], [300.0, 160.0], [100.0, 160.0]],
                    [[157.0, 341.0], [374.0, 263.0], [380.0, 281.0], [163.0, 358.0]],
                ],
                dtype=float,
            ),
            txts=(
                "Confident line one",
                "Confident line two",
                "Slanted line on rotated",
            ),
            scores=(0.95, 0.96, 0.97),
        )

    cells = _run_rapidocr_cells(
        monkeypatch,
        tmp_path,
        reader,
        scale=2.0,
        page_size=(300, 400),
        detect_orientation=True,
    )
    assert len(cells) == 3
    assert cells[0].rect.angle_360 == 90
    assert cells[2].rect.angle_360 == 110
    assert cells[2].rect.width == pytest.approx(230.3 / 2.0, rel=1e-2)
    assert cells[2].rect.height == pytest.approx(18.0 / 2.0, rel=1e-2)


def test_rapidocr_handles_degenerate_zero_width_quad(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Degenerate zero-width or zero-area quadrilaterals do not raise ZeroDivisionError."""
    boxes = np.array(
        [
            [[10.0, 20.0], [10.0, 20.0], [10.0, 40.0], [10.0, 40.0]],
            [[10.0, 20.0], [10.0, 20.0], [10.0, 20.0], [10.0, 20.0]],
        ],
        dtype=float,
    )
    cells = _run_rapidocr_cells(
        monkeypatch,
        tmp_path,
        lambda image, **kwargs: SimpleNamespace(
            boxes=boxes, txts=("thin", "point"), scores=(0.9, 0.9)
        ),
        scale=1.0,
    )
    assert len(cells) == 2
    assert cells[0].rect.height == pytest.approx(0.0)
    assert cells[0].rect.width == pytest.approx(20.0)
    assert cells[1].rect.width == pytest.approx(0.0)
    assert cells[1].rect.height == pytest.approx(0.0)
