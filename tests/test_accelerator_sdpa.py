# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Unit tests for ROCm SDPA capability probing and fallback in accelerator_utils."""

import logging
import sys
from types import ModuleType, SimpleNamespace
from typing import Callable, Iterator

import pytest

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.utils.accelerator_utils import _reset_sdpa_probe_cache, decide_device

VERBATIM_GFX1151_HIP_INVALID_IMAGE_MSG = (
    "CUDA error: device kernel image is invalid\n"
    "Search for `hipErrorInvalidImage' in "
    "https://rocm.docs.amd.com/projects/HIP/en/latest/index.html "
    "for more information.\n"
    "Device-side assertion tracking was not enabled by user."
)


class _FakeAcceleratorError(RuntimeError):
    """Stub matching PyTorch's torch.AcceleratorError (RuntimeError subclass)."""


@pytest.fixture(autouse=True)
def _clear_sdpa_cache() -> Iterator[None]:
    _reset_sdpa_probe_cache()
    yield
    _reset_sdpa_probe_cache()


class _SDPARecorder:
    def __init__(self) -> None:
        self.flash: list[bool] = []
        self.mem_efficient: list[bool] = []
        self.math: list[bool] = []
        self.probed_calls: list[tuple[str | None, object]] = []
        self.torch_mod: ModuleType = ModuleType("torch")

    def install(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        hip_version: str | None = None,
        has_cuda: bool = True,
        num_devices: int = 1,
        arch_fn: Callable[[int], str] = lambda idx: "gfx942",
        sdpa_fn: Callable[[SimpleNamespace, SimpleNamespace, SimpleNamespace], object]
        | None = None,
    ) -> ModuleType:
        mod = self.torch_mod
        mod.float16 = "torch.float16"  # type: ignore[attr-defined]
        mod.bfloat16 = "torch.bfloat16"  # type: ignore[attr-defined]
        mod.float32 = "torch.float32"  # type: ignore[attr-defined]
        mod.AcceleratorError = _FakeAcceleratorError  # type: ignore[attr-defined]
        mod.version = SimpleNamespace(hip=hip_version)  # type: ignore[attr-defined]
        mod.backends = SimpleNamespace(  # type: ignore[attr-defined]
            cuda=SimpleNamespace(
                is_built=lambda: has_cuda,
                enable_flash_sdp=lambda enabled: self.flash.append(enabled),
                enable_mem_efficient_sdp=lambda enabled: self.mem_efficient.append(
                    enabled
                ),
                enable_math_sdp=lambda enabled: self.math.append(enabled),
            ),
            mps=SimpleNamespace(
                is_built=lambda: False,
                is_available=lambda: False,
            ),
        )
        mod.cuda = SimpleNamespace(  # type: ignore[attr-defined]
            is_available=lambda: has_cuda,
            device_count=lambda: num_devices,
            get_device_properties=lambda idx: SimpleNamespace(gcnArchName=arch_fn(idx)),
        )
        mod.zeros = lambda shape, device=None, dtype=None: SimpleNamespace(  # type: ignore[attr-defined]
            shape=shape, device=device, dtype=dtype
        )

        def _default_sdpa(
            q: SimpleNamespace, k: SimpleNamespace, v: SimpleNamespace
        ) -> SimpleNamespace:
            self.probed_calls.append((q.device, q.dtype))
            return q

        mod.nn = SimpleNamespace(  # type: ignore[attr-defined]
            functional=SimpleNamespace(
                scaled_dot_product_attention=sdpa_fn or _default_sdpa
            )
        )
        monkeypatch.setitem(sys.modules, "torch", mod)
        return mod


def test_accelerator_options_sdpa_math_fallback_defaults_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DOCLING_CUDA_USE_SDPA_MATH_FALLBACK", raising=False)
    assert AcceleratorOptions().cuda_use_sdpa_math_fallback is None
    assert (
        AcceleratorOptions(cuda_use_sdpa_math_fallback=True).cuda_use_sdpa_math_fallback
        is True
    )
    assert (
        AcceleratorOptions(
            cuda_use_sdpa_math_fallback=False
        ).cuda_use_sdpa_math_fallback
        is False
    )

    monkeypatch.setenv("DOCLING_CUDA_USE_SDPA_MATH_FALLBACK", "true")
    assert AcceleratorOptions().cuda_use_sdpa_math_fallback is True

    monkeypatch.setenv("DOCLING_CUDA_USE_SDPA_MATH_FALLBACK", "0")
    assert AcceleratorOptions().cuda_use_sdpa_math_fallback is False


def test_decide_device_force_math_sdpa_via_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _SDPARecorder()
    recorder.install(monkeypatch, hip_version=None)
    monkeypatch.delenv("DOCLING_CUDA_USE_SDPA_MATH_FALLBACK", raising=False)

    opts = AcceleratorOptions(
        device=AcceleratorDevice.CUDA, cuda_use_sdpa_math_fallback=True
    )
    resolved = decide_device(opts.device, accelerator_options=opts)

    assert resolved == "cuda:0"
    assert recorder.flash == [False]
    assert recorder.mem_efficient == [False]
    assert recorder.math == [True]


def test_decide_device_force_math_sdpa_via_env_without_options_arg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _SDPARecorder()
    recorder.install(monkeypatch, hip_version=None)
    monkeypatch.setenv("DOCLING_CUDA_USE_SDPA_MATH_FALLBACK", "1")

    resolved = decide_device("cuda:0")

    assert resolved == "cuda:0"
    assert recorder.flash == [False]
    assert recorder.mem_efficient == [False]
    assert recorder.math == [True]


def test_decide_device_disable_sdpa_probe_via_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _unexpected_probe(*args: object, **kwargs: object) -> None:
        raise AssertionError(
            "Probe should not run when cuda_use_sdpa_math_fallback=False"
        )

    recorder = _SDPARecorder()
    recorder.install(monkeypatch, hip_version="7.16.26385", sdpa_fn=_unexpected_probe)

    opts = AcceleratorOptions(
        device=AcceleratorDevice.CUDA, cuda_use_sdpa_math_fallback=False
    )
    resolved = decide_device(opts.device, accelerator_options=opts)

    assert resolved == "cuda:0"
    assert recorder.flash == []
    assert recorder.mem_efficient == []
    assert recorder.math == []


def test_decide_device_respects_flash_attention2_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _unexpected_probe(*args: object, **kwargs: object) -> None:
        raise AssertionError(
            "Auto-probe should be skipped when cuda_use_flash_attention2=True"
        )

    recorder = _SDPARecorder()
    recorder.install(monkeypatch, hip_version="7.16.26385", sdpa_fn=_unexpected_probe)
    monkeypatch.delenv("DOCLING_CUDA_USE_SDPA_MATH_FALLBACK", raising=False)

    opts = AcceleratorOptions(
        device=AcceleratorDevice.CUDA, cuda_use_flash_attention2=True
    )
    resolved = decide_device(opts.device, accelerator_options=opts)

    assert resolved == "cuda:0"
    assert recorder.flash == []
    assert recorder.mem_efficient == []
    assert recorder.math == []


def test_decide_device_noop_on_nvidia_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    def _unexpected_probe(*args: object, **kwargs: object) -> None:
        raise AssertionError("Probe should not run on NVIDIA CUDA")

    recorder = _SDPARecorder()
    recorder.install(monkeypatch, hip_version=None, sdpa_fn=_unexpected_probe)
    monkeypatch.delenv("DOCLING_CUDA_USE_SDPA_MATH_FALLBACK", raising=False)

    resolved = decide_device("cuda:0", accelerator_options=AcceleratorOptions())

    assert resolved == "cuda:0"
    assert recorder.flash == []
    assert recorder.mem_efficient == []
    assert recorder.math == []


def test_decide_device_noop_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    def _unexpected_probe(*args: object, **kwargs: object) -> None:
        raise AssertionError("Probe should not run when resolved device is cpu")

    recorder = _SDPARecorder()
    recorder.install(monkeypatch, hip_version="7.16.26385", sdpa_fn=_unexpected_probe)

    opts = AcceleratorOptions(device=AcceleratorDevice.CPU)
    resolved = decide_device(opts.device, accelerator_options=opts)

    assert resolved == "cpu"
    assert recorder.flash == []
    assert recorder.mem_efficient == []
    assert recorder.math == []


def test_decide_device_rocm_healthy_probe_and_caching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _SDPARecorder()
    torch_mod = recorder.install(
        monkeypatch, hip_version="7.16.26385", arch_fn=lambda idx: "gfx942"
    )
    monkeypatch.delenv("DOCLING_CUDA_USE_SDPA_MATH_FALLBACK", raising=False)

    opts = AcceleratorOptions(device="cuda:0")
    assert decide_device(opts.device, accelerator_options=opts) == "cuda:0"
    # Second call on the same device uses the per-device cache without re-probing
    assert decide_device(opts.device, accelerator_options=opts) == "cuda:0"

    assert recorder.probed_calls == [
        ("cuda:0", torch_mod.float16),
        ("cuda:0", torch_mod.bfloat16),
        ("cuda:0", torch_mod.float32),
    ]
    assert recorder.flash == []
    assert recorder.mem_efficient == []
    assert recorder.math == []


def test_decide_device_rocm_fallback_on_verbatim_gfx1151_hip_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _gfx1151_sdpa(
        q: SimpleNamespace, k: SimpleNamespace, v: SimpleNamespace
    ) -> SimpleNamespace:
        if q.dtype == "torch.float32":
            raise _FakeAcceleratorError(VERBATIM_GFX1151_HIP_INVALID_IMAGE_MSG)
        return q

    recorder = _SDPARecorder()
    recorder.install(
        monkeypatch,
        hip_version="7.16.26385",
        arch_fn=lambda idx: "gfx1151",
        sdpa_fn=_gfx1151_sdpa,
    )
    monkeypatch.delenv("DOCLING_CUDA_USE_SDPA_MATH_FALLBACK", raising=False)

    with caplog.at_level(logging.WARNING, logger="docling.utils.accelerator_utils"):
        resolved = decide_device(
            "auto", accelerator_options=AcceleratorOptions(device="auto")
        )

    assert resolved == "cuda:0"
    assert recorder.flash == [False]
    assert recorder.mem_efficient == [False]
    assert recorder.math == [True]
    assert "gfx1151" in caplog.text
    assert "device kernel image is invalid" in caplog.text


def test_decide_device_rocm_ignores_unrelated_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _invalid_arg_sdpa(
        q: SimpleNamespace, k: SimpleNamespace, v: SimpleNamespace
    ) -> SimpleNamespace:
        raise RuntimeError("CUDA error: invalid argument")

    recorder = _SDPARecorder()
    recorder.install(
        monkeypatch,
        hip_version="7.16.26385",
        arch_fn=lambda idx: "gfx1100",
        sdpa_fn=_invalid_arg_sdpa,
    )
    monkeypatch.delenv("DOCLING_CUDA_USE_SDPA_MATH_FALLBACK", raising=False)

    resolved = decide_device("cuda:0", accelerator_options=AcceleratorOptions())

    assert resolved == "cuda:0"
    assert recorder.flash == []
    assert recorder.mem_efficient == []
    assert recorder.math == []


def test_decide_device_rocm_multi_gpu_fallback_on_second_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _mixed_sdpa(
        q: SimpleNamespace, k: SimpleNamespace, v: SimpleNamespace
    ) -> SimpleNamespace:
        if q.device == "cuda:1":
            raise _FakeAcceleratorError(VERBATIM_GFX1151_HIP_INVALID_IMAGE_MSG)
        return q

    recorder = _SDPARecorder()
    recorder.install(
        monkeypatch,
        hip_version="7.16.26385",
        num_devices=2,
        arch_fn=lambda idx: "gfx1100" if idx == 0 else "gfx1151",
        sdpa_fn=_mixed_sdpa,
    )
    monkeypatch.delenv("DOCLING_CUDA_USE_SDPA_MATH_FALLBACK", raising=False)

    assert (
        decide_device("cuda:0", accelerator_options=AcceleratorOptions(device="cuda:0"))
        == "cuda:0"
    )
    assert recorder.flash == []

    assert (
        decide_device("cuda:1", accelerator_options=AcceleratorOptions(device="cuda:1"))
        == "cuda:1"
    )
    assert recorder.flash == [False]
    assert recorder.mem_efficient == [False]
    assert recorder.math == [True]
