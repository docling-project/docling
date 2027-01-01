# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import sys
from types import SimpleNamespace

import pytest

from docling.exceptions import AcceleratorDeviceNotAvailableError
from docling.utils.accelerator_utils import decide_device


def _make_fake_torch(
    *,
    cuda_available: bool = True,
    cuda_device_count: int = 2,
    mps_available: bool = False,
    xpu_available: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        backends=SimpleNamespace(
            cuda=SimpleNamespace(is_built=lambda: cuda_available),
            mps=SimpleNamespace(is_built=lambda: mps_available),
        ),
        cuda=SimpleNamespace(
            is_available=lambda: cuda_available,
            device_count=lambda: cuda_device_count,
        ),
        mps=SimpleNamespace(is_available=lambda: mps_available),
        xpu=SimpleNamespace(is_available=lambda: xpu_available),
    )


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ("cuda", "cuda:0"),
        ("cuda:0", "cuda:0"),
        ("cuda:1", "cuda:1"),
    ],
)
def test_decide_device_valid_cuda(
    monkeypatch: pytest.MonkeyPatch, device: str, expected: str
) -> None:
    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch())
    assert decide_device(device) == expected


@pytest.mark.parametrize("device", ["cudax", "cuda0", "cudafoo:0"])
def test_decide_device_rejects_malformed_cuda_prefix(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch())
    with pytest.raises(
        AcceleratorDeviceNotAvailableError, match="Unknown device option"
    ):
        decide_device(device)


@pytest.mark.parametrize("device", ["cuda:²", "cuda:abc", "cuda:"])
def test_decide_device_rejects_invalid_cuda_index(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch())
    with pytest.raises(
        AcceleratorDeviceNotAvailableError, match="Invalid CUDA device format"
    ):
        decide_device(device)
