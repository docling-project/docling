import sys
from types import SimpleNamespace

import pytest

from docling.exceptions import AcceleratorDeviceNotAvailableError
from docling.utils.accelerator_utils import decide_device


def test_decide_device_ignores_non_ascii_cuda_index_digits(monkeypatch):
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1),
        backends=SimpleNamespace(
            cuda=SimpleNamespace(is_built=lambda: True),
            mps=SimpleNamespace(is_available=lambda: False, is_built=lambda: False),
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    with pytest.raises(
        AcceleratorDeviceNotAvailableError, match="Invalid CUDA device format"
    ):
        decide_device("cuda:\u00b2")
