# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
from typing import List, Optional, Set, Union

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.exceptions import AcceleratorDeviceNotAvailableError

_log = logging.getLogger(__name__)

_HIP_SDPA_KERNEL_ERROR_MARKERS = (
    "hiperrorinvalidimage",
    "device kernel image is invalid",
)

_probed_rocm_devices: Set[str] = set()
_math_sdpa_forced: bool = False


def _reset_sdpa_probe_cache() -> None:
    """Reset the per-process ROCm SDPA probe cache (used in unit tests)."""
    global _math_sdpa_forced
    _probed_rocm_devices.clear()
    _math_sdpa_forced = False


def _is_hip_sdpa_kernel_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in _HIP_SDPA_KERNEL_ERROR_MARKERS)


def _enable_math_sdpa(torch_mod: object) -> None:
    global _math_sdpa_forced
    backends = getattr(torch_mod, "backends", None)
    cuda_backends = getattr(backends, "cuda", None)
    if cuda_backends is not None:
        cuda_backends.enable_flash_sdp(False)
        cuda_backends.enable_mem_efficient_sdp(False)
        cuda_backends.enable_math_sdp(True)
        _math_sdpa_forced = True


def _configure_cuda_sdpa(
    device: str, accelerator_options: Optional[AcceleratorOptions] = None
) -> None:
    """Configure PyTorch SDPA backends safely for a resolved CUDA/ROCm device.

    On AMD ROCm architectures lacking precompiled FlashAttention / Composable-Kernel
    fatbin kernels (such as Strix Halo ``gfx1151``), automatically fall back to
    PyTorch's Math SDPA backend when ``scaled_dot_product_attention`` raises
    ``hipErrorInvalidImage``.

    On NVIDIA CUDA, this is a no-op unless explicitly overridden via
    ``AcceleratorOptions.cuda_use_sdpa_math_fallback``.
    """
    try:
        import torch

        opts = (
            accelerator_options
            if accelerator_options is not None
            else AcceleratorOptions()
        )

        # 1. Explicit user override
        if opts.cuda_use_sdpa_math_fallback is True:
            _enable_math_sdpa(torch)
            _log.info(
                "SDPA: Math backend forced via AcceleratorOptions on '%s' "
                "(flash=False, mem_efficient=False, math=True)",
                device,
            )
            return

        if opts.cuda_use_sdpa_math_fallback is False:
            _log.debug(
                "SDPA: Auto-probe disabled via AcceleratorOptions on '%s'", device
            )
            return

        # 2. Respect explicit FlashAttention-2 selection
        if opts.cuda_use_flash_attention2:
            return

        # 3. Platform guard: only probe AMD ROCm/HIP builds
        is_rocm = (
            hasattr(torch, "version")
            and getattr(torch.version, "hip", None) is not None
        )
        if not is_rocm:
            return

        # 4. Per-device cache guard
        if _math_sdpa_forced or device in _probed_rocm_devices:
            return

        parts = device.split(":")
        device_index = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 0
        arch_name = "unknown"
        try:
            arch_name = getattr(
                torch.cuda.get_device_properties(device_index),
                "gcnArchName",
                "unknown",
            )
        except Exception:
            pass

        probe_dtypes = tuple(
            dt
            for dt in (
                getattr(torch, "float16", None),
                getattr(torch, "bfloat16", None),
                getattr(torch, "float32", None),
            )
            if dt is not None
        )
        try:
            for dtype in probe_dtypes:
                q = torch.zeros((1, 1, 1, 64), device=device, dtype=dtype)
                torch.nn.functional.scaled_dot_product_attention(q, q, q)
            _probed_rocm_devices.add(device)
            _log.debug(
                "ROCm SDPA: Flash/Mem-Efficient kernels verified on %s (%s)",
                device,
                arch_name,
            )
        except Exception as exc:
            if _is_hip_sdpa_kernel_error(exc):
                _enable_math_sdpa(torch)
                _probed_rocm_devices.add(device)
                first_line = (
                    str(exc).splitlines()[0] if str(exc) else type(exc).__name__
                )
                _log.warning(
                    "ROCm SDPA: Device %s (%s) lacks precompiled FlashAttention/Mem-Efficient "
                    "kernels (%s). Falling back to Math SDPA backend.",
                    device,
                    arch_name,
                    first_line,
                )
            else:
                _log.debug(
                    "ROCm SDPA probe on %s returned non-kernel error: %s",
                    device,
                    exc,
                )
    except Exception as exc:
        _log.debug("SDPA configuration skipped on %s: %s", device, exc)


def decide_device(
    accelerator_device: Union[str, AcceleratorDevice],
    supported_devices: Optional[List[AcceleratorDevice]] = None,
    accelerator_options: Optional[AcceleratorOptions] = None,
) -> str:
    r"""
    Resolve the device based on the acceleration options and the available devices in the system.

    Rules:
    1. AUTO: Check for the best available device on the system.
    2. User-defined: Check if the device actually exists, otherwise fall-back to CPU
    """
    import torch

    device = "cpu"

    has_cuda = torch.backends.cuda.is_built() and torch.cuda.is_available()
    has_mps = torch.backends.mps.is_built() and torch.backends.mps.is_available()
    # torch.xpu only exists in builds with Intel XPU support; unlike
    # torch.backends.cuda/mps it is not present on all torch installs.
    has_xpu = hasattr(torch, "xpu") and torch.xpu.is_available()

    if supported_devices is not None:
        if has_cuda and AcceleratorDevice.CUDA not in supported_devices:
            _log.info(
                f"Removing CUDA from available devices because it is not in {supported_devices=}"
            )
            has_cuda = False
        if has_mps and AcceleratorDevice.MPS not in supported_devices:
            _log.info(
                f"Removing MPS from available devices because it is not in {supported_devices=}"
            )
            has_mps = False
        if has_xpu and AcceleratorDevice.XPU not in supported_devices:
            _log.info(
                f"Removing XPU from available devices because it is not in {supported_devices=}"
            )
            has_xpu = False

    if accelerator_device == AcceleratorDevice.AUTO.value:  # Handle 'auto'
        if has_cuda:
            device = "cuda:0"
        elif has_mps:
            device = "mps"
        elif has_xpu:
            device = "xpu"

    elif accelerator_device.startswith("cuda"):
        if (
            supported_devices is not None
            and AcceleratorDevice.CUDA not in supported_devices
        ):
            raise AcceleratorDeviceNotAvailableError(
                f"CUDA is not supported by this model. Supported devices: {[d.value for d in supported_devices]}"
            )

        if has_cuda:
            # if cuda device index specified extract device id
            parts = accelerator_device.split(":")
            if len(parts) == 2 and parts[1].isdigit():
                # select cuda device's id
                cuda_index = int(parts[1])
                if cuda_index < torch.cuda.device_count():
                    device = f"cuda:{cuda_index}"
                else:
                    raise AcceleratorDeviceNotAvailableError(
                        f"CUDA device 'cuda:{cuda_index}' is not available. "
                        f"Available CUDA devices: 0-{torch.cuda.device_count() - 1}"
                    )
            elif len(parts) == 1:  # just "cuda"
                device = "cuda:0"
            else:
                raise AcceleratorDeviceNotAvailableError(
                    f"Invalid CUDA device format '{accelerator_device}'. "
                    f"Use 'cuda' or 'cuda:N' where N is a valid device index."
                )
        else:
            raise AcceleratorDeviceNotAvailableError(
                "CUDA is not available in the system. "
                "Please ensure PyTorch with CUDA support is installed, or use --device auto/cpu."
            )

    elif accelerator_device == AcceleratorDevice.MPS.value:
        if (
            supported_devices is not None
            and AcceleratorDevice.MPS not in supported_devices
        ):
            raise AcceleratorDeviceNotAvailableError(
                f"MPS is not supported by this model. Supported devices: {[d.value for d in supported_devices]}"
            )

        if has_mps:
            device = "mps"
        else:
            raise AcceleratorDeviceNotAvailableError(
                "MPS is not available in the system. "
                "Please ensure you are running on Apple Silicon with MPS support, or use --device auto/cpu."
            )

    elif accelerator_device == AcceleratorDevice.XPU.value:
        if (
            supported_devices is not None
            and AcceleratorDevice.XPU not in supported_devices
        ):
            raise AcceleratorDeviceNotAvailableError(
                f"XPU is not supported by this model. Supported devices: {[d.value for d in supported_devices]}"
            )

        if has_xpu:
            device = "xpu"
        else:
            raise AcceleratorDeviceNotAvailableError(
                "XPU is not available in the system. "
                "Please ensure PyTorch with Intel XPU support is installed, or use --device auto/cpu."
            )

    elif accelerator_device == AcceleratorDevice.CPU.value:
        device = "cpu"

    else:
        raise AcceleratorDeviceNotAvailableError(
            f"Unknown device option '{accelerator_device}'. "
            f"Valid options are: auto, cpu, cuda, mps, xpu, or cuda:N"
        )

    if device.startswith("cuda"):
        _configure_cuda_sdpa(device, accelerator_options=accelerator_options)

    _log.info("Accelerator device: '%s'", device)
    return device
