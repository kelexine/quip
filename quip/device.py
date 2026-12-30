# Author: kelexine <https://github.com/kelexine>
"""TorchTPU device selection and numerical precision helpers."""
from __future__ import annotations

import torch


def tpu_available() -> bool:
    """Return True when TorchTPU registered a TPU accelerator with visible devices."""
    accelerator_api = getattr(torch, "accelerator", None)
    if accelerator_api is None:
        return False
    accelerator = accelerator_api.current_accelerator()
    return (
        accelerator is not None
        and accelerator.type == "tpu"
        and accelerator_api.is_available()
    )


def active_device() -> torch.device:
    """Return the TPU device when available, otherwise CPU for local tests."""
    return torch.device("tpu") if tpu_available() else torch.device("cpu")


def configure_precision(device: torch.device, fp32: bool) -> None:
    """Set TPU matmul precision for bf16 AMP (`high`) or strict fp32 (`highest`)."""
    if device.type != "tpu":
        return
    torch.set_float32_matmul_precision("highest" if fp32 else "high")
