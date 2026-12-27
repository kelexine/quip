# Author: kelexine <https://github.com/kelexine>
"""Atomic checkpoints, so a killed Kaggle session never leaves a torn file."""
from __future__ import annotations

from pathlib import Path

import torch


def save(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load(path: Path, model_config: dict) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["config"] != model_config:
        raise ValueError(f"{path} was trained with a different model config")
    return state
