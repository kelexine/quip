# Author: kelexine <https://github.com/kelexine>
"""Build the USTM-1 architecture and HybridMuonAdamW optimizer at Quip sizes."""
from __future__ import annotations

from quip.config import QuipConfig

from .vendor.model import CalcSeekConfig, CalcSeekModel
from .vendor.optim import HybridMuonAdamW
from .vendor.quant import set_qat_enabled

__all__ = ["HybridMuonAdamW", "build_model", "set_qat_enabled"]


def build_model(cfg: QuipConfig) -> CalcSeekModel:
    return CalcSeekModel(CalcSeekConfig(
        name="quip-1m", attn_pattern="kda_hybrid", use_rope=False, **vars(cfg)))
