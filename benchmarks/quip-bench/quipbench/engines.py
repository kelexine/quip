# Author: kelexine <https://github.com/kelexine>
"""Shared repository paths and native engine binary resolution (Rust, C11, Blood)."""
from __future__ import annotations

import os
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = BENCH_ROOT.parent.parent

ENGINE_PATHS: dict[str, Path] = {
    "rust": Path(os.environ.get("QUIP_RUST_BIN", str(REPO_ROOT / "rust_engine/target/release/quip"))),
    "c": Path(os.environ.get("QUIP_C_BIN", str(REPO_ROOT / "c_engine/quip"))),
    "blood": Path(os.environ.get("QUIP_BLOOD_BIN", str(REPO_ROOT / "blood_engine/quip"))),
}
ENGINE_NAMES: tuple[str, ...] = ("rust", "c", "blood")
def _default_model() -> Path:
    env = os.environ.get("QUIP_MODEL")
    if env:
        return Path(env)
    candidates = sorted((REPO_ROOT / "artifacts").glob("v*/quip-1m.qbin"))
    return candidates[-1] if candidates else REPO_ROOT / "artifacts/v0.6.0/quip-1m.qbin"


DEFAULT_MODEL: Path = _default_model()


def resolve_engine(spec: str) -> Path:
    """Resolve an engine alias (`rust`, `c`, `blood`) or explicit filesystem path."""
    key = spec.lower()
    if key in ENGINE_PATHS:
        return ENGINE_PATHS[key]
    return Path(spec)
