# Author: kelexine <https://github.com/kelexine>
"""Unified benchmark and evaluation engine for Quip-1M."""
from __future__ import annotations

from .cases import Case, Turn, build_suite, expected_result
from .engines import DEFAULT_MODEL, ENGINE_NAMES, resolve_engine
from .oracle import evaluate, render
from .runner import Reply, parse_output, run_conversation
from .score import score, verdict_of

__all__ = [
    "Case",
    "DEFAULT_MODEL",
    "ENGINE_NAMES",
    "Reply",
    "Turn",
    "build_suite",
    "evaluate",
    "expected_result",
    "parse_output",
    "render",
    "resolve_engine",
    "run_conversation",
    "score",
    "verdict_of",
]
