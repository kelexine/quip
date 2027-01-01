# Author: kelexine <https://github.com/kelexine>
"""Pytest integration checks for benchmarks/quip-bench and zero-overlap dataset invariants."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks" / "quip-bench"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from quipbench.cases import Turn, build_suite  # noqa: E402
from quipbench.oracle import render  # noqa: E402
from quipbench.overlap import collect_dataset_index, find_overlaps  # noqa: E402
from quipbench.runner import Reply, parse_output  # noqa: E402
from quipbench.score import score, verdict_of  # noqa: E402
from quipbench.stress import build_stress_cases  # noqa: E402


def test_quipbench_oracle_and_scoring() -> None:
    assert render("22/7") == "3.1429"
    assert render("1000/9000") == "0.1111"
    assert render("5/0") == "error"
    parsed = parse_output("You: Quip: [tool calc((1+2)*3) -> 9] 9. Neat.\nYou: Quip: hi\n")
    assert parsed == [Reply("calc", "(1+2)*3", "9", "9. Neat."), Reply(None, "", None, "hi")]
    turn = Turn("p", "timer", "90m")
    assert score("timer", turn, Reply("timer", "5400s", "5400", "")) == {
        "route": True,
        "strict": False,
        "e2e": True,
    }
    assert verdict_of("timer", turn, Reply("timer", "5400s", "5400", "")) == "ok"
    assert verdict_of("timer", turn, Reply("timer", "1m", "error", "")) == "safe"
    assert verdict_of("timer", turn, Reply("timer", "1m", "60", "")) == "WRONG"


def test_quipbench_zero_dataset_overlap() -> None:
    exacts, skels = collect_dataset_index(REPO_ROOT, synthetic_docs=20_000)
    heldout = [(c.category, t.prompt) for c in build_suite() for t in c.turns]
    stress = [(cat, t) for cat, turns, _, _ in build_stress_cases() for t in turns]
    for name, prompts in (("heldout", heldout), ("stress", stress)):
        ehits, shits = find_overlaps(prompts, exacts, skels)
        assert ehits == [], f"{name} exact overlaps: {ehits[:10]}"
        assert shits == [], f"{name} skeleton overlaps: {shits[:10]}"
