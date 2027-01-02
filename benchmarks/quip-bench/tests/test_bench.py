# Author: kelexine <https://github.com/kelexine>
"""Unit tests for quipbench oracle, parser, scoring, suite invariants, and 0-overlap enforcement."""
from __future__ import annotations

import os
import unittest

from quipbench.cases import Turn, build_suite
from quipbench.engines import REPO_ROOT
from quipbench.oracle import render
from quipbench.overlap import collect_dataset_index, find_overlaps
from quipbench.runner import Reply, parse_output, run_conversation
from quipbench.score import score, verdict_of
from quipbench.stress import build_stress_cases


class Unit(unittest.TestCase):
    def test_render(self) -> None:
        for expr, want in {
            "22/7": "3.1429",
            "1/3": "0.3333",
            "-1/8": "-0.125",
            "19.99*3": "59.97",
            "5/0": "error:div0",
            "2**3": "error:calc",
        }.items():
            self.assertEqual(render(expr), want, expr)

    def test_parse(self) -> None:
        got = parse_output("x\nYou: Quip: [tool calc((1+2)*3) -> 9] 9. Wow.\nYou: Quip: hi\n")
        self.assertEqual(got, [Reply("calc", "(1+2)*3", "9", "9. Wow."), Reply(None, "", None, "hi")])

    def test_score_and_verdict(self) -> None:
        turn = Turn("p", "timer", "90m")
        s = score("timer", turn, Reply("timer", "5400s", "5400", ""))
        self.assertEqual(s, {"route": True, "strict": False, "e2e": True})
        self.assertEqual(verdict_of("timer", turn, Reply("timer", "5400s", "5400", "")), "ok")
        self.assertEqual(verdict_of("timer", turn, Reply("timer", "1m", "error", "")), "safe")
        self.assertEqual(verdict_of("timer", turn, Reply("timer", "1m", "error:timer", "")), "safe")
        self.assertEqual(verdict_of("timer", turn, Reply("timer", "1m", "60", "")), "WRONG")
        self.assertFalse(score("abstain_chat", Turn("hi"), Reply("time", "", "1", ""))["e2e"])

    def test_compound_timer(self) -> None:
        s = score("timer", Turn("p", "timer", "150s"), Reply("timer", "2m30s", "150", ""))
        self.assertTrue(s["e2e"])

    def test_suite_deterministic_and_unique(self) -> None:
        self.assertEqual(build_suite(), build_suite())
        singles = [c.turns[0].prompt for c in build_suite() if len(c.turns) == 1]
        self.assertEqual(len(singles), len(set(singles)))

    def test_rejects_commands(self) -> None:
        with self.assertRaises(ValueError):
            run_conversation("unused", "unused", ["/quit"])

    def test_zero_dataset_overlap(self) -> None:
        exacts, skels = collect_dataset_index(REPO_ROOT, synthetic_docs=10_000)
        heldout_prompts = [(c.category, t.prompt) for c in build_suite() for t in c.turns]
        stress_prompts = [(cat, t) for cat, turns, _, _ in build_stress_cases() for t in turns]
        for name, prompts in (("heldout", heldout_prompts), ("stress", stress_prompts)):
            ehits, shits = find_overlaps(prompts, exacts, skels)
            self.assertEqual(ehits, [], f"{name} exact overlaps: {ehits[:10]}")
            self.assertEqual(shits, [], f"{name} skeleton overlaps: {shits[:10]}")


@unittest.skipUnless(os.getenv("QUIP_ENGINE") and os.getenv("QUIP_MODEL"), "engine not configured")
class Integration(unittest.TestCase):
    def test_multi_turn(self) -> None:
        out = run_conversation(
            os.environ["QUIP_ENGINE"], os.environ["QUIP_MODEL"], ["what is 3 * 3?", "hi"]
        )
        self.assertEqual((out[0].tool, out[0].result, len(out)), ("calc", "9", 2))
