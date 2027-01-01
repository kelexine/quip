#!/usr/bin/env python3
# Author: kelexine <https://github.com/kelexine>
# Purpose: Drive the native Quip engine (Rust or C) over generated prompts and measure
#          tool-call argument accuracy by digit length, repeated-digit runs, phrasing and typos.
"""Measure how reliably Quip copies tool arguments from the user's message.

The model card suite scores 22 hand-written prompts. This harness complements it by sweeping
the dimensions that actually break small models (operand length, runs of identical digits,
phrasing, typos) with a fixed seed so results are comparable across checkpoints.

Examples:
    python scripts/engine_sweep.py --suite calc
    python scripts/engine_sweep.py --suite all --per-cell 20 --json out.json
    python scripts/engine_sweep.py --engine c_engine/quip --sampling default
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quip.tools import CalcError, calculate  # noqa: E402

TOOL_RE = re.compile(r"\[tool (\w+)\((.*?)\) -> (.*?)\]")

OP_SYMBOL = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
OP_WORD = {"add": "plus", "sub": "minus", "mul": "times", "div": "divided by"}

UNIT_FORMS = {
    "s": ["seconds", "second", "secs", "sec"],
    "m": ["minutes", "minute", "mins", "min"],
    "h": ["hours", "hour", "hrs", "hr"],
}
MINUTE_TYPOS = ["munites", "minuts", "minites", "minuetes", "mintues"]
TIMER_NUMBERS = [1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 45, 60, 90, 120]
TIMER_TEMPLATES = [
    "set a timer for {n} {unit}",
    "timer for {n} {unit}",
    "timer {n} {unit}",
    "wake me in {n} {unit}",
]


@dataclass
class Case:
    suite: str
    prompt: str
    tool: str  # expected tool name
    expected: str  # expected argument string
    tags: dict = field(default_factory=dict)
    expect_error: bool = False


@dataclass
class Result:
    case: Case
    reply: str
    called: str | None
    args: str | None
    result: str | None = None

    @property
    def tool_ok(self) -> bool:
        return self.called == self.case.tool

    @property
    def exact(self) -> bool:
        return self.tool_ok and self.args == self.case.expected

    @property
    def outcome(self) -> str:
        """How the turn ended, from the user's point of view.

        correct        right tool and arguments, executed
        overflow       right tool and arguments, intentionally rejected by checked-i64 calc
        refused        wrong arguments, but the grounding guard blocked execution (safe)
        false_refusal  right arguments, but the guard blocked execution anyway
        silent_wrong   wrong tool or arguments, and the tool still ran (unsafe)
        no_tool        no tool call at all
        """
        if self.called is None:
            return "no_tool"
        blocked = self.result == "error"
        if self.exact:
            if not blocked:
                return "correct"
            return "overflow" if self.case.expect_error else "false_refusal"
        return "refused" if blocked else "silent_wrong"


def longest_run(*numbers: int) -> int:
    best = 1
    for n in numbers:
        for _, grp in itertools.groupby(str(n)):
            best = max(best, len(list(grp)))
    return best


def random_operand(rng: random.Random, digits: int, kind: str) -> int:
    if digits == 1:
        return rng.randint(1, 9)
    if kind == "round":  # leading digit followed by zeros: 9000, 90000, ...
        return rng.randint(1, 9) * 10 ** (digits - 1)
    return rng.randint(10 ** (digits - 1), 10**digits - 1)


def calc_cases(rng: random.Random, per_cell: int, max_digits: int) -> list[Case]:
    cases: list[Case] = []
    for digits in range(1, max_digits + 1):
        for op in OP_SYMBOL:
            for kind in ("random", "round"):
                if digits == 1 and kind == "round":
                    continue
                for i in range(per_cell):
                    a = random_operand(rng, digits, kind)
                    b = random_operand(rng, digits, kind)
                    if op == "div" and b == 0:
                        continue
                    style = ("infix", "words")[i % 2]
                    sym, word = OP_SYMBOL[op], OP_WORD[op]
                    expr = f"{a}{sym}{b}"
                    prompt = expr if style == "infix" else f"what is {a} {word} {b}?"
                    try:
                        calculate(expr)
                        expect_error = False
                    except CalcError:
                        expect_error = True
                    cases.append(
                        Case(
                            "calc",
                            prompt,
                            "calc",
                            expr,
                            {
                                "digits": digits,
                                "op": op,
                                "kind": kind,
                                "style": style,
                                "maxrun": longest_run(a, b),
                            },
                            expect_error=expect_error,
                        )
                    )
    return cases


def timer_cases(rng: random.Random, per_cell: int) -> list[Case]:
    cases: list[Case] = []
    for unit, forms in UNIT_FORMS.items():
        for typo in (False, True):
            if typo and unit != "m":
                continue
            for _ in range(per_cell):
                n = rng.choice(TIMER_NUMBERS)
                word = rng.choice(MINUTE_TYPOS if typo else forms)
                template = rng.choice(TIMER_TEMPLATES)
                cases.append(
                    Case(
                        "timer",
                        template.format(n=n, unit=word),
                        "timer",
                        f"{n}{unit}",
                        {"unit": unit, "typo": typo, "word": word},
                    )
                )
    return cases


def run_case(cmd: list[str], case: Case) -> Result:
    proc = subprocess.run(
        [*cmd, "-p", case.prompt], capture_output=True, text=True, timeout=30, check=False
    )
    reply = next(
        (line for line in proc.stdout.splitlines() if line.startswith("Quip:")), proc.stdout.strip()
    )
    match = TOOL_RE.search(reply)
    return Result(
        case,
        reply,
        match.group(1) if match else None,
        match.group(2) if match else None,
        match.group(3) if match else None,
    )


def pct(ok: int, total: int) -> str:
    return f"{100 * ok / total:5.1f}% ({ok}/{total})" if total else "   n/a"


def group_table(results: list[Result], key: str, title: str) -> None:
    buckets: dict = defaultdict(lambda: [0, 0])
    for r in results:
        k = r.case.tags[key]
        buckets[k][1] += 1
        buckets[k][0] += r.exact
    print(f"\n{title}")
    for k in sorted(buckets, key=lambda x: (str(type(x)), x)):
        ok, total = buckets[k]
        print(f"  {str(k):>8}  {pct(ok, total)}")


OUTCOMES = ("correct", "overflow", "refused", "false_refusal", "silent_wrong", "no_tool")


def outcome_summary(results: list[Result]) -> None:
    counts = {name: sum(r.outcome == name for r in results) for name in OUTCOMES}
    print("\nwhat the user actually gets")
    for name in OUTCOMES:
        print(f"  {name:>13}  {pct(counts[name], len(results))}")


def outcome_table(results: list[Result], key: str, title: str) -> None:
    buckets: dict = defaultdict(lambda: defaultdict(int))
    for r in results:
        buckets[r.case.tags[key]][r.outcome] += 1
    print(f"\n{title}")
    print("  " + f"{key:>8}" + "".join(f"{name:>15}" for name in OUTCOMES))
    for k in sorted(buckets, key=lambda x: (str(type(x)), x)):
        row = buckets[k]
        print("  " + f"{k!s:>8}" + "".join(f"{row[name]:>15}" for name in OUTCOMES))


def report_calc(results: list[Result]) -> None:
    print(f"\n=== calc: {len(results)} prompts ===")
    print(f"tool called correctly : {pct(sum(r.tool_ok for r in results), len(results))}")
    print(f"arguments exact       : {pct(sum(r.exact for r in results), len(results))}")
    outcome_summary(results)
    outcome_table(results, "digits", "outcomes by operand digits")
    group_table(results, "digits", "exact arguments by operand digits")
    group_table(results, "maxrun", "exact arguments by longest run of identical digits")
    group_table(results, "kind", "exact arguments: random vs round numbers")
    group_table(results, "op", "exact arguments by operator")
    group_table(results, "style", "exact arguments by phrasing")


def report_timer(results: list[Result]) -> None:
    print(f"\n=== timer: {len(results)} prompts ===")
    print(f"tool called correctly : {pct(sum(r.tool_ok for r in results), len(results))}")
    print(f"arguments exact       : {pct(sum(r.exact for r in results), len(results))}")
    outcome_summary(results)
    outcome_table(results, "unit", "outcomes by unit")
    group_table(results, "unit", "exact arguments by unit")
    group_table(results, "typo", "exact arguments: clean vs typo'd 'minutes'")
    group_table(results, "word", "exact arguments by the unit word used")
    wrong_tools: dict = defaultdict(int)
    for r in results:
        if not r.tool_ok:
            wrong_tools[r.called or "none"] += 1
    if wrong_tools:
        print("\nwrong/no tool called instead of timer:")
        for tool, count in sorted(wrong_tools.items(), key=lambda kv: -kv[1]):
            print(f"  {tool:>8}  {count}")


def show_failures(results: list[Result], limit: int) -> None:
    failures = [r for r in results if not r.exact]
    print(f"\nfirst {min(limit, len(failures))} of {len(failures)} failures:")
    for r in failures[:limit]:
        got = f"{r.called}({r.args}) -> {r.result}" if r.called else "no tool call"
        print(f"  {r.case.prompt!r:42} want {r.case.tool}({r.case.expected})  got {got}  [{r.outcome}]")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--engine", type=Path, default=ROOT / "rust_engine/target/release/quip")
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts/v0.5.0/quip-1m.qbin")
    parser.add_argument("--suite", choices=["calc", "timer", "all"], default="all")
    parser.add_argument("--per-cell", type=int, default=12, help="prompts per sweep cell")
    parser.add_argument("--max-digits", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7, help="prompt generation seed")
    parser.add_argument(
        "--sampling",
        choices=["greedy", "default"],
        default="greedy",
        help="greedy = -t 0; default = engine defaults (temperature 0.5, top-p 0.85)",
    )
    parser.add_argument("--failures", type=int, default=15, help="failures to list per suite")
    parser.add_argument("--json", type=Path, help="write per-prompt results as JSON")
    args = parser.parse_args()

    for path, label in ((args.engine, "engine"), (args.model, "model")):
        if not path.exists():
            print(f"error: {label} not found: {path}", file=sys.stderr)
            return 2

    # No -q: it also hides the inline "[tool name(args) -> result]" trace parsed below.
    cmd = [str(args.engine), "-m", str(args.model)]
    if args.sampling == "greedy":
        cmd += ["-t", "0"]
    else:
        cmd += ["-s", str(args.seed)]

    # One generator per suite: a suite's prompts depend only on --seed and its own options, never
    # on which other suites were selected, so `--suite timer` equals the timer part of `--suite all`.
    suites: dict[str, list[Case]] = {}
    if args.suite in ("calc", "all"):
        suites["calc"] = calc_cases(random.Random(args.seed), args.per_cell, args.max_digits)
    if args.suite in ("timer", "all"):
        suites["timer"] = timer_cases(random.Random(args.seed), args.per_cell * 2)

    everything: list[Result] = []
    for name, cases in suites.items():
        print(f"running {len(cases)} {name} prompts ({args.sampling} sampling) ...", file=sys.stderr)
        results = [run_case(cmd, case) for case in cases]
        everything.extend(results)
        (report_calc if name == "calc" else report_timer)(results)
        show_failures(results, args.failures)

    if args.json:
        payload = [
            {
                **asdict(r.case),
                "reply": r.reply,
                "called": r.called,
                "args": r.args,
                "result": r.result,
                "exact": r.exact,
                "outcome": r.outcome,
            }
            for r in everything
        ]
        args.json.write_text(json.dumps(payload, indent=2))
        print(f"\nwrote {len(payload)} results to {args.json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
