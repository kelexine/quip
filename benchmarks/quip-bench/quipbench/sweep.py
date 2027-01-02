# Author: kelexine <https://github.com/kelexine>
"""Seeded canonical sweep over operand digits, repeated-digit runs, round numbers, phrasing, and timer units."""
from __future__ import annotations

import itertools
import json
import random
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .engines import REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
OUTCOMES = ("correct", "overflow", "refused", "false_refusal", "silent_wrong", "no_tool")


@dataclass
class SweepCase:
    suite: str
    prompt: str
    tool: str
    expected: str
    tags: dict = field(default_factory=dict)
    expect_error: bool = False


@dataclass
class SweepResult:
    case: SweepCase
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
        if self.called is None:
            return "no_tool"
        blocked = bool(self.result and self.result.startswith("error"))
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
    if kind == "round":
        return rng.randint(1, 9) * 10 ** (digits - 1)
    return rng.randint(10 ** (digits - 1), 10**digits - 1)


def calc_cases(rng: random.Random, per_cell: int, max_digits: int) -> list[SweepCase]:
    cases: list[SweepCase] = []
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
                        SweepCase(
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


def timer_cases(rng: random.Random, per_cell: int) -> list[SweepCase]:
    cases: list[SweepCase] = []
    for unit, forms in UNIT_FORMS.items():
        for typo in (False, True):
            if typo and unit != "m":
                continue
            for _ in range(per_cell):
                n = rng.choice(TIMER_NUMBERS)
                word = rng.choice(MINUTE_TYPOS if typo else forms)
                template = rng.choice(TIMER_TEMPLATES)
                cases.append(
                    SweepCase(
                        "timer",
                        template.format(n=n, unit=word),
                        "timer",
                        f"{n}{unit}",
                        {"unit": unit, "typo": typo, "word": word},
                    )
                )
    return cases


def _run_case(cmd: list[str], case: SweepCase) -> SweepResult:
    proc = subprocess.run(
        [*cmd, "-p", case.prompt], capture_output=True, text=True, timeout=30, check=False
    )
    reply = next(
        (line for line in proc.stdout.splitlines() if line.startswith("Quip:")), proc.stdout.strip()
    )
    match = TOOL_RE.search(reply)
    return SweepResult(
        case,
        reply,
        match.group(1) if match else None,
        match.group(2) if match else None,
        match.group(3) if match else None,
    )


def _pct(ok: int, total: int) -> str:
    return f"{100 * ok / total:5.1f}% ({ok}/{total})" if total else "   n/a"


def _group_table(results: list[SweepResult], key: str, title: str) -> None:
    buckets: dict = defaultdict(lambda: [0, 0])
    for r in results:
        k = r.case.tags[key]
        buckets[k][1] += 1
        buckets[k][0] += r.exact
    print(f"\n{title}")
    for k in sorted(buckets, key=lambda x: (str(type(x)), x)):
        ok, total = buckets[k]
        print(f"  {str(k):>8}  {_pct(ok, total)}")


def _outcome_summary(results: list[SweepResult]) -> None:
    counts = {name: sum(r.outcome == name for r in results) for name in OUTCOMES}
    print("\nwhat the user actually gets")
    for name in OUTCOMES:
        print(f"  {name:>13}  {_pct(counts[name], len(results))}")


def _outcome_table(results: list[SweepResult], key: str, title: str) -> None:
    buckets: dict = defaultdict(lambda: defaultdict(int))
    for r in results:
        buckets[r.case.tags[key]][r.outcome] += 1
    print(f"\n{title}")
    print("  " + f"{key:>8}" + "".join(f"{name:>15}" for name in OUTCOMES))
    for k in sorted(buckets, key=lambda x: (str(type(x)), x)):
        row = buckets[k]
        print("  " + f"{k!s:>8}" + "".join(f"{row[name]:>15}" for name in OUTCOMES))


def _report_calc(results: list[SweepResult]) -> None:
    print(f"\n=== calc: {len(results)} prompts ===")
    print(f"tool called correctly : {_pct(sum(r.tool_ok for r in results), len(results))}")
    print(f"arguments exact       : {_pct(sum(r.exact for r in results), len(results))}")
    _outcome_summary(results)
    _outcome_table(results, "digits", "outcomes by operand digits")
    _group_table(results, "digits", "exact arguments by operand digits")
    _group_table(results, "maxrun", "exact arguments by longest run of identical digits")
    _group_table(results, "kind", "exact arguments: random vs round numbers")
    _group_table(results, "op", "exact arguments by operator")
    _group_table(results, "style", "exact arguments by phrasing")


def _report_timer(results: list[SweepResult]) -> None:
    print(f"\n=== timer: {len(results)} prompts ===")
    print(f"tool called correctly : {_pct(sum(r.tool_ok for r in results), len(results))}")
    print(f"arguments exact       : {_pct(sum(r.exact for r in results), len(results))}")
    _outcome_summary(results)
    _outcome_table(results, "unit", "outcomes by unit")
    _group_table(results, "unit", "exact arguments by unit")
    _group_table(results, "typo", "exact arguments: clean vs typo'd 'minutes'")
    _group_table(results, "word", "exact arguments by the unit word used")
    wrong_tools: dict = defaultdict(int)
    for r in results:
        if not r.tool_ok:
            wrong_tools[r.called or "none"] += 1
    if wrong_tools:
        print("\nwrong/no tool called instead of timer:")
        for tool, count in sorted(wrong_tools.items(), key=lambda kv: -kv[1]):
            print(f"  {tool:>8}  {count}")


def _show_failures(results: list[SweepResult], limit: int) -> None:
    failures = [r for r in results if not r.exact]
    print(f"\nfirst {min(limit, len(failures))} of {len(failures)} failures:")
    for r in failures[:limit]:
        got = f"{r.called}({r.args}) -> {r.result}" if r.called else "no tool call"
        print(f"  {r.case.prompt!r:42} want {r.case.tool}({r.case.expected})  got {got}  [{r.outcome}]")


def run_sweep(
    engine: Path,
    model: Path,
    suite: str = "all",
    per_cell: int = 12,
    max_digits: int = 8,
    seed: int = 7,
    sampling: str = "greedy",
    failures: int = 15,
    json_out: Path | None = None,
) -> int:
    """Execute the seeded calc/timer sweep and print grouped tables."""
    cmd = [str(engine), "-m", str(model)]
    cmd += ["-t", "0"] if sampling == "greedy" else ["-s", str(seed)]

    suites: dict[str, list[SweepCase]] = {}
    if suite in ("calc", "all"):
        suites["calc"] = calc_cases(random.Random(seed), per_cell, max_digits)
    if suite in ("timer", "all"):
        suites["timer"] = timer_cases(random.Random(seed), per_cell * 2)

    everything: list[SweepResult] = []
    for name, cases in suites.items():
        print(f"running {len(cases)} {name} prompts ({sampling} sampling) ...", file=sys.stderr)
        results = [_run_case(cmd, case) for case in cases]
        everything.extend(results)
        (_report_calc if name == "calc" else _report_timer)(results)
        _show_failures(results, failures)

    if json_out:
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
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {len(payload)} results to {json_out}", file=sys.stderr)
    return 0
