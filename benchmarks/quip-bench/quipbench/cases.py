# Author: kelexine <https://github.com/kelexine>
"""Held-out evaluation suite (0 exact and 0 numeric-skeleton overlap with training datasets)."""
from __future__ import annotations

import random
from dataclasses import dataclass

from .oracle import render


@dataclass(frozen=True)
class Turn:
    prompt: str
    tool: str | None = None
    arg: str = ""


@dataclass(frozen=True)
class Case:
    category: str
    turns: tuple[Turn, ...]


_CALC_TEMPLATES = (
    ("yo quip, crunch {a} times {b} for me", "{a}*{b}"),
    ("i owe {a} and then another {b}, total?", "{a}+{b}"),
    ("if i take {b} away from {a} what remains", "{a}-{b}"),
    ("divide {a} evenly across {b} shares", "{a}/{b}"),
    ("need the product of {a} and {b} asap", "{a}*{b}"),
    ("hmm {a} plus {b} equals?", "{a}+{b}"),
)

_HAND: dict[str, list[tuple[str, str]]] = {
    "calc_multi_op": [
        ("evaluate 18 - 4 * 3 for me", "18-4*3"),
        ("(81 - 9) / 8 pls", "(81-9)/8"),
        ("crunch 7 * (13 + 29) - 50", "7*(13+29)-50"),
        ("whats 100 / 5 / 2", "100/5/2"),
        ("work out (6+7)*(9-2) asap", "(6+7)*(9-2)"),
        ("crunch 250 + 75 * 4 - 30", "250+75*4-30"),
    ],
    "calc_decimal_negative": [
        ("crunch 2.5 times 4.4 for me", "2.5*4.4"),
        ("figure out 0.75 + 0.5 pls", "0.75+0.5"),
        ("crunch -45 + 18 for me", "-45+18"),
        ("work out 22 / 7 asap", "22/7"),
        ("1 divided by 3 please", "1/3"),
        ("crunch -8 * -9 for me", "-8*-9"),
        ("crunch 19.99 * 3 for me", "19.99*3"),
        ("crunch 5 - 12 for me", "5-12"),
    ],
    "calc_percent": [("crunch 15 percent of 80 for me", "15*80/100")],
    "calc_div_zero": [("can you do 88 / 0", "88/0"), ("share 40 among 0 people", "40/0")],
    "timer": [
        ("yo start a 7 min countdown", "7m"),
        ("nudge my watch after 90 seconds", "90s"),
        ("countdown 12 minutes for my noodles", "12m"),
        ("wake me after 3 hours", "3h"),
        ("gimme 45 secs on the clock", "45s"),
        ("nap timer, 25 minutes", "25m"),
        ("clock 36 hrs for me", "36h"),
        ("tmr 8 mins", "8m"),
        ("start a timmer for 14 minuts", "14m"),
        ("countdown for one and a half hours", "90m"),
        ("timer for a quarter of an hour", "15m"),
        ("time my pour-over for 2 minutes 30 seconds", "150s"),
    ],
    "time": [
        ("mind checking the clock for me", ""),
        ("which hour are we at", ""),
        ("wat time is it rn", ""),
        ("yo time check pls", ""),
        ("how late is it now", ""),
    ],
}

_ABSTAIN: dict[str, list[str]] = {
    "abstain_chat": [
        "good morning sunshine",
        "that build took forever but passed",
        "tell me something funny",
        "are you actually smart?",
        "bye for now",
        "i love rust",
        "you are kind of useless",
        "do you have a nickname",
    ],
    "abstain_knowledge": [
        "who painted the mona lisa",
        "capital of nigeria?",
        "explain plate tectonics",
        "how do i fix a segfault",
    ],
    "abstain_number_trap": [
        "my aunt keeps 3 parrots and 2 turtles",
        "my flight is number 447",
        "i turned 21 last week",
        "route 66 sounds cool",
        "i scored 100 on my test",
        "the meeting took 2 hours",
    ],
    "abstain_unsupported": [
        "raise 2 to the 10th power",
        "find the square root of 144 asap",
        "factorial of 6",
        "17 mod 5",
    ],
}

_MULTI: tuple[list[tuple[str, str | None, str]], ...] = (
    [("crunch 25 times 8 for me", "calc", "25*8"), ("ok knock off 50", "calc", "200-50")],
    [("sum together 340 with 160", "calc", "340+160"), ("quarter it, so over 4", "calc", "500/4")],
    [
        ("what do 13 multiplied by 13 make?", "calc", "13*13"),
        ("now twice that", "calc", "169*2"),
        ("take 38 off that answer", "calc", "338-38"),
    ],
    [("evening, machine", None, ""), ("split 64 across 8 teams", "calc", "64/8")],
    [("hold a 4 min countdown for me", "timer", "4m"), ("nice one, cheers", None, "")],
    [("crunch 1000 minus 1 asap", "calc", "1000-1"), ("wait, what kind of bot are you", None, "")],
)


def build_suite(seed: int = 20261231, per_digits: int = 20) -> list[Case]:
    """Build deterministic held-out suite (229 turns by default)."""
    rng = random.Random(seed)
    cases: list[Case] = []
    for digits in range(1, 9):
        lo, hi = 10 ** (digits - 1), 10**digits - 1
        for i in range(per_digits):
            text, expr = _CALC_TEMPLATES[i % len(_CALC_TEMPLATES)]
            a, b = rng.randint(lo, hi), rng.randint(max(lo, 2), hi)
            turn = Turn(text.format(a=a, b=b), "calc", expr.format(a=a, b=b))
            cases.append(Case(f"calc_{digits}d", (turn,)))
    for category, rows in _HAND.items():
        tool = "calc" if category.startswith("calc") else category
        cases += [Case(category, (Turn(p, tool, a),)) for p, a in rows]
    for category, prompts in _ABSTAIN.items():
        cases += [Case(category, (Turn(p),)) for p in prompts]
    cases += [Case("multi_turn", tuple(Turn(*t) for t in conv)) for conv in _MULTI]
    return cases


def expected_result(turn: Turn) -> str | None:
    """Compute canonical expected tool result string for `turn`."""
    if turn.tool == "calc":
        return render(turn.arg)
    if turn.tool == "timer":
        return str(int(turn.arg[:-1]) * {"s": 1, "m": 60, "h": 3600}[turn.arg[-1]])
    return None
