# Author: kelexine <https://github.com/kelexine>
"""Score one turn: routing, strict/value argument match, end-to-end correctness, and safe/wrong verdict."""
from __future__ import annotations

import re

from .cases import Turn, expected_result
from .oracle import evaluate
from .runner import Reply

_SECONDS = {"s": 1, "m": 60, "h": 3600}
_TIME_12H = re.compile(r"^(?:1[0-2]|[1-9]):[0-5]\d [AP]M$")


def parse_timer_seconds(arg: str) -> int:
    """Parse single or compound timer arg (`90m`, `1h30m`, `2m30s`) into total seconds."""
    if not re.fullmatch(r"(\d+[hms])+", arg):
        raise ValueError(arg)
    return sum(int(n) * _SECONDS[u] for n, u in re.findall(r"(\d+)([hms])", arg))


def _same_value(tool: str, got: str, want: str) -> bool:
    try:
        if tool == "calc":
            try:
                return evaluate(got) == evaluate(want)
            except ZeroDivisionError:
                return got.replace(" ", "") == want
        if tool == "timer":
            return parse_timer_seconds(got) == parse_timer_seconds(want)
        if tool == "cancel_timer":
            g = "all" if got in ("", "all") else got
            w = "all" if want in ("", "all") else want
            if g == "all" or w == "all":
                return g == w
            return parse_timer_seconds(g) == parse_timer_seconds(w)
        return got == want
    except (ValueError, KeyError, IndexError, ZeroDivisionError):
        return False


def _is_error(result: str | None) -> bool:
    return bool(result and result.startswith("error"))


def score(category: str, turn: Turn, reply: Reply) -> dict[str, bool]:
    """Compute route, strict argument match, and end-to-end correctness for a held-out turn."""
    if turn.tool is None:
        ok = reply.tool is None or _is_error(reply.result)
        if category != "abstain_unsupported":
            ok = reply.tool is None
        return {"route": ok, "strict": ok, "e2e": ok}
    route = reply.tool == turn.tool
    strict = route and reply.arg.replace(" ", "") == turn.arg
    value = route and _same_value(turn.tool, reply.arg, turn.arg)
    want = expected_result(turn)
    if turn.tool == "time":
        e2e = value and bool(reply.result and _TIME_12H.fullmatch(reply.result))
    else:
        e2e = value and (want is None or reply.result == want)
    if e2e and turn.tool == "calc" and not _is_error(want):
        e2e = want in reply.text
    return {"route": route, "strict": strict, "e2e": e2e}


def verdict_of(category: str, turn: Turn, reply: Reply) -> str:
    """Classify a turn into `ok`, `safe` (abstained/errored without wrong value), or `WRONG`."""
    s = score(category, turn, reply)
    if s["e2e"]:
        return "ok"
    ran = reply.tool is not None and not _is_error(reply.result)
    if turn.tool is None:
        return "WRONG" if ran else "ok"
    return "safe" if not ran else "WRONG"
