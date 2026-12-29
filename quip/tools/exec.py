# Author: kelexine <https://github.com/kelexine>
"""Execute parsed tool calls (calc, time, timer) matching C engine semantics."""
from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable

from .calc import CalcError, calculate
from .protocol import Call

_TIMER = re.compile(r"^(\d{1,6})([smh])(?:(\d{1,6})([smh]))?$")
_UNIT_SECS = {"s": 1, "m": 60, "h": 3600}
_UNIT_RANK = {"s": 1, "m": 2, "h": 3}


def parse_timer_seconds(arg: str) -> int | None:
    """Parse 1 or 2 strictly descending <n><h|m|s> terms (e.g. '5m', '1h15m', '7m14s')."""
    m = _TIMER.match(arg)
    if not m:
        return None
    n1, u1 = int(m[1]), m[2]
    if n1 < 1:
        return None
    secs = n1 * _UNIT_SECS[u1]
    if m[3] is not None:
        n2, u2 = int(m[3]), m[4]
        if n2 < 1 or _UNIT_RANK[u2] >= _UNIT_RANK[u1]:
            return None
        secs += n2 * _UNIT_SECS[u2]
    return secs


def execute_call(
    call: Call,
    now: dt.datetime | None = None,
    on_timer: Callable[[int], bool | None] | None = None,
) -> str:
    if call.name == "calc":
        try:
            return calculate(call.arg)
        except CalcError:
            return "error"
    if call.name == "time":
        t = now or dt.datetime.now()
        return f"{t.hour:02d}:{t.minute:02d}"
    if call.name == "timer":
        secs = parse_timer_seconds(call.arg)
        if secs is None:
            return "error"
        if on_timer is not None and on_timer(secs) is False:
            return "error"
        return str(secs)
    return "error"
