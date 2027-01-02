# Author: kelexine <https://github.com/kelexine>
"""Execute parsed tool calls (calc, time, timer, cancel_timer) matching native engine semantics."""
from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable

from .calc import CalcError, calculate
from .protocol import Call

_TIMER = re.compile(r"^(\d{1,6})([smh])(?:(\d{1,6})([smh]))?$")
_UNIT_SECS = {"s": 1, "m": 60, "h": 3600}
_UNIT_RANK = {"s": 1, "m": 2, "h": 3}


def format_time_12h(hour: int, minute: int) -> str:
    """Format 24-hour (0..23, 0..59) clock into unpadded 12-hour 'h:MM AM/PM'."""
    period = "AM" if hour < 12 else "PM"
    h12 = hour % 12 or 12
    return f"{h12}:{minute:02d} {period}"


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


def tool_error_for(name: str | None) -> str:
    """Return canonical typed error string (`error:<kind>`) for a failed or ungrounded tool."""
    if name in ("calc", "timer", "cancel_timer"):
        return f"error:{name}"
    return "error:tool"


def execute_call(
    call: Call,
    now: dt.datetime | None = None,
    on_timer: Callable[[int], bool | None] | None = None,
    on_cancel_timer: Callable[[int | None], int | None] | None = None,
) -> str:
    if call.name == "calc":
        try:
            return calculate(call.arg)
        except CalcError as exc:
            return f"error:{exc.code}"
    if call.name == "time":
        t = now or dt.datetime.now()
        return format_time_12h(t.hour, t.minute)
    if call.name == "timer":
        secs = parse_timer_seconds(call.arg)
        if secs is None:
            return "error:timer"
        if on_timer is not None and on_timer(secs) is False:
            return "error:timer"
        return str(secs)
    if call.name == "cancel_timer":
        if call.arg in ("", "all"):
            target: int | None = None
        else:
            target = parse_timer_seconds(call.arg)
            if target is None:
                return "error:cancel_timer"
        if on_cancel_timer is None:
            return "0"
        removed = on_cancel_timer(target)
        if removed is None or removed < 0:
            return "error:cancel_timer"
        return str(removed)
    return "error:tool"
