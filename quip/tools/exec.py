# Author: kelexine <https://github.com/kelexine>
"""Execute parsed tool calls (calc, time, timer) matching C engine semantics."""
from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable

from .calc import CalcError, calculate
from .protocol import Call

_TIMER = re.compile(r"^(\d{1,6})([smh])$")
_UNIT_SECS = {"s": 1, "m": 60, "h": 3600}


def execute_call(
    call: Call,
    now: dt.datetime | None = None,
    on_timer: Callable[[int], bool | None] | None = None,
) -> str:
    if call.name == "calc":
        try:
            return str(calculate(call.arg))
        except CalcError:
            return "error"
    if call.name == "time":
        t = now or dt.datetime.now()
        return f"{t.hour:02d}:{t.minute:02d}"
    if call.name == "timer":
        m = _TIMER.match(call.arg)
        if not m:
            return "error"
        n, unit = int(m[1]), m[2]
        if n < 1:
            return "error"
        secs = n * _UNIT_SECS[unit]
        if on_timer is not None and on_timer(secs) is False:
            return "error"
        return str(secs)
    return "error"
