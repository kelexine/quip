# Author: kelexine <https://github.com/kelexine>
"""<|u|>msg<|a|><|t|>name arg<|r|>result<|a|>reply<|e|>"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

SPECIALS = ("<|pad|>", "<|bos|>", "<|e|>", "<|u|>", "<|a|>", "<|t|>", "<|r|>")
TOOLS = ("calc", "time", "timer", "cancel_timer")

_NUM_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?|\d+(?:\.\d+)?")
_COMMA_NUM_RUN_RE = re.compile(r"\d+(?:,\d+)+")
_THOUSANDS_GROUP_RE = re.compile(r"^\d{1,3}(?:,\d{3})+$")
_UNICODE_NORM_TABLE = str.maketrans({
    "\u00d7": "*",
    "\u00f7": "/",
    "\u2212": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
})


def _strip_thousands_commas(match: re.Match[str]) -> str:
    tok = match.group(0)
    if match.start() > 0 and match.string[match.start() - 1] == ".":
        return tok
    return tok.replace(",", "") if _THOUSANDS_GROUP_RE.match(tok) else tok


def normalize_input(text: str) -> str:
    """Normalize Unicode math operators/quotes to ASCII and strip thousands commas in digit groups."""
    return _COMMA_NUM_RUN_RE.sub(_strip_thousands_commas, text.translate(_UNICODE_NORM_TABLE))
_WORD_RE = re.compile(r"[a-zA-Z]+")
_TIMER_ARG_RE = re.compile(r"^(\d{1,6})([smh])(?:(\d{1,6})([smh]))?$")
_TIMER_UNIT_RANK = {"s": 1, "m": 2, "h": 3}
_HALF_DEC_RE = re.compile(r"(?<!\d)(\d+)\.5(?![\d.])")
_WORD_NUMS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100",
    "thousand": "1000", "million": "1000000",
}


def _edit_dist(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _word_matches_unit(w: str, unit: str) -> bool:
    if unit == "s":
        return w in ("sec", "secs") or (
            5 <= len(w) <= 9 and w[0] == "s"
            and (_edit_dist(w, "second") <= 2 or _edit_dist(w, "seconds") <= 2)
        )
    if unit == "m":
        return w in ("min", "mins") or (
            5 <= len(w) <= 9 and w[0] == "m"
            and (_edit_dist(w, "minute") <= 2 or _edit_dist(w, "minutes") <= 2)
        )
    if unit == "h":
        if w in ("hr", "hrs"):
            return True
        if not (3 <= len(w) <= 7 and w[0] == "h" and ("o" in w or "u" in w)):
            return False
        d = min(_edit_dist(w, "hour"), _edit_dist(w, "hours"))
        return d <= (2 if "r" in w else 1)
    return False


def _timer_unit_direct(user_msg: str, unit: str) -> bool:
    if re.search(rf"\d+{unit}(?![a-zA-Z])", user_msg, re.IGNORECASE):
        return True
    return any(_word_matches_unit(w.lower(), unit) for w in _WORD_RE.findall(user_msg))


def _timer_unit_grounded(user_msg: str, unit: str) -> bool:
    if _timer_unit_direct(user_msg, unit):
        return True
    words = {w.lower() for w in _WORD_RE.findall(user_msg)}
    has_h = _timer_unit_direct(user_msg, "h")
    has_m = _timer_unit_direct(user_msg, "m")
    has_half_dec = bool(_HALF_DEC_RE.search(user_msg))
    if unit == "m" and ("half" in words or "quarter" in words or has_half_dec) and has_h and not has_m:
        return True
    return unit == "s" and ("half" in words or has_half_dec) and has_m and not has_h


@dataclass(frozen=True)
class Call:
    name: str
    arg: str = ""


def format_call(call: Call) -> str:
    if call.name not in TOOLS or "<|" in call.arg:
        raise ValueError(f"invalid call: {call}")
    return f"<|t|>{call.name} {call.arg}".rstrip()


def parse_call(text: str) -> Call | None:
    """Return None for anything that is not exactly one known call."""
    if not text.startswith("<|t|>"):
        return None
    name, _, arg = text[5:].partition(" ")
    if name not in TOOLS or "<|" in arg:
        return None
    return Call(name, arg)


def tool_args_grounded(call: Call, user_msg: str, prev_result: str | None = None) -> bool:
    """Offline dataset-validation helper verifying numeric literals (multiset counts) and timer units
    in curated/synthetic rows are grounded in `user_msg`, `prev_result`, or word-number phrases."""
    if "<|" in user_msg:
        return False
    if call.name == "time":
        return True
    if call.name == "cancel_timer" and call.arg in ("", "all"):
        return True
    if call.name not in ("calc", "timer", "cancel_timer"):
        return False
    is_timer_like = call.name in ("timer", "cancel_timer")
    arg_nums = _NUM_RE.findall(call.arg)
    if not arg_nums:
        return False
    timer_units: list[str] = []
    if is_timer_like:
        tm = _TIMER_ARG_RE.match(call.arg)
        if not tm:
            return False
        u1 = tm[2]
        timer_units.append(u1)
        if tm[3] is not None:
            u2 = tm[4]
            if _TIMER_UNIT_RANK[u2] >= _TIMER_UNIT_RANK[u1]:
                return False
            timer_units.append(u2)
        if not all(_timer_unit_grounded(user_msg, u) for u in timer_units):
            return False

    have = Counter(n.replace(",", "") for n in _NUM_RE.findall(user_msg))
    if prev_result:
        have[prev_result.lstrip("-")] += 1
    words = [w.lower() for w in _WORD_RE.findall(user_msg)]
    for w in words:
        if w in _WORD_NUMS:
            have[_WORD_NUMS[w]] += 1
    word_set = set(words)
    if "twenty" in word_set and "five" in word_set:
        have["25"] += 1
    if "forty" in word_set and "five" in word_set:
        have["45"] += 1
    if is_timer_like:
        has_h = _timer_unit_direct(user_msg, "h")
        has_m = _timer_unit_direct(user_msg, "m")
        if not any(ch.isdigit() for ch in user_msg) and ("a" in word_set or "an" in word_set):
            have["1"] += 1
        half_dec_heads = _HALF_DEC_RE.findall(user_msg)
        for head in half_dec_heads:
            if (has_h and not has_m) or (has_m and not has_h):
                have[head] += 1
        has_half_for_unit = (
            ("m" in timer_units and has_h and not has_m)
            or ("s" in timer_units and has_m and not has_h)
        )
        if ("half" in word_set or half_dec_heads) and has_half_for_unit:
            have["30"] += 1
        if "quarter" in word_set and "m" in timer_units and has_h and not has_m:
            have["15"] += 1
        have["2"] += words.count("couple")
    else:
        for w in words:
            if w in ("half", "double", "twice"):
                have["2"] += 1
            elif w == "triple":
                have["3"] += 1
            elif w == "quarter":
                have["4"] += 1
            elif w == "percent":
                have["100"] += 1
        have["100"] += user_msg.count("%")
        if "square" in word_set or "squared" in word_set:
            for k in list(have):
                have[k] *= 2

    need = Counter(arg_nums)
    if call.name == "calc":
        n_thousand = words.count("thousand")
        n_million = words.count("million")
        for tok in list(need):
            if "." in tok:
                continue
            if n_million and len(tok) > 6 and tok.endswith("000000"):
                prefix = tok[:-6]
                if prefix != "1" and have[prefix] > 0:
                    have[tok] += min(have[prefix], n_million)
            if n_thousand and len(tok) > 3 and tok.endswith("000"):
                prefix = tok[:-3]
                if prefix != "1" and have[prefix] > 0:
                    have[tok] += min(have[prefix], n_thousand)
    return all(have[n] >= cnt for n, cnt in need.items())
