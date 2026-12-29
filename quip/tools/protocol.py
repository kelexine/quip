# Author: kelexine <https://github.com/kelexine>
"""<|u|>msg<|a|><|t|>name arg<|r|>result<|a|>reply<|e|>"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

SPECIALS = ("<|pad|>", "<|bos|>", "<|e|>", "<|u|>", "<|a|>", "<|t|>", "<|r|>")
TOOLS = ("calc", "time", "timer")

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_WORD_RE = re.compile(r"[a-zA-Z]+")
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
        return w in ("min", "mins", "half", "quarter") or (
            5 <= len(w) <= 9 and w[0] == "m"
            and (_edit_dist(w, "minute") <= 2 or _edit_dist(w, "minutes") <= 2)
        )
    if unit == "h":
        return w in ("hr", "hrs") or (
            3 <= len(w) <= 7 and w[0] == "h" and ("o" in w or "u" in w)
            and (_edit_dist(w, "hour") <= 2 or _edit_dist(w, "hours") <= 2)
        )
    return False


def _timer_unit_grounded(user_msg: str, unit: str) -> bool:
    if re.search(rf"\d+{unit}(?![a-zA-Z])", user_msg, re.IGNORECASE):
        return True
    return any(_word_matches_unit(w.lower(), unit) for w in _WORD_RE.findall(user_msg))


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
    """Verify numeric literals (with multiset counts) and timer units are grounded in `user_msg`,
    `prev_result`, or known English word-number/duration phrases (matching Rust and C11 engines)."""
    if call.name == "time":
        return True
    if call.name not in ("calc", "timer"):
        return False
    arg_nums = _NUM_RE.findall(call.arg)
    if not arg_nums:
        return False
    if call.name == "timer":
        if not call.arg or call.arg[-1] not in ("s", "m", "h"):
            return False
        if not _timer_unit_grounded(user_msg, call.arg[-1]):
            return False

    have = Counter(_NUM_RE.findall(user_msg))
    if prev_result:
        have[prev_result.lstrip("-")] += 1
    words = [w.lower() for w in _WORD_RE.findall(user_msg)]
    for w in words:
        if w in _WORD_NUMS:
            have[_WORD_NUMS[w]] += 1
    word_set = set(words)
    if "forty" in word_set and "five" in word_set:
        have["45"] += 1
    if call.name == "timer":
        if not any(ch.isdigit() for ch in user_msg) and ("a" in word_set or "an" in word_set):
            have["1"] += 1
        if "half" in word_set:
            have["30"] += 1
        if "quarter" in word_set:
            have["15"] += 1
    else:
        for w in words:
            if w in ("half", "double", "twice"):
                have["2"] += 1
            elif w == "triple":
                have["3"] += 1
            elif w == "quarter":
                have["4"] += 1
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
