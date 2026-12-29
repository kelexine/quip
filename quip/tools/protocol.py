# Author: kelexine <https://github.com/kelexine>
"""<|u|>msg<|a|><|t|>name arg<|r|>result<|a|>reply<|e|>"""
from __future__ import annotations

import re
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
}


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
    """Verify every numeric literal in `call.arg` is grounded in `user_msg`, `prev_result`,
    or known English word-number/duration phrases (matching Rust and C11 engines)."""
    if call.name == "time":
        return True
    if call.name not in ("calc", "timer"):
        return False
    arg_nums = _NUM_RE.findall(call.arg)
    if not arg_nums:
        return False

    msg_nums = set(_NUM_RE.findall(user_msg))
    if prev_result:
        msg_nums.add(prev_result.lstrip("-"))
    words = {w.lower() for w in _WORD_RE.findall(user_msg)}
    word_nums = {num for w, num in _WORD_NUMS.items() if w in words}
    if "forty" in words and "five" in words:
        word_nums.add("45")
    if call.name == "timer":
        if not any(ch.isdigit() for ch in user_msg) and ("a" in words or "an" in words):
            word_nums.add("1")
        if "half" in words:
            word_nums.add("30")
        if "quarter" in words:
            word_nums.add("15")
    else:
        if "half" in words or "double" in words or "twice" in words:
            word_nums.add("2")
        if "triple" in words:
            word_nums.add("3")
        if "quarter" in words:
            word_nums.add("4")

    allowed = msg_nums | word_nums
    return all(n in allowed for n in arg_nums)
