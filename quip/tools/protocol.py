# Author: kelexine <https://github.com/kelexine>
"""<|u|>msg<|a|><|t|>name arg<|r|>result<|a|>reply<|e|>"""
from __future__ import annotations

from dataclasses import dataclass

SPECIALS = ("<|pad|>", "<|bos|>", "<|e|>", "<|u|>", "<|a|>", "<|t|>", "<|r|>")
TOOLS = ("calc", "time", "timer")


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
