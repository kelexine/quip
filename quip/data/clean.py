# Author: kelexine <https://github.com/kelexine>
"""ASCII normalisation and filtering for public and curated dialogue."""
from __future__ import annotations

import re
import unicodedata

from quip.tools import Call, format_call, parse_call

_PUNCT = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                        "\u2013": "-", "\u2014": "-", "\u2026": "..."})
_CTRL = str.maketrans({i: " " for i in (*range(32), 127)})
_BAD = re.compile(r"https?://|www\.|<\||<[^>]*>|```|\{|\}|\[person|@\w+", re.IGNORECASE)


def normalize(text: str) -> str:
    if not text.isascii():
        text = unicodedata.normalize("NFKD", text.translate(_PUNCT))
        text = text.encode("ascii", "ignore").decode("ascii")
    return " ".join(text.translate(_CTRL).split())


def _clean_text(raw: object) -> str | None:
    if not isinstance(raw, str) or _BAD.search(raw):
        return None
    text = normalize(raw)
    return text or None


def _format_tool_turn(turn: dict) -> str | None:
    """Validate structured assistant tool turn: {"call": "calc 1+2", "result": "3", "reply": "..."}."""
    raw_call, raw_result, raw_reply = turn.get("call"), turn.get("result"), turn.get("reply")
    if not isinstance(raw_call, str):
        return None
    call = parse_call(raw_call if raw_call.startswith("<|t|>") else f"<|t|>{raw_call}")
    result = _clean_text(raw_result)
    reply = _clean_text(raw_reply)
    if call is None or result is None or reply is None:
        return None
    return f"{format_call(Call(call.name, normalize(call.arg)))}<|r|>{result}<|a|>{reply}"


def format_dialogue(turns: object, max_chars: int = 1500, allow_tools: bool = False) -> str | None:
    """Alternate user/assistant turns; None if unusable. Always ends on the assistant.
    When allow_tools=True, assistant turns may be structured dicts with call/result/reply."""
    if not isinstance(turns, list) or not turns:
        return None
    out: list[str] = []
    size = 0
    for idx, raw in enumerate(turns):
        is_asst = idx % 2 == 1
        if allow_tools and is_asst and isinstance(raw, dict):
            text = _format_tool_turn(raw)
            if text is None:
                return None
        elif isinstance(raw, str):
            if _BAD.search(raw):
                return None
            text = normalize(raw)
            if not text:
                break
        else:
            return None
        size += len(text)
        if size > max_chars:
            break
        out.append(text)
    out = out[: len(out) // 2 * 2]
    if not out:
        return None
    roles = ("<|u|>", "<|a|>")
    return "".join(roles[i % 2] + t for i, t in enumerate(out)) + "<|e|>"
