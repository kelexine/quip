# Author: kelexine <https://github.com/kelexine>
"""External corpora.
- SODA (allenai/soda): CC BY 4.0 — credit allenai/soda if you publish the model.
- Multi-Sarcasm (Dalilame/Multi-Sarcasm): CC BY 4.0 — credit Mekhzoumi et al. (2026)."""
from __future__ import annotations

import csv
import json
import os
import re
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from .clean import format_dialogue, normalize

_SLASH_S = re.compile(r"(?i)(?:\s+|^)/s(?=\s|[.!?,;:]|$)")
_SLASH_S_META = re.compile(
    r"(?i)\b(?:forgot|dropped|missing|need|needed|without|where(?:'s| is))\s+(?:the\s+|a\s+|an\s+|your\s+)?/s\b"
)
_DANGLING_END = re.compile(r"(?i)\b(?:the|a|an|my|your|that|this|needed|forgot|missing|without)\s*$")
_REDDIT_META = re.compile(
    r"(?i)(?:\br/[a-z0-9_]+|\bu/[a-z0-9_-]+"
    r"|\b(?:reddit\w*|subreddit\w*|this sub|upvote\w*|downvote\w*|karma|repost\w*|mods?"
    r"|tl;?dr|eli5|cmv|ama|til|inb4|kek|4chan|imgur|youtube|twitter|facebook|tumblr|srs|troll\w*"
    r"|twitch|steam|xbox|ps4|nfl|nba|mlb|nhl|espn|fcs|thread|comment\w*|post(?:s|ed|ing)?)\b"
    r"|\[(?:deleted|removed)\]|(?:^|\s)edit\s*:|&(?:gt|lt|amp|quot);|\*\*|~~|\^\(|\*\w+\*)"
)
_OP_WORD = re.compile(r"\bOP'?s?\b")
_TOXIC_OR_HATE = re.compile(
    r"(?i)(?:n[\*i1!]g+[\*e3]?r|f[\*a@]g+|r[\*e3]tard|c[\*u]nt|b[\*i1]tch|f[\*u]ck|sh[\*i1]t"
    r"|\b(?:hitler\w*|nazi\w*|holocaust|lynch\w*|bigot\w*|racis\w*|sexis\w*|misogyn\w*"
    r"|homophob\w*|transgend\w*|trans\b|cis\b|privilege\w*|patriarchy"
    r"|white\s+only|white\s+people|black\s+people|jew(?:s|ish)?|muslim\w*|islam\w*"
    r"|christian\w*|atheis\w*|catholic\w*|jihad\w*|terroris\w*"
    r"|rap(?:e|ed|es|ing|ist|ists)|molest\w*|pedophil\w*|incest|orgas\w*|porn\w*|dildo"
    r"|penis|vagina|genital\w*|sucking|co-eds?|whore\w*|slut\w*|skank\w*|asshole\w*"
    r"|bastard\w*|scumbag\w*|douche\w*|dickhead\w*|bugger\w*"
    r"|suicid\w*|kill\s+yourself|kys|murder\w*|shooting\w*|gun\w*|rifle\w*|thug\w*"
    r"|gay\w*|lesbian\w*|queer\w*|sjw\w*|feminis\w*|incel\w*|hypergamy|anorex\w*|eating\s+disorder\w*"
    r"|cuck\w*|cumm\w*|condom\w*|fat\s*sham\w*)\b)"
)
_POLITICS = re.compile(
    r"(?i)\b(?:trump\w*|clinton\w*|hillary|obama\w*|sanders|bernie|biden|bush|reagan|putin"
    r"|brexit\w*|eu\b|koch|marcos|oligarch\w*|democrat\w*|republican\w*|liberal\w*|conservative\w*"
    r"|gop|senate|congress|potus|president|election\w*|voter\w*|voting|vote\b|ballot|candidate\w*"
    r"|politic\w*|socialis\w*|communis\w*|capitalis\w*|marxis\w*|fascis\w*|libertarian\w*|ancap"
    r"|left[\s-]wing|right[\s-]wing|alt[\s-]right|fox\s+news|cnn|msnbc|breitbart"
    r"|abortion|pro[\s-]life|pro[\s-]choice|immigra\w*|refugee\w*|syria\w*|ukraine|russia\w*"
    r"|israel\w*|palestin\w*|healthcare|obamacare|tax(?:es|ation)?|ftc|nsa|cia|fbi|police|cop|cops)\b"
)
_DATED_YEAR = re.compile(r"\b(?:19\d\d|20[012]\d)\b")
_EN_COMMON = re.compile(
    r"(?i)\b(?:the|be|to|of|and|a|in|that|have|i|it|for|not|on|with|he|as|you|do|at"
    r"|this|but|his|by|from|they|we|say|her|she|or|an|will|my|one|all|would|there"
    r"|their|what|so|up|out|if|about|who|get|which|go|me|is|are|was|were|been|just"
    r"|can|don't|it's|that's|i'm|you're|we're|they're)\b"
)
_TOOL_COLLISION = re.compile(
    r"(?i)(?:\d+\s*[+\-*/]\s*\d+"
    r"|\b(?:what(?:'s| is)?\s+(?:the\s+)?(?:current\s+)?time|got the time|tell me the time"
    r"|set (?:a |an )?(?:timer|alarm)|timer for|remind me in|wake me in|countdown"
    r"|calculate|compute|multiply|divide|subtract)\b)"
)


def soda_rows() -> Iterable[Mapping[str, object]]:
    from datasets import load_dataset  # heavy import, only needed for real builds

    return load_dataset("allenai/soda", split="train", streaming=True)


def _iter_local_sarcasm_file(fp: Path) -> Iterator[Mapping[str, object]]:
    suffix = fp.suffix.lower()
    if suffix == ".csv":
        with fp.open(encoding="utf-8", errors="replace", newline="") as handle:
            yield from csv.DictReader(handle)
        return
    if suffix == ".jsonl":
        with fp.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.strip():
                    obj = json.loads(line)
                    if isinstance(obj, Mapping):
                        yield obj
        return
    if suffix == ".json":
        with fp.open(encoding="utf-8", errors="replace") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            for obj in payload:
                if isinstance(obj, Mapping):
                    yield obj
        elif isinstance(payload, Mapping):
            for val in payload.values():
                if isinstance(val, list):
                    for obj in val:
                        if isinstance(obj, Mapping):
                            yield obj
                    break
        return
    raise ValueError(f"Unsupported Multi-Sarcasm file format: {fp}")


def multi_sarcasm_rows(
    data_path: Path | None = None,
    token: str | None = None,
) -> Iterable[Mapping[str, object]]:
    """Load Dalilame/Multi-Sarcasm from a local .csv/.json/.jsonl (or dir) or Hugging Face."""
    if data_path is not None:
        if data_path.is_dir():
            files = sorted(
                p for p in data_path.iterdir()
                if p.is_file() and p.suffix.lower() in (".csv", ".json", ".jsonl")
            )
        else:
            files = [data_path]
        if not files:
            raise FileNotFoundError(f"No .csv/.json/.jsonl files found at {data_path}")
        for fp in files:
            yield from _iter_local_sarcasm_file(fp)
        return

    from datasets import load_dataset  # heavy import, only needed for real builds

    hf_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    ds = load_dataset("Dalilame/Multi-Sarcasm", split="train", token=hf_token or True)
    yield from ds


def _parse_int(value: object) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            f = float(s)
        except ValueError:
            return None
        return int(f) if f.is_integer() else None
    return None


def _clean_sarcasm_turn(raw: object, min_chars: int, max_chars: int) -> str | None:
    if not isinstance(raw, str):
        return None
    if any(line.lstrip().startswith(">") for line in raw.splitlines()):
        return None
    if (
        _SLASH_S_META.search(raw)
        or _REDDIT_META.search(raw)
        or _OP_WORD.search(raw)
        or _TOXIC_OR_HATE.search(raw)
        or _POLITICS.search(raw)
        or _DATED_YEAR.search(raw)
    ):
        return None
    text = normalize(_SLASH_S.sub("", raw))
    if not (min_chars <= len(text) <= max_chars):
        return None
    if len(text.split()) < 3 or sum(c.isalpha() for c in text) < 6:
        return None
    if sum(c.isupper() for c in text) > len(text) * 0.35:
        return None
    if not _EN_COMMON.search(text):
        return None
    return text


def from_multi_sarcasm_leveled(
    rows: Iterable[Mapping[str, object]],
    *,
    min_level: int = 1,
    max_level: int = 2,
    max_parent_chars: int = 120,
    max_reply_chars: int = 120,
) -> Iterator[tuple[str, int]]:
    """Filter Dalilame/Multi-Sarcasm to clean sarcastic parent->reply pairs with their level (1 or 2)."""
    for row in rows:
        label = _parse_int(row.get("label"))
        level = _parse_int(row.get("sarcasm_level"))
        if label != 1 or level is None or not (min_level <= level <= max_level):
            continue
        parent = _clean_sarcasm_turn(row.get("parent_comment"), 12, max_parent_chars)
        reply = _clean_sarcasm_turn(row.get("comment"), 15, max_reply_chars)
        if parent is None or reply is None:
            continue
        if _DANGLING_END.search(reply):
            continue
        if parent.lower() == reply.lower():
            continue
        if _TOOL_COLLISION.search(parent):
            continue
        doc = format_dialogue([parent, reply], max_chars=max_parent_chars + max_reply_chars + 16)
        if doc:
            yield doc, level


def from_multi_sarcasm(
    rows: Iterable[Mapping[str, object]],
    *,
    min_level: int = 1,
    max_level: int = 2,
    max_parent_chars: int = 120,
    max_reply_chars: int = 120,
) -> Iterator[str]:
    for doc, _ in from_multi_sarcasm_leveled(
        rows,
        min_level=min_level,
        max_level=max_level,
        max_parent_chars=max_parent_chars,
        max_reply_chars=max_reply_chars,
    ):
        yield doc


def from_rows(rows: Iterable[Mapping[str, object]]) -> Iterator[str]:
    for row in rows:
        doc = format_dialogue(row.get("dialogue"))
        if doc:
            yield doc


def from_jsonl(path: Path) -> Iterator[str]:
    """Hand or LLM written examples: one {"turns": [user, bot, ...]} per line.
    Assistant turns may be plain strings or {"call": "calc 1+2", "result": "3", "reply": "..."}."""
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                turns = json.loads(line)["turns"]
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{number}: invalid example") from exc
            doc = format_dialogue(turns, allow_tools=True)
            if doc is None:
                raise ValueError(f"{path}:{number}: rejected by filters")
            yield doc
