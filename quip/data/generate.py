# Author: kelexine <https://github.com/kelexine>
"""Deterministic synthetic conversations: python -m quip.data.generate --out data."""
from __future__ import annotations

import argparse
import hashlib
import random
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from quip.tools import CalcError, Call, calculate, format_call

from . import banter, persona

OP_WORDS = {
    "+": ("plus", "add"),
    "-": ("minus", "less"),
    "*": ("times", "x", "multiplied by"),
    "/": ("divided by", "over"),
}

# Natural English word-duration mappings -> (spoken phrase, canonical timer arg, seconds)
WORD_TIMERS: tuple[tuple[str, str, int], ...] = (
    ("an hour", "1h", 3600),
    ("one hour", "1h", 3600),
    ("1 hour", "1h", 3600),
    ("a full hour", "1h", 3600),
    ("half an hour", "30m", 1800),
    ("half hour", "30m", 1800),
    ("a quarter hour", "15m", 900),
    ("quarter of an hour", "15m", 900),
    ("a minute", "1m", 60),
    ("one minute", "1m", 60),
    ("two minutes", "2m", 120),
    ("three minutes", "3m", 180),
    ("five minutes", "5m", 300),
    ("ten minutes", "10m", 600),
    ("fifteen minutes", "15m", 900),
    ("twenty minutes", "20m", 1200),
    ("thirty minutes", "30m", 1800),
    ("forty five minutes", "45m", 2700),
    ("two hours", "2h", 7200),
    ("three hours", "3h", 10800),
    ("four hours", "4h", 14400),
    ("five seconds", "5s", 5),
    ("ten seconds", "10s", 10),
    ("fifteen seconds", "15s", 15),
    ("thirty seconds", "30s", 30),
    ("forty five seconds", "45s", 45),
)

SMALL_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
    11: "eleven", 12: "twelve", 15: "fifteen", 20: "twenty",
}

KINDS = ("chat", "ood", "calc", "time", "timer", "compound")
WEIGHTS = (0.30, 0.14, 0.30, 0.08, 0.15, 0.03)


FOLLOWUP_P = 0.20       # chance a later turn is a nudge like "come on" / "?"
MAX_PROMPT_REPEATS = 20  # per normalized user prompt across one generated dataset
WRAP_P = 0.55            # chance a chat/tool request gets a conversational prefix/suffix
TYPO_P = 0.12            # chance of one typo in a long (>= 6 letters) word
MIN_TYPO_WORD = 6        # keeps "timer"/"time" intact so typos never flip the tool

TIME_REQUESTS = persona.REQUESTS["time"] + banter.EXTRA_TIME_REQUESTS
TIMER_TEMPLATES = persona.REQUESTS["timer"] + banter.EXTRA_TIMER_REQUESTS
_PROMPT_RE = re.compile(r"<\|u\|>(.*?)<\|a\|>")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]")


def _wrap(rng: random.Random, text: str) -> str:
    """Add a conversational prefix and/or suffix, keeping trailing punctuation last."""
    if not any(ch.isalpha() for ch in text) or rng.random() >= WRAP_P:
        return text
    tail = ""
    while text and text[-1] in "?!.":
        tail = text[-1] + tail
        text = text[:-1]
    pre = rng.random() < 0.5
    suf = rng.random() < 0.5 or not pre
    if pre:
        text = f"{rng.choice(banter.PREFIXES)} {text}"
    if suf:
        text = f"{text} {rng.choice(banter.SUFFIXES)}"
    return text + tail


VOWELS = "aeiou"


def _mutate_word(rng: random.Random, w: str) -> str:
    """Apply one swap, deletion, vowel substitution, or inner vowel insertion."""
    mode = rng.randrange(4)
    if mode == 0:
        k = rng.randint(1, len(w) - 3)
        return w[:k] + w[k + 1] + w[k] + w[k + 2:]
    if mode == 1:
        k = rng.randint(1, len(w) - 2)
        return w[:k] + w[k + 1:]
    if mode == 2:
        v_idx = [j for j in range(1, len(w) - 1) if w[j].lower() in VOWELS]
        if v_idx:
            k = rng.choice(v_idx)
            rep = rng.choice([v for v in VOWELS if v != w[k].lower()])
            return w[:k] + rep + w[k + 1:]
    k = rng.randint(1, len(w) - 1)
    return w[:k] + rng.choice(VOWELS) + w[k:]


def _typo(rng: random.Random, text: str) -> str:
    """Inject one realistic inner typo in a single long word."""
    if rng.random() >= TYPO_P:
        return text
    words = text.split(" ")
    idx = [i for i, w in enumerate(words) if len(w) >= MIN_TYPO_WORD and w.isalpha()]
    if not idx:
        return text
    i = rng.choice(idx)
    words[i] = _mutate_word(rng, words[i])
    return " ".join(words)


def _ask(rng: random.Random, text: str, allow_punct: bool = False) -> str:
    """Full user-prompt noise pipeline for non-calc requests."""
    return _noisy(rng, _typo(rng, _wrap(rng, text)), allow_punct)


def prompt_keys(doc: str) -> list[str]:
    """Normalized user prompts of a conversation, for repeat-cap accounting."""
    return [_NON_ALNUM.sub("", p.lower()).strip() for p in _PROMPT_RE.findall(doc)]


def _result_pool(rng: random.Random, special: str | None, general: str) -> tuple[str, ...]:
    """Pick the result-aware reply pool with probability SPECIAL_REPLY_P, else the general pool."""
    if special is not None and rng.random() < persona.SPECIAL_REPLY_P:
        return persona.REPLIES[special]
    return persona.REPLIES[general]


def _reply(rng: random.Random, pool: tuple[str, ...], **values: object) -> str:
    opener = rng.choice(persona.OPENERS) + " " if rng.random() < 0.40 else ""
    return opener + rng.choice(pool).format(**values)


def _noisy(rng: random.Random, text: str, allow_punct: bool = False) -> str:
    if rng.random() < 0.45:
        text = text.capitalize()
    if allow_punct and text[-1] not in "?!.":
        r = rng.random()
        if r < 0.18:
            text += "?"
        elif r < 0.30:
            text += "!"
        elif r < 0.38:
            text += "."
    elif len(text) > 1 and text.endswith("?") and rng.random() < 0.25:
        text = text[:-1]
    return text


OPERAND_MAX_DIGITS = 8
ROUND_OPERAND_P = 0.20  # trailing-zero operands (90000) are where tiny models drop digits
NEGATIVE_OPERAND_P = 0.15
TIMER_MAX_SECS = 120
TIMER_MAX_MINS = 120
TIMER_MAX_HOURS = 24


def _pick_operand(rng: random.Random, max_digits: int = OPERAND_MAX_DIGITS) -> int:
    digits = rng.randint(1, max_digits)
    if digits == 1:
        val = rng.randrange(10)
    elif rng.random() < ROUND_OPERAND_P:
        val = rng.randint(1, 9) * 10 ** (digits - 1)
    else:
        val = rng.randint(10 ** (digits - 1), 10**digits - 1)
    if val != 0 and rng.random() < NEGATIVE_OPERAND_P:
        val = -val
    return val


def _make_multi_op_calc(rng: random.Random) -> tuple[str, str]:
    """Generate a 3-operand precedence or parenthesized expression and natural prompt."""
    a, b, c = _pick_operand(rng, 2), _pick_operand(rng, 2), _pick_operand(rng, 2)
    op1 = rng.choice(("+", "-"))
    op2 = rng.choice(("*", "/"))
    if op2 == "/" and c == 0:
        c = rng.randint(2, 9)
    if op2 == "/" and b == 0:
        b = rng.randint(2, 9)
    pattern = rng.randint(0, 3)
    if pattern == 0:
        expr = f"{a}{op1}{b}{op2}{c}"
        spaced = f"{a} {op1} {b} {op2} {c}"
    elif pattern == 1:
        expr = f"{a}{op2}{b}{op1}{c}"
        spaced = f"{a} {op2} {b} {op1} {c}"
    elif pattern == 2:
        expr = f"({a}{op1}{b}){op2}{c}"
        spaced = f"({a} {op1} {b}) {op2} {c}"
    else:
        expr = f"{a}{op2}({b}{op1}{c})"
        spaced = f"{a} {op2} ({b} {op1} {c})"
    ask = rng.choice((
        f"what is {spaced}?",
        f"what's {spaced}?",
        f"compute {spaced}",
        f"calculate {spaced}",
        f"solve {spaced}",
        spaced,
    ))
    return ask, expr


def _make_calc_turn(rng: random.Random, prev_val: str | None = None) -> tuple[str, str | None]:
    op = rng.choice(list(OP_WORDS))
    expr: str | None = None
    if prev_val is not None and rng.random() < 0.65:
        a_str = prev_val
        b = _pick_operand(rng, max_digits=3)
        if op == "/" and b == 0:
            b = rng.randint(2, 9)
        ask = rng.choice(persona.CALC_FOLLOWUP[op]).format(b=b)
        expr = f"{a_str}{op}{b}"
    else:
        style = rng.random()
        if style < 0.12:
            ask, expr = _make_multi_op_calc(rng)
        elif style < 0.20:
            # Small word-number arithmetic ("five plus seven", "ten times twelve")
            a = rng.choice(list(SMALL_WORDS))
            b = rng.choice(list(SMALL_WORDS))
            ask = f"what is {SMALL_WORDS[a]} {rng.choice(OP_WORDS[op])} {SMALL_WORDS[b]}?"
            expr = f"{a}{op}{b}"
        else:
            a, b = _pick_operand(rng), _pick_operand(rng)
            if op == "/" and rng.random() < 0.04:
                b = 0
            if style < 0.52:
                ask = rng.choice(persona.CALC_PREFIX[op]).format(a=a, b=b)
            else:
                ask = rng.choice(persona.CALC_INFIX).format(
                    a=a, b=b, op=op, w=rng.choice(OP_WORDS[op])
                )
            expr = f"{a}{op}{b}"

    call = Call("calc", expr)
    pool = persona.REPLIES["calc"]
    out_val: str | None = None
    try:
        result = calculate(call.arg)
        out_val = result
        pool = _result_pool(rng, persona.calc_special(result), "calc")
    except CalcError:
        result, pool = "error", persona.REPLIES["calc_error"]
    turn = (f"<|u|>{_noisy(rng, ask)}<|a|>{format_call(call)}"
            f"<|r|>{result}<|a|>{_reply(rng, pool, r=result)}")
    return turn, out_val


def _make_timer_turn(rng: random.Random) -> str:
    template = rng.choice(TIMER_TEMPLATES)
    r = rng.random()
    if r < 0.25:
        dur, arg, secs = rng.choice(WORD_TIMERS)
    else:
        u_roll = rng.random()
        if u_roll < 0.38:
            n, base, code, mult = rng.randint(1, TIMER_MAX_SECS), "second", "s", 1
        elif u_roll < 0.78:
            n, base, code, mult = rng.randint(1, TIMER_MAX_MINS), "minute", "m", 60
        else:
            n, base, code, mult = rng.randint(1, TIMER_MAX_HOURS), "hour", "h", 3600
        abbr = rng.random()
        if abbr < 0.12:
            dur = f"{n}{code}"
        elif abbr < 0.40:
            short = {"s": "sec", "m": "min", "h": "hr"}[code]
            unit = short if (n == 1 or rng.random() < 0.5) else f"{short}s"
            dur = f"{n} {unit}"
        else:
            dur = f"{n} {base}" if n == 1 else f"{n} {base}s"
        arg, secs = f"{n}{code}", n * mult
    ask = template.format(dur=dur)
    call = Call("timer", arg)
    return (f"<|u|>{_ask(rng, ask)}<|a|>{format_call(call)}"
            f"<|r|>{secs}<|a|>{_reply(rng, _result_pool(rng, persona.timer_special(secs), 'timer'), r=secs)}")


def _make_compound_turn(rng: random.Random) -> str:
    a, b = rng.randint(2, 999), rng.randint(2, 999)
    c, d = rng.randint(2, 99), rng.randint(2, 99)
    dur, _, _ = rng.choice(WORD_TIMERS)
    patterns = (
        f"what is {a} times {b} and add {c} and {d}",
        f"what's {a} * {b}, add {c} and {d} and remind me in {dur}",
        f"compute {a} plus {b} and set a timer for {dur}",
        f"what time is it and what is {a} minus {b}?",
        f"set a timer for {dur} and tell me the time",
    )
    ask = rng.choice(patterns)
    _, replies = banter.INTENTS["compound_deflect"]
    return f"<|u|>{_noisy(rng, ask, allow_punct=True)}<|a|>{_reply(rng, replies)}"


def make_turn(rng: random.Random, kind: str | None = None,
              prev_calc: str | None = None) -> tuple[str, str | None]:
    kind = kind or rng.choices(KINDS, WEIGHTS)[0]
    if kind == "chat":
        asks, answers = banter.INTENTS[rng.choice(list(banter.INTENTS))]
        return f"<|u|>{_ask(rng, rng.choice(asks), allow_punct=True)}<|a|>{_reply(rng, answers)}", None
    if kind == "followup":
        asks, answers = banter.FOLLOWUP
        return f"<|u|>{_ask(rng, rng.choice(asks))}<|a|>{_reply(rng, answers)}", None
    if kind == "ood":
        ask = rng.choice(banter.OOD_FRAMES).format(topic=rng.choice(banter.OOD_TOPICS))
        return f"<|u|>{_ask(rng, ask)}<|a|>{_reply(rng, banter.OOD_REPLIES)}", None
    if kind == "compound":
        return _make_compound_turn(rng), None
    if kind == "calc":
        return _make_calc_turn(rng, prev_val=prev_calc)
    if kind == "time":
        ask = rng.choice(TIME_REQUESTS)
        result = f"{rng.randrange(24):02d}:{rng.randrange(60):02d}"
        return (f"<|u|>{_ask(rng, ask)}<|a|>{format_call(Call('time'))}"
                f"<|r|>{result}<|a|>{_reply(rng, _result_pool(rng, persona.time_special(int(result[:2])), 'time'), r=result)}"), None
    return _make_timer_turn(rng), None


def _make_name_arc(rng: random.Random) -> str:
    name = rng.choice(banter.NAMES)
    t1 = (f"<|u|>{_noisy(rng, rng.choice(banter.NAME_INTROS).format(name=name), allow_punct=True)}"
          f"<|a|>{rng.choice(banter.NAME_ACKS).format(name=name)}")
    parts = [t1]
    if rng.random() < 0.55:
        mid, _ = make_turn(rng, kind=rng.choice(("calc", "time", "timer", "chat")))
        parts.append(mid)
    t_end = (f"<|u|>{_ask(rng, rng.choice(banter.NAME_ASKS))}"
             f"<|a|>{rng.choice(banter.NAME_RECALLS).format(name=name)}")
    parts.append(t_end)
    return "".join(parts) + "<|e|>"


def make_conversation(rng: random.Random, n_turns: int | None = None,
                      first_kind: str | None = None) -> str:
    turns = n_turns or rng.randint(1, 3)
    if first_kind == "name":
        return _make_name_arc(rng)
    parts: list[str] = []
    prev_calc: str | None = None
    for i in range(turns):
        k = first_kind if i == 0 else None
        if i > 0 and prev_calc is not None and rng.random() < 0.35:
            k = "calc"
        elif i > 0 and rng.random() < FOLLOWUP_P:
            k = "followup"
        turn, prev_calc = make_turn(rng, kind=k, prev_calc=prev_calc)
        parts.append(turn)
    return "".join(parts) + "<|e|>"


def split_of(doc: str) -> str:
    """Hash split, so a document can never appear in both train and val."""
    return "val" if hashlib.sha256(doc.encode()).digest()[0] < 8 else "train"


def _is_capped(counts: Counter[str], new: Counter[str]) -> bool:
    return any(counts[k] + n > MAX_PROMPT_REPEATS for k, n in new.items())


def conversations(count: int, seed: int) -> Iterator[str]:
    """Yield unique conversations while preserving target 1/2/3-turn and chat/tool balance."""
    rng, seen, stale = random.Random(seed), set(), 0
    prompt_counts: Counter[str] = Counter()
    n_turns_cycle = (1, 2, 3)
    yielded = 0
    while yielded < count:
        target_turns = n_turns_cycle[yielded % 3]
        first_kind = "name" if (target_turns >= 2 and rng.random() < 0.03) else rng.choices(KINDS, WEIGHTS)[0]
        doc = make_conversation(rng, n_turns=target_turns, first_kind=first_kind)
        keys = Counter(prompt_keys(doc))
        if doc in seen or _is_capped(prompt_counts, keys):
            stale += 1
            if stale > 20_000:
                raise RuntimeError(
                    f"only {len(seen)} unique conversations available under the "
                    f"{MAX_PROMPT_REPEATS}-repeat prompt cap")
            if not (target_turns == 1 and stale > 200):
                continue
            doc = make_conversation(rng, n_turns=2)
            keys = Counter(prompt_keys(doc))
            if doc in seen or _is_capped(prompt_counts, keys):
                continue
        seen.add(doc)
        prompt_counts.update(keys)
        stale = 0
        yielded += 1
        yield doc


def write_dataset(out: Path, count: int, seed: int = 42) -> dict[str, int]:
    out.mkdir(parents=True, exist_ok=True)
    totals = {"train": 0, "val": 0}
    files = {k: (out / f"{k}.txt.tmp").open("w", encoding="ascii", newline="\n") for k in totals}
    try:
        for doc in conversations(count, seed):
            split = split_of(doc.lower())
            files[split].write(doc + "\n")
            totals[split] += 1
    finally:
        for handle in files.values():
            handle.close()
    for split in totals:  # publish only complete files
        (out / f"{split}.txt.tmp").replace(out / f"{split}.txt")
    return totals


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--count", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.count < 1:
        ap.error("--count must be positive")
    print(write_dataset(args.out, args.count, args.seed))


if __name__ == "__main__":
    main()
