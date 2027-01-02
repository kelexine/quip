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

from quip.tools import CalcError, Call, calculate, format_call, format_time_12h

from . import banter, persona

OP_WORDS = {
    "+": ("plus", "add"),
    "-": ("minus", "less"),
    "*": ("times", "x", "X", "multiplied by"),
    "/": ("divided by", "over"),
}

# Natural English word-duration mappings -> (spoken phrase, canonical timer arg, seconds)
WORD_TIMERS: tuple[tuple[str, str, int], ...] = (
    ("an hour", "1h", 3600),
    ("one hour", "1h", 3600),
    ("1 hour", "1h", 3600),
    ("a full hour", "1h", 3600),
    ("an hour and a half", "1h30m", 5400),
    ("one and a half hours", "1h30m", 5400),
    ("1.5 hours", "1h30m", 5400),
    ("2.5 hours", "2h30m", 9000),
    ("0.5 hours", "30m", 1800),
    ("half an hour", "30m", 1800),
    ("half hour", "30m", 1800),
    ("a quarter hour", "15m", 900),
    ("quarter of an hour", "15m", 900),
    ("half a minute", "30s", 30),
    ("0.5 minutes", "30s", 30),
    ("1.5 minutes", "1m30s", 90),
    ("one and a half minutes", "1m30s", 90),
    ("two and a half minutes", "2m30s", 150),
    ("2.5 minutes", "2m30s", 150),
    ("a couple of minutes", "2m", 120),
    ("a couple hours", "2h", 7200),
    ("a couple of hours", "2h", 7200),
    ("a minute", "1m", 60),
    ("one minute", "1m", 60),
    ("two minutes", "2m", 120),
    ("three minutes", "3m", 180),
    ("five minutes", "5m", 300),
    ("ten minutes", "10m", 600),
    ("fifteen minutes", "15m", 900),
    ("twenty minutes", "20m", 1200),
    ("twenty five minutes", "25m", 1500),
    ("thirty minutes", "30m", 1800),
    ("forty five minutes", "45m", 2700),
    ("one hundred minutes", "100m", 6000),
    ("a hundred minutes", "100m", 6000),
    ("100 minutes", "100m", 6000),
    ("two hours", "2h", 7200),
    ("three hours", "3h", 10800),
    ("four hours", "4h", 14400),
    ("five seconds", "5s", 5),
    ("ten seconds", "10s", 10),
    ("fifteen seconds", "15s", 15),
    ("thirty seconds", "30s", 30),
    ("forty five seconds", "45s", 45),
    ("sixty seconds", "60s", 60),
    ("ninety seconds", "90s", 90),
    ("90 seconds", "90s", 90),
)

SMALL_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
    11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen",
    15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen",
    19: "nineteen", 20: "twenty", 25: "twenty five", 30: "thirty",
    40: "forty", 45: "forty five", 50: "fifty", 60: "sixty",
    70: "seventy", 80: "eighty", 90: "ninety",
}

KINDS = ("chat", "ood", "calc", "time", "timer", "cancel_timer", "compound")
WEIGHTS = (0.28, 0.13, 0.29, 0.08, 0.13, 0.06, 0.03)


FOLLOWUP_P = 0.20       # chance a later turn is a nudge like "come on" / "?"
MAX_PROMPT_REPEATS = 40  # per normalized user prompt across one generated dataset
WRAP_P = 0.55            # chance a chat/tool request gets a conversational prefix/suffix
TYPO_P = 0.12            # chance of one typo in a long (>= 6 letters) word
MIN_TYPO_WORD = 6        # keeps "timer"/"time" intact so typos never flip the tool

TIME_REQUESTS = persona.REQUESTS["time"] + banter.EXTRA_TIME_REQUESTS
TIMER_TEMPLATES = persona.REQUESTS["timer"] + banter.EXTRA_TIMER_REQUESTS
CANCEL_TIMER_ALL_REQUESTS = persona.REQUESTS["cancel_timer_all"] + banter.EXTRA_CANCEL_TIMER_ALL
CANCEL_TIMER_DUR_TEMPLATES = persona.REQUESTS["cancel_timer_dur"] + banter.EXTRA_CANCEL_TIMER_DUR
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
_PROTECTED_TYPO_WORDS = frozenset({
    "quarter", "couple", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
    "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "hundred", "thousand", "million", "percent",
})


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
    """Inject one realistic inner typo in a single long word (preserving word-number tokens)."""
    if rng.random() >= TYPO_P:
        return text
    words = text.split(" ")
    idx = [
        i for i, w in enumerate(words)
        if len(w) >= MIN_TYPO_WORD and w.isalpha() and w.lower() not in _PROTECTED_TYPO_WORDS
    ]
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


OPENER_P = 0.15
_NO_OPENER_INTENTS = frozenset({"greet", "thanks", "bye", "apology", "praise"})


def _reply(rng: random.Random, pool: tuple[str, ...], allow_opener: bool = True,
           **values: object) -> str:
    opener = rng.choice(persona.OPENERS) + " " if (allow_opener and rng.random() < OPENER_P) else ""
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


OPERAND_MAX_DIGITS = 10
ROUND_OPERAND_P = 0.20  # trailing-zero operands (90000) are where tiny models drop digits
NEGATIVE_OPERAND_P = 0.15
DECIMAL_OPERAND_P = 0.16  # decimal literal inputs (3.5, 10.25, 0.5) matching rational calc
CALC_PREFIX_WRAP_P = 0.14  # conversational prefixes like "yes, multiply 60000 by 60000"
CALC_OP_TYPO_P = 0.10
TIMER_MAX_SECS = 120
TIMER_MAX_MINS = 120
TIMER_MAX_HOURS = 120
LONG_HOUR_VALUES = (25, 30, 45, 60, 90, 120)  # singular "90 hour" style sweep prompts
LONG_HOUR_SINGULAR_P = 0.50
DEFAULT_HOUR_SINGULAR_P = 0.15
UNIT_TYPO_P = 0.14
HARD_NEG_CHAT_P = 0.18

CALC_PREFIX_WRAPPERS = ("yes, ", "ok, ", "okay, ", "hey, ", "sure, ", "actually, ", "please ", "alright, ", "quick one, ")
CALC_OP_TYPOS: dict[str, tuple[str, ...]] = {
    "+": ("plsu", "puls", "pluss", "plis", "addd"),
    "-": ("mnius", "minsu", "minuss", "minues"),
    "*": ("tiems", "tims", "tmes", "muliplied by", "mutiplied by"),
    "/": ("devided by", "devided bt", "divded by", "divided bt", "divied by"),
}
CALC_PREFIX_TYPOS: dict[str, tuple[str, ...]] = {
    "+": ("addd {a} and {b}",),
    "-": ("subtrat {b} from {a}", "subtrac {b} from {a}"),
    "*": ("mutiply {a} by {b}", "mulitply {a} by {b}"),
    "/": ("devide {a} by {b}", "divdie {a} by {b}"),
}
TIMER_UNIT_TYPOS: dict[str, tuple[str, ...]] = {
    "s": ("secnds", "seonds", "secconds"),
    "m": ("munites", "minuts", "minites", "minuetes", "mintues"),
    "h": ("huors", "horus", "houres"),
}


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


def _pick_decimal_operand(rng: random.Random) -> str:
    """Return a clean decimal literal string (1-3 int digits, 1-2 frac digits, no trailing zero)."""
    whole = rng.randrange(10 ** rng.randint(1, 3)) if rng.random() < 0.75 else 0
    frac = rng.choice((1, 2, 25, 3, 4, 5, 6, 75, 8, 9, rng.randint(1, 99)))
    text = f"{whole}.{str(frac).rstrip('0') or '5'}"
    if rng.random() < NEGATIVE_OPERAND_P:
        return f"-{text}"
    return text


def _wrap_calc(rng: random.Random, ask: str) -> str:
    """Optionally add conversational prefix and/or trailing suffix to calc prompts."""
    if rng.random() >= 0.26:
        return ask
    tail = ""
    while ask and ask[-1] in "?!.":
        tail = ask[-1] + tail
        ask = ask[:-1]
    pre = rng.random() < 0.55
    suf = rng.random() < 0.65 or not pre
    if pre:
        ask = rng.choice(CALC_PREFIX_WRAPPERS) + ask
    if suf:
        ask = f"{ask} {rng.choice(banter.CALC_SUFFIXES)}"
    return ask + tail


def _make_multi_op_calc(rng: random.Random) -> tuple[str, str]:
    """Generate a 3- to 5-operand precedence/parenthesized or chained expression."""
    a, b, c = _pick_operand(rng, 2), _pick_operand(rng, 2), _pick_operand(rng, 2)
    op1, op2 = rng.choice(("+", "-")), rng.choice(("*", "/"))
    b = rng.randint(2, 9) if (op2 == "/" and b == 0) else b
    c = rng.randint(2, 9) if (op2 == "/" and c == 0) else c
    pattern = rng.randint(0, 29)
    if pattern == 0:
        expr, spaced = f"{a}{op1}{b}{op2}{c}", f"{a} {op1} {b} {op2} {c}"
    elif pattern == 1:
        expr, spaced = f"{a}{op2}{b}{op1}{c}", f"{a} {op2} {b} {op1} {c}"
    elif pattern == 2:
        expr, spaced = f"({a}{op1}{b}){op2}{c}", f"({a} {op1} {b}) {op2} {c}"
    elif pattern == 3:
        expr, spaced = f"{a}{op2}({b}{op1}{c})", f"{a} {op2} ({b} {op1} {c})"
    elif pattern == 4:
        pa, pb, pc = abs(a) or 2, abs(b) or 3, abs(c) or 2
        expr, spaced = f"-({pa}{op1}{pb})*{pc}", f"-({pa} {op1} {pb}) * {pc}"
    elif pattern == 5:
        d = rng.randint(1, 20)
        pa, pb, pc = abs(a) + 20, rng.randint(2, 9), rng.randint(2, 12)
        expr, spaced = f"{pa}-{pb}*{pc}+{d}", f"{pa} - {pb} * {pc} + {d}"
    elif pattern == 6:
        pa, pb, pc = rng.randint(2, 99), rng.randint(2, 99), rng.randint(2, 12)
        expr, spaced = f"{pa}-({pb}-{pc})", f"{pa} - ({pb} - {pc})"
    elif pattern == 7:
        pa, pb, pc, pd = rng.randint(2, 99), rng.randint(2, 99), rng.randint(2, 12), rng.randint(2, 12)
        expr, spaced = f"{pa}*{pb}+{pc}*{pd}", f"{pa}*{pb} + {pc}*{pd}"
    elif pattern == 8:
        pa, pb, pc, pd = rng.randint(2, 40), rng.randint(2, 40), rng.randint(2, 9), rng.randint(2, 40)
        expr, spaced = f"(({pa}+{pb})*{pc})-{pd}", f"(({pa} + {pb}) * {pc}) - {pd}"
    elif pattern == 9:
        pa, pb, pc, pd = rng.randint(30, 120), rng.randint(2, 29), rng.randint(2, 9), rng.randint(2, 9)
        expr, spaced = f"({pa}-{pb})/({pc}*{pd})", f"({pa} - {pb}) / ({pc} * {pd})"
    elif pattern == 10:
        pa, pb, pc, pd = rng.randint(5, 50), rng.randint(5, 50), rng.randint(10, 30), rng.randint(2, 9)
        expr, spaced = f"({pa}+{pb})*({pc}-{pd})", f"({pa} + {pb}) * ({pc} - {pd})"
    elif pattern == 11:
        pa, pb, pc, pd, pe = (
            rng.randint(10, 50), rng.randint(2, 9), rng.randint(2, 9),
            rng.randint(2, 9), rng.randint(2, 9),
        )
        expr, spaced = f"{pa}-{pb}*{pc}+{pd}*{pe}", f"{pa} - {pb} * {pc} + {pd} * {pe}"
    elif pattern == 12:
        pa, pb, pc, pd, pe = (
            rng.randint(2, 12), rng.randint(2, 12), rng.randint(2, 12),
            rng.randint(4, 40), rng.randint(2, 9),
        )
        expr, spaced = f"{pa}*({pb}+{pc})-{pd}/{pe}", f"{pa} * ({pb} + {pc}) - {pd} / {pe}"
    elif pattern == 13:
        pa, pb, pc, pd = rng.randint(20, 99), rng.randint(2, 19), rng.randint(2, 9), rng.randint(2, 15)
        expr, spaced = f"(({pa}-{pb})/{pc})*{pd}", f"(({pa} - {pb}) / {pc}) * {pd}"
    elif pattern == 14:
        pa, pb, pc = rng.randint(20, 400), rng.randint(2, 12), rng.randint(2, 9)
        expr, spaced = f"{pa}/{pb}/{pc}", f"{pa} / {pb} / {pc}"
    elif pattern == 15:
        pa, pb, pc = rng.randint(40, 200), rng.randint(5, 30), rng.randint(2, 25)
        expr, spaced = f"{pa}-{pb}-{pc}", f"{pa} - {pb} - {pc}"
    elif pattern == 16:
        pa, pb, pc = rng.randint(2, 99), rng.randint(2, 99), rng.randint(2, 99)
        expr, spaced = f"{pa}+{pb}+{pc}", f"{pa} + {pb} + {pc}"
    elif pattern == 17:
        pa, pb, pc = rng.randint(2, 20), rng.randint(2, 20), rng.randint(2, 12)
        expr, spaced = f"{pa}*{pb}*{pc}", f"{pa} * {pb} * {pc}"
    elif pattern == 18:
        pa, pb, pc, pd = rng.randint(2, 15), rng.randint(3, 40), rng.randint(3, 40), rng.randint(5, 80)
        expr, spaced = f"{pa}*({pb}+{pc})-{pd}", f"{pa} * ({pb} + {pc}) - {pd}"
    elif pattern == 19:
        pa, pb, pc, pd = rng.randint(2, 15), rng.randint(20, 60), rng.randint(2, 19), rng.randint(5, 50)
        expr, spaced = f"{pa}*({pb}-{pc})+{pd}", f"{pa} * ({pb} - {pc}) + {pd}"
    elif pattern == 20:
        pa, pb, pc, pd = rng.randint(20, 300), rng.randint(5, 80), rng.randint(2, 12), rng.randint(5, 60)
        expr, spaced = f"{pa}+{pb}*{pc}-{pd}", f"{pa} + {pb} * {pc} - {pd}"
    elif pattern in (21, 26):
        pa, pb, pc, pd = rng.randint(80, 960), rng.randint(2, 9), rng.randint(2, 6), rng.randint(2, 5)
        expr, spaced = f"{pa}/{pb}/{pc}/{pd}", f"{pa} / {pb} / {pc} / {pd}"
    elif pattern in (22, 27):
        pa, pb, pc, pd = rng.randint(60, 250), rng.randint(5, 25), rng.randint(5, 25), rng.randint(2, 20)
        expr, spaced = f"{pa}-{pb}-{pc}-{pd}", f"{pa} - {pb} - {pc} - {pd}"
    elif pattern in (23, 28):
        pa, pb, pc, pd = rng.randint(5, 99), rng.randint(5, 99), rng.randint(5, 99), rng.randint(5, 99)
        expr, spaced = f"{pa}+{pb}+{pc}+{pd}", f"{pa} + {pb} + {pc} + {pd}"
    elif pattern in (24, 29):
        d1 = f"{rng.randint(1, 50)}.{rng.choice(('25', '5', '75', str(rng.randint(1, 9))))}"
        d2 = f"{rng.randint(1, 50)}.{rng.choice(('25', '5', '75', str(rng.randint(1, 9))))}"
        pc = rng.randint(2, 15)
        dop = rng.choice(("+", "-"))
        expr, spaced = f"({d1}{dop}{d2})*{pc}", f"({d1} {dop} {d2}) * {pc}"
    else:
        pa, pb, pc, pd = rng.randint(2, 9), rng.randint(1, 9), rng.randint(2, 9), rng.randint(2, 9)
        if rng.random() < 0.25:
            expr, spaced = f"{pa}/({pb}-{pb})", f"{pa} / ({pb} - {pb})"
        else:
            expr, spaced = f"{pa}*({pb}+{pc}*{pd})", f"{pa} * ({pb} + {pc} * {pd})"
    shown = expr if rng.random() < 0.50 else spaced
    ask = rng.choice((
        f"what is {shown}?", f"what's {shown}?", f"compute {shown}",
        f"calculate {shown}", f"solve {shown}", f"evaluate {shown}",
        f"math: {shown}", f"eval: {shown}", shown,
    ))
    expr = expr.replace("+-", "-").replace("--", "+")
    return _wrap_calc(rng, ask), expr


def _make_word_calc(rng: random.Random, op: str) -> tuple[str, str]:
    """Generate small word-number arithmetic (both bare and wrapped forms)."""
    a = rng.choice(list(SMALL_WORDS))
    b = rng.choice(list(SMALL_WORDS))
    if b == a and a in (25, 45):
        b = rng.choice([k for k in SMALL_WORDS if k != a])
    w = rng.choice(OP_WORDS[op])
    ask = rng.choice((
        f"what is {SMALL_WORDS[a]} {w} {SMALL_WORDS[b]}?",
        f"{SMALL_WORDS[a]} {w} {SMALL_WORDS[b]}",
        f"compute {SMALL_WORDS[a]} {w} {SMALL_WORDS[b]}",
        f"calculate {SMALL_WORDS[a]} {w} {SMALL_WORDS[b]}",
    ))
    return _wrap_calc(rng, ask), f"{a}{op}{b}"


SCALE_WORDS: tuple[tuple[str, int], ...] = (("thousand", 1_000), ("million", 1_000_000))


def _make_scaled_calc(rng: random.Random, op: str) -> tuple[str, str]:
    """Generate arithmetic with spoken scale words ('1 million divided by 100', 'five thousand + 250')."""
    scale_word, scale_mult = rng.choice(SCALE_WORDS)
    if scale_mult == 1_000_000:
        lead = rng.randint(1, 90)
        b_v = rng.choice((2, 4, 5, 10, 20, 25, 50, 100, 250, 500, 1000)) if op in ("*", "/") else rng.randint(1, 9999)
    else:
        lead = rng.randint(1, 90)
        b_v = rng.choice((2, 4, 5, 10, 25, 50, 100, 250, 500)) if op in ("*", "/") else rng.randint(1, 9999)
    lead_text = SMALL_WORDS[lead] if (lead in SMALL_WORDS and rng.random() < 0.35) else str(lead)
    lhs_text = f"{lead_text} {scale_word}"
    lhs_val = lead * scale_mult
    w = rng.choice(OP_WORDS[op])
    ask = rng.choice((
        f"{lhs_text} {w} {b_v}",
        f"what is {lhs_text} {w} {b_v}?",
        f"{lhs_text} {op} {b_v}",
        f"compute {lhs_text} {w} {b_v}",
    ))
    return ask, f"{lhs_val}{op}{b_v}"


def _make_special_calc(rng: random.Random) -> tuple[str, str]:
    """Generate verbal two-step, percent, comma/currency, spoken-negative, unary, and word-problem calc."""
    roll = rng.random()
    if roll < 0.26:
        a, b, c = rng.randint(2, 99), rng.randint(2, 99), rng.randint(2, 12)
        conn = rng.choice(("then", "next", "after that", "and then"))
        mode = rng.randrange(15)
        if mode == 0:
            ask = rng.choice((
                f"add {a} and {b} {conn} multiply by {c}",
                f"add {a} to {b}, {conn} times {c}",
                f"what is {a} plus {b} {conn} times {c}",
                f"sum {a} and {b}, {conn} times {c}",
                f"add {a} with {b}, {conn} multiply by {c}",
            ))
            return _wrap_calc(rng, ask), f"({a}+{b})*{c}"
        if mode == 1:
            ask = rng.choice((
                f"multiply {a} by {b} and subtract {c}",
                f"{a} times {b}, {conn} take away {c}",
                f"{a} times {b}, followed by minus {c}",
                f"take {a} times {b}, {conn} subtract {c}",
                f"take {a} times {b} and take away {c}",
                f"multiply {a} by {b}, {conn} deduct {c}",
            ))
            return _wrap_calc(rng, ask), f"{a}*{b}-{c}"
        if mode == 2:
            return _wrap_calc(rng, f"subtract {c} from {a} {conn} divide by {b}"), f"({a}-{c})/{b}"
        if mode == 3:
            return _wrap_calc(rng, f"double {a} and {conn} add {b}"), f"{a}*2+{b}"
        if mode == 4:
            return _wrap_calc(rng, f"triple {a} {conn} subtract {b}"), f"{a}*3-{b}"
        if mode == 5:
            return _wrap_calc(rng, f"{a} plus {b}, all divided by {c}"), f"({a}+{b})/{c}"
        if mode == 6:
            return _wrap_calc(rng, f"start with {a}, subtract {b}, {conn} subtract {c}"), f"{a}-{b}-{c}"
        if mode == 7:
            return _wrap_calc(rng, f"first multiply {a} by {b}, {conn} divide by {c}"), f"{a}*{b}/{c}"
        if mode == 8:
            return _wrap_calc(rng, f"take {a}, add {b}, {conn} divide by {c}"), f"({a}+{b})/{c}"
        if mode == 9:
            return _wrap_calc(rng, f"multiply {a} and {b}, {conn} add {c}"), f"{a}*{b}+{c}"
        if mode == 10:
            return _wrap_calc(rng, f"take {a} minus {b}, {conn} multiply by {c}"), f"({a}-{b})*{c}"
        if mode == 11:
            return _wrap_calc(rng, f"add {a} and {b}, {conn} divide by {c}"), f"({a}+{b})/{c}"
        if mode == 12:
            ask = rng.choice((
                f"{a} plus {b} minus {c}",
                f"what is {a} plus {b} minus {c}?",
                f"{a} plus {b}, {conn} minus {c}",
            ))
            return _wrap_calc(rng, ask), f"{a}+{b}-{c}"
        if mode == 13:
            ask = rng.choice((
                f"{a} minus {b} plus {c}",
                f"{a} plus {b} plus {c}",
                f"{a} plus {b}, {conn} add {c}",
            ))
            expr = f"{a}-{b}+{c}" if "minus" in ask else f"{a}+{b}+{c}"
            return _wrap_calc(rng, ask), expr
        return _wrap_calc(rng, f"half of {a}, {conn} add {b}"), f"{a}/2+{b}"
    if roll < 0.37:
        p = rng.choice(("2.5", "5", "7.5", "10", "12.5", "15", "20", "25", "50", "75"))
        a = rng.randint(20, 2000)
        ask = rng.choice((
            f"what is {p}% of {a}", f"what's {p}% of {a}?",
            f"{p} percent of {a}", f"find {p}% of {a}",
        ))
        return _wrap_calc(rng, ask), f"{p}*{a}/100"
    if roll < 0.52:
        a, b = rng.randint(1000, 99999), rng.randint(1000, 9999)
        c_small = rng.randint(2, 25)
        cmode = rng.randrange(9)
        if cmode == 0:
            ca, cb = f"{a:,}.{rng.choice(('25', '50', '75'))}", f"{b:,}.{rng.choice(('25', '50', '75'))}"
            return f"combine ${ca} with ${cb}", f"{ca.replace(',', '')}+{cb.replace(',', '')}"
        if cmode == 1:
            return _wrap_calc(rng, f"{a:,} + {b:,}"), f"{a}+{b}"
        if cmode == 2:
            return _wrap_calc(rng, f"{a:,} - {b:,}"), f"{a}-{b}"
        if cmode == 3:
            return _wrap_calc(rng, f"what is ${a} plus ${b}"), f"{a}+{b}"
        if cmode == 4:
            return _wrap_calc(rng, f"what is ${a:,} plus ${b:,}?"), f"{a}+{b}"
        if cmode == 5:
            ask = rng.choice((
                f"total cost of ${a} and ${b}",
                f"total of ${a} and ${b}",
                f"sum ${a} and ${b}",
                f"add ${a} and ${b}",
                f"combine ${a} and ${b}",
                f"how much is ${a} and ${b} together?",
            ))
            return _wrap_calc(rng, ask), f"{a}+{b}"
        if cmode == 6:
            ask = rng.choice((f"${a} minus ${b}", f"subtract ${b} from ${a}"))
            return _wrap_calc(rng, ask), f"{a}-{b}"
        if cmode == 7:
            return _wrap_calc(rng, f"split ${a} among {c_small} people"), f"{a}/{c_small}"
        return _wrap_calc(rng, f"{c_small} items at ${b} each, total?"), f"{c_small}*{b}"
    if roll < 0.63:
        a, b = rng.randint(10, 999), rng.randint(2, 99)
        neg_mode = rng.randrange(5)
        if neg_mode == 0:
            return f"what is negative {a} plus {b}", f"-{a}+{b}"
        if neg_mode == 1:
            ask = rng.choice((f"{a} minus negative {b}", f"{a} - -{b}"))
            return ask, f"{a}+{b}"
        if neg_mode == 2:
            return f"negative {a} times {b}", f"-{a}*{b}"
        if neg_mode == 3:
            return f"negative {a} minus {b}", f"-{a}-{b}"
        return f"what is {a} plus negative {b}", f"{a}-{b}"
    if roll < 0.78:
        a = rng.randint(4, 999)
        ask, expr = rng.choice((
            (f"what is {a} squared", f"{a}*{a}"),
            (f"{a} squared", f"{a}*{a}"),
            (f"compute {a} squared", f"{a}*{a}"),
            (f"square {a}", f"{a}*{a}"),
            (f"double {a}", f"{a}*2"),
            (f"what is double {a}?", f"{a}*2"),
            (f"triple {a}", f"{a}*3"),
            (f"what is triple {a}?", f"{a}*3"),
            (f"half of {a}", f"{a}/2"),
            (f"what is half of {a}?", f"{a}/2"),
            (f"a quarter of {a}", f"{a}/4"),
            (f"what is a quarter of {a}?", f"{a}/4"),
        ))
        return _wrap_calc(rng, ask), expr
    if roll < 0.91:
        a, b = rng.randint(10, 999), rng.randint(2, 99)
        return rng.choice((
            (f"I have {a} apples and eat {b}. How many are left?", f"{a}-{b}"),
            (f"I had {a} dollars and spent {b}, what remains?", f"{a}-{b}"),
            (f"the depot held {a} barrels and shipped {b} out, how many left?", f"{a}-{b}"),
            (f"battery started at {a} units and drained {b}, what is left?", f"{a}-{b}"),
            (f"tank started with {a} gallons and used {b}, how much remains?", f"{a}-{b}"),
            (f"{a} boxes with {b} pens each, how many pens?", f"{a}*{b}"),
            (f"{a} tickets at {b} dollars each, total cost?", f"{a}*{b}"),
            (f"a chef prepped {a} pans with {b} rolls each, total rolls?", f"{a}*{b}"),
            (f"a farmer stacked {a} pallets with {b} bags each, how many bags?", f"{a}*{b}"),
            (f"each rack holds {a} coats across {b} racks, how many coats?", f"{a}*{b}"),
            (f"each bin carries {a} bolts across {b} bins, total bolts?", f"{a}*{b}"),
            (f"each crate packs {a} jars across {b} crates, total jars?", f"{a}*{b}"),
            (f"a train travels {a} miles per hour for {b} hours, how far?", f"{a}*{b}"),
            (f"dinner came to {a} dollars for {b} friends, how much each?", f"{a}/{b}"),
            (f"started with {a} pages and read {b}, how many pages left?", f"{a}-{b}"),
            (f"working {b} hours at {a} dollars an hour earns how much?", f"{a}*{b}"),
            (f"rent is {a} and utilities are {b}, what is the monthly total?", f"{a}+{b}"),
            (f"paid ${a} for parts and ${b} for labor, total bill?", f"{a}+{b}"),
            (f"item costs ${a} and another costs ${b}, total cost?", f"{a}+{b}"),
            (f"a jacket listed at {a} dollars gets a {b} dollar discount, final price?", f"{a}-{b}"),
        ))
    a, b, c = rng.randint(2, 12), rng.randint(4, 30), rng.randint(2, 20)
    big = rng.randint(80, 400)
    return rng.choice((
        (f"ordered {a} binders at {b} dollars plus a {c} dollar shipping fee, total?", f"{a}*{b}+{c}"),
        (f"budget was {big} dollars, paid {b} for tools and {c} for tape, left?", f"{big}-{b}-{c}"),
        (f"{a} cartons of {b} cans divided across {c} coolers, cans per cooler?", f"{a}*{b}/{c}"),
        (f"picked up {a} trays of {b} muffins and ate {c}, how many left?", f"{a}*{b}-{c}"),
        (f"bought {a} boxes of {b} bulbs and tossed {c} broken ones, usable count?", f"{a}*{b}-{c}"),
        (f"opened {a} sleeves of {b} screws and discarded {c} bent ones, good count?", f"{a}*{b}-{c}"),
        (f"{a} members pitched in {b} dollars each then paid a {c} dollar hall fee, remaining?", f"{a}*{b}-{c}"),
        (f"drove {big} miles in {a} hours then {c} bonus miles, average per hour plus {c}?", f"{big}/{a}+{c}"),
    ))


def _make_binary_calc(rng: random.Random, op: str, use_prefix: bool) -> tuple[str, str]:
    """Generate a single binary calc prompt (integer or decimal operands, optional op typo)."""
    # Explicit share of bare and worded 1-2 digit expressions so short forms ('2+9', '5 times 6') stay sharp
    if not use_prefix and rng.random() < 0.14:
        a_v = rng.randint(1, 99) if rng.random() < 0.35 else rng.randint(1, 9)
        b_v = rng.randint(1, 99) if rng.random() < 0.35 else rng.randint(1, 9)
        if rng.random() < 0.50:
            ask = f"{a_v}{op}{b_v}" if rng.random() < 0.6 else f"{a_v} {op} {b_v}"
            return ask, f"{a_v}{op}{b_v}"
        word = rng.choice(OP_WORDS[op])
        ask = rng.choice(persona.CALC_INFIX).format(a=a_v, b=b_v, op=op, w=word)
        return _wrap_calc(rng, ask), f"{a_v}{op}{b_v}"
    if rng.random() < DECIMAL_OPERAND_P:
        a_s = _pick_decimal_operand(rng)
        b_s = _pick_decimal_operand(rng) if rng.random() < 0.5 else str(_pick_operand(rng, 3))
    else:
        a_v, b_v = _pick_operand(rng), _pick_operand(rng)
        if op == "/" and rng.random() < 0.04:
            b_v = 0
        a_s, b_s = str(a_v), str(b_v)
    if use_prefix:
        if op in CALC_PREFIX_TYPOS and rng.random() < CALC_OP_TYPO_P:
            ask = rng.choice(CALC_PREFIX_TYPOS[op]).format(a=a_s, b=b_s)
        else:
            ask = rng.choice(persona.CALC_PREFIX[op]).format(a=a_s, b=b_s)
    else:
        word = rng.choice(CALC_OP_TYPOS[op]) if rng.random() < CALC_OP_TYPO_P else rng.choice(OP_WORDS[op])
        ask = rng.choice(persona.CALC_INFIX).format(a=a_s, b=b_s, op=op, w=word)
    expr = f"{a_s}{op}{b_s}".replace("+-", "-").replace("--", "+")
    return _wrap_calc(rng, ask), expr


RESET_PREFIXES: tuple[str, ...] = (
    "actually forget that, ", "scratch that, ", "never mind that, ", "new question, ",
)


def _make_calc_turn(rng: random.Random, prev_val: str | None = None) -> tuple[str, str | None]:
    op = rng.choice(list(OP_WORDS))
    if prev_val is not None and rng.random() < 0.80:
        if len(prev_val) <= 12 and rng.random() < 0.24:
            ask, expr = rng.choice((
                ("double that", f"{prev_val}*2"),
                ("now double that", f"{prev_val}*2"),
                ("double it", f"{prev_val}*2"),
                ("now double it", f"{prev_val}*2"),
                ("twice that", f"{prev_val}*2"),
                ("ok twice that", f"{prev_val}*2"),
                ("and twice that", f"{prev_val}*2"),
                ("triple that", f"{prev_val}*3"),
                ("now triple that", f"{prev_val}*3"),
                ("half of that", f"{prev_val}/2"),
                ("now half of that", f"{prev_val}/2"),
                ("split it in half", f"{prev_val}/2"),
                ("a quarter of that", f"{prev_val}/4"),
                ("now a quarter of that", f"{prev_val}/4"),
                ("square that", f"{prev_val}*{prev_val}"),
                ("now square that", f"{prev_val}*{prev_val}"),
            ))
        else:
            b_s = _pick_decimal_operand(rng) if rng.random() < 0.15 else str(
                rng.randint(2, 9) if op == "/" else _pick_operand(rng, max_digits=3)
            )
            if op == "/" and b_s in ("0", "-0", "0.0"):
                b_s = str(rng.randint(2, 9))
            ask = rng.choice(persona.CALC_FOLLOWUP[op]).format(b=b_s)
            expr = f"{prev_val}{op}{b_s}".replace("+-", "-").replace("--", "+")
    else:
        style = rng.random()
        if style < 0.015:
            # Non-div-by-zero int64 overflow gives real training signal for calc_overflow replies.
            big_a = rng.randint(2_000_000_000, 9_999_999_999)
            big_b = rng.randint(2_000_000_000, 9_999_999_999)
            ask, expr = f"what is {big_a} * {big_b}?", f"{big_a}*{big_b}"
        elif style < 0.025:
            # Malformed grounded arithmetic gives real training signal for error:calc replies.
            a_v, b_v = rng.randint(2, 99), rng.randint(2, 99)
            ask, expr = rng.choice((
                (f"compute {a_v} */ {b_v}", f"{a_v}*/{b_v}"),
                (f"what is ({a_v} + {b_v}?", f"({a_v}+{b_v}"),
                (f"solve {a_v} /* {b_v}", f"{a_v}/*{b_v}"),
            ))
        elif style < 0.19:
            ask, expr = _make_multi_op_calc(rng)
        elif style < 0.28:
            ask, expr = _make_word_calc(rng, op)
        elif style < 0.35:
            ask, expr = _make_scaled_calc(rng, op)
        elif style < 0.60:
            ask, expr = _make_special_calc(rng)
        else:
            ask, expr = _make_binary_calc(rng, op, use_prefix=style < 0.78)
        if prev_val is not None and rng.random() < 0.30:
            ask = rng.choice(RESET_PREFIXES) + ask

    call = Call("calc", expr)
    pool = persona.REPLIES["calc"]
    out_val: str | None = None
    allow_opener = True
    try:
        result = calculate(call.arg)
        out_val = result
        pool = _result_pool(rng, persona.calc_special(result), "calc")
    except CalcError as exc:
        result = f"error:{exc.code}"
        if exc.code == "div0":
            pool = persona.REPLIES["calc_div0"]
        elif exc.code == "overflow":
            pool = persona.REPLIES["calc_overflow"]
        else:
            pool = persona.REPLIES["calc_error"]
        allow_opener = False
    turn = (f"<|u|>{_noisy(rng, ask)}<|a|>{format_call(call)}"
            f"<|r|>{result}<|a|>{_reply(rng, pool, allow_opener=allow_opener, r=result)}")
    return turn, out_val


def _compound_duration(rng: random.Random) -> tuple[str, str, int]:
    """Return (spoken duration, canonical two-unit arg, seconds) for h+m, m+s, or h+s."""
    roll = rng.random()
    if roll < 0.40:
        h = 1 if rng.random() < 0.65 else rng.randint(2, 12)
        m = rng.randint(5, 55)
        hu = "hour" if h == 1 else "hours"
        dur = rng.choice((
            f"{h} {hu} and {m} minutes", f"{h} {hu} {m} minutes",
            f"{m} minutes and {h} {hu}", f"{m} min and {h} hr", f"{m} mins and {h} {hu}",
            f"{m} mins and {h} hr", f"{m} min and {h} {hu}",
            f"{h} hr {m} min", f"{h}h{m}m",
        ))
        return dur, f"{h}h{m}m", h * 3600 + m * 60
    if roll < 0.72:
        m, s = rng.randint(2, 30), rng.randint(5, 55)
        dur = rng.choice((
            f"{m} minutes {s} seconds", f"{m} minutes and {s} seconds",
            f"{s} seconds and {m} minutes", f"{s} secs and {m} min", f"{s} secs and {m} mins",
            f"{m} min {s} sec", f"{m} mins {s} secs", f"{m}m{s}s",
        ))
        return dur, f"{m}m{s}s", m * 60 + s
    h = 1 if rng.random() < 0.60 else rng.randint(2, 12)
    s = rng.randint(5, 55)
    hu = "hour" if h == 1 else "hours"
    dur = rng.choice((
        f"{h} {hu} and {s} seconds", f"{h} {hu} {s} seconds",
        f"{s} seconds and {h} {hu}", f"{s} secs and {h} hr",
        f"{h} hr {s} sec", f"{h} hr and {s} secs", f"{h}h{s}s",
    ))
    return dur, f"{h}h{s}s", h * 3600 + s


def _half_decimal_duration(rng: random.Random) -> tuple[str, str, int]:
    """Return (spoken decimal duration, canonical arg, seconds) for x.5 hours/minutes."""
    if rng.random() < 0.55:
        h = rng.randint(1, 12)
        return f"{h}.5 hours", f"{h}h30m", h * 3600 + 1800
    m = rng.randint(1, 30)
    return f"{m}.5 minutes", f"{m}m30s", m * 60 + 30


def _pick_timer_spec(rng: random.Random) -> tuple[str, str, int, bool, bool]:
    """Return (spoken_dur, canonical_arg, secs, used_unit_typo, is_hyphen)."""
    used_unit_typo = False
    t_roll = rng.random()
    if t_roll < 0.20:
        dur, arg, secs = rng.choice(WORD_TIMERS)
        return dur, arg, secs, False, False
    if t_roll < 0.38:
        dur, arg, secs = _compound_duration(rng)
        return dur, arg, secs, False, False
    if t_roll < 0.46:
        dur, arg, secs = _half_decimal_duration(rng)
        return dur, arg, secs, False, False
    u_roll = rng.random()
    if u_roll < 0.36:
        n, base, code, mult = rng.randint(1, TIMER_MAX_SECS), "second", "s", 1
    elif u_roll < 0.74:
        n, base, code, mult = rng.randint(1, TIMER_MAX_MINS), "minute", "m", 60
    else:
        if rng.random() < 0.70:
            n = rng.randint(1, 24)
        elif rng.random() < 0.50:
            n = rng.choice(LONG_HOUR_VALUES)
        else:
            n = rng.randint(25, TIMER_MAX_HOURS)
        base, code, mult = "hour", "h", 3600
    abbr = rng.random()
    if abbr < 0.12:
        dur = f"{n}{code}"
    elif abbr < 0.12 + UNIT_TYPO_P:
        dur = f"{n} {rng.choice(TIMER_UNIT_TYPOS[code])}"
        used_unit_typo = True
    elif abbr < 0.48:
        short = {"s": "sec", "m": "min", "h": "hr"}[code]
        unit = short if (n == 1 or rng.random() < 0.5) else f"{short}s"
        dur = f"{n} {unit}"
    elif abbr < 0.62:
        return f"{n}-{base}", f"{n}{code}", n * mult, False, True
    else:
        singular_p = (
            LONG_HOUR_SINGULAR_P if code == "h" and n > 24 else DEFAULT_HOUR_SINGULAR_P
        )
        dur = f"{n} {base}" if (n == 1 or rng.random() < singular_p) else f"{n} {base}s"
    return dur, f"{n}{code}", n * mult, used_unit_typo, False


def _make_timer_turn(rng: random.Random) -> tuple[str, tuple[str, str, int] | None]:
    if rng.random() < 0.02:
        unit_name, code = rng.choice((("seconds", "s"), ("minutes", "m"), ("hours", "h")))
        ask = rng.choice((f"set a timer for 0 {unit_name}", f"timer 0 {unit_name}", f"start a 0 {unit_name} countdown"))
        call = Call("timer", f"0{code}")
        reply_text = _reply(rng, persona.REPLIES["timer_error"], allow_opener=False)
        return f"<|u|>{_ask(rng, ask)}<|a|>{format_call(call)}<|r|>error:timer<|a|>{reply_text}", None
    dur, arg, secs, used_unit_typo, is_hyphen = _pick_timer_spec(rng)
    if is_hyphen:
        template = rng.choice(banter.HYPHEN_TIMER_REQUESTS)
    else:
        template = rng.choice(TIMER_TEMPLATES)
    ask = template.format(dur=dur)
    prompt = _noisy(rng, _wrap(rng, ask)) if used_unit_typo else _ask(rng, ask)
    call = Call("timer", arg)
    reply_text = _reply(rng, _result_pool(rng, persona.timer_special(secs), "timer"), r=secs)
    if secs == 1:
        reply_text = reply_text.replace("1 seconds", "1 second")
    turn = f"<|u|>{prompt}<|a|>{format_call(call)}<|r|>{secs}<|a|>{reply_text}"
    return turn, (dur, arg, secs)


def _format_cancel_reply(rng: random.Random, removed: int) -> str:
    pool = persona.REPLIES["cancel_timer_none"] if removed == 0 else persona.REPLIES["cancel_timer"]
    text = _reply(rng, pool, r=removed)
    if removed == 1:
        text = text.replace("1 timers", "1 timer")
    return text


def _make_cancel_timer_turn(
    rng: random.Random,
    active_timers: list[tuple[str, str, int]] | None = None,
) -> str:
    """Generate a `cancel_timer` turn (`all`, `<dur>`, or zero-duration error), updating `active_timers`."""
    if rng.random() < 0.02:
        unit_name, code = rng.choice((("seconds", "s"), ("minutes", "m"), ("hours", "h")))
        ask = rng.choice((f"cancel the 0 {unit_name} timer", f"stop 0 {unit_name} timer"))
        call = Call("cancel_timer", f"0{code}")
        reply_text = _reply(rng, persona.REPLIES["cancel_timer_error"], allow_opener=False)
        return f"<|u|>{_ask(rng, ask)}<|a|>{format_call(call)}<|r|>error:cancel_timer<|a|>{reply_text}"
    has_active = bool(active_timers)
    if has_active and active_timers is not None:
        if rng.random() < 0.45:
            ask = rng.choice(CANCEL_TIMER_ALL_REQUESTS)
            prompt = _ask(rng, ask)
            call = Call("cancel_timer", "all")
            removed = len(active_timers)
            active_timers.clear()
        else:
            if rng.random() < 0.85:
                dur, arg, target_secs = rng.choice(active_timers)
                used_typo = any(w in dur for ws in TIMER_UNIT_TYPOS.values() for w in ws)
                is_hyphen = "-" in dur
            else:
                dur, arg, target_secs, used_typo, is_hyphen = _pick_timer_spec(rng)
            pool = banter.HYPHEN_CANCEL_TIMER_DUR if is_hyphen else CANCEL_TIMER_DUR_TEMPLATES
            ask = rng.choice(pool).format(dur=dur)
            prompt = _noisy(rng, _wrap(rng, ask)) if used_typo else _ask(rng, ask)
            call = Call("cancel_timer", arg)
            kept = [t for t in active_timers if t[2] != target_secs]
            removed = len(active_timers) - len(kept)
            active_timers[:] = kept
    elif rng.random() < 0.55:
        ask = rng.choice(CANCEL_TIMER_ALL_REQUESTS)
        prompt = _ask(rng, ask)
        call = Call("cancel_timer", "all")
        removed = rng.choices((0, 1, 2), (0.45, 0.40, 0.15))[0]
    else:
        dur, arg, _, used_typo, is_hyphen = _pick_timer_spec(rng)
        pool = banter.HYPHEN_CANCEL_TIMER_DUR if is_hyphen else CANCEL_TIMER_DUR_TEMPLATES
        ask = rng.choice(pool).format(dur=dur)
        prompt = _noisy(rng, _wrap(rng, ask)) if used_typo else _ask(rng, ask)
        call = Call("cancel_timer", arg)
        removed = rng.choices((0, 1), (0.50, 0.50))[0]
    reply_text = _format_cancel_reply(rng, removed)
    return f"<|u|>{prompt}<|a|>{format_call(call)}<|r|>{removed}<|a|>{reply_text}"


def _make_compound_turn(rng: random.Random) -> str:
    a, b = rng.randint(2, 999), rng.randint(2, 999)
    c, d = rng.randint(2, 99), rng.randint(2, 99)
    dur, _, _ = rng.choice(WORD_TIMERS)
    op = rng.choice(("+", "-", "*"))
    patterns = (
        f"what is {a} times {b} and add {c} and {d}",
        f"what's {a} * {b}, add {c} and {d} and remind me in {dur}",
        f"compute {a} plus {b} and set a timer for {dur}",
        f"what is {a}{op}{b} and what time is it",
        f"what is {a} {op} {b} and tell me the time",
        f"{a}{op}{b} and set a timer for {dur}",
        f"what time is it and what is {a} minus {b}?",
        f"tell me the time and set a timer for {dur}",
        f"set a timer for {dur} and tell me the time",
        f"set a timer for {dur} and compute {c}{op}{d}",
        f"set a timer for {dur} and calculate {a} {op} {b}",
        f"timer for {dur} and {c}{op}{d}",
        f"set a timer for {rng.randint(1, 30)}m and compute {c}*{d}",
    )
    ask = rng.choice(patterns)
    _, replies = banter.INTENTS["compound_deflect"]
    return f"<|u|>{_noisy(rng, ask, allow_punct=True)}<|a|>{_reply(rng, replies)}"


def _numeric_chat_prompt(rng: random.Random, tmpl: str) -> str:
    """Fill a numeric chat template while keeping score-style prompts logically consistent."""
    n = rng.choice((4, 8, 16, 32, 64)) if "-bit" in tmpl else rng.randint(2, 99)
    m = rng.randint(2, 99)
    if "scored {n} out of {m}" in tmpl:
        n = rng.randint(2, m)
    return tmpl.format(
        n=n, m=m,
        pin=f"{rng.randint(10, 99)}{rng.randint(10, 99)}",
        topic=rng.choice(banter.OOD_TOPICS),
    )


def _make_hard_negative_turn(rng: random.Random) -> str:
    """Chat turn containing digits, durations, time idioms, alarms, or ANSI keys (NO tool call)."""
    roll = rng.random()
    if roll < 0.18:
        if rng.random() < 0.55:
            ask = str(_pick_operand(rng, max_digits=4))
        else:
            ask = f"{_pick_operand(rng, max_digits=3)} {_pick_operand(rng, max_digits=3)}"
        return f"<|u|>{ask}<|a|>{_reply(rng, banter.BARE_NUM_REPLIES)}"
    if roll < 0.38:
        tmpl = rng.choice(banter.NUM_CHAT_TEMPLATES)
        ask = _numeric_chat_prompt(rng, tmpl)
        return f"<|u|>{_ask(rng, ask, allow_punct=True)}<|a|>{_reply(rng, banter.NUM_CHAT_REPLIES)}"
    if roll < 0.54:
        r_neg = rng.random()
        if r_neg < 0.42:
            ask = rng.choice(banter.NEGATED_TIMER_TEMPLATES).format(n=rng.randint(2, 99))
        elif r_neg < 0.72:
            d = rng.choice((50, 100, 200, 400, 500, 800, 1500))
            ask = rng.choice(banter.PAST_DURATION_TWO_NUM_TEMPLATES).format(d=d, n=rng.randint(2, 95))
        else:
            dur = (
                _compound_duration(rng)[0] if rng.random() < 0.65 else _half_decimal_duration(rng)[0]
            )
            ask = rng.choice(banter.NEGATED_COMPOUND_TIMER_TEMPLATES).format(dur=dur)
        return f"<|u|>{_ask(rng, ask, allow_punct=True)}<|a|>{_reply(rng, banter.NEGATED_TIMER_REPLIES)}"
    if roll < 0.60:
        ask = rng.choice(banter.NEGATED_CANCEL_TEMPLATES).format(n=rng.randint(2, 90))
        return f"<|u|>{_ask(rng, ask, allow_punct=True)}<|a|>{_reply(rng, banter.NEGATED_CANCEL_REPLIES)}"
    if roll < 0.64:
        ask = rng.choice(banter.TIME_IDIOM_ASKS)
        return f"<|u|>{_ask(rng, ask, allow_punct=True)}<|a|>{_reply(rng, banter.TIME_IDIOM_REPLIES)}"
    if roll < 0.70:
        h = rng.randint(1, 12)
        ask = rng.choice(banter.WALL_ALARM_TEMPLATES).format(h=h)
        return f"<|u|>{_ask(rng, ask, allow_punct=True)}<|a|>{_reply(rng, banter.WALL_ALARM_REPLIES)}"
    if roll < 0.72:
        ask = rng.choice(banter.BARE_TIMER_ASKS)
        return f"<|u|>{_ask(rng, ask, allow_punct=True)}<|a|>{_reply(rng, banter.BARE_TIMER_REPLIES)}"
    if roll < 0.76:
        if rng.random() < 0.35:
            ask = rng.choice(banter.AMBIGUOUS_TIMER_ASKS)
        else:
            u1, u2 = rng.choice((
                ("mins", "secs"), ("minutes", "seconds"), ("hrs", "mins"),
                ("hours", "minutes"), ("secs", "mins"), ("hours", "seconds"),
            ))
            a, b = rng.randint(2, 20), rng.randint(5, 55)
            ask = rng.choice(banter.AMBIGUOUS_TIMER_TEMPLATES).format(a=a, b=b, u1=u1, u2=u2)
        return f"<|u|>{_ask(rng, ask, allow_punct=True)}<|a|>{_reply(rng, banter.AMBIGUOUS_TIMER_REPLIES)}"
    if roll < 0.79:
        ask = rng.choice(banter.MANGLED_NUM_ASKS)
        return f"<|u|>{_ask(rng, ask, allow_punct=True)}<|a|>{_reply(rng, banter.MANGLED_NUM_REPLIES)}"
    if roll < 0.84:
        hx = rng.choice(("1A", "2B", "3C", "4F", "7E", "A0", "C4", "10", "20", "AB"))
        ask = rng.choice(banter.ADVERSARIAL_CODE_TEMPLATES).format(
            hx=hx, n=rng.randint(1, 20), m=rng.randint(2, 9), k=rng.randint(1, 15),
        )
        return f"<|u|>{ask}<|a|>{_reply(rng, banter.ADVERSARIAL_CODE_REPLIES)}"
    if roll < 0.87:
        ask = rng.choice(banter.INCOMPLETE_MATH_ASKS)
        return f"<|u|>{_ask(rng, ask, allow_punct=True)}<|a|>{_reply(rng, banter.INCOMPLETE_MATH_REPLIES)}"
    if roll < 0.965:
        ask = rng.choice(banter.OOD_MATH_TEMPLATES).format(n=rng.randint(2, 200), m=rng.randint(2, 12))
        return f"<|u|>{_ask(rng, ask, allow_punct=True)}<|a|>{_reply(rng, banter.OOD_MATH_REPLIES)}"
    if roll < 0.98:
        ask = rng.choice(banter.WALLET_ASKS)
        return f"<|u|>{_ask(rng, ask, allow_punct=True)}<|a|>{_reply(rng, banter.WALLET_REPLIES)}"
    ask = rng.choice(banter.ANSI_ESCAPE_ASKS)
    return f"<|u|>{ask}<|a|>{_reply(rng, banter.ANSI_ESCAPE_REPLIES, allow_opener=False)}"


def make_turn(rng: random.Random, kind: str | None = None,
              prev_calc: str | None = None,
              active_timers: list[tuple[str, str, int]] | None = None) -> tuple[str, str | None]:
    kind = kind or rng.choices(KINDS, WEIGHTS)[0]
    if kind == "chat":
        if rng.random() < HARD_NEG_CHAT_P:
            return _make_hard_negative_turn(rng), None
        intent = rng.choice(list(banter.INTENTS))
        asks, answers = banter.INTENTS[intent]
        return (f"<|u|>{_ask(rng, rng.choice(asks), allow_punct=True)}"
                f"<|a|>{_reply(rng, answers, allow_opener=intent not in _NO_OPENER_INTENTS)}"), None
    if kind == "followup":
        asks, answers = banter.FOLLOWUP
        return f"<|u|>{_ask(rng, rng.choice(asks))}<|a|>{_reply(rng, answers)}", None
    if kind == "ood":
        if rng.random() < 0.15:
            ask = rng.choice(banter.OOD_FIXED_ASKS)
        else:
            ask = rng.choice(banter.OOD_FRAMES).format(topic=rng.choice(banter.OOD_TOPICS))
        return f"<|u|>{_ask(rng, ask)}<|a|>{_reply(rng, banter.OOD_REPLIES)}", None
    if kind == "compound":
        return _make_compound_turn(rng), None
    if kind == "calc":
        return _make_calc_turn(rng, prev_val=prev_calc)
    if kind == "time":
        ask = rng.choice(TIME_REQUESTS)
        hour, minute = rng.randrange(24), rng.randrange(60)
        result = format_time_12h(hour, minute)
        return (f"<|u|>{_ask(rng, ask)}<|a|>{format_call(Call('time'))}"
                f"<|r|>{result}<|a|>{_reply(rng, _result_pool(rng, persona.time_special(hour), 'time'), r=result)}"), None
    if kind == "cancel_timer":
        return _make_cancel_timer_turn(rng, active_timers=active_timers), None
    turn, spec = _make_timer_turn(rng)
    if spec is not None and active_timers is not None:
        active_timers.append(spec)
    return turn, None


_SPECIAL_TAG_RE = re.compile(r"<\|[a-z]+\|>")
MAX_DOC_TOKENS = 505  # keeps 6-12 turn conversations densely filling 512-ctx with 0% > 512 truncation


def _est_tokens(text: str) -> int:
    """Conservative BPE token estimate (exact for 1-digit tokens and <|...|> specials)."""
    specials = text.count("<|")
    body = _SPECIAL_TAG_RE.sub("", text)
    digits = sum(c.isdigit() for c in body)
    other = len(body) - digits
    return specials + digits + (other * 10 + 21) // 22


def _make_name_arc(rng: random.Random, target_turns: int = 3) -> str:
    name = rng.choice(banter.NAMES)
    t1 = (f"<|u|>{_noisy(rng, rng.choice(banter.NAME_INTROS).format(name=name), allow_punct=True)}"
          f"<|a|>{rng.choice(banter.NAME_ACKS).format(name=name)}")
    parts = [t1]
    total_toks = _est_tokens(t1)
    if target_turns >= 6:
        n_mid = rng.randint(4, min(target_turns - 2, 10))
    elif rng.random() < 0.70:
        n_mid = 2 if rng.random() < 0.35 else 1
    else:
        n_mid = 0
    active_timers: list[tuple[str, str, int]] = []
    prev_calc: str | None = None
    for _ in range(n_mid):
        mid, out_val = make_turn(
            rng,
            kind=rng.choice(("calc", "time", "timer", "cancel_timer", "chat", "ood")),
            prev_calc=prev_calc,
            active_timers=active_timers,
        )
        mid_toks = _est_tokens(mid)
        if total_toks + mid_toks > MAX_DOC_TOKENS - 36:
            break
        parts.append(mid)
        total_toks += mid_toks
        prev_calc = out_val
    t_end = (f"<|u|>{_ask(rng, rng.choice(banter.NAME_ASKS))}"
             f"<|a|>{rng.choice(banter.NAME_RECALLS).format(name=name)}")
    parts.append(t_end)
    return "".join(parts) + "<|e|>"


def _turn_prompt_key(turn: str) -> str:
    """Normalized user prompt key of a single `<|u|>...<|a|>...` turn."""
    u = turn[5 : turn.index("<|a|>")]
    return _NON_ALNUM.sub("", u.lower()).strip()


def make_conversation(rng: random.Random, n_turns: int | None = None,
                      first_kind: str | None = None,
                      prompt_counts: Counter[str] | None = None) -> str:
    turns = n_turns or rng.randint(1, 3)
    if first_kind == "name":
        return _make_name_arc(rng, target_turns=turns)
    parts: list[str] = []
    local_counts: Counter[str] = Counter()
    total_toks = 1  # trailing <|e|>
    prev_calc: str | None = None
    banter_since_calc = 0
    prev_error = False
    active_timers: list[tuple[str, str, int]] = []
    for i in range(turns):
        k = first_kind if i == 0 else None
        if i > 0 and prev_error and rng.random() < 0.55:
            k = rng.choice(("calc", "timer"))
        elif i > 0 and prev_calc is not None and banter_since_calc == 1 and rng.random() < 0.78:
            k = "calc"
        elif i > 0 and prev_calc is not None and banter_since_calc == 0 and i + 1 < turns and rng.random() < 0.30:
            k = "chat"
        elif i > 0 and prev_calc is not None and banter_since_calc == 0 and rng.random() < 0.45:
            k = "calc"
        elif i > 0 and active_timers and rng.random() < 0.35:
            k = "cancel_timer"
        elif i > 0 and rng.random() < FOLLOWUP_P:
            k = "followup"
        turn, out_val = "", None
        for attempt in range(6):
            timers_snap = list(active_timers) if prompt_counts is not None else active_timers
            cand_k = k if attempt < 3 else None
            turn, out_val = make_turn(rng, kind=cand_k, prev_calc=prev_calc, active_timers=timers_snap)
            if prompt_counts is None:
                break
            pk = _turn_prompt_key(turn)
            if prompt_counts[pk] + local_counts[pk] < MAX_PROMPT_REPEATS:
                active_timers = timers_snap
                local_counts[pk] += 1
                break
        else:
            if prompt_counts is not None:
                active_timers = timers_snap
                local_counts[_turn_prompt_key(turn)] += 1
        turn_toks = _est_tokens(turn)
        if i > 0 and total_toks + turn_toks > MAX_DOC_TOKENS:
            break
        parts.append(turn)
        total_toks += turn_toks
        prev_error = "<|r|>error:" in turn
        if "<|t|>calc " in turn:
            prev_calc = out_val
            banter_since_calc = 0
        elif "<|t|>" not in turn and prev_calc is not None and banter_since_calc == 0:
            banter_since_calc = 1  # preserve prev_calc across 1 intervening banter turn
        else:
            prev_calc = None
            banter_since_calc = 0
    return "".join(parts) + "<|e|>"


def split_of(doc: str) -> str:
    """Hash split, so a document can never appear in both train and val."""
    return "val" if hashlib.sha256(doc.encode()).digest()[0] < 8 else "train"


def _is_capped(counts: Counter[str], new: Counter[str]) -> bool:
    return any(counts[k] + n > MAX_PROMPT_REPEATS for k, n in new.items())


def conversations(count: int, seed: int) -> Iterator[str]:
    """Yield unique conversations while preserving target 1/2/3-turn and chat/tool balance."""
    rng = random.Random(seed)
    seen: set[str] = set()
    stale = 0
    prompt_counts: Counter[str] = Counter()
    n_turns_cycle = (1, 2, 3, 4, 5, 6, 8, 10, 12)
    yielded = 0
    while yielded < count:
        target_turns = n_turns_cycle[yielded % len(n_turns_cycle)]
        first_kind = "name" if (target_turns >= 2 and rng.random() < 0.04) else rng.choices(KINDS, WEIGHTS)[0]
        doc = make_conversation(rng, n_turns=target_turns, first_kind=first_kind, prompt_counts=prompt_counts)
        keys = Counter(prompt_keys(doc))
        if doc in seen or _is_capped(prompt_counts, keys):
            stale += 1
            if stale > 20_000:
                raise RuntimeError(
                    f"only {len(seen)} unique conversations available under the "
                    f"{MAX_PROMPT_REPEATS}-repeat prompt cap")
            if not (target_turns == 1 and stale > 200):
                continue
            doc = make_conversation(rng, n_turns=2, prompt_counts=prompt_counts)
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
