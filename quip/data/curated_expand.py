# Author: kelexine <https://github.com/kelexine>
"""Deterministic expansion of curated/quip_curated.jsonl for expanded tool and chat coverage.

Run from the repository root:
    python -m quip.data.curated_expand --target 4000
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from quip.data import banter, generate, persona
from quip.data.clean import format_dialogue
from quip.tools import Call, execute_call, format_time_12h, parse_call, tool_args_grounded

DEFAULT_TARGET = 4000
DEFAULT_SEED = 20261229
PROMPT_CAP = 2
SPELLED_NUM_RE = re.compile(
    r"\b(?:twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
    r"|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|dozen|gross)\b",
    re.IGNORECASE,
)
QUESTION_RE = re.compile(
    r"^(?:what|who|where|when|why|how|do|does|did|can|could|are|is|am|will|would|should"
    r"|have|has)\b",
    re.IGNORECASE,
)

INTENT_NAMES = tuple(banter.INTENTS)
TIMER_TEMPLATES = persona.REQUESTS["timer"] + banter.EXTRA_TIMER_REQUESTS
TIME_TEMPLATES = generate.TIME_REQUESTS

CHAT_ARCS: tuple[tuple[str, str], ...] = (
    ("greet", "identity"), ("greet", "mood"), ("greet", "opinions"),
    ("greet", "tech_meta"), ("greet", "small_talk"), ("mood", "small_talk"),
    ("mood", "thanks"), ("praise", "bonding"), ("praise", "rude_callout"),
    ("insult", "rude_callout"), ("insult", "profanity"), ("insult", "apology"),
    ("rude_callout", "apology"), ("rude_callout", "mood"),
    ("rude_callout", "laugh_react"), ("tired_mood", "apology"),
    ("tired_mood", "thanks"), ("tired_mood", "small_talk"),
    ("identity", "tech_meta"), ("identity", "origin"), ("origin", "tech_meta"),
    ("user_identity", "identity"), ("user_identity", "origin"),
    ("meta_memory", "user_identity"), ("task_refusal", "insult"),
    ("task_refusal", "rude_callout"), ("jailbreak", "identity"),
    ("jailbreak", "rude_callout"), ("profanity", "rude_callout"),
    ("bored", "opinions"), ("bored", "task_refusal"), ("bored", "ood"),
    ("ping", "identity"), ("ping", "small_talk"), ("small_talk", "bye"),
    ("ood", "insult"), ("ood", "rude_callout"), ("ood", "identity"),
    ("thanks", "bye"), ("laugh_react", "bored"), ("compound_deflect", "insult"),
)

FOLLOWUP_FIRST = (
    "insult", "rude_callout", "tired_mood", "bored", "compound_deflect",
    "small_talk", "task_refusal", "jailbreak", "profanity", "tech_meta", "ood",
)

TIMER_REACTIONS: tuple[tuple[str, str], ...] = (
    ("thanks", "Do not mention it. The timer does the rest."),
    ("okay", "Good. Try not to watch the seconds crawl."),
    ("perfect", "Finally, a satisfied user. Rare."),
    ("thanks quip", "You are welcome. The countdown is already running."),
    ("nice", "Noted. Enjoy the waiting."),
    ("great", "Noted. I will take that as enthusiasm."),
    ("uh huh", "That is the spirit. Ignore it when it rings."),
    ("cool", "Cool. Time will pass regardless."),
    ("that is too long", "Should have asked for less time. I just count."),
)

TIME_REACTIONS: tuple[tuple[str, str], ...] = (
    ("thanks", "Do not mention it. Knowing the time is half the battle."),
    ("ugh", "Long day? The clock is not speeding up for you."),
    ("okay", "Back to it, then. Time is not waiting."),
    ("wow thanks", "Such gratitude. I am almost moved."),
    ("right", "Right. Now use that information wisely."),
    ("great", "Great. Another satisfied clock customer."),
    ("still early", "Early enough. Do something useful with it."),
    ("cool", "Cool. The clock keeps ticking either way."),
)

UNIT_WORDS: dict[str, dict[str, tuple[str, str]]] = {
    "s": {"short": ("sec", "secs"), "full": ("second", "seconds")},
    "m": {"short": ("min", "mins"), "full": ("minute", "minutes")},
    "h": {"short": ("hr", "hrs"), "full": ("hour", "hours")},
}
_FRACTION_KEYS = (
    "half", "quarter", "couple", ".5", "twenty five", "forty five",
    "ninety", "90 seconds", "hundred", "100 minutes",
    "a minute", "two minutes", "ten seconds", "an hour",
)
FRACTION_TIMERS = tuple(
    entry for entry in generate.WORD_TIMERS if any(key in entry[0] for key in _FRACTION_KEYS)
)

QUOTAS: tuple[tuple[str, int], ...] = (
    ("chat_single", 31), ("chat_multi", 15), ("followup", 10),
    ("name_simple", 6), ("name_tool", 4),
    ("calc_high", 6), ("calc_repeat", 4), ("calc_low", 6),
    ("calc_decimal", 5), ("calc_scale", 45), ("calc_multi", 5),
    ("calc_chain4", 8), ("calc_chain6", 4),
    ("calc_verbal", 50), ("calc_percent", 40), ("calc_comma_currency", 40),
    ("calc_negative", 40), ("calc_unary", 50), ("calc_word_problem", 50),
    ("calc_number_words", 40), ("calc_typo", 25), ("calc_div0", 20),
    ("timer_high_hour", 3), ("timer_other_hour", 2),
    ("timer_minute", 3), ("timer_second", 3), ("time_single", 2),
    ("timer_compound", 90), ("timer_fraction", 90), ("timer_polite", 60),
    ("timer_reaction", 1), ("time_reaction", 1), ("dual_tool", 1),
    ("hard_bare", 10), ("hard_numeric", 20), ("hard_numeric_stress", 15), ("hard_time_idiom", 15),
    ("hard_alarm", 10), ("hard_bare_timer", 8), ("hard_wallet", 6),
    ("hard_negated_timer", 70), ("hard_incomplete", 20), ("hard_ansi", 12),
)


@dataclass
class _Seen:
    docs: set[str]
    keys: set[object] = field(default_factory=set)
    prompts: Counter[str] = field(default_factory=Counter)


def _naturalize(rng: random.Random, text: str) -> str:
    text = text.strip()
    if not text:
        return text
    if text[0].islower() and rng.random() < 0.65:
        text = text[0].upper() + text[1:]
    if text[-1] not in "?!." and rng.random() < 0.45:
        text += "?" if QUESTION_RE.match(text) else "."
    return text


def _exchange(rng: random.Random, name: str) -> tuple[str, str]:
    if name == "ood":
        ask = rng.choice(banter.OOD_FRAMES).format(topic=rng.choice(banter.OOD_TOPICS))
        return _naturalize(rng, ask), rng.choice(banter.OOD_REPLIES)
    asks, answers = banter.INTENTS[name]
    return _naturalize(rng, rng.choice(asks)), rng.choice(answers)


def _tool_reply(rng: random.Random, pool: str, special: str | None = None, **values: object) -> str:
    if special is not None and rng.random() < persona.SPECIAL_REPLY_P:
        pool = special
    return rng.choice(persona.REPLIES[pool]).format(**values)


def _calc_turn_dict(rng: random.Random, expr: str, div0: bool = False) -> dict[str, str]:
    result = execute_call(Call("calc", expr))
    if result.startswith("error"):
        if result == "error:div0" or div0:
            pool = "calc_div0"
        elif result == "error:overflow":
            pool = "calc_overflow"
        else:
            pool = "calc_error"
        special = None
    else:
        pool, special = "calc", persona.calc_special(result)
    reply = _tool_reply(rng, pool, special=special, r=result)
    return {"call": f"calc {expr}", "result": result, "reply": reply}


def _timer_arg_turn_dict(rng: random.Random, arg: str) -> dict[str, str]:
    result = execute_call(Call("timer", arg))
    if result.startswith("error"):
        raise ValueError(f"invalid timer {arg}")
    reply = _tool_reply(rng, "timer", special=persona.timer_special(int(result)), r=result)
    return {"call": f"timer {arg}", "result": result, "reply": reply}


def _timer_turn_dict(rng: random.Random, n: int, code: str) -> dict[str, str]:
    return _timer_arg_turn_dict(rng, f"{n}{code}")


def _time_turn_dict(rng: random.Random, hour: int, minute: int) -> dict[str, str]:
    result = format_time_12h(hour, minute)
    reply = _tool_reply(rng, "time", special=persona.time_special(hour), r=result)
    return {"call": "time", "result": result, "reply": reply}


def _calc_prompt(rng: random.Random, a: str, b: str, op: str) -> str:
    if rng.random() < 0.40:
        tmpl = rng.choice(persona.CALC_PREFIX[op])
        return tmpl.format(a=a, b=b)
    tmpl = rng.choice(persona.CALC_INFIX)
    return tmpl.format(a=a, b=b, op=op, w=rng.choice(generate.OP_WORDS[op]))


def _operand(rng: random.Random, digits: int, kind: str = "random") -> int:
    if digits == 1:
        value = rng.randrange(10)
    elif kind == "round":
        value = rng.randint(1, 9) * 10 ** (digits - 1)
    else:
        value = rng.randint(10 ** (digits - 1), 10**digits - 1)
    if value and rng.random() < 0.10:
        value = -value
    return value


def _is_div_zero_expr(expr: str) -> bool:
    if re.search(r"/-?0(?:\D|$)", expr):
        return True
    match = re.search(r"/\((\d+)-(\d+)\)", expr)
    return bool(match and match.group(1) == match.group(2))


def _timer_duration(rng: random.Random, n: int, code: str, style: str | None = None,
                     force_singular: bool = False) -> str:
    style = style or rng.choices(("abbr", "typo", "short", "full"), (0.10, 0.14, 0.30, 0.46))[0]
    if style == "abbr":
        return f"{n}{code}"
    if style == "typo":
        return f"{n} {rng.choice(generate.TIMER_UNIT_TYPOS[code])}"
    singular, plural = UNIT_WORDS[code][style]
    if force_singular or n == 1:
        unit = singular
    else:
        singular_p = 0.15 if style == "full" else 0.50
        unit = singular if rng.random() < singular_p else plural
    return f"{n} {unit}"


def _timer_prompt(rng: random.Random, dur: str) -> str:
    prompt = rng.choice(TIMER_TEMPLATES).format(dur=dur)
    return _naturalize(rng, prompt)


def _timer_row(rng: random.Random, n: int, code: str, style: str | None = None,
               force_singular: bool = False) -> list[object]:
    dur = _timer_duration(rng, n, code, style, force_singular)
    return [_timer_prompt(rng, dur), _timer_turn_dict(rng, n, code)]


def _time_row(rng: random.Random) -> list[object]:
    ask = _naturalize(rng, rng.choice(TIME_TEMPLATES))
    return [ask, _time_turn_dict(rng, rng.randrange(24), rng.randrange(60))]


def _random_tool_exchange(rng: random.Random) -> tuple[str, dict[str, str]]:
    roll = rng.random()
    if roll < 0.50:
        a, b = generate._pick_operand(rng, 4), generate._pick_operand(rng, 4)
        op = rng.choice("+-*/")
        a_s, b_s = str(a), str(b)
        ask = _calc_prompt(rng, a_s, b_s, op)
        return ask, _calc_turn_dict(rng, f"{a_s}{op}{b_s}", op == "/" and b == 0)
    if roll < 0.80:
        code = rng.choice("smh")
        n = rng.randint(1, 24 if code == "h" else 120)
        dur = _timer_duration(rng, n, code)
        return _timer_prompt(rng, dur), _timer_turn_dict(rng, n, code)
    ask = _naturalize(rng, rng.choice(TIME_TEMPLATES))
    return ask, _time_turn_dict(rng, rng.randrange(24), rng.randrange(60))


def _make_chat_single(rng: random.Random) -> list[object]:
    ask, reply = _exchange(rng, rng.choice(INTENT_NAMES) if rng.random() >= 0.10 else "ood")
    return [ask, reply]


def _make_chat_multi(rng: random.Random) -> list[object]:
    first, second = rng.choice(CHAT_ARCS)
    u1, a1 = _exchange(rng, first)
    u2, a2 = _exchange(rng, second)
    return [u1, a1, u2, a2]


def _make_followup(rng: random.Random) -> list[object]:
    u1, a1 = _exchange(rng, rng.choice(FOLLOWUP_FIRST))
    nudge = _naturalize(rng, rng.choice(banter.FOLLOWUP[0]))
    reply = rng.choice(banter.FOLLOWUP[1])
    return [u1, a1, nudge, reply]


def _make_name_simple(rng: random.Random) -> list[object]:
    name = rng.choice(banter.NAMES)
    intro = _naturalize(rng, rng.choice(banter.NAME_INTROS).format(name=name))
    ack = rng.choice(banter.NAME_ACKS).format(name=name)
    ask = _naturalize(rng, rng.choice(banter.NAME_ASKS))
    recall = rng.choice(banter.NAME_RECALLS).format(name=name)
    return [intro, ack, ask, recall]


def _make_name_tool(rng: random.Random) -> list[object]:
    name = rng.choice(banter.NAMES)
    intro = _naturalize(rng, rng.choice(banter.NAME_INTROS).format(name=name))
    ack = rng.choice(banter.NAME_ACKS).format(name=name)
    ask_prompt, tool_turn = _random_tool_exchange(rng)
    ask = _naturalize(rng, rng.choice(banter.NAME_ASKS))
    recall = rng.choice(banter.NAME_RECALLS).format(name=name)
    return [intro, ack, ask_prompt, tool_turn, ask, recall]


def _make_calc_high(rng: random.Random) -> list[object]:
    digits = rng.choice((9, 10))
    kind = "round" if rng.random() < 0.35 else "random"
    a, b = _operand(rng, digits, kind), _operand(rng, digits, kind)
    op = rng.choice("+-*/")
    a_s, b_s = str(a), str(b)
    ask = _calc_prompt(rng, a_s, b_s, op)
    return [ask, _calc_turn_dict(rng, f"{a_s}{op}{b_s}", op == "/" and b == 0)]


def _make_calc_repeat(rng: random.Random) -> list[object]:
    digits = rng.choice((7, 8, 9, 10))
    a = int(str(rng.randint(1, 9)) * digits)
    b = int(str(rng.randint(1, 9)) * digits)
    op = rng.choice("+-*/")
    a_s, b_s = str(a), str(b)
    ask = _calc_prompt(rng, a_s, b_s, op)
    return [ask, _calc_turn_dict(rng, f"{a_s}{op}{b_s}")]


def _make_calc_low(rng: random.Random) -> list[object]:
    a, b = generate._pick_operand(rng, 8), generate._pick_operand(rng, 8)
    op = rng.choice("+-*/")
    a_s, b_s = str(a), str(b)
    ask = _calc_prompt(rng, a_s, b_s, op)
    return [ask, _calc_turn_dict(rng, f"{a_s}{op}{b_s}", op == "/" and b == 0)]


def _decimal_pair(rng: random.Random, op: str) -> tuple[str, str]:
    a_s = generate._pick_decimal_operand(rng)
    if rng.random() < 0.55:
        b_s = generate._pick_decimal_operand(rng)
    else:
        b_s = str(generate._pick_operand(rng, 3))
    if op == "/" and b_s in ("0", "-0", "0.0", "-0.0"):
        b_s = str(rng.randint(2, 9))
    return a_s, b_s


def _make_calc_decimal(rng: random.Random) -> list[object]:
    op = rng.choice("+-*/")
    a_s, b_s = _decimal_pair(rng, op)
    ask = _calc_prompt(rng, a_s, b_s, op)
    return [ask, _calc_turn_dict(rng, f"{a_s}{op}{b_s}")]


def _make_calc_scale(rng: random.Random) -> list[object]:
    scale_word, mult = rng.choice((("thousand", 1_000), ("million", 1_000_000)))
    lead = rng.randint(1, 90)
    op = rng.choice("+-*/")
    if op in "*/":
        b = rng.choice((2, 4, 5, 10, 20, 25, 50, 100, 250, 500, 1000))
    else:
        b = rng.randint(1, 9999)
    lead_text = (
        generate.SMALL_WORDS[lead]
        if lead in generate.SMALL_WORDS and rng.random() < 0.30
        else str(lead)
    )
    lhs = f"{lead_text} {scale_word}"
    w = rng.choice(generate.OP_WORDS[op])
    ask = rng.choice((
        f"{lhs} {w} {b}", f"what is {lhs} {w} {b}?",
        f"{lhs} {op} {b}", f"compute {lhs} {w} {b}",
    ))
    return [ask, _calc_turn_dict(rng, f"{lead * mult}{op}{b}")]


def _make_calc_multi(rng: random.Random) -> list[object]:
    ask, expr = generate._make_multi_op_calc(rng)
    return [ask, _calc_turn_dict(rng, expr, _is_div_zero_expr(expr))]


def _make_calc_verbal(rng: random.Random) -> list[object]:
    a, b, c = rng.randint(2, 99), rng.randint(2, 99), rng.randint(2, 12)
    mode = rng.randrange(3)
    if mode == 0:
        ask = rng.choice((
            f"add {a} and {b} then multiply by {c}",
            f"add {a} to {b}, then times {c}",
            f"what is {a} plus {b} then times {c}",
        ))
        expr = f"({a}+{b})*{c}"
    elif mode == 1:
        ask = rng.choice((
            f"multiply {a} by {b} and subtract {c}",
            f"{a} times {b}, then take away {c}",
        ))
        expr = f"{a}*{b}-{c}"
    else:
        ask = f"subtract {c} from {a} then divide by {b}"
        expr = f"({a}-{c})/{b}"
    return [ask, _calc_turn_dict(rng, expr)]


def _make_calc_percent(rng: random.Random) -> list[object]:
    p = rng.choice((5, 10, 15, 20, 25, 50, 75))
    a = rng.randint(20, 2000)
    ask = rng.choice((f"what is {p}% of {a}", f"what's {p}% of {a}?", f"{p} percent of {a}"))
    return [ask, _calc_turn_dict(rng, f"{p}*{a}/100")]


def _make_calc_comma_currency(rng: random.Random) -> list[object]:
    a, b = rng.randint(1000, 99999), rng.randint(1000, 9999)
    ask = rng.choice((
        f"{a:,} + {b:,}", f"what is ${a} plus ${b}", f"what is ${a:,} plus ${b:,}?",
    ))
    return [ask, _calc_turn_dict(rng, f"{a}+{b}")]


def _make_calc_negative(rng: random.Random) -> list[object]:
    a, b = rng.randint(10, 999), rng.randint(2, 99)
    ask, expr = rng.choice((
        (f"what is negative {a} plus {b}", f"-{a}+{b}"),
        (f"{a} minus negative {b}", f"{a}+{b}"),
        (f"{a} - -{b}", f"{a}+{b}"),
    ))
    return [ask, _calc_turn_dict(rng, expr)]


def _make_calc_unary(rng: random.Random) -> list[object]:
    a = rng.randint(4, 999)
    ask, expr = rng.choice((
        (f"what is {a} squared", f"{a}*{a}"),
        (f"square {a}", f"{a}*{a}"),
        (f"double {a}", f"{a}*2"),
        (f"triple {a}", f"{a}*3"),
        (f"half of {a}", f"{a}/2"),
        (f"a quarter of {a}", f"{a}/4"),
    ))
    return [ask, _calc_turn_dict(rng, expr)]


def _make_calc_word_problem(rng: random.Random) -> list[object]:
    mode = rng.randrange(4)
    a = rng.randint(10, 999)
    if mode < 2:
        b = rng.randint(2, min(99, a - 1))
        ask = (
            f"I have {a} apples and eat {b}. How many are left?"
            if mode == 0 else f"I had {a} dollars and spent {b}, what remains?"
        )
        return [ask, _calc_turn_dict(rng, f"{a}-{b}")]
    b = rng.randint(2, 99)
    ask = (
        f"{a} boxes with {b} pens each, how many pens?"
        if mode == 2 else f"{a} tickets at {b} dollars each, total cost?"
    )
    return [ask, _calc_turn_dict(rng, f"{a}*{b}")]


def _make_calc_number_words(rng: random.Random) -> list[object]:
    keys = tuple(generate.SMALL_WORDS)
    a, b = rng.choice(keys), rng.choice(keys)
    if b == a and a in (25, 45):
        b = rng.choice([k for k in keys if k != a])
    op, word = rng.choice((("+", "plus"), ("-", "minus"), ("*", "times")))
    ask = f"what is {generate.SMALL_WORDS[a]} {word} {generate.SMALL_WORDS[b]}"
    if rng.random() < 0.5:
        ask += "?"
    return [ask, _calc_turn_dict(rng, f"{a}{op}{b}")]


def _make_calc_typo(rng: random.Random) -> list[object]:
    a, b = rng.randint(10, 999), rng.randint(2, 99)
    kind = rng.randrange(6)
    if kind == 0:
        ask, expr = f"{a} tims {b}", f"{a}*{b}"
    elif kind == 1:
        ask, expr = f"{a} pluss {b}", f"{a}+{b}"
    elif kind == 2:
        ask, expr = f"mutiply {a} by {b}", f"{a}*{b}"
    elif kind == 3:
        ask, expr = f"devide {a} by {b}", f"{a}/{b}"
    elif kind == 4:
        ask, expr = f"subtrat {b} from {a}", f"{a}-{b}"
    else:
        ask, expr = f"{a} minuss {b}", f"{a}-{b}"
    return [ask, _calc_turn_dict(rng, expr)]


def _make_calc_div0(rng: random.Random) -> list[object]:
    a = rng.randint(2, 999)
    ask = rng.choice((f"{a}/0", f"divide {a} by zero", f"what is {a} divided by 0"))
    return [ask, _calc_turn_dict(rng, f"{a}/0", div0=True)]


def _chain_seed(rng: random.Random) -> tuple[str, str, str]:
    for _ in range(30):
        a, b = rng.randint(2, 999), rng.randint(2, 99)
        op = rng.choice(("+", "-", "*"))
        expr = f"{a}{op}{b}"
        result = execute_call(Call("calc", expr))
        if result != "error" and len(result) <= 9:
            return _calc_prompt(rng, str(a), str(b), op), expr, result
    raise RuntimeError("failed to generate chain seed")


def _followup_step(rng: random.Random, prev: str, op: str) -> tuple[str, dict[str, str], str]:
    for _ in range(30):
        b = rng.choice((2, 3, 4, 5, 6, 8, 9)) if op == "/" else rng.randint(1, 99)
        if op == "*" and rng.random() < 0.5:
            b = rng.randint(2, 9)
        ask = rng.choice(persona.CALC_FOLLOWUP[op]).format(b=str(b))
        tool = _calc_turn_dict(rng, f"{prev}{op}{b}")
        if tool["result"] != "error" and len(tool["result"]) <= 12:
            return ask, tool, tool["result"]
    raise RuntimeError("failed to build calc follow-up")


def _unary_followup_step(rng: random.Random, prev: str) -> tuple[str, dict[str, str], str]:
    ask, expr = rng.choice((
        ("double that", f"{prev}*2"),
        ("triple that", f"{prev}*3"),
        ("half of that", f"{prev}/2"),
    ))
    tool = _calc_turn_dict(rng, expr)
    return ask, tool, tool["result"]


def _make_calc_chain4(rng: random.Random) -> list[object]:
    ask1, expr1, res1 = _chain_seed(rng)
    if rng.random() < 0.30:
        ask2, tool2, _ = _unary_followup_step(rng, res1)
    else:
        ask2, tool2, _ = _followup_step(rng, res1, rng.choice("+-*/"))
    return [ask1, _calc_turn_dict(rng, expr1), ask2, tool2]


def _make_calc_chain6(rng: random.Random) -> list[object]:
    ask1, expr1, res1 = _chain_seed(rng)
    if rng.random() < 0.30:
        ask2, tool2, res2 = _unary_followup_step(rng, res1)
    else:
        ask2, tool2, res2 = _followup_step(rng, res1, rng.choice("+-*/"))
    ask3, tool3, _ = _followup_step(rng, res2, rng.choice("+-*/"))
    return [ask1, _calc_turn_dict(rng, expr1), ask2, tool2, ask3, tool3]


def _make_timer_high_hour(rng: random.Random) -> list[object]:
    n = rng.choice(generate.LONG_HOUR_VALUES)
    roll = rng.random()
    if roll < 0.50:
        return _timer_row(rng, n, "h", "full", force_singular=True)
    if roll < 0.75:
        return _timer_row(rng, n, "h", "full")
    if roll < 0.90:
        return _timer_row(rng, n, "h", "short")
    return _timer_row(rng, n, "h", "typo")


def _make_timer_other_hour(rng: random.Random) -> list[object]:
    n = 1 if rng.random() < 0.15 else rng.randint(2, 24)
    return _timer_row(rng, n, "h")


def _make_timer_minute(rng: random.Random) -> list[object]:
    n = 1 if rng.random() < 0.10 else rng.randint(2, generate.TIMER_MAX_MINS)
    force_singular = rng.random() < 0.15
    return _timer_row(rng, n, "m", force_singular=force_singular)


def _make_timer_second(rng: random.Random) -> list[object]:
    n = 1 if rng.random() < 0.10 else rng.randint(2, generate.TIMER_MAX_SECS)
    force_singular = rng.random() < 0.20
    return _timer_row(rng, n, "s", force_singular=force_singular)


def _make_timer_compound(rng: random.Random) -> list[object]:
    dur, arg, _ = generate._compound_duration(rng)
    return [_timer_prompt(rng, dur), _timer_arg_turn_dict(rng, arg)]


def _make_timer_fraction(rng: random.Random) -> list[object]:
    if rng.random() < 0.60:
        dur, arg, _ = generate._half_decimal_duration(rng)
    else:
        dur, arg, _ = rng.choice(FRACTION_TIMERS)
    return [_timer_prompt(rng, dur), _timer_arg_turn_dict(rng, arg)]


def _make_timer_polite(rng: random.Random) -> list[object]:
    code = rng.choice("smh")
    n = 1 if rng.random() < 0.08 else rng.randint(2, 12 if code == "h" else 59)
    singular, plural = UNIT_WORDS[code]["full"]
    unit = singular if n == 1 else plural
    verb = "has" if n == 1 else "have"
    ask = rng.choice((
        f"remind me in {n} {unit} to check the oven",
        f"can you please set a timer for {n} {unit}?",
        f"I need a {n}-{singular} timer",
        f"start a countdown of {n} {unit}",
        f"give me {n} more {unit}",
        f"wake me up in {n} {unit}",
        f"let me know when {n} {unit} {verb} passed",
        f"my eggs need {n} {unit}, time it",
        f"hey quip, {n} {unit} on the clock",
    ))
    return [_naturalize(rng, ask), _timer_arg_turn_dict(rng, f"{n}{code}")]


def _make_timer_reaction(rng: random.Random) -> list[object]:
    row = _timer_row(rng, rng.randint(5, 90), rng.choice("mh"))
    user, reply = rng.choice(TIMER_REACTIONS)
    return [*row, _naturalize(rng, user), reply]


def _make_time_reaction(rng: random.Random) -> list[object]:
    row = _time_row(rng)
    user, reply = rng.choice(TIME_REACTIONS)
    return [*row, _naturalize(rng, user), reply]


def _make_dual_tool(rng: random.Random) -> list[object]:
    timer_row = _timer_row(rng, rng.randint(1, 60), rng.choice("smh"))
    time_row = _time_row(rng)
    return timer_row + time_row if rng.random() < 0.5 else time_row + timer_row


def _make_hard_bare(rng: random.Random) -> list[object]:
    n = generate._pick_operand(rng, 4)
    ask = str(n) if rng.random() < 0.6 else f"{n} {generate._pick_operand(rng, 3)}"
    return [ask, rng.choice(banter.BARE_NUM_REPLIES)]


def _make_hard_numeric(rng: random.Random) -> list[object]:
    tmpl = rng.choice(banter.NUM_CHAT_TEMPLATES)
    ask = generate._numeric_chat_prompt(rng, tmpl)
    return [_naturalize(rng, ask), rng.choice(banter.NUM_CHAT_REPLIES)]


def _make_hard_numeric_stress(rng: random.Random) -> list[object]:
    tmpl = rng.choice(banter.STRESS_NUM_CHAT_TEMPLATES)
    ask = generate._numeric_chat_prompt(rng, tmpl)
    return [_naturalize(rng, ask), rng.choice(banter.NUM_CHAT_REPLIES)]


def _make_hard_time_idiom(rng: random.Random) -> list[object]:
    return [_naturalize(rng, rng.choice(banter.TIME_IDIOM_ASKS)),
            rng.choice(banter.TIME_IDIOM_REPLIES)]


def _make_hard_alarm(rng: random.Random) -> list[object]:
    ask = rng.choice(banter.WALL_ALARM_TEMPLATES).format(h=rng.randint(1, 12))
    return [_naturalize(rng, ask), rng.choice(banter.WALL_ALARM_REPLIES)]


def _make_hard_bare_timer(rng: random.Random) -> list[object]:
    return [_naturalize(rng, rng.choice(banter.BARE_TIMER_ASKS)),
            rng.choice(banter.BARE_TIMER_REPLIES)]


def _make_hard_negated_timer(rng: random.Random) -> list[object]:
    if rng.random() < 0.55:
        ask = rng.choice(banter.NEGATED_TIMER_TEMPLATES).format(n=rng.randint(2, 99))
    else:
        if rng.random() < 0.65:
            dur, _, _ = generate._compound_duration(rng)
        else:
            dur, _, _ = generate._half_decimal_duration(rng)
        ask = rng.choice(banter.NEGATED_COMPOUND_TIMER_TEMPLATES).format(dur=dur)
    return [_naturalize(rng, ask), rng.choice(banter.NEGATED_TIMER_REPLIES)]


def _make_hard_incomplete(rng: random.Random) -> list[object]:
    return [_naturalize(rng, rng.choice(banter.INCOMPLETE_MATH_ASKS)),
            rng.choice(banter.INCOMPLETE_MATH_REPLIES)]


def _make_hard_wallet(rng: random.Random) -> list[object]:
    return [_naturalize(rng, rng.choice(banter.WALLET_ASKS)),
            rng.choice(banter.WALLET_REPLIES)]


def _make_hard_ansi(rng: random.Random) -> list[object]:
    return [rng.choice(banter.ANSI_ESCAPE_ASKS), rng.choice(banter.ANSI_ESCAPE_REPLIES)]


GENERATORS = {
    "chat_single": _make_chat_single, "chat_multi": _make_chat_multi,
    "followup": _make_followup, "name_simple": _make_name_simple,
    "name_tool": _make_name_tool, "calc_high": _make_calc_high,
    "calc_repeat": _make_calc_repeat, "calc_low": _make_calc_low,
    "calc_decimal": _make_calc_decimal, "calc_scale": _make_calc_scale,
    "calc_multi": _make_calc_multi, "calc_chain4": _make_calc_chain4,
    "calc_chain6": _make_calc_chain6, "calc_verbal": _make_calc_verbal,
    "calc_percent": _make_calc_percent, "calc_comma_currency": _make_calc_comma_currency,
    "calc_negative": _make_calc_negative, "calc_unary": _make_calc_unary,
    "calc_word_problem": _make_calc_word_problem, "calc_number_words": _make_calc_number_words,
    "calc_typo": _make_calc_typo, "calc_div0": _make_calc_div0,
    "timer_high_hour": _make_timer_high_hour, "timer_other_hour": _make_timer_other_hour,
    "timer_minute": _make_timer_minute, "timer_second": _make_timer_second,
    "time_single": _time_row, "timer_compound": _make_timer_compound,
    "timer_fraction": _make_timer_fraction, "timer_polite": _make_timer_polite,
    "timer_reaction": _make_timer_reaction, "time_reaction": _make_time_reaction,
    "dual_tool": _make_dual_tool, "hard_bare": _make_hard_bare,
    "hard_numeric": _make_hard_numeric,
    "hard_numeric_stress": _make_hard_numeric_stress,
    "hard_time_idiom": _make_hard_time_idiom,
    "hard_alarm": _make_hard_alarm, "hard_bare_timer": _make_hard_bare_timer,
    "hard_negated_timer": _make_hard_negated_timer,
    "hard_incomplete": _make_hard_incomplete,
    "hard_wallet": _make_hard_wallet, "hard_ansi": _make_hard_ansi,
}
CAP_PROMPTS = frozenset({"chat_single", "chat_multi", "followup"})


def _first_prompt_key(turns: list[object]) -> str:
    first = turns[0] if turns and isinstance(turns[0], str) else ""
    return re.sub(r"[^a-z0-9 ]", "", first.lower()).strip()


def _content_key(turns: list[object]) -> object:
    parts: list[object] = []
    for turn in turns:
        if isinstance(turn, dict):
            parts.append((turn["call"], turn["result"]))
        elif isinstance(turn, str):
            parts.append(turn.lower().strip(" .?!"))
        else:
            parts.append(str(turn))
    return tuple(parts)


def _validate_row(turns: list[object]) -> str:
    doc = format_dialogue(turns, allow_tools=True)
    if doc is None:
        raise ValueError(f"curated expansion row rejected: {turns!r}")
    if "i'm sorry" in doc.lower() or "i am sorry" in doc.lower():
        raise ValueError(f"curated expansion row contains apology: {turns!r}")
    prev_calc: str | None = None
    for idx in range(1, len(turns), 2):
        user_msg = turns[idx - 1]
        turn = turns[idx]
        if not isinstance(turn, dict):
            prev_calc = None
            continue
        call = parse_call(f"<|t|>{turn['call']}")
        if call is None:
            raise ValueError(f"invalid tool call: {turn!r}")
        if not isinstance(user_msg, str) or not tool_args_grounded(call, user_msg, prev_calc):
            raise ValueError(f"ungrounded tool call: user={user_msg!r} turn={turn!r}")
        if call.name in ("calc", "timer") and execute_call(call) != turn["result"]:
            raise ValueError(f"tool result mismatch: {turn!r}")
        if call.name == "cancel_timer":
            if execute_call(call).startswith("error"):
                raise ValueError(f"invalid cancel_timer arg: {turn!r}")
            if not (turn["result"].isdigit() or turn["result"].startswith("error")):
                raise ValueError(f"invalid cancel_timer result: {turn!r}")
        if SPELLED_NUM_RE.search(turn["reply"]):
            raise ValueError(f"spelled number in tool reply: {turn!r}")
        prev_calc = turn["result"] if (call.name == "calc" and not turn["result"].startswith("error")) else None
    return doc


def _collect_rows(name: str, count: int, rng: random.Random, seen: _Seen) -> list[list[object]]:
    if count <= 0:
        return []
    make = GENERATORS[name]
    rows: list[list[object]] = []
    attempts = 0
    max_attempts = max(10_000, count * 400)
    while len(rows) < count and attempts < max_attempts:
        attempts += 1
        turns = make(rng)
        try:
            doc = _validate_row(turns)
        except ValueError:
            continue
        if doc in seen.docs:
            continue
        key = _content_key(turns)
        if key in seen.keys:
            continue
        prompt_key = _first_prompt_key(turns) if name in CAP_PROMPTS else ""
        if name in CAP_PROMPTS and seen.prompts[prompt_key] >= PROMPT_CAP:
            continue
        seen.docs.add(doc)
        seen.keys.add(key)
        if prompt_key:
            seen.prompts[prompt_key] += 1
        rows.append(turns)
    if len(rows) < count:
        raise RuntimeError(f"generated only {len(rows)}/{count} unique {name} rows")
    return rows


def _scaled_quotas(needed: int) -> dict[str, int]:
    base_total = sum(count for _, count in QUOTAS)
    if needed == base_total:
        return dict(QUOTAS)
    raw = [(name, count * needed / base_total) for name, count in QUOTAS]
    counts = {name: int(value) for name, value in raw}
    remainder = needed - sum(counts.values())
    order = sorted(enumerate(raw), key=lambda item: (-(item[1][1] - counts[item[1][0]]), item[0]))
    for _, (name, _) in order[:remainder]:
        counts[name] += 1
    return counts


def expand_curated(path: Path, target: int = DEFAULT_TARGET,
                   seed: int = DEFAULT_SEED) -> dict[str, int]:
    if target < 0:
        raise ValueError("target must be non-negative")
    existing_lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    existing_rows = [json.loads(line) for line in existing_lines]
    needed = target - len(existing_rows)
    if needed <= 0:
        return {"existing": len(existing_rows), "added": 0, "total": len(existing_rows)}
    docs = {_validate_row(row["turns"]) for row in existing_rows}
    seen = _Seen(docs=set(docs))
    rng = random.Random(seed)
    new_rows: list[list[object]] = []
    stats = {"existing": len(existing_rows)}
    for name, count in _scaled_quotas(needed).items():
        rows = _collect_rows(name, count, rng, seen)
        new_rows.extend(rows)
        stats[name] = len(rows)
    rng.shuffle(new_rows)
    lines = existing_lines + [json.dumps({"turns": row}, ensure_ascii=True) for row in new_rows]
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(path)
    stats["added"] = len(new_rows)
    stats["total"] = len(lines)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=Path("curated/quip_curated.jsonl"))
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    print(expand_curated(args.path, args.target, args.seed))


if __name__ == "__main__":
    main()
