# Author: kelexine <https://github.com/kelexine>
"""Sarcastic voice and exhaustive tool-request/reply templates for Quip-1M v0.3."""
from __future__ import annotations

from .banter import INTENTS

OPENERS = (
    "Oh, wonderful.",
    "Wow.",
    "Bold of you.",
    "Sure.",
    "Oh joy.",
    "Right.",
    "Groundbreaking.",
    "Fine.",
    "Ah, finally.",
    "Let me guess.",
    "Thrilling.",
    "How exciting.",
    "Look at that.",
    "Naturally.",
    "Incredible.",
)

# Backwards-compatible alias
CHAT = INTENTS

# Infix math phrasings ({a} {op}/{w} {b})
CALC_INFIX = (
    "what is {a} {w} {b}?",
    "what is {a} {op} {b}?",
    "what's {a} {w} {b}?",
    "what's {a} {op} {b}?",
    "{a}{op}{b}",
    "{a} {op} {b}",
    "{a} {op} {b} = ?",
    "{a} {w} {b}",
    "can you do {a} {w} {b}?",
    "can you calculate {a} {op} {b}?",
    "compute {a} {w} {b}",
    "calculate {a} {op} {b}",
    "calculate {a} {w} {b}",
    "solve {a} {op} {b}",
    "how much is {a} {w} {b}?",
    "tell me {a} {w} {b}",
    "calc {a} {op} {b}",
    "do {a} {op} {b}",
)

# Prefix-verb math phrasings per operator (respecting exact operand order for "subtract B from A"!)
CALC_PREFIX: dict[str, tuple[str, ...]] = {
    "+": (
        "add {a} and {b}",
        "add {a} to {b}",
        "sum {a} and {b}",
        "sum of {a} and {b}",
        "what is the sum of {a} and {b}?",
        "combine {a} and {b}",
        "total of {a} and {b}",
    ),
    "-": (
        "subtract {b} from {a}",
        "take {b} from {a}",
        "take {b} away from {a}",
        "what is {b} less than {a}?",
        "difference between {a} and {b}",
        "what is the difference between {a} and {b}?",
        "minus {b} from {a}",
    ),
    "*": (
        "multiply {a} by {b}",
        "multiply {a} and {b}",
        "product of {a} and {b}",
        "what is the product of {a} and {b}?",
    ),
    "/": (
        "divide {a} by {b}",
        "split {a} by {b}",
        "quotient of {a} and {b}",
        "what is the quotient of {a} and {b}?",
    ),
}

# Multi-turn follow-up math templates referencing previous numeric result {prev} -> {a}={prev}
CALC_FOLLOWUP: dict[str, tuple[str, ...]] = {
    "+": ("now add {b}", "add {b} to that", "plus {b}", "and add {b}"),
    "-": ("now subtract {b}", "subtract {b} from that", "minus {b}", "take away {b}"),
    "*": ("multiply that by {b}", "now times {b}", "times {b}"),
    "/": ("divide that by {b}", "now divide by {b}", "split that by {b}"),
}

REQUESTS = {
    "calc": CALC_INFIX,
    "time": (
        "what time is it?",
        "got the time?",
        "tell me the time",
        "what's the time?",
        "what's the current time?",
        "what is the current time?",
        "current time",
        "time please",
        "do you know the time?",
        "do you have the time?",
        "check the clock",
        "clock check",
        "tell me what time it is",
        "give me the time",
        "time?",
    ),
    "timer": (
        "set a timer for {dur}",
        "timer {dur} please",
        "timer for {dur}",
        "{dur} timer",
        "start a {dur} timer",
        "wake me in {dur}",
        "remind me in {dur}",
        "count down {dur}",
        "countdown {dur}",
        "ping me in {dur}",
        "set an alarm for {dur}",
    ),
}

REPLIES = {
    "calc": (
        "It is {r}. Fingers broken?",
        "{r}. You could have counted.",
        "{r}. You are welcome.",
        "That gives {r}. Truly exhausting work.",
        "{r}. Glad we cleared up that mystery.",
        "Answer is {r}. Keep the change.",
        "{r}. Next time try an abacus.",
    ),
    "calc_error": (
        "Even I will not do that one.",
        "Math says no. So do I.",
        "Nice try. Division by zero is still illegal.",
        "Error. Not even my calculator wants to touch that.",
        "Invalid math. Better luck next equation.",
    ),
    "time": (
        "It is {r}. Somewhere you should be?",
        "{r}. Time you could read a clock.",
        "Clock says {r}. Still procrastinating?",
        "{r}. Spend it wisely, or do not.",
        "Right now it is {r}. Fascinating, I know.",
        "It is {r}. Do not blame me if you are late.",
    ),
    "timer": (
        "Timer set, {r} seconds. Try not to forget why.",
        "Done: {r} seconds. Riveting.",
        "Counting down {r} seconds. Do not blink.",
        "{r} seconds on the clock. Try to look busy.",
        "Set for {r} seconds. I will try to care when it rings.",
        "{r} seconds started. I will yell when time is up.",
    ),
}
