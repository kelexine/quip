# Author: kelexine <https://github.com/kelexine>
import re

from quip.data.generate import write_dataset
from quip.tools import calculate


def test_dataset_end_to_end(tmp_path):
    totals = write_dataset(tmp_path / "a", 5000, seed=1)
    write_dataset(tmp_path / "b", 5000, seed=1)
    train = (tmp_path / "a/train.txt").read_text().splitlines()
    val = (tmp_path / "a/val.txt").read_text().splitlines()
    assert sum(totals.values()) == 5000 and val
    assert not set(train) & set(val)
    assert train == (tmp_path / "b/train.txt").read_text().splitlines()
    assert all(d.startswith("<|u|>") and d.endswith("<|e|>") for d in train + val)
    joined = "\n".join(train)
    for expr, result in re.findall(r"<\|t\|>calc (\S+)<\|r\|>(-?\d+(?:\.\d+)?)", joined):
        assert calculate(expr) == result
    from quip.tools import Call, execute_call

    timers = re.findall(r"<\|t\|>timer (\S+)<\|r\|>(\d+)", joined)
    assert timers and any("h" in arg for arg, _ in timers)
    assert any(re.fullmatch(r"\d+[smh]\d+[smh]", arg) for arg, _ in timers), "expected compound timers"
    for arg, secs in timers:
        assert execute_call(Call("timer", arg)) == secs
    times = re.findall(r"<\|t\|>time<\|r\|>([^<]+)<\|a\|>", joined)
    assert times and all(re.fullmatch(r"(?:1[0-2]|[1-9]):[0-5]\d [AP]M", t) for t in times), (
        f"expected 12-hour AM/PM time results, sample: {times[:5]}"
    )
    cancels = re.findall(r"<\|t\|>cancel_timer (\S+)<\|r\|>(\d+)<\|a\|>", joined)
    assert cancels and any(arg == "all" for arg, _ in cancels) and any(arg != "all" for arg, _ in cancels)
    for arg, cnt in cancels:
        assert execute_call(Call("cancel_timer", arg)) != "error" and cnt.isdigit()
    # Verify prefix-verb subtraction preserves exact a - b operand order ("subtract B from A" -> A-B)
    sub_matches = re.findall(r"subtract (-?\d+) from (-?\d+)<\|a\|><\|t\|>calc (\S+)<\|r\|>", joined)
    assert sub_matches, "expected prefix-verb subtraction examples"
    for b, a, expr in sub_matches:
        assert expr == f"{a}-{b}".replace("--", "+")
    # Verify multi-turn name-recall arcs appear
    assert any("what is my name" in d.lower() or "what's my name" in d.lower() for d in train)


def test_prompt_repeat_cap_and_variety():
    from collections import Counter

    from quip.data.generate import MAX_PROMPT_REPEATS, conversations, prompt_keys

    docs = list(conversations(8000, seed=3))
    counts = Counter(k for d in docs for k in prompt_keys(d))
    assert max(counts.values()) <= MAX_PROMPT_REPEATS
    assert len(counts) > 8000
    assert not any("<|u|><|a|>" in d for d in docs), "empty user prompt generated"
    assert all(d.isascii() for d in docs)
    assert any(d.count("<|u|>") > 1 and "<|u|>?" in d for d in docs), "expected follow-up nudges"


def test_sweep_coverage_operands_timers_and_typos():
    import random

    from quip.data.generate import _mutate_word, conversations

    joined = "\n".join(conversations(6000, seed=11))
    calc_args = re.findall(r"<\|t\|>calc (\S+)<\|r\|>", joined)
    operand_lens = {len(n) for expr in calc_args for n in re.findall(r"\d+", expr)}
    assert {7, 8, 9, 10}.issubset(operand_lens), (
        f"missing 7-10 digit calc operands: {sorted(operand_lens)}"
    )

    # Singular abbreviations must appear with n > 1 (e.g. "45 sec", "10 min", "2 hr")
    for unit in ("sec", "min", "hr"):
        assert re.search(rf"\b(?:[2-9]|[1-9]\d+)\s+{unit}\b", joined, re.I), f"missing plural n with '{unit}'"

    timers = [(int(n), u) for n, u in re.findall(r"<\|t\|>timer (\d+)([smh])<\|r\|>", joined)]
    assert any(n > 90 and u in ("s", "m") for n, u in timers), "expected timer durations > 90"
    assert any(n > 12 and u == "h" for n, u in timers), "expected hour timers > 12"
    singular_long_hours = re.findall(
        r"<\|u\|>[^<]*\b(?:25|30|45|60|90|120) hour\b[^<]*"
        r"<\|a\|><\|t\|>timer (\d+)h<\|r\|>",
        joined, re.I,
    )
    assert singular_long_hours, "expected singular long-hour timer prompts"

    # Compound and decimal half-unit timers stay grounded to canonical args
    for pattern in (r"\d+h\d+m", r"\d+m\d+s", r"\d+h\d+s"):
        assert re.search(rf"<\|t\|>timer {pattern}<\|r\|>", joined), (
            f"missing compound timer pattern {pattern}"
        )
    assert re.search(
        r"<\|u\|>[^<]*\d\.5 hours[^<]*<\|a\|><\|t\|>timer \d+h30m<\|r\|>", joined, re.I
    ), "expected half-decimal hour timers"
    assert re.search(
        r"<\|u\|>[^<]*\d\.5 minutes[^<]*<\|a\|><\|t\|>timer \d+m30s<\|r\|>", joined, re.I
    ), "expected half-decimal minute timers"

    calc_features = {
        "percent": r"<\|u\|>[^<]*(?:\d+%|percent)[^<]*<\|a\|><\|t\|>calc \d+\*\d+/100<\|r\|>",
        "comma_currency": r"<\|u\|>[^<]*(?:\d,\d|\$\d)[^<]*<\|a\|><\|t\|>calc \d+\+\d+<\|r\|>",
        "spoken_negative": (
            r"<\|u\|>[^<]*(?:negative \d+| - -\d+)[^<]*<\|a\|>"
            r"<\|t\|>calc (?:-\d+\+\d+|\d+\+\d+)<\|r\|>"
        ),
        "unary": (
            r"<\|u\|>[^<]*(?:squared|square |double |triple |half of |quarter of)"
            r"[^<]*<\|a\|><\|t\|>calc "
        ),
        "word_problem": (
            r"<\|u\|>[^<]*(?:apples and eat|dollars and spent|boxes with .* pens|tickets at)"
            r"[^<]*<\|a\|><\|t\|>calc "
        ),
        "number_words": (
            r"<\|u\|>[^<]*\b(?:thirteen|fourteen|fifteen|sixteen|seventeen|eighteen"
            r"|nineteen|twenty five|forty five)\b[^<]*<\|a\|><\|t\|>calc "
        ),
        "calc_typo": (
            r"<\|u\|>[^<]*\b(?:tims|pluss|mutiply|devide|subtrat|minuss)\b"
            r"[^<]*<\|a\|><\|t\|>calc "
        ),
        "div0": r"<\|a\|><\|t\|>calc \d+/0<\|r\|>error:div0",
        "overflow": r"<\|a\|><\|t\|>calc \d+\*\d+<\|r\|>error:overflow",
        "chain4_div": r"<\|t\|>calc \d+/\d+/\d+/\d+<\|r\|>",
        "chain4_sub": r"<\|t\|>calc \d+-\d+-\d+-\d+<\|r\|>",
        "dec_parens": r"<\|t\|>calc \(\d+\.\d+[+-]\d+\.\d+\)\*\d+<\|r\|>",
        "cumulative_add": r"<\|u\|>[^<]*(?:paid|spent|billed|logged|owe)[^<]*total\?<\|a\|><\|t\|>calc \d+\+\d+",
    }
    for feature, pattern in calc_features.items():
        assert re.search(pattern, joined, re.I), f"missing synthetic calc feature: {feature}"

    rng = random.Random(0)
    mutated = {_mutate_word(rng, "minutes") for _ in range(400)}
    assert any(len(w) == len("minutes") - 1 for w in mutated), "expected deletion typos"
    assert any(len(w) == len("minutes") + 1 for w in mutated), "expected vowel insertion typos"
    assert any(len(w) == len("minutes") and sorted(w) != sorted("minutes") for w in mutated), (
        "expected vowel substitution typos"
    )
    assert any(len(w) == len("minutes") and sorted(w) == sorted("minutes") and w != "minutes" for w in mutated), (
        "expected transposition typos"
    )


def test_decimal_compact_hard_negatives_and_reply_placeholders():
    from quip.data import persona
    from quip.data.generate import conversations

    # Every non-error tool reply template must echo {r}
    for key, templates in persona.REPLIES.items():
        if key in ("calc_error", "calc_div0", "calc_overflow", "timer_error", "cancel_timer_error", "tool_error"):
            continue
        for tmpl in templates:
            assert "{r}" in tmpl, f"missing {{r}} placeholder in persona.REPLIES[{key!r}]: {tmpl!r}"

    docs = list(conversations(6000, seed=19))
    joined = "\n".join(docs)
    # Decimal literal inputs in calc
    dec_calcs = re.findall(r"<\|t\|>calc (\S*\.\S*)<\|r\|>(-?\d+(?:\.\d+)?)", joined)
    assert dec_calcs, "expected decimal literal calc inputs"
    for expr, res in dec_calcs:
        assert calculate(expr) == res
    # Compact parenthesized multi-op expressions
    assert re.search(r"<\|u\|>[^<]*\(-?\d+[+-]-?\d+\)[*/]-?\d+", joined), "expected compact parenthesized multi-op"
    # Hour timers > 24 and explicit unit typos (including 5-letter "hours" -> huors/horus)
    hour_vals = [int(n) for n in re.findall(r"<\|t\|>timer (\d+)h<\|r\|>", joined)]
    assert any(n > 24 for n in hour_vals), "expected hour timers > 24"
    assert re.search(r"\b(?:munites|minuts|huors|horus)\b", joined, re.I), "expected explicit unit typos"
    # Hard negatives: bare numbers & wall-clock alarms must NOT invoke tools
    turns = [t for d in docs for t in d.split("<|e|>")[0].split("<|u|>")[1:]]
    bare_num_turns = [t for t in turns if re.match(r"^-?\d+(?:\s+-?\d+)?<\|a\|>", t)]
    assert bare_num_turns and all("<|t|>" not in t for t in bare_num_turns), "bare numbers must not call tools"
    alarm_turns = [t for t in turns if re.search(r"\b\d+(?::\d+)?\s*(?:am|pm)\b", t.split("<|a|>")[0], re.I)]
    assert alarm_turns and all("<|t|>" not in t for t in alarm_turns), "wall-clock alarms must not call tools"
    negated_compound = [
        t for t in turns
        if re.search(
            r"(?:don't set a timer for|do not set any timer for|no timer for)",
            t.split("<|a|>")[0], re.I,
        )
    ]
    assert negated_compound and all("<|t|>" not in t for t in negated_compound), (
        "negated compound timers must not call tools"
    )
    incomplete_asks = {
        "add", "what is", "what's", "plus", "minus", "times", "divided by",
        "compute", "calculate", "solve", "+ 7", "- 3", "5 +", "7 times",
    }
    incomplete_math = [
        t for t in turns
        if t.split("<|a|>")[0].strip(" .?!").lower() in incomplete_asks
    ]
    assert incomplete_math and all("<|t|>" not in t for t in incomplete_math), (
        "incomplete math prompts must not call tools"
    )
    ood_math = [
        t for t in turns
        if re.search(
            r"(?:to the power of|square root of|solve x \+|prime number|factorial of|log10\(|in binary"
            r"|\bmod\b|\bmodulo\b|\^\d|\*\*\d|\bgcd of\b|\blcm of\b)",
            t.split("<|a|>")[0], re.I,
        )
    ]
    assert ood_math and all("<|t|>" not in t for t in ood_math), "OOD math traps must not call tools"
    assert re.search(r"<\|t\|>calc \d+/\d+/\d+<\|r\|>", joined), "expected chained division a/b/c"
    assert re.search(r"<\|u\|>[^<]*\b(?:mod|modulo)\b[^<]*<\|a\|>(?!<\|t\|>)", joined, re.I), (
        "expected modulo OOD abstention"
    )
    assert re.search(
        r"<\|u\|>[^<]*(?:the call lasted|that drive took|the lecture ran|my nap lasted)[^<]*<\|a\|>(?!<\|t\|>)",
        joined, re.I,
    ), "expected narrative-duration abstention"
    assert re.search(r"<\|u\|>\d[+\-*/]\d<\|a\|><\|t\|>calc \d[+\-*/]\d<\|r\|>", joined), (
        "expected bare 1-digit calc expressions"
    )
    assert re.search(
        r"<\|u\|>[^<]*(?:real quick|if you can|right now)[^<]*<\|a\|><\|t\|>calc ",
        joined, re.I,
    ), "expected suffix-wrapped calc prompts"
    assert re.search(
        r"<\|u\|>[^<]*(?:hold off on|avoid setting|no need for)[^<]*<\|a\|>(?!<\|t\|>)",
        joined, re.I,
    ), "expected expanded timer-negation abstention"
    assert not re.search(r"\b(?:580[- ]kilobyte|1 seconds|1 timers)\b", joined, re.I), (
        "stale 580-kilobyte or '1 seconds'/'1 timers' grammar leaked into synthetic data"
    )
    assert not re.search(
        r"\b(?:who won (?:the )?(?:periodic table|dinosaurs|philosophy|calculus)"
        r"|write code for (?:gravity|relativity)"
        r"|compare .+ and cars)\b",
        joined, re.I,
    ), "absurd OOD slot combo leaked into synthetic data"
    assert re.search(r"<\|u\|>[^<]*\b\d+-(?:second|minute|hour)\b[^<]*<\|a\|><\|t\|>timer ", joined, re.I), (
        "expected hyphenated timer prompts"
    )
    assert re.search(r"<\|t\|>calc \(\(\d+[+-]\d+\)[*/]\d+\)", joined), (
        "expected nested parenthesized calc expressions"
    )
    assert re.search(r"<\|u\|>[^<]*\b\d+\.\d+%[^<]*<\|a\|><\|t\|>calc \d+\.\d+\*\d+/100", joined), (
        "expected decimal percentage calc prompts"
    )
    assert re.search(r"<\|u\|>[^<]*whats the tim\b[^<]*<\|a\|><\|t\|>time<\|r\|>", joined, re.I), (
        "expected 'whats the tim' clock phrasing"
    )
    # 512-ctx long-context conversations, all typed error codes, and negated cancel_timer abstentions
    assert any(d.count("<|u|>") >= 8 for d in docs), "expected long 8+ turn 512-ctx conversations"
    for code in ("error:div0", "error:overflow", "error:calc", "error:timer", "error:cancel_timer"):
        assert f"<|r|>{code}<|a|>" in joined, f"missing synthetic typed error {code}"
    assert re.search(
        r"<\|u\|>[^<]*(?:don't cancel|do not cancel|keep my timers|leave the timer|don't stop the timer)"
        r"[^<]*<\|a\|>(?!<\|t\|>)",
        joined, re.I,
    ), "expected negated cancel_timer abstention"

    # Every generated tool call must pass the engine-side number-grounding guard
    from quip.tools import parse_call, tool_args_grounded

    banter_carryover = 0
    for d in docs[:3000]:
        prev = None
        banter_gap = 0
        for turn in d.split("<|e|>")[0].split("<|u|>")[1:]:
            user_msg, _, rest = turn.partition("<|a|>")
            if "<|t|>" in rest:
                raw_call, _, after = rest.partition("<|r|>")
                res, _, _ = after.partition("<|a|>")
                call = parse_call(raw_call)
                assert call is not None and tool_args_grounded(call, user_msg, prev_result=prev), (
                    f"ungrounded generated call: user={user_msg!r} call={call} prev={prev!r}"
                )
                if call.name == "calc" and banter_gap == 1 and prev and prev in call.arg:
                    banter_carryover += 1
                prev = res if (call.name == "calc" and not res.startswith("error")) else None
                banter_gap = 0
            elif prev is not None and banter_gap == 0:
                banter_gap = 1
            else:
                prev = None
                banter_gap = 0
    assert banter_carryover > 0, "expected calc -> banter -> calc carryover turns"
