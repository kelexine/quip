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
    unit_mult = {"s": 1, "m": 60, "h": 3600}
    timers = re.findall(r"<\|t\|>timer (\d+)([smh])<\|r\|>(\d+)", joined)
    assert timers and any(u == "h" for _, u, _ in timers)
    for num, unit, secs in timers:
        assert int(secs) == int(num) * unit_mult[unit]
    # Verify prefix-verb subtraction preserves exact a - b operand order ("subtract B from A" -> A-B)
    sub_matches = re.findall(r"subtract (-?\d+) from (-?\d+)<\|a\|><\|t\|>calc (\S+)<\|r\|>", joined)
    assert sub_matches, "expected prefix-verb subtraction examples"
    for b, a, expr in sub_matches:
        assert expr == f"{a}-{b}"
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

    joined = "\n".join(conversations(4000, seed=11))
    calc_args = re.findall(r"<\|t\|>calc (\S+)<\|r\|>", joined)
    operand_lens = {len(n) for expr in calc_args for n in re.findall(r"\d+", expr)}
    assert {7, 8}.issubset(operand_lens), f"missing 7-8 digit calc operands: {sorted(operand_lens)}"

    # Singular abbreviations must appear with n > 1 (e.g. "45 sec", "10 min", "2 hr")
    for unit in ("sec", "min", "hr"):
        assert re.search(rf"\b(?:[2-9]|[1-9]\d+)\s+{unit}\b", joined, re.I), f"missing plural n with '{unit}'"

    timers = [(int(n), u) for n, u in re.findall(r"<\|t\|>timer (\d+)([smh])<\|r\|>", joined)]
    assert any(n > 90 and u in ("s", "m") for n, u in timers), "expected timer durations > 90"
    assert any(n > 12 and u == "h" for n, u in timers), "expected hour timers > 12"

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
