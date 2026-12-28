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
    for expr, result in re.findall(r"<\|t\|>calc (\S+)<\|r\|>(-?\d+)", joined):
        assert calculate(expr) == int(result)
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
