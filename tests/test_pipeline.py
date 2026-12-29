# Author: kelexine <https://github.com/kelexine>
import numpy as np
import pytest

from quip import tokenizer
from quip.data.build import merge
from quip.data.clean import format_dialogue
from quip.data.generate import conversations
from quip.data.sources import from_jsonl, from_rows
from quip.tools import SPECIALS


def test_cleaning():
    assert format_dialogue(["Hi \u2019you\u2019", "Yo", "dangling"]) == "<|u|>Hi 'you'<|a|>Yo<|e|>"
    for bad in (None, [], ["one"], ["see http://x.y", "no"], ["<|t|>calc 1+1", "x"], [1, 2]):
        assert format_dialogue(bad) is None


def test_curated_tool_turns(tmp_path):
    path = tmp_path / "tools.jsonl"
    path.write_text(
        '{"turns": ["47 * 83", {"call": "calc 47*83", "result": "3901", "reply": "3901."}]}\n'
    )
    docs = list(from_jsonl(path))
    assert docs == ["<|u|>47 * 83<|a|><|t|>calc 47*83<|r|>3901<|a|>3901.<|e|>"]

    bad = tmp_path / "bad_tool.jsonl"
    bad.write_text('{"turns": ["run", {"call": "shell ls", "result": "ok", "reply": "hi"}]}\n')
    with pytest.raises(ValueError, match=":1:"):
        list(from_jsonl(bad))


def test_bad_jsonl_names_line(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text('{"turns": ["a", "b"]}\n{"nope": 1}\n')
    with pytest.raises(ValueError, match=":2:"):
        list(from_jsonl(path))


def test_failed_build_publishes_nothing(tmp_path):
    def broken():
        yield "<|u|>a<|a|>b<|e|>"
        raise OSError("network")

    with pytest.raises(OSError):
        merge(tmp_path, [("x", broken())])
    assert not (tmp_path / "train.txt").exists()


def test_build_tokenize_encode(tmp_path):
    rows = [{"dialogue": ["Nice day.", "Is it?"]}] * 3
    stats = merge(tmp_path, [("synthetic", conversations(3000, 1)), ("soda", from_rows(rows))])
    assert stats == {"synthetic": 3000, "soda": 1}
    tok = tokenizer.train(tokenizer.read_docs(tmp_path / "train.txt"), 512)
    assert [tok.token_to_id(s) for s in SPECIALS] == list(range(len(SPECIALS)))
    text = "<|u|>what is 9041*77?<|a|>"
    encoded = tok.encode(text)
    assert tok.decode(encoded.ids, skip_special_tokens=False) == text
    assert all(len(t) == 1 for t in encoded.tokens if t.isdigit())
    import json
    tok_json = json.loads(tok.to_str())
    merges = tok_json["model"]["merges"]
    special_merges = [m for m in merges if any(c in "".join(m) for c in "<|>")]
    assert not special_merges, f"unexpected special-delimiter BPE merges: {special_merges}"
    count = tokenizer.encode_file(tok, tmp_path / "val.txt", tmp_path / "val.bin")
    assert count == len(np.fromfile(tmp_path / "val.bin", dtype="<u2")) > 0


def test_soda_rows_hf_token_and_anonymous_fallback(monkeypatch):
    import sys
    import types

    from quip.data.sources import soda_rows

    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    fake_datasets = types.ModuleType("datasets")

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return []

    fake_datasets.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    # No token supplied -> anonymous fallback (no token kwarg passed)
    soda_rows()
    assert calls[-1] == (("allenai/soda",), {"split": "train", "streaming": True})

    # Blank HF_TOKEN -> still falls back to anonymous
    monkeypatch.setenv("HF_TOKEN", "   ")
    soda_rows()
    assert "token" not in calls[-1][1]

    # HF_TOKEN supplied -> passed to load_dataset
    monkeypatch.setenv("HF_TOKEN", " hf_test_token ")
    soda_rows()
    assert calls[-1][1]["token"] == "hf_test_token"

    # Explicit token overrides environment
    soda_rows(token="hf_explicit")
    assert calls[-1][1]["token"] == "hf_explicit"


def test_bundled_curated_dataset():
    import json
    import re
    from pathlib import Path

    from quip.tools import execute_call, parse_call, tool_args_grounded

    curated = Path(__file__).resolve().parents[1] / "curated/quip_curated.jsonl"
    assert curated.exists()
    docs = list(from_jsonl(curated))
    assert len(docs) >= 3000
    assert len(docs) == len(set(docs)), "duplicate entries in curated/quip_curated.jsonl"
    spelled_num = re.compile(
        r"\b(?:twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
        r"|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|dozen|gross)\b",
        re.IGNORECASE,
    )
    has_ten_digit_calc = False
    singular_long_hour = False
    for line, doc in zip(curated.read_text(encoding="ascii").splitlines(), docs):
        turns = json.loads(line)["turns"]
        assert "i'm sorry" not in doc.lower() and "i am sorry" not in doc.lower()
        prev_calc = None
        for idx in range(1, len(turns), 2):
            user = turns[idx - 1]
            t = turns[idx]
            if isinstance(t, dict):
                call = parse_call(f"<|t|>{t['call']}")
                assert call is not None
                assert tool_args_grounded(call, user, prev_result=prev_calc), (
                    f"ungrounded curated call: user={user!r} call={call} prev={prev_calc!r}"
                )
                if call.name in ("calc", "timer"):
                    assert execute_call(call) == t["result"]
                    assert not spelled_num.search(t["reply"]), f"spelled number in tool reply: {t}"
                if call.name == "calc":
                    if any(len(n) == 10 for n in re.findall(r"\d+", call.arg)):
                        has_ten_digit_calc = True
                if call.name == "timer" and call.arg.endswith("h") and call.arg[:-1].isdigit():
                    n = int(call.arg[:-1])
                    if n > 24 and re.search(r"\bhour\b", user, re.IGNORECASE):
                        singular_long_hour = True
                prev_calc = t["result"] if (call.name == "calc" and t["result"] != "error") else None
            else:
                prev_calc = None
    assert has_ten_digit_calc, "expected 10-digit calc operands in curated data"
    assert singular_long_hour, "expected high singular-hour timer examples"


def test_encode_file_batches_match_per_line_encoding(tmp_path):
    """Batched encoding (parallel Rust) must reproduce the per-line tok.encode stream exactly."""
    import numpy as np
    from quip import tokenizer

    src = tmp_path / "train.txt"
    src.write_text("".join(doc + "\n" for doc in conversations(400, 3)), encoding="ascii")
    tok = tokenizer.train(tokenizer.read_docs(src), 512)
    count = tokenizer.encode_file(tok, src, tmp_path / "a.bin", batch_size=37)
    reference = np.concatenate([
        np.asarray(tok.encode(line).ids, dtype="<u2") for line in tokenizer.read_docs(src)
    ])
    assert count == len(reference)
    assert np.array_equal(np.fromfile(tmp_path / "a.bin", dtype="<u2"), reference)
