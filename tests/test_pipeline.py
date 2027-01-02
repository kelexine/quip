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
    from quip.data.clean import normalize

    assert format_dialogue(["Hi \u2019you\u2019", "Yo", "dangling"]) == "<|u|>Hi 'you'<|a|>Yo<|e|>"
    assert normalize("hello\tworld\n\x00\x7f  foo") == "hello world foo"
    assert normalize("\u2018hi\u2019 \u2014 caf\u00e9 \u2026") == "'hi' - cafe ..."
    assert normalize("   \x01\x1f  ") == ""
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

    # No token supplied -> anonymous fallback (no token kwarg passed) with dialogue column projection
    soda_rows()
    assert calls[-1] == (
        ("allenai/soda",),
        {"split": "train", "streaming": True, "columns": ["dialogue"]},
    )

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
    assert len(docs) >= 10000
    assert len(docs) == len(set(docs)), "duplicate entries in curated/quip_curated.jsonl"
    spelled_num = re.compile(
        r"\b(?:twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
        r"|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|dozen|gross)\b",
        re.IGNORECASE,
    )
    stale_reply = re.compile(
        r"\b(?:integer math only|decimals break|basic integer arithmetic only|bounded int64"
        r"|580[- ]kilobyte|1 seconds|1 timers)\b",
        re.IGNORECASE,
    )
    absurd_prompt = re.compile(
        r"\bwho won (?:the )?(?:periodic table|dinosaurs|human heart|nuclear fusion|philosophy|blockchain|calculus|gravity|mars)\b"
        r"|\bwrite code for (?:gravity|relativity|the french revolution|the internet|a buffer)\b"
        r"|\bcompare .+ and cars\b"
        r"|\btranslate (?:the periodic table|the human heart|a compiler|volcanoes|tokyo) to\b",
        re.IGNORECASE,
    )
    leak_rules = (
        (re.compile(r"\bweather is a data feed\b", re.I), re.compile(r"\b(weather|rain|raining|snow|forecast|temp|hot|cold|sunny|storm)\b", re.I)),
        (re.compile(r"\bpizza is outside my spec\b", re.I), re.compile(r"\b(pizza|food|eat|dinner|lunch|breakfast|hungry|snack)\b", re.I)),
        (re.compile(r"\bbook your flights\b", re.I), re.compile(r"\b(flight|book|travel|trip|airline|ticket|hotel)\b", re.I)),
        (re.compile(r"\bcannot browse anything\b", re.I), re.compile(r"\b(browse|web|internet|search|google|online|url|site)\b", re.I)),
        (re.compile(r"\bdark mode\. light mode\b", re.I), re.compile(r"\b(dark|light|theme|mode|screen)\b", re.I)),
        (re.compile(r"\bbyte-level bpe\b", re.I), re.compile(r"\b(token|vocab|bpe|encode)\b", re.I)),
        (re.compile(r"\bhuman, presumably\b", re.I), re.compile(r"\b(who am i|what am i|am i human|about me)\b", re.I)),
    )
    calc_coverage = {
        "verbal_twostep": False, "percent": False, "comma_currency": False,
        "spoken_negative": False, "unary": False, "word_problem": False,
        "number_words": False, "scale": False, "typo": False, "div0": False,
    }
    compound_timers: set[str] = set()
    has_half_decimal_timer = False
    has_cancel_timer_all = False
    has_cancel_timer_dur = False
    has_time_12h = False
    has_negated_timer_chat = False
    has_negated_cancel_chat = False
    has_incomplete_math_chat = False
    has_long_dialogue = False
    curated_error_codes: set[str] = set()
    stress_numeric_chat: set[str] = set()
    has_ten_digit_calc = False
    singular_long_hour = False
    incomplete_asks = {
        "add", "what is", "what's", "plus", "minus", "times", "divided by",
        "compute", "calculate", "solve", "+ 7", "- 3", "5 +", "7 times",
    }
    crime_digits_count = 0
    for line, doc in zip(curated.read_text(encoding="ascii").splitlines(), docs):
        turns = json.loads(line)["turns"]
        assert "i'm sorry" not in doc.lower() and "i am sorry" not in doc.lower()
        if len(turns) // 2 >= 6:
            has_long_dialogue = True
        prev_calc = None
        banter_gap = 0
        for idx in range(1, len(turns), 2):
            user = turns[idx - 1]
            t = turns[idx]
            reply_text = t["reply"] if isinstance(t, dict) else t
            assert not absurd_prompt.search(user), f"absurd curated prompt: {user!r}"
            assert not stale_reply.search(reply_text), f"stale/grammar reply: {user!r} -> {reply_text!r}"
            if re.search(r"\bcrime\b.*\bdigits\b", reply_text, re.I):
                crime_digits_count += 1
            for r_pat, u_req in leak_rules:
                assert not (r_pat.search(reply_text) and not u_req.search(user)), (
                    f"bucket-mismatch leak: {user!r} -> {reply_text!r}"
                )
            if isinstance(t, dict):
                call = parse_call(f"<|t|>{t['call']}")
                assert call is not None
                assert tool_args_grounded(call, user, prev_result=prev_calc), (
                    f"ungrounded curated call: user={user!r} call={call} prev={prev_calc!r}"
                )
                assert t["result"] != "error", f"untyped bare error in curated data: {t}"
                if t["result"].startswith("error:"):
                    curated_error_codes.add(t["result"])
                if call.name == "calc" and "/(" in call.arg and "(" not in user:
                    assert not re.search(r"/\((\d+)(?:-\1|\*0)\)", call.arg), (
                        f"unparenthesized precedence-violating div0 prompt: {user!r} -> {call.arg!r}"
                    )
                if call.name in ("calc", "timer"):
                    assert execute_call(call) == t["result"]
                    if not t["result"].startswith("error"):
                        assert t["result"] in t["reply"] or not spelled_num.search(t["reply"]), (
                            f"spelled number replacing digit result in tool reply: {t}"
                        )
                elif call.name == "time":
                    assert re.fullmatch(r"(?:1[0-2]|[1-9]):[0-5]\d [AP]M", t["result"]), (
                        f"expected 12h time result in curated data: {t}"
                    )
                    assert t["result"] in t["reply"], f"time result missing in reply: {t}"
                    has_time_12h = True
                elif call.name == "cancel_timer":
                    exec_res = execute_call(call)
                    if exec_res.startswith("error"):
                        assert t["result"] == exec_res, f"mismatched cancel_timer error in curated data: {t}"
                    else:
                        assert t["result"].isdigit(), f"invalid curated cancel_timer row: {t}"
                    if call.arg in ("", "all"):
                        has_cancel_timer_all = True
                    else:
                        has_cancel_timer_dur = True
                if call.name == "calc":
                    ul = user.lower()
                    if any(p in ul for p in ("then multiply by", "then times", "then divide by",
                                             "then take away", "and subtract")):
                        calc_coverage["verbal_twostep"] = True
                    if "%" in user or "percent" in ul:
                        calc_coverage["percent"] = True
                    if "," in user or "$" in user:
                        calc_coverage["comma_currency"] = True
                    if "negative" in ul or "- -" in user:
                        calc_coverage["spoken_negative"] = True
                    if re.search(r"\b(?:squared|square|double|triple|half of|quarter of)\b", ul):
                        calc_coverage["unary"] = True
                    if any(p in ul for p in ("apples", "dollars and spent", "boxes with", "tickets at")):
                        calc_coverage["word_problem"] = True
                    if (re.search(r"\b(?:thirteen|fourteen|fifteen|sixteen|seventeen|eighteen"
                                  r"|nineteen|twenty five|forty five)\b", ul)
                            and "thousand" not in ul and "million" not in ul):
                        calc_coverage["number_words"] = True
                    if "thousand" in ul or "million" in ul:
                        calc_coverage["scale"] = True
                    if re.search(r"\b(?:tims|pluss|mutiply|devide|subtrat|minuss)\b", ul):
                        calc_coverage["typo"] = True
                    if call.arg.endswith("/0"):
                        calc_coverage["div0"] = True
                    if any(len(n) == 10 for n in re.findall(r"\d+", call.arg)):
                        has_ten_digit_calc = True
                if call.name == "timer":
                    if re.fullmatch(r"\d+h\d+m", call.arg):
                        compound_timers.add("h+m")
                    elif re.fullmatch(r"\d+m\d+s", call.arg):
                        compound_timers.add("m+s")
                    elif re.fullmatch(r"\d+h\d+s", call.arg):
                        compound_timers.add("h+s")
                    if re.search(r"\d\.5 (?:hours?|minutes?)", user, re.IGNORECASE):
                        has_half_decimal_timer = True
                    if call.arg.endswith("h") and call.arg[:-1].isdigit():
                        n = int(call.arg[:-1])
                        if n > 24 and re.search(r"\bhour\b", user, re.IGNORECASE):
                            singular_long_hour = True
                prev_calc = t["result"] if (call.name == "calc" and not t["result"].startswith("error")) else None
                banter_gap = 0
            else:
                ul = user.lower()
                if any(p in ul for p in ("don't set a timer", "do not start a", "do not set any timer",
                                         "no timer for", "hold off on a")):
                    has_negated_timer_chat = True
                if any(p in ul for p in ("don't cancel", "do not cancel", "keep my timers",
                                         "leave the timer", "don't stop the timer")):
                    has_negated_cancel_chat = True
                normalized = user.strip(" .?!").lower()
                if (normalized in incomplete_asks
                        or normalized in ("timer for minutes", "set a timer for minutes")):
                    has_incomplete_math_chat = True
                if re.search(r"\b\d+ cats and \d+ dogs\b", ul):
                    stress_numeric_chat.add("cats_dogs")
                if re.search(r"\bmy pin is \d{4}\b", ul):
                    stress_numeric_chat.add("pin")
                if re.search(r"\bcall me on \d+-\d+\b", ul):
                    stress_numeric_chat.add("call_me")
                score = re.search(r"\bscored (\d+) out of (\d+)\b", ul)
                if score:
                    assert int(score.group(1)) <= int(score.group(2))
                    stress_numeric_chat.add("scored")
                if re.search(r"\b\d+ days until my exam\b", ul):
                    stress_numeric_chat.add("days_exam")
                if prev_calc is not None and banter_gap == 0:
                    banter_gap = 1
                else:
                    prev_calc = None
                    banter_gap = 0
    assert crime_digits_count == 0, f"cliche 'crime ... digits' replies leaked: {crime_digits_count}"
    assert has_long_dialogue, "expected long 6+ turn curated dialogues for 512-ctx"
    assert {"error:div0", "error:overflow", "error:calc", "error:timer", "error:cancel_timer"}.issubset(
        curated_error_codes
    ), f"missing typed error codes in curated data: {curated_error_codes}"
    assert has_negated_cancel_chat, "expected negated cancel_timer hard negatives in curated data"
    assert has_ten_digit_calc, "expected 10-digit calc operands in curated data"
    assert singular_long_hour, "expected high singular-hour timer examples"
    assert all(calc_coverage.values()), f"missing curated calc coverage: {calc_coverage}"
    assert compound_timers == {"h+m", "m+s", "h+s"}, f"missing compound timers: {compound_timers}"
    assert has_half_decimal_timer, "expected half-decimal timer prompts in curated data"
    assert has_time_12h, "expected 12-hour time rows in curated data"
    assert has_cancel_timer_all and has_cancel_timer_dur, "expected cancel_timer all and dur rows in curated data"
    assert has_negated_timer_chat, "expected negated-timer hard negatives in curated data"
    assert has_incomplete_math_chat, "expected incomplete-math hard negatives in curated data"
    assert stress_numeric_chat == {"cats_dogs", "pin", "call_me", "scored", "days_exam"}, (
        f"missing stress numeric chat coverage: {stress_numeric_chat}"
    )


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


def test_batched_from_rows_and_strided_sample_docs(tmp_path):
    class _BatchedDS:
        def iter(self, batch_size: int = 2):
            assert batch_size > 0
            yield {"dialogue": [["Hi there", "Hey!"], ["bad http://x", "skip"], ["Yo", "Sup"]]}

    assert list(from_rows(_BatchedDS())) == [
        "<|u|>Hi there<|a|>Hey!<|e|>",
        "<|u|>Yo<|a|>Sup<|e|>",
    ]

    p = tmp_path / "lines.txt"
    p.write_text("".join(f"line-{i}\n" for i in range(100)), encoding="ascii")
    sampled = list(tokenizer.sample_docs(p, 10))
    assert len(sampled) == 10
    assert sampled[0] == "line-0" and sampled[-1] == "line-90"
    assert list(tokenizer.sample_docs(p, 0)) == [f"line-{i}" for i in range(100)]


def test_bundled_pretrain_math_dataset():
    from pathlib import Path

    math_path = Path(__file__).resolve().parents[1] / "curated/pretrain_math.jsonl"
    assert math_path.exists()
    raw = math_path.read_text(encoding="ascii")
    docs = list(from_jsonl(math_path))
    assert len(docs) == 5000
    assert len(docs) == len(set(docs)), "duplicate entries in curated/pretrain_math.jsonl"
    assert all("<|t|>" not in d for d in docs), "pretrain_math.jsonl must stay tool-less (pretrain-only)"
    assert raw.isascii()
