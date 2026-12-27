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


def test_multi_sarcasm_filtering_and_level_weighting(tmp_path):
    import csv
    import json
    import subprocess
    import sys

    from quip.data.sources import from_multi_sarcasm_leveled, multi_sarcasm_rows

    # Build rows mimicking Dalilame/Multi-Sarcasm with real-world edge cases
    rows = [
        # Valid level 2 with trailing /s (must be stripped)
        {"parent_comment": "This meeting could have been an email.",
         "comment": "No way, I love watching slides read aloud for an hour /s",
         "label": 1, "sarcasm_level": 2},
        # Valid level 1
        {"parent_comment": "Traffic is completely gridlocked again today.",
         "comment": "What a shocking turn of events on a Monday.",
         "label": 1, "sarcasm_level": 1},
        # Rejected: label 0 even when sarcasm_level == 2 (real dataset quirk!)
        {"parent_comment": "Did you enjoy the movie last night?",
         "comment": "Yes, it was really heartwarming and peaceful.",
         "label": 0, "sarcasm_level": 2},
        # Rejected: Reddit meta (r/...)
        {"parent_comment": "Check out r/programming for more takes.",
         "comment": "Truly the pinnacle of human wisdom.",
         "label": 1, "sarcasm_level": 2},
        # Rejected: OP reference
        {"parent_comment": "OP really thought nobody would notice.",
         "comment": "Clearly a master of stealth right here.",
         "label": 1, "sarcasm_level": 2},
        # Rejected: markdown blockquote
        {"parent_comment": "> You said it would be fast.\nStill waiting.",
         "comment": "Any century now, surely it will arrive.",
         "label": 1, "sarcasm_level": 2},
        # Rejected: censored slur / profanity
        {"parent_comment": "My internet went down mid-download.",
         "comment": "Well that is f*cking fantastic news.",
         "label": 1, "sarcasm_level": 2},
        # Rejected: politics
        {"parent_comment": "Did you see what Hillary Clinton said today?",
         "comment": "Clearly the most trustworthy politician ever.",
         "label": 1, "sarcasm_level": 2},
        # Rejected: dangling SARC /s-stripped fragment
        {"parent_comment": "If you have nothing to hide you have nothing to worry about.",
         "comment": "Pretty sure you forgot the",
         "label": 1, "sarcasm_level": 2},
        # Rejected: non-English
        {"parent_comment": "Cuba lidera campanha contra o Brasil",
         "comment": "Opa, deu ate medo mesmo hoje",
         "label": 1, "sarcasm_level": 1},
        # Rejected: tool collision (math / time / timer)
        {"parent_comment": "What is 12 + 34 right now?",
         "comment": "Oh sure let me grab my crystal ball.",
         "label": 1, "sarcasm_level": 2},
        {"parent_comment": "Hey can you set a timer for 5 minutes?",
         "comment": "Sure, I will just count in my head.",
         "label": 1, "sarcasm_level": 2},
        {"parent_comment": "Do you know what time it is?",
         "comment": "Time to buy a watch, obviously.",
         "label": 1, "sarcasm_level": 1},
        # Clean level-1 and level-2 pairs so train split has both
        *[
            {"parent_comment": f"My printer jammed on page {i} right before class.",
             "comment": f"Nothing beats a dramatic paper jam on page {i}, truly thrilling.",
             "label": 1, "sarcasm_level": 2}
            for i in range(1, 15)
        ],
        *[
            {"parent_comment": f"The weather app promised clear skies for day {i}.",
             "comment": f"Clearly the umbrella for day {i} was just a fashion choice.",
             "label": 1, "sarcasm_level": 1}
            for i in range(1, 15)
        ],
    ]
    csv_path = tmp_path / "multi_sarcasm.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["parent_comment", "comment", "label", "sarcasm_level"])
        writer.writeheader()
        writer.writerows(rows)
    json_path = tmp_path / "multi_sarcasm.json"
    json_path.write_text(json.dumps(rows), encoding="utf-8")

    leveled_csv = list(from_multi_sarcasm_leveled(multi_sarcasm_rows(csv_path)))
    leveled_json = list(from_multi_sarcasm_leveled(multi_sarcasm_rows(json_path)))
    assert leveled_csv == leveled_json
    assert len(leveled_json) == 30  # 2 initial clean + 14 l2 + 14 l1; all 11 noisy/non-sarcastic dropped
    assert all("/s" not in doc for doc, _ in leveled_json)
    assert sum(lv == 2 for _, lv in leveled_json) == 15
    assert sum(lv == 1 for _, lv in leveled_json) == 15

    # Run build CLI with JSON input and default w1=1, w2=4
    out_dir = tmp_path / "built"
    subprocess.run(
        [sys.executable, "-m", "quip.data.build", "--out", str(out_dir),
         "--synthetic", "0", "--soda", "0",
         "--multi-sarcasm-file", str(json_path),
         "--multi-sarcasm-w1", "1", "--multi-sarcasm-w2", "4"],
        check=True,
    )
    train_lines = (out_dir / "train.txt").read_text().splitlines()
    val_lines = (out_dir / "val.txt").read_text().splitlines()
    assert len(val_lines) == len(set(val_lines)), "val.txt must never contain oversampled duplicates"
    assert not (set(train_lines) & set(val_lines)), "train/val leakage detected"
    l2_docs = {doc for doc, lv in leveled_json if lv == 2}
    l1_docs = {doc for doc, lv in leveled_json if lv == 1}
    for doc in set(train_lines):
        if doc in l2_docs:
            assert train_lines.count(doc) == 4
        elif doc in l1_docs:
            assert train_lines.count(doc) == 1


def test_bundled_curated_dataset():
    import json
    from pathlib import Path

    from quip.tools import execute_call, parse_call

    curated = Path(__file__).resolve().parents[1] / "curated/quip_curated.jsonl"
    assert curated.exists()
    docs = list(from_jsonl(curated))
    assert len(docs) >= 400
    assert len(docs) == len(set(docs)), "duplicate entries in curated/quip_curated.jsonl"
    for line, doc in zip(curated.read_text(encoding="ascii").splitlines(), docs):
        turns = json.loads(line)["turns"]
        assert "i'm sorry" not in doc.lower() and "i am sorry" not in doc.lower()
        for idx, t in enumerate(turns):
            if idx % 2 == 1 and isinstance(t, dict):
                call = parse_call(f"<|t|>{t['call']}")
                assert call is not None
                if call.name in ("calc", "timer"):
                    assert execute_call(call) == t["result"]
