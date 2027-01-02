# Author: kelexine <https://github.com/kelexine>
"""End-to-end PyTorch vs C11 MXFP4 engine parity, multi-turn, and malformed .qbin fuzz tests."""
from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import torch

from quip import tokenizer
from quip.config import QuipConfig
from quip.data.generate import conversations
from quip.eval import _next_logits, _sample, run_turn
from quip.export_c import export_qbin
from quip.model import build_model, set_qat_enabled
from quip.train import checkpoint

C_DIR = Path(__file__).resolve().parents[1] / "c_engine"


def _ensure_c_binary() -> Path:
    subprocess.run(["make", "test"], cwd=C_DIR, check=True)
    return C_DIR / "quip"


def _make_exported(tmp_path: Path):
    cfg = QuipConfig(vocab_size=256, d_emb=32, d_model=64, n_unique_layers=6,
                     n_loops=2, n_q_heads=4, n_kv_heads=2, d_ff=96, max_seq_len=128)
    docs = list(conversations(400, seed=7))
    tok = tokenizer.train(docs, cfg.vocab_size)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))

    torch.manual_seed(123)
    model = build_model(cfg)
    model.eval()
    ckpt_path = tmp_path / "model.pt"
    checkpoint.save(ckpt_path, {"model": model.state_dict(), "config": vars(cfg)})

    qbin_path = tmp_path / "model.qbin"
    info = export_qbin(ckpt_path, tok_path, qbin_path)
    return cfg, tok, model, qbin_path, info


def test_export_and_c_engine_parity(tmp_path):
    quip_bin = _ensure_c_binary()
    cfg, tok, model, qbin_path, info = _make_exported(tmp_path)
    assert info["params"] == cfg.num_parameters()
    assert qbin_path.exists()

    set_qat_enabled(model, True)
    prompts = [
        "<|u|>what is 47 times 83?<|a|>",
        "<|u|>what is -12 + 30?<|a|><|t|>calc -12+30<|r|>18<|a|>",
        "<|u|>Hello! How's it going?<|a|>",
    ]
    for prompt in prompts:
        pt_ids = tok.encode(prompt).ids
        res = subprocess.run(
            [str(quip_bin), "-m", str(qbin_path), "-P", prompt, "-n", "8"],
            check=True, capture_output=True, text=True,
        )
        lines = dict(line.split(":", 1) for line in res.stdout.strip().splitlines())
        c_ids = [int(x) for x in lines["BPE"].split()]
        assert c_ids == pt_ids, f"BPE mismatch on {prompt!r}: C={c_ids} vs PT={pt_ids}"

        pt_logits = _next_logits(model, pt_ids, cfg.max_seq_len, torch.device("cpu"))
        c_logits = np.array([float(x) for x in lines["LOGITS"].split()], dtype=np.float32)
        mean_err = float(np.mean(np.abs(pt_logits[: len(c_logits)].numpy() - c_logits)))
        max_err = float(np.max(np.abs(pt_logits[: len(c_logits)].numpy() - c_logits)))
        assert mean_err < 0.01 and max_err < 0.02, f"logit err too large: mean={mean_err} max={max_err}"

        c_greedy = [int(x) for x in lines["GREEDY"].split()]
        assert 1 <= len(c_greedy) <= 8
        seq = list(pt_ids)
        exact = 0
        for step_idx, c_tok in enumerate(c_greedy):
            step_logits = _next_logits(model, seq, cfg.max_seq_len, torch.device("cpu"))
            pt_tok = _sample(step_logits, [], 0.0, 1.0, 1.0)
            if c_tok == pt_tok:
                exact += 1
            else:
                # Untrained random-init logits (std ~0.02) can tie within FP32->FP16 export noise.
                gap = float(step_logits[pt_tok] - step_logits[c_tok])
                assert gap < 0.01, (
                    f"greedy mismatch at step {step_idx} on {prompt!r}: "
                    f"C={c_tok} vs PT={pt_tok} (logit gap={gap:.4f})"
                )
            if c_tok == 2:
                assert step_idx == len(c_greedy) - 1
                break
            seq.append(c_tok)
        assert exact >= len(c_greedy) - 2, f"too many greedy near-ties on {prompt!r}: {exact}/{len(c_greedy)}"

    # Verify multi-turn run_turn does NOT insert <|e|> (id 2) between turns
    hist: list[int] = []
    run_turn(model, tok, hist, "hi", max_seq=cfg.max_seq_len, max_new=4, temp=0.0)
    assert 2 not in hist, "inter-turn <|e|> should not be appended between conversation turns"

    # Verify benchmark & JSON metrics output
    bench = subprocess.run(
        [str(quip_bin), "-m", str(qbin_path), "-b", "5", "-n", "12", "-j"],
        check=True, capture_output=True, text=True,
    )
    jlines = [json.loads(line) for line in bench.stdout.strip().splitlines()]
    assert len(jlines) == 2
    assert jlines[0]["turns"] == 5 and jlines[0]["decode_tps"] > 0
    assert jlines[1]["decode_p50_tps"] >= jlines[1]["decode_min_tps"] > 0


def test_malformed_qbin_rejected_safely(tmp_path):
    """Fuzzed/corrupted .qbin headers and tables must fail cleanly with rc=1, never crash."""
    quip_bin = _ensure_c_binary()
    _, _, _, qbin_path, _ = _make_exported(tmp_path)
    good = bytearray(qbin_path.read_bytes())
    hdr = list(struct.unpack("<16I", good[:64]))

    cases: list[tuple[str, bytes]] = []

    # 1. n_loops=20 (previously smashed 64-element AttnRes stack array)
    b = bytearray(good)
    h = list(hdr)
    h[7] = 20
    b[:64] = struct.pack("<16I", *h)
    cases.append(("n_loops_20", bytes(b)))

    # 2. Wrong mxfp4_blocks count
    b = bytearray(good)
    h = list(hdr)
    h[12] += 1
    b[:64] = struct.pack("<16I", *h)
    cases.append(("bad_blocks", bytes(b)))

    # 3. Truncated file
    cases.append(("truncated", bytes(good[:-10])))

    # 4. Trailing extra byte
    cases.append(("trailing", bytes(good) + b"\x00"))

    # 5. Out-of-bounds vocab_off
    n_blks, n_fp16, blob_sz, n_merges, vocab_sz = hdr[12], hdr[13], hdr[14], hdr[15], hdr[2]
    vocab_off_pos = 68 + n_blks * 16 + n_blks + n_fp16 * 2 + blob_sz
    b = bytearray(good)
    struct.pack_into("<I", b, vocab_off_pos, blob_sz + 999)
    cases.append(("bad_vocab_off", bytes(b)))

    # 6. Out-of-range byte_to_tok
    b2t_pos = vocab_off_pos + vocab_sz * 4 + vocab_sz * 2
    b = bytearray(good)
    struct.pack_into("<h", b, b2t_pos + 65 * 2, vocab_sz + 5)
    cases.append(("bad_byte_to_tok", bytes(b)))

    # 7. Out-of-range BPE merge token id
    if n_merges > 0:
        merges_pos = b2t_pos + 128 * 2
        b = bytearray(good)
        struct.pack_into("<H", b, merges_pos, vocab_sz + 1)
        cases.append(("bad_merge_id", bytes(b)))

    for name, payload in cases:
        bad_path = tmp_path / f"{name}.qbin"
        bad_path.write_bytes(payload)
        proc = subprocess.run(
            [str(quip_bin), "-m", str(bad_path), "-p", "hi"],
            capture_output=True, text=True,
        )
        assert proc.returncode == 1, f"{name}: expected rc=1, got {proc.returncode}"
