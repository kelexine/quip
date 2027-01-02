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
    assert info["params"] == cfg.num_exported_parameters()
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


def test_v2_adaptive_loop_parity(tmp_path):
    """Exported .qbin v2 (Dory2.0 adaptive looping) must match PyTorch across k=1..4,
    agree across C11/Rust/Blood engines, support -K last-loop KV cache, and reject k > K."""
    quip_bin = _ensure_c_binary()
    root = Path(__file__).resolve().parents[1]
    extra_bins = [
        p for p in (root / "rust_engine/target/release/quip", root / "blood_engine/quip")
        if p.exists()
    ]

    cfg = QuipConfig(
        vocab_size=256, d_emb=32, d_model=64, n_unique_layers=6, n_loops=4,
        n_q_heads=4, n_kv_heads=2, d_ff=96, max_seq_len=128,
    )
    docs = list(conversations(400, seed=7))
    tok = tokenizer.train(docs, cfg.vocab_size)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))

    torch.manual_seed(321)
    model = build_model(cfg)
    with torch.no_grad():
        model.loop_gate.weight.normal_(0.0, 0.08)
        model.loop_gate.bias.normal_(0.0, 0.15)
        model.loop_gamma.normal_(0.2, 0.25)
        for head, std in (
            (model.loop_cond.entry_scale, 0.1),
            (model.loop_cond.entry_shift, 0.05),
            (model.loop_cond.entry_hin, 0.15),
            (model.loop_cond.exit_gate, 0.25),
            (model.loop_cond.final_scale, 0.08),
            (model.loop_cond.final_shift, 0.05),
        ):
            head.weight.normal_(0.0, std)
            head.bias.normal_(0.0, std * 0.5)
    model.eval()

    ckpt_path = tmp_path / "model_v2.pt"
    checkpoint.save(ckpt_path, {"model": model.state_dict(), "config": vars(cfg)})
    qbin_path = tmp_path / "model_v2.qbin"
    info = export_qbin(ckpt_path, tok_path, qbin_path)
    assert info["version"] == 2 and info["params"] == cfg.num_exported_parameters()

    set_qat_enabled(model, True)
    prompt = "<|u|>what is 47 times 83?<|a|>"
    pt_ids = tok.encode(prompt).ids

    def run_bin(binary: Path, *extra: str) -> tuple[list[int], np.ndarray, list[int]]:
        res = subprocess.run(
            [str(binary), "-m", str(qbin_path), "-P", prompt, "-n", "8", *extra],
            check=True, capture_output=True, text=True,
        )
        lines = dict(line.split(":", 1) for line in res.stdout.strip().splitlines())
        return (
            [int(x) for x in lines["BPE"].split()],
            np.array([float(x) for x in lines["LOGITS"].split()], dtype=np.float32),
            [int(x) for x in lines["GREEDY"].split()],
        )

    logits_by_k: dict[int, np.ndarray] = {}
    for k in (1, 2, 3, 4):
        c_ids, c_logits, c_greedy = run_bin(quip_bin, "-L", str(k))
        assert c_ids == pt_ids
        pt_logits = _next_logits(model, pt_ids, cfg.max_seq_len, torch.device("cpu"), n_loops=k)
        mean_err = float(np.mean(np.abs(pt_logits[: len(c_logits)].numpy() - c_logits)))
        max_err = float(np.max(np.abs(pt_logits[: len(c_logits)].numpy() - c_logits)))
        assert mean_err < 0.01 and max_err < 0.02, f"k={k}: mean={mean_err} max={max_err}"
        logits_by_k[k] = c_logits

        for other in extra_bins:
            o_ids, o_logits, o_greedy = run_bin(other, "-L", str(k))
            assert o_ids == c_ids and o_greedy == c_greedy, f"{other.name} k={k} greedy mismatch"
            # Allow 1-ULP FMA tie-breaks on INT8 activation quantization boundaries across 24 passes.
            assert float(np.max(np.abs(o_logits - c_logits))) < 1e-3

    # Distinct k values must produce distinct logits once conditioning heads are non-zero
    assert not np.allclose(logits_by_k[1], logits_by_k[4], atol=1e-3)

    # -K at k=1 must be bit-identical to standard KV cache; at k=4 all engines must match each other
    _, c_k1_kv, g_k1_kv = run_bin(quip_bin, "-L", "1", "-K")
    assert np.allclose(c_k1_kv, logits_by_k[1], atol=1e-6)
    _, c_k4_kv, g_k4_kv = run_bin(quip_bin, "-L", "4", "-K")
    assert len(g_k1_kv) >= 1
    for other in extra_bins:
        _, o_k4_kv, og_k4_kv = run_bin(other, "-L", "4", "-K")
        assert og_k4_kv == g_k4_kv, f"{other.name} -L 4 -K greedy mismatch"
        assert float(np.max(np.abs(o_k4_kv - c_k4_kv))) < 1e-3

    # Out-of-range -L 5 (> model.n_loops=4) must fail cleanly
    for binary in [quip_bin, *extra_bins]:
        bad = subprocess.run(
            [str(binary), "-m", str(qbin_path), "-L", "5", "-p", "hi"],
            capture_output=True, text=True,
        )
        assert bad.returncode != 0, f"{binary.name} accepted -L 5 for 4-loop model"

    # Legacy .qbin v1 models (non-adaptive) must reject reduced -L overrides (< model.n_loops)
    v1_path = tmp_path / "legacy_v1.qbin"
    v1_path.write_bytes(_build_small_v1_qbin(n_loops=2))
    for binary in [quip_bin, *extra_bins]:
        bad_v1 = subprocess.run(
            [str(binary), "-m", str(v1_path), "-L", "1", "-p", "hi"],
            capture_output=True, text=True,
        )
        assert bad_v1.returncode != 0, f"{binary.name} accepted -L 1 for legacy v1 2-loop model"


def _build_small_v1_qbin(n_loops: int = 2) -> bytes:
    """Build a tiny valid .qbin v1 binary for CLI guard tests."""
    vocab_size, d_emb, d_model, d_ff = 128, 32, 32, 32
    n_unique, n_q, n_kv, max_seq, kda_mask = 2, 2, 2, 32, 0b01
    d_head, d_kv, n_eff = d_model // n_q, n_kv * (d_model // n_q), n_unique * n_loops
    n_blks = (vocab_size * d_emb) // 32 + (d_model * d_emb) // 32
    n_fp16 = 0
    for i in range(n_unique):
        n_blks += (
            (d_model * d_model) // 32 + 2 * (d_kv * d_model) // 32 + (d_model * d_model) // 32
            + 2 * (d_ff * d_model) // 32 + (d_model * d_ff) // 32
        )
        if (kda_mask >> i) & 1:
            n_fp16 += 5 * d_model + 3 * n_q * (d_model + 1)
        else:
            n_fp16 += n_q * (d_model + 1)
    loop_bias = d_model if n_loops > 1 else 0
    n_fp16 += n_eff * (2 * d_model + 2 * d_head + loop_bias + d_model + 5) + d_model

    blob = bytearray(b"?" * vocab_size)
    voff = list(range(vocab_size))
    vlen = [1] * vocab_size
    b2t = [-1] * 128
    for b in range(32, 127):
        b2t[b] = 7 + (b - 32)
    out = bytearray()
    out += struct.pack(
        "<17I", 0x50495551, 1, vocab_size, d_emb, d_model, d_ff,
        n_unique, n_loops, n_q, n_kv, max_seq, 7, n_blks, n_fp16, len(blob), 0, kda_mask,
    )
    out += bytes(n_blks * 16 + n_blks)
    out += struct.pack(f"<{n_fp16}H", *([0x3C00] * n_fp16))
    out += blob
    out += struct.pack(f"<{vocab_size}I", *voff)
    out += struct.pack(f"<{vocab_size}H", *vlen)
    out += struct.pack("<128h", *b2t)
    return bytes(out)


def _build_oversized_state_qbin(version: int) -> bytes:
    """Build a valid ~250 KiB .qbin (v1 or v2) whose header asks for a ~1 GiB KV cache."""
    vocab_size, d_emb, d_model, d_ff = 128, 32, 128, 128
    n_unique, n_loops, n_q, n_kv, max_seq, kda_mask = 4, 32, 4, 4, 8192, 0
    d_head, d_kv, n_eff = d_model // n_q, n_kv * (d_model // n_q), n_unique * n_loops
    n_blks = (vocab_size * d_emb) // 32 + (d_model * d_emb) // 32
    n_fp16 = 0
    for _ in range(n_unique):
        n_blks += (
            (d_model * d_model) // 32 + 2 * (d_kv * d_model) // 32 + (d_model * d_model) // 32
            + 2 * (d_ff * d_model) // 32 + (d_model * d_ff) // 32
        )
        n_fp16 += n_q * (d_model + 1)
    n_fp16 += n_eff * (2 * d_model + 2 * d_head + d_model + d_model + 1 + 2 + 2) + d_model
    if version == 2:
        n_slots = (n_loops * (n_loops + 1)) // 2
        n_entry = (n_loops * (n_loops - 1)) // 2
        n_fp16 += d_model * d_model + 2 * d_model + 3 * n_entry * d_model + n_slots * d_model + 2 * n_loops * d_model

    blob = bytearray(b"?" * vocab_size)
    voff = list(range(vocab_size))
    vlen = [1] * vocab_size
    b2t = [-1] * 128
    out = bytearray()
    out += struct.pack(
        "<17I", 0x50495551, version, vocab_size, d_emb, d_model, d_ff,
        n_unique, n_loops, n_q, n_kv, max_seq, 7, n_blks, n_fp16, len(blob), 0, kda_mask,
    )
    out += bytes(n_blks * 16 + n_blks)
    out += struct.pack(f"<{n_fp16}H", *([0x3C00] * n_fp16))
    out += blob
    out += struct.pack(f"<{vocab_size}I", *voff)
    out += struct.pack(f"<{vocab_size}H", *vlen)
    out += struct.pack("<128h", *b2t)
    return bytes(out)


def test_oversized_state_qbin_rejected_across_engines(tmp_path):
    """Crafted small v1/v2 .qbin files requesting >256 MiB state must exit cleanly (rc=1) across C11/Rust/Blood."""
    quip_bin = _ensure_c_binary()
    root = Path(__file__).resolve().parents[1]
    bins = [
        quip_bin,
        *[p for p in (root / "rust_engine/target/release/quip", root / "blood_engine/quip") if p.exists()],
    ]
    for version in (1, 2):
        bad_path = tmp_path / f"oversized_v{version}.qbin"
        bad_path.write_bytes(_build_oversized_state_qbin(version))
        for binary in bins:
            proc = subprocess.run(
                [str(binary), "-m", str(bad_path), "-p", "hi"],
                capture_output=True, text=True,
            )
            assert proc.returncode == 1, f"{binary} v{version}: expected rc=1, got {proc.returncode}"
