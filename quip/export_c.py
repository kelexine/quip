# Author: kelexine <https://github.com/kelexine>
"""Export a Quip-1M checkpoint + tokenizer.json into a self-contained .qbin binary
for the native C MXFP4 inference engine.
python -m quip.export_c --ckpt sft/best.pt --tokenizer data/tokenizer.json --out quip-1m.qbin"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

from quip.config import QuipConfig
from quip.model import build_model
from quip.tools import SPECIALS

MAGIC = 0x50495551  # "QUIP" LE
VERSION = 2

_E2M1_VALS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
_E2M1_MIDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


def pack_mxfp4(w: torch.Tensor) -> tuple[bytes, bytes]:
    """Pack float weight tensor into block-32 MXFP4 (lo/hi E2M1 nibbles + signed int8 E8M0 exp)."""
    arr = w.detach().float().cpu().numpy().reshape(-1, 32)
    n_blk = arr.shape[0]
    amax = np.maximum(np.max(np.abs(arr), axis=1), 1e-12)
    exp = np.clip(np.ceil(np.log2(amax / 6.0)), -126, 127).astype(np.int8)
    scale = np.exp2(exp.astype(np.float32))[:, None]
    x = np.clip(arr / scale, -6.0, 6.0)
    sign = (x < 0).astype(np.uint8) << 3
    mag = np.abs(x)
    idx = np.sum(mag[..., None] >= _E2M1_MIDS, axis=-1).astype(np.uint8)
    nib = sign | idx
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
    assert packed.shape == (n_blk, 16)
    return packed.tobytes(), exp.tobytes()


def pack_fp16(t: torch.Tensor) -> bytes:
    return np.ascontiguousarray(t.detach().float().cpu().numpy().astype("<f2")).tobytes()


def _extract_bpe(tokenizer_path: Path, vocab_size: int) -> tuple[bytes, list[int], list[int], list[int], list[tuple[int, int, int]]]:
    data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = dict(data["model"]["vocab"])
    for item in data.get("added_tokens", []):
        vocab[item["content"]] = item["id"]
    id_to_piece = [""] * vocab_size
    for piece, tid in vocab.items():
        if 0 <= tid < vocab_size:
            id_to_piece[tid] = piece

    blob = bytearray()
    offs: list[int] = []
    lens: list[int] = []
    for tid in range(vocab_size):
        raw = id_to_piece[tid].replace("\u0120", " ").encode("utf-8")
        offs.append(len(blob))
        lens.append(len(raw))
        blob.extend(raw)

    byte_to_tok = [-1] * 128
    for b in range(32, 127):
        key = "\u0120" if b == 32 else chr(b)
        if key in vocab and vocab[key] < vocab_size:
            byte_to_tok[b] = vocab[key]

    merges: list[tuple[int, int, int]] = []
    for entry in data["model"].get("merges", []):
        a, b = entry if isinstance(entry, list) else entry.split(" ", 1)
        merged = a + b
        if a in vocab and b in vocab and merged in vocab:
            ia, ib, im = vocab[a], vocab[b], vocab[merged]
            if max(ia, ib, im) < vocab_size:
                merges.append((ia, ib, im))
    return bytes(blob), offs, lens, byte_to_tok, merges


def export_qbin(ckpt: Path, tokenizer_path: Path, out: Path) -> dict[str, int]:
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    cfg = QuipConfig(**state["config"])
    model = build_model(cfg)
    model.load_state_dict(state["model"])
    model.eval()

    kda_mask = 0
    for i in range(cfg.n_unique_layers):
        if cfg.is_kda_layer(i):
            kda_mask |= (1 << i)

    nib_buf = bytearray()
    exp_buf = bytearray()

    def add_mxfp4(tensor: torch.Tensor) -> None:
        nb, eb = pack_mxfp4(tensor)
        nib_buf.extend(nb)
        exp_buf.extend(eb)

    add_mxfp4(model.emb.weight)
    add_mxfp4(model.emb_proj.weight)
    for body in model.layers:
        add_mxfp4(body.attn.wq.weight)
        add_mxfp4(body.attn.wk.weight)
        add_mxfp4(body.attn.wv.weight)
        add_mxfp4(body.attn.wo.weight)
        add_mxfp4(body.ffn.wg.weight)
        add_mxfp4(body.ffn.wu.weight)
        add_mxfp4(body.ffn.wd.weight)

    fp16_buf = bytearray()

    def add_fp16(tensor: torch.Tensor) -> None:
        fp16_buf.extend(pack_fp16(tensor))

    for i, body in enumerate(model.layers):
        if (kda_mask >> i) & 1:
            add_fp16(body.attn.conv_w)
            add_fp16(body.attn.conv_b)
            add_fp16(body.attn.w_abg.weight)
            add_fp16(body.attn.w_abg.bias)
        else:
            add_fp16(body.attn.w_gate.weight)
            add_fp16(body.attn.w_gate.bias)

    for adp in model.passes:
        add_fp16(adp.norm1.weight)
        add_fp16(adp.norm2.weight)
        add_fp16(adp.q_norm.weight)
        add_fp16(adp.k_norm.weight)
        if adp.loop_bias is not None:
            add_fp16(adp.loop_bias)
        add_fp16(adp.attn_res_q)
        add_fp16(adp.mhc_p.reshape(1))
        add_fp16(adp.mhc_in)
        add_fp16(adp.mhc_out)

    add_fp16(model.final_norm.weight)

    add_fp16(model.loop_gate.weight)
    add_fp16(model.loop_gate.bias)
    add_fp16(model.loop_gamma)
    e_scale, e_shift, e_hin, exit_gate, f_scale, f_shift = model.loop_cond.materialize()
    add_fp16(e_scale)
    add_fp16(e_shift)
    add_fp16(e_hin)
    add_fp16(exit_gate)
    add_fp16(f_scale)
    add_fp16(f_shift)

    n_mxfp4_blocks = len(exp_buf)
    n_fp16_params = len(fp16_buf) // 2
    assert n_mxfp4_blocks * 32 + n_fp16_params == cfg.num_exported_parameters()

    blob, offs, lens, byte_to_tok, merges = _extract_bpe(tokenizer_path, cfg.vocab_size)
    header = struct.pack(
        "<16I",
        MAGIC, VERSION,
        cfg.vocab_size, cfg.d_emb, cfg.d_model, cfg.d_ff,
        cfg.n_unique_layers, cfg.n_loops, cfg.n_q_heads, cfg.n_kv_heads,
        cfg.max_seq_len, len(SPECIALS),
        n_mxfp4_blocks, n_fp16_params,
        len(blob), len(merges),
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(header)
        f.write(struct.pack("<I", kda_mask))
        f.write(nib_buf)
        f.write(exp_buf)
        f.write(fp16_buf)
        f.write(blob)
        f.write(struct.pack(f"<{len(offs)}I", *offs))
        f.write(struct.pack(f"<{len(lens)}H", *lens))
        f.write(struct.pack("<128h", *byte_to_tok))
        for a, b, m in merges:
            f.write(struct.pack("<3H", a, b, m))
    tmp.replace(out)
    total_bytes = out.stat().st_size
    return {
        "version": VERSION,
        "bytes": total_bytes,
        "params": cfg.num_exported_parameters(),
        "mxfp4_blocks": n_mxfp4_blocks,
        "fp16_params": n_fp16_params,
        "merges": len(merges),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    info = export_qbin(args.ckpt, args.tokenizer, args.out)
    print(f"Exported {args.out} ({info['bytes']:,} B, {info['bytes']/1024:.2f} KiB): {info}")


if __name__ == "__main__":
    main()
