# Author: kelexine <https://github.com/kelexine>
"""ASCII byte-level BPE with fixed special ids and one token per digit.
python -m quip.tokenizer --data data"""
from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable
from itertools import chain, islice
from pathlib import Path

import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from quip.config import QuipConfig
from quip.tools import SPECIALS

ALPHABET = ["\u0120" if i == 32 else chr(i) for i in range(32, 127)]
_STRIP_SPECIALS = re.compile(r"<\|[a-z]+\|>")
DEFAULT_MAX_TRAIN_DOCS = 250_000


def train(lines: Iterable[str], vocab_size: int) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r"<\|[a-z]+\|>"), "isolated"),
        pre_tokenizers.Digits(individual_digits=True),  # makes argument copying easier
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tok.decoder = decoders.ByteLevel()
    clean_lines = (_STRIP_SPECIALS.sub(" ", line) for line in lines)
    tok.train_from_iterator(clean_lines, trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=list(SPECIALS),
        initial_alphabet=ALPHABET, show_progress=False))
    for index, name in enumerate(SPECIALS):
        if tok.token_to_id(name) != index:
            raise RuntimeError(f"special token {name} is not id {index}")
    if tok.get_vocab_size() > vocab_size:
        raise RuntimeError("vocabulary exceeds model size")
    return tok


def read_docs(path: Path) -> Iterable[str]:
    with path.open(encoding="ascii", buffering=1 << 20) as handle:
        for line in handle:
            yield line.rstrip("\n")


def _count_lines(path: Path) -> int:
    total = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            total += chunk.count(b"\n")
    return total


def sample_docs(path: Path, max_docs: int) -> Iterable[str]:
    """Deterministically stride-sample up to `max_docs` lines evenly across `path`."""
    if max_docs <= 0:
        yield from read_docs(path)
        return
    total = _count_lines(path)
    if total <= max_docs:
        yield from read_docs(path)
        return
    next_emit = 0.0
    step = total / max_docs
    emitted = 0
    for idx, doc in enumerate(read_docs(path)):
        if idx >= int(next_emit):
            yield doc
            emitted += 1
            if emitted >= max_docs:
                break
            next_emit += step


def encode_file(tok: Tokenizer, src: Path, dst: Path, batch_size: int = 4096) -> int:
    """Flat little-endian uint16 stream for memory mapping during training.
    Encodes in batches so the Rust tokenizer parallelizes across documents."""
    total = 0
    tmp = dst.with_name(dst.name + ".tmp")
    fast = getattr(tok, "encode_batch_fast", None)
    with tmp.open("wb") as out:
        docs = iter(read_docs(src))
        while batch := list(islice(docs, batch_size)):
            encodings = (
                fast(batch, add_special_tokens=False)
                if fast
                else tok.encode_batch(batch, add_special_tokens=False)
            )
            ids = np.fromiter(chain.from_iterable(e.ids for e in encodings), dtype="<u2")
            out.write(ids.tobytes())
            total += len(ids)
    tmp.replace(dst)
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--use", type=Path, help="encode with an existing tokenizer.json")
    ap.add_argument(
        "--max-train-docs",
        type=int,
        default=DEFAULT_MAX_TRAIN_DOCS,
        help="cap BPE training sample via even stride across train.txt (0 = all)",
    )
    args = ap.parse_args()
    if args.use:
        tok = Tokenizer.from_file(str(args.use))
    else:
        tok = train(sample_docs(args.data / "train.txt", args.max_train_docs), QuipConfig().vocab_size)
    tok.save(str(args.data / "tokenizer.json"))
    stats = {s: encode_file(tok, args.data / f"{s}.txt", args.data / f"{s}.bin")
             for s in ("train", "val")}
    stats["vocab"] = tok.get_vocab_size()
    (args.data / "stats.json").write_text(json.dumps(stats))
    print(stats)


if __name__ == "__main__":
    main()
