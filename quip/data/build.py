# Author: kelexine <https://github.com/kelexine>
"""Merge synthetic, SODA and curated data: python -m quip.data.build --out data"""
from __future__ import annotations

import argparse
import hashlib
from collections.abc import Iterable
from itertools import islice
from pathlib import Path

from . import sources
from .generate import conversations, split_of


def merge(out: Path, streams: Iterable[tuple[str, Iterable[str]]]) -> dict[str, int]:
    """Deduplicate and hash-split. Files appear only if every stream succeeds."""
    out.mkdir(parents=True, exist_ok=True)
    seen: set[bytes] = set()
    stats: dict[str, int] = {}
    files = {s: (out / f"{s}.txt.tmp").open("w", encoding="ascii", newline="\n", buffering=1 << 20)
             for s in ("train", "val")}
    try:
        for name, docs in streams:
            stats.setdefault(name, 0)
            for doc in docs:
                key = hashlib.blake2b(doc.encode(), digest_size=12).digest()
                if key in seen:
                    continue
                seen.add(key)
                files[split_of(doc.lower())].write(doc + "\n")
                stats[name] += 1
    finally:
        for handle in files.values():
            handle.close()
    for split in files:
        (out / f"{split}.txt.tmp").replace(out / f"{split}.txt")
    return stats


def _append_train_repeats(out: Path, docs: Iterable[str], weight: int) -> int:
    """Append (weight - 1) extra copies of train-split docs only (never val)."""
    if weight <= 1:
        return 0
    train_docs = [d for d in docs if split_of(d.lower()) == "train"]
    if not train_docs:
        return 0
    with (out / "train.txt").open("a", encoding="ascii", newline="\n") as handle:
        for _ in range(weight - 1):
            handle.writelines(d + "\n" for d in train_docs)
    return len(train_docs) * (weight - 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--synthetic", type=int, default=200_000)
    ap.add_argument("--soda", type=int, default=800_000, help="0 disables")
    ap.add_argument("--curated", type=Path, nargs="*", default=[])
    ap.add_argument("--curated-repeat", type=int, default=1, help="oversample curated files")
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="optional extra JSONL files (e.g. pretrain-only math)")
    ap.add_argument("--extra-repeat", type=int, default=1, help="oversample --extra files on train split only")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if min(args.synthetic, args.soda) < 0 or args.curated_repeat < 1 or args.extra_repeat < 1:
        ap.error("counts/weights must be non-negative and repeat counts at least 1")

    streams: list[tuple[str, Iterable[str]]] = []
    for path in args.curated:  # first, so they win deduplication
        streams.append((path.name, sources.from_jsonl(path)))
    for path in args.extra:
        streams.append((path.name, sources.from_jsonl(path)))

    if args.synthetic:
        streams.append(("synthetic", conversations(args.synthetic, args.seed)))
    if args.soda:
        streams.append(("soda", islice(sources.from_rows(sources.soda_rows()), args.soda)))

    stats = merge(args.out, streams)
    extra_curated = _append_train_repeats(
        args.out, [d for p in args.curated for d in sources.from_jsonl(p)], args.curated_repeat
    )
    if extra_curated:
        stats["curated_extra_train"] = extra_curated
    extra_train = _append_train_repeats(
        args.out, [d for p in args.extra for d in sources.from_jsonl(p)], args.extra_repeat
    )
    if extra_train:
        stats["extra_train_repeats"] = extra_train
    print(stats)


if __name__ == "__main__":
    main()
