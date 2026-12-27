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
    files = {s: (out / f"{s}.txt.tmp").open("w", encoding="ascii", newline="\n")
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


def collect_multi_sarcasm(
    rows: Iterable[dict[str, object]],
    *,
    w1: int = 1,
    w2: int = 4,
    limit: int = 0,
) -> tuple[list[str], list[str]]:
    """Split filtered Multi-Sarcasm docs into unique level-2 and level-1 lists (level 2 wins ties)."""
    best: dict[str, int] = {}
    for doc, level in sources.from_multi_sarcasm_leveled(rows, min_level=1, max_level=2):
        if level == 1 and w1 <= 0:
            continue
        if level == 2 and w2 <= 0:
            continue
        prev = best.get(doc)
        if prev is None or level > prev:
            best[doc] = level
        if limit > 0 and len(best) >= limit:
            break
    l2 = [d for d, lv in best.items() if lv == 2]
    l1 = [d for d, lv in best.items() if lv == 1]
    return l1, l2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--synthetic", type=int, default=200_000)
    ap.add_argument("--soda", type=int, default=800_000, help="0 disables")
    ap.add_argument("--curated", type=Path, nargs="*", default=[])
    ap.add_argument("--curated-repeat", type=int, default=1, help="oversample curated files")
    ap.add_argument("--multi-sarcasm", action="store_true",
                    help="include gated Dalilame/Multi-Sarcasm from Hugging Face (needs HF_TOKEN)")
    ap.add_argument("--multi-sarcasm-file", "--multi-sarcasm-csv", dest="multi_sarcasm_file",
                    type=Path, default=None,
                    help="load Dalilame/Multi-Sarcasm from a local .csv/.json/.jsonl file or directory")
    ap.add_argument("--multi-sarcasm-w1", type=int, default=1,
                    help="train weight for sarcasm_level=1 (mild; 0 disables level 1)")
    ap.add_argument("--multi-sarcasm-w2", type=int, default=4,
                    help="train weight for sarcasm_level=2 (strong; default 4x so level 2 dominates)")
    ap.add_argument("--multi-sarcasm-limit", type=int, default=0,
                    help="optional cap on unique Multi-Sarcasm rows (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if (
        min(args.synthetic, args.soda, args.multi_sarcasm_w1, args.multi_sarcasm_w2,
            args.multi_sarcasm_limit) < 0
        or args.curated_repeat < 1
    ):
        ap.error("counts/weights must be non-negative and --curated-repeat at least 1")

    streams: list[tuple[str, Iterable[str]]] = []
    for path in args.curated:  # first, so they win deduplication
        streams.append((path.name, sources.from_jsonl(path)))

    ms_l1: list[str] = []
    ms_l2: list[str] = []
    if args.multi_sarcasm or args.multi_sarcasm_file is not None:
        raw_rows = sources.multi_sarcasm_rows(data_path=args.multi_sarcasm_file)
        ms_l1, ms_l2 = collect_multi_sarcasm(
            raw_rows, w1=args.multi_sarcasm_w1, w2=args.multi_sarcasm_w2,
            limit=args.multi_sarcasm_limit,
        )
        if ms_l2:
            streams.append(("multi_sarcasm_l2", ms_l2))
        if ms_l1:
            streams.append(("multi_sarcasm_l1", ms_l1))

    if args.synthetic:
        streams.append(("synthetic", conversations(args.synthetic, args.seed)))
    if args.soda:
        streams.append(("soda", islice(sources.from_rows(sources.soda_rows()), args.soda)))

    stats = merge(args.out, streams)
    extra_curated = _append_train_repeats(
        args.out, [d for p in args.curated for d in sources.from_jsonl(p)], args.curated_repeat
    )
    extra_l1 = _append_train_repeats(args.out, ms_l1, args.multi_sarcasm_w1)
    extra_l2 = _append_train_repeats(args.out, ms_l2, args.multi_sarcasm_w2)
    if extra_curated:
        stats["curated_extra_train"] = extra_curated
    if extra_l1:
        stats["multi_sarcasm_l1_extra_train"] = extra_l1
    if extra_l2:
        stats["multi_sarcasm_l2_extra_train"] = extra_l2
    print(stats)


if __name__ == "__main__":
    main()
