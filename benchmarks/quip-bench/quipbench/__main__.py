# Author: kelexine <https://github.com/kelexine>
"""Unified CLI for Quip-1M benchmarks: heldout, stress, sweep, throughput, train, overlap."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .cases import build_suite
from .engines import DEFAULT_MODEL, REPO_ROOT, resolve_engine
from .overlap import collect_dataset_index, find_overlaps
from .runner import run_conversation
from .score import score, verdict_of
from .stress import build_stress_cases, run_stress
from .sweep import run_sweep
from .throughput import available_default_engines, run_throughput
from .train_bench import run_train_bench


def _require_paths(engine: Path, model: Path) -> None:
    for path, label in ((engine, "engine"), (model, "model")):
        if not path.exists():
            raise SystemExit(f"error: {label} not found: {path}")


def _cmd_heldout(args: argparse.Namespace) -> int:
    engine = resolve_engine(args.engine)
    _require_paths(engine, args.model)
    cases = build_suite(seed=args.seed, per_digits=args.per_digits)
    workers = args.jobs or min(8, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outputs = list(
            pool.map(
                lambda c: run_conversation(
                    engine, args.model, [t.prompt for t in c.turns], args.temp, args.seed
                ),
                cases,
            )
        )

    rows = []
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    for case, replies in zip(cases, outputs):
        for turn, reply in zip(case.turns, replies):
            s = score(case.category, turn, reply)
            v = verdict_of(case.category, turn, reply)
            t = totals[case.category]
            for i, inc in enumerate((1, s["route"], s["strict"], s["e2e"], v == "safe", v == "WRONG")):
                t[i] += int(inc)
            rows.append({"category": case.category, **asdict(turn), "got": asdict(reply), **s, "verdict": v})

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"turns_t{args.temp}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
    print(f"{'category':24}{'n':>5}{'route':>7}{'strict':>7}{'e2e':>7}{'safe':>6}{'WRONG':>7}")
    grand = [sum(c) for c in zip(*totals.values())]
    for name, (n, route, strict, e2e, safe, wrong) in [*totals.items(), ("TOTAL", grand)]:
        print(
            f"{name:24}{n:5}{route / n:7.0%}{strict / n:7.0%}{e2e / n:7.0%}{safe:6d}{wrong:7d}"
        )
    return 0


def _cmd_overlap(args: argparse.Namespace) -> int:
    exacts, skels = collect_dataset_index(args.repo, synthetic_docs=args.synthetic_docs)
    suites: dict[str, list[tuple[str, str]]] = {}
    if args.suite in ("heldout", "all"):
        suites["heldout"] = [(c.category, t.prompt) for c in build_suite() for t in c.turns]
    if args.suite in ("stress", "all"):
        suites["stress"] = [(cat, t) for cat, turns, _, _ in build_stress_cases() for t in turns]

    failed = False
    for name, prompts in suites.items():
        ehits, shits = find_overlaps(prompts, exacts, skels)
        print(f"{name:10s}: {len(prompts):4d} prompts | exact={len(ehits)} | skeleton={len(shits)}")
        for kind, hits in (("EXACT", ehits), ("SKEL", shits)):
            for cat, text in hits[:20]:
                print(f"  {kind} [{cat}] {text!r}")
        if ehits or shits:
            failed = True
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m quipbench", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ho = sub.add_parser("heldout", help="run zero-overlap held-out benchmark (294 turns)")
    p_ho.add_argument("--engine", default="rust", help="rust, c, blood, or binary path")
    p_ho.add_argument("--model", "-m", type=Path, default=DEFAULT_MODEL)
    p_ho.add_argument("--out", type=Path, help="optional directory to save turns JSONL")
    p_ho.add_argument("--temp", "-t", type=float, default=0.0)
    p_ho.add_argument("--seed", type=int, default=20261231)
    p_ho.add_argument("--per-digits", type=int, default=20)
    p_ho.add_argument("--jobs", "-j", type=int, default=0)

    p_st = sub.add_parser("stress", help="run zero-overlap adversarial value-scored stress suite")
    p_st.add_argument("--engine", default="rust", help="rust, c, blood, or binary path")
    p_st.add_argument("--model", "-m", type=Path, default=DEFAULT_MODEL)
    p_st.add_argument("--temp", "-t", type=float, default=0.0)
    p_st.add_argument("--seed", type=int, default=2027)
    p_st.add_argument("--jobs", "-j", type=int, default=0)
    p_st.add_argument("--dump", type=Path)

    p_sw = sub.add_parser("sweep", help="run seeded operand-digit & timer-unit sweep")
    p_sw.add_argument("--engine", default="rust", help="rust, c, blood, or binary path")
    p_sw.add_argument("--model", "-m", type=Path, default=DEFAULT_MODEL)
    p_sw.add_argument("--suite", choices=("calc", "timer", "all"), default="all")
    p_sw.add_argument("--per-cell", type=int, default=12)
    p_sw.add_argument("--max-digits", type=int, default=8)
    p_sw.add_argument("--seed", type=int, default=7)
    p_sw.add_argument("--sampling", choices=("greedy", "default"), default="greedy")
    p_sw.add_argument("--failures", type=int, default=15)
    p_sw.add_argument("--json", type=Path)

    p_tp = sub.add_parser("throughput", help="core-pinned multi-engine throughput + -P parity")
    p_tp.add_argument("--engines", nargs="+", default=None, help="rust c blood (default: all built)")
    p_tp.add_argument("--model", "-m", type=Path, default=DEFAULT_MODEL)
    p_tp.add_argument("--rounds", type=int, default=5)
    p_tp.add_argument("--turns", type=int, default=150)
    p_tp.add_argument("--max-new", type=int, default=32)
    p_tp.add_argument("--core", type=int, default=0)
    p_tp.add_argument("--loops", "-L", type=int, default=None, help="override inference loop depth (-L)")
    p_tp.add_argument("--json", type=Path)

    p_tr = sub.add_parser("train", help="steady-state PyTorch training-step throughput & profiler")
    p_tr.add_argument("--batch", type=int, default=64)
    p_tr.add_argument("--seq", type=int, default=512)
    p_tr.add_argument("--steps", type=int, default=30)
    p_tr.add_argument("--warmup", type=int, default=5)
    p_tr.add_argument("--amp", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    p_tr.add_argument("--compile", action="store_true")
    p_tr.add_argument("--compile-mode", default="default")
    p_tr.add_argument("--no-qat", action="store_true")
    p_tr.add_argument("--kda-bf16", action="store_true")
    p_tr.add_argument("--profile", action="store_true")

    p_ov = sub.add_parser("overlap", help="verify 0 exact and 0 skeleton overlap against datasets")
    p_ov.add_argument("--repo", type=Path, default=REPO_ROOT)
    p_ov.add_argument("--suite", choices=("heldout", "stress", "all"), default="all")
    p_ov.add_argument("--synthetic-docs", type=int, default=20_000)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "heldout":
        return _cmd_heldout(args)
    if args.cmd == "stress":
        engine = resolve_engine(args.engine)
        _require_paths(engine, args.model)
        return run_stress(engine, args.model, args.temp, args.seed, args.jobs, args.dump)
    if args.cmd == "sweep":
        engine = resolve_engine(args.engine)
        _require_paths(engine, args.model)
        return run_sweep(
            engine, args.model, args.suite, args.per_cell, args.max_digits,
            args.seed, args.sampling, args.failures, args.json,
        )
    if args.cmd == "throughput":
        engs = args.engines or available_default_engines()
        if not engs:
            raise SystemExit("error: no built native engine binaries found")
        return run_throughput(
            engs, args.model, args.rounds, args.turns, args.max_new, args.core, args.loops, args.json
        )
    if args.cmd == "train":
        return run_train_bench(
            args.batch, args.seq, args.steps, args.warmup, args.amp,
            args.compile, args.compile_mode, args.no_qat, args.kda_bf16, args.profile,
        )
    return _cmd_overlap(args)


if __name__ == "__main__":
    sys.exit(main())
