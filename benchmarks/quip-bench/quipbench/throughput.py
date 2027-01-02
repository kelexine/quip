# Author: kelexine <https://github.com/kelexine>
"""Core-pinned alternating throughput and 3-way BPE/logit/greedy parity across Rust, C11, and Blood."""
from __future__ import annotations

import json
import platform
import shutil
import statistics
import subprocess
from pathlib import Path

from .engines import ENGINE_PATHS, resolve_engine

_PARITY_PROMPTS = (
    "<|u|>yo quip, crunch 47 times 83 for me<|a|>",
    "<|u|>nudge my watch after 14 minutes<|a|>",
    "<|u|>do you ever get existential dread?<|a|>",
)

_INTERESTING_CPU_FLAGS = ("avx2", "fma", "avx512f", "sse4_2", "asimd", "neon")


def _host_cpu_info() -> dict[str, object]:
    """Read CPU model and relevant SIMD flags on Linux, with portable fallback."""
    model = platform.processor() or platform.machine()
    flags: list[str] = []
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name") and ":" in line:
                model = line.split(":", 1)[1].strip()
            elif (line.startswith("flags") or line.startswith("Features")) and ":" in line:
                raw = set(line.split(":", 1)[1].split())
                flags = [f for f in _INTERESTING_CPU_FLAGS if f in raw]
            if model and flags:
                break
    return {"cpu_model": model, "arch": platform.machine(), "cpu_flags": flags}


def _bench_one(
    prefix: list[str],
    binary: Path,
    model: Path,
    turns: int,
    max_new: int,
    loops: int | None = None,
) -> dict[str, float]:
    cmd = [*prefix, str(binary), "-m", str(model), "-b", str(turns), "-n", str(max_new), "-j"]
    if loops is not None:
        cmd.extend(["-L", str(loops)])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    merged: dict[str, float] = {}
    for line in proc.stdout.strip().splitlines():
        if line.strip().startswith("{"):
            for k, v in json.loads(line).items():
                if isinstance(v, (int, float)):
                    merged[k] = float(v)
    return merged


def _dump_parity(
    binary: Path, model: Path, prompt: str, steps: int = 16, loops: int | None = None
) -> dict[str, str]:
    cmd = [str(binary), "-m", str(model), "-P", prompt, "-n", str(steps)]
    if loops is not None:
        cmd.extend(["-L", str(loops)])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    out: dict[str, str] = {}
    for line in proc.stdout.strip().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def run_throughput(
    engines: list[str],
    model: Path,
    rounds: int = 5,
    turns: int = 150,
    max_new: int = 32,
    core: int | None = 0,
    loops: int | None = None,
    json_out: Path | None = None,
) -> int:
    """Run alternating core-pinned throughput rounds and multi-engine `-P` parity checks."""
    resolved: dict[str, Path] = {}
    for spec in engines:
        p = resolve_engine(spec)
        if not p.exists():
            raise FileNotFoundError(f"engine binary not found: {spec} -> {p}")
        resolved[spec] = p

    host = _host_cpu_info()
    prefix = ["taskset", "-c", str(core)] if (core is not None and shutil.which("taskset")) else []
    cli_flags = f"-b {turns} -n {max_new}" + (f" -L {loops}" if loops is not None else "")
    pin_str = f"taskset -c {core}" if prefix else "unpinned"
    samples: dict[str, list[dict[str, float]]] = {name: [] for name in resolved}
    for _ in range(rounds):
        for name, binary in resolved.items():
            samples[name].append(_bench_one(prefix, binary, model, turns, max_new, loops))

    medians: dict[str, dict[str, float]] = {}
    flags_str = ",".join(host["cpu_flags"]) or "none"
    print(f"host: {host['cpu_model']} ({host['arch']}, flags={flags_str})")
    print(f"=== throughput p50 medians ({rounds} pinned rounds | {pin_str} | {cli_flags}) ===")
    print(f"{'engine':10s} {'prefill':>10s} {'decode':>10s} {'p50':>10s} {'p95':>10s} {'ttft_ms':>9s} {'rss_kib':>9s}")
    for name, rows in samples.items():
        keys = sorted({k for r in rows for k in r})
        med = {k: statistics.median(r[k] for r in rows if k in r) for k in keys}
        medians[name] = med
        print(
            f"{name:10s} {med.get('prefill_tps', 0):10.0f} {med.get('decode_tps', 0):10.0f} "
            f"{med.get('decode_p50_tps', 0):10.0f} {med.get('decode_p95_tps', 0):10.0f} "
            f"{med.get('avg_ttft_ms', 0):9.2f} {med.get('peak_rss_kib', 0):9.0f}"
        )

    parity: dict[str, dict[str, object]] = {}
    if len(resolved) >= 2:
        names = list(resolved)
        ref = names[0]
        print(f"\n=== -P parity vs {ref} ===")
        for prompt in _PARITY_PROMPTS:
            dumps = {n: _dump_parity(b, model, prompt, loops=loops) for n, b in resolved.items()}
            ref_logits = [float(x) for x in dumps[ref]["LOGITS"].split()]
            row_rep: dict[str, object] = {}
            for other in names[1:]:
                bpe_eq = dumps[ref]["BPE"] == dumps[other]["BPE"]
                greedy_eq = dumps[ref]["GREEDY"] == dumps[other]["GREEDY"]
                olog = [float(x) for x in dumps[other]["LOGITS"].split()]
                max_diff = max(abs(a - b) for a, b in zip(ref_logits, olog))
                row_rep[other] = {"bpe": bpe_eq, "greedy": greedy_eq, "max_logit_diff": max_diff}
                print(
                    f"  {other:8s} bpe={bpe_eq} greedy={greedy_eq} max_logit_diff={max_diff:.6f}  {prompt!r}"
                )
            parity[prompt] = row_rep

    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "host": host,
            "run": {"rounds": rounds, "turns": turns, "max_new": max_new, "core": core, "loops": loops},
            "medians": medians,
            "parity": parity,
        }
        json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


def available_default_engines() -> list[str]:
    """Return built engine aliases present on disk (e.g. ['rust', 'c', 'blood'])."""
    return [name for name, path in ENGINE_PATHS.items() if path.exists()]
