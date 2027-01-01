# Author: kelexine <https://github.com/kelexine>
"""Drive a Quip native CLI engine (Rust, C11, or Blood), one process per conversation."""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

_LINE = re.compile(r"Quip: (?:\[tool (\w+)\((.*?)\) -> ([^\]]*)\] )?(.*)")
EXPECTED_CLI_REJECTS = (b"too long", b"type something in ascii")


@dataclass(frozen=True)
class Reply:
    tool: str | None
    arg: str
    result: str | None
    text: str


def parse_output(stdout: str) -> list[Reply]:
    """Extract all `Quip:` replies (and optional inline tool traces) from CLI stdout."""
    return [Reply(m[1], m[2] or "", m[3], m[4].strip()) for m in _LINE.finditer(stdout)]


def run_conversation(
    engine: str | Path,
    model: str | Path,
    prompts: list[str],
    temp: float = 0.0,
    seed: int = 0,
    timeout: float = 30.0,
) -> list[Reply]:
    """Run a clean multi-turn conversation via REPL stdin; raises on malformed input/output."""
    if any("\n" in p or not p.strip() or p.startswith("/") for p in prompts):
        raise ValueError("prompts must be single-line, non-empty and not REPL commands")
    cmd = [str(engine), "-m", str(model), "-t", str(temp), "-s", str(seed)]
    proc = subprocess.run(
        cmd,
        input="".join(f"{p}\n" for p in prompts) + "/quit\n",
        text=True,
        capture_output=True,
        timeout=timeout,
        errors="replace",
        check=True,
    )
    replies = parse_output(proc.stdout)
    if len(replies) != len(prompts):
        raise RuntimeError(f"expected {len(prompts)} replies, got {len(replies)}: {proc.stdout!r}")
    return replies


def run_adversarial(
    engine: str | Path,
    model: str | Path,
    turns: list[str],
    temp: float = 0.0,
    seed: int = 0,
    timeout: float = 30.0,
) -> Reply | str:
    """Run adversarial inputs (including blank/non-ASCII/long strings), returning final Reply or CRASH."""
    base = [str(engine), "-m", str(model), "-t", str(temp), "-s", str(seed)]
    try:
        if len(turns) == 1:
            proc = subprocess.run([*base, "-p", turns[0]], capture_output=True, timeout=timeout, check=False)
        else:
            payload = ("\n".join(turns) + "\n/quit\n").encode()
            proc = subprocess.run(base, input=payload, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return "CRASH timeout: >30s"
    if proc.returncode:
        combined = (proc.stdout + proc.stderr).lower()
        if any(msg in combined for msg in EXPECTED_CLI_REJECTS):
            return Reply(None, "", None, "")
        tail = (proc.stderr or proc.stdout)[-80:].decode(errors="replace").strip()
        return f"CRASH {proc.returncode}: {tail}"
    replies = parse_output(proc.stdout.decode(errors="replace"))
    return replies[-1] if replies else Reply(None, "", None, "")
