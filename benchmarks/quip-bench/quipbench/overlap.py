# Author: kelexine <https://github.com/kelexine>
"""Dataset contamination checker: verifies 0 exact and 0 numeric-skeleton overlap against repo datasets."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from .engines import REPO_ROOT

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_WS_RE = re.compile(r"\s+")
_PROMPT_RE = re.compile(r"<\|u\|>(.*?)<\|a\|>")


def norm_exact(text: str) -> str:
    """Normalize prompt text for case/punctuation-insensitive exact matching."""
    return _WS_RE.sub(" ", text.lower().strip(" .?!"))


def norm_skeleton(text: str) -> str:
    """Replace numeric literals with `<N>` while keeping operators and words for template overlap checks."""
    return _WS_RE.sub(" ", _NUM_RE.sub("<N>", text.lower()).strip(" .?!"))


def collect_dataset_index(repo: Path = REPO_ROOT, synthetic_docs: int = 20_000) -> tuple[set[str], set[str]]:
    """Build exact and numeric-skeleton prompt sets from curated JSONL, templates, and synthetic docs."""
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from quip.data import banter, generate, persona

    exacts: set[str] = set()
    skels: set[str] = set()

    def register(text: str) -> None:
        exacts.add(norm_exact(text))
        skels.add(norm_skeleton(text))

    curated_dir = repo / "curated"
    if curated_dir.exists():
        for curated_path in sorted(curated_dir.glob("*.jsonl")):
            with curated_path.open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    for turn in json.loads(line)["turns"]:
                        if isinstance(turn, str):
                            register(turn)

    if synthetic_docs > 0:
        for doc in generate.conversations(synthetic_docs, seed=42):
            for prompt in _PROMPT_RE.findall(doc):
                register(prompt)

    for asks, _ in banter.INTENTS.values():
        for ask in asks:
            register(ask)
    for attr in dir(banter):
        val = getattr(banter, attr)
        if isinstance(val, tuple) and val and all(isinstance(x, str) for x in val):
            for x in val:
                register(re.sub(r"\{[^}]+\}", "99", x))
    for pool in (*persona.REQUESTS.values(), *persona.CALC_PREFIX.values(), *persona.CALC_FOLLOWUP.values()):
        for x in pool:
            register(re.sub(r"\{[^}]+\}", "99", x))

    return exacts, skels


def find_overlaps(
    prompts: list[tuple[str, str]],
    exacts: set[str],
    skels: set[str],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return `(exact_hits, skeleton_hits)` for a list of `(category, prompt)` pairs."""
    exact_hits: list[tuple[str, str]] = []
    skel_hits: list[tuple[str, str]] = []
    for cat, prompt in prompts:
        if norm_exact(prompt) in exacts:
            exact_hits.append((cat, prompt))
        elif norm_skeleton(prompt) in skels:
            skel_hits.append((cat, prompt))
    return exact_hits, skel_hits
