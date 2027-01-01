# Author: kelexine <https://github.com/kelexine>
"""External corpora.
- SODA (allenai/soda): CC BY 4.0 — credit allenai/soda if you publish the model."""
from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from .clean import format_dialogue


def _resolve_hf_token(token: str | None = None) -> str | None:
    raw = token if token is not None else (
        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    if isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned:
            return cleaned
    return None


def soda_rows(token: str | None = None) -> Iterable[Mapping[str, object]]:
    from datasets import load_dataset  # heavy import, only needed for real builds

    kwargs: dict[str, object] = {
        "split": "train",
        "streaming": True,
        "columns": ["dialogue"],
    }
    hf_token = _resolve_hf_token(token)
    if hf_token is not None:
        kwargs["token"] = hf_token
    return load_dataset("allenai/soda", **kwargs)


def from_rows(rows: Iterable[Mapping[str, object]], batch_size: int = 4096) -> Iterator[str]:
    batch_iter = getattr(rows, "iter", None)
    if callable(batch_iter):
        for batch in batch_iter(batch_size=batch_size):
            for dialogue in batch.get("dialogue", ()):
                doc = format_dialogue(dialogue)
                if doc:
                    yield doc
        return
    for row in rows:
        doc = format_dialogue(row.get("dialogue"))
        if doc:
            yield doc


def from_jsonl(path: Path) -> Iterator[str]:
    """Hand or LLM written examples: one {"turns": [user, bot, ...]} per line.
    Assistant turns may be plain strings or {"call": "calc 1+2", "result": "3", "reply": "..."}."""
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                turns = json.loads(line)["turns"]
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{number}: invalid example") from exc
            doc = format_dialogue(turns, allow_tools=True)
            if doc is None:
                raise ValueError(f"{path}:{number}: rejected by filters")
            yield doc
