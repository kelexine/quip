# Author: kelexine <https://github.com/kelexine>
"""Stateless batches: batch N depends only on (seed, N), so resume is exact.
Pretraining slices packed windows; SFT packs one padded conversation per window
so KDA recurrent state starts clean at zero, matching inference."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from quip.tools import SPECIALS

IGNORE = -100
_PAD, _END, _USER, _ASSISTANT, _RESULT = (
    SPECIALS.index(s) for s in ("<|pad|>", "<|e|>", "<|u|>", "<|a|>", "<|r|>")
)


def assistant_targets(window: np.ndarray) -> np.ndarray:
    """Targets for window[:-1], keeping only what the assistant must produce,
    including the token that ends its turn (<|r|> or <|e|>).
    User text, tool results, and anything after <|e|> are ignored."""
    inputs = window[:-1]
    marker = np.isin(inputs, (_END, _USER, _ASSISTANT, _RESULT))
    last = np.maximum.accumulate(np.where(marker, np.arange(len(inputs)), -1))
    mine = (last >= 0) & (inputs[np.maximum(last, 0)] == _ASSISTANT)
    return np.where(mine, window[1:], IGNORE)


class Batcher:
    def __init__(self, path: Path, seq_len: int, batch_size: int, seed: int, sft: bool):
        self.data = np.memmap(path, dtype="<u2", mode="r")
        if len(self.data) <= seq_len:
            raise ValueError(f"{path} has {len(self.data)} tokens, need more than {seq_len}")
        self.seq_len, self.batch_size, self.seed, self.sft = seq_len, batch_size, seed, sft
        self.doc_starts: np.ndarray | None = None
        self.doc_ends: np.ndarray | None = None
        if sft:
            ends = np.flatnonzero(self.data == _END)
            if len(ends) > 0:
                starts = np.empty_like(ends)
                starts[0] = 0
                starts[1:] = ends[:-1] + 1
                self.doc_starts, self.doc_ends = starts, ends

    def get(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng((self.seed, step))
        xs, ys = [], []
        if self.sft and self.doc_starts is not None and self.doc_ends is not None:
            for idx in rng.integers(0, len(self.doc_starts), self.batch_size):
                s = int(self.doc_starts[idx])
                e = int(self.doc_ends[idx]) + 1
                doc = self.data[s : min(e, s + self.seq_len + 1)]
                window = np.full(self.seq_len + 1, _PAD, dtype=np.int64)
                window[: len(doc)] = doc
                xs.append(window[:-1])
                ys.append(assistant_targets(window))
        else:
            for start in rng.integers(0, len(self.data) - self.seq_len, self.batch_size):
                window = np.asarray(self.data[start : start + self.seq_len + 1], dtype=np.int64)
                xs.append(window[:-1])
                ys.append(assistant_targets(window) if self.sft else window[1:])
        return np.stack(xs), np.stack(ys)
