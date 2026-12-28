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


def assistant_targets_batch(windows: np.ndarray) -> np.ndarray:
    """Vectorized 2D version of `assistant_targets` over shape (B, T + 1)."""
    inputs = windows[:, :-1]
    seq_len = inputs.shape[1]
    marker = (
        (inputs == _END)
        | (inputs == _USER)
        | (inputs == _ASSISTANT)
        | (inputs == _RESULT)
    )
    pos = np.arange(seq_len, dtype=np.int32)[None, :]
    last = np.maximum.accumulate(np.where(marker, pos, -1), axis=1)
    gathered = np.take_along_axis(inputs, np.maximum(last, 0), axis=1)
    mine = (last >= 0) & (gathered == _ASSISTANT)
    return np.where(mine, windows[:, 1:], IGNORE)


class Batcher:
    def __init__(
        self,
        path: Path,
        seq_len: int,
        batch_size: int,
        seed: int,
        sft: bool,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.data = np.memmap(path, dtype="<u2", mode="r")
        if len(self.data) <= seq_len:
            raise ValueError(f"{path} has {len(self.data)} tokens, need more than {seq_len}")
        self.seq_len, self.batch_size, self.seed, self.sft = seq_len, batch_size, seed, sft
        self.rank, self.world_size = rank, world_size
        self._offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]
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
        seed_key = (self.seed, step) if self.world_size <= 1 else (self.seed, step, self.rank)
        rng = np.random.default_rng(seed_key)
        if self.sft and self.doc_starts is not None and self.doc_ends is not None:
            idxs = rng.integers(0, len(self.doc_starts), self.batch_size)
            windows = np.full((self.batch_size, self.seq_len + 1), _PAD, dtype=np.int64)
            cap = self.seq_len + 1
            for row, idx in enumerate(idxs):
                s = int(self.doc_starts[idx])
                e = int(self.doc_ends[idx]) + 1
                n = min(e - s, cap)
                windows[row, :n] = self.data[s : s + n]
            return windows[:, :-1], assistant_targets_batch(windows)

        starts = rng.integers(0, len(self.data) - self.seq_len, self.batch_size)
        windows = self.data[starts[:, None] + self._offsets].astype(np.int64, copy=False)
        ys = assistant_targets_batch(windows) if self.sft else windows[:, 1:]
        return windows[:, :-1], ys
