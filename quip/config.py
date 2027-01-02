# Author: kelexine <https://github.com/kelexine>
"""Quip-1M sizes. Parameter count mirrors USTM-1's model.py (KDA hybrid, mHC, AttnRes)."""
from __future__ import annotations

from dataclasses import dataclass

BLOCK = 32  # MXFP4 block size


@dataclass(frozen=True)
class QuipConfig:
    vocab_size: int = 1536
    d_emb: int = 64
    d_model: int = 128
    n_unique_layers: int = 6
    n_loops: int = 4
    n_q_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 256
    max_seq_len: int = 512

    def __post_init__(self) -> None:
        if min(vars(self).values()) < 1:
            raise ValueError("all sizes must be positive")
        if any(v % BLOCK for v in (self.d_emb, self.d_model, self.d_ff)):
            raise ValueError(f"d_emb, d_model and d_ff must be multiples of {BLOCK}")
        if self.d_model % self.n_q_heads or self.n_q_heads % self.n_kv_heads:
            raise ValueError("incompatible head counts")

    def is_kda_layer(self, idx: int) -> bool:
        n = self.n_unique_layers
        if n % 4 == 0:
            return (idx + 1) % 4 != 0
        if n % 3 == 0:
            return (idx + 1) % 3 != 0
        return idx != n - 1

    def num_exported_parameters(self) -> int:
        """Exact parameter count packed into a self-contained .qbin v2 binary."""
        d, n_q, n = self.d_model, self.n_q_heads, self.n_unique_layers
        d_head = d // n_q
        n_gqa = sum(not self.is_kda_layer(i) for i in range(n))
        attn = 2 * d * d + 2 * d * self.n_kv_heads * d_head  # wq, wo, wk, wv
        shared = n * (attn + 3 * d * self.d_ff)
        kda = (n - n_gqa) * (5 * d + 3 * n_q * (d + 1))  # conv + decay/step/gate
        gqa = n_gqa * n_q * (d + 1)
        per_pass = 2 * d + 2 * d_head + d + 5  # norms, AttnRes query, mHC
        if self.n_loops > 1:
            per_pass += d  # loop bias
        n_slots = self.n_loops * (self.n_loops + 1) // 2
        n_entry = self.n_loops * (self.n_loops - 1) // 2
        adaptive = d * d + 2 * d + (3 * n_entry + n_slots + 2 * self.n_loops) * d
        return (self.vocab_size * self.d_emb + self.d_emb * d + shared + kda + gqa
                + n * self.n_loops * per_pass + d + adaptive)

    def num_parameters(self) -> int:
        """Exact PyTorch training parameter count (LoopConditioner MLP folds into per-(i, k) tables on export)."""
        d = self.d_model
        n_slots = self.n_loops * (self.n_loops + 1) // 2
        n_entry = self.n_loops * (self.n_loops - 1) // 2
        table_params = (3 * n_entry + n_slots + 2 * self.n_loops) * d
        d_cond, cond_in = 32, 16
        n_heads = 6 if self.n_loops > 1 else 3
        cond_params = (cond_in * d_cond + d_cond) + (d_cond * d_cond + d_cond) + n_heads * (d_cond * d + d)
        return self.num_exported_parameters() - table_params + cond_params
