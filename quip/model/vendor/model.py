# Vendored from Mingaycat/USTM-1 (Apache-2.0). Changed: quant import path, %3 GQA cadence, fp32 mHC/residual stream, per-forward QAT weight caching, fused QK/QKV/GU projections, parallel KDA chunk recurrence with block-16 WY inverse & fp16 intra-chunk matmuls, autocast-dtype post-norm activations, stack-free AttnRes.
"""
CalcSeek-K3-150k: Modular 150k-parameter conversational LLM architecture
combining DeepSeek-V4 & Kimi K3 innovations scaled for calculator deployment:
  - Factorized tied embeddings (V=768, d_emb=32 -> d_model=64)
  - MXFP4 (E2M1+E8M0) W4A8 QAT linear layers (+ optional FWHT rotation)
  - Gated GQA with QK-Norm & RoPE (or NoPE)
  - Kimi K3 Gated DeltaNet / KDA linear recurrent attention (chunked parallel)
  - SwiGLU (DeepSeek-V4 clamped) or calculator-friendly ReLU^2
  - DeepSeek-V4 mHC (2-stream doubly-stochastic hyper-connections)
  - Kimi K3 AttnRes (attention-weighted depth residuals)
  - Optional layer looping (e.g., 4 unique layers x 2 loops = 8 effective layers)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
import torch
import torch.nn as nn
import torch.nn.functional as F

from .quant import MXFP4Linear, act_int8_ste, mxfp4_quantize_ste


@dataclass
class CalcSeekConfig:
    name: str = "calcseek_150k"
    vocab_size: int = 768
    d_emb: int = 32
    d_model: int = 64
    n_unique_layers: int = 4
    n_loops: int = 4
    n_q_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 96
    ffn_type: str = "swiglu"          # "swiglu" | "relu2"
    attn_pattern: str = "gqa"         # "gqa" | "kda_hybrid" (3 KDA : 1 GQA)
    use_rope: bool = True
    use_attn_gate: bool = True        # Kimi K3 per-head sigmoid output gate
    use_attn_res: bool = True         # Kimi K3 Attention Residuals across depth
    use_mhc: bool = True              # DeepSeek-V4 2-stream Manifold-Constrained Hyper-Connections
    use_qk_conv: bool = False         # Optional 4-tap causal depthwise conv on Q/K (KDA/Primer style)
    use_hadamard: bool = False        # Optional FWHT outlier rotation before MXFP4
    emb_mxfp4: bool = True            # Quantize embedding table to MXFP4 too
    swiglu_clamp: float = 6.0         # DeepSeek-V4 SwiGLU clamping for FP4 stability
    max_seq_len: int = 256
    kda_chunk_size: int = 32
    kda_bf16_state: bool = False
    # v2 Engram N-Gram Conditional Memory & Backbone Refinements (all default False for 100% v1 compat!)
    use_engram: bool = False
    engram_params: int = 524288
    engram_d_ng: int = 16
    engram_orders: tuple[int, ...] = (2, 3)
    engram_num_hashes: int = 2
    engram_quant: str = "mxfp4_b16"   # "mxfp4_b16" | "mxfp4_b32" | "int8" | "fp8_e4m3" | "none"
    engram_hash_mode: str = "raw"     # "raw" | "canon" | "hybrid"
    engram_inject: str = "layer1"     # "input" | "layer1" | "dual" | "output"
    engram_dropout: float = 0.10
    use_v_res: bool = False           # Qwen3.5 / modded-nanogpt Layer-0 Value Residual (+8 params!)
    emb_int8: bool = False            # Optional INT8 emb.weight instead of MXFP4

    @property
    def n_effective_layers(self) -> int:
        return self.n_unique_layers * self.n_loops

    def to_dict(self) -> dict:
        d = asdict(self)
        d["n_effective_layers"] = self.n_effective_layers
        return d


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def precompute_rope(d_head: int, max_seq_len: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    T = x.shape[2]
    c = cos[:T].to(x.dtype)[None, None, :, :]
    s = sin[:T].to(x.dtype)[None, None, :, :]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class GatedGQA(nn.Module):
    """Lean GQA with QK-Norm, RoPE, and optional Kimi-K3 per-head output gate."""

    def __init__(self, cfg: CalcSeekConfig):
        super().__init__()
        self.n_q = cfg.n_q_heads
        self.n_kv = cfg.n_kv_heads
        self.d_head = cfg.d_model // cfg.n_q_heads
        self.use_rope = cfg.use_rope
        self.use_gate = cfg.use_attn_gate
        self.use_qk_conv = cfg.use_qk_conv

        if self.use_qk_conv:
            self.conv_w = nn.Parameter(torch.randn(4, cfg.d_model) * 0.1)
            self.conv_b = nn.Parameter(torch.zeros(cfg.d_model))
            with torch.no_grad():
                self.conv_w[0].fill_(1.0)

        self.wq = MXFP4Linear(cfg.d_model, self.n_q * self.d_head, use_hadamard=cfg.use_hadamard)
        self.wk = MXFP4Linear(cfg.d_model, self.n_kv * self.d_head, use_hadamard=cfg.use_hadamard)
        self.wv = MXFP4Linear(cfg.d_model, self.n_kv * self.d_head, use_hadamard=cfg.use_hadamard)
        self.wo = MXFP4Linear(cfg.d_model, cfg.d_model, use_hadamard=cfg.use_hadamard)
        if self.use_gate:
            # Tiny per-head scalar gate: 64 -> n_q (only 256 params!)
            self.w_gate = nn.Linear(cfg.d_model, self.n_q, bias=True)
            nn.init.zeros_(self.w_gate.weight)
            nn.init.constant_(self.w_gate.bias, 1.0)  # start near open (~0.73)

    def quant_weights(self) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        wq_w, wk_w, wv_w, wo_w = (
            self.wq.quant_weight(), self.wk.quant_weight(),
            self.wv.quant_weight(), self.wo.quant_weight(),
        )
        if self.use_qk_conv:
            return torch.cat((wq_w, wk_w), dim=0), wv_w, wo_w
        return torch.cat((wq_w, wk_w, wv_w), dim=0), None, wo_w

    def forward(
        self,
        h: torch.Tensor,
        q_norm: RMSNorm,
        k_norm: RMSNorm,
        rope_cos: torch.Tensor | None,
        rope_sin: torch.Tensor | None,
        v_first: torch.Tensor | None = None,
        v_lambda: torch.Tensor | None = None,
        q_weights: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C = h.shape
        w_fused, w_v, w_o = self.quant_weights() if q_weights is None else q_weights
        d_q = self.n_q * self.d_head
        d_kv = self.n_kv * self.d_head
        if self.use_qk_conv:
            hp = F.pad(h, (0, 0, 3, 0))
            h_qk = F.silu(
                hp[:, 3:] * self.conv_w[0]
                + hp[:, 2:-1] * self.conv_w[1]
                + hp[:, 1:-2] * self.conv_w[2]
                + hp[:, :-3] * self.conv_w[3]
                + self.conv_b
            )
            q_lin, k_lin = F.linear(self.wq.quant_input(h_qk), w_fused).split((d_q, d_kv), dim=-1)
            assert w_v is not None
            v_lin = self.wv.forward_with_weight(h, w_v)
        else:
            q_lin, k_lin, v_lin = F.linear(self.wq.quant_input(h), w_fused).split(
                (d_q, d_kv, d_kv), dim=-1
            )
        q = q_norm(q_lin.view(B, T, self.n_q, self.d_head)).transpose(1, 2)
        k = k_norm(k_lin.view(B, T, self.n_kv, self.d_head)).transpose(1, 2)
        v_raw = v_lin.view(B, T, self.n_kv, self.d_head)
        if v_first is not None and v_lambda is not None:
            lam = torch.sigmoid(v_lambda)
            v_use = (1.0 - lam) * v_raw + lam * v_first
        else:
            v_use = v_raw
        v = v_use.transpose(1, 2)
        if self.use_rope and rope_cos is not None:
            q = apply_rope(q, rope_cos, rope_sin)
            k = apply_rope(k, rope_cos, rope_sin)
        if self.n_kv != self.n_q:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.use_gate:
            g = torch.sigmoid(self.w_gate(h)).transpose(1, 2).unsqueeze(-1)  # (B, H, T, 1)
            y = y * g
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.wo.forward_with_weight(y, w_o), v_raw


class _UnitLowerTriInv(torch.autograd.Function):
    """Exact (I + M)^{-1} for strictly lower-triangular M (C=16 or C=32).

    Uses block-2x2 16x16 inversion in forward (4.57x fewer FLOPs at C=32) and the exact
    analytical derivative dM = -(A^T @ dA) @ A^T in backward (2 matmuls instead of 16,
    saving only A instead of all intermediate powers).
    """

    @staticmethod
    def forward(ctx, M: torch.Tensor, eye_blk: torch.Tensor) -> torch.Tensor:
        C = M.shape[-1]
        if C == 32:
            m_diag = torch.stack((M[..., :16, :16], M[..., 16:, 16:]), dim=-3)
            m2 = m_diag @ m_diag
            m4 = m2 @ m2
            m8 = m4 @ m4
            a_diag = (eye_blk - m_diag) @ (eye_blk + m2) @ (eye_blk + m4) @ (eye_blk + m8)
            A11, A22 = a_diag.unbind(dim=-3)
            A21 = -(A22 @ M[..., 16:, :16]) @ A11
            zeros16 = torch.zeros_like(A11)
            A = torch.cat(
                (torch.cat((A11, zeros16), dim=-1), torch.cat((A21, A22), dim=-1)),
                dim=-2,
            )
        elif C == 16:
            m2 = M @ M
            m4 = m2 @ m2
            m8 = m4 @ m4
            A = (eye_blk - M) @ (eye_blk + m2) @ (eye_blk + m4) @ (eye_blk + m8)
        else:
            raise ValueError(f"Unsupported kda_chunk_size: {C}")
        ctx.save_for_backward(A)
        return A

    @staticmethod
    def backward(ctx, grad_A: torch.Tensor) -> tuple[torch.Tensor, None]:
        (A,) = ctx.saved_tensors
        AT = A.transpose(-1, -2)
        return -(AT @ grad_A) @ AT, None


class KimiDeltaAttention(nn.Module):
    """
    Kimi K3-inspired Gated DeltaNet / KDA linear recurrent attention.
    Fixed calculator state size: (n_heads, d_head, d_head) = 4 x 16 x 16 = 1,024 elements (~2 KB)!
    Uses short causal depthwise conv1d + chunked delta-rule state update for fast ROCm training.
    """

    def __init__(self, cfg: CalcSeekConfig):
        super().__init__()
        self.n_q = cfg.n_q_heads
        self.n_kv = cfg.n_kv_heads
        self.d_head = cfg.d_model // cfg.n_q_heads
        self.chunk_size = cfg.kda_chunk_size
        self.kda_bf16_state = cfg.kda_bf16_state
        self.use_gate = cfg.use_attn_gate

        self.wq = MXFP4Linear(cfg.d_model, self.n_q * self.d_head, use_hadamard=cfg.use_hadamard)
        self.wk = MXFP4Linear(cfg.d_model, self.n_kv * self.d_head, use_hadamard=cfg.use_hadamard)
        self.wv = MXFP4Linear(cfg.d_model, self.n_kv * self.d_head, use_hadamard=cfg.use_hadamard)
        self.wo = MXFP4Linear(cfg.d_model, cfg.d_model, use_hadamard=cfg.use_hadamard)

        # Short causal depthwise conv1d (k=4) implemented via shift-multiply (zero MIOpen fallback, fuses cleanly!)
        self.conv_w = nn.Parameter(torch.randn(4, cfg.d_model) * 0.1)
        self.conv_b = nn.Parameter(torch.zeros(cfg.d_model))
        with torch.no_grad():
            self.conv_w[0].fill_(1.0)  # start near identity on current token
        # Per-head decay (alpha in (0,1)), delta-rule step size (beta in (0,1)), and output gate
        self.w_abg = nn.Linear(cfg.d_model, self.n_q * 3, bias=True)
        nn.init.zeros_(self.w_abg.weight)
        with torch.no_grad():
            # alpha bias -> ~0.92 decay; beta bias -> ~0.25 write rate; gate bias -> ~0.73
            self.w_abg.bias[0 : self.n_q].fill_(2.4)
            self.w_abg.bias[self.n_q : 2 * self.n_q].fill_(-1.1)
            self.w_abg.bias[2 * self.n_q : 3 * self.n_q].fill_(1.0)
        idx_c = torch.arange(self.chunk_size)
        self.register_buffer("tril_mask", idx_c[:, None] >= idx_c[None, :], persistent=False)
        self.register_buffer("strict_tril", idx_c[:, None] > idx_c[None, :], persistent=False)
        self.register_buffer("chunk_eye", torch.eye(self.chunk_size, dtype=torch.float32), persistent=False)
        self.register_buffer("half_eye", torch.eye(max(1, self.chunk_size // 2), dtype=torch.float32), persistent=False)
        self.register_buffer("head_eye", torch.eye(self.d_head, dtype=torch.float32), persistent=False)

    def quant_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w_qk = torch.cat((self.wq.quant_weight(), self.wk.quant_weight()), dim=0)
        return w_qk, self.wv.quant_weight(), self.wo.quant_weight()

    def forward(
        self,
        h: torch.Tensor,
        q_norm: RMSNorm,
        k_norm: RMSNorm,
        rope_cos: torch.Tensor | None,
        rope_sin: torch.Tensor | None,
        v_first: torch.Tensor | None = None,
        v_lambda: torch.Tensor | None = None,
        q_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C = h.shape
        w_qk, w_v, w_o = self.quant_weights() if q_weights is None else q_weights
        # Short causal depthwise conv (k=4) on h before Q/K projection
        hp = F.pad(h, (0, 0, 3, 0))
        h_conv = F.silu(
            hp[:, 3:] * self.conv_w[0]
            + hp[:, 2:-1] * self.conv_w[1]
            + hp[:, 1:-2] * self.conv_w[2]
            + hp[:, :-3] * self.conv_w[3]
            + self.conv_b
        )
        d_q = self.n_q * self.d_head
        d_kv = self.n_kv * self.d_head
        q_lin, k_lin = F.linear(self.wq.quant_input(h_conv), w_qk).split((d_q, d_kv), dim=-1)
        q = q_lin.view(B, T, self.n_q, self.d_head)
        k = k_lin.view(B, T, self.n_kv, self.d_head)
        v_raw = self.wv.forward_with_weight(h, w_v).view(B, T, self.n_kv, self.d_head)
        if v_first is not None and v_lambda is not None:
            lam = torch.sigmoid(v_lambda)
            v = (1.0 - lam) * v_raw + lam * v_first
        else:
            v = v_raw

        abg = self.w_abg(h).view(B, T, self.n_q, 3)

        # Exact Chunked Parallel Gated DeltaNet (WY representation, chunk_size=16 or 32)
        # Keep log-decay, WY inverse, and inter-chunk state recurrence in fp32 (or bf16 if requested),
        # while allowing bounded intra-chunk matmuls to use fp16 Tensor Cores on Turing/Volta GPUs.
        C_chk = self.chunk_size
        assert T % C_chk == 0, f"seq_len {T} must be divisible by kda_chunk_size {C_chk}"
        n_chunks = T // C_chk
        use_fp16_mm = (
            not self.kda_bf16_state
            and h.is_cuda
            and torch.is_autocast_enabled(h.device.type)
            and torch.get_autocast_dtype(h.device.type) == torch.float16
        )
        dt = torch.bfloat16 if self.kda_bf16_state else torch.float32
        mm_dt = torch.float16 if use_fp16_mm else dt
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            q_n = F.normalize(q_norm(q.float()), dim=-1, eps=1e-6)
            k_n = F.normalize(k_norm(k.float()), dim=-1, eps=1e-6)
            v_f = v.float()
            if self.n_kv != self.n_q:
                rep = self.n_q // self.n_kv
                k_n = k_n.repeat_interleave(rep, dim=2)
                v_f = v_f.repeat_interleave(rep, dim=2)

            abg_f = abg.float()
            alpha = torch.sigmoid(abg_f[..., 0])          # (B, T, H) decay
            beta = torch.sigmoid(abg_f[..., 1])           # (B, T, H) delta step
            gate = torch.sigmoid(abg_f[..., 2])           # (B, T, H) output gate

            # Cumulative log-decay always in fp32 for exact decay accuracy
            log_a = torch.log(alpha.clamp(min=1e-4)).transpose(1, 2).reshape(B, self.n_q, n_chunks, C_chk)
            g = torch.cumsum(log_a, dim=-1)  # (B, H, n_chunks, C)
            g_diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
            exp_g = torch.exp(g_diff)
            zeros_g = torch.zeros_like(exp_g)
            L_causal = torch.where(self.tril_mask, exp_g, zeros_g).to(mm_dt)
            L_strict = torch.where(self.strict_tril, exp_g, zeros_g).to(dt)

            q_c = q_n.to(mm_dt).transpose(1, 2).reshape(B, self.n_q, n_chunks, C_chk, self.d_head)
            k_c = k_n.to(mm_dt).transpose(1, 2).reshape(B, self.n_q, n_chunks, C_chk, self.d_head)
            v_c = v_f.to(mm_dt).transpose(1, 2).reshape(B, self.n_q, n_chunks, C_chk, self.d_head)
            b_c = beta.to(dt).transpose(1, 2).reshape(B, self.n_q, n_chunks, C_chk)

            # Exact inverse of (I + M) for strictly lower-triangular M via analytical autograd:
            # block-16x16 forward (4.57x fewer FLOPs) + 2-matmul backward saving only A.
            kk = torch.matmul(k_c, k_c.transpose(-1, -2)).to(dt)  # (B, H, n_chunks, C, C)
            M = (b_c.unsqueeze(-1) * L_strict) * kk
            eye_blk_buf = self.half_eye if C_chk == 32 else self.chunk_eye
            eye_blk = eye_blk_buf if dt == torch.float32 else eye_blk_buf.to(dt)
            A = _UnitLowerTriInv.apply(M, eye_blk)

            gamma = torch.exp(g).to(mm_dt)                               # (B, H, n_chunks, C) in (0, 1]
            b_mm = b_c.to(mm_dt)
            # Fuse W and U matmuls (shared A) and precompute per-chunk state transitions in parallel.
            wu_rhs = torch.cat((k_c * (b_mm * gamma).unsqueeze(-1), v_c * b_mm.unsqueeze(-1)), dim=-1)
            WU = torch.matmul(A.to(mm_dt), wu_rhs)                       # (B, H, n_chunks, C, 2*D)
            W, U = WU.chunk(2, dim=-1)                                   # (B, H, n_chunks, C, D)
            qk_intra = torch.matmul(q_c, k_c.transpose(-1, -2)) * L_causal  # (B, H, n_chunks, C, C)
            g_end = g[..., -1:]                                          # (B, H, n_chunks, 1)
            decay_to_end = torch.exp((g_end - g).clamp(max=0.0)).to(mm_dt)  # (B, H, n_chunks, C)
            k_end_scaled = k_c * decay_to_end.unsqueeze(-1)
            chunk_decay = torch.exp(g_end).to(dt).unsqueeze(-1)          # (B, H, n_chunks, 1, 1)
            q_gamma = q_c * gamma.unsqueeze(-1)

            # S_{c+1} = (chunk_decay_c * I - K_end_c^T @ W_c) @ S_c + K_end_c^T @ U_c (always in dt)
            kw, ku = torch.matmul(k_end_scaled.transpose(-1, -2), WU).to(dt).chunk(2, dim=-1)
            head_eye = self.head_eye if dt == torch.float32 else self.head_eye.to(dt)
            P = chunk_decay * head_eye - kw                              # (B, H, n_chunks, D, D)
            states = [torch.zeros(B, self.n_q, self.d_head, self.d_head, device=h.device, dtype=dt)]
            if n_chunks > 1:
                S = ku[:, :, 0]
                states.append(S)
                for ci in range(1, n_chunks - 1):
                    S = torch.matmul(P[:, :, ci], S) + ku[:, :, ci]
                    states.append(S)
            S_all = torch.stack(states, dim=2).to(mm_dt)                 # (B, H, n_chunks, D, D)
            v_new = U - torch.matmul(W, S_all)                           # (B, H, n_chunks, C, D)
            o_all = torch.matmul(q_gamma, S_all) + torch.matmul(qk_intra, v_new)
            y = o_all.reshape(B, self.n_q, T, self.d_head).transpose(1, 2)  # (B, T, H, D)
            if self.use_gate:
                y = y * gate.to(mm_dt).unsqueeze(-1)
            y = y.to(h.dtype).reshape(B, T, C)
        return self.wo.forward_with_weight(y, w_o), v_raw


class TinyFFN(nn.Module):
    def __init__(self, cfg: CalcSeekConfig):
        super().__init__()
        self.ffn_type = cfg.ffn_type
        self.clamp = cfg.swiglu_clamp
        if self.ffn_type == "swiglu":
            self.wg = MXFP4Linear(cfg.d_model, cfg.d_ff, use_hadamard=cfg.use_hadamard)
            self.wu = MXFP4Linear(cfg.d_model, cfg.d_ff, use_hadamard=cfg.use_hadamard)
            self.wd = MXFP4Linear(cfg.d_ff, cfg.d_model, use_hadamard=cfg.use_hadamard)
        elif self.ffn_type == "relu2":
            self.wu = MXFP4Linear(cfg.d_model, cfg.d_ff, use_hadamard=cfg.use_hadamard)
            self.wd = MXFP4Linear(cfg.d_ff, cfg.d_model, use_hadamard=cfg.use_hadamard)
        else:
            raise ValueError(f"Unknown ffn_type: {self.ffn_type}")

    def quant_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.ffn_type == "swiglu":
            return torch.cat((self.wg.quant_weight(), self.wu.quant_weight()), dim=0), self.wd.quant_weight()
        return self.wu.quant_weight(), self.wd.quant_weight()

    def forward(
        self,
        x: torch.Tensor,
        q_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        w_in, w_d = self.quant_weights() if q_weights is None else q_weights
        if self.ffn_type == "swiglu":
            g_lin, u_lin = F.linear(self.wg.quant_input(x), w_in).chunk(2, dim=-1)
            g = F.silu(g_lin.clamp(-self.clamp, self.clamp))
            u = u_lin.clamp(-self.clamp, self.clamp)
            return self.wd.forward_with_weight(g * u, w_d)
        else:
            u = F.relu(self.wu.forward_with_weight(x, w_in)).clamp(max=self.clamp)
            return self.wd.forward_with_weight(u * u, w_d)


class SharedLayerBody(nn.Module):
    """Heavy MXFP4 weights shared across loops (attention + FFN)."""

    def __init__(self, cfg: CalcSeekConfig, is_kda: bool):
        super().__init__()
        self.attn = KimiDeltaAttention(cfg) if is_kda else GatedGQA(cfg)
        self.ffn = TinyFFN(cfg)


class PassAdapter(nn.Module):
    """
    Lightweight per-effective-layer parameters (norms, QK-Norm, mHC 2-stream mixing,
    AttnRes query, and loop bias) so looped passes specialize cleanly at tiny param cost.
    """

    def __init__(self, cfg: CalcSeekConfig, pass_idx: int):
        super().__init__()
        d_head = cfg.d_model // cfg.n_q_heads
        self.norm1 = RMSNorm(cfg.d_model)
        self.norm2 = RMSNorm(cfg.d_model)
        self.q_norm = RMSNorm(d_head)
        self.k_norm = RMSNorm(d_head)
        self.use_mhc = cfg.use_mhc
        self.use_attn_res = cfg.use_attn_res

        if cfg.n_loops > 1:
            self.loop_bias = nn.Parameter(torch.zeros(cfg.d_model))
        else:
            self.register_parameter("loop_bias", None)

        if self.use_attn_res:
            self.attn_res_q = nn.Parameter(torch.zeros(cfg.d_model))
        if self.use_mhc:
            # 2-stream doubly-stochastic mixing:
            # M = [[p, 1-p], [1-p, p]] with p = sigmoid(logit_p) (exact Birkhoff polytope for n=2!)
            # Plus read weights w_in (softmax over 2 streams) & write weights w_out (sigmoid over 2 streams).
            self.mhc_p = nn.Parameter(torch.tensor(2.2))              # starts ~0.90 identity
            self.mhc_in = nn.Parameter(torch.tensor([1.0, 0.0]))      # read blend
            self.mhc_out = nn.Parameter(torch.tensor([0.5, 0.5]))     # write scale
        if cfg.use_v_res and pass_idx > 0:
            self.v_lambda = nn.Parameter(torch.tensor(-2.0))          # starts near 0.12 blend
        else:
            self.register_parameter("v_lambda", None)


LOOP_COND_FREQS = (1.0, 2.0, 4.0, 8.0)
LOOP_COND_DIM = 32


class LoopConditioner(nn.Module):
    """Dory2.0 §2.3 shared loop-conditioning MLP c_i = MLP([phi(tau_i), phi(kappa)])
    with zero-initialized linear projection heads. All outputs fold into exact per-(i, k)
    lookup tables at .qbin v2 export time so inference pays zero extra FLOPs or bytes."""

    def __init__(self, d_model: int, n_loops: int, d_cond: int = LOOP_COND_DIM):
        super().__init__()
        self.d_model = d_model
        self.n_loops = n_loops
        self.d_cond = d_cond
        cond_in = 4 * len(LOOP_COND_FREQS)
        self.mlp = nn.Sequential(
            nn.Linear(cond_in, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
            nn.SiLU(),
        )
        self.exit_gate = nn.Linear(d_cond, d_model)
        self.final_scale = nn.Linear(d_cond, d_model)
        self.final_shift = nn.Linear(d_cond, d_model)
        if n_loops > 1:
            self.entry_scale: nn.Linear | None = nn.Linear(d_cond, d_model)
            self.entry_shift: nn.Linear | None = nn.Linear(d_cond, d_model)
            self.entry_hin: nn.Linear | None = nn.Linear(d_cond, d_model)
        else:
            self.entry_scale = None
            self.entry_shift = None
            self.entry_hin = None
        for head in (
            self.exit_gate, self.final_scale, self.final_shift,
            self.entry_scale, self.entry_shift, self.entry_hin,
        ):
            if head is not None:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

        rows: list[list[float]] = []
        for k in range(1, n_loops + 1):
            kap = k / n_loops
            for i in range(1, k + 1):
                tau = i / k
                row: list[float] = []
                for val in (tau, kap):
                    for freq in LOOP_COND_FREQS:
                        row.append(math.sin(math.pi * freq * val))
                    for freq in LOOP_COND_FREQS:
                        row.append(math.cos(math.pi * freq * val))
                rows.append(row)
        self.register_buffer("cond_feats", torch.tensor(rows, dtype=torch.float32), persistent=False)

    def _encode_slice(self, start: int, end: int) -> torch.Tensor:
        x = self.cond_feats[start:end].float()
        x = F.silu(F.linear(x, self.mlp[0].weight.float(), self.mlp[0].bias.float()))
        return F.silu(F.linear(x, self.mlp[2].weight.float(), self.mlp[2].bias.float()))

    def for_depth(
        self, k: int
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        start = k * (k - 1) // 2
        c = self._encode_slice(start, start + k)  # (k, d_cond)
        exit_g = F.linear(c, self.exit_gate.weight.float(), self.exit_gate.bias.float())
        c_final = c[-1]
        f_scale = F.linear(c_final, self.final_scale.weight.float(), self.final_scale.bias.float())
        f_shift = F.linear(c_final, self.final_shift.weight.float(), self.final_shift.bias.float())
        if k > 1 and self.entry_scale is not None:
            c_ent = c[1:]
            e_scale = F.linear(c_ent, self.entry_scale.weight.float(), self.entry_scale.bias.float())
            e_shift = F.linear(c_ent, self.entry_shift.weight.float(), self.entry_shift.bias.float())
            e_hin = F.linear(c_ent, self.entry_hin.weight.float(), self.entry_hin.bias.float())
            return e_scale, e_shift, e_hin, exit_g, f_scale, f_shift
        return None, None, None, exit_g, f_scale, f_shift

    @torch.no_grad()
    def materialize(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precompute exact per-(i, k) tables matching the .qbin v2 inference layout."""
        n_slots = self.n_loops * (self.n_loops + 1) // 2
        c_all = self._encode_slice(0, n_slots)
        exit_gate = F.linear(c_all, self.exit_gate.weight.float(), self.exit_gate.bias.float())
        final_idx = [k * (k + 1) // 2 - 1 for k in range(1, self.n_loops + 1)]
        c_final = c_all[final_idx]
        final_scale = F.linear(c_final, self.final_scale.weight.float(), self.final_scale.bias.float())
        final_shift = F.linear(c_final, self.final_shift.weight.float(), self.final_shift.bias.float())
        entry_idx = [
            k * (k - 1) // 2 + i
            for k in range(2, self.n_loops + 1)
            for i in range(1, k)
        ]
        if entry_idx and self.entry_scale is not None:
            c_ent = c_all[entry_idx]
            entry_scale = F.linear(c_ent, self.entry_scale.weight.float(), self.entry_scale.bias.float())
            entry_shift = F.linear(c_ent, self.entry_shift.weight.float(), self.entry_shift.bias.float())
            entry_hin = F.linear(c_ent, self.entry_hin.weight.float(), self.entry_hin.bias.float())
        else:
            empty = torch.empty((0, self.d_model), dtype=torch.float32, device=c_all.device)
            entry_scale = entry_shift = entry_hin = empty
        return entry_scale, entry_shift, entry_hin, exit_gate, final_scale, final_shift


class CalcSeekModel(nn.Module):
    def __init__(self, cfg: CalcSeekConfig, canon_lut: list[int] | None = None):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_emb)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        self.emb_proj = MXFP4Linear(cfg.d_emb, cfg.d_model, use_hadamard=cfg.use_hadamard)
        self.emb_qat_enabled: bool = cfg.emb_mxfp4

        if cfg.use_engram:
            # v1 does not include src/engram.py; import it only when v2 is enabled.
            from src.engram import EngramMemory

            self.engram = EngramMemory(
                vocab_size=cfg.vocab_size,
                d_model=cfg.d_model,
                total_params=cfg.engram_params,
                d_ng=cfg.engram_d_ng,
                orders=cfg.engram_orders,
                num_hashes=cfg.engram_num_hashes,
                quant_mode=cfg.engram_quant,
                hash_mode=cfg.engram_hash_mode,
                inject_mode=cfg.engram_inject,
                engram_dropout=cfg.engram_dropout,
                canon_lut=canon_lut,
            )
        else:
            self.engram = None

        # Decide which unique layers are KDA vs GQA
        layers = []
        for i in range(cfg.n_unique_layers):
            if cfg.attn_pattern == "kda_hybrid":
                # Kimi K3 hybrid: every 4th layer (mult of 4), every 3rd (mult of 3), else last block is Gated GQA
                if cfg.n_unique_layers % 4 == 0:
                    is_kda = ((i + 1) % 4 != 0)
                elif cfg.n_unique_layers % 3 == 0:
                    is_kda = ((i + 1) % 3 != 0)
                else:
                    is_kda = (i != cfg.n_unique_layers - 1)
            else:
                is_kda = False
            layers.append(SharedLayerBody(cfg, is_kda=is_kda))
        self.layers = nn.ModuleList(layers)

        self.passes = nn.ModuleList(
            [PassAdapter(cfg, p) for p in range(cfg.n_effective_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model)

        # Dory2.0 adaptive-delta update (W_beta, b_beta, gamma) + shared (tau_i, kappa) conditioning.
        # All heads are zero-initialized so every k in 1..K starts as an exact 1-loop identity.
        self.loop_gate = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        nn.init.zeros_(self.loop_gate.weight)
        nn.init.zeros_(self.loop_gate.bias)
        self.loop_gamma = nn.Parameter(torch.zeros(cfg.d_model))
        self.loop_cond = LoopConditioner(cfg.d_model, cfg.n_loops)

        if cfg.use_rope:
            cos, sin = precompute_rope(cfg.d_model // cfg.n_q_heads, cfg.max_seq_len)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.register_buffer("rope_cos", None, persistent=False)
            self.register_buffer("rope_sin", None, persistent=False)

    def _quant_emb(self) -> torch.Tensor:
        if not self.emb_qat_enabled:
            return self.emb.weight
        if self.cfg.emb_int8:
            from src.engram import quant_engram_int8_row_ste
            return quant_engram_int8_row_ste(self.emb.weight)
        if self.cfg.emb_mxfp4:
            return mxfp4_quantize_ste(self.emb.weight)
        return self.emb.weight

    def _embed(
        self,
        idx: torch.Tensor,
        w_emb: torch.Tensor | None = None,
        w_emb_proj: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w = self._quant_emb() if w_emb is None else w_emb
        e = F.embedding(idx, w)
        return self.emb_proj(e) if w_emb_proj is None else self.emb_proj.forward_with_weight(e, w_emb_proj)

    def _lm_head(
        self,
        x: torch.Tensor,
        w_emb: torch.Tensor | None = None,
        w_emb_proj: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Tied factorized head: x (B,T,d_model) -> d_emb -> vocab
        if self.emb_proj.qat_enabled:
            x = act_int8_ste(x)
            if w_emb_proj is not None and not self.emb_proj.use_hadamard:
                w_proj = w_emb_proj
            else:
                w_proj = mxfp4_quantize_ste(self.emb_proj.weight)
        else:
            w_proj = self.emb_proj.weight
        h_emb = F.linear(x, w_proj.t())
        # the tied head reuses the embedding table; QAT of it is deterministic, so quantize once
        w_emb = self._quant_emb() if w_emb is None else w_emb
        if self.emb_proj.qat_enabled:
            h_emb = act_int8_ste(h_emb)
        return F.linear(h_emb, w_emb)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        n_loops_override: int | None = None,
        use_loop_cond: bool = True,
    ):
        n_loops_run = self.cfg.n_loops if n_loops_override is None else n_loops_override
        if not 1 <= n_loops_run <= self.cfg.n_loops:
            raise ValueError(f"n_loops_override must be in 1..{self.cfg.n_loops}, got {n_loops_run}")

        w_emb = self._quant_emb()  # shared by the embedding lookup and the tied LM head
        w_emb_proj = self.emb_proj.quant_weight()
        x = self._embed(idx, w_emb, w_emb_proj)
        # Quantize each unique shared layer body once per forward instead of once per loop.
        layer_weights = [(body.attn.quant_weights(), body.ffn.quant_weights()) for body in self.layers]
        e_early = None
        e_late = None
        if self.engram is not None:
            if self.cfg.engram_hash_mode == "dual_canon_raw":
                e_early = self.engram.lookup(idx, hash_mode_override="canon")
                e_late = self.engram.lookup(idx, hash_mode_override="raw")
            else:
                e_early = self.engram.lookup(idx)
                e_late = e_early
        if e_early is not None and self.cfg.engram_inject == "input":
            x = self.engram.inject_early(x, e_early)

        # mHC maintains 2 parallel residual streams (s0, s1) initialized from x.
        # Keep residual streams and scalar mHC/AttnRes mixing in fp32 so fp16 autocast
        # cannot overflow s0 + s1 or 0-D scalar mhc_p/mhc_out backward reductions, while
        # post-RMSNorm inputs to attn/ffn/head use the active autocast dtype to halve DRAM traffic.
        act_dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type)
            else x.dtype
        )
        x_f = x.float()
        s0 = x_f
        s1 = x_f
        # AttnRes stores a compact list of past depth checkpoints (initial + each layer output)
        history = [x_f]
        inv_sqrt_d = 1.0 / math.sqrt(self.cfg.d_model)
        v_first = None

        if use_loop_cond:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                e_scale, e_shift, e_hin, exit_g, f_scale, f_shift = self.loop_cond.for_depth(n_loops_run)
        else:
            e_scale = e_shift = e_hin = exit_g = f_scale = f_shift = None

        pass_idx = 0
        for loop_idx in range(n_loops_run):
            s0_prev, s1_prev = s0, s1
            s_prev = 0.5 * (s0_prev + s1_prev) if self.cfg.use_mhc else s0_prev
            s_tilde = s_prev + x_f
            if loop_idx == 0:
                s0 = s0_prev + x_f
                s1 = s1_prev + x_f
            else:
                s_norm = s_tilde * torch.rsqrt(s_tilde.pow(2).mean(-1, keepdim=True) + 1e-6)
                if e_scale is not None:
                    z_i = (
                        (1.0 + e_scale[loop_idx - 1]) * s_norm
                        + e_shift[loop_idx - 1]
                        + e_hin[loop_idx - 1] * x_f
                    )
                else:
                    z_i = s_norm
                s0, s1 = z_i, z_i

            for body, (attn_w, ffn_w) in zip(self.layers, layer_weights):
                adp = self.passes[pass_idx]
                cur_pass = pass_idx
                pass_idx += 1

                if adp.use_mhc:
                    # Exact 2x2 doubly-stochastic mixing (Birkhoff manifold)
                    p = torch.sigmoid(adp.mhc_p.float())
                    ns0 = p * s0 + (1.0 - p) * s1
                    ns1 = (1.0 - p) * s0 + p * s1
                    s0, s1 = ns0, ns1
                    win = torch.softmax(adp.mhc_in.float(), dim=0)
                    h_stream = win[0] * s0 + win[1] * s1
                else:
                    h_stream = s0

                if adp.use_attn_res:
                    # Stack-free Kimi K3 AttnRes: disable autocast so torch.matmul on the
                    # unnormalized fp32 residual history cannot downcast and overflow fp16.
                    with torch.amp.autocast(device_type=x.device.type, enabled=False):
                        q_res = adp.attn_res_q.float() * inv_sqrt_d
                        scores = torch.stack([torch.matmul(h_k, q_res) for h_k in history], dim=0)
                        weights = torch.softmax(scores, dim=0)
                        attn_res_acc = weights[0].unsqueeze(-1) * history[0]
                        for k_idx in range(1, len(history)):
                            attn_res_acc = attn_res_acc + weights[k_idx].unsqueeze(-1) * history[k_idx]
                        h_in = 0.5 * h_stream + 0.5 * attn_res_acc
                else:
                    h_in = h_stream

                if adp.loop_bias is not None:
                    h_in = h_in + adp.loop_bias.float()

                # DeepSeek-V4 Layer-1 context-gated Engram injection (right after Layer 0!)
                if e_early is not None and cur_pass == 1 and self.cfg.engram_inject in ("layer1", "dual"):
                    h_in = self.engram.inject_early(h_in, e_early)

                # Sub-block 1: Attention
                attn_out, v_raw = body.attn(
                    adp.norm1(h_in).to(act_dtype), adp.q_norm, adp.k_norm, self.rope_cos, self.rope_sin,
                    v_first=(v_first if self.cfg.use_v_res else None),
                    v_lambda=adp.v_lambda,
                    q_weights=attn_w,
                )
                if cur_pass == 0 and self.cfg.use_v_res:
                    v_first = v_raw
                attn_f = attn_out.float()
                h_mid = h_in + attn_f
                # Sub-block 2: FFN
                ffn_out = body.ffn(adp.norm2(h_mid).to(act_dtype), q_weights=ffn_w)
                delta = attn_f + ffn_out.float()

                if adp.use_mhc:
                    wout = torch.sigmoid(adp.mhc_out.float()) * 2.0  # centered around ~1.0
                    s0 = s0 + wout[0] * delta
                    s1 = s1 + wout[1] * delta
                    layer_out = 0.5 * (s0 + s1)
                else:
                    s0 = s0 + delta
                    layer_out = s0

                if adp.use_attn_res:
                    history.append(layer_out)

            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                beta_i = (
                    torch.sigmoid(
                        F.linear(s_tilde, self.loop_gate.weight.float(), self.loop_gate.bias.float())
                    )
                    * F.softplus(self.loop_gamma.float())
                )
                pi_i = 1.0 if loop_idx == 0 else 0.0
                gate_mult = pi_i + exit_g[loop_idx] if exit_g is not None else pi_i
                step_i = gate_mult * beta_i
                s0 = s0_prev + step_i * (s0 - s0_prev)
                if self.cfg.use_mhc:
                    s1 = s1_prev + step_i * (s1 - s1_prev)
                if self.cfg.use_attn_res:
                    history[-1] = 0.5 * (s0 + s1) if self.cfg.use_mhc else s0

        out = 0.5 * (s0 + s1) if self.cfg.use_mhc else s0
        if e_late is not None and self.cfg.engram_inject in ("output", "dual"):
            out = self.engram.inject_late(out, e_late)
        h_final = self.final_norm(out).float()
        if f_scale is not None:
            h_final = (1.0 + f_scale) * h_final + f_shift
        logits = self._lm_head(h_final.to(act_dtype), w_emb, w_emb_proj)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


def make_preset(preset: str) -> CalcSeekConfig:
    """Standard ~150k parameter ablation presets (all dims multiples of 32/16)."""
    if preset == "A1_dense5_swiglu":
        return CalcSeekConfig(
            name=preset, n_unique_layers=5, n_loops=1, n_q_heads=4, n_kv_heads=2,
            d_ff=64, ffn_type="swiglu", attn_pattern="gqa",
        )
    if preset == "A2_dense5_relu2":
        # Exact same param count as A1 (2*64*96 == 3*64*64 == 12,288/layer)!
        return CalcSeekConfig(
            name=preset, n_unique_layers=5, n_loops=1, n_q_heads=4, n_kv_heads=2,
            d_ff=96, ffn_type="relu2", attn_pattern="gqa",
        )
    if preset == "A3_loop4x2_swiglu":
        return CalcSeekConfig(
            name=preset, n_unique_layers=4, n_loops=2, n_q_heads=4, n_kv_heads=2,
            d_ff=96, ffn_type="swiglu", attn_pattern="gqa",
        )
    if preset == "A4_kimi_kda_hybrid":
        # Kimi K3 3:1 KDA + Gated GQA, looped x2 = 6 KDA + 2 GQA, NoPE!
        return CalcSeekConfig(
            name=preset, n_unique_layers=4, n_loops=2, n_q_heads=4, n_kv_heads=2,
            d_ff=96, ffn_type="swiglu", attn_pattern="kda_hybrid", use_rope=False,
        )
    if preset == "A3_loop4x2_relu2":
        return CalcSeekConfig(
            name=preset, n_unique_layers=4, n_loops=2, n_q_heads=4, n_kv_heads=2,
            d_ff=128, ffn_type="relu2", attn_pattern="gqa",
        )
    if preset == "A3_loop4x3_swiglu":
        return CalcSeekConfig(
            name=preset, n_unique_layers=4, n_loops=3, n_q_heads=4, n_kv_heads=2,
            d_ff=96, ffn_type="swiglu", attn_pattern="gqa",
        )
    raise ValueError(f"Unknown preset: {preset}")
