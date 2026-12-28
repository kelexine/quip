# Vendored from Mingaycat/USTM-1 (Apache-2.0).
# Fixed: use fp32 Newton-Schulz on CPU/pre-Ampere GPUs and check param device for fused AdamW.
"""Moonshot-scaled Muon + AdamW hybrid optimizer (Kimi K2/K3 style)."""
from __future__ import annotations

import math
import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization (bf16 on Ampere+, else fp32 for T4/CPU)."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    use_bf16 = G.is_cuda and torch.cuda.get_device_capability(G.device)[0] >= 8
    X = G.bfloat16() if use_bf16 else G.float()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


def zeropower_via_newtonschulz5_batched(
    G: torch.Tensor, steps: int = 5, use_bf16: bool = False
) -> torch.Tensor:
    """Batched 5-step Newton-Schulz orthogonalization over shape (N, R, C)."""
    assert G.ndim == 3
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if use_bf16 else G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)
    norms = X.flatten(1).norm(dim=1).view(-1, 1, 1)
    X = X / (norms + 1e-7)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(G.dtype)


class Muon(Optimizer):
    """Muon optimizer with Moonshot RMS-matching scale 0.2 * sqrt(max(A, B))."""

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95,
                 weight_decay: float = 0.01, ns_steps: int = 5):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)
        self._bf16_cache: dict[torch.device, bool] = {}

    def _use_bf16(self, device: torch.device) -> bool:
        cached = self._bf16_cache.get(device)
        if cached is None:
            cached = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
            self._bf16_cache[device] = cached
        return cached

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            buckets: dict[tuple[torch.Size, torch.dtype, torch.device], list[torch.Tensor]] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                buckets.setdefault((p.shape, p.dtype, p.device), []).append(p)

            for (shape, _dtype, device), params in buckets.items():
                grads = [p.grad for p in params]
                bufs = []
                for p in params:
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(p.grad)
                    bufs.append(st["buf"])
                torch._foreach_mul_(bufs, beta)
                torch._foreach_add_(bufs, grads)
                g_nes = torch._foreach_add(grads, bufs, alpha=beta)
                u_stack = zeropower_via_newtonschulz5_batched(
                    torch.stack(g_nes, dim=0), steps=ns_steps, use_bf16=self._use_bf16(device)
                )
                updates = list(u_stack.unbind(0))
                scale = 0.2 * math.sqrt(max(shape[0], shape[1]))
                if wd != 0.0:
                    torch._foreach_mul_(params, 1.0 - lr * wd)
                torch._foreach_add_(params, updates, alpha=-lr * scale)
        return loss


class HybridMuonAdamW:
    """Applies Muon to 2D hidden matrices and AdamW to embeddings, norms, biases, and gates."""

    def __init__(
        self,
        model: torch.nn.Module,
        adam_lr: float = 3e-3,
        muon_lr: float = 2e-2,
        weight_decay: float = 0.01,
        use_muon: bool = True,
    ):
        muon_params, adam_decay, adam_nodecay = [], [], []
        on_cuda = any(p.is_cuda for p in model.parameters())

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_hidden_2d = (
                use_muon
                and p.ndim == 2
                and "emb" not in name
                and p.size(0) >= 16
                and p.size(1) >= 16
            )
            if is_hidden_2d:
                muon_params.append(p)
            elif p.ndim >= 2:
                adam_decay.append(p)
            else:
                adam_nodecay.append(p)

        self.optimizers: list[Optimizer] = []
        self.base_lrs: list[float] = []

        adam_groups = []
        if adam_decay:
            adam_groups.append({"params": adam_decay, "weight_decay": weight_decay})
        if adam_nodecay:
            adam_groups.append({"params": adam_nodecay, "weight_decay": 0.0})
        if adam_groups:
            self.optimizers.append(
                torch.optim.AdamW(adam_groups, lr=adam_lr, betas=(0.9, 0.95), eps=1e-8, fused=on_cuda)
            )
            self.base_lrs.append(adam_lr)

        if muon_params:
            self.optimizers.append(
                Muon(muon_params, lr=muon_lr, momentum=0.95, weight_decay=weight_decay)
            )
            self.base_lrs.append(muon_lr)

        self.n_muon_params = sum(p.numel() for p in muon_params)
        self.n_adam_params = sum(p.numel() for p in adam_decay) + sum(p.numel() for p in adam_nodecay)

    def zero_grad(self) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=True)

    def set_lr_mult(self, mult: float) -> None:
        for opt, base_lr in zip(self.optimizers, self.base_lrs):
            for pg in opt.param_groups:
                pg["lr"] = base_lr * mult

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def state_dict(self) -> list[dict]:
        return [opt.state_dict() for opt in self.optimizers]

    def load_state_dict(self, states: list[dict]) -> None:
        for opt, s in zip(self.optimizers, states):
            opt.load_state_dict(s)
