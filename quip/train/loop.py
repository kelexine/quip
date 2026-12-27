# Author: kelexine <https://github.com/kelexine>
"""Resumable float-then-QAT training with HybridMuonAdamW, bf16/fp16 AMP, and torch.compile."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from quip.config import QuipConfig
from quip.model import HybridMuonAdamW, build_model, set_qat_enabled

from . import checkpoint
from .batching import IGNORE, Batcher


class _AmpModule(torch.nn.Module):
    """Enters autocast *inside* torch.compile so AOTAutograd preserves inner
    autocast(enabled=False) blocks (e.g. KDA WY inverse) during backward."""

    def __init__(self, module: torch.nn.Module, device_type: str, dtype: torch.dtype | None):
        super().__init__()
        self.module = module
        self.device_type = device_type
        self.dtype = dtype

    def forward(self, x: torch.Tensor):
        if self.dtype is None:
            return self.module(x)
        with torch.amp.autocast(device_type=self.device_type, dtype=self.dtype):
            return self.module(x)


@dataclass
class TrainArgs:
    data: Path
    out: Path
    steps: int = 20_000
    batch_size: int = 128
    seq_len: int = 256
    lr: float = 3e-3
    muon_lr: float = 2e-2
    weight_decay: float = 0.01
    warmup: int = 500
    qat_start: int = 2_000
    eval_every: int = 500
    eval_batches: int = 20
    log_every: int = 50
    max_hours: float = 11.0
    seed: int = 42
    sft: bool = False
    use_muon: bool = True
    compile: bool = False
    fp32: bool = False
    init: Path | None = None
    resume_from: Path | None = None

    def validate(self) -> None:
        if min(self.steps, self.batch_size, self.eval_every, self.eval_batches,
               self.log_every) < 1:
            raise ValueError("steps, batch and intervals must be positive")
        if self.seq_len % 32 or not 32 <= self.seq_len <= QuipConfig().max_seq_len:
            raise ValueError("seq_len must be a multiple of 32, at most 256")


def lr_multiplier(step: int, args: TrainArgs) -> float:
    if step < args.warmup:
        return (step + 1) / max(1, args.warmup)
    done = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
    return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * done))


def learning_rate(step: int, args: TrainArgs) -> float:
    return args.lr * lr_multiplier(step, args)


def _loss(model, batch, device) -> torch.Tensor:
    x, y = (torch.from_numpy(a).to(device) for a in batch)
    logits, _ = model(x)
    flat_y = y.flatten()
    if not (flat_y != IGNORE).any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits.float().flatten(0, 1), flat_y, ignore_index=IGNORE)


def train(args: TrainArgs, cfg: QuipConfig | None = None) -> dict:
    args.validate()
    cfg = cfg or QuipConfig()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    # Turing (sm_75, e.g. Kaggle Tesla T4) lacks native BF16 Tensor Cores and causes
    # torch.compile/Inductor to skip bf16 compilation; require Ampere+ (major >= 8) for bf16.
    use_bf16 = (
        cuda
        and not args.fp32
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    use_fp16 = cuda and not args.fp32 and not use_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else None)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    raw_model = build_model(cfg).to(device)
    opt = HybridMuonAdamW(
        raw_model,
        adam_lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
        use_muon=args.use_muon,
    )

    step, best = 0, math.inf
    last = args.out / "last.pt"
    source = last if last.exists() else args.resume_from
    if source:
        state = checkpoint.load(source, vars(cfg))
        if not isinstance(state.get("opt"), list):
            raise ValueError(
                f"{source} uses an incompatible v0.1 optimizer format; start a fresh v0.2 run"
            )
        raw_model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        if state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        step, best = state["step"], state["best"]
        print(f"resumed {source} at step {step}", flush=True)
        sibling = source.with_name("best.pt")
        if source != last and sibling.exists():  # carry the best model into this session
            checkpoint.save(args.out / "best.pt", checkpoint.load(sibling, vars(cfg)))
    elif args.init:
        raw_model.load_state_dict(checkpoint.load(args.init, vars(cfg))["model"])

    amp_label = "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32")
    print(f"device={device} amp={amp_label} compile={bool(args.compile and cuda)} "
          f"muon={opt.n_muon_params:,} adam={opt.n_adam_params:,}", flush=True)
    wrapped = _AmpModule(raw_model, device.type, amp_dtype)
    if args.compile and cuda:
        # MXFP4 QAT invokes mxfp4_quantize_ste on >8 distinct weight shapes; raise the
        # dynamo cache limit so later layers stay compiled instead of falling back to eager.
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        model = torch.compile(wrapped)
    else:
        model = wrapped

    batches = Batcher(args.data / "train.bin", args.seq_len, args.batch_size, args.seed, args.sft)
    val = Batcher(args.data / "val.bin", args.seq_len, args.batch_size, args.seed + 1, args.sft)

    def snapshot() -> dict:
        return {"model": raw_model.state_dict(), "opt": opt.state_dict(), "step": step,
                "scaler": scaler.state_dict(), "best": best, "config": vars(cfg)}

    started = mark = time.monotonic()
    since, bad, val_loss = 0, 0, math.nan
    skipped, consec_skipped, total_skipped = 0, 0, 0
    prev_quantized: bool | None = None
    while step < args.steps and time.monotonic() - started < args.max_hours * 3600:
        quantized = step >= args.qat_start
        if prev_quantized is not None and quantized != prev_quantized:
            set_qat_enabled(raw_model, quantized)
            if args.compile and cuda:
                torch._dynamo.reset()
                model = torch.compile(wrapped)
        elif prev_quantized is None:
            set_qat_enabled(raw_model, quantized)
        prev_quantized = quantized

        model.train()
        opt.set_lr_mult(lr_multiplier(step, args))
        opt.zero_grad()
        loss = _loss(model, batches.get(step), device)
        if torch.isfinite(loss):
            scaler.scale(loss).backward()
            for o in opt.optimizers:
                scaler.unscale_(o)
            total_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            if torch.isfinite(total_norm):
                for o in opt.optimizers:
                    scaler.step(o)
                consec_skipped = 0
            else:
                skipped += 1
                consec_skipped += 1
                total_skipped += 1
            scaler.update()
            bad = 0
            if (use_fp16 and scaler.get_scale() == 0.0) or consec_skipped >= 50:
                raise RuntimeError(
                    f"optimizer step skipped {consec_skipped} times in a row "
                    f"(amp={amp_label}, scale={scaler.get_scale()})"
                )
        else:
            bad += 1
            if bad >= 50:
                raise RuntimeError("loss was not finite for 50 steps in a row")
        step += 1
        since += args.batch_size * args.seq_len
        if step % args.log_every == 0:
            now = time.monotonic()
            extra = f" scale={scaler.get_scale():g} skip={skipped}" if use_fp16 else (
                f" skip={skipped}" if skipped else ""
            )
            print(f"step {step}/{args.steps} loss {loss.item():.3f} "
                  f"{since / max(now - mark, 1e-9):,.0f} tok/s qat={quantized}{extra}", flush=True)
            mark, since, skipped = now, 0, 0
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                val_loss = sum(_loss(model, val.get(i), device).item()
                               for i in range(args.eval_batches)) / args.eval_batches
            print(f"step {step} val {val_loss:.4f} qat={quantized}", flush=True)
            if quantized and val_loss < best:  # only deployable weights can be "best"
                best = val_loss
                checkpoint.save(args.out / "best.pt", snapshot())
            checkpoint.save(last, snapshot())
    checkpoint.save(last, snapshot())
    return {"step": step, "best": best, "val": val_loss, "skipped": total_skipped}
