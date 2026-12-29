# Author: kelexine <https://github.com/kelexine>
"""Resumable float-then-QAT training with HybridMuonAdamW, bf16/fp16 AMP, and torch.compile."""
from __future__ import annotations

import math
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from quip.config import QuipConfig
from quip.model import HybridMuonAdamW, build_model, set_qat_enabled

from . import checkpoint
from .batching import IGNORE, Batcher

FP16_MAX_SCALE = 65536.0


def _clamp_scaler_state(scaler_state: dict, max_scale: float = FP16_MAX_SCALE) -> dict:
    """Cap a checkpoint's saved GradScaler scale before load_state_dict (before lazy _scale init)."""
    scale = scaler_state.get("scale")
    if isinstance(scale, (int, float)) and scale > max_scale:
        return {**scaler_state, "scale": float(max_scale)}
    return scaler_state


def _step_fp16(
    raw_model: torch.nn.Module,
    opt: HybridMuonAdamW,
    scaler: torch.amp.GradScaler,
    loss: torch.Tensor,
    max_scale: float = FP16_MAX_SCALE,
) -> bool:
    """Scale, backward, unscale, clip, and step all optimizers only if the global grad norm is
    finite — preventing clip_grad_norm_ from poisoning a clean optimizer when another overflows."""
    scaler.scale(loss).backward()
    for o in opt.optimizers:
        scaler.unscale_(o)
    total_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
    stepped = bool(torch.isfinite(total_norm).item())
    if stepped:
        for o in opt.optimizers:
            scaler.step(o)
    scaler.update()
    if scaler.is_enabled() and scaler.get_scale() > max_scale:
        scaler.update(max_scale)
    return stepped


class _Prefetcher:
    """Overlaps CPU batch construction and pinned-memory staging with GPU execution."""

    def __init__(self, batcher: Batcher, start_step: int, end_step: int, pin: bool) -> None:
        self.batcher = batcher
        self.end_step = end_step
        self.pin = pin
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._next_step = start_step
        self._future: Future[tuple[torch.Tensor, torch.Tensor]] | None = (
            self._submit(start_step) if start_step < end_step else None
        )

    def _load(self, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        x_np, y_np = self.batcher.get(step)
        x, y = torch.from_numpy(x_np), torch.from_numpy(y_np)
        return (x.pin_memory(), y.pin_memory()) if self.pin else (x, y)

    def _submit(self, step: int) -> Future[tuple[torch.Tensor, torch.Tensor]]:
        return self._pool.submit(self._load, step)

    def get(self, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        fut = self._future if (self._future is not None and self._next_step == step) else self._submit(step)
        self._next_step = step + 1
        self._future = self._submit(step + 1) if (step + 1) < self.end_step else None
        return fut.result()

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def _init_runtime() -> tuple[torch.device, int, int, int, bool]:
    """Initialize single-device or torchrun DDP runtime; returns (device, rank, local_rank, world, ddp)."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1 and torch.cuda.is_available():
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return torch.device(f"cuda:{local_rank}"), rank, local_rank, world, True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device, 0, 0, 1, False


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
    x, y = batch
    if not isinstance(x, torch.Tensor):
        x, y = torch.from_numpy(x), torch.from_numpy(y)
    nb = device.type == "cuda"
    x = x.to(device, non_blocking=nb)
    y = y.to(device, non_blocking=nb)
    logits, _ = model(x)
    flat_y = y.flatten()
    valid = (flat_y != IGNORE).sum().clamp_min(1)
    return F.cross_entropy(
        logits.float().flatten(0, 1), flat_y, ignore_index=IGNORE, reduction="sum"
    ) / valid


def _eval_val_loss(model, val: Batcher, eval_batches: int, device: torch.device,
                   ddp: bool, world: int) -> float:
    model.eval()
    with torch.no_grad():
        total = sum(_loss(model, val.get(i), device).item() for i in range(eval_batches))
    if ddp:
        t = torch.tensor(total, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return float(t.item()) / (eval_batches * world)
    return total / eval_batches


def train(args: TrainArgs, cfg: QuipConfig | None = None) -> dict:
    args.validate()
    cfg = cfg or QuipConfig()
    device, rank, local_rank, world, ddp = _init_runtime()
    is_main = rank == 0
    cuda = device.type == "cuda"
    torch.manual_seed(args.seed + rank)
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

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
            scaler.load_state_dict(_clamp_scaler_state(state["scaler"]))
        step, best = state["step"], state["best"]
        if is_main:
            print(f"resumed {source} at step {step}", flush=True)
            sibling = source.with_name("best.pt")
            if source != last and sibling.exists():  # carry the best model into this session
                checkpoint.save(args.out / "best.pt", checkpoint.load(sibling, vars(cfg)))
    elif args.init:
        raw_model.load_state_dict(checkpoint.load(args.init, vars(cfg))["model"])

    local_batch = max(1, args.batch_size // world)
    amp_label = "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32")
    if is_main:
        print(
            f"device={device} world={world} amp={amp_label} compile={bool(args.compile and cuda)} "
            f"batch={local_batch * world} ({local_batch}/gpu) "
            f"muon={opt.n_muon_params:,} adam={opt.n_adam_params:,}",
            flush=True,
        )

    wrapped = _AmpModule(raw_model, device.type, amp_dtype)
    base_mod: torch.nn.Module = DDP(wrapped, device_ids=[local_rank]) if ddp else wrapped
    if args.compile and cuda:
        # MXFP4 QAT invokes mxfp4_quantize_ste on >8 distinct weight shapes; raise the
        # dynamo cache limit so later layers stay compiled instead of falling back to eager.
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        model: torch.nn.Module = torch.compile(base_mod)
    else:
        model = base_mod

    batches = Batcher(
        args.data / "train.bin", args.seq_len, local_batch, args.seed, args.sft, rank, world
    )
    val = Batcher(
        args.data / "val.bin", args.seq_len, local_batch, args.seed + 1, args.sft, rank, world
    )
    prefetch = _Prefetcher(batches, step, args.steps, pin=cuda)

    def snapshot() -> dict:
        return {"model": raw_model.state_dict(), "opt": opt.state_dict(), "step": step,
                "scaler": scaler.state_dict(), "best": best, "config": vars(cfg)}

    started = mark = time.monotonic()
    since, val_loss, last_saved_step = 0, math.nan, -1
    skipped, consec_skipped, total_skipped = 0, 0, 0
    prev_quantized: bool | None = None
    try:
        while step < args.steps:
            over_time = (time.monotonic() - started) >= args.max_hours * 3600
            if ddp:
                flag = torch.tensor(int(over_time), device=device)
                dist.broadcast(flag, src=0)
                over_time = bool(flag.item())
            if over_time:
                break

            quantized = step >= args.qat_start
            if prev_quantized is not None and quantized != prev_quantized:
                set_qat_enabled(raw_model, quantized)
                if args.compile and cuda:
                    torch._dynamo.reset()
                    model = torch.compile(base_mod)
            elif prev_quantized is None:
                set_qat_enabled(raw_model, quantized)
            prev_quantized = quantized

            model.train()
            opt.set_lr_mult(lr_multiplier(step, args))
            opt.zero_grad()
            loss = _loss(model, prefetch.get(step), device)
            if use_fp16:
                stepped = _step_fp16(raw_model, opt, scaler, loss)
            else:
                loss.backward()
                total_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                stepped = bool(torch.isfinite(total_norm).item())
                if stepped:
                    opt.step()

            if stepped:
                consec_skipped = 0
            else:
                skipped += 1
                consec_skipped += 1
                total_skipped += 1
                if (use_fp16 and scaler.get_scale() == 0.0) or consec_skipped >= 50:
                    raise RuntimeError(
                        f"optimizer step skipped {consec_skipped} times in a row "
                        f"(amp={amp_label}, scale={scaler.get_scale()})"
                    )

            step += 1
            since += local_batch * world * args.seq_len
            if step % args.log_every == 0:
                now = time.monotonic()
                loss_val = loss.item()
                cur_scale = scaler.get_scale() if use_fp16 else 1.0
                if use_fp16 and cur_scale == 0.0:
                    raise RuntimeError(f"fp16 GradScaler collapsed to 0.0 at step {step}")
                if not math.isfinite(loss_val):
                    raise RuntimeError(f"loss became non-finite ({loss_val}) at step {step}")
                if is_main:
                    extra = f" scale={cur_scale:g} skip={skipped}" if use_fp16 else (
                        f" skip={skipped}" if skipped else ""
                    )
                    print(
                        f"step {step}/{args.steps} loss {loss_val:.3f} "
                        f"{since / max(now - mark, 1e-9):,.0f} tok/s qat={quantized}{extra}",
                        flush=True,
                    )
                mark, since, skipped = now, 0, 0
            if step % args.eval_every == 0 or step == args.steps:
                val_loss = _eval_val_loss(model, val, args.eval_batches, device, ddp, world)
                if is_main:
                    print(f"step {step} val {val_loss:.4f} qat={quantized}", flush=True)
                    if quantized and val_loss < best:  # only deployable weights can be "best"
                        best = val_loss
                        checkpoint.save(args.out / "best.pt", snapshot())
                    checkpoint.save(last, snapshot())
                    last_saved_step = step
                if ddp:
                    dist.barrier()
                mark, since = time.monotonic(), 0
        if is_main and last_saved_step != step:
            checkpoint.save(last, snapshot())
        if ddp:
            dist.barrier()
    finally:
        prefetch.close()
        if ddp:
            dist.destroy_process_group()
    return {"step": step, "best": best, "val": val_loss, "skipped": total_skipped}
