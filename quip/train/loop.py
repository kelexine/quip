# Author: kelexine <https://github.com/kelexine>
"""Resumable float-then-QAT training with HybridMuonAdamW, bf16 AMP, and torch.compile on TPU."""
from __future__ import annotations

import math
import os
import shutil
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from quip.config import QuipConfig
from quip.device import active_device, configure_precision, tpu_available
from quip.model import HybridMuonAdamW, build_model, set_qat_enabled

from . import checkpoint
from .batching import IGNORE, Batcher

TIME_CHECK_EVERY = 50


class _Prefetcher:
    """Overlaps CPU batch construction with device execution."""

    def __init__(self, batcher: Batcher, start_step: int, end_step: int) -> None:
        self.batcher = batcher
        self.end_step = end_step
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._next_step = start_step
        self._future: Future[tuple[torch.Tensor, torch.Tensor]] | None = (
            self._submit(start_step) if start_step < end_step else None
        )

    def _load(self, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        x_np, y_np = self.batcher.get(step)
        return torch.from_numpy(x_np), torch.from_numpy(y_np)

    def _submit(self, step: int) -> Future[tuple[torch.Tensor, torch.Tensor]]:
        return self._pool.submit(self._load, step)

    def get(self, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        fut = self._future if (self._future is not None and self._next_step == step) else self._submit(step)
        self._next_step = step + 1
        self._future = self._submit(step + 1) if (step + 1) < self.end_step else None
        return fut.result()

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def _mirror(local: Path, target: Path) -> None:
    """Copy a finished local checkpoint onto slow storage atomically (tmp + rename)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    shutil.copyfile(local, tmp)
    os.replace(tmp, target)


class _Checkpointer:
    """Checkpoint sink. Without a staging directory it writes straight to `out`. With one, each
    save lands on fast local disk (tens of ms) and a background thread mirrors it to `out` while the TPU keeps training; `close()` waits for every mirror so the
    files are complete before the caller resumes from or ships them."""

    def __init__(self, out: Path, stage: Path | None = None) -> None:
        if stage is not None and stage.resolve() == out.resolve():
            stage = None
        self.out, self.stage = out, stage
        self._pool = ThreadPoolExecutor(max_workers=1) if stage is not None else None
        self._pending: list[Future] = []

    def save(self, name: str, state: dict) -> None:
        target = self.out / name
        if self._pool is None:
            checkpoint.save(target, state)
            return
        running = []
        for f in self._pending:
            if f.done():
                f.result()  # re-raise a failed mirror instead of silently losing checkpoints
            else:
                running.append(f)
        self._pending = running
        local = self.stage / name
        checkpoint.save(local, state)
        self._pending.append(self._pool.submit(_mirror, local, target))

    def close(self) -> None:
        if self._pool is not None:
            try:
                for f in self._pending:
                    f.result()
            finally:
                self._pool.shutdown(wait=True)


def _init_runtime() -> tuple[torch.device, int, int, bool]:
    """Initialize single-device or torchrun DDP runtime; returns (device, rank, world, ddp)."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        if not tpu_available():
            raise RuntimeError(
                f"multi-rank training (WORLD_SIZE={world}) requires TPU devices; "
                "TorchTPU did not detect a TPU accelerator"
            )
        rank = int(os.environ["RANK"])
        dist.init_process_group(backend="tpu_dist")
        return active_device(), rank, world, True
    return active_device(), 0, 1, False


def _load_model_state(
    model: torch.nn.Module, state_dict: dict[str, torch.Tensor], device: torch.device
) -> None:
    """Move checkpoint weights to the active device before loading them into the model."""
    model.load_state_dict({name: tensor.to(device) for name, tensor in state_dict.items()})
    if device.type == "tpu" and any(p.device.type != "tpu" for p in model.parameters()):
        raise RuntimeError("model parameters were not placed on TPU after checkpoint load")


def _ce_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean fp32 cross-entropy over supervised (non-IGNORE) positions."""
    flat_y = y.flatten()
    valid = (flat_y != IGNORE).sum().clamp_min(1)
    return F.cross_entropy(
        logits.float().flatten(0, 1), flat_y, ignore_index=IGNORE, reduction="sum"
    ) / valid


class _AmpModule(torch.nn.Module):
    """Runs the model and its loss inside one torch.compile region, so the TPU compiler can fuse
    the fp32 cross-entropy into the LM-head epilogue instead of materializing a separate eager
    fp32 copy of the (B*T, V) logits every step. Autocast is entered *inside* torch.compile so
    AOTAutograd preserves inner autocast(enabled=False) blocks (e.g. KDA WY inverse) during
    backward. With y=None it returns the raw (logits, loss) pair, as before."""

    def __init__(self, module: torch.nn.Module, device_type: str, dtype: torch.dtype | None):
        super().__init__()
        self.module = module
        self.device_type = device_type
        self.dtype = dtype

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None):
        if self.dtype is None:
            logits, loss = self.module(x)
        else:
            with torch.amp.autocast(device_type=self.device_type, dtype=self.dtype):
                logits, loss = self.module(x)
        return (logits, loss) if y is None else _ce_loss(logits, y)


def _compile(module: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    """Compile with the TPU backend, or eager AOT on CPU for local tests."""
    backend = "tpu" if device.type == "tpu" else "aot_eager"
    return torch.compile(module, backend=backend, dynamic=False)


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
    ckpt_stage: Path | None = None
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
    """Loss for one batch from the wrapped model (`_AmpModule` or its DDP wrapper)."""
    x, y = batch
    if not isinstance(x, torch.Tensor):
        x, y = torch.from_numpy(x), torch.from_numpy(y)
    return model(x.to(device), y.to(device))


def _eval_val_loss(model, val: Batcher, eval_batches: int, device: torch.device,
                   ddp: bool, world: int) -> float:
    model.eval()
    with torch.no_grad():
        total = 0.0
        for i in range(eval_batches):
            total += _loss(model, val.get(i), device).item()
    if ddp:
        t = torch.tensor(total, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return float(t.item()) / (eval_batches * world)
    return total / eval_batches


def train(args: TrainArgs, cfg: QuipConfig | None = None) -> dict:
    args.validate()
    cfg = cfg or QuipConfig()
    device, rank, world, ddp = _init_runtime()
    is_main = rank == 0
    on_tpu = device.type == "tpu"
    torch.manual_seed(args.seed + rank)
    configure_precision(device, args.fp32)

    use_bf16 = on_tpu and not args.fp32
    amp_dtype = torch.bfloat16 if use_bf16 else None

    raw_model = build_model(cfg).to(device)
    opt = HybridMuonAdamW(
        raw_model,
        adam_lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
        use_muon=args.use_muon,
        compile_muon=bool(args.compile and on_tpu),
    )

    step, best = 0, math.inf
    ckpt = _Checkpointer(args.out, args.ckpt_stage if is_main else None)
    last = args.out / "last.pt"
    source = last if last.exists() else args.resume_from
    if source:
        state = checkpoint.load(source, vars(cfg))
        if not isinstance(state.get("opt"), list):
            raise ValueError(
                f"{source} uses an incompatible v0.1 optimizer format; start a fresh v0.2 run"
            )
        _load_model_state(raw_model, state["model"], device)
        opt.load_state_dict(state["opt"])
        step, best = state["step"], state["best"]
        if is_main:
            print(f"resumed {source} at step {step}", flush=True)
            sibling = source.with_name("best.pt")
            if source != last and sibling.exists():  # carry the best model into this session
                ckpt.save("best.pt", checkpoint.load(sibling, vars(cfg)))
    elif args.init:
        _load_model_state(raw_model, checkpoint.load(args.init, vars(cfg))["model"], device)

    local_batch = max(1, args.batch_size // world)
    amp_label = "bf16" if use_bf16 else "fp32"
    if is_main:
        print(
            f"device={device} world={world} amp={amp_label} compile={bool(args.compile)} "
            f"batch={local_batch * world} ({local_batch}/device) "
            f"muon={opt.n_muon_params:,} adam={opt.n_adam_params:,}",
            flush=True,
        )

    wrapped = _AmpModule(raw_model, device.type, amp_dtype)
    base_mod: torch.nn.Module = DDP(wrapped, broadcast_buffers=False) if ddp else wrapped
    if args.compile:
        # MXFP4 QAT invokes mxfp4_quantize_ste on >8 distinct weight shapes; raise the
        # dynamo cache limit so later layers stay compiled instead of falling back to eager.
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        model: torch.nn.Module = _compile(base_mod, device)
    else:
        model = base_mod

    batches = Batcher(
        args.data / "train.bin", args.seq_len, local_batch, args.seed, args.sft, rank, world
    )
    val = Batcher(
        args.data / "val.bin", args.seq_len, local_batch, args.seed + 1, args.sft, rank, world
    )
    prefetch = _Prefetcher(batches, step, args.steps)

    def snapshot() -> dict:
        return {"model": raw_model.state_dict(), "opt": opt.state_dict(), "step": step,
                "best": best, "config": vars(cfg)}

    started = mark = time.monotonic()
    since, val_loss, last_saved_step = 0, math.nan, -1
    skipped, consec_skipped, total_skipped = 0, 0, 0
    prev_quantized: bool | None = None
    exc_occurred = False
    try:
        while step < args.steps:
            over_time = (time.monotonic() - started) >= args.max_hours * 3600
            if ddp and step % TIME_CHECK_EVERY == 0:  # one collective per cadence, not per step
                flag = torch.tensor(int(over_time), device=device)
                dist.broadcast(flag, src=0)
                over_time = bool(flag.item())
            elif ddp:
                over_time = False  # ranks only stop on a broadcast they all received
            if over_time:
                break

            quantized = step >= args.qat_start
            if prev_quantized is not None and quantized != prev_quantized:
                set_qat_enabled(raw_model, quantized)
                if args.compile:
                    torch._dynamo.reset()
                    model = _compile(base_mod, device)
            elif prev_quantized is None:
                set_qat_enabled(raw_model, quantized)
            prev_quantized = quantized

            model.train()
            opt.set_lr_mult(lr_multiplier(step, args))
            opt.zero_grad()
            loss = _loss(model, prefetch.get(step), device)
            total_norm: torch.Tensor | None = None
            if use_bf16:
                # bf16 shares fp32's exponent range (no loss scaling); avoid a per-step .item()
                # host-device sync and validate finiteness at log_every/eval_every instead.
                loss.backward()
                total_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                opt.step()
                stepped = True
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
                if consec_skipped >= 50:
                    raise RuntimeError(
                        f"optimizer step skipped {consec_skipped} times in a row (amp={amp_label})"
                    )

            step += 1
            since += local_batch * world * args.seq_len
            if step % args.log_every == 0:
                now = time.monotonic()
                loss_val = loss.item()
                if not math.isfinite(loss_val):
                    raise RuntimeError(f"loss became non-finite ({loss_val}) at step {step}")
                if use_bf16 and total_norm is not None and not math.isfinite(total_norm.item()):
                    raise RuntimeError(f"grad norm became non-finite at step {step}")
                if is_main:
                    extra = f" skip={skipped}" if skipped else ""
                    print(
                        f"step {step}/{args.steps} loss {loss_val:.3f} "
                        f"{since / max(now - mark, 1e-9):,.0f} tok/s qat={quantized}{extra}",
                        flush=True,
                    )
                mark, since, skipped = now, 0, 0
            del loss, total_norm  # release graph tensors before evaluation
            if step % args.eval_every == 0 or step == args.steps:
                val_loss = _eval_val_loss(model, val, args.eval_batches, device, ddp, world)
                if not math.isfinite(val_loss):
                    raise RuntimeError(f"val loss became non-finite ({val_loss}) at step {step}")
                if is_main:
                    print(f"step {step} val {val_loss:.4f} qat={quantized}", flush=True)
                    if quantized and val_loss < best:  # only deployable weights can be "best"
                        best = val_loss
                        ckpt.save("best.pt", snapshot())
                    ckpt.save("last.pt", snapshot())
                    last_saved_step = step
                if ddp:
                    dist.barrier()
                mark, since = time.monotonic(), 0
        if is_main and last_saved_step != step:
            ckpt.save("last.pt", snapshot())
        if ddp:
            dist.barrier()
    except BaseException:
        exc_occurred = True
        raise
    finally:
        prefetch.close()
        try:
            ckpt.close()  # every mirrored file is complete when train() returns
        except Exception as mirror_exc:
            if not exc_occurred:
                raise
            print(f"warning: checkpoint mirror failed during cleanup: {mirror_exc}",
                  file=sys.stderr, flush=True)
        if ddp:
            dist.destroy_process_group()
    return {"step": step, "best": best, "val": val_loss, "skipped": total_skipped}
