# Author: kelexine <https://github.com/kelexine>
"""Resumable float-then-QAT training with HybridMuonAdamW, bf16/fp16 AMP, and torch.compile."""
from __future__ import annotations

import math
import os
import shutil
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from quip.config import QuipConfig
from quip.model import HybridMuonAdamW, build_model, set_qat_enabled

from . import checkpoint
from .batching import IGNORE, Batcher

FP16_MAX_SCALE = 65536.0
COMPILE_MODES = ("default", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune")
CUDAGRAPH_MODES = ("reduce-overhead", "max-autotune")
LR_SCHEDULES = ("wsd", "cosine")
LR_MIN_MULT = 0.02
TIME_CHECK_EVERY = 50


def _clamp_scaler_state(scaler_state: dict, max_scale: float = FP16_MAX_SCALE) -> dict:
    """Cap a checkpoint's saved GradScaler scale before load_state_dict (before lazy _scale init)."""
    scale = scaler_state.get("scale")
    if isinstance(scale, (int, float)) and scale > max_scale:
        return {**scaler_state, "scale": float(max_scale)}
    return scaler_state


def _unscale_and_step_fp16(
    raw_model: torch.nn.Module,
    opt: HybridMuonAdamW,
    scaler: torch.amp.GradScaler,
    max_scale: float = FP16_MAX_SCALE,
) -> torch.Tensor:
    """Async FP16 unscale/clip/step/update: combines optimizer + grad-norm inf flags on-device
    so every optimizer skips atomically on overflow with zero per-step CPU-GPU sync."""
    for o in opt.optimizers:
        scaler.unscale_(o)
    total_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
    per_opt = scaler._per_optimizer_states
    combined = (~torch.isfinite(total_norm)).to(torch.float32)
    for o in opt.optimizers:
        for fi in per_opt[id(o)]["found_inf_per_device"].values():
            combined = combined + fi.to(combined.device)
    for o in opt.optimizers:
        for dev, fi in per_opt[id(o)]["found_inf_per_device"].items():
            fi.copy_(combined.to(dev))
    for o in opt.optimizers:
        scaler.step(o)
    scaler.update()
    scale_t = scaler._get_scale_async()
    if scale_t is not None:
        scale_t.clamp_(max=max_scale)
    return combined.eq(0)


def _step_fp16(
    raw_model: torch.nn.Module,
    opt: HybridMuonAdamW,
    scaler: torch.amp.GradScaler,
    loss: torch.Tensor,
    max_scale: float = FP16_MAX_SCALE,
) -> torch.Tensor:
    """Async FP16 backward + step returning a 0-D bool tensor (True if stepped)."""
    scaler.scale(loss).backward()
    if not scaler.is_enabled():
        total_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        stepped = torch.isfinite(total_norm)
        if bool(stepped.item()):
            opt.step()
        return stepped
    return _unscale_and_step_fp16(raw_model, opt, scaler, max_scale)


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


def _mirror(local: Path, target: Path) -> None:
    """Copy a finished local checkpoint onto slow storage atomically (tmp + rename)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    shutil.copyfile(local, tmp)
    os.replace(tmp, target)


class _Checkpointer:
    """Checkpoint sink. Without a staging directory it writes straight to `out`. With one, each
    save lands on fast local disk (tens of ms) and a background thread mirrors it to `out` while the GPU keeps training; `close()` waits for every mirror so the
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


def _ce_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean fp32 cross-entropy over supervised (non-IGNORE) positions."""
    flat_y = y.flatten()
    valid = (flat_y != IGNORE).sum().clamp_min(1)
    return F.cross_entropy(
        logits.float().flatten(0, 1), flat_y, ignore_index=IGNORE, reduction="sum"
    ) / valid


def _reverse_kl_loss(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Mean token-level reverse KL D_KL(p_student || p_teacher) over supervised positions."""
    mask = (y != IGNORE).flatten().float()
    log_ps = F.log_softmax(student_logits.float().flatten(0, 1), dim=-1)
    log_pt = F.log_softmax(teacher_logits.detach().float().flatten(0, 1), dim=-1)
    kl_tok = (log_ps.exp() * (log_ps - log_pt)).sum(dim=-1)
    return (kl_tok * mask).sum() / mask.sum().clamp_min(1.0)


class _AmpModule(torch.nn.Module):
    """Runs the model and its loss inside one torch.compile region, so Inductor fuses the fp32
    cross-entropy into the LM-head epilogue instead of materializing a separate eager fp32 copy
    of the (B*T, V) logits every step. Autocast is entered *inside* torch.compile so AOTAutograd
    preserves inner autocast(enabled=False) blocks (e.g. KDA WY inverse) during backward.
    With y=None it returns the raw (logits, loss) pair, as before."""

    def __init__(self, module: torch.nn.Module, device_type: str, dtype: torch.dtype | None):
        super().__init__()
        self.module = module
        self.device_type = device_type
        self.dtype = dtype

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor | None = None,
        n_loops: int | None = None,
        use_loop_cond: bool = True,
        teacher_logits: torch.Tensor | None = None,
        distill_kl: float = 0.0,
    ):
        if self.dtype is None:
            logits, loss = self.module(
                x, n_loops_override=n_loops, use_loop_cond=use_loop_cond
            )
        else:
            with torch.amp.autocast(device_type=self.device_type, dtype=self.dtype):
                logits, loss = self.module(
                    x, n_loops_override=n_loops, use_loop_cond=use_loop_cond
                )
        if y is None:
            return logits, loss
        ce = _ce_loss(logits, y)
        if teacher_logits is not None and distill_kl > 0.0:
            return ce + distill_kl * _reverse_kl_loss(logits, teacher_logits, y)
        return ce


def _compile(module: torch.nn.Module, mode: str) -> torch.nn.Module:
    return torch.compile(module, mode=None if mode == "default" else mode)


@dataclass
class TrainArgs:
    data: Path
    out: Path
    steps: int = 20_000
    batch_size: int = 64
    seq_len: int = 512
    lr: float = 3e-3
    muon_lr: float = 2e-2
    weight_decay: float = 0.01
    warmup: int = 500
    lr_schedule: str = "wsd"
    decay_frac: float = 0.2
    qat_start: int = 2_000
    eval_every: int = 500
    eval_batches: int = 20
    log_every: int = 50
    max_hours: float = 11.0
    seed: int = 42
    sft: bool = False
    use_muon: bool = True
    compile: bool = False
    compile_mode: str = "default"
    ckpt_stage: Path | None = None
    fp32: bool = False
    n_loops: int = 0
    mixed_depth: bool = True
    loop_mix_start: int = -1
    one_loop_prob: float = 0.1
    distill_kl: float = 0.0
    init: Path | None = None
    resume_from: Path | None = None

    def validate(self) -> None:
        if min(self.steps, self.batch_size, self.eval_every, self.eval_batches,
               self.log_every) < 1:
            raise ValueError("steps, batch and intervals must be positive")
        max_seq = QuipConfig().max_seq_len
        if self.seq_len % 32 or not 32 <= self.seq_len <= max_seq:
            raise ValueError(f"seq_len must be a multiple of 32, at most {max_seq}")
        if self.compile_mode not in COMPILE_MODES:
            raise ValueError(f"compile_mode must be one of {COMPILE_MODES}")
        if self.n_loops < 0 or self.n_loops > 32:
            raise ValueError("n_loops must be 0 (config default) or in 1..32")
        if not 0.0 <= self.one_loop_prob <= 1.0:
            raise ValueError("one_loop_prob must be in [0.0, 1.0]")
        if self.distill_kl < 0.0:
            raise ValueError("distill_kl must be non-negative")
        if self.lr_schedule not in LR_SCHEDULES:
            raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}")
        if not 0.0 <= self.decay_frac <= 1.0:
            raise ValueError("decay_frac must be in [0.0, 1.0]")


def lr_multiplier(step: int, args: TrainArgs) -> float:
    if step < args.warmup:
        return (step + 1) / max(1, args.warmup)
    if args.lr_schedule == "wsd":
        decay_steps = int(round(args.steps * args.decay_frac))
        decay_start = max(args.warmup, args.steps - decay_steps)
        if step < decay_start:
            return 1.0
        done = min(1.0, (step - decay_start) / max(1, args.steps - decay_start))
        return LR_MIN_MULT + (1.0 - LR_MIN_MULT) * 0.5 * (1.0 + math.cos(math.pi * done))
    done = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
    return LR_MIN_MULT + (1.0 - LR_MIN_MULT) * 0.5 * (1.0 + math.cos(math.pi * done))


def learning_rate(step: int, args: TrainArgs) -> float:
    return args.lr * lr_multiplier(step, args)


def _mix_start_step(args: TrainArgs) -> int:
    if args.loop_mix_start >= 0:
        return args.loop_mix_start
    return 0 if args.sft else (2 * args.steps) // 5


def _sample_step_loops(
    step: int, args: TrainArgs, cfg: QuipConfig, rank: int, world: int
) -> tuple[int | None, bool]:
    """Dory2.0 delayed mixed-depth loop schedule with 1-loop anchor override.
    Returns (n_loops, use_loop_cond). Phase 1 (step < mix_start) returns (1, False) so
    conditioning heads remain exact zero for a shock-free Phase-1 -> Phase-2 switch."""
    if not args.mixed_depth or cfg.n_loops <= 1:
        return None, True
    if step < _mix_start_step(args):
        return 1, False
    rng = np.random.default_rng((args.seed, step, 0xD027))
    k = int(rng.integers(1, cfg.n_loops + 1))
    if args.one_loop_prob > 0.0:
        expected = args.one_loop_prob * world
        n_base = int(math.floor(expected))
        rem = expected - n_base
        n_override = min(
            world, n_base + (1 if rem > 1e-12 and float(rng.random()) < rem else 0)
        )
        if n_override > 0:
            start = (step * max(1, n_base)) % world
            if ((rank - start) % world) < n_override:
                return 1, True
    return k, True


@torch.no_grad()
def _warm_start_deeper_passes(raw_model: torch.nn.Module, cfg: QuipConfig) -> None:
    """Clone converged loop-0 PassAdapter weights into loops 1..K-1 at the Phase-1 -> Phase-2
    boundary so deeper loops start with trained norms/mHC/AttnRes instead of cold init."""
    n_u = cfg.n_unique_layers
    for lp in range(1, cfg.n_loops):
        for li in range(n_u):
            raw_model.passes[lp * n_u + li].load_state_dict(raw_model.passes[li].state_dict())


def _loss(
    model,
    batch,
    device,
    n_loops: int | None = None,
    use_loop_cond: bool = True,
    teacher_logits: torch.Tensor | None = None,
    distill_kl: float = 0.0,
) -> torch.Tensor:
    """Loss for one batch from the wrapped model (`_AmpModule` or its DDP wrapper)."""
    x, y = batch
    if not isinstance(x, torch.Tensor):
        x, y = torch.from_numpy(x), torch.from_numpy(y)
    nb = device.type == "cuda"
    x = x.to(device, non_blocking=nb)
    y = y.to(device, non_blocking=nb)
    if teacher_logits is not None and distill_kl > 0.0:
        return model(x, y, n_loops, use_loop_cond, teacher_logits, distill_kl)
    if not use_loop_cond:
        return model(x, y, n_loops, False)
    return model(x, y) if n_loops is None else model(x, y, n_loops)


def _mark_cudagraph_step(enabled: bool) -> None:
    if enabled:
        torch.compiler.cudagraph_mark_step_begin()


def _eval_val_loss(model, val: Batcher, eval_batches: int, device: torch.device,
                   ddp: bool, world: int, cudagraphs: bool = False,
                   n_loops: int | None = None, use_loop_cond: bool = True) -> float:
    model.eval()
    with torch.no_grad():
        total = 0.0
        for i in range(eval_batches):
            _mark_cudagraph_step(cudagraphs)
            total += _loss(
                model, val.get(i), device, n_loops=n_loops, use_loop_cond=use_loop_cond
            ).item()
    if ddp:
        t = torch.tensor(total, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return float(t.item()) / (eval_batches * world)
    return total / eval_batches


def train(args: TrainArgs, cfg: QuipConfig | None = None) -> dict:
    args.validate()
    if cfg is None:
        base_cfg = QuipConfig()
        cfg = QuipConfig(n_loops=args.n_loops if args.n_loops > 0 else base_cfg.n_loops)
    if (int(os.environ.get("WORLD_SIZE", "1")) > 1 and args.compile
            and args.compile_mode in CUDAGRAPH_MODES):
        raise ValueError(
            f"compile_mode={args.compile_mode!r} uses CUDA graphs and is not supported with DDP"
        )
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
        compile_muon=bool(args.compile and cuda),
    )

    step, best = 0, math.inf
    ckpt = _Checkpointer(args.out, args.ckpt_stage if is_main else None)
    last = args.out / "last.pt"
    source = last if last.exists() else args.resume_from
    resumed_state: dict | None = None
    if source:
        state = checkpoint.load(source, vars(cfg))
        resumed_state = state
        if not isinstance(state.get("opt"), list):
            raise ValueError(
                f"{source} uses an incompatible optimizer format; start a fresh run"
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
                ckpt.save("best.pt", checkpoint.load(sibling, vars(cfg)))
    elif args.init:
        raw_model.load_state_dict(checkpoint.load(args.init, vars(cfg))["model"])

    use_distill = args.distill_kl > 0.0 and args.mixed_depth and cfg.n_loops > 1
    anchor_model: torch.nn.Module | None = None
    anchor_wrapped: _AmpModule | None = None
    if use_distill:
        anchor_model = build_model(cfg).to(device)
        if resumed_state is not None and "anchor" in resumed_state:
            anchor_model.load_state_dict(resumed_state["anchor"])
        elif args.init:
            anchor_model.load_state_dict(checkpoint.load(args.init, vars(cfg))["model"])
        else:
            anchor_model.load_state_dict(raw_model.state_dict())
        anchor_model.eval()
        for p in anchor_model.parameters():
            p.requires_grad_(False)
        anchor_wrapped = _AmpModule(anchor_model, device.type, amp_dtype)
    del resumed_state

    local_batch = max(1, args.batch_size // world)
    amp_label = "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32")
    if is_main:
        print(
            f"device={device} world={world} amp={amp_label} sched={args.lr_schedule} "
            f"compile={bool(args.compile and cuda)} "
            f"batch={local_batch * world} ({local_batch}/gpu) "
            f"muon={opt.n_muon_params:,} adam={opt.n_adam_params:,}",
            flush=True,
        )

    wrapped = _AmpModule(raw_model, device.type, amp_dtype)
    base_mod: torch.nn.Module = (
        DDP(wrapped, device_ids=[local_rank], find_unused_parameters=args.mixed_depth)
        if ddp
        else wrapped
    )
    if args.compile and cuda:
        # MXFP4 QAT invokes mxfp4_quantize_ste on >8 distinct weight shapes; raise the
        # dynamo cache limit so later layers stay compiled instead of falling back to eager.
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        model: torch.nn.Module = _compile(base_mod, args.compile_mode)
    else:
        model = base_mod

    batches = Batcher(
        args.data / "train.bin", args.seq_len, local_batch, args.seed, args.sft, rank, world
    )
    val = Batcher(
        args.data / "val.bin", args.seq_len, local_batch, args.seed + 1, args.sft, rank, world
    )
    prefetch = _Prefetcher(batches, step, args.steps, pin=cuda)
    mix_start = _mix_start_step(args)

    def snapshot() -> dict:
        snap = {"model": raw_model.state_dict(), "opt": opt.state_dict(), "step": step,
                "scaler": scaler.state_dict(), "best": best, "config": vars(cfg)}
        if anchor_model is not None and args.init is None:
            snap["anchor"] = anchor_model.state_dict()
        return snap

    use_cudagraphs = bool(args.compile and cuda and args.compile_mode in CUDAGRAPH_MODES)
    started = mark = time.monotonic()
    since, val_loss, last_saved_step = 0, math.nan, -1
    skipped, consec_skipped, total_skipped = 0, 0, 0
    fp16_skip_acc = torch.zeros((), dtype=torch.int32, device=device)
    fp16_consec_acc = torch.zeros((), dtype=torch.int32, device=device)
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
                if anchor_model is not None:
                    set_qat_enabled(anchor_model, quantized)
                if args.compile and cuda:
                    torch._dynamo.reset()
                    model = _compile(base_mod, args.compile_mode)
            elif prev_quantized is None:
                set_qat_enabled(raw_model, quantized)
                if anchor_model is not None:
                    set_qat_enabled(anchor_model, quantized)
            prev_quantized = quantized

            if args.mixed_depth and cfg.n_loops > 1 and mix_start > 0 and step == mix_start:
                _warm_start_deeper_passes(raw_model, cfg)

            model.train()
            opt.set_lr_mult(lr_multiplier(step, args))
            opt.zero_grad()
            _mark_cudagraph_step(use_cudagraphs)
            step_loops, use_loop_cond = _sample_step_loops(step, args, cfg, rank, world)
            batch = prefetch.get(step)
            teacher_logits: torch.Tensor | None = None
            if (
                use_distill
                and use_loop_cond
                and step_loops is not None
                and step_loops < cfg.n_loops
            ):
                teacher_loops = step_loops + 1
                teacher_mod = (
                    anchor_wrapped
                    if (teacher_loops == cfg.n_loops and anchor_wrapped is not None)
                    else wrapped
                )
                x_t = batch[0]
                if not isinstance(x_t, torch.Tensor):
                    x_t = torch.from_numpy(x_t)
                x_t = x_t.to(device, non_blocking=cuda)
                with torch.no_grad():
                    teacher_logits = teacher_mod(x_t, None, teacher_loops, True)[0]
            loss = _loss(
                model,
                batch,
                device,
                n_loops=step_loops,
                use_loop_cond=use_loop_cond,
                teacher_logits=teacher_logits,
                distill_kl=args.distill_kl,
            )
            total_norm: torch.Tensor | None = None
            if use_fp16:
                stepped_t = _step_fp16(raw_model, opt, scaler, loss)
                is_skip = (~stepped_t).to(torch.int32)
                fp16_skip_acc += is_skip
                fp16_consec_acc = torch.where(stepped_t, torch.zeros_like(fp16_consec_acc), fp16_consec_acc + 1)
                stepped = True  # checked without sync until log_every
            elif use_bf16:
                # bf16 shares fp32's exponent range (no GradScaler); avoid a per-step .item()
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
                if use_fp16:
                    skipped = int(fp16_skip_acc.item())
                    consec_skipped = int(fp16_consec_acc.item())
                    total_skipped += skipped
                    fp16_skip_acc.zero_()
                    if cur_scale == 0.0 or consec_skipped >= 50:
                        raise RuntimeError(
                            f"fp16 GradScaler failed at step {step} "
                            f"(consec_skipped={consec_skipped}, scale={cur_scale})"
                        )
                if not math.isfinite(loss_val):
                    raise RuntimeError(
                        f"loss became non-finite ({loss_val}) at step {step} "
                        f"(amp={amp_label}, scale={cur_scale:g}, consec_skipped={consec_skipped})"
                    )
                if use_bf16 and total_norm is not None and not math.isfinite(total_norm.item()):
                    raise RuntimeError(f"grad norm became non-finite at step {step}")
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
            del loss, total_norm, teacher_logits  # release CUDAGraph output tensor before next step or eval replay
            if step % args.eval_every == 0 or step == args.steps:
                in_phase1 = args.mixed_depth and cfg.n_loops > 1 and step <= mix_start
                if in_phase1:
                    val_loss = _eval_val_loss(
                        model, val, args.eval_batches, device, ddp, world,
                        cudagraphs=use_cudagraphs, n_loops=1, use_loop_cond=False,
                    )
                    val_k1: float | None = None
                else:
                    eval_loops = cfg.n_loops if (args.mixed_depth and cfg.n_loops > 1) else None
                    val_loss = _eval_val_loss(
                        model, val, args.eval_batches, device, ddp, world,
                        cudagraphs=use_cudagraphs, n_loops=eval_loops, use_loop_cond=True,
                    )
                    val_k1 = None
                    if args.mixed_depth and cfg.n_loops > 1:
                        val_k1 = _eval_val_loss(
                            model, val, args.eval_batches, device, ddp, world,
                            cudagraphs=use_cudagraphs, n_loops=1, use_loop_cond=True,
                        )
                if not math.isfinite(val_loss):
                    raise RuntimeError(f"val loss became non-finite ({val_loss}) at step {step}")
                if is_main:
                    depth_tag = (
                        f" (k1={val_k1:.4f} k{cfg.n_loops}={val_loss:.4f})"
                        if val_k1 is not None
                        else (" (phase1 k1)" if in_phase1 else "")
                    )
                    print(f"step {step} val {val_loss:.4f}{depth_tag} qat={quantized}", flush=True)
                    if quantized and val_loss < best:  # only deployable weights can be "best"
                        best = val_loss
                        ckpt.save("best.pt", snapshot())
                    ckpt.save("last.pt", snapshot())
                    last_saved_step = step
                if ddp:
                    dist.barrier()
                mark, since = time.monotonic(), 0
        if use_fp16:
            total_skipped += int(fp16_skip_acc.item())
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
