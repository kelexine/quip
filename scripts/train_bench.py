# Author: kelexine <https://github.com/kelexine>
"""Steady-state training-step throughput for the real Quip-1M config (no data pipeline).

    python scripts/train_bench.py                       # eager, fp32, batch 128
    python scripts/train_bench.py --compile --amp auto  # what the notebooks run
    python scripts/train_bench.py --compile --amp bf16  # explicit bf16 AMP on TPU

Reports ms/step and tok/s for forward, backward and the optimizer separately, so a change to
the training loop can be measured on the target TPU before a long run.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from quip.config import QuipConfig  # noqa: E402
from quip.device import active_device, configure_precision  # noqa: E402
from quip.model import HybridMuonAdamW, build_model, set_qat_enabled  # noqa: E402
from quip.train import loop as train_loop  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--steps", type=int, default=30, help="timed steps after warmup")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--amp", choices=("auto", "bf16", "fp32"), default="auto")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-qat", action="store_true")
    ap.add_argument("--kda-bf16", action="store_true", help="benchmark KDA WY/state in bf16")
    ap.add_argument("--profile", action="store_true", help="dump top 12 ops by self device/CPU time")
    args = ap.parse_args()

    cfg = QuipConfig()
    device = active_device()
    on_tpu = device.type == "tpu"
    if args.amp == "auto":
        dtype = torch.bfloat16 if on_tpu else None
    else:
        dtype = {"bf16": torch.bfloat16, "fp32": None}[args.amp]
    configure_precision(device, fp32=dtype is None)

    torch.manual_seed(0)
    raw = build_model(cfg).to(device)
    if args.kda_bf16:
        for layer in raw.layers:
            if hasattr(layer.attn, "kda_bf16_state"):
                layer.attn.kda_bf16_state = True
    set_qat_enabled(raw, not args.no_qat)
    opt = HybridMuonAdamW(
        raw,
        adam_lr=3e-3,
        muon_lr=2e-2,
        weight_decay=0.01,
        use_muon=True,
        compile_muon=bool(args.compile and on_tpu),
    )
    model = train_loop._AmpModule(raw, device.type, dtype)
    if args.compile:
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        model = train_loop._compile(model, device)

    x = torch.randint(0, cfg.vocab_size, (args.batch, args.seq), device=device)
    y = torch.randint(0, cfg.vocab_size, (args.batch, args.seq), device=device)

    def sync() -> None:
        if on_tpu:
            torch.accelerator.synchronize()

    def step() -> dict[str, float]:
        t: dict[str, float] = {}
        sync()
        t0 = time.perf_counter()
        opt.zero_grad()
        loss = model(x, y)
        sync()
        t1 = time.perf_counter()
        loss.backward()
        sync()
        t2 = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        opt.step()
        del loss
        sync()
        t3 = time.perf_counter()
        t["forward"], t["backward"], t["opt"] = t1 - t0, t2 - t1, t3 - t2
        return t

    for _ in range(args.warmup):
        step()  # includes torch.compile time
    totals: dict[str, float] = {}
    best = float("inf")
    for _ in range(args.steps):
        parts = step()
        best = min(best, sum(parts.values()))
        for k, v in parts.items():
            totals[k] = totals.get(k, 0.0) + v
    n = args.steps
    mean = sum(totals.values()) / n
    label = f"{args.amp}/{dtype or 'fp32'} compile={args.compile}"
    print(f"device={device} amp={label} batch={args.batch} seq={args.seq} qat={not args.no_qat}")
    for k, v in totals.items():
        print(f"  {k:14s} {v / n * 1e3:7.2f} ms")
    tok = args.batch * args.seq
    print(f"  step mean      {mean * 1e3:7.2f} ms  ({tok / mean:,.0f} tok/s)   "
          f"best {best * 1e3:7.2f} ms ({tok / best:,.0f} tok/s)")
    if args.profile:
        acts = [torch.profiler.ProfilerActivity.CPU]
        if on_tpu:
            tpu_activity = getattr(torch.profiler.ProfilerActivity, "TPU", None)
            if tpu_activity is None:
                tpu_activity = getattr(torch.profiler.ProfilerActivity, "PrivateUse1", None)
            if tpu_activity is not None:
                acts.append(tpu_activity)
        with torch.profiler.profile(activities=acts) as prof:
            for _ in range(5):
                step()
        sort_key = "self_cpu_time_total"
        if on_tpu:
            sample_events = prof.key_averages()
            for candidate in ("self_device_time_total", "self_tpu_time_total",
                              "self_privateuse1_time_total", "device_time_total"):
                if any(getattr(evt, candidate, 0) > 0 for evt in sample_events):
                    sort_key = candidate
                    break
        print(prof.key_averages().table(sort_by=sort_key, row_limit=12))


if __name__ == "__main__":
    main()
