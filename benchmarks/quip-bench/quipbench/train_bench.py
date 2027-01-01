# Author: kelexine <https://github.com/kelexine>
"""Steady-state training-step throughput for Quip-1M (forward, backward, optimizer, optional profiler)."""
from __future__ import annotations

import sys
import time

from .engines import REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def run_train_bench(
    batch: int = 128,
    seq: int = 256,
    steps: int = 30,
    warmup: int = 5,
    amp: str = "auto",
    compile_model: bool = False,
    compile_mode: str = "default",
    no_qat: bool = False,
    kda_bf16: bool = False,
    profile: bool = False,
) -> int:
    """Measure steady-state PyTorch forward/backward/optimizer ms/step and tok/s."""
    import torch

    from quip.config import QuipConfig
    from quip.model import HybridMuonAdamW, build_model, set_qat_enabled
    from quip.train import loop as train_loop

    cfg = QuipConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    if amp == "auto":
        dtype = None
        if cuda and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        elif cuda:
            dtype = torch.float16
    else:
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[amp]

    torch.manual_seed(0)
    raw = build_model(cfg).to(device)
    if kda_bf16:
        for layer in raw.layers:
            if hasattr(layer.attn, "kda_bf16_state"):
                layer.attn.kda_bf16_state = True
    set_qat_enabled(raw, not no_qat)
    opt = HybridMuonAdamW(
        raw,
        adam_lr=3e-3,
        muon_lr=2e-2,
        weight_decay=0.01,
        use_muon=True,
        compile_muon=bool(compile_model and cuda),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    model = train_loop._AmpModule(raw, device.type, dtype)
    if compile_model:
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        model = train_loop._compile(model, compile_mode)

    x = torch.randint(0, cfg.vocab_size, (batch, seq), device=device)
    y = torch.randint(0, cfg.vocab_size, (batch, seq), device=device)
    use_cudagraphs = cuda and compile_model and compile_mode in train_loop.CUDAGRAPH_MODES

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize()

    def step() -> dict[str, float]:
        sync()
        t0 = time.perf_counter()
        opt.zero_grad()
        if use_cudagraphs:
            torch.compiler.cudagraph_mark_step_begin()
        loss = model(x, y)
        sync()
        t1 = time.perf_counter()
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            sync()
            t2 = time.perf_counter()
            for o in opt.optimizers:
                scaler.unscale_(o)
            total_norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
            if bool(torch.isfinite(total_norm).item()):
                for o in opt.optimizers:
                    scaler.step(o)
            scaler.update()
            if scaler.get_scale() > train_loop.FP16_MAX_SCALE:
                scaler.update(train_loop.FP16_MAX_SCALE)
        else:
            loss.backward()
            sync()
            t2 = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
            opt.step()
        del loss
        sync()
        t3 = time.perf_counter()
        return {"forward": t1 - t0, "backward": t2 - t1, "opt": t3 - t2}

    for _ in range(warmup):
        step()
    totals: dict[str, float] = {}
    best = float("inf")
    for _ in range(steps):
        parts = step()
        best = min(best, sum(parts.values()))
        for k, v in parts.items():
            totals[k] = totals.get(k, 0.0) + v
    mean = sum(totals.values()) / steps
    label = f"{amp}/{dtype or 'fp32'} compile={compile_model}" + (
        f":{compile_mode}" if compile_model and compile_mode != "default" else ""
    )
    print(f"device={device} amp={label} batch={batch} seq={seq} qat={not no_qat}")
    for k, v in totals.items():
        print(f"  {k:14s} {v / steps * 1e3:7.2f} ms")
    tok = batch * seq
    print(
        f"  step mean      {mean * 1e3:7.2f} ms  ({tok / mean:,.0f} tok/s)   "
        f"best {best * 1e3:7.2f} ms ({tok / best:,.0f} tok/s)"
    )
    if profile:
        acts = [torch.profiler.ProfilerActivity.CPU]
        if cuda:
            acts.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=acts) as prof:
            for _ in range(5):
                step()
        sort_key = "self_cuda_time_total" if cuda else "self_cpu_time_total"
        print(prof.key_averages().table(sort_by=sort_key, row_limit=12))
    return 0
