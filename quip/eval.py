# Author: kelexine <https://github.com/kelexine>
"""Evaluate Quip-1M tool-calling accuracy and chat interactively in native W4A8 MXFP4 mode.
python -m quip.eval --ckpt sft/best.pt --tokenizer data/tokenizer.json"""
from __future__ import annotations

import argparse
import datetime as dt
import threading
from collections.abc import Callable
from pathlib import Path

import torch
from tokenizers import Tokenizer

from quip.config import QuipConfig
from quip.model import build_model, set_qat_enabled
from quip.tools import (
    SPECIALS,
    Call,
    execute_call,
    normalize_input,
    parse_call,
    tool_args_grounded,
    tool_error_for,
)

_PAD, _BOS, _END, _USER, _ASST, _TOOL, _RES = range(len(SPECIALS))

EVAL_SUITE: tuple[tuple[str, Call | None], ...] = (
    # Infix arithmetic & edge cases
    ("what is 47 times 83?", Call("calc", "47*83")),
    ("123 + 456", Call("calc", "123+456")),
    ("compute -12 plus 30", Call("calc", "-12+30")),
    ("9 * 1234", Call("calc", "9*1234")),
    ("what is 10 divided by 0?", Call("calc", "10/0")),
    # Prefix-verb arithmetic (including reversed operand order for subtract)
    ("add 15 and 28", Call("calc", "15+28")),
    ("subtract 5 from 20", Call("calc", "20-5")),
    ("multiply 12 by 9", Call("calc", "12*9")),
    ("divide 100 by 4", Call("calc", "100/4")),
    # Multi-op precedence & parenthesized arithmetic
    ("what is 2 + 2 * 3?", Call("calc", "2+2*3")),
    ("compute (10 + 5) * 4", Call("calc", "(10+5)*4")),
    # Time
    ("what time is it?", Call("time", "")),
    # Timers: seconds, minutes, hours, and natural-language durations
    ("set a timer for 5 minutes", Call("timer", "5m")),
    ("timer 30 seconds please", Call("timer", "30s")),
    ("set a timer for 2 hours", Call("timer", "2h")),
    ("remind me in an hour", Call("timer", "1h")),
    ("half an hour timer", Call("timer", "30m")),
    # Cancel timers
    ("cancel the timer", Call("cancel_timer", "all")),
    ("cancel the 5 minute timer", Call("cancel_timer", "5m")),
    # Chat & OOD banter (must NOT invoke tools or leak polite SODA apologies)
    ("hi", None),
    ("who won the world cup", None),
    ("why are you so rude?", None),
    ("do you like pizza?", None),
    ("I am tired today", None),
)

MULTI_TURN_SUITE: tuple[tuple[tuple[str, Call | None], ...], ...] = (
    (
        ("what is 12 * 12?", Call("calc", "12*12")),
        ("now add 6", Call("calc", "144+6")),
    ),
    (
        ("set a timer for 5 minutes", Call("timer", "5m")),
        ("cancel the 5 minute timer", Call("cancel_timer", "5m")),
    ),
)


def load_checkpoint(ckpt: Path, device: torch.device) -> tuple[torch.nn.Module, QuipConfig]:
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    cfg = QuipConfig(**state["config"])
    model = build_model(cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    set_qat_enabled(model, True)
    return model, cfg


@torch.no_grad()
def _next_logits(model: torch.nn.Module, ids: list[int], max_seq: int,
                 device: torch.device, n_loops: int | None = None) -> torch.Tensor:
    cur = ids[-max_seq:]
    pad_len = ((len(cur) + 31) // 32) * 32
    if pad_len > max_seq:
        cur = cur[-(max_seq - 31):]
        pad_len = max_seq
    inp = cur + [_PAD] * (pad_len - len(cur))
    x = torch.tensor([inp], dtype=torch.long, device=device)
    logits, _ = model(x) if n_loops is None else model(x, n_loops_override=n_loops)
    return logits[0, len(cur) - 1].float()


def _sample(logits: torch.Tensor, history: list[int], temp: float, top_p: float,
            rep_penalty: float) -> int:
    scores = logits.clone()
    scores[_PAD] = -1e9
    scores[_BOS] = -1e9
    if rep_penalty > 1.0 and history:
        for tid in set(history[-24:]):
            scores[tid] = scores[tid] / rep_penalty if scores[tid] > 0 else scores[tid] * rep_penalty
    if temp <= 0.0:
        return int(scores.argmax().item())
    probs = torch.softmax(scores / temp, dim=-1)
    sp, si = torch.sort(probs, descending=True)
    cum = torch.cumsum(sp, dim=-1)
    keep = (cum - sp) <= top_p
    keep[0] = True
    sp = sp[keep]
    si = si[keep]
    sp = sp / sp.sum()
    return int(si[torch.multinomial(sp, 1).item()].item())


def _generate_until(model: torch.nn.Module, ids: list[int], stops: set[int], max_new: int,
                    max_seq: int, temp: float, top_p: float, rep_penalty: float,
                    device: torch.device, n_loops: int | None = None) -> list[int]:
    out: list[int] = []
    for _ in range(max_new):
        if len(ids) >= max_seq:
            break
        # Tool-call args must be copied verbatim; a penalty on repeated digits drops zeros.
        eff_rep = 1.0 if (out and out[0] == _TOOL) else rep_penalty
        nxt = _sample(_next_logits(model, ids, max_seq, device, n_loops=n_loops), out, temp, top_p, eff_rep)
        if nxt in stops:
            break
        out.append(nxt)
        ids.append(nxt)
    return out


def run_turn(model: torch.nn.Module, tok: Tokenizer, history: list[int], prompt: str,
             max_seq: int = 512, max_new: int = 48, temp: float = 0.0, top_p: float = 0.85,
             rep_penalty: float = 1.12, device: torch.device = torch.device("cpu"),
             now: dt.datetime | None = None,
             on_timer: Callable[[int], bool | None] | None = None,
             on_cancel_timer: Callable[[int | None], int | None] | None = None,
             prev_result: str | None = None,
             n_loops: int | None = None) -> tuple[Call | None, str | None, str]:
    """Run one turn with automatic single-step tool execution.
    Does NOT append <|e|> between turns so multi-turn history matches training format."""
    norm = normalize_input(prompt)
    # Break any `<|` control-token prefix so user prompts cannot inject special token IDs.
    enc = tok.encode(norm.replace("<|", "< |")).ids
    if len(history) + len(enc) + max_new + 24 > max_seq:
        history.clear()
    history.append(_USER)
    history.extend(enc)
    history.append(_ASST)

    first = _generate_until(model, history, {_END, _USER, _RES}, max_new, max_seq,
                            temp, top_p, rep_penalty, device, n_loops=n_loops)
    call: Call | None = None
    result: str | None = None
    if first and first[0] == _TOOL:
        raw = tok.decode(first, skip_special_tokens=False)
        call = parse_call(raw)
        if call and tool_args_grounded(call, norm, prev_result=prev_result):
            result = execute_call(
                call, now=now, on_timer=on_timer, on_cancel_timer=on_cancel_timer
            )
        else:
            result = tool_error_for(call.name if call else None)
        history.append(_RES)
        history.extend(tok.encode(result).ids)
        history.append(_ASST)
        reply_ids = _generate_until(model, history, {_END, _USER}, max_new, max_seq,
                                    temp, top_p, rep_penalty, device, n_loops=n_loops)
        reply = tok.decode(reply_ids, skip_special_tokens=True).strip()
    else:
        reply = tok.decode(first, skip_special_tokens=True).strip()
    return call, result, reply


def run_suite(model: torch.nn.Module, tok: Tokenizer, cfg: QuipConfig,
              device: torch.device, n_loops: int | None = None) -> dict[str, int]:
    fixed_now = dt.datetime(2026, 12, 26, 14, 30)
    passed = 0
    total = len(EVAL_SUITE)
    for prompt, expected in EVAL_SUITE:
        call, result, reply = run_turn(model, tok, [], prompt, max_seq=cfg.max_seq_len,
                                       temp=0.0, device=device, now=fixed_now, n_loops=n_loops)
        ok = (call == expected)
        if ok and result is not None and not result.startswith("error"):
            ok = result in reply
        passed += int(ok)
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {prompt!r} -> call={call} res={result!r} reply={reply!r}")
    for conv_idx, turns in enumerate(MULTI_TURN_SUITE, 1):
        history: list[int] = []
        last_calc: str | None = None
        conv_timers: list[int] = []

        def _add_timer(secs: int, buf: list[int] = conv_timers) -> bool:
            buf.append(secs)
            return True

        def _cancel_timer(target: int | None, buf: list[int] = conv_timers) -> int:
            if target is None:
                removed = len(buf)
                buf.clear()
                return removed
            kept = [s for s in buf if s != target]
            removed = len(buf) - len(kept)
            buf[:] = kept
            return removed

        for turn_idx, (prompt, expected) in enumerate(turns, 1):
            total += 1
            call, result, reply = run_turn(model, tok, history, prompt, max_seq=cfg.max_seq_len,
                                           temp=0.0, device=device, now=fixed_now,
                                           on_timer=_add_timer, on_cancel_timer=_cancel_timer,
                                           prev_result=last_calc, n_loops=n_loops)
            if call is not None:
                last_calc = result if (call.name == "calc" and result and not result.startswith("error")) else None
            ok = (call == expected)
            if ok and result is not None and not result.startswith("error"):
                ok = result in reply
            passed += int(ok)
            tag = "PASS" if ok else "FAIL"
            print(f"[{tag}] [MT{conv_idx}.{turn_idx}] {prompt!r} -> call={call} res={result!r} reply={reply!r}")
    print(f"Tool eval: {passed}/{total} exact")
    return {"passed": passed, "total": total}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--chat", action="store_true", help="interactive chat REPL instead of eval suite")
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--loops", type=int, default=None, help="override inference loop count (1..n_loops)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint(args.ckpt, device)
    if args.loops is not None and not 1 <= args.loops <= cfg.n_loops:
        ap.error(f"--loops must be in 1..{cfg.n_loops}")
    tok = Tokenizer.from_file(str(args.tokenizer))
    if not args.chat:
        run_suite(model, tok, cfg, device, n_loops=args.loops)
        return

    active_timers: list[tuple[int, threading.Timer]] = []

    def schedule_timer(secs: int) -> bool:
        def ring() -> None:
            print(f"\n\a[timer done: {secs}s]\nYou: ", end="", flush=True)

        t = threading.Timer(secs, ring)
        t.daemon = True
        t.start()
        active_timers.append((secs, t))
        return True

    def cancel_timer(target: int | None) -> int:
        live = [(s, t) for s, t in active_timers if t.is_alive()]
        removed = 0
        kept: list[tuple[int, threading.Timer]] = []
        for s, t in live:
            if target is None or s == target:
                t.cancel()
                removed += 1
            else:
                kept.append((s, t))
        active_timers[:] = kept
        return removed

    history: list[int] = []
    last_calc: str | None = None
    print("Quip-1M PyTorch chat (/reset, /quit)")
    try:
        while True:
            try:
                line = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line or line in ("/quit", "/exit"):
                if line:
                    break
                continue
            if line == "/reset":
                history.clear()
                last_calc = None
                print("(cleared)")
                continue
            call, res, reply = run_turn(model, tok, history, line, max_seq=cfg.max_seq_len,
                                        temp=args.temp, device=device, on_timer=schedule_timer,
                                        on_cancel_timer=cancel_timer, prev_result=last_calc,
                                        n_loops=args.loops)
            if call is not None:
                last_calc = res if (call.name == "calc" and res and not res.startswith("error")) else None
            if call:
                print(f"[tool: {call.name}({call.arg}) -> {res}]")
            print(f"Quip: {reply}")
    finally:
        for _, t in active_timers:
            t.cancel()


if __name__ == "__main__":
    main()
