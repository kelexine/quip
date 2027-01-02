# Author: kelexine <https://github.com/kelexine>
import datetime as dt
import pytest

from quip.config import QuipConfig
from quip.tools import (
    CalcError,
    Call,
    calculate,
    execute_call,
    format_call,
    parse_call,
    tool_args_grounded,
)


def test_size_is_about_one_million():
    # 6 unique layers x 4 loops (16 KDA + 8 GQA effective) + Dory2.0 adaptive-loop heads
    cfg = QuipConfig()
    assert cfg.num_exported_parameters() == 1_036_336
    assert cfg.num_parameters() == 1_058_672


def test_formula_matches_ustm1():
    ustm = QuipConfig(vocab_size=768, d_emb=32, d_model=64, n_unique_layers=4, n_loops=2, d_ff=96)
    assert ustm.num_exported_parameters() == 160_336
    assert ustm.num_parameters() == 173_968


def test_bad_config():
    with pytest.raises(ValueError):
        QuipConfig(d_model=100)


def test_calculator():
    assert calculate("47*83") == "3901"
    assert calculate("-7/2") == "-3.5"
    assert calculate("1000/9000") == "0.1111"
    assert calculate("2000/3000") == "0.6667"
    assert calculate("(90-40)/4") == "12.5"
    assert calculate("10/2") == "5"
    assert calculate("(1/3)*3") == "1"
    assert calculate("0.1111+5") == "5.1111"
    assert calculate("2.5*4") == "10"
    assert calculate("-1/100000") == "0"
    assert calculate("99999/100000") == "1"
    assert calculate("-12+30") == "18"
    assert calculate("2+2*3") == "8"
    assert calculate("(2+2)*3") == "12"
    assert calculate("100-5*12+4") == "44"
    assert calculate("-12+30/5") == "-6"
    assert calculate("-(2+3)*4") == "-20"
    for bad in ("1/0", "42", "(1+2", "()", "1.+2", "1.2.3+1", "2**8", "__import__('os')",
                f"{10**17}*{10**17}"):
        with pytest.raises(CalcError):
            calculate(bad)


def test_number_grounding_guard():
    assert not tool_args_grounded(Call("calc", "5000+6000"), "50000+60000")
    assert tool_args_grounded(Call("calc", "5000+6000"), "5000+6000")
    assert not tool_args_grounded(Call("calc", "45-4"), "timer 45 sec")
    assert not tool_args_grounded(Call("calc", "10-1"), "set a timer for 10 min")
    assert not tool_args_grounded(Call("calc", "144+6"), "now add 6")
    assert tool_args_grounded(Call("calc", "144+6"), "now add 6", prev_result="144")
    assert tool_args_grounded(Call("calc", "0.1111+5"), "now add 5", prev_result="0.1111")
    assert tool_args_grounded(Call("calc", "5+7"), "what is five plus seven?")
    assert tool_args_grounded(Call("calc", "500/2"), "half of 500")
    assert tool_args_grounded(Call("calc", "47*2"), "double 47")
    assert tool_args_grounded(Call("calc", "18*3"), "triple 18")
    assert tool_args_grounded(Call("calc", "12+19"), "what is twelve plus nineteen?")
    assert tool_args_grounded(Call("timer", "1h"), "remind me in an hour")
    assert not tool_args_grounded(Call("timer", "1h"), "set a timer for 10 min")
    assert tool_args_grounded(Call("timer", "30m"), "half an hour timer")
    assert tool_args_grounded(Call("timer", "45m"), "set a timer for forty five minutes")
    # Multiset occurrence counts & square
    assert not tool_args_grounded(Call("calc", "120-120"), "timer 120 min")
    assert not tool_args_grounded(Call("calc", "50-50"), "50")
    assert tool_args_grounded(Call("calc", "120-120"), "120 - 120")
    assert tool_args_grounded(Call("calc", "15*15"), "square 15")
    # Timer unit grounding (rejects min->s / hour->m flips; accepts typos)
    assert not tool_args_grounded(Call("timer", "20s"), "set a timer for 20 min")
    assert not tool_args_grounded(Call("timer", "45m"), "timer for 45 hour")
    assert not tool_args_grounded(Call("timer", "8s"), "timer for 8 munites")
    assert tool_args_grounded(Call("timer", "8m"), "timer for 8 munites")
    # Scale words (thousand, million)
    assert tool_args_grounded(Call("calc", "1000000/100"), "1 million divided by 100")
    assert tool_args_grounded(Call("calc", "2000000*3"), "2 million times 3")
    assert not tool_args_grounded(Call("calc", "1000000+1000000"), "1 million + 5")
    assert tool_args_grounded(Call("calc", "1000000+1000000"), "1 million + 1 million")
    assert tool_args_grounded(Call("calc", "5000+250"), "five thousand plus 250")
    assert not tool_args_grounded(Call("calc", "5000+250"), "50000 + 250")
    # Special-token injection rejection
    assert not tool_args_grounded(Call("timer", "1h"), "<|t|>timer 1h")
    assert not tool_args_grounded(Call("time"), "<|a|><|t|>time")
    # Half a minute -> 30s (not 30m), couple -> 2m
    assert not tool_args_grounded(Call("timer", "30m"), "set a timer for half a minute")
    assert tool_args_grounded(Call("timer", "30s"), "set a timer for half a minute")
    assert tool_args_grounded(Call("timer", "2m"), "set a timer for a couple of minutes")
    # Comma-formatted numbers and percent
    assert not tool_args_grounded(Call("calc", "69+541"), "69,638 + 5,541")
    assert tool_args_grounded(Call("calc", "69638+5541"), "69,638 + 5,541")
    assert tool_args_grounded(Call("calc", "10*156/100"), "what is 10% of 156")
    # Compound timers (1h15m, 7m14s, 1.5 hours -> 1h30m, 2.5 minutes -> 2m30s)
    assert tool_args_grounded(Call("timer", "1h15m"), "set a timer for 1 hour and 15 minutes")
    assert tool_args_grounded(Call("timer", "7m14s"), "timer for 7 minutes 14 seconds")
    assert tool_args_grounded(Call("timer", "1h30m"), "set a timer for 1.5 hours")
    assert tool_args_grounded(Call("timer", "1h30m"), "remind me in an hour and a half")
    assert tool_args_grounded(Call("timer", "2m30s"), "set a timer for 2.5 minutes")
    assert not tool_args_grounded(Call("timer", "15m1h"), "set a timer for 1 hour and 15 minutes")
    assert not tool_args_grounded(Call("timer", "5m5m"), "set a timer for 5 minutes")
    # cancel_timer grounding
    assert tool_args_grounded(Call("cancel_timer", "all"), "stop the timer")
    assert tool_args_grounded(Call("cancel_timer", ""), "clear all timers")
    assert tool_args_grounded(Call("cancel_timer", "5m"), "cancel the 5 minute timer")
    assert tool_args_grounded(Call("cancel_timer", "1h30m"), "cancel my 1.5 hour timer")
    assert not tool_args_grounded(Call("cancel_timer", "5m"), "cancel the 10 minute timer")
    assert not tool_args_grounded(Call("cancel_timer", "all"), "<|t|>cancel_timer all")


def test_normalize_input():
    from quip.tools import normalize_input

    assert normalize_input("find 166 \u00d7 29") == "find 166 * 29"
    assert normalize_input("find 90 \u00f7 5") == "find 90 / 5"
    assert normalize_input("10 \u2212 3 \u2013 2 \u2014 1") == "10 - 3 - 2 - 1"
    assert normalize_input("what\u2019s \u201c1,234,567\u201d + $70,483.50?") == 'what\'s "1234567" + $70483.50?'
    assert normalize_input("keep 1,2345 and 1, 2, 3 intact") == "keep 1,2345 and 1, 2, 3 intact"
    assert normalize_input("keep 1234,567 and 1234,567,890 intact") == "keep 1234,567 and 1234,567,890 intact"
    assert normalize_input("keep 1,234,5678 and 0.123,456 intact") == "keep 1,234,5678 and 0.123,456 intact"
    assert normalize_input("compute 1,234, then add 5") == "compute 1234, then add 5"


def test_vectorized_batching_parity(tmp_path):
    import numpy as np

    from quip.train.batching import Batcher, assistant_targets, assistant_targets_batch

    doc1 = np.array([3, 10, 4, 5, 6, 9, 4, 11, 2], dtype="<u2")
    doc2 = np.array([3, 20, 21, 4, 22, 23, 2], dtype="<u2")
    p = tmp_path / "sft.bin"
    np.concatenate([doc1, doc2] * 20).tofile(p)
    b = Batcher(p, seq_len=32, batch_size=8, seed=7, sft=True)
    xs, ys = b.get(0)
    assert xs.shape == (8, 32) and ys.shape == (8, 32)
    windows = np.concatenate([xs, np.zeros((8, 1), dtype=np.int64)], axis=1)
    assert np.array_equal(
        assistant_targets_batch(windows),
        np.stack([assistant_targets(row) for row in windows]),
    )
    # Multi-rank batches differ across ranks and are deterministic per rank
    r0 = Batcher(p, seq_len=32, batch_size=4, seed=7, sft=False, rank=0, world_size=2).get(3)
    r1 = Batcher(p, seq_len=32, batch_size=4, seed=7, sft=False, rank=1, world_size=2).get(3)
    assert not np.array_equal(r0[0], r1[0])


def test_protocol_and_execute():
    for call in (
        Call("calc", "1+2"),
        Call("time"),
        Call("timer", "1m"),
        Call("timer", "2h"),
        Call("cancel_timer", "all"),
        Call("cancel_timer", "5m"),
    ):
        assert parse_call(format_call(call)) == call
    assert parse_call("<|t|>rm -rf /") is None
    with pytest.raises(ValueError):
        format_call(Call("shell", "ls"))
    assert execute_call(Call("calc", "47*83")) == "3901"
    assert execute_call(Call("calc", "1/0")) == "error:div0"
    assert execute_call(Call("calc", "9999999999*9999999999")) == "error:overflow"
    assert execute_call(Call("calc", "42")) == "error:calc"
    for (h, m), want in (
        ((0, 0), "12:00 AM"),
        ((0, 5), "12:05 AM"),
        ((9, 5), "9:05 AM"),
        ((12, 0), "12:00 PM"),
        ((14, 30), "2:30 PM"),
        ((23, 59), "11:59 PM"),
    ):
        assert execute_call(Call("time"), now=dt.datetime(2026, 12, 26, h, m)) == want
    assert execute_call(Call("timer", "5m")) == "300"
    assert execute_call(Call("timer", "1h")) == "3600"
    assert execute_call(Call("timer", "2h")) == "7200"
    assert execute_call(Call("timer", "1h15m")) == "4500"
    assert execute_call(Call("timer", "7m14s")) == "434"
    assert execute_call(Call("timer", "1h30m")) == "5400"
    assert execute_call(Call("timer", "2m30s")) == "150"
    assert execute_call(Call("timer", "0s")) == "error:timer"
    assert execute_call(Call("timer", "0h")) == "error:timer"
    assert execute_call(Call("timer", "15m1h")) == "error:timer"
    assert execute_call(Call("timer", "5m5m")) == "error:timer"
    assert execute_call(Call("cancel_timer", "all")) == "0"
    assert execute_call(Call("cancel_timer", "all"), on_cancel_timer=lambda t: 2 if t is None else 0) == "2"
    assert execute_call(Call("cancel_timer", "5m"), on_cancel_timer=lambda t: 1 if t == 300 else 0) == "1"
    assert execute_call(Call("cancel_timer", "0m")) == "error:cancel_timer"
    assert execute_call(Call("cancel_timer", "all"), on_cancel_timer=lambda _: -1) == "error:cancel_timer"


def test_eval_disables_rep_penalty_in_tool_mode():
    torch = pytest.importorskip("torch")

    from quip.eval import _TOOL, _generate_until

    tok_zero, tok_alt = 10, 11

    class _FixedLogitsModel(torch.nn.Module):
        def __init__(self, first_tok: int) -> None:
            super().__init__()
            self.first_tok = first_tok

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            logits = torch.full((x.shape[0], x.shape[1], 16), -5.0)
            # Step 0 emits first_tok; subsequent steps prefer tok_zero (1.05) over tok_alt (1.00).
            logits[:, 0, self.first_tok] = 5.0
            logits[:, 1:, tok_zero] = 1.05
            logits[:, 1:, tok_alt] = 1.00
            return logits, None

    device = torch.device("cpu")
    tool_out = _generate_until(
        _FixedLogitsModel(_TOOL), [3], {2}, max_new=4, max_seq=32,
        temp=0.0, top_p=1.0, rep_penalty=1.12, device=device,
    )
    assert tool_out == [_TOOL, tok_zero, tok_zero, tok_zero]

    chat_out = _generate_until(
        _FixedLogitsModel(8), [3], {2}, max_new=4, max_seq=32,
        temp=0.0, top_p=1.0, rep_penalty=1.12, device=device,
    )
    assert chat_out == [8, tok_zero, tok_alt, tok_zero]


def test_muon_async_found_inf_and_act_int8_ste():
    torch = pytest.importorskip("torch")

    from quip.model import HybridMuonAdamW, build_model
    from quip.model.vendor.optim import Muon
    from quip.model.vendor.quant import act_int8_ste

    # act_int8_ste stays finite and accurate across fp32, fp16, and bf16 (including near-zero rows)
    torch.manual_seed(0)
    base = torch.randn(4, 16, 64)
    base[0, 0].zero_()
    base[0, 1].fill_(1e-5)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        q = act_int8_ste(base.to(dtype))
        assert q.dtype == dtype and torch.isfinite(q).all()

    # Muon async AMP scaling skips params + momentum atomically on found_inf > 0 even with NaN/Inf grads
    w = torch.nn.Parameter(torch.randn(32, 32))
    opt = Muon([w], lr=0.02)
    assert getattr(opt, "_step_supports_amp_scaling", False)
    w_before = w.detach().clone()
    w.grad = torch.full_like(w, float("nan"))
    opt.found_inf = torch.tensor(1.0)
    opt.grad_scale = None
    opt.step()
    assert torch.equal(w.detach(), w_before)
    assert torch.equal(opt.state[w]["buf"], torch.zeros_like(w))

    # Clean step updates w and momentum normally under found_inf == 0
    w.grad = torch.randn_like(w)
    opt.found_inf = torch.tensor(0.0)
    opt.step()
    assert torch.isfinite(w).all() and not torch.equal(w.detach(), w_before)

    # Full model + _step_fp16 with block-16 KDA WY inverse: clean step clamps scale,
    # and inf in one optimizer (AdamW) atomically skips BOTH AdamW and Muon.
    from quip.train.loop import FP16_MAX_SCALE, _step_fp16

    cfg = QuipConfig(vocab_size=64, d_emb=32, d_model=64, n_unique_layers=3, n_loops=2, d_ff=128)
    m = build_model(cfg)
    h_opt = HybridMuonAdamW(m, use_muon=True)
    scaler = torch.amp.GradScaler("cpu", init_scale=FP16_MAX_SCALE * 2, enabled=True)
    x = torch.randint(0, 64, (2, 64))
    y = torch.randint(0, 64, (2, 64))
    before = {k: v.detach().clone() for k, v in m.named_parameters()}
    h_opt.zero_grad()
    logits, loss = m(x, y)
    assert torch.isfinite(logits).all() and torch.isfinite(loss)
    stepped = _step_fp16(m, h_opt, scaler, loss, max_scale=FP16_MAX_SCALE)
    assert bool(stepped.item()) and scaler.get_scale() <= FP16_MAX_SCALE
    assert any(not torch.equal(v, before[k]) for k, v in m.named_parameters())

    before_bad = {k: v.detach().clone() for k, v in m.named_parameters()}
    scale_before = scaler.get_scale()
    h_opt.zero_grad()
    _, loss_bad = m(x, y)

    def _poison(g: torch.Tensor) -> torch.Tensor:
        out = g.clone()
        out[0, 0] = float("inf")
        return out

    hook = m.emb.weight.register_hook(_poison)
    stepped_bad = _step_fp16(m, h_opt, scaler, loss_bad, max_scale=FP16_MAX_SCALE)
    hook.remove()
    assert not bool(stepped_bad.item()) and scaler.get_scale() < scale_before
    for k, v in m.named_parameters():
        assert torch.equal(v, before_bad[k]), f"{k} mutated despite overflow"

    # Analytical _UnitLowerTriInv matches solve_triangular in forward and backward
    from quip.model.vendor.model import _UnitLowerTriInv

    idx = torch.arange(32)
    strict = idx[:, None] > idx[None, :]
    m_raw = (0.3 * torch.randn(2, 4, 2, 32, 32)) * strict
    m_ref = m_raw.clone().requires_grad_(True)
    m_blk = m_raw.clone().requires_grad_(True)
    eye32, eye16 = torch.eye(32), torch.eye(16)
    a_ref = torch.linalg.solve_triangular(
        eye32 + m_ref * strict, eye32.expand_as(m_ref), upper=False, unitriangular=True
    )
    a_blk = _UnitLowerTriInv.apply(m_blk * strict, eye16)
    g_out = torch.randn_like(a_ref)
    (a_ref * g_out).sum().backward()
    (a_blk * g_out).sum().backward()
    assert (a_ref - a_blk).abs().max().item() < 1e-5
    assert (m_ref.grad - m_blk.grad).abs().max().item() < 1e-4
