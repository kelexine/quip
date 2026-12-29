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
    # 6 unique layers with %3 GQA cadence = 4 KDA + 2 GQA (8 KDA + 4 GQA effective)
    assert QuipConfig().num_parameters() == 1_008_116


def test_formula_matches_ustm1():
    ustm = QuipConfig(vocab_size=768, d_emb=32, d_model=64, n_unique_layers=4, d_ff=96)
    assert ustm.num_parameters() == 155_472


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
    for call in (Call("calc", "1+2"), Call("time"), Call("timer", "1m"), Call("timer", "2h")):
        assert parse_call(format_call(call)) == call
    assert parse_call("<|t|>rm -rf /") is None
    with pytest.raises(ValueError):
        format_call(Call("shell", "ls"))
    assert execute_call(Call("calc", "47*83")) == "3901"
    assert execute_call(Call("calc", "1/0")) == "error"
    assert execute_call(Call("time"), now=dt.datetime(2026, 12, 26, 9, 5)) == "09:05"
    assert execute_call(Call("timer", "5m")) == "300"
    assert execute_call(Call("timer", "1h")) == "3600"
    assert execute_call(Call("timer", "2h")) == "7200"
    assert execute_call(Call("timer", "1h15m")) == "4500"
    assert execute_call(Call("timer", "7m14s")) == "434"
    assert execute_call(Call("timer", "1h30m")) == "5400"
    assert execute_call(Call("timer", "2m30s")) == "150"
    assert execute_call(Call("timer", "0s")) == "error"
    assert execute_call(Call("timer", "0h")) == "error"
    assert execute_call(Call("timer", "15m1h")) == "error"
    assert execute_call(Call("timer", "5m5m")) == "error"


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
