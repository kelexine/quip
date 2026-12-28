# Author: kelexine <https://github.com/kelexine>
import datetime as dt
import pytest

from quip.config import QuipConfig
from quip.tools import CalcError, Call, calculate, execute_call, format_call, parse_call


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
    assert calculate("47*83") == 3901
    assert calculate("-7/2") == -3
    assert calculate("-12+30") == 18
    assert calculate("2+2*3") == 8
    assert calculate("(2+2)*3") == 12
    assert calculate("100-5*12+4") == 44
    assert calculate("-12+30/5") == -6
    assert calculate("-(2+3)*4") == -20
    for bad in ("1/0", "42", "(1+2", "()", "2**8", "__import__('os')", f"{10**17}*{10**17}"):
        with pytest.raises(CalcError):
            calculate(bad)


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
    assert execute_call(Call("timer", "0s")) == "error"
    assert execute_call(Call("timer", "0h")) == "error"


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
