# Author: kelexine <https://github.com/kelexine>
import numpy as np
import pytest
import torch

from quip.config import QuipConfig
from quip.model import build_model
from quip.train.batching import IGNORE, Batcher, assistant_targets
from quip.train.loop import TrainArgs, train

TINY = QuipConfig(vocab_size=64, d_emb=32, d_model=32, n_unique_layers=2, n_loops=1, d_ff=32)


def test_formula_matches_torch():
    for cfg in (QuipConfig(), TINY):
        assert sum(p.numel() for p in build_model(cfg).parameters()) == cfg.num_parameters()


def test_sft_mask():
    #                 u  x  a  t   r  9  a  y   e  u  z
    window = np.array([3, 10, 4, 5, 6, 9, 4, 11, 2, 3, 12])
    n = IGNORE
    # Note: index 8 (input=<|e|>) must NOT supervise the next conversation's <|u|>
    assert assistant_targets(window).tolist() == [n, n, 5, 6, n, n, 11, 2, n, n]


def test_sft_single_doc_packing(tmp_path):
    doc1 = np.array([3, 10, 4, 11, 2], dtype="<u2")
    doc2 = np.array([3, 20, 21, 4, 22, 23, 2], dtype="<u2")
    stream = np.concatenate([doc1, doc2] * 20)
    p = tmp_path / "sft.bin"
    stream.tofile(p)
    xs, ys = Batcher(p, seq_len=32, batch_size=8, seed=1, sft=True).get(0)
    assert xs.shape == (8, 32) and ys.shape == (8, 32)
    for row_x, row_y in zip(xs, ys):
        # Every row starts cleanly at <|u|> (id 3), contains exactly one <|e|> (id 2), and pads with 0
        assert row_x[0] == 3
        end_positions = np.flatnonzero(row_x == 2)
        assert len(end_positions) == 1
        end = int(end_positions[0])
        assert np.all(row_x[end + 1:] == 0)
        assert np.all(row_y[end:] == IGNORE)


def make_args(tmp_path, out, **kw):
    ids = np.tile(np.array([3, 10, 11, 4, 12, 13, 2], dtype="<u2"), 200)
    for split in ("train", "val"):
        ids.tofile(tmp_path / f"{split}.bin")
    base = dict(steps=8, batch_size=2, seq_len=32, warmup=2, qat_start=4, eval_every=4,
                eval_batches=2, log_every=4, lr=1e-2, muon_lr=2e-2)
    return TrainArgs(data=tmp_path, out=tmp_path / out, **{**base, **kw})


def weights(path):
    return torch.load(path / "last.pt", weights_only=True)["model"]


def test_resume_is_exact(tmp_path, monkeypatch):
    train(make_args(tmp_path, "full"), TINY)
    # interrupt after step 3 the way a time limit would
    import quip.train.loop as loop
    real = loop.time.monotonic
    clock = {"n": 0}

    def fake():
        clock["n"] += 1
        return 0.0 if clock["n"] <= 4 else 1e9

    monkeypatch.setattr(loop.time, "monotonic", fake)
    assert train(make_args(tmp_path, "part"), TINY)["step"] == 3
    monkeypatch.setattr(loop.time, "monotonic", real)
    assert train(make_args(tmp_path, "part"), TINY)["step"] == 8
    full, part = weights(tmp_path / "full"), weights(tmp_path / "part")
    assert all(torch.allclose(full[k], part[k]) for k in full)


def test_loss_falls_and_finetune_starts_from_weights(tmp_path):
    first = train(make_args(tmp_path, "a", steps=4, qat_start=0), TINY)
    result = train(make_args(tmp_path, "b", steps=40, qat_start=0, sft=True,
                             init=tmp_path / "a/last.pt"), TINY)
    assert result["val"] < first["val"] and (tmp_path / "b/best.pt").exists()


def test_rejects_wrong_config_and_length(tmp_path):
    train(make_args(tmp_path, "a", steps=1), TINY)
    with pytest.raises(ValueError, match="different model"):
        train(make_args(tmp_path, "a"), QuipConfig())
    with pytest.raises(ValueError, match="seq_len"):
        train(make_args(tmp_path, "c", seq_len=40), TINY)
