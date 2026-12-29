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


def test_compiled_fp16_kda_and_mhc_stay_finite():
    """Regression: torch.compile + outer fp16 autocast silently downcast KDA backward bmm
    to fp16 (driving GradScaler scale to 0.0), and fp16 mHC scalar mixing overflowed on
    converged weights. _AmpModule + fp32 residual streams must keep scale=65536 and 0 skips."""
    from quip.model import HybridMuonAdamW, set_qat_enabled
    from quip.train.loop import _AmpModule

    cfg = QuipConfig(vocab_size=64, d_emb=32, d_model=32, n_unique_layers=2, n_loops=2, d_ff=32)
    torch.manual_seed(0)
    raw = build_model(cfg)
    with torch.no_grad():
        # Stress mHC/residual dynamic range similar to bf16-pretrained checkpoints
        for p in raw.passes:
            p.mhc_p.fill_(6.0)
            p.mhc_out.fill_(1.5)
    set_qat_enabled(raw, True)
    init_state = {k: v.clone() for k, v in raw.state_dict().items()}

    model = torch.compile(_AmpModule(raw, "cpu", torch.float16), backend="aot_eager")
    opt = HybridMuonAdamW(raw, adam_lr=1e-3, muon_lr=5e-3, weight_decay=0.01, use_muon=True)
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    x = torch.randint(0, 64, (4, 32))
    y = torch.randint(0, 64, (4, 32))

    skipped = 0
    for _ in range(6):
        opt.zero_grad()
        logits, _ = model(x)
        loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), y.flatten())
        scaler.scale(loss).backward()
        for o in opt.optimizers:
            scaler.unscale_(o)
        total_norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        if torch.isfinite(total_norm):
            for o in opt.optimizers:
                scaler.step(o)
        else:
            skipped += 1
        scaler.update()

    assert skipped == 0
    assert scaler.get_scale() == 65536.0
    assert all(torch.isfinite(p).all() for p in raw.parameters())
    # Verify both AdamW and Muon parameter groups actually updated
    adam_changed = any(
        not torch.equal(raw.state_dict()[k], init_state[k])
        for k, p in raw.named_parameters()
        if p.ndim < 2 or "emb" in k or min(p.shape) < 16
    )
    muon_changed = any(
        not torch.equal(raw.state_dict()[k], init_state[k])
        for k, p in raw.named_parameters()
        if p.ndim == 2 and "emb" not in k and min(p.shape) >= 16
    )
    assert adam_changed and muon_changed


def test_train_fails_fast_on_persistent_nonfinite_grads(tmp_path, monkeypatch):
    """If grads stay non-finite for 50 consecutive steps, train() must raise instead of
    silently burning the entire step budget with zero weight updates."""
    import quip.train.loop as loop

    orig_clip = torch.nn.utils.clip_grad_norm_

    def fake_nan_clip(params, max_norm):
        orig_clip(params, max_norm)
        return torch.tensor(float("nan"))

    monkeypatch.setattr(loop.torch.nn.utils, "clip_grad_norm_", fake_nan_clip)
    args = make_args(tmp_path, "nan_run", steps=60, eval_every=60, log_every=60)
    with pytest.raises(RuntimeError, match="skipped 50 times in a row"):
        train(args, TINY)


def test_fp16_step_prevents_cross_optimizer_nan_poisoning_and_caps_scale():
    """Regression: when one optimizer (e.g. Muon) hits a NaN grad under fp16 GradScaler while
    AdamW is finite, global clip_grad_norm_ poisons AdamW's grads with NaN after unscale_.
    _step_fp16 must skip BOTH optimizers, keep all weights finite, and cap scale <= FP16_MAX_SCALE."""
    from quip.model import HybridMuonAdamW
    from quip.train.loop import FP16_MAX_SCALE, _clamp_scaler_state, _step_fp16

    torch.manual_seed(0)
    raw = build_model(TINY)
    opt = HybridMuonAdamW(raw, adam_lr=1e-3, muon_lr=5e-3, weight_decay=0.01, use_muon=True)
    assert len(opt.optimizers) == 2

    # 1. Scale capping on checkpoint resume (before lazy _scale tensor initialization)
    scaler = torch.amp.GradScaler("cpu", init_scale=FP16_MAX_SCALE, growth_interval=1, enabled=True)
    saved = {**scaler.state_dict(), "scale": float(2**21)}
    scaler.load_state_dict(_clamp_scaler_state(saved))
    assert scaler.get_scale() == FP16_MAX_SCALE

    # 2. Inject NaN into a single Muon weight's gradient during backward; AdamW grads stay finite
    init_state = {k: v.clone() for k, v in raw.state_dict().items()}
    muon_param = opt.optimizers[1].param_groups[0]["params"][0]
    hook = muon_param.register_hook(lambda g: torch.full_like(g, float("nan")))
    try:
        x = torch.randint(0, TINY.vocab_size, (2, 32))
        y = torch.randint(0, TINY.vocab_size, (2, 32))
        opt.zero_grad()
        logits, _ = raw(x)
        loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), y.flatten())
        stepped = _step_fp16(raw, opt, scaler, loss)
    finally:
        hook.remove()

    assert not stepped
    assert scaler.get_scale() == FP16_MAX_SCALE / 2
    for k, v in raw.state_dict().items():
        assert torch.isfinite(v).all(), f"weight {k} poisoned with non-finite values"
        assert torch.equal(v, init_state[k]), f"weight {k} stepped despite non-finite global norm"

    # 3. Clean step recovers and never exceeds FP16_MAX_SCALE even with growth_interval=1
    for _ in range(4):
        opt.zero_grad()
        logits, _ = raw(x)
        loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), y.flatten())
        assert _step_fp16(raw, opt, scaler, loss)
    assert scaler.get_scale() <= FP16_MAX_SCALE
