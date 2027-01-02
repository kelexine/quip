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
    two_loop = QuipConfig(n_loops=2)
    ustm = QuipConfig(vocab_size=768, d_emb=32, d_model=64, n_unique_layers=4, n_loops=2, d_ff=96)
    for cfg in (QuipConfig(), two_loop, ustm, TINY):
        assert sum(p.numel() for p in build_model(cfg).parameters()) == cfg.num_parameters()


def test_adaptive_loop_zero_init_identity_and_bptt():
    """Zero-initialized Dory2.0 adaptive-loop heads must give bit-exact identical logits
    across all k in 1..K at init, route all loop heads to AdamW (not Muon), and propagate
    finite full-BPTT gradients to every executed parameter once non-zero."""
    from quip.model import HybridMuonAdamW

    cfg = QuipConfig(vocab_size=64, d_emb=32, d_model=32, n_unique_layers=2, n_loops=4, d_ff=32)
    torch.manual_seed(0)
    model = build_model(cfg)
    model.eval()
    x = torch.randint(0, cfg.vocab_size, (2, 32))

    with torch.no_grad():
        base_logits, _ = model(x, n_loops_override=1)
        for k in (2, 3, 4):
            lk, _ = model(x, n_loops_override=k)
            assert torch.equal(lk, base_logits), f"k={k} diverged from k=1 at zero-init"

    with pytest.raises(ValueError, match="n_loops_override"):
        model(x, n_loops_override=0)
    with pytest.raises(ValueError, match="n_loops_override"):
        model(x, n_loops_override=5)

    # All adaptive-loop parameters (loop_gate + loop_gamma/entry/exit/final) stay in AdamW
    opt = HybridMuonAdamW(model, adam_lr=1e-3, muon_lr=5e-3, weight_decay=0.01, use_muon=True)
    muon_ids = {id(p) for pg in opt.optimizers[1].param_groups for p in pg["params"]}
    for name, p in model.named_parameters():
        if name.startswith("loop_"):
            assert id(p) not in muon_ids, f"{name} must not be routed to Muon"

    # Perturb conditioning heads and verify full-BPTT gradients flow through all 4 loops
    model.train()
    with torch.no_grad():
        model.loop_gate.weight.normal_(0.0, 0.05)
        model.loop_gate.bias.normal_(0.0, 0.05)
        model.loop_gamma.fill_(0.25)
        model.loop_entry_scale.normal_(0.0, 0.05)
        model.loop_entry_shift.normal_(0.0, 0.05)
        model.loop_entry_hin.normal_(0.0, 0.05)
        model.loop_exit_gate.normal_(0.0, 0.1)
        model.loop_final_scale.normal_(0.0, 0.05)
        model.loop_final_shift.normal_(0.0, 0.05)

    logits4, _ = model(x, n_loops_override=4)
    logits1, _ = model(x, n_loops_override=1)
    assert not torch.allclose(logits4, logits1), "perturbed k=4 should differ from k=1"

    logits4.float().square().mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"
    assert model.loop_gate.weight.grad.abs().sum() > 0
    assert model.loop_gamma.grad.abs().sum() > 0
    # Slots 6..9 (k=4, loop 0..3) and entry slots 3..5 (k=4, loop 1..3) must receive grads
    assert model.loop_exit_gate.grad[6:10].abs().sum() > 0
    assert model.loop_exit_gate.grad[:6].abs().sum() == 0
    assert model.loop_entry_scale.grad[3:6].abs().sum() > 0
    assert model.loop_entry_scale.grad[:3].abs().sum() == 0
    assert model.loop_final_scale.grad[3].abs().sum() > 0
    assert model.loop_final_scale.grad[:3].abs().sum() == 0


def test_delayed_mixed_depth_training_and_resume(tmp_path, monkeypatch):
    """Default delayed mixed-depth training (Phase 1 k=1, Phase 2 k in 1..K) must resume
    bit-exact and keep unused Phase-1 conditioning rows at exact zero."""
    import quip.train.loop as loop

    cfg = QuipConfig(vocab_size=64, d_emb=32, d_model=32, n_unique_layers=2, n_loops=3, d_ff=32)
    # Phase 1 only (steps < loop_mix_start): unused conditioning rows stay exactly zero
    p1_args = make_args(
        tmp_path, "p1", steps=4, qat_start=2, eval_every=4, log_every=4,
        loop_mix_start=4, one_loop_prob=0.1,
    )
    assert p1_args.mixed_depth is True
    train(p1_args, cfg)
    p1_w = weights(tmp_path / "p1")
    assert torch.equal(p1_w["loop_exit_gate"][1:], torch.zeros_like(p1_w["loop_exit_gate"][1:]))
    assert torch.equal(p1_w["loop_entry_scale"], torch.zeros_like(p1_w["loop_entry_scale"]))
    assert torch.equal(p1_w["loop_final_scale"][1:], torch.zeros_like(p1_w["loop_final_scale"][1:]))

    # Full mixed-depth run vs interrupted+resumed run across Phase 1 -> Phase 2 boundary
    md_kw = dict(
        steps=10, qat_start=4, eval_every=5, log_every=5,
        loop_mix_start=4, one_loop_prob=0.2,
    )
    train(make_args(tmp_path, "md_full", **md_kw), cfg)
    real = loop.time.monotonic
    clock = {"n": 0}

    def fake():
        clock["n"] += 1
        return 0.0 if clock["n"] <= 6 else 1e9

    monkeypatch.setattr(loop.time, "monotonic", fake)
    assert train(make_args(tmp_path, "md_part", **md_kw), cfg)["step"] == 5
    monkeypatch.setattr(loop.time, "monotonic", real)
    assert train(make_args(tmp_path, "md_part", **md_kw), cfg)["step"] == 10
    full, part = weights(tmp_path / "md_full"), weights(tmp_path / "md_part")
    assert all(torch.allclose(full[k], part[k]) for k in full)

    # Verify default WSD schedule (warmup -> flat 1.0 plateau -> final 20% cosine decay)
    # and default 40% pretrain mixed-depth switch aligning with the WSD plateau.
    wsd = TrainArgs(data=tmp_path, out=tmp_path, steps=30_000, warmup=500)
    assert wsd.lr_schedule == "wsd" and wsd.decay_frac == 0.2
    assert loop.lr_multiplier(0, wsd) == pytest.approx(1 / 500)
    assert loop.lr_multiplier(499, wsd) == pytest.approx(1.0)
    assert loop.lr_multiplier(500, wsd) == 1.0
    assert loop.lr_multiplier(12_000, wsd) == 1.0
    assert loop.lr_multiplier(23_999, wsd) == 1.0
    assert loop.lr_multiplier(24_000, wsd) == pytest.approx(1.0)
    assert loop.lr_multiplier(27_000, wsd) == pytest.approx(0.51)
    assert loop.lr_multiplier(30_000, wsd) == pytest.approx(0.02)
    assert loop._sample_step_loops(11_999, wsd, cfg, rank=0, world=1) == 1
    assert any(
        loop._sample_step_loops(12_000 + i, wsd, cfg, rank=0, world=1) != 1 for i in range(32)
    )

    cos = TrainArgs(data=tmp_path, out=tmp_path, steps=30_000, warmup=500, lr_schedule="cosine")
    assert loop.lr_multiplier(15_250, cos) == pytest.approx(0.51)
    assert loop.lr_multiplier(30_000, cos) == pytest.approx(0.02)
    with pytest.raises(ValueError, match="lr_schedule"):
        TrainArgs(data=tmp_path, out=tmp_path, lr_schedule="linear").validate()
    with pytest.raises(ValueError, match="decay_frac"):
        TrainArgs(data=tmp_path, out=tmp_path, decay_frac=1.5).validate()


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

    # Regression: AttnRes torch.matmul(h_k, q_res) on high-norm fp32 residual history (>65504)
    # must stay in fp32 under fp16 autocast instead of downcasting to fp16 inf -> softmax NaN.
    with torch.no_grad():
        for p in raw.passes:
            p.attn_res_q.fill_(0.001)
    set_qat_enabled(raw, False)
    hook = raw.layers[0].ffn.register_forward_hook(lambda _m, _i, o: o + 45_000.0)
    try:
        opt.zero_grad()
        loss_hi = _AmpModule(raw, "cpu", torch.float16)(x, y)
        assert torch.isfinite(loss_hi), f"high-norm residual overflowed AttnRes under fp16 autocast: {loss_hi}"
        loss_hi.backward()
        assert all(torch.isfinite(p.grad).all() for p in raw.parameters() if p.grad is not None)
    finally:
        hook.remove()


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


def test_fused_loss_module_matches_eager_loss():
    """_AmpModule(x, y) must return exactly the loss the loop used to compute eagerly outside the
    compiled region, so fusing it into the graph changes no numerics (fp32 and fp16 autocast)."""
    import torch.nn.functional as F
    from quip.train.batching import IGNORE
    from quip.train.loop import _AmpModule

    torch.manual_seed(0)
    raw = build_model(TINY)
    x, y = torch.randint(0, TINY.vocab_size, (4, 32)), torch.randint(0, TINY.vocab_size, (4, 32))
    y[:, :7] = IGNORE  # SFT-style masked positions
    for dtype in (None, torch.float16):
        wrapped = _AmpModule(raw, "cpu", dtype)
        with torch.no_grad():
            logits, _ = wrapped(x)
            expected = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(),
                                       ignore_index=IGNORE, reduction="sum") / (y != IGNORE).sum()
        loss = wrapped(x, y)
        assert loss.dim() == 0 and torch.equal(loss, expected)
    compiled = torch.compile(_AmpModule(raw, "cpu", torch.float16), backend="aot_eager")
    assert torch.allclose(compiled(x, y), _AmpModule(raw, "cpu", torch.float16)(x, y))
    assert tuple(compiled(x)[0].shape) == (4, 32, TINY.vocab_size)


def test_checkpointer_mirrors_after_close_and_reports_failures(tmp_path, monkeypatch):
    import quip.train.loop as loop
    from quip.train.loop import _Checkpointer

    state = {"model": build_model(TINY).state_dict(), "step": 3}
    direct = tmp_path / "direct"
    _Checkpointer(direct).save("last.pt", state)
    staged, out = tmp_path / "stage", tmp_path / "out"  # e.g. local SSD -> Google Drive
    ckpt = _Checkpointer(out, staged)
    ckpt.save("last.pt", state)
    assert (staged / "last.pt").exists()
    ckpt.close()
    assert torch.equal(torch.load(out / "last.pt", weights_only=True)["model"]["emb.weight"],
                       torch.load(direct / "last.pt", weights_only=True)["model"]["emb.weight"])
    assert not list(out.glob("*.tmp"))  # mirrored atomically

    def boom(local, target):
        raise OSError("drive offline")

    monkeypatch.setattr(loop, "_mirror", boom)
    broken = _Checkpointer(tmp_path / "out2", tmp_path / "stage2")
    broken.save("last.pt", state)
    with pytest.raises(OSError, match="drive offline"):
        broken.close()


def test_staged_checkpoints_resume_exactly(tmp_path, monkeypatch):
    """Interrupted training with --ckpt-stage must mirror complete files and resume bit-exact."""
    import quip.train.loop as loop

    train(make_args(tmp_path, "full"), TINY)
    real = loop.time.monotonic
    clock = {"n": 0}

    def fake():
        clock["n"] += 1
        return 0.0 if clock["n"] <= 4 else 1e9

    stage = tmp_path / "stage"
    monkeypatch.setattr(loop.time, "monotonic", fake)
    assert train(make_args(tmp_path, "part", ckpt_stage=stage), TINY)["step"] == 3
    monkeypatch.setattr(loop.time, "monotonic", real)
    assert train(make_args(tmp_path, "part", ckpt_stage=stage), TINY)["step"] == 8
    full, part = weights(tmp_path / "full"), weights(tmp_path / "part")
    assert all(torch.allclose(full[k], part[k]) for k in full)
    assert not list(stage.glob("*.tmp"))

    # stage == out falls back to direct writes without spawning a mirror pool
    same = loop._Checkpointer(tmp_path / "part", tmp_path / "part")
    assert same._pool is None


def test_rejects_unknown_compile_mode_and_ddp_cudagraphs(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="compile_mode"):
        train(make_args(tmp_path, "a", compile_mode="turbo"), TINY)
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="CUDA graphs"):
        train(make_args(tmp_path, "b", compile=True, compile_mode="reduce-overhead"), TINY)


def test_parallel_kda_and_cached_qat_match_sequential_reference():
    """Parallel KDA chunk recurrence, cached QAT weights, fused QK/QKV/GU GEMMs, and stack-free
    AttnRes must match an independent sequential reference in both forward and backward."""
    import torch.nn.functional as F
    from quip.model import set_qat_enabled
    from quip.model.vendor.model import CalcSeekConfig, CalcSeekModel

    def run_pair(seq_len: int, qat: bool) -> None:
        torch.manual_seed(7)
        cfg = CalcSeekConfig(
            name="ref_check", vocab_size=64, d_emb=32, d_model=32, n_unique_layers=3,
            n_loops=2, n_q_heads=4, n_kv_heads=2, d_ff=64, attn_pattern="kda_hybrid",
            use_rope=False, max_seq_len=seq_len, kda_chunk_size=32,
        )
        m_opt = CalcSeekModel(cfg)
        with torch.no_grad():
            m_opt.loop_gate.weight.normal_(0.0, 0.05)
            m_opt.loop_gate.bias.normal_(0.0, 0.05)
            m_opt.loop_gamma.fill_(0.2)
            m_opt.loop_entry_scale.normal_(0.0, 0.05)
            m_opt.loop_entry_shift.normal_(0.0, 0.05)
            m_opt.loop_entry_hin.normal_(0.0, 0.05)
            m_opt.loop_exit_gate.normal_(0.0, 0.1)
            m_opt.loop_final_scale.normal_(0.0, 0.05)
            m_opt.loop_final_shift.normal_(0.0, 0.05)
        m_ref = CalcSeekModel(cfg)
        m_ref.load_state_dict(m_opt.state_dict())
        set_qat_enabled(m_opt, qat)
        set_qat_enabled(m_ref, qat)

        x = torch.randint(0, cfg.vocab_size, (2, seq_len))
        logits_opt, _ = m_opt(x)
        logits_opt.float().square().mean().backward()

        # Independent reference: sequential chunk loop + uncached MXFP4Linear + stacked AttnRes + Dory2.0 loop update
        w_emb = m_ref._quant_emb()
        h0 = m_ref.emb_proj(F.embedding(x, w_emb)).float()
        s0, s1, history = h0, h0, [h0]
        inv_sqrt_d = 1.0 / (cfg.d_model ** 0.5)
        pass_idx = 0
        k_run = cfg.n_loops
        for loop_idx in range(k_run):
            s0_prev, s1_prev = s0, s1
            s_tilde = 0.5 * (s0_prev + s1_prev) + h0
            if loop_idx == 0:
                s0, s1 = s0_prev + h0, s1_prev + h0
            else:
                es = (k_run - 1) * (k_run - 2) // 2 + (loop_idx - 1)
                s_norm = s_tilde * torch.rsqrt(s_tilde.pow(2).mean(-1, keepdim=True) + 1e-6)
                z = ((1.0 + m_ref.loop_entry_scale[es].float()) * s_norm
                     + m_ref.loop_entry_shift[es].float()
                     + m_ref.loop_entry_hin[es].float() * h0)
                s0, s1 = z, z
            for body in m_ref.layers:
                adp = m_ref.passes[pass_idx]
                pass_idx += 1
                p = torch.sigmoid(adp.mhc_p.float())
                s0, s1 = p * s0 + (1.0 - p) * s1, (1.0 - p) * s0 + p * s1
                win = torch.softmax(adp.mhc_in.float(), dim=0)
                h_stream = win[0] * s0 + win[1] * s1
                S_hist = torch.stack(history, dim=0)
                scores = (S_hist * adp.attn_res_q.float()).sum(dim=-1, keepdim=True) * inv_sqrt_d
                h_in = 0.5 * h_stream + 0.5 * (torch.softmax(scores, dim=0) * S_hist).sum(dim=0)
                h_in = h_in + adp.loop_bias.float()
                h_norm = adp.norm1(h_in)
                attn = body.attn
                if hasattr(attn, "chunk_size"):
                    B, T, C = h_norm.shape
                    hp = F.pad(h_norm, (0, 0, 3, 0))
                    hc = F.silu(
                        hp[:, 3:] * attn.conv_w[0] + hp[:, 2:-1] * attn.conv_w[1]
                        + hp[:, 1:-2] * attn.conv_w[2] + hp[:, :-3] * attn.conv_w[3] + attn.conv_b
                    )
                    q = F.normalize(adp.q_norm(attn.wq(hc).view(B, T, attn.n_q, attn.d_head).float()), dim=-1, eps=1e-6)
                    k = F.normalize(adp.k_norm(attn.wk(hc).view(B, T, attn.n_kv, attn.d_head).float()), dim=-1, eps=1e-6)
                    v = attn.wv(h_norm).view(B, T, attn.n_kv, attn.d_head).float()
                    k = k.repeat_interleave(attn.n_q // attn.n_kv, dim=2)
                    v = v.repeat_interleave(attn.n_q // attn.n_kv, dim=2)
                    abg = attn.w_abg(h_norm).view(B, T, attn.n_q, 3).float()
                    alpha, beta, gate = torch.sigmoid(abg[..., 0]), torch.sigmoid(abg[..., 1]), torch.sigmoid(abg[..., 2])
                    nc, cs = T // attn.chunk_size, attn.chunk_size
                    g = torch.cumsum(torch.log(alpha.clamp(min=1e-4)).transpose(1, 2).reshape(B, attn.n_q, nc, cs), dim=-1)
                    gd = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
                    Lc = torch.where(attn.tril_mask, torch.exp(gd), torch.zeros_like(gd))
                    Ls = torch.where(attn.strict_tril, torch.exp(gd), torch.zeros_like(gd))
                    qc = q.transpose(1, 2).reshape(B, attn.n_q, nc, cs, attn.d_head)
                    kc = k.transpose(1, 2).reshape(B, attn.n_q, nc, cs, attn.d_head)
                    vc = v.transpose(1, 2).reshape(B, attn.n_q, nc, cs, attn.d_head)
                    bc = beta.transpose(1, 2).reshape(B, attn.n_q, nc, cs)
                    M = (bc.unsqueeze(-1) * Ls) * (kc @ kc.transpose(-1, -2))
                    eye = attn.chunk_eye
                    M2 = M @ M
                    M4 = M2 @ M2
                    M8 = M4 @ M4
                    M16 = M8 @ M8
                    A = (eye - M) @ (eye + M2) @ (eye + M4) @ (eye + M8) @ (eye + M16)
                    gamma = torch.exp(g)
                    W = A @ (kc * (bc * gamma).unsqueeze(-1))
                    U = A @ (vc * bc.unsqueeze(-1))
                    qki = (qc @ kc.transpose(-1, -2)) * Lc
                    ge = g[..., -1:]
                    ke = kc * torch.exp((ge - g).clamp(max=0.0)).unsqueeze(-1)
                    cd = torch.exp(ge).unsqueeze(-1)
                    qg = qc * gamma.unsqueeze(-1)
                    S = torch.zeros(B, attn.n_q, attn.d_head, attn.d_head)
                    outs = []
                    for ci in range(nc):
                        vn = U[:, :, ci] - W[:, :, ci] @ S
                        outs.append(qg[:, :, ci] @ S + qki[:, :, ci] @ vn)
                        S = cd[:, :, ci] * S + ke[:, :, ci].transpose(-1, -2) @ vn
                    y = (torch.cat(outs, dim=2).transpose(1, 2) * gate.unsqueeze(-1)).reshape(B, T, C)
                    attn_out = attn.wo(y)
                else:
                    B, T, C = h_norm.shape
                    q = adp.q_norm(attn.wq(h_norm).view(B, T, attn.n_q, attn.d_head)).transpose(1, 2)
                    k = adp.k_norm(attn.wk(h_norm).view(B, T, attn.n_kv, attn.d_head)).transpose(1, 2)
                    v = attn.wv(h_norm).view(B, T, attn.n_kv, attn.d_head).transpose(1, 2)
                    y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                    y = y * torch.sigmoid(attn.w_gate(h_norm)).transpose(1, 2).unsqueeze(-1)
                    attn_out = attn.wo(y.transpose(1, 2).contiguous().view(B, T, C))
                h_mid = h_in + attn_out.float()
                fn_in = adp.norm2(h_mid)
                ffn = body.ffn
                ffn_out = ffn.wd(F.silu(ffn.wg(fn_in).clamp(-ffn.clamp, ffn.clamp)) * ffn.wu(fn_in).clamp(-ffn.clamp, ffn.clamp))
                delta = attn_out.float() + ffn_out.float()
                wout = torch.sigmoid(adp.mhc_out.float()) * 2.0
                s0, s1 = s0 + wout[0] * delta, s1 + wout[1] * delta
                history.append(0.5 * (s0 + s1))
            beta_i = torch.sigmoid(F.linear(s_tilde, m_ref.loop_gate.weight.float(), m_ref.loop_gate.bias.float())) * F.softplus(m_ref.loop_gamma.float())
            slot = k_run * (k_run - 1) // 2 + loop_idx
            step_i = ((1.0 if loop_idx == 0 else 0.0) + m_ref.loop_exit_gate[slot].float()) * beta_i
            s0 = s0_prev + step_i * (s0 - s0_prev)
            s1 = s1_prev + step_i * (s1 - s1_prev)
            history[-1] = 0.5 * (s0 + s1)
        h_final = m_ref.final_norm(0.5 * (s0 + s1)).float()
        h_final = (1.0 + m_ref.loop_final_scale[k_run - 1].float()) * h_final + m_ref.loop_final_shift[k_run - 1].float()
        logits_ref = m_ref._lm_head(h_final)
        logits_ref.float().square().mean().backward()

        assert torch.allclose(logits_opt, logits_ref, atol=1e-5, rtol=1e-4)
        for (name, p_opt), (_, p_ref) in zip(m_opt.named_parameters(), m_ref.named_parameters()):
            assert p_opt.grad is not None and p_ref.grad is not None, f"missing grad on {name}"
            assert torch.allclose(p_opt.grad, p_ref.grad, atol=1e-5, rtol=1e-4), f"grad mismatch on {name}"

    # 3 chunks (96 tok) in fp32 exercises multi-step KDA recurrence without int8 round-boundary jumps;
    # 2 chunks (64 tok) with QAT enabled exercises cached MXFP4 weights + shared act_int8_ste exactly.
    run_pair(seq_len=96, qat=False)
    run_pair(seq_len=64, qat=True)
