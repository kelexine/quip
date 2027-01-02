<!-- Author: kelexine <https://github.com/kelexine> -->
# Quip-1M

A ~1M-parameter (`1,036,336` params / `~626 KiB` on `main` Dory2.0 4-loop; `1,008,116` params / `~571 KiB` on `v0.6.0`, packed MXFP4+FP16+BPE) sarcastic tool-calling language model with standalone Rust, C11, and Blood inference engines.

## What is this?

Quip-1M is an edge-sized conversational model (`calc`, `time`, `timer`, and `cancel_timer` tools) scaled from [USTM-1](https://github.com/Mingaycat/USTM-1) by Mingaycat (Apache-2.0) and exported into a self-contained `.qbin` binary for native CPU execution on Linux, macOS, Termux, and Android.

## Features

- **Compact W4A8 footprint:** `1,036,336` parameters on `main` (Dory2.0 4-loop `.qbin` v2, `~626 KiB` packed, `2,334 KiB` state at `max_seq_len = 512`; `v0.6.0` 2-loop `.qbin` v1: `1,008,116` params, `~571 KiB` packed, `658 KiB` state at `256`) packed as MXFP4 (E2M1 + E8M0 block-32) weights, FP16 adapters/norms, and an embedded byte-level BPE tokenizer.
- **Built-in tool calling & safety:** Pure 64-bit exact-rational calculator (operator precedence, parentheses, unary negation, decimal literals, overflow checks, 4-decimal rounding, 32-bit ARM safe), 12-hour local wall-clock `time` (`h:MM AM/PM`), `s`/`m`/`h` and compound `timer` hooks, `cancel_timer [all|<dur>]` timer-cancellation hooks returning the count canceled, typed protocol errors (`error:calc`, `error:div0`, `error:overflow`, `error:timer`, `error:cancel_timer`, `error:tool`), input normalization (Unicode math operators/quotes and thousands commas), and `<|` control-token escaping against prompt injection (tool boundaries are learned directly from training data without a runtime grounding guard).
- **Native Rust engine (`rust_engine/`):** Standalone pure-Rust crate (`rlib`, `cdylib`, `staticlib`, and `quip` CLI) with AVX2+FMA, AArch64 NEON, scalar fallback, and a panic-safe C-ABI ([`rust_engine/include/quip_ffi.h`](rust_engine/include/quip_ffi.h)).
- **Native C11 engine (`c_engine/`):** Zero-dependency C11 static library (`libquip.a`, [`c_engine/quip_chat.h`](c_engine/quip_chat.h)) and CLI runner with AVX2, NEON, and 32-bit ARM support.
- **Native Blood engine (`blood_engine/`):** Standalone native Blood implementation ([`blood_engine/package.blood`](blood_engine/package.blood)) with portable SIMD W4A8 MXFP4 kernels and matching CLI flags.
- **Curated & synthetic data pipeline:** Generates synthetic tool/chat corpora (1–10 digit, scale-word, & decimal calc operands, nested/chained multi-op parens, `cancel_timer` single/multi-turn flows, hard negatives, repeat-capped prompts, typos, abbreviations) and combines them with [`curated/quip_curated.jsonl`](curated/quip_curated.jsonl) (20,096 validated exchanges) and [SODA](https://huggingface.co/datasets/allenai/soda) (CC BY 4.0).
- **v0.6.0 evaluation:** `24/24 (100%)` on the 22 single-turn + 2 multi-turn eval suite; `100.0%` exact `calc` args on 2–8 digits (`672/672`, `99.6%` overall across 1–8d) and `100.0%` exact `timer` args (`96/96`) on `quipbench sweep`; zero-overlap `benchmarks/quip-bench` baselines: `89%` route / `74%` e2e (`38` safe, `32` WRONG) across the expanded `278`-turn `heldout` suite (`calc_9d_10d` `85%`, `timer` `100%`, `abstain_*` `92%`) and `65.9%` ok (`947/1,438`, `250` safe, `241` WRONG) across the expanded `1,438`-case adversarial `stress` suite (`68.0%` on the original `1,198`-case suite, up from `57.8%` in `v0.5.0`).

## Installation

### Python (training & export)

```bash
pip install .
python -m pytest
```

### Native Rust engine

```bash
cd rust_engine
cargo test --release
cargo build --release
```

`.cargo/config.toml` enables `-C target-cpu=native` on host builds and skips it for `target_os = "android"` so `cargo ndk` cross-builds work out of the box.

### Native C11 engine

```bash
cd c_engine
make test
```

### Native Blood engine

```bash
cd blood_engine
make check && make test && make
```

## Usage

### Build data, train, evaluate & export

```bash
# 1. Pretrain corpus + tokenizer (set HF_TOKEN optionally for faster SODA downloads)
python -m quip.data.build --out data --curated curated/quip_curated.jsonl --curated-repeat 2 \
    --extra curated/pretrain_math.jsonl --extra-repeat 5
python -m quip.tokenizer --data data
python -m quip.train --data data --out runs/pretrain --compile

# 2. SFT corpus + fine-tuning (launch with torchrun --standalone --nproc_per_node=N for multi-GPU DDP)
python -m quip.data.build --out sft_data --synthetic 200000 --soda 0 \
    --curated curated/quip_curated.jsonl --curated-repeat 2 --seed 7
python -m quip.tokenizer --data sft_data --use data/tokenizer.json
python -m quip.train --data sft_data --out runs/sft --sft --compile \
    --init runs/pretrain/best.pt --steps 10000 --lr 5e-4 --muon-lr 2e-3 --warmup 300 --qat-start 0

# 3. Evaluate, export self-contained .qbin, and run unified benchmarks (heldout/stress/sweep/throughput/overlap)
python -m quip.eval --ckpt runs/sft/best.pt --tokenizer data/tokenizer.json
python -m quip.export_c --ckpt runs/sft/best.pt --tokenizer data/tokenizer.json --out quip-1m.qbin
PYTHONPATH=benchmarks/quip-bench python3 -m quipbench overlap
PYTHONPATH=benchmarks/quip-bench python3 -m quipbench heldout --engine rust --model quip-1m.qbin
PYTHONPATH=benchmarks/quip-bench python3 -m quipbench sweep --engine rust --model quip-1m.qbin
```

For cloud GPU runs, use [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) (Google Colab, L4 recommended, optional Google Drive checkpoint persistence) or [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) (Kaggle). Re-running `quip.train` resumes automatically from `last.pt`; set `PRETRAIN_DIR` to fine-tune directly from an existing `pretrain/best.pt` + `tokenizer.json`.

### Run inference & benchmarks

The native Rust (`rust_engine/target/release/quip`), C11 (`c_engine/quip`), and Blood (`blood_engine/quip`) CLIs share the same flags (pass `-L <1..K>` to override loop depth on `.qbin` v2 models; `-K` last-loop KV caching is experimental and degrades quality when loops > 1 because weights are trained with per-pass KV caches):

```bash
./rust_engine/target/release/quip -m quip-1m.qbin                  # interactive REPL
./rust_engine/target/release/quip -m quip-1m.qbin -p "47 * 83?"    # one-shot prompt
./rust_engine/target/release/quip -m quip-1m.qbin -b 200           # benchmark (tk/s, TTFT, RSS)
./rust_engine/target/release/quip -m quip-1m.qbin -b 200 -j        # JSON metrics
PYTHONPATH=benchmarks/quip-bench python3 -m quipbench throughput -m quip-1m.qbin --rounds 5 --core 0
```

### Embedding in Rust or C/JNI

- **Rust:** Add `quip-engine` as a path/git dependency and use `QuipChat` + `ChatCallbacks` (zero globals, `AtomicBool` cancellation).
- **C / Android JNI:** Link `rust_engine/target/release/libquip_engine.{a,so}` with [`rust_engine/include/quip_ffi.h`](rust_engine/include/quip_ffi.h) (all `extern "C"` boundaries are guarded by `catch_unwind`), or link `c_engine/libquip.a` with [`c_engine/quip_chat.h`](c_engine/quip_chat.h).

## Architecture

- **Backbone:** Hybrid looped transformer (`4 KDA + 2 GQA`, 4 loops = 24 effective layers on `main` with Dory2.0 adaptive-loop entry/exit gating and `-L <1..K>` depth override; AttnRes depth attention and mHC residual stream mixing), factorized tied MXFP4 embeddings, and `HybridMuonAdamW` + BF16/FP16 AMP + MXFP4 QAT training.
- **Kernels:** Unpacks FP16 adapters/norms to FP32 at load, stores GQA KV caches head-major in contiguous FP32, and executes W4A8 MXFP4 matvecs and DeltaNet recurrences with AVX2+FMA (4-row fused kernel in Rust), AArch64 NEON, or portable scalar fallback.
- **Repository layout:**
  - `quip/` — PyTorch training, data generation, evaluation, and `.qbin` exporter (`quip/model/vendor/` from USTM-1).
  - `curated/` — Curated JSONL dialogue and tool-calling examples (`quip_curated.jsonl`, 20,096 rows, expanded via `python -m quip.data.curated_expand`) plus pretrain-only basic math reasoning (`pretrain_math.jsonl`, 5,000 rows).
  - `rust_engine/` — Standalone Rust inference crate, C-ABI facade, and CLI.
  - `c_engine/` — Standalone C11 inference library and CLI.
  - `blood_engine/` — Standalone native Blood inference engine and CLI.
  - `benchmarks/quip-bench/` — Unified zero-overlap benchmark engine (`heldout`, `stress`, `sweep`, `throughput`, `train`, `overlap`) across Rust, C11, and Blood.
  - `notebooks/` — Google Colab and Kaggle training notebooks (with live log streaming and automatic multi-GPU DDP).
  - `tests/` — Python unit, pipeline, and parity tests.

## Contributing

Run the Python, `quip-bench`, Rust, and C11 test suites before opening a PR:

```bash
python -m pytest
PYTHONPATH=benchmarks/quip-bench python -m unittest discover -s benchmarks/quip-bench/tests
(cd rust_engine && cargo clippy --all-targets -- -D warnings && cargo test --release)
(cd c_engine && make test)
```

## License

- **Original code & improvements:** MIT — see [`LICENSE-MIT`](LICENSE-MIT) (`quip/` outside `vendor/`, `rust_engine/`, `c_engine/`, `curated/`, `notebooks/`, `tests/`).
- **Derived third-party code:** Apache-2.0 — see [`LICENSE-APACHE`](LICENSE-APACHE) (`quip/model/vendor/`, vendored from [USTM-1](https://github.com/Mingaycat/USTM-1) by Mingaycat).
