<!-- Author: kelexine <https://github.com/kelexine> -->
# Quip-1M

A ~1M-parameter (`1,008,116` params, `~570 KiB` packed MXFP4+FP16+BPE) sarcastic tool-calling language model with standalone Rust and C11 inference engines.

## What is this?

Quip-1M is an edge-sized conversational model (`calc`, `time`, and `timer` tools) scaled from [USTM-1](https://github.com/Mingaycat/USTM-1) by Mingaycat (Apache-2.0) and exported into a self-contained `.qbin` binary for native CPU execution on Linux, macOS, Termux, and Android.

## Features

- **Compact W4A8 footprint:** `1,008,116` parameters packed as MXFP4 (E2M1 + E8M0 block-32) weights, FP16 adapters/norms, and an embedded byte-level BPE tokenizer (`~571 KiB` total, `658 KiB` runtime state).
- **Built-in tool calling & safety:** Pure 64-bit exact-rational calculator (operator precedence, parentheses, unary negation, decimal literals, overflow checks, 4-decimal rounding, 32-bit ARM safe), local wall-clock `time`, `s`/`m`/`h` `timer` hooks, and an engine-side number-grounding guard that rejects ungrounded/truncated tool arguments before execution.
- **Native Rust engine (`rust_engine/`):** Standalone pure-Rust crate (`rlib`, `cdylib`, `staticlib`, and `quip` CLI) with AVX2+FMA, AArch64 NEON, scalar fallback, and a panic-safe C-ABI ([`rust_engine/include/quip_ffi.h`](rust_engine/include/quip_ffi.h)).
- **Native C11 engine (`c_engine/`):** Zero-dependency C11 static library (`libquip.a`, [`c_engine/quip_chat.h`](c_engine/quip_chat.h)) and CLI runner with AVX2, NEON, and 32-bit ARM support.
- **Curated & synthetic data pipeline:** Generates synthetic tool/chat corpora (1–10 digit, scale-word, & decimal calc operands, compact multi-op parens, hard negatives, repeat-capped prompts, typos, abbreviations) and combines them with [`curated/quip_curated.jsonl`](curated/quip_curated.jsonl) (3,000 validated 1–3 turn exchanges) and [SODA](https://huggingface.co/datasets/allenai/soda) (CC BY 4.0).
- **v0.3.0 evaluation:** `24/24 (100%)` on the 22 single-turn + 2 multi-turn eval suite; `100%` tool routing across all 816 `scripts/engine_sweep.py` stress prompts (`100%` exact on 1–6 digit `calc`, `87.5%` overall up to 8 digits; `76.0%` exact on `timer` including abbreviations and typos).

## Installation

### Python (training & export)

Training targets Google Cloud TPUs through TorchTPU (`torch_tpu>=0.3.0`, Python `>=3.11`, `torch>=2.11`). Install `torch_tpu` before importing `torch`:

```bash
pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu
pip install ".[tpu]"
python -m pytest
```

Local CPU runs use the same code path for unit tests (`torch_tpu` is optional there). Single-device TPU training needs no launcher flags; `quip.train` selects `tpu` when TorchTPU reports a TPU accelerator and uses `bf16` autocast unless `--fp32` is passed. Multi-TPU DDP (e.g. Kaggle `v5e-8`, 8 devices) populates TorchTPU's launch environment and launches one worker per device:

```bash
eval $(python3 -m torch.tpu.distributed | sed 's/^/export /')
torchrun --standalone --nproc_per_node=$WORLD_SIZE -m quip.train \
    --data data --out runs/pretrain --compile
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

## Usage

### Build data, train, evaluate & export

```bash
# 1. Pretrain corpus + tokenizer (set HF_TOKEN optionally for faster SODA downloads)
python -m quip.data.build --out data --curated curated/quip_curated.jsonl --curated-repeat 2
python -m quip.tokenizer --data data
python -m quip.train --data data --out runs/pretrain --compile

# 2. SFT corpus + fine-tuning (launch with torchrun --standalone --nproc_per_node=N for multi-TPU DDP)
python -m quip.data.build --out sft_data --synthetic 200000 --soda 0 \
    --curated curated/quip_curated.jsonl --curated-repeat 5 --seed 7
python -m quip.tokenizer --data sft_data --use data/tokenizer.json
python -m quip.train --data sft_data --out runs/sft --sft --compile \
    --init runs/pretrain/best.pt --steps 5000 --lr 5e-4 --muon-lr 2e-3 --warmup 150 --qat-start 0

# 3. Evaluate, export self-contained .qbin, and run native tool-argument stress sweep
python -m quip.eval --ckpt runs/sft/best.pt --tokenizer data/tokenizer.json
python -m quip.export_c --ckpt runs/sft/best.pt --tokenizer data/tokenizer.json --out quip-1m.qbin
python scripts/engine_sweep.py --model quip-1m.qbin
```

For cloud TPU runs, use [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) (Google Colab Pro TPU `v6e-1`, optional Google Drive checkpoint persistence) or [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) (Kaggle TPU `v5e-8`). Re-running `quip.train` resumes automatically from `last.pt`; set `PRETRAIN_DIR` to fine-tune directly from an existing `pretrain/best.pt` + `tokenizer.json`.

### Run inference & benchmarks

Both `rust_engine/target/release/quip` and `c_engine/quip` share the same CLI flags:

```bash
./rust_engine/target/release/quip -m quip-1m.qbin                  # interactive REPL
./rust_engine/target/release/quip -m quip-1m.qbin -p "47 * 83?"    # one-shot prompt
./rust_engine/target/release/quip -m quip-1m.qbin -b 200           # benchmark (tk/s, TTFT, RSS)
./rust_engine/target/release/quip -m quip-1m.qbin -b 200 -j        # JSON metrics
```

### Embedding in Rust or C/JNI

- **Rust:** Add `quip-engine` as a path/git dependency and use `QuipChat` + `ChatCallbacks` (zero globals, `AtomicBool` cancellation).
- **C / Android JNI:** Link `rust_engine/target/release/libquip_engine.{a,so}` with [`rust_engine/include/quip_ffi.h`](rust_engine/include/quip_ffi.h) (all `extern "C"` boundaries are guarded by `catch_unwind`), or link `c_engine/libquip.a` with [`c_engine/quip_chat.h`](c_engine/quip_chat.h).

## Architecture

- **Backbone:** Hybrid looped transformer (`4 KDA + 2 GQA`, looped passes with AttnRes depth attention and mHC residual stream mixing), factorized tied MXFP4 embeddings, and `HybridMuonAdamW` + BF16 AMP + MXFP4 QAT training on TorchTPU.
- **Kernels:** Unpacks FP16 adapters/norms to FP32 at load, stores GQA KV caches head-major in contiguous FP32, and executes W4A8 MXFP4 matvecs and DeltaNet recurrences with AVX2+FMA (4-row fused kernel in Rust), AArch64 NEON, or portable scalar fallback.
- **Repository layout:**
  - `quip/` — PyTorch training, data generation, evaluation, and `.qbin` exporter (`quip/model/vendor/` from USTM-1).
  - `curated/` — Curated JSONL dialogue and tool-calling examples (3,000 rows), expanded reproducibly via `scripts/expand_curated.py`.
  - `rust_engine/` — Standalone Rust inference crate, C-ABI facade, and CLI.
  - `c_engine/` — Standalone C11 inference library and CLI.
  - `notebooks/` — Google Colab (`v6e-1`) and Kaggle (`v5e-8`) TPU training notebooks (with live log streaming and automatic multi-TPU DDP).
  - `scripts/` — Native engine evaluation harnesses (`engine_sweep.py` for operand-length, abbreviation, and typo stress testing) and `train_bench.py` for training-step throughput.
  - `tests/` — Python unit, pipeline, and parity tests.

## Contributing

Run the Python, Rust, and C11 test suites before opening a PR:

```bash
python -m pytest
(cd rust_engine && cargo clippy --all-targets -- -D warnings && cargo test --release)
(cd c_engine && make test)
```

## License

- **Original code & improvements:** MIT — see [`LICENSE-MIT`](LICENSE-MIT) (`quip/` outside `vendor/`, `rust_engine/`, `c_engine/`, `curated/`, `notebooks/`, `tests/`).
- **Derived third-party code:** Apache-2.0 — see [`LICENSE-APACHE`](LICENSE-APACHE) (`quip/model/vendor/`, vendored from [USTM-1](https://github.com/Mingaycat/USTM-1) by Mingaycat).
