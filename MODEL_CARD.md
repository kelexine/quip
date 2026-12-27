---
license: other
license_name: mit-and-apache-2.0
license_link: https://huggingface.co/kelexine/quip-1m/blob/main/LICENSE-MIT
language:
  - en
pipeline_tag: text-generation
datasets:
  - allenai/soda
tags:
  - text-generation
  - small-language-model
  - 1m
  - tool-calling
  - mxfp4
  - w4a8
  - quantization
  - deltanet
  - gqa
  - on-device
  - edge
  - rust
  - c11
model-index:
  - name: Quip-1M
    results:
      - task:
          type: text-generation
          name: Tool Calling & Conversational Routing
        dataset:
          type: quip-eval
          name: Quip-1M Greedy Eval Suite (22 prompts)
        metrics:
          - type: accuracy
            value: 63.6
            name: Full Suite Exact Match (14/22)
          - type: accuracy
            value: 100.0
            name: Core Infix Calc, Time, s/m Timers & Abstention (10/10)
---

# Quip-1M

> **Status — Active Development:** Quip-1M is still in active development. Weights (`quip-1m.qbin`, `sft/best.pt`, `pretrain/best.pt`), tokenizer, and benchmark numbers in this repository may be overwritten over time as training and fine-tuning progress. Pin a specific commit revision if you need reproducible downloads.

**A 1.008M-parameter (`571 KiB` packed MXFP4) sarcastic tool-calling language model that runs at >1,000 tokens/sec on a laptop CPU.**

Quip-1M is an edge-sized hybrid language model trained from scratch with native W4A8 MXFP4 quantization-aware training (QAT) to emit deterministic tool calls (`calc`, `time`, `timer`) and reply in dry, concise English. It exports into a single self-contained `.qbin` file (`571 KiB`, including weights, adapters, and byte-level BPE tokenizer) executed by standalone native Rust and C11 engines with zero runtime ML framework dependencies.

---

## Model Details

| Field | Value |
|---|---|
| **Author** | Franklin Kelechi ([kelexine](https://github.com/kelexine)) |
| **Source code & engines** | [github.com/kelexine/quip](https://github.com/kelexine/quip) |
| **Architecture** | Hybrid looped transformer (`4 KDA + 2 GQA`, 2 loops = 12 effective layers) with AttnRes depth attention, mHC doubly-stochastic residual mixing, and tied factorized embeddings — scaled from [USTM-1](https://github.com/Mingaycat/USTM-1) (Apache-2.0) |
| **Total parameters** | `1,008,116` |
| **Precision / Quantization** | Native MXFP4 (`E2M1` + `E8M0` block-32) weights, INT8 per-token activations (W4A8 QAT), FP16 adapters/norms |
| **Packed binary size** | `585,040 B` (`571.3 KiB`, `quip-1m.qbin` — weights + tokenizer) |
| **Runtime KV + recurrent state** | `658.0 KiB` (at `max_seq_len = 256`) |
| **Vocabulary** | `1,536` byte-level BPE tokens (`7` special protocol tokens: `<\|pad\|>`, `<\|bos\|>`, `<\|e\|>`, `<\|u\|>`, `<\|a\|>`, `<\|t\|>`, `<\|r\|>`) |
| **Context length** | `256` tokens |
| **Language** | English |
| **License** | Dual: **MIT** for original code, engines, and weights (`LICENSE-MIT`); **Apache-2.0** for vendored USTM-1 architecture code (`LICENSE-APACHE`) |

### Hyperparameters (`config.json`)

| Parameter | Value |
|---|---|
| `vocab_size` | `1536` |
| `d_emb` | `64` |
| `d_model` | `128` |
| `d_ff` | `256` |
| `n_unique_layers` | `6` (`4` KDA DeltaNet + `2` Gated GQA) |
| `n_loops` | `2` (`12` effective layers) |
| `n_q_heads` / `n_kv_heads` | `4` / `2` (`d_head = 32`) |
| `max_seq_len` | `256` |
| `mxfp4_block_size` | `32` |

---

## Files in This Repository

| File | Size | Description |
|---|---:|---|
| [`quip-1m.qbin`](quip-1m.qbin) | `571 KiB` | Self-contained packed W4A8 MXFP4 model + BPE tokenizer for native Rust / C11 inference |
| [`tokenizer.json`](tokenizer.json) | `96 KiB` | HuggingFace `tokenizers` BPE tokenizer |
| [`config.json`](config.json) | `~0.5 KiB` | Model architecture and quantization metadata |
| [`sft/best.pt`](sft/best.pt) | `8.4 MiB` | Fine-tuned PyTorch checkpoint (with optimizer/scaler state) |
| [`pretrain/best.pt`](pretrain/best.pt) | `8.4 MiB` | Base pretrained PyTorch checkpoint (before SFT) |
| [`LICENSE-MIT`](LICENSE-MIT) | `1.1 KiB` | MIT license for original Quip-1M code and improvements |
| [`LICENSE-APACHE`](LICENSE-APACHE) | `11 KiB` | Apache-2.0 license for derived USTM-1 components |

---

## Benchmarks

### Native CPU Inference Throughput

Measured single-threaded on **Intel Core i5-8365U @ 1.60 GHz** (Linux, `x86_64` AVX2+FMA), `-b 150 -n 32` (`150` greedy turns, `1,800` prompt tokens + `3,900` generated tokens = `5,700` forward steps) with `perf stat` user-space hardware counters:

| Engine | Prefill | Decode avg (TPOT) | Decode p50 / p95 / max | Avg TTFT | State RAM | Peak RSS (`VmHWM`) | `cycles:u` | `instructions:u` | Branch-miss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Rust AVX2+FMA** (`rust_engine`) | **`1,048 tk/s`** | **`1,045 tk/s` (`0.96 ms/tok`)** | **`1,053` / `2,078` / `2,559`** | **`11.47 ms`** | `658.0 KiB` | `4,616 KiB` | **`4.661 B`** | **`9.655 B`** | **`0.28%`** |
| **C11 AVX2** (`c_engine`) | `834 tk/s` | `834 tk/s` (`1.20 ms/tok`) | `851` / `1,385` / `1,489` | `14.40 ms` | `658.0 KiB` | `3,860 KiB` | `7.015 B` | `15.635 B` | `0.28%` |

- Both engines produce **byte-for-byte identical** BPE token IDs, logits, and greedy rollouts (`diff -u` on `-P` parity dumps is empty).
- Both engines also include AArch64 NEON kernels for Android / ARM64 devices and a portable scalar fallback.

### Tool-Calling & Routing Evaluation (Greedy, `temp = 0.0`)

Evaluated directly on `quip-1m.qbin` using the native W4A8 MXFP4 engine across 22 single-turn prompts:

| Category | Exact Match | Notes |
|---|---:|---|
| Core infix arithmetic & div-by-zero (`47*83`, `123+456`, `-12+30`, `9*1234`, `10/0`) | **5 / 5** | `100%` exact tool syntax + result |
| Clock (`what time is it?`) | **1 / 1** | `100%` exact |
| Seconds & minutes timers (`5 minutes`, `30 seconds`) | **2 / 2** | `100%` exact |
| Prefix-verb arithmetic (`add`, `subtract`, `multiply`, `divide`) | **1 / 4** | SFT update in progress |
| Multi-op precedence & parentheses (`2+2*3`, `(10+5)*4`) | **0 / 2** | SFT update in progress |
| Hours & natural-language timers (`2 hours`, `an hour`, `half an hour`) | **0 / 3** | SFT update in progress |
| Chat / OOD tool abstention (`hi`, `who won the world cup`, etc.) | **5 / 5** | Zero spurious tool calls |
| **Full 22-prompt suite** | **14 / 22 (63.6%)** | Current baseline checkpoint; updated weights will be pushed after ongoing SFT completes |

#### Sample Greedy Outputs

```text
You: what is 47 times 83?
Quip: [tool calc(47*83) -> 3901] 3901. You are welcome.

You: what is 10 divided by 0?
Quip: [tool calc(10/0) -> error] Error. Not even my calculator wants to touch that.

You: set a timer for 5 minutes
Quip: [tool timer(5m) -> 300] Set for 300 seconds. I will try to care when it rings.

You: who won the world cup
Quip: I have one million parameters. Lower your hopes.
```

---

## Training Details

- **Pretraining:** `20,000` steps (`batch_size = 128`, `seq_len = 256`) on `800,000` [SODA](https://huggingface.co/datasets/allenai/soda) dialogues + `200,000` synthetic tool/chat conversations using `HybridMuonAdamW` (Muon on 2D hidden matrices, AdamW on embeddings/norms/gates) with MXFP4 W4A8 QAT enabled after `2,000` float warmup steps.
- **Fine-tuning (SFT):** Assistant-only loss masking (`ignore_index = -100` on user prompts and tool results) with MXFP4 QAT active from step 0 (`lr = 5e-4`, `muon_lr = 2e-3`).
- **Hardware:** Single NVIDIA Tesla T4 (16 GB VRAM) on Kaggle.

---

## Quickstart

### Clone the engines & download weights

```bash
git clone https://github.com/kelexine/quip.git
cd quip
hf download kelexine/quip-1m quip-1m.qbin --local-dir .
```

### Run with the native Rust engine (recommended)

```bash
cd rust_engine && cargo build --release
./target/release/quip -m ../quip-1m.qbin
./target/release/quip -m ../quip-1m.qbin -t 0 -p "what is 47 times 83?"
./target/release/quip -m ../quip-1m.qbin -b 150 -n 32
```

### Run with the native C11 engine

```bash
cd c_engine && make
./quip -m ../quip-1m.qbin -t 0 -p "what is 47 times 83?"
```

### Run with PyTorch

```bash
hf download kelexine/quip-1m sft/best.pt tokenizer.json --local-dir .
python -m quip.eval --ckpt sft/best.pt --tokenizer tokenizer.json --chat
```

### Tool Protocol Format

Quip-1M uses single-token protocol markers:

```text
<|u|>what is 47 times 83?<|a|><|t|>calc 47*83<|r|>3901<|a|>3901. You are welcome.<|e|>
```

Supported tools:
- `calc <expr>` — bounded `int64` arithmetic (`+`, `-`, `*`, `/`, unary `-`, `(...)`)
- `time` — local `HH:MM` wall clock
- `timer <N><s|m|h>` — duration in seconds returned to the model (hookable to host schedulers / Android `AlarmManager`)

---

## Limitations & Intended Use

- **Scope:** Designed for deterministic local tool routing (`calc`, `time`, `timer`) and brief banter on constrained hardware—not general factual knowledge, coding, or long-form reasoning.
- **Current checkpoint gaps:** Prefix-verb math phrasings (`subtract 5 from 20`), multi-operator precedence (`(10 + 5) * 4`), hour/natural-word timers, and strict persona consistency on open-ended OOD chat are actively being improved in the next SFT update.
- **ASCII focus:** The 1,536-token BPE vocabulary is English/ASCII-oriented; non-ASCII text may drop bytes in the compact native tokenizer.
- **Short context:** Fixed `256`-token sliding context window; the native chat session automatically resets context when headroom runs low.

---

## License & Attribution

- **Original code, engines, and weights:** [MIT License](LICENSE-MIT) — Copyright (c) 2026 Franklin Kelechi (`kelexine`).
- **Derived architecture (`quip/model/vendor/`):** [Apache-2.0 License](LICENSE-APACHE) — scaled from [USTM-1](https://github.com/Mingaycat/USTM-1) by Mingaycat.
- **Dialogue pretraining data:** [allenai/soda](https://huggingface.co/datasets/allenai/soda) (CC BY 4.0).
