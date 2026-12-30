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
          name: Quip-1M Greedy Eval Suite (22 single-turn + 2 multi-turn prompts)
        metrics:
          - type: accuracy
            value: 100.0
            name: Full Eval Suite Exact Match (24/24)
          - type: accuracy
            value: 87.5
            name: Calc Stress Sweep Exact Args, 1-8 Digits (630/720; 100% on 1-6 Digits)
          - type: accuracy
            value: 76.0
            name: Timer Stress Sweep Exact Args, Units + Abbrs + Typos (73/96; 100% Tool Routing)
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
| **Packed binary size** | `585,081 B` (`571.4 KiB`, `quip-1m.qbin` — weights + tokenizer) |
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
| [`quip-1m.qbin`](quip-1m.qbin) | `571.4 KiB` | Self-contained packed W4A8 MXFP4 model + BPE tokenizer for native Rust / C11 inference (`v0.3.0`) |
| [`tokenizer.json`](tokenizer.json) | `95.7 KiB` | HuggingFace `tokenizers` BPE tokenizer |
| [`config.json`](config.json) | `~0.5 KiB` | Model architecture and quantization metadata |
| [`sft/best.pt`](sft/best.pt) | `8.4 MiB` | Fine-tuned PyTorch checkpoint (with optimizer state) |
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

### Tool-Calling & Routing Evaluation (v0.3.0, Greedy, `temp = 0.0`)

Evaluated directly on `quip-1m.qbin` (`v0.3.0`) using the native W4A8 MXFP4 engine across 22 single-turn + 2 multi-turn prompts (Rust and C11 engines produce byte-for-byte identical outputs):

| Category | Exact Match | Notes |
|---|---:|---|
| Core infix arithmetic & div-by-zero (`47*83`, `123+456`, `-12+30`, `9*1234`, `10/0`) | **5 / 5** | `100%` exact tool syntax + result |
| Prefix-verb arithmetic (`add`, `subtract 5 from 20`, `multiply`, `divide`) | **4 / 4** | `100%` exact operand order + result |
| Multi-op precedence & parentheses (`2+2*3`, `(10+5)*4`) | **2 / 2** | `100%` exact precedence & grouping |
| Clock (`what time is it?`) | **1 / 1** | `100%` exact |
| Timers: seconds, minutes, hours & natural language (`5m`, `30s`, `2h`, `an hour`, `half an hour`) | **5 / 5** | `100%` exact |
| Chat / OOD tool abstention (`hi`, `who won the world cup`, etc.) | **5 / 5** | Zero spurious tool calls |
| Multi-turn arithmetic follow-up (`what is 12 * 12?` -> `now add 6`) | **2 / 2** | `calc(12*12) -> 144`, `calc(144+6) -> 150` |
| **Full 24-prompt eval suite** | **24 / 24 (100.0%)** | Up from `14 / 22 (63.6%)` in `v0.2.0` |

#### Seeded Stress Sweep (`scripts/engine_sweep.py`, 816 prompts, greedy, seed 7)

| Suite | Tool Routing | Exact Args | Breakdown |
|---|---:|---:|---|
| **Calc (`720` prompts, 1–8 digits, random & round)** | **100.0% (720/720)** | **87.5% (630/720)** | **1–6 digits: `100.0%` (528/528)**; unseen 7d: `90.6%` (87/96); unseen 8d: `15.6%` (15/96); random `87.8%` vs round `87.2%` |
| **Timer (`96` prompts, `s`/`m`/`h`, abbrs & typos)** | **100.0% (96/96)** | **76.0% (73/96)** | `s`: **`100.0%`** (24/24); clean `m`: **`95.8%`** (23/24); `m` typos: `66.7%` (16/24); `h`: `41.7%` (10/24, misses mostly `n >= 30` hours) |

#### Sample Greedy Outputs

```text
You: what is 47 times 83?
Quip: [tool calc(47*83) -> 3901] 3901. You could have counted.

You: subtract 5 from 20
Quip: [tool calc(20-5) -> 15] 15. See you in a geological era.

You: compute (10 + 5) * 4
Quip: [tool calc((10+5)*4) -> 60] 60. You could have counted.

You: what is 10 divided by 0?
Quip: [tool calc(10/0) -> error] Nice try. Division by zero is still illegal.

You: half an hour timer
Quip: [tool timer(30m) -> 1800] 1800 seconds. Hope it was worth the setup.

You: who won the world cup
Quip: I have one million parameters. Lower your hopes.
```

---

## Training Details

- **Pretraining (`v0.3.0`):** `25,000` steps (`batch_size = 128`, `seq_len = 256`) on `800,000` [SODA](https://huggingface.co/datasets/allenai/soda) dialogues + `200,000` repeat-capped (`MAX_PROMPT_REPEATS = 20`) synthetic tool/chat conversations + `900` curated exchanges (`curated_repeat = 3`), using `HybridMuonAdamW` with MXFP4 W4A8 QAT enabled after `2,500` float warmup steps.
- **Fine-tuning (SFT):** `5,000` steps with assistant-only loss masking (`ignore_index = -100` on user prompts and tool results) on `200,000` synthetic conversations + `900` curated exchanges (`curated_repeat = 12`, `SFT_SODA = 0`) with MXFP4 QAT active from step 0 (`lr = 5e-4`, `muon_lr = 2e-3`, `warmup = 150`).
- **Hardware:** Google Cloud TPU via TorchTPU — Kaggle `v5e-8` (8-device DDP) and Colab Pro `v6e-1` (single-device), native `bf16` autocast + `torch.compile(..., backend="tpu")`.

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
- `calc <expr>` — bounded checked-`int64` exact-rational arithmetic (`+`, `-`, `*`, `/`, unary `-`, `(...)`, decimal literals) formatted as exact integers or rounded half-away-from-zero to 4 trimmed decimal places (`1000/9000 -> 0.1111`), 32-bit ARM safe
- `time` — local `HH:MM` wall clock
- `timer <N><s|m|h>` — duration in seconds returned to the model (hookable to host schedulers / Android `AlarmManager`)
- **Engine-side grounding guard:** Native Rust, C11, and PyTorch chat drivers verify every numeric literal in `calc`/`timer` tool calls against the user's message, previous tool result, or known word-number phrases, rejecting truncated/hallucinated arguments as `"error"` before execution.

---

## Limitations & Intended Use

- **Scope:** Designed for deterministic local tool routing (`calc`, `time`, `timer`) and brief banter on constrained hardware—not general factual knowledge, coding, or long-form reasoning.
- **Known `v0.3.0` weight edge cases:** Trained before 8-digit calc expansion and 4-decimal reply training (`85ee030`/`9d1dc81`), so `v0.3.0` weights drop digits on some 7–8 digit operands (caught by the engine grounding guard), map large hour timers (`n >= 30`) to minutes, and may drop the leading `0.` when repeating fractional `calc` results in prose; all three are already addressed in the training pipeline for the next checkpoint.
- **ASCII focus:** The 1,536-token BPE vocabulary is English/ASCII-oriented; non-ASCII text may drop bytes in the compact native tokenizer.
- **Short context:** Fixed `256`-token sliding context window; the native chat session automatically resets context when headroom runs low.

---

## License & Attribution

- **Original code, engines, and weights:** [MIT License](LICENSE-MIT) — Copyright (c) 2026 Franklin Kelechi (`kelexine`).
- **Derived architecture (`quip/model/vendor/`):** [Apache-2.0 License](LICENSE-APACHE) — scaled from [USTM-1](https://github.com/Mingaycat/USTM-1) by Mingaycat.
- **Dialogue pretraining data:** [allenai/soda](https://huggingface.co/datasets/allenai/soda) (CC BY 4.0).
