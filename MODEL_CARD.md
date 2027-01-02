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
            value: 99.6
            name: Calc Stress Sweep Exact Args, 1-8 Digits (717/720; 100.0% on 2-8 Digits)
          - type: accuracy
            value: 100.0
            name: Timer Stress Sweep Exact Args, Units + Abbrs + Typos (96/96; 100% Tool Routing)
---

# Quip-1M

> **Status — Active Development:** Quip-1M is still in active development. Weights (`quip-1m.qbin`, `sft/best.pt`, `pretrain/best.pt`), tokenizer, and benchmark numbers in this repository may be overwritten over time as training and fine-tuning progress. Pin a specific commit revision if you need reproducible downloads. Current artifacts: `v0.6.0`.

**A 1.008M-parameter (`571 KiB` packed MXFP4) sarcastic tool-calling language model that runs at >4,000 tokens/sec on a laptop CPU.**

Quip-1M is an edge-sized hybrid language model trained from scratch with native W4A8 MXFP4 quantization-aware training (QAT) to emit deterministic tool calls (`calc`, `time`, `timer`, `cancel_timer`) and reply in dry, concise English. It exports into a single self-contained `.qbin` file (`571 KiB`, including weights, adapters, and byte-level BPE tokenizer) executed by standalone native Rust and C11 engines with zero runtime ML framework dependencies.

---

## Model Details

| Field | Value |
|---|---|
| **Author** | Franklin Kelechi ([kelexine](https://github.com/kelexine)) |
| **Release** | `v0.6.0` |
| **Source code & engines** | [github.com/kelexine/quip](https://github.com/kelexine/quip) |
| **Architecture** | Hybrid looped transformer (`4 KDA + 2 GQA`, 2 loops = 12 effective layers) with AttnRes depth attention, mHC doubly-stochastic residual mixing, and tied factorized embeddings — scaled from [USTM-1](https://github.com/Mingaycat/USTM-1) (Apache-2.0) |
| **Total parameters** | `1,008,116` |
| **Precision / Quantization** | Native MXFP4 (`E2M1` + `E8M0` block-32) weights, INT8 per-token activations (W4A8 QAT), FP16 adapters/norms |
| **Packed binary size** | `585,096 B` (`571.4 KiB`, `quip-1m.qbin` — weights + tokenizer) |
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
| [`quip-1m.qbin`](quip-1m.qbin) | `571.4 KiB` | Self-contained packed W4A8 MXFP4 model + BPE tokenizer for native Rust / C11 / Blood inference (`v0.6.0`) |
| [`tokenizer.json`](tokenizer.json) | `95.7 KiB` | HuggingFace `tokenizers` BPE tokenizer (`98,001 B`) |
| [`config.json`](config.json) | `~0.7 KiB` | Model architecture and quantization metadata |
| [`sft/best.pt`](sft/best.pt) | `8.3 MiB` | Fine-tuned PyTorch checkpoint (with optimizer/scaler state) |
| [`pretrain/best.pt`](pretrain/best.pt) | `8.3 MiB` | Base pretrained PyTorch checkpoint (before SFT) |
| [`LICENSE-MIT`](LICENSE-MIT) | `1.1 KiB` | MIT license for original Quip-1M code and improvements |
| [`LICENSE-APACHE`](LICENSE-APACHE) | `11 KiB` | Apache-2.0 license for derived USTM-1 components |

---

## Benchmarks

### Native CPU Inference Throughput

Measured single-threaded on **Intel Core i5-8365U @ 1.60 GHz** (Linux, `x86_64` AVX2+FMA), pinned to one core (`taskset -c 0`) with alternating Rust/C11 runs, `-b 150 -n 32` (`150` greedy turns, `1,950` prompt tokens + `4,800` generated tokens = `6,750` forward steps). Rate columns are medians of 15 runs; hardware counters are medians of 3 `perf stat` user-space runs (`branch-miss` is `branch-misses / branches`):

| Engine | Prefill | Decode avg (TPOT) | Decode p50 / p95 / max | Avg TTFT | State RAM | Peak RSS (`VmHWM`) | `cycles:u` | `instructions:u` | Branch-miss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Rust AVX2+FMA** (`rust_engine`) | **`4,642 tk/s`** | **`4,379 tk/s` (`0.23 ms/tok`)** | **`4,818` / `5,057` / `5,103`** | **`2.80 ms`** | `658.0 KiB` | `4,684 KiB` | **`4.343 B`** | **`9.469 B`** | **`0.39%`** |
| **C11 AVX2** (`c_engine`) | `4,233 tk/s` | `4,082 tk/s` (`0.24 ms/tok`) | `4,486` / `4,713` / `4,746` | `3.07 ms` | `658.0 KiB` | `3,928 KiB` | `4.735 B` | `11.198 B` | `0.43%` |
| **Blood SIMD** (`blood_engine`) | `1,827 tk/s` | `1,776 tk/s` (`0.56 ms/tok`) | `1,820` / — / — | `7.12 ms` | `658.0 KiB` | `4,056 KiB` | — | — | — |

- Both engines emit identical BPE token IDs and numerically equivalent FP32 logits (within `~2e-6`); they produce byte-for-byte identical outputs on the 24-prompt eval suite and identical tool calls/results across the 2,008-prompt adversarial stress suite (free-form banter wording can differ on FP near-ties).
- Both engines also include AArch64 NEON kernels for Android / ARM64 devices and a portable scalar fallback.
- Absolute rates vary with CPU frequency governor and thermal state; runs were core-pinned and alternated to reduce drift.

### Tool-Calling & Routing Evaluation (v0.6.0, Greedy, `temp = 0.0`)

Evaluated directly on `quip-1m.qbin` (`v0.6.0`) using the native W4A8 MXFP4 engine across 22 single-turn + 2 multi-turn prompts (Rust and C11 engines produce byte-for-byte identical outputs):

| Category | Exact Match | Notes |
|---|---:|---|
| Core infix arithmetic & div-by-zero (`47*83`, `123+456`, `-12+30`, `9*1234`, `10/0`) | **5 / 5** | `100%` exact tool syntax + result |
| Prefix-verb arithmetic (`add`, `subtract 5 from 20`, `multiply`, `divide`) | **4 / 4** | `100%` exact operand order + result |
| Multi-op precedence & parentheses (`2+2*3`, `(10+5)*4`) | **2 / 2** | `100%` exact precedence & grouping |
| Clock (`what time is it?`) | **1 / 1** | `100%` exact |
| Timers: seconds, minutes, hours & natural language (`5m`, `30s`, `2h`, `an hour`, `half an hour`) | **5 / 5** | `100%` exact |
| Chat / OOD tool abstention (`hi`, `who won the world cup`, etc.) | **5 / 5** | Zero spurious tool calls |
| Multi-turn arithmetic follow-up (`what is 12 * 12?` -> `now add 6`) | **2 / 2** | `calc(12*12) -> 144`, `calc(144+6) -> 150` |
| **Full 24-prompt eval suite** | **24 / 24 (100.0%)** | Up from `14 / 22 (63.6%)` in `v0.2.0`; Rust == C11 byte-for-byte |

#### Seeded Stress Sweep (`benchmarks/quip-bench` `sweep`, 816 prompts, greedy, seed 7)

| Suite | Tool Routing | Exact Args | Breakdown |
|---|---:|---:|---|
| **Calc (`720` prompts, 1–8 digits, random & round)** | **99.7% (718/720)** | **99.6% (717/720)** | **2–8 digits: `100.0%` (672/672)**; 1d: `93.8%` (45/48); random `99.2%` (381/384) vs round `100.0%` (336/336) |
| **Timer (`96` prompts, `s`/`m`/`h`, abbrs & typos)** | **100.0% (96/96)** | **100.0% (96/96)** | `s`: **`100.0%`** (24/24); `m`: **`100.0%`** (48/48, including 24/24 typos); `h`: **`100.0%`** (24/24) |

- Zero silent wrong answers (`0/816`); the 3 calc misses were all 1-digit (`2+9` and `1-4` abstained safely, `what is 4 times 3?` was caught by the grounding guard).

#### Zero-Overlap Held-Out & Adversarial Checks (`benchmarks/quip-bench`, greedy)

Verified at strictly `0` exact and `0` numeric-skeleton overlap against `curated/quip_curated.jsonl` and `200,000` synthetic training conversations (`python3 -m quipbench overlap --synthetic-docs 200000`):

| Suite | `v0.6.0` | Notes |
|---|---:|---|
| Zero-overlap `heldout` (expanded `278` turns) | **`89%`** route, **`74%`** strict, **`74%`** e2e (`38` safe, `32` WRONG) | Includes `calc_9d_10d` (`85%`), `calc_nested_deep` (`62%`), `calc_multi_op` (`83%`), `timer` (`100%`), `abstain_chat/knowledge/number_trap` (`100%`) |
| Zero-overlap adversarial `stress` (expanded `1,438` cases / `1,638` turns) | **`65.9%`** ok (`947`), `250` safe, `241` WRONG (`16.8%`) | **`68.0%`** on the original `1,198`-case stress suite (up **`+10.2%`** from `57.8%` in `v0.5.0`); `100%` on negatives, compound/natural timers, numeric chat abstention, topic switches, and stale context |

`v0.6.0` delivers major zero-overlap gains on decimals (`59/60`), negatives (`30/30`), compound & natural timers (`65/65`), numeric chat abstention (`48/48`), multi-op (`83%`), and multi-turn follow-ups (`34/60`); the expanded suites highlight remaining headroom in multistep word problems, verbal two-step chains, unsupported math ops, and distractor-separated multi-turn chains (see Limitations).

#### Sample Greedy Outputs (v0.6.0)

```text
You: what is 47 times 83?
Quip: [tool calc(47*83) -> 3901] 3901. You could have counted.

You: subtract 5 from 20
Quip: [tool calc(20-5) -> 15] 15. That was barely a workout for a calculator.

You: compute (10 + 5) * 4
Quip: [tool calc((10+5)*4) -> 60] 60. That is what silicon is for.

You: what is 10 divided by 0?
Quip: [tool calc(10/0) -> error] Nice try. Division by zero is still illegal.

You: half an hour timer
Quip: [tool timer(30m) -> 1800] 1800 seconds. The clock is ticking, quietly judging you.

You: who won the world cup
Quip: Not my department. Ask me for a sum or the time.
```

---

## Training Details

- **Pretraining (`v0.6.0`):** `25,000` steps (`batch_size = 128`, `seq_len = 256`) on `800,000` [SODA](https://huggingface.co/datasets/allenai/soda) dialogues + `200,000` repeat-capped (`MAX_PROMPT_REPEATS = 20`) expanded OOD synthetic tool/chat conversations + `4,000` curated exchanges (`curated_repeat = 2`), with the `1,536`-token BPE tokenizer trained on this mix (`122.9M` train tokens), using `HybridMuonAdamW` with MXFP4 W4A8 QAT enabled after `2,500` float warmup steps (`~198k tok/s` on Kaggle `T4 x2` DDP, `0` skipped steps).
- **Fine-tuning (SFT, `v0.6.0`):** `5,000` steps (best val `0.1724` at step `5,000`; `17.6M` train tokens) with assistant-only loss masking (`ignore_index = -100` on user prompts and tool results) on `200,000` synthetic conversations + `4,000` curated exchanges (`curated_repeat = 5`, `SFT_SODA = 0`) with MXFP4 QAT active from step 0 (`lr = 5e-4`, `muon_lr = 2e-3`, `warmup = 150`). *(Note: `main` now ships `20,096` cleaned curated rows + `5,000` pretrain math rows with `CURATED_REPEAT = 2` and Dory2.0 4-loop / `1,036,336` params for the next training run.)*
- **Hardware:** Kaggle `T4 x2` DDP (`fp16` AMP + `torch.compile`, `1h 55m` end-to-end).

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

### Run with the native Blood engine

```bash
cd blood_engine && make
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
<|u|>what is 47 times 83?<|a|><|t|>calc 47*83<|r|>3901<|a|>3901. You could have counted.<|e|>
```

Supported tools:
- `calc <expr>` — bounded checked-`int64` exact-rational arithmetic (`+`, `-`, `*`, `/`, unary `-`, `(...)`, decimal literals) formatted as exact integers or rounded half-away-from-zero to 4 trimmed decimal places (`1000/9000 -> 0.1111`), 32-bit ARM safe
- `time` — local 12-hour `h:MM AM/PM` wall clock (e.g. `2:30 PM`, `12:05 AM`)
- `timer <N><s|m|h>` — duration in seconds returned to the model, including compound two-unit forms such as `1h30m` (hookable to host schedulers / Android `AlarmManager`)
- `cancel_timer [all|<dur>]` — cancels all active timers (`all`) or timers matching `<dur>` (e.g. `5m`, `1h30m`) and returns the number canceled (`"0"`, `"1"`, `"2"`, ...)
- **Protocol validation & input normalization (`main`):** Native Rust, C11, Blood, and PyTorch chat drivers normalize Unicode math operators/quotes and thousands-grouped numbers, escape `<|` control tokens against prompt injection, and validate tool syntax and numeric bounds (returning typed errors: `error:calc`, `error:div0`, `error:overflow`, `error:timer`, `error:cancel_timer`, `error:tool`). Parsed tool calls execute directly without a runtime grounding guard (`tool_args_grounded` is retained only as an offline dataset validator); earlier `v0.6.0` evaluations used the legacy runtime grounding guard.

---

## Limitations & Intended Use

- **Scope:** Designed for deterministic local tool routing (`calc`, `time`, `timer`, `cancel_timer`) and brief banter on constrained hardware—not general factual knowledge, coding, or long-form reasoning.
- **Known `v0.6.0` weight edge cases:** Unicode math operators (`×`, `÷`) are not in the ASCII training alphabet (normalized to ASCII on `main`); multistep word problems (`0/6`), verbal two-step chains (`0/60`), distractor-separated multi-turn follow-ups (`0/30`), and some unseen timer-negation verbs (`25/45`) remain open headroom for the next dataset/model iteration. `v0.6.0` resolved `v0.5.0`'s hyphenated `N-second timer` and `whats the tim` misses.
- **Out-of-distribution phrasing:** The held-out probe above shows compound/two-step word problems, percentages, scale words, and some multi-turn follow-ups can still misroute or emit wrong tool arguments; engines enforce tool syntax, calculator overflow/div-by-zero bounds, and `<|` injection safety while relying on richer training data rather than harness heuristics for semantic boundaries.
- **ASCII focus:** The 1,536-token BPE vocabulary is English/ASCII-oriented; non-ASCII text may drop bytes in the compact native tokenizer.
- **Short context:** Fixed `256`-token context window in published `v0.6.0` weights (raised to `512` tokens on `main`); the native chat session automatically resets context when headroom runs low.

---

## License & Attribution

- **Original code, engines, and weights:** [MIT License](LICENSE-MIT) — Copyright (c) 2026 Franklin Kelechi (`kelexine`).
- **Derived architecture (`quip/model/vendor/`):** [Apache-2.0 License](LICENSE-APACHE) — scaled from [USTM-1](https://github.com/Mingaycat/USTM-1) by Mingaycat.
- **Dialogue pretraining data:** [allenai/soda](https://huggingface.co/datasets/allenai/soda) (CC BY 4.0).
