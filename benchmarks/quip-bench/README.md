<!-- Author: kelexine <https://github.com/kelexine> -->
# quip-bench

Unified benchmark, held-out evaluation, adversarial stress, throughput, training-step, and dataset-overlap engine for **Quip-1M** across the native **Rust**, **C11**, and **Blood** engines.

## Usage

Run from the repository root (`PYTHONPATH=benchmarks/quip-bench`):

```bash
# 1. Verify 0 exact and 0 numeric-skeleton overlap against curated/ and quip/data/
PYTHONPATH=benchmarks/quip-bench python3 -m quipbench overlap

# 2. Held-out suite (294 turns: 1-10d calc, deep nested, multistep word problems, timer + cancel_timer, tricky abstention, 3-4 turn chains; 0 training overlap)
PYTHONPATH=benchmarks/quip-bench python3 -m quipbench heldout --engine rust --model artifacts/v0.7.0/quip-1m.qbin

# 3. Adversarial OOD value-scored stress suite (1,512 cases / 1,796 prompts; 0 training overlap)
PYTHONPATH=benchmarks/quip-bench python3 -m quipbench stress --engine rust --model artifacts/v0.7.0/quip-1m.qbin

# 4. Seeded operand-digit (1-8d) & timer-unit sweep
PYTHONPATH=benchmarks/quip-bench python3 -m quipbench sweep --engine rust --model artifacts/v0.6.0/quip-1m.qbin

# 5. Core-pinned multi-engine throughput + -P BPE/logit/greedy parity
PYTHONPATH=benchmarks/quip-bench python3 -m quipbench throughput --model artifacts/v0.6.0/quip-1m.qbin

# 6. Steady-state PyTorch training-step throughput & profiler
PYTHONPATH=benchmarks/quip-bench python3 -m quipbench train --compile --amp auto
```

## Policy

Never copy prompt pairs from `quipbench/cases.py` or `quipbench/stress.py` into `curated/` or `quip/data/`. Run `python3 -m quipbench overlap` (or `pytest tests/test_bench_overlap.py`) to guarantee zero exact and zero numeric-skeleton leakage.
