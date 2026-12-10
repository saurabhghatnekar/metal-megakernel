# Contributing to `metal-megakernel`

We welcome hardware measurements, kernel optimizations, new model backends, and Metal 4 driver analyses across the Apple Silicon lineup!

## 1. Fastest Way to Contribute: Cross-Chip Benchmarks (`< 60 seconds`, Zero Model Downloads!)

Have an **M1, M2, M3, M4, or M5 (Base / Pro / Max / Ultra)** Mac? You can directly help build the community Apple Silicon hardware matrix:

```bash
git clone https://github.com/saurabhghatnekar/metal-megakernel.git
cd metal-megakernel

# Microbenchmarks only (0 GB model weights, <60s, zero external Rust crates!):
./scripts/run_cross_chip.sh --phase0-only

# Or full suite if you have Qwen3-0.6B, OLMoE-1B-7B, or Inkling-2-Mini under models/:
./scripts/run_cross_chip.sh
```

Then attach your generated `results/cross_chip_<chip>_<timestamp>.json` (and `.log`) to [Issue #1](https://github.com/saurabhghatnekar/metal-megakernel/issues/1) or open a PR adding it under `results/community/`!

### What Your Run Measures
- Whether **unbinned dies** (e.g., 40-core M4 Max, 38-core M2 Max, 76/80-core Ultra) still exhibit the **Binned-Die Phantom Occupancy Dead-Zone** (`G_max < C × S`).
- Exact **L2 and System Level Cache (SLC)** effective bandwidth shelves across M1–M5 generations.
- Exact **7-tier Metal 3 / Metal 4 / GPU-ICB / Persistent** barrier latencies on macOS 15, 26, and 27.

## 2. Code & Kernel Contributions

- **Zero External Rust Crates:** Keep `Cargo.toml` dependency-free (`std` + thin Objective-C Metal bridge via `build.rs`).
- **Bit-Exact / Certified Parity Required:** Any kernel optimization must pass cross-tier parity (`0` token diffs, `0.00e0` max logit diff where applicable) and exactness checks (`qwen3-mk check`, `olmoe-mk check`, `inkling-mk speccheck`).
- **Thermal Discipline:** On fan-constrained MacBooks, run benchmarks in short cool bursts (`--cool-sec 8` or higher) and verify steady clocks.
- **Document Hardware Context:** Include exact specs (`chip`, `GPU cores`, `RAM`, `macOS build`) and raw command output in your PR or Issue comment.
