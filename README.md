# `metal-megakernel`

Deadlock-free cooperative persistent GPU megakernels, Metal 3/4 dispatch spectrum microbenchmarks, and **three** zero-dependency Rust + Objective-C Metal 3/4 LLM inference engines (`qwen3-mk`, `olmoe-mk`, `inkling-mk`) for Unified-Memory Apple Silicon GPUs.

- **Zero external Rust crates** (`std` + thin Objective-C Metal 3/4 bridge compiled via `build.rs`, builds in ~2s).
- **Zero Python at runtime** and **zero lossy weight re-quantization** (zero-copy POSIX `mmap`, lossless FP16-SWAR W12, Cauchy–Schwarz certified exact two-stage LM head).
- **Full Metal 3/4 dispatch spectrum** sharing bit-identical inline MSL math across `T1a` (Metal 3), `T1b` (Metal 4 Unified Encoder + `MTLResidencySet`), `T2b` (GPU-Driven Dynamic ICB), `T3` (Occupancy-Certified Persistent Megakernel), and `T3+` (VSync-Bounded Chained Persistent).

![metal-megakernel Benchmarks on Apple Silicon (M2 Max)](assets/benchmarks.png)

## Quick Start (macOS 15+ / Metal 4 on macOS 26+, Rust)

```bash
cargo build --release

# Microbenchmark probes (safe bounded-timeout spin barriers, 0 GB model weights):
./target/release/metal-progress-probe probe_a      # Co-residency cliff (G_max) & coherence ablation
./target/release/metal-progress-probe probe_cliff  # Fine-grained binned-die dead-zone + per-PSO G_max
./target/release/metal-progress-probe probe_b      # 7-tier Metal 3 / Metal 4 / GPU-ICB / Persistent spectrum
./target/release/metal-progress-probe probe_c      # L2 & SLC loop-residency bandwidth curve
./target/release/metal-progress-probe probe_d      # 120 Hz concurrent GPU compositor contention test
./target/release/metal-progress-probe probe_extra  # 1-variable atomic poll ablation & hostile preemption test

# Portable cross-chip runner (M1/M2/M3/M4/M5 -> results/cross_chip_<chip>.json):
./scripts/run_cross_chip.sh --phase0-only          # <60s microbenchmarks only (no weights needed!)
./scripts/run_cross_chip.sh                        # Full suite for any locally present models

# Dense BF16: Qwen3-0.6B (6-tier BF16 + Lossless W12 + Certified 2-Stage Exact Head):
./target/release/qwen3-mk all
./target/release/qwen3-mk w12check                 # Certify 0/440.4M W12 bit diffs + 0/128 head diffs
./target/release/qwen3-mk w12fast                  # Lossless W12 + 2-Stage Head (~291 tok/s on M2 Max)

# Non-Looped Sparse MoE: OLMoE-1B-7B (6.9B/1.3B, 64-Expert Top-8, Pure BF16 zero-copy):
./target/release/olmoe-mk check                    # Certify 128/128 exact vs mlx-lm & 0/128 cross-tier diffs
./target/release/olmoe-mk bench --steps 256        # 5-tier 256-tok BF16 decode spectrum
./target/release/olmoe-mk gsweep                   # G=16..256 grid sweep (T3+ wins 7/7 safe grids)

# Looped Sparse MoE: Inkling 2 Mini (26.4B/3.4B 48-visit MoE) + SLC-Resident DSpark Speculative:
./target/release/inkling-mk parity --steps 32                      # Certify 0.00e0 4-tier parity
./target/release/inkling-mk bench --steps 12 --t 1 --w12 1 --head 2 # Target spectrum (T=1 & --t 8)
./target/release/inkling-mk draftbench --steps 15                  # 29.6 MB SLC DSpark Markov (T3 wins!)
./target/release/inkling-mk speccheck --steps 32                   # Certify 0/512 exact spec diffs
./target/release/inkling-mk specbench --steps 64 --temp 0.0 --only think
```

## Benchmarks (Apple M2 Max, 30-Core GPU, 32 GB UMA, macOS 27.2.1 / Metal 4)

### 1. Dense BF16 — `Qwen/Qwen3-0.6B` (256-Token Decode, Bit-Exact BF16)

| Engine | Mode | Wall `tok/s` | vs `llama.cpp` | vs `mlx-lm` |
|---|---|---:|---:|---:|
| `llama.cpp` (`d521ac5`, Metal, `fa=0`) | BF16 | `170.42` | `1.00×` | `0.84×` |
| `mlx-lm` `0.32.2` (`stream_generate`) | BF16 async | `203.58` | `1.19×` | `1.00×` |
| **`qwen3-mk` `T3+` Persistent Chain** | Pure BF16 zero-copy `mmap` | **`246.26`** | **`1.45×`** | **`1.21×`** |
| **`qwen3-mk` `T3-Hybrid` Chain** | Lossless W12 + Certified 2-Stage Head | **`277.08`** | **`1.63×`** | **`1.36×`** |
| **`qwen3-mk` `T1a M3` Chain (`G=240`)** | Lossless W12 + Certified 2-Stage Head | **`290.84`** | **`1.71×`** | **`1.43×`** |

### 2. Non-Looped Sparse MoE — `allenai/OLMoE-1B-7B-0125-Instruct` (6.9B/1.3B, 64 Experts Top-8, Pure BF16)

| Engine / Tier (`2.358 GB/tok`, `128/128` Exact vs `mlx-lm`) | Grid `G` | Wall `tok/s` | Eff. BW | vs `mlx-lm` | vs `llama.cpp` |
|---|---:|---:|---:|---:|---:|
| `llama.cpp` (`d521ac5`, Metal 4 rsets, `fa=1`) | auto | `93.72` | `221.0 GB/s` | `0.79×` | `0.82×` |
| `mlx-lm` `0.32.2` Sync (BF16, wired) | auto | `108.38` | `255.5 GB/s` | `0.92×` | `0.95×` |
| `llama.cpp` (`d521ac5`, Metal 4 rsets, `fa=0`) | auto | `113.90` | `268.5 GB/s` | `0.96×` | `1.00×` |
| `mlx-lm` `0.32.2` Async `stream_generate()` | auto | `118.28` | `278.9 GB/s` | `1.00×` | `1.04×` |
| `olmoe-mk` `T2b` GPU-Driven Dynamic ICB (147 cmds) | `128` | `106.23` | `250.4 GB/s` | `0.90×` | `0.93×` |
| `olmoe-mk` `T1b` Metal 4 Unified Enc (1-tok sync) | `256` | `123.41` | `291.0 GB/s` | `1.04×` | `1.08×` |
| `olmoe-mk` `T1a+` Metal 3 Chain (cool interleaved) | `128` | `125.13` | `295.0 GB/s` | `1.06×` | `1.10×` |
| **`olmoe-mk` `T3+` Persistent Chain (256-tok, `0.85× G_max`)** | **`72`** | **`128.90`** | **`303.9 GB/s`** | **`1.09×`** | **`1.13×` (`1.38×` `fa=1`)** |
| **`olmoe-mk` `T3+` Persistent Chain (64-tok peak, `0` TO)** | **`80`** | **`131.76`** | **`310.6 GB/s`** | **`1.11×`** | **`1.16×` (`1.41×` `fa=1`)** |

### 3. Looped Sparse MoE — `Inkling 2 Mini` (26.4B/3.4B, 48 Visits/Tok, 128 Experts Top-8, 32 GB UMA)

#### Regime A vs Regime B Crossover Inside One Model
| Workload | Winner | Winner GPU Time | Runner-Up | Advantage |
|---|---|---:|---:|---:|
| **Regime A (`T=1`, 26.4B DRAM body)** | **`T1b` Metal 4 Unified Enc** | **`21.78 ms` (`45.91 tok/s`)** | `T3-Hyb` (`25.21 ms`, `maxTG=576`) | **`1.16×`** over `T3` |
| **Regime A (`T=8`, 26.4B DRAM body)** | **`T1b` Metal 4 Unified Enc** | **`93.06 ms` (`85.97` ceil)** | `T1a` M3 (`99.41 ms`) / `T3` (`287.1 ms`) | **`+6.8%`** vs M3, **`3.09×`** vs `T3` |
| **Regime B (DSpark `29.6 MB` SLC Markov)** | **`T3` Persistent SLC (`G=78`)** | **`0.947 ms` (`227.8 GB/s`)** | `T1b` M4 (`1.056 ms`) / `T1a` M3 (`1.069 ms`) | **`1.12×–1.13×`** over M4/M3 |

#### End-to-End Exact Speculative Decoding (`64` tokens, `0 / 512` `speccheck` Diffs, Same M2 Max)
| Engine / Workload (`temp=0.0`) | `arith` | `code` | `prose` | `think` | **4-Case Mean** | vs `inkling2-mlx` Async |
|---|---:|---:|---:|---:|---:|---:|
| `inkling2-mlx` + DSpark `B=8` (wired, `FAST_DECODE=1`) | `11.13` | `9.82` | `10.66` | `13.57` | `11.29 tok/s` | `0.42×` |
| `inkling2-mlx` + DSpark `B=4` (wired, `FAST_DECODE=1`) | `12.17` | `13.42` | `15.30` | `16.51` | `14.35 tok/s` | `0.53×` |
| `inkling2-mlx` Plain Sync (`T=1`) | `23.73` | `23.82` | `23.47` | `22.46` | `23.37 tok/s` | `0.87×` |
| `inkling2-mlx` Plain Async (`T=1`) | `28.48` | `26.33` | `26.04` | `26.77` | `26.90 tok/s` | `1.00×` |
| `inkling-mk` Naive `Fixed K=7` | `28.92` | `26.69` | `23.50` | `33.51` | `28.16 tok/s` | `1.05×` |
| **`inkling-mk` `T1b M4` No-Spec (`T=1`)** | `44.35` | `45.59` | **`44.39`** | `44.99` | **`44.83 tok/s`** | **`1.67×`** |
| **`inkling-mk` Hybrid `Spec Dyn` (`M4 + T3 SLC`)** | **`45.74`** | **`48.27`** | `41.89` | **`54.11`** | **`47.36 tok/s`** | **`1.76×` (`2.02×` `think`; `3.30–4.19×` vs MLX+DSpark)** |

## Cross-Chip Hardware Matrix (Phase 0 Probes)

Community and local Phase 0 runs under [`results/community/`](results/community/) comparing Apple Silicon GPU generations (`macOS 27.2.1`, Metal 4):

| Metric (Phase 0 `metal-progress-probe`) | Apple M2 Max (`G14`, 30-core binned, 32 GB) | Apple M3 (`G15`, 10-core unbinned, 8 GB) ([`#6`](https://github.com/saurabhghatnekar/metal-megakernel/pull/6), [@r0c0y](https://github.com/r0c0y)) |
|---|---:|---:|
| **Probe A1 `G_max` (`TG=256`, `0K / 16K / 32K`)** | `338 / 85 / 23` *(binned-die dead-zone vs. `360 / 90 / 30`)* | **`120 / 40 / 20`** *(exact `120 / 40 / 20`, 0 dead-zone on unbinned die)* |
| **Probe A2 Coherence (`plain`, NO fence -> WITH `seq_cst`)** | `2,621,440 -> 0` errs | `0 -> 0` errs *(after double-buffer WAR fix)* |
| **Probe B `PSO G_max` -> Workload `G_max` (`48x 1024^2`)** | `147 -> 147` (`G=124`, `T3b` wins `0.392 ms`) | `120 -> 60` (`G=51`; Dynamic Caching cliff `G=60 -> 61`: `<5 ms` to `105 ms`) |
| **Probe C SLC Peak & DRAM Floor (`48` loops)** | `1,424.5 GB/s` (`8 MB`), `365.6 GB/s` (`256 MB`) | `531.4 GB/s` (`1 MB`, `1.50x`), `93.8 GB/s` (`256 MB`) |
| **Probe D 120 Hz Compositor (`0/50` timeouts threshold)** | `1.00x` (`G=147`, `0/50` TO, `0.353 ms p50`) | `0.75x` (`G=45`, `0/50` TO, `2.358 ms p50`; `5-7/50` TO at `0.90-1.00x`) |

Key cross-chip findings from the first M3 (`G15`) submission:
- **Unbinned die confirms the Binned-Die Phantom Occupancy Dead-Zone hypothesis:** On the unbinned 10-core M3, `G_max` equals `overshoot_max_concurrent` to the exact integer across 15/16 Probe A1 configs (`20, 30, 40, 60, 90, 120, 240, 480`, all exact multiples of 10 cores), whereas the binned 30-core M2 Max loses 5 to 7 slots per core-group (`23` vs `30`, `54` vs `60`, `85` vs `90`).
- **M3 Dynamic Caching non-timeout occupancy cliff:** Trivial PSO certification (`8x 64x64`) passes at `G=120` on M3, but real full-grid GEMV workloads hit a 20x+ latency cliff at `G=61` without timing out; workload-certified `G_max` (`certify_gmax`) automatically caps M3 at `G=60` (`G=51` at `0.85x`) while keeping M2 Max unchanged (`G=147`).

## Contributors
- [@r0c0y](https://github.com/r0c0y): Apple M3 (10-core GPU, 8 GB) cross-chip Phase 0 characterization, Probe A2 double-buffer coherence race fix, workload-certified `G_max` for Apple9 Dynamic Caching, and Phase 0 JSON extraction ([#6](https://github.com/saurabhghatnekar/metal-megakernel/pull/6)).

## Contributing
Have an **M1 / M2 Ultra / M3 / M4 / M5** Mac, or want to hack on Metal 4 kernels, lossless W12 for `OLMoE`, or new MoE backends? See [`CONTRIBUTING.md`](CONTRIBUTING.md) and the open [Issues](https://github.com/saurabhghatnekar/metal-megakernel/issues)!
