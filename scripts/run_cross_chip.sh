#!/usr/bin/env bash
# ==============================================================================
# Portable Cross-Chip Benchmark Runner for Apple Silicon (M1/M2/M3/M4/M5)
# Collects Phase 0 microbenchmarks + Qwen3-0.6B + OLMoE-1B-7B + Inkling 2 Mini
# results into results/cross_chip_<chip>_<timestamp>.{log,json}.
#
# Usage:
#   ./scripts/run_cross_chip.sh [--phase0-only] [--cool-sec 10]
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PHASE0_ONLY=0
COOL_SEC=8
while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase0-only) PHASE0_ONLY=1; shift ;;
    --cool-sec)    COOL_SEC="${2:-8}"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

mkdir -p results

CHIP_RAW="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
GPU_CORES="$(system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Total Number of Cores/{print $2; exit}' || echo unknown)"
MEM_GB="$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))"
OS_VER="$(sw_vers -productVersion 2>/dev/null || echo unknown)"
OS_BUILD="$(sw_vers -buildVersion 2>/dev/null || echo unknown)"
# Commit the numbers came from, "-dirty" if tracked files differ from it.
GIT_REV="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
if [ "$GIT_REV" != unknown ] && ! git diff --quiet HEAD -- 2>/dev/null; then GIT_REV="${GIT_REV}-dirty"; fi
CHIP_SLUG="$(echo "$CHIP_RAW" | tr '[:upper:] ' '[:lower:]_' | tr -cd 'a-z0-9_')"
TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="results/cross_chip_${CHIP_SLUG}_${TS}.log"
JSON_FILE="results/cross_chip_${CHIP_SLUG}_${TS}.json"

echo "========================================================================" | tee "$LOG_FILE"
echo "Apple Silicon Cross-Chip Megakernel Suite" | tee -a "$LOG_FILE"
echo "  Chip     : $CHIP_RAW (${GPU_CORES} GPU cores, ${MEM_GB} GiB UMA)" | tee -a "$LOG_FILE"
echo "  macOS    : $OS_VER ($OS_BUILD)" | tee -a "$LOG_FILE"
echo "  Commit   : $GIT_REV" | tee -a "$LOG_FILE"
echo "  Log      : $LOG_FILE" | tee -a "$LOG_FILE"
echo "  JSON     : $JSON_FILE" | tee -a "$LOG_FILE"
echo "========================================================================" | tee -a "$LOG_FILE"

echo "[1/5] Building release binaries (zero external Rust crates)..." | tee -a "$LOG_FILE"
cargo build --release 2>&1 | tee -a "$LOG_FILE"

cool_pause() {
  if [[ "$COOL_SEC" -gt 0 ]]; then
    echo "--- thermal cool-down (${COOL_SEC}s) ---" | tee -a "$LOG_FILE"
    sleep "$COOL_SEC"
  fi
}

echo "[2/5] Running Phase 0: metal-progress-probe..." | tee -a "$LOG_FILE"
./target/release/metal-progress-probe 2>&1 | tee -a "$LOG_FILE"

RAN_QWEN3=0
RAN_OLMOE=0
RAN_INKLING=0

if [[ "$PHASE0_ONLY" -eq 0 ]]; then
  if [[ -f "models/Qwen3-0.6B/model.safetensors" ]]; then
    cool_pause
    echo "[3/5] Running Phase 1: qwen3-mk (BF16 5-tier + W12)..." | tee -a "$LOG_FILE"
    ./target/release/qwen3-mk all 2>&1 | tee -a "$LOG_FILE"
    cool_pause
    ./target/release/qwen3-mk w12 2>&1 | tee -a "$LOG_FILE"
    RAN_QWEN3=1
  else
    echo "[3/5] Skipping qwen3-mk (models/Qwen3-0.6B/model.safetensors not present)" | tee -a "$LOG_FILE"
  fi

  if [[ -f "models/OLMoE-1B-7B/model-00001-of-00003.safetensors" ]]; then
    cool_pause
    echo "[4/5] Running Phase 3: olmoe-mk (64-expert Top-8 BF16 5-tier)..." | tee -a "$LOG_FILE"
    ./target/release/olmoe-mk all --steps 256 2>&1 | tee -a "$LOG_FILE"
    RAN_OLMOE=1
  else
    echo "[4/5] Skipping olmoe-mk (models/OLMoE-1B-7B shards not present)" | tee -a "$LOG_FILE"
  fi

  if [[ -f "models/Inkling-2-Mini/model-00001-of-00004.safetensors" ]]; then
    cool_pause
    echo "[5/5] Running Phase 2: inkling-mk (26.4B/3.4B Looped MoE + Spec)..." | tee -a "$LOG_FILE"
    ./target/release/inkling-mk bench --steps 64 2>&1 | tee -a "$LOG_FILE"
    cool_pause
    ./target/release/inkling-mk specbench --steps 64 2>&1 | tee -a "$LOG_FILE"
    RAN_INKLING=1
  else
    echo "[5/5] Skipping inkling-mk (models/Inkling-2-Mini shards not present)" | tee -a "$LOG_FILE"
  fi
fi

# Emit structured JSON summary for direct cross-chip paper table ingestion
python3 - "$LOG_FILE" "$JSON_FILE" "$CHIP_RAW" "$GPU_CORES" "$MEM_GB" "$OS_VER" "$OS_BUILD" "$RAN_QWEN3" "$RAN_OLMOE" "$RAN_INKLING" "$GIT_REV" << 'PYEOF'
import json, re, sys

log_path, out_path, chip, gpu_cores, mem_gb, os_ver, os_build, rq, ro, ri, git_rev = sys.argv[1:12]
text = open(log_path, "r", errors="replace").read()

summary = {
    "hardware": {
        "chip": chip,
        "gpu_cores": gpu_cores,
        "ram_gib": int(mem_gb),
        "macos_version": os_ver,
        "macos_build": os_build,
    },
    "suites_run": {
        "phase0": True,
        "qwen3_06b": rq == "1",
        "olmoe_1b7b": ro == "1",
        "inkling_2_mini": ri == "1",
    },
    "extracted": {},
    "git_commit": git_rev,
    "log_file": log_path,
}

# Extract key certified occupancy / throughput markers
m = re.search(r"k_om_persistent: maxTG=(\d+) tgMem=(\d+) B G_max=(\d+)", text)
if m:
    summary["extracted"]["olmoe_cert"] = {
        "max_tg": int(m.group(1)), "static_tg_mem_bytes": int(m.group(2)), "g_max": int(m.group(3))
    }

m = re.search(r"k_qwen3_persistent: maxTG=(\d+) tgMem=(\d+) G_max=(\d+)", text)
if m:
    summary["extracted"]["qwen3_cert"] = {
        "max_tg": int(m.group(1)), "static_tg_mem_bytes": int(m.group(2)), "g_max": int(m.group(3))
    }

for pat, key in [
    (r"T3\+:\s+Persistent Chain \(G_pers\).*?\(\s*([0-9.]+) tok/s\)", "olmoe_t3_chain_tps"),
    (r"T1a\+:\s+M3 Chain \(G=128\).*?\(\s*([0-9.]+) tok/s\)", "olmoe_t1a_g128_chain_tps"),
    (r"T1b\+:\s+M4 Chain \(G=128\).*?\(\s*([0-9.]+) tok/s\)", "olmoe_t1b_g128_chain_tps"),
]:
    mm = re.search(pat, text)
    if mm:
        summary["extracted"][key] = float(mm.group(1))

# Phase 0 (metal-progress-probe) tables, so a --phase0-only run reports its measurements.
NUM = r"(-?inf|NaN|[-0-9.e+]+)"
phase0 = {}
section = None
workload = None
for line in text.splitlines():
    if line.startswith("Device: "):
        m = re.search(r"Device: (.+?) \| UnifiedMem=(\d) \| Metal4=(\d) \| MaxWorkingSet=([0-9.]+) GiB \| MaxTGMem=(\d+) B \| SIMD=(\d+)", line)
        if m:
            phase0["device"] = {
                "name": m.group(1), "unified_memory": m.group(2) == "1", "metal4": m.group(3) == "1",
                "max_working_set_gib": float(m.group(4)), "max_tg_mem_bytes": int(m.group(5)), "simd_width": int(m.group(6)),
            }
        continue
    if line.startswith("=== PROBE A1"):
        section = "a1"; phase0["probe_a1"] = []; continue
    if line.startswith("=== PROBE A2"):
        section = "a2"; phase0["probe_a2"] = []; continue
    m = re.match(r"=== PROBE B: .*\(TG=(\d+), PSO G_max: T3a=(\d+), T3b=(\d+)\)", line)
    if m:
        section = "b"
        phase0["probe_b"] = {"tg_size": int(m.group(1)), "pso_g_max_t3a": int(m.group(2)),
                             "pso_g_max_t3b": int(m.group(3)), "workloads": []}
        continue
    m = re.match(r"=== PROBE C: .*\((\d+) loops, TG=(\d+), PSO G_max=(\d+)\)", line)
    if m:
        section = "c"
        phase0["probe_c"] = {"loops": int(m.group(1)), "tg_size": int(m.group(2)),
                             "pso_g_max": int(m.group(3)), "sizes": []}
        continue
    m = re.match(r"=== PROBE D: .*\(workload G_max=(\d+)\)", line)
    if m:
        section = "d"; phase0["probe_d"] = {"workload_g_max": int(m.group(1)), "runs": []}; continue
    if line.startswith("=== ") or line.startswith("[3/5]"):
        section = None; continue

    if section == "a1":
        m = re.match(r"(low|high)\s+(\d+)\s+(\d+)K \|\s+(\d+) \(over:\s*(\d+)\)\s+(\d+)->\s*(\d+)\s+(\d+)/(\d+)\s+(\d+)\s+" + NUM + r"$", line)
        if m:
            g = [int(x) for x in m.groups()[1:10]]
            phase0["probe_a1"].append({
                "reg_profile": m.group(1), "tg_size": g[0], "tg_mem_kib": g[1], "g_max": g[2],
                "overshoot_max_concurrent": g[3], "max_concurrent_at_g_max": g[4], "max_concurrent_at_g_max_plus_1": g[5],
                "timed_out_at_g_max": g[6], "timed_out_at_g_max_plus_1": g[7], "coherence_errs": g[8],
                "gpu_ms_at_g_max": float(m.group(11)),
            })
            continue
        m = re.match(r"(low|high)\s+(\d+)\s+(\d+) \| UNSUPPORTED", line)
        if m:
            phase0["probe_a1"].append({"reg_profile": m.group(1), "tg_size": int(m.group(2)),
                                       "tg_mem_kib": int(m.group(3)) // 1024, "unsupported": True})
    elif section == "a2":
        m = re.match(r"\s+(.+?)\s*: coherence_errs=(\d+)\s+timeouts=(\d+)\s+avg_gpu=" + NUM + " ms", line)
        if m:
            phase0["probe_a2"].append({"case": m.group(1), "coherence_errs": int(m.group(2)),
                                       "timeouts": int(m.group(3)), "avg_gpu_ms": float(m.group(4))})
    elif section == "b":
        m = re.match(r"--- Workload: (.+) ---", line)
        if m:
            workload = {"name": m.group(1), "tiers": []}
            phase0["probe_b"]["workloads"].append(workload)
            continue
        if workload is None:
            continue
        m = re.match(r"\s+Workload G_max: T3a=(\d+), T3b=(\d+) -> G=(\d+)", line)
        if m:
            workload.update({"g_max_t3a": int(m.group(1)), "g_max_t3b": int(m.group(2)), "g": int(m.group(3))})
            continue
        m = re.match(r"\s+(T\S+: .+?)\s+\|\s+" + NUM + r"ms\s+" + NUM + r"ms\s+" + NUM + r"ms \|\s+" + NUM + r"ms\s+" + NUM + r"us \|\s+" + NUM + r"\s+(\d+)$", line)
        if m:
            workload["tiers"].append({
                "tier": m.group(1), "gpu_p50_ms": float(m.group(2)), "gpu_p90_ms": float(m.group(3)),
                "gpu_p99_ms": float(m.group(4)), "wall_p50_ms": float(m.group(5)), "us_per_stage": float(m.group(6)),
                "max_diff": float(m.group(7)), "timeouts_or_errors": int(m.group(8)),
            })
            continue
        m = re.match(r"\s+(T\S+: .+?)\s+\|\s+(UNAVAILABLE|TIMED_OUT_AT_WARMUP)", line)
        if m:
            workload["tiers"].append({"tier": m.group(1), "status": m.group(2)})
    elif section == "c":
        m = re.match(r"\s+(\d+)MB\s+(\d+) \|\s+" + NUM + r"ms\s+" + NUM + r"GB/s \|\s+" + NUM + r"ms\s+" + NUM + r"GB/s \|\s+" + NUM + r"x$", line)
        if m:
            phase0["probe_c"]["sizes"].append({
                "size_mb": int(m.group(1)), "g": int(m.group(2)), "multi_ms": float(m.group(3)), "multi_gbps": float(m.group(4)),
                "persistent_ms": float(m.group(5)), "persistent_gbps": float(m.group(6)), "speedup": float(m.group(7)),
            })

    elif section == "d":
        m = re.match(r"\s+(.+?)\s+(\d+) \|\s+" + NUM + r"ms\s+" + NUM + r"ms\s+" + NUM + r"ms \|\s+(\d+)/(\d+)(.*)$", line)
        if m:
            phase0["probe_d"]["runs"].append({
                "occupancy": m.group(1), "g": int(m.group(2)), "gpu_p50_ms": float(m.group(3)),
                "gpu_p90_ms": float(m.group(4)), "gpu_p99_ms": float(m.group(5)),
                "timeouts": int(m.group(6)), "trials": int(m.group(7)),
                "tier": "T2b GPU-ICB" if "GPU-ICB" in m.group(8) else "T3a persistent",
            })
            continue
        m = re.search(r"completed (\d+) 16MB frames", line)
        if m:
            phase0["probe_d"]["compositor_frames"] = int(m.group(1))

if phase0:
    summary["phase0"] = phase0

with open(out_path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nWrote cross-chip report -> {out_path}")
PYEOF
