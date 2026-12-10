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
CHIP_SLUG="$(echo "$CHIP_RAW" | tr '[:upper:] ' '[:lower:]_' | tr -cd 'a-z0-9_')"
TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="results/cross_chip_${CHIP_SLUG}_${TS}.log"
JSON_FILE="results/cross_chip_${CHIP_SLUG}_${TS}.json"

echo "========================================================================" | tee "$LOG_FILE"
echo "Apple Silicon Cross-Chip Megakernel Suite" | tee -a "$LOG_FILE"
echo "  Chip     : $CHIP_RAW (${GPU_CORES} GPU cores, ${MEM_GB} GiB UMA)" | tee -a "$LOG_FILE"
echo "  macOS    : $OS_VER ($OS_BUILD)" | tee -a "$LOG_FILE"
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
python3 - "$LOG_FILE" "$JSON_FILE" "$CHIP_RAW" "$GPU_CORES" "$MEM_GB" "$OS_VER" "$OS_BUILD" "$RAN_QWEN3" "$RAN_OLMOE" "$RAN_INKLING" << 'PYEOF'
import json, re, sys

log_path, out_path, chip, gpu_cores, mem_gb, os_ver, os_build, rq, ro, ri = sys.argv[1:11]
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

with open(out_path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nWrote cross-chip report -> {out_path}")
PYEOF
