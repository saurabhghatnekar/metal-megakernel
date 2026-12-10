#!/usr/bin/env python3
"""
Direct same-machine Apple M2 Max MLX-VLM (inkling2-mlx) baseline for Inkling 2 Mini!
Loads the EXACT local models/Inkling-2-Mini NVFP4+MXFP8 checkpoint and benchmarks
plain async-pipelined MLX decode (and optional DSpark speculative decoding) on the
exact same 4 golden prompts (arith, code, prose, think) as inkling-mk.
"""
import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

# Stub unused audio-only import (mlx_audio.dsp) triggered by inkling/__init__.py
_ma = types.ModuleType("mlx_audio")
_mad = types.ModuleType("mlx_audio.dsp")
_mad.hanning = _mad.mel_filters = _mad.stft = None
sys.modules.setdefault("mlx_audio", _ma)
sys.modules.setdefault("mlx_audio.dsp", _mad)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "inkling2-mlx"))

import mlx.core as mx
from mlx_vlm.utils import load_model

MODEL_DIR = ROOT / "models" / "Inkling-2-Mini"
GOLDEN_PATH = ROOT / "bench" / "inkling_golden.json"


def run_mlx_plain(model, prompt_ids, max_tokens: int, async_pipe: bool = True):
    lm = model.language_model
    cache = lm.make_cache()
    x = mx.array([prompt_ids], dtype=mx.int32)

    t_pre0 = time.perf_counter()
    out = lm(x, cache=cache)
    logits = out.logits[:, -1, :]
    y = mx.argmax(logits, axis=-1)
    mx.eval(y)
    tok = int(y.item())
    t_pre_ms = (time.perf_counter() - t_pre0) * 1e3

    gen = [tok]
    t_dec0 = time.perf_counter()
    if async_pipe:
        # Standard MLX async-pipelined decode (overlaps Python graph build with GPU execution)
        next_x = y[:, None]
        for step in range(max_tokens - 1):
            out = lm(next_x, cache=cache)
            next_y = mx.argmax(out.logits[:, -1, :], axis=-1)
            mx.async_eval(next_y)
            if step > 0:
                tok = int(prev_y.item())
                gen.append(tok)
                if tok == 2 or tok == 200006:
                    break
            prev_y = next_y
            next_x = next_y[:, None]
        if max_tokens > 1 and len(gen) < max_tokens:
            mx.eval(prev_y)
            gen.append(int(prev_y.item()))
    else:
        for _ in range(max_tokens - 1):
            out = lm(mx.array([[tok]], dtype=mx.int32), cache=cache)
            y = mx.argmax(out.logits[:, -1, :], axis=-1)
            mx.eval(y)
            tok = int(y.item())
            gen.append(tok)
            if tok == 2 or tok == 200006:
                break
    t_dec = time.perf_counter() - t_dec0
    n_gen = max(1, len(gen) - 1)
    return gen, t_pre_ms, t_dec, n_gen / t_dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--sync", action="store_true", help="Also run synchronous mx.eval loop")
    ap.add_argument("--dspark", action="store_true", help="Also test MLX DSpark speculative decoding")
    ap.add_argument("--skip-plain", action="store_true", help="Skip plain decode loop")
    args = ap.parse_args()

    print(f"MLX {mx.__version__} | device={mx.default_device()} | FAST_DECODE={os.environ.get('INKLING2_FAST_DECODE', '1')}")
    t0 = time.perf_counter()
    max_rec = mx.device_info()["max_recommended_working_set_size"]
    mx.set_wired_limit(max_rec)
    mx.set_cache_limit(512 * 1024 * 1024)
    model = load_model(MODEL_DIR)
    # Drop vision tower to match text-only inkling-mk working set fairly!
    if hasattr(model, "vision_tower"):
        model.vision_tower = None
        mx.clear_cache()
    load_s = time.perf_counter() - t0
    active_gb = mx.get_active_memory() / (1024 ** 3)
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    print(f"Loaded Inkling-2-Mini in MLX in {load_s:.2f}s | wired_limit={max_rec/(1024**3):.2f} GiB | active={active_gb:.2f} GiB | peak={peak_gb:.2f} GiB")

    with open(GOLDEN_PATH) as f:
        cases = json.load(f)["cases"]

    # Warmup 4 tokens on first prompt to compile Metal graphs/kernels
    warm_ids = cases[0]["prompt_ids"]
    run_mlx_plain(model, warm_ids, 4, async_pipe=True)
    mx.clear_cache()

    print(f"\n=== Local MLX-VLM (inkling2-mlx) Plain Decode Baseline (M2 Max, max_toks={args.steps}, temp=0.0) ===")
    print(f"{'Case':8} | {'Mode':16} | {'Toks':>5} | {'Prefill':>8} | {'Wall s':>7} | {'tok/s':>7} | {'ms/tok':>7} | {'Peak GiB':>8}")
    print("-" * 86)

    async_tps = []
    for c in ([] if args.skip_plain else cases):
        if args.only and args.only not in c["name"]:
            continue
        mx.reset_peak_memory()
        gen, tp_ms, td_s, tps = run_mlx_plain(model, c["prompt_ids"], args.steps, async_pipe=True)
        pk = mx.get_peak_memory() / (1024 ** 3)
        n_gen = len(gen) - 1
        async_tps.append(tps)
        print(f"{c['name']:8} | {'MLX Async (T=1)':16} | {n_gen:5d} | {tp_ms:6.1f}ms | {td_s:7.3f} | {tps:7.2f} | {1000.0/tps:7.2f} | {pk:8.2f}")

        if args.sync:
            mx.reset_peak_memory()
            gen_s, tp_s, td_ss, tps_s = run_mlx_plain(model, c["prompt_ids"], args.steps, async_pipe=False)
            pk_s = mx.get_peak_memory() / (1024 ** 3)
            print(f"{c['name']:8} | {'MLX Sync  (T=1)':16} | {len(gen_s)-1:5d} | {tp_s:6.1f}ms | {td_ss:7.3f} | {tps_s:7.2f} | {1000.0/tps_s:7.2f} | {pk_s:8.2f}")

    if len(async_tps) > 1:
        mean_tps = sum(async_tps) / len(async_tps)
        print("-" * 86)
        print(f"{'MEAN':8} | {'MLX Async (T=1)':16} | {'':>5} | {'':>8} | {'':>7} | {mean_tps:7.2f} | {1000.0/mean_tps:7.2f} |")

    if args.dspark:
        from mlx_vlm.speculative.drafters import load_drafter
        from mlx_vlm.speculative.dflash import _dflash_rounds
        print("\nLoading MLX DSpark drafter...")
        td0 = time.perf_counter()
        draft, kind = load_drafter(str(MODEL_DIR))
        mx.eval(draft.parameters())
        print(f"Loaded DSpark drafter (kind={kind}) in {time.perf_counter() - td0:.2f}s | active={mx.get_active_memory()/(1024**3):.2f} GiB")

        def run_dspark_case(prompt_ids, block_size: int):
            lm = model.language_model
            cache = lm.make_cache()
            inp = mx.array([prompt_ids], dtype=mx.int32)
            capture_ids = list(draft.config.target_layer_ids)
            out = lm(inp, cache=cache, capture_layer_ids=capture_ids)
            first_y = mx.argmax(out.logits[:, -1, :], axis=-1)
            hidden = mx.concatenate(out.hidden_states, axis=-1)
            mx.eval(first_y, hidden)
            bonus = int(first_y.item())
            sampler = lambda l: mx.argmax(l, axis=-1)
            t0 = time.perf_counter()
            toks = [bonus]
            for tok, _ in _dflash_rounds(
                model, draft, cache, hidden,
                thinking_budget_criteria=None,
                first_bonus=bonus,
                max_tokens=args.steps - 1,
                sampler=sampler,
                draft_block_size=block_size,
                token_dtype=mx.int32,
                greedy_sampling=True,
            ):
                toks.append(int(tok))
                if int(tok) == 2 or int(tok) == 200006 or len(toks) >= args.steps:
                    break
            dt = time.perf_counter() - t0
            n_gen = max(1, len(toks) - 1)
            return toks, dt, n_gen / dt

        # Warmup 1 round
        run_dspark_case(cases[0]["prompt_ids"], 4)
        mx.clear_cache()

        print(f"\n=== Local MLX-VLM (inkling2-mlx) + DSpark Speculative Baseline (M2 Max, max_toks={args.steps}, temp=0.0) ===")
        for bs in (4, 8):
            tps_all = []
            for c in cases:
                if args.only and args.only not in c["name"]:
                    continue
                mx.reset_peak_memory()
                toks, dt, tps = run_dspark_case(c["prompt_ids"], bs)
                pk = mx.get_peak_memory() / (1024 ** 3)
                tps_all.append(tps)
                print(f"{c['name']:8} | MLX+DSpark (B={bs}) | {len(toks)-1:5d} | {'(pre)':>8} | {dt:7.3f} | {tps:7.2f} | {1000.0/tps:7.2f} | {pk:8.2f}")
            if len(tps_all) > 1:
                m = sum(tps_all) / len(tps_all)
                print(f"{'MEAN':8} | MLX+DSpark (B={bs}) | {'':>5} | {'':>8} | {'':>7} | {m:7.2f} | {1000.0/m:7.2f} |")


if __name__ == "__main__":
    main()
