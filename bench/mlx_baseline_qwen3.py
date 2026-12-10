#!/usr/bin/env python3
"""
Phase 1 Reference Oracle & MLX BF16 Baseline for Qwen3-0.6B on Apple M2 Max.
Outputs:
  1. Exact safetensors tensor inventory
  2. Exact greedy 64-token oracle + step-0 top-10 logits -> bench/qwen3_06b_golden.json
  3. Clean warm MLX BF16 decode tok/s across 5 runs (256 tokens)
"""
import json, time, os
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from safetensors import safe_open

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = str(ROOT / "models" / "Qwen3-0.6B")
OUT_ORACLE = str(ROOT / "bench" / "qwen3_06b_golden.json")

with safe_open(os.path.join(MODEL_DIR, "model.safetensors"), framework="numpy") as f:
    keys = sorted(f.keys())
    print(f"Safetensors: {len(keys)} tensors")
    for k in keys[:18]:
        s = f.get_slice(k)
        print(f"  {k:<48} shape={s.get_shape()} dtype={s.get_dtype()}")
    print("  ...")
    for k in keys[-5:]:
        s = f.get_slice(k)
        print(f"  {k:<48} shape={s.get_shape()} dtype={s.get_dtype()}")

print("\nLoading Qwen3-0.6B in MLX BF16...")
t0 = time.perf_counter()
model, tokenizer = load(MODEL_DIR)
mx.eval(model.parameters())
print(f"Loaded in {time.perf_counter() - t0:.2f}s | device={mx.default_device()}")

prompt_text = "Write a lock-free SPSC ring buffer in Rust."
prompt_ids = tokenizer.encode(prompt_text)
print(f"Prompt ({len(prompt_ids)} toks): {prompt_ids}")

def run_greedy(n_tokens: int, record_top: bool = False):
    cache = make_prompt_cache(model)
    x = mx.array([prompt_ids], dtype=mx.int32)
    t_pre0 = time.perf_counter()
    logits = model(x, cache=cache)
    last_logits = logits[0, -1, :].astype(mx.float32)
    tok = int(mx.argmax(last_logits).item())
    mx.eval(last_logits)
    t_pre = (time.perf_counter() - t_pre0) * 1000.0

    top10 = None
    if record_top:
        vals = last_logits.tolist()
        top_idx = sorted(range(len(vals)), key=lambda i: vals[i], reverse=True)[:10]
        top10 = [[i, vals[i]] for i in top_idx]

    out = [tok]
    t_dec0 = time.perf_counter()
    for _ in range(n_tokens - 1):
        x = mx.array([[tok]], dtype=mx.int32)
        logits = model(x, cache=cache)
        tok = int(mx.argmax(logits[0, -1, :]).item())
        out.append(tok)
    t_dec = time.perf_counter() - t_dec0
    tps = (n_tokens - 1) / t_dec
    return out, t_pre, t_dec, tps, top10

# Warmup + generate 128-token golden oracle
out_oracle, t_pre, t_dec, tps, top10 = run_greedy(128, record_top=True)
print(f"\nOracle warmup (128 toks): prefill={t_pre:.1f}ms | decode={tps:.2f} tok/s")
print(f"Step-0 top-5 logits: {top10[:5]}")
print(f"First 24 generated IDs: {out_oracle[:24]}")
print(f"Decoded preview:\n{tokenizer.decode(out_oracle[:64])}\n")

os.makedirs(os.path.dirname(OUT_ORACLE), exist_ok=True)
with open(OUT_ORACLE, "w") as f:
    json.dump({
        "model": "Qwen/Qwen3-0.6B",
        "prompt_text": prompt_text,
        "prompt_ids": prompt_ids,
        "step0_top10": top10,
        "greedy_128": out_oracle,
    }, f, indent=2)
print(f"Saved golden oracle to {OUT_ORACLE}")

# Clean benchmark: 5 runs x 256 tokens (both raw step loop and mx.compile!)
print("\n=== MLX-LM BF16 DECODE BENCHMARK (256 tokens, 5 warm runs) ===")
tps_list = []
for r in range(5):
    out, tp, td, tps, _ = run_greedy(256, record_top=False)
    assert out[:128] == out_oracle, "MLX nondeterminism!"
    tps_list.append(tps)
    print(f"  [mlx-lm BF16 run {r+1}/5] prefill={tp:5.1f}ms | gen=255 toks in {td:.3f}s = {tps:6.2f} tok/s ({1000.0/tps:.2f} ms/tok)")

tps_sorted = sorted(tps_list)
print(f"  [mlx-lm BF16 SUMMARY] median={tps_sorted[2]:.2f} tok/s | mean={sum(tps_list)/5:.2f} tok/s")

# Also benchmark mlx_lm.stream_generate (standard user-facing API with async eval pipelining!)
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler
print("\n=== MLX-LM stream_generate() (async pipelined, 256 tokens, 5 warm runs) ===")
sg_list = []
sampler = make_sampler(temp=0.0)
for r in range(5):
    last_tps = 0.0
    gen_ids = []
    for resp in stream_generate(model, tokenizer, prompt=prompt_text, max_tokens=256, sampler=sampler):
        gen_ids.append(resp.token)
        last_tps = resp.generation_tps
    sg_list.append(last_tps)
    print(f"  [mlx-lm stream_generate run {r+1}/5] gen={len(gen_ids)} toks | {last_tps:6.2f} tok/s ({1000.0/last_tps:.2f} ms/tok)")
sg_sorted = sorted(sg_list)
print(f"  [mlx-lm stream_generate SUMMARY] median={sg_sorted[2]:.2f} tok/s | mean={sum(sg_list)/5:.2f} tok/s")
