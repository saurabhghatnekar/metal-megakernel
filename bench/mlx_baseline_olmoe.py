#!/usr/bin/env python3
"""
Phase 3 Reference Oracle & MLX BF16 Baseline for allenai/OLMoE-1B-7B-0125-Instruct on Apple M2 Max.
Outputs:
  1. Exact safetensors shard & tensor inventory
  2. Exact greedy 128-token oracle + step-0 top-10 logits -> bench/olmoe_1b7b_golden.json
  3. Clean warm MLX BF16 decode tok/s (sync & async stream_generate, 256 tokens)
"""
import json, os, time
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = str(ROOT / "models" / "OLMoE-1B-7B")
OUT_ORACLE = str(ROOT / "bench" / "olmoe_1b7b_golden.json")

max_rec = mx.device_info()["max_recommended_working_set_size"]
mx.set_wired_limit(max_rec)
mx.set_cache_limit(512 * 1024 * 1024)

print(f"MLX {mx.__version__} | device={mx.default_device()} | wired_limit={max_rec/(1024**3):.2f} GiB")
t0 = time.perf_counter()
model, tokenizer = load(MODEL_DIR)
mx.eval(model.parameters())
print(f"Loaded OLMoE-1B-7B in {time.perf_counter() - t0:.2f}s | active={mx.get_active_memory()/(1024**3):.2f} GiB")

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

out_oracle, t_pre, t_dec, tps, top10 = run_greedy(128, record_top=True)
print(f"\nOracle warmup (128 toks): prefill={t_pre:.1f}ms | sync decode={tps:.2f} tok/s")
print(f"Step-0 top-5 logits: {top10[:5]}")
print(f"First 24 generated IDs: {out_oracle[:24]}")

with open(OUT_ORACLE, "w") as f:
    json.dump({
        "model": "allenai/OLMoE-1B-7B-0125-Instruct",
        "prompt_text": prompt_text,
        "prompt_ids": prompt_ids,
        "step0_top10": top10,
        "greedy_128": out_oracle,
    }, f, indent=2)
print(f"Saved golden oracle to {OUT_ORACLE}")

print("\n=== MLX-LM OLMoE-1B-7B BF16 Sync Decode (256 tokens, 3 warm runs) ===")
sync_list = []
for r in range(3):
    out, tp, td, tps, _ = run_greedy(256, record_top=False)
    assert out[:128] == out_oracle, "MLX nondeterminism!"
    sync_list.append(tps)
    print(f"  [mlx-lm sync run {r+1}/3] prefill={tp:5.1f}ms | gen=255 toks in {td:.3f}s = {tps:6.2f} tok/s ({1000.0/tps:.2f} ms/tok)")
print(f"  [mlx-lm sync SUMMARY] median={sorted(sync_list)[1]:.2f} tok/s")

print("\n=== MLX-LM OLMoE-1B-7B BF16 stream_generate() Async (256 tokens, 3 warm runs) ===")
sg_list = []
sampler = make_sampler(temp=0.0)
for r in range(3):
    last_tps = 0.0
    gen_ids = []
    for resp in stream_generate(model, tokenizer, prompt=prompt_text, max_tokens=256, sampler=sampler):
        gen_ids.append(resp.token)
        last_tps = resp.generation_tps
    sg_list.append(last_tps)
    print(f"  [mlx-lm stream_generate run {r+1}/3] gen={len(gen_ids)} toks | {last_tps:6.2f} tok/s ({1000.0/last_tps:.2f} ms/tok)")
print(f"  [mlx-lm stream_generate SUMMARY] median={sorted(sg_list)[1]:.2f} tok/s | peak={mx.get_peak_memory()/(1024**3):.2f} GiB")
