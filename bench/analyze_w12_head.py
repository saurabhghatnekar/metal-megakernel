import json, struct, time
import numpy as np

from pathlib import Path
path = str(Path(__file__).resolve().parent.parent / "models" / "Qwen3-0.6B" / "model.safetensors")
t0 = time.time()
with open(path, "rb") as f:
    hdr_len = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hdr_len))
    data_base = 8 + hdr_len

    # 1. Analyze BF16 exponent histogram across all 28 layer linear projections + lm_head
    body_hist = np.zeros(256, dtype=np.int64)
    head_hist = np.zeros(256, dtype=np.int64)
    per_tensor_worst = []

    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        if not (name.endswith("_proj.weight") or name == "lm_head.weight"):
            continue
        s, e = info["data_offsets"]
        f.seek(data_base + s)
        raw = np.frombuffer(f.read(e - s), dtype=np.uint16)
        exps = (raw >> 7) & 0xFF
        h = np.bincount(exps, minlength=256)
        if name == "lm_head.weight":
            head_hist += h
            lm_raw = raw.reshape(info["shape"])
        else:
            body_hist += h
            # Check best 15-exp window (with exp=0 mapped separately -> 14 exps + 0, or 15 exps + escape)
            # Best window [eb .. eb+13] plus exact exp==0:
            best14 = 0
            best_eb = 0
            for eb in range(1, 240):
                cov = int(h[0]) + int(h[eb:eb+14].sum())
                if cov > best14:
                    best14 = cov
                    best_eb = eb
            out_rate = 1.0 - best14 / raw.size
            per_tensor_worst.append((out_rate, best_eb, name, raw.size - best14))

print(f"Scanned all projection weights in {time.time() - t0:.2f}s")
total_body = body_hist.sum()
print(f"\n=== 1. LOSSLESS W12 EXPONENT ANALYSIS (28 layers = {total_body/1e6:.2f}M BF16 weights) ===")
for k in [14, 15]:
    best_cov, best_eb = 0, 0
    for eb in range(1, 240):
        cov = (int(body_hist[0]) if k == 14 else 0) + int(body_hist[eb:eb+k].sum())
        if cov > best_cov:
            best_cov, best_eb = cov, eb
    outliers = total_body - best_cov
    print(f"  Global W12 (k={k} exps + {'zero+' if k==14 else ''}escape): E_base={best_eb}..{best_eb+k-1} | covered={best_cov/total_body*100:.4f}% | outliers={outliers} ({outliers/total_body*100:.4f}%)")

# Per-tensor optimal E_base (14 exps + zero + escape)
per_tensor_worst.sort(reverse=True)
tot_per_tensor_outliers = sum(x[3] for x in per_tensor_worst)
print(f"  Per-tensor W12 (14 exps + zero + escape): total outliers = {tot_per_tensor_outliers} / {total_body} ({tot_per_tensor_outliers/total_body*100:.5f}%)")
print("  Worst 5 tensors:")
for rate, eb, name, cnt in per_tensor_worst[:5]:
    print(f"    {name:<48} E_base={eb} outliers={cnt:>7} ({rate*100:.4f}%)")

# Also check zero-with-mantissa (BF16 subnormals) vs exact zero
print(f"  Body exp==0 count: {body_hist[0]} ({body_hist[0]/total_body*100:.4f}%)")
print("  Top body exponents:")
top_exps = np.argsort(body_hist)[::-1][:18]
for ex in sorted(top_exps):
    if body_hist[ex] > 0:
        print(f"    exp={ex:>3} (2^{ex-127:>4}): {body_hist[ex]:>11} ({body_hist[ex]/total_body*100:.4f}%)")

# 2. Certified Two-Stage Exact LM Head analysis on real lm_head.weight [151936, 1024]
print(f"\n=== 2. CERTIFIED 2-STAGE EXACT LM HEAD ANALYSIS ([151936, 1024] = 311.2 MB BF16) ===")
# Convert lm_head BF16 -> FP32
lm_f32 = (lm_raw.astype(np.uint32) << 16).view(np.float32)  # [151936, 1024]
V, D = lm_f32.shape

# Generate realistic unit-RMSNorm-like hidden states from actual embedding rows + random Gaussian + scaled norm!
# Real Qwen3 final_norm(h) has ||x||_2 ~ 35-65 with strong direction aligned to top vocab tokens!
rng = np.random.default_rng(42)
# Use actual lm_head rows perturbed with noise (mimics real token logits with top ~ 16-20 and runner-up ~ 15-19!)
test_xs = []
for tok_id in [4710, 576, 481, 1096, 715]:
    v = lm_f32[tok_id]
    v = v / np.linalg.norm(v)
    noise = rng.standard_normal(D).astype(np.float32)
    noise /= np.linalg.norm(noise)
    # Typical Qwen3 final norm hidden vector has ||x||_2 ~ 45 and cosine ~ 0.35 with top vocab token -> top logit ~ 17
    x = (0.38 * v + 0.925 * noise) * 45.0
    test_xs.append(x.astype(np.float32))

# Evaluate:
# (a) Per-row symmetric INT8 (155.6 MB + 1.2 MB = 156.8 MB, 1.98x smaller)
row_max = np.max(np.abs(lm_f32), axis=1, keepdims=True)
s8 = np.maximum(row_max / 127.0, 1e-12)
q8 = np.clip(np.round(lm_f32 / s8), -127, 127).astype(np.int8)
w8_hat = q8.astype(np.float32) * s8
e8 = np.linalg.norm(lm_f32 - w8_hat, axis=1)  # exact L2 residual norm per row!

# (b) Group-64 symmetric INT4 (77.8 MB + 4.8 MB scales + 0.6 MB err = 83.2 MB, 3.74x smaller)
lm_g = lm_f32.reshape(V, D // 64, 64)
gmax = np.max(np.abs(lm_g), axis=2, keepdims=True)
s4g = np.maximum(gmax / 7.0, 1e-12)
q4g = np.clip(np.round(lm_g / s4g), -7, 7).astype(np.int8)
w4g_hat = (q4g.astype(np.float32) * s4g).reshape(V, D)
e4g = np.linalg.norm(lm_f32 - w4g_hat, axis=1)

# (c) Group-32 symmetric INT4 (77.8 MB + 9.7 MB scales + 0.6 MB err = 88.1 MB, 3.53x smaller)
lm_g32 = lm_f32.reshape(V, D // 32, 32)
gmax32 = np.max(np.abs(lm_g32), axis=2, keepdims=True)
s4g32 = np.maximum(gmax32 / 7.0, 1e-12)
q4g32 = np.clip(np.round(lm_g32 / s4g32), -7, 7).astype(np.int8)
w4g32_hat = (q4g32.astype(np.float32) * s4g32).reshape(V, D)
e4g32 = np.linalg.norm(lm_f32 - w4g32_hat, axis=1)

for label, w_hat, err_n, mb in [
    ("Per-row INT8", w8_hat, e8, 156.8),
    ("Group-64 INT4", w4g_hat, e4g, 83.2),
    ("Group-32 INT4", w4g32_hat, e4g32, 88.1),
]:
    survs = []
    exact_ok = 0
    for x in test_xs:
        x_norm = float(np.linalg.norm(x))
        y_true = lm_f32 @ x
        true_top = int(np.argmax(y_true))
        y_hat = w_hat @ x
        # Stage 1 top candidate exact lower bound:
        c0 = int(np.argmax(y_hat))
        L = float(lm_f32[c0] @ x)
        ub = y_hat + err_n * x_norm
        mask = ub >= L - 1e-5
        surv_idx = np.where(mask)[0]
        survs.append(len(surv_idx))
        # Stage 2 exact check on survivors
        best_s = surv_idx[int(np.argmax(y_true[surv_idx]))]
        if best_s == true_top:
            exact_ok += 1
    print(f"  {label:<15} ({mb:>5.1f} MB) | mean_err={err_n.mean():.4f} | survivors={survs} (avg {np.mean(survs):.1f}/{V} = {np.mean(survs)/V*100:.3f}%) | exact={exact_ok}/{len(test_xs)}")
