import json, struct
import numpy as np
import mlx.core as mx
from mlx_lm import load

from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent
model_dir = str(_ROOT / "models" / "Qwen3-0.6B")
golden_path = str(_ROOT / "bench" / "qwen3_06b_golden.json")
g = json.load(open(golden_path))
prompt_ids = g["prompt_ids"]
greedy_128 = g["greedy_128"]

model, tok = load(model_dir)
# Extract 16 real post-final_norm hidden vectors across the 128-tok generation!
ids = mx.array([prompt_ids + greedy_128[:32]])
h = model.model(ids)  # [1, L, 1024] after final norm!
mx.eval(h)
h_np = np.array(h[0, len(prompt_ids)-1:len(prompt_ids)+31].astype(mx.float32))  # [32, 1024]
print(f"Real Qwen3-0.6B final_norm ||x||_2: min={np.linalg.norm(h_np,axis=1).min():.2f}, mean={np.linalg.norm(h_np,axis=1).mean():.2f}, max={np.linalg.norm(h_np,axis=1).max():.2f}")

# Load exact lm_head.weight BF16
path = model_dir + "/model.safetensors"
with open(path, "rb") as f:
    hdr_len = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hdr_len))
    data_base = 8 + hdr_len
    s, e = hdr["lm_head.weight"]["data_offsets"]
    f.seek(data_base + s)
    lm_raw = np.frombuffer(f.read(e - s), dtype=np.uint16).reshape(151936, 1024)
lm_f32 = (lm_raw.astype(np.uint32) << 16).view(np.float32)
V, D = lm_f32.shape

# Build sketches: Per-row INT8, Group-64 INT4, Group-32 INT4
s8 = np.maximum(np.max(np.abs(lm_f32), axis=1, keepdims=True) / 127.0, 1e-12)
w8 = np.clip(np.round(lm_f32 / s8), -127, 127).astype(np.float32) * s8
e8 = np.linalg.norm(lm_f32 - w8, axis=1)

lm_g64 = lm_f32.reshape(V, 16, 64)
s4_64 = np.maximum(np.max(np.abs(lm_g64), axis=2, keepdims=True) / 7.0, 1e-12)
# Use FP16 scales as on GPU!
s4_64 = s4_64.astype(np.float16).astype(np.float32)
w4_64 = (np.clip(np.round(lm_g64 / s4_64), -7, 7).astype(np.float32) * s4_64).reshape(V, D)
e4_64 = np.linalg.norm(lm_f32 - w4_64, axis=1)

lm_g32 = lm_f32.reshape(V, 32, 32)
s4_32 = np.maximum(np.max(np.abs(lm_g32), axis=2, keepdims=True) / 7.0, 1e-12).astype(np.float16).astype(np.float32)
w4_32 = (np.clip(np.round(lm_g32 / s4_32), -7, 7).astype(np.float32) * s4_32).reshape(V, D)
e4_32 = np.linalg.norm(lm_f32 - w4_32, axis=1)

for name, w_hat, err_n, mb in [
    ("Per-row INT8", w8, e8, 156.8),
    ("Group-64 INT4", w4_64, e4_64, 83.2),
    ("Group-32 INT4", w4_32, e4_32, 88.1),
]:
    survs = []
    exact = 0
    for i in range(len(h_np)):
        x = h_np[i]
        xn = float(np.linalg.norm(x))
        yt = lm_f32 @ x
        true_top = int(np.argmax(yt))
        yh = w_hat @ x
        c0 = int(np.argmax(yh))
        L = float(lm_f32[c0] @ x)
        ub = yh + err_n * xn
        idx = np.where(ub >= L - 1e-4)[0]
        survs.append(len(idx))
        if idx[int(np.argmax(yt[idx]))] == true_top:
            exact += 1
    print(f"  {name:<15} ({mb:>5.1f} MB) | surv min={min(survs):>4} med={int(np.median(survs)):>4} max={max(survs):>5} ({np.mean(survs)/V*100:.3f}%) | exact={exact}/{len(h_np)}")
