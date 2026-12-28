"""4090 operator-level profile at the 910A production shapes (GPU 0, standalone).

Mirrors the 910A measurements of C149/C150 per component:
  attention (pre-scaled q, scale=1), the q/k/v finiteness checks, the four INT8
  projections, the activation rotation+quantisation chain (the very same
  activation_lane/_activation910a code, executed on CUDA) and the BF16 word store.
Prints bounded JSON with median/min/max seconds; never prints tensors.
"""
import json
import statistics
import sys
import time

import torch

sys.path.insert(0, '/data/e2e4090_profile')
import activation_lane as lane  # noqa: E402
import activation910a as a910  # noqa: E402

DEV = torch.device('cuda:0')
H, HEADS, D, F = 5376, 56, 128, 14336
N, L = 12992, 12990
SCALE = 0.08838834764831843
TILE = 1024
SPECS = (('qkv', 5376, 21504), ('out', 7168, 5376), ('fc1', 5376, 28672), ('fc2', 14336, 5376))


def timeit(fn, rounds=7, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return dict(median_s=round(statistics.median(ts), 6), min_s=round(min(ts), 6),
                max_s=round(max(ts), 6))


out = dict(device=torch.cuda.get_device_name(0), torch=torch.__version__,
           capability=list(torch.cuda.get_device_capability(0)), rows=N, tile=TILE)

q = torch.randn(1, HEADS, N, D, device=DEV, dtype=torch.float16)
k = torch.randn_like(q)
v = torch.randn_like(q)
s = (q * SCALE).contiguous()
out['attention_sdpa'] = timeit(lambda: torch.nn.functional.scaled_dot_product_attention(s, k, v))
out['attention_q_scale_copy'] = timeit(lambda: (q * SCALE).contiguous())
out['isfinite_qkv'] = timeit(lambda: (bool(q.isfinite().all()), bool(k.isfinite().all()),
                                      bool(v.isfinite().all())))
out['scaled_q_isfinite'] = timeit(lambda: bool(s.isfinite().all()))

for name, kdim, nout in SPECS:
    a = torch.randint(-127, 127, (N, kdim), device=DEV, dtype=torch.int8)
    b = torch.randint(-127, 127, (kdim, nout), device=DEV, dtype=torch.int8)
    try:
        out['int8_mm_' + name] = timeit(lambda: torch._int_mm(a, b))
    except Exception as exc:
        out['int8_mm_' + name] = dict(unavailable=type(exc).__name__)
    ab = a.to(torch.bfloat16)
    bb = b.to(torch.bfloat16)
    out['bf16_mm_' + name] = timeit(lambda: ab @ bb)
    del a, b, ab, bb
    torch.cuda.empty_cache()

activation_total = 0.0
store_total = 0.0
per_projection = {}
for name, kdim, nout in SPECS:
    x = (torch.randn(N, kdim, device=DEV, dtype=torch.float32) * 0.05)
    f = torch.randn(TILE, nout, device=DEV, dtype=torch.float32)

    def act_all(x=x):
        return [lane._activation_math(torch, x[i:i + TILE].contiguous())
                for i in range(0, N, TILE)]

    def store_all(f=f):
        return [lane.word_store(torch, f) for _ in range(13)]

    a_t = timeit(act_all, rounds=5, warmup=2)
    s_t = timeit(store_all, rounds=5, warmup=2)
    per_projection[name] = dict(activation=a_t, word_store=s_t)
    activation_total += a_t['median_s']
    store_total += s_t['median_s']
    del x, f
    torch.cuda.empty_cache()
out['activation_math_52_calls'] = dict(per_projection=per_projection,
                                       total_median_s=round(activation_total, 6))
out['word_store_52_calls'] = dict(total_median_s=round(store_total, 6))

payload = 387359232
host = torch.empty(payload, dtype=torch.uint8).pin_memory()
dst = torch.empty(payload, dtype=torch.uint8, device=DEV)
out['h2d_387MB'] = timeit(lambda: dst.copy_(host, non_blocking=False))
out['h2d_387MB_note'] = 'pinned host buffer to device, synchronous copy'
print(json.dumps(out))
