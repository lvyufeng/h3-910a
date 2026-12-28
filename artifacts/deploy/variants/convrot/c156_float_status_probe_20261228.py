"""C156 probe: does the 910A have a dedicated overflow/non-finite detector, and what does it catch?

MindSpeed utils (artifacts/diagnostics/round130/native_sources/utils.py) use
torch_npu.npu_get_float_status / npu_clear_float_status on a tiny 8-element tensor and raise
"Unsupported api when soc_version >= Ascend910B1" on newer parts, so on Ascend910A the
hardware float status register is the supported overflow detector.  This probe checks
availability, cost, and detection semantics against the C150/C152 finiteness guard.
No model, weight, kernel or store is used; tensors are synthetic at the production shapes.
"""
import json
import statistics
import time

import torch
import torch_npu

DEV = 'npu:0'
SCALE = 0.08838834764831843
out = dict(torch=torch.__version__, torch_npu=torch_npu.__version__,
           has_get=hasattr(torch_npu, 'npu_get_float_status'),
           has_clear=hasattr(torch_npu, 'npu_clear_float_status'))
try:
    out['device_name'] = torch.npu.get_device_name(0)
except Exception as exc:
    out['device_name'] = type(exc).__name__
for name in ('_npu_get_soc_version', '_npu_is_bf16_supported'):
    try:
        out[name] = getattr(torch_npu._C, name)()
    except Exception as exc:
        out[name] = type(exc).__name__ + ':' + str(exc)[:60]


def status_tensor():
    return torch.zeros(8, device=DEV)


def clear(fs):
    torch_npu.npu_clear_float_status(fs)
    return fs


def read(fs):
    return torch_npu.npu_get_float_status(fs).cpu().tolist()


def timeit(fn, rounds=5, warmup=2):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        fn()
        torch.npu.synchronize()
        ts.append(time.perf_counter() - t0)
    return dict(median_s=round(statistics.median(ts), 6), min_s=round(min(ts), 6),
                max_s=round(max(ts), 6))


if not (out['has_get'] and out['has_clear']):
    print(json.dumps(out))
    raise SystemExit(0)

# 1. finite arithmetic: no flag expected
fs = clear(status_tensor())
x = torch.randn(1024, 5376, device=DEV, dtype=torch.float16)
y = (x * 0.5).sum()
out['finite_math'] = dict(status=read(fs), all_finite=bool(torch.isfinite(y)))

# 2. overflow produced by arithmetic
fs = clear(status_tensor())
big = torch.full((1024, 5376), 6.0e4, device=DEV, dtype=torch.float16)
z = big * big
out['arith_overflow'] = dict(status=read(fs), all_finite=bool(torch.isfinite(z).all()),
                             any_inf=bool(torch.isinf(z).any()))

# 3. NaN produced by arithmetic
fs = clear(status_tensor())
a = torch.full((64,), float('inf'), device=DEV, dtype=torch.float16)
b = a * 0.0
out['arith_nan'] = dict(status=read(fs), any_nan=bool(torch.isnan(b).any()))

# 4. pre-existing non-finite copied from the host, no arithmetic
fs = clear(status_tensor())
h = torch.full((1024, 5376), float('inf'), dtype=torch.float16)
d = h.to(DEV)
out['copy_inf'] = dict(status=read(fs), all_finite=bool(torch.isfinite(d).all()))

# 5. the same copy followed by the production q*SCALE multiply
fs = clear(status_tensor())
d2 = h.to(DEV)
s = (d2 * SCALE).contiguous()
out['copy_inf_then_scale'] = dict(status=read(fs), all_finite=bool(torch.isfinite(s).all()))

# 6. a NaN copied from the host, then multiplied
fs = clear(status_tensor())
hn = torch.full((1024, 5376), float('nan'), dtype=torch.float16)
dn = hn.to(DEV)
sn = (dn * SCALE).contiguous()
out['copy_nan_then_scale'] = dict(status=read(fs), all_finite=bool(torch.isfinite(sn).all()))

# 7. finite copy of the production shape, then scale (must stay clean)
fs = clear(status_tensor())
hf = torch.randn(1, 56, 12992, 128, dtype=torch.float16)
qf = hf.to(DEV)
sf = (qf * SCALE).contiguous()
out['finite_copy_then_scale'] = dict(status=read(fs), all_finite=bool(torch.isfinite(sf).all()))
del qf, sf, hf

# 8. cost at the production shapes
q = torch.randn(1, 56, 12992, 128, device=DEV, dtype=torch.float16)
k = torch.randn_like(q)
v = torch.randn_like(q)
out['cost_clear_read'] = timeit(lambda: read(clear(status_tensor())))
out['cost_isfinite_qkv'] = timeit(lambda: (q.isfinite().all(), k.isfinite().all(),
                                           v.isfinite().all()))
out['cost_isfinite_scaled_q'] = timeit(lambda: bool(((q * SCALE).contiguous()).isfinite().all()))
print(json.dumps(out))
