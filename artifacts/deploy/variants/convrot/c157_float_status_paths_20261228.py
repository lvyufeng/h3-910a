"""C157 probe: which non-finite paths does the 910A float-status register catch, and does a
block-long sequence stay covered?

C156 showed the register flags an FP16 overflow that the hardware saturates to a finite
value (which isfinite().all() cannot see), costs 0.276 ms against 566 ms, and did not flag
inf*0 or host-copied non-finite values.  Before replacing the 0.472 s/block guard this probe
maps the remaining paths and checks that one clear at block start plus one read at block end
covers a long op sequence.  Synthetic tensors at production shapes; no model, weight, kernel
or store is used.
"""
import json
import statistics
import time

import torch
import torch_npu

DEV = 'npu:0'
SCALE = 0.08838834764831843
out = dict(torch=torch.__version__, torch_npu=torch_npu.__version__)


def status_tensor():
    return torch.zeros(8, device=DEV)


def clear(fs):
    torch_npu.npu_clear_float_status(fs)
    return fs


def read(fs):
    return [int(v) for v in torch_npu.npu_get_float_status(fs).cpu().tolist()]


def flagged(fs):
    return any(v != 0 for v in read(fs))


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


def case(name, build):
    fs = clear(status_tensor())
    result = build()
    out[name] = dict(status=read(fs), flagged=flagged(fs),
                     all_finite=bool(torch.isfinite(result).all()),
                     any_nan=bool(torch.isnan(result).any()),
                     any_inf=bool(torch.isinf(result).any()))
    return result


# --- overflow / NaN generation paths -------------------------------------------------
case('mul_overflow_fp16', lambda: torch.full((1024, 5376), 6.0e4, device=DEV,
                                             dtype=torch.float16) * 6.0e4)
case('div_zero_fp32', lambda: torch.ones(1024, 5376, device=DEV, dtype=torch.float32) / 0.0)
case('zero_div_zero_fp32', lambda: torch.zeros(1024, 5376, device=DEV, dtype=torch.float32) / 0.0)
case('inf_minus_inf_fp16', lambda: (torch.full((1024, 5376), float('inf'), device=DEV,
                                               dtype=torch.float16)
                                    - torch.full((1024, 5376), float('inf'), device=DEV,
                                                 dtype=torch.float16)))
case('sqrt_negative_fp32', lambda: torch.full((1024, 5376), -1.0, device=DEV,
                                              dtype=torch.float32).sqrt())
case('exp_overflow_fp16', lambda: torch.full((1024, 5376), 20.0, device=DEV,
                                             dtype=torch.float16).exp())
case('sum_overflow_fp32', lambda: (torch.full((1024, 5376), 3.0e38, device=DEV,
                                               dtype=torch.float32)).sum())
case('matmul_overflow_fp16', lambda: (torch.full((1024, 5376), 300.0, device=DEV,
                                                 dtype=torch.float16)
                                      @ torch.full((5376, 1024), 300.0, device=DEV,
                                                   dtype=torch.float16)))
case('max_fp16_times_scale', lambda: (torch.full((1024, 5376), 65504.0, device=DEV,
                                                 dtype=torch.float16) * SCALE))
case('finite_reference', lambda: torch.randn(1024, 5376, device=DEV, dtype=torch.float16) * SCALE)

# --- coverage: one clear, one overflow in the middle, many clean ops afterwards --------
fs = clear(status_tensor())
x = torch.randn(1024, 5376, device=DEV, dtype=torch.float16)
for _ in range(50):
    x = (x * SCALE).contiguous()
overflow = torch.full((1024, 5376), 6.0e4, device=DEV, dtype=torch.float16) * 6.0e4
for _ in range(50):
    x = (x * SCALE).contiguous()
out['coverage_overflow_in_middle'] = dict(status=read(fs), flagged=flagged(fs),
                                          overflow_tensor_all_finite=bool(
                                              torch.isfinite(overflow).all()))
del x, overflow

# --- coverage: the same sequence with no overflow must stay clean ----------------------
fs = clear(status_tensor())
y = torch.randn(1024, 5376, device=DEV, dtype=torch.float16)
for _ in range(100):
    y = (y * SCALE).contiguous()
out['coverage_clean_sequence'] = dict(status=read(fs), flagged=flagged(fs),
                                      all_finite=bool(torch.isfinite(y).all()))
del y

# --- does a later clean op clear an earlier flag? --------------------------------------
fs = clear(status_tensor())
bad = torch.full((1024, 5376), 6.0e4, device=DEV, dtype=torch.float16) * 6.0e4
clean = (torch.randn(1024, 5376, device=DEV, dtype=torch.float16) * SCALE).contiguous()
out['flag_persists_after_clean_op'] = dict(status=read(fs), flagged=flagged(fs))
del bad, clean

# --- cost of the proposed monitor ------------------------------------------------------
q = torch.randn(1, 56, 12992, 128, device=DEV, dtype=torch.float16)
k = torch.randn_like(q)
v = torch.randn_like(q)
out['cost_monitor_per_block'] = timeit(lambda: read(clear(status_tensor())), rounds=9, warmup=3)
out['cost_isfinite_qkv'] = timeit(lambda: (q.isfinite().all(), k.isfinite().all(),
                                           v.isfinite().all()))
live = torch.randn(12992, 5376, device=DEV, dtype=torch.float16)
out['cost_isfinite_live_per_step'] = timeit(lambda: bool(live.isfinite().all()))
print(json.dumps(out))
