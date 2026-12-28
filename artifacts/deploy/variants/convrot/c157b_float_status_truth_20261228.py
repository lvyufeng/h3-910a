"""C157b: ground truth of what a 910A tensor contains versus what the device-side boolean
reductions report.

C157 showed dev_isfinite_all=True together with dev_any_nan=True on the same tensor, so the
two device-side guards disagree.  This probe moves the raw bit patterns to the host as
integers (which cannot be sanitised) and decodes them there, then compares with the
device-side isfinite().all() / isnan().any() / isinf().any() answers.
"""
import json

import torch
import torch_npu

DEV = 'npu:0'
out = {}


def decode_fp16(bits):
    import struct
    vals = []
    for b in bits:
        v = struct.unpack('<e', struct.pack('<H', int(b) & 0xffff))[0]
        vals.append(v)
    return vals


def host_truth(x):
    if x.dtype == torch.float16:
        bits = x.view(torch.int16).cpu().flatten().tolist()
        vals = decode_fp16(bits)
    else:
        bits = x.view(torch.int32).cpu().flatten().tolist()
        import struct
        vals = [struct.unpack('<f', struct.pack('<I', int(b) & 0xffffffff))[0] for b in bits]
    n_nan = sum(1 for v in vals if v != v)
    n_inf = sum(1 for v in vals if v in (float('inf'), float('-inf')))
    n_nonfinite = n_nan + n_inf
    return dict(total=len(vals), host_nan=n_nan, host_inf=n_inf, host_nonfinite=n_nonfinite,
                sample=[repr(v) for v in vals[:4]])


def device_checks(x):
    return dict(dev_isfinite_all=bool(x.isfinite().all()),
                dev_isnan_any=bool(x.isnan().any()),
                dev_isinf_any=bool(x.isinf().any()),
                dev_isfinite_sum=int(x.isfinite().sum()),
                dev_isnan_sum=int(x.isnan().sum()),
                dev_isinf_sum=int(x.isinf().sum()))


cases = {
    'div_zero_fp32': lambda: torch.ones(256, 5376, device=DEV, dtype=torch.float32) / 0.0,
    'zero_div_zero_fp32': lambda: torch.zeros(256, 5376, device=DEV, dtype=torch.float32) / 0.0,
    'inf_minus_inf_fp16': lambda: (torch.full((256, 5376), float('inf'), device=DEV, dtype=torch.float16)
                                   - torch.full((256, 5376), float('inf'), device=DEV, dtype=torch.float16)),
    'mul_overflow_fp16': lambda: (torch.full((256, 5376), 6.0e4, device=DEV, dtype=torch.float16)
                                  * 6.0e4),
    'host_copy_inf_fp16': lambda: torch.full((256,), float('inf'), dtype=torch.float16).to(DEV),
    'host_copy_nan_fp16': lambda: torch.full((256,), float('nan'), dtype=torch.float16).to(DEV),
    'finite_reference': lambda: torch.randn(256, 5376, device=DEV, dtype=torch.float16),
}
for name, build in cases.items():
    x = build()
    out[name] = dict(host=host_truth(x), device=device_checks(x))
    del x
print(json.dumps(out))
