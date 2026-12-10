"""Private, eager CK epilogue candidate. No kernel build or model integration.

The C02 ``output`` station is *dense row-major BF16 words*. Its inputs are
already-quantized per-row FP32 scales (not amax) and the unmodified packed
INT32 accumulator. C25 timed a different FP16 diagnostic, including RNG for
scales; use ``dense_first_epilogue`` on identical resident tensors instead.
Neither helper quantizes, overwrites an input, sets math modes, transfers data,
or synchronizes. Device support and a speedup require separate verification.
"""
from __future__ import annotations

import torch


_OUTPUT = {'bf16': torch.bfloat16, 'f16': torch.float16, 'float': torch.float32}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _check_tensor(tensor, dtype, device, name):
    _require(isinstance(tensor, torch.Tensor) and tensor.device == device and
             tensor.dtype == dtype and tensor.layout == torch.strided and
             tensor.is_contiguous() and not tensor.requires_grad,
             f'{name}: expected contiguous {dtype} on {device} (inference only)')


def _operands(packed, x_scale, w_scale, out_dtype, bias):
    _require(isinstance(out_dtype, str) and out_dtype in _OUTPUT, 'unknown output dtype')
    _require(isinstance(packed, torch.Tensor) and packed.device.type in
             ('cpu', 'npu', 'privateuseone'), 'expected resident CPU-test or NPU tensor')
    device, dtype = packed.device, _OUTPUT[out_dtype]
    _require(not torch.is_autocast_enabled(device.type), 'autocast must be off')
    _check_tensor(packed, torch.int32, device, 'accumulator_i32')
    _check_tensor(x_scale, torch.float32, device, 'activation_row_scale')
    _check_tensor(w_scale, torch.float32, device, 'weight_scale')
    if bias is not None:
        _check_tensor(bias, dtype, device, 'bias')
    _require(packed.ndim in (3, 4) and packed.shape[-1] == 16 and
             all(d > 0 for d in packed.shape), 'expected [T?, N/16, M, 16]')
    if device.type != 'cpu':
        # A raw-pointer GEMM wrote this allocation, not a format-aware torch op.
        # Logical contiguity alone does not prove physically plain GM storage.
        import torch_npu
        _require(torch_npu.get_npu_format(packed) in (0, 2), 'unexpected GM format')
    if packed.ndim == 3:
        packed = packed.unsqueeze(0)
    tiles, n1, m, n0 = packed.shape
    n = n1 * n0
    _require(x_scale.ndim == 1 and (tiles - 1) * m < x_scale.numel() <= tiles * m,
             'one scale per live row; only last M tile may be partial')
    # The audited weight scale is [N,1]; [N] has the identical channel order.
    _require(tuple(w_scale.shape) in ((n,), (n, 1)), 'expected N channel scales')
    _require(bias is None or tuple(bias.shape) == (n,), 'expected N output-dtype biases')
    return packed, w_scale.view(n), dtype


def _scaled(acc, rows, channels, bias, dtype):
    # acc is strictly INT32: the cast allocates new FP32 storage. Distinct eager
    # operations pin both binary32 rounding points (no FMA, no joined scales).
    work = acc.float()
    work.mul_(rows)
    work.mul_(channels)
    work.add_(0.0 if bias is None else bias.float())  # -0 + +0 is +0 in RNE
    return work.to(dtype=dtype)


def packed_epilogue(packed_i32, row_scale_f32, weight_scale_f32, *,
                    out_dtype='bf16', bias=None):
    """Scale in [T,N1,M,16] order, narrow once, then gather to [live_rows,N].

    ``packed_i32`` may omit T=1. ``row_scale_f32`` is exactly [live_rows];
    ``weight_scale_f32`` is [N] or [N,1]. Bias, when present, must already
    have the specified output dtype and shape [N]. Only the ``bf16`` result
    can be compared to the C02 output station. The other explicit options are
    diagnostics, not substitutes. Do not time a call that reads tensors back.
    """
    packed, w_scale, dtype = _operands(packed_i32, row_scale_f32, weight_scale_f32,
                                       out_dtype, bias)
    tiles, n1, m, n0 = packed.shape
    n, live = n1 * n0, row_scale_f32.numel()
    missing = tiles * m - live
    # Zero-pad only the small scale vector; never pad/repack the INT32 input.
    rows = torch.nn.functional.pad(row_scale_f32, (0, missing)) if missing else row_scale_f32
    result = _scaled(packed, rows.view(tiles, 1, m, 1), w_scale.view(1, n1, 1, n0),
                     None if bias is None else bias.view(1, n1, 1, n0), dtype)
    ordered = result.permute(0, 2, 1, 3)
    if not missing:
        return ordered.contiguous().view(live, n)
    # Materialize *only* actual output words, not a view on a padded GM copy.
    dense = result.new_empty((live, n))
    full = (tiles - 1) * m
    if full:
        dense[:full].view(tiles - 1, m, n1, n0).copy_(ordered[:-1])
    dense[full:].view(live - full, n1, n0).copy_(ordered[-1, :live-full])
    return dense


def dense_first_epilogue(packed_i32, row_scale_f32, weight_scale_f32, *,
                         out_dtype='bf16', bias=None):
    """Same contract; benchmark control that gathers INT32 before FP32 math."""
    packed, w_scale, dtype = _operands(packed_i32, row_scale_f32, weight_scale_f32,
                                       out_dtype, bias)
    tiles, n1, m, n0 = packed.shape
    dense = packed.permute(0, 2, 1, 3).contiguous().view(tiles * m, n1 * n0)
    return _scaled(dense[:row_scale_f32.numel()], row_scale_f32[:, None], w_scale,
                   bias, dtype)


def require_exact_output(actual, expected):
    """Untimed admission gate: trusted finite reference on the SAME device.

    Compare every word, including the sign of zero. Both tensors must already
    be dense in logical row/channel order. Do not use the dense-first control
    as the *only* reference: it runs the same backend. On C02 compare the
    independent scalar contract and/or its pinned SHA256. A difference or a
    nonfinite reference invalidates the experiment; no approximate fallback.
    """
    _require(isinstance(actual, torch.Tensor) and actual.dtype in _OUTPUT.values()
             and actual.ndim == 2 and actual.numel() > 0, 'invalid output station')
    _check_tensor(actual, actual.dtype, actual.device, 'output')
    _check_tensor(expected, actual.dtype, actual.device, 'expected output')
    _require(actual.shape == expected.shape, 'output station shape mismatch')
    _require(bool(expected.float().isfinite().all()), 'nonfinite reference output')
    word_dtype = torch.int32 if actual.dtype == torch.float32 else torch.int16
    _require(torch.equal(actual.view(word_dtype), expected.view(word_dtype)),
             'output station word mismatch')
