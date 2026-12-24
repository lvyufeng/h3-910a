"""C140 exact-FP32 audio convolution routing for the native audio decode.

C139's native audio decode ran after the generation conditioning had set
``ACL_PRECISION_MODE=must_keep_origin_dtype``.  On the selected 910A/CANN
stack, torch_npu lowers the original audio ``dec_in_proj`` Conv1d to a
Conv2D [2,32,1,178] x [2048,32,1,1] with ACL_FLOAT inputs; the AIcoreEngine
then has no FP32 Conv2D kernel and raises EZ3002.  A fresh decode process
without that option completes the same native call (C138 preflight 2/3 and
C140 default-mode preflight), so the failure is a precision-mode leak from
generation into decode, not a video-input or sampler-data problem.

This module keeps the generation's exact FP32 precision requirement and
replaces only the unsupported native Conv1d/ConvTranspose1d dispatch during
``model.decode_latent`` with the already-audited C111/C115 exact FP32
algorithm: exact signed normal-Half limb transport, <=256-K FP32-output cube
products, explicit fixed-order FP32 addition trees, and gather windows that
preserve original stride/padding/dilation/output_padding/groups.  Weights,
weight-norm, Snake, padding, clamp, the R124 wrapper and the model topology
are not changed.  The C115 16-aligned wide-cube panel transport and strict
deterministic-algorithms mode are used because C111 alone showed repeat drift
without them.  The deterministic-algorithms flag is restored on exit.

This is a diagnostic decode path, not a numerical acceptance of the model,
not a quality/throughput/CUDA-parity claim, and not production admission.
"""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
from pathlib import Path

MT, NT, KT = 2048, 256, 256


def need(ok, why):
    if not ok:
        raise ValueError(why)


def _sha_file(module):
    return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()


def import_route():
    """Import and return the pinned C111 routing implementation."""
    if __package__:
        from . import c111_audio_wide as route
    else:
        import c111_audio_wide as route
    return route


def source_sha256():
    """Hashes of the exact source closure used by the exact-FP32 routing."""
    route = import_route()
    return {
        'audio_fp32_route_c140.py': _sha_file(__import__('sys').modules[__name__]),
        'c111_audio_wide.py': _sha_file(route),
        'c106_audio_decoder.py': _sha_file(route.base),
        'c102_deterministic_pair.py': _sha_file(route.fixed),
        'c96_real_input.py': _sha_file(route.limb),
        'decode_av.py': _sha_file(route.av),
    }


def panels(t, a, b, cube):
    """C115 wide-cube panel transport (copied from c115_audio_repeat.panels).

    Limit M/N and padded shape; use pristine, materialized, 16-aligned input
    panels.  Standard FP32-result Cube, not a CPU GEMM and not a cached result.
    """
    m, k = a.shape
    kk, n = b.shape
    need(a.device == b.device and a.dtype == b.dtype == t.float16 and 0 < k == kk <= KT
         and min(m, n) > 0 and not any(v % 16 for v in (m, n, k)), 'bad wide transport')
    if m <= MT and n <= NT:
        y = cube(t, a.contiguous(), b.T.contiguous().T)
        need(y.dtype == t.float32 and y.device == a.device and tuple(y.shape) == (m, n),
             'wrong native cube extent')
        return y
    out = t.empty((m, n), device=a.device, dtype=t.float32)
    for i in range(0, m, MT):
        aa = a[i:i + MT].contiguous()
        for j in range(0, n, NT):
            bb = b[:, j:j + NT].T.contiguous().T
            y = cube(t, aa, bb)
            need(y.dtype == t.float32 and y.device == a.device
                 and tuple(y.shape) == (aa.shape[0], bb.shape[1]), 'wrong cube output')
            out[i:i + aa.shape[0], j:j + bb.shape[1]].copy_(y)
    return out


@contextmanager
def exact_audio_routing(t, model, dev, authorize, tag='native_audio'):
    """Run ``model.decode_latent`` through the audited exact-FP32 routing.

    Yields the mutable C111 routing report row.  ``route.routing`` verifies
    the complete original 136 trained-convolution inventory and required
    transpose/depthwise/cube coverage before returning.  The caller must call
    ``t.npu.synchronize()`` before timing/using the returned PCM.
    """
    route = import_route()
    row = {}
    cube = lambda tt, aa, bb: panels(tt, aa, bb, route.limb._mm)
    previous = (t.are_deterministic_algorithms_enabled(),
                t.is_deterministic_algorithms_warn_only_enabled())
    row.update(deterministic_before=list(previous))
    t.use_deterministic_algorithms(True, warn_only=False)
    ok = False
    try:
        with route.routing(t, model, dev, cube, authorize, row, tag, lambda *args: None, False):
            yield row
        ok = True
    finally:
        t.use_deterministic_algorithms(previous[0], warn_only=previous[1])
        row['deterministic_restored'] = (
            (t.are_deterministic_algorithms_enabled(),
             t.is_deterministic_algorithms_warn_only_enabled()) == previous)
        row['completed'] = ok
        if not row['deterministic_restored']:
            raise ValueError('deterministic algorithms setting was not restored')


def summarize(row, wall_s):
    """Bounded receipt summary of one routed native audio decode."""
    need(type(row) is dict and row.get('completed') is True, 'routing context did not complete')
    need(row.get('operations') == 390 and row.get('trained_sites') == 136
         and row.get('deterministic_restored') is True, 'incomplete exact-FP32 audio routing')
    ledger = row.get('ledger')
    need(type(ledger) is dict and ledger.get('depthwise') == 254
         and ledger.get('cube_calls', 0) > 0 and ledger.get('conv', 0) > 0
         and ledger.get('transpose', 0) >= 7 and ledger.get('model_ops', 0) > 390,
         'unexpected routing ledger')
    trace = row.get('conv_trace_sha256')
    need(isinstance(trace, str) and len(trace) == 64 and set(trace) != {'0'}, 'missing conv trace')
    return {
        'mode': 'c111_c115_exact_fp32_convolution_routing',
        'tag': 'native_audio',
        'source_sha256': source_sha256(),
        'operations': row['operations'],
        'trained_sites': row['trained_sites'],
        'ledger': {k: ledger[k] for k in sorted(ledger)},
        'conv_trace_sha256': trace,
        'wall_s': wall_s,
        'deterministic_before': row.get('deterministic_before'),
        'deterministic_restored': row['deterministic_restored'],
    }
