"""C64 fault isolation of the rejected C58 decoder attention object, not decode.

Only after a new C63-parent lease/preregistration may the private C64 worker
read the prior C58 receipt and its exact object/metadata. No build, input data,
shape or threshold change; never emit decoder-enrollment pins. The controlled
wrapper legs keep identical scratch sentinels and vary only the fence at the
bridge call. A separate raw leg checks *physical* NZ bytes before enqueue and
uses the very same registered binary and stream. Only scalars and hashes leave
this process, never synthetic tensor payloads or weights.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib
import inspect
import json
import math
import os
import re
import signal
import sys
import time
import traceback
import warnings
from contextlib import contextmanager
from pathlib import Path

if __package__:
    from . import c58_decode_fa as c58
else:
    import c58_decode_fa as c58

RUN = 'e2e20261210c64'
PARENT = 'e2e20261210c63'
ROOT = Path('/home/h3-convrot-i8-' + RUN)
WALL_BUDGET_S = 300
C58_SOURCE = 'a698363d40522dd6207064a6bc62c2b9bbf222f6faf09462bc52ba24778535c2'
C58_RECEIPT = 'b45d11fda8461970716aa53606a90c28e94f5502eccc214f6b977ceede1fd732'
OBJ_SHA = '13969fa67d3738217478e1ef12e3e33871ef555b0decb3295a6fe5fa4ceb335f'
META_SHA = '22f70fe265fcadf7a72860442e2ec4bcdfdfaf414dcef21e83de1998d3d0cfcd'
ZERO_LIVE_SHA = '75a7d31b47c22cb11775d8582a5b95efc3669f955dd7ac44a1494448c7a7113b'
CORES, BR, BC = 32, 128, 240
STEM = 'b1_h32_n1920_d64_br128_bc240_c32_k1797_v3'
SYMBOL = STEM + '__kernel0'
G = c58.NATIVE
NS = 10 ** 9
BODY = ('q', 'k', 'v', 'o', 'l')
SENTINELS = {'q': 3.25, 'k': -4.5, 'v': 5.75, 'o': -6.25, 'l': -123.25}
# ACL_MEMCPY_DEVICE_TO_HOST, the existing acl/acl_rt.h ABI. No Torch-format
# conversion or view is used to inspect a physical packet.
ACL_D2H = 2
WRAPPER_LEGS = (('baseline', False, False), ('pre_only', True, False),
                ('post_only', False, True), ('both_fences', True, True), ('restored', False, False))


def need(ok, why):
    if not ok:
        raise ValueError(why)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _nz_shape(g):
    need(g.rows % 16 == g.dim % 16 == 0, 'NZ requires full 16x16 tiles')
    return (1, g.heads, g.dim // 16, g.rows // 16, 16, 16)


def expected_nz(np, x, g=G):
    """Independent CPU tile placement, no reshape/transposition identity."""
    need(x.shape == g.shape and x.dtype == np.dtype('float16'), 'wrong host ND fixture')
    out = np.empty(_nz_shape(g), dtype=np.float16)
    for col in range(g.dim // 16):
        for row in range(g.rows // 16):
            out[:, :, col, row] = x[:, :, 16*row:16*(row+1), 16*col:16*(col+1)]
    return out


def nz_to_nd(np, packet, g=G):
    """Read packet tiles using coordinates before forming the ND result."""
    need(packet.shape == _nz_shape(g) and packet.dtype == np.dtype('float16'), 'wrong raw O/NZ packet')
    out = np.empty(g.shape, dtype=np.float16)
    for col in range(g.dim // 16):
        for row in range(g.rows // 16):
            out[:, :, 16*row:16*(row+1), 16*col:16*(col+1)] = packet[:, :, col, row]
    return out


def copy_to_nz(x, out, g=G):
    """Exact Torch layout operations from the pinned stock driver."""
    out.copy_(x.reshape(1, g.heads, g.rows // 16, 16, g.dim // 16, 16).permute(0, 1, 4, 2, 3, 5))


def torch_unpack(x, g=G):
    return x.permute(0, 1, 3, 4, 2, 5).reshape(g.shape).contiguous()


def _word_diff(np, a, b):
    need(a.shape == b.shape and a.dtype == b.dtype and a.dtype in (np.dtype('float16'), np.dtype('float32')),
         'word comparison ABI differs')
    dtype = np.uint16 if a.dtype == np.dtype('float16') else np.uint32
    return int(np.count_nonzero(a.view(dtype) != b.view(dtype)))


def _words(np, raw, sentinel=None):
    finite = np.isfinite(raw)
    row = np.ascontiguousarray(raw)
    result = dict(sha256=_sha(row), words=int(row.size),
                  nonfinite_words=int(np.count_nonzero(~finite)), nonzero_words=int(np.count_nonzero(raw)),
                  min=float(raw.min()) if finite.all() else None, max=float(raw.max()) if finite.all() else None)
    if sentinel is not None:
        result['still_sentinel_words'] = int(np.count_nonzero(raw == sentinel))
    return result


def _contiguous_stride(shape):
    return tuple(math.prod(shape[i+1:]) for i in range(len(shape)))


def gm_operands(t, npu, scratch, g=G):
    """Check that expected physical bytes start exactly at each GM argument."""
    seen = []
    proof = {}
    for name in BODY:
        x = scratch[name]
        shape = (1, g.heads, g.rows) if name == 'l' else _nz_shape(g)
        dtype = t.float32 if name == 'l' else t.float16
        fmt = int(npu.get_npu_format(x))
        ptr, size = x.data_ptr(), math.prod(shape) * (4 if name == 'l' else 2)
        mem = x.untyped_storage()
        need(x.device == t.device('npu:0') and x.dtype == dtype and tuple(x.shape) == shape
             and x.layout == t.strided and x.is_contiguous() and x.storage_offset() == 0
             and tuple(x.stride()) == _contiguous_stride(shape) and fmt in (0, 2)
             and ptr > 0 and ptr % 32 == 0 and mem.data_ptr() == ptr and mem.nbytes() >= size
             and all(ptr + size <= lo or hi <= ptr for lo, hi in seen), 'wrong physical/aliased GM packet: ' + name)
        seen.append((ptr, ptr + size))
        proof[name] = dict(shape=list(shape), stride=list(x.stride()), dtype=str(dtype), bytes=size,
                           format=fmt, storage_offset=0, pointer_alignment=32, storage_bytes=mem.nbytes())
    return proof


class PhysicalRead:
    """Bounded, synchronous D2H from validated dense device storage only."""
    def __init__(self, np, bridge):
        self.np = np
        # Already-loaded CANN dependency of the pinned bridge. If unavailable
        # fail closed: a logical .cpu() image is not physical-layout evidence.
        self.copy = bridge.aclrtMemcpy
        self.copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.copy.restype = ctypes.c_int

    def __call__(self, tensor, desc):
        shape, dtype = tuple(desc['shape']), desc['dtype']
        need(dtype in ('torch.float16', 'torch.float32'), 'unexpected raw FA packet dtype')
        dtype = self.np.dtype(dtype.removeprefix('torch.'))
        size = math.prod(shape) * dtype.itemsize
        need(size == desc['bytes'] and all(type(x) is int and x > 0 for x in shape) and 0 < size <= 8 << 20,
             'unbounded raw FA packet')
        raw = self.np.empty(shape, dtype=dtype)
        rc = self.copy(raw.ctypes.data, size, tensor.data_ptr(), size, ACL_D2H)
        need(rc == 0, 'physical ACL D2H failed: ' + str(rc))
        return raw


def audit_before_raw(np, host, scratch, desc, read, g=G, *, proof=None):
    if proof is None:
        proof = {}
    scaled = (host[0].astype(np.float32) / math.sqrt(g.dim)).astype(np.float16)
    for name, src in zip(('q', 'k', 'v'), (scaled, host[1], host[2]), strict=True):
        raw = read(scratch[name], desc[name])
        expected = expected_nz(np, src, g)
        stats = proof[name] = _words(np, raw)
        stats.update(expected_nz_sha256=_sha(expected), packed_word_differences=_word_diff(np, raw, expected),
                     expected_nd_sha256=_sha(src), roundtrip_nd_word_differences=_word_diff(np, nz_to_nd(np, raw, g), src))
        need(stats['nonfinite_words'] == stats['packed_word_differences'] == stats['roundtrip_nd_word_differences'] == 0,
             'actual physical input layout or bytes differ: ' + name)
    for name in ('o', 'l'):
        raw = read(scratch[name], desc[name]); p = proof[name] = _words(np, raw, SENTINELS[name])
        need(p['still_sentinel_words'] == p['words'] and p['nonfinite_words'] == 0,
             'O/L sentinel missing before raw launch: ' + name)
    return proof


def _stream_sync(lib, stream):
    rc = lib.fa910a_sync(ctypes.c_void_p(stream))
    need(rc == 0, 'raw ACL stream synchronization failed: ' + str(rc))
    return rc


class FenceBridge:
    """Forward the untouched wrapper to the same handle, changing only ordering."""
    def __init__(self, lib, synchronize, expected, stream, *, before, after, trace):
        self.lib, self.synchronize, self.expected, self.stream = lib, synchronize, expected, stream
        self.before, self.after, self.trace = before, after, trace

    def __getattr__(self, name):
        return getattr(self.lib, name)

    def fa910a_launch(self, handle, symbol, blocks, *row):
        need(not self.trace and len(row) == 6 and row[-1].value == self.stream
             and (handle, symbol, blocks, *row[:-1]) == self.expected, 'bridge call drifted from exact cached ABI')
        self.trace['pre_torch_fence'] = self.before
        if self.before:
            self.synchronize()
            self.trace['pre_raw_stream_sync_rc'] = _stream_sync(self.lib, self.stream)
        rc = self.lib.fa910a_launch(handle, symbol, blocks, *row)
        self.trace['launch_rc'] = rc
        need(rc == 0, 'raw FA enqueue refused: ' + str(rc))
        if self.after:
            self.trace['post_raw_stream_sync_rc'] = _stream_sync(self.lib, self.stream)
        return rc


@contextmanager
def _bridge_scope(fa, replacement):
    original = fa._LIB
    if replacement is not None:
        fa._LIB = replacement
    try:
        yield
    finally:
        fa._LIB = original


def _receipt_prior(c):
    source = c.read_small(ROOT / 'c58_decode_fa.py', 128 << 10, private=True)
    need(_sha(source) == C58_SOURCE and Path(c58.__file__).resolve() == ROOT / 'c58_decode_fa.py', 'C58 fixture source drift')
    raw = c.read_generated(c58.ROOT / 'receipt.json', 128 << 10, root=c58.ROOT)
    need(_sha(raw) == C58_RECEIPT, 'C58 rejected receipt bytes differ')
    r = json.loads(raw)
    uniform = r['cases']['uniform']
    need(r['completed'] is False and r['artifact_ready_for_decoder_diagnostic'] is False
         and r['fa_kernel_pins'] is None and uniform['tolerance_abs'] == c58.ABS_ORACLE_LIMIT
         and uniform['observed_max'] == uniform['observed_min'] == 0 and uniform['live_sha256'] == ZERO_LIVE_SHA,
         'missing exact C58 all-zero rejection')
    a = r['built_artifact']
    need((a['cache_key'], a['object_sha256'], a['metadata_sha256'], a['block_dim'], a['key_seq_limit']) ==
         (STEM, OBJ_SHA, META_SHA, CORES, G.live), 'wrong C58 rejected binary identity')
    return uniform['operand_sha256'], a


def _stage_same_binary(c, old):
    out = ROOT / 'fa_cache' / STEM
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    for ext, expected in (('o', OBJ_SHA), ('json', META_SHA)):
        name = STEM + '.' + ext
        data = c.read_generated(c58.ROOT / 'fa_cache' / STEM / name, 2 << 20, root=c58.ROOT)
        need(_sha(data) == expected, 'changed C58 diagnostic object or metadata')
        c.write_new(out / name, data)
    need(c58._read_pair(c, ROOT, STEM, CORES, CORES) == old, 'C64 private copy does not match C58 kernel ABI')
    return str(out / (STEM + '.o'))


def _drain_torch_and_raw(t, lib, stream):
    t.npu.synchronize()
    return _stream_sync(lib, stream)


def _attn_audit(np, case, out, report):
    # A numeric rejection is recorded, not replaced. All six witnesses still
    # run so a failure in uniform attention cannot hide boundary information.
    try:
        c58.inspect_output(np, case, out, report, G)
    except ValueError as exc:
        report.update(oracle_passed=False, oracle_refusal=str(exc))
    else:
        report['oracle_passed'] = True
    return out[0, :, :G.live]


def _extent_check(t, out, dev):
    need(out.device == dev and out.dtype == t.float16 and tuple(out.shape) == G.shape,
         'wrong native FA output device, dtype or shape')


def _read_outputs(np, t, lib, stream, scratch, desc, read, out=None):
    # For wrapper legs first take the ordinary already-materialized ND output
    # (same post-call Torch synchronization as C58). Only then explicitly
    # drain raw ACL and read final O/L bytes. This audit never precedes launch.
    t.npu.synchronize()
    wrapped = out.detach().cpu().numpy() if out is not None else None
    late_sync = _stream_sync(lib, stream)
    raw_o = read(scratch['o'], desc['o']); raw_l = read(scratch['l'], desc['l'])
    raw_nd = nz_to_nd(np, raw_o)
    stats = dict(late_stream_sync_rc=late_sync, raw_o=_words(np, raw_o, SENTINELS['o']),
                 raw_l=_words(np, raw_l, SENTINELS['l']), raw_nd=_words(np, raw_nd),
                 raw_live_sha256=_sha(np.ascontiguousarray(raw_nd[0, :, :G.live])),
                 raw_live_nonzero=int(np.count_nonzero(raw_nd[0, :, :G.live])))
    if wrapped is None:
        # Raw O has already been observed; no reshape/read race in this leg.
        canonical = torch_unpack(scratch['o'])
        _extent_check(t, canonical, scratch['o'].device)
        t.npu.synchronize()
        wrapped = canonical.detach().cpu().numpy()
    stats['raw_to_reported_word_differences'] = _word_diff(np, raw_nd, wrapped)
    stats['raw_to_reported_live_word_differences'] = _word_diff(np, raw_nd[0, :, :G.live], wrapped[0, :, :G.live])
    return wrapped, raw_nd, stats


def _gate_case_set(np, cases, reference, case, value, row):
    live = _attn_audit(np, case, value, row)
    if case == 'boundary':
        reference = live.copy()
    elif case == 'boundary_neutral':
        r = row['last_valid_value_effect'] = c58.boundary_effect(np, reference, live, G)
        if not all(math.isfinite(x) for k, x in r.items() if k != 'only_changed_key'):
            row['last_valid_value_effect'] = {k: x if math.isfinite(x) else None for k, x in r.items()}
            row['boundary_passed'] = False
        else:
            row['boundary_passed'] = r['positive_query_min_abs_delta'] >= .65 and r['negative_query_max_abs_delta'] <= 2*c58.ABS_ORACLE_LIMIT
    elif case in ('poison_tail', 'boundary_repeat'):
        row['changed_live_half_words_vs_boundary'] = _word_diff(np, reference, live)
        row['bitwise_passed'] = row['changed_live_half_words_vs_boundary'] == 0
    cases[case] = row
    return reference


def _leg_pass(cases):
    return set(cases) == set(c58.CASES) and all(r['oracle_passed'] is True for r in cases.values()) \
           and cases['boundary_neutral'].get('boundary_passed') is True \
           and all(cases[n].get('bitwise_passed') is True for n in ('poison_tail', 'boundary_repeat'))


def _output_written(case):
    return all(case[k]['still_sentinel_words'] == case[k]['nonfinite_words'] == 0 for k in ('raw_o', 'raw_l')) \
           and case['raw_live_nonzero'] > 0 and case['raw_l']['min'] is not None and case['raw_l']['min'] > 0


def _raw_gate(cases):
    return _leg_pass({n: r['raw_output_gates'] for n, r in cases.items()})


def _prelaunch_valid(proof):
    return (set(proof) == set(BODY)
            and all(proof[k]['packed_word_differences'] == proof[k]['roundtrip_nd_word_differences']
                    == proof[k]['nonfinite_words'] == 0 and proof[k]['sha256'] == proof[k]['expected_nz_sha256']
                    for k in ('q', 'k', 'v'))
            and all(proof[k]['still_sentinel_words'] == proof[k]['words'] > 0 and proof[k]['nonfinite_words'] == 0
                    for k in ('o', 'l')))


def classify(legs):
    """Conservative comparison; all cases must pass before attributing a fix."""
    supported = {k: _leg_pass(v) for k, v in legs.items()}
    a, z = legs['baseline'], legs['restored']
    restored = all(a[n]['result_sha256'] == z[n]['result_sha256']
                   and a[n]['raw_o']['sha256'] == z[n]['raw_o']['sha256']
                   and a[n]['raw_l']['sha256'] == z[n]['raw_l']['sha256'] for n in c58.CASES)
    raw = legs['raw_both']
    raw_pass = _raw_gate(raw)
    raw_written = all(_output_written(r) for r in raw.values())
    pre_audit = all(_prelaunch_valid(r.get('raw_prelaunch', {})) for r in raw.values())
    for case in c58.CASES:
        need(all(rows[case]['operand_sha256'] == a[case]['operand_sha256'] for rows in legs.values()),
             'identical fixture bytes required across every C64 leg')
    raw_agrees = all(legs['both_fences'][k]['raw_nd']['sha256'] == raw[k]['raw_nd']['sha256']
                     and legs['both_fences'][k]['raw_l']['sha256'] == raw[k]['raw_l']['sha256']
                     and raw[k]['raw_to_reported_word_differences'] == 0
                     and legs['both_fences'][k]['raw_to_reported_word_differences'] == 0 for k in c58.CASES)
    baseline_raw = _raw_gate(a)
    fully_written = all(_output_written(r) for r in legs['both_fences'].values())
    if not restored:
        label = 'unresolved_baseline_restoration_drift'
    elif not pre_audit:
        label = 'unresolved_missing_physical_input_or_sentinel_evidence'
    elif not raw_written or not raw_pass:
        label = 'fenced_raw_kernel_or_bridge_path_failed_not_explained_by_wrapper_order'
    elif not supported['both_fences'] or not raw_agrees or not fully_written:
        label = 'fenced_raw_passed_but_fenced_wrapper_or_materialization_differs'
    elif supported['baseline']:
        label = 'stock_failure_not_reproduced_in_controlled_scratch'
    elif supported['pre_only'] and not supported['post_only']:
        label = ('supports_stale_input_submission_before_raw_launch' if not baseline_raw
                 else 'pre_fence_helped_but_baseline_raw_already_passed')
    elif supported['post_only'] and not supported['pre_only']:
        label = ('supports_stale_output_materialization_after_raw_launch' if baseline_raw
                 and all(_output_written(r) for r in a.values()) and any(r['raw_to_reported_live_word_differences'] for r in a.values())
                 else 'post_fence_helped_but_raw_evidence_does_not_isolate_after_ordering')
    elif supported['pre_only'] and supported['post_only']:
        label = 'either_fence_sufficed_attribution_ambiguous'
    else:
        label = 'both_fences_required_or_queue_interaction'
    return dict(classification=label, exact_baseline_restoration=restored, six_fixture_gate=supported,
                baseline_late_raw_nz_gate=baseline_raw, fully_fenced_raw_nz_gate=raw_pass,
                physical_prelaunch_audit_complete=pre_audit, fully_fenced_raw_o_and_l_written=raw_written,
                fully_fenced_wrapper_vs_raw_exact=raw_agrees,
                note='Synthetic ordering witness only; not decoder precision or an enrollment decision.')


def _prime(scratch):
    for name, sentinel in SENTINELS.items():
        scratch[name].fill_(sentinel)


def _new_scratch(t, dev):
    items = {name: t.empty(_nz_shape(G), dtype=t.float16, device=dev) for name in ('q', 'k', 'v', 'o')}
    items['l'] = t.empty((1, G.heads, G.rows), dtype=t.float32, device=dev)
    items['isrc'] = t.empty(G.shape, dtype=t.float16, device=dev)
    return items


def _fixture_sha(host):
    return {k: _sha(x) for k, x in zip(('q', 'k', 'v'), host, strict=True)}


def _controlled_legs(t, npu, fa, lib, obj, stream, auth, report):
    import numpy as np
    dev = t.device('npu:0')
    cache_key = (1, G.heads, G.rows, G.dim, CORES, G.live)
    obj_spec = (obj, SYMBOL, CORES)
    handle = fa._CACHE.get(('hdl', obj))
    need(bool(handle) and fa._CACHE[cache_key] == obj_spec, 'cold replay did not register same exact object')
    key = (1, G.heads, G.rows, G.dim, dev)
    scratch = _new_scratch(t, dev)
    desc = gm_operands(t, npu, scratch)
    read = PhysicalRead(np, lib)
    fa._SCRATCH.clear()
    fa._SCRATCH[key] = scratch
    expected = (handle, SYMBOL.encode('ascii'), CORES, *(scratch[k].data_ptr() for k in BODY))
    report['actual_gm_operands'] = desc
    report['legs'] = legs = {}
    for name, pre, post in (*WRAPPER_LEGS, ('raw_both', True, True)):
        report['phase'] = 'leg_' + name
        leg = legs[name] = {}
        reference = raw_ref = None
        for case in c58.CASES:
            need(auth() is True and int(t.npu.current_stream().npu_stream) == stream, 'C64 lease expired or stream drifted')
            host = c58.fixture(np, case)
            args = tuple(t.from_numpy(x).to(dev) for x in host)
            _prime(scratch)
            # Before this leg's wrapper, prime the sentinel and H2D inputs in
            # every leg alike. In-wrapper Q/K/V packing still follows later.
            _drain_torch_and_raw(t, lib, stream)
            row = leg[case] = dict(operand_sha256=_fixture_sha(host), fence_trace={})
            trace = row['fence_trace']
            if name == 'raw_both':
                t.mul(args[0], .125, out=scratch['isrc'])
                for name_nz, x in zip(('q', 'k', 'v'), (scratch['isrc'], args[1], args[2]), strict=True):
                    copy_to_nz(x, scratch[name_nz])
                row['pre_audit_stream_sync_rc'] = _drain_torch_and_raw(t, lib, stream)
                audit_before_raw(np, host, scratch, desc, read, proof=row.setdefault('raw_prelaunch', {}))
                need(auth() is True and int(t.npu.current_stream().npu_stream) == stream,
                     'C64 lease or stream changed after physical readback')
                begin = time.monotonic_ns()
                proxy = FenceBridge(lib, t.npu.synchronize, expected, stream, before=True, after=True, trace=trace)
                proxy.fa910a_launch(*expected, ctypes.c_void_p(stream))
                row['raw_fenced_wall_s'] = (time.monotonic_ns() - begin) / NS
                value, raw_nd, physical = _read_outputs(np, t, lib, stream, scratch, desc, read)
            else:
                proxy = FenceBridge(lib, t.npu.synchronize, expected, stream, before=pre, after=post, trace=trace) if pre or post else None
                begin = time.monotonic_ns()
                with _bridge_scope(fa, proxy):
                    out = fa.flash_attention_910a(*args, stream=stream, n_pad=G.pad)
                t.npu.synchronize()
                row['wrapper_and_torch_sync_wall_s'] = (time.monotonic_ns() - begin) / NS
                _extent_check(t, out, dev)
                need(out.data_ptr() != scratch['o'].data_ptr(), 'ND result aliases raw O and cannot isolate post-ordering')
                value, raw_nd, physical = _read_outputs(np, t, lib, stream, scratch, desc, read, out)
                del out
            row.update(physical, result_sha256=_sha(value))
            need(fa._LIB is lib and fa._CACHE.get(cache_key) == obj_spec and fa._CACHE.get(('hdl', obj)) == handle,
                 'FA library, spec or registration drift')
            reference = _gate_case_set(np, leg, reference, case, value, row)
            row['raw_output_gates'] = {}
            raw_ref = _gate_case_set(np, {}, raw_ref, case, raw_nd, row['raw_output_gates'])
            del value, raw_nd, args, host
    report['comparison'] = classify(legs)


def measure(t, npu, chain, auth, report):
    import numpy as np
    c = chain.common
    need(auth() is True, 'C64 lease expired before setup')
    chain.ls.bp._runtime_guard(t)
    report['phase'] = 'verify_rejected_artifact'
    historical_operands, old = _receipt_prior(c)
    driver = ROOT / 'fa910a.py'
    need(_sha(c.read_small(driver, 128 << 10, private=True)) == c58.DRIVER_SHA, 'wrong immutable driver')
    fa = importlib.import_module('fa910a')
    original_paths = fa._LIB_PATH, fa._KERNEL_DIR, list(sys.path)
    saved_lib, build = fa._LIB, fa._build
    need(not fa._CACHE and not fa._SCRATCH and not fa._PAD_BUFFERS and not fa._SYNC_EACH_CALL
         and not os.path.lexists(ROOT / 'fa_cache'), 'requires fresh private cache and stock no-fence baseline')
    cores = fa._CORE_BUDGETS.copy()
    original_core = fa._flash_attention_core
    def no_build(*args, **kwargs):
        raise ValueError('C64 must never build an object')
    try:
        need(chain.configure_fa(ROOT) is fa and Path(inspect.getsourcefile(fa.flash_attention_910a)).resolve() == driver,
             'unexpected configured driver')
        need((fa._runtime_core_budget(), fa.pick_tile(G.rows, 128), fa.pick_tile(G.rows, 304)) == (CORES, BR, BC)
             and fa._kernel_sequence_length(G.rows, G.dim, enabled=fa._USE_TILE_PADDING) == G.rows
             and fa._kernel_cache_key(1, G.heads, G.rows, G.dim, BR, BC, CORES, G.live) == STEM,
             'C58 physical plan changed')
        need(auth() is True and t.npu.mem_get_info(0)[0] >= 1 << 30, 'insufficient C64 lease or workspace')
        obj = _stage_same_binary(c, old)
        fa._build = no_build
        fa._CACHE[(1, G.heads, G.rows, G.dim, CORES, G.live)] = (obj, SYMBOL, CORES)
        lib = fa._lib()
        report.update(driver_sha256=c58.DRIVER_SHA, rejected_c58_receipt_sha256=C58_RECEIPT,
                      c58_fixture_sha256=C58_SOURCE, replay_artifact=old, compiled_new_object=False,
                      phase='cold_stock_uniform')
        t.npu.reset_peak_memory_stats(0)
        stream = int(t.npu.current_stream().npu_stream)
        need(stream > 0, 'missing Torch NPU stream')
        # First reproduce C58's stock cold descriptor (not scratch-poisoned),
        # including its original H2D and post-wrapper Torch fences.
        host = c58.fixture(np, 'uniform')
        r = report['cold_stock_uniform'] = dict(operand_sha256=_fixture_sha(host))
        need(r['operand_sha256'] == historical_operands and auth() is True, 'wrong archived uniform operand values')
        with t.inference_mode(), warnings.catch_warnings():
            warnings.filterwarnings('error', message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*')
            args = tuple(t.from_numpy(x).to('npu:0') for x in host)
            t.npu.synchronize()
            start = time.monotonic_ns()
            out = fa.flash_attention_910a(*args, stream=stream, n_pad=G.pad)
            t.npu.synchronize()
            r['wrapper_and_torch_sync_wall_s'] = (time.monotonic_ns() - start) / NS
            _extent_check(t, out, args[0].device)
            _attn_audit(np, 'uniform', out.detach().cpu().numpy(), r)
            r['matches_c58_all_zero'] = r.get('live_sha256') == ZERO_LIVE_SHA
            r['late_stream_sync_rc'] = _stream_sync(lib, stream)
            del out, args, host
            _controlled_legs(t, npu, fa, lib, obj, stream, auth, report)
        need(auth() is True and c58._read_pair(c, ROOT, STEM, CORES, CORES) == old
             and fa._flash_attention_core is original_core, 'rejected binary or driver drift during comparison')
        report.update(phase='synthetic_comparison_complete', actual_fa_calls=1+len(c58.CASES)*(1+len(WRAPPER_LEGS)),
                      peak_allocated_bytes=t.npu.max_memory_allocated(0), peak_reserved_bytes=t.npu.max_memory_reserved(0))
    finally:
        fa._LIB = saved_lib
        fa._build = build
        fa._CACHE.clear()
        fa._SCRATCH.clear()
        fa._PAD_BUFFERS.clear()
        fa._CORE_BUDGETS.clear()
        fa._CORE_BUDGETS.update(cores)
        fa._LIB_PATH, fa._KERNEL_DIR = original_paths[:2]
        sys.path[:] = original_paths[2]
        report['process_local_fa_bindings_restored'] = fa._LIB is saved_lib and fa._build is build


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--diagnostic', action='store_true', required=True)
    p.parse_args(argv)
    import chain_c43 as chain
    import round43_cases as cases
    import round43_guard as guards
    c = chain.common
    c.check_private_runtime_root(ROOT, __file__)
    need(cases.parent('c64') == PARENT and cases.CASES['c64'][:2] == ('c64_fenced_decode_fa', WALL_BUDGET_S)
         and bool(re.fullmatch('[1-9][0-9]{0,15}', cases.comment('c64')))
         and cases.comment('c64') not in (c58.COMMENT, cases.COMMENT), 'missing fresh C64 preregistration and wall cap')
    need(c.read_small(ROOT / 'launcher-started', 64, private=True) == (RUN + '\n').encode(), 'wrong one-shot marker')
    c.write_new(ROOT / 'attempt.json', json.dumps(dict(pid=os.getpid(), run_id=RUN)).encode())
    signal.signal(signal.SIGTERM, c.stop_on_term)
    base = dict(schema='h3.convrot.c64_fenced_decoder_fa/v1', run_id=RUN, parent=PARENT,
                issue_comment=cases.comment('c64'), completed=False, full_clip=False, decoder_checked=False,
                fa_kernel_pins=None, artifact_ready_for_decoder_diagnostic=False, compiled_new_object=False,
                denoiser_forwards=0, model_weights_loaded=False, model_precision_approved=False, phase='gate',
                wall_budget_s=WALL_BUDGET_S,
                timing_scope='synthetic wrapper submit+Torch sync or raw fenced launch, no model latency claim')
    start = time.monotonic_ns()
    try:
        auth = guards.verified(ROOT, 'c64')
        c.with_checked_runtime(base.setdefault('runtime', {}), c.SDK.resolve(strict=True),
                               lambda t,n,p,k,llvm,lib: measure(t,n,chain,auth,base))
        need(auth() is True and base['runtime']['process_math_modes_restored'] is True
             and base['process_local_fa_bindings_restored'] is True and time.monotonic_ns()-start < WALL_BUDGET_S*NS,
             'C64 deadline or restoration gate')
        base['completed'] = True  # completion of the diagnostic, never admission of the binary
    except (Exception, SystemExit) as exc:
        base.update(error_type=type(exc).__name__, error=str(exc)[:500])
        c.write_new(ROOT / 'private-error.txt', traceback.format_exc().encode()[-9000:])
    base['attempt_wall_s'] = (time.monotonic_ns()-start) / NS
    raw = (json.dumps(base, sort_keys=True, allow_nan=False, indent=2) + '\n').encode()
    need(len(raw) <= 128 << 10, 'unbounded C64 receipt')
    c.write_new(ROOT / 'receipt.json', raw)
    return int(not base['completed'])


if __name__ == '__main__':
    sys.exit(main())
