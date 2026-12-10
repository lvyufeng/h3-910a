"""C58: bootstrap the native decoder's *masked* TBE FA shape, no VAE run.

Only the one-shot C59 lease/Issue #30 launcher may call --diagnostic on its fresh
private C58 root. Fixed synthetic, exactly representable FP16 fixtures exercise
all 1,797 live query rows, 32 heads and 64 features, with a 123-key physical tail.
Only scalars, SHA256s and private relative artifact paths enter the receipt. No
weights, real activations, clip, raw tensor files, fallback, or decoder timing.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import math
import os
import signal
import sys
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path

RUN = 'e2e20261210c58'
PARENT = 'e2e20261210c59'
COMMENT = '7580115664'
ROOT = Path('/home/h3-convrot-i8-' + RUN)
WALL_BUDGET_S = 300
DRIVER_SHA = '937671efa50e20ce57c94477946d89e69b6c5e82d905ba41e5d5a203508853f1'
ABS_ORACLE_LIMIT = 2 ** -9  # one fixed synthetic-kernel gate; not a model tolerance
CASES = ('uniform', 'two_population', 'boundary', 'boundary_neutral', 'poison_tail', 'boundary_repeat')
NS = 10 ** 9


@dataclass(frozen=True)
class Geometry:
    rows: int = 1920
    live: int = 1797
    heads: int = 32
    dim: int = 64

    @property
    def shape(self):
        return (1, self.heads, self.rows, self.dim)

    @property
    def pad(self):
        return self.rows - self.live


NATIVE = Geometry()


def need(ok, why):
    if not ok:
        raise ValueError(why)


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _case(name):
    need(name in CASES, 'unknown fixed FA fixture')
    return 'boundary' if name in ('boundary_repeat', 'poison_tail') else name


def _signs(np, g, rows):
    return (np.arange(g.heads)[:, None] + np.arange(rows)[None, :]) % 2 == 0


def _values(np, g):
    h = np.arange(g.heads)[:, None]
    d = np.arange(g.dim)[None, :]
    a = ((3 * h + d) % 17 - 8) / 16.
    b = ((h + 5 * d + 3) % 19 - 9) / 16.
    delta = np.where((h + d) % 2 == 0, .75, -.75)
    return a, b, delta


def fixture(np, name, g=NATIVE):
    """Create three bounded host Half operands, never save their raw data."""
    mode = _case(name)
    a, b, delta = _values(np, g)
    q, k, v = (np.zeros(g.shape, dtype=np.float16) for _ in range(3))
    if mode == 'uniform' or mode == 'two_population':
        split = g.live // 2
        v[0, :, :split] = a[:, None]
        v[0, :, split:g.live] = b[:, None]
        if mode == 'two_population':
            k[0, :, :split, 0] = 2
            k[0, :, split:g.live, 0] = -2
    else:
        v[0, :, :g.live] = a[:, None]
        k[0, :, g.live - 1, 0] = 20
        if mode != 'boundary_neutral':
            v[0, :, g.live - 1] = a + delta
    if mode != 'uniform':
        # The pinned driver scales Q by 1/sqrt(D) in Half. For D=64 these
        # raw entries and the scaled ±1/2, as well as scores ±1/±10, are exact.
        q[0, :, :g.live, 0] = np.where(_signs(np, g, g.live), math.sqrt(g.dim) / 2, -math.sqrt(g.dim) / 2)
    if name == 'poison_tail':
        # The first invalid key (1797, in the SAME 16-wide cell as valid
        # 1796) attracts positive queries; subsequent {-32,+32,-32,...}
        # keys also attract negatives. The first invalid key is strongest.
        keys = np.where(np.arange(g.pad) % 2 == 0, 32., -32.)
        keys[0] = 48.
        k[0, :, g.live:, 0] = keys
        v[0, :, g.live:] = np.where(np.arange(g.pad)[None, :, None] % 2 == 0, -3, 3)
    return q, k, v


def analytic_expected(np, name, g=NATIVE):
    """Independent FP64 grouped-softmax reference, no device or dense model op.

    Shape [heads, sign, dim], sign order (+,-); bulk rows sorted by parity.
    Uniform contains two value populations with identical weights; two-pop
    assigns logits (+1,-1) or the inverse. Boundary checks one rare but heavily
    weighted LAST key, score ±10, distinct from the other 1,796 zero logits.
    """
    mode = _case(name)
    a, b, delta = _values(np, g)
    n_a, n_b = g.live // 2, g.live - g.live // 2
    result = []
    for sign in (1, -1):
        if mode in ('uniform', 'two_population'):
            score = 0 if mode == 'uniform' else sign
            mass_a, mass_b = n_a * math.exp(score), n_b * math.exp(-score)
            y = (mass_a * a + mass_b * b) / (mass_a + mass_b)
        else:
            w = math.exp(10 * sign)
            y = a if mode == 'boundary_neutral' else a + delta * (w / (g.live - 1 + w))
        result.append(y)
    return np.stack(result, axis=1)


def inspect_output(np, name, value, report, g=NATIVE):
    """Gate all live Half words against the predetermined closed form, finite everywhere."""
    need(value.shape == g.shape and value.dtype == np.dtype('float16'), 'wrong actual Half output geometry')
    live = value[0, :, :g.live]
    report.update(shape=list(value.shape), dtype='float16', finite=bool(np.isfinite(value).all()),
                  checked_live_words=g.heads * g.live * g.dim, tolerance_abs=ABS_ORACLE_LIMIT)
    need(report['finite'], 'nonfinite allocated FA result')
    expected = analytic_expected(np, name, g)
    maxima = []
    for h in range(g.heads):
        # Don’t materialize a full dense FP64 attention matrix or keep a second
        # full output: only half the rows for one head per check.
        for sign in (0, 1):
            rows = live[h, (h + sign) % 2::2].astype(np.float64)
            maxima.append(float(np.max(np.abs(rows - expected[h, sign]))))
    report.update(max_abs_error=max(maxima), expected_populations_sha256=_sha(expected.astype('<f8').tobytes()),
                  live_sha256=_sha(np.ascontiguousarray(live).view(np.uint16)),
                  observed_min=float(live.min()), observed_max=float(live.max()))
    need(report['max_abs_error'] <= ABS_ORACLE_LIMIT, 'synthetic FA analytic bound failed: ' + name)
    return live


def _changed_half_words(np, old, new):
    return int(np.count_nonzero(old.view(np.uint16) != new.view(np.uint16)))


def boundary_effect(np, reference, neutral, g=NATIVE):
    """Observe the effect of changing only the value row of last valid key."""
    mins, maxs = [], []
    for h in range(g.heads):
        diff = np.abs(reference[h].astype(np.float32) - neutral[h].astype(np.float32))
        mins.append(float(diff[h % 2::2].min()))
        maxs.append(float(diff[(h + 1) % 2::2].max()))
    return dict(positive_query_min_abs_delta=min(mins), negative_query_max_abs_delta=max(maxs),
                only_changed_key=g.live - 1)


def _read_pair(c, root, stem, core, block_dim):
    expect = root / 'fa_cache' / stem / (stem + '.o')
    obj = c.read_generated(expect, 32 << 20, root=root)
    meta_path = expect.with_suffix('.json')
    metadata = c.read_generated(meta_path, 128 << 10, root=root)
    def pairs(kvs):
        out = {}
        for k, v in kvs:
            need(k not in out, 'duplicate FA kernel metadata field')
            out[k] = v
        return out
    m = json.loads(metadata, object_pairs_hook=pairs)
    object_sha = _sha(obj)
    need(obj[:4] == b'\x7fELF' and m.get('sha256') == object_sha and m.get('binFileName') == stem
         and m.get('binFileSuffix') == '.o' and m.get('kernelName') == stem + '__kernel0'
         and m.get('magic') == 'RT_DEV_BINARY_MAGIC_ELF' and m.get('coreType') == 'AiCore'
         and type(m.get('blockDim')) is int and m['blockDim'] == block_dim and 1 <= block_dim <= core,
         'FA ELF identity, symbol or launch extent mismatch')
    need(m.get('fa910a_key_seq_limit') == NATIVE.live and m.get('fa910a_kernel_version') == 3,
         'compiled artifact does not pin the true key limit')
    params = m.get('parameters')
    need(type(params) is list and len(params) == 5 and params[:3] == [None] * 3,
         'unexpected FA Q/K/V/O/L tensor ABI')
    return dict(cache_key=stem, symbol=m['kernelName'], block_dim=block_dim,
                object_path=str(expect.relative_to(root)), metadata_path=str(meta_path.relative_to(root)),
                object_bytes=len(obj), metadata_bytes=len(metadata),
                object_sha256=object_sha, metadata_sha256=_sha(metadata), key_seq_limit=NATIVE.live,
                mask_version=3, core_type=m['coreType'], tensor_argument_count=len(params))


def _compiler_sources(c):
    # Resolve the actual copied staging package before the stock builder inserts
    # its legacy /tmp/fa_pkg path. These are observed package hashes, unlike the
    # immutable driver/bridge/SDK pins; no claim about a different CUDA package.
    top = (c.RUNTIME / 'fa' / 'flash_attention').resolve(strict=True)
    prefix = 'flash_attention.ops.flash_attention.'
    fwd = importlib.import_module(prefix + 'flash_attention_fwd')
    tile = importlib.import_module(prefix + 'tiling_strategy.strategy')
    sources = {'forward_module': fwd.__file__, 'tiling_module': tile.__file__,
               'compute_process': inspect.getsourcefile(fwd.FlashAttentionFwd.compute_process)}
    result = {}
    for role, name in sources.items():
        need(name is not None, 'TBE FA compiler source unavailable: ' + role)
        p = Path(name).resolve(strict=True)
        need(p.is_relative_to(top), 'unexpected FA compiler source origin: ' + role)
        source = c.read_small(p, 512 << 10)
        # An implementation may inherit compute_process or define it in the
        # forward module. Record all role identities even if file paths coincide.
        result[role] = dict(path=p.relative_to(top).as_posix(), sha256=_sha(source), bytes=len(source))
    return result


def measure(t, n, chain, auth, report):
    del n
    import numpy as np
    c = chain.common
    need(auth() is True, 'C58 lease expired before setup')
    chain.ls.bp._runtime_guard(t)
    source = ROOT / 'fa910a.py'
    need(c.digest(c.read_small(source, 128 << 10, private=True)) == DRIVER_SHA,
         'wrong accepted TBE FA driver source')
    fa = chain.configure_fa(ROOT)
    need(Path(inspect.getsourcefile(fa.flash_attention_910a)).resolve(strict=True) == source
         and Path(fa._KERNEL_DIR) == ROOT / 'fa_cache' and not os.path.lexists(fa._KERNEL_DIR)
         and not fa._CACHE and not fa._SCRATCH and not fa._PAD_BUFFERS,
         'requires fresh private FA cache and pristine accepted driver')
    package = _compiler_sources(c)
    core = fa._runtime_core_budget()
    g = NATIVE
    br, bc = fa.pick_tile(g.rows, 128), fa.pick_tile(g.rows, 304)
    need(type(core) is int and 1 <= core <= 32 and (br, bc) == (128, 240)
         and fa._kernel_sequence_length(g.rows, g.dim, enabled=fa._USE_TILE_PADDING) == g.rows,
         'wrong physical FA core budget or tile geometry')
    stem = f'b1_h32_n1920_d64_br128_bc240_c{core}_k1797_v3'
    need(fa._kernel_cache_key(1, g.heads, g.rows, g.dim, br, bc, core, g.live) == stem, 'wrong masked FA cache key')
    free, _ = t.npu.mem_get_info(0)
    need(free >= 1 << 30, 'insufficient live FA workspace')
    t.npu.reset_peak_memory_stats(0)
    report.update(phase='build_one_private_masked_object', driver_sha256=DRIVER_SHA, compiler_sources=package,
                  geometry=dict(operands=list(g.shape), true_keys=g.live, masked_keys=g.pad, fixed_br=br,
                                fixed_bc=bc, runtime_cores=core, true_boundary_mod16=g.live % 16))
    need(auth() is True, 'C58 lease expired before build')
    started = time.monotonic_ns()
    path, symbol, bd = fa._build(1, g.heads, g.rows, g.dim, key_seq_limit=g.live)
    report['build_wall_s'] = (time.monotonic_ns() - started) / NS
    report['built_new_object'] = True
    need(Path(path) == ROOT / 'fa_cache' / stem / (stem + '.o') and symbol == stem + '__kernel0',
         'build returned another object')
    artifact = _read_pair(c, ROOT, stem, core, bd)
    report['built_artifact'] = artifact  # recorded even if a later behavior gate refuses
    need(auth() is True, 'C58 lease expired after build')
    cache_key = (1, g.heads, g.rows, g.dim, core, g.live)
    need(not fa._CACHE, 'unexpected prior registration')
    fa._CACHE[cache_key] = (path, symbol, bd)
    build = fa._build
    def no_build(*args, **kwargs):
        raise ValueError('unexpected missed admitted object: no second build or fallback')
    fa._build = no_build
    try:
        report['phase'] = 'launch_exact_prebuilt_object'
        report['cases'] = {}
        reference = None
        stream = int(t.npu.current_stream().npu_stream)
        need(stream > 0, 'missing current NPU stream')
        with t.inference_mode(), warnings.catch_warnings():
            warnings.filterwarnings('error', message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*')
            for name in CASES:
                need(auth() is True and int(t.npu.current_stream().npu_stream) == stream, 'C58 expired or stream changed')
                host = fixture(np, name)
                case = report['cases'][name] = {
                    'operand_sha256': {k: _sha(x) for k, x in zip(('q','k','v'), host, strict=True)},
                    'launched': False,
                }
                args = tuple(t.from_numpy(x).to('npu:0') for x in host)
                t.npu.synchronize()
                start = time.monotonic_ns()
                out = fa.flash_attention_910a(*args, stream=stream, n_pad=g.pad)
                t.npu.synchronize()
                case.update(launched=True, sync_wall_s=(time.monotonic_ns()-start)/NS)
                need(fa._CACHE.get(cache_key) == (path, symbol, bd) and fa._CACHE.get(('hdl', path)),
                     'did not launch the actual admitted native object')
                need(out.device == args[0].device and out.dtype == t.float16 and tuple(out.shape) == g.shape,
                     'wrong native output device, dtype or shape')
                live = inspect_output(np, name, out.detach().cpu().numpy(), case)
                if name == 'boundary':
                    reference = live.copy()
                elif name == 'boundary_neutral':
                    r = case['last_valid_value_effect'] = boundary_effect(np, reference, live, g)
                    need(r['positive_query_min_abs_delta'] >= .65 and r['negative_query_max_abs_delta'] <= 2*ABS_ORACLE_LIMIT,
                         'last valid key is not distinguishable from the neutral-value run')
                elif name in ('poison_tail', 'boundary_repeat'):
                    words = case['changed_live_half_words_vs_boundary'] = _changed_half_words(np, reference, live)
                    need(words == 0, 'tail changed live Half words or restored replay drifted: ' + name)
                del live, out, args, host
    finally:
        fa._build = build
    need(auth() is True and _read_pair(c, ROOT, stem, core, bd) == artifact and _compiler_sources(c) == package,
         'C58 lease, compiler source, or actual artifacts changed during audit')
    report.update(phase='synthetic_native_fa_verified', actual_native_calls=len(CASES),
                  all_live_tail_poison_exact=True, restored_repeat_exact=True,
                  peak_allocated_bytes=t.npu.max_memory_allocated(0), peak_reserved_bytes=t.npu.max_memory_reserved(0))
    return {k: artifact[k] for k in ('object_sha256', 'metadata_sha256')}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--diagnostic', required=True, action='store_true')
    p.parse_args(argv)
    # No Torch/target runtime import on local helper/test import.
    import chain_c43 as chain
    import round43_cases as cases
    import round43_guard as guards
    c = chain.common
    c.check_private_runtime_root(ROOT, __file__)
    need(cases.parent('c58') == PARENT and cases.comment('c58') == COMMENT
         and cases.CASES['c58'][1] == WALL_BUDGET_S, 'wrong C58 registration or 300s launcher budget')
    need(c.read_small(ROOT / 'launcher-started', 64, private=True) == (RUN + '\n').encode(), 'wrong launch marker')
    c.write_new(ROOT / 'attempt.json', json.dumps(dict(pid=os.getpid(), run_id=RUN)).encode())
    signal.signal(signal.SIGTERM, c.stop_on_term)
    report = dict(schema='h3.convrot.c58_masked_decoder_fa/v1', run_id=RUN, parent=PARENT, issue_comment=COMMENT,
                  scope='single 910A synthetic decoder-shaped TBE FA only, no VAE/decode or quality claim',
                  phase='gate', completed=False, built_new_object=False, decoder_checked=False, full_clip=False,
                  model_weights_loaded=False, denoiser_forwards=0, model_precision_approved=False,
                  artifact_ready_for_decoder_diagnostic=False, fa_kernel_pins=None, wall_budget_s=WALL_BUDGET_S,
                  timing_scope='synthetic driver submit + synchronize; build and D2H checks separate')
    begin = time.monotonic_ns()
    try:
        auth = guards.verified(ROOT, 'c58')
        pins = []
        def work(t, n, platform, tik, objdump, lib):
            del platform, tik, objdump, lib
            pins.append(measure(t, n, chain, auth, report))
        runtime = report['runtime'] = {}
        c.with_checked_runtime(runtime, c.SDK.resolve(strict=True), work)
        need(len(pins) == 1 and auth() is True and runtime.get('process_math_modes_restored') is True
             and (time.monotonic_ns() - begin) < WALL_BUDGET_S * NS, 'C58 completion, clock or restoration gate')
        report.update(completed=True, fa_kernel_pins=pins[0], artifact_ready_for_decoder_diagnostic=True)
    except (Exception, SystemExit) as exc:
        report.update(error_type=type(exc).__name__, error=str(exc)[:480])
        c.write_new(ROOT / 'private-error.txt', traceback.format_exc().encode()[-9000:])
    report['attempt_wall_s'] = (time.monotonic_ns() - begin) / NS
    data = (json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + '\n').encode()
    need(len(data) < 128 << 10, 'unbounded C58 result')
    c.write_new(ROOT / 'receipt.json', data)
    return int(not report['completed'])


if __name__ == '__main__':
    sys.exit(main())
