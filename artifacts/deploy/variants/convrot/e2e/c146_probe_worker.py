"""C146: native video VAE decode determinism probe on ts-58 physical card 0.

C142 and C143 ran identical code on bit-identical 50-step DiT terminal rows and
still produced different video MP4s (audio PCM identical), so the pre-registered
strict clip gate failed twice.  This probe isolates the video VAE decode stage:
one fixed synthetic latent is decoded twice without instrumentation, twice with
per-call FA output fingerprints, and once more in a fresh child process, and the
pre-encode uint8 frames plus the FA outputs are hashed.  No DiT step, no
terminal rows, no clip is published and no quality, equivalence or throughput
claim is made.

C144 stopped on a probe defect (it required decode_av._runtime to return a
non-None ACL precision observation, which this build does not provide).  C145
stopped on a second probe defect (the worker passed a hard-coded case key to the
guard, so the guard refused the fresh root).  Neither attempt loaded the VAE or
decoded anything.  C146 uses cases.KEY everywhere, shares one runtime prelude
between parent and child, and gives the child its own gate/lease re-check.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

if __package__:
    from . import c123_native_prefix as p, c124_readonly_site as site
    from . import c146_cases as cases, c146_guard as guard
    from . import c141_lean_runtime as runtime
    from . import decode_av_c140 as dec
else:
    import c123_native_prefix as p
    import c124_readonly_site as site
    import c146_cases as cases
    import c146_guard as guard
    import c141_lean_runtime as runtime
    import decode_av_c140 as dec

c, need = p.c, p.need
RUN, SCOPE = cases.RUN, cases.SCOPE
ROOT = p.core.folder(cases.KEY)
LIMIT = cases.SECONDS
SEED = 20261227
CHILD_FILE = 'child-decode.json'
FA_PINS_FILE = 'fa-pins.json'


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canonical(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


def _runtime_prelude():
    """Same pinned OpenMP load and private omni path as the C140 worker."""
    so = c.RUNTIME / 'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0'
    need(c.digest(c.read_small(so, 4 << 20)) == p.ref.OMP, 'wrong OpenMP')
    ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(1, str(c.RUNTIME / 'omni'))


def fixed_latent(t):
    """Fixed synthetic normalized latent; never a model activation."""
    import numpy as np
    rng = np.random.RandomState(SEED)
    raw = rng.standard_normal(dec.VIDEO_LATENT).astype(np.float32)
    return t.from_numpy(raw).to(device=t.device('npu:0'), dtype=t.float32).contiguous()


def tensor_sha(x):
    return _sha(x.detach().cpu().contiguous().numpy().tobytes())


def summarize_frames(frames, vs):
    import numpy as np
    need(frames.shape == (dec.FRAMES, dec.H, dec.W, 3) and frames.dtype == np.uint8,
         'unexpected decoded frame geometry')
    per = [_sha(np.ascontiguousarray(frames[i]).tobytes()) for i in range(frames.shape[0])]
    return dict(frames=int(frames.shape[0]), array_sha256=_sha(np.ascontiguousarray(frames).tobytes()),
                frame_sha256=per, actual_fa_calls=int(vs['actual_fa_calls']),
                parameter_bytes=int(vs['parameter_bytes']),
                decode_s=(vs['end_ns'] - vs['start_ns']) / 1e9)


def compare_frames(a, b):
    import numpy as np
    need(a.shape == b.shape and a.dtype == b.dtype == np.uint8, 'uncomparable frame arrays')
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    per_frame = [int(x) for x in d.reshape(d.shape[0], -1).max(axis=1)]
    differing = [i for i, m in enumerate(per_frame) if m]
    return dict(identical=not differing, differing_frames=len(differing),
                first_differing_frame=(differing[0] if differing else None),
                max_abs=int(d.max()), mean_abs=float(d.mean()),
                differing_values=int((d > 0).sum()), per_frame_max_abs=per_frame)


def compare_frame_digests(a, b):
    need(len(a) == len(b), 'uncomparable frame digest lists')
    differing = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    return dict(identical=not differing, differing_frames=len(differing),
                first_differing_frame=(differing[0] if differing else None))


def fingerprint(t, out):
    body = out[:, :, :dec.FA_ROWS]
    total = float(body.float().abs().sum().item())
    peak = float(body.float().abs().amax().item())
    sub = body[:, :, ::16, ::8].contiguous()
    return [round(total, 6), round(peak, 6), _sha(sub.cpu().numpy().tobytes())[:32]]


def group_digests(trace, group=36):
    out = []
    for i in range(0, len(trace), group):
        out.append(_sha(json.dumps(trace[i:i + group], sort_keys=True, separators=(',', ':')).encode()))
    return out


def kernel_probe(t, launch, auth):
    """Same kernel, same operands: reused buffers and freshly allocated buffers."""
    import numpy as np
    rng = np.random.RandomState(SEED + 1)
    shape = (1, dec.FA_ROWS, dec.FA_HEADS, dec.FA_DIM)
    operands = tuple(
        t.from_numpy((rng.standard_normal(shape) * 0.5).astype(np.float16)).to(t.device('npu:0')).contiguous()
        for _ in range(3))
    stream = int(t.npu.current_stream().npu_stream)
    need(stream > 0, 'missing NPU stream')
    pad = dec.FA_ALLOC - dec.FA_ROWS

    def fill(buffers):
        for buf, src in zip(buffers, operands, strict=True):
            buf[:, :, :dec.FA_ROWS].copy_(src.transpose(1, 2))
            buf[:, :, dec.FA_ROWS:].zero_()

    def run(buffers):
        need(auth() is True, 'expired before FA kernel probe')
        out = launch(*buffers, n_pad=pad, stream=stream)
        t.npu.synchronize()
        body = out[:, :, :dec.FA_ROWS]
        return dict(sha256=_sha(body.contiguous().cpu().numpy().tobytes()),
                    max_abs=float(body.float().abs().amax().item()))

    reused = tuple(t.zeros((1, dec.FA_HEADS, dec.FA_ALLOC, dec.FA_DIM), device=t.device('npu:0'),
                           dtype=t.float16) for _ in range(3))
    fill(reused)
    reuse_runs = [run(reused) for _ in range(6)]
    fresh_runs = []
    for _ in range(3):
        buffers = tuple(t.empty((1, dec.FA_HEADS, dec.FA_ALLOC, dec.FA_DIM), device=t.device('npu:0'),
                                dtype=t.float16) for _ in range(3))
        fill(buffers)
        fresh_runs.append(run(buffers))
        del buffers
    reuse_sha = {row['sha256'] for row in reuse_runs}
    fresh_sha = {row['sha256'] for row in fresh_runs}
    return dict(geometry=dict(heads=dec.FA_HEADS, allocation=dec.FA_ALLOC, rows=dec.FA_ROWS,
                              dim=dec.FA_DIM, pad_rows=pad),
                reuse_runs=reuse_runs, fresh_runs=fresh_runs,
                identical_reuse=len(reuse_sha) == 1, identical_fresh=len(fresh_sha) == 1,
                reuse_equals_fresh=bool(reuse_sha == fresh_sha))


def decode_once(t, wrapper, latent, roles, launch, auth, stamps, label):
    frames, vs = dec._decode_video(t, wrapper, latent, roles, ROOT, launch, auth)
    dec._verify_stamps(stamps)
    row = summarize_frames(frames, vs)
    row['label'] = label
    return frames, row


def child_auth(root):
    """Re-check the immutable gate, live lease window, boot id and bridge for the child.

    The parent's strict 30 s handoff window cannot apply to a child started minutes
    later; the child instead binds the same gate bytes and the same lease window.
    """
    raw = c.read_small(root / 'execution-gate.json', 16384, private=True)
    g = json.loads(raw)
    boot = c.BOOT.read_text().strip()
    now_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    need(g['run_id'] == RUN and g['scope'] == SCOPE, 'child gate identity')
    need(g['clock']['target_boot_id'] == boot, 'child boot id changed')
    a, b = (datetime.fromisoformat(g['lease'][key]) for key in ('claimed_at', 'expires_at'))
    now = datetime.now(timezone.utc)
    need((g['lease']['host'], g['lease']['pool'], g['lease']['note'])
         == ('ts-58', 'dormant', '#30:' + cases.parent())
         and b - a == timedelta(minutes=cases.LEASE_MINUTES) and a <= now < b,
         'child lease window')
    need(g['bridge_sha256'] == c.BRIDGE_SHA == c.digest(c.read_small(c.BRIDGE, 4 << 20)),
         'child bridge pin')
    need(os.environ.get('ASCEND_RT_VISIBLE_DEVICES') == '0', 'child device scope')
    deadline = now_ns + cases.SECONDS * 10**9

    def auth():
        return (c.BOOT.read_text().strip() == boot
                and now_ns <= time.clock_gettime_ns(time.CLOCK_BOOTTIME) < deadline
                and c.read_small(root / 'execution-gate.json', 16384, private=True) == raw
                and os.environ.get('ASCEND_RT_VISIBLE_DEVICES') == '0')

    return auth


def probe(t, npu, auth, r, deadline):
    import av
    # decode_av._runtime enforces the exact runtime/JIT/HF32/autocast contract itself and
    # reports the ACL precision getter, which is unavailable on this build (the C140/C142/C143
    # receipts also record None).
    r['acl_precision_mode_observed'] = dec._runtime(t, npu)
    need(getattr(av.Codec('libx264', 'w'), 'is_encoder') and getattr(av.Codec('h264', 'r'), 'is_decoder'),
         'required installed MP4 codecs unavailable')
    r['av_codec_preflight'] = dict(pyav=str(getattr(av, '__version__', 'unknown')))
    r['phase'] = 'vae_component_preflight'
    roles, stamps = dec._verify_components(dec.MODEL, ROOT / 'component-identities-323.json', auth)
    need(len(roles) == 31, 'VAE component census')
    r['vae_component_preflight'] = dict(objects=len(roles),
                                        bytes=sum(row['bytes'] for row in roles.values()))
    r['phase'] = 'native_vae_fa_prebuild'
    start = time.monotonic()
    fa, fa_pins = runtime.prepare_fa(ROOT)
    r['fa_prebuild'] = dict(fa_pins)
    r['fa_prebuild_s'] = time.monotonic() - start
    pins = dict(object_sha256=fa_pins['object_sha256'], metadata_sha256=fa_pins['metadata_sha256'])
    wrapper = dec._private_wrapper(ROOT)
    latent = fixed_latent(t)
    r['latent'] = dict(seed=SEED, shape=list(latent.shape), dtype=str(latent.dtype),
                       sha256=tensor_sha(latent), synthetic=True)
    cann_file = dec.CANN_ENV.resolve(strict=True)
    measured_cann = p.w.sh(c.read_small(cann_file, 128 << 10))
    need(measured_cann == guard.CANN and len(measured_cann) == 64, 'actual set_env.sh differs from guard CANN')
    old_pin = dec.CANN_SHA
    r['decode_cann_pin_correction'] = dict(before=old_pin, after=measured_cann, guard=guard.CANN,
                                           restored=False)
    dec.CANN_SHA = measured_cann
    try:
        need(dec._target(ROOT, auth) == ROOT, 'decode target refused this private root')
    finally:
        dec.CANN_SHA = old_pin
        r['decode_cann_pin_correction']['restored'] = dec.CANN_SHA == old_pin
    need(r['decode_cann_pin_correction']['restored'] is True, 'decode CANN pin was not restored')
    with dec._prebuilt_fa(ROOT, pins) as (launch, fa_receipt):
        r['fa_receipt'] = dict(fa_receipt)
        r['phase'] = 'fa_kernel_determinism'
        r['fa_kernel'] = kernel_probe(t, launch, auth)
        r['phase'] = 'decode_a'
        frames_a, row_a = decode_once(t, wrapper, latent, roles, launch, auth, stamps, 'pure_a')
        r['decode_a'] = row_a
        r['phase'] = 'decode_b'
        frames_b, row_b = decode_once(t, wrapper, latent, roles, launch, auth, stamps, 'pure_b')
        r['decode_b'] = row_b
        r['decode_a_vs_b'] = compare_frames(frames_a, frames_b)
        traces = []
        traced_frames = []
        for label in ('traced_c', 'traced_d'):
            r['phase'] = 'decode_' + label
            trace = []

            def traced(*buffers, n_pad, stream, _launch=launch, _trace=trace):
                out = _launch(*buffers, n_pad=n_pad, stream=stream)
                _trace.append(fingerprint(t, out))
                return out

            frames, row = decode_once(t, wrapper, latent, roles, traced, auth, stamps, label)
            row['fa_group_digests'] = group_digests(trace)
            row['fa_calls_traced'] = len(trace)
            r['decode_' + label] = row
            traces.append(trace)
            traced_frames.append(frames)
        need(len(traces[0]) == len(traces[1]) == dec.FA_CALLS, 'traced FA call count differs from tile plan')
        first = next((i for i, (x, y) in enumerate(zip(traces[0], traces[1])) if x != y), None)
        r['traced_c_vs_d'] = dict(
            fa_calls=len(traces[0]),
            first_differing_fa_call=first,
            differing_fa_calls=sum(1 for x, y in zip(traces[0], traces[1]) if x != y),
            differing_fa_groups=sum(1 for x, y in zip(r['decode_traced_c']['fa_group_digests'],
                                                     r['decode_traced_d']['fa_group_digests']) if x != y),
            frames=compare_frames(traced_frames[0], traced_frames[1]),
            traced_c_vs_pure_a=compare_frame_digests(r['decode_traced_c']['frame_sha256'],
                                                     r['decode_a']['frame_sha256']))
        r['phase'] = 'child_decode'
        remaining = deadline - time.monotonic()
        if remaining < 420:
            r['child'] = dict(skipped=True, reason='insufficient remaining lease budget')
        else:
            try:
                c.write_new(ROOT / FA_PINS_FILE, _canonical(pins))
                proc = subprocess.run([sys.executable, '-s', '-B', str(Path(__file__).resolve()), '--child'],
                                      cwd=str(ROOT), env=os.environ.copy(), timeout=remaining - 120,
                                      capture_output=True)
                r['child'] = dict(returncode=proc.returncode,
                                  stderr_tail=proc.stderr.decode(errors='replace')[-400:])
                child = json.loads(c.read_generated(ROOT / CHILD_FILE, 1 << 20, root=ROOT))
                r['child_decode'] = child
                if child.get('completed') is True and child.get('decode'):
                    r['child_vs_pure_a'] = compare_frame_digests(child['decode']['frame_sha256'],
                                                                 r['decode_a']['frame_sha256'])
                    r['child_vs_pure_b'] = compare_frame_digests(child['decode']['frame_sha256'],
                                                                 r['decode_b']['frame_sha256'])
            except Exception as exc:
                r['child'] = dict(error_type=type(exc).__name__, error=str(exc)[:300],
                                  location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}'
                                            for f in traceback.extract_tb(exc.__traceback__)[-4:]])
    r['phase'] = 'summary'
    r['summary'] = dict(
        pure_decodes_identical=r['decode_a_vs_b']['identical'],
        pure_first_differing_frame=r['decode_a_vs_b']['first_differing_frame'],
        pure_max_abs=r['decode_a_vs_b']['max_abs'],
        traced_decodes_identical=r['traced_c_vs_d']['frames']['identical'],
        traced_first_differing_fa_call=r['traced_c_vs_d']['first_differing_fa_call'],
        fa_kernel_identical_reuse=r['fa_kernel']['identical_reuse'],
        fa_kernel_identical_fresh=r['fa_kernel']['identical_fresh'],
        fa_kernel_reuse_equals_fresh=r['fa_kernel']['reuse_equals_fresh'],
        child_vs_pure_a_identical=r.get('child_vs_pure_a', {}).get('identical'),
        child_vs_pure_b_identical=r.get('child_vs_pure_b', {}).get('identical'))


def child_probe(t, npu, auth, out, deadline):
    out['acl_precision_mode_observed'] = dec._runtime(t, npu)
    pins = json.loads(c.read_generated(ROOT / FA_PINS_FILE, 16384, root=ROOT))
    need(type(pins) is dict and set(pins) == {'object_sha256', 'metadata_sha256'}, 'child FA pins')
    roles, stamps = dec._verify_components(dec.MODEL, ROOT / 'component-identities-323.json', auth)
    need(len(roles) == 31, 'VAE component census')
    wrapper = dec._private_wrapper(ROOT)
    latent = fixed_latent(t)
    out['latent_sha256'] = tensor_sha(latent)
    with dec._prebuilt_fa(ROOT, pins) as (launch, fa_receipt):
        frames, vs = dec._decode_video(t, wrapper, latent, roles, ROOT, launch, auth)
        dec._verify_stamps(stamps)
        out['decode'] = summarize_frames(frames, vs)
    out['fa_receipt'] = dict(fa_receipt)
    need(time.monotonic() < deadline, 'child exceeded its lease budget')


def child_main():
    c.check_private_runtime_root(ROOT, __file__)
    need(c.read_small(ROOT / 'launcher-started', 64, private=True) == (RUN + '\n').encode(),
         'wrong probe marker')
    for key, name in (('HF_HOME', 'hf'), ('HF_MODULES_CACHE', 'hf_modules')):
        need(os.environ.get(key) == str(ROOT / name), 'foreign HF cache in child')
    begin = time.monotonic()
    deadline = begin + LIMIT
    out = dict(kind='child_decode', run_id=RUN, pid=os.getpid(), completed=False)
    try:
        auth = child_auth(ROOT)
        _runtime_prelude()
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*')
            c.with_checked_runtime({}, c.SDK.resolve(strict=True),
                                   lambda t, n, _p, _k, _l, lib: child_probe(t, n, auth, out, deadline))
        need(auth() is True, 'child lease expired')
        out['completed'] = True
    except Exception as exc:
        out.update(error_type=type(exc).__name__, error=str(exc)[:400],
                   location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}'
                             for f in traceback.extract_tb(exc.__traceback__)[-6:]])
    out['wall_s'] = time.monotonic() - begin
    raw = _canonical(out)
    need(len(raw) < (1 << 20), 'oversize child file')
    c.write_new(ROOT / CHILD_FILE, raw)
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--diagnostic', action='store_true')
    parser.add_argument('--child', action='store_true')
    args = parser.parse_args()
    if args.child:
        return child_main()
    need(args.diagnostic is True, 'diagnostic flag required')
    c.check_private_runtime_root(ROOT, __file__)
    need(c.read_small(ROOT / 'launcher-started', 64, private=True) == (RUN + '\n').encode(),
         'wrong probe marker')
    c.write_new(ROOT / 'attempt.json', json.dumps(dict(run_id=RUN, pid=os.getpid())).encode())
    signal.signal(signal.SIGTERM, c.stop_on_term)
    for key, name in (('HF_HOME', 'hf'), ('HF_MODULES_CACHE', 'hf_modules')):
        path = ROOT / name
        need(os.environ.get(key) in (None, str(path)), 'foreign HF cache')
        path.mkdir(mode=0o700, exist_ok=False)
        need(c.private_dir(path), 'untrusted private cache')
        os.environ[key] = str(path)
    begin = time.monotonic()
    deadline = begin + LIMIT
    r = dict(run_id=RUN, scope=SCOPE, completed=False, phase='gate', runtime={},
             production_admitted=False, cuda_compared=False, completed_clips=0, full_clip=False,
             generation_nfe=None, model_asset_loaded=True, clip_published=False,
             disposition=cases.DISPOSITION, seed=SEED, case_key=cases.KEY)
    try:
        auth = guard.verified(ROOT, cases.KEY)
        r['execution_gate_sha256'] = c.digest(c.read_small(ROOT / 'execution-gate.json', 16384, private=True))
        _runtime_prelude()
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*')
            c.with_checked_runtime(r['runtime'], c.SDK.resolve(strict=True),
                                   lambda t, n, _p, _k, _l, lib: probe(t, n, auth, r, deadline))
        need(auth() and time.monotonic() < deadline
             and r['runtime']['process_math_modes_restored'] is True, 'expired or incomplete cleanup')
        need(r['completed_clips'] == 0 and r['full_clip'] is False and r['generation_nfe'] is None,
             'probe must not claim a clip')
        r.update(completed=True, phase=cases.PHASE)
    except Exception as exc:
        r.update(error_type=type(exc).__name__, error=str(exc)[:700],
                 location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}'
                           for f in traceback.extract_tb(exc.__traceback__)[-8:]])
        c.write_new(ROOT / 'private-error.txt', traceback.format_exc()[-9000:].encode())
    r['wall_s'] = time.monotonic() - begin
    raw = _canonical(r)
    need(len(raw) < (1 << 20), 'oversize probe receipt')
    c.write_new(ROOT / 'receipt.json', raw)
    return int(not r['completed'])


if __name__ == '__main__':
    raise SystemExit(main())
