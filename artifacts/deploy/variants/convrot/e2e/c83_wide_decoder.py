"""C83: diagnose/correct C77's sampled D64 failure at original block zero.

Same pinned original video prefix and Half inputs, one normalized synthetic
latent tile. Wide cube QK/PV and a fixed FP32 exp/denominator path. Independent
native vector references and a nearest-finite-Half floor are diagnostics, not
relaxed tolerances. Stops at first attention; no clip, enrollment, or relay.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import math
import os
import re
import signal
import time
import traceback
import warnings
from contextlib import contextmanager
from pathlib import Path

if __package__:
    from . import c77_decoder_source_pin as pin, wide_global_attention as wide
else:
    import c77_decoder_source_pin as pin
    import wide_global_attention as wide

RUN = 'e2e20261210c83'
PARENT = 'e2e20261210c76'
ROOT = Path('/home/h3-convrot-i8-' + RUN)
C77_ROOT = Path('/home/h3-convrot-i8-e2e20261210c77')
C77_RECEIPT = '6f678b587e1c2e2b8287c2467a0e6dfcebec1c5f937b4b82ff55cbea88f9ccd8'
C77_COMMENT = '7582203851'
PINS = {**pin.SOURCE_PINS,
        'c77_decoder_source_pin.py': 'b9c57e5dc13fbab0c73f3ddd9816a11966b06ea02120f3df7b5e93e459b23dc1',
        'wide_global_attention.py': 'dd3b1740fc05f1e2de8feeed871d4f0ce81a94dc78375e5d4e4af86393db0ed6'}
MANIFEST = pin.MANIFEST | {'c83_wide_decoder.py', 'wide_global_attention.py'}
BUDGET, MARGIN = 420, 550
H, N, LIVE, D, TILE = 32, 1920, 1797, 64, 256
SCALE = .125  # same exact Half scale as C77
ABS = 2. ** -9
RRMSE = .02
REF_ABS, REF_REL = 1e-5, 2e-5  # reference agreement, never an output allowance
C77_ABS = 0.005021572113037109
need = pin.need
sha = pin._sha


def case_registration(cases):
    entry = cases.CASES['c83']
    files = tuple(cases.files('c83'))
    comment = cases.comment('c83')
    need(entry[:3] == ('c83_wide_decoder', BUDGET, MARGIN) and cases.parent('c83') == PARENT
         and len(files) == len(MANIFEST) and set(files) == MANIFEST
         and re.fullmatch('[1-9][0-9]{0,15}', comment) is not None
         and comment not in (cases.COMMENT, C77_COMMENT, '7581257942'), 'missing distinct C83 lease registration')
    return comment


def c77_control(replay, raw, artifact, prior, c70_proof):
    need(sha(raw) == C77_RECEIPT, 'missing exact C77 numerical rejection bytes')
    r = replay.d._json(raw)
    proof, attention = r['private_pin_correction'], r['actual_first_attention']
    clean = attention['raw_calls']['clean']
    err = clean['oracle_error']
    need((r['run_id'], r['parent'], r['issue_comment'], r['phase'], r['error_type'], r['error']) ==
         ('e2e20261210c77', PARENT, C77_COMMENT, 'validate_actual_first_attention', 'ValueError',
          'actual decoder sampled FP32 oracle rejected: clean') and r['schema'] == 'h3.convrot.c77_decoder_source_pin/v1'
         and r['completed'] is False and r['model_weights_loaded'] is True and r['prefix_restored_to_cpu'] is True
         and all(r[k] is False for k in ('decoder_enrolled', 'model_precision_approved', 'full_clip',
                                         'model_activations_exported', 'new_object_compiled'))
         and r['denoiser_forwards'] == 0 and r['fa_kernel_pins'] is None
         and r['runtime']['device_scope'] == 'Ascend910A/physical0' and r['runtime']['process_math_modes_restored'] is True,
         'wrong historical C77 fail scope')
    need(r['source_sha256'] == pin.SOURCE_PINS and r['c64_receipt_sha256'] == pin.C64_RECEIPT
         and r['c70_differential'] == c70_proof and r['same_object'] == dict(artifact, registered_from_sealed_bytes=True)
         and (r['video_source_objects'], r['wrapper_sha256'], r['release_manifest_sha256'], r['original_video_weight_sha256']) ==
         (18, replay.d.WRAPPER_SHA, replay.d.ROLE_MANIFEST_SHA, replay.d.WEIGHTS['video_vae/source/model.safetensors'][1])
         and (r['tile']['shape'], r['tile']['seed'], r['tile']['normalized_input_sha256']) ==
         (list(replay.TILE), replay.SEED, replay.LATENT_SHA), 'C77 role/object or fixed tile provenance changed')
    need(proof['before'] == pin.BAD_CANN and proof['historical_source_sha256'] == pin.SOURCE_PINS['decode_av.py']
         and proof['after'] == proof['observed_env_sha256'] == proof['guard'] == pin.FULL_CANN
         and proof['restored'] is True and proof['runtime_files_modified'] is proof['target_gate_replaced'] is False,
         'wrong prior scoped CANN correction')
    need(attention['anchors'] == [list(a) for a in replay.ANCHORS] and attention['valid_keys'] == LIVE
         and attention['source_qkv_shape'] == [1, LIVE, H, D] and attention['source_qkv_dtype'] == 'torch.float16'
         and set(attention['raw_calls']) == {'clean'} and clean['fence_trace'] == pin.FENCE
         and all(clean[k] is True for k in ('finite', 'nonzero_live', 'logsum_sentinel_gone', 'output_sentinel_gone'))
         and err['absolute_limit'] == ABS and err['relative_rmse_limit'] == RRMSE
         and err['sampled_components'] == len(replay.ANCHORS) * D and err['max_abs'] == C77_ABS
         and err['max_row_relative_rmse'] == 0.0005492122145369649 and err['passed'] is False,
         'wrong C77 fixed-threshold real-row rejection')
    pin._check_synthetic(replay, r, prior)
    return dict(receipt_sha256=C77_RECEIPT, max_abs=err['max_abs'], max_row_relative_rmse=err['max_row_relative_rmse'],
                absolute_limit=ABS, relative_rmse_limit=RRMSE, prefix_reached=True, fenced_synthetic_passes=2)


def tree(t, x, axis):
    """FP32 pairwise reduction; identity fill to a power of two, no warp sum."""
    need(x.dtype == t.float32 and x.shape[axis] > 0, 'invalid fixed FP32 tree input')
    z = x.movedim(axis, -1).contiguous()
    n = z.shape[-1]
    pad = (1 << (n - 1).bit_length()) - n
    if pad:
        z = t.cat((z, z.new_zeros((*z.shape[:-1], pad))), dim=-1)
    while z.shape[-1] > 1:
        pair = z.reshape(*z.shape[:-1], z.shape[-1] // 2, 2)
        z = pair[..., 0] + pair[..., 1]
    return z[..., 0]


def tree_reference(t, q, k, v, anchors, live):
    """Second oracle: direct vector products and reductions, no cube or limbs."""
    result = []
    for h, i in anchors:
        scaled = (q[0, h, i] * SCALE).float()
        scores = tree(t, k[0, h, :live].float() * scaled, 1)
        e = (scores - scores.max()).exp()
        result.append(tree(t, (e / tree(t, e, 0))[:, None] * v[0, h, :live].float(), 0))
    return t.stack(result).contiguous()


def _mat_aligned(t, x, below):
    return t.nn.functional.pad(x, (0, 0, 0, below)).contiguous() if below else x.contiguous()


def wide_attention(t, q, k, v, *, true_keys, authorize, row, mm=wide._mm):
    """Compute all live queries from all live keys (no other query is returned).

    The only key-column alignment bytes are explicit +0. Slice QK results
    BEFORE rowmax/exp; only then align coefficient/V tiles for cube PV.
    """
    need(q.ndim == 4 and q.shape == k.shape == v.shape and q.shape[0] == 1 and q.shape[-1] == D
         and 1 <= q.shape[1] <= H and type(true_keys) is int and 0 < true_keys <= q.shape[2] <= N
         and all(x.device == q.device and x.dtype == t.float16 and x.is_contiguous() for x in (q,k,v))
         and not t.is_autocast_enabled(q.device.type), 'wrong C83 wide Q/K/V geometry or math mode')
    nh = q.shape[1]
    out = t.empty((1, nh, true_keys, D), dtype=t.float16, device=q.device)
    kpad = (-true_keys) % 16
    extrema = []
    row.update(query_rows=0, expected_query_rows=nh*true_keys, true_keys=true_keys,
               q_tile=TILE, zero_cube_alignment_columns=kpad, wide_mm_calls=0)
    for h in range(nh):
        need(authorize() is True, 'C83 lease expired before dense head')
        kt = _mat_aligned(t, k[0, h, :true_keys], kpad).T.contiguous()
        vals = _mat_aligned(t, v[0, h, :true_keys], kpad)
        vmax = vals.float().abs().amax()
        head_stats = []
        for i in range(0, true_keys, TILE):
            n = min(TILE, true_keys-i)
            qs = _mat_aligned(t, q[0, h, i:i+n] * SCALE, (-n) % 16)
            score = mm(t, qs, kt)[:, :true_keys].contiguous()
            e = (score - score.amax(1, keepdim=True)).exp()
            den = tree(t, e, 1)[:, None]
            hi, lo, error = wide.limbs(t, e)
            ratio = 1.001 * tree(t, error.abs(), 1)[:, None] / den
            if kpad:
                hi = t.nn.functional.pad(hi, (0, kpad))
                lo = t.nn.functional.pad(lo, (0, kpad))
            hp = mm(t, hi.contiguous(), vals) * (1. / wide.S1)
            lp = mm(t, lo.contiguous(), vals) * (1. / wide.S2)
            result = (hp + lp) / den
            z = result[:n].to(t.float16)
            out[0, h, i:i+n].copy_(z)
            head_stats.append(t.stack((ratio[:n].amax(), (ratio[:n] * vmax).amax(),
                                        den[:n].amin(), den[:n].amax(), z.float().abs().amax())))
            row['query_rows'] += n
            row['wide_mm_calls'] += 3
        stats = t.stack(head_stats)
        extrema.append(t.stack((stats[:,0].amax(), stats[:,1].amax(), stats[:,2].amin(), stats[:,3].amax(), stats[:,4].amax())))
    s = t.stack(extrema)
    ratio, bound, min_d, max_d, peak = [float(x) for x in (s[:,0].amax(), s[:,1].amax(), s[:,2].amin(),
                                                          s[:,3].amax(), s[:,4].amax())]
    row['finite'] = all(map(math.isfinite, (ratio, bound, min_d, max_d, peak))) and bool(t.isfinite(out).all())
    if row['finite']:
        row.update(max_coefficient_l1_fraction=ratio, max_pv_coefficient_abs_bound=bound,
                   min_denominator=min_d, max_denominator=max_d, max_half_magnitude=peak)
    need(row['finite'] and ratio <= wide.COEFF_L1_REL and bound <= wide.PV_COEFF_ABS
         and min_d >= 1. and max_d <= true_keys and row['query_rows'] == nh*true_keys
         and row['wide_mm_calls'] == 3*nh*((true_keys+TILE-1)//TILE) and authorize() is True,
         'wide full-query finite/denominator/coefficient gate failed')
    return out


def half_floor(t, reference):
    """Exact distance from each finite FP32 reference to the finite Half grid.

    Use FP32 power-of-two neighbors instead of trusting a backend Half cast to
    correctly implement ties or denormals. Clamp at the finite max, preserving
    errors above 65504. Arithmetic at binade/neighbor distances is exactly
    representable for in-range FP32 values.
    """
    need(reference.dtype == t.float32 and bool(t.isfinite(reference).all()), 'nonfinite FP32 Half-floor reference')
    x = reference.abs().contiguous()
    finite_range = x.clamp_max(65504.)
    # A Half binade width changes only at these exact powers of two.  Avoid
    # any dependency on integer bitcasts/shifts or a native Half conversion.
    gap = t.full_like(x, 2. ** -24)
    inv = t.full_like(x, 2. ** 24)
    for e in range(-13, 16):
        above = finite_range >= 2. ** e
        gap = t.where(above, 2. ** (e - 10), gap)
        inv = t.where(above, 2. ** (10 - e), inv)
    lower = (finite_range * inv).floor() * gap
    upper = (lower + gap).clamp_max(65504.)
    return t.minimum((x - lower).abs(), (upper - x).abs())


def metrics(t, replay, actual, ref, floor):
    r = replay.row_metrics(t, actual, ref)
    err = (actual.float() - ref).abs()
    need(floor.dtype == t.float32 and floor.shape == err.shape and floor.device == err.device
         and bool((floor <= err).all()), 'computed Half error floor is not attainable')
    above = err > ABS
    unavoidable = floor > ABS
    r.update(abs_violations=int(above.sum()), nearest_half_floor_above_cap=int(unavoidable.sum()),
             abs_violations_where_half_could_pass=int((above & ~unavoidable).sum()),
             candidate_not_nearest_half_count=int((err != floor).sum()),
             candidate_error_excess_over_floor_max=float((err-floor).max()),
             floor_max_abs=float(floor.max()), floor_mean_squared_error=float((floor*floor).mean()),
             max_floor_by_sample_row=[float(x) for x in floor.amax(1)])
    need((r['abs_violations'] == 0) == (r['max_abs'] <= ABS) and r['absolute_limit'] == ABS
         and r['relative_rmse_limit'] == RRMSE, 'strict original numerical comparison changed')
    return r


def _bits(t, x):
    return x.contiguous().view(t.int16)


def _sample(t, x, anchors):
    return t.stack([x[0,h,i] for h,i in anchors])


def _validate_actual(replay, t, runner, q, k, v, r, historical):
    anchors = replay.ANCHORS
    pq, pk, pv = replay._padded(t, q, k, v, runner.dev)
    r.update(source_qkv_shape=list(q.shape), source_qkv_dtype=str(q.dtype), valid_keys=LIVE,
             anchors=anchors, sampled_attention_passed=False, candidate_runs={})
    baseline_ref = replay.vector_reference(t, pq, pk, pv)
    fixed = tree_reference(t, pq, pk, pv, anchors, LIVE)
    repeat = tree_reference(t, pq, pk, pv, anchors, LIVE)
    diff = (fixed - baseline_ref).abs()
    r['independent_references'] = dict(tree_repeat_words_exact=bool(t.equal(fixed.view(t.int32), repeat.view(t.int32))),
              tree_vs_vector_max_abs=float(diff.max()), tree_vs_vector_violations=int((diff > (REF_ABS + REF_REL*baseline_ref.abs())).sum()),
              keys_per_sample=LIVE, samples=len(anchors), finite=bool(t.isfinite(fixed).all()))
    ref_r = r['independent_references']
    need(ref_r['finite'] and ref_r['tree_repeat_words_exact'] and ref_r['tree_vs_vector_violations'] == 0,
         'independent C77 vector and fixed-tree references disagree')
    base_floor, tree_floor = half_floor(t, baseline_ref), half_floor(t, fixed)
    base_row = r['original_fenced_clean'] = {}
    original = runner.run((pq, pk, pv), base_row)
    ell = runner.scratch.views['l']
    need(bool(t.isfinite(original).all()) and bool(t.isfinite(ell).all()) and bool((original[:,:,:LIVE] != 0).any())
         and not bool((original == replay.c64.SENTINELS['o']).any()) and not bool((ell == replay.c64.SENTINELS['l']).any())
         and base_row['fence_trace'] == pin.FENCE, 'C77 original fenced clean control unqualified')
    base_err = base_row['strict_c77_metrics'] = metrics(t, replay, _sample(t, original, anchors), baseline_ref, base_floor)
    need(base_err['max_abs'] > ABS and base_err['passed'] is False
         and abs(base_err['max_abs'] - historical['max_abs']) <= REF_ABS + REF_REL * historical['max_abs'],
         'original C77 strict rejection did not reproduce')
    del original, ell
    r['nearest_half_floor_scope'] = 'finite IEEE binary16 grid, per element vs unrounded FP32; no tolerance exemption'
    pristine = None
    for name in ('clean', 'poison_tail', 'restored'):
        if name == 'poison_tail':
            pk[:, :, LIVE:].fill_(32.)
            pk[:, :, LIVE+1::2].fill_(-32.)
            pk[:, :, LIVE, 0].fill_(48.)
            pv[:, :, LIVE:].fill_(-3.)
            pv[:, :, LIVE+1::2].fill_(3.)
            need(bool((pk[:,:,LIVE,0] == 48.).all()) and bool((pv[:,:,LIVE] == -3.).all()), 'tail poison not materialized')
        elif name == 'restored':
            pk[:, :, LIVE:].zero_()
            pv[:, :, LIVE:].zero_()
            need(not bool((pk[:,:,LIVE:] != 0).any()) and not bool((pv[:,:,LIVE:] != 0).any()), 'tail not restored')
        row = r['candidate_runs'][name] = {}
        runner.check()
        begin = time.monotonic_ns()
        out = wide_attention(t, pq, pk, pv, true_keys=LIVE, authorize=runner.auth, row=row)
        t.npu.synchronize()
        row['wide_and_sync_wall_s'] = (time.monotonic_ns() - begin) / 1e9
        runner.check()
        selected = _sample(t, out, anchors)
        row['strict_c77_metrics'] = metrics(t, replay, selected, baseline_ref, base_floor)
        row['independent_tree_metrics'] = metrics(t, replay, selected, fixed, tree_floor)
        words = _bits(t, out)
        if pristine is None:
            pristine = words
        row['full_live_half_word_differences_vs_clean'] = int((words != pristine).sum())
        row['nonzero_live'] = bool((out != 0).any())
        row['passed'] = (row['strict_c77_metrics']['passed'] and row['independent_tree_metrics']['passed']
                         and row['full_live_half_word_differences_vs_clean'] == 0 and row['nonzero_live'])
        del out, words, selected
    r['candidate_checks_complete'] = True
    r['sampled_attention_passed'] = all(x['passed'] is True for x in r['candidate_runs'].values())
    need(r['sampled_attention_passed'], 'C83 wide candidate rejected: unchanged absolute/RRMSE or full-word replay gate')


def _synthetic(replay, t, np, auth):
    # A short odd-key native candidate check; separately C70 runs its original
    # full-sized 2x6 physical TBE controls without modification.
    g = replay.c58.Geometry(48, 39, 2, D)
    dev = t.device('npu:0')
    rows = {}
    boundary = None
    for name in replay.c58.CASES:
        host = replay.c58.fixture(np, name, g)
        row = rows[name] = {}
        out = wide_attention(t, *(t.from_numpy(x).to(dev) for x in host), true_keys=g.live, authorize=auth, row=row)
        full = np.zeros(g.shape, dtype=np.float16)
        full[:,:,:g.live] = out.detach().cpu().numpy()  # synthetic, never real Q/K/V
        live = replay.c58.inspect_output(np, name, full, row, g)
        if name == 'boundary':
            boundary = live.copy()
        elif name == 'boundary_neutral':
            row['last_valid_value_effect'] = replay.c58.boundary_effect(np, boundary, live, g)
            change = row['last_valid_value_effect']
            need(change['positive_query_min_abs_delta'] >= .65 and change['negative_query_max_abs_delta'] <= 2*ABS,
                 'odd-key wide boundary absent')
        elif name in ('poison_tail', 'boundary_repeat'):
            row['changed_live_half_words'] = replay.c64._word_diff(np, boundary, live)
            need(row['changed_live_half_words'] == 0, 'odd-key wide mask/repeat mismatch')
    return rows


@contextmanager
def scoped_candidate(c, guards, replay, auth, comment, historical, r):
    d = replay.d
    saved = replay.ROOT, d.CANN_SHA, replay._actual_attention
    need(saved[:2] == (pin.C70_ROOT, pin.BAD_CANN) and d.CANN_ENV == pin.CANN_ENV == c.SDK/'set_env.sh',
         'wrong historical source/path for C83')
    def verified_pin():
        need(auth() is True and guards.CANN == pin.FULL_CANN, 'unverified C83 CANN guard')
        gate = d._json(c.read_small(ROOT/'execution-gate.json', 16 << 10, private=True))
        need((gate['run_id'], gate['scope'], gate['start_comment'], gate['lease']['note'], gate['cann_env_sha256']) ==
             (RUN, 'convrot_ts58_card0_c83', 'https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-' + comment,
              '#30:'+PARENT, pin.FULL_CANN), 'C83 live guard binding mismatch')
        need(sha(c.read_small(d.CANN_ENV.resolve(strict=True), 128 << 10)) == pin.FULL_CANN and auth() is True,
             'C83 fresh exact CANN file mismatch')
    verified_pin()
    def callback(t, runner, q, k, v, row):
        _validate_actual(replay, t, runner, q, k, v, row, historical)
    r['c83_process_local_scope'] = dict(before=pin.BAD_CANN, after=pin.FULL_CANN, target_guard_replaced=False,
                                        fresh_file_hash_verified=True, original_c77_prefix=True, restored=False)
    replay.ROOT, d.CANN_SHA, replay._actual_attention = ROOT, pin.FULL_CANN, callback
    try:
        yield
        verified_pin()
    finally:
        replay.ROOT, d.CANN_SHA, replay._actual_attention = saved
        r['c83_process_local_scope']['restored'] = (replay.ROOT, d.CANN_SHA, replay._actual_attention) == saved


def _imports(c):
    need(not os.path.lexists(ROOT/'__pycache__'), 'expected new root without bytecode')
    for name, digest in PINS.items():
        need(sha(c.read_small(ROOT/name, 128 << 10, private=True)) == digest, 'C83 source drift: ' + name)
    replay = importlib.import_module('c70_fenced_decoder_fa')
    for m in (replay, replay.d, replay.c64, replay.c58, replay.plain, pin, wide):
        f = Path(m.__file__).resolve(strict=True)
        need(f.parent == ROOT and f.name in PINS, 'imported non-private C83 source')
    need(replay.d._target.__globals__ is replay.d.__dict__ and replay.measure.__globals__ is replay.__dict__
         and (replay.G.heads, replay.G.rows, replay.G.live, replay.G.dim, replay.SCALE, replay.MAX_ABS, replay.MAX_RRMSE) ==
         (H, N, LIVE, D, SCALE, ABS, RRMSE), 'changed C77 original decoder math contract')
    return replay


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--diagnostic', action='store_true', required=True)
    ap.parse_args(argv)
    import round43_cases as cases
    import round43_guard as guards
    import run_i8_micro as c
    c.check_private_runtime_root(ROOT, __file__)
    comment = case_registration(cases)
    need(c.read_small(ROOT/'launcher-started', 64, private=True) == (RUN+'\n').encode(), 'wrong C83 marker')
    c.write_new(ROOT/'attempt.json', json.dumps(dict(run_id=RUN, pid=os.getpid())).encode())
    signal.signal(signal.SIGTERM, c.stop_on_term)
    r = dict(schema='h3.convrot.c83_wide_decoder/v1', run_id=RUN, parent=PARENT, issue_comment=comment,
             phase='lease_gate', completed=False, model_weights_loaded=False, model_precision_approved=False,
             decoder_enrolled=False, full_clip=False, model_activations_exported=False, new_object_compiled=False,
             denoiser_forwards=0, fa_kernel_pins=None, wall_budget_s=BUDGET)
    start = time.monotonic_ns()
    try:
        auth = guards.verified(ROOT, 'c83')
        need(auth() is True, 'C83 lease expired')
        r['phase'] = 'frozen_prior_and_source_checks'
        replay = _imports(c)
        artifact, prior = replay.prior_control(c.read_generated(pin.C64_ROOT/'receipt.json', 128 << 10, root=pin.C64_ROOT))
        old = pin.rejected_control(replay, c.read_generated(pin.C70_ROOT/'receipt.json', 128 << 10, root=pin.C70_ROOT), artifact, prior)
        historical = r['c77_rejected_control'] = c77_control(replay, c.read_generated(C77_ROOT/'receipt.json', 128 << 10, root=C77_ROOT),
                                                           artifact, prior, old)
        r['source_sha256'] = PINS
        with scoped_candidate(c, guards, replay, auth, comment, historical, r):
            replay._private_hf(c)
            so = c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0'
            need(sha(c.read_small(so, 4 << 20)) == replay.GOMP_SHA, 'wrong OpenMP bytes')
            omp = ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
            def native(t, npu, platform, tik, tool, lib):
                import numpy as np
                r['phase'] = 'native_wide_cube_and_odd_key_witnesses'
                with t.inference_mode(), warnings.catch_warnings():
                    warnings.filterwarnings('error', message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*')
                    r['wide_cube'] = wide.witness(t, t.device('npu:0'))
                    r['wide_odd_key_cases'] = _synthetic(replay, t, np, auth)
                replay.measure(t, npu, lib, c, auth, r, artifact, prior)
            c.with_checked_runtime(r.setdefault('runtime', {}), c.SDK.resolve(strict=True), native)
            pin._check_synthetic(replay, r, prior)
            need(omp is not None and r['runtime']['process_math_modes_restored'] is True
                 and r['first_decoder_attention_passed'] is True and r['original_attention_entries'] == 1
                 and r['decode_stopped_before_attention_return'] is True and r['original_hook_restored'] is True,
                 'C83 original first-attention or restoration gate missing')
        need(auth() is True and r['c83_process_local_scope']['restored'] is True
             and (time.monotonic_ns()-start)/1e9 < BUDGET, 'C83 deadline/restoration failure')
        r.update(completed=True, phase='c83_sampled_first_attention_only')
    except (Exception, SystemExit) as ex:
        r.update(error_type=type(ex).__name__, error=str(ex)[:550])
        c.write_new(ROOT/'private-error.txt', traceback.format_exc().encode()[-9000:])
    r['attempt_wall_s'] = (time.monotonic_ns()-start)/1e9
    raw = (json.dumps(r, allow_nan=False, sort_keys=True, indent=2)+'\n').encode()
    need(len(raw) < 128 << 10, 'C83 receipt too large')
    c.write_new(ROOT/'receipt.json', raw)
    return int(not r['completed'])


if __name__ == '__main__':
    raise SystemExit(main())
