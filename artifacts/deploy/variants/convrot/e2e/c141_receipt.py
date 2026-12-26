"""Offline C141/C142 review: equivalence to the pinned C140 receipt and basic scope checks.

No target import, no device access and no launch.  The caller supplies the
read-back execution gate, bounded receipt, walk/complete-step files and, for
C142, the published clip.  C140 is read from the committed local readback
(``ts58_c140_20261210.json`` and ``c140_readback_20261224/``).
"""
from __future__ import annotations

import hashlib
import importlib
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

if __package__:
    from . import c140_cases as c140_cases
    from . import c140_worker as c140
    from . import c141_lean_runtime as runtime
    from . import round43_cases as registry
else:
    import c140_cases
    import c140_worker as c140
    import c141_lean_runtime as runtime
    import round43_cases as registry

HERE = Path(__file__).resolve().parent
E = HERE
SHA = re.compile('[0-9a-f]{64}')
STEPS = {'c141': 4, 'c142': 50, 'c143': 50}


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _parse(b, cap=1 << 20):
    if not (type(b) is bytes and 0 < len(b) <= cap):
        raise ValueError('unbounded JSON')
    return json.loads(b)


def _c140_ref():
    raw = (E / 'ts58_c140_20261210.json').read_bytes()
    if _sha(raw) != runtime.C140_RECEIPT:
        raise ValueError('C140 receipt pin mismatch')
    ref = _parse(raw)
    gate_raw = (E / 'c140_readback_20261224' / 'execution-gate.json').read_bytes()
    if _sha(gate_raw) != runtime.C140_GATE:
        raise ValueError('C140 gate pin mismatch')
    if ref['execution_gate_sha256'] != runtime.C140_GATE:
        raise ValueError('C140 receipt gate binding')
    walks = {}
    for i in range(50):
        raw = (E / 'c140_readback_20261224' / f'walk-{i}.json').read_bytes()
        if _sha(raw) != ref['steps'][i]['walk_sha256']:
            raise ValueError('C140 walk pin mismatch %d' % i)
        walks[i] = _parse(raw)
    return ref, walks


def _gate(key, cases, plan, gate_raw):
    gate = _parse(gate_raw, 16384)
    need = runtime.need
    need(gate['run_id'] == cases.RUN and gate['scope'] == cases.SCOPE, 'gate run/scope')
    need(gate['project_in_progress_verified'] is True, 'project binding')
    need(gate['start_comment'] == 'https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-' + cases.comment(),
         'gate comment')
    lease = gate['lease']
    start, end = map(datetime.fromisoformat, (lease['claimed_at'], lease['expires_at']))
    need((lease['host'], lease['pool'], lease['note']) == ('ts-58', 'dormant', '#30:' + cases.parent())
         and end - start == timedelta(minutes=cases.LEASE_MINUTES)
         and start <= datetime.fromisoformat(gate['clock']['controller_verified_at']) < end,
         'gate lease')
    sources, _metadata, _env = plan.prepare(registry, E)
    need(gate['sources'] == sources, 'gate sources changed')
    need(gate['bridge_sha256'] == 'bd50d7005bf48e9a9a853c01750eaea4eefbb3e0f69abb2e7153aa7139e8b043'
         and gate['cann_env_sha256'] == 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12',
         'gate SDK/bridge')
    need(set(gate['clock']) == {'controller_verified_at', 'target_boot_id', 'target_boottime_ns'},
         'gate clock')
    return sources


def validate(key, directory, receipt_path, clip_path=None):
    need = runtime.need
    cases = importlib.import_module(key + '_cases')
    plan = importlib.import_module(key + '_launch_plan')
    steps_n = STEPS[key]
    directory = Path(directory)
    gate_raw = (directory / 'execution-gate.json').read_bytes()
    gate_src = _gate(key, cases, plan, gate_raw)
    raw = Path(receipt_path).read_bytes()
    r = _parse(raw)
    need(r['run_id'] == cases.RUN and r['request_sha256'] == runtime.p.old.REQUEST
         and r['model_hash'] == runtime.site.MODEL
         and r['admission_sha256'] == _sha((E / cases.ADMISSION).read_bytes()),
         'receipt identity')
    need(r.get('execution_gate_sha256') == _sha(gate_raw), 'receipt gate binding')
    need(r['completed'] is True and r.get('error') is None and r['phase'] == cases.PHASE
         and r['store_closed'] is True and r['store_open_count'] == 1
         and r['head_load_count'] == 1 and r['sealed_attention_handles'] == 2
         and r['integer_registrations'] == 4
         and r['actual_positive_model_returns'] == r['sampler_updates'] == steps_n
         and r['final_fills'] == [1] * 10 + [steps_n] * 40
         and r['total_step_h2d_bytes'] == steps_n * runtime.H2D
         and r['total_int8_launches'] == steps_n * 2600
         and r['store_exit_s'] >= 0, 'incomplete run')
    need(r['c140_original'] == dict(gate=runtime.C140_GATE, receipt=runtime.C140_RECEIPT,
                                    clip_sha256=runtime.C140_CLIP), 'C140 binding')
    ref, ref_walks = _c140_ref()
    need(len(r['steps']) == steps_n and [s['index'] for s in r['steps']] == list(range(steps_n)),
         'step list')
    saved = {}
    for i in range(steps_n):
        wraw = (directory / f'walk-{i}.json').read_bytes()
        need(_sha(wraw) == r['steps'][i]['walk_sha256'], 'walk pin %d' % i)
        detail = _parse(wraw)
        saved[f'walk-{i}'] = detail
        runtime._compare_walk(i, detail, ref['steps'][i], ref_walks[i])
        runtime._compare_transition(i, r['steps'][i], ref['steps'][i])
        summary = {k: v for k, v in detail.items() if k != 'layers'}
        summary['consumed_attention'] = runtime._routes_of(detail)
        need(r['steps'][i]['walk'] == summary, 'walk summary %d' % i)
        need(detail['first_input_live_sha256'] == ref['steps'][i]['walk']['first_input_live_sha256']
             and detail['final_live_sha256'] == ref['steps'][i]['walk']['final_live_sha256'],
             'residual boundary %d' % i)
        sraw = (directory / f'complete-step-{i}.json').read_bytes()
        need(r['complete_step_sha256'][i] == _sha(sraw), 'complete-step pin %d' % i)
        srow = _parse(sraw)
        need(srow == r['steps'][i], 'complete-step differs %d' % i)
    mine = runtime._refined_sites(saved, steps_n)
    need(mine == [x for x in ref['refined_sites'] if x['step'] < steps_n], 'refined sites')
    need(r['refined_sites'] == mine, 'receipt refined sites')
    if key == 'c141':
        need(r['generation_nfe'] is None and r['completed_clips'] == 0 and r['full_clip'] is False
             and r.get('cache_used') is False and 'terminal' not in r and 'media' not in r
             and 'clip' not in r and 'decode' not in r, 'C141 must not claim a clip')
        need(r['wall_s'] > 0 and r['producer_s'] > 0 and r['store_setup_s'] > 0,
             'C141 timing fields')
    else:
        need(r['generation_nfe'] == 50 and r['completed_clips'] == 1 and r['full_clip'] is True,
             'C142 clip flags')
        need(r['terminal'] == ref['terminal'], 'C140 terminal/sampler mismatch')
        need(r['media'] == ref['media'], 'C140 media mismatch')
        need(r.get('decode_cann_pin_correction', {}).get('restored') is True,
             'CANN pin restore')
        need(r['decode']['media'] == ref['decode']['media'], 'decode media mismatch')
        need(r['decode'].get('production_admitted') is False
             and r['decode'].get('per_op_precision_verified') is False,
             'decode admission flags')
        need(r['cache_plan'] == runtime.cache.cache_plan(**runtime.CACHE_KW)
             and r['cache_closed'] is True, 'cache plan/close')
        need(r['cache_receipt']['entries_sha256'] == runtime.CACHE_ENTRY_ROLLUP
             and r['cache_receipt']['entry_count'] == runtime.CACHE_ENTRIES
             and r['cache_receipt']['payload_bytes'] == runtime.CACHE_KW['worker_cache_bytes']
             and r['cache_receipt']['misses'] == runtime.CACHE_ENTRIES
             and r['cache_receipt']['hits'] == 49 * runtime.CACHE_ENTRIES
             and r['cache_receipt']['bypass_fills'] == 0, 'cache receipt')
        for i in range(steps_n):
            c = r['steps'][i]['cache']
            need(c['misses'] == runtime.CACHE_ENTRIES and c['hits'] == i * runtime.CACHE_ENTRIES
                 and c['hit_bytes'] == i * runtime.CACHE_KW['worker_cache_bytes']
                 and c['temporary_copy_bytes'] == (i + 1) * runtime.CACHE_KW['worker_cache_bytes']
                 and c['bypass_fills'] == 0, 'step cache counters %d' % i)
        clip = Path(clip_path) if clip_path is not None else directory / 'clip.mp4'
        need(clip.is_file() and not clip.is_symlink(), 'clip missing')
        clip_raw = clip.read_bytes()
        need(len(clip_raw) == runtime.C140_CLIP_BYTES and _sha(clip_raw) == runtime.C140_CLIP,
             'clip does not equal C140')
        need(r['clip'] == dict(path='clip.mp4', bytes=len(clip_raw), sha256=_sha(clip_raw)),
             'clip receipt')
    return dict(key=key, run_id=r['run_id'], steps=steps_n, wall_s=r['wall_s'],
                producer_s=r['producer_s'], store_setup_s=r['store_setup_s'],
                generation_nfe=r['generation_nfe'], completed_clips=r['completed_clips'],
                gate_sha256=_sha(gate_raw), receipt_sha256=_sha(raw))
