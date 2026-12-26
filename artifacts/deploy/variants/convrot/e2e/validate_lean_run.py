"""Offline structural validation for a C142/C143 readback, including failed-decode runs.

Usage (from the e2e directory, with PYTHONPATH="$PWD:$PWD/.."):
    python3 -B -S validate_lean_run.py c142 [c143 ...]

Verifies the execution gate, receipt binding, every walk/complete-step against
the pinned C140 receipt, refined sites, terminal rows/sampler ledger, cache
accounting and (if present) the published clip media vs C140.  For a failed run
(completed=false at the decode stage) it reports the mismatch instead of
raising; any structural or numeric DiT mismatch raises.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import pathlib
import sys

E = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(E.parent))
import c141_receipt as v  # noqa: E402

runtime = v.runtime
need = runtime.need


def check(key):
    cases = importlib.import_module(key + '_cases')
    plan = importlib.import_module(key + '_launch_plan')
    steps_n = v.STEPS[key]
    D = E / (key + '_readback_20261226')
    receipt_path = E / f'ts58_{key}_20261210.json'
    gate_raw = (D / 'execution-gate.json').read_bytes()
    v._gate(key, cases, plan, gate_raw)
    raw = receipt_path.read_bytes()
    r = json.loads(raw)
    need(r['run_id'] == cases.RUN and r['request_sha256'] == runtime.p.old.REQUEST
         and r['model_hash'] == runtime.site.MODEL
         and r['admission_sha256'] == hashlib.sha256((E / cases.ADMISSION).read_bytes()).hexdigest(),
         'receipt identity')
    need(r['execution_gate_sha256'] == hashlib.sha256(gate_raw).hexdigest(), 'receipt gate binding')
    need(r['c140_original'] == dict(gate=runtime.C140_GATE, receipt=runtime.C140_RECEIPT,
                                    clip_sha256=runtime.C140_CLIP), 'C140 binding')
    need(r['actual_positive_model_returns'] == r['sampler_updates'] == steps_n
         and r['final_fills'] == [1] * 10 + [steps_n] * 40
         and r['total_step_h2d_bytes'] == steps_n * runtime.H2D
         and r['total_int8_launches'] == steps_n * 2600
         and r['store_closed'] is True and r['store_open_count'] == 1
         and r['head_load_count'] == 1 and r['sealed_attention_handles'] == 2
         and r['integer_registrations'] == 4, 'coverage/cleanup')
    ref, ref_walks = v._c140_ref()
    saved = {}
    for i in range(steps_n):
        wraw = (D / f'walk-{i}.json').read_bytes()
        need(hashlib.sha256(wraw).hexdigest() == r['steps'][i]['walk_sha256'], 'walk pin %d' % i)
        detail = json.loads(wraw)
        saved['walk-%d' % i] = detail
        runtime._compare_walk(i, detail, ref['steps'][i], ref_walks[i])
        runtime._compare_transition(i, r['steps'][i], ref['steps'][i])
        summary = {k: val for k, val in detail.items() if k != 'layers'}
        summary['consumed_attention'] = runtime._routes_of(detail)
        need(r['steps'][i]['walk'] == summary, 'walk summary %d' % i)
        need(detail['first_input_live_sha256'] == ref['steps'][i]['walk']['first_input_live_sha256']
             and detail['final_live_sha256'] == ref['steps'][i]['walk']['final_live_sha256'],
             'residual boundary %d' % i)
        sraw = (D / f'complete-step-{i}.json').read_bytes()
        need(r['complete_step_sha256'][i] == hashlib.sha256(sraw).hexdigest(),
             'complete-step pin %d' % i)
        need(json.loads(sraw) == r['steps'][i], 'complete-step differs %d' % i)
    mine = runtime._refined_sites(saved, steps_n)
    need(mine == [x for x in ref['refined_sites'] if x['step'] < steps_n], 'refined sites')
    need(r['refined_sites'] == mine, 'receipt refined sites')
    out = dict(key=key, run_id=r['run_id'], completed=r['completed'], phase=r['phase'],
               error=r.get('error'), steps=steps_n,
               dit_equivalence=True, refined_sites=len(mine))
    if steps_n == 50:
        need(r['terminal'] == ref['terminal'], 'terminal/sampler mismatch')
        need(r['cache_plan'] == runtime.cache.cache_plan(**runtime.CACHE_KW)
             and r['cache_closed'] is True, 'cache plan/close')
        cr = r['cache_receipt']
        need(cr['entries_sha256'] == runtime.CACHE_ENTRY_ROLLUP and cr['entry_count'] == 160
             and cr['misses'] == 160 and cr['hits'] == 49 * 160
             and cr['bypass_fills'] == 0
             and cr['hit_bytes'] == 49 * runtime.CACHE_KW['worker_cache_bytes'], 'cache receipt')
        for i in range(50):
            c = r['steps'][i]['cache']
            need(c['misses'] == 160 and c['hits'] == i * 160
                 and c['hit_bytes'] == i * runtime.CACHE_KW['worker_cache_bytes']
                 and c['temporary_copy_bytes'] == (i + 1) * runtime.CACHE_KW['worker_cache_bytes']
                 and c['bypass_fills'] == 0, 'step cache counters %d' % i)
        out.update(terminal_equal=True, cache_equal=True,
                   cache_hits=cr['hits'], cache_miss=cr['misses'])
        clip = D / 'clip.mp4'
        if clip.is_file():
            ch = hashlib.sha256(clip.read_bytes()).hexdigest()
            out.update(clip_sha256=ch, clip_bytes=clip.stat().st_size,
                       clip_equals_c140=ch == runtime.C140_CLIP)
        out.update(media_equals_c140=r.get('media') == ref['media'])
        if r['completed']:
            need(r['phase'] == cases.PHASE and r.get('error') is None
                 and r['generation_nfe'] == 50 and r['completed_clips'] == 1
                 and r['full_clip'] is True, 'completed flags')
            need(r['media'] == ref['media'], 'completed run media mismatch')
            need(out.get('clip_equals_c140') is True, 'completed run clip mismatch')
    else:
        need(r['generation_nfe'] is None and r['completed_clips'] == 0
             and r['full_clip'] is False and r.get('cache_used') is False
             and 'clip' not in r and 'decode' not in r, 'C141 clip flags')
    return out


if __name__ == '__main__':
    keys = sys.argv[1:] or ['c142']
    out = {}
    for key in keys:
        try:
            out[key] = check(key)
        except Exception as exc:  # report the exact failing assertion for the operator
            out[key] = dict(key=key, error=f'{type(exc).__name__}: {exc}')
    print(json.dumps(out, allow_nan=False, indent=2, sort_keys=True))
