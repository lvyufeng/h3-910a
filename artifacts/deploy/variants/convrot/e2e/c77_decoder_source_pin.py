"""C77: independently preregistered continuation of the C70 pin rejection.

The only decoder change is a process-local expected SHA-256 constant. Actual
CANN bytes must match the independent C77 lease guard; the original decoder
source, hash function, target admission and model/runtime gates still run.
C70's historical entry point is never called. Both synthetic suites rerun in
this one fresh worker before the unchanged original first-attention audit.
No full AV decode, sampler, new object, model payload export, or enrollment.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib
import json
import os
import re
import signal
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

RUN = 'e2e20261210c77'
PARENT = 'e2e20261210c76'
ROOT = Path('/home/h3-convrot-i8-' + RUN)
C64_ROOT = Path('/home/h3-convrot-i8-e2e20261210c64')
C70_ROOT = Path('/home/h3-convrot-i8-e2e20261210c70')
BUDGET, MARGIN = 420, 550
C70_RECEIPT = 'f278e11b5838226dceec2bb4334bb120e49873e8f7f1d117cb23e82005763088'
C64_RECEIPT = '6d2163a7aca354c61e1abc12c3c4f694ffa0b92900bc8ac9416485bea0fc1368'
BAD_CANN = 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3b12'
FULL_CANN = 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12'
CANN_ENV = Path('/usr/local/Ascend/cann-9.2.0/set_env.sh')
SOURCE_PINS = {
    'c70_fenced_decoder_fa.py': '98bba7525886ebfa17f3ea7860d789faa5eb7eae060a9d0c5b08aae2704927cf',
    'fa_plain_scratch.py': '212fe29465044617020333e8f10a4d909b5a06ae9bed73d9c891baf3b056e303',
    'decode_av.py': '347ff6062bbb848d9244fe8f257c76b622b4a3bf9b3aa6008d48b27b69612053',
    'c64_fenced_decode_fa.py': 'f69574299b24642d69f7867f55278cb0d48e9580eddcec15d09d9ee1a55f3d20',
    'c58_decode_fa.py': 'a698363d40522dd6207064a6bc62c2b9bbf222f6faf09462bc52ba24778535c2',
    'fa910a.py': '937671efa50e20ce57c94477946d89e69b6c5e82d905ba41e5d5a203508853f1',
    'vae_decode_r124.py': '4d5bbe4ff0f4b5d00757682b76465a16356aff5cc28b40f3caeb53e858731827',
    'component-identities-323.json': '12056b003d5c8960faa869ba6f7cacecaa3ff02e3f68b3bc12b51c43b6f5a221',
}
MANIFEST = frozenset(SOURCE_PINS) | frozenset(n + '.py' for n in (
    'run_i8_micro real_qkv real_qkv_inputs qkv_i8_slab block_projections activation_lane '
    'activation910a static_weight_pack round43_guard round43_cases _lzma chain_c43 '
    'real_block_c39 layer_staging c77_decoder_source_pin').split())
LABELS = {'first_synthetic': 'first_zero_primed_flat_scratch',
          'repeat_synthetic': 'reinitialized_sentinel_primed_flat_scratch'}
FENCE = dict(launch_rc=0, post_raw_stream_sync_rc=0, pre_raw_stream_sync_rc=0, pre_torch_fence=True)


def need(ok, why):
    if not ok:
        raise ValueError(why)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def registration(cases):
    """Consult only the fresh C77 case; C70 need not be registered any longer."""
    declared = tuple(cases.files('c77'))
    comment = cases.comment('c77')
    need(cases.CASES['c77'][:3] == ('c77_decoder_source_pin', BUDGET, MARGIN)
         and cases.parent('c77') == PARENT and len(declared) == len(MANIFEST) and set(declared) == MANIFEST
         and re.fullmatch('[1-9][0-9]{0,15}', comment) is not None
         and comment not in (cases.COMMENT, '7581257942', '7581079151', '7580115664'),
         'missing distinct C77 preregistration and complete source manifest')
    return comment


def _frozen_sources(c):
    actual = {name: _sha(c.read_small(ROOT / name, 128 << 10, private=True)) for name in SOURCE_PINS}
    need(actual == SOURCE_PINS, 'frozen C70/decoder source identity changed')
    return actual


def _replay_module():
    # Production CLI is flat under the fresh root and checked by the launcher.
    # No import of the historical package from its previous worker root.
    module = importlib.import_module('c70_fenced_decoder_fa')
    for m, name in ((module, 'c70_fenced_decoder_fa'), (module.d, 'decode_av'),
                    (module.c58, 'c58_decode_fa'), (module.c64, 'c64_fenced_decode_fa'),
                    (module.plain, 'fa_plain_scratch')):
        need(Path(m.__file__).resolve(strict=True) == ROOT / (name + '.py'), 'loaded source outside private C77 root')
    need(module.ROOT == C70_ROOT and module.PRIOR_SHA == C64_RECEIPT and module.DECODE_SOURCE == SOURCE_PINS['decode_av.py']
         and module.d.CANN_SHA == BAD_CANN and module.d._target.__globals__ is module.d.__dict__
         and module.d._small.__globals__ is module.d.__dict__ and module.measure.__globals__ is module.__dict__,
         'unrecognized historical pin or replay bindings')
    return module


def _check_synthetic(replay, r, prior):
    c64 = replay.c64
    need(r['distinct_reinitialized_scratch'] is True and r['fenced_synthetic_replay_passed'] is True,
         'same-object two-allocation replay incomplete')
    for label, purpose in LABELS.items():
        leg = r[label]
        need(leg['label'] == purpose and leg['passed'] is True and c64._leg_pass(leg['cases'])
             and c64._raw_gate(leg['cases']), 'missing original six-case gates: ' + label)
        for name, row in leg['cases'].items():
            native = row['raw_output_gates']
            need(row['finite'] is native['finite'] is True and row['tolerance_abs'] == native['tolerance_abs'] == replay.MAX_ABS
                 and row['max_abs_error'] <= replay.MAX_ABS and native['max_abs_error'] <= replay.MAX_ABS
                 and row['fence_trace'] == FENCE and row['pre_audit_stream_sync_rc'] == row['late_stream_sync_rc'] == 0
                 and c64._prelaunch_valid(row['raw_prelaunch']) and c64._output_written(row)
                 and row['raw_to_reported_word_differences'] == 0 and row['exact_vs_c64_fenced'] is True
                 and row['operand_sha256'] == prior[name]['operand_sha256']
                 and all(row[k]['sha256'] == prior[name][k]['sha256'] for k in ('raw_o', 'raw_l')),
                 'incomplete physical or unchanged analytic gate: ' + name)
    need(replay.repeat_exact(r['first_synthetic'], r['repeat_synthetic']), 'reinitialized C58 outputs changed')


def rejected_control(replay, raw, artifact, prior):
    need(_sha(raw) == C70_RECEIPT, 'missing exact C70 rejection receipt')
    r = replay.d._json(raw)
    need((r['run_id'], r['parent'], r['schema'], r['phase'], r['error_type'], r['error']) ==
         ('e2e20261210c70', 'e2e20261210c63', 'h3.convrot.c70_fenced_first_decoder_fa/v1',
          'reinitialized_fenced_synthetic_all_six', 'DecodeRefused', 'unexpected source SHA: set_env.sh')
         and all(r[k] is False for k in ('completed', 'model_weights_loaded', 'model_activations_exported',
                                         'new_object_compiled', 'decoder_enrolled', 'model_precision_approved', 'full_clip'))
         and r['fa_kernel_pins'] is None and r['denoiser_forwards'] == 0 and r['wall_budget_s'] == BUDGET
         and 'actual_first_attention' not in r and r['c64_receipt_sha256'] == C64_RECEIPT
         and r['runtime']['device_scope'] == 'Ascend910A/physical0' and r['runtime']['process_math_modes_restored'] is True
         and r['same_object'] == dict(artifact, registered_from_sealed_bytes=True), 'C70 did not stop at the isolated SDK pin failure')
    _check_synthetic(replay, r, prior)
    return dict(receipt_sha256=C70_RECEIPT, phase=r['phase'], error=r['error'],
                synthetic_passes=2, cases_per_pass=len(replay.c58.CASES), model_weights_loaded=False)


def _fresh_cann(c, guards, decoder, auth, comment):
    need(auth() is True, 'fresh C77 lease required for CANN identity check')
    # Cross-check the independently fixed expected value, the live guard and
    # its already-admitted immutable handoff. Never trust a supplied SHA alone.
    need(re.fullmatch('[0-9a-f]{64}', FULL_CANN) is not None and FULL_CANN == BAD_CANN[:-3] + 'c3' + BAD_CANN[-3:]
         and guards.CANN == FULL_CANN and decoder.CANN_ENV == CANN_ENV == c.SDK / 'set_env.sh',
         'wrong CANN guard, exact SDK path, or corrected digest')
    gate = decoder._json(c.read_small(ROOT / 'execution-gate.json', 16 << 10, private=True))
    need((gate['run_id'], gate['scope'], gate['start_comment'], gate['lease']['note'], gate['cann_env_sha256']) ==
         (RUN, 'convrot_ts58_card0_c77', 'https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-' + comment,
          '#30:' + PARENT, FULL_CANN), 'C77 guard handoff has the wrong CANN pin or registration')
    p = CANN_ENV.resolve(strict=True)
    measured = _sha(c.read_small(p, 128 << 10))
    need(measured == FULL_CANN and auth() is True, 'fresh CANN bytes or C77 lease differ from guard')
    return measured


@contextmanager
def _private_pin(c, guards, replay, auth, comment, report):
    d = replay.d
    old_root, old_pin = replay.ROOT, d.CANN_SHA
    need(old_root == C70_ROOT and old_pin == BAD_CANN and len(old_pin) == 62,
         'expected exact truncated historical decoder pin')
    measured = _fresh_cann(c, guards, d, auth, comment)
    proof = report['private_pin_correction'] = dict(before=old_pin, after=measured, guard=guards.CANN,
              observed_env_sha256=measured, historical_source_sha256=SOURCE_PINS['decode_av.py'],
              runtime_files_modified=False, target_gate_replaced=False, restored=False)
    # No source, runtime, guard, search path, or C70 case table is edited here.
    # ROOT only binds the unmodified helper to the new private C77 directory.
    replay.ROOT = ROOT
    d.CANN_SHA = measured
    try:
        yield
        need(replay.ROOT == ROOT and d.CANN_SHA == measured and _fresh_cann(c, guards, d, auth, comment) == measured,
             'C77 private pin or guarded SDK drift during replay')
    finally:
        d.CANN_SHA = old_pin
        replay.ROOT = old_root
        proof['restored'] = d.CANN_SHA == old_pin and replay.ROOT == old_root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostic', action='store_true', required=True)
    parser.parse_args(argv)
    import round43_cases as cases
    import round43_guard as guards
    import run_i8_micro as c
    c.check_private_runtime_root(ROOT, __file__)
    comment = registration(cases)
    need(c.read_small(ROOT / 'launcher-started', 64, private=True) == (RUN + '\n').encode(), 'wrong C77 one-shot marker')
    c.write_new(ROOT / 'attempt.json', json.dumps(dict(run_id=RUN, pid=os.getpid())).encode())
    signal.signal(signal.SIGTERM, c.stop_on_term)
    report = dict(schema='h3.convrot.c77_decoder_source_pin/v1', run_id=RUN, parent=PARENT, issue_comment=comment,
                  completed=False, full_clip=False, model_weights_loaded=False, denoiser_forwards=0,
                  model_activations_exported=False, model_precision_approved=False, decoder_enrolled=False,
                  new_object_compiled=False, fa_kernel_pins=None, wall_budget_s=BUDGET, phase='lease_gate')
    start = time.monotonic_ns()
    try:
        auth = guards.verified(ROOT, 'c77')
        need(auth() is True, 'C77 lease is not live')
        report['phase'] = 'verify_frozen_sources_and_prior_scope'
        need(not os.path.lexists(ROOT / '__pycache__'), 'non-fresh private source cache')
        report['source_sha256'] = _frozen_sources(c)
        replay = _replay_module()
        artifact, prior = replay.prior_control(c.read_generated(C64_ROOT / 'receipt.json', 128 << 10, root=C64_ROOT))
        report['c64_receipt_sha256'] = C64_RECEIPT
        report['c70_differential'] = rejected_control(replay, c.read_generated(C70_ROOT / 'receipt.json', 128 << 10, root=C70_ROOT),
                                                     artifact, prior)
        report['phase'] = 'verify_exact_guard_cann_pin'
        with _private_pin(c, guards, replay, auth, comment, report):
            replay._private_hf(c)
            so = c.RUNTIME / 'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0'
            need(_sha(c.read_small(so, 4 << 20)) == replay.GOMP_SHA, 'runtime OpenMP identity changed')
            omp = ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
            report['phase'] = 'unchanged_c70_native_runtime_scope'
            c.with_checked_runtime(report.setdefault('runtime', {}), c.SDK.resolve(strict=True),
                lambda t, n, p, k, l, lib: replay.measure(t, n, lib, c, auth, report, artifact, prior))
            _check_synthetic(replay, report, prior)
            need(omp is not None and report['runtime']['process_math_modes_restored'] is True
                 and report['phase'] == 'fenced_d64_and_sampled_first_attention_complete'
                 and report['first_decoder_attention_passed'] is True and report['original_attention_entries'] == 1
                 and report['decode_stopped_before_attention_return'] is True
                 and report['original_hook_restored'] is True and report['prefix_restored_to_cpu'] is True,
                 'C77 first-attention audit or original runtime restoration incomplete')
        need(report['private_pin_correction']['restored'] is True and auth() is True
             and (time.monotonic_ns() - start) / 1e9 < BUDGET, 'C77 wall budget, lease, or private pin restoration')
        report['completed'] = True
    except (Exception, SystemExit) as exc:
        report.update(error_type=type(exc).__name__, error=str(exc)[:550])
        c.write_new(ROOT / 'private-error.txt', traceback.format_exc().encode()[-9000:])
    report['attempt_wall_s'] = (time.monotonic_ns() - start) / 1e9
    data = (json.dumps(report, sort_keys=True, allow_nan=False, indent=2) + '\n').encode()
    need(len(data) < 128 << 10, 'oversized C77 receipt')
    c.write_new(ROOT / 'receipt.json', data)
    return int(not report['completed'])


if __name__ == '__main__':
    raise SystemExit(main())
