"""Offline tests for the C135 receipt validator using the real C123/C124 originals.

The synthetic C135 gate/receipt/walks do not claim a device run; they exercise the validator's
refined-report re-derivation, replay, routing, native-update chain and tamper rejections.
"""
from copy import deepcopy
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import unittest

if __package__:
    from . import c135_receipt as v, c135_worker as w, c135_cases as case
    from . import c134_refined_certificate as cert, c135_launch_plan as plan, round43_cases as registry
    from . import c134_cases as old_case, c134_worker as old_worker
else:
    import c135_receipt as v
    import c135_worker as w
    import c135_cases as case
    import c134_refined_certificate as cert
    import c135_launch_plan as plan
    import round43_cases as registry
    import c134_cases as old_case
    import c134_worker as old_worker

HERE = Path(__file__).resolve().parent


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def wire(x):
    return (json.dumps(x, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


def refined_report():
    r = json.loads((HERE / 'ts58_c124_20261210.json').read_bytes())
    d = r['diagnostic']
    rows = [dict(head=h['head'], qmax=h['qmax'], kmax=h['kmax'],
                 channel_units2=h['channel_units2'], proof=h['proof']) for h in d['heads']]
    return cert.build_report(rows, d['original'])


def fp32(shape, ch):
    return dict(dtype='FP32', finite=True, sha256=ch * 64, shape=list(shape))


def fixture():
    c123_walks = [json.loads((HERE / f'walk-{i}.json').read_bytes()) for i in range(3)]
    c123 = json.loads((HERE / 'ts58_c123_20261210.json').read_bytes())
    report = refined_report()
    # Step 2: C123's 49 replayed layers plus the now-complete layer 49.
    row49 = dict(index=49, input_sha256=v.ENTRY, backend='sealed-C109-dual-limb', domain=deepcopy(report),
                 score_abs_bound=report['cube_upper'],
                 tree=dict(words=3328, passed=True, max_abs=1e-3, max_row_rrmse=1e-4, violations=0),
                 vector=dict(words=3328, passed=True, max_abs=1e-3, max_row_rrmse=1e-4, violations=0),
                 sample_sha256='1' * 64, reference_sha256='2' * 64, vector_reference_sha256='3' * 64,
                 lse=dict(all_finite=True, violations=0, max_abs=1e-6),
                 all_o_sha256='4' * 64, all_lse_sha256='5' * 64, poison_o_sha256='4' * 64,
                 poison_lse_sha256='5' * 64, successful_int8_launches=52,
                 tiles=dict.fromkeys(v.OPS, 13), all_rows_sha256='6' * 64, output_sha256='7' * 64,
                 audit_s=5.7)
    walk2 = dict(first_input_live_sha256=c123_walks[2]['first_input_live_sha256'],
                 layers=[deepcopy(z) for z in c123_walks[2]['layers'][:49]] + [row49],
                 input_and_scratch_s=1.9, backbone_including_oracles_s=270.0, heads_s=0.6,
                 video=fp32((11200, 96), 'a'), audio=fp32((356, 32), 'b'),
                 final_live_sha256='8' * 64, int8_launches=2600, h2d_bytes=v.H2D,
                 layout_read_pack_s=0.1, h2d_submit_sync_s=2.0, peak_reserved=9 << 30,
                 wall_audited_s=275.0)
    # Step 3: a novel all-C109 walk with a coarse global domain per layer.
    coarse = deepcopy(c123_walks[0]['layers'][0]['domain'])
    assert coarse['method'] == 'global' and coarse['certified'] is True
    layers3 = []
    for j in range(50):
        layers3.append(dict(
            index=j, input_sha256='%064x' % (1000 + j), backend='sealed-C109-dual-limb',
            domain=deepcopy(coarse), score_abs_bound=coarse['cube_upper'],
            tree=dict(words=3328, passed=True, max_abs=1e-3, max_row_rrmse=1e-4, violations=0),
            vector=dict(words=3328, passed=True, max_abs=1e-3, max_row_rrmse=1e-4, violations=0),
            sample_sha256='%064x' % (2000 + j), reference_sha256='%064x' % (3000 + j),
            vector_reference_sha256='%064x' % (4000 + j),
            lse=dict(all_finite=True, violations=0, max_abs=1e-6),
            all_o_sha256='%064x' % (5000 + j), all_lse_sha256='%064x' % (6000 + j),
            poison_o_sha256='%064x' % (5000 + j), poison_lse_sha256='%064x' % (6000 + j),
            successful_int8_launches=52, tiles=dict.fromkeys(v.OPS, 13),
            all_rows_sha256='%064x' % (7000 + j), output_sha256='%064x' % (1001 + j),
            audit_s=5.5))
    walk3 = dict(first_input_live_sha256='9' * 64, layers=layers3,
                 input_and_scratch_s=1.9, backbone_including_oracles_s=275.0, heads_s=0.6,
                 video=fp32((11200, 96), 'c'), audio=fp32((356, 32), 'd'),
                 final_live_sha256='e' * 64, int8_launches=2600, h2d_bytes=v.H2D,
                 layout_read_pack_s=0.1, h2d_submit_sync_s=2.0, peak_reserved=9 << 30,
                 wall_audited_s=280.0)
    walk_raws = [wire(c123_walks[0]), wire(c123_walks[1]), wire(walk2), wire(walk3)]
    details = [c123_walks[0], c123_walks[1], walk2, walk3]
    poison = [0, 0, 50, 50]
    counts = [{'sealed-C79': 45, 'sealed-C109-dual-limb': 0, v.BACKEND: 5},
              {'sealed-C79': 37, 'sealed-C109-dual-limb': 13, v.BACKEND: 0},
              {'sealed-C79': 0, 'sealed-C109-dual-limb': 50, v.BACKEND: 0},
              {'sealed-C79': 0, 'sealed-C109-dual-limb': 50, v.BACKEND: 0}]
    upd = dict(video=dict(changed=100, delta=0.001, max_abs=4.7e-7, max_normalized=0.05, words=1075200),
               audio=dict(changed=100, delta=0.006, max_abs=2.3e-7, max_normalized=0.02, words=11392))
    clocks = [c123['steps'][0]['model_clocks_f32le'],
              c123['steps'][1]['model_clocks_f32le'],
              c123['steps'][1]['next_native_clocks_f32le'],
              'aa' * 12]
    next_clocks = [c123['steps'][0]['next_native_clocks_f32le'],
                   c123['steps'][1]['next_native_clocks_f32le'],
                   clocks[3], 'bb' * 12]
    steps = []
    for i in range(4):
        summary = {**{k: val for k, val in details[i].items() if k != 'layers'},
                   'consumed_attention': counts[i], 'poison_launches': poison[i]}
        row = dict(index=i, model_clocks_f32le=clocks[i], native_update=deepcopy(upd),
                   next_step_index=i + 1, next_native_clocks_f32le=next_clocks[i],
                   next_targets=[fp32((11200, 96), 'f'), fp32((356, 32), '0')],
                   walk=summary, walk_file=f'walk-{i}.json', walk_sha256=sha(walk_raws[i]),
                   audited_update_repack_s=0.1)
        if i < 2:
            row = deepcopy(c123['steps'][i])
            row['walk_sha256'] = sha(walk_raws[i])
            row['walk'] = summary
        steps.append(row)
    step_raws = [wire(row) for row in steps]
    # Gate: exact current plan sources and a valid 40-minute window.
    sources, _, _ = plan.prepare(registry, HERE)
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    start = now - dt.timedelta(seconds=60)
    end = start + dt.timedelta(minutes=40)
    gate = dict(project_in_progress_verified=True,
                lease=dict(host='ts-58', pool='dormant', claimed_at=start.isoformat(),
                           expires_at=end.isoformat(), note='#30:' + case.RUN),
                scope=case.SCOPE, run_id=case.RUN,
                start_comment='https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-' + case.comment(),
                sources=sources,
                clock=dict(controller_verified_at=now.isoformat(),
                           target_boot_id='12345678-1234-1234-1234-1234567890ab',
                           target_boottime_ns=10**12),
                cann_env_sha256='bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12',
                bridge_sha256='bd50d7005bf48e9a9a853c01750eaea4eefbb3e0f69abb2e7153aa7139e8b043')
    gate_raw = json.dumps(gate).encode()
    refined_sites = [dict(step=2, layer=49, method='refined_partition', worst_head=9,
                          cube_upper=report['cube_upper'], unresolved=[])]
    receipt = dict(run_id=case.RUN, request_sha256=v.REQUEST, model_hash=v.MODEL,
                   admission_sha256=w.ADMISSION_SHA,
                   c121_original=deepcopy(w.PLAN['c121_original']),
                   c123_original=deepcopy(w.PLAN['c123_original']),
                   c124_original=deepcopy(w.PLAN['c124_original']),
                   c134_gate_negative={k: w.PLAN['c134_gate_negative'][k] for k in ('gate', 'receipt')},
                   steps=steps, actual_positive_model_returns=4, sampler_updates=4,
                   completed_clips=0, full_clip=False, production_admitted=False, cuda_compared=False,
                   generation_nfe=None, completed=True,
                   phase='verified_four_step_refined_domain_continuation', disposition='REVIEW_ONLY',
                   runtime=dict(process_math_modes_restored=True),
                   execution_gate_sha256=sha(gate_raw),
                   budget=dict(limit_s=2100, safety=1.1, walk_projection_s=[300.0, 200.0, 290.0, 290.0]),
                   producer_s=600.0, store_setup_s=30.0, store_exit_s=5.0, wall_s=1800.0,
                   store_closed=True, store_open_count=1, head_load_count=1,
                   sealed_attention_handles=2, integer_registrations=4,
                   final_fills=[1] * 10 + [4] * 40, total_step_h2d_bytes=4 * v.H2D,
                   total_int8_launches=10400, refined_sites=refined_sites)
    receipt_raw = wire(receipt)
    return dict(gate=gate_raw, receipt=receipt_raw, walks=walk_raws, steps=step_raws,
                receipt_obj=receipt, walk_objs=details, step_objs=steps)


class ReceiptValidator(unittest.TestCase):
    def test_synthetic_complete_receipt_validates(self):
        f = fixture()
        summary = v.validate(f['gate'], f['receipt'], f['walks'], f['steps'],
                             gate_pin=sha(f['gate']), receipt_pin=sha(f['receipt']),
                             walk_pins=[sha(x) for x in f['walks']])
        self.assertEqual(summary['run_id'], case.RUN)
        self.assertEqual(summary['largest_upper'], 15094.176521302916)
        self.assertEqual([(z['step'], z['layer']) for z in summary['refined_sites']], [(2, 49)])

    def test_tampered_refined_proof_is_rejected(self):
        f = fixture()
        r = deepcopy(f['receipt_obj'])
        r['steps'][2]['walk'] = deepcopy(r['steps'][2]['walk'])
        # replace walks[2] layer 49 upper with an understated value, regenerate raw files
        w2 = deepcopy(f['walk_objs'][2])
        w2['layers'][49]['domain']['cube_upper'] = 100.0
        walks = [f['walks'][0], f['walks'][1], wire(w2), f['walks'][3]]
        steps = list(f['steps'])
        r['steps'][2]['walk_sha256'] = sha(walks[2])
        r['steps'][2]['walk']['wall_audited_s'] = w2['wall_audited_s']
        r2 = deepcopy(f['receipt_obj'])
        r2['steps'][2] = deepcopy(r['steps'][2])
        # digest-bound files mean the receipt itself must also change; expect schema/formula rejection
        r2['steps'][2]['walk_sha256'] = sha(walks[2])
        steps[2] = wire(r2['steps'][2])
        with self.assertRaises(ValueError):
            v.validate(f['gate'], wire(r2), walks, steps)

    def test_wrong_walk_pin_gate_or_poison_is_rejected(self):
        f = fixture()
        with self.assertRaisesRegex(ValueError, 'walk pin mismatch'):
            v.validate(f['gate'], f['receipt'], f['walks'], f['steps'],
                       walk_pins=[sha(x) for x in f['walks'][:3]] + ['0' * 64])
        with self.assertRaisesRegex(ValueError, 'gate pin mismatch'):
            v.validate(f['gate'], f['receipt'], f['walks'], gate_pin='0' * 64)
        w3 = deepcopy(f['walk_objs'][3])
        w3['layers'][10]['poison_lse_sha256'] = '0' * 64
        walks = [f['walks'][0], f['walks'][1], f['walks'][2], wire(w3)]
        r = deepcopy(f['receipt_obj'])
        r['steps'][3]['walk_sha256'] = sha(walks[3])
        r['steps'][3]['walk'] = {**{k: val for k, val in w3.items() if k != 'layers'},
                                 'consumed_attention': r['steps'][3]['walk']['consumed_attention'],
                                 'poison_launches': 50}
        steps = list(f['steps'])
        steps[3] = wire(r['steps'][3])
        with self.assertRaisesRegex(ValueError, 'poison changed'):
            v.validate(f['gate'], wire(r), walks, steps)

    def test_missing_refined_site_and_bad_native_update_are_rejected(self):
        f = fixture()
        r = deepcopy(f['receipt_obj'])
        r['refined_sites'] = []
        with self.assertRaisesRegex(ValueError, 'refined site manifest'):
            v.validate(f['gate'], wire(r), f['walks'])
        r = deepcopy(f['receipt_obj'])
        r['steps'][3]['native_update']['video']['words'] = 123
        with self.assertRaisesRegex(ValueError, 'native update numeric'):
            v.validate(f['gate'], wire(r), f['walks'])
        r = deepcopy(f['receipt_obj'])
        r['completed_clips'] = 1
        with self.assertRaisesRegex(ValueError, 'receipt scope'):
            v.validate(f['gate'], wire(r), f['walks'])

    def test_c134_negative_is_what_blocked_the_previous_attempt(self):
        gate = json.loads((HERE / 'c134_readback_20261216/execution-gate.json').read_bytes())
        receipt = json.loads((HERE / 'c134_readback_20261216/receipt.json').read_bytes())
        self.assertEqual(gate['run_id'], 'e2e20261210c134')
        self.assertEqual(receipt['error'], 'wrong C134 manifest')
        # C134's old worker derived 94 "inherited" files from its 4 self-pins.
        self.assertEqual(len(old_case.manifest()), 98)
        self.assertEqual(len(set(old_case.manifest()) - set(old_worker.NEW_PINS)), 94)
        self.assertEqual(len(set(case.manifest()) - set(case.NEW_FILES)), 93)


if __name__ == '__main__':
    unittest.main()
