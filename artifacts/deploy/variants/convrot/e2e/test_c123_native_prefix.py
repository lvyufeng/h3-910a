"""Offline contract checks for the four-step persistent-store worker. No device, no weights."""
import copy
import hashlib
import json
import unittest
from pathlib import Path
from . import c123_native_prefix as m

E = Path(__file__).resolve().parent
OMIT = {'audit_s', 'vector_replay_audit', 'never_propagated_c79', 'poison_o_sha256', 'poison_lse_sha256'}
C121 = 'dab4b857c3ab4b51d42bf10ad5a92441b1c9c2ceb62fcbe7086127bed19ea44b'
G121 = '49dd0a0c13023056621d04796140c4b7f7faf0e66d713b8c7272bccf0cc93cd1'
C121_WORKER = '6864c983241cbaac6384f18d054b6c82fe7fb9758bdd0966a458204e5feef3f2'
PLAN = '2a169e53110b15a96470def6d171d83c5114eea6af44948e37aea78cd7e19d08'
DENSE = m.fused.q100.BACKEND


def raw121():
    return (E / 'ts58_c121_20261210.json').read_bytes()


class FourStep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = m.parent(raw121())

    def test_pins_are_the_actual_original_bytes(self):
        self.assertEqual(hashlib.sha256(raw121()).hexdigest(), C121)
        self.assertEqual(m.PARENT, {'receipt': C121, 'gate': G121})
        self.assertEqual(hashlib.sha256((E / 'c121_request_fused_steps.py').read_bytes()).hexdigest(), C121_WORKER)
        self.assertEqual(m.SRC, C121_WORKER)
        self.assertEqual(hashlib.sha256((E / 'c123-admission.json').read_bytes()).hexdigest(), PLAN)
        self.assertEqual(m.PLAN_HASH, PLAN)
        self.assertEqual(m.reviewed((E / 'c123-admission.json').read_bytes()), m.PLAN)
        self.assertEqual(m.PLAN['c121_original'], m.PARENT)
        self.assertEqual((m.PLAN['steps'], m.PLAN['replay_steps'], m.PLAN['store']), (4, 2, 'one-10-plus-1'))
        s1 = self.h['steps'][1]
        self.assertEqual(tuple(s1['walk'][k]['sha256'] for k in ('video', 'audio')), m.HEAD1)
        self.assertEqual(tuple(x['sha256'] for x in s1['next_targets']), m.NEXT1)

    def test_plan_and_parent_refuse_changed_scope(self):
        raw = (E / 'c123-admission.json').read_bytes()
        for old, new in ((b'"steps":4', b'"steps":3'), (b'"replay_steps":2', b'"replay_steps":4'),
                         (b'one-10-plus-1', b'two-10-plus-1'), (b'"scope":"c123-native-four-step-resident-prefix"',
                                                                b'"scope":"c123-other"')):
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, 'wrong C123 prefix plan'):
                m.reviewed(raw.replace(old, new))
        with self.assertRaisesRegex(ValueError, 'wrong C123 prefix plan'):
            m.reviewed(raw + b' ')
        with self.assertRaisesRegex(ValueError, 'different C121 receipt'):
            m.parent(raw121() + b' ')
        d = json.loads(raw121())
        for mutate in (lambda x: x.update(completed=False), lambda x: x.update(actual_positive_model_returns=1),
                       lambda x: x.update(sampler_updates=1), lambda x: x.update(generation_nfe=2),
                       lambda x: x.update(completed_clips=1), lambda x: x.update(request_sha256='0' * 64),
                       lambda x: x['steps'][1]['walk']['video'].update(sha256='0' * 64),
                       lambda x: x['steps'][1]['next_targets'][0].update(sha256='0' * 64),
                       lambda x: x['steps'][1]['walk'].update(raw_c109_consumed=12)):
            with self.assertRaises(ValueError):
                m.parent(json.dumps(mutate(copy.deepcopy(d))).encode())

    def test_routing_is_exactly_the_reviewed_backend_map(self):
        want = {0: ['sealed-C79'] * 45 + [DENSE] * 5, 1: ['sealed-C79'] * 37 + ['sealed-C109-dual-limb'] * 13,
                2: ['sealed-C109-dual-limb'] * 50, 3: ['sealed-C109-dual-limb'] * 50}
        for step, rows in want.items():
            self.assertEqual([m.route(step, i) for i in range(50)], rows)
        for bad in ((4, 0), (-1, 0), (0, 50), (0, -1), (True, 0), (0, 1.0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                m.route(*bad)

    def test_every_real_c121_row_replays_and_only_vector_reduction_may_differ(self):
        n = 0
        for step in (0, 1):
            for orig in self.h['steps'][step]['walk']['layers']:
                row = {k: copy.deepcopy(v) for k, v in orig.items() if k not in OMIT}
                row.pop('prior_vector_reference_sha256', None)
                m.replay(row, orig)
                self.assertEqual(row['prior_vector_reference_sha256'], orig['vector_reference_sha256'])
                n += 1
                for key in ('output_sha256', 'all_rows_sha256', 'sample_sha256', 'reference_sha256', 'tree', 'domain'):
                    if key not in orig:
                        continue
                    bad = copy.deepcopy(row)
                    bad[key] = '9' * 64 if isinstance(orig[key], str) else copy.deepcopy(orig[key])
                    if key == 'tree':
                        bad[key]['passed'] = False
                    elif key == 'domain':
                        bad[key]['cube_upper'] = 1.0
                    with self.subTest(step=step, index=orig['index'], key=key), self.assertRaisesRegex(ValueError, 'replay'):
                        m.replay(bad, orig)
                vec = copy.deepcopy(row)
                # A different but well-formed digest and a different passing metric
                # value must be accepted: only the unordered vector reduction may vary.
                vec['vector_reference_sha256'] = 'ab' * 32
                vec['vector']['max_abs'] = orig['vector']['max_abs'] + 1e-6
                m.replay(vec, orig)
                self.assertEqual(vec['prior_vector_reference_sha256'], orig['vector_reference_sha256'])
                stale = copy.deepcopy(row)
                stale['vector']['passed'] = False
                with self.subTest(step=step, index=orig['index'], key='vector_passed'), self.assertRaisesRegex(ValueError, 'unqualified replay oracle'):
                    m.replay(stale, orig)
        self.assertEqual(n, 100)

    def test_transient_traffic_charge_is_exact(self):
        f0 = [1] * 10 + [0] * 40
        f1 = [1] * 10 + [1] * 40
        self.assertEqual(m.stream_charge(100, 100 + m.H2D, f0, f1, 2600), m.H2D)
        self.assertEqual(m.H2D, 40 * 387359232)
        for args in ((100, 100 + m.H2D - 1, f0, f1, 2600), (100, 100 + m.H2D, [1] * 50, f1, 2600),
                     (100, 100 + m.H2D, f0, [1] * 10 + [2] * 40, 2600), (100, 100 + m.H2D, f0, f1, 2599)):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, 'per-walk transient'):
                m.stream_charge(*args)

    def test_largest_walk_record_stays_inside_the_fixed_receipt_bound(self):
        rows = self.h['steps'][1]['walk']['layers']
        novel = [{k: copy.deepcopy(v) for k, v in rows[37 + (i % 13)].items() if k not in OMIT} for i in range(50)]
        for i, row in enumerate(novel):
            row.update(index=i, poison_o_sha256='b' * 64, poison_lse_sha256='c' * 64)
        # The real walk now records a measured per-layer audit time for every one of
        # the 50 layers; keep that field in the bound check.
        self.assertEqual(len([r for r in rows if 'audit_s' in r]), 50)
        for i, row in enumerate(novel):
            row['audit_s'] = 5.7
        detail = dict(first_input_live_sha256='d' * 64, layers=novel, input_and_scratch_s=1.0,
                      backbone_including_oracles_s=2.0, heads_s=3.0, video=rows[0].get('video', {'sha256': 'e' * 64}),
                      audio={'sha256': 'f' * 64}, final_live_sha256='0' * 64, int8_launches=2600, h2d_bytes=m.H2D,
                      layout_read_pack_s=0.0, h2d_submit_sync_s=1.0, peak_reserved=m.ref.LIMIT, wall_audited_s=4.0)
        size = len(json.dumps(detail, allow_nan=False, sort_keys=True, separators=(',', ':')).encode())
        self.assertGreater(size, 60000)
        self.assertLess(size, 262144)
        self.assertEqual(m.STEPS, 4)

    def test_budget_constants_never_sit_below_the_c121_receipt_derivation(self):
        r = json.loads(raw121())
        s0, s1 = r['steps'][0], r['steps'][1]
        w1 = s1['walk']
        rows = w1['layers']
        setup = w1['setup_including_embed_s']
        c79 = [z['audit_s'] for z in rows if z['backend'] == 'sealed-C79']
        c109 = [z['audit_s'] for z in rows if z['backend'] == 'sealed-C109-dual-limb']
        self.assertEqual((len(c79), len(c109)), (37, 13))
        heads = w1['full_audited_s'] - setup - sum(c79) - sum(c109)
        overhead = (r['wall_s'] - r['producer_s'] - s0['audited_evaluation_s'] - s1['audited_evaluation_s']
                    - s0['audited_update_repack_s'] - s1['audited_update_repack_s'])
        # Every fixed term is C121's own measurement on this request, rounded up.
        self.assertGreaterEqual(m.PRODUCER, r['producer_s'])
        self.assertGreaterEqual(m.STORE, setup)
        self.assertGreaterEqual(m.OVERHEAD, overhead)
        self.assertGreaterEqual(m.UPDATE_S * m.STEPS,
                                s0['audited_update_repack_s'] + s1['audited_update_repack_s'])
        self.assertGreater(m.EXIT_S, 0)
        self.assertGreaterEqual(m.C79_RATE, sum(c79) / len(c79))
        self.assertGreaterEqual(m.C109_RATE, sum(c109) / len(c109))
        self.assertGreaterEqual(m.HEADS_S, heads)
        # Each walk projection is the measured leg minus its own store setup plus a
        # warm embed; the novel walks are 50 x the measured C109 rate plus heads.
        self.assertGreaterEqual(m.WALK[0], s0['audited_evaluation_s'] - setup + m.WARM_INPUT_S)
        self.assertGreaterEqual(m.WALK[1], w1['full_audited_s'] - setup + m.WARM_INPUT_S)
        for novel in m.WALK[2:]:
            self.assertGreaterEqual(novel, 50 * sum(c109) / len(c109) + heads + m.WARM_INPUT_S)
        self.assertEqual(m.FIXED, m.OVERHEAD + m.PRODUCER + m.STORE + m.EXIT_S + m.UPDATE_S * m.STEPS)
        self.assertEqual(m.ENTRY, m.FIXED + m.SAFETY * sum(m.WALK))
        self.assertGreater(m.SAFETY, 1.0)
        # The admission projection must still fit the named 2100 s lease budget.
        self.assertLess(m.ENTRY, m.LIMIT)
        self.assertEqual((m.LIMIT, m.MARGIN), (2100, 2240))

    def test_admission_gate_uses_safety_on_the_walk_projection_only(self):
        import time
        self.assertEqual(m.fits(time.monotonic() + 100, 40, 50), 40 + 1.10 * 50 < 100)
        self.assertTrue(m.fits(time.monotonic() + 10_000, m.FIXED, sum(m.WALK)))
        self.assertFalse(m.fits(time.monotonic() + 1, m.FIXED, sum(m.WALK)))
        # A projection that only just fits without the safety factor must refuse.
        self.assertFalse(m.fits(time.monotonic() + m.FIXED + sum(m.WALK) + 1, m.FIXED, sum(m.WALK)))
        with self.assertRaisesRegex(ValueError, 'empty rate sample'):
            m.median([])

    def test_reprojection_only_ever_grows_a_reservation(self):
        import time
        now = time.monotonic()
        base = list(m.WALK)
        for step in range(m.STEPS):
            self.assertEqual(m.counts(step), {k: sum(m.route(step, j) == k for j in range(50))
                                              for k in ('sealed-C79', 'sealed-C109-dual-limb', DENSE)})
        # Nothing may be projected from a walk that has not been measured yet.
        for bad in (0, -1, m.STEPS, 1.0, True):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'measured walk'):
                m.reproject(list(base), bad, dict(layers=[], input_and_scratch_s=0.0, heads_s=0.0,
                                                  wall_audited_s=0.0))
        # Fast measured layers may never shrink a reservation.
        fast = dict(layers=[dict(backend='sealed-C79', audit_s=0.1) for _ in range(45)]
                    + [dict(backend=DENSE, audit_s=0.1) for _ in range(5)],
                    input_and_scratch_s=0.1, heads_s=0.1, wall_audited_s=1.0)
        self.assertEqual(m.reproject(list(base), 1, fast), base)
        # Walk 0's measured rate re-projects walk 1's mixed route.
        mixed = m.reproject(list(base), 1, dict(
            layers=[dict(backend='sealed-C79', audit_s=6.0) for _ in range(45)]
            + [dict(backend=DENSE, audit_s=6.0) for _ in range(5)],
            input_and_scratch_s=2.0, heads_s=1.0, wall_audited_s=400.0))
        self.assertGreater(mixed[1], base[1])
        self.assertGreaterEqual(mixed[1], 37 * 6.0 + 13 * m.C109_RATE + 3.0)
        # The novel walks are re-projected with the measured tail, which here is
        # larger than the assumed warm input + heads: growth only, never shrink.
        for j in (2, 3):
            self.assertGreaterEqual(mixed[j], base[j])
            self.assertGreaterEqual(mixed[j], 50 * m.C109_RATE + 3.0)
        # A slow measured novel walk with an identical remaining route forces the
        # measured wall into the reservation and can only grow it.
        slow = dict(layers=[dict(backend='sealed-C109-dual-limb', audit_s=9.0) for _ in range(50)],
                    input_and_scratch_s=2.0, heads_s=1.0, wall_audited_s=500.0)
        grown = m.reproject(list(base), 3, slow)
        self.assertEqual(grown[:3], base[:3])
        self.assertGreaterEqual(grown[3], 500.0)
        self.assertGreaterEqual(grown[3], base[3])
        # A re-projected reservation that no longer fits must be refused by the gate.
        self.assertFalse(m.fits(now + 10, m.EXIT_S + m.UPDATE_S, sum(grown[3:])))
        self.assertFalse(m.fits(now + 10, m.EXIT_S, sum(base[3:])))
        self.assertTrue(m.fits(now + 10_000, m.EXIT_S, sum(base[3:])))

    def test_walk_records_a_measured_per_layer_audit_time(self):
        import inspect
        body = inspect.getsource(m.walk)
        self.assertIn("z['audit_s']=time.monotonic()-layer_begin", body)
        # The reservation re-projection depends on that field being per layer.
        for step in (0, 1):
            for row in self.h['steps'][step]['walk']['layers']:
                self.assertIsInstance(row['audit_s'] if 'audit_s' in row else 0.0, float)

    def test_request_scoped_helpers_rebind_only_private_labels(self):
        for fn in (m.w.originals, m.w.condition, m.old.load):
            g = m.scope(fn)
            self.assertIs(g.__code__, fn.__code__)
            self.assertEqual((g.__globals__['ROOT'], g.__globals__['RUN']), (m.ROOT, m.RUN))
            self.assertNotEqual(fn.__globals__['ROOT'], m.ROOT)
        with self.assertRaisesRegex(ValueError, 'not a request-scoped helper'):
            m.scope(m.w.evaluate)


if __name__ == '__main__':
    unittest.main()
