"""Offline checks for the eight-lane acceptance scorer. All manifests are synthetic."""
import json
from pathlib import Path
import unittest

if __package__:
    from . import paired_acceptance as gate
else:
    import paired_acceptance as gate

HERE = Path(__file__).resolve().parent


def identity():
    return {'inputs_sha256': 'a' * 64, 'seed': 20261208, 'steps': 50, 'effective_nfe': 49,
            'dit_sha256': 'e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a',
            'precision_config_sha256': 'b' * 64, 'sampler_config_sha256': 'c' * 64,
            'geometry': {'width': 800, 'height': 448, 'frames': 107, 'fps': 24}}


def manifest(side, *, clips=44, latency_s=150.0, window_s=1800.0, qualified=44,
             failures=0, oom=0, quality_fail=0, cache_hits=0, bucket='fl2va-int8-800x448x107-nfe50-warm-l8'):
    devices = ['npu%d' % i for i in range(8)] if side == 'ascend910a' else \
        ['cuda%d' % i for i in range(8)]
    records = []
    for index in range(clips):
        passed = index < qualified and index >= quality_fail
        records.append({
            'id': '%s-%03d' % (side, index),
            'submit_ns': 1_000_000_000_000 + index * 10_000_000_000,
            'complete_ns': 1_000_000_000_000 + index * 10_000_000_000 + int(latency_s * 1e9),
            'qualified': bool(passed),
            'quality_passed': passed,
            'stages': ['encode_text', 'denoise', 'decode_video', 'decode_audio'],
            'denoise_steps': 49,
            'cache_hit': index < cache_hits,
            'failure': None,
        })
    return {'schema': 'h3.convrot.paired_run/v1', 'side': side, 'bucket': bucket,
            'identity': identity(), 'lanes': 8, 'devices': devices,
            'prewarmed': True,
            'concurrency': {'max_in_flight': 8, 'all_lanes_overlap': True},
            'window_s': window_s, 'clips': records,
            'failures': failures, 'oom': oom}


class Passing(unittest.TestCase):
    def test_equal_runs_pass_the_gate(self):
        verdict = gate.score(manifest('ascend910a'), manifest('rtx4090'))
        self.assertTrue(verdict['accepted'], verdict)
        self.assertEqual(verdict['reasons'], [])
        self.assertEqual(verdict['ratios']['qualified_clips_per_hour'], 1.0)
        self.assertEqual(verdict['ratios']['p95_submit_to_complete'], 1.0)
        self.assertEqual(verdict['candidate']['qualified_clips'], 44)
        self.assertEqual(verdict['gate']['min_qualified_clips_per_side'], 40)

    def test_faster_candidate_is_accepted(self):
        verdict = gate.score(manifest('ascend910a', latency_s=120.0),
                             manifest('rtx4090', latency_s=150.0))
        self.assertTrue(verdict['accepted'], verdict)
        self.assertLess(verdict['ratios']['p95_submit_to_complete'], 1.0)


class Rejections(unittest.TestCase):
    def reject(self, candidate_mutator=None, reference_mutator=None, code=None):
        candidate, reference = manifest('ascend910a'), manifest('rtx4090')
        if candidate_mutator:
            candidate_mutator(candidate)
        if reference_mutator:
            reference_mutator(reference)
        with self.assertRaises(gate.GateError) as caught:
            gate.score(candidate, reference)
        if code:
            self.assertEqual(str(caught.exception), code)

    def test_identity_mismatch_is_refused(self):
        def mutate(candidate):
            candidate['identity'] = dict(identity(), seed=20261209)
        self.reject(mutate, code='identity_mismatch')

    def test_bucket_mismatch_is_refused(self):
        self.reject(lambda candidate: candidate.update(bucket='other-load'),
                    code='bucket_mismatch')

    def test_single_card_times_eight_is_refused(self):
        self.reject(lambda candidate: candidate.update(devices=['npu0'] * 8),
                    code='devices_not_eight_distinct')

    def test_same_devices_on_both_sides_is_refused(self):
        self.reject(lambda candidate: candidate.update(devices=['cuda%d' % i for i in range(8)]),
                    code='same_devices_both_sides')

    def test_not_prewarmed_or_not_concurrent_is_refused(self):
        self.reject(lambda candidate: candidate.update(prewarmed=False), code='not_prewarmed')
        self.reject(lambda candidate: candidate['concurrency'].update(max_in_flight=4),
                    code='not_eight_concurrent')

    def test_cache_hit_and_broken_stages_are_refused(self):
        self.reject(lambda candidate: candidate['clips'][0].update(cache_hit=True),
                    code='cache_hit_in_clip')
        self.reject(lambda candidate: candidate['clips'][0].update(
            stages=['encode_text', 'denoise']), code='stages_incomplete')

    def test_step_schedule_must_match_the_declared_nfe(self):
        self.reject(lambda candidate: candidate['clips'][0].update(denoise_steps=50),
                    code='nfe_mismatch')

    def test_fewer_than_forty_qualified_clips_is_refused(self):
        def mutate(candidate):
            for clip in candidate['clips'][-10:]:
                clip.update(qualified=False, quality_passed=False)
            candidate['failures'] = 10
        verdict_candidate = manifest('ascend910a')
        mutate(verdict_candidate)
        verdict = gate.score(verdict_candidate, manifest('rtx4090'))
        self.assertFalse(verdict['accepted'])
        self.assertIn('ascend910a:fewer_than_40_qualified_clips', verdict['reasons'])
        self.assertIn('more_failures_than_reference', verdict['reasons'])

    def test_slower_candidate_or_more_failures_is_refused(self):
        verdict = gate.score(manifest('ascend910a', latency_s=200.0), manifest('rtx4090'))
        self.assertFalse(verdict['accepted'])
        self.assertIn('p95_ratio_above_one', verdict['reasons'])
        verdict = gate.score(manifest('ascend910a', oom=1), manifest('rtx4090'))
        self.assertIn('more_oom_than_reference', verdict['reasons'])

    def test_lower_rate_is_refused(self):
        verdict = gate.score(manifest('ascend910a', clips=41, qualified=41, window_s=1800.0),
                             manifest('rtx4090', clips=44))
        self.assertIn('rate_ratio_below_one', verdict['reasons'])
        self.assertFalse(verdict['accepted'])

    def test_malformed_manifests_raise_gate_errors(self):
        for mutation, code in (
                (lambda m: m.update(schema='other'), 'wrong_schema'),
                (lambda m: m.update(lanes=4), 'lanes_not_eight'),
                (lambda m: m.pop('prewarmed'), 'not_prewarmed'),
                (lambda m: m.update(clips=[]), 'no_clips'),
                (lambda m: m['clips'][0].update(complete_ns=m['clips'][0]['submit_ns']),
                 'complete_before_submit'),
                (lambda m: m['clips'][0].pop('quality_passed'),
                 'clip_missing:ascend910a-000:quality_passed')):
            with self.subTest(code=code):
                candidate = manifest('ascend910a')
                mutation(candidate)
                with self.assertRaises(gate.GateError):
                    gate.score(candidate, manifest('rtx4090'))


class P95(unittest.TestCase):
    def test_nearest_rank_matches_the_definition(self):
        samples = list(range(1, 101))       # 100 samples, 1..100
        self.assertEqual(gate.nearest_rank_p95(samples), 95)
        self.assertEqual(gate.nearest_rank_p95([5]), 5)
        self.assertEqual(gate.nearest_rank_p95([40, 10, 30, 20]), 40)  # ceil(3.8)=4th
        self.assertEqual(gate.nearest_rank_p95([1, 2]), 2)
        with self.assertRaises(gate.GateError):
            gate.nearest_rank_p95([])

    def test_p95_uses_all_clips_not_only_qualified(self):
        candidate = manifest('ascend910a')
        for clip in candidate['clips'][:3]:
            clip.update(qualified=False, quality_passed=False,
                        complete_ns=clip['submit_ns'] + int(400e9))
        verdict = gate.score(candidate, manifest('rtx4090'))
        self.assertEqual(verdict['candidate']['qualified_clips'], 41)
        self.assertAlmostEqual(verdict['candidate']['p95_submit_to_complete_s'], 400.0, places=6)


class Cli(unittest.TestCase):
    def test_cli_returns_zero_only_when_accepted(self):
        import subprocess, sys, tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'c.json').write_text(json.dumps(manifest('ascend910a')))
            (root / 'r.json').write_text(json.dumps(manifest('rtx4090')))
            good = subprocess.run([sys.executable, '-S', '-B', str(Path(gate.__file__)),
                                   str(root / 'c.json'), str(root / 'r.json')],
                                  capture_output=True, text=True, timeout=30)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertTrue(json.loads(good.stdout)['accepted'])
            (root / 'c.json').write_text(json.dumps(manifest('ascend910a', latency_s=300.0)))
            bad = subprocess.run([sys.executable, '-S', '-B', str(Path(gate.__file__)),
                                  str(root / 'c.json'), str(root / 'r.json')],
                                 capture_output=True, text=True, timeout=30)
            self.assertEqual(bad.returncode, 1)
            self.assertFalse(json.loads(bad.stdout)['accepted'])


if __name__ == '__main__':
    unittest.main()