"""Mutation-test the single-lane gate scorer. Offline, no device, no weights.

The paired hard gate rests entirely on one_lane_acceptance.score(). Its 13
existing tests pass, but passing tests say nothing about whether they would
catch a regression in the gate itself. This module injects deliberate defects
into a *copy* of the scorer and asserts that the existing suite notices each
one. A surviving mutant means the gate could be weakened without any test
failing, which is the exact risk that matters before a real paired run.

The real module is never modified. Mutants are loaded from a temporary module
under a different name, and each is exercised against the existing test suite's
own fixtures, which are imported from the real test module.

A mutant that survives is a finding about the gate's test coverage, not
permission to change the gate.
"""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __package__:
    from . import one_lane_acceptance as gate
    from . import test_one_lane_acceptance as fixtures
else:
    import one_lane_acceptance as gate
    import test_one_lane_acceptance as fixtures

SOURCE = (HERE / 'one_lane_acceptance.py').read_text()


def load_mutant(name, old, new, tmpdir):
    """Return a module whose source has `old` replaced by `new`, or None."""
    if SOURCE.count(old) != 1:
        return None
    path = Path(tmpdir) / f'{name}.py'
    path.write_text(SOURCE.replace(old, new))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# (name, old text, new text). Each must appear exactly once in the source.
MUTANTS = (
    ('min_clips_lowered', 'MIN_CLIPS = 40', 'MIN_CLIPS = 10'),
    ('p95_rank_median', "rank=(95*len(rows)+99)//100", "rank=(50*len(rows)+99)//100"),
    ('p95_never_unbounded',
     "p95_ns=(finite[rank-1] if rank<=len(finite) else None)",
     "p95_ns=(finite[min(rank,len(finite))-1] if finite else None)"),
    ('rate_floor_removed', "if rate is None or rate<1: reasons.append('throughput_unmet')",
     "if rate is None: reasons.append('throughput_unmet')"),
    ('tail_ceiling_relaxed', "if tail is None or tail>1: reasons.append('p95_unmet')",
     "if tail is None: reasons.append('p95_unmet')"),
    ('failure_compare_weakened',
     "if c[key]>r[key]: reasons.append('more_'+key)",
     "if c[key]>r[key]+1: reasons.append('more_'+key)"),
    ('quality_regression_ignored',
     "if any(a and b and any(a[k]<b[k] for k in DIMS) for a,b in zip(cq,rq)): reasons.append('paired_quality_regression')",
     "if False: reasons.append('paired_quality_regression')"),
    ('float_projection_allowed',
     "integer(count['cpu_or_float_projection_calls'])==0",
     "integer(count['cpu_or_float_projection_calls'])<=200"),
    ('int8_projection_count_relaxed',
     "integer(count['int8_projection_calls'])==200*a['schedule']['nfe']",
     "integer(count['int8_projection_calls'])==199*a['schedule']['nfe']"),
    ('effective_forward_uncoupled',
     "integer(count['effective_forwards'])==a['schedule']['nfe']",
     "integer(count['effective_forwards'])<=a['schedule']['nfe']"),
    ('dit_pin_dropped',
     "need(p['recipe']['dit_sha256']==DIT and integer(p['requested_steps'])==50,'wrong checkpoint or nominal steps')",
     "need(integer(p['requested_steps'])==50,'wrong checkpoint or nominal steps')"),
    ('loaded_recipe_uncoupled', "need(run['loaded_recipe']==p['recipe'],'loaded recipe mismatch')", "pass"),
    ('independent_host_dropped',
     "need(candidate['scope']['host_id']!=reference['scope']['host_id'],'reference must be independent')",
     "pass"),
    ('device_model_unchecked', "need(s['clock']=='CLOCK_MONOTONIC' and s['device_model']==MODELS[side],'wrong clock or physical model')",
     "need(s['clock']=='CLOCK_MONOTONIC','wrong clock or physical model')"),
    ('isolation_dropped',
     "for k in ('max_in_flight','tp_size','usp_size'): need(integer(s[k])==1,'not isolated serial execution')",
     "pass"),
    ('contention_ignored',
     "for k in ('collectives','other_active_workers','other_compute_processes'): need(integer(s[k])==0,'contention or collectives')",
     "pass"),
    ('dispatch_gap_widened',
     "if index: need(a['submit_ns']-prev<=NS,'closed-loop dispatch gap >1s')",
     "if index: need(a['submit_ns']-prev<=2*NS,'closed-loop dispatch gap >1s')"),
    ('cache_hit_allowed',
     "need(integer(a['post_count'])==1 and integer(a['cache_hits'])==0,'replay or cache hit')",
     "need(integer(a['post_count'])==1,'replay or cache hit')"),
    ('coverage_end_slack',
     "need(integer(s['coverage_start_ns'])<=warm['submit_ns'] and integer(s['coverage_end_ns'])>=end,'incomplete telemetry window')",
     "need(integer(s['coverage_start_ns'])<=warm['submit_ns'],'incomplete telemetry window')"),
    ('rms_floor_dropped',
     "for level in levels: integer(level,-60000,0)",
     "for level in levels: integer(level,-600000,0)"),
    ('decode_errors_allowed',
     "and integer(m['decode_errors'])==0,'unverified bytes/early completion')",
     "and integer(m['decode_errors'])<=1,'unverified bytes/early completion')"),
    ('mux_digest_uncoupled',
     "need(integer(m['muxed_bytes'],1)==m['bytes'] and m['muxed_sha256']==m['bytes_sha256'],",
     "need(integer(m['muxed_bytes'],1)==m['bytes'],"),
    ('av_bucket_unchecked',
     "for k,v in p['media'].items(): need(type(m[k]) is type(v) and m[k]==v,'delivered AV mismatch')",
     "pass"),
    ('schedule_uncoupled',
     "schedule(a['schedule']); need(a['schedule']==p['schedule'],'actual execution schedule mismatch')",
     "schedule(a['schedule'])"),
    ('warmup_not_validated',
     "warm=run['warmup']; _attempt(warm,p['warmup'],p,s,warm=True)",
     "warm=run['warmup']; pass"),
    ('accounting_unchecked',
     "for k,v in counts.items(): need(integer(run['accounting'][k])==v,'counter/window mismatch: '+k)",
     "pass"),
    ('duplicate_trace_allowed',
     "need(a['trace_sha256'] not in traces,'duplicate attempt trace slice'); traces.add(a['trace_sha256'])",
     "traces.add(a['trace_sha256'])"),
    ('min_score_floor_dropped',
     "if integer(q['scores'][k],0,100)<p['min_scores'][k]: passed=False",
     "if integer(q['scores'][k],0,100)<0: passed=False"),
    ('audio_sync_relaxed',
     "need(abs(integer(media['audio_samples'],1)*24-107*32000)<=32000,'incomplete audio target')",
     "need(abs(integer(media['audio_samples'],1)*24-107*32000)<=160000,'incomplete audio target')"),
)


# Defects the existing suite does NOT catch, each with an input that the mutant
# admits. The real gate refuses all of them (asserted below), so these are
# coverage gaps in the suite, not holes in the gate.
KNOWN_UNCOVERED = {
    'effective_forward_uncoupled': 'forwards_below_nfe',
    'dit_pin_dropped': 'wrong_dit',
    'independent_host_dropped': 'shared_host',
    'audio_sync_relaxed': 'audio_samples_146800',
    'dispatch_gap_widened': 'gap_1500ms',
}


class GateScorerIsProtected(unittest.TestCase):
    """Every deliberate defect must be caught by the existing suite."""

    def test_every_other_mutant_is_detected(self):
        """All mutants except the recorded KNOWN_UNCOVERED set must be killed."""
        survivors = []
        with tempfile.TemporaryDirectory() as tmp:
            for name, old, new in MUTANTS:
                if name in KNOWN_UNCOVERED:
                    continue
                mod = load_mutant(name, old, new, tmp)
                if mod is None:
                    survivors.append(f'{name}: anchor not unique in source')
                    continue
                self._run_suite_against(mod, name, survivors)
        self.assertEqual(survivors, [], 'mutants survived the existing suite:\n  ' + '\n  '.join(survivors))

    def _run_suite_against(self, mod, name, survivors):
        """Run the existing suite with the gate module swapped for the mutant."""
        original = fixtures.g
        fixtures.g = mod
        try:
            loader = unittest.TestLoader()
            suite = loader.loadTestsFromTestCase(fixtures.SingleLane)
            result = unittest.TestResult()
            suite.run(result)
            # A mutant is "killed" if any test fails or errors: the suite noticed.
            if not (result.failures or result.errors):
                survivors.append(f'{name}: no existing test failed')
        finally:
            fixtures.g = original

    def test_survivors_are_known_and_the_real_gate_still_refuses_them(self):
        """Recorded defects the existing suite does not catch.

        This is a recorded finding about the suite's coverage, not a request to
        change the gate. Five such defects were found. For each one, the real gate must still refuse the input
        the mutant would have admitted; if that ever stops being true, the gate
        itself has regressed and this test fails.
        """
        for name, exploit in KNOWN_UNCOVERED.items():
            with self.subTest(mutant=name):
                mutant = dict((n, (o, w)) for n, o, w in MUTANTS)[name]
                with tempfile.TemporaryDirectory() as tmp:
                    mod = load_mutant(name, *mutant, tmp)
                    admitted, refused = self._exploit(mod, exploit)
                self.assertTrue(admitted, f'{name}: mutant should have admitted the input')
                # The real gate must refuse exactly the same input.
                real_admitted, real_refused = self._exploit(gate, exploit)
                self.assertFalse(real_admitted, f'{name}: REAL gate admitted {exploit}')
                self.assertIsNotNone(real_refused)

    def _exploit(self, mod, exploit):
        """Return (admitted, refusal_message) for this module on this input."""
        original = fixtures.g
        fixtures.g = mod
        try:
            plan = fixtures.setup()
            if exploit == 'wrong_dit':
                plan['recipe']['dit_sha256'] = fixtures.h('other')
            elif exploit == 'audio_samples_146800':
                plan['media']['audio_samples'] = 146800
            pin = mod.canonical_sha(plan)
            gap = 1500000000 if exploit == 'gap_1500ms' else 0
            cand = fixtures.run(plan, 'ascend910a', gap=gap)
            ref = fixtures.run(plan, 'rtx4090')
            if exploit == 'forwards_below_nfe':
                for a in cand['attempts']:
                    a['denoise_counts']['effective_forwards'] = 40
            elif exploit == 'shared_host':
                cand['scope']['host_id'] = ref['scope']['host_id']
                cand['scope']['boot_id'] = ref['scope']['boot_id']
                cid = ref['scope']['host_id'] + '/' + ref['scope']['boot_id'] + '/' + ref['scope']['clock']
                for a in [cand['warmup'], *cand['attempts']]:
                    a['clock_id'] = cid
            try:
                mod.score(plan, pin, cand, ref)
                return True, None
            except Exception as exc:  # GateError or anything else
                return False, f'{type(exc).__name__}: {exc}'
        finally:
            fixtures.g = original

    def test_mutants_are_real_changes(self):
        """Each anchor must be present exactly once, so no mutant is a no-op."""
        for name, old, _new in MUTANTS:
            self.assertEqual(SOURCE.count(old), 1, f'{name}: anchor count != 1')

    def test_the_real_module_is_untouched(self):
        self.assertEqual((HERE / 'one_lane_acceptance.py').read_text(), SOURCE)
        self.assertEqual(gate.MIN_CLIPS, 40)
        self.assertEqual(gate.DIT, 'e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a')


if __name__ == '__main__':
    unittest.main()
