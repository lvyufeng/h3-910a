"""Check complete, rank-attributed/anonymous Singularity step count guard."""
import unittest

from runtime import audit_singularity_r323 as a


def logs(omit=None):
    out=[f'POST /v1/videos test 200 id={a.EXPECTED_ID}',
         'h3_singularity_native_request alias=minimax-h3-singularity-v2-ref2va partition=ref2va task=ref2va nfe=50 shifts=12/3']
    for rank in range(8):
        out.append(f'(DiffusionWorker_TP{rank} pid={200+rank}) h3_singularity_reflection_format casts=7 scoped=9 original_pad=true')
    for step in range(1,51):
        for rank in range(8):
            if (step,rank)==omit:continue
            prefix=f'(DiffusionWorker_TP{rank} pid={200+rank}) ' if rank!=7 else ''
            out.append(prefix+f'[H3PERF] dstep_complete {step} total={2+rank*.1:.2f}s')
    return '\n'.join(out)


class SingularityEvidenceTest(unittest.TestCase):
    def test_true_step_count_with_anonymous_records(self):
        c=a.log_census(logs(),a.EXPECTED_ID)
        self.assertEqual(c['actual_transformer_evals'],50)
        self.assertEqual(c['anonymous_timing_records'],50)
        self.assertEqual(c['synchronized_step_maxima_s'],[2.7]*50)

    def test_missing_rank_or_second_post_fails(self):
        with self.assertRaisesRegex(ValueError,'50 evaluations'):a.log_census(logs((39,6)),a.EXPECTED_ID)
        with self.assertRaisesRegex(ValueError,'one original'):a.log_census(logs()+'\nPOST /v1/videos',a.EXPECTED_ID)

if __name__=='__main__':unittest.main()
