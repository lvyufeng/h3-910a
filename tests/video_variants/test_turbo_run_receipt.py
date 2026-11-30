"""Intentional distinction between selected steps, log bars, and synced ranks."""
from __future__ import annotations

import unittest

from runtime.turbo_run_receipt import report

ALIAS='minimax-h3-turbo-fl2va-4-v10'
JOB='video_gen_'+'0'*32


def logs(*, anonymize_rank=None, observed=4):
    out=[]
    for rank in range(8):
        tag=f'(DiffusionWorker_TP{rank} pid={1000+rank})'
        out.extend((f'{tag} INFO [diffusion_worker.py:316] Worker {rank}: Initialization complete.',
                    f'{tag} INFO [diffusion_worker.py:600] h3_dynamic_adapter_verified rank={rank} model={ALIAS}',
                    f'{tag} INFO [pipeline.py:2780] h3_candidate_schedule variant={ALIAS} task=t2va nfe=4 shifts=6.0/3.0'))
        for n in range(1,observed+1):
            prefix=tag if rank!=anonymize_rank else ''
            out.append(f'{prefix} [H3PERF] dstep_complete {n} total={9+rank/10}s')
    return '\n'.join(out)+f'\n| {observed}/4 [time]'


class TurboRunReceiptTest(unittest.TestCase):
    def test_per_step_requires_all_actual_ranks(self):
        r=report(logs(),ALIAS,submitted={'id':JOB,'model':ALIAS})
        self.assertTrue(r['all_requested_nfe_synchronized'])
        self.assertFalse(r['audio_video_smoke_passed'])
        self.assertEqual(r['rank_max_seconds']['1'],9.7)
        self.assertEqual(r['progress_bar_max_step_not_sync_evidence'],4)

    def test_unlabeled_timer_preserved_but_does_not_become_rank_evidence(self):
        r=report(logs(anonymize_rank=7,observed=1),ALIAS)
        self.assertFalse(r['all_requested_nfe_synchronized'])
        self.assertEqual(r['synchronized_steps_all_ranks'],[])
        self.assertEqual(r['sync_ranks_per_step'],{'1':7})
        self.assertEqual(r['eight_synchronized_records_seconds_max_including_unscoped'],{'1':9.7})

    def test_reject_wrong_receipt_id(self):
        with self.assertRaisesRegex(ValueError, 'another run'):
            report(logs(),ALIAS,submitted={'id':JOB},smoke={'job_id':'video_gen_'+'f'*32,'model':ALIAS})

    def test_duplicate_does_not_count_as_new_rank(self):
        data=logs()+'\n(DiffusionWorker_TP0 pid=1000) [H3PERF] dstep_complete 1 total=10.0s'
        self.assertFalse(report(data,ALIAS)['all_requested_nfe_synchronized'])


if __name__=='__main__':unittest.main()
