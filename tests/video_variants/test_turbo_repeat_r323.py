"""Unit checks for hash-only transcript commitment and ordered divergence."""
from __future__ import annotations

import copy
import json
import unittest

from runtime import run_turbo_repeat_r323 as repeat


def log_entry(boundary, ordinal=0, rank=0, prefix=''):
    v={k:{'shape':[2,3],'dtype':'torch.float16','nbytes':12,'sha256':f'{ordinal:064x}'}
       for k in repeat.BOUNDARIES[boundary]}
    return prefix+repeat.MARK+json.dumps({'boundary':boundary,'rank':rank,'variant':repeat.ALIAS,'values':v})


class TurboTraceTest(unittest.TestCase):
    def test_four_boundaries_and_tqdm_suffix(self):
        rows='\n'.join(log_entry(k,prefix='(DiffusionWorker_TP0 pid=238) ')+' [tqdm suffix]' for k in repeat.BOUNDARIES)
        self.assertEqual(set(repeat.boundary_records(rows)),set(repeat.BOUNDARIES))

    def test_duplicate_missing_and_wrong_rank_are_refused(self):
        items=list(repeat.BOUNDARIES)
        for s in ('\n'.join(log_entry(x) for x in items[:-1]),
                  '\n'.join(log_entry(x) for x in items+[items[0]]),
                  '\n'.join(log_entry(x,rank=1) for x in items)):
            with self.assertRaises(ValueError):repeat.boundary_records(s)

    def test_earliest_change_is_not_media_difference(self):
        a=repeat.boundary_records('\n'.join(log_entry(x) for x in repeat.BOUNDARIES)); b=copy.deepcopy(a)
        b['pre_vae']['audio']['sha256']='f'*64
        b['first_dit_logits']['video']['sha256']='d'*64
        result=repeat.differences(a,b)
        self.assertEqual(result['first_changed_boundary'],'first_dit_logits')
        self.assertEqual(result['changed']['initial_noise'],[])
        b['initial_noise']['video']['shape']=[3,2]
        with self.assertRaisesRegex(ValueError,'shape/dtype'):repeat.differences(a,b)


if __name__=='__main__':unittest.main()
