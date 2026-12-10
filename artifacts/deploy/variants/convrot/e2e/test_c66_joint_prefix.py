"""CPU-only C66 regressions. Use real archived control receipts, never a mock pass."""
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from . import c66_joint_prefix as job

HERE = Path(__file__).parent


def original(key):
    return (HERE / ('ts58_' + key + '_20261210.json')).read_bytes()


class JointPrefixTests(unittest.TestCase):
    def test_original_c67_return_and_exact_handoff_words(self):
        accepted = job.sealed(original('c67'), job.C67)
        self.assertTrue(accepted['completed'])
        job.check_encoder(accepted)
        job.check_refiner(accepted['refiner'], accepted['actual_hidden'])
        self.assertEqual(tuple(accepted[k + '_milestone_sha256'] for k in ('hidden','refined')), job.C67_MILESTONES)
        self.assertEqual((accepted['actual_hidden']['words_sha256'], accepted['refiner']['stations']['refined']['bf16_words_sha256']), job.C67_WORDS)
        # Compare actual C67 presentation with both VAE input files and C55 packing.
        c50=job.sealed(original('c50'), job.SHAS['c50']); c55=job.sealed(original('c55'), job.SHAS['c55'])
        self.assertEqual({f['key']:f['input_sha256'] for f in c50['frames']}, accepted['presentation']['input_files_sha256'])
        self.assertEqual(accepted['presentation'],{k:c55['tokenizer'][k] for k in accepted['presentation']})
        self.assertEqual(c50['pre_noise_pair_sha256'], job.PAIR)
        with self.assertRaisesRegex(ValueError,'refiner path'):
            # Actual C54 weights, synthetic activations, not a C67 refiner.
            rr=json.loads(original('c54'))['refiner']; job.check_refiner({**rr,'input_rows_sha256':''}, accepted['actual_hidden'])

    def test_actual_c65_fails_with_actual_c67_before_execution(self):
        raw={k:original(k) for k in (*job.SHAS,'c65','c67')}
        self.assertEqual(job.sha(raw['c65']),job.C65_REJECT)
        a=json.loads(raw['c65']);self.assertTrue(a['C55_self_hash_match']); self.assertFalse(a['oracle_passed']); z=a['cases']['block0_real_projection_fixture']['published_clean']
        self.assertEqual((z['violations'],z['real_row_rrmse_violations'],z['words']),(647,5,1536))
        self.assertEqual(a['retained_FA']['o'],job.REJECTED_PRIMARY)
        # Present both genuine original digests as if externally authorized. Must
        # refuse C65 *before* even looking at the two C67 milestone byte strings.
        admission={'c67_receipt_sha256':job.C67,'c65_receipt_sha256':job.C65_REJECT}
        with self.assertRaisesRegex(ValueError,'C65 actual numerical oracle not admitted'):
            job.controls(raw,admission,None,None)
        for k in ('c50','c51','c55','c62','c65','c67'):
            with self.subTest(key=k),self.assertRaisesRegex(ValueError,'unaccepted original'):
                job.controls({**raw,k:raw[k]+b' '},admission,None,None)
        # Explicit direct-call defense: no allocation, encoder call or NFE from
        # this held worker through either the launcher or the in-process entry.
        dev=Mock();lt=Mock();r={}
        with self.assertRaisesRegex(ValueError,'HOLD: original C65'):
            job.before_launch(None)
        with self.assertRaisesRegex(ValueError,'HOLD: original C65'):
            job.measure(dev,None,None,lt,r,{},0)
        self.assertEqual(r,{});self.assertEqual(dev.mock_calls,[]);lt.assert_not_called()

    def test_c62_cannot_serve_as_c67(self):
        q=job.sealed(original('c62'),job.SHAS['c62']);self.assertFalse(q['completed']);self.assertFalse(q['hidden_states_available']);self.assertEqual(q['wide_attention']['text_done'],0)
        with self.assertRaisesRegex(ValueError,'not the reviewed C67'):
            job.controls({}, {'c65_receipt_sha256':job.C65_REJECT,'c67_receipt_sha256':job.SHAS['c62']},None,None)
        with self.assertRaisesRegex(ValueError,'approved C65 and C67'):
            job.controls({}, {},None,None)

    def test_caps_do_not_extend_lease(self):
        self.assertEqual((job.LIMIT,job.MARGIN),(1500,1640));self.assertEqual(job.CAPS['device_limit_bytes'],16<<30);self.assertEqual(job.ref.LIMIT,20<<30)
        for live,deadline in ((False,1e100),(True,0.0)):
            with self.subTest(live=live),self.assertRaisesRegex(ValueError,'phase/lease budget'):
                job.elapsed_guard(deadline,lambda:live,330)
        self.assertEqual({m:v[1] for m,v in job.FA.items()},{736:734,1024:1001,12992:12990})

if __name__=='__main__':unittest.main()
