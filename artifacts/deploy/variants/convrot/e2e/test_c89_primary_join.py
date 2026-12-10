"""Offline C89 admission regressions. Never synthesize a positive C85 receipt."""
from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from . import c89_primary_join as runner, round43_cases as deployed

HERE=Path(__file__).parent

def archived(k):return (HERE/f'ts58_{k}_20261210.json').read_bytes()

def declaration(comment='9000000001',parent=runner.RUN,extras=()):
    # A test registration *descriptor*, never dispatch a task or use as approval.
    names=set(deployed.files('c79'))|set(deployed.files('c85'))|runner.SUFFIX
    return SimpleNamespace(CASES={'c89':('c89_primary_join',900,1040)},parent=lambda k:parent,comment=lambda k:comment,
                           files=lambda k:(tuple(names)+tuple(extras)) if k=='c89' else deployed.files(k))


class PrimaryJoin(unittest.TestCase):
    def test_real_c79_uses_original_artifact_and_real_c82_is_rejected(self):
        r=runner.core.original(archived('c79'),runner.APPROVED_PRIMARY['c79_receipt'])
        got=runner.core.check_c79(r,runner.APPROVED_PRIMARY)
        self.assertEqual(got,r['cases']['block0_real_projection_fixture']['candidate']['clean']['raw_live_o_sha256'])
        self.assertFalse(r['cases']['block0_real_projection_fixture']['control']['clean']['sample']['passed'])
        prior=archived('c82'); rows=runner.short.prior(prior)
        self.assertEqual(len(rows),32);self.assertEqual(runner.short.prefix_digest(rows),runner.short.PREFIX)
        # The complete *real* rejected run and its real pin cannot serve as C85.
        with self.assertRaisesRegex(ValueError,'C85 not qualified'):
            runner.short.for_successor(prior,runner.short.PRIOR)
        with self.assertRaisesRegex(ValueError,'cannot replace C85'):
            a={**runner.APPROVED_PRIMARY,'c85_receipt':runner.short.PRIOR,'c85_gate':runner.core.h(b'test-only-gate')};b=runner.encode(a);runner.review_admission(b,runner.core.h(b))

    def test_manifest_must_have_six_distinct_reviewed_fields_and_be_source_bound(self):
        # Local values stand only for shape checking; never use them to validate a
        # positive receipt, open a file, authorize a session or construct a launch.
        pins={**runner.APPROVED_PRIMARY,'c85_receipt':runner.core.h(b'test-negative-receipt'),'c85_gate':runner.core.h(b'test-negative-gate')}
        b=runner.encode(pins);digest=runner.core.h(b);self.assertEqual(runner.review_admission(b,digest),pins)
        for changed in [b+' '.encode(),runner.encode({**pins,'c79_gate':'0'*64})]:
            with self.assertRaisesRegex(ValueError,'not bound'):runner.review_admission(changed,digest)
        for a in [dict((k,v) for k,v in pins.items() if k!=name) for name in pins]+[{**pins,'c82_receipt':runner.short.PRIOR},{**pins,'c85_gate':pins['c85_receipt']},{**pins,'c85_gate':'0'*64}]:
            b=runner.encode(a)
            with self.assertRaisesRegex(ValueError,'six distinct'):runner.review_admission(b,runner.core.h(b))
        for name in runner.APPROVED_PRIMARY:
            b=runner.encode({**pins,name:runner.core.h(b'changed')})
            with self.assertRaisesRegex(ValueError,'different C79'):runner.review_admission(b,runner.core.h(b))
        duplicate=b'{"x":1,"x":2}'
        with self.assertRaisesRegex(ValueError,'duplicate'):runner.review_admission(duplicate,runner.core.h(duplicate))

    def test_original_gate_must_match_exact_case_parent_comment_and_sources(self):
        # An abstract gate, not a capture. There is no positive C85 data in this test.
        key='c79';base='e2e20261210c76';comment=runner.C79_COMMENT
        src={'c79_centered_fa.py':runner.core.C79_RUNNER};g=dict(run_id='e2e20261210c79',scope='convrot_ts58_card0_c79',
            start_comment='https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-'+comment,lease=dict(host='ts-58',pool='dormant',note='#30:'+base),
            project_in_progress_verified=True,bridge_sha256=runner.c.BRIDGE_SHA,sources=src)
        self.assertEqual(runner.bind_gate(g,key,base,comment,src),src)
        for edit in [{'run_id':'e2e20261210c82'},{'start_comment':g['start_comment']+'1'},{'lease':{**g['lease'],'note':'#30:e2e20261210c85'}},
                     {'sources':{**src,'c79_centered_fa.py':runner.core.h(b'bad')}},{'project_in_progress_verified':False}]:
            with self.subTest(edit=edit),self.assertRaises(ValueError):runner.bind_gate({**g,**edit},key,base,comment,src)

    def test_missing_case_wrong_epoch_or_loose_manifest_fails_before_model(self):
        self.assertEqual(runner.registration(declaration())[0],runner.RUN)
        self.assertEqual(runner.registration(declaration(parent=runner.short.RUN))[0],runner.short.RUN)
        for case in [SimpleNamespace(CASES={}),declaration(comment=runner.C85_COMMENT),declaration(parent='e2e20261210c76'),declaration(extras=['unapproved.py'])]:
            with self.assertRaises(ValueError):runner.registration(case)
        dev=Mock();lib=Mock();report={}
        with patch.object(runner,'collect_prereqs',side_effect=ValueError('no reviewed C85 receipt')) as validate,self.assertRaisesRegex(ValueError,'no reviewed C85'):
            runner.measure(dev,None,lib,lambda:True,{},report,0.)
        validate.assert_called_once();self.assertEqual(dev.mock_calls,[]);self.assertEqual(lib.mock_calls,[]);self.assertEqual(report,{})

    def test_frozen_originals_and_unmodified_walk_code(self):
        for fn,sha in runner.FROZEN.items():self.assertEqual(runner.core.h((HERE/fn).read_bytes()),sha,fn)
        self.assertEqual(runner.core.LIMIT,runner.LIMIT);self.assertEqual(runner.core.MARGIN,runner.MARGIN)
        self.assertEqual((runner.core.N,runner.core.L,len(runner.core.KERNEL_ORDER),len(runner.core.ANCHORS)),(12992,12990,52,26))

if __name__=='__main__':unittest.main()
