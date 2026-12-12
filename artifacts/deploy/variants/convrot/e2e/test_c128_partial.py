"""Proof attacks, pinned C123 replay, P194E raw evidence, and C124 review tests.

Only historical scalar receipts and in-memory synthetic fixtures. No launch,
model tensors, weights, NumPy, or torch. No mock receipt is written to disk.
"""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import ast
import io
import json
import math
import random
import struct
import tarfile
import unittest

from . import c92_certified_domain as original, c128_partial as rule, c128_review as review
from . import p194e_launch as controller, p194e_verify as oracle, p194a_qk as device
from .test_c128_receipt import synthetic_packet


class Bounds(unittest.TestCase):
    def test_every_subset_both_signs_including_near_flush(self):
        # Exhaust all subsets of the eight varying channels. The remaining
        # 120 are data zeros but still pay the C92 per-operand minimum.
        pool = [0., 2.**-24, 1023.*2**-24, 2.**-14, 2.**-9, .5, 128., 376., 65504.]
        def flush(x):return 0. if abs(x)<rule.FLOOR else x
        rng = random.Random(128031)
        for _ in range(15):
            row = lambda: [rng.choice(pool)*rng.choice((-1,1)) for _ in range(8)] + [0.]*120
            q,k=[row(),row()],[row(),row()]
            def range_of(bank,fn):
                return [fn(flush(x) for x in c) for c in zip(*bank)]
            edges = [range_of(bank,fn) for bank in (q,k) for fn in (min,max)]
            actual = [tuple(F(x)*F(y) for x,y in zip(a[:8],b[:8])) for a,b in product(q,k)]
            diagnostic = [sum(flush(x)*flush(y) for x,y in zip(a[:8],b[:8])) for a,b in product(q,k)]
            f32 = lambda x:struct.unpack('<f',struct.pack('<f',x))[0]
            n,p,m = rule.endpoints(*edges)
            a = F(n,1<<48)
            proof = rule.combined(a, f32(min(diagnostic)), f32(max(diagnostic)),
                                  max(map(abs,edges[0]+edges[1])),max(map(abs,edges[2]+edges[3])))
            endpoint = rule.direct(n,p,m)
            self.assertLessEqual(proof,original.cube_bound(n))
            self.assertLessEqual(endpoint,original.cube_bound(n))
            for terms in actual:
                choices=[F()]
                for term in terms:choices += [x+term for x in choices]
                self.assertLessEqual(max(choices),F(p,1<<48))
                self.assertLessEqual(-min(choices),F(m,1<<48))
                total=sum(map(abs,terms))
                self.assertLessEqual(max(map(abs,choices))+rule._error(total),min(proof,endpoint))

    def test_signed_measurement_cannot_hide_a_partial_overflow(self):
        half=F(19200)
        self.assertGreater(rule.combined(2*half,0.,0.,192.,100.),16384)
        # Paying roundoff only on the tighter directional maximum would
        # falsely approve this adversary. All-absolute accounting refuses.
        _,(a,p,n),_,exact=oracle.evidence('trap')
        self.assertEqual(exact,F('16383.25'))
        self.assertLess(max(p,n)+rule._error(max(p,n)),16384)
        self.assertGreater(max(p,n)+rule._error(a),16384)
        # Charge actual, not diagnostic, rounding all over again. Reversing
        # a small measurement error is necessary even on a signed proof.
        cap=oracle.BASE
        f=14978.0927734375
        unsound=(cap+F(f)+128*rule.FLOOR*376)/2+rule._error(cap)
        self.assertLess(unsound,16384)
        self.assertGreater(rule.combined(cap,-f,f,19.796875,376.),16384)

    def test_historical_binary32_cutoff_and_missing_inputs(self):
        record=review.historical()
        self.assertIsNone(record['observed_signed_extrema'])
        self.assertTrue(record['original_refusal_stands'])
        self.assertFalse(record['third_return'] or record['production_admitted'])
        bits=lambda x:struct.unpack('<I',struct.pack('<f',x))[0]
        c=record['cutoff']
        self.assertEqual((bits(c['last_sufficient']), bits(c['next_insufficient'])),(0x466a085e,0x466a085f))
        for maximum,expected in ((c['last_sufficient'],True),(c['next_insufficient'],False)):
            for lo,hi in ((-maximum,0.),(0.,maximum)):
                b=rule.combined(oracle.BASE,lo,hi,19.796875,376.)
                self.assertEqual(b<=16384,expected)
                self.assertGreaterEqual(F(rule.old.upward(b)),b)
        self.assertEqual(review._threshold(F(38400),192.,100.)['mode'],'requires_tighter_absolute_cap')
        self.assertEqual(review._threshold(F(1),1.,1.)['mode'],'absolute_sufficient')
        for lo,hi in [(1.,0.),(math.nan,1.),(0.,math.inf),(-.1,1.),(True,1.),(-1.,20000.)]:
            with self.assertRaises(ValueError):rule.combined(oracle.BASE,lo,hi,19.796875,376.)
        for qm in (True,math.nan,.1,-1.,65536.):
            with self.assertRaises(ValueError):rule.combined(oracle.BASE,0.,1.,qm,376.)
        for wrong in (F(-1),F(rule.MAX_A+1),16384.,0):
            with self.assertRaises(ValueError):rule.combined(wrong,0.,1.,1.,1.)
        with self.assertRaises(ValueError):rule.endpoints(*([[0.]*127]*4))
        with self.assertRaises(ValueError):rule.endpoints([2.]*128,*([[0.]*128]*3))
        with self.assertRaises(ValueError):rule.direct(1<<50,1<<21,1<<21)

    def test_no_fallback_after_lost_lease_or_incomplete_scan(self):
        edges=oracle.channel_edges('folded')
        trace=[]
        def check():
            if len(trace)==7:raise ValueError('lease expired')
        def scan(i,j):
            trace.append((i,j));return -1.,1.
        with self.assertRaisesRegex(ValueError,'expired'):rule.diagnostic(*edges,scan,check,True)
        self.assertEqual(trace,list(rule.old.TILES[:7]))
        with self.assertRaises(ValueError):
            rule.diagnostic(*edges,lambda i,j:(0.,math.nan if j==12992 else 0.),lambda:None,True)


class EquivalentReceipts(unittest.TestCase):
    def test_actual_c92_verdict_and_aggregate_fields_on_four_counterexamples(self):
        # Drive the unmodified C92 control flow on original geometry. Only mock
        # the extrema source, using the sparse *synthetic* rows; no CPU GEMM.
        _,_,_,ws=review.audit._lineage()
        expected=ws[2]['layers'][-1]['domain']
        class Panel:
            shape=(1,56,12992,128);ndim=4;device='fixture';dtype='Half'
            def __init__(self,rows):self.rows=rows
            def __getitem__(self,x):
                if len(x)==3:
                    return self
                self.assert_index(x)
                return self.rows
            @staticmethod
            def assert_index(x):
                if x[0]!=0 or not 0<=x[1]<=11:raise AssertionError('C92 did not stop')
            def abs(self):return self
            def amax(self):return NS(item=lambda:max(abs(v) for row in self.rows.values() for v in row))
        # First eleven heads are zero, last head is one of the matched layouts.
        class SparseHead:
            def __init__(self,rows,at=0):self.rows,self.at=rows,at
            def __getitem__(self,s):return SparseHead(self.rows,s.start)
        class AllHeads(Panel):
            def __getitem__(self,x):
                part=super().__getitem__(x)
                if part is self:return self
                return SparseHead(part if x[1]==11 else {-1:(0.,)*128})
        def extrema(x,live):
            rows=[x.rows[-1]]+[r for i,r in x.rows.items() if x.at<=i<x.at+live]
            return [max(map(abs,c)) for c in zip(*rows)]
        outcomes=oracle.matched()
        for name in outcomes:
            q,k=oracle.patterns(name)
            r={}
            with patch.object(original,'maxima',side_effect=extrema), self.assertRaises(ValueError) as err:
                original.certify(NS(float16='Half'),AllHeads(q),AllHeads(k),lambda:True,r,live=12990)
            self.assertEqual(str(err.exception),review.audit.site.ERROR)
            self.assertEqual(r,expected)
        self.assertLess(outcomes['twin_safe'],16384)
        self.assertGreater(outcomes['twin_hot'],16384)
        self.assertEqual(outcomes['twin_negative'],outcomes['twin_hot'])
        self.assertEqual(outcomes['folded'],outcomes['twin_safe'])

    def test_original_visit_order_cannot_use_a_single_tile_for_all_heads(self):
        for unresolved in (False,True):
            packet=synthetic_packet(unresolved=unresolved)
            z=review.review(**packet)
            self.assertEqual(z['prior_unresolved'],[11] if unresolved else [])
            self.assertEqual(z['disposition'],'REVIEW_ONLY')
            self.assertEqual(z['unresolved'],[])
            self.assertEqual(z['observed_wide_outside_limit'],[])
            self.assertTrue(z['original_refusal_stands'])
            self.assertFalse(z['third_return'] or z['production_admitted'])
            self.assertEqual([x['head'] for x in z['heads']],list(range(56)))
            self.assertTrue(all(x['joint_upper']<=x['absolute_forward_upper']<=x['prior_upper'] for x in z['heads']))
            self.assertEqual(z['heads'][11]['absolute_source'],'pairs')
            self.assertEqual(z['heads'][13]['absolute_source'],'k')
            if unresolved:self.assertGreater(z['heads'][11]['absolute_forward_upper'],17000)
        with self.assertRaises(ValueError):review.review(**{**packet,'receipt_pin':'0'*64})
        with self.assertRaises(ValueError):review.review(**{**packet,'walks':packet['walks'][:-1]})

    def test_full_signed_scope_not_focus_and_no_permission_for_a_low_max(self):
        # Vary only test scalars in RAM. A large signed value may occur far
        # outside (8,7); leaving its tiny focus range alone cannot hide it.
        packet=synthetic_packet(unresolved=True)
        source=json.loads(packet['receipt'])
        for value,expected in [(14978.091796875,[]),(14978.0927734375,[11]),(17000.,[11])]:
            obj=deepcopy(source);d=obj['diagnostic'];heads=d['heads'];h=heads[11]
            h['signed']['maximum']=value
            proof=h['proof']
            proof['reductions'][10][1]=17785.
            proof['upper']=proof['reductions'][10][2]=rule.old.upward(rule.old.ceiling(17785.,h['qmax'],h['kmax']))
            d.update(review.audit.site.audit_heads(heads.__getitem__,lambda:None))
            raw=review.audit._wire(obj)
            result=review.review(**{**packet,'receipt':raw,'receipt_pin':sha256(raw).hexdigest()})
            self.assertEqual(result['heads'][11]['absolute_source'],'all_tile_pairs')
            self.assertEqual(result['unresolved'],expected)
            self.assertEqual(result['observed_wide_outside_limit'],[11] if value>16384 else [])
            self.assertEqual(result['disposition'],'UNRESOLVED' if expected else 'REVIEW_ONLY')
            self.assertFalse(result['production_admitted'] or result['third_return'])


class Hardware(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw=controller.OUT.read_bytes()
        if sha256(raw).hexdigest()!='9aa5c365cddcf449cf99a9906a1eb97b2b87f8d45e0a4225f5c400680c3e0e4f':
            raise ValueError('different device receipt')
        cls.r=json.loads(raw)

    def test_hardware_evidence_and_controller_only(self):
        z=self.r
        self.assertEqual((z['comment'],z['gate_sha256']),('7660414648','65d1cb6272488d2b8afc395d311a307eee3a3ebc75438752b17bf0caee8aaa17'))
        self.assertEqual(z['sdk_pins'],device.PINS)
        self.assertEqual(z['sources'],controller.PINS)
        self.assertEqual(sha256(Path(controller.__file__).read_bytes()).hexdigest(),
                         '379791b5e1f2e4ebf4f90d27ae7544a6a30c9d67fdbf4aa8cee17a606da4fb10')
        with tarfile.open(fileobj=io.BytesIO(controller.local(controller.helpers.pack)()),mode='r:gz') as bundle:
            self.assertEqual(set(bundle.getnames()),set(z['sources']))
            for file in bundle:
                src=bundle.extractfile(file).read()
                self.assertTrue(file.isfile() and file.mode==0o600 and 0<len(src)<=32768)
                self.assertEqual(sha256(src).hexdigest(),controller.PINS[file.name])
                ast.parse(src,feature_version=(3,7))
        with patch.object(controller.SSH,'remote',side_effect=AssertionError('no SSH')):
            with self.assertRaisesRegex(ValueError,'one shot'):controller.launch(z['comment'])
        with self.assertRaises(ValueError):controller.local(controller.helpers.launch)
        self.assertNotEqual(controller.RUN,controller.old.RUN)
        report=oracle.verify(z)
        self.assertEqual((report['passes'],report['full'],report['direct'],report['slabs']),(78,63,15,819))
        self.assertFalse(report['model_claim'])
        self.assertEqual((z['alloc_bytes'],z['workspace_max'],z['h2d'],z['d2h'],z['fences']),
                         (194087232,56804864,73318272,73252760,898))

    def test_measured_groups_replay_every_signed_pair_and_decision(self):
        for case,row in self.r['cases'].items():
            edge=oracle.channel_edges(case)
            for z in row['legs']:
                seen=[]
                def scan(i,j):
                    seen.append((i,j));return z['signed'][len(seen)-1]
                result=rule.diagnostic(*edge,scan,lambda:None,'B' in z['tag'])
                self.assertEqual(result,{k:v for k,v in z.items() if k not in ('wall_s','tag','d2h')})
                self.assertEqual(seen,list(rule.old.TILES) if z['signed'] else [])
        for name in ('dense','twin_safe'):
            samples=self.r['cases'][name]['legs'][3:]
            fast=[z['wall_s'] for z in samples if z['tag'][0]=='B']
            slow=[z['wall_s'] for z in samples if z['tag'][0]!='B']
            self.assertLess(max(fast),min(slow))
        for name in ('partial_safe','partial_over'):
            row=self.r['cases'][name]['legs'][0]
            self.assertEqual(row['signed'],[[0.,0.]]*13)
            self.assertIs(row['within'],name=='partial_safe')

    def test_tampering_independent_checker(self):
        ids=oracle.signatures()
        data={name:oracle.evidence(name) for name in oracle.CASES}
        with patch.object(oracle,'signatures',return_value=ids),patch.object(oracle,'evidence',side_effect=data.__getitem__):
            for k in ('leg','missing','scope','bulk','restore','bytes','code','trip','timing','mm','summary','slab'):
                d=deepcopy(self.r);x=d['cases']['twin_safe'];pos=d['cases']['partial_over']['legs'][1]
                if k=='leg':x['legs'][0]['tag']='warm_B'
                if k=='missing':x['legs'].pop()
                if k=='scope':d['fa_calls']=1
                if k=='bulk':d['h2d']+=1
                if k=='restore':x['restored'][0]='0'*64
                if k=='bytes':pos['d2h']-=4
                if k=='code':d['sources']['p194e_probe.py']='f'*64
                if k=='trip':pos['within']=True
                if k=='timing':d['median_s']['folded']['B']=0.
                if k=='mm':d['submits']['Mm']-=1
                if k=='summary':x['legs'][1]['units'][0]='1'
                if k=='slab':pos['signed'][-1]=[-1.,0.]
                with self.subTest(k=k), self.assertRaises(ValueError):oracle.verify(d)


if __name__=='__main__':
    unittest.main()
