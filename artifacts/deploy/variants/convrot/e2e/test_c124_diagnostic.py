"""Reconcile P194B and exercise the C124 observer offline. No model or SSH."""
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from . import c124_abs_envelope as env, c124_launch_plan as plan
from . import c124_probe as probe, c124_readonly_site as site
from . import p194b_verify as hardware, round43_cases as registry

HERE=Path(__file__).resolve().parent


def originals():
    return site.history((HERE/'execution-gate.json').read_bytes(),
                        (HERE/'ts58_c123_20261210.json').read_bytes(),
                        [(HERE/f'walk-{i}.json').read_bytes() for i in range(3)])


class AbsoluteEnvelope(unittest.TestCase):
    def test_measured_wide_outputs_all_branches(self):
        data=(HERE/'ts194_p194b_20261212.json').read_bytes()
        self.assertEqual(sha256(data).hexdigest(),plan.P194B)
        r=json.loads(data)
        self.assertEqual((r['gate_sha256'],r['comment']),
                         ('7191603fa6ab3ffb2fd6bace686f9c4c777d6547e0755eda1f4689dc2d32826b','7648104586'))
        self.assertEqual(hardware.verify(r)['passes'],38)
        for name,c in r['cases'].items():
            leg=c['legs']['B0' if name=='split' else 'B']
            values=iter(leg['values'])
            rows=[]
            def pair(a,b):
                rows.append((a,b))
                return next(values)
            actual=env.refine(c['qmax'],c['kmax'],lambda _:next(values),pair,lambda:None)
            self.assertEqual(list(values),[])
            self.assertEqual(rows,list(env.TILES) if leg['method']=='pairs' else [])
            for k in ('method','passed','upper'):
                self.assertEqual(actual[k],leg[k],name)
        cancel=r['cases']['cancel_last']
        self.assertEqual(cancel['signed_last_range'],[0.,0.])
        self.assertGreater(cancel['legs']['B']['upper'],38400.)
        self.assertFalse(cancel['legs']['B']['passed'])
        self.assertTrue(r['cases']['safe_last']['legs']['B']['passed'])
        self.assertFalse(r['cases']['margin_last']['legs']['B']['passed'])

    def test_inverse_roundoff_and_half_flush_are_conservative(self):
        cert=probe.p.fused.base
        # For each test y, solve for the greatest exact S for which a
        # downward accumulated error is allowed. Also include 128 flushed
        # channels just below Half normal. C92 must enclose it after C124.
        for y in (0.,1.,7443.7421875,16376.,16383.5,38400.,2.**39):
            for large in (0.,2**-24,1.,376.,65504.):
                cap=env.ceiling(y,large,0.)
                n=(Fraction(y)*(1-env.R)+env.T)/(1-2*env.R)
                units=math.floor(n*2**48)+128*1023*cert.units(large)
                self.assertGreaterEqual(cap,cert.cube_bound(units))
                self.assertGreaterEqual(Fraction(env.upward(cap)),cap)
        self.assertGreater(env.ceiling(16383.5,127.9375,128.),16384)
        self.assertLess(env.ceiling(16376.,127.9375,128.),16384)

    def test_float32_adjacent_cutoff_and_invalid_scalars(self):
        # Bisection over **representable** FP32 bit patterns, not a rounded
        # float threshold. The two adjacent values must give opposite verdicts.
        asfloat=lambda word:struct.unpack('<f',struct.pack('<I',word))[0]
        a,b=0,0x46800000
        while b-a>1:
            mid=(a+b)//2
            if env.ceiling(asfloat(mid),19.796875,376.)<=16384:
                a=mid
            else:
                b=mid
        for word,expected in ((a,True),(b,False)):
            result=env.refine(19.796875,376.,None,lambda i,j:asfloat(word),lambda:None)
            self.assertIs(result['passed'],expected)
        for invalid in (True,math.nan,math.inf,-1.,0.1,2.**41):
            with self.assertRaises(ValueError):env.ceiling(invalid,1.,1.)
        for invalid in (65505.,1.+2.**-12,math.nan,-1.):
            with self.assertRaises(ValueError):env.ceiling(0.,invalid,1.)

    def test_routing_does_not_drop_last_or_middle_slab(self):
        self.assertEqual(env.TILES[-1],(12288,12992))
        self.assertEqual([i for a,b in env.TILES for i in range(a,b)],list(range(12992)))
        for pos in (0,8,12):
            called=[]
            def read(a,b):
                called.append((a,b))
                return 16512. if a==pos*1024 else 0.
            out=env.refine(128.,129.,lambda _:16512.,read,lambda:None)
            self.assertEqual(called,list(env.TILES))
            self.assertIs(out['passed'],False)
        with self.assertRaisesRegex(ValueError,'expired'):
            env.refine(1.,1.,lambda _:0.,None,lambda:env.need(False,'expired'))


class CoordinateAndCoverage(unittest.TestCase):
    def test_only_the_exact_prelaunch_refusal_is_inspectable(self):
        expected=originals()[2][2]['layers'][-1]['domain']
        def invoke(message,report):
            def certify(t,q,k,guard,r,*,live):
                self.assertEqual(live,12990)
                r.update(report)
                if message:
                    raise ValueError(message)
            return site.refusal(NS(certify=certify),None,None,None,None,expected)
        self.assertEqual(invoke(site.ERROR,expected),expected)
        for msg,d in (('expired',expected),(site.ERROR,dict(expected,query_tile=9)),('',expected)):
            with self.assertRaises(ValueError):invoke(msg,d)

    def test_all_heads_and_live_pairs_even_if_head_11_unresolved(self):
        calls=[]
        def inspect(i):
            def read(a,b,focus):
                calls.append((i,a,b,focus))
                return -1.,1.,[-.25,.5] if focus else None
            signed=site.signed_scan(read,lambda:None,i)
            y=16512. if i in (11,55) else 2.
            proof=env.refine(128.,129.,lambda _:y,lambda a,b:y,lambda:None)
            return dict(head=i,signed=signed,proof=proof)
        r=site.audit_heads(inspect,lambda:None)
        self.assertEqual(len(calls),728)
        self.assertEqual(sum((b-a)*12990 for _,a,b,_ in calls),9450900480)
        self.assertEqual([c for c in calls if c[-1]],[(11,8192,9216,True)])
        self.assertEqual(r['unresolved'],[11,55])
        self.assertFalse(r['all_bounds_within_limit'])
        with self.assertRaisesRegex(ValueError,'bad signed extrema'):
            site.signed_scan(lambda a,b,f:(0.,math.inf if b==12992 else 1.,None),lambda:None,0)
        with self.assertRaisesRegex(ValueError,'missing original tile'):
            site.signed_scan(lambda a,b,f:(0.,1.,None),lambda:None,11)
        with self.assertRaisesRegex(ValueError,'contradicts proof'):
            site.audit_heads(lambda i:dict(inspect(i),proof={'upper':.5}),lambda:None)

    def test_real_prefix_and_final_qkv_order(self):
        _,r,ws=originals()
        for i,w in enumerate(ws):
            fresh=deepcopy(w)
            if i==2:
                fresh['layers'][-1].pop('domain')
            probe.replay_prefix(fresh,w,49 if i==2 else 50)
            fresh['layers'][11]['all_rows_sha256']='0'*64
            with self.assertRaisesRegex(ValueError,'drift'):
                probe.replay_prefix(fresh,w,49 if i==2 else 50)
        fresh=deepcopy(ws[-1]); fresh['layers'][-1].pop('domain')
        fresh['layers'][48]['poison_o_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'poison_o_sha256'):
            probe.replay_prefix(fresh,ws[-1],49)
        calls=probe.p.core.KERNEL_ORDER*149+('qkv',)*13
        st=NS(stats=dict(fills=[1]*10+[3]*40,h2d_bytes=r['initial_store_h2d_bytes']+3*probe.p.H2D))
        test=lambda rr,seq:probe.at_boundary(rr,r,r['steps'][2]['model_clocks_f32le'],st,seq)
        self.assertEqual(test(r,calls)['int8'],7761)
        for altered in (calls[:-1],calls+('out',),('fc2',)+calls[1:]):
            with self.assertRaisesRegex(ValueError,'projection order'):test(r,altered)
        altered=deepcopy(r);altered['steps'][1]['next_native_clocks_f32le']='0'*24
        with self.assertRaisesRegex(ValueError,'state transition'):test(altered,calls)
        st.stats['fills'][49]=2
        with self.assertRaisesRegex(ValueError,'weight coverage'):test(r,calls)

    def test_observer_stops_before_terminal_attention_and_closes_store(self):
        # Drive only the callback boundary, not any numerical operation. These
        # functions are kept closure-free just like the frozen worker functions;
        # the observer installs its local walk/attention bindings on their code.
        def drive(t,npu,lib,auth,ctrl,h,r,save,deadline,start):
            try:
                walk(t,npu,lib,auth,ctrl.store,None,ctrl.disp,None,2,None,None,None,
                     None,ctrl.clock,None,ctrl.detail)
                raise AssertionError('diagnostic returned a model result')
            finally:
                ctrl.store._plan.closed=True

        def terminal(t,npu,lib,auth,st,io,disp,handles,step,rows,cap,media,md,clocks,hist,r):
            return attention(t,None,step,49,None,None,None,2,r['layers'][-1])

        _,prior,walks=originals()
        local=deepcopy(walks[2]);local['layers'][-1].pop('domain')
        st=NS(_plan=NS(closed=False,active=None),_slots=[],_regs={},_globals={},
              stats=dict(fills=[1]*10+[3]*40,h2d_bytes=prior['initial_store_h2d_bytes']+3*probe.p.H2D))
        ctrl=NS(store=st,disp=NS(calls=probe.p.core.KERNEL_ORDER*149+('qkv',)*13),
                detail=local,clock=prior['steps'][2]['model_clocks_f32le'])
        t=NS(npu=NS(synchronize=lambda:None))
        with patch.object(probe.p,'measure',drive),patch.object(probe.p,'walk',terminal),\
             patch.object(probe.p.old.n,'_fp_words',side_effect=lambda x:x),\
             patch.object(probe.p,'attention',side_effect=AssertionError('unapproved FA')) as raw,\
             patch.object(site,'inspect',return_value=dict(attention_enqueued=False)) as scan:
            def run():
                r=deepcopy(prior)
                probe.observe(t,None,None,lambda:True,(ctrl,None,prior,walks),r,None,0,0)
                return r
            result=run()
            self.assertTrue(result['store_closed'])
            self.assertEqual(result['prefix']['final_attention'],0)
            self.assertEqual(result['actual_positive_model_returns'],2)
            self.assertEqual(scan.call_count,1)
            st._plan.closed=False
            scan.side_effect=ValueError('scan failed')
            with self.assertRaisesRegex(ValueError,'scan failed'):
                run()
            self.assertTrue(st._plan.closed)
            ctrl.disp.calls=ctrl.disp.calls[:-1]
            with self.assertRaisesRegex(ValueError,'projection order'):
                run()
            self.assertEqual(scan.call_count,2)
            raw.assert_not_called()

    def test_controller_uses_separate_manifest_no_premium_worker(self):
        original,_,_=originals()
        pins,metadata,envvars=plan.prepare(registry,HERE)
        self.assertEqual(registry.comment('c124'),'7648325508')
        self.assertEqual(registry.parent('c124'),'e2e20261210c124')
        self.assertEqual((len(pins),len(metadata),len(envvars.split())),(93,11,16))
        self.assertEqual(set(pins)-set(original['sources']),set(probe.NEW))
        self.assertEqual([n for n,v in original['sources'].items() if pins[n]!=v],['round43_cases.py'])
        self.assertFalse(any('p194' in n or 'walk-' in n for n in pins))
        for filename,digest in pins.items():
            raw=plan.source.source_path(HERE,filename).read_bytes()
            self.assertEqual(sha256(raw).hexdigest(),digest)
        with patch.dict(plan.PINS,{'c124_probe.py':'f'*64}),self.assertRaisesRegex(ValueError,'modified C124'):
            plan.prepare(registry,HERE)
        with patch.object(registry,'parent',return_value='e2e20261210c123'),self.assertRaisesRegex(ValueError,'registration'):
            plan.prepare(registry,HERE)
        with self.assertRaises(ValueError):site.original((HERE/'walk-1.json').read_bytes(),site.OLD_WALKS[2])


if __name__=='__main__':
    unittest.main()
