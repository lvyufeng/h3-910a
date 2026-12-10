"""Offline only: actual rejected controls, in-memory accounting fixtures, no FA promotion."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from . import c80_corrected_stack as s

HERE = Path(__file__).parent

def evidence(key): return (HERE/('ts58_'+key+'_20261210.json')).read_bytes()


class Admission(unittest.TestCase):
    def test_real_c75_reject_cannot_become_c79(self):
        r=s.original(evidence('c75'),s.C75)
        self.assertFalse(r['oracle_passed']);self.assertIsNone(r['artifact'])
        self.assertEqual(r['cases']['block0_real_projection_fixture']['candidate']['clean']['sample']['violations'],10)
        with self.assertRaisesRegex(ValueError,'not independently qualified'):
            s.check_c79(r,{})
        with self.assertRaisesRegex(ValueError,'reviewed'):
            s.original(evidence('c75')+b' ',s.C75)
        pins={k:s.h(k.encode()) for k in s.ADMISSION}
        for k in s.ADMISSION:
            with self.subTest(k=k),self.assertRaisesRegex(ValueError,'HOLD'):
                s.review({j:v for j,v in pins.items() if j!=k})
        for bad in s.REJECTED:
            with self.assertRaisesRegex(ValueError,'no substitute'):
                s.review({**pins,'c79_object':bad})
        with self.assertRaisesRegex(ValueError,'no substitute'):
            s.review({**pins,'c79_receipt':s.C75})

    def test_missing_preregistration_and_input_only_c51(self):
        with self.assertRaisesRegex(ValueError,'HOLD'):
            s.registration(SimpleNamespace(CASES={}))
        q=s.original(evidence('c51'),s.C51);s.ref.check_plan(q['packing'])
        self.assertEqual(q['fixture_seed'],s.ref.SEED);self.assertEqual(q['full_forward']['backbone']['first_stations']['input'],s.PRE)
        self.assertEqual(q['head_weight_pins'],{k:v[2] for k,v in s.ref.dit.PINS.items()})
        self.assertNotEqual(s.PRE,q['full_forward']['final_live_words_sha256'])
        self.assertEqual((s.N,s.L,s.H,s.D),(12992,12990,56,128))
        self.assertEqual(len(s.ANCHORS),26)
        from . import c79_centered_fa as candidate
        self.assertEqual((candidate.A,candidate.DOMAIN,candidate.ABI,candidate.CAND),(s.ANCHORS,s.DOMAIN,s.ABI,s.KEY))
        self.assertEqual(s.h(Path(candidate.__file__).read_bytes()),s.C79_RUNNER)
        self.assertEqual(s.h(Path(candidate.soft.__file__).read_bytes()),s.C79_SOFTMAX)

    def test_uncertified_or_changed_object_fails_before_registration(self):
        pin=s.h(b'not-the-real-object');meta={'sha256':pin,'kernelName':s.SYMBOL,'blockDim':32,'fa910a_key_seq_limit':s.L,'fa910a_kernel_version':3}
        metadata=json.dumps(meta).encode();pack={'pins':{'c79_object':pin,'c79_metadata':s.h(metadata)}}
        with patch.object(s.c,'read_generated',side_effect=[b'corrupt',metadata]),self.assertRaisesRegex(ValueError,'not the reviewed executable'):
            s.object_for(pack)
        self.assertEqual(s.input_bound(1.,128.),16384.)
        for args in ((float('nan'),2.),(float('inf'),1.),(-1.,2.),(1.,128.001)):
            with self.subTest(args=args),self.assertRaises(ValueError):s.input_bound(*args)


class Accounting(unittest.TestCase):
    @staticmethod
    def mock_walk():
        # Deliberately *not* a worker receipt, qualification, reference or published
        # golden. Local dummy values only exercise the two-pass accounting code.
        rows=[];prev=s.PRE
        for i in range(50):
            new=s.h(('toy-'+str(i)).encode());r=dict(index=i,input_sha256=prev,output_sha256=new,all_rows_sha256=new,sample_sha256=new,reference_sha256=new,
                  fa_launches=1,successful_int8_launches=52,tiles=dict.fromkeys(s.lb.OPS,13),oracle={'passed':True});rows.append(r);prev=new
        heads={k:dict(dtype='FP32',finite=True,shape=sh,sha256=s.h(k.encode())) for k,sh in [('video',[11200,96]),('audio',[356,32])]}
        return dict(layers=rows,fa_launches=50,projection_tile_calls=dict.fromkeys(s.lb.OPS,650),**heads)

    def test_ordered_chain_repeat_and_both_heads(self):
        a=self.mock_walk();second=copy.deepcopy(a);s.compare_walks(a,second)
        def mutations(b):
            return [lambda:b['layers'].__delitem__(12),lambda:b['layers'][19].update(input_sha256=s.PRE),lambda:b['layers'][3]['tiles'].update(fc1=12),
                    lambda:b['layers'][15].update(all_rows_sha256=s.h(b'bad pad')),lambda:b['layers'][5].update(fa_launches=0),
                    lambda:b['layers'][7]['oracle'].update(passed=False),lambda:b['audio'].update(sha256=s.h(b'bad audio')),lambda:b['video'].update(finite=False)]
        for i in range(8):
            bad=copy.deepcopy(second);mutations(bad)[i]()
            with self.subTest(i=i),self.assertRaises(ValueError):s.compare_walks(a,bad)

    def test_two_actual_walks_not_embedded_model_calls(self):
        # Verify the actual loop uses each last returned y as its next layer input
        # and calls the heads with the true 50th result. No device/weights opened.
        from contextlib import contextmanager
        owned=[];sequence=[];layers=[];x0=object();seen=[x0];torch=SimpleNamespace(npu=SimpleNamespace(synchronize=lambda:None))
        io=Mock();io.finish.return_value=('video','audio');store=SimpleNamespace();dispatch=SimpleNamespace(calls=[])
        @contextmanager
        def layer(i):
            self.assertEqual(owned,[]);owned.append(i)
            try:yield i
            finally:owned.clear()
        store.layer=layer
        def once(t,i,x,co,si,tv,seg,live,callback,*,tile,collect,poison):
            self.assertEqual(owned,[i]);self.assertEqual(i,len(sequence));self.assertIs(x,seen[-1]);self.assertTrue(tile==1024 and live==s.L and not collect and not poison)
            y=object();dispatch.calls.extend(('qkv',)*13);callback(None,None,None,2);dispatch.calls.extend(('out','fc1','fc2')*13);seen.append(y);sequence.append(i);return y,{},dict.fromkeys(s.lb.OPS,13)
        def station(t,x):
            z=s.PRE if x is x0 else s.h(('station-'+str(seen.index(x))).encode());return z,z
        def att(i,row,*rest,n_pad):
            self.assertEqual(n_pad,2);layers.append(i);row.update(fa_launches=1,oracle={'passed':True},sample_sha256=s.PRE,reference_sha256=s.PRE)
        def head(t,role):return self.mock_walk()[role]
        scope=SimpleNamespace(auth=lambda:True,call=att);r={};layout=object();clocks=(.2,.3,.99)
        with patch.object(s,'residual_words',side_effect=station),patch.object(s.lb,'_once',side_effect=once),patch.object(s.ls,'_memory'),patch.object(s.ref,'fp32_receipt',side_effect=head):
            s.walk(torch,store,io,SimpleNamespace(layout=layout),x0,{},clocks,(None,None,None,[],s.L),scope,r,dispatch=dispatch)
        self.assertEqual(layers,sequence);self.assertEqual(sequence,list(range(50)));self.assertEqual(r['projection_tile_calls'],dict.fromkeys(s.lb.OPS,650));io.finish.assert_called_once_with(layout,seen[-1],clocks)

if __name__=='__main__':unittest.main()
