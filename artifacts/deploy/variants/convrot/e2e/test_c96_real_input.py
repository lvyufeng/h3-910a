"""C96 offline fixtures for transport, original pad/stride semantics and publication."""
import contextlib,ctypes,hashlib,io,json,runpy,sys,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
from . import c96_real_input as s

HERE=Path(__file__).parent.resolve()

def cube(t,a,b):return t.mm(a.float(),b.float())

class Pair(unittest.TestCase):
    def test_qualified_legacy_is_not_fp32(self):
        raw=(HERE/'ts58_c50_20261210.json').read_bytes();r=s.historical(raw,{'H3_C50_RECEIPT_SHA256':s.C50});self.assertEqual(r['conv3d_witness']['result'],0)
        with self.assertRaises(ValueError):s.historical(raw+b' ',{'H3_C50_RECEIPT_SHA256':s.C50})
        for f,v in s.PINS.items():self.assertEqual(hashlib.sha256((HERE/f).read_bytes()).hexdigest(),v)

    def test_range_cancellation_and_exact_limb_transport(self):
        import torch as t
        g=t.Generator().manual_seed(96);x=t.randn((19,73),generator=g,dtype=t.float32);x[:3]*=2.**-28;x[9]*=2.**-60;recon=t.zeros_like(x)
        for h,e in reversed(s.split(t,x)):recon+=h.float()*2.**e
        self.assertTrue(t.equal(x,recon));self.assertEqual(s.witnesses(t,t.device('cpu'),cube,lambda:True),{'activation':2.**-12,'weight':2.**-12,'range':131072.,'small_negative':-2.**-32})
        with self.assertRaises(ValueError):s.split(t,t.tensor([float('nan')]))
        with self.assertRaisesRegex(ValueError,'witness|oracle'):s.witnesses(t,t.device('cpu'),lambda t,a,b:cube(t,a,b)*0,lambda:True)

    def test_true_patch_order_strides_and_bias(self):
        import torch as t
        gen=t.Generator().manual_seed(20896);x=t.randn((2,4,4,9,12),generator=gen).transpose(3,4);w=t.randn((7,4,3,2,3),generator=gen);bias=t.randn((7,),generator=gen);st=s.accum();cs={};stride=(1,3,2);y=s.calc(t,x,w,bias,stride,cs,cube,lambda:True,sample=True,stats=st);truth=t.nn.functional.conv3d(x.double(),w.double(),bias.double(),stride=stride).float();self.assertTrue(t.allclose(y,truth,atol=6e-6,rtol=5.e-5));self.assertEqual((st['calls'],st['samples']),(1,3));self.assertGreater(st['wide_mm'],1)
        again=s.calc(t,x,w,bias,stride,cs,cube,lambda:True,sample=False,stats=st);self.assertTrue(t.equal(y,again))
        with self.assertRaisesRegex(ValueError,'expired'):s.calc(t,x,w,bias,stride,cs,cube,lambda:False,sample=False,stats=st)

    def test_refuses_to_publish_swapped_or_changed_last_pair(self):
        import torch as t
        rows={key:t.full((350,96),1. if key.startswith('first') else 2.) for key in ('first:0','last:0','first:1','last:1')};st={k:{'conv':dict(calls=2,samples=3,wide_mm=19)} for k in rows};published=[];r={};s.publish(t,lambda:True,rows,st,{'conv'},t.device('cpu'),lambda a,b:published.append((a,b)),r);self.assertEqual(len(published),1);self.assertEqual(r['repeat_different_fp32_words'],{'first':0,'last':0});self.assertEqual(tuple(float(x[0,0]) for x in published[0]),(1.,2.));rows['last:1'][346,90]=3.;published.clear()
        with self.assertRaisesRegex(ValueError,'nondeterministic'):s.publish(t,lambda:True,rows,st,{'conv'},t.device('cpu'),lambda *x:published.append(x),{})
        self.assertFalse(published)

    def test_real_cli_records_post_attempt_guard_failure(self):
        writes={};mod=NS(check_private_runtime_root=lambda root,f:None,read_small=lambda path,*a,**kw:(s.RUN+'\n').encode(),write_new=lambda path,data:writes.update({path.name:data}),stop_on_term=Mock());path=HERE/'c96_real_input.py'
        with patch.dict(sys.modules,{'run_i8_micro':mod,'round43_guard':NS(verified=lambda *a:lambda:False)}),patch('signal.signal'),patch.object(sys,'argv',[str(path),'--diagnostic']):
            with self.assertRaises(SystemExit) as ex:runpy.run_path(str(path),run_name='__main__')
        self.assertEqual(ex.exception.code,1);self.assertEqual(set(writes),{'attempt.json','private-error.txt','receipt.json'});self.assertFalse(json.loads(writes['receipt.json'])['completed'])

if __name__=='__main__':unittest.main()
