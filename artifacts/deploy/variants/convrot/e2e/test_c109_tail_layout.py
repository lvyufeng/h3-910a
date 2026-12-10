"""Offline layout ABI regression; not a CANN build, model run or acceptance test."""
import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch
import numpy as np
from . import c109_tail_layout as s

HERE=Path(__file__).parent


class View:
    """CPU-only UB span model: preserve parent axes in a rank-reducing slice.

    Not an emulation of all Ascend intrinsics. It models precisely the
    rejection of high-vector mixed step descriptors and the physical addresses
    reachable via explicit 32-byte block and repeat strides, with guards.
    """
    def __init__(self,a,origin=None,start=0,extent=None,steps=None):
        self.owner=a if origin is None else origin;self.data=a.reshape(-1);self.start=start
        self.extent=extent or tuple(a.shape);self.steps=steps or tuple(range(len(self.extent)))
    def reshape(self,shape):
        if np.prod(shape)!=np.prod(self.extent):raise ValueError('not a whole view')
        return View(self.data,self.owner,self.start,shape)
    def __getitem__(self,i):
        if isinstance(i,tuple):
            g,r,k=i;assert r==k==slice(None) and len(self.extent)==3
            nr,nc=self.extent[1:];return View(self.data,self.owner,self.start+g*nr*nc,(nr,nc),self.steps)
        assert len(self.extent)==1 and 0<=i<self.extent[0]
        return View(self.data,self.owner,self.start+i,(self.extent[0]-i,))


class FakeTik:
    def __init__(self):self.calls=[]
    def h_sub(self,d,x,y):
        if d.steps!=x.steps or d.steps!=y.steps:raise ValueError('src0 and dst tensor should be the same step')
        raise AssertionError('control should have reached C105 mixed-rank site')
    def h_cast(self,d,x,mode):
        if d.steps!=x.steps:raise ValueError('src0 and dst tensor should be the same step')
        raise AssertionError('unexpected high-level cast')
    def addr(self,v,lanes,rep,blk,repstride):
        n=32//v.data.dtype.itemsize;idx=v.start+np.arange(rep)[:,None]*repstride*n+(np.arange(lanes)//n)*blk*n+np.arange(lanes)%n
        assert idx.min()>=v.start and idx.max()<v.start+np.prod(v.extent);return idx
    def vsub(self,n,d,a,b,rep,db,ab,bb,dr,ar,br):
        assert n==64 and rep==16 and d.data.dtype==a.data.dtype==b.data.dtype==np.float32
        di,ai,bi=[self.addr(v,n,rep,blk,rs) for v,blk,rs in ((d,db,dr),(a,ab,ar),(b,bb,br))];d.data[di]=a.data[ai]-b.data[bi];self.calls.append(('vsub',ai.ravel()))
    def vconv(self,n,mode,d,a,rep,db,ab,dr,ar):
        assert n==64 and rep==16 and mode=='none' and d.data.dtype==np.float16 and a.data.dtype==np.float32
        di=self.addr(d,n,rep,db,dr);ai=self.addr(a,n,rep,ab,ar);d.data[di]=a.data[ai].astype(np.float16);self.calls.append(('vconv',di.ravel()))


def run_ir(code):
    """Exercise the actual old/new generated loop fragments with fake UB tensors."""
    import textwrap
    rng=np.random.default_rng(109);scores=rng.uniform(-120,120,(7,64,16)).astype('f4');snap=scores.copy();pivot=rng.uniform(-30,30,(64,16)).astype('f4')
    half=np.full((7,64,16),np.nan,'f2');refs=(scores-pivot).astype('f2');tik=FakeTik();dest=View(half)
    scope=dict(t=tik,g=0,m=64,n0=16,n1=7,scores=View(scores),d=View(np.empty((64,16),'f4')),w=View(pivot),tmp=dest,flat=dest.reshape((7168,)))
    exec(compile(textwrap.dedent(code.decode()),'<offline-UB-layout-only>','exec'),scope)
    assert np.array_equal(scores,snap);return tik,half,refs


class Layout(unittest.TestCase):
    def test_rejected_and_lowered_operand_addressing(self):
        with self.assertRaisesRegex(ValueError,'same step'):run_ir(s.OLD_LOOP)
        tik,actual,expected=run_ir(s.NEW_LOOP);np.testing.assert_array_equal(actual.view('u2'),expected.view('u2'))
        self.assertEqual([name for name,_ in tik.calls],['vsub','vconv']*7)
        for ops in (tik.calls[::2],tik.calls[1::2]):np.testing.assert_array_equal(np.concatenate([addr for _,addr in ops]),np.arange(7168))
        # Negative test: wrong FP16 dst repeat stride for vconv overlaps or
        # crosses the plane. Never let a test that checks only a string pass.
        with self.assertRaises(AssertionError):run_ir(s.NEW_LOOP.replace(b',1,1,4,8)',b',1,1,8,8)'))

    def test_math_outside_two_layout_sites_byte_identical(self):
        old=s.old.limb.softmax_source((HERE/'c79_tik_softmax.py').read_bytes());new=s.lower(old)
        self.assertEqual(new.replace(s.NEW_LOOP,s.OLD_LOOP),old);self.assertEqual(new.count(s.NEW_LOOP),1);ast.parse(new)
        self.assertEqual(s.core.h(s.old.limb.forward_source((HERE.parent/'flash_attention_fwd_v1.py').read_bytes())),s.FORWARD)
        self.assertNotEqual(s.KEY,s.old.limb.KEY);self.assertNotEqual(s.SYM,s.old.SYM)
        with self.assertRaisesRegex(ValueError,'wrong C105'):s.lower(old+b' ')

    def test_controller_summary_is_a_negative_not_a_worker_receipt(self):
        doc=json.loads((HERE/'ts58_c105_build_rejection_20261210.json').read_bytes())
        self.assertEqual(doc['disposition'],'REJECT_BUILD_NO_EXECUTABLE');self.assertEqual(doc['source_sha256'],s.RUN105)
        self.assertEqual(doc['execution_gate_sha256'],s.PINS['c105_gate']);self.assertEqual(doc['private_native_log_sha256'],s.PINS['c105_log'])
        self.assertEqual((doc['source_location'],doc['operation'],doc['compiler_error']),('generated c105_softmax.py:32','t.h_sub(d,scores[g,:,:],w)','src0 and dst tensor should be the same step'))
        self.assertFalse(doc['worker_receipt_present'] or doc['object_in_private_build_cache'] or doc['candidate_speed_measured']);self.assertEqual(doc['candidate_inferences'],0)
        # A controller summary has no authority to replace the original native log.
        with self.assertRaises(ValueError):s.refusal(s.prev.encode(doc))

    def test_original_private_error_optional_not_fabricated(self):
        f=HERE/'ts58_c105_native_20261210.log'
        if not f.is_file():self.skipTest('original is deliberately not part of public source; target entry requires authenticated native.log')
        r=s.refusal(f.read_bytes());self.assertEqual(r['line'],32);self.assertFalse(r['object_produced']);self.assertEqual(r['model_calls'],0)

    def test_unbound_source_gate_or_changed_error_never_authorizes(self):
        self.assertEqual(s.core.h((HERE/'c105_tik_limb.py').read_bytes()),s.LIMB105);self.assertEqual(s.core.h((HERE/'c105_fused_tail.py').read_bytes()),s.RUN105)
        self.assertEqual(len(s.PINS),14);b=s.prev.encode(s.PINS);self.assertEqual(s.review(b,s.core.h(b)),s.PINS)
        for k in s.PINS:
            a=dict(s.PINS);del a[k];blob=s.prev.encode(a)
            with self.assertRaisesRegex(ValueError,'fourteen'):s.review(blob,s.core.h(blob))
        with self.assertRaisesRegex(ValueError,'unbound'):s.review(b+b' ',s.core.h(b))
        with self.assertRaisesRegex(ValueError,'changed original'):s.refusal(b'Error: src0 and dst tensor should be the same step')
        with self.assertRaisesRegex(ValueError,'fresh lease'):s.register(SimpleNamespace(CASES={}))

    def test_systemexit_is_recorded_after_scopes_restore(self):
        # Exercising error propagation/persistence only. No device or fake
        # receipt is ever used as C109 success. Test with CheckedRuntime-like
        # cleanup and a genuine SystemExit(1) from the builder boundary.
        written={};entered=[];path=list(sys.path)
        def rt(row,unused,fn):
            try:entered.append('runtime');raise SystemExit(1)
            finally:row['process_math_modes_restored']=True
        from contextlib import ExitStack
        with ExitStack() as ctx:
            p=lambda *a,**kw: ctx.enter_context(patch(*a,**kw));po=lambda *a,**kw:ctx.enter_context(patch.object(*a,**kw))
            po(s,'register',return_value=('1',set()));po(s,'history',return_value={'pins':s.PINS,'build_refusal':{'model_calls':0}})
            po(s.c,'check_private_runtime_root');po(s.c,'read_small',side_effect=[(s.RUN+'\n').encode(),b'omp-test']);po(s.core,'h',return_value=s.old.ref.OMP);po(s.ctypes,'CDLL');po(s.signal,'signal');po(s.c,'SDK',SimpleNamespace(resolve=lambda **kw:None));po(s.c,'with_checked_runtime',side_effect=rt);po(s.c,'write_new',side_effect=lambda file,raw:written.__setitem__(file.name,raw));p('sys.argv',['c109','--diagnostic'])
            p('sys.modules',dict(sys.modules,round43_cases=SimpleNamespace(),round43_guard=SimpleNamespace(verified=lambda *_:lambda:True)))
            self.assertEqual(s.main(),1)
        d=json.loads(written['receipt.json']);self.assertEqual(entered,['runtime']);self.assertEqual(sys.path,path);self.assertEqual(d['error_type'],'SystemExit');self.assertTrue(d['runtime']['process_math_modes_restored']);self.assertFalse(d['completed']);self.assertIsNone(d['artifact'])

if __name__=='__main__':unittest.main()
