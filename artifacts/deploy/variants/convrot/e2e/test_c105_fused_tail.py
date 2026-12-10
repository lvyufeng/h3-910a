"""C105 source/CPU only. No accelerator compiler or accelerator imports."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from . import c105_fused_tail as runner, c105_tik_limb as alg

HERE=Path(__file__).parent

def row_shift(x):
    # Emulate 910A cast directions by considering both RNE and a one-ulp pivot
    # displacement. The actual residual/offset production recipe is independent
    # of the original Half cast's direction; input is always the original FP32.
    x=np.asarray(x,dtype=np.float32);p=x.astype('f2').max().astype('f4');delta=(x-p).astype('f2').max().astype('f4');return np.float32(p+delta+np.float32(.0625))

def split(e):
    e=np.asarray(e,dtype='f4');x=e*np.float32(2**15);hi=np.where(x<2**-14,0,x).astype('f2');rx=e-hi.astype('f4')*np.float32(2**-15);y=rx*np.float32(2**26);lo=np.where(np.abs(y)<2**-14,0,y).astype('f2');return hi,lo

def online(scores,values,cut,mask):
    z=np.float32(0);num=np.float32(0);prev=None
    for i in range(0,len(scores),cut):
        s=scores[i:i+cut].copy();v=values[i:i+cut];ok=mask[i:i+cut];s[~ok]=-32768.;local=row_shift(s);now=max(local,prev) if prev is not None else local;dec=np.exp(np.float32(prev-now)) if prev is not None else np.float32(0);e=np.exp(s-now).astype('f4');e[~ok]=0;hi,lo=split(e);num=num*dec+(hi.astype('f4')@v.astype('f4'))*2**-15+(lo.astype('f4')@v.astype('f4'))*2**-26;z=z*dec+e.sum(dtype='f4');prev=now
    return np.float16(num/z), np.float32(np.log(z)+prev)

class Program(unittest.TestCase):
    def test_real_source_exact_dual_mmad_and_single_online_update(self):
        f=HERE.parent/'flash_attention_fwd_v1.py';a=alg.forward_source(f.read_bytes());tree=ast.parse(a);fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='output_compute');op=[n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='mmad_compute'];self.assertEqual([x.args[0].id for x in op],['hi','lo']);self.assertTrue(all(any(k.arg=='precision_type' and k.value.id=='FP32' for k in x.keywords) for x in op));self.assertIn(b'2.**-26',a);self.assertIn(b'2.**-15',a)
        b=alg.softmax_source((HERE/'c79_tik_softmax.py').read_bytes());ast.parse(b);self.assertEqual(b.count(b'tail(0.0)'),1);self.assertLess(b.index(b'tail(0.0)'),b.index(b'c105_signed_low_l1'));self.assertLess(b.index(b't.h_reduce_sum(lm,fold,1)'),b.index(b'c105_signed_low_l1'));self.assertIn(b'return (p,pl),li,mi,update',b)
        for fn in (alg.forward_source,alg.softmax_source):
            with self.assertRaises(ValueError):fn(b'unpinned original')
        space=alg.footprint();self.assertEqual(space['each_p_l1'],14336);self.assertLess(space['pv_or_update_ub'],256<<10);self.assertLess(space['l1_main_plus_prefetch'],1<<20)

    def test_full_domain_shift_and_signed_compensation(self):
        rng=np.random.default_rng(105);endpoints=np.linspace(-16384,16384,40003,dtype='f4');p=endpoints.astype('f2').astype('f4');delta=(endpoints-p).astype('f2').astype('f4');upper=(p+delta)+np.float32(.0625);self.assertTrue(((upper>=endpoints)&(upper-endpoints<=.125)).all())
        for _ in range(100):
            x=rng.uniform(-16384,16384,112).astype('f4');self.assertTrue(x.max()<=row_shift(x)<=x.max()+.125)
        # Positive and negative residuals. A one-term Half loses the true
        # weighted difference; two scaled Half MMADs recover it over separated
        # KV tiles, including a spurious extremal key and nonzero V in padding.
        s=np.zeros(224,'f4');s[0]=2**-13;s[112]=-2**-13;s[222:]=16384.;v=np.zeros(224,'f2');v[0]=4096.;v[112]=-4096.;v[222:]=30000.;ok=np.arange(224)<222
        y,lse=online(s,v,112,ok);p=np.exp(s[ok].astype('d')-s[ok].max());gold=p@v[ok].astype('d')/p.sum();self.assertLess(abs(float(y)-gold),1.e-5);self.assertGreater(gold,.004);self.assertLess(abs(float(lse)-float(np.log(p.sum())+s[ok].max())),1.e-5)
        e=np.exp(np.linspace(-80,0,10001,dtype='f4'));hi,lo=split(e);self.assertTrue(np.isfinite(hi).all() and np.isfinite(lo).all() and (lo<0).any() and (lo>0).any());recon=hi.astype('d')*2**-15+lo.astype('d')*2**-26;self.assertTrue((np.abs(recon-e)<=e.astype('d')*2**-20+2**-40).all())

    def test_actual_failed_site_and_private_gate(self):
        hist=runner.base.prior((HERE/'ts58_c89_20261210.json').read_bytes());n=runner.q100.prior((HERE/'ts58_c92_20261210.json').read_bytes(),hist);s=n['walks']['first']['layers'][45];self.assertEqual(s['oracle']['violations'],2);self.assertEqual(s['sample_sha256'],runner.q100.BAD_SAMPLE);self.assertNotEqual(runner.SYM,runner.core.SYMBOL);self.assertEqual((runner.LIMIT,runner.MARGIN),(600,730));self.assertEqual(runner.core.h((HERE/'c100_tail_precision.py').read_bytes()),runner.C100_SRC)
        with self.assertRaises(ValueError):runner.register(SimpleNamespace(CASES={}))
        accepted=runner.passed_c100((HERE/'ts58_c100_20261210.json').read_bytes());self.assertEqual(accepted['input_sha256'],runner.base.STOP);self.assertEqual(accepted['reference_sha256'],runner.q100.GOLD45);self.assertTrue(accepted['oracle']['passed']);a,b=runner.cancellation_formula();self.assertGreater(a,.17);self.assertLess(a,.19);self.assertAlmostEqual(b,np.log(12990),places=6)
        p=dict(runner.PINS);blob=runner.prev.encode(p);self.assertEqual(runner.review(blob,runner.core.h(blob)),p);self.assertEqual(len(p),12)
        p.pop('c100_gate');blob=runner.prev.encode(p)
        with self.assertRaises(ValueError):runner.review(blob,runner.core.h(blob))
        with self.assertRaises(ValueError):runner.review(b'{}',runner.core.h(b'{}'))

if __name__=='__main__':unittest.main()
