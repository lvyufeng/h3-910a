"""Offline source, bound and online-softmax tests. Never constructs TBE locally."""
import ast,hashlib,json,math
from pathlib import Path
import unittest

import numpy as np
from . import c79_centered_fa as a, c79_tik_softmax as k

class Centered(unittest.TestCase):
    def test_wide_source_changes_bind_the_three_qk_paths_and_leave_pv_untouched(self):
        p=Path(__file__).resolve().parent.parent/'flash_attention_fwd_v1.py';s=p.read_bytes();fixed=k.changed_forward(s)
        def body(src):return {n.name:ast.unparse(n) for n in ast.walk(ast.parse(src)) if isinstance(n,ast.FunctionDef)}
        old,new=body(s),body(fixed);self.assertEqual({n for n in old if old[n]!=new[n]},{'compute_in_each_kv_block','compute_in_each_q_block','output_norm_and_write'});self.assertEqual(new['output_compute'],old['output_compute']);self.assertNotIn('h_cast(mi_ub_fp32',new['output_norm_and_write']);self.assertIn('mi_ub_fp32 = mi_ub',new['output_norm_and_write']);self.assertIn('Tensor(FP32, (self.Bc // 16, q_blk_h_aligned, 16)',new['compute_in_each_q_block']);self.assertIn('Tensor(FP32, (q_blk_h_aligned,), scope=UB, name=\'mi_ub\')',new['compute_in_each_q_block']);self.assertEqual(sum(new[n].count('precision_type=FP32') for n in ('compute_in_each_q_block','compute_in_each_kv_block')),3)
        with self.assertRaises(ValueError):k.changed_forward(s+b' ')

    @staticmethod
    def digital(scores,values,live,bc,*,narrow_scores=False):
        denom=np.float32(0);out=np.zeros(values.shape[1],np.float32);mx=None
        for pos in range(0,len(scores),bc):
            z=scores[pos:pos+bc].copy();z[max(0,live-pos):]=-65504.;shift=z.astype(np.float16).max().astype(np.float32);new=shift if mx is None else max(mx,shift);a=np.float32(0) if mx is None else np.exp(mx-new);mx=new
            u=z.astype(np.float16).astype(np.float32) if narrow_scores else z;e=np.exp(u-new);e[max(0,live-pos):]=0.;denom=a*denom+e.sum(dtype=np.float32);out=a*out+(e.astype(np.float16).astype(np.float32)[:,None]*values[pos:pos+bc]).sum(0,dtype=np.float32)
        return out/denom, np.log(denom)+mx

    def test_shift_estimate_preserves_score_differences_and_padded_tail(self):
        # Distinct wide scores collapse to the *same* half; this isolates
        # subtracting the shift from the original score versus its Half copy.
        n=224;live=n-2;s=np.tile(np.array([32.002,32.014],np.float32),n//2);v=np.tile(np.array([[-12.,1.25],[12.,-.75]],np.float32),(n//2,1));v[-2:]=65000.
        gold=(np.exp(s[:live,None]-s[:live].max())*v[:live]).sum(0)/np.exp(s[:live]-s[:live].max()).sum();f,l=self.digital(s,v,live,112);h,_=self.digital(s,v,live,112,narrow_scores=True);self.assertTrue(np.allclose(f,gold,atol=.002,rtol=.005));self.assertFalse(np.allclose(h,gold,atol=.002,rtol=.005));self.assertAlmostEqual(float(l),float(np.log(np.exp(s[:live]-s[:live].max()).sum())+s[:live].max()),places=4);s[-2:]=300.;v[-2:]=-387.;zz,ll=self.digital(s,v,live,112);np.testing.assert_array_equal(f,zz);self.assertEqual(l,ll)

    def test_complete_tile_geometry_and_general_shift_protocol(self):
        self.assertEqual((k.M//k.BR,k.M//k.BC,k.L%k.BC),(203,116,110));self.assertEqual((k.M%k.BR,k.M%k.BC,k.L%16),(0,0,14));self.assertEqual(a.DOMAIN['score_abs_bound'],16384);self.assertFalse(a.DOMAIN['layer_specific_constants']);self.assertEqual(a.A[:18],a.old.ANCHORS);self.assertEqual(len(a.A),len(set(a.A)));self.assertGreater(len(a.A),18)
        # Under bound, nearest Half at worst 8 away; max over live keys must
        # remain representable after exp and single P-cast.
        v=np.linspace(-k.LIMIT,k.LIMIT,32769).astype('float32')+.002;v=np.clip(v,-k.LIMIT,k.LIMIT);self.assertLessEqual(np.max(np.abs(v-v.astype('float16').astype('float32'))),8.);self.assertLess(math.exp(8.),65504.)

    def test_tree_history_and_success_artifact_are_fail_closed(self):
        raw=(Path(__file__).parent/'ts58_c76_20261210.json').read_bytes();a.check_history(raw)
        with self.assertRaises(ValueError):a.check_history(raw+b' ')
        def fixture():return {'cases':{k:{'candidate':{'passed':True},'control':{'passed':k!=a.raw.CASES[-1],'clean':{'sample':{'violations_per_anchor':[7,3]+[0]*24}}}} for k in a.raw.CASES}}
        ar={'object_sha256':'dummy'};r=fixture();self.assertTrue(a.enroll(r,ar));self.assertIs(r['artifact'],ar);r=fixture();r['cases']['last_valid']['candidate']['passed']=False;self.assertFalse(a.enroll(r,ar));self.assertIsNone(r['artifact']);r=fixture();r['cases'][a.raw.CASES[-1]]['control']['clean']['sample']['violations_per_anchor'][0]=6;self.assertFalse(a.enroll(r,ar));self.assertIsNone(r['artifact'])

if __name__=='__main__':unittest.main()
