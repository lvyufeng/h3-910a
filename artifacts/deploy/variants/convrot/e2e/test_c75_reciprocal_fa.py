"""Source/geometry tests only, no CANN compile, remote access or SDK changes."""
import ast,hashlib,math
from pathlib import Path
import unittest
import numpy as np
from . import c75_reciprocal_fa as m

class Reciprocal(unittest.TestCase):
    def test_fixed_pair_only_and_no_stray_patch(self):
        p=Path(__file__).resolve();root=next(d for d in p.parents if (d/'artifacts/diagnostics/910a-core-audit/source/tik_ops_utils.py').is_file());src=(root/'artifacts/diagnostics/910a-core-audit/source/tik_ops_utils.py').read_bytes();fixed=m.patch_source(src);d0=src.splitlines();d1=fixed.splitlines();changes=[(i+1,a,b) for i,(a,b) in enumerate(zip(d0,d1)) if a!=b];self.assertEqual([z[0] for z in changes],[295,296]);self.assertEqual(len(d0),len(d1));self.assertTrue(all(b.replace(b'(256 // DTYPE_SIZE[dtype])',b'mask_len')==a for i,a,b in changes));self.assertNotEqual(hashlib.sha256(fixed).hexdigest(),m.PINS['tik_ops_utils'])
        with self.assertRaises(ValueError):m.patch_source(src+b' ')
        # Evaluate the actual *index* literals from the two source ASTs: a
        # numerical example with distinct denominators catches wrong source or
        # destination offsets, even if one happened to cover every destination.
        def offsets(txt):
            mod=ast.parse(txt);fn=next(n for n in ast.walk(mod) if isinstance(n,ast.FunctionDef) and n.name=='calc_vec_rec');call=sorted([n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='vec_rec_high_preci'],key=lambda a:a.lineno)[1];return [ast.unparse(arg.slice.lower) for arg in call.args[1:3]]
        self.assertEqual(offsets(src),['repeat_times * mask_len']*2);self.assertEqual(offsets(fixed),['repeat_times * (256 // DTYPE_SIZE[dtype])']*2)
        for rows in (48,64,112,128,129,224):
            rep,tail=divmod(rows,64);want=np.reciprocal(np.arange(1,rows+1,dtype=np.float64));old=np.zeros(rows);new=np.zeros(rows);old[:rep*64]=new[:rep*64]=want[:rep*64]
            for x,i in [(old,rep*tail),(new,rep*64)]:x[i:i+tail]=want[i:i+tail]
            self.assertEqual(np.flatnonzero(old!=want).tolist(),m.old_unwritten(rows));np.testing.assert_array_equal(new,want)

    def test_anchor_overlap_five_of_twelve(self):
        self.assertEqual(m.old_unwritten(112),list(range(96,112)));self.assertEqual([i for h,i in m.q.ANCHORS if i%112 in m.old_unwritten(112)],[111,1790,12989,12990,12991]);self.assertTrue(all((0,i) in m.ANCHORS for i in (95,96,111,112)));self.assertEqual(len(m.ANCHORS),len(set(m.ANCHORS)))

    def test_population_oracle_including_extra_boundary_anchors(self):
        for tag in m.raw.CASES[:3]:
            out,lse=m.formula(np,tag,m.ANCHORS);orig=m.q.analytic(np,tag);np.testing.assert_array_equal(orig,out[:len(orig)]);np.testing.assert_array_equal(m.raw.analytic_lse(np,tag),lse[:len(orig)]);self.assertEqual(out.shape,(len(m.ANCHORS),128));self.assertEqual(len(lse),len(m.ANCHORS));self.assertTrue(np.isfinite(lse).all())
            bad=out.copy();bad[0,1]+=1.;metrics=m.compare(np,bad,out,'synthetic');self.assertEqual(metrics['violations_per_anchor'],[1]+[0]*(len(m.ANCHORS)-1));self.assertFalse(metrics['passed'])

if __name__=='__main__':unittest.main()
