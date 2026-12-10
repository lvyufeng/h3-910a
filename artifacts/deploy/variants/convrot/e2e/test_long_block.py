"""Offline long-sequence orchestration tests. No model checkpoint or accelerator.

The toy projection below is a test double, never imported by the target path.
Numerical admission still requires real C43 hashes on the authorized 910A.
"""
from pathlib import Path
import hashlib,json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from . import long_block as b


class LongSequence(unittest.TestCase):
    def test_c47_observed_extent_not_a_fixed_token_count(self):
        # C47's PNG pair/benchmark text, NOT an assertion about ts-133.
        r=json.loads((Path(__file__).parent/'ts58_c47_20261210.json').read_bytes());t=r['tag_runs'][-1][1]
        self.assertEqual(t,734); self.assertEqual(sum(e-a for a,e,k in r['tag_runs'] if k==0),704)
        planned_live=t+12256; padded=(-planned_live)%64+planned_live
        self.assertEqual((planned_live,padded,padded-planned_live),(12990,12992,2))
        tiles=b.geometry(planned_live,padded);self.assertEqual(len(tiles),13);self.assertEqual(tiles[-1],(12288,12992))
        self.assertEqual(b.workspace_bytes(padded,padded),5321689088)
        self.assertEqual(len(b.geometry(65,128,tile=64)),2);self.assertEqual(b.geometry(63,64),[(0,64)])
        for bad in [(12990,13056),(12990,12990),(0,64),(65,64),(16.0,64)]:
            with self.assertRaises(ValueError):b.geometry(*bad)
        for bad in (-64,65,1280,True):
            with self.assertRaises(ValueError):b.geometry(1001,1024,tile=bad)
        for bad in ((-16,0),(32,16),(12992,13001)):
            with self.assertRaises(ValueError):b.workspace_bytes(*bad)

    def test_intersect_preserves_every_modality_across_edges(self):
        seg=[(0,9,0,1),(9,100,2,0),(100,172,1,2),(172,192,0,0)]
        original=[(tm,mod) for a,z,tm,mod in seg for i in range(a,z)]
        for lo,hi in ((0,64),(64,128),(128,192),(96,102),(12,16)):
            sub=b.local_segments(seg,lo,hi); self.assertEqual([(tm,k) for a,z,tm,k in sub for _ in range(a,z)],original[lo:hi]);self.assertEqual(sub[0][0],0);self.assertEqual(sub[-1][1],hi-lo)
        for bad in ([seg[0],(10,192,0,0)],[(0,99,1,2),(98,192,0,2)]):
            with self.assertRaises(ValueError):b.local_segments(bad,0,192)

    def test_toy_full_attention_matches_three_tiles_observes_distant_key_and_ignores_tail(self):
        import torch as t
        g=t.Generator().manual_seed(238); m,h,heads,d,f,live=192,32,2,128,64,177
        class Torch:
            npu=SimpleNamespace(synchronize=lambda:None)
            def __getattr__(self,key):return getattr(t,key)
        fake=Torch();x=b.lane._bf16_rne(t,t.randn((m,h),generator=g)*.2,False)
        def words(v):return b.lane.word_store(t,v.contiguous())
        class Layer:
            def __init__(self): self.rows={key:[] for key in b.OPS}
            def aux(self,key):
                if key=='adaln_proj.linear.weight':return t.zeros((18*h,8),dtype=t.float16)
                if key=='adaln_proj.linear.bias':return t.full((18*h,),.5,dtype=t.float16)
                wide=d if key in ('attn.q_norm.weight','attn.k_norm.weight') else h;return words(t.ones(wide))
            def project(self,key,v,diagnostic=False):
                if not diagnostic or v.storage_offset()!=0: raise AssertionError('uncertified projection ABI')
                self.rows[key].append(len(v));size={'qkv':3*heads*d,'out':h,'fc1':2*f,'fc2':h}[key]
                return words(v.repeat(1,(size+v.shape[1]-1)//v.shape[1])[:,:size]*.375)
        pos=t.randn(m,48,generator=g);co=b.lane._bf16_rne(t,pos.cos(),False)[:,None,:];si=b.lane._bf16_rne(t,pos.sin(),False)[:,None,:]
        tv=t.randn(3,8,generator=g);seg=[(0,9,0,1),(9,100,2,0),(100,158,1,2),(158,live,0,0),(live,m,0,0)]
        def run(v,tile,poison):
            layer=Layer();fa_calls=[]
            def fa(q,k,w,n_pad):
                fa_calls.append((q.shape,len(k.shape),n_pad));self.assertEqual(q.shape, (1,heads,m,d));self.assertEqual(n_pad,m-live)
                # Test-only FP32 normalization across ALL keys, mask same tail.
                scores=t.matmul(q.float(),k[:,:,:live].float().transpose(-1,-2))/d**.5
                return (scores.softmax(-1)@w[:,:,:live].float()).half()
            with patch.multiple(b,H=h,HEADS=heads,D=d,F=f): out,sts,counts=b._once(fake,layer,v,co,si,tv,seg,live,fa,tile=tile,collect=True,poison=poison)
            self.assertEqual(counts,{k:len(vals) for k,vals in layer.rows.items()})
            self.assertEqual(len(fa_calls),1)
            for key in b.OPS:self.assertEqual(layer.rows[key],[e-a for a,e in b.geometry(live,m,tile=tile)])
            self.assertEqual(sts['block_output'],b._proof(t,out,live));return out,sts
        full,sg=run(x,192,False);split,st=run(x,64,False);poisoned,sp=run(x,64,True)
        self.assertTrue(t.equal(full,split));self.assertEqual(sg,st);self.assertTrue(t.equal(split[:live],poisoned[:live]));self.assertEqual(st,sp)
        other=x.clone();other[128:live]*=-1.;remote,_=run(other,64,False)
        self.assertFalse(t.equal(remote[:64],split[:64]),'first tile must be influenced by last valid tile')

    def test_stack_not_opened_before_reference_and_guard(self):
        from unittest.mock import Mock
        ref=json.loads((Path(__file__).parent/'ts58_c43_20261210.json').read_bytes());self.assertEqual(ref['first_stations'],b.c.PINS)
        self.assertEqual(b.GOLD_SHA,hashlib.sha256((Path(__file__).parent/'ts58_c43_20261210.json').read_bytes()).hexdigest())
        e=object.__new__(b._Engine);e.block_ok=True;e.stack_ok=False;e._run=Mock()
        with self.assertRaises(ValueError):e.run(None,{}, {},depth=50)
        e._run.assert_not_called();e.closed=True;e.failed=False;e.owner=(b.os.getpid(),b.threading.get_ident());e.guard=lambda:True
        with self.assertRaises(ValueError):e.admit_stack({})
        with patch.object(b.c.ls.bp,'_runtime_guard') as rt:
            with self.assertRaises(ValueError):
                with b.admitted_long(None,None,None,authorize=lambda:False,process_limit_bytes=1,extra_reserve_bytes=1,report={}):pass
            rt.assert_not_called()

if __name__=='__main__':unittest.main()
