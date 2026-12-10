"""C103 offline source/ordering tests. No model files, NPU or lease use."""
import copy
import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from . import c103_decoder_tile as a, c70_fenced_decoder_fa as original
from .. import run_i8_micro as runtime

HERE = Path(__file__).resolve().parent


def receipt():
    return (HERE/'ts58_c101_20261210.json').read_bytes()


def gate_fixture():
    # Structural test only. No historical clock lease or gate file fabricated
    # for execution. The real source insists on the externally supplied SHA.
    return dict(scope='convrot_ts58_card0_c101',run_id='e2e20261210c101',project_in_progress_verified=True,
                start_comment='https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-'+a.C101_COMMENT,
                sources={**dict.fromkeys(a.fa.MANIFEST,'a'*64),**a.PINS},
                lease=dict(host='ts-58',pool='dormant',note='#30:e2e20261210c92'),
                clock={},cann_env_sha256=a.pin.FULL_CANN,bridge_sha256=runtime.BRIDGE_SHA)


class Admission(unittest.TestCase):
    def test_strict_history_authentication_with_structural_gate_fixture_only(self):
        raw=receipt()
        self.assertEqual(a.sha(raw),a.C101_RECEIPT)
        g=gate_fixture()
        b=json.dumps(g).encode()
        with self.assertRaisesRegex(ValueError,'historical execution-gate bytes'):
            a.history(original,raw,b,runtime)
        with patch.object(a,'C101_GATE',a.sha(b)):
            src,r=a.history(original,raw,b,runtime)
            self.assertEqual(src,g['sources'])
            self.assertEqual(len(src),30)
            self.assertTrue(r['historical_gate_never_authorizes'])
            self.assertAlmostEqual(r['first_site_wall_s'],.27867087)
            with self.assertRaisesRegex(ValueError,'frozen C101'):
                a.history(original,raw+b' ',b,runtime)
        g['sources']['c101_decoder_fast.py']='c'*64
        changed=json.dumps(g).encode()
        with patch.object(a,'C101_GATE',a.sha(changed)), self.assertRaisesRegex(ValueError,'manifest differs'):
            a.history(original,raw,changed,runtime)

    def test_fresh_registration_needs_complete_manifest_and_distinct_comment(self):
        args=dict(CASES={'c103':('c103_decoder_tile',600,730,[])},COMMENT='1',files=lambda _:tuple(a.MANIFEST),
                  parent=lambda _:a.PARENT,comment=lambda _:'12345')
        self.assertEqual(a.registration(NS(**args)),'12345')
        self.assertEqual(len(a.MANIFEST),31)
        for change in (dict(files=lambda _:tuple(a.fa.MANIFEST)),dict(parent=lambda _:a.fa.PARENT),dict(comment=lambda _:a.C101_COMMENT)):
            with self.assertRaisesRegex(ValueError,'wrong C103 manifest'):
                a.registration(NS(**(args|change)))

    def test_decide_extent_before_any_block_and_keep_twenty_gib_cap(self):
        GiB=1<<30
        self.assertEqual(a._plan(9*GiB,GiB,27*GiB,GiB)['planned_blocks'],36)
        self.assertEqual(a._plan(14*GiB,GiB,27*GiB,GiB)['planned_blocks'],4)
        self.assertEqual(a._plan(9*GiB,GiB,6*GiB,GiB)['planned_blocks'],4)
        self.assertEqual(a._plan(9*GiB,GiB,16*GiB,4*GiB)['conservative_additional_bytes'],31*GiB//2)
        with self.assertRaisesRegex(ValueError,'neither full original'):
            a._plan(14*GiB,GiB,3*GiB,GiB)

    def test_live_site_gate_must_pass_both_independent_refs_and_every_word(self):
        proof=a._gate_summary(json.loads(receipt())['actual_first_attention']['c101'])
        a._check_site(proof)
        for mode,key,val in (('poison_tail','full_live_half_word_differences_vs_clean',1),
                             ('clean_duplicate','full_live_lse_word_differences_vs_clean',1),('restored','used_full_live_key_count',1796)):
            bad=copy.deepcopy(proof)
            bad['legs'][mode][key]=val
            with self.assertRaisesRegex(ValueError,'coverage/stability'):
                a._check_site(bad)
        for key in ('strict_c77_metrics','independent_tree_metrics'):
            bad=copy.deepcopy(proof)
            bad['legs']['clean'][key].update(max_abs=a.fa.ABS+.000001,nearest_half_floor_above_cap=1)
            with self.assertRaisesRegex(ValueError,'strict FP32 gate'):
                a._check_site(bad)
        bad=copy.deepcopy(proof)
        del bad['legs']['restored']
        with self.assertRaisesRegex(ValueError,'incomplete independently gated'):
            a._check_site(bad)


class Ordering(unittest.TestCase):
    def _mock_path(self, cap, reject=None):
        # Test only the observer wiring and failure/unwind, not native math.
        torch_api=NS(float16=torch.float16,float32=torch.float32,is_autocast_enabled=lambda _:True,
                     get_autocast_dtype=lambda _:torch.float16,npu=NS(max_memory_reserved=lambda _:0))
        row={}
        walk=a.Walk(cap,row)
        x=torch.ones(1,dtype=torch.float32)
        class Attn(torch.nn.Module):
            def forward(self,x):
                i=walk.start_fa()
                if i==reject:
                    raise ValueError('injected unqualified Q/K/V')
                walk.r['sites'][str(i)]={}
                walk.pass_fa(i)
                return x
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.attn=Attn()
            def forward(self,x):
                return self.attn(x)
        b=tuple(Block() for _ in range(a.BLOCKS))
        inner=NS(post_quant_conv=torch.nn.Identity())
        dec=NS(x_embedder=torch.nn.Identity(),norm_out=torch.nn.Identity(),proj_out=torch.nn.Identity())
        modules=(inner.post_quant_conv,dec.x_embedder,dec.norm_out,dec.proj_out,*b,*(z.attn for z in b))
        with patch.object(a,'_tensor',return_value={'finite':True}):
            try:
                with ExitStack() as stack:
                    a._install_hooks(stack,torch_api,original,inner,dec,b,walk,x.device,lambda:True,{})
                    y=dec.x_embedder(inner.post_quant_conv(x))
                    for block in b:
                        y=block(y)
                    y=dec.proj_out(dec.norm_out(y))
                    walk.finish(True)
            except a.PrefixStop as ex:
                self.assertIs(ex,walk.stop)
                walk.finish(False)
            except ValueError as ex:
                if reject is None:
                    raise
                self.assertEqual(str(ex),'injected unqualified Q/K/V')
            finally:
                self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in modules))
        return walk,row

    def test_observers_require_all_thirty_six_real_invocations_before_projection(self):
        w,r=self._mock_path(a.BLOCKS)
        self.assertEqual(r['blocks_completed'],list(range(36)))
        self.assertEqual(r['qualified_attention_returns'],list(range(36)))
        self.assertEqual(set(r['stations']),{'post_quant','embed','norm','projection'})
        self.assertEqual(w.state,'tile:out')
        self.assertEqual((a.PATCHES,a.TOKENS,a.PIXELS,a.TILE_WORDS),(1792,1797,(1,3,28,256,256),5505024))

    def test_natural_prefix_and_rejected_later_site_never_cross_boundary(self):
        w,r=self._mock_path(a.PREFIX)
        self.assertEqual(r['blocks_completed'],[0,1,2,3])
        self.assertEqual(r['intentional_stop_before_block'],4)
        self.assertNotIn('projection',r['stations'])
        with self.assertRaisesRegex(ValueError,'incomplete native block walk'):
            w.finish(True)
        w,r=self._mock_path(a.BLOCKS,reject=1)
        self.assertEqual(r['blocks_entered'],[0,1])
        self.assertEqual(r['qualified_attention_returns'],[0])
        self.assertEqual(r['blocks_past_original_attention_projection'],[0])
        self.assertEqual(r['blocks_completed'],[0])
        self.assertEqual(w.state,'flash:running')

    def test_storage_identity_detects_replaced_master_without_any_weights(self):
        m=torch.nn.Linear(4,2).eval()
        snap,total=a._snapshot((m,m))  # aliases are counted once
        self.assertEqual(total,40)
        self.assertTrue(a._tensors(torch,(m,),torch.device('cpu')))
        self.assertEqual(a._snapshot((m,))[0],snap)
        m.weight=torch.nn.Parameter(m.weight.detach().clone())
        self.assertNotEqual(a._snapshot((m,))[0],snap)
        m.half()
        self.assertFalse(a._tensors(torch,(m,),torch.device('cpu')))


if __name__=='__main__':
    unittest.main()
