"""CPU orchestration/provenance tests only; no actual raw H3 logits or benchmarks."""
from pathlib import Path
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import c51_long as run


class Primary(unittest.TestCase):
    def test_c49_metadata_pins_not_previous_toy_rows(self):
        ref=json.loads((Path(__file__).parent/'ts58_c49_20261210.json').read_bytes())['packing'];run.check_plan(ref)
        changes=[dict(cu_seqlens=[0,12990,13056]),dict(presentation_rows=105),dict(pad_rows=66),dict(video_rows=560),dict(frames=106)]+[{k:'0'*64} for k in run.PACK_PINS]
        for d in changes:
            with self.subTest(d=d),self.assertRaisesRegex(ValueError,'different primary'):run.check_plan(ref|d)
        self.assertEqual((run.LIMIT,run.RESERVE),(20<<30,3<<30));self.assertEqual(run.lb.geometry(12990,12992)[-1],(12288,12992))

    def test_returns_actual_raw_video_audio_and_preserves_role_clocks(self):
        calls=[];token=object();hidden=object();last=object();v=SimpleNamespace(shape=(11200,96));a=SimpleNamespace(shape=(356,32));layout=SimpleNamespace(n=12992,pad=2,audio=356,video=11200)
        dev=SimpleNamespace(npu=SimpleNamespace(synchronize=lambda:None));pos=object();rows=tuple(object() for _ in range(4));owner=self
        class Packed:
            def step(self,tv,ta,aug,p):
                owner.assertEqual((tv,ta,aug,p),(.8,.2,.98,pos));calls.append('step');return {'live':12990,'times':(.2,.8,.98),'order_token':token},(.8,.2,.98)
        class IO:
            def embed(self,l,*args):owner.assertEqual((l,args),(layout,rows));calls.append('embed');return hidden
            def finish(self,l,h,times):owner.assertEqual((l,h,times),(layout,last,(.8,.2,.98)));calls.append('finish');return v,a
        class Engine:
            def run(self,h,m,r,*,depth,verify):
                owner.assertIs(h,hidden);owner.assertEqual((depth,verify,m['order_token']),(50,True,token));calls.append('stack');r.update(depth=50,global_attention_calls=50,layers=[{'live_output_sha256':'def'}]*50,valid_keys=12990,projection_tile_calls=dict.fromkeys(run.lb.OPS,650));return last
        packed=Packed();packed.layout=layout;r={}
        with patch.object(run.lb,'_proof',return_value='def'),patch.object(run,'fp32_receipt',side_effect=lambda t,x:{'shape':list(x.shape)}):
            yy,zz=run.full_step(dev,Engine(),IO(),packed,pos,*rows,.8,.2,.98,r)
        self.assertEqual(calls,['step','embed','stack','finish']);self.assertIs(yy,v);self.assertIs(zz,a);self.assertNotEqual(r['model_clock_rows'],r['head_role_times']);self.assertEqual(r['final_live_words_sha256'],'def')

    def test_missing_tile_or_key_rejected_before_heads(self):
        from unittest.mock import Mock
        p=SimpleNamespace(layout=SimpleNamespace(n=12992,pad=2));t=Mock();io=Mock()
        def run_bad(h,md,r,depth,verify):r.update(depth=50,global_attention_calls=50,layers=[{}]*50,valid_keys=12990,projection_tile_calls=dict.fromkeys(run.lb.OPS,649));return None
        with self.assertRaisesRegex(ValueError,'coverage'):run._call_hidden(t,SimpleNamespace(run=run_bad),io,p,None,{'live':12990},(.1,.2,.999),{},verify=False)
        io.finish.assert_not_called()

if __name__=='__main__':unittest.main()
