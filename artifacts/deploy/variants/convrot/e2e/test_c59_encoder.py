"""CPU-only: immutable controls, ephemeral hidden handoff, bounded receipt and atomic order."""
import hashlib,json
from pathlib import Path
from unittest.mock import Mock,patch
import unittest
from . import c59_encoder as c,wide_encoder_lane as w

class RealEncoderRunner(unittest.TestCase):
    def test_prior_identity_c56_vision_failure_only(self):
        root=Path(__file__).parent;raw=[(root/f'ts58_c{x}_20261210.json').read_bytes() for x in (52,53,56)];env={f'H3_C{x}_RECEIPT_SHA256':hashlib.sha256(b).hexdigest() for x,b in zip((52,53,56),raw)}
        c.controls(*raw,env);self.assertEqual(c.P56,env['H3_C56_RECEIPT_SHA256'])
        with self.assertRaises(ValueError):c.controls(*raw[:2],raw[2]+b' ',env)
        with self.assertRaises(ValueError):c.controls(*raw,{**env,'H3_C56_RECEIPT_SHA256':'0'*64})

    def test_frozen_source_hashes(self):
        root=Path(__file__).parent
        for k,h in c.EXTRA.items():self.assertEqual(hashlib.sha256((root/k).read_bytes()).hexdigest(),h)

    def test_native_sink_keeps_true_inprocess_objects_only(self):
        timeline=[];out,tags=object(),object();r={}
        def forward(t,auth,rep,caps,publish):
            timeline.append('forward');publish({'pass':True});timeline.append('cleanup');return out,tags
        def sink(x,y):self.assertIs(x,out);self.assertIs(y,tags);timeline.append('sink')
        with patch.object(w,'_owned_forward',side_effect=forward):w.execute(Mock(),lambda:True,r,{},publish=lambda metadata:timeline.append('metadata'),hidden_sink=sink)
        self.assertEqual(timeline,['forward','metadata','cleanup','sink']);self.assertNotIn(out,r.values())
        with patch.object(w,'_owned_forward',side_effect=RuntimeError('stopped')),self.assertRaisesRegex(RuntimeError,'stopped'):w.execute(Mock(),lambda:True,r,{},publish=Mock(),hidden_sink=Mock(side_effect=AssertionError('unsafely called')))

    def test_receipt_is_bounded_not_tensor_output(self):
        io=Mock();p=Path('/unused');c._publish(io,p,'01-hidden.json',{'sha256':'f'*64});io.write_new.assert_called_once();_path,payload=io.write_new.call_args.args;self.assertEqual(_path,p/'01-hidden.json');self.assertEqual(set(json.loads(payload)),{'sha256'})
        with self.assertRaisesRegex(ValueError,'bounded'):c._publish(io,p,'01-hidden.json',{'large':'x'*20000})
        with self.assertRaises(TypeError):c._publish(io,p,'01-hidden.json',{'raw_hidden':object()})

if __name__=='__main__':unittest.main()
