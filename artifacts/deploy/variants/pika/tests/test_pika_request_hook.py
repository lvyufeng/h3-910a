"""Tests for the fail-closed private Pika original T2VA request boundary."""
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pika_request_hook as h
import pika_private_runtime as r


class RequestPreparationTest(unittest.TestCase):
    def valid(self):
        return dict(task='t2va',num_steps=6,video_shift=12,audio_shift=3,seed=323,
                    latent_t=37,latent_h=30,latent_w=54,audio_t=207)

    def test_first_real_geometry_has_even_patch_dims(self):
        self.assertEqual(h.require_geometry(self.valid()),(37,30,54,207))

    def test_no_mixed_reference_fallback_or_altered_geometry(self):
        for k,v in [('task','fl2va'),('task','ref2va'),('num_steps',4),('seed',False),
                    ('video_shift',6),('audio_shift',12),('base_schedule',(1.,0.)),('latent_h',31),
                    ('visual_condition',object()),('audio_condition',object()),('ref_blocks',[]),
                    ('locked_audio_rows',object()),('video_edit_clean_rows',0)]:
            with self.subTest(key=k,value=v), self.assertRaises(r.PrivateRuntimeError):
                h.require_geometry({**self.valid(),k:v})

    def test_singleton_native_converter_removes_only_batch_axis_in_both_modalities(self):
        plan=SimpleNamespace(latent_grid=(37,30,54),audio_noise_shape=(1,207,64))
        class Packed:
            def __init__(self,shape):self.shape=shape
            def __getitem__(self,k):
                self.asserted=k
                if k!=0:raise AssertionError('only the explicit singleton axis may be removed')
                return self.shape[1:]
        conv=h.native_singleton_converter(plan,base=lambda _,x:x)
        for label,shape in [('video',(1,14985,96)),('audio',(1,414,32))]:
            self.assertEqual(conv(label,Packed(shape)),shape[1:]);
            for bad in ((2,*shape[1:]),shape[1:],(1,1,shape[2])):
                with self.assertRaisesRegex(r.PrivateRuntimeError,'packed shape'):conv(label,Packed(bad))
        with self.assertRaises(r.PrivateRuntimeError):conv('invalid',Packed((1,14985,96)))

    def test_real_cli_string_and_enum_are_admitted_only_for_peft(self):
        class Backend(str, Enum):
            PEFT='peft'
            DISTILL='distill'
        for b in ('peft',Backend.PEFT): h.require_peft_backend(b)
        for b in ('PEFT','native',None,Backend.DISTILL):
            with self.assertRaisesRegex(r.PrivateRuntimeError,'exact PEFT'):h.require_peft_backend(b)

    def test_exact_worker_start_hook_does_not_replace_shared_worker(self):
        p=Path('/private/tmp/h3-overlay-321-source.8CR79RRC/diffusion_worker_diffusion_worker.py')
        if not p.is_file():self.skipTest('the reviewed native source fixture is not present')
        initial=p.read_bytes(); result=h.patch_worker(initial)
        self.assertIn(b'activate_worker(self, DiffusionLoRAManager, lora_backend)',result)
        self.assertEqual(result.count(b'from pika_request_hook import activate_worker'),1)
        self.assertIn(b'set_active_adapter(req.sampling_params.lora_request, req.sampling_params.lora_scale)',result)
        self.assertEqual(p.read_bytes(),initial)
        with self.assertRaises(r.PrivateRuntimeError):h.patch_worker(initial+b'\n')

    def test_artifact_and_qualified_scope_are_deliberately_distinct(self):
        self.assertEqual(h.ARTIFACT.name,'pika-fl2va-adapter.safetensors')
        self.assertEqual(h.ALIAS,'pika-h3-flex-fl2va-6')
        self.assertIn('not_ref2va',h.SCOPE)

if __name__=='__main__':unittest.main()
