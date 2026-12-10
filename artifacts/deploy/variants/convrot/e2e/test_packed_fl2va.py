"""Golden digests independently produced by executing upstream packed_sequence.py
at SGLang 297e54fd, SHA 4d45b2a3...; only platform constants were supplied.
Two synthetic presentation lengths / descriptors, NOT observations from ts-133.
"""
import unittest
import torch
from . import packed_fl2va as p


def fixture(n):
    ids=torch.arange(n,dtype=torch.int64);tags=torch.ones(n,dtype=torch.int64);tags[1:5]=0;tags[6:11]=0
    return ids,tags,dict(text_len=n,image_token_counts=[2,3],sglang_commit=p.COMMIT,input_ids_sha256=p.sha(ids),token_tags_sha256=p.sha(tags))


class PackedFL2VA(unittest.TestCase):
    def test_stock_fp64_grid_and_narrowed_fp32_exact(self):
        for n,fp64,fp32,mask,used in [
            (14,'ad83cc4ee336f1b4f3bce2a08fc286b453865f3121f830ccab15680651670975','c96d8382051e085d10947b86c67071a32117f7ad78b83427ce5a1027fa2a12cd','435e117b1cc9557148bb41b6789484de43d467b50f772a76bd01d683515bd168',12270),
            (32,'d15b972a222dcda22adef85cd2e1e519e08cf1fd97e7f8b438c30f9b2c1576ac','2fd584e877f7f611da9e810290cc7481a85286f59eb46f172dd583e7a4e3cc82','073225c477a77e94ab89d6c653c4b7f7ab50844751b1ff5a2664090b02546400',12288),
            (301,'c09557be090b602860e60d22888e8917f1d198245dddd7ac34948d18b4905235','e97d1863105e1f1dd37730fa4ca0cf5b125aee7d58d228b52cddf55627f23b47','08a890a7c18e3868f6c072b9820b7a284e5fb1a5bd384ffcc5cfd13268d4dab1',12557)]:
            b=p.prepare(torch,*fixture(n));r=b.receipt(); self.assertEqual(r['fp64_position_sha256'],fp64); self.assertEqual(r['fp32_position_sha256'],fp32);self.assertEqual(p.sha(torch.tensor(r['cu_seqlens'],dtype=torch.int32)),mask);self.assertEqual(r['cu_seqlens'][1],used)
            self.assertFalse(r['observed_ts133']);self.assertEqual((r['cond_rows'],r['audio_rows'],r['video_rows']),(700,356,11200));self.assertEqual(r['presentation_visual_tag_rows'],9)

    def test_selected_rows_and_update_mask_against_upstream(self):
        b=p.prepare(torch,*fixture(14));r=b.receipt();self.assertEqual(r['update_mask_sha256'],'6bb84e212cd39a07c36f6616d97e7848728810db66b39e6bf95d94b1958cb9c0'); self.assertEqual(r['img_pos_sha256'],'d140b905cc28e95eb8f2879704faa0bf54b7ebef04cd5f75378353e07e16d796');self.assertEqual(r['target_video_pos_sha256'],'25cdb5be55c9b5ea4b284889b11e186ed4f815bcb547d3e14c5c4f95a026bfeb'); self.assertEqual(r['audio_pos_sha256'],'043baa793f7b669bb58a00aab3504031b216f410f1860b44a4f60c743143d969');self.assertFalse(bool(b.update_mask[:700].any()));self.assertTrue(bool(b.update_mask[700:].all()))

    def test_clock_table_and_mixed_modality_run_indices(self):
        b=p.prepare(torch,*fixture(14))
        for v,a,j in ((.9,.5,.85),(.563,.837,.999),(.1,.1+1e-11,.9),(.1,.1,.1),(.9999,.1,.999)):
            md,ordered=b.step(v,a,j,b.position_on('cpu')); raw=torch.tensor((v,max(v,j),a),dtype=torch.float32); times,idx=raw.unique(sorted=True,return_inverse=True); iv,ic,ia=idx.tolist();self.assertEqual(tuple(times.tolist()),md['times']); self.assertEqual(ordered,(raw[0].item(),raw[2].item(),raw[1].item()));self.assertEqual(md['live'],12270)
            labels=torch.full((b.layout.n,),iv);labels[b.img_pos[:700]]=ic;labels[b.audio_pos]=ia;expected=b.token_tags.clamp_min(0)+3*labels
            got=[]
            for start,stop,t,m in md['segments']:
                self.assertEqual(start,len(got));got.extend([3*t+m]*(stop-start))
            self.assertEqual(got,expected.tolist())
    def test_refuse_assumed_lengths_or_substituted_tag_layout(self):
        ids,tags,r=fixture(14)
        for change in ({'text_len':13},{'token_tags_sha256':'x'},{'input_ids_sha256':'x'},{'sglang_commit':'v0.5.23'},{'image_token_counts':[6,9]}):
            with self.assertRaises(ValueError):p.prepare(torch,ids,tags,{**r,**change})
        for x in (torch.ones_like(tags),tags.flip(0),torch.ones_like(tags,dtype=torch.bool),tags[:,None]):
            with self.assertRaises(ValueError):p.prepare(torch,ids,x,{**r,'token_tags_sha256':p.sha(x)})
        for setting in ({'frames':106},{'width':448,'height':800},{'fps':25},{'anchors':(-1,0)}):
            with self.assertRaises(ValueError):p.prepare(torch,ids,tags,r,**setting)
    def test_observable_position_integrity_and_no_unconditional_doubling(self):
        b=p.prepare(torch,*fixture(32));self.assertEqual(b.layout.pad,0);self.assertEqual(b.layout.n,12288);self.assertEqual(b.token_tags.numel(),b.layout.n);self.assertEqual(int((b.token_tags==-1).sum()),0)
        b.position_ids[0,2]=1.
        with self.assertRaisesRegex(ValueError,'position corruption'):b.position_on('cpu')

if __name__=='__main__':unittest.main()
