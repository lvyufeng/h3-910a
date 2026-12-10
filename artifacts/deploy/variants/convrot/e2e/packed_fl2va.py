"""Exact single-document stock FL2VA first/last row metadata for 800x448x107/24.
No checkpoint IO, tokenizer, model, sampler, default text length or remote action.
Inputs MUST be actual CPU IDS AND modality tags from the two-image presentation;
never infer their sequence from text length, a guessed vision-token count, an
assumed CFG branch or the old 1001-live diagnostic. This supports only the
positive branch of the pinned SGLang FL2VA full-loop path. It does not prove
that a given 4090 process used that path. Callers must bind and compare actual
per-side inputs, runtime schedule, attention strategy and output artifacts.

Source: https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3
packed_sequence.py:118-239,258-273; resolved_plan.py:208-216; time_request.py:5-29;
stages/latent_preparation.py:87-106; stages/text_encoding.py:318-374;
stages/denoising.py:693-707,1185-1197; denoise_loop.py:257-289,359-441.
The 64-row alignment comes from configs/models/dits/minimax_h3.py, not the
C03 1024-row microkernel tile. Positions are generated in fp64 on the HOST,
then narrowed to FP32 BEFORE uploading, exactly as the stock runtime does.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import itertools
import math

COMMIT='297e54fd105e974cdf401e5b4d20253a22c16f90'
SOURCES={
 'packed_sequence.py':'4d45b2a3c463c507052fcdc23ed06e47ebf181b29a7f9be4cace66ef84a4afe7',
 'presentation.py':'e68512d92183b55d5b4c1cdaf4da6b5e5225bdbafef88ee55da54cc1631e3969',
 'denoise_loop.py':'c887dfd5da1c41d088f28373971e56816cad9bb5c8f5481c1e1b9fc65aac67cb',
 'time_request.py':'cf2b25a8d328b2189fd8eb75e6ead68d8d363a00f3b3d63e4f3dec857dad3912',
 'resolved_plan.py':'bce6044b649d3df50dc20b8ae138c372e465dd3d7203ea8064524cd747206738',
 'stages/latent_preparation.py':'9c0ebe40f929871da96a5c40836ae97f15500a7f35c41cb6611443fdda06bfc4',
 'stages/denoising.py':'4dedf63d2e679c9e28f345defbad991ae284f760815b05c1f516ac72a1b98f5a',
 'stages/text_encoding.py':'c1be177fd2e8c0d696392585a2d434d2955d1347fafac7c3bc7d8883e8914ab6',
 'constants.py':'0b7978209dfad236d642f16ac1b2f6fd40a880d235e28e8a4568734818f5facd',
 'configs/models/dits/minimax_h3.py':'20b1a8d102c5bca8a1768f43c9d3a692ef2ccd4507bd4d790b3f440079f75797',
}

def need(ok,reason):
    if not ok:raise ValueError(reason)

def sha(x):
    need(x.device.type=='cpu' and x.is_contiguous(),'digest input must be contiguous CPU metadata');return hashlib.sha256(x.detach().numpy().tobytes()).hexdigest()

@dataclass(frozen=True)
class Geometry:
    t:int; h:int; w:int; ta:int
    @property
    def frame(self):return self.h//2*(self.w//2)
    @property
    def media(self):return (self.frame*2,self.ta*2,self.frame*self.t)

def geometry(*,width=800,height=448,frames=107,fps=24,anchors=(0,-1)):
    # Only this target's already RESOLVED size supported. No input rescaling.
    need(all(type(v) is int for v in (width,height,frames,fps)) and (width,height,frames,fps)==(800,448,107,24) and tuple(anchors)==(0,-1) and all(type(a) is int for a in anchors),'wrong primary resolved FL2VA target')
    return Geometry((frames-5)//17*5+2,height//16,width//16,round(frames/fps*40))

def _vectors(torch,ids,tags,proof):
    need(isinstance(proof,dict) and proof.get('sglang_commit')==COMMIT,'unbound presentation source')
    for v in (ids,tags):need(isinstance(v,torch.Tensor) and v.device.type=='cpu' and v.dtype==torch.int64 and v.ndim==1 and v.is_contiguous(),'need actual 1D int64 CPU presentation vectors')
    n=len(tags);need(0<n<=32768 and len(ids)==n and type(proof.get('text_len')) is int and proof['text_len']==n,'unknown/mismatched text length')
    need(torch.all(ids>=0).item() and proof.get('input_ids_sha256')==sha(ids) and proof.get('token_tags_sha256')==sha(tags),'presentation IDs or tags digest mismatch')
    runs=[(int(k),sum(1 for _ in group)) for k,group in itertools.groupby(tags.tolist())]
    counts=proof.get('image_token_counts');need(isinstance(counts,(list,tuple)) and len(counts)==2 and all(type(c) is int and c>0 for c in counts),'need measured image token counts')
    need([tag for tag,length in runs]==[1,0,1,0,1] and [length for tag,length in runs if tag==0]==[i+2 for i in counts], 'FL2VA requires two actual visual spans with tagged start/end and nonempty text labels and prompt')
    return n,runs

def _space(torch,g,l,n):
    # np.linspace and NumPy pairwise SUM for the last anchor are intentional.
    # The target video grid instead uses torch's fp64 sequential CPU cumsum.
    import numpy as np
    area=np.sqrt(g.h*g.w)
    def axis(dim):
        ratio=dim/area;left=(1.-ratio)*1./2.;return torch.from_numpy(np.linspace(left,left+ratio,dim//2,endpoint=False)*32.)
    hg,wg=axis(g.h),axis(g.w);grid=torch.stack(torch.meshgrid(hg,wg,indexing='ij'),dim=-1).reshape(g.frame,2)
    pos=torch.zeros((n,3),dtype=torch.float64,device='cpu');pos[:l,0]=torch.arange(l,dtype=torch.float64,device='cpu');cur=l
    steps=torch.tensor([(5./3.)*(1,4,4,4,4)[i%5] for i in range(g.t)],dtype=torch.float64,device='cpu'); tgrid=l+torch.cat((steps.new_zeros(1),steps[:-1].cumsum(0)))
    for origin in (float(l),float(l)+float(steps.numpy().sum())-5./3.):
        pos[cur:cur+g.frame,0]=origin;pos[cur:cur+g.frame,1:]=grid;cur+=g.frame
    t_audio=l+torch.arange(g.ta,dtype=torch.float64,device='cpu')
    for width in (wg[0],wg[-1]):pos[cur:cur+g.ta,0]=t_audio;pos[cur:cur+g.ta,2]=width;cur+=g.ta
    video=pos[cur:cur+g.t*g.frame].view(g.t,g.frame,3);video[:,:,0]=tgrid[:,None];video[:,:,1:]=grid[None,:,:]
    return pos

class Packed:
    def receipt(self):
        p=self.layout
        return {'scope':'source-derived stock FL2VA positive layout from supplied presentation, not measured historical 4090 geometry or full-model forward','commit':COMMIT,'sources':dict(SOURCES),'frames':107,'fps':24,'width':800,'height':448,'anchors_semantic':[0,-1],'anchors_pixel':[0,106],'latent_video_shape':[1,24,32,28,50],'patch_grid_thw':[32,14,25],'latent_audio_shape':[2,32,178],'presentation_rows':p.text,'presentation_visual_tag_rows':sum(n for v,n in self._runs if v==0),'cond_rows':p.cond,'audio_rows':p.audio,'video_rows':p.video,'cu_seqlens':[0,p.n-p.pad,p.n],'pad_rows':p.pad,'input_ids_sha256':self._ids_sha,'presentation_tags_sha256':self._tag_sha,'packed_tags_sha256':sha(self.token_tags),'fp64_position_sha256':self._fp64_sha,'fp32_position_sha256':self._pos_sha,'update_mask_sha256':sha(self.update_mask),'img_pos_sha256':sha(self.img_pos),'audio_pos_sha256':sha(self.audio_pos),'target_video_pos_sha256':sha(self.video_pos),'full_clip':False,'observed_ts133':False}
    def position_on(self,device):
        # Cache once in the caller for all steps, rather than H2D 148 kB per layer.
        need(sha(self.position_ids)==self._pos_sha,'host position corruption');return self.position_ids.to(device=device)
    def step(self,t_video,t_audio,imgvid_cond_noise_aug,position_ids_device):
        """t_video/t_audio are actual model clocks, NOT sigmas. No clock guessed.
        Returns (C43 run_chain metadata with sorted unique times, C44
        io.finish's per-role [video,audio,condition] clocks). For collision
        cases these are NOT interchangeable. position_ids_device should be
        from position_on(); caller owns the admitted device and tensor lifetime.
        """
        t=self._torch;vals=(t_video,t_audio,imgvid_cond_noise_aug);need(all(type(x) in (int,float) and math.isfinite(x) and 0<=x<=1 for x in vals),'invalid model clock or image noise augmentation')
        clocks=tuple(t.tensor((t_video,t_audio,max(t_video,imgvid_cond_noise_aug)),dtype=t.float32,device='cpu').tolist());unique=tuple(sorted(set(clocks)));iv,ia,ic=(unique.index(c) for c in clocks)
        cursor=0;records=[]
        for mod,length in self._runs:records.append((cursor,cursor+length,iv,mod));cursor+=length
        l=self.layout
        for length,idx,tag in ((l.cond,ic,0),(l.audio,ia,2),(l.video,iv,0),(l.pad,iv,0)):
            if length:records.append((cursor,cursor+length,idx,tag));cursor+=length
        p=position_ids_device;need(tuple(p.shape)==(l.n,3) and p.dtype==t.float32 and p.is_contiguous() and cursor==l.n,'incompatible FP32 position buffer')
        return {'live':l.n-l.pad,'position_ids':p,'segments':tuple(records),'times':unique},clocks

def prepare(torch,input_ids,token_tags,presentation_report,*,width=800,height=448,frames=107,fps=24,anchors=(0,-1)):
    """Bind the actual prepare_c31_text() outputs for one positive branch.
    No text embeddings are created; input data is not modified. No fallback for
    a historical/estimated text count or missing presentation-specific tags.
    """
    if __package__:from .dit_io import Layout
    else:from dit_io import Layout
    g=geometry(width=width,height=height,frames=frames,fps=fps,anchors=anchors);l,runs=_vectors(torch,input_ids,token_tags,presentation_report); c,a,v=g.media;live=l+c+a+v;n=(live+63)//64*64;layout=Layout(l,c,a,v,n-live);p=Packed();p._torch=torch;p._runs=tuple(runs);p.layout=layout;p._ids_sha=sha(input_ids);p._tag_sha=sha(token_tags)
    ar=lambda a,b: torch.arange(a,b,dtype=torch.int64,device='cpu');p.video_pos=ar(l+c+a,live);p.img_pos=torch.cat((ar(l,l+c),p.video_pos));p.audio_pos=ar(l+c,l+c+a)
    p.update_mask=torch.arange(c+v,device='cpu')>=c;p.token_tags=torch.full((n,),-1,dtype=torch.int64,device='cpu');p.token_tags[:l]=token_tags;p.token_tags[p.img_pos]=0;p.token_tags[p.audio_pos]=2
    pos=_space(torch,g,l,n);p._fp64_sha=sha(pos);p.position_ids=pos.float().contiguous();p._pos_sha=sha(p.position_ids)
    return p
