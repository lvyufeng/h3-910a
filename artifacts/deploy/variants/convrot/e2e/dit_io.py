"""C44 FL2VA projection boundaries, not a transformer, scheduler, or clip.

Pinned stock SGLang 0.5.23, sgl-project/sglang@297e54fd105e974cdf401e5b4d20253a22c16f90
python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py (SHA256 f7c0db68ebe4ae17cfe791a3421a28c9561a6ddcd915c6df359667106e091086):
L2493-2536 FP32 curve+lerp; L2648-2795 refined-text and FP32 media maps -> BF16;
L1883-1939 final RMSNorm, indexed FP32 scale/shift then BF16, both FP32 heads on
ALL packed rows; L3104-3127 select logits and mask condition rows. See also the
pinned indexed_modulation_triton.py::_indexed_scale_shift_fp32_kernel. TP=1,
no PDD, LoRA, cache/forecast or raw text encoder/refiner. Positive raw SGLang
logits for target rows; NOT Comfy negative slope-scaled output, not x0, not a
CFG/Euler step. Input rows are already patchified/augmented; this module does
not implement VAE normalization, keyframe noise, or cross-platform RNG.

The 910A path computes FP32 projections via tiled FP32 vector multiply/reduce,
never FP16/BF16 Cube matmul or host GEMM. Reduction order can differ from
cuBLAS; do not infer cross-device equality from single-device word checks.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import warnings

if __package__:
    from . import activation_lane as lane, block_projections as bp
else:
    import activation_lane as lane, block_projections as bp

H=5376
RUN='e2e20261210c44'; ROOT=Path('/home/h3-convrot-i8-'+RUN)
MODEL_SRC='f7c0db68ebe4ae17cfe791a3421a28c9'+'561a6ddcd915c6df359667106e091086'
PINS={
    'video_patch_proj.weight':('F32',(H,96),'26ff2714f21c25539a4f80040735274cc72e3c4a9da82769925df6a1102a301d'),
    'video_patch_proj.bias':('F32',(H,),'e022b31f38e18f2ad4f0eaa99679d22b39ef70375ba16a47783a9f6ceed47cb1'),
    'audio_patch_proj.weight':('F32',(H,32),'902248bff928268be54c81aa1550cdb74af2f8a6ee49de1981dad9648d3acec3'),
    'audio_patch_proj.bias':('F32',(H,),'db724caaa45a0a1a69786ab4cc2a0bb8f4c5e525f90e3b8cf64b65a97165e420'),
    'final_layer.video_out.weight':('F32',(96,H),'8c93408b8463d037c658766c82995ec2a401076da5a4d4c245f22ab5ed4c2b97'),
    'final_layer.video_out.bias':('F32',(96,),'5b15b024d02977f8ddc7e3a901b5a1fa10101430c1abf2e91ea78698c921a38e'),
    'final_layer.audio_out.weight':('F32',(32,H),'dc76ceb824c197e8543221de8cf173c79caf0d939e03d8315dee434770ad2fa6'),
    'final_layer.audio_out.bias':('F32',(32,),'8bdd499c99a9ffde27694b8a0a8c63cc44697abe9d2c3d56f232e1639b0f58ac'),
    'final_layer.norm.weight':('BF16',(H,),'91ac17792929e0a84533b28caf71ac831ec3d666c07a473393639be20392f5ce'),
    'final_layer.adaln_proj.linear.weight':('F16',(2*H,8),'cf3ddbe864913b0901f7b472db1ea1043272206743b286cdaa1357a40f4f80a9'),
    'final_layer.adaln_proj.linear.bias':('F16',(2*H,),'b8c43fdb0b28c7498c30f4860547fcf56f3b328c3272ef7638aa28306875e447'),
    'adaln_t_table':('F32',(1025,8),'ac8727cdec52137c73878d004de5bd2a0e19227e8311e29ab3b68f328310e34e'),
}

def need(ok,why):
    if not ok: raise ValueError(why)

def _guard(fn): need(callable(fn) and fn() is True,'caller must own unexpired named lease')

@dataclass(frozen=True)
class Layout:
    """Trusted contiguous single-document FL2VA order: text, cond, audio, video, pad."""
    text:int; cond:int; audio:int; video:int; pad:int=0
    def __post_init__(self):
        need(all(type(v) is int for v in (self.text,self.cond,self.audio,self.video,self.pad)) and min(self.text,self.cond,self.audio,self.video)>0 and self.pad>=0,'invalid FL2VA counts')
    @property
    def n(self): return self.text+self.cond+self.audio+self.video+self.pad
    @property
    def spans(self):
        a=self.text; b=a+self.cond; c=b+self.audio; d=c+self.video
        return ((0,a,0),(a,b,2),(b,c,1),(c,d,0),(d,self.n,0))

def _plane_shape(x,dt,dev,m,k):
    need(x.dtype==dt and x.device==dev and tuple(x.shape)==(m,k) and x.is_contiguous() and not x.requires_grad,'wrong media rows, width, dtype, device, or contiguity')

def _linear(torch,x,w,b):
    """Explicit FP32 operands/product/reduction/bias, <=16 MiB product chunks.
    No matmul, addmm, einsum, autocast or backend-dependent reduced-precision GEMM.
    The small K=8 AdaLN uses C39's explicit ordered FP32 products then bias.
    """
    m,k=x.shape; n,wk=w.shape
    need(x.dtype==w.dtype==b.dtype==torch.float32 and x.device==w.device==b.device and wk==k and b.shape==(n,) and m and n and k,'non-FP32 island or bad geometry')
    if k==8:
        z=x[:,:1]*w[:,0].contiguous()[None,:]
        for j in range(1,8): z.add_(x[:,j:j+1]*w[:,j].contiguous()[None,:])
        return z.add_(b)
    nc=min(128,n); mc=max(1,min(64,(4<<20)//(k*nc))); y=x.new_empty((m,n))
    for i in range(0,m,mc):
        xx=x[i:i+mc,None,:]
        for j in range(0,n,nc):
            ww=w[j:j+nc]; yy=(xx*ww[None,:,:]).sum(-1,dtype=torch.float32); y[i:i+mc,j:j+nc].copy_(yy+b[j:j+nc])
    return y

def _curve(torch,table,times):
    need(len(times)==3 and all(type(v) in (float,int) and math.isfinite(v) and 0<=v<=1 for v in times),'need 3 model clock values in [0,1] (not raw sigma)')
    # Determine the same integer lower index as FP32 clamp(0,1)*1024. Python
    # float close to a grid edge must first be rounded to FP32 too.
    import struct
    out=[]
    for a in times:
        a=struct.unpack('<f',struct.pack('<f',a))[0]; lo=min(math.floor(a*1024),1023)
        frac=table.new_tensor(a*1024-lo); out.append(torch.lerp(table[lo],table[lo+1],frac))
    return torch.stack(out)

def _expand_words(torch,w):
    bits=w.contiguous().view(-1).view(torch.int32); zeros=(bits-bits).view(torch.int16).reshape(w.shape)
    return torch.stack((zeros,w),dim=-1).contiguous().view(torch.float32).reshape(w.shape)

class DiTIO:
    def __init__(self,torch,tensors,authorize):
        self._t=torch; self._a=tensors; self._auth=authorize; self.device=torch.device('npu:0')
    def _entry(self):
        _guard(self._auth); bp._runtime_guard(self._t)
    def _bf(self,x): return lane._bf16_rne(self._t,x.contiguous(),False)
    def _lin(self,name,x): return _linear(self._t,x,self._a[name+'.weight'],self._a[name+'.bias'])
    def curve(self,times):
        self._entry(); return _curve(self._t,self._a['adaln_t_table'],times)
    def embed(self,layout,text_refined,cond_video,audio_rows,video_rows):
        """Stitch an already-refined text tensor and already-prepared media rows.
        cond_video contains first then last keyframe (or caller's exact row map);
        actual pos/times, augmentation and frame/image source validation are caller owned.
        Returns FP32 tensor holding BF16-exact values, compatible with C39/C43.
        """
        self._entry();t=self._t; need(isinstance(layout,Layout),'Layout required')
        for x,m,k in ((text_refined,layout.text,H),(cond_video,layout.cond,96),(audio_rows,layout.audio,32),(video_rows,layout.video,96)):
            _plane_shape(x,t.float32,self.device,m,k)
        visual=self._bf(self._lin('video_patch_proj',t.cat((cond_video,video_rows))))
        audio=self._bf(self._lin('audio_patch_proj',audio_rows))
        return t.cat((self._bf(text_refined),visual[:layout.cond],audio,visual[layout.cond:],text_refined.new_zeros((layout.pad,H))))
    def _modulated(self,layout,x,times):
        self._entry();t=self._t; _plane_shape(x,t.float32,self.device,layout.n,H)
        # Block interface is expanded BF16. Reject accidental arbitrary FP32
        # states rather than silently rounding the state before normalization.
        need(t.equal(x.view(t.int32),self._bf(x).view(t.int32)),'block output is not expanded BF16')
        sh,sc=self._lin('final_layer.adaln_proj.linear',self.curve(times)).chunk(2,dim=-1)
        norm=self._bf(x*t.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)*self._a['final_layer.norm.weight'])
        return self._bf(t.cat([norm[a:b]*(1.+sc[k])+sh[k] for a,b,k in layout.spans if a!=b]))
    def finish(self,layout,hidden,times):
        """Apply BOTH heads to full rows BEFORE selection. Target-only raw logits.
        In FL2VA conditioning is never updated: removing zero-update condition
        rows is the target-only representation, not a production row-map validator.
        """
        h=self._modulated(layout,hidden,times); v=self._lin('final_layer.video_out',h);a=self._lin('final_layer.audio_out',h)
        av,bv,_=layout.spans[3];aa,ba,_=layout.spans[2];return v[av:bv].contiguous(),a[aa:ba].contiguous()

def load_heads(torch,ck,*,authorize):
    """Consume `(fd,table)` yielded by `block_projections.trusted_checkpoint()`.
    No second full scan: validate inode/owner, intervals, dtypes and each payload
    pin independently, then copy only these 12 tensors. No block/text weights.
    """
    _guard(authorize); bp._require_host();bp._runtime_guard(torch);fd,table=ck;bp.pins._check_file(os.fstat(fd));dev=torch.device('npu:0');A={}
    for name,(dt,shape,h) in PINS.items():
        _guard(authorize);m=table[name];need((m['dtype'],tuple(m['shape']))==(dt,shape) and m['end']-m['begin']==math.prod(shape)*({'F32':4,'F16':2,'BF16':2}[dt]),'wrong extent: '+name)
        b=bp.rq.read_range(fd,m);need(hashlib.sha256(b).hexdigest()==h,'payload digest '+name)
        storage=torch.frombuffer(bytearray(b),dtype={'F32':torch.float32,'F16':torch.float16,'BF16':torch.int16}[dt]).view(shape).to(dev)
        A[name]=_expand_words(torch,storage) if dt=='BF16' else storage.float()
    bp.pins._check_file(os.fstat(fd));return DiTIO(torch,A,authorize)

def _sha(x): return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def diagnose(torch,ck,auth,r):
    io=load_heads(torch,ck,authorize=auth); t=torch;dev=io.device
    r.update(phase='precision_probe',model_source_sha256=MODEL_SRC,full_sha256=bp.FULL_SHA,tensors={n:{'shape':s,'file_dtype':d,'sha256':h} for n,(d,s,h) in PINS.items()},model_forwards=0,nfe=0,scope='actual front/final weights, independent synthetic inputs on each side; no block/CFG/sampler, true keyframe latents or model request')
    # A half or HF32 cast of the near-one input loses the difference. The true
    # binary32 result is exactly 1. This also checks conversion independent of
    # real weight distributions. All actual projection arithmetic runs on NPU.
    witness=_linear(t,t.tensor([[1.+2**-16,-1.]],device=dev,dtype=t.float32),t.tensor([[65536.,65536.]],device=dev,dtype=t.float32),t.zeros((1,),device=dev,dtype=t.float32));need(float(witness.item())==1.,'FP32-island discriminator');r['fp32_witness']=1
    r['phase']='front_gate'; layout=Layout(2,2,2,4,6);g=t.Generator(device='cpu').manual_seed(3912044);txt=t.randn((2,H),generator=g,device='cpu',dtype=t.float32).to(dev)
    def imp(n,k):
        x=t.zeros((n,k),device='cpu',dtype=t.float32)
        for i in range(n): x[i,3*i+1]=(-1 if i%2 else 1)*(i+1)/4
        return x.to(dev)
    cv,ar,vr=imp(2,96),imp(2,32),imp(4,96);start=time.perf_counter();h=io.embed(layout,txt,cv,ar,vr);t.npu.synchronize();r['front_wall_s']=time.perf_counter()-start
    refs=[io._bf(txt)];
    for n,key in ((2,'video_patch_proj'),(2,'audio_patch_proj'),(4,'video_patch_proj')):
        w,b=io._a[key+'.weight'],io._a[key+'.bias'];refs.append(io._bf(t.stack([b+w[:,3*i+1]*((-1 if i%2 else 1)*(i+1)/4) for i in range(n)])))
    refs.append(txt.new_zeros((layout.pad,H)));need(t.equal(h.view(t.int32),t.cat(refs).view(t.int32)),'front single-column + bias oracle mismatch');r['front']={'shape':list(h.shape),'sha256':_sha(h),'words_checked':h.numel()}
    # A separate deterministic BF16 hidden stream, not falsely represented as
    # the output of 50 blocks. Use row-sensitive values and per-modality clocks.
    r['phase']='final_gate'; x=io._bf(t.randn((layout.n,H),generator=g,device='cpu',dtype=t.float32).to(dev)*.2);times=(.563,.851,.999)
    start=time.perf_counter();v,a=io.finish(layout,x,times);t.npu.synchronize();r['final_wall_s']=time.perf_counter()-start
    need(bool(v.isfinite().all()) and bool(a.isfinite().all()),'nonfinite final outputs');
    # Scalar float64 dot references at selected output coordinates, not CPU
    # GEMM/model fallback. Compare to the independently accumulated FP32 path.
    hx=io._modulated(layout,x,times); errors={}
    for key,logits,span in (('final_layer.video_out',v,3),('final_layer.audio_out',a,2)):
        start_row,_,_=layout.spans[span];max_err=0.;max_bound=0.
        for row,col in ((0,0),(logits.shape[0]-1,logits.shape[1]-1)):
            xx=hx[start_row+row].cpu().tolist();w=io._a[key+'.weight'][col].cpu().tolist();b=float(io._a[key+'.bias'][col].item());products=[u*z for u,z in zip(xx,w,strict=True)];expected=math.fsum(products+[b]);actual=float(logits[row,col].item());err=abs(expected-actual);bound=max(1e-8,3e-6*(abs(b)+math.fsum(map(abs,products))));need(err<=bound,'scalar dot bound failed: '+key);max_err=max(max_err,err);max_bound=max(max_bound,bound)
        errors[key]={'sampled_coordinates':2,'max_abs_error':max_err,'max_conditioned_abs_bound':max_bound}
    xp=x.clone();xp[:4]*=-2;xp[-layout.pad:]*=4;v2,a2=io.finish(layout,xp,times)
    need(t.equal(v.view(t.int32),v2.view(t.int32)) and t.equal(a.view(t.int32),a2.view(t.int32)),'non-target contamination')
    r['final']={'video_shape':list(v.shape),'audio_shape':list(a.shape),'video_sha256':_sha(v),'audio_sha256':_sha(a),'oracle':errors,'dead_row_perturbation_word_exact':True}
    r.update(completed=True,phase='complete_io_islands_only',cuda_compared=False,production_admitted=False,peak_allocated=t.npu.max_memory_allocated(0))

def main():
    p=argparse.ArgumentParser();p.add_argument('--diagnostic',action='store_true',required=True);p.parse_args();c=bp.common
    c.check_private_runtime_root(ROOT,__file__);need((ROOT/'launcher-started').read_text().strip()==RUN,'intent mismatch');need(c.digest(c.read_small(c.BRIDGE,4<<20))==c.BRIDGE_SHA,'bridge identity')
    import lease_guard
    auth=lease_guard.c44_guard(ROOT);_guard(auth);c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());r={'run_id':RUN,'completed':False,'phase':'runtime'}
    try:
        def work(t,n,p,k,l,lib):
            t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});t.set_warn_always(True)
            with t.inference_mode(),warnings.catch_warnings(),bp.trusted_checkpoint() as ck:
                warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*'); diagnose(t,ck,auth,r)
        c.with_checked_runtime(r,c.SDK.resolve(strict=True),work)
    except Exception as e:
        import traceback
        r.update(completed=False,error_type=type(e).__name__,error=str(e)[:480]);c.write_new(ROOT/'private-error.txt',traceback.format_exc().encode()[-6500:])
    c.write_new(ROOT/'receipt.json',(json.dumps(r,allow_nan=False,sort_keys=True,indent=2)+'\n').encode());return int(not r['completed'])

if __name__=='__main__':sys.exit(main())
