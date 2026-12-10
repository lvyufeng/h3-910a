"""C39: one real ConvRot block on fixed synthetic FL2VA tokens. No production mode.
Stock SGLang 0.5.23 (297e54fd105e974cdf401e5b4d20253a22c16f90), not a
captured 4090 request. TBE FP16 attention is explicitly a diagnostic candidate.
Staged flat on ts-58 with block_projections, activation_lane, fa910a, etc.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import warnings

RUN='e2e20261210c39'
ROOT=Path('/home/h3-convrot-i8-'+RUN)
M,LIVE,H,HEADS,D,F=1024,1001,5376,56,128,14336
EPS=1e-5
# start, end, time class (video/audio/conditioning), modality (visual/text/audio)
SEG=((0,105,0,1),(105,161,2,0),(161,217,2,0),(217,441,1,2),(441,LIVE,0,0),(LIVE,M,0,0))
AUX={
 'blocks.0.norm1.weight':('BF16',(H,),'5e32e4d7379a9f9302755af395ed50b5b998352a221dc2c99204a85dd9f9b49f'),
 'blocks.0.norm2.weight':('BF16',(H,),'a2c513ec459414e211a3d37f77c1f556f11117f56516b22eb5912f8ff5f98872'),
 'blocks.0.attn.q_norm.weight':('BF16',(D,),'34a3f13557a2c0a9af260e48d431041e381779a0f61616cfe9800ec839693519'),
 'blocks.0.attn.k_norm.weight':('BF16',(D,),'8991949ddea3bc2136a0fcf0b980fa63bd0df760207e3116f7ce96df4e6ca058'),
 'blocks.0.adaln_proj.linear.bias':('F16',(18*H,),'01ac183afd4036d683219f876df8cb15fdb0cb41de50eca73f08d2be38e0d9e9'),
 'blocks.0.adaln_proj.linear.weight':('F16',(18*H,8),'418d3131a019af4436b6e04d0d76df0f388981922140c31cce82006156d73a0e'),
 'adaln_t_table':('F32',(1025,8),'ac8727cdec52137c73878d004de5bd2a0e19227e8311e29ab3b68f328310e34e'),
 'rope.inv_freq':('F32',(16,),'9cc63b858a37a16bf14e559754d6fee5f50ae74aabfce29fec9097b70902849c'),
}

def need(ok, reason):
    if not ok: raise ValueError(reason)

def expanded(torch, words):
    need(words.dtype==torch.int16 and words.numel()%2==0,'expected even BF16 word count')
    w=words.contiguous(); bits=w.view(-1).view(torch.int32)
    z=(bits-bits).view(torch.int16).reshape(w.shape)
    return torch.stack((z,w),dim=-1).contiguous().view(torch.float32).reshape(w.shape)

def positions():
    # Host builds coordinates only. All rotary/norm/projection arithmetic is on NPU.
    text,h,w,at=105,14,16,112; size=math.sqrt(h*w)
    def grid(s): return [((1.-s/size)*.5+i*(s/size)/(s//2))*32 for i in range(s//2)]
    hg,wg=grid(h),grid(w); frame=[(i,j) for i in hg for j in wg]
    spans=[(1,4,4,4,4)[i%5]*5./3. for i in range(10)]
    pts=[(float(i),0.,0.) for i in range(text)]
    for tm in (float(text),text+sum(spans)-5./3.): pts.extend((tm,i,j) for i,j in frame)
    for edge in (wg[0],wg[-1]): pts.extend((float(text+t),0.,edge) for t in range(at))
    tm=float(text)
    for sp in spans: pts.extend((tm,i,j) for i,j in frame); tm+=sp
    need(len(pts)==LIVE,'layout rows'); return pts+[(0.,0.,0.)]*(M-LIVE)

def run(torch,npu,lib,root,report):
    import block_projections as bp
    import activation_lane as lane
    import fa910a as fa
    need(Path(root).resolve()==ROOT and Path.cwd()==ROOT,'private root required')
    need(Path(fa.__file__).resolve()==ROOT/'fa910a.py','wrong FA')
    bp._runtime_guard(torch); torch.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'})
    fa._LIB_PATH=str(bp.common.BRIDGE); fa._KERNEL_DIR=str(ROOT/'fa_cache'); sys.path.insert(0,str(bp.common.RUNTIME/'fa'))
    report.update(scope='block0 only; real four matrices and aux weights, synthetic fixed hidden stream/time/positions',m=M,live=LIVE,pad_keys=M-LIVE,segments=SEG,
        input_geometry='105 text, 2x56 keyframes, 2x112 audio, 10x7x8 video; NOT the real 800x448 107-frame run',
        stock_model_sha256='f7c0db68ebe4ae17cfe791a3421a28c9561a6ddcd915c6df359667106e091086',
        fc1_contract='serialized blocks.0.mlp.fc1; [gate|up], BF16 SiLU then BF16 product, ordinary CK FC2',
        precision_scope='C35 BF16 words, FP32 curve/norm math, TBE FP16 attention, no CUDA full-block golden or assertion of true deployment settings',
        projection_gate={},production_admitted=False,cuda_compared=False,full_clip=False)
    dev=torch.device('npu:0')
    def bf(x): return lane._bf16_rne(torch,x.contiguous(),False)
    def rms(x,w): return bf((x*torch.rsqrt(x.square().mean(-1,keepdim=True)+EPS))*w)
    def project(key,x): return expanded(torch,projections[key](x.contiguous(),diagnostic=True))
    def swiglu(g,u): return bf(bf(g/(1.+torch.exp(-g)))*u)
    with warnings.catch_warnings(),torch.inference_mode(),ExitStack() as stack:
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*')
        report['phase']='identity'; ck=stack.enter_context(bp.trusted_checkpoint()); report['full_sha256']=bp.FULL_SHA
        a={}; dp={}; projections={}
        for name,(dtype,shape,pin) in AUX.items():
            meta=ck[1][name]; need((meta['dtype'],tuple(meta['shape']))==(dtype,shape),'dtype/shape '+name)
            raw=bp.rq.read_range(ck[0],meta); need(bp.digest(raw)==pin,'aux sha '+name)
            t=torch.frombuffer(bytearray(raw),dtype={'BF16':torch.int16,'F16':torch.float16,'F32':torch.float32}[dtype]).view(shape).to(dev)
            a[name]=expanded(torch,t) if dtype=='BF16' else t.float(); dp[name]=pin
        report['aux_sha256']=dp
        for key,s in bp.SPECS.items():
            report['phase']='projection_oracle_'+key; p=stack.enter_context(bp.load_projection(torch,npu,lib,ck,key)); projections[key]=p
            fx=bp.sparse_fixture(s.k); facts=bp._audit(p,torch.from_numpy(fx[0]).to(dev),fx)
            report['projection_gate'][key]={**facts,**p.metadata,'kernel_sha256':s.obj_sha}; del fx
        report['phase']='fixtures'; g=torch.full((16,),.75,device=dev,dtype=torch.float32); u=g+g
        need(bool((lane.word_store(torch,swiglu(g,u))==0x3f43).all()),'FC2 preactivation word witness')
        pos=torch.tensor(positions(),device=dev,dtype=torch.float32); ang=(pos[:,:,None]*a['rope.inv_freq']).reshape(M,48)
        co,si=bf(ang.cos())[:,None,:],bf(ang.sin())[:,None,:]
        def rotate(x,w):
            v=rms(x,w); lo,hi=v[...,:48],v[...,48:96]
            return torch.cat((bf(lo*co-hi*si),bf(hi*co+lo*si),v[...,96:]),-1)
        sigma=.437; base=sigma/(12.+sigma*(1.-12.)); times=(1.-sigma,1.-3.*base/(1.+2.*base),.999)
        need(times[0]<times[1]<times[2],'timestep layout'); table=a['adaln_t_table']; rows=[]
        for tm in times:
            phase=torch.tensor(tm,device=dev,dtype=torch.float32)*1024.; idx=min(math.floor(tm*1024),1023)
            rows.append(torch.lerp(table[idx],table[idx+1],phase-idx))
        tv=torch.stack(rows); aw=a['blocks.0.adaln_proj.linear.weight']; ab=a['blocks.0.adaln_proj.linear.bias']
        # Compute the real K=8 FP32 AdaLN island directly on NPU instead of
        # a 910A FP32 matmul silently lowered to half; accumulation order is a diagnostic.
        mod=tv[:,0:1]*aw[:,0].contiguous()[None,:]
        for j in range(1,8): mod.add_(tv[:,j:j+1]*aw[:,j].contiguous()[None,:])
        mod=(mod+ab).view(3,3,6,H); need(bool(mod.isfinite().all()),'nonfinite AdaLN')
        gg=torch.Generator(device='cpu').manual_seed(3912026); x=bf(torch.randn((M,H),generator=gg,dtype=torch.float32,device='cpu').to(dev)*.2)
        def shifted(x,w,ss,sc):
            v=rms(x,w); return bf(torch.cat([v[b:e]*(1.+mod[k,t,sc])+mod[k,t,ss] for b,e,k,t in SEG]))
        def gated(x,delta,g): return bf(torch.cat([x[b:e]+mod[k,t,g]*delta[b:e] for b,e,k,t in SEG]))
        def block(inp,*,poison=False,zero_msa=False,zero_mlp=False,stations=None):
            h=shifted(inp,a['blocks.0.norm1.weight'],0,1); qkv=project('qkv',h).view(M,3,HEADS,D)
            q=rotate(qkv[:,0],a['blocks.0.attn.q_norm.weight']); k=rotate(qkv[:,1],a['blocks.0.attn.k_norm.weight'])
            def fmt(t): return t.transpose(0,1).unsqueeze(0).to(torch.float16).contiguous()
            q,k,v=fmt(q),fmt(k),fmt(qkv[:,2])
            if poison: k[:,:,LIVE:,:].fill_(7.); v[:,:,LIVE:,:].fill_(-11.)
            attn=fa.flash_attention_910a(q,k,v,n_pad=M-LIVE)
            attn=bf(attn[0].transpose(0,1).contiguous().reshape(M,HEADS*D).float()); m=project('out',attn)
            mid=inp if zero_msa else gated(inp,m,2)
            h=shifted(mid,a['blocks.0.norm2.weight'],3,4); gate,up=project('fc1',h).split(F,dim=-1)
            act=swiglu(gate,up); mlp=project('fc2',act); out=mid if zero_mlp else gated(mid,mlp,5)
            if stations is not None:
                for label,t in [('input',inp),('attention',attn),('msa_residual',mid),('swiglu_to_fc2',act),('block_output',out)]:
                    live=t[:LIVE]; need(bool(live.isfinite().all()),'nonfinite '+label)
                    stations[label]=hashlib.sha256(lane.word_store(torch,live.contiguous()).cpu().numpy().tobytes()).hexdigest()
            return out
        report['phase']='first_block'; stations={}; torch.npu.synchronize(); t0=time.perf_counter(); y=block(x,stations=stations); torch.npu.synchronize()
        report.update(first_including_fa_build_and_station_audits_s=time.perf_counter()-t0,stations=stations,synthetic_sigma_video=sigma,curve_times=times)
        for tag,kwargs,expected in [('masked_tail',{'poison':True},True),('msa_gate_disabled',{'zero_msa':True},False),('mlp_gate_disabled',{'zero_mlp':True},False)]:
            report['phase']=tag; other=block(x,**kwargs); same=bool(torch.equal(y[:LIVE],other[:LIVE])); need(same==expected,'control '+tag); report[tag+'_matches_live_output']=same
        samples=[]
        for _ in range(3):
            report['phase']='repeat'; torch.npu.synchronize(); t0=time.perf_counter(); yy=block(x); torch.npu.synchronize(); samples.append(time.perf_counter()-t0)
            need(bool(torch.equal(y,yy)),'repeat differs'); del yy
        need(stations['input']!=stations['msa_residual']!=stations['block_output'],'inactive residual')
        report.update(completed=True,phase='diagnostic_complete',warm_wall_s=samples,warm_median_s=statistics.median(samples),
            timing_scope='one resident diagnostic block, cached curve and position preparation, host submit+synchronize, excludes audit/readback and I/O',
            repeat_equal=True,peak_allocated=torch.npu.max_memory_allocated(0),peak_reserved=torch.npu.max_memory_reserved(0))
    return report

def main():
    import block_projections as bp
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--diagnostic',action='store_true',required=True);p.parse_args()
    c=bp.common; c.check_private_runtime_root(ROOT,__file__); need((ROOT/'launcher-started').read_text().strip()==RUN,'wrong marker')
    need(c.digest(c.read_small(c.BRIDGE,4<<20))==c.BRIDGE_SHA,'bridge identity'); c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode())
    r={'run_id':RUN,'completed':False}; rc=1
    try: c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:run(t,n,lib,ROOT,r)); rc=0
    except Exception as e:
        r.update(completed=False,error_type=type(e).__name__,error=str(e)[:600]); import traceback; c.write_new(ROOT/'private-error.txt',traceback.format_exc().encode()[-5000:])
    c.write_new(ROOT/'receipt.json',(json.dumps(r,allow_nan=False,sort_keys=True,indent=2)+'\n').encode()); return rc

if __name__=='__main__': raise SystemExit(main())
