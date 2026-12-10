"""C43: one physical 910A, 50 connected ConvRot DiT blocks, diagnostic only.

A 1001-live-token synthetic C39 stream is the sole CLI input. The reusable
run_chain entry takes its hidden state, positions and sorted timestep rows from
its caller, and returns the last residual on-device. This is not the heads,
sampler, text encoder, VAE, a CUDA comparison or a latency benchmark. All 50
slot fills (including every payload) incur on-host SHA audits, and no raw
activation/weight leaves the asset host. No fallback, no retry, no CLI unlock.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import warnings

if __package__:
    from . import layer_staging as ls, real_block_c39 as c39, activation_lane as lane
    from .. import run_i8_micro as common
else:
    import layer_staging as ls
    import real_block_c39 as c39
    import activation_lane as lane
    import run_i8_micro as common

RUN='e2e20261210c43'
ROOT=Path('/home/h3-convrot-i8-'+RUN)
SCOPE='convrot_ts58_card0_chain50'
START='https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7578324941'
SOURCES=tuple(x+'.py' for x in ('chain_c43','real_block_c39','layer_staging','block_projections','activation_lane','activation910a','static_weight_pack','real_qkv','real_qkv_inputs','qkv_i8_slab','run_i8_micro','fa910a'))
CANN='bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12'
C39_SOURCE='e13fa2cf51a1560a72d2e786a6cf3f899c52d0546341200c3769c84a8ed84728'
PINS={'input':'747f7d55eb3159f124ae822ad04ecba636e33407d64463dcba7429820771f570',
      'attention':'64ea7ee3bd7cb4694f08a356dd60e6beae8ae32ff591eb3a840c4f450e1a2b61',
      'msa_residual':'3dea1c05dd87850bdcfec44e5d5b0a3be838724f46d3b9962618e6f96b8361cf',
      'swiglu_to_fc2':'b78ef0705ee88e414595a498735285f8b3c48346096c2d1159cca0efc9fb5da3',
      'block_output':'c232948e80c512ddbf40322816833cc70c42d1105a650cf3921c345849006b3e'}
WORKSPACE=4<<30
PROCESS_LIMIT=14<<30
NS=10**9


def need(ok,code):
    if not ok: raise ValueError(code)


class LeaseWindow:
    """Bound C36 handoff. Elapsed time after admission is measured by BOOTTIME.

    Controller UTC verified_at may differ from target wall clock. Do not use
    target wall time, refresh the clock anchor, or mistake an old gate for a
    newly acquired lease. Kernel work must also have an external 600+10s cap.
    """
    def __init__(self,gate,pins,boot,now_ns):
        self.admission=common.checked_handoff(gate,boot_id=boot,now_ns=now_ns,source_hashes=pins,
                                             scope=SCOPE,run_id=RUN,sources=SOURCES)
        need(gate['start_comment']==START and gate['cann_env_sha256']==CANN,'wrong registration/SDK')
        need(self.admission['handoff_age_ns']<=30*NS and self.admission['lease_remaining_lower_bound_ns']>=730*NS,'C43 admission window')
        self.boot=boot; self.start=now_ns; self.until=now_ns+self.admission['lease_remaining_lower_bound_ns']; self.checks=0
    def check(self,boot,now_ns):
        need(boot==self.boot and self.start<=now_ns<self.start+600*NS,'run BOOTTIME deadline')
        need(self.until-now_ns>=120*NS,'insufficient remaining lease')
        self.checks+=1; return True


def bind_gate():
    path=ROOT/'execution-gate.json'; raw=common.read_small(path,8192,private=True); gate=json.loads(raw)
    pins={n:common.digest(common.read_small(ROOT/n,common.SOURCE_LIMIT,private=True)) for n in SOURCES}
    need(pins['real_block_c39.py']==C39_SOURCE,'wrong C39 reference source')
    w=LeaseWindow(gate,pins,common.BOOT.read_text().strip(),time.clock_gettime_ns(time.CLOCK_BOOTTIME))
    need(common.digest(common.read_small(common.BRIDGE,4<<20))==common.BRIDGE_SHA and
         common.digest(common.read_small((common.SDK/'set_env.sh').resolve(),common.SOURCE_LIMIT))==CANN,'SDK or bridge changed')
    def guard():
        need(common.read_small(path,8192,private=True)==raw,'original gate changed')
        return w.check(common.BOOT.read_text().strip(),time.clock_gettime_ns(time.CLOCK_BOOTTIME))
    return guard,w,pins


def configure_fa(root):
    """Bind *already admitted* worker to staged FA package/lib; use private cache."""
    import fa910a as fa
    root=Path(root); need(root==Path.cwd()==root.resolve() and common.private_dir(root),'nonprivate FA root')
    need(Path(fa.__file__).resolve()==root/'fa910a.py','wrong FA wrapper')
    fa._LIB_PATH=str(common.BRIDGE); fa._KERNEL_DIR=str(root/'fa_cache')
    sys.path.insert(0,str(common.RUNTIME/'fa'))
    # fa910a's legacy builder inserts /tmp/fa_pkg at build time. Resolve and
    # bind the actual immutable runtime package first, outside that build.
    import flash_attention as fp
    need(all(Path(p).resolve().is_relative_to((common.RUNTIME/'fa').resolve()) for p in fp.__path__),'unexpected FA package')
    return fa


def validate_layout(m,live,times,segments):
    need(type(m) is int and m>0 and m%16==0 and type(live) is int and 0<live<=m,'bad token counts')
    need(isinstance(times,(list,tuple)) and 1<=len(times)<=4 and all(type(t) in (float,int) and math.isfinite(t) and 0<=t<=1 for t in times),'bad times')
    need(isinstance(segments,(list,tuple)) and len(segments)>0,'missing segment map')
    pos=0
    for entry in segments:
        need(isinstance(entry,(list,tuple)) and len(entry)==4 and all(type(i) is int for i in entry),'bad segment record')
        b,e,k,s=entry;need(pos==b<e<=m and 0<=k<len(times) and 0<=s<3,'gap/overlap/time/modality');pos=e
    need(pos==m,'incomplete segment map')


def _words(torch,x,live):
    # Private digest/finite check deliberately outside any performance claim.
    live_x=x[:live].contiguous(); need(bool(torch.isfinite(x).all()),'nonfinite hidden/station')
    return hashlib.sha256(lane.word_store(torch,live_x).cpu().contiguous().numpy()).hexdigest()


def c39_fixture(torch):
    dev=torch.device('npu:0'); sigma=.437; base=sigma/(12.+sigma*(1.-12.))
    times=(1.-sigma,1.-3.*base/(1.+2.*base),.999);g=torch.Generator(device='cpu').manual_seed(3912026)
    x=lane._bf16_rne(torch,torch.randn((c39.M,c39.H),generator=g,dtype=torch.float32,device='cpu').to(dev)*.2,False)
    return x,dict(live=c39.LIVE,segments=c39.SEG,times=times,position_ids=torch.tensor(c39.positions(),device=dev,dtype=torch.float32))


def _walk_once(store,hidden,execute,report):
    """Enforce serial block order and replace the next input with the actual returned object."""
    for i in range(50):
        report['phase']=f'layer_{i:02}'
        with store.layer(i) as layer:
            hidden=execute(i,layer,hidden)
    return hidden


def run_chain(torch,npu,store,hidden,metadata,report,*,anchor_c39=False):
    """Diagnostic on a caller-admitted store. Returns [M,5376] expanded BF16 on npu:0.

    metadata={live: valid prefix length, position_ids: resident FP32[M,3],
    segments: contiguous (b,e,time_row,modality) covering all M incl. tail,
    times: 1..4 finite host time coordinates in [0,1]}. Caller is responsible
    for matching SGLang time classes, packing, BF16 storage boundaries and
    token masks. Only the specific 1001/1024 fixture has a frozen block-0 gate.
    configure_fa(private_root) must be called before this function. No head/NFE.
    """
    import fa910a as fa
    ls.bp._runtime_guard(torch);need(torch.is_inference_mode_enabled(),'requires inference mode')
    dev=torch.device('npu:0'); H,HEADS,D,F=c39.H,c39.HEADS,c39.D,c39.F
    need(set(metadata)=={'live','position_ids','segments','times'},'unexpected metadata')
    live,pos,seg,times=(metadata[n] for n in ('live','position_ids','segments','times'))
    need(hidden.device==dev and hidden.dtype==torch.float32 and hidden.ndim==2 and hidden.shape[1]==H and hidden.is_contiguous(),'invalid input hidden')
    m=hidden.shape[0];validate_layout(m,live,times,seg);need(pos.device==dev and pos.dtype==torch.float32 and tuple(pos.shape)==(m,3) and bool(pos.isfinite().all()),'invalid positions')
    if anchor_c39:need((m,live)==(c39.M,c39.LIVE) and tuple(map(tuple,seg))==c39.SEG,'C39 layout changed')
    def bf(x):return lane._bf16_rne(torch,x.contiguous(),False)
    def rms(x,w):return bf((x*torch.rsqrt(x.square().mean(-1,keepdim=True)+c39.EPS))*w)
    need(bool(torch.equal(bf(hidden),hidden)),'input not expanded BF16')
    inv=store.global_aux('rope.inv_freq');table=store.global_aux('adaln_t_table');ang=(pos[:,:,None]*inv).reshape(m,48)
    co,si=bf(ang.cos())[:,None,:],bf(ang.sin())[:,None,:]
    def rotate(x,w):
        v=rms(x,w);lo,hi=v[...,:48],v[...,48:96]
        return torch.cat((bf(lo*co-hi*si),bf(hi*co+lo*si),v[...,96:]),-1)
    rows=[]
    for tm in times:
        phase=torch.tensor(tm,device=dev,dtype=torch.float32)*1024.; idx=min(math.floor(tm*1024),1023)
        rows.append(torch.lerp(table[idx],table[idx+1],phase-idx))
    tv=torch.stack(rows); report.update(m=m,live=live,padded_keys=m-live,layers=[],projection_calls=dict.fromkeys(('qkv','out','fc1','fc2'),0),segments=list(map(list,seg)),curve_times=list(times))
    prev=_words(torch,hidden,live); report['initial_live_words_sha256']=prev
    def step(i,layer,inp):
        nonlocal prev
        row=dict(block=i,initial_live_words_sha256=prev,projection_calls=[]); report['layers'].append(row)
        def project(key,x):
            words=layer.project(key,x.contiguous(),diagnostic=True)
            row['projection_calls'].append(key);report['projection_calls'][key]+=1
            return c39.expanded(torch,words)
        def aux(key):
            a=layer.aux(key);return c39.expanded(torch,a) if a.dtype==torch.int16 else a.float()
        aw=aux('adaln_proj.linear.weight');ab=aux('adaln_proj.linear.bias'); mod=tv[:,0:1]*aw[:,0].contiguous()[None,:]
        for j in range(1,8):mod.add_(tv[:,j:j+1]*aw[:,j].contiguous()[None,:])
        mod=(mod+ab).view(len(times),3,6,H);need(bool(mod.isfinite().all()),'nonfinite AdaLN')
        def shifted(x,w,ss,sc):
            v=rms(x,w);return bf(torch.cat([v[b:e]*(1.+mod[k,t,sc])+mod[k,t,ss] for b,e,k,t in seg]))
        def gated(x,delta,g):return bf(torch.cat([x[b:e]+mod[k,t,g]*delta[b:e] for b,e,k,t in seg]))
        h=shifted(inp,aux('norm1.weight'),0,1);qkv=project('qkv',h).view(m,3,HEADS,D)
        q=rotate(qkv[:,0],aux('attn.q_norm.weight'));k=rotate(qkv[:,1],aux('attn.k_norm.weight'))
        def fmt(v):return v.transpose(0,1).unsqueeze(0).to(torch.float16).contiguous()
        attn=fa.flash_attention_910a(fmt(q),fmt(k),fmt(qkv[:,2]),n_pad=m-live)
        attn=bf(attn[0].transpose(0,1).contiguous().reshape(m,HEADS*D).float()); mid=gated(inp,project('out',attn),2)
        h=shifted(mid,aux('norm2.weight'),3,4);g,u=project('fc1',h).split(F,dim=-1)
        act=bf(bf(g/(1.+torch.exp(-g)))*u); out=gated(mid,project('fc2',act),5)
        output=_words(torch,out,live);row.update(output_live_words_sha256=output,finite_all_rows=True,changed_live_words=output!=prev)
        need(row['changed_live_words'] and row['projection_calls']==['qkv','out','fc1','fc2'],'unchanged residual/missing projection')
        if i==0:
            stations={'input':prev,'attention':_words(torch,attn,live),'msa_residual':_words(torch,mid,live),'swiglu_to_fc2':_words(torch,act,live),'block_output':output}; report['first_stations']=stations
            if anchor_c39:need(stations==PINS,'first block C39 five-station mismatch')
        prev=output;return out
    hidden=_walk_once(store,hidden,step,report)
    need(all(v==50 for v in report['projection_calls'].values()) and len(report['layers'])==50,'strand incomplete');report['final_live_words_sha256']=prev
    return hidden


def _device(torch,npu,lib,guard,report):
    torch.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'}); configure_fa(ROOT)
    with warnings.catch_warnings(),torch.inference_mode():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*')
        report['phase']='open_store'; started=time.perf_counter()
        with ls.open_store(torch,npu,lib,authorize=guard,workspace_reserve_bytes=WORKSPACE,process_limit_bytes=PROCESS_LIMIT,verify_upload=True) as store:
            report['staging']=store.stats; report['initial_stage_and_audit_s']=time.perf_counter()-started
            x,md=c39_fixture(torch); y=run_chain(torch,npu,store,x,md,report,anchor_c39=True)
            guard(); need(store.stats['fills']==[1]*50 and store.stats['registrations']==4 and store.stats['marker_count']==200,'wrong staging coverage')
            total=ls.DEVICE_SLOT_BYTES*50+sum(ls.SIZES[d]*math.prod(s) for d,s,_ in ls.GLOBALS.values())
            need(store.stats['h2d_bytes']==store.stats['d2h_audit_bytes']==total,'unverified transferred weights')
            need(_words(torch,y,md['live'])==report['final_live_words_sha256'],'dangling final output')
            report.update(peak_allocated=torch.npu.max_memory_allocated(0),peak_reserved=torch.npu.max_memory_reserved(0),phase='walk_complete',audited_walk_total_s=time.perf_counter()-started)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--diagnostic',action='store_true',required=True);parser.parse_args()
    common.check_private_runtime_root(ROOT,__file__);need(common.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker')
    common.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,common.stop_on_term)
    r=dict(run_id=RUN,completed=False,scope=SCOPE,phase='check_gate',full_clip=False,production_admitted=False,performance_accepted=False,standalone_chain_only=True,token_fixture='C39 seeded hidden, 1001 live + 23 padding',timing_scope='includes staging, on-host upload verification, fences and per-layer D2H activation digests; not performance evidence')
    try:
        guard,w,pins=bind_gate();guard();r.update(admission=w.admission,sources=pins,measured_cuda_reference=False)
        def run(t,n,p,k,l,lib):
            _device(t,n,lib,guard,r)
        common.with_checked_runtime(r,common.SDK.resolve(strict=True),run);r.update(completed=True,phase='complete_diagnostic_chain',successful_gate_checks=w.checks)
    except Exception as e:
        r.update(completed=False,error_type=type(e).__name__,error=str(e)[:500]);import traceback
        common.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode(errors='replace'))
    common.write_new(ROOT/'receipt.json',(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n').encode());return int(not r['completed'])

if __name__=='__main__':sys.exit(main())
