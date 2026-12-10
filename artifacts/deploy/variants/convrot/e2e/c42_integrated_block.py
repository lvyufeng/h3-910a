"""C42: single-card paired full diagnostic block with C41 fenced QKV writeback.
Never builds the epilogue, changes C39, or installs a model/service patch.
Same synthetic layout/FP16 FA/stock SGLang assumptions as C39; not a clip.
"""
import argparse
from contextlib import ExitStack
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import warnings
import real_block_c39 as c39
from real_block_c39 import M,LIVE,H,HEADS,D,F,EPS,SEG,AUX,expanded,positions,need

RUN='e2e20261210c42'
ROOT=Path('/home/h3-convrot-i8-'+RUN)
C39='e13fa2cf51a1560a72d2e786a6cf3f899c52d0546341200c3769c84a8ed84728'
PREVIOUS=Path('/home/h3-convrot-i8-e2e20261210c36')
ES='h3_convrot_epi_m1024_n21504_r16c256_b24'
OBJ='bdbce2d161a70173fd17233ba40164b35830a4ac9decd26c05e2b48e8246de23'
META='a43ad00315b69296d798e7aff02a5be91a3ae6663a1fcf544903b5fb339c697c'

def word_hash(x):
    # Untimed target-local fingerprint; no raw output/weights exported.
    h=x.detach().cpu().contiguous().numpy()
    return hashlib.sha256(memoryview(h).cast('B')).hexdigest()

def run(torch,npu,lib,root,report):
    import block_projections as bp
    import activation_lane as lane
    import fa910a as fa
    import bench_fused_c36 as b36
    need(Path(c39.__file__).resolve()==ROOT/'real_block_c39.py' and hashlib.sha256((ROOT/'real_block_c39.py').read_bytes()).hexdigest()==C39,'C39 source identity')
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
    def project(key,x):
        x=x.contiguous(); p=projections[key]
        if key!='qkv':
            words=p(x,diagnostic=True)
            if trace is not None: trace[key+'_output_words']=word_hash(words)
            return expanded(torch,words)
        # Same real saved GEMM and resident operands for both legs. Always fence
        # the torch queue before raw submissions; charge all fences in A/B/A.
        need(tuple(x.shape)==(M,H) and x.device==dev and x.dtype==torch.float32 and x.storage_offset()==0,'QKV input ABI')
        q,scale=lane.ck_activation_i8(x)
        packed=q.reshape(M,H//32,32).transpose(0,1).contiguous(); args=(packed,p.w,*p.aux,ybuf)
        if trace is not None:
            bp.common.exact_gm_operands(torch,npu,args,((H//32,M,32),(21504//64,H//32,64,32),(32,),(32,),(21504//16,M,16)))
            trace.update(qkv_input=word_hash(x),activation_i8=word_hash(q),row_scale=word_hash(scale))
            ybuf.fill_(1<<29)
        torch.npu.synchronize(); b36.launch(lib,p.handle,p.symbol,stream,args); need(lib.fa910a_sync(stream)==0,'QKV GEMM sync')
        if trace is not None: trace['i32_blocked']=word_hash(ybuf)
        if fused:
            words=torch.empty((M,21504),dtype=torch.int16,device=dev); args=(ybuf,scale,p.ws,p.aux[0],words)
            if trace is not None:
                b36.validate_epi(torch,npu,args,M); words.fill_(-21761)
            torch.npu.synchronize(); b36.launch(lib,eh,es,stream,args); need(lib.fa910a_sync(stream)==0,'epi sync')
        else:
            dense=ybuf.transpose(0,1).contiguous().reshape(M,21504)
            f=dense.float().mul_(scale[:,None]).mul_(p.ws[None,:]).add_(0.)
            words=lane.word_store(torch,f)
        if trace is not None: trace['qkv_output_words']=word_hash(words)
        return expanded(torch,words)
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
        ys=(21504//16,M,16); ybuf=torch.empty(ys,dtype=torch.int32,device=dev)
        stream=ctypes.c_void_p(torch.npu.current_stream().npu_stream); need(bool(stream.value),'no stream')
        stem=PREVIOUS/'build-m1024/kernel_meta'/ES
        obj=bp.common.read_generated(stem.with_suffix('.o'),2<<20,root=PREVIOUS)
        meta=bp.common.read_generated(stem.with_suffix('.json'),65536,root=PREVIOUS)
        need((bp.digest(obj),bp.digest(meta))==(OBJ,META),'sealed C41 object/metadata pin')
        eh,es=stack.enter_context(b36.registered(bp.common,lib,obj,meta,ES,report.setdefault('epilogue',{})))
        fused=False; trace=None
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
        # Paired proofs on three distinct hidden streams, after learned AdaLN.
        # Compare exact byte digests (including signed zeros), not just norms.
        report['cases']={}; gold=[]; mask_gold=[]
        def tail_control(y,yy): return word_hash(y[:LIVE])==word_hash(yy[:LIVE])
        for idx,pattern in enumerate(('normal_seed3912026','periodic_channels_and_rows','mostly_zero_with_row_outliers')):
            if idx==0: inp=x
            elif idx==1:
                rid=torch.arange(M,dtype=torch.float32,device=dev)[:,None]; cid=torch.arange(H,dtype=torch.float32,device=dev)[None,:]
                inp=bf(torch.sin(rid*.037+cid*.011)*.17 + torch.cos(cid*.023-rid*.019)*.09)
            else:
                # Generate fixture on CPU, NOT quantization or a layer computation.
                # Eight active channels distinguish locality/group pattern from sin/noise.
                import numpy as np
                host=np.zeros((M,H),dtype='<f4'); r=np.arange(M,dtype=np.int32)
                for j in range(8): host[r,(37*r+257*j)%H]=((-1.)**j)*(1.+((r+j)%11))*.375
                inp=bf(torch.from_numpy(host).to(dev))
            case=report['cases'][pattern]={}
            for label,fused in (('baseline',False),('candidate',True),('restored',False)):
                report['phase']=pattern+'_'+label; trace={}; stations={}
                torch.npu.synchronize(); t0=time.perf_counter(); out=block(inp,stations=stations); torch.npu.synchronize()
                elapsed=time.perf_counter()-t0; trace.update(stations); trace['all_output_words']=word_hash(lane.word_store(torch,out.contiguous())); trace['mask_live_words']=word_hash(lane.word_store(torch,out[:LIVE].contiguous()))
                row=case[label]={'stations':trace,'untimed_admission_s':elapsed}; trace=None
                if idx==0:
                    pins={'attention':'64ea7ee3bd7cb4694f08a356dd60e6beae8ae32ff591eb3a840c4f450e1a2b61','block_output':'c232948e80c512ddbf40322816833cc70c42d1105a650cf3921c345849006b3e','input':'747f7d55eb3159f124ae822ad04ecba636e33407d64463dcba7429820771f570','msa_residual':'3dea1c05dd87850bdcfec44e5d5b0a3be838724f46d3b9962618e6f96b8361cf','swiglu_to_fc2':'b78ef0705ee88e414595a498735285f8b3c48346096c2d1159cca0efc9fb5da3'}
                    need(all(row['stations'][k]==v for k,v in pins.items()),'C39 differential baseline drift: '+label);row['c39_five_stations_match']=True
                if label=='baseline': expected=dict(row['stations'])
                else:
                    bad=[k for k,v in expected.items() if row['stations'].get(k)!=v];row['mismatching_stations']=bad
                    need(not bad and set(row['stations'])==set(expected),'paired numeric station mismatch: '+pattern+'/'+label+'/'+','.join(bad))
                # The live result must not change when masked K and V are overwritten.
                changed=block(inp,poison=True); need(tail_control(out,changed),'padded keys affect '+label);row['poisoned_mask_tail_exact_live']=True
                if idx==0 and label=='baseline':
                    for k in ('zero_msa','zero_mlp'):
                        need(not tail_control(out,block(inp,**{k:True})),'inactive branch: '+k)
                    case['nonzero_msa_and_mlp_residuals']=True
                del out,changed
            gold.append(expected['all_output_words']); mask_gold.append(expected['qkv_input'])
        need(len(set(gold))==len(set(mask_gold))==3,'three identical input/output proofs')
        trace=None
        # Capture a separate, untimed pair without station readbacks. The report
        # distinguishes target QKV-symbol admission from preexisting non-AICore
        # block ops. Never report an all-AICore block if that is not observed.
        report['phase']='profile_block'; from torch_npu import profiler as pp
        path=ROOT/'profile-block'; path.mkdir(mode=0o700)
        cfg=pp._ExperimentalConfig(profiler_level=pp.ProfilerLevel.Level1,export_type=pp.ExportType.Text)
        with pp.profile(activities=[pp.ProfilerActivity.CPU,pp.ProfilerActivity.NPU],experimental_config=cfg,
                        on_trace_ready=pp.tensorboard_trace_handler(str(path),worker_name='c42',async_mode=False)):
            for fused in (False,True): out=block(x);torch.npu.synchronize();del out
        files=list(path.glob('**/trace_view.json'));need(len(files)==1 and files[0].stat().st_size<=192<<20,'missing or oversized trace')
        raw=files[0].read_bytes(); ev=json.loads(raw); ev=ev['traceEvents'] if isinstance(ev,dict) else ev
        ids={e['pid'] for e in ev if e.get('name')=='process_name' and e.get('args',{}).get('name')=='Ascend Hardware'}
        hw=[e for e in ev if e.get('ph')=='X' and e.get('pid') in ids]; from collections import Counter
        tasks=Counter(e.get('args',{}).get('Task Type','unknown') for e in hw); names=Counter(e['name'] for e in hw)
        noncore=Counter(e['name'] for e in hw if e.get('args',{}).get('Task Type')!='AI_CORE'); qsym=projections['qkv'].symbol.decode('ascii');
        hits={key:names[p.symbol.decode('ascii')] for key,p in projections.items()}; epi_hits=names[es.decode('ascii')]
        transfers=[e for e in hw if 'memcpy' in e['name'].lower() or any(k in json.dumps([e['name'],e.get('args',{})]).lower().replace('_','').replace(' ','').replace('-','') for k in ('devicetohost','hosttodevice','d2h','h2d','dtoh','htod'))]
        report['hardware_profile']={'hardware_tasks':len(hw),'task_types':dict(tasks),'projection_hits':hits,'qkv_symbol':qsym,'fused_writeback_hits':epi_hits,'non_ai_core_ops':dict(noncore.most_common(24)),'copy_events':len(transfers),'all_ai_core':bool(hw and not noncore),'trace_sha256':hashlib.sha256(raw).hexdigest()}
        need(all(v==2 for v in hits.values()) and epi_hits==1,'expected two of each GEMM and one fused writeback')
        need(not transfers,'host/unknown transfer in timed block path'); del ev,hw,raw
        report['warm_aba']={}; expected=gold[0]
        for label,fused in (('baseline',False),('candidate',True),('restored',False)):
            report['phase']='timing_'+label;out=block(x);torch.npu.synchronize();del out
            torch.npu.reset_peak_memory_stats(0);samples=[]; row=report['warm_aba'][label]={'samples_ms':samples}
            for _ in range(7):
                torch.npu.synchronize();t0=time.perf_counter();out=block(x);torch.npu.synchronize();samples.append(1000*(time.perf_counter()-t0))
                need(word_hash(lane.word_store(torch,out.contiguous()))==expected,'timed output words changed');del out
            row.update(median_ms=statistics.median(samples),peak_allocated=torch.npu.max_memory_allocated(0),peak_reserved=torch.npu.max_memory_reserved(0))
        warm=report['warm_aba']; report.update(completed=True,phase='paired_diagnostic_complete',
            warm_median_ratio_before_to_candidate=warm['baseline']['median_ms']/warm['candidate']['median_ms'],
            warm_median_ratio_restored_to_candidate=warm['restored']['median_ms']/warm['candidate']['median_ms'],
            timing_scope='whole synthetic-input M1024 block including C41 fences; excludes setup, references, readbacks and profile; model-specific CPU-task flags reported separately',
            no_shared_patch=True,restored_dense_path=True)
    return report


def main():
    import block_projections as bp
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--diagnostic',action='store_true',required=True);p.parse_args()
    c=bp.common;c.check_private_runtime_root(ROOT,__file__);need((ROOT/'launcher-started').read_text().strip()==RUN,'wrong marker')
    need(c.digest(c.read_small(c.BRIDGE,4<<20))==c.BRIDGE_SHA,'bridge identity');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode())
    report={'run_id':RUN,'completed':False,'epilogue_reused':True,'production_admitted':False};rc=1
    try:c.with_checked_runtime(report,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:run(t,n,lib,ROOT,report));rc=0
    except Exception as e:
        report.update(completed=False,error_type=type(e).__name__,error=str(e)[:600]);import traceback;c.write_new(ROOT/'private-error.txt',traceback.format_exc().encode()[-5000:])
    c.write_new(ROOT/'receipt.json',(json.dumps(report,allow_nan=False,sort_keys=True,indent=2)+'\n').encode());return rc

if __name__=='__main__': raise SystemExit(main())
