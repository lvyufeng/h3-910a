"""C86: timed bridge from a qualified C79 raw FA to a complete real block0.
Stage 1 is isolated FA-only A/B/A on the SAME immutable Q/K/V (C75 never
returned to the block). Stage 2 times ONLY C79 inside the whole original block.
All brackets are nested perf_counter_ns + explicit NPU/ACL fences in one call.
No new binary, C82 override, stack, sampler, native baseline, or AV claim.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,json,os,signal,statistics,sys,time,traceback,warnings
from contextlib import ExitStack
from pathlib import Path
if __package__:
    from . import c79_centered_fa as approved, c80_corrected_stack as checks
else:
    import c79_centered_fa as approved, c80_corrected_stack as checks
raw,q,prev,ref,lb,c=approved.raw,approved.q,approved.prev,approved.ref,approved.lb,approved.c
RUN='e2e20261210c86';ROOT=Path('/home/h3-convrot-i8-'+RUN);N,L,H,D=approved.N,approved.L,approved.H,approved.D;A=approved.A
PINS={'c79_receipt':'bd41602d077765db9cec3a5a6998918b6ed9c386d9034e318c6599fc63526299','c79_gate':'c00b7033c23df98ec1f49d37d7816b59a439598b6b39449cfe2a241546e33ba9','c79_object':'75c505d4154c96153771fa581d6b93461fd2ee8d08fb9fece2b5939929cd06a1','c79_metadata':'aebf85ee03b2a780c8ffd2a94089547b2c11fc5914fd24f31dde384e3d5d57c5'}
LABEL=('C75_control','C79_corrected','C75_restored');SAMPLES=3;need=approved.need

def save(tag,d):
    b=(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();need(len(b)<131072,'oversize receipt');c.write_new(ROOT/(tag+'.json'),b)

def read_prior():
    base=approved.ROOT;gate=checks.original(c.read_generated(base/'execution-gate.json',16384,root=base),PINS['c79_gate']);src=checks.check_gate(gate,'c79');need(src['c79_centered_fa.py']==checks.C79_RUNNER and src['c79_tik_softmax.py']==checks.C79_SOFTMAX and gate['lease']['note']=='#30:e2e20261210c76','wrong C79 gate/source')
    r=checks.original(c.read_generated(base/'receipt.json',131072,root=base),PINS['c79_receipt']);first=checks.check_c79(r,PINS);orig=r['cases'][raw.CASES[-1]];need(orig['candidate']['clean']['raw_live_o_sha256']==first and not orig['control']['clean']['passed'],'wrong recovered kernel qualification');return orig,checks.object_for({'pins':PINS})

def require_geometry(t,qv,k,v,pad):
    need(type(pad) is int and pad==2 and all(tuple(x.shape)==(1,H,N,D) and x.dtype==t.float16 and x.device==t.device('npu:0') and x.is_contiguous() for x in (qv,k,v)),'invalid full geometry/scratch dtype/device')

def intervals(start,domain_end,pack_end,raw_end,wrap_end,*,outer=None):
    times=(start,domain_end,pack_end,raw_end,wrap_end);need(all(type(x) is int for x in times) and start<=domain_end<=pack_end<raw_end<=wrap_end,'invalid wrapper intervals');res={'wrapper_start_ns':start,'wrapper_end_ns':wrap_end,'domain_and_scale_ns':domain_end-start,'nd_to_nz_and_init_ns':pack_end-domain_end,'raw_launch_and_fences_ns':raw_end-pack_end,'nz_to_nd_and_fence_ns':wrap_end-raw_end,'wrapper_ns':wrap_end-start};need(sum(res[k] for k in ('domain_and_scale_ns','nd_to_nz_and_init_ns','raw_launch_and_fences_ns','nz_to_nd_and_fence_ns'))==res['wrapper_ns'],'inconsistent wrapper timing')
    if outer is not None:
        a,b=outer;need(type(a) is type(b) is int and a<=start<wrap_end<=b,'wrapper is outside this block');res.update(block_start_ns=a,block_end_ns=b,block_ns=b-a,rest_of_block_ns=b-a-res['wrapper_ns'])
    return res

def summary(rows,*,block=False):
    need(len(rows)==SAMPLES,'need three completed warm calls');key='block_ns' if block else 'wrapper_ns';vals=[d['timing'][key] for d in rows];rep=sorted(range(SAMPLES),key=lambda i:vals[i])[1];t=rows[rep]['timing'];need(t[key]==statistics.median(vals),'median case selection');out=dict(n=SAMPLES,median_scope=key,median_sample_index=rep,median_s=t[key]*1e-9,raw_s_same_sample=t['raw_launch_and_fences_ns']*1e-9,wrapper_s_same_sample=t['wrapper_ns']*1e-9,domain_and_scale_s_same_sample=t['domain_and_scale_ns']*1e-9,pack_and_init_s_same_sample=t['nd_to_nz_and_init_ns']*1e-9,unpack_s_same_sample=t['nz_to_nd_and_fence_ns']*1e-9)
    if block:out.update(block_s_same_sample=t['block_ns']*1e-9,nonwrapper_s_same_sample=t['rest_of_block_ns']*1e-9)
    return out

def returning_backend(tag):
    need(tag=='C79_corrected','refuse to feed rejected FA into the block');return tag

class WrappedFA:
    def __init__(self,t,npu,lib,handles,auth):
        self.t=t;self.lib=lib;self.handles=handles;self.auth=auth;self.stream=int(t.npu.current_stream().npu_stream);need(auth() is True and self.stream,'expired or no stream');self.b={k:t.empty(H*N*D,device='npu:0',dtype=t.float16).view(raw.NZ) for k in ('q','k','v','o')};self.b['l']=t.empty(H*N,device='npu:0',dtype=t.float32).view(1,H,N);self.desc=raw.f64.gm_operands(t,npu,self.b,raw.G);self.calls=0
    def checked_call(self,tag,qv,k,v,pad,*,for_block):
        need(tag in LABEL and (not for_block or returning_backend(tag)==tag) and self.auth() is True,'invalid wrapper call');t=self.t;ng=t.npu;require_geometry(t,qv,k,v,pad);need(int(ng.current_stream().npu_stream)==self.stream,'wrong stream');handle,sym=self.handles[tag]
        ng.synchronize();start=time.perf_counter_ns();scaled=(qv*q.SCALE).contiguous();need(all(bool(z.isfinite().all()) for z in (scaled,k,v)),'nonfinite logical FA inputs');bound=checks.input_bound(float(scaled.abs().amax().item()),float(k[:,:,:L,:].abs().amax().item()));ng.synchronize();dom=time.perf_counter_ns()
        for name,z in zip(('q','k','v'),(scaled,k,v)):raw.f64.copy_to_nz(z,self.b[name],raw.G)
        del scaled
        # Never satisfy a repeated launch with old GM. Sentinel initialization
        # costs the same work in both A legs and B and is counted explicitly.
        self.b['o'].fill_(float('nan'));self.b['l'].fill_(float('nan'));ng.synchronize();packed=time.perf_counter_ns();args=(handle,sym.encode(),32,*(self.b[n].data_ptr() for n in raw.f64.BODY));trace={}
        raw.f64.FenceBridge(self.lib,ng.synchronize,args,self.stream,before=True,after=True,trace=trace).fa910a_launch(*args,ctypes.c_void_p(self.stream));ng.synchronize();kernel=time.perf_counter_ns();out=raw.f64.torch_unpack(self.b['o'],raw.G);ng.synchronize();end=time.perf_counter_ns();need(trace==dict(pre_torch_fence=True,pre_raw_stream_sync_rc=0,launch_rc=0,post_raw_stream_sync_rc=0) and out.is_contiguous() and out.data_ptr()!=self.b['o'].data_ptr(),'wrong launch or output alias');self.calls+=1
        return out,dict(scope_tag=tag,symbol=sym,dot_bound=bound,fa_launches=1,trace=trace,timestamps=[start,dom,packed,kernel,end],timing=intervals(start,dom,packed,kernel,end))

def compare_output(t,np,op,out,gold,ref26):
    need(bool(out.isfinite().all()) and bool(op.b['l'].isfinite().all()),'unwritten/nonfinite FA output');h=hashlib.sha256()
    for head in range(H):h.update(out[0,head,:L].detach().cpu().contiguous().numpy())
    actual=t.stack([out[0,head,i] for head,i in A]).detach().cpu().contiguous().numpy();lse=t.stack([op.b['l'][0,head,i] for head,i in A]).cpu().contiguous().numpy();proof=dict(raw_live_o_sha256=h.hexdigest(),sample_o_sha256=c.digest(actual),sample_lse_sha256=c.digest(lse),metrics=approved.old.compare(np,actual,ref26,'real'))
    need(all(proof[k]==gold[k] for k in ('raw_live_o_sha256','sample_o_sha256','sample_lse_sha256')) and proof['metrics']['violations_per_anchor']==gold['sample']['violations_per_anchor'] and proof['metrics']['passed']==gold['sample']['passed'],'different retained output or FP32 oracle result');return proof

def _sha_banks(banks):
    ans=[]
    for x in banks:
        h=hashlib.sha256()
        for y in x[0]:h.update(y.detach().cpu().contiguous().numpy())
        ans.append(h.hexdigest())
    return ans

def measure(t,npu,lib,auth,r):
    import numpy as np,conditioning as con
    need(auth(),'gate');accepted,ob=read_prior();r['phase']='fixture';t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});kw,tags,tok=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,tok);del kw,tags;r['packing']=p.receipt();ref.check_plan(r['packing']);
    with ExitStack() as stack,t.inference_mode(),warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');_,of=stack.enter_context(c.sealed_kernel_object(ob));handle=lib.fa910a_register(os.fsencode(of),checks.SYMBOL.encode());need(handle,'C79 registration refused');good=(handle,checks.SYMBOL);bad=approved.p76.opened(stack,lib,'patched_diagnostic_only');need(good[1]!=bad[1],'control equals candidate');handles={'C75_control':bad,'C75_restored':bad,'C79_corrected':good};dispatch=checks._INT8Dispatch(lib);r['phase']='open_store';st=stack.enter_context(ref.c43.ls.open_store(t,npu,dispatch,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False));io=ref._head(st,t,auth);hidden,md,clocks=prev.fixture(t,p,io);del io;aux=prev.prepare_inputs(t,st,hidden,md);need(checks.residual_words(t,hidden)[0]==checks.PRE and aux[-1]==L,'not C51 pre-attention input');r['staging_initial_h2d_bytes']=st.stats['h2d_bytes'];r['memory_admission']=ref.c43.ls._memory(t,lb.workspace_bytes(N,N),ref.RESERVE,ref.LIMIT);r['input_live_sha256']=checks.PRE;op=WrappedFA(t,npu,lib,handles,auth);r['shape']=raw.G.shape;r['scratch']=op.desc
        class EndAtQKV(Exception):pass
        banks=[]
        def intercept(qv,k,v,n_pad):
            need(n_pad==2 and not banks,'unexpected callback');banks.extend((qv,k,v));raise EndAtQKV()
        r['phase']='capture_block0_real_QKV';idx=len(dispatch.calls)
        with st.layer(0) as layer:
            try:lb._once(t,layer,hidden,*aux,intercept,tile=lb.TILE,collect=False,poison=False)
            except EndAtQKV:pass
            else:raise ValueError('unexpected block ran past capture')
        need(tuple(dispatch.calls[idx:])==checks.KERNEL_ORDER[:13] and len(banks)==3,'incomplete pre-attention input');qv,k,v=banks;input_proof=_sha_banks(banks);r['immutable_qkv_sha256']=input_proof;r['phase']='fresh_independent_oracle';fresh=approved.p76.fp.fixed(t,qv,k,v,A,L,q.SCALE).cpu().contiguous().numpy();need(c.digest(fresh)==accepted['reference']['fixed_tree_sha256'],'C79 strict FP32 row reference not reproduced');r['strict_reference_sha256']=c.digest(fresh);r['wrapper_aba']={}
        for label in LABEL:
            trusted=label=='C79_corrected';anchor=accepted['candidate' if trusted else 'control']['clean'];r['phase']='warm_'+label;leg=r['wrapper_aba'][label]={'samples':[]};t.npu.reset_peak_memory_stats(0)
            for j in range(4):
                out,proof=op.checked_call(label,qv,k,v,2,for_block=False);proof.update(compare_output(t,np,op,out,anchor,fresh));del out
                if j==0:leg['warmup']=proof
                else:leg['samples'].append(proof)
            leg['summary']=summary(leg['samples']);leg['peak_reserved']=t.npu.max_memory_reserved(0);need(leg['peak_reserved']<=ref.LIMIT,'HBM limit');save('leg-'+label,leg)
        need(input_proof==_sha_banks(banks),'immutable Q/K/V changed during wrapper A/B/A');r['bindings_restored']=True;r['phase']='qualify_full_block';r['qualified_block']={'samples':[]};leg=r['qualified_block'];expected=None;t.npu.reset_peak_memory_stats(0)
        for j in range(4):
            entry=len(dispatch.calls);fa=[];outputs=[];operands=[];ng=t.npu;need(auth(),'expired before full block');ng.synchronize();b0=time.perf_counter_ns()
            def corrected(q1,k1,v1,n_pad):
                need(not fa and tuple(dispatch.calls[entry:])==checks.KERNEL_ORDER[:13],'wrong QKV dispatch/callback');y,part=op.checked_call('C79_corrected',q1,k1,v1,n_pad,for_block=True);fa.append(part);outputs.append(y);operands.extend((q1,k1,v1));return y
            with st.layer(0) as layer:y,_,cnt=lb._once(t,layer,hidden,*aux,corrected,tile=lb.TILE,collect=False,poison=False)
            ng.synchronize();b1=time.perf_counter_ns();need(len(fa)==len(outputs)==1 and cnt==dict.fromkeys(lb.OPS,13) and tuple(dispatch.calls[entry:])==checks.KERNEL_ORDER,'incorrect FA/INT8 launch counts');part=fa[0];part['timing']=intervals(*part['timestamps'],outer=(b0,b1));part.update(successful_int8_launches=len(dispatch.calls)-entry,projection_tile_calls=cnt)
            # Check FRESH results/operands only after the synchronized block clock;
            # output and QKV references are retained solely for untimed validation.
            need(all(t.equal(new,stable) for new,stable in zip(operands,banks)),'recomputed logical Q/K/V changed');part['attention']=compare_output(t,np,op,outputs[0],accepted['candidate']['clean'],fresh);part['block_live_sha256'],part['block_all_sha256']=checks.residual_words(t,y);finger=(part['block_live_sha256'],part['block_all_sha256']);need(finger[0]!=checks.PRE,'block residual unchanged')
            if expected is None:expected=finger;leg['warmup']=part
            else:need(finger==expected,'full output words differ from admitted warmup');leg['samples'].append(part)
            del y,outputs,operands
        leg['summary']=summary(leg['samples'],block=True);leg['peak_reserved']=ng.max_memory_reserved(0);need(leg['peak_reserved']<=ref.LIMIT and op.calls==16 and st.stats['h2d_bytes']==r['staging_initial_h2d_bytes'] and st.stats['fills']==[1]*10+[0]*40 and auth(),'missing calls, refill, HBM cap or lease');r.update(successful_candidate_full_blocks=4,warm_full_block_samples=3,total_fa_calls=op.calls,raw_int8_calls_including_initial_capture=len(dispatch.calls),rejected_outputs_consumed=0);save('qualified-block',leg)
    r.update(completed=True,phase='qualified_resident_block0_only')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--diagnostic',required=True,action='store_true');p.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'intent');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,parent='e2e20261210c85',completed=False,phase='gate',full_clip=False,production_admitted=False,cuda_compared=False,actual_generation_nfe=0,build=False,pins=PINS,scope='C75 vs C79 isolated true block0 Q/K/V wrapper. Only C79 enters the separately measured complete block0. No downstream layers, clip or 4090 rate. Includes output-sentinel fill and scale/domain checks; hashes/FP32 oracle/pack readbacks/final word checks outside clocks. Same-call timestamps, host synchronized wall, not device kernel cycles.');start=time.perf_counter()
    try:
        import round43_cases as cases
        from round43_guard import verified
        need(cases.parent('c86')==r['parent'] and cases.CASES['c86'][1:3]==(300,420),'wrong authorized plan');auth=verified(ROOT,'c86');need(auth(),'gate');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==ref.OMP,'OMP identity');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,r))
    except Exception as e:
        r.update(completed=False,error_type=type(e).__name__,error=str(e)[:500]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_s']=time.perf_counter()-start;save('receipt',r);return int(not r['completed'])
if __name__=='__main__':raise SystemExit(main())
