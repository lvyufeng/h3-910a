"""C90 diagnostic: replace ONLY the expensive C86 domain guard on qualified C79.
One target-private AI-core binary scans every original Half word. No cached
bound, no CPU model, no relaxed validation. C86 old/fast/restored on the SAME
sealed FA object, raw launch/pack/unpack fences and true block0 QKV. Keep only
if independent hardware word witnesses and real 26-row/full block gates pass.
"""
from __future__ import annotations
import argparse,ctypes,json,math,os,signal,statistics,struct,sys,time,traceback,warnings
from contextlib import ExitStack
from pathlib import Path
if __package__:from . import c86_qualified_block as old,c90_tik_guard as emit
else:import c86_qualified_block as old,c90_tik_guard as emit
raw,q,prev,ref,lb,c,checks=old.raw,old.q,old.prev,old.ref,old.lb,old.c,old.checks
RUN='e2e20261210c90';ROOT=Path('/home/h3-convrot-i8-'+RUN);C86='ba0c883a12a4528ef632d15bbcad6e0fe8c6758dee1997a0e3652c2310b752e4';A=old.A;H,N,L,D=old.H,old.N,old.L,old.D;LABELS=('original','fast','restored');need=old.need

def save(name,row):
    b=(json.dumps(row,sort_keys=True,allow_nan=False,indent=2)+'\n').encode();need(len(b)<131072,'oversized receipt');c.write_new(ROOT/(name+'.json'),b)

def verdict(codes):
    need(len(codes)==5 and all(type(x) in (int,float) and math.isfinite(x) and x==int(x) and 0<=x<=32767 for x in codes),'invalid kernel magnitudes');qraw,scaled,live,tail,v=map(int,codes)
    if max(codes)>=0x7c00:return False,None
    cv=lambda x:struct.unpack('<e',struct.pack('<H',x))[0];bound=cv(scaled)*cv(live)*D
    return bound<=16384.,bound

def c86_reference(b):
    r=checks.original(b,C86);need(r['completed'] and r['phase']=='qualified_resident_block0_only' and r['pins']==old.PINS and r['warm_full_block_samples']==3 and r['total_fa_calls']==16,'wrong C86 measurement');rows=r['qualified_block']['samples'];a=rows[0];f=(a['block_live_sha256'],a['block_all_sha256']);need(all(q['successful_int8_launches']==52 and q['fa_launches']==1 and (q['block_live_sha256'],q['block_all_sha256'])==f for q in rows),'inconsistent C86 block gold');return r,f

def capture_gold(t,st,dispatch,hidden,aux):
    banks=[]
    class Stop(Exception):pass
    def take(qv,k,v,n_pad):need(n_pad==2 and not banks,'wrong prefix callback');banks.extend((qv,k,v));raise Stop()
    start=len(dispatch.calls)
    with st.layer(0) as layer:
        try:lb._once(t,layer,hidden,*aux,take,tile=lb.TILE,collect=False,poison=False)
        except Stop:pass
        else:raise ValueError('unexpected block continuation')
    need(len(banks)==3 and tuple(dispatch.calls[start:])==checks.KERNEL_ORDER[:13],'missing QKV kernels');return banks

def build(plat,tik,lib,stack,r):
    b=ROOT/'build-guard';b.mkdir(mode=0o700);start=time.perf_counter();os.chdir(b)
    try:
        t,name,ins,outs=emit.emit(tik,plat);t.BuildCCE(kernel_name=name,inputs=ins,outputs=outs,config={'save_temp_cce_file':True,'dump_cce_code':False})
    finally:os.chdir(ROOT);r['wall_s']=time.perf_counter()-start
    stem=b/'kernel_meta'/name;o=c.read_generated(stem.with_suffix('.o'),2<<20,root=ROOT);meta=c.read_generated(stem.with_suffix('.json'),131072,root=ROOT);sym=c.exact_kernel_metadata(o,json.loads(meta),name,block_dim=emit.CORES);span=c.device_kernel_span(o,sym);_,p=stack.enter_context(c.sealed_kernel_object(o));h=lib.fa910a_register(os.fsencode(p),sym.encode());need(h,'guard registration');r.update(object_sha256=c.digest(o),metadata_sha256=c.digest(meta),symbol=sym,text_bytes=span.size,cores=emit.CORES);return h,sym.encode()

class Scan:
    def __init__(self,t,npu,lib,reg,auth):
        self.t=t;self.npu=npu;self.lib=lib;self.h,self.sym=reg;self.auth=auth;self.stream=int(t.npu.current_stream().npu_stream);self.out=t.empty(H*5*64,device='npu:0',dtype=t.float32).view(H,5,64);self.calls=0
    def read(self,qv,scaled,k,v):
        t=self.t;need(self.auth() and self.stream and int(t.npu.current_stream().npu_stream)==self.stream,'guard lease or stream');old.require_geometry(t,qv,k,v,2);old.require_geometry(t,scaled,k,v,2);xs=(qv,scaled,k,v,self.out);interval=[]
        for z in xs:
            ptr=z.data_ptr();sz=z.numel()*z.element_size();need(z.is_contiguous() and z.storage_offset()==0 and ptr>0 and ptr%32==0 and z.untyped_storage().data_ptr()==ptr and z.untyped_storage().nbytes()>=sz and int(self.npu.get_npu_format(z)) in (0,2) and all(ptr+sz<=a or b<=ptr for a,b in interval),'guard GM not plain/overlap');interval.append((ptr,ptr+sz))
        self.out.fill_(-1.);args=(self.h,self.sym,emit.CORES,*[z.data_ptr() for z in xs]);px=raw.f64.FenceBridge(self.lib,t.npu.synchronize,args,self.stream,before=True,after=True,trace={});px.fa910a_launch(*args,ctypes.c_void_p(self.stream));self.calls+=1
        # 5 FP32 integer codes, plus one scalar certifying every return lane was
        # overwritten. Reduction stays on NPU. No tensor returned to the model.
        need(bool((self.out>=0.).all()),'unwritten/nonfinite guard result');zs=self.out.amax(dim=2).amax(dim=0).cpu().tolist();return list(map(int,zs)) if all(z==int(z) for z in zs) else zs

def ref_decision(t,scaled,k,v):
    ok=all(bool(z.isfinite().all()) for z in (scaled,k,v));
    if not ok:return False,None
    a=float(scaled.abs().amax().item());b=float(k[:,:,:L,:].abs().amax().item());bound=a*b*D;return bound<=16384.,bound

def probes(t,scan,auth,r):
    # Stored uint16 patterns are written via a signed int16 view; never inject
    # sNaN via a float assignment which could quiet/canonicalize it. Live/pad
    # positions intentionally exercise head 0/55, tile 63/64 and both pair lanes.
    dev=t.device('npu:0');shape=(1,H,N,D);qv=t.zeros(shape,dtype=t.float16,device=dev);k=t.zeros_like(qv);v=t.zeros_like(qv);banks=(qv,k,v);cases=[('all_zero',None,0,0,0,0,True),('negative_zero',1,55,L,127,0x8000,True),('pad_max_finite',1,55,N-1,127,0xfbff,True),('valid_subnormal',1,0,L-1,126,1,True),('raw_q_snan',0,55,N-1,127,0x7c01,False),('k_negative_snan',1,0,63,0,0xfc02,False),('k_pad_qnan',1,55,L,127,0xfe77,False),('k_pad_inf',1,0,L+1,126,0x7c00,False),('v_negative_infinity',2,55,64,127,0xfc00,False),('v_pad_nan',2,1,N-1,3,0x7fff,False)]
    s=r['probes']={}
    for name,idx,hd,ri,di,w,want in cases:
        need(auth(),'expired probe');z=None
        if idx is not None:
            z=banks[idx].view(t.int16);z[0,hd,ri,di].fill_(w-65536 if w>=32768 else w)
        scaled=(qv*q.SCALE).contiguous();codes=scan.read(qv,scaled,k,v);got=verdict(codes);original=ref_decision(t,scaled,k,v);need(got[0] is want and original[0] is want,'exceptional admission mismatch '+name);exp=[0]*5
        if idx is not None:
            g=(0 if idx==0 else 4 if idx==2 else 2 if ri<L else 3);exp[g]=w&0x7fff
            if idx==0:exp[1]=int(scaled.view(t.int16)[0,hd,ri,di].item())&0x7fff
        need(codes==exp,'exact half magnitude mismatch '+name);s[name]=dict(max_codes=codes,passed_guard=got[0],same_as_reference=True)
        if idx is not None:z[0,hd,ri,di].fill_(0)
        del scaled
    # Scale chosen from actual Half arithmetic rather than a float-domain
    # approximation. At threshold and next representable live K must diverge.
    qv[0,0,0,0].fill_(math.sqrt(128));k[0,0,L-1,127].fill_(128.);k[0,0,L,0].fill_(65504.);scaled=(qv*q.SCALE).contiguous();need(float(scaled[0,0,0,0].item())==1.,'threshold fixture scale');
    for name,step,want in [('edge_equal',128.,True),('over_edge',128.125,False)]:
        k[0,0,L-1,127].fill_(step);codes=scan.read(qv,scaled,k,v);got=verdict(codes);need(got==ref_decision(t,scaled,k,v) and got==(want,step*128),'bound edge mismatch');s[name]=dict(bound=got[1],passed_guard=got[0],max_codes=codes)
    # These are explicit hardware witnesses. The exhaustive 65,536-pattern
    # bit-mapping proof is an OFFLINE test, not a hardware measurement.
    save('01-exceptional',s)

class FastWrapped(old.WrappedFA):
    def __init__(self,*args,scan):super().__init__(*args);self.scan=scan
    def call(self,tag,qv,k,v,n_pad):
        if tag in ('original','restored'):return self.checked_call('C79_corrected',qv,k,v,n_pad,for_block=True)
        need(tag=='fast' and self.auth() and int(self.t.npu.current_stream().npu_stream)==self.stream,'invalid guard call');t=self.t;ng=t.npu;old.require_geometry(t,qv,k,v,n_pad);h,sym=self.handles['C79_corrected'];ng.synchronize();start=time.perf_counter_ns();scaled=(qv*q.SCALE).contiguous();codes=self.scan.read(qv,scaled,k,v);ok,bound=verdict(codes);need(ok,'inputs outside C79 domain');ng.synchronize();dom=time.perf_counter_ns()
        for name,z in zip(('q','k','v'),(scaled,k,v)):raw.f64.copy_to_nz(z,self.b[name],raw.G)
        del scaled;self.b['o'].fill_(float('nan'));self.b['l'].fill_(float('nan'));ng.synchronize();packed=time.perf_counter_ns();args=(h,sym.encode(),32,*(self.b[z].data_ptr() for z in raw.f64.BODY));trace={};raw.f64.FenceBridge(self.lib,ng.synchronize,args,self.stream,before=True,after=True,trace=trace).fa910a_launch(*args,ctypes.c_void_p(self.stream));ng.synchronize();kernel=time.perf_counter_ns();out=raw.f64.torch_unpack(self.b['o'],raw.G);ng.synchronize();end=time.perf_counter_ns();need(trace==dict(pre_torch_fence=True,pre_raw_stream_sync_rc=0,launch_rc=0,post_raw_stream_sync_rc=0) and out.data_ptr()!=self.b['o'].data_ptr(),'wrapper ABI');self.calls+=1;return out,dict(symbol=sym,fa_launches=1,dot_bound=bound,max_codes=codes,timestamps=[start,dom,packed,kernel,end],timing=old.intervals(start,dom,packed,kernel,end))

def measure(t,npu,plat,tik,lib,auth,r):
    import numpy as np,conditioning as con
    need(auth(),'gate');prior,finger=c86_reference(c.read_generated(old.ROOT/'receipt.json',131072,root=old.ROOT));accepted,obj=old.read_prior();t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});r['phase']='build_guard';r['build']={}
    with ExitStack() as stack,t.inference_mode(),warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');reg=build(plat,tik,lib,stack,r['build']);scan=Scan(t,npu,lib,reg,auth);r['phase']='exceptional_hardware_probes';probes(t,scan,auth,r);t.npu.synchronize();t.npu.empty_cache();r['phase']='packing';kw,tags,token=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,token);del kw,tags;r['packing']=p.receipt();ref.check_plan(r['packing']);_,f=stack.enter_context(c.sealed_kernel_object(obj));hdl=lib.fa910a_register(os.fsencode(f),checks.SYMBOL.encode());need(hdl,'C79 registration');dispatch=checks._INT8Dispatch(lib);st=stack.enter_context(ref.c43.ls.open_store(t,npu,dispatch,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False));io=ref._head(st,t,auth);hidden,md,clocks=prev.fixture(t,p,io);del io;aux=prev.prepare_inputs(t,st,hidden,md);need(checks.residual_words(t,hidden)[0]==checks.PRE and aux[-1]==L,'primary hidden');op=FastWrapped(t,npu,lib,{'C79_corrected':(hdl,checks.SYMBOL)},auth,scan=scan);r['memory_admission']=ref.c43.ls._memory(t,lb.workspace_bytes(N,N),ref.RESERVE,ref.LIMIT);r['phase']='reference';banks=capture_gold(t,st,dispatch,hidden,aux);need(old._sha_banks(banks)==prior['immutable_qkv_sha256'],'C86 QKV mismatch');gold=accepted['candidate']['clean'];fresh=old.approved.p76.fp.fixed(t,*banks,old.A,L,q.SCALE).cpu().contiguous().numpy();need(c.digest(fresh)==accepted['reference']['fixed_tree_sha256'],'reference drift');s=(banks[0]*q.SCALE).contiguous();zcodes=scan.read(banks[0],s,banks[1],banks[2]);ok,bound=verdict(zcodes);need(ok and (ok,bound)==ref_decision(t,s,banks[1],banks[2]) and bound==prior['qualified_block']['warmup']['dot_bound'],'different guard on real banks');del s;r['real_guard_proof']=dict(max_codes=zcodes,dot_bound=bound);fill=st.stats['h2d_bytes'];ng=t.npu
        for family in ('wrapper','block'):
            group=r[family+'_aba']={}
            for label in LABELS:
                r['phase']=family+'_'+label;leg=group[label]={'samples':[]};ng.reset_peak_memory_stats(0);ng.synchronize()
                for j in range(4):
                    yy=None;outs=[];parts=[];before=len(dispatch.calls);before_scan=scan.calls
                    if family=='wrapper':
                        y,part=op.call(label,*banks,2);outs.append(y);parts.append(part);del y
                    else:
                        def att(qv,k,v,n_pad):
                            need(not parts and tuple(dispatch.calls[before:])==checks.KERNEL_ORDER[:13],'bad QKV order');y,part=op.call(label,qv,k,v,n_pad);outs.append(y);parts.append(part);return y
                        ng.synchronize();outer=time.perf_counter_ns()
                        with st.layer(0) as layer:yy,_,cnt=lb._once(t,layer,hidden,*aux,att,tile=lb.TILE,collect=False,poison=False)
                        ng.synchronize();end=time.perf_counter_ns();need(cnt==dict.fromkeys(lb.OPS,13) and tuple(dispatch.calls[before:])==checks.KERNEL_ORDER,'wrong block kernel population');parts[0]['timing']=old.intervals(*parts[0]['timestamps'],outer=(outer,end));parts[0]['confirmed_int8_calls']=52
                    need(len(parts)==len(outs)==1 and scan.calls-before_scan==int(label=='fast') and parts[0]['dot_bound']==bound,'stale or skipped input scan');part=parts[0];part['proof']=old.compare_output(t,np,op,outs[0],gold,fresh)
                    if yy is not None:
                        got=checks.residual_words(t,yy);need(got==finger,'C86 complete block live or all output differs');part['output_words']=got;del yy
                    if j==0:leg['warmup']=part
                    else:leg['samples'].append(part)
                leg['summary']=old.summary(leg['samples'],block=family=='block');leg['peak_reserved']=ng.max_memory_reserved(0);need(leg['peak_reserved']<=ref.LIMIT and auth() and st.stats['h2d_bytes']==fill and st.stats['fills']==[1]*10+[0]*40,'HBM/lease/refill');save(family+'-'+label,leg)
            med=[group[k]['summary']['median_s'] for k in LABELS];r[family+'_result']=dict(medians_s=med,fast_strictly_faster_than_both=med[1]<min(med[0],med[2]))
        need(op.calls==24 and len(dispatch.calls)==13+12*52,'unreconciled dispatches');r.update(fa_launches=op.calls,int8_launches=len(dispatch.calls),guard_launches=scan.calls,restored_original=True,completed=True,phase='complete',disposition='KEEP_PRIVATE_GUARD' if r['block_result']['fast_strictly_faster_than_both'] and r['wrapper_result']['fast_strictly_faster_than_both'] else 'RETAIN_ORIGINAL')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--diagnostic',action='store_true',required=True);p.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'intent');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term);start=time.perf_counter();r=dict(run_id=RUN,phase='gate',completed=False,c86_receipt=C86,scope='Same C86 C79 object, synthetic post-refiner real-weight resident block0; only guard changes; not sampler, quality, CUDA or AV throughput',full_clip=False,production_admitted=False)
    try:
        import round43_cases as cases
        from round43_guard import verified
        need(cases.parent('c90')=='e2e20261210c85' and cases.CASES['c90'][1:3]==(300,420),'wrong authorized budget');auth=verified(ROOT,'c90');need(auth(),'gate');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==ref.OMP,'OMP');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,p,k,lib,auth,r))
    except Exception as e:r.update(completed=False,error_type=type(e).__name__,error=str(e)[:500],disposition='FAILED_OR_INCOMPLETE');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_wall_s']=time.perf_counter()-start;save('receipt',r);return int(not r['completed'])
if __name__=='__main__':sys.exit(main())
