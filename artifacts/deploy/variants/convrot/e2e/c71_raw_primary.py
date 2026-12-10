"""C71 fault isolation on the rejected C57 D128 global FA binary. Raw only;
no wrapper warmup, compilation, model promotion, or conditional sampling. Exact
pre/post raw ACL stream fences AND pre-launch torch fence, as C64. Fresh flat
GM packets, masked-key populations and independent C65 oracle/tolerances.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,json,math,os,signal,sys,time,traceback,warnings
from pathlib import Path
from types import SimpleNamespace
if __package__:from . import c65_global_fa_oracle as q65,c64_fenced_decode_fa as f64
else:import c65_global_fa_oracle as q65,c64_fenced_decode_fa as f64
c,ref,lb,prev=q65.c,q65.ref,q65.lb,q65.prev
RUN='e2e20261210c71';ROOT=Path('/home/h3-convrot-i8-'+RUN);H,N,D,L=q65.H,q65.N,q65.D,q65.L
BR,BC=112,224;G=SimpleNamespace(heads=H,rows=N,dim=D,live=L,shape=(1,H,N,D));NZ=(1,H,D//16,N//16,16,16)
C64_SHA='6d2163a7aca354c61e1abc12c3c4f694ffa0b92900bc8ac9416485bea0fc1368';C65_SHA='8e9533ae3fda3ff7b744613e421ac765027df674434f0e52bc3e9949c297d8c2'
OSENT=-32752.;LSENT=-12345.;CASES=('uniform','two_pop','last_valid','block0_real_projection_fixture');SYMBOL=(prev.FA_NAME+'__kernel0').encode()
# Additional first/last keys of population boundary + padding rows audit the
# actual physical input, not just its logical reconstructed ND representation.
SPOTS=tuple(dict.fromkeys(q65.ANCHORS+((0,0),(1,4479),(7,4480),(54,L-1),(0,L),(55,N-1))))

def need(v,msg):
    if not v:raise ValueError(msg)

def save(tag,obj):
    b=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();need(len(b)<131072,'oversized receipt');c.write_new(ROOT/(tag+'.json'),b)

def prereqs(b64,b65):
    need(c.digest(b64)==C64_SHA and c.digest(b65)==C65_SHA,'prerequisite receipt SHA mismatch');r64,r65=map(json.loads,(b64,b65));z=r64['comparison']
    need(r64['completed'] is True and r64['cold_stock_uniform']['matches_c58_all_zero'] and z['physical_prelaunch_audit_complete'] and z['fully_fenced_raw_nz_gate'] and z['fully_fenced_raw_o_and_l_written'] and z['fully_fenced_wrapper_vs_raw_exact'],'missing C64 positive controlled D64 evidence')
    need(r65['completed'] and not r65['oracle_passed'] and r65['disposition']=='REJECT_FOR_PROMOTION' and r65['C55_self_hash_match'] and all(not v['passed'] and v['ordering_differences_clean']==0 for v in r65['cases'].values()),'missing rejected D128 oracle evidence')

def nz_index(h,i,d,*,rows=N,width=D):
    need(rows%16==width%16==0 and 0<=h<H and 0<=i<rows and 0<=d<width,'invalid NZ coordinate')
    return ((h*(width//16)+d//16)*rows+i)*16+d%16

def host_head(np,case,h,name,poison):
    # At most one head ND and its ~3.2 MB NZ packed result. No CPU attention.
    x=np.zeros((N,D),dtype='<f2');need(name in ('q','k','v') and case in CASES[:3],'synthetic input contract')
    if name=='q' and case!='uniform':x[::2,0]=np.float16(4*q65.SCALE);x[1::2,0]=-np.float16(4*q65.SCALE)
    if name=='k':
        if case=='two_pop':x[:q65.GROUP,0]=-2;x[q65.GROUP:L,0]=3
        if case=='last_valid':x[L-1,0]=32
    if name=='v':
        pat=np.where(np.arange(D)%2==0,1.,-.5)*(1 if h%2==0 else -1);x[:q65.GROUP]=pat*-.5;x[q65.GROUP:L-1]=pat*1.25;x[L-1]=pat*(256 if case=='uniform' else -1.5)
    if poison and name in ('v','k'):x[L:]=127 if name=='v' else 64
    nz=x.reshape(N//16,16,D//16,16).transpose(2,0,1,3).copy();return nz

def analytic_lse(np,case):
    need(case in CASES[:3],'unknown analytic case');v=[]
    for _,i in q65.ANCHORS:
        qs=float(np.float16(4*q65.SCALE))*(1 if i%2==0 else -1);a,b,d={'uniform':(0.,0.,0.),'two_pop':(-2*qs,3*qs,3*qs),'last_valid':(0.,0.,32*qs)}[case];v.append(math.log(q65.GROUP*math.exp(a)+(L-q65.GROUP-1)*math.exp(b)+math.exp(d)))
    return np.array(v,dtype='<f4')

def strict_lse(t,q,k):
    vals=[]
    for h,i in q65.ANCHORS:
        scores=(k[0,h,:L].float()*(q[0,h,i]*q65.SCALE).float()[None,:]).sum(1,dtype=t.float32);mx=scores.max();vals.append(mx+(scores-mx).exp().sum(dtype=t.float32).log())
    return t.stack(vals).cpu().contiguous().numpy()

class Physical:
    def __init__(self,np,lib):
        self.np=np;self.copy=lib.aclrtMemcpy;self.copy.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int];self.copy.restype=ctypes.c_int;self.bytes=0
    def read(self,x,element,n,dtype):
        a=self.np.empty(n,dtype=dtype);need(0<n<=16 and a.itemsize==x.element_size() and 0<=element<=x.numel()-n,'invalid bounded physical read');need(self.copy(ctypes.c_void_p(a.ctypes.data),a.nbytes,ctypes.c_void_p(x.data_ptr()+element*a.itemsize),a.nbytes,2)==0,'raw D2H failed');self.bytes+=a.nbytes;return a
    def vectors(self,x,anchors):return self.np.stack([self.np.concatenate([self.read(x,nz_index(h,i,d),16,'<f2') for d in range(0,D,16)]) for h,i in anchors])
    def lse(self,x,anchors):return self.np.asarray([self.read(x,h*N+i,1,'<f4')[0] for h,i in anchors])

def scan(t,np,bufs):
    # Count all-sentinel/mixed/overwritten Br=112 tiles on-device. Only small
    # head×tile masks come to host, not 186 MB O images. Silent untouched rows
    # are distinct from written-but-wrong scores. Collisions are possible on real O.
    o=bufs['o'].view(H,D//16,N//BR,BR*16);l=bufs['l'].view(H,N//BR,BR);out={}
    for key,x,sentinel in [('o',o,OSENT),('l',l,LSENT)]:
        eq=x==sentinel;allmask=eq.all(-1);anymask=eq.any(-1);bad=(~x.isfinite()).any(-1)
        if key=='o':allmask=allmask.all(1);anymask=anymask.any(1);bad=bad.any(1)
        allm,anym,badm=[z.cpu().contiguous().numpy().astype(bool) for z in (allmask,anymask,bad)];mixed=anym&~allm
        out[key]=dict(total_head_query_tiles=int(allm.size),fully_untouched_tiles=int(allm.sum()),partially_sentinel_tiles=int(mixed.sum()),nonfinite_tiles=int(badm.sum()),untouched_tile_counts_by_head=allm.sum(1).tolist(),first_16_untouched_head_tile_indices=np.argwhere(allm)[:16].tolist(),first_16_mixed_head_tile_indices=np.argwhere(mixed)[:16].tolist(),classification='sentinel coverage only; not evidence of a sparse attention implementation')
    return out

def audit_inputs(t,np,read,buf,q,k,v):
    audit={};wanted=[t.stack([(arg[0,h,i]*q65.SCALE if name=='q' else arg[0,h,i]) for h,i in SPOTS]).cpu().contiguous().numpy() for name,arg in zip(('q','k','v'),(q,k,v))]
    for name,expect in zip(('q','k','v'),wanted):
        phys=read.vectors(buf[name],SPOTS);diff=int(np.count_nonzero(phys.view('<u2')!=expect.view('<u2')));need(diff==0,name+' physical NZ spots != scaled logical input');audit[name]={'rows_sampled':len(SPOTS),'sample_words':phys.size,'physical_d2h_sha256':hashlib.sha256(phys).hexdigest(),'differences':diff}
    need(np.all(read.vectors(buf['o'],SPOTS)==OSENT) and np.all(read.lse(buf['l'],SPOTS)==LSENT),'physical sentinel initialization failed');return audit

def compare_lse(np,observed,expected):
    ok=np.isfinite(observed)&np.isfinite(expected);d=np.abs(observed.astype(np.float64)-expected);tol=.002+.002*np.abs(expected)
    return dict(all_finite=bool(ok.all()),violations=int(np.count_nonzero(~ok|(d>tol))),max_abs=float(d.max()) if ok.all() else None,expected=[float(v) for v in expected],observed=[float(v) if np.isfinite(v) else None for v in observed])

def raw_case(t,npu,np,lib,handle,read,stream,auth,tag,q,k,v,report):
    row=report.setdefault('cases',{}).setdefault(tag,{});ng=t.npu;kind='real' if tag==CASES[-1] else 'synthetic';anchor=q65.ANCHORS;strict=q65.transfer(t,q65.reference_rows(t,q,k,v),False);strict_l=strict_lse(t,q,k);want=strict if kind=='real' else q65.analytic(np,tag);expected_l=strict_l if kind=='real' else analytic_lse(np,tag)
    ok_strict=np.all(np.isfinite(strict)) and np.all(np.abs(strict-want)<=.0005+.0005*np.abs(want));row.update(strict_vs_independent=bool(ok_strict),strict_lse_vs_formula=bool(np.all(np.isfinite(strict_l)) and np.allclose(strict_l,expected_l,atol=.0005,rtol=.0005)),reference_sha256=hashlib.sha256(strict).hexdigest(),lse_reference_sha256=hashlib.sha256(strict_l).hexdigest(),kind=kind)
    tail_k=k[:,:,L:,:].clone();tail_v=v[:,:,L:,:].clone();result=None;records=[]
    try:
        for poison in (False,True):
            need(auth() and int(ng.current_stream().npu_stream)==stream,'expired/changed stream');mode='poison' if poison else 'clean';case=row[mode]={};before=read.bytes
            if poison:k[:,:,L:,:].fill_(64.);v[:,:,L:,:].fill_(127.)
            # Allocate flat first. Views cannot request native NZ or append
            # backend padding. Separate output sentinels for every fresh call.
            buf={name:t.empty(H*N*D,dtype=t.float16,device='npu:0').view(NZ) for name in ('q','k','v','o')};buf['l']=t.empty(H*N,dtype=t.float32,device='npu:0').view(1,H,N);case['physical_descriptor']=f64.gm_operands(t,npu,buf,G);buf['o'].fill_(OSENT);buf['l'].fill_(LSENT)
            if kind=='synthetic':
                for name in ('q','k','v'):
                    for parity in (0,1):
                        packet=t.from_numpy(host_head(np,tag,parity,name,poison)).to('npu:0');buf[name][0,parity::2].copy_(packet.unsqueeze(0).expand(H//2,-1,-1,-1,-1));del packet
            else:
                for name,x in zip(('q','k','v'),(q*q65.SCALE,k,v)):f64.copy_to_nz(x,buf[name],G)
            f64._drain_torch_and_raw(t,lib,stream);case['physical_input_spots']=audit_inputs(t,np,read,buf,q,k,v);need(auth() and int(ng.current_stream().npu_stream)==stream,'expired after physical input audit');args=(handle,SYMBOL,32,*(buf[name].data_ptr() for name in f64.BODY));trace=case['fence_trace']={}
            proxy=f64.FenceBridge(lib,ng.synchronize,args,stream,before=True,after=True,trace=trace);proxy.fa910a_launch(*args,ctypes.c_void_p(stream));ng.synchronize();obs=read.vectors(buf['o'],anchor);ls=read.lse(buf['l'],anchor);nd=f64.torch_unpack(buf['o'],G);ndrows=q65.transfer(t,t.stack([nd[0,h,i] for h,i in anchor]),True);need(not np.any(obs.view('<u2')!=ndrows.view('<u2')),'physical to reported ND differs')
            case.update(oracle=q65.metrics(np,obs,want,kind),lse=compare_lse(np,ls,expected_l),coverage=scan(t,np,buf),raw_to_nd_sample_diffs=0,direct_physical_d2h_bytes=read.bytes-before,observed_sha256=hashlib.sha256(obs).hexdigest());records.append((obs.copy(),ls.copy()));case['passed']=case['oracle']['passed'] and not case['lse']['violations'] and all(not any(z[k] for k in ('fully_untouched_tiles','partially_sentinel_tiles','nonfinite_tiles')) for z in case['coverage'].values());need(ng.max_memory_reserved(0)<=ref.LIMIT,'HBM cap exceeded')
            if not poison and kind=='real':result=nd
            del buf,nd
        row['poison_changed_o_words']=int(np.count_nonzero(records[0][0].view('<u2')!=records[1][0].view('<u2')));row['poison_changed_l_words']=int(np.count_nonzero(records[0][1].view('<u4')!=records[1][1].view('<u4')));row['passed']=all(row[x]['passed'] for x in ('clean','poison')) and row['strict_vs_independent'] and row['strict_lse_vs_formula'] and not row['poison_changed_o_words'] and not row['poison_changed_l_words']
    finally:k[:,:,L:,:].copy_(tail_k);v[:,:,L:,:].copy_(tail_v);ng.synchronize()
    save('case-'+tag,row);return result

def measure(t,npu,lib,auth,r):
    import numpy as np
    import conditioning as con
    need(auth(),'gate');old64=f64.ROOT;prereqs(c.read_generated(old64/'receipt.json',262144,root=old64),c.read_generated(q65.ROOT/'receipt.json',131072,root=q65.ROOT));r.update(c64_sha=C64_SHA,c65_sha=C65_SHA,object_sha256=prev.FA_PINS['o'],meta_sha256=prev.FA_PINS['json'],anchors=q65.ANCHORS,input_spots=SPOTS,oracle_tolerances=q65.TOL,real_nontrivial_row_rrmse=q65.RRMSE,lse_tolerances=[.002,.002])
    key=prev.FA_NAME;fa=ref.c43.configure_fa(ROOT);need(not fa._CACHE and not fa._SCRATCH and not fa._PAD_BUFFERS and fa._runtime_core_budget()==32 and fa._kernel_cache_key(1,H,N,D,fa.pick_tile(N,128),fa.pick_tile(N,304),32,L)==key,'wrong first-touch geometry/core');stem=q65.b.ROOT/'fa_cache'/key/key;o=c.read_generated(stem.with_suffix('.o'),8<<20,root=q65.b.ROOT);md=c.read_generated(stem.with_suffix('.json'),131072,root=q65.b.ROOT);need(c.digest(o)==prev.FA_PINS['o'] and c.digest(md)==prev.FA_PINS['json'],'C57 retained artifact changed');meta=json.loads(md);need((meta['blockDim'],meta['kernelName'],meta['fa910a_key_seq_limit'],meta['fa910a_kernel_version'])==(32,SYMBOL.decode(),L,3),'wrong kernel metadata');stream=int(t.npu.current_stream().npu_stream);read=Physical(np,lib)
    t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'})
    with c.sealed_kernel_object(o) as (_,p),t.inference_mode(),warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');handle=lib.fa910a_register(os.fsencode(p),SYMBOL);need(handle and stream,'registration/stream');r['synthetic_memory']=ref.c43.ls._memory(t,lb.workspace_bytes(N,N),ref.RESERVE,ref.LIMIT)
        for case in CASES[:3]:
            r['phase']='raw_'+case;need(auth(),'expired fixture');q,k,v=q65.make(t,case);raw_case(t,npu,np,lib,handle,read,stream,auth,case,q,k,v,r);del q,k,v
        t.npu.synchronize();t.npu.empty_cache();r['phase']='prepare_real';kw,tags,proof=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,proof);del kw,tags;r['packing']=p.receipt();ref.check_plan(r['packing'])
        with ref.c43.ls.open_store(t,npu,lib,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False) as st:
            io=ref._head(st,t,auth);x,md,clocks=prev.fixture(t,p,io);del io;co,si,tv,seg,live=prev.prepare_inputs(t,st,x,md);need(live==L,'wrong real keys');r['real_memory']=ref.c43.ls._memory(t,lb.workspace_bytes(N,N),ref.RESERVE,ref.LIMIT);calls=[];r['phase']='raw_real'
            def att(q,k,v,n_pad):
                need(n_pad==2 and not calls and q.shape==G.shape,'wrong real QKV callback');calls.append(1);return raw_case(t,npu,np,lib,handle,read,stream,auth,CASES[-1],q,k,v,r)
            with st.layer(0) as layer:y,_,cnt=lb._once(t,layer,x,co,si,tv,seg,L,att,tile=lb.TILE,collect=False,poison=False)
            need(calls==[1] and cnt==dict.fromkeys(lb.OPS,13),'wrong projection coverage');del y
    need(not fa._CACHE and len(r['cases'])==4 and auth(),'incomplete raw-only test');r['direct_physical_d2h_bytes']=read.bytes;r['peak_reserved']=t.npu.max_memory_reserved(0);r['independent_oracle_passed']=all(x['passed'] for x in r['cases'].values());r.update(completed=True,phase='raw_diagnostic_complete',disposition='DIAGNOSTIC_PASS_SAMPLED_ONLY' if r['independent_oracle_passed'] else 'REJECT_PRIMARY_FA');return r

def main():
    pp=argparse.ArgumentParser(description=__doc__);pp.add_argument('--diagnostic',action='store_true',required=True);pp.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,parent='e2e20261210c63',completed=False,phase='gate',scope='Retained rejected primary FA; analytic and real QKV sampled full-key row oracles only',full_clip=False,production_admitted=False,compile=False,old_hash_used_as_numeric_gold=False);start=time.perf_counter()
    try:
        import round43_cases as cases
        from round43_guard import verified
        need(cases.parent('c71')=='e2e20261210c63' and cases.CASES['c71'][1:3]==(300,420),'wrong plan');auth=verified(ROOT,'c71');need(auth(),'gate');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==ref.OMP,'OMP identity');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,r))
    except Exception as e:
        r.update(completed=False,error_type=type(e).__name__,error=str(e)[:500],disposition='UNRESOLVED_OR_INCOMPLETE');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_s']=time.perf_counter()-start;save('receipt',r);return int(not r.get('independent_oracle_passed'))

if __name__=='__main__':sys.exit(main())
