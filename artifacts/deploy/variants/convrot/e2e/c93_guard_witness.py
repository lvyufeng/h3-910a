"""C93: discriminate C90's raw sNaN disagreement before any FA measurement.

Only the sealed prior C90 object; no compile, replay of the failed worker or
relaxed guard. Inject controlled binary16 GM words, also reproduce the C90
int16-view injection separately. Capture raw/scaled bytes with physical ACL
D2H, independent IEEE decision, legacy decision, physical guard output and
Torch-reduced guard output *before* checking any numerical disposition. Unsafe
witnesses never reach attention. Timings are finite-fixture diagnostics only.
"""
from __future__ import annotations
import argparse,ctypes,json,math,os,signal,struct,sys,time,traceback,warnings
from contextlib import ExitStack
from pathlib import Path
if __package__:from . import c90_fast_guard as p
else:import c90_fast_guard as p
old,raw,q,prev,ref,lb,c,checks=p.old,p.raw,p.q,p.prev,p.ref,p.lb,p.c,p.checks
H,N,D,L=p.H,p.N,p.D,p.L;need=p.need
RUN='e2e20261210c93';ROOT=Path('/home/h3-convrot-i8-'+RUN);C90='0d007258507e70d5a39477e1238d80f8fd413fca25cbea77362713a09e88cb26';OBJ='4c6f0ee2a2e68a2e11c8050708cb4a1df497fbf53511af4ca815a52fb8d1a56e';META='bfa0b8e23b3f45cff121a6952f9b6c07e124cbbad1a976fbc16607a63a426ede'
NAMES=('Q','scaled_Q','K_live','K_tail','V')
# (Q/K/V index, head, row, channel, injected little-endian word).
CASES={'zero':(), 'negative_zero':((1,55,L,127,0x8000),),'pad_finite':((1,55,N-1,127,0xfbff),),'positive_subnormal':((1,0,L-1,126,1),),'raw_q_snan':((0,55,N-1,127,0x7c01),),'raw_q_negative_qnan':((0,3,63,126,0xfe80),),'raw_q_inf':((0,21,17,3,0x7c00),),'live_k_neg_snan':((1,0,63,0,0xfc02),),'pad_k_qnan':((1,55,L,127,0xfe77),),'pad_k_inf':((1,0,L+1,126,0x7c00),),'negative_v_inf':((2,55,64,127,0xfc00),),'pad_v_nan':((2,1,N-1,3,0x7fff),),'negative_q_subnormal':((0,55,L-1,126,0x8001),),'edge_equal':((0,0,0,0,0x49a8),(1,0,L-1,127,0x5800),(1,0,L,0,0x7bff)),'edge_over':((0,0,0,0,0x49a8),(1,0,L-1,127,0x5801),(1,0,L,0,0x7bff))}

def save(tag,row):
    b=(json.dumps(row,allow_nan=False,sort_keys=True,indent=2)+'\n').encode();need(len(b)<131072,'oversize');c.write_new(ROOT/(tag+'.json'),b)

def ieee(w):
    need(type(w) is int and 0<=w<=65535,'bad IEEE word');mag=w%32768;exp,mant=divmod(mag,1024)
    if exp==31:return ('infinity' if not mant else 'quiet_nan' if mant&512 else 'signaling_nan',None)
    value=math.ldexp(mant,-24) if exp==0 else math.ldexp(1024+mant,exp-25)
    return ('zero' if not mag else 'subnormal' if not exp else 'normal',value)

def physical_oracle(observations):
    # Banks freshly zeroed at every case. Only the listed positions can have a
    # nonzero word. For every touched coordinate read ALL four actual words.
    maxima=[0]*5
    for point in observations:
        ri=point['row'];w=point['actual_words'];need(0<=ri<N and len(w)==4,'bad GM observation')
        for i,g in enumerate((0,1,2 if ri<L else 3,4)):ieee(w[i]);maxima[g]=max(maxima[g],w[i]&32767)
    values=[ieee(w)[1] for w in maxima]
    if None in values:return maxima,(False,None)
    bound=values[1]*values[2]*128
    return maxima,(bound<=16384.,bound)

def review_case(points,exact,codes,physical_codes,actual_verdict,legacy):
    expect,ver=physical_oracle(points);scan_exact=expect==codes==physical_codes and tuple(actual_verdict)==ver
    return dict(expected_codes=expect,ieee_admitted=ver[0],ieee_bound=ver[1],injection_exact=bool(exact),scan_codes_exact=scan_exact,legacy_accepts=legacy[0],legacy_bound=legacy[1],legacy_agrees_ieee=tuple(legacy)==ver,legacy_accepts_forbidden=bool(legacy[0] and not ver[0]),fast_guard_admitted=actual_verdict[0],fast_guard_bound=actual_verdict[1],applied_admission=bool(ver[0] and ver[0]==actual_verdict[0] and scan_exact and exact))

def decision(rows):
    direct={k:r for k,r in rows.items() if r['method']=='acl'}
    need(set(direct)==set(CASES) and set(rows)==set(CASES)|{'torch_raw_q_snan'},'incomplete probe corpus')
    exact=all(v['scan_codes_exact'] for v in rows.values()) and all(v['injection_exact'] for v in direct.values())
    need(all(not v['applied_admission'] for v in rows.values() if not v['ieee_admitted']),'invalid data must never pass')
    # True and false independent decisions are required; rejection of every
    # input cannot qualify. Edge inputs have strict analytically known bounds.
    known=direct['edge_equal']['ieee_bound']==16384. and direct['edge_equal']['applied_admission'] and direct['edge_over']['ieee_bound']==16400. and not direct['edge_over']['ieee_admitted'] and not direct['raw_q_snan']['ieee_admitted']
    return dict(candidate_witnesses_qualified=bool(exact and known),cases=len(rows),direct_injections=len(direct),legacy_accepted_invalid=[k for k,v in rows.items() if v['legacy_accepts_forbidden']],legacy_disagreements=[k for k,v in rows.items() if not v['legacy_agrees_ieee']],scan_mismatches=[k for k,v in rows.items() if not v['scan_codes_exact']],injection_mismatches=[k for k,v in rows.items() if not v['injection_exact']])

def sealed(stack,lib):
    raw90=c.read_generated(p.ROOT/'receipt.json',131072,root=p.ROOT);r=checks.original(raw90,C90);need(r['completed'] is False and r['error']=='exceptional admission mismatch raw_q_snan' and r['build']['object_sha256']==OBJ and r['build']['metadata_sha256']==META and set(r['probes'])=={'all_zero','negative_zero','pad_max_finite','valid_subnormal'},'wrong C90 rejection');s=p.ROOT/'build-guard/kernel_meta'/p.emit.NAME;o=c.read_generated(s.with_suffix('.o'),2<<20,root=p.ROOT);m=c.read_generated(s.with_suffix('.json'),131072,root=p.ROOT);need(c.digest(o)==OBJ and c.digest(m)==META,'changed guard bytes');sym=c.exact_kernel_metadata(o,json.loads(m),p.emit.NAME,block_dim=p.emit.CORES);need(c.device_kernel_span(o,sym).size==r['build']['text_bytes'],'changed entry span');_,fd=stack.enter_context(c.sealed_kernel_object(o));h=lib.fa910a_register(os.fsencode(fd),sym.encode());need(h,'guard register');return h,sym.encode()

class Access:
    def __init__(self,t,npu,lib,stream):
        self.t,self.npu,self.lib,self.stream=t,npu,lib,stream;self.memcpy=lib.aclrtMemcpy;self.memcpy.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int];self.memcpy.restype=ctypes.c_int
    def fence(self):need(int(self.t.npu.current_stream().npu_stream)==self.stream,'stream changed');raw.f64._drain_torch_and_raw(self.t,self.lib,self.stream)
    def checked(self,x):
        need(x.device==self.t.device('npu:0') and self.npu.get_npu_format(x) in (0,2) and x.is_contiguous() and x.storage_offset()==0 and x.untyped_storage().nbytes()>=x.numel()*x.element_size() and x.data_ptr()>0 and x.data_ptr()%32==0 and x.untyped_storage().data_ptr()==x.data_ptr(),'invalid physical extent')
    def word(self,x,hd,ri,di,w=None):
        self.checked(x);need(tuple(x.shape)==(1,H,N,D) and x.dtype==self.t.float16 and 0<=hd<H and 0<=ri<N and 0<=di<D,'bad index');off=((hd*N+ri)*D+di)*2;z=ctypes.c_uint16(0 if w is None else w);ptr=x.data_ptr()+off
        if w is None:rc=self.memcpy(ctypes.byref(z),2,ctypes.c_void_p(ptr),2,2)
        else:rc=self.memcpy(ctypes.c_void_p(ptr),2,ctypes.byref(z),2,1)
        need(rc==0,'bounded physical word copy failed');return int(z.value)
    def codes(self,out):
        self.checked(out);need(tuple(out.shape)==(H,5,64) and out.dtype==self.t.float32,'wrong guard output');import numpy as np
        y=np.empty((H,5,64),dtype='<f4');need(self.memcpy(ctypes.c_void_p(y.ctypes.data),y.nbytes,ctypes.c_void_p(out.data_ptr()),y.nbytes,2)==0,'physical output read failed');need(np.isfinite(y).all() and (y==np.floor(y)).all() and ((0<=y)&(y<=32767)).all(),'invalid guard output lane');return y.max(axis=(0,2)).astype('int32').tolist()

def witnesses(t,npu,scan,auth,r):
    access=Access(t,npu,scan.lib,scan.stream);banks=[t.empty(H*N*D,dtype=t.float16,device='npu:0').view(1,H,N,D) for _ in range(3)];rows=r['witnesses']={};r['phase']='physical_witnesses'
    for key,spec in [('torch_raw_q_snan',CASES['raw_q_snan']),*CASES.items()]:
        need(auth(),'expired between probes');method='torch_int16_view' if key.startswith('torch_') else 'acl';row=rows[key]={'method':method};coords=list(dict.fromkeys(tuple(s[1:4]) for s in spec)) or [(55,N-1,127)];[x.zero_() for x in banks];access.fence()
        for idx,hd,ri,di,w in spec:
            if method=='acl':access.word(banks[idx],hd,ri,di,w)
            else:banks[idx].view(t.int16)[0,hd,ri,di].fill_(w-65536 if w>=32768 else w)
        access.fence();scaled=(banks[0]*q.SCALE).contiguous();access.fence();tensors=(banks[0],scaled,banks[1],banks[2]);pts=[];exact=True
        for hd,ri,di in coords:
            words=[access.word(x,hd,ri,di) for x in tensors];want=[0]*3
            for idx,bh,bi,bd,w in spec:
                if (bh,bi,bd)==(hd,ri,di):want[idx]=w
            exact&=(want==[words[0],words[2],words[3]]);pts.append(dict(head=hd,row=ri,channel=di,requested_qkv_words=want,actual_words=words,word_classes=[ieee(w)[0] for w in words]))
        access.fence();row['points']=pts;codes=scan.read(banks[0],scaled,banks[1],banks[2]);fast=p.verdict(codes);access.fence();phys=access.codes(scan.out);access.fence();legacy=p.ref_decision(t,scaled,banks[1],banks[2]);
        if legacy[1] is not None and not math.isfinite(legacy[1]):legacy=(False,None)
        row.update(reduced_guard_codes=codes,physical_guard_codes=phys,**review_case(pts,exact,codes,phys,fast,legacy));save('witness-'+key,row);del scaled
    r['witness_verdict']=decision(rows);save('01-witness-verdict',r['witness_verdict']);need(r['witness_verdict']['candidate_witnesses_qualified'],'C93 physical candidate witness gate failed');return r['witness_verdict']

def measure(t,npu,lib,auth,r):
    import numpy as np,conditioning as con
    need(auth(),'expired');prior,finger=p.c86_reference(c.read_generated(old.ROOT/'receipt.json',131072,root=old.ROOT));accepted,obj=old.read_prior();t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});r['phase']='guard_identity'
    with ExitStack() as stack,t.inference_mode(),warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');reg=sealed(stack,lib);scan=p.Scan(t,npu,lib,reg,auth);witnesses(t,npu,scan,auth,r);t.npu.synchronize();t.npu.empty_cache();r['phase']='packing';kw,tags,tok=con.prepare_c31_text(authorize=auth);plan=ref.pf.prepare(t,kw['input_ids'],tags,tok);del kw,tags;ref.check_plan(plan.receipt());_,of=stack.enter_context(c.sealed_kernel_object(obj));hdl=lib.fa910a_register(os.fsencode(of),checks.SYMBOL.encode());need(hdl,'C79 register');dispatch=checks._INT8Dispatch(lib);st=stack.enter_context(ref.c43.ls.open_store(t,npu,dispatch,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False));io=ref._head(st,t,auth);hidden,md,clocks=prev.fixture(t,plan,io);del io;aux=prev.prepare_inputs(t,st,hidden,md);need(checks.residual_words(t,hidden)[0]==checks.PRE and aux[-1]==L,'C86 primary hidden changed');r['memory_admission']=ref.c43.ls._memory(t,lb.workspace_bytes(N,N),ref.RESERVE,ref.LIMIT);op=p.FastWrapped(t,npu,lib,{'C79_corrected':(hdl,checks.SYMBOL)},auth,scan=scan);r['phase']='finite_real_untimed_admission';banks=p.capture_gold(t,st,dispatch,hidden,aux);need(old._sha_banks(banks)==prior['immutable_qkv_sha256'],'C86 primary banks changed');fresh=old.approved.p76.fp.fixed(t,*banks,old.A,L,q.SCALE).cpu().numpy();need(c.digest(fresh)==accepted['reference']['fixed_tree_sha256'],'independent FP32 rows drifted');scaled=(banks[0]*q.SCALE).contiguous();zc=scan.read(banks[0],scaled,*banks[1:]);ok,bound=p.verdict(zc);need(ok and (ok,bound)==p.ref_decision(t,scaled,*banks[1:]) and bound==prior['qualified_block']['warmup']['dot_bound'],'finite bank domain mismatch');r['real_guard_proof']=dict(raw_codes=zc,dot_bound=bound);del scaled;gold=accepted['candidate']['clean'];h2d=st.stats['h2d_bytes'];ng=t.npu
        for fam in ('wrapper','block'):
            group=r[fam+'_aba']={}
            for label in p.LABELS:
                r['phase']=fam+'_'+label;leg=group[label]={'samples':[]};ng.reset_peak_memory_stats(0)
                for j in range(4):
                    idx=len(dispatch.calls);counter=scan.calls;outs=[];parts=[];y=None
                    def call(qv,k,v,n_pad):
                        if fam=='block':need(not parts and tuple(dispatch.calls[idx:])==checks.KERNEL_ORDER[:13],'wrong pre-attention kernels')
                        out,sample=op.call(label,qv,k,v,n_pad);outs.append(out);parts.append(sample);return out
                    if fam=='wrapper':call(*banks,2)
                    else:
                        ng.synchronize();t0=time.perf_counter_ns()
                        with st.layer(0) as layer:y,_,cnt=lb._once(t,layer,hidden,*aux,call,tile=lb.TILE,collect=False,poison=False)
                        ng.synchronize();end=time.perf_counter_ns();need(cnt==dict.fromkeys(lb.OPS,13) and tuple(dispatch.calls[idx:])==checks.KERNEL_ORDER,'incomplete full block');parts[0]['timing']=old.intervals(*parts[0]['timestamps'],outer=(t0,end));parts[0]['confirmed_int8_calls']=52
                    need(len(parts)==len(outs)==1 and parts[0]['dot_bound']==bound and scan.calls-counter==int(label=='fast'),'skipped guard or wrong work');sample=parts[0];sample['proof']=old.compare_output(t,np,op,outs[0],gold,fresh)
                    if y is not None:
                        words=checks.residual_words(t,y);need(words==finger,'full output differs from C86');sample['output_words']=words;del y
                    if j==0:leg['warmup']=sample
                    else:leg['samples'].append(sample)
                leg['summary']=old.summary(leg['samples'],block=fam=='block');leg['peak_reserved']=ng.max_memory_reserved(0);need(auth() and leg['peak_reserved']<=ref.LIMIT and st.stats['h2d_bytes']==h2d and st.stats['fills']==[1]*10+[0]*40,'lease, HBM or refill');save(fam+'-'+label,leg)
            vals=[group[k]['summary']['median_s'] for k in p.LABELS];r[fam+'_result']={'medians_s':vals,'faster_than_both':vals[1]<min(vals[0],vals[2])}
        need(op.calls==24 and len(dispatch.calls)==637,'dispatch mismatch');r.update(completed=True,phase='complete',fa_launches=op.calls,int8_launches=len(dispatch.calls),guard_launches=scan.calls,restored_original_on_finite_fixture=True,disposition='KEEP_PRIVATE_GUARD' if all(r[k+'_result']['faster_than_both'] for k in ('wrapper','block')) else 'NO_MEASURED_FAST_GUARD_GAIN')

def main():
    p0=argparse.ArgumentParser(description=__doc__);p0.add_argument('--diagnostic',action='store_true',required=True);p0.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'intent');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term);start=time.perf_counter();r=dict(run_id=RUN,phase='gate',completed=False,full_clip=False,production_admitted=False,built_new_object=False,c90_receipt=C90,c90_object=OBJ,c90_metadata=META,scope='IEEE half-word domain and one qualified physical block0, no decoder/sampler/CUDA or AV')
    try:
        import round43_cases as cases
        from round43_guard import verified
        need(cases.parent('c93')=='e2e20261210c85' and cases.CASES['c93'][1:3]==(300,420),'wrong registration');auth=verified(ROOT,'c93');need(auth(),'gate');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==ref.OMP,'libgomp');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,plat,tik,l,lib:measure(t,n,lib,auth,r))
    except Exception as e:r.update(completed=False,phase_at_failure=r['phase'],error_type=type(e).__name__,error=str(e)[:500],disposition='FAILED_OR_INCOMPLETE');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_s']=time.perf_counter()-start;save('receipt',r);return int(not r['completed'])
if __name__=='__main__':sys.exit(main())
