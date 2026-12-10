"""C82: qualify a *short synthetic* 50-block stack on one physical 910A.

Not C43's TBE attention, not a CUDA/full-length oracle. Evaluate all queries
using wide-cube QK and two signed wide-cube PV limbs, explicitly sliced live
logits and fixed FP32 denominator. A separate non-GEMM FP32 oracle checks 12
complete query rows against ALL 1001 keys in every layer and walk. First walk
also poisons all 23 masked K/V rows; second is a separate clean repeat. Only
fingerprints/scalars are retained. Read a reviewed original receipt via for_c80.
"""
from __future__ import annotations
import argparse,hashlib,json,math,os,re,signal,sys,time,traceback,warnings
from pathlib import Path
if __package__:
    from . import chain_c43 as chain, long_block as lb, wide_global_attention as wide
else:
    import chain_c43 as chain, long_block as lb, wide_global_attention as wide
c,ls=chain.common,chain.ls
RUN='e2e20261210c82'; ROOT=Path('/home/h3-convrot-i8-'+RUN)
SCHEMA='h3/short-stack-c82/v1'; BACKEND='short-wide-tree-1001-v1'; N,L,H,D=1024,1001,56,128
ANCHORS=((0,0),(1,104),(7,105),(15,160),(21,161),(31,216),(40,217),(47,440),(54,441),(55,1000),(0,1001),(55,1023))
TOL=(.002,.005,.02); H2D=40*ls.DEVICE_SLOT_BYTES; CAP=14<<30; RESERVE=4<<30
C39='7069fd11211a0fe23db1b014ab181a90faa3220ab6076660d118df107ce38105'
INPUT='747f7d55eb3159f124ae822ad04ecba636e33407d64463dcba7429820771f570'
POS='3e42fffc32ee7892345424fb3e16b65e4efcbf94464dd5f15e8f4d76cab334b6'
TIMES=(.563,.837486054295277,.999)
SOURCES={'long_block':'a914ea4aa7c5b13cbd290e3ba5b59c4904ca1abb30b891dcfd754711294c5c40',
 'chain_c43':'a6e97c10dfaa5dc7b6161d86068792d05e67e3c6a81ae0fb9143fb9527d7b3db',
 'real_block_c39':'e13fa2cf51a1560a72d2e786a6cf3f899c52d0546341200c3769c84a8ed84728',
 'wide_global_attention':'dd3b1740fc05f1e2de8feeed871d4f0ce81a94dc78375e5d4e4af86393db0ed6',
 'layer_staging':'f116408b8243e431d517cf2382478aa27236c79635997c383df27d5a08b9b403',
 'block_projections':'1a66cd8ed8a02749af2c68623efd40c2b6b8f74b1020f4a058982742040e4915',
 'activation_lane':'988e8edcc472b87093653be626589f55effb2f15cce86a0c1df3e74df4aa6771',
 'activation910a':'b4047589344e5dbcc31c45381f22f24894dc8b144e4a2c20e0365f5291772802',
 'static_weight_pack':'80a999b1c754ec3dc9e97e8efa4da1a9ddca123c10a7ce40f2c0ed335930bb19',
 'real_qkv':'8a542aa4920feedcb08fc299bc936fbad37abaf7e0027c40ef72f87ce1540f44',
 'real_qkv_inputs':'c501295f334093f035d020064227bb03a511be392561311871033889a1f8cbb6',
 'qkv_i8_slab':'794d9eaa328e525f342c835777245903dc2f365128e0a2d029cebc6b848c1a4a',
 'run_i8_micro':'70d2f58bca556e66498924a902dd9a8f6e857c84d8cd763f055e7b68a25b6348'}
WORDS=H*N*D; OPS=tuple(lb.OPS); SCAN=2<<20

def need(ok,reason):
    if not ok:raise ValueError(reason)

def sha(raw):return hashlib.sha256(raw).hexdigest()

def is_sha(x):return type(x) is str and bool(re.fullmatch('[0-9a-f]{64}',x))

def tree(t,z,dim):
    need(z.dtype==t.float32 and z.shape[dim]>0,'invalid tree');z=z.movedim(dim,-1).contiguous();n=z.shape[-1];pad=(1<<(n-1).bit_length())-n
    if pad:z=t.nn.functional.pad(z,(0,pad))
    while z.shape[-1]>1:
        v=z.reshape(*z.shape[:-1],-1,2);z=v[...,0]+v[...,1]
    return z[...,0]

def evaluate(t,q,k,v,*,live,authorize,mm):
    """One full score plane per head, never [56,N,N]. CPU only in unit tests.

    QK input K is aligned to 16 *by appending zero KEYS*, never by putting
    made-up scores in softmax: immediately crop to the exact live logits.
    Likewise append zero coefficients & values only after exp/denom for PV.
    """
    shape=q.shape;need(k.shape==v.shape==shape and q.ndim==4 and shape[0]==1 and shape[3]==D and 0<live<=shape[2] and shape[2]%16==0 and q.dtype==k.dtype==v.dtype==t.float16 and q.device==k.device==v.device,'wide QKV contract');out=t.empty_like(q);stats=[];ops=0
    for h in range(shape[1]):
        need(authorize() is True,'deadline in short attention'); pad=(-live)%16
        kk=k[0,h,:live].contiguous(); vv=v[0,h,:live].contiguous(); vmax=vv.float().abs().amax()
        if pad: kk=t.nn.functional.pad(kk,(0,0,0,pad));vv=t.nn.functional.pad(vv,(0,0,0,pad))
        score=mm(t,(q[0,h]*D**-.5).contiguous(),kk.T)[:,:live].contiguous();e=(score-score.amax(1,keepdim=True)).exp();del score
        hi,lo,err=wide.limbs(t,e);den=tree(t,e,1)[:,None];ratio=1.001*tree(t,err.abs(),1)[:,None]/den
        if pad: hi=t.nn.functional.pad(hi,(0,pad));lo=t.nn.functional.pad(lo,(0,pad))
        y=(mm(t,hi.contiguous(),vv)*(1./wide.S1)+mm(t,lo.contiguous(),vv)*(1./wide.S2))/den;z=y.half();out[0,h].copy_(z)
        stats.append(t.stack((ratio.amax(),(ratio*vmax).amax(),den.amin(),den.amax(),z.float().abs().amax())));ops+=3
    s=t.stack(stats);bounds=t.stack((s[:,0].amax(),s[:,1].amax(),s[:,2].amin(),s[:,3].amax(),s[:,4].amax())).detach().cpu().tolist();check_bounds(bounds,live)
    return out,dict(wide_mm_calls=ops,queried_rows=shape[1]*shape[2],valid_keys=live,bounds=bounds)

def check_bounds(b,live):
    need(len(b)==5 and all(type(x) in (int,float) and math.isfinite(x) for x in b) and 0<=b[0]<=wide.COEFF_L1_REL and 0<=b[1]<=wide.PV_COEFF_ABS and 1-1e-6<=b[2]<=b[3]<=live*(1+1e-6) and 0<=b[4]<=65504.,'full-row bound or finite guard')

def oracle(t,q,k,v,anchors,live):
    # Independently compute FP32 scores, denominator and weighted sum, without
    # matrix multiply, FP16 limbs or any candidate return value. Pair-tree and
    # stock reductions are cross-checked to detect numerical-reference drift.
    tree_rows=[]; stock=[]
    for h,i in anchors:
        x=(q[0,h,i]*D**-.5).float(); values=v[0,h,:live].float();prod=k[0,h,:live].float()*x
        for fixed,rows in ((True,tree_rows),(False,stock)):
            reduce=(lambda x,d:tree(t,x,d)) if fixed else (lambda x,d:x.sum(d,dtype=t.float32))
            s=reduce(prod,1);w=(s-s.max()).exp();w=w/reduce(w,0);rows.append(reduce(values*w[:,None],0))
    a=t.stack(tree_rows).detach().cpu().contiguous().numpy();b=t.stack(stock).detach().cpu().contiguous().numpy()
    import numpy as np
    need(np.isfinite(a).all() and np.isfinite(b).all() and (np.abs(a-b)<=1e-5+2e-5*np.abs(b)).all(),'tree and independent stock FP32 row reference differ');return a,b

def errors(actual,gold):
    import numpy as np
    a=np.asarray(actual,dtype=np.float64);b=np.asarray(gold,dtype=np.float64);need(a.shape==b.shape and a.ndim==2 and np.isfinite(a).all() and np.isfinite(b).all(),'nonfinite/shape error in reference rows');d=np.abs(a-b);v=int(np.count_nonzero(d>TOL[0]+TOL[1]*np.abs(b)));rms=np.sqrt(np.mean(b*b,axis=1));non=rms>.01;rr=float((np.sqrt(np.mean(d*d,axis=1))[non]/rms[non]).max()) if np.any(non) else 0.
    return dict(violations=v,max_abs=float(d.max()),max_row_rrmse=rr,components=a.size,passed=v==0 and rr<=TOL[2])

def _all_words(x):
    h=hashlib.sha256()
    for plane in x[0]: h.update(plane.detach().cpu().contiguous().numpy())
    return h.hexdigest()

def source_pins():return dict(SOURCES,c82_small_stack=sha(Path(__file__).read_bytes()))

def kernels():return {k:dict(symbol=s.stem+'__kernel0',object=s.obj_sha,metadata=s.meta_sha) for k,s in ls.bp.SPECS.items()}

class _CountBridge:
    """Count actual successful INT8 launches, not mathematical estimates."""
    def __init__(self,lib):self.lib=lib;self.symbols={s.stem.encode()+b'__kernel0':k for k,s in ls.bp.SPECS.items()};self.calls=[]
    def __getattr__(self,name):return getattr(self.lib,name)
    def fa910a_launch(self,h,symbol,*args):
        need(symbol in self.symbols,'extra or unrecognized raw kernel launch');rc=self.lib.fa910a_launch(h,symbol,*args)
        if rc==0:self.calls.append(self.symbols[symbol])
        return rc

def _setup(t,store):
    x,md=chain.c39_fixture(t);pos=md['position_ids'];need(x.shape==(N,5376) and x.device==t.device('npu:0') and x.dtype==t.float32 and md['live']==L and tuple(md['segments'])==chain.c39.SEG and tuple(md['times'])==TIMES and sha(pos.detach().cpu().contiguous().numpy())==POS and lb._proof(t,x,L)==INPUT,'C39 input fixture or station changed')
    table=store.global_aux('adaln_t_table');inv=store.global_aux('rope.inv_freq');ang=(pos[:,:,None]*inv).reshape(N,48);bf=chain.lane._bf16_rne;co=bf(t,ang.cos().contiguous(),False)[:,None,:];si=bf(t,ang.sin().contiguous(),False)[:,None,:];rows=[]
    for tm in md['times']:
        phase=t.tensor(tm,device=x.device,dtype=t.float32)*1024.;i=min(math.floor(tm*1024),1023);rows.append(t.lerp(table[i],table[i+1],phase-i))
    return x,co,si,t.stack(rows),md['segments']

def _attention_gate(t,q,k,v,auth,first,row):
    need(q.device==t.device('npu:0') and all(tuple(a.shape)==(1,H,N,D) and a.is_contiguous() for a in (q,k,v)),'short geometry')
    gold,stock=oracle(t,q,k,v,ANCHORS,L);row.update(tree_sha256=sha(gold),stock_sha256=sha(stock));z,maths=evaluate(t,q,k,v,live=L,authorize=auth,mm=wide._mm);sample=t.stack([z[0,h,i] for h,i in ANCHORS]).detach().cpu().contiguous().numpy();a,b=errors(sample,gold),errors(sample,stock);row.update(maths=maths,vs_tree=a,vs_stock=b,attention_sha256=_all_words(z));need(a['passed'] and b['passed'],'sampled all-key independent oracle rejected')
    if first:
        pk=k.clone();pv=v.clone();pk[:,:,L:].fill_(64.);pv[:,:,L:].fill_(127.);need(t.equal(pk[:,:,:L],k[:,:,:L]) and t.equal(pv[:,:,:L],v[:,:,:L]) and bool((pk[:,:,L:]==64.).all()) and bool((pv[:,:,L:]==127.).all()),'bad poison fixture');poison,m=evaluate(t,q,pk,pv,live=L,authorize=auth,mm=wide._mm);wrong=int((poison.view(t.int16)!=z.view(t.int16)).sum());row.update(poison_maths=m,poison_difference_words=wrong,poison_sha256=_all_words(poison));need(not wrong and row['poison_sha256']==row['attention_sha256'],'padding changed raw attention words')
    return z,row

def measure(t,npu,lib,auth,r):
    need(auth() is True,'expired');wide._runtime(t,auth);ng=t.npu;ng.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});ng.reset_peak_memory_stats(0)
    _lib=_CountBridge(lib);r.update(schema=SCHEMA,backend=BACKEND,limits={'reserve_bytes':RESERVE,'process_cap_bytes':CAP,'seconds':900},source_pins=source_pins(),kernels=kernels(),prior_input_receipt=C39,fixture_input_sha256=INPUT,position_sha256=POS,times=TIMES,segments=chain.c39.SEG,anchors=ANCHORS,tolerances=TOL,geometry=[N,L,H,D],weights_sha256=ls.bp.FULL_SHA,header_sha256=ls.bp.pins.HEADER_SHA,seed=3912026,full_clip=False,production_admitted=False,walks={})
    raw=c.read_generated(chain.c39.ROOT/'receipt.json',131072,root=chain.c39.ROOT);need(sha(raw)==C39,'wrong C39 original');old=json.loads(raw);need(old['completed'] is True and old['stations']['input']==INPUT and old['curve_times']==list(TIMES),'wrong C39 input');del raw,old
    need(all(sha(c.read_small(ROOT/(n+'.py'),131072,private=True))==h for n,h in SOURCES.items()),'math dependency source hash mismatch');r['witnesses']=wide.witness(t,t.device('npu:0'))
    with ls.open_store(t,npu,_lib,authorize=auth,workspace_reserve_bytes=RESERVE,process_limit_bytes=CAP,verify_upload=False) as st:
        inputs=_setup(t,st);x0,co,si,tv,seg=inputs;initial_all=lb._proof(t,x0,N);r['fixture_all_sha256']=initial_all;first_final=None
        for tag in ('clean_and_poison','clean_repeat'):
            first=tag=='clean_and_poison';x=x0;prev=INPUT;prev_all=initial_all;start=time.perf_counter();leg=r['walks'][tag]={'layers':[]};fills=st.stats['fills'][:];h2d=st.stats['h2d_bytes'];begin=len(_lib.calls)
            for i in range(50):
                r['phase']=f'{tag}/block{i}';need(auth(),'expired between layers');ls._memory(t,lb.workspace_bytes(N,N),RESERVE,CAP);record=[];calls_before=len(_lib.calls)
                def primary(q,k,v,n_pad):
                    need(not record and n_pad==N-L,'wrong callback count or tail');r['pending_oracle']={};z,stats=_attention_gate(t,q,k,v,auth,first,r['pending_oracle']);record.append(stats);del r['pending_oracle'];return z
                with st.layer(i) as layer: y,_,counts=lb._once(t,layer,x,co,si,tv,seg,L,primary,tile=N,collect=False,poison=False)
                ng.synchronize();seen=_lib.calls[calls_before:];need(tuple(seen)==OPS and counts==dict.fromkeys(OPS,1) and len(record)==1,'lost or extra real projection/attention');live=lb._proof(t,y,L);allwords=lb._proof(t,y,N);need(live!=prev,'unchanged residual');row=dict(i=i,in_live=prev,in_all=prev_all,out_live=live,out_all=allwords,launch_order=seen,**record[0]);leg['layers'].append(row)
                if not first:
                    other=r['walks']['clean_and_poison']['layers'][i];need(all(row[key]==other[key] for key in ('in_live','in_all','out_live','out_all','attention_sha256','tree_sha256')),'clean/clean non-deterministic complete-word or oracle station')
                x=y;prev,prev_all=live,allwords
            ng.synchronize();leg.update(final_live=prev,final_all=prev_all,device_launches=len(_lib.calls)-begin,transient_fills=[a-b for a,b in zip(st.stats['fills'],fills)],h2d_bytes=st.stats['h2d_bytes']-h2d,peak_reserved_bytes=ng.max_memory_reserved(0),wall_with_checks_s=time.perf_counter()-start);need(leg['h2d_bytes']==H2D and leg['transient_fills']==[0]*10+[1]*40 and leg['peak_reserved_bytes']<=CAP,'staging/budget mismatch')
            if first:first_final=chain.lane.word_store(t,x.contiguous()).clone()
            else:r['final_bf16_different_words']=int((first_final!=chain.lane.word_store(t,x.contiguous())).sum());need(r['final_bf16_different_words']==0,'full BF16 output differs')
        need(auth() and st.stats['full_sha256']==ls.bp.FULL_SHA and st.stats['registrations']==4 and st.stats['marker_count']==200 and len(_lib.calls)==400,'incomplete actual execution');r.update(registrations=4,marker_count=200,actual_int8_launches=len(_lib.calls),final_live_sha256=prev,final_all_sha256=prev_all)
    r.update(completed=True,phase='two_qualified_walks',disposition='QUALIFIED_C39_SHORT_ONLY')


def _bounded(raw):
    need(type(raw) is bytes and 0<len(raw)<262144,'invalid bounded original receipt');return json.loads(raw)

def for_c80(raw_bytes,expected_sha256):
    """Read reviewed target receipt; SHA must be an EXTERNAL pin (never computed as approval)."""
    need(type(raw_bytes) is bytes and 0<len(raw_bytes)<262144 and is_sha(expected_sha256) and sha(raw_bytes)==expected_sha256,'original C82 receipt digest');r=_bounded(raw_bytes)
    need((r['device_scope'],r['torch'],r['torch_npu'],r['actual_compile_full_soc'],r['actual_compile_arch'])==('Ascend910A/physical0','2.10.0+cpu','2.10.0.post7','Ascend910A','dav-c100') and r['amp_enabled'] is False and r['process_math_modes_restored'] is True and type(r['attempt_s']) in (int,float) and 0<r['attempt_s']<=900,'incomplete checked runtime')
    need(r['run_id']==RUN and r['schema']==SCHEMA and r['backend']==BACKEND and r['completed'] is True and r['phase']=='two_qualified_walks' and r['disposition']=='QUALIFIED_C39_SHORT_ONLY' and r['full_clip'] is False and r['production_admitted'] is False,'not a qualified C82 short-run receipt')
    need(r['source_pins']==source_pins() and r['kernels']==kernels() and (r['prior_input_receipt'],r['fixture_input_sha256'],r['position_sha256'],r['weights_sha256'],r['header_sha256'])==(C39,INPUT,POS,ls.bp.FULL_SHA,ls.bp.pins.HEADER_SHA),'source/weight/fixture drift')
    need(r['seed']==3912026 and r['times']==list(TIMES) and r['segments']==list(map(list,chain.c39.SEG)) and r['geometry']==[N,L,H,D] and r['anchors']==list(map(list,ANCHORS)) and r['tolerances']==list(TOL),'fixture or numerical thresholds differ')
    need(r['limits']=={'reserve_bytes':RESERVE,'process_cap_bytes':CAP,'seconds':900} and r['registrations']==4 and r['marker_count']==200 and r['actual_int8_launches']==400 and type(r['final_bf16_different_words']) is int and r['final_bf16_different_words']==0 and is_sha(r['fixture_all_sha256']),'resource or execution scope mismatch')
    need(r['witnesses']=={'range':128000.,'mantissa':1.+2**-12,'cancellation':1.,'negative_tiny':-(2.**-16)},'wide cube witnesses missing');need(set(r['walks'])=={'clean_and_poison','clean_repeat'},'walks')
    firstrows=r['walks']['clean_and_poison']['layers']
    for tag,leg in r['walks'].items():
        p,pa=INPUT,r['fixture_all_sha256'];first=tag=='clean_and_poison';need(len(leg['layers'])==50 and leg['h2d_bytes']==H2D and leg['device_launches']==200 and leg['transient_fills']==[0]*10+[1]*40 and 0<leg['peak_reserved_bytes']<=CAP and 0<leg['wall_with_checks_s']<=900,'invalid leg coverage or bounds')
        for i,row in enumerate(leg['layers']):
            need(row['i']==i and row['in_live']==p and row['in_all']==pa and row['launch_order']==list(OPS) and row['out_live']!=p and all(is_sha(row[k]) for k in ('out_live','out_all','tree_sha256','stock_sha256','attention_sha256')),'layer chain/dispatch/digest');p,pa=row['out_live'],row['out_all']
            for name in ('vs_tree','vs_stock'):
                m=row[name];need(m['passed'] is True and type(m['violations']) is int and m['violations']==0 and m['components']==D*len(ANCHORS) and 0<=m['max_row_rrmse']<=TOL[2] and math.isfinite(m['max_abs']) and m['max_abs']>=0,'independent accuracy gate')
            for key in (('maths','poison_maths') if first else ('maths',)):
                m=row[key];need(m['valid_keys']==L and m['wide_mm_calls']==3*H and m['queried_rows']==N*H,'incomplete wide attention');check_bounds(m['bounds'],L)
            if first:need(type(row['poison_difference_words']) is int and row['poison_difference_words']==0 and row['poison_sha256']==row['attention_sha256'],'missing full poison gate')
            else:need(all(row[k]==firstrows[i][k] for k in ('in_all','in_live','out_live','out_all','tree_sha256','attention_sha256')),'failed clean repeat')
        need((leg['final_live'],leg['final_all'])==(p,pa)==(r['final_live_sha256'],r['final_all_sha256']),'final digest')
    return dict(run_id=RUN,receipt_sha256=expected_sha256,fixture_input_sha256=INPUT,final_live_sha256=r['final_live_sha256'],final_all_sha256=r['final_all_sha256'],layer_live_sha256=[z['out_live'] for z in firstrows],backend=BACKEND,sources=r['source_pins'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--diagnostic',action='store_true',required=True);p.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'C82 marker');c.write_new(ROOT/'attempt.json',json.dumps({'pid':os.getpid(),'run_id':RUN}).encode());signal.signal(signal.SIGTERM,c.stop_on_term);r={'run_id':RUN,'completed':False,'phase':'admission','full_clip':False,'production_admitted':False};st=time.perf_counter()
    try:
        import round43_cases as cases
        from round43_guard import verified
        need(cases.CASES['c82'][1:3]==(900,1040),'C82 timeout or lease margin');auth=verified(ROOT,'c82');need(auth(),'lease not admitted');
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*cpu.*');c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,r))
    except Exception as e:
        r.update(completed=False,error_type=type(e).__name__,error=str(e)[:512],disposition='REJECT_OR_INCOMPLETE');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8192:].encode())
    r['attempt_s']=time.perf_counter()-st;raw=(json.dumps(r,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode();need(len(raw)<262144,'oversized C82 receipt');c.write_new(ROOT/'receipt.json',raw);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
