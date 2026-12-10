"""C117: measure, not admit, full pointwise drift of C113's C109 fused tail.

Two independent positive forwards from the original synthetic C51 input. Store
five dense residual snapshots and its two FP32 velocity heads on device ONLY.
No prefix, QKV, residual, logits, or bound is reused as a model input. For both
implementations verify the original C100/C113 stations (frozen target-local
chunked hashlib proofs only). Compute differences/reductions on device; transfer
only scalar statistics for aggregation. No model/activation arrays written,
exported, relayed to controller, or used as a clipping/correction/quality gate.
Timing includes audits; not a benchmark. No sampler, decoded frames/audio,
8-worker quality, or authorization for a changed production backend.
"""
from __future__ import annotations
import argparse,ctypes,json,math,os,re,signal,sys,time,traceback,warnings
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
if __package__:from . import c113_full_fused_dit as p
else:import c113_full_fused_dit as p
core,c,ls,ref,q100,prev,need=p.core,p.c,p.ls,p.ref,p.q100,p.prev,p.need
RUN='e2e20261210c117';ROOT=core.folder('c117');LIMIT,MARGIN=900,1040;ADMISSION='c117-admission.json'
PINS={**p.PINS,'c113_receipt':'8f2a71b402c44ab704d74fe1950cf98779b3aeb188dbd2abc54dc903b09c6240','c113_gate':'55ae8f1bc3de275324bad272b9b75a7facce820a60c37957a3a43b3f188abdce'}
FROZEN={**p.FROZEN,'c113_full_fused_dit.py':'d2ebb00c9d13e3f532bcdcc6d1d134aed6236fda7a0657f74cb5d5c7b79682e2'}
SPLIT=512;HIDDEN=5376;SNAPSHOT_BYTES=5*p.N*HIDDEN*4+(11200*96+356*32)*4
COUNT_KEYS=('numerically_different','different_fp32_words','dense_poszero','dense_negzero','fused_poszero','fused_negzero','opposite_zero_signs','nonzero_sign_flips','dense_abs_at_format_max','fused_abs_at_format_max')
SUM_KEYS=('sum_abs_diff','sum_sq_diff','sum_sq_dense','sum_sq_fused','sum_signed_diff')

def review(raw,pin):
    need(type(raw) is bytes and len(raw)<=4096 and core.is_sha(pin) and core.h(raw)==pin,'unbound C117 approval')
    def unique(p):
        d=dict(p);need(len(d)==len(p),'duplicate pin');return d
    d=json.loads(raw,object_pairs_hook=unique);need(d==PINS,'20 exact external pins required');return d

def expected(raw100,raw109,raw113):
    h=p.plan107.accepted100(raw100);site=p.accepted109(raw109,h);z=core.original(raw113,PINS['c113_receipt']);need(z['completed'] is True and z['run_id']==z['parent']==p.RUN and z['registration_comment']=='7588452119' and z['reviewed']==p.PINS and z['phase']=='two_audits_two_matched_single_observations' and z['runtime']['process_math_modes_restored'] is True and z['actual_full_returns']==4 and z['actual_int8_launches']==10400 and z['production_admitted'] is False and z['full_clip'] is False and z['generation_nfe']==0,'C113 did not qualify complete matched walks');w=z['walks'];need(set(w)==set(p.SCHEDULE) and z['observed_pair']==p.check_pair(w),'same-scope parent schedule');core.compare_walks(w['fused_first'],w['fused_repeat']);d=h['walks']['first'];f=w['fused_first'];need(z['packing']==h['packing'] and z['head_clocks']==h['head_clocks'] and z['head_weight_sha256']==h['head_weight_sha256'] and z['model_times']==h['model_times'] and z['weights']==ls.bp.FULL_SHA and z['position_sha256']==ref.PACK_PINS['fp32_position_sha256'],'different model/fixture')
    for lean,a in ((w['dense_lean'],d),(w['fused_lean'],f)):
        need(lean['video']==a['video'] and lean['audio']==a['audio'] and (lean['final_live_sha256'],lean['final_all_sha256'])==(a['layers'][-1]['output_sha256'],a['layers'][-1]['all_rows_sha256']),'parent lean/audit output identity')
    need(all(all(x[k]==y[k] for k in (*p.base.REPLAY,'domain')) for x,y in zip(d['layers'][:45],f['layers'][:45])) and f['layers'][45]['all_o_sha256']==site['all_o_sha256'] and f['layers'][45]['input_sha256']==p.base.STOP,'wrong prefix/boundary');need(all(f['layers'][i]['output_sha256']!=d['layers'][i]['output_sha256'] for i in range(45,50)) and all(d[role]['sha256']!=f[role]['sha256'] for role in ('audio','video')),'unexpected original drift pattern');return h,z

def prereqs(auth):
    import round43_cases as cs
    files=set(cs.files('c113'))|{ADMISSION,'c117_head_deltas.py'};need(auth() and cs.CASES.get('c117',())[:3]==('c117_head_deltas',LIMIT,MARGIN) and cs.parent('c117')==RUN and set(cs.files('c117'))==files,'fresh independent C117 900/1040 case required');issue=cs.comment('c117');need(re.fullmatch('[1-9][0-9]+',issue) and issue not in {cs.comment(k) for k in ('c100','c109','c113')},'different registration required');g=json.loads(c.read_small(ROOT/'execution-gate.json',16384,private=True));src=prev.bind_gate(g,'c117',RUN,issue,FROZEN);need(set(src)==files,'C117 inventory');review(c.read_small(ROOT/ADMISSION,4096,private=True),src[ADMISSION]);root=p.ROOT;read=lambda file,cap:c.read_generated(root/file,cap,root=root);gate=core.original(read('execution-gate.json',16384),PINS['c113_gate']);ss=prev.bind_gate(gate,'c113',p.RUN,'7588452119',FROZEN);need(set(ss)==set(cs.files('c113')) and all(src[n]==v for n,v in ss.items() if n!='round43_cases.py') and datetime.fromisoformat(g['lease']['claimed_at'])>datetime.fromisoformat(gate['lease']['claimed_at']),'stale C113 lease or different sources');need(p.review(read(p.ADMISSION,4096),ss[p.ADMISSION])==p.PINS,'C113 lineage');return expected(c.read_generated(q100.ROOT/'receipt.json',262144,root=q100.ROOT),c.read_generated(p.site.ROOT/'receipt.json',262144,root=p.site.ROOT),read('receipt.json',262144))

def _parts(t,a,b,lo,hi,kind,authorize):
    """FP32 diagnostic on original FP32 values. Each count is exact (<2^24 per tile).
    Fixed-size bounded nonnegative norm sums per tile, then host binary64 fsum
    of those scalars. No subtracting large raw moments to obtain small errors.
    """
    need(a.dtype==b.dtype==t.float32 and a.device==b.device and a.shape==b.shape and a.ndim==2 and a.is_contiguous() and b.is_contiguous() and 0<=lo<hi<=len(a) and 0<a.shape[1]<=HIDDEN and kind in ('expanded_bf16','fp32'),'bad pair extent');nc=a.shape[1];fmt=float.fromhex('0x1.fep+127' if kind=='expanded_bf16' else '0x1.fffffep+127');parts=[]
    for beg in range(lo,hi,SPLIT):
        need(authorize(),'quality deadline');end=min(hi,beg+SPLIT);x=a[beg:end].reshape(-1);y=b[beg:end].reshape(-1);need(x.numel()<1<<24 and bool(x.isfinite().all()) and bool(y.isfinite().all()),'nonfinite model output/unsafe count');xi,yi=x.view(t.int32),y.view(t.int32);delta=y-x;ad=delta.abs();n=x.numel();idx=int(ad.argmax().item());need(0<=idx<n,'max-abs index');masks=(x!=y,xi!=yi,xi==0,xi==(-2147483648),yi==0,yi==(-2147483648),(x==0)&(y==0)&(xi!=yi),(x!=0)&(y!=0)&((xi<0)!=(yi<0)),x.abs()==fmt,y.abs()==fmt);values=[v.float().sum() for v in masks];del masks
        values.extend((ad.sum(),delta.square().sum(),x.square().sum(),y.square().sum(),delta.sum(),ad.amax(),ad[idx],x[idx],y[idx],x.amin(),x.amax(),y.amin(),y.amax()));v=t.stack(values).detach().cpu().tolist();need(all(math.isfinite(s) for s in v) and all(s==int(s) and 0<=s<=n for s in v[:len(COUNT_KEYS)]),'metric overflow/invalid raw counts');n1=len(COUNT_KEYS);sums=v[n1:n1+len(SUM_KEYS)];mx,selected,xx,yy,xlo,xhi,ylo,yhi=v[n1+len(SUM_KEYS):];need(selected==mx,'argmax and max disagree on the raw FP32 deltas');parts.append(dict(rows=(beg,end),n=n,counts=list(map(int,v[:n1])),sums=sums,peak=(mx,beg+idx//nc,idx%nc,xx,yy),extrema=(xlo,xhi,ylo,yhi)))
    return parts

def summary(parts):
    need(parts and all(0<=p['rows'][0]<p['rows'][1] for p in parts) and all(a['rows'][1]==b['rows'][0] for a,b in zip(parts,parts[1:])),'gap/overlap');n=sum(p['n'] for p in parts);counts={k:sum(p['counts'][j] for p in parts) for j,k in enumerate(COUNT_KEYS)};sa,sd,sx,sy,signed=(math.fsum(p['sums'][j] for p in parts) for j in range(5));largest=max(parts,key=lambda p:p['peak'][0]);mx,i,j,x,y=largest['peak'];need(all(math.isfinite(v) and v>=0 for v in (sa,sd,sx,sy,mx)) and counts['different_fp32_words']>=counts['numerically_different'],'invalid pointwise totals')
    return dict(rows=[parts[0]['rows'][0],parts[-1]['rows'][1]],components=n,finite_dense=n,finite_fused=n,finite_pairs=n,**counts,mae=sa/n,rmse=math.sqrt(sd/n),relative_l2_to_dense=math.sqrt(sd/sx) if sx else None,relative_l2_defined=sx>0,dense_rms=math.sqrt(sx/n),fused_rms=math.sqrt(sy/n),signed_mean_fused_minus_dense=signed/n,max_abs=mx,max_abs_index=[i,j],dense_value_at_max=x,fused_value_at_max=y,signed_fused_minus_dense_at_max=y-x,dense_min=min(p['extrema'][0] for p in parts),dense_max=max(p['extrema'][1] for p in parts),fused_min=min(p['extrema'][2] for p in parts),fused_max=max(p['extrema'][3] for p in parts))

def compare(t,a,b,auth,role):
    """Group by actual packed ROW positions (not displayed pixels or decoded PCM)."""
    if role=='video':groups=[(i*350,(i+1)*350) for i in range(32)];shape=(11200,96);kind='fp32';group_name='latent_time_planes_32_by_14_by_25_patches'
    elif role=='audio':groups=[(0,178),(178,356)];shape=(356,32);kind='fp32';group_name='two_packed_audio_position_lanes_of_178'
    elif role=='residual':groups=[(0,p.L),(p.L,p.N)];shape=(p.N,HIDDEN);kind='expanded_bf16';group_name='live_then_padding'
    else:raise ValueError('unknown metric role')
    need(tuple(a.shape)==tuple(b.shape)==shape and a.device==b.device,'wrong diagnostic shape/devices');allparts=[];blocks=[]
    for lo,hi in groups:
        z=_parts(t,a,b,lo,hi,kind,auth);blocks.append(summary(z));allparts.extend(z)
    return dict(group_scheme=group_name,groups=blocks,whole=summary(allparts),saturation_scope='finite representable endpoint counts only; no known application clipping range, no clipping performed')

def price(z):
    d,f=(z['walks'][s]['complete_checked_s'] for s in ('dense_lean','fused_lean'));return dict(dense=1.20*d+35.,fused=1.20*f+95.,setup_and_cleanup=90.)

def forward(t,st,disp,io,op,pck,inputs,md,cl,auth,report,expected,reference,snapshots,*,dense,deadline):
    # No diagnostic snapshot is read by any projection, attention or output head.
    need(auth() and time.monotonic()<deadline,'expired');start=time.monotonic();ng=t.npu;f0=st.stats['fills'][:];h2d=st.stats['h2d_bytes'];k0=len(disp.calls);ng.reset_peak_memory_stats(0);h=io.embed(pck.layout,*inputs);need(core.residual_words(t,h)[0]==core.PRE,'wrong embedded fixture');aux=core.fixture.prepare_inputs(t,st,h,md);r=report['passes']['dense' if dense else 'fused']={'stations':{},'status':'in_progress'};counts=[0,0,0];bh=HIDDEN*p.N*4
    for i in range(50):
        now=len(disp.calls);expectedrow=expected['layers'][i];row={}
        def attention(q,k,v,n_pad):
            need(not row and tuple(disp.calls[now:])==core.KERNEL_ORDER[:13],'lost/extra QKV');s=p.domain(op,q,k,v,n_pad,row);need(row['domain']==expectedrow['domain'],'different fresh per-layer certificate')
            if dense and i>=45:
                bank={};out=q100._dense(t,s,k,v,p.L,auth,bank,qt=q100.QT,kt=q100.KT,mm=q100.wide._mm);counts[2]+=bank['wide_mm_calls'];return out
            out=p.raw_call(op,op.handle if i<45 else op.fused,core.SYMBOL if i<45 else p.site.SYM,s,k,v);counts[int(i>=45)]+=1;return out
        with st.layer(i) as layer:y,_,ops=core.lb._once(t,layer,h,*aux,attention,tile=1024,collect=False,poison=False)
        need(row and ops==dict.fromkeys(core.lb.OPS,13) and tuple(disp.calls[now:])==core.KERNEL_ORDER,'missing real block work');h=y
        # Re-read all 50 stations using immutable original bounded target-local hash.
        # This avoids claiming that colliding intermediate divergences reconverged.
        live,allword=core.residual_words(t,h);need((live,allword)==(expectedrow['output_sha256'],expectedrow['all_rows_sha256']),'current full station differs from its own audited original: '+str(i));r['stations'][str(i)]=dict(live=live,all=allword)
        if i>=45:
            if dense:ls._memory(t,bh,ref.RESERVE,ref.LIMIT);snapshots[i]=h.detach().clone();need(snapshots[i].data_ptr()!=h.data_ptr(),'residual alias')
            else:
                need(auth() and h.device==t.device('npu:0'),'nonprivate comparison');base_residual=snapshots.pop(i);d=compare(t,base_residual,h,auth,'residual');report['residual_deltas'][str(i)]=d;del base_residual;need((d['whole']['different_fp32_words']==0)==(allword==reference['layers'][i]['all_rows_sha256']) and (d['groups'][0]['different_fp32_words']==0)==(live==reference['layers'][i]['output_sha256']),'difference counts contradict authenticated hashes')
        ls._memory(t,0,ref.RESERVE,ref.LIMIT)
    ng.synchronize();v,a=io.finish(pck.layout,h,cl);ng.synchronize();r.update(video=ref.fp32_receipt(t,v),audio=ref.fp32_receipt(t,a));need((r['video'],r['audio'])==(expected['video'],expected['audio']),'head SHA differs from own C100/C113 original');df=[j-k for j,k in zip(st.stats['fills'],f0)];r.update(int8=len(disp.calls)-k0,raw_c79=counts[0],raw_c109=counts[1],dense_mm=counts[2],fills=df,h2d_bytes=st.stats['h2d_bytes']-h2d,peak_reserved=ng.max_memory_reserved(0),peak_allocated=ng.max_memory_allocated(0),checked_profiler_free_wall_s=time.monotonic()-start,status='own_output_reproduced');need((r['int8'],*counts)==(2600,45,0 if dense else 5,5*p.DENSE_MM if dense else 0) and df==[0]*10+[1]*40 and r['h2d_bytes']==p.H2D and r['peak_reserved']<=ref.LIMIT,'dispatch/staging/memory')
    if dense:snapshots['video']=v;snapshots['audio']=a
    else:
        for role,arr in (('video',v),('audio',a)):
            dor=snapshots.pop(role);delta=compare(t,dor,arr,auth,role);report['head_deltas'][role]=delta;need((delta['whole']['different_fp32_words']==0)==(r[role]['sha256']==reference[role]['sha256']),'head difference counts contradict actual hashes')

def measure(t,npu,lib,auth,accepted,r,deadline):
    need(auth() and accepted==prereqs(auth),'changed C117 approvals');h,z=accepted;forecast=price(z);need(time.monotonic()+sum(forecast.values())<deadline,'insufficient complete measurement budget');r.update(forecast_not_latency_s=forecast,passes={},residual_deltas={},head_deltas={},checkpoint_sha256=ls.bp.FULL_SHA,reviewed=PINS,fixture_seed=ref.SEED,snapshot_bytes_cap=SNAPSHOT_BYTES,metric_precision='on-device FP32 subtraction/squared/absolute subtotals over at most 512 rows; scalar float64 fsum; no FP64 accelerator claim',delta_convention='fused minus dense, same flat component')
    import conditioning as con
    ls.bp._runtime_guard(t);t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});q100.wide._runtime(t,auth);need(q100.wide.witness(t,t.device('npu:0'))==h['wide_witness'],'wide precision witness');kw,tags,proof=con.prepare_c31_text(authorize=auth);pck=ref.pf.prepare(t,kw['input_ids'],tags,proof);del kw,tags;need(pck.receipt()==z['packing'] and z['packing']['patch_grid_thw']==[32,14,25] and z['packing']['latent_audio_shape']==[2,32,178],'different source-proven row layout');r['packing']=pck.receipt()
    with ExitStack() as ctx,t.inference_mode(),warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');handles=[]
        for obj,sym in ((core.object_for({'pins':PINS}),core.SYMBOL),(p.fused_object(p.PINS),p.site.SYM)):
            _,fd=ctx.enter_context(c.sealed_kernel_object(obj));hd=lib.fa910a_register(os.fsencode(fd),sym.encode());need(hd and hd not in handles,'object alias');handles.append(hd)
        del obj;disp=core._INT8Dispatch(lib);st=ctx.enter_context(ls.open_store(t,npu,disp,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False));need(st.stats['registrations']==4 and st.stats['marker_count']==200 and st.stats['fills']==[1]*10+[0]*40 and st.stats['full_sha256']==ls.bp.FULL_SHA,'wrong 10+1 store');io=ref._head(st,t,auth);inputs,md,cl=p.make_inputs(t,pck);need(list(md['times'])==z['model_times'] and list(cl)==z['head_clocks'] and md['live']==p.L and core.h(md['position_ids'].cpu().contiguous().numpy())==z['position_sha256'],'C113 clocks/positions');r.update(model_times=md['times'],head_clocks=cl,position_sha256=z['position_sha256'],memory_admission=ls._memory(t,core.lb.workspace_bytes(p.N,p.N)+SNAPSHOT_BYTES+(128<<20),ref.RESERVE,ref.LIMIT));op=core._Primary(t,npu,lib,handles[0],auth,h['walks']['first']['layers'][0]['layer0_full_live_fa_sha256']);op.guard=auth;op.fused=handles[1];snaps={}
        try:
            for i,name in enumerate(('dense','fused')):
                r['phase']=name;need(auth() and time.monotonic()+sum(forecast[n] for n in ('dense','fused')[i:])+25<deadline,'deadline for complete comparison');forward(t,st,disp,io,op,pck,inputs,md,cl,auth,r,h['walks']['first'] if not i else z['walks']['fused_first'],h['walks']['first'],snaps,dense=not i,deadline=deadline);r['actual_full_returns']+=1
            need(not snaps and len(disp.calls)==5200 and st.stats['fills']==[1]*10+[2]*40 and set(r['head_deltas'])=={'video','audio'} and list(r['residual_deltas'])==list(map(str,range(45,50))),'incomplete paired coverage');r.update(staging=st.stats,actual_int8_launches=len(disp.calls),first_divergent_residual=next((i for i in range(50) if r['passes']['dense']['stations'][str(i)]['all']!=r['passes']['fused']['stations'][str(i)]['all']),None));need(r['first_divergent_residual']==45,'unexpected drift boundary')
        finally:snaps.clear()

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--diagnostic',action='store_true',required=True);ap.parse_args();import round43_cases as cs
    from round43_guard import verified
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'marker');c.write_new(ROOT/'attempt.json',prev.encode({'pid':os.getpid(),'run_id':RUN}));signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,parent=cs.parent('c117'),comment=cs.comment('c117'),completed=False,phase='admission',actual_full_returns=0,full_clip=False,production_admitted=False,quality_equivalence=False,cuda_compared=False,generation_nfe=0);start=time.monotonic()
    try:
        auth=verified(ROOT,'c117');accepted=prereqs(auth);so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(core.h(c.read_small(so,4<<20))==ref.OMP,'OMP');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['runtime']={};c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p0,k,l,lib:measure(t,n,lib,auth,accepted,r,start+LIMIT));need(auth() and time.monotonic()<start+LIMIT and r['runtime']['process_math_modes_restored'] is True,'runtime/lease restoration');r.update(completed=True,phase='pointwise_measurement_complete',disposition='MEASURED_DRIFT_ONLY_NO_ADOPTION')
    except Exception as e:r.update(completed=False,error_type=type(e).__name__,error=str(e)[:640],disposition='REJECT_OR_INCOMPLETE');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8192:].encode())
    r['attempt_wall_s']=time.monotonic()-start;b=prev.encode(r);need(len(b)<262144,'oversized C117 receipt');c.write_new(ROOT/'receipt.json',b);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
