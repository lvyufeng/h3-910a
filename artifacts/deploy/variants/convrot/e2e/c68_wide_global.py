"""C68 independent-oracle diagnostic: replace rejected TBE FA, real C51 block0.
One private run, no old attention-output-as-golden requirement. Source only;
no compile, downloaded weights, environment changes or CPU model matmul.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,json,os,signal,sys,time,traceback,warnings
from pathlib import Path
if __package__:from . import wide_global_attention as w,c65_global_fa_oracle as o
else:import wide_global_attention as w,c65_global_fa_oracle as o
b,prev,ref,c,lb=o.b,o.prev,o.ref,o.c,o.lb
RUN='e2e20261210c68';ROOT=Path('/home/h3-convrot-i8-'+RUN)
C65_SHA='8e9533ae3fda3ff7b744613e421ac765027df674434f0e52bc3e9949c297d8c2';KEY='block0_real_projection_fixture'
need=o.need

def save(tag,x):
    raw=(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n').encode();need(len(raw)<=131072,'oversize receipt');c.write_new(ROOT/(tag+'.json'),raw)

def prior(raw):
    need(c.digest(raw)==C65_SHA,'wrong C65 receipt');r=json.loads(raw);need(r['completed'] is True and r['disposition']=='REJECT_FOR_PROMOTION' and not r['oracle_passed'] and r['anchors']==[list(a) for a in o.ANCHORS] and r['valid_keys']==w.L and r['cases'][KEY]['failed_reference_cases'] and r['retained_FA']==prev.FA_PINS,'wrong C65 reject scope');return r

def sample(t,y):return o.transfer(t,t.stack([y[0,h,i] for h,i in o.ANCHORS]),True)

def compare(np,got,want,label):
    z=o.metrics(np,got,want,'real' if label==KEY else 'synthetic');z['raw_sha256']=hashlib.sha256(got).hexdigest();return z

def independent(t,np,q,k,v,case,old,row):
    refarr=o.transfer(t,o.reference_rows(t,q,k,v),False);hs=hashlib.sha256(refarr).hexdigest();row.update(reference_sha256=hs,c65_reference_sha256=old['cases'][case]['reference_sha256'],reference_rows=len(o.ANCHORS),compared_valid_keys=w.L)
    need(hs==row['c65_reference_sha256'],'C65 full-key independent reference drift')
    if case!=KEY:
        closed=o.analytic(np,case);err=np.abs(closed-refarr);need(bool(np.isfinite(err).all() and (err<=.0005+.0005*np.abs(closed)).all()),'analytic/independent reference disagreement');return closed
    return refarr

def sampled_gate(t,np,auth,row,case,q,k,v,want):
    # Sample queries only, but for each Q compute every live key/value. The real
    # run below materializes *all* Q rows twice. Labels cannot be interchanged.
    saved=(k[:,:,w.L:].clone(),v[:,:,w.L:].clone());words=[]
    try:
        for leg in ('clean','poison'):
            if leg=='poison':k[:,:,w.L:].fill_(64.);v[:,:,w.L:].fill_(127.)
            rr=row[leg]={};z=w.attention(t,q,k,v,n_pad=2,authorize=auth,report=rr,anchors=o.ANCHORS);a=o.transfer(t,z,True);rr['oracle']=compare(np,a,want,case);words.append(a.view('<u2').copy());need(rr['oracle']['passed'],'candidate failed '+case+'/'+leg)
    finally:k[:,:,w.L:].copy_(saved[0]);v[:,:,w.L:].copy_(saved[1]);t.npu.synchronize()
    row['poison_unequal_words']=int(np.count_nonzero(words[1]!=words[0]));need(not row['poison_unequal_words'],'masked keys affected sampled attention');return words[0]

def all_words(y):
    """Full FP16 bit-order fingerprint after clock stops. No raw data exported."""
    h=hashlib.sha256()
    for i in range(w.H):h.update(y[0,i].detach().cpu().contiguous().numpy())
    return h.hexdigest()

def measure(t,npu,lib,auth,r):
    import numpy as np
    import conditioning as con
    need(auth(),'expired');t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});w._runtime(t,auth);ng=t.npu;old=prior(c.read_generated(o.ROOT/'receipt.json',131072,root=o.ROOT));g,oldwords,his=b.golds(c.read_generated(prev.ROOT/'receipt.json',131072,root=prev.ROOT),c.read_generated(ref.ROOT/'03-full-block0.json',131072,root=ref.ROOT));r['c65_rejected_sha256']=C65_SHA;r['historical_input_word_pin']=g['input'];r['upstream_thresholds']=o.TOL;r['real_row_rrmse_limit']=o.RRMSE;r['coefficient_gates']={'fraction':w.COEFF_L1_REL,'component_abs':w.PV_COEFF_ABS,'scales':[w.S1,w.S2]}
    with warnings.catch_warnings(),t.inference_mode():
        warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*');r['phase']='cube_witnesses';r['wide_cube']=w.witness(t,t.device('npu:0'));r['memory_admission_synthetic']=ref.c43.ls._memory(t,lb.workspace_bytes(w.N,w.N),ref.RESERVE,ref.LIMIT)
        for case in ('uniform','two_pop','last_valid'):
            r['phase']='synthetic_'+case;rr=r.setdefault('synthetic',{})[case]={};q,k,v=o.make(t,case);want=independent(t,np,q,k,v,case,old,rr);sampled_gate(t,np,auth,rr,case,q,k,v,want);save('gate-'+case,rr);del q,k,v
        ng.synchronize();ng.empty_cache();r['phase']='real_block0_load';kw,tags,token=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,token);del kw,tags;r['packing']=p.receipt();ref.check_plan(r['packing'])
        with ref.c43.ls.open_store(t,npu,lib,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False) as st:
            io=ref._head(st,t,auth);x,md,clocks=prev.fixture(t,p,io);del io;co,si,tv,seg,live=prev.prepare_inputs(t,st,x,md);need(live==w.L and list(clocks)==his['head_role_times'] and list(md['times'])==his['model_times'],'real C51 clocks');r['fixture_seed']=ref.SEED;r['model_times']=md['times'];r['head_role_times']=clocks
            need(lb._proof(t,x,w.L)==g['input'],'real input is not the C65/C51 stream');r['memory_admission_real']=ref.c43.ls._memory(t,lb.workspace_bytes(w.N,w.N),ref.RESERVE,ref.LIMIT);r['real']={};r['real_passes']={};fills=st.stats['fills'][:];h2d=st.stats['h2d_bytes'];rawfull=None;blockwords=None;want=None
            for phase in ('first','warm'):
                r['phase']='real_'+phase;leg=r['real_passes'][phase]={};captured=[];ng.reset_peak_memory_stats(0)
                def att(q,k,v,n_pad):
                    nonlocal want
                    need(n_pad==2 and not captured,'unexpected FA layout');
                    if phase=='first':
                        want=independent(t,np,q,k,v,KEY,old,r['real']);sampled_gate(t,np,auth,r['real'],KEY,q,k,v,want);save('real-sampled-before-full',r['real'])
                    # Full first vs full warm: poison masked K/V on second pass,
                    # so exact repeat also checks full-query exclusion on real data.
                    if phase=='warm':k[:,:,w.L:].fill_(64.);v[:,:,w.L:].fill_(127.)
                    ng.synchronize();beg=time.perf_counter();z=w.attention(t,q,k,v,n_pad=2,authorize=auth,report=leg.setdefault('attention',{}));ng.synchronize();leg['full_attention_s']=time.perf_counter()-beg;captured.append(z);return z
                ng.synchronize();start=time.perf_counter()
                with st.layer(0) as layer:y,stations,calls=lb._once(t,layer,x,co,si,tv,seg,w.L,att,tile=lb.TILE,collect=(phase=='first'),poison=False)
                ng.synchronize();leg['block_wall_s']=time.perf_counter()-start;leg['timing_scope']='includes upstream stations and independent oracles' if phase=='first' else 'synchronized real candidate block, includes 2-row poison and numerical runtime guards; excludes post-call hashes and sampled readbacks'
                need(calls==dict.fromkeys(lb.OPS,13) and len(captured)==1,'lost real projections or FA');z=captured.pop();leg['oracle']=compare(np,sample(t,z),want,KEY);need(leg['oracle']['passed'],'real full candidate fails independent oracle');fullsha=all_words(z);del z;leg['all_fp16_attention_sha256']=fullsha
                out={'live_sha256':lb._proof(t,y,w.L),'all_sha256':lb._proof(t,y,w.N)};leg['block_words']=out;del y;leg['peak_allocated']=ng.max_memory_allocated(0);leg['peak_reserved']=ng.max_memory_reserved(0);need(leg['peak_reserved']<=ref.LIMIT,'HBM cap');need(st.stats['fills']==fills and st.stats['h2d_bytes']==h2d and auth(),'refill or lease drift')
                if phase=='first':
                    need(stations['input']==g['input'] and stations['block_output']==out['live_sha256'],'input or new output station mismatch');rawfull=fullsha;blockwords=out;leg['new_stations']=stations;leg['prior_broken_block_hash_equal_informational_only']=out==oldwords
                else:need(fullsha==rawfull and out==blockwords,'full original-row output drift under repeat/poison');leg['repeat_and_poison_all_original_query_words_match']=True
                save('real-'+phase,leg)
            r['staging']=st.stats
    r.update(completed=True,phase='sampled_oracles_and_full_repeat_passed',passed_C65_anchors=True,scope='C51 synthetic upstream values/real saved block0, full M12992 output, independent 12 full-key-row numerical oracle; not all-query independent accuracy, full 50 layers or AV film.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--diagnostic',required=True,action='store_true');p.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'intent');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term)
    r={'run_id':RUN,'phase':'gate','completed':False,'built_kernels':False,'full_clip':False,'cuda_accepted':False};start=time.perf_counter()
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c68');need(auth(),'expired');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==ref.OMP,'OMP identity');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,r))
    except Exception as e:r.update(error_type=type(e).__name__,error=str(e)[:600]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_s']=time.perf_counter()-start;save('receipt',r);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
