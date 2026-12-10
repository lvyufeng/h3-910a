"""C85: validate the unchanged C82 device candidate against a third, enclosed
reference. Only 12 sampled rows (all 1001 live K/V) are read on the target host.
The host does elementary binary64 array arithmetic, no GEMM or model output;
results are never fed to the model, persisted, or relayed. Independent interval
arithmetic encloses the *real-valued* attention of the device FP16-scaled query
and the exact FP16 K/V inputs. Original tree and stock NPU FP32 references and
all candidate acceptance tolerances are retained. A legacy reference split is
reported explicitly and cannot excuse a failed model tolerance, uncertified
interval, or unaccounted reference error. See row_audit for the error budget.
"""
from __future__ import annotations
import argparse,hashlib,json,math,os,signal,sys,time,traceback,warnings
from pathlib import Path
if __package__: from . import c82_small_stack as old
else: import c82_small_stack as old
c,ls,lb,wide,chain,need,sha=old.c,old.ls,old.lb,old.wide,old.chain,old.need,old.sha
N,L,H,D=old.N,old.L,old.H,old.D
RUN='e2e20261210c85';ROOT=Path('/home/h3-convrot-i8-'+RUN);SCHEMA='h3/short-stack-c85/v1';DISP='QUALIFIED_C85_SHORT_ONLY'
PRIOR='5ce4aecb6ab9edabefb53d5f7c5b6d028ce5d6695f0e5b234060a95af3fa7c6b';SOURCE82='d9b9e06976495ca444e56ea92406f509d8951f0111a305eeea8fb408be66f34f'
U=2.**-53;U32=2.**-24; LEGACY_SHARE=.10; CERT_SHARE=1e-4

def prior(raw):
    need(sha(raw)==PRIOR,'wrong C82 original');r=json.loads(raw);rows=r['walks']['clean_and_poison']['layers'];need(r['run_id']==old.RUN and r['completed'] is False and r['phase']=='clean_and_poison/block32' and r['error']=='tree and independent stock FP32 row reference differ' and len(rows)==32 and set(r['walks'])=={'clean_and_poison'} and r['source_pins']==old.source_pins(),'not C82 32-layer failure');return rows

def dr(a):
    import numpy as np
    return np.nextafter(a,-np.inf)
def ur(a):
    import numpy as np
    return np.nextafter(a,np.inf)

def upsum(x,axis=0):
    # Bound sum of nonnegative binary64 entries under ANY sum order.
    import numpy as np
    n=x.shape[axis];return ur(x.sum(axis=axis,dtype=np.float64)*(1+4*(n+1)*U)+n*np.finfo('d').tiny)

def sum_iv(x,axis=0):
    # For signed sums, subtract/add an inflated gamma_n sum(abs x). The minimum
    # normal additive cushion also covers subnormal absolute rounding error.
    import numpy as np
    n=x.shape[axis];v=x.sum(axis=axis,dtype=np.float64);delta=ur((2*(n+1)*U)*upsum(abs(x),axis)+n*np.finfo('d').tiny);return dr(v-delta),ur(v+delta)

def negexp(a):
    """Outward enclosure of exp(a), a <= 0. No libm exp as authority.

    For -128<=a<=0 evaluate exp((-a)/128), degree 22, with outward
    interval arithmetic. Next term is <=1/23! and later ratio <=1/24,
    so remainder <2/23!. Reciprocal then seven monotone squarings. For
    a<-128 use 0<=exp(a)<2^-128 (e>2); no subnormal exponent required.
    """
    import numpy as np
    a=np.asarray(a,dtype=np.float64);need(np.isfinite(a).all() and (a<=0).all(),'exp expects finite non-positive argument')
    y=np.minimum(-a,128.)*(1./128.); yl=np.maximum(0,dr(y));yh=ur(y);el=np.ones_like(y);eh=el.copy();pl=el.copy();ph=el.copy()
    for i in range(1,23):
        pl=np.maximum(0,dr(dr(pl*yl)/i));ph=ur(ur(ph*yh)/i);el=dr(el+pl);eh=ur(eh+ph)
    lo=dr(1/ur(eh+2./math.factorial(23)));hi=ur(1/el)
    for _ in range(7):lo=np.maximum(0,dr(lo*lo));hi=ur(hi*hi)
    return np.where(a<-128,0.,lo),np.where(a<-128,2.**-128,np.minimum(hi,1.))

def certify(q,k,v):
    import numpy as np
    need(q.dtype==k.dtype==v.dtype==np.float16 and k.shape==v.shape and k.ndim==2 and 1<=len(k)<=1001 and len(q)==k.shape[1]==128 and all(np.isfinite(z).all() for z in (q,k,v)),'FP16 row bank geometry')
    # Every Half x Half product has <=22 significant bits; exact in binary64.
    q,k,v=(z.astype(np.float64) for z in (q,k,v));sl,sh=sum_iv(k*q,1);lo=np.minimum(0,dr(sl-sh.max()));hi=np.minimum(0,ur(sh-sl.max()));el=negexp(lo)[0];eh=negexp(hi)[1];dl=sum_iv(el)[0];dh=sum_iv(eh)[1];need(0<dl<=dh,'invalid denominator enclosure');pl=np.maximum(0,dr(el/dh));ph=np.minimum(1,ur(eh/dl));aa=pl[:,None]*v;bb=ph[:,None]*v
    lower=sum_iv(dr(np.minimum(aa,bb)),0)[0];upper=sum_iv(ur(np.maximum(aa,bb)),0)[1];need(np.isfinite(lower).all() and np.isfinite(upper).all() and (lower<=upper).all(),'invalid output enclosure');return lower,upper,(sl,sh,el,eh,pl,ph),v

def stages(t,q,k,v,fixed):
    reduce=(lambda x,d:old.tree(t,x,d)) if fixed else (lambda x,d:x.sum(d,dtype=t.float32));s=reduce(k.float()*q.float(),1);e=(s-s.max()).exp();den=reduce(e,0);p=e/den;r=reduce(v.float()*p[:,None],0)
    return tuple(z.detach().cpu().contiguous().numpy() for z in (s,e,p,r))

def row_audit(ref,certs,values,lower,upper):
    """A posteriori bound on model-independent reference error. For computed
    normalized FP32 p, enclose p* with pl,ph; bound |sum((p-p*)v)| by the
    triangle inequality. Bound FP32 multiply and any serial/parallel sum by
    inflated gamma_(L+1) * sum(abs(p*v)); also allow FTZ absolute underflows
    from <=2L products/adds. No assumption on accuracy of device exp: actual
    measured coefficient error is charged. A separate hard 10%-of-model-budget
    check stops a pathological softmax/reduction from passing this accounting.
    """
    import numpy as np
    s,e,p,y=(z.astype(np.float64) for z in ref);sl,sh,el,eh,pl,ph=certs
    need(all(np.isfinite(z).all() for z in (s,e,p,y)),'nonfinite legacy reference')
    de=ur(np.maximum(abs(p-pl),abs(p-ph)));transport=upsum(ur(de[:,None]*abs(values)),0);abs_terms=upsum(ur(abs(p[:,None]*values)),0)
    n=len(p);reduction=ur(2*(n+2)*U32*abs_terms+4*n*np.finfo('f').tiny);budget=ur(transport+reduction);gap=np.maximum(np.maximum(lower-y,y-upper),0.);minabs=np.where((lower<=0)&(upper>=0),0,np.minimum(abs(lower),abs(upper)));scale=old.TOL[0]+old.TOL[1]*minabs;rel=np.maximum(abs(lower-y),abs(upper-y))/scale
    j=int(rel.argmax());score_dev=np.maximum(np.maximum(sl-s,s-sh),0);exp_dev=np.maximum(np.maximum(el-e,e-eh),0);key=int((de*abs(values[:,j])).argmax());return {'budget_violations':int(np.count_nonzero(gap>budget)),'share':float(rel[j]),'channel':j,'key':key,'score_error_max':float(score_dev.max()),'score_error_key':int(score_dev.argmax()),'exp_error_max':float(exp_dev.max()),'exp_error_key':int(exp_dev.argmax()),'max_probability_error':float(de.max()),'weighted_error_bound':float(transport[j]),'summation_error_bound':float(reduction[j]),'actual_gap':float(gap[j]),'worst_pv_contribution_bound':float((de*abs(values[:,j]))[key])}

def interval_errors(sample,lower,upper):
    import numpy as np
    sample=sample.astype('d');d=np.maximum(abs(sample-lower),abs(sample-upper));minabs=np.where((lower<=0)&(upper>=0),0,np.minimum(abs(lower),abs(upper)));minimum=np.sqrt(np.mean(minabs**2,axis=1));maximum=np.sqrt(np.mean(np.maximum(abs(lower),abs(upper))**2,axis=1));non=maximum>.01;rm=np.sqrt(np.mean(d*d,axis=1));rr=float((rm[non]/np.maximum(minimum[non],1e-300)).max()) if non.any() else 0.;viol=int((d>old.TOL[0]+old.TOL[1]*minabs).sum());return dict(passed=viol==0 and rr<=old.TOL[2],violations=viol,components=d.size,max_row_rrmse=rr,max_abs=float(d.max()))

def certificate(t,q,k,v,auth,row):
    import numpy as np
    bounds=[];tree=[];stock=[];log=[];bytes_in=0;start=time.perf_counter();worstshare=0.;wide=0.;budgetbad=0;legacybad=0
    for a,(h,i) in enumerate(old.ANCHORS):
        need(auth(),'deadline during certified rows');qs=(q[0,h,i]*D**-.5).contiguous();kk=k[0,h,:L].contiguous();vv=v[0,h,:L].contiguous();parts=[z.detach().cpu().numpy() for z in (qs,kk,vv)];bytes_in+=sum(z.nbytes for z in parts);lower,upper,fields,vals=certify(*parts);bounds.append((lower,upper));src=[];y=[]
        for fixed,outs in ((True,tree),(False,stock)):
            ref=stages(t,qs,kk,vv,fixed);bytes_in+=sum(z.nbytes for z in ref);src.append(row_audit(ref,fields,vals,lower,upper));outs.append(ref[-1]);y.append(ref[-1].astype('d'))
        delta=abs(y[0]-y[1]);legacy=delta>1e-5+2e-5*abs(y[1]);width=float(((upper-lower)/(old.TOL[0]+old.TOL[1]*np.maximum(0,np.minimum(abs(lower),abs(upper))))).max());share=max(x['share'] for x in src);worstshare=max(worstshare,share);wide=max(wide,width);budgetbad+=sum(z['budget_violations'] for z in src);legacybad+=int(legacy.sum());log.append(dict(anchor=a,head=h,query=i,legacy_violations=int(legacy.sum()),max_legacy_gap=float(delta.max()),tree=src[0],stock=src[1],width_share=width,share=share))
    a,b=np.stack(tree),np.stack(stock);lo,hi=(np.stack([z[j] for z in bounds]) for j in (0,1));chosen=max(log,key=lambda z:(bool(z['legacy_violations']),z['share']));row.update(tree_sha256=sha(a),stock_sha256=sha(b),enclosure_sha256=sha(lo.tobytes()+hi.tobytes()),certificate={'d2h_validation_bytes':bytes_in,'wall_s':time.perf_counter()-start,'legacy_violations':legacybad,'budget_violations':budgetbad,'max_reference_share':worstshare,'max_width_share':wide,'worst_anchor':chosen});need(wide<=CERT_SHARE and worstshare<=LEGACY_SHARE and budgetbad==0,'reference accuracy or enclosure gate failed');return a,b,lo,hi

def half_diff(t,a,b):
    import numpy as np
    result=dict(different_words=0,nonfinite=0,max_ulp=0,max_abs=0.)
    for h in range(H):
        x,y=[z[0,h].detach().cpu().contiguous().numpy() for z in (a,b)];xx=x.view('<u2').astype('i4');yy=y.view('<u2').astype('i4');bad=xx!=yy;result['different_words']+=int(bad.sum());result['nonfinite']+=int((~np.isfinite(x)|~np.isfinite(y)).sum());order=lambda u:np.where(u>=32768,65535-u,u+32768)
        if bad.any():result['max_ulp']=max(result['max_ulp'],int(abs(order(xx)-order(yy)).max()));result['max_abs']=max(result['max_abs'],float(abs(x.astype('d')-y.astype('d')).max()))
    return result

def gate(t,q,k,v,auth,first,row):
    need(all(z.device==t.device('npu:0') and z.shape==(1,H,N,D) and z.is_contiguous() and z.dtype==t.float16 for z in (q,k,v)),'wrong short geometry');a,b,lo,hi=certificate(t,q,k,v,auth,row);z,m=old.evaluate(t,q,k,v,live=L,authorize=auth,mm=wide._mm);sample=t.stack([z[0,h,i] for h,i in old.ANCHORS]).detach().cpu().contiguous().numpy();row.update(maths=m,vs_tree=old.errors(sample,a),vs_stock=old.errors(sample,b),vs_certified=interval_errors(sample,lo,hi),attention_sha256=old._all_words(z));need(all(row[k]['passed'] for k in ('vs_tree','vs_stock','vs_certified')),'candidate fails exact registered tolerances')
    if first:
        pk,pv=k.clone(),v.clone();pk[:,:,L:].fill_(64.);pv[:,:,L:].fill_(127.);need(t.equal(k[:,:,:L],pk[:,:,:L]) and t.equal(v[:,:,:L],pv[:,:,:L]) and bool((pk[:,:,L:]==64).all()) and bool((pv[:,:,L:]==127).all()),'poison fixture');p,mp=old.evaluate(t,q,pk,pv,live=L,authorize=auth,mm=wide._mm);row['poison_maths']=mp;row['poison_sha256']=old._all_words(p);row['poison_difference_words']=int((p.view(t.int16)!=z.view(t.int16)).sum());
        if row['poison_difference_words'] or row['poison_sha256']!=row['attention_sha256']:
            row['poison_failure']=half_diff(t,z,p);raise ValueError('full clean/poison differs')
    return z

def pins():return dict(old.source_pins(),c85_compensated_short=sha(Path(__file__).read_bytes()))

def measure(t,npu,lib,auth,r):
    need(auth() is True and sha(Path(old.__file__).read_bytes())==SOURCE82,'lease/C82 source');wide._runtime(t,auth);ng=t.npu;ng.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});ng.reset_peak_memory_stats(0);bridge=old._CountBridge(lib)
    prev=prior(c.read_generated(old.ROOT/'receipt.json',262144,root=old.ROOT));need(all(sha(c.read_small(ROOT/(n+'.py'),131072,private=True))==h for n,h in old.SOURCES.items()),'source drift');r.update(schema=SCHEMA,backend=old.BACKEND,prior_failed_c82=PRIOR,source_pins=pins(),kernels=old.kernels(),fixture_input_sha256=old.INPUT,position_sha256=old.POS,geometry=[N,L,H,D],weights_sha256=ls.bp.FULL_SHA,header_sha256=ls.bp.pins.HEADER_SHA,times=old.TIMES,segments=chain.c39.SEG,anchors=old.ANCHORS,tolerances=old.TOL,seed=3912026,limits={'reserve_bytes':old.RESERVE,'process_cap_bytes':old.CAP,'seconds':900},witnesses=wide.witness(t,t.device('npu:0')),walks={},prior_input_receipt=old.C39)
    with ls.open_store(t,npu,bridge,authorize=auth,workspace_reserve_bytes=old.RESERVE,process_limit_bytes=old.CAP,verify_upload=False) as st:
        x0,co,si,tv,seg=old._setup(t,st);initial=lb._proof(t,x0,N);r['fixture_all_sha256']=initial;last=None
        for tag in ('clean_and_poison','clean_repeat'):
            first=tag=='clean_and_poison';x=x0;p=old.INPUT;pa=initial;leg=r['walks'][tag]={'layers':[]};fill=st.stats['fills'][:];h2d=st.stats['h2d_bytes'];beg=time.perf_counter();start=len(bridge.calls)
            for i in range(50):
                r['phase']=f'{tag}/block{i}';need(auth(),'layer deadline');ls._memory(t,lb.workspace_bytes(N,N),old.RESERVE,old.CAP);record=r['pending_oracle']={};pos=len(bridge.calls)
                def attention(q,k,v,n_pad):
                    need(not record and n_pad==N-L,'callback or K/V extent');return gate(t,q,k,v,auth,first,record)
                with st.layer(i) as layer:y,_,ops=lb._once(t,layer,x,co,si,tv,seg,L,attention,tile=N,collect=False,poison=False)
                ng.synchronize();seen=bridge.calls[pos:];need(tuple(seen)==old.OPS and ops==dict.fromkeys(old.OPS,1) and 'vs_certified' in record,'lost INT8/attention');live=lb._proof(t,y,L);allwords=lb._proof(t,y,N);need(live!=p,'unchanged residual');row=dict(i=i,in_live=p,in_all=pa,out_live=live,out_all=allwords,launch_order=seen,**record)
                # Report worst-anchor stage details on disagreements or failures only;
                # a separate per-layer private scalar sidecar keeps receipt bounded.
                detail=row['certificate'].pop('worst_anchor');save(f'row-{tag}-{i:02}',detail);row['certificate']['detail_sha256']=sha(encode(detail))
                if i<32:need(all(row[k]==prev[i][k] for k in ('in_live','in_all','out_live','out_all','attention_sha256','tree_sha256')),'C82 proved prefix drift')
                if not first:need(all(row[k]==r['walks']['clean_and_poison']['layers'][i][k] for k in ('in_all','in_live','out_live','out_all','attention_sha256','enclosure_sha256','tree_sha256')),'clean repetition drift')
                del r['pending_oracle'];leg['layers'].append(row);x=y;p,pa=live,allwords
            leg.update(final_live=p,final_all=pa,device_launches=len(bridge.calls)-start,transient_fills=[a-b for a,b in zip(st.stats['fills'],fill)],h2d_bytes=st.stats['h2d_bytes']-h2d,peak_reserved_bytes=ng.max_memory_reserved(0),wall_with_checks_s=time.perf_counter()-beg);need(leg['h2d_bytes']==old.H2D and leg['transient_fills']==[0]*10+[1]*40 and leg['peak_reserved_bytes']<=old.CAP,'walk budget')
            if first:last=chain.lane.word_store(t,x.contiguous()).clone()
            else:r['final_bf16_different_words']=int((last!=chain.lane.word_store(t,x.contiguous())).sum());need(r['final_bf16_different_words']==0,'final repeat BF16 words')
        need(auth() and len(bridge.calls)==400 and st.stats['registrations']==4 and st.stats['marker_count']==200,'incomplete staging');r.update(registrations=4,marker_count=200,actual_int8_launches=400,final_live_sha256=p,final_all_sha256=pa)
    r.update(total_validation_d2h_bytes=sum(row['certificate']['d2h_validation_bytes'] for leg in r['walks'].values() for row in leg['layers']),total_validation_s=sum(row['certificate']['wall_s'] for leg in r['walks'].values() for row in leg['layers']),phase='two_independently_enclosed_walks',disposition=DISP,completed=True)

PREFIX='4aa4428b7d2c9a187ccb3a4848cf54cbd19a6fa8d8885fb8c48a3a403c3d65fc'
IN_ALL='dee178458ce3996dc93ae8d14c72a92d85634d6800e11be4591b2d3a4e0341e4'
REF_D2H=len(old.ANCHORS)*((2*L+1)*D*2+2*(3*L+D)*4)
PREFIX_FIELDS=('in_live','in_all','out_live','out_all','attention_sha256','tree_sha256')

def prefix_digest(rows):return sha(json.dumps([[z[k] for k in PREFIX_FIELDS] for z in rows[:32]],separators=(',',':')).encode())

def for_successor(raw_bytes,expected_sha256):
    """Future gate only. Supply an independently reviewed SHA of a genuine positive C85 receipt. No C80/C82 substitution."""
    need(type(raw_bytes) is bytes and 0<len(raw_bytes)<262144 and old.is_sha(expected_sha256) and len(set(expected_sha256))>1 and sha(raw_bytes)==expected_sha256,'wrong/absent reviewed C85 original');r=json.loads(raw_bytes)
    need((r['run_id'],r['schema'],r['phase'],r['disposition'],r['backend'])==(RUN,SCHEMA,'two_independently_enclosed_walks',DISP,old.BACKEND) and r['completed'] is True and r['full_clip'] is False and r['production_admitted'] is False,'C85 not qualified')
    need((r['device_scope'],r['torch'],r['torch_npu'],r['actual_compile_full_soc'],r['actual_compile_arch'])==('Ascend910A/physical0','2.10.0+cpu','2.10.0.post7','Ascend910A','dav-c100') and r['amp_enabled'] is False and r['process_math_modes_restored'] is True and 0<r['attempt_s']<=900,'runtime')
    need(r['source_pins']==pins() and r['source_pins']['c82_small_stack']==SOURCE82 and r['kernels']==old.kernels() and (r['prior_failed_c82'],r['prior_input_receipt'],r['fixture_input_sha256'],r['fixture_all_sha256'],r['position_sha256'],r['weights_sha256'],r['header_sha256'])==(PRIOR,old.C39,old.INPUT,IN_ALL,old.POS,ls.bp.FULL_SHA,ls.bp.pins.HEADER_SHA),'source/input/weight provenance')
    need(r['limits']=={'reserve_bytes':old.RESERVE,'process_cap_bytes':old.CAP,'seconds':900} and r['actual_int8_launches']==400 and r['registrations']==4 and r['marker_count']==200 and type(r['final_bf16_different_words']) is int and r['final_bf16_different_words']==0,'budget or execution')
    need(r['geometry']==[N,L,H,D] and r['times']==list(old.TIMES) and r['segments']==list(map(list,chain.c39.SEG)) and r['anchors']==list(map(list,old.ANCHORS)) and r['tolerances']==list(old.TOL) and r['seed']==3912026 and r['witnesses']=={'range':128000.,'mantissa':1.+2**-12,'cancellation':1.,'negative_tiny':-(2.**-16)},'fixture or math gate')
    walks=r['walks'];need(set(walks)=={'clean_and_poison','clean_repeat'} and r['total_validation_d2h_bytes']==100*REF_D2H and 0<r['total_validation_s']<=r['attempt_s'],'walks or diagnostic totals');base=walks['clean_and_poison']['layers'];ts=[];viol=0
    for label,leg in walks.items():
        first=label=='clean_and_poison';rows=leg['layers'];need(len(rows)==50 and prefix_digest(rows)==PREFIX and leg['transient_fills']==[0]*10+[1]*40 and leg['h2d_bytes']==old.H2D and leg['device_launches']==200 and 0<leg['peak_reserved_bytes']<=old.CAP and 0<leg['wall_with_checks_s']<=r['attempt_s'],'prior prefix or walk changed');p,pa=old.INPUT,IN_ALL
        for i,z in enumerate(rows):
            need(z['i']==i and z['in_live']==p and z['in_all']==pa and z['out_live']!=p and z['launch_order']==list(old.OPS) and all(old.is_sha(z[k]) for k in ('out_live','out_all','enclosure_sha256','tree_sha256','stock_sha256','attention_sha256')),'broken chain or digest');p,pa=z['out_live'],z['out_all'];cert=z['certificate'];need(cert['d2h_validation_bytes']==REF_D2H and 0<cert['wall_s']<=leg['wall_with_checks_s'] and 0<=cert['max_width_share']<=CERT_SHARE and 0<=cert['max_reference_share']<=LEGACY_SHARE and cert['budget_violations']==0 and type(cert['legacy_violations']) is int and 0<=cert['legacy_violations']<=len(old.ANCHORS)*D and old.is_sha(cert['detail_sha256']),'uncertified row oracle');ts.append(cert['wall_s']);viol+=cert['legacy_violations']
            for key in ('vs_tree','vs_stock','vs_certified'):
                m=z[key];need(m['passed'] is True and m['components']==D*len(old.ANCHORS) and m['violations']==0 and 0<=m['max_row_rrmse']<=old.TOL[2] and math.isfinite(m['max_abs']) and m['max_abs']>=0,'candidate failed accuracy')
            for key in (('maths','poison_maths') if first else ('maths',)):
                m=z[key];need((m['valid_keys'],m['wide_mm_calls'],m['queried_rows'])==(L,3*H,N*H),'incomplete attention');old.check_bounds(m['bounds'],L)
            if first:need(type(z['poison_difference_words']) is int and z['poison_difference_words']==0 and z['poison_sha256']==z['attention_sha256'],'poison mismatch')
            else:need(all(z[k]==base[i][k] for k in PREFIX_FIELDS+('enclosure_sha256',)),'independent clean repeat drift')
        need((leg['final_live'],leg['final_all'])==(p,pa)==(r['final_live_sha256'],r['final_all_sha256']),'final digest')
    need(math.isclose(sum(ts),r['total_validation_s'],rel_tol=1e-12,abs_tol=1e-10),'certificate clocks');return dict(run_id=RUN,receipt_sha256=expected_sha256,prior_rejected_sha256=PRIOR,fixture_input_sha256=old.INPUT,final_live_sha256=p,final_all_sha256=pa,layer_live_sha256=[z['out_live'] for z in base],backend=old.BACKEND,sources=r['source_pins'],legacy_split_components_total=viol)

def encode(v):return (json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()

def save(tag,v):
    data=encode(v);need(len(data)<262144,'oversize bounded C85 record');c.write_new(ROOT/(tag+'.json'),data)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--diagnostic',action='store_true',required=True);ap.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'marker');c.write_new(ROOT/'attempt.json',encode({'run_id':RUN,'pid':os.getpid()}));signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,completed=False,phase='guard',production_admitted=False,full_clip=False,scope='C39 short synthetic only; target-host validation rows never used as model output');st=time.perf_counter()
    try:
        import round43_cases as cases
        from round43_guard import verified
        need(cases.CASES['c85'][1:3]==(900,1040),'C85 budget drift');auth=verified(ROOT,'c85');need(auth(),'gate')
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*cpu.*');c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,r))
    except Exception as e:r.update(completed=False,error_type=type(e).__name__,error=str(e)[:512],disposition='REJECT_OR_INCOMPLETE');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8192:].encode())
    r['attempt_s']=time.perf_counter()-st;save('receipt',r);return int(not r['completed'])


if __name__=='__main__':raise SystemExit(main())
