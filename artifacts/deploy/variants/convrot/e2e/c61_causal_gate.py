"""C61: no-weight station diagnosis for the exact C59 causal GQA toy.
New candidate uses key zero (always valid) only to compute a finite row max
without -inf. Invalid weights are then exactly zero, not a finite score penalty.
No cast of probabilities or products to half. All score GEMMs run on the NPU.
Host oracle uses only scalar formulae for known synthetic operands; all arrays
read back here are tiny SYNTHETIC diagnostics, never model rows or weights.
"""
import argparse,hashlib,json,math,os,signal,sys,time,traceback
from pathlib import Path
if __package__:
    from . import encoder_wide_attention as w
else:
    import encoder_wide_attention as w
RUN='e2e20261210c61';ROOT=Path('/home/h3-convrot-i8-'+RUN)
P59='850a8a1d268b7a612cc15b3b4fe8bef01841ae30c5738121b7e30b50c8a09803'
WIDE_SHA='d61ba13c57b6d963c67c68aa11f62bc4000a79526e5b5d065b8f50328f51aed4'
ROWS=(0,1,3,7,15,16,30,31); COLS=(0,1,14,15,16,30,31)
need=w.need


def stable(t,s,valid):
    if valid is not None:
        # Avoid NaN from (-inf)-(-inf), including on backends with unreliable
        # masked_fill. An invalid score cannot contribute to max, exp or PV.
        s=t.where(valid,s,s[:,:1]);shifted=s-s.amax(dim=-1,keepdim=True);weight=t.exp(shifted);weight=t.where(valid,weight,0.)
    else:weight=t.exp(s-s.amax(dim=-1,keepdim=True))
    need(weight.dtype==t.float32,'probabilities must stay FP32');return weight/weight.sum(dim=-1,keepdim=True,dtype=t.float32)


def _pva(t,p,v):
    vf=v.contiguous().float();return t.cat([(p[i:i+32,:,None]*vf[None,:,:]).sum(dim=1,dtype=t.float32) for i in range(0,p.shape[0],32)],dim=0)


def attention(t,q,k,v,*,causal,mm=None):
    """Private C62 math entry; caller must bind the actual geometry and C61 receipt.
    Public target calls may not request emulated MM, CPU execution or demotion.
    CPU-only tests call _candidate directly with an injected test stand-in.
    """
    need(mm is None and q.device==k.device==v.device==t.device('npu:0') and t.is_inference_mode_enabled() and not t.is_autocast_enabled('npu'),'target-only C61 attention');return _candidate(t,q,k,v,causal,w._cube)


def _candidate(t,q,k,v,causal,mm):
    b,h,n,d=q.shape;hk=k.shape[1];need(b==1 and q.device==k.device==v.device and k.shape==v.shape and tuple(k.shape[2:])==(n,d) and k.shape[0]==1 and hk>0 and h%hk==0 and q.dtype==k.dtype==v.dtype==t.float16,'attention ABI')
    ids=t.arange(n,dtype=t.int32,device=q.device);valid=(ids[None,:]<=ids[:,None]) if causal else None
    out=[]
    for head in range(h):
        j=head//(h//hk);s=w._scores(t,q[0,head],k[0,j],mm)*(d**-.5);p=stable(t,s,valid);out.append(_pva(t,p,v[0,j]).to(t.float16))
    return t.stack(out,dim=0).unsqueeze(0)


def _num(x):return float(x) if math.isfinite(float(x)) else str(float(x))

def _sample(x):return [[_num(x[i,j]) for j in COLS] for i in ROWS]

def _values(t):
    # Scalar closed-form original fixture; do NOT construct expected via the
    # suspect device slice assignment. For KV1 all 32 values equal 4.
    return t.tensor([[[[2. if i<16 else 34.]*128 for i in range(32)],[[4.]*128 for _ in range(32)]]],dtype=t.float16)


def _expected(t,causal):
    n=32;return t.tensor([[[[(4. if h>=2 else (2.+32.*max(0,i+1-16)/(i+1) if causal else 18.))]*128 for i in range(n)] for h in range(4)]],dtype=t.float32)


def _diff(t,x,y):
    d=x!=y;count=int(d.sum()); loc=None
    if count:
        idx=tuple(map(int,t.nonzero(d)[0].tolist()));loc={'index':list(idx),'got':_num(x[idx]),'expected':_num(y[idx])}
    return {'mismatches':count,'first':loc}


def _fixture(t,dev):
    # The original assignment is intentional; separately check full readback.
    q=t.zeros((1,4,32,128),dtype=t.float16,device=dev);k=q[:,:2].contiguous();v=t.full_like(k,4);v[:,0,:16]=2;v[:,0,16:]=34;return q,k,v


def _stations(t,q,k,v,mm,report):
    ids=t.arange(32,device=q.device);mask=ids[None,:]>ids[:,None];expected_mask=t.tensor([[j>i for j in range(32)] for i in range(32)],dtype=t.bool);obs=mask.cpu();report['mask_bits']=_diff(t,obs,expected_mask);report['mask_samples']=_sample(obs)
    expected_p=t.tensor([[1./(i+1) if j<=i else 0. for j in range(32)] for i in range(32)],dtype=t.float32);expected_y=_expected(t,True)
    report['station_samples']={'row_indices':list(ROWS),'key_indices':list(COLS),'channels':[0,1,127],'by_head':[]}
    original_device=w._attention(t,q,k,v,causal=True,mm=mm);report['unmodified_c59_device_assertions']=[{'head':h,'row15_pass':bool((original_device[0,h,15]==(2 if h<2 else 4)).all()),'row31_pass':bool((original_device[0,h,31]==(18 if h<2 else 4)).all())} for h in range(4)];old=original_device.cpu();report['unmodified_c59_exact_half']=_diff(t,old,expected_y.half());report['unmodified_c59_power_two_exact']=_diff(t,old[:,:,[0,1,3,7,15,31]],expected_y.half()[:,:,[0,1,3,7,15,31]])
    def cols(x):return [[_num(x[i,j]) for j in (0,1,127)] for i in ROWS]
    for h in range(4):
        j=h//2;head={'head':h,'kv_head':j};report['station_samples']['by_head'].append(head)
        s=w._scores(t,q[0,h],k[0,j],mm)*(128**-.5);masked=s.clone();masked.masked_fill_(mask,float('-inf'));raw=masked.cpu();head['scores_nonzero']=int((s.cpu()!=0).sum());head['masked_scores']=_sample(raw);head['wrong_neg_inf_or_zero']=int((raw!=t.where(expected_mask,-float('inf'),0.)).sum());pf=t.softmax(masked,dim=-1,dtype=t.float32);pc=pf.cpu();head['probability_sample']=_sample(pc);head['probability_rowsums']=[_num(pc[i].sum()) for i in ROWS];head['probability_nonfinite']=int((~t.isfinite(pc)).sum());head['masked_probability_nonzero']=int((pc[expected_mask]!=0).sum());head['power2_probability_exact']=_diff(t,pc[[0,1,3,7,15,31]],expected_p[[0,1,3,7,15,31]])
        y=w._pv(t,pf,v[0,j]).cpu();head['pv_fp32']=cols(y);head['pv_fp32_power2_exact']=_diff(t,y[[0,1,3,7,15,31]],expected_y[0,h,[0,1,3,7,15,31]]);head['direct_half']=cols(y.half());head['published_half']=cols(old[0,h]);head['final_writer_disagreement']=_diff(t,old[0,h],y.half());head['expected_fp32']=cols(expected_y[0,h]);
        p2=stable(t,s,~mask);head['candidate_probability_sample']=_sample(p2.cpu());head['candidate_masked_probability_nonzero']=int((p2.cpu()[expected_mask]!=0).sum());head['candidate_pv_fp32']=cols(_pva(t,p2,v[0,j]).cpu())
    for name,count in [('fixture_q',report['q_nonzero']),('fixture_k',report['k_nonzero']),('fixture_v',report['original_slice_vs_oracle']['mismatches']),('mask',report['mask_bits']['mismatches']),('scaled_qk',sum(a['scores_nonzero'] for a in report['station_samples']['by_head'])),('masked_score',sum(a['wrong_neg_inf_or_zero'] for a in report['station_samples']['by_head'])),('softmax',sum(a['power2_probability_exact']['mismatches'] for a in report['station_samples']['by_head'])),('fp32_pv',sum(a['pv_fp32_power2_exact']['mismatches'] for a in report['station_samples']['by_head'])),('output_copy',sum(a['final_writer_disagreement']['mismatches'] for a in report['station_samples']['by_head']))]:
        if count:report['earliest_observed_failed_station']=name;break
    else:report['earliest_observed_failed_station']=('device_predicate' if not all(s['row15_pass'] and s['row31_pass'] for s in report['unmodified_c59_device_assertions']) else 'no mismatch on synchronized instrumented path')


def _nonuniform(t,dev,mm,causal):
    # One nonzero coordinate => exact analytic QK without a reference GEMM.
    # d=64 means scale=1/8 exactly. Keys and values vary by position/kv head.
    n=32; q=t.zeros(1,4,n,64,dtype=t.float16);k=t.zeros(1,2,n,64,dtype=t.float16);v=t.zeros_like(k)
    for h in range(4):
        for i in range(n):q[0,h,i,0]=1+(i+2*h)%4
    for j in range(2):
        for z in range(n):k[0,j,z,0]=((z+3*j)%7)-3;v[0,j,z]=((z*7+j*3)%17)-5
    dq,dk,dv=(x.to(dev) for x in (q,k,v));out=_candidate(t,dq,dk,dv,causal,mm).cpu();exact=[];max_p_error=0.;max_sum_error=0.;illegal=0;nonfinite=0
    ids=t.arange(n,dtype=t.int32,device=dev);valid=ids[None,:]<=ids[:,None] if causal else None
    for h in range(4):
        j=h//2;p=stable(t,w._scores(t,dq[0,h],dk[0,j],mm)/8.,valid).cpu();nonfinite+=int((~t.isfinite(p)).sum());rows=[]
        for i in range(n):
            length=i+1 if causal else n;sc=[float(q[0,h,i,0])*float(k[0,j,z,0])/8. for z in range(length)];m=max(sc);ex=[math.exp(x-m) for x in sc];den=math.fsum(ex);oracle=[x/den for x in ex]+[0.]*(n-length);max_p_error=max(max_p_error,max(abs(float(p[i,z])-oracle[z]) for z in range(n)));max_sum_error=max(max_sum_error,abs(float(p[i].double().sum())-1.));illegal+=int((p[i,length:]!=0).sum());val=math.fsum(oracle[z]*float(v[0,j,z,0]) for z in range(length));rows.append([val]*64)
        exact.append(rows)
    expected=t.tensor(exact,dtype=t.float64).unsqueeze(0).to(t.float16);diff=_diff(t,out,expected)
    return dict(output=diff,fp32_probability_max_abs_error=_num(max_p_error),row_sum_max_abs_error=_num(max_sum_error),illegal_masked_nonzero=illegal,probability_nonfinite=nonfinite,finite_output=bool(t.isfinite(out).all()),passed=diff['mismatches']==0 and nonfinite==0 and illegal==0 and max_p_error<=4e-7 and max_sum_error<=4e-7)


def diagnose(t,dev,report,mm):
    report['phase']='original_fixture';q,k,v=_fixture(t,dev);val=_values(t);vc=v.cpu();report['original_slice_vs_oracle']=_diff(t,vc,val);report['q_nonzero']=int((q.cpu()!=0).sum());report['k_nonzero']=int((k.cpu()!=0).sum());report['input_samples']={name:[[[_num(z[0,h,i,ch]) for ch in (0,1,127)] for i in (0,15,16,31)] for h in range(z.shape[1])] for name,z in [('q',q.cpu()),('k',k.cpu()),('v',vc)]};report['phase']='original_stations';_stations(t,q,k,v,mm,report)
    # Candidate receives pristine independently materialized inputs; never mask
    # a fixture-write error or pass modified C59 code off as an old measurement.
    q=t.zeros((1,4,32,128),dtype=t.float16).to(dev);k=t.zeros((1,2,32,128),dtype=t.float16).to(dev);v=val.to(dev);need(t.equal(q.cpu(),t.zeros_like(q.cpu())) and t.equal(k.cpu(),t.zeros_like(k.cpu())) and t.equal(v.cpu(),val),'canonical input corruption')
    report['phase']='candidate_uniform';report['candidate_uniform']={}
    outputs={}
    for causal in (False,True):
        o=_candidate(t,q,k,v,causal,mm).cpu();gt=_expected(t,causal).half();outputs[causal]=o;report['candidate_uniform'][str(causal)]={'all_half_words':_diff(t,o.view(t.int16),gt.view(t.int16)),'finite':bool(t.isfinite(o).all())}
    vv=val.clone();vv[:,:,16:]+=80;poison=_candidate(t,q,k,vv.to(dev),True,mm).cpu();report['poison_prefix_exact']=t.equal(poison[:,:,:16],outputs[True][:,:,:16]);report['poison_suffix_changed']=not t.equal(poison[:,:,16:],outputs[True][:,:,16:]);report['phase']='nonuniform_analytic_oracle';report['nonuniform']={str(causal):_nonuniform(t,dev,mm,causal) for causal in (True,False)}
    report['candidate_passed']=all(v['finite'] and not v['all_half_words']['mismatches'] for v in report['candidate_uniform'].values()) and all(v['passed'] for v in report['nonuniform'].values()) and report['poison_prefix_exact'] and report['poison_suffix_changed'];need(report['candidate_passed'],'stable candidate did not pass analytic gates')


def main():
    p=argparse.ArgumentParser();p.add_argument('--diagnostic',required=True,action='store_true');p.parse_args();import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term)
    r=dict(run_id=RUN,phase='handoff',runtime={},completed=False,candidate_passed=False,payloads_verified=False,weights_read=False,cuda_compared=False,scope='no-weight, synthetic GQA probes only');start=time.perf_counter()
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c61');need(auth() is True,'expired lease');r['phase']='previous_receipt';base=Path('/home/h3-convrot-i8-e2e20261210c59');need(c.private_dir(base),'bad C59 root');raw=c.read_small(base/'receipt.json',1<<20,private=True);need(c.digest(raw)==P59==os.environ.get('H3_C59_RECEIPT_SHA256',P59) and json.loads(raw)['callback_error']=='causal GQA witness failed','C59 receipt mismatch');need(c.digest(c.read_small(ROOT/'encoder_wide_attention.py',1<<20,private=True))==WIDE_SHA,'wide source identity')
        def run(t,*args):
            need(auth() is True,'expired handoff');t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});r['phase']='device_probes';diagnose(t,t.device('npu:0'),r,w._cube);t.npu.synchronize();need(auth() is True,'lease ended during probe')
        c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),run);need(r['runtime']['process_math_modes_restored'] is True,'incomplete restore');r.update(completed=True,phase='stable_candidate_diagnostic_pass',c59_receipt_sha256=P59)
    except Exception as e:
        r.update(error_type=type(e).__name__,error=str(e)[:600]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['elapsed_s']=time.perf_counter()-start;c.write_new(ROOT/'receipt.json',(json.dumps(r,allow_nan=False,sort_keys=True,indent=2)+'\n').encode());return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
