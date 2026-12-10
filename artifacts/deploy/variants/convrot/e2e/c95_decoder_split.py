"""C95: private 910A D64 first-attention diagnostic, no new device object.

All real keys enter FP32 scores and fixed-order mass. Reconstruct exp with two
signed/scaled Half limbs. Limit PV Cube contraction to 256 keys and combine
FP32 chunk products via an explicit ordered tree. Changes no acceptance cap.
Does not assert Cube exactness or stability: the full-word A/A/poison/A gate
on the original VAE prefix is required. No output is returned to the model.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import math
import os
import re
import signal
import time
import traceback
import warnings
from contextlib import contextmanager
from pathlib import Path

if __package__:
    from . import c88_fused_decoder as old
else:
    import c88_fused_decoder as old

c83, pin = old.c83, old.pin
wide = c83.wide
need, sha = c83.need, c83.sha
RUN = 'e2e20261210c95'
PARENT = 'e2e20261210c92'
ROOT = Path('/home/h3-convrot-i8-' + RUN)
BUDGET, MARGIN = 420, 550
H, N, LIVE, D, ABS, RRMSE, SCALE = c83.H,c83.N,c83.LIVE,c83.D,c83.ABS,c83.RRMSE,c83.SCALE
Q_TILE, K_CHUNK = 256, 256
WORDS = H*LIVE*D
LEGS = ('clean', 'clean_duplicate', 'poison_tail', 'restored')
PINS = {**old.PINS, 'c88_fused_decoder.py': '30bf79478ca3f89d90344feeeffe46d181d8a74f0a03d4fbcb93bcae95724156',
        'c88_tik_decoder.py': '84898b98888343fd2490aeebab687ac68dda047a6603bca936c540b91cc08be3'}
MANIFEST = old.MANIFEST | {'c95_decoder_split.py'}


def registration(cases):
    need('c95' in cases.CASES, 'C95 requires fresh C92/Issue registration')
    files, comment = tuple(cases.files('c95')),cases.comment('c95')
    need(cases.CASES['c95'][:3]==('c95_decoder_split',BUDGET,MARGIN) and cases.parent('c95')==PARENT
         and len(files)==len(MANIFEST) and set(files)==MANIFEST and re.fullmatch('[1-9][0-9]{0,15}',comment)
         and comment not in {cases.COMMENT,'7582428427','7582343517',c83.C77_COMMENT}
         and all(comment!=cases.comment(name) for name in cases.CASES if name!='c95'), 'wrong C95 manifest/lease/Issue binding')
    return comment


def _aligned_rows(t, x, multiple):
    pad = (-x.shape[0]) % multiple
    if pad == 0:
        return x.contiguous()
    return t.nn.functional.pad(x,(0,0,0,pad)).contiguous()


def _kv(t,k,v,live):
    # Slice first: no numerical or storage dependency on input K/V tail.
    # Force a new allocation even on aligned test data and refill alignment.
    key = k.new_zeros((D,((live+15)//16)*16))
    val = v.new_zeros((((live+K_CHUNK-1)//K_CHUNK)*K_CHUNK,D))
    key[:,:live].copy_(k[:live].T)
    val[:live].copy_(v[:live])
    return key,val


def _pv(t, hi, lo, values, mm):
    """Explicit key chunks; correct weights are hi/2^15 + lo/2^27.

    Reduce the ordered list of scaled FP32 numerator chunks, not separately
    normalized tile answers. C83 used a single long K~1808 Cube contraction
    per limb; neither limb here has a contraction longer than K_CHUNK.
    """
    need(hi.ndim==2 and hi.shape==lo.shape and hi.dtype==lo.dtype==values.dtype==t.float16
         and hi.device==lo.device==values.device and values.shape==(((hi.shape[1]+K_CHUNK-1)//K_CHUNK)*K_CHUNK,D),
         'invalid C95 packed PV geometry')
    qrows, keys = hi.shape
    num = []
    for j in range(0,keys,K_CHUNK):
        sl = slice(j,j+K_CHUNK)
        # Stack the two independent query-row banks. The output rows do not
        # mix; each Cube still contracts against the same 256 V positions.
        hp,lp = hi[:,sl],lo[:,sl]
        missing = K_CHUNK-hp.shape[1]
        p = t.cat((hp,lp),dim=0)
        if missing:
            p = t.nn.functional.pad(p,(0,missing)).contiguous()
        out = mm(t,p.contiguous(),values[sl].contiguous())
        need(out.device==p.device and out.dtype==t.float32 and out.shape==(2*qrows,D),'PV lost FP32 Cube result')
        num.append(out[:qrows]*(1./wide.S1)+out[qrows:]*(1./wide.S2))
    return c83.tree(t,t.stack(num,dim=-1),-1),len(num)


def _split_tile(t, score, values, mm):
    need(score.ndim==2 and score.dtype==t.float32,'not a live-only FP32 score tile')
    mx = score.amax(1,keepdim=True)
    e = (score-mx).exp()
    hi,lo,err = wide.limbs(t,e)
    # Fixed adjacency and identical K extent for the denominator and the
    # measured absolute error sum. The latter is not a claim about full PV
    # error; the independent output references remain mandatory.
    pair = c83.tree(t,t.stack((e,err.abs()),dim=0),-1)
    den,ae = pair[0,:,None],pair[1,:,None]
    numerator, chunks = _pv(t,hi,lo,values,mm)
    return numerator/den, mx+den.log(), (1.001*ae)/den, den, chunks


def _split_core(t,q,k,v,*,live,authorize,row,mm):
    need(q.ndim==4 and q.shape==k.shape==v.shape and q.shape[0]==1 and q.shape[-1]==D
         and type(live) is int and 0<live<=q.shape[2]<=N and 1<=q.shape[1]<=H
         and all(x.device==q.device and x.dtype==t.float16 and x.is_contiguous() and not x.requires_grad for x in (q,k,v))
         and not t.is_autocast_enabled(q.device.type),'invalid C95 Half operand or math scope')
    heads=q.shape[1]
    out=t.empty((1,heads,live,D),device=q.device,dtype=t.float16)
    lse=t.empty((1,heads,live),device=q.device,dtype=t.float32)
    row.update(used_full_live_key_count=live,query_tile=Q_TILE,key_pv_chunk=K_CHUNK,query_rows=0,qk_cube_calls=0,pv_cube_calls=0)
    summaries=[]
    for h in range(heads):
        need(authorize() is True,'C95 lease expired before head')
        kt, val = _kv(t,k[0,h],v[0,h],live)
        vmax = val.float().abs().amax()
        results=[]
        for i in range(0,live,Q_TILE):
            m=min(Q_TILE,live-i)
            qs=_aligned_rows(t,q[0,h,i:i+m]*SCALE,16)
            score=mm(t,qs,kt)[:,:live].contiguous()  # exclude aligned zero columns before max/exp
            z, ell, ratio, den, n = _split_tile(t,score,val,mm)
            half = z[:m].half()
            out[0,h,i:i+m].copy_(half)
            lse[0,h,i:i+m].copy_(ell[:m,0])
            results.append(t.stack((ratio[:m].amax(),ratio[:m].amax()*vmax,den[:m].amin(),den[:m].amax())))
            row['query_rows']+=m
            row['qk_cube_calls']+=1
            row['pv_cube_calls']+=n
        summaries.extend(results)
    need(authorize() is True,'C95 lease expired before math guard')
    checks=t.stack(summaries)
    ratio,bound,mass_lo,mass_hi=(float(x) for x in (checks[:,0].amax(),checks[:,1].amax(),checks[:,2].amin(),checks[:,3].amax()))
    finite = all(map(math.isfinite,(ratio,bound,mass_lo,mass_hi))) and bool(t.isfinite(out).all()) and bool(t.isfinite(lse).all())
    row['finite'] = finite
    if finite:
        row.update(max_limb_error_fraction=ratio,max_component_limb_error_bound=bound,min_denominator=mass_lo,max_denominator=mass_hi)
    expected=heads*((live+Q_TILE-1)//Q_TILE)
    need(finite and ratio<=wide.COEFF_L1_REL and bound<=wide.PV_COEFF_ABS and 1.<=mass_lo<=mass_hi<=live
         and row['query_rows']==heads*live and row['qk_cube_calls']==expected
         and row['pv_cube_calls']==expected*((live+K_CHUNK-1)//K_CHUNK),'C95 finite/reconstruction/full-query coverage gate failed')
    return out,lse


def attention(t,q,k,v,authorize,row):
    wide._runtime(t,authorize)
    stream = int(t.npu.current_stream().npu_stream)
    need(stream>0 and q.device==t.device('npu:0') and q.shape[2]==N,'C95 only the native aligned D64 layout')
    need(all(bool(t.isfinite(x).all()) for x in (q,k,v)), 'nonfinite physical C95 inputs')
    answer=_split_core(t,q,k,v,live=LIVE,authorize=authorize,row=row,mm=wide._mm)
    t.npu.synchronize()
    wide._runtime(t,authorize)
    need(int(t.npu.current_stream().npu_stream)==stream,'C95 single-stream scope changed')
    return answer


def _reachable_np(np):
    q=np.zeros((16,D),dtype=np.float16)
    k=np.zeros((N,D),dtype=np.float16)
    v=np.zeros_like(k)
    q[:,:2]=8.
    k[:LIVE,0]=32.
    k[:LIVE,1]=np.resize(np.asarray([.002,.014],np.float16),LIVE)
    v[:LIVE,:2]=np.resize(np.asarray([[-12.,1.25],[12.,-.75]],np.float16),(LIVE,2))
    # FP32 score is the exact rounded sum of two representable operands. Use
    # FP64 only for this synthetic oracle, NEVER the original decoder prefix.
    z=(k[:LIVE,0].astype(np.float32)+k[:LIVE,1].astype(np.float32)).astype(np.float64)
    e=np.exp(z-z.max())
    ref=(e[:,None]*v[:LIVE].astype(np.float64)).sum(0)/e.sum()
    return q,k,v,ref


def _reachable_on_device(t,np,dev,auth,row,mm=wide._mm):
    need(auth() is True,'expired before reachable Half-P witness')
    q0,k0,v0,want=_reachable_np(np)
    q,k,v=(t.from_numpy(x).to(dev) for x in (q0,k0,v0))
    kt,val=_kv(t,k,v,LIVE)
    score=mm(t,q*SCALE,kt)[:,:LIVE].contiguous()
    shift=score.half().float().amax(1,keepdim=True)
    # On this engineered sequence the Half shift is exactly 32 in every
    # tile, so C88's online rebase is the identity at all tile boundaries.
    need(bool((shift==32.).all()),'reachable C88 reference shift changed')
    e=(score-shift).exp()
    half=e.half()
    p=t.nn.functional.pad(half,(0,val.shape[0]-LIVE)).contiguous()
    accum=[mm(t,p[:,i:i+K_CHUNK].contiguous(),val[i:i+K_CHUNK].contiguous()) for i in range(0,len(val),K_CHUNK)]
    narrow=(c83.tree(t,t.stack(accum,dim=-1),-1)/c83.tree(t,e,1)[:,None]).half()
    split,lse,ratio,den,chunks=_split_tile(t,score,val,mm)
    got=split.half()
    ref=t.from_numpy(want.astype(np.float32)).to(dev).expand_as(got)
    floor=c83.half_floor(t,ref)
    err=(got.float()-ref).abs()
    row.update(single_half_p_abs=float((narrow.float()-ref).abs().max()),split_p_abs=float(err.max()),
               first_component_nearest_half_error=float(floor[0,0]),compared_half_words=got.numel(),
               cube_pv_chunks=chunks,split_reaches_first_component_grid_floor=bool((err[:,0]==floor[:,0]).all()),
               same_shape_is_synthetic_only=True)
    need(row['single_half_p_abs']>ABS>=row['split_p_abs'] and row['split_reaches_first_component_grid_floor']
         and bool((got[:,0]==.0653076171875).all()) and bool(t.isfinite(lse).all()) and float(ratio.max())<=wide.COEFF_L1_REL
         and float(den.min())>=1. and all(math.isfinite(x) for x in (row['single_half_p_abs'],row['split_p_abs'])),
         'reachable D64 Half-P negative/split target witness failed')
    row['passed']=True


def _words(t,o,l,first):
    w, z = c83._bits(t,o), l.contiguous().view(t.int32)
    if first is None:
        return (w.clone(),z.clone()),(0,0)
    need(w.shape==first[0].shape and z.shape==first[1].shape,'repeat shape changed')
    return first,(int((w!=first[0]).sum()),int((z!=first[1]).sum()))


def synthetic(replay,t,np,auth,row):
    c58=replay.c58
    g=c58.Geometry(N,LIVE,2,D)
    dev=t.device('npu:0')
    row['cube_witness']=wide.witness(t,dev)
    _reachable_on_device(t,np,dev,auth,row.setdefault('c88_reachable_d64',{}))
    cases=('uniform','two_population','boundary','boundary_clean_duplicate','boundary_neutral','poison_tail','boundary_repeat')
    need(tuple(n for n in cases if n!='boundary_clean_duplicate')==c58.CASES,'changed C58 analytic cases')
    first=None
    normal=None
    append=row['analytic']={}
    for case in cases:
        fixture='boundary' if case=='boundary_clean_duplicate' else case
        operands=tuple(t.from_numpy(x).to(dev) for x in c58.fixture(np,fixture,g))
        r=append[case]={}
        o,l=attention(t,*operands,auth,r)
        host=np.zeros(g.shape,dtype=np.float16)
        host[:,:,:LIVE]=o.detach().cpu().numpy()  # synthetic analytic control only
        live=c58.inspect_output(np,fixture,host,r,g)
        expected=old._fixture_lse(np,types_for_lse(g,c58),fixture)[:,:LIVE]
        lerr=np.abs(l[0].detach().cpu().numpy()-expected)
        r['lse_max_abs']=float(lerr.max())
        need(np.isfinite(lerr).all() and (lerr<=old.LSE_TOL[0]+old.LSE_TOL[1]*abs(expected)).all(),'synthetic LSE oracle')
        if case=='boundary':
            first,_=_words(t,o,l,None)
            normal=live.copy()
        elif case=='boundary_neutral':
            eff=r['boundary_effect']=c58.boundary_effect(np,normal,live,g)
            need(eff['positive_query_min_abs_delta']>=.65 and eff['negative_query_max_abs_delta']<=2*ABS,'last valid key did not affect PV')
        elif case in ('boundary_clean_duplicate','poison_tail','boundary_repeat'):
            _,diff=_words(t,o,l,first)
            r['output_lse_word_differences_vs_boundary']=diff
            need(diff==(0,0),'synthetic full query A/A/poison/A changed words')
        r['passed']=True
    row['passed']=True


def types_for_lse(g,c58):
    from types import SimpleNamespace
    return SimpleNamespace(G=g,c58=c58)


def actual(replay,t,control,q,k,v,r,history):
    qkv=replay._padded(t,q,k,v,control.dev)
    pq,pk,pv=qkv
    anchors=replay.ANCHORS
    strict=replay.vector_reference(t,*qkv)
    fixed=c83.tree_reference(t,*qkv,anchors,LIVE)
    again=c83.tree_reference(t,*qkv,anchors,LIVE)
    lref=old._lse_references(t,pq,pk,anchors)
    diff=(strict-fixed).abs()
    r.update(source_qkv_shape=list(q.shape),source_qkv_dtype=str(q.dtype),valid_keys=LIVE,anchors=anchors,
             checked_live_half_words=WORDS,checked_live_lse_words=H*LIVE,absolute_limit=ABS,relative_rmse_limit=RRMSE,
             reference_agreement_max_abs=float(diff.max()),reference_violations=int((diff>(c83.REF_ABS+c83.REF_REL*strict.abs())).sum()),
             fixed_reference_repeat_exact=bool(t.equal(fixed.view(t.int32),again.view(t.int32))),
             nearest_half_floor_exemption=False,sampled_attention_passed=False)
    need(r['reference_violations']==0 and r['fixed_reference_repeat_exact'] and bool(t.isfinite(fixed).all())
         and bool(t.isfinite(lref).all()) and strict.numel()==768,'unchanged 12-row original reference gate failed')
    floors=(c83.half_floor(t,strict),c83.half_floor(t,fixed))
    rr=r['same_worker_original_fenced_clean']={}
    x=control.run(qkv,rr)
    ell=control.scratch.views['l']
    need(rr['fence_trace']==pin.FENCE and bool(t.isfinite(x).all()) and bool(t.isfinite(ell).all())
         and bool((x[:,:,:LIVE]!=0).any()) and not bool((x==replay.c64.SENTINELS['o']).any())
         and not bool((ell==replay.c64.SENTINELS['l']).any()),'original C77/C83 baseline O/L unchanged')
    m=rr['original_strict_metrics']=c83.metrics(t,replay,c83._sample(t,x,anchors),strict,floors[0])
    need(not m['passed'] and m['max_abs']>ABS and all(abs(m['max_abs']-history[k])<=c83.REF_ABS+c83.REF_REL*history[k]
         for k in ('c77_published_abs','c83_original_abs')),'original fenced sampled rejection did not reproduce')
    del x,ell
    first=None
    r['legs']=legs={}
    for mode in LEGS:
        if mode=='poison_tail':
            pk[:,:,LIVE:].fill_(32.)
            pk[:,:,LIVE+1::2].fill_(-32.)
            pk[:,:,LIVE,0].fill_(48.)
            pv[:,:,LIVE:].fill_(-3.)
            pv[:,:,LIVE+1::2].fill_(3.)
            need(bool((pk[:,:,LIVE,0]==48.).all()) and bool((pk[:,:,LIVE+1::2]==-32.).all()) and bool((pv[:,:,LIVE+1::2]==3.).all()),
                 'C95 tail poison not materialized')
        elif mode=='restored':
            pk[:,:,LIVE:].zero_()
            pv[:,:,LIVE:].zero_()
        if mode!='poison_tail':
            need(not bool((pk[:,:,LIVE:]!=0).any()) and not bool((pv[:,:,LIVE:]!=0).any()),'C95 dirty clean/restored tail')
        rr=legs[mode]={}
        control.check()
        t.npu.synchronize()
        start=time.monotonic_ns()
        o,l=attention(t,*qkv,control.auth,rr)
        rr['guarded_attention_wall_s']=(time.monotonic_ns()-start)/1e9
        control.check()
        need(o.numel()==WORDS and l.numel()==H*LIVE and bool((o!=0).any()),'no live original output coverage')
        g=c83._sample(t,o,anchors)
        rr['strict_c77_metrics']=c83.metrics(t,replay,g,strict,floors[0])
        rr['independent_tree_metrics']=c83.metrics(t,replay,g,fixed,floors[1])
        ld=(t.stack([l[0,h,i] for h,i in anchors])-lref).abs()
        rr['lse_sample_max_abs']=float(ld.max())
        rr['lse_sample_violations']=int((ld>(old.LSE_TOL[0]+old.LSE_TOL[1]*lref.abs())).sum())
        first,(od,dl)=_words(t,o,l,first)
        rr.update(full_live_half_word_differences_vs_clean=od,full_live_lse_word_differences_vs_clean=dl)
        rr['passed']=rr['strict_c77_metrics']['passed'] and rr['independent_tree_metrics']['passed'] and rr['lse_sample_violations']==od==dl==0
        del o,l,g,ld
    need(all(row['passed'] for row in legs.values()),'C95 rejected by original strict oracle or full-word repeat/poison/restore gate')
    r['sampled_attention_passed']=True


@contextmanager
def prefix_scope(c,guards,replay,auth,comment,callback,r):
    d=replay.d
    saved=(replay.ROOT,d.CANN_SHA,replay._actual_attention)
    need(saved[:2]==(pin.C70_ROOT,pin.BAD_CANN) and d.CANN_ENV==pin.CANN_ENV==c.SDK/'set_env.sh','wrong historical prefix bindings')
    def check():
        gate=d._json(c.read_small(ROOT/'execution-gate.json',16<<10,private=True))
        need(auth() is True and (gate['run_id'],gate['scope'],gate['start_comment'],gate['lease']['note'],gate['cann_env_sha256'])==
             (RUN,'convrot_ts58_card0_c95','https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-'+comment,'#30:'+PARENT,pin.FULL_CANN)
             and pin.FULL_CANN==guards.CANN==sha(c.read_small(d.CANN_ENV.resolve(strict=True),128<<10)), 'C95 lease or live CANN mismatch')
    check()
    r['private_process_scope']=dict(saved_historical_cann=saved[1],verified_live_cann=pin.FULL_CANN,restored=False)
    replay.ROOT,d.CANN_SHA,replay._actual_attention=ROOT,pin.FULL_CANN,callback
    try:
        yield
        check()
    finally:
        replay.ROOT,d.CANN_SHA,replay._actual_attention=saved
        r['private_process_scope']['restored']=(replay.ROOT,d.CANN_SHA,replay._actual_attention)==saved


def _sources(c):
    need(not os.path.lexists(ROOT/'__pycache__'),'expected a fresh C95 source root')
    for name,p in PINS.items():
        need(sha(c.read_small(ROOT/name,128<<10,private=True))==p,'wrong frozen source '+name)
    replay=importlib.import_module('c70_fenced_decoder_fa')
    for m in (old,old.kernel,old.kernel.c79,c83,pin,wide,replay,replay.d,replay.c64,replay.c58,replay.plain):
        path=Path(m.__file__).resolve(strict=True)
        need(path.parent==ROOT and path.name in PINS,'C95 import outside pinned manifest')
    need((replay.G.shape,replay.G.live,replay.MAX_ABS,replay.MAX_RRMSE,replay.SCALE)==((1,H,N,D),LIVE,ABS,RRMSE,SCALE)
         and replay.d._target.__globals__ is replay.d.__dict__ and replay.measure.__globals__ is replay.__dict__, 'original C77 prefix contract changed')
    return replay


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--diagnostic',required=True,action='store_true')
    ap.parse_args(argv)
    import round43_cases as cases
    import round43_guard as guards
    import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__)
    comment=registration(cases)
    need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong C95 launch intent')
    c.write_new(ROOT/'attempt.json',json.dumps(dict(run_id=RUN,pid=os.getpid())).encode())
    signal.signal(signal.SIGTERM,c.stop_on_term)
    start=time.monotonic_ns()
    r=dict(schema='h3.convrot.c95_decoder_split/v1',run_id=RUN,parent=PARENT,issue_comment=comment,phase='fresh_admission',
           completed=False,disposition='REJECT_OR_INCOMPLETE',new_object_compiled=False,decoder_enrolled=False,
           model_precision_approved=False,model_activations_exported=False,model_weights_loaded=False,denoiser_forwards=0,
           full_clip=False,fa_kernel_pins=None,wall_budget_s=BUDGET,
           timing_scope='guarded synchronized attention wall including packing and coefficient checks, not raw kernel or complete decoder')
    try:
        auth=guards.verified(ROOT,'c95')
        need(auth() is True,'expired before C95 prerequisites')
        r['phase']='frozen_source_and_original_controls'
        replay=_sources(c)
        def receipt(p):
            return c.read_generated(p/'receipt.json',128<<10,root=p)
        artifact,prior=replay.prior_control(receipt(pin.C64_ROOT))
        p70=pin.rejected_control(replay,receipt(pin.C70_ROOT),artifact,prior)
        p77=c83.c77_control(replay,receipt(c83.C77_ROOT),artifact,prior,p70)
        hist=r['original_control_prerequisites']=old.historical(replay,receipt(old.C79_ROOT),receipt(old.C83_ROOT),artifact,prior,p77)
        r['source_sha256']=PINS
        def callback(t,control,q,k,v,row):
            need(r['candidate_synthetic']['passed'] is True,'missing native C95 synthetic gates')
            actual(replay,t,control,q,k,v,row,hist)
        with prefix_scope(c,guards,replay,auth,comment,callback,r):
            replay._private_hf(c)
            so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0'
            need(sha(c.read_small(so,4<<20))==replay.GOMP_SHA,'wrong pinned OpenMP')
            omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL)
            def native(t,npu,p,k,l,lib):
                import numpy as np
                need(t.npu.mem_get_info(0)[0]>=1<<30,'insufficient C95 memory headroom')
                r['phase']='native_reachable_and_analytic_split_witnesses'
                with t.inference_mode(),warnings.catch_warnings():
                    warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*')
                    t.npu.reset_peak_memory_stats(0)
                    synthetic(replay,t,np,auth,r.setdefault('candidate_synthetic',{}))
                    r['synthetic_peak_reserved_bytes']=t.npu.max_memory_reserved(0)
                    need(r['synthetic_peak_reserved_bytes']<=replay.MAX_HBM,'C95 synthetic memory bound')
                    replay.measure(t,npu,lib,c,auth,r,artifact,prior)
                pin._check_synthetic(replay,r,prior)
            c.with_checked_runtime(r.setdefault('runtime',{}),c.SDK.resolve(strict=True),native)
            need(omp is not None and r['runtime']['process_math_modes_restored'] is True and r['original_hook_restored'] is True
                 and r['prefix_restored_to_cpu'] is True and r['first_decoder_attention_passed'] is True
                 and r['decode_stopped_before_attention_return'] is True and r['original_attention_entries']==1,
                 'missing first-prefix stop or restoration')
        need(auth() is True and r['private_process_scope']['restored'] is True and (time.monotonic_ns()-start)/1e9<BUDGET,
             'expired or un-restored C95 worker')
        r.update(completed=True,disposition='PASS_SAMPLED_FIRST_ATTENTION_ONLY',phase='c95_sampled_first_attention_only')
    except (Exception,SystemExit) as exc:
        r.update(error_type=type(exc).__name__,error=str(exc)[:550])
        c.write_new(ROOT/'private-error.txt',traceback.format_exc().encode()[-9000:])
    r['attempt_wall_s']=(time.monotonic_ns()-start)/1e9
    raw=(json.dumps(r,allow_nan=False,sort_keys=True,indent=2)+'\n').encode()
    need(len(raw)<256<<10,'unbounded C95 receipt')
    c.write_new(ROOT/'receipt.json',raw)
    return int(not r['completed'])


if __name__=='__main__':
    raise SystemExit(main())
