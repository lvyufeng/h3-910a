"""C101: larger query tiles and one chunk-major pack for C95 decoder math.

No new TIK object, grouped/out-dtype guessing, long-K PV, cached activations,
or approximate keys. Scope: genuine first native video-decoder attention only.
Admission to later original sites or a complete tile requires separate evidence.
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
import statistics
import time
import traceback
import warnings
from contextlib import contextmanager
from pathlib import Path

if __package__:
    from . import c95_decoder_split as base
else:
    import c95_decoder_split as base

c83, old, pin, wide = base.c83, base.old, base.pin, base.wide
need, sha = base.need, base.sha
H, N, LIVE, D, WORDS = base.H, base.N, base.LIVE, base.D, base.WORDS
ABS, RRMSE, SCALE = base.ABS, base.RRMSE, base.SCALE
Q_TILE, K_CHUNK = 1024, base.K_CHUNK
RUN = 'e2e20261210c101'
PARENT = 'e2e20261210c92'
ROOT = Path('/home/h3-convrot-i8-'+RUN)
C95_ROOT = Path('/home/h3-convrot-i8-e2e20261210c95')
BUDGET, MARGIN = 420, 550
C95_RECEIPT = 'e5f7a7c89f0136095061e91674f742c6341c1b1b89be69248c91656340d38ab5'
PINS = {**base.PINS, 'c95_decoder_split.py': '7a40958bdd5c62bd269b5e92f2aa20e88092e2bcb924251d6346cfde5a59124d'}
MANIFEST = base.MANIFEST | {'c101_decoder_fast.py'}


def registration(cases):
    need('c101' in cases.CASES,'C101 lacks a fresh authorized case')
    files,comment = tuple(cases.files('c101')),cases.comment('c101')
    need(cases.CASES['c101'][:3]==('c101_decoder_fast',BUDGET,MARGIN) and cases.parent('c101')==PARENT
         and len(files)==len(MANIFEST) and set(files)==MANIFEST and re.fullmatch('[1-9][0-9]{0,15}',comment)
         and comment not in (cases.COMMENT,'7585513318')
         and all(comment!=cases.comment(n) for n in cases.CASES if n!='c101'),'wrong C101 source manifest/lease/Issue binding')
    return comment


def history(replay, raw, artifact, prior, earlier):
    need(sha(raw)==C95_RECEIPT,'wrong frozen genuine C95 receipt')
    r=replay.d._json(raw)
    a=r['actual_first_attention']
    need((r['run_id'],r['schema'],r['parent'],r['phase'],r['disposition'])==
         ('e2e20261210c95','h3.convrot.c95_decoder_split/v1',PARENT,'c95_sampled_first_attention_only','PASS_SAMPLED_FIRST_ATTENTION_ONLY')
         and all(r[k] is True for k in ('completed','model_weights_loaded','prefix_restored_to_cpu','original_hook_restored',
                                        'decode_stopped_before_attention_return','first_decoder_attention_passed'))
         and all(r[k] is False for k in ('new_object_compiled','decoder_enrolled','full_clip','model_activations_exported','model_precision_approved'))
         and r['fa_kernel_pins'] is None and r['denoiser_forwards']==0 and r['original_attention_entries']==1
         and r['runtime']['device_scope']=='Ascend910A/physical0' and r['runtime']['process_math_modes_restored'] is True
         and r['private_process_scope']['restored'] is True and r['private_process_scope']['verified_live_cann']==pin.FULL_CANN
         and r['same_object']==dict(artifact,registered_from_sealed_bytes=True)
         and r['source_sha256']==base.PINS and r['original_control_prerequisites']==earlier
         and r['wrapper_sha256']==replay.d.WRAPPER_SHA and r['original_video_weight_sha256']==replay.d.WEIGHTS['video_vae/source/model.safetensors'][1]
         and (r['tile']['shape'],r['tile']['seed'],r['tile']['normalized_input_sha256'])==(list(replay.TILE),replay.SEED,replay.LATENT_SHA),
         'C95 original first-site scope or provenance is unqualified')
    need(a['sampled_attention_passed'] is a['fixed_reference_repeat_exact'] is True and a['reference_violations']==0
         and a['source_qkv_shape']==[1,LIVE,H,D] and a['source_qkv_dtype']=='torch.float16'
         and a['anchors']==[list(x) for x in replay.ANCHORS] and a['checked_live_half_words']==WORDS and a['valid_keys']==LIVE
         and a['nearest_half_floor_exemption'] is False and set(a['legs'])==set(base.LEGS)
         and a['same_worker_original_fenced_clean']['original_strict_metrics']['passed'] is False
         and a['same_worker_original_fenced_clean']['original_strict_metrics']['max_abs']>ABS,
         'C95 native numerical scope is unqualified')
    reach=r['candidate_synthetic']['c88_reachable_d64']
    need(r['candidate_synthetic']['passed'] is reach['passed'] is True and reach['single_half_p_abs']>ABS>=reach['split_p_abs']
         and reach['split_reaches_first_component_grid_floor'] is True,'C95 Half-P negative control absent')
    times=[]
    for name in base.LEGS:
        row=a['legs'][name]
        need(row['passed'] is True and row['full_live_half_word_differences_vs_clean']==row['full_live_lse_word_differences_vs_clean']==0
             and row['query_rows']==H*LIVE and row['qk_cube_calls']==256 and row['pv_cube_calls']==2048
             and row['lse_sample_violations']==0 and all(row[k]['sampled_components']==768 and row[k]['passed'] is True
                 and row[k]['max_abs']<=ABS and row[k]['absolute_limit']==ABS and row[k]['relative_rmse_limit']==RRMSE
                 and row[k]['nearest_half_floor_above_cap']==0 for k in ('strict_c77_metrics','independent_tree_metrics')),
             'C95 prior strict accuracy or full-word gate missing: '+name)
        wall=row['guarded_attention_wall_s']
        need(math.isfinite(wall) and wall>0.,'invalid historical C95 timing')
        times.append(wall)
    pin._check_synthetic(replay,r,prior)
    return dict(c95_receipt_sha256=C95_RECEIPT, historical_attention_wall_s=times,
                timing_not_used_as_baseline=True, actual_live_half_words=WORDS)


def _pack_limbs(t,hi,lo):
    """[key_chunk, hi query rows then lo query rows, key_256]."""
    need(hi.ndim==2 and hi.shape==lo.shape and hi.dtype==lo.dtype==t.float16 and hi.device==lo.device
         and hi.shape[0]%16==0 and 0<hi.shape[1]<=LIVE,'invalid scaled Half probability limbs')
    rows,keys=hi.shape
    chunks=(keys+K_CHUNK-1)//K_CHUNK
    p=t.cat((hi,lo),dim=0)
    extra=chunks*K_CHUNK-keys
    if extra:
        p=t.nn.functional.pad(p,(0,extra))
    return p.reshape(2*rows,chunks,K_CHUNK).transpose(0,1).contiguous()


def _split(t,score,value_chunks,mm):
    need(score.ndim==2 and score.dtype==t.float32 and score.shape[0]%16==0,'expected wide live-only QK')
    mx=score.amax(1,keepdim=True)
    e=(score-mx).exp()
    hi,lo,err=wide.limbs(t,e)
    mass=c83.tree(t,t.stack((e,err.abs()),0),-1)
    den,ae=mass[0,:,None],mass[1,:,None]
    packed=_pack_limbs(t,hi,lo)
    rows=score.shape[0]
    need(packed.shape==(len(value_chunks),2*rows,K_CHUNK),'PV chunk or limb order mismatch')
    numerator=[]
    for p,v in zip(packed.unbind(0),value_chunks,strict=True):
        need(p.is_contiguous() and v.is_contiguous() and v.shape==(K_CHUNK,D),'non-contiguous PV packet')
        dot=mm(t,p,v)
        need(dot.shape==(2*rows,D) and dot.dtype==t.float32 and dot.device==e.device,'lost FP32 PV Cube extent')
        numerator.append(dot[:rows]*(1./wide.S1)+dot[rows:]*(1./wide.S2))
    out=c83.tree(t,t.stack(numerator,dim=-1),-1)/den
    return out,mx+den.log(),(1.001*ae)/den,den,len(numerator)


def _core(t,q,k,v,*,live,authorize,row,mm):
    need(q.ndim==4 and q.shape==k.shape==v.shape and q.shape[0]==1 and q.shape[-1]==D
         and type(live) is int and 0<live<=LIVE and live<=q.shape[2]<=N and 1<=q.shape[1]<=H
         and all(x.device==q.device and x.dtype==t.float16 and x.is_contiguous() and not x.requires_grad for x in (q,k,v))
         and not t.is_autocast_enabled(q.device.type),'wrong C101 Half operand/shape/mode')
    heads=q.shape[1]
    half=t.empty((1,heads,live,D),dtype=t.float16,device=q.device)
    logsum=t.empty((1,heads,live),dtype=t.float32,device=q.device)
    rows=qk=pv=0
    stats=[]
    for h in range(heads):
        need(authorize() is True,'expired before C101 head')
        kt,val=base._kv(t,k[0,h],v[0,h],live)  # fresh, cannot see poisoned alignment
        vals=tuple(x.contiguous() for x in val.split(K_CHUNK,dim=0))
        vmax=val.float().abs().amax()
        for i in range(0,live,Q_TILE):
            n=min(Q_TILE,live-i)
            qs=base._aligned_rows(t,q[0,h,i:i+n]*SCALE,16)
            score=mm(t,qs,kt)[:,:live].contiguous()
            ans,lse,ratio,den,chunks=_split(t,score,vals,mm)
            half[0,h,i:i+n].copy_(ans[:n].half())
            logsum[0,h,i:i+n].copy_(lse[:n,0])
            er=ratio[:n].amax()
            stats.append(t.stack((er,er*vmax,den[:n].amin(),den[:n].amax())))
            rows+=n
            qk+=1
            pv+=chunks
    z=t.stack(stats)
    frac,bound,lo,hi=map(float,(z[:,0].amax(),z[:,1].amax(),z[:,2].amin(),z[:,3].amax()))
    finite=all(map(math.isfinite,(frac,bound,lo,hi))) and bool(t.isfinite(half).all()) and bool(t.isfinite(logsum).all())
    row.update(query_rows=rows,qk_cube_calls=qk,pv_cube_calls=pv,query_tile=Q_TILE,key_pv_chunk=K_CHUNK,
               used_full_live_key_count=live,finite=finite)
    if finite:
        row.update(max_limb_error_fraction=frac,max_component_limb_error_bound=bound,min_denominator=lo,max_denominator=hi)
    tiles=heads*((live+Q_TILE-1)//Q_TILE)
    need(authorize() is True and finite and frac<=wide.COEFF_L1_REL and bound<=wide.PV_COEFF_ABS and 1.<=lo<=hi<=live
         and rows==heads*live and qk==tiles and pv==tiles*((live+K_CHUNK-1)//K_CHUNK),
         'C101 coefficient/finite/exact-key-extent gate failed')
    return half,logsum


def attention(t,q,k,v,authorize,row):
    """Authorized native B,H,physical-N,D input; live B,H,L,D Half plus FP32 LSE."""
    wide._runtime(t,authorize)
    stream=int(t.npu.current_stream().npu_stream)
    need(stream>0 and q.device==t.device('npu:0') and q.ndim==4 and q.shape[2]==N and
         all(bool(t.isfinite(x).all()) for x in (q,k,v)),'wrong native C101 physical inputs/stream')
    out=_core(t,q,k,v,live=LIVE,authorize=authorize,row=row,mm=wide._mm)
    t.npu.synchronize()
    wide._runtime(t,authorize)
    need(int(t.npu.current_stream().npu_stream)==stream,'C101 single native stream changed')
    return out


def _reachable(t,np,dev,auth,r,mm=wide._mm):
    base._reachable_on_device(t,np,dev,auth,r.setdefault('c95_one_half_p_and_split_control',{}),mm=mm)
    q,k,v,ref=base._reachable_np(np)
    qq,kk,vv=(t.from_numpy(a).to(dev) for a in (q,k,v))
    kt,val=base._kv(t,kk,vv,LIVE)
    score=mm(t,qq*SCALE,kt)[:,:LIVE].contiguous()
    x,l,ratio,den,n=_split(t,score,val.split(K_CHUNK),mm)
    o=x.half()
    expect=t.from_numpy(ref.astype(np.float32)).to(dev).expand_as(o)
    floor=c83.half_floor(t,expect)
    err=(o.float()-expect).abs()
    r.update(max_abs=float(err.max()),first_component_floor=float(floor[0,0]),covered_words=o.numel(),cube_pv_chunks=n,
             reaches_first_component_floor=bool((err[:,0]==floor[:,0]).all()))
    need(r['max_abs']<=ABS and r['reaches_first_component_floor'] and bool((o[:,0]==.0653076171875).all())
         and float(ratio.max())<=wide.COEFF_L1_REL and 1.<=float(den.min()) and bool(t.isfinite(l).all()),
         'C101 packed split fails the reachable Half-P witness')
    r['passed']=True


def synthetic(replay,t,np,auth,r):
    c58=replay.c58
    g=c58.Geometry(N,LIVE,2,D)
    dev=t.device('npu:0')
    r['wide_cube']=wide.witness(t,dev)
    _reachable(t,np,dev,auth,r.setdefault('reachable',{}))
    names=('uniform','two_population','boundary','boundary_clean_duplicate','boundary_neutral','poison_tail','boundary_repeat')
    need(tuple(n for n in names if n!='boundary_clean_duplicate')==c58.CASES,'original fixture set differs')
    first=boundary=None
    rows=r['analytic']={}
    for name in names:
        fixture='boundary' if name=='boundary_clean_duplicate' else name
        qkv=tuple(t.from_numpy(x).to(dev) for x in c58.fixture(np,fixture,g))
        row=rows[name]={}
        o,l=attention(t,*qkv,auth,row)
        host=np.zeros(g.shape,np.float16)
        host[:,:,:LIVE]=o.detach().cpu().numpy()  # synthetic fixture only
        y=c58.inspect_output(np,fixture,host,row,g)
        want_l=old._fixture_lse(np,base.types_for_lse(g,c58),fixture)[:,:LIVE]
        delta=np.abs(l[0].detach().cpu().numpy()-want_l)
        need(np.isfinite(delta).all(),'nonfinite analytic LSE')
        row['lse_max_abs']=float(delta.max())
        need((delta<=old.LSE_TOL[0]+old.LSE_TOL[1]*abs(want_l)).all(),'C101 analytic LSE gate failed')
        if name=='boundary':
            first,_=base._words(t,o,l,None)
            boundary=y.copy()
        elif name=='boundary_neutral':
            e=row['boundary_effect']=c58.boundary_effect(np,boundary,y,g)
            need(e['positive_query_min_abs_delta']>=.65 and e['negative_query_max_abs_delta']<=2*ABS,'C101 loses last valid key')
        elif name in ('boundary_clean_duplicate','poison_tail','boundary_repeat'):
            _,w=base._words(t,o,l,first)
            row['word_differences_vs_boundary']=w
            need(w==(0,0),'C101 synthetic full-word instability')
        row['passed']=True
    r['passed']=True


def _references(replay,t,qkv,r):
    a=replay.ANCHORS
    strict=replay.vector_reference(t,*qkv)
    tree=c83.tree_reference(t,*qkv,a,LIVE)
    duplicate=c83.tree_reference(t,*qkv,a,LIVE)
    lref=old._lse_references(t,qkv[0],qkv[1],a)
    delta=(strict-tree).abs()
    r.update(compared_components=tree.numel(),absolute_limit=ABS,relative_rmse_limit=RRMSE,nearest_half_floor_exemption=False,
             fixed_repeat_exact=bool(t.equal(tree.view(t.int32),duplicate.view(t.int32))),agreement_max_abs=float(delta.max()),
             violations=int((delta>(c83.REF_ABS+c83.REF_REL*strict.abs())).sum()))
    need(r['fixed_repeat_exact'] and r['violations']==0 and tree.shape==(12,D)
         and bool(t.isfinite(tree).all()) and bool(t.isfinite(lref).all()),'independent C101 site references disagreed')
    return strict,tree,c83.half_floor(t,strict),c83.half_floor(t,tree),lref


def _score(replay,t,o,l,refs,r):
    strict,tree,s_floor,t_floor,lref=refs
    a=replay.ANCHORS
    need(o.shape==(1,LIVE,H,D) and o.dtype==t.float16 and o.is_contiguous() and o.numel()==WORDS and
         l.shape==(1,H,LIVE) and l.dtype==t.float32 and l.device==o.device and bool((o!=0).any()),
         'original decoder attention writeback shape or coverage changed')
    y=t.stack([o[0,i,h] for h,i in a])
    r['strict_c77_metrics']=c83.metrics(t,replay,y,strict,s_floor)
    r['independent_tree_metrics']=c83.metrics(t,replay,y,tree,t_floor)
    d=(t.stack([l[0,h,i] for h,i in a])-lref).abs()
    r.update(lse_max_abs=float(d.max()),lse_violations=int((d>(old.LSE_TOL[0]+old.LSE_TOL[1]*lref.abs())).sum()))
    return (r['strict_c77_metrics']['passed'] and r['independent_tree_metrics']['passed'] and r['lse_violations']==0)


def _qualified_site(replay,t,q,k,v,authorize,r):
    wide._runtime(t,authorize)
    qkv=replay._padded(t,q,k,v,t.device('npu:0'))
    pq,pk,pv=qkv
    refs=_references(replay,t,qkv,r.setdefault('reference',{}))
    first=answer=None
    legs=r['legs']={}
    for mode in base.LEGS:
        if mode=='poison_tail':
            pk[:,:,LIVE:].fill_(32.); pk[:,:,LIVE+1::2].fill_(-32.); pk[:,:,LIVE,0].fill_(48.)
            pv[:,:,LIVE:].fill_(-3.); pv[:,:,LIVE+1::2].fill_(3.)
            need(bool((pk[:,:,LIVE,0]==48.).all()) and bool((pk[:,:,LIVE+1::2]==-32.).all())
                 and bool((pv[:,:,LIVE+1::2]==3.).all()),'real C101 poison not materialized')
        elif mode=='restored':
            pk[:,:,LIVE:].zero_(); pv[:,:,LIVE:].zero_()
        if mode!='poison_tail':
            need(not bool((pk[:,:,LIVE:]!=0).any()) and not bool((pv[:,:,LIVE:]!=0).any()),'real C101 tail not clean')
        row=legs[mode]={}
        o,l=attention(t,pq,pk,pv,authorize,row)
        src=o.transpose(1,2).contiguous()
        good=_score(replay,t,src,l,refs,row)
        first,(od,ld)=base._words(t,src,l,first)
        if mode=='clean':
            answer=src
        row.update(full_live_half_word_differences_vs_clean=od,full_live_lse_word_differences_vs_clean=ld,passed=good and od==ld==0)
    need(all(x['passed'] for x in legs.values()) and authorize() is True,'C101 site failed strict or full-word gate')
    r.update(sampled_attention_passed=True,checked_live_half_words=WORDS,checked_live_lse_words=H*LIVE,source_output_shape=list(answer.shape))
    return answer,first,refs


def qualify_site(replay,t,q,k,v,*,authorize,report):
    """Future diagnostic hook core: one site's contiguous B,L,H,D Half result.

    Caller must have independent scope for the exact original native site and
    math runtime. Every new site checks its own two oracles and repeat/poison;
    no historical or previous-block clearance. No model registration here.
    """
    return _qualified_site(replay,t,q,k,v,authorize,report)[0]


def _paired(replay,t,qkv,auth,fast_words,refs,r):
    results=[]
    base_words=None
    for _ in range(3):
        trial={}
        for tag,fn in (('c95_before',base.attention),('c101',attention),('c95_restored',base.attention)):
            need(auth() is True,'expired before paired C101 timing')
            row={}
            t.npu.synchronize()
            start=time.monotonic_ns()
            inputs=replay._padded(t,*qkv,t.device('npu:0'))
            x,l=fn(t,*inputs,auth,row)
            o=x.transpose(1,2).contiguous()
            t.npu.synchronize()
            seconds=(time.monotonic_ns()-start)/1e9
            need(math.isfinite(seconds) and seconds>0.,'invalid guarded attention timing')
            need(_score(replay,t,o,l,refs,{}),'timed real leg failed unchanged numeric gate')
            if tag=='c101':
                need(base._words(t,o,l,fast_words)[1]==(0,0),'timed C101 output changed')
            else:
                base_words,d=base._words(t,o,l,base_words)
                need(d==(0,0),'C95 preceding/restored timing output changed')
            trial[tag+'_s']=seconds
            del inputs,x,l,o
        trial['c95_mean_flanks_s']=(trial['c95_before_s']+trial['c95_restored_s'])/2
        trial['observed_ratio']=trial['c95_mean_flanks_s']/trial['c101_s']
        results.append(trial)
    median=statistics.median(x['observed_ratio'] for x in results)
    r.update(trials=results,median_observed_ratio=median,c95_median_flank_s=statistics.median(x['c95_mean_flanks_s'] for x in results),
             c101_median_s=statistics.median(x['c101_s'] for x in results),faster_in_all_three=all(x['observed_ratio']>1. for x in results),
             raw_kernel_timing=None,scope='Same source Q/K/V, C95/C101/C95 synchronized wall incl source packing, scale, math, guard, and Half ABI unpack; no reference/word comparison inside clock or raw kernel/full decode timing')


@contextmanager
def _scope(c,guards,replay,auth,comment,callback,r):
    d=replay.d
    saved=(replay.ROOT,d.CANN_SHA,replay._actual_attention)
    need(saved[:2]==(pin.C70_ROOT,pin.BAD_CANN) and d.CANN_ENV==pin.CANN_ENV==c.SDK/'set_env.sh','original prefix pin drift')
    def verify():
        gate=d._json(c.read_small(ROOT/'execution-gate.json',16<<10,private=True))
        need(auth() is True and (gate['run_id'],gate['scope'],gate['start_comment'],gate['lease']['note'],gate['cann_env_sha256'])==
             (RUN,'convrot_ts58_card0_c101','https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-'+comment,'#30:'+PARENT,pin.FULL_CANN)
             and guards.CANN==pin.FULL_CANN==sha(c.read_small(d.CANN_ENV.resolve(strict=True),128<<10)), 'C101 live gate/CANN mismatch')
    verify()
    r['private_prefix_scope']=dict(restored=False,verified_live_cann=pin.FULL_CANN)
    replay.ROOT,d.CANN_SHA,replay._actual_attention=ROOT,pin.FULL_CANN,callback
    try:
        yield
        verify()
    finally:
        replay.ROOT,d.CANN_SHA,replay._actual_attention=saved
        r['private_prefix_scope']['restored']=(replay.ROOT,d.CANN_SHA,replay._actual_attention)==saved


def _sources(c):
    need(not os.path.lexists(ROOT/'__pycache__'),'C101 private source worker not fresh')
    for name,p in PINS.items():
        need(sha(c.read_small(ROOT/name,128<<10,private=True))==p,'wrong frozen source: '+name)
    replay=importlib.import_module('c70_fenced_decoder_fa')
    for mod in (base,old,old.kernel,old.kernel.c79,c83,pin,wide,replay,replay.d,replay.c64,replay.c58,replay.plain):
        path=Path(mod.__file__).resolve(strict=True)
        need(path.parent==ROOT and path.name in PINS,'C101 loaded source outside frozen manifest')
    need((replay.G.shape,replay.G.live,replay.SCALE,replay.MAX_ABS,replay.MAX_RRMSE)==((1,H,N,D),LIVE,SCALE,ABS,RRMSE)
         and replay.d._target.__globals__ is replay.d.__dict__ and replay.measure.__globals__ is replay.__dict__, 'original first-site ABI changed')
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
    need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong C101 one-shot intent')
    c.write_new(ROOT/'attempt.json',json.dumps(dict(run_id=RUN,pid=os.getpid())).encode())
    signal.signal(signal.SIGTERM,c.stop_on_term)
    start=time.monotonic_ns()
    r=dict(schema='h3.convrot.c101_decoder_fast/v1',run_id=RUN,parent=PARENT,issue_comment=comment,phase='admission',
           completed=False,disposition='REJECT_OR_INCOMPLETE',wall_budget_s=BUDGET,decoder_enrolled=False,full_clip=False,
           model_precision_approved=False,new_object_compiled=False,model_activations_exported=False,model_weights_loaded=False,
           fa_kernel_pins=None,denoiser_forwards=0)
    try:
        auth=guards.verified(ROOT,'c101')
        need(auth() is True,'unadmitted C101')
        r['phase']='verify_frozen_scope_and_c95_evidence'
        replay=_sources(c)
        def read_receipt(root):
            return c.read_generated(root/'receipt.json',128<<10,root=root)
        artifact,prior=replay.prior_control(read_receipt(pin.C64_ROOT))
        x70=pin.rejected_control(replay,read_receipt(pin.C70_ROOT),artifact,prior)
        x77=c83.c77_control(replay,read_receipt(c83.C77_ROOT),artifact,prior,x70)
        earlier=old.historical(replay,read_receipt(old.C79_ROOT),read_receipt(old.C83_ROOT),artifact,prior,x77)
        r['history']=history(replay,read_receipt(C95_ROOT),artifact,prior,earlier)
        r['source_sha256']=PINS
        def callback(t,control,q,k,v,row):
            need(r['candidate_synthetic']['passed'] is True,'missing C101 synthetic admission')
            base.actual(replay,t,control,q,k,v,row.setdefault('same_worker_exact_c95',{}),earlier)
            r['phase']='c101_original_first_attention_oracles'
            _,words,refs=_qualified_site(replay,t,q,k,v,auth,row.setdefault('c101',{}))
            need(t.npu.max_memory_reserved(0)<=replay.MAX_HBM,'C101 original site memory cap')
            r['phase']='c101_paired_guarded_wall'
            _paired(replay,t,(q,k,v),auth,words,refs,row.setdefault('timing',{}))
            row['sampled_attention_passed']=True  # C70 exits before this hook can return O
        with _scope(c,guards,replay,auth,comment,callback,r):
            replay._private_hf(c)
            so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0'
            need(sha(c.read_small(so,4<<20))==replay.GOMP_SHA,'OMP pin changed')
            omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL)
            def native(t,npu,p,k,l,lib):
                import numpy as np
                need(t.npu.mem_get_info(0)[0]>=1<<30,'insufficient C101 memory headroom')
                r['phase']='c101_native_synthetic_witnesses'
                with t.inference_mode(),warnings.catch_warnings():
                    warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*')
                    t.npu.reset_peak_memory_stats(0)
                    synthetic(replay,t,np,auth,r.setdefault('candidate_synthetic',{}))
                    r['candidate_synthetic_peak_reserved_bytes']=t.npu.max_memory_reserved(0)
                    need(r['candidate_synthetic_peak_reserved_bytes']<=replay.MAX_HBM,'C101 synthetic memory cap')
                    replay.measure(t,npu,lib,c,auth,r,artifact,prior)
                pin._check_synthetic(replay,r,prior)
            c.with_checked_runtime(r.setdefault('runtime',{}),c.SDK.resolve(strict=True),native)
            need(omp is not None and r['runtime']['process_math_modes_restored'] is True and r['first_decoder_attention_passed'] is True
                 and r['original_hook_restored'] and r['prefix_restored_to_cpu'] and r['decode_stopped_before_attention_return']
                 and r['original_attention_entries']==1,'C101 original decoder boundary/restoration incomplete')
        need(auth() is True and r['private_prefix_scope']['restored'] is True and (time.monotonic_ns()-start)/1e9<BUDGET,'expiry or restoration failure')
        r.update(completed=True,disposition='PASS_SAMPLED_FIRST_ATTENTION_ONLY',phase='c101_sampled_first_attention_only')
    except (Exception,SystemExit) as e:
        r.update(error_type=type(e).__name__,error=str(e)[:550])
        c.write_new(ROOT/'private-error.txt',traceback.format_exc().encode()[-9000:])
    r['attempt_wall_s']=(time.monotonic_ns()-start)/1e9
    raw=(json.dumps(r,allow_nan=False,sort_keys=True,indent=2)+'\n').encode()
    need(len(raw)<256<<10,'unbounded C101 receipt')
    c.write_new(ROOT/'receipt.json',raw)
    return int(not r['completed'])


if __name__=='__main__':
    raise SystemExit(main())
