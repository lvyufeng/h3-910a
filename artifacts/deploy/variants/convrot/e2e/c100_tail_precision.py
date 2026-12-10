"""C100 source-only two-walk diagnostic; C92/C89 remain rejected/nonterminal.

Case manifest = files(c92) + c100_tail_precision.py + c100-admission.json.
Admission = C92's eight externally reviewed pins plus c92_gate/c92_receipt.
A new C100-specific issue record and live lease with 1200s/1340s required.
Real weights and fixed C51 *synthetic* input. No sampler, AV, speed comparison.

0..44: immutable C92/C79 and exact prefix replay. 45..49: dense all-head
all-valid-key attention, no C79 output in the model. FP16-scaled Q, aligned
wide QK in query/key tiles. A single true global FP32 row max across all key
tiles precedes exp. Accumulate mass and coefficient-error by fixed FP32 tree;
signed hi/lo Half coefficients multiply V in two separate FP32-output cubes
with reduction K<=1024; fixed adjacent-pair FP32 tree across key tiles, then
normalize once and round to Half. Last invalid K/V are NEVER scored, and are
only zero-GEMM-alignment columns after selection of valid K and exp. Every
query including the two pad queries is computed. Fixed partial order is not
proof of device repeatability: require identical full output words on repeat.
The independent reference is never a model backend, even on failing rows.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import time
import warnings

if __package__:
    from . import c92_certified_domain as base, wide_global_attention as wide
else:
    import c92_certified_domain as base, wide_global_attention as wide

core,prev,ls,c,ref,need=base.core,base.prev,base.ls,base.c,base.ref,base.need
RUN='e2e20261210c100';ROOT=core.folder('c100');ADMISSION='c100-admission.json';LIMIT,MARGIN=1200,1340
C92_RUNNER='32304e345bd66a10005dd476bf7f06f6356e56b4293c2c03dd5709a065051bdc'
C92_COMMENT='7585271213';PINS={**base.PINS,'c92_receipt':'33c679193b02b633ccedf760997a666e29dcacf45f6d1000fd89af98d4cd4140','c92_gate':'7bfacd80068210dbc8ede0f40673e923e111a1ef5b1145b243f396d1e5cb3f4f'}
QT,KT=1024,1024
BACKEND='all-heads-all-live-keys-q1024-k1024-dual-signed-half-pv-fp32-tree-v1'
BAD_SAMPLE='13fcdf1117ea17f7583984ff410c554fc10c2f004cb96e5a92f8d5b2dc655593'
GOLD45='4ed6b9da25ae18e18333132787031c4c597068b3843d6cbb63e97d1f77671275'

def registration(cases):
    need('c100' in cases.CASES and cases.CASES['c100'][:3]==('c100_tail_precision',LIMIT,MARGIN),'wrong C100 case/budget')
    parent,comment=cases.parent('c100'),cases.comment('c100');files=set(cases.files('c92'))|{ADMISSION,'c100_tail_precision.py'}
    need(parent in (RUN,base.RUN) and re.fullmatch('[1-9][0-9]+',comment) and comment not in (C92_COMMENT,base.C89_COMMENT,prev.C85_COMMENT,prev.C79_COMMENT) and set(cases.files('c100'))==files,'wrong C100 preregistration');return parent,comment,files

def review(data,source_pin):
    need(type(data) is bytes and len(data)<=4096 and core.is_sha(source_pin) and core.h(data)==source_pin,'unbound C100 admission file')
    def unique(pairs):
        obj=dict(pairs);need(len(obj)==len(pairs),'duplicate C100 approval');return obj
    p=json.loads(data,object_pairs_hook=unique);need(p==PINS,'ten exact external C100 pins required');return p

def prior(blob,c89):
    r=core.original(blob,PINS['c92_receipt']);ws=r['walks'];w=ws['first'];rows=w['layers'];old=c89['walks']['first']['layers']
    need(r['run_id']==r['parent']==base.RUN and r['registration_comment']==C92_COMMENT and not r['completed'] and r['actual_full_returns']==r['generation_nfe']==0 and r['reviewed']==base.PINS and set(ws)=={'first'} and r['error']=='independent full-key row oracle failed' and len(rows)==46 and w['fa_launches']==45 and w['projection_tile_calls']==dict.fromkeys(core.lb.OPS,585),'not original C92 first-walk negative')
    for a,b in zip(rows[:45],old[:45]):need(all(a[f]==b[f] for f in base.REPLAY) and a['domain']['certified'] is True and a['domain']['legacy_global']==b['score_abs_bound'],'C92 prefix differs from C89')
    z=rows[45];need(z['index']==45 and z['input_sha256']==base.STOP and z['fa_launches']==1 and 'output_sha256' not in z and z['domain']['certified'] is True and z['domain']['legacy_global']==75777. and z['domain']['cube_upper']==1372.5199553284467 and z['oracle']['passed'] is False and z['oracle']['violations']==2 and z['oracle']['words']==3328 and z['sample_sha256']==BAD_SAMPLE and z['reference_sha256']==GOLD45,'wrong C92 failed site');return r

def collect(auth):
    import round43_cases as cases
    need(auth() is True,'expired C100 lease');parent,comment,files=registration(cases);g=json.loads(c.read_small(ROOT/'execution-gate.json',16384,private=True))
    frozen={**prev.FROZEN,'c89_primary_join.py':base.C89_RUNNER,'c92_certified_domain.py':C92_RUNNER,'wide_global_attention.py':prev.short.old.SOURCES['wide_global_attention']};src=prev.bind_gate(g,'c100',parent,comment,frozen);need(set(src)==files,'C100 manifest mismatch')
    p=review(c.read_small(ROOT/ADMISSION,4096,private=True),src[ADMISSION]);short=None;hist=None;first=None
    def read(key,name,cap):return c.read_generated(core.folder(key)/name,cap,root=core.folder(key))
    for key,boss,issue in [('c79','e2e20261210c76',prev.C79_COMMENT),('c85',prev.short.RUN,prev.C85_COMMENT),('c89',prev.short.RUN,base.C89_COMMENT),('c92',base.RUN,C92_COMMENT)]:
        og=core.original(read(key,'execution-gate.json',16384),p[key+'_gate']);ss=prev.bind_gate(og,key,boss,issue,{a:v for a,v in frozen.items() if a in cases.files(key)})
        need(set(ss)==set(cases.files(key)) and all(src[k]==v for k,v in ss.items() if k!='round43_cases.py'),'original '+key+' dependencies changed')
        b=read(key,'receipt.json',262144)
        if key=='c79':first=core.check_c79(core.original(b,p['c79_receipt']),p)
        elif key=='c85':short=prev.short.for_successor(b,p['c85_receipt'])
        elif key=='c89':
            need(ss[prev.ADMISSION]==base.C89_FILE and prev.review_admission(read(key,prev.ADMISSION,4096),base.C89_FILE)=={k:p[k] for k in prev.REQUIRED_PINS},'wrong C89 admission');hist=base.prior(b)
        else:
            need(base.review(read(key,base.ADMISSION,4096),ss[base.ADMISSION])==base.PINS,'wrong C92 admission');n=prior(b,hist)
    for mod in (base,prev,core,prev.short,prev.short.old,wide):
        name=Path(mod.__file__).name;need(Path(mod.__file__).resolve()==ROOT/name and core.h(c.read_small(ROOT/name,131072,private=True))==frozen[name], 'wrong private import: '+name)
    b=core.original(read('c51','receipt.json',131072),core.C51);ref.check_plan(b['packing']);need(b['head_weight_pins']==hist['head_weight_sha256']==n['head_weight_sha256'] and b['model_times']==hist['model_times']==n['model_times'] and b['head_role_times']==hist['head_clocks']==n['head_clocks'] and b['packing']==hist['packing']==n['packing'] and short['receipt_sha256']==n['short_stack_separately_qualified']['receipt_sha256'] and first==n['walks']['first']['layers'][0]['layer0_full_live_fa_sha256'] and auth(),'C51/C85/C89/C92 control mismatch')
    return dict(pins=p,prior=hist,negative=n,first=first)


def pair_tree(parts):
    """Left-to-right adjacent pairs, unpaired node carried. FP32 inputs only."""
    need(parts,'empty reduction');z=list(parts)
    while len(z)>1:z=[z[j]+z[j+1] if j+1<len(z) else z[j] for j in range(0,len(z),2)]
    return z[0]

def _chunks(t,k,v,live,kt):
    chunks=[]
    for j in range(0,live,kt):
        n=min(kt,live-j);a=k[j:j+n].contiguous();b=v[j:j+n].contiguous();pad=(-n)%16
        if pad:a=t.nn.functional.pad(a,(0,0,0,pad));b=t.nn.functional.pad(b,(0,0,0,pad))
        chunks.append((a.T.contiguous(),b,n,pad))
    return chunks

def _tile(t,qs,chunks,mm):
    # Score storage at most QT*live FP32 words (one head), not N*N.
    s=[mm(t,qs,kk)[:,:n].contiguous() for kk,_,n,_ in chunks]
    mx=t.stack([z.amax(1) for z in s]).amax(0)[:,None];mass=[];errors=[];nums=[]
    for z,(_,vv,n,pad) in zip(s,chunks):
        e=(z-mx).exp();hi,lo,rem=wide.limbs(t,e)
        mass.append(core.fixed.tree(t,e,1));errors.append(core.fixed.tree(t,rem.abs(),1))
        if pad:hi=t.nn.functional.pad(hi,(0,pad));lo=t.nn.functional.pad(lo,(0,pad))
        # Fixed, bounded K reduction per output partial. Never a single 12990-
        # term PV GEMM: cross-key-block accumulation is explicit and repeat-gated.
        nums.append(mm(t,hi.contiguous(),vv)*(1./wide.S1)+mm(t,lo.contiguous(),vv)*(1./wide.S2))
    den=pair_tree(mass);ratio=pair_tree(errors)*1.001/den
    return pair_tree(nums)/den[:,None],den,ratio

def _dense(t,scaled,k,v,live,auth,row,*,qt,kt,mm):
    need(scaled.shape==k.shape==v.shape and scaled.ndim==4 and scaled.shape[0]==1 and scaled.dtype==k.dtype==v.dtype==t.float16 and scaled.device==k.device==v.device and kt%16==qt%16==0 and qt>0 and kt>0 and 0<live<=k.shape[2],'candidate packet ABI')
    _,hh,n,d=scaled.shape;out=t.empty_like(scaled);checks=[];calls=0;rows=0
    for head in range(hh):
        need(auth() is True,'expired before dense head');chunks=_chunks(t,k[0,head],v[0,head],live,kt);vmax=v[0,head,:live].float().abs().amax();parts=[]
        for i in range(0,n,qt):
            need(auth() is True,'expired before query tile');nr=min(qt,n-i);qs=scaled[0,head,i:i+nr].contiguous();pad=(-nr)%16
            if pad:qs=t.nn.functional.pad(qs,(0,0,0,pad))
            y,den,ratio=_tile(t,qs,chunks,mm);res=y[:nr].half();out[0,head,i:i+nr].copy_(res);d0=den[:nr];r0=ratio[:nr];parts.append(t.stack((r0.amax(),(r0*vmax).amax(),d0.amin(),d0.amax(),res.float().abs().amax())));calls+=3*len(chunks);rows+=nr
        a=t.stack(parts);checks.append(t.stack((a[:,0].amax(),a[:,1].amax(),a[:,2].amin(),a[:,3].amax(),a[:,4].amax())))
        row.update(completed_heads=head+1,submitted_queries=rows,wide_mm_calls=calls)
    a=t.stack(checks);ratio,pv,mn,mx,peak=t.stack((a[:,0].amax(),a[:,1].amax(),a[:,2].amin(),a[:,3].amax(),a[:,4].amax())).cpu().tolist()
    need(all(math.isfinite(f) for f in (ratio,pv,mn,mx,peak)), 'nonfinite dense result');row.update(max_coefficient_error_fraction=ratio,max_coefficient_output_bound=pv,den_min=mn,den_max=mx,max_abs_half_output=peak)
    need(calls==3*hh*math.ceil(n/qt)*math.ceil(live/kt) and rows==hh*n and ratio<=wide.COEFF_L1_REL and pv<=wide.PV_COEFF_ABS and mn>=1.-1e-6 and mx<=live*(1+1e-6),'dense per-row coefficient, denominator or coverage failure');return out


def full_words(x):
    h=hashlib.sha256()
    for head in x[0]:h.update(head.detach().cpu().contiguous().numpy())
    return h.hexdigest()

def quarantine(op,row,q,k,v,hist):
    # Execute exactly C92's failed layer on the actual Q/K/V. That implementation
    # raises BEFORE returning its tensor to this caller. No value from this probe
    # enters output, projections, normalization, or candidate coefficients.
    trial={'index':45,'input_sha256':row['input_sha256']}
    try:base._Primary.call(op,45,trial,q,k,v,n_pad=2)
    except ValueError as e:
        need(str(e)=='independent full-key row oracle failed' and trial==hist,'did not reproduce the specific C92 failing comparison')
    else:raise ValueError('C92 control unexpectedly passed; no tail walk')
    # O is fully overwritten with NaN and then the sealed object output in
    # base._Primary.call. Retain ONLY sampled rows for negative-control statistics.
    z=core.raw.f64.torch_unpack(op.buf['o'],core.raw.G);b=op.t.stack([z[0,h,i] for h,i in core.ANCHORS]).detach().cpu().contiguous().numpy().copy();del z
    need(core.h(b)==BAD_SAMPLE,'wrong actual quarantined sample');row['rejected_control']={k:trial[k] for k in ('domain','sample_sha256','reference_sha256','oracle','fa_launches')};return b


def improvement(np,old,new,refrows):
    need(old.shape==new.shape==refrows.shape and np.isfinite(old).all() and np.isfinite(new).all() and np.isfinite(refrows).all(),'comparison extent/finite')
    g=refrows.astype(np.float64);eo=np.abs(old.astype(np.float64)-g);en=np.abs(new.astype(np.float64)-g);tol=.002+.005*np.abs(g);bad=eo>tol;need(int(bad.sum())==2 and not (en>tol).any() and np.all(en[bad]<eo[bad]),'no genuine improvement at both original violations');return [{'anchor_index':int(i),'channel':int(j),'control_abs':float(eo[i,j]),'candidate_abs':float(en[i,j]),'unchanged_limit':float(tol[i,j])} for i,j in np.argwhere(bad)]


class Hybrid(base._Primary):
    def __init__(self,t,npu,lib,handle,guard,admitted,walk):
        super().__init__(t,npu,lib,handle,guard,admitted,walk);self.neg=admitted['negative']['walks']['first']['layers'];self.check92=0
    def prefix_guard(self):
        super().prefix_guard()
        while self.check92<self.checked:
            i=self.check92;a=self.walk['layers'][i];b=self.neg[i];need(all(a[f]==b[f] for f in (*base.REPLAY,'domain','score_abs_bound')),'C92 prefix changed at '+str(i));self.check92+=1
        return True
    def call(self,idx,row,q,k,v,*,n_pad):
        t=self.t
        if idx<45:
            row['backend']='C79-qualified-prefix';return super().call(idx,row,q,k,v,n_pad=n_pad)
        import numpy as np
        need(45<=idx<50 and self.auth() and self.checked==self.check92==45 and n_pad==2 and 'fa_launches' not in row and int(t.npu.current_stream().npu_stream)==self.stream,'wrong tail boundary')
        need(all(x.shape==core.raw.G.shape and x.device==t.device('npu:0') and x.dtype==t.float16 and x.is_contiguous() and bool(x.isfinite().all()) for x in (q,k,v)),'nonfinite/unqualified K/V or Q bank')
        old=quarantine(self,row,q,k,v,self.neg[45]) if idx==45 else None
        scaled=(q*core.raw.q65.SCALE).contiguous();need(bool(scaled.isfinite().all()),'nonfinite scaled Q');row['backend']=BACKEND;z=row['domain']={};base.certify(t,scaled,k,self.guard,z,live=core.L);row['score_abs_bound']=z['cube_upper']
        if idx==45:need(row['input_sha256']==base.STOP and z==self.neg[45]['domain'],'original tail start/domain changed')
        m=row['dense']={'query_tile':QT,'key_tile':KT,'live_keys':core.L};out=_dense(t,scaled,k,v,core.L,self.guard,m,qt=QT,kt=KT,mm=wide._mm);del scaled;t.npu.synchronize();row['full_attention_all_words_sha256']=full_words(out)
        gold=core.fixed.fixed(t,q,k,v,core.ANCHORS,core.L,core.raw.q65.SCALE).detach().cpu().contiguous().numpy()
        stock=core.raw.q65.reference_rows(t,q,k,v,anchors=core.ANCHORS,live=core.L,scale=core.raw.q65.SCALE).detach().cpu().contiguous().numpy()
        got=t.stack([out[0,h,i] for h,i in core.ANCHORS]).detach().cpu().contiguous().numpy();a=core.raw.q65.metrics(np,got,gold,'real');b=core.raw.q65.metrics(np,got,stock,'real')
        keys=('words','passed','max_abs','max_row_rrmse','violations','nonfinite','real_row_rrmse_violations');row.update(oracle={n:a.get(n) for n in keys},second_oracle={n:b.get(n) for n in keys},reference_sha256=core.h(gold),sample_sha256=core.h(got),secondary_reference_sha256=core.h(stock))
        need(a['passed'] and b['passed'] and a['words']==b['words']==3328 and self.auth(),'corrected output violates independent full-key oracles')
        if idx==45:
            need(core.h(gold)==GOLD45 and old is not None,'changed original mathematical reference');row['improved_failed_components']=improvement(np,old,got,gold)
        # core.walk requires one completed GLOBAL ATTENTION INVOCATION; not a
        # single raw FA kernel. Keep separate actual raw-C79 and wide-cube counts.
        row['fa_launches']=1;return out


def measure(t,npu,lib,auth,a,r,deadline):
    need(auth() and a==collect(auth) and time.monotonic()+850<deadline,'unbound C100 or insufficient two-walk budget')
    import conditioning as con
    ls.bp._runtime_guard(t);t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});wide._runtime(t,auth);dev=t.device('npu:0');r['wide_witness']=wide.witness(t,dev)
    # Test the new multi-key-block path before opening any full model weights.
    q0=t.zeros((16,128),dtype=t.float16);q0[:,0]=1.;k0=t.zeros((32,128),dtype=t.float16);v0=t.zeros_like(k0);k0[0,0]=2.**-13;k0[16,0]=-(2.**-13);v0[0].fill_(4096.);v0[16].fill_(-4096.)
    chunked=_chunks(t,k0.to(dev),v0.to(dev),32,16);wy,wd,wr=_tile(t,q0.to(dev),chunked,wide._mm);need(bool(((wy-.03125).abs()<.0001).all()) and bool((wr<=wide.COEFF_L1_REL).all()) and bool(((wd>31)&(wd<=32)).all()),'real chunked signed-coefficient cancellation witness failed');r['tail_chunk_cancellation_witness']=float(wy[0,0].item());del chunked,wy,wd,wr,q0,k0,v0
    kw,tags,pres=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,pres);del kw,tags;hist=a['negative'];need(p.receipt()==hist['packing'],'changed primary fixture');r.update(walks={},packing=p.receipt(),fixture_seed=ref.SEED)
    with ExitStack() as stack,t.inference_mode(),warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');obj=core.object_for(a);_,path=stack.enter_context(c.sealed_kernel_object(obj));handle=lib.fa910a_register(os.fsencode(path),core.SYMBOL.encode());need(handle,'C79 prefix registration failed');del obj
        disp=core._INT8Dispatch(lib);st=stack.enter_context(ls.open_store(t,npu,disp,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False));need(st.stats['full_sha256']==ls.bp.FULL_SHA and st.stats['registrations']==4 and st.stats['marker_count']==200 and st.stats['fills']==[1]*10+[0]*40,'different 10+1 store');io=ref._head(st,t,auth);x,md,clocks=core.fixture.fixture(t,p,io);aux=core.fixture.prepare_inputs(t,st,x,md)
        need(list(md['times'])==hist['model_times'] and list(clocks)==hist['head_clocks'] and md['live']==core.L and core.h(md['position_ids'].detach().cpu().contiguous().numpy())==ref.PACK_PINS['fp32_position_sha256'],'wrong positions, clocks or keys');r.update(input_live_sha256=core.PRE,model_times=md['times'],head_clocks=clocks,head_weight_sha256=hist['head_weight_sha256'],memory_before=ls._memory(t,core.lb.workspace_bytes(core.N,core.N),ref.RESERVE,ref.LIMIT));estimate=370.;op=None
        for i,name in enumerate(('first','repeat')):
            need(auth() and time.monotonic()+(2-i)*estimate+30<deadline,'insufficient reserved time for remaining complete walks');w=r['walks'][name]={};r['phase']=name
            if op is None:op=Hybrid(t,npu,lib,handle,auth,a,w)
            else:op.walk=w;op.checked=op.check92=0
            before=len(disp.calls);h2d=st.stats['h2d_bytes'];t.npu.reset_peak_memory_stats(0);st0=time.monotonic();core.walk(t,st,io,p,x,md,clocks,aux,op,w,dispatch=disp);r['actual_full_returns']+=1
            dt=time.monotonic()-st0;rows=w['layers'];need([z['backend'] for z in rows]==['C79-qualified-prefix']*45+[BACKEND]*5 and op.checked==op.check92==45,'backend segregation/corrected prefix failed')
            w.update(prefix_layers_replayed=45,c79_model_launches=45,c79_quarantined_launches=sum(z.get('rejected_control',{}).get('fa_launches',0) for z in rows),dense_tail_calls=len(rows[45:]),dense_tail_wide_mm_calls=sum(z['dense']['wide_mm_calls'] for z in rows[45:]),successful_int8_launches=len(disp.calls)-before,h2d_bytes=st.stats['h2d_bytes']-h2d,peak_reserved=t.npu.max_memory_reserved(0),peak_allocated=t.npu.max_memory_allocated(0),audited_pass_wall_s=dt)
            need(w['c79_quarantined_launches']==1 and w['dense_tail_wide_mm_calls']==5*3*core.H*math.ceil(core.N/QT)*math.ceil(core.L/KT) and w['successful_int8_launches']==2600 and w['peak_reserved']<=ref.LIMIT and st.stats['fills']==[1]*10+[i+1]*40 and w['h2d_bytes']==40*st.stats['slot_payload_bytes'],'tail work or allocator/staging gate failed')
            if i:
                earlier=r['walks']['first'];core.compare_walks(earlier,w);need(all(z['domain']==p0['domain'] for z,p0 in zip(rows,earlier['layers'])) and all(z['full_attention_all_words_sha256']==p0['full_attention_all_words_sha256'] for z,p0 in zip(rows[45:],earlier['layers'][45:])),'tail full-word repeat or certificates changed')
            estimate=max(estimate,dt)
        r.update(staging=st.stats,successful_int8_launches=len(disp.calls),total_returning_c79_calls=90,quarantined_c79_calls=2,full_wide_tail_calls=10)
    need(auth() and r['actual_full_returns']==2 and time.monotonic()<deadline,'expired during cleanup')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--diagnostic',action='store_true',required=True);p.parse_args();import round43_cases as cases
    from round43_guard import verified
    parent,comment,_=registration(cases);c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong intent');c.write_new(ROOT/'attempt.json',prev.encode(dict(run_id=RUN,pid=os.getpid())));signal.signal(signal.SIGTERM,c.stop_on_term);start=time.monotonic()
    r=dict(run_id=RUN,parent=parent,registration_comment=comment,phase='gate',completed=False,actual_full_returns=0,generation_nfe=0,full_clip=False,cuda_compared=False,production_admitted=False,compiled=False,scope='two synthetic fixture walks, permanently switch global backend for all outputs of last five layers, full diagnostic audits; fa_launches in each walk represents logical global attention returns, not raw TBE launches')
    try:
        auth=verified(ROOT,'c100');a=collect(auth);r.update(reviewed=a['pins'],short_stack_separately_qualified=a['prior']['short_stack_separately_qualified'],anchors=core.ANCHORS);so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(core.h(c.read_small(so,4<<20))==ref.OMP,'OMP mismatch');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['runtime']={};c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,a,r,start+LIMIT));need(auth() and r['runtime']['process_math_modes_restored'] is True and time.monotonic()<start+LIMIT,'C100 restoration/lease failure');r.update(completed=True,phase='two_corrected_tail_walks')
    except Exception as e:r.update(error_type=type(e).__name__,error=str(e)[:640])
    r['attempt_wall_s']=time.monotonic()-start;b=prev.encode(r);need(len(b)<262144,'oversize C100 receipt');c.write_new(ROOT/'receipt.json',b);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
