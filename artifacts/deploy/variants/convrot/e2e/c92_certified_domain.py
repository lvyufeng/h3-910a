"""C92: same C79 object, arithmetic and absolute pre-centering limit (16384).

No sample, layer-specific override, relaxed tolerance, parameter change or
alternate attention kernel. For each head h and query/key tile pair A,B:
  |dot(Q16_scaled[i],K16[j])| <= sum_d max_{i in A}|Q16[i,d]| max_{j in B}|K16[j,d]|.
This triangle-inequality bound covers *every* query (incl. padding), and all
12990 valid keys. Also bounds every partial sum. Maxima are cheap reductions,
not score matrices. Host arithmetic on extrema alone uses Python integers in
2^-24 units for Half operands, hence 2^-48 for the exact sum. No CPU GEMM or
return of host values to the model. Use a strict positive bound for FTZ on
small Half maxima; the exact live payload used by the raw kernel is unchanged.

FP16 products have <=22 significant bits and are exactly representable in
FP32. For an FP32-accumulating Cube dot in any reduction order, allow even
one round per product, one per addition and 16 extra stages. At most 272 such
rounds on any path. Allow an entire binary32 ulp (2^-23 relative) per stage
and additive 2^-126 per operation for FTZ. For S bounding the sum of absolute
products the absolute computed-dot bound is at most (S+272*2^-126)/
(1-272*2^-23), by the standard product-of-relative-errors inequality. This
is an upper bound on magnitude, not a prediction of the rounding direction.
It assumes C79's frozen true FP16-input, FP32 accumulation (NOT a Half
accumulator); float32 overflow cannot occur when admitted. No geometry or
input rows are dropped. Exact rational comparison with 16384, not a rounded
float comparison. A rejection certificate records the worst tile/head and
bounds BEFORE enqueue. A loose bound is an unresolved diagnostic, not proof
that a mathematical score actually exceeded 16384.

Fresh private C92 case (900s, 1040s margin), separately reviewed
c92-admission.json with 8 exact original pins, only for a later lease. Never
run C89's failed launcher or count its 45-layer prefix as a successful walk.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import ctypes
from fractions import Fraction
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
    from . import c89_primary_join as prev
else:
    import c89_primary_join as prev

core,c,ls,ref,need=prev.core,prev.c,prev.ls,prev.ref,prev.need
RUN='e2e20261210c92';ROOT=core.folder('c92');LIMIT,MARGIN=prev.LIMIT,prev.MARGIN
ADMISSION='c92-admission.json';LIMIT_QK=16384;D=128;TILE=1024;UNIT=1<<24;OPS=272
C89_RUNNER='2ab64274a5efbf431bbdfae356a6845f18d3d6c18110273bdbb722de7bbcb7d8'
C89_FILE='c5746747fb99dec4418fbb621e3bf191c4098639e217339dbb5215f807ad7753'
C89_COMMENT='7584444909'
PINS={**prev.APPROVED_PRIMARY,'c85_gate':'529aae6feb10e23b0cc519dae803d60ce86a1de62f7f97e0c294791f55cb5b00',
      'c85_receipt':'bc3d6757021c6436e3d348eb2d9498a6f4b503d788dd00097d878dcc7d2bb226',
      'c89_gate':'22e251815d0ffa1282002439a1a563a2554ef02a75785334b8109105880a3f7c','c89_receipt':'d94e88993a0bb6e7e55b6328424c4b56b4052843171248d11000d38d2ae3b6bf'}
STOP='1b67ba7e820e126932da1beefe908b1f26b5a1d913c250cd3e7f55d155f9217a'
REPLAY=('index','input_sha256','output_sha256','all_rows_sha256','sample_sha256','reference_sha256','tiles','successful_int8_launches','fa_launches','oracle')


def units(x):
    """Exact dyadic units; floor tiny observed maxima upward to min NORMAL Half.

    max(abs(Half)) cannot round any normal Half value. Even a backend flushing
    all Half subnormals on conversion/reduction cannot understate this envelope.
    """
    f=float(x);need(math.isfinite(f) and 0<=f<=65504 and (f*UNIT).is_integer(),'invalid Half maximum')
    return max(int(f*UNIT),1<<10)


def cube_bound(n):
    need(type(n) is int and n>=0,'invalid absolute-product sum')
    return (Fraction(n,UNIT**2)+Fraction(OPS,1<<126))/(1-Fraction(OPS,1<<23))


def upfloat(bound):
    x=float(bound);return x if Fraction.from_float(x)>=bound else math.nextafter(x,math.inf)


def channel_total(q,k):
    need(len(q)==len(k)==D,'missing channel extrema')
    return sum(units(x)*units(y) for x,y in zip(q,k))


def maxima(bank, live):
    """One head, all channels, target-side max/min selection, only 128 scalars D2H."""
    return bank[:live].abs().float().amax(dim=0).detach().cpu().tolist()


def certify(t,scaled,k,auth,report,*,live):
    need(scaled.shape==k.shape and scaled.ndim==4 and scaled.shape[0]==1 and scaled.shape[-1]==D and
         0<live<=k.shape[2] and scaled.dtype==k.dtype==t.float16 and scaled.device==k.device,'QK bank ABI')
    heads,n=scaled.shape[1:3];need(auth() is True,'expired before domain check')
    # Use C89's exact reduction here, both to reproduce its real stop and to
    # identify which sites need refinement. No FP16 products/sums in the proof.
    qm=float(scaled.abs().amax().item());km=float(k[:,:,:live].abs().amax().item());legacy=qm*km*D
    bound=cube_bound(D*units(qm)*units(km))
    report.update(method='global',limit=LIMIT_QK,legacy_global=legacy,scaled_q_max=qm,live_k_max=km,cube_upper=upfloat(bound),
                  certified=False,extra_extrema_d2h_bytes=0)
    if bound<=LIMIT_QK:
        report['certified']=True;return
    report.update(method='per_head_channel',refined_heads=0)
    # Union over disjoint tile pairs. Refine only heads for which a whole-head
    # certificate was too loose. No [Q,K] products or scores are host inputs.
    best=(-1,None,None,None);coarse=(-1,None);deep_fail=None
    for hd in range(heads):
        need(auth() is True,'expired inside domain proof');qh=scaled[0,hd];kh=k[0,hd]
        q= maxima(qh,n);v=maxima(kh,live);report['extra_extrema_d2h_bytes']+=2*D*4
        s=channel_total(q,v)
        if s>coarse[0]:coarse=(s,hd)
        if cube_bound(s)<=LIMIT_QK:
            if s>best[0]:best=(s,hd,None,None)
            continue
        report['method']='per_head_channel_and_tiles';report['refined_heads']+=1
        qs=[maxima(qh[a:a+TILE],min(TILE,n-a)) for a in range(0,n,TILE)]
        ks=[maxima(kh[a:a+TILE],min(TILE,live-a)) for a in range(0,live,TILE)]
        report['extra_extrema_d2h_bytes']+=(len(qs)+len(ks))*D*4
        for qi,qa in enumerate(qs):
            for ki,ka in enumerate(ks):
                z=channel_total(qa,ka)
                if z>best[0]:best=(z,hd,qi,ki)
        if cube_bound(best[0])>LIMIT_QK:deep_fail=True;break
    z,hd,qi,ki=best;bound=cube_bound(z)
    report.update(cube_upper=upfloat(bound),max_product_sum_units2=str(z),worst_head=hd,query_tile=qi,key_tile=ki,
                  tile_rows=TILE,head_channel_worst_seen=coarse[1],head_channel_upper_seen=upfloat(cube_bound(coarse[0])),
                  examined_heads=heads if deep_fail is None else hd+1,certified=bound<=LIMIT_QK)
    need(report['certified'],'uncertified C79 domain before raw launch: head=%s query_tile=%s key_tile=%s upper=%s limit=16384'%(hd,qi,ki,report['cube_upper']))


def review(data,source_pin):
    need(isinstance(data,bytes) and 0<len(data)<=4096 and core.is_sha(source_pin) and core.h(data)==source_pin,'unbound C92 admission manifest')
    def unique(pairs):
        d=dict(pairs);need(len(d)==len(pairs),'duplicate C92 pin');return d
    v=json.loads(data,object_pairs_hook=unique);need(v==PINS,'missing or changed externally reviewed C92 pins');return v


def registration(cases):
    need('c92' in cases.CASES and cases.CASES['c92'][:3]==('c92_certified_domain',LIMIT,MARGIN),'unregistered C92 or wrong budget')
    files=set(cases.files('c89'))|{ADMISSION,'c92_certified_domain.py'};p=cases.parent('c92');comment=cases.comment('c92')
    need(p in (prev.short.RUN,RUN) and re.fullmatch('[1-9][0-9]+',comment) and
         comment not in {C89_COMMENT,prev.C79_COMMENT,prev.C85_COMMENT} and set(cases.files('c92'))==files,'wrong C92 preregistration')
    return p,comment,files


def prior(raw):
    r=core.original(raw,PINS['c89_receipt']);w=r['walks']['first'];rows=w['layers'];base={k:PINS[k] for k in prev.REQUIRED_PINS}
    need(r['run_id']==prev.RUN and r['completed'] is False and r['actual_full_returns']==r['generation_nfe']==0 and r['reviewed']==base
         and r['phase']=='first' and r['error_type']=='ValueError' and r['error']=='outside C79 verified pre-centering domain' and set(r['walks'])=={'first'}
         and len(rows)==46 and w['fa_launches']==45 and w['projection_tile_calls']==dict.fromkeys(core.lb.OPS,45*13)
         and rows[45]=={'index':45,'input_sha256':STOP} and r['input_live_sha256']==core.PRE,'not the recorded partial C89 stop')
    last=core.PRE
    for i,a in enumerate(rows[:45]):
        need(a['index']==i and a['input_sha256']==last and a['oracle']['passed'] is True and a['successful_int8_launches']==52 and
             a['fa_launches']==1 and a['tiles']==dict.fromkeys(core.lb.OPS,13) and a['score_abs_bound']<=LIMIT_QK,'invalid C89 prefix')
        last=a['output_sha256']
    need(last==STOP,'wrong block45 handoff');return r


def collect(auth):
    import round43_cases as cases
    need(auth() is True,'expired C92 lease');p,issue,files=registration(cases)
    g=json.loads(c.read_small(ROOT/'execution-gate.json',16384,private=True));frozen={**prev.FROZEN,'c89_primary_join.py':C89_RUNNER}
    src=prev.bind_gate(g,'c92',p,issue,frozen);need(set(src)==files,'wrong staged C92 sources')
    # Different private root and a genuinely later (not just relabelled) lease.
    def read(key,name,cap):return c.read_generated(core.folder(key)/name,cap,root=core.folder(key))
    pins=review(c.read_small(ROOT/ADMISSION,4096,private=True),src[ADMISSION]);short=None;first=None
    for key,parent,comment in [('c79','e2e20261210c76',prev.C79_COMMENT),('c85',prev.short.RUN,prev.C85_COMMENT),('c89',prev.short.RUN,C89_COMMENT)]:
        gate=core.original(read(key,'execution-gate.json',16384),pins[key+'_gate']);ss=prev.bind_gate(gate,key,parent,comment,{a:v for a,v in frozen.items() if a in cases.files(key)})
        need(set(ss)==set(cases.files(key)) and all(src[k]==v for k,v in ss.items() if k!='round43_cases.py'),'historical '+key+' sources changed')
        b=read(key,'receipt.json',262144)
        if key=='c79':first=core.check_c79(core.original(b,pins['c79_receipt']),pins)
        elif key=='c85':short=prev.short.for_successor(b,pins['c85_receipt'])
        else:
            from datetime import datetime
            need(datetime.fromisoformat(g['lease']['claimed_at'])>datetime.fromisoformat(gate['lease']['claimed_at']),'requires a fresh lease after the C89 attempt')
            need(ss[prev.ADMISSION]==C89_FILE and prev.review_admission(read('c89',prev.ADMISSION,4096),C89_FILE)=={a:pins[a] for a in prev.REQUIRED_PINS},'original C89 admission changed')
            hist=prior(b)
    # No caller-provided module alias may redirect the validated old walk.
    for module in (prev,core,prev.short,prev.short.old):
        name=Path(module.__file__).name
        need(Path(module.__file__).resolve()==ROOT/name and core.h(c.read_small(ROOT/name,131072,private=True))==frozen[name], 'nonprivate or changed imported '+name)
    need(first==hist['walks']['first']['layers'][0]['layer0_full_live_fa_sha256'] and short['receipt_sha256']==hist['short_stack_separately_qualified']['receipt_sha256'],'wrong primary or short input')
    c51=core.original(read('c51','receipt.json',131072),core.C51);ref.check_plan(c51['packing']);need(c51['completed'] is True and c51['packing']==hist['packing'] and c51['model_times']==hist['model_times'] and c51['head_role_times']==hist['head_clocks'] and c51['head_weight_pins']==hist['head_weight_sha256'],'upstream C51/C89 mismatch')
    need(auth() is True,'expired after originals');return dict(pins=pins,prior=hist,first=first)


class _Primary(core._Primary):
    """C79 scale, packed buffers, object, raw fences, oracle and counts unchanged."""
    def __init__(self,t,npu,lib,handle,guard,admitted,walk):
        super().__init__(t,npu,lib,handle,guard,admitted['first']);self.guard=guard;self.hist=admitted['prior']['walks']['first']['layers'];self.walk=walk;self.checked=0
        self.auth=self.prefix_guard

    def prefix_guard(self):
        need(self.guard() is True,'expired prefix lease')
        rows=self.walk.get('layers',[])
        while self.checked<min(len(rows),45) and 'output_sha256' in rows[self.checked]:
            a=rows[self.checked];b=self.hist[self.checked]
            need(all(a[f]==b[f] for f in REPLAY) and a['domain']['legacy_global']==b['score_abs_bound'] and
                 (self.checked!=0 or a['layer0_full_live_fa_sha256']==b['layer0_full_live_fa_sha256']), 'C89 returned-prefix mismatch at index '+str(self.checked))
            self.checked+=1
        return True

    def call(self,idx,row,q,k,v,*,n_pad):
        import numpy as np
        t=self.t;ng=t.npu
        need(self.auth() and (ng.current_device(),int(ng.current_stream().npu_stream))==(0,self.stream) and n_pad==2 and 'fa_launches' not in row
             and all(x.device==t.device('npu:0') and x.dtype==t.float16 and tuple(x.shape)==core.raw.G.shape and x.is_contiguous() for x in (q,k,v)),'wrong primary site')
        scaled=(q*core.raw.q65.SCALE).contiguous();need(all(bool(x.isfinite().all()) for x in (q,scaled,k,v)),'nonfinite raw/scaled operands (incl masked keys)')
        z=row['domain']={};certify(t,scaled,k,self.guard,z,live=core.L);row['score_abs_bound']=z['cube_upper']
        if idx==45:need(self.checked==45 and row['input_sha256']==STOP and z['legacy_global']>LIMIT_QK and z['method']!='global', 'old first failure was not reproduced')
        for name,x in zip(('q','k','v'),(scaled,k,v)):core.raw.f64.copy_to_nz(x,self.buf[name],core.raw.G)
        del scaled
        self.buf['o'].fill_(float('nan'));self.buf['l'].fill_(float('nan'));trace={}
        args=(self.handle,core.SYMBOL.encode(),32,*(self.buf[n].data_ptr() for n in core.raw.f64.BODY));core.raw.f64.FenceBridge(self.lib,ng.synchronize,args,self.stream,before=True,after=True,trace=trace).fa910a_launch(*args,ctypes.c_void_p(self.stream));ng.synchronize()
        need(trace==dict(pre_torch_fence=True,pre_raw_stream_sync_rc=0,launch_rc=0,post_raw_stream_sync_rc=0),'incomplete C79 raw launch');y=core.raw.f64.torch_unpack(self.buf['o'],core.raw.G)
        need(bool(y.isfinite().all()) and bool(self.buf['l'].isfinite().all()),'nonfinite or incomplete C79 output');row['fa_launches']=1
        if idx==0:
            import hashlib
            hh=hashlib.sha256()
            for head in range(core.H):hh.update(y[0,head,:core.L].detach().cpu().contiguous().numpy())
            need(hh.hexdigest()==self.first_fa,'different qualified C79 layer0');row['layer0_full_live_fa_sha256']=hh.hexdigest()
        gold=core.fixed.fixed(t,q,k,v,core.ANCHORS,core.L,core.raw.q65.SCALE).detach().cpu().contiguous().numpy();got=t.stack([y[0,head,i] for head,i in core.ANCHORS]).detach().cpu().contiguous().numpy()
        m=core.raw.q65.metrics(np,got,gold,'real');row.update(oracle={f:m.get(f) for f in ('words','passed','max_abs','max_row_rrmse','violations','nonfinite','real_row_rrmse_violations')},reference_sha256=core.h(gold),sample_sha256=core.h(got))
        need(m['passed'] and m['words']==len(core.ANCHORS)*D and self.auth(),'independent full-key row oracle failed');return y


def measure(t,npu,lib,auth,accepted,r,deadline):
    need(auth() and accepted==collect(auth) and time.monotonic()+600<deadline,'expired, changed or inadequate C92 admission')
    import conditioning as con
    ls.bp._runtime_guard(t);t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});kw,tags,doc=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,doc);del kw,tags
    hist=accepted['prior'];need(p.receipt()==hist['packing'],'different packed C89 fixture');r.update(packing=p.receipt(),fixture_seed=ref.SEED,walks={})
    with ExitStack() as stack,t.inference_mode(),warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*')
        obj=core.object_for(accepted);_,path=stack.enter_context(c.sealed_kernel_object(obj));handle=lib.fa910a_register(os.fsencode(path),core.SYMBOL.encode());need(bool(handle),'C79 registration failed');del obj
        disp=core._INT8Dispatch(lib);st=stack.enter_context(ls.open_store(t,npu,disp,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False));need(st.stats['full_sha256']==ls.bp.FULL_SHA and st.stats['registrations']==4 and st.stats['marker_count']==200 and st.stats['fills']==[1]*10+[0]*40,'different 10+1 store')
        io=ref._head(st,t,auth);x,md,clocks=core.fixture.fixture(t,p,io);aux=core.fixture.prepare_inputs(t,st,x,md)
        need(list(md['times'])==hist['model_times'] and list(clocks)==hist['head_clocks'] and md['live']==core.L and core.h(md['position_ids'].detach().cpu().contiguous().numpy())==ref.PACK_PINS['fp32_position_sha256'],'clock/key/position mismatch')
        r.update(input_live_sha256=core.PRE,model_times=md['times'],head_clocks=clocks,head_weight_sha256=hist['head_weight_sha256'],memory_before=ls._memory(t,core.lb.workspace_bytes(core.N,core.N),ref.RESERVE,ref.LIMIT));estimate=160.
        op=None
        for i,name in enumerate(('first','repeat')):
            need(auth() and time.monotonic()+(2-i)*estimate+30<deadline,'insufficient time for all preregistered walks');w=r['walks'][name]={};r['phase']=name
            if op is None:op=_Primary(t,npu,lib,handle,auth,accepted,w)
            else:op.walk=w;op.checked=0
            t.npu.reset_peak_memory_stats(0);before=st.stats['h2d_bytes'];begincall=len(disp.calls);start=time.monotonic()
            core.walk(t,st,io,p,x,md,clocks,aux,op,w,dispatch=disp);r['actual_full_returns']+=1
            dt=time.monotonic()-start;w.update(c89_replayed_layers=op.checked,successful_int8_launches=len(disp.calls)-begincall,peak_reserved=t.npu.max_memory_reserved(0),peak_allocated=t.npu.max_memory_allocated(0),h2d_bytes=st.stats['h2d_bytes']-before,audited_pass_wall_s=dt)
            need(w['c89_replayed_layers']==45 and w['successful_int8_launches']==2600 and w['peak_reserved']<=ref.LIMIT and st.stats['fills']==[1]*10+[i+1]*40 and w['h2d_bytes']==40*st.stats['slot_payload_bytes'],'C92 replay/dispatch/transfer/cap mismatch')
            if name=='repeat':
                first=r['walks']['first'];core.compare_walks(first,w);need(all(a['domain']==b['domain'] for a,b in zip(first['layers'],w['layers'])),'same input domain certificate changed')
            estimate=max(estimate,dt)
        r.update(staging=st.stats,successful_int8_launches=len(disp.calls),total_raw_fa_launches=sum(w['fa_launches'] for w in r['walks'].values()));need((r['actual_full_returns'],r['successful_int8_launches'],r['total_raw_fa_launches'])==(2,5200,100),'missing real work')
    need(auth() and time.monotonic()<deadline,'expired during cleanup')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--diagnostic',action='store_true',required=True);p.parse_args();import round43_cases as cases
    from round43_guard import verified
    parent,comment,_=registration(cases);c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',prev.encode(dict(run_id=RUN,pid=os.getpid())));signal.signal(signal.SIGTERM,c.stop_on_term);start=time.monotonic()
    r=dict(run_id=RUN,parent=parent,registration_comment=comment,completed=False,phase='admission',actual_full_returns=0,generation_nfe=0,full_clip=False,compiled=False,cuda_compared=False,production_admitted=False,scope='same C89 fixture twice; C79 domain verified analytically, 26 independent full-key rows/layer; no clip latency or CUDA parity')
    try:
        auth=verified(ROOT,'c92');a=collect(auth);r.update(reviewed=a['pins'],short_stack_separately_qualified=a['prior']['short_stack_separately_qualified'],anchors=core.ANCHORS);so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(core.h(c.read_small(so,4<<20))==ref.OMP,'OMP mismatch');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['runtime']={};c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,a,r,start+LIMIT));need(auth() and r['runtime']['process_math_modes_restored'] is True and time.monotonic()<start+LIMIT,'restoration or lease failure');r.update(completed=True,phase='two_audited_primary_returns')
    except Exception as e:r.update(error_type=type(e).__name__,error=str(e)[:640])
    r['attempt_wall_s']=time.monotonic()-start;b=prev.encode(r);need(len(b)<262144,'oversize bounded C92 receipt');c.write_new(ROOT/'receipt.json',b);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
