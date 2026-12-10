"""C89: independent C85-short + C79-primary gate, immutable C80 walk math.

Only for a fresh, separately preregistered C89 root/lease (900 s; 1040 s
minimum handoff). Stage exactly files(c79) U files(c85) U {c80_corrected_stack.py,
c89_primary_join.py,c89-admission.json}. The JSON contains six EXTERNALLY
reviewed byte digests: c79_gate, c79_receipt, c79_object, c79_metadata,
c85_gate, c85_receipt. Never create/recover this manifest from on-target files.
A missing digest or a failed C85 stops before model load/kernel registration.

C85 independently qualifies only the 1001-key fixture, not an alternative FA
for the primary shape. C82 is a negative control. C89 does not invoke or
modify C80's entrypoint, short-stack validator or admission globals. It reuses
its audited numerical walks, oracle, raw FA and actual INT8 dispatch counter.
No clip generation, warm-service benchmark or inference parity claim.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import ctypes
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
import warnings

if __package__:
    from . import c80_corrected_stack as core, c85_compensated_short as short
else:
    import c80_corrected_stack as core, c85_compensated_short as short

c, ref, ls, need = core.c, core.ref, core.ls, core.need
RUN = 'e2e20261210c89'
ROOT = core.folder('c89')
LIMIT, MARGIN = 900, 1040
ADMISSION = 'c89-admission.json'
APPROVED_PRIMARY = {
    'c79_receipt': 'bd41602d077765db9cec3a5a6998918b6ed9c386d9034e318c6599fc63526299',
    'c79_gate': 'c00b7033c23df98ec1f49d37d7816b59a439598b6b39449cfe2a241546e33ba9',
    'c79_object': '75c505d4154c96153771fa581d6b93461fd2ee8d08fb9fece2b5939929cd06a1',
    'c79_metadata': 'aebf85ee03b2a780c8ffd2a94089547b2c11fc5914fd24f31dde384e3d5d57c5',
}
REQUIRED_PINS = frozenset(APPROVED_PRIMARY) | {'c85_receipt', 'c85_gate'}
FROZEN = {
    'c80_corrected_stack.py':'bcbcd454fede366229d10cee6284b5c8f865ec544217bcbe1fcb47bba7a29e73',
    'c85_compensated_short.py':'ed84d5e33c1c9161894efe02596eab655b49ce9bc1fd5977266ff04d895cc2d3',
    'c82_small_stack.py':core.C82_VALIDATOR,
    'c79_centered_fa.py':core.C79_RUNNER,
    'c79_tik_softmax.py':core.C79_SOFTMAX,
}
SUFFIX = {'c80_corrected_stack.py', 'c89_primary_join.py', ADMISSION}
C79_COMMENT = '7582343517'
C85_COMMENT = '7584226907'


def encode(v):
    return (json.dumps(v, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n').encode()


def review_admission(b, source_pin):
    need(isinstance(b,bytes) and 0<len(b)<=4096 and core.is_sha(source_pin) and core.h(b)==source_pin,
         'HOLD: admission bytes not bound to reviewed C89 gate')
    def unique(pairs):
        d=dict(pairs);need(len(d)==len(pairs),'duplicate admission field');return d
    a=json.loads(b,object_pairs_hook=unique)
    need(isinstance(a,dict) and set(a)==REQUIRED_PINS and all(core.is_sha(x) for x in a.values())
         and len(set(a.values()))==6, 'HOLD: exactly six distinct external C79/C85 digests required')
    need(all(a[k]==v for k,v in APPROVED_PRIMARY.items()),'different C79 qualification, metadata or object')
    need(a['c85_receipt'] not in (short.PRIOR,core.C75,core.C51), 'C82/C75/C51 cannot replace C85')
    return a


def registration(cases):
    need('c89' in cases.CASES and cases.CASES['c89'][:3]==('c89_primary_join',LIMIT,MARGIN), 'C89 not registered with 900s / 1040s budget')
    comment=cases.comment('c89');parent=cases.parent('c89');files=set(cases.files('c79')) | set(cases.files('c85')) | SUFFIX
    need(isinstance(comment,str) and re.fullmatch(r'[1-9][0-9]+',comment) and comment not in (C79_COMMENT,C85_COMMENT)
         and parent in (RUN,short.RUN) and set(cases.files('c89'))==files and not (set(FROZEN)-files),
         'missing distinct C89 preregistration or full source/admission manifest')
    return parent,comment,files


def bind_gate(g,key,parent,comment,required):
    src=core.check_gate(g,key)
    need(g['lease']['note']=='#30:'+parent and g['start_comment']=='https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-'+comment,
         'different '+key+' preregistration/lease binding')
    need(all(src.get(name)==pin for name,pin in required.items()),'source drift in '+key+' gate')
    return src


def collect_prereqs(auth):
    """No Torch/device interaction. Recheck both historical gates and receipts."""
    import round43_cases as cases
    need(auth() is True, 'expired C89 lease')
    parent,comment,files=registration(cases)
    g=json.loads(c.read_small(ROOT/'execution-gate.json',16384,private=True))
    src=bind_gate(g,'c89',parent,comment,FROZEN)
    need(set(src)==files, 'different C89 source/admission manifest')
    for mod in (core,short,short.old):
        name=Path(mod.__file__).name
        need(Path(mod.__file__).resolve()==ROOT/name and core.h(c.read_small(ROOT/name,131072,private=True))==FROZEN[name], 'wrong local '+name)
    pins=review_admission(c.read_small(ROOT/ADMISSION,4096,private=True),src[ADMISSION]);reviewed={}
    for name,base,issue,extent in [('c79','e2e20261210c76',C79_COMMENT,131072),('c85',short.RUN,C85_COMMENT,262144)]:
        oldroot=core.folder(name)
        gate=core.original(c.read_generated(oldroot/'execution-gate.json',16384,root=oldroot),pins[name+'_gate'])
        oldsrc=bind_gate(gate,name,base,issue,{k:v for k,v in FROZEN.items() if k in cases.files(name)})
        need(set(oldsrc)==set(cases.files(name)), 'unexpected original '+name+' source inventory')
        # The case registry changed for C89. No numeric dependency may change.
        need(all(src[k]==v for k,v in oldsrc.items() if k!='round43_cases.py'), 'C89 dependencies do not reproduce '+name)
        body=c.read_generated(oldroot/'receipt.json',extent,root=oldroot)
        if name=='c79':
            reviewed['layer0_fa']=core.check_c79(core.original(body,pins['c79_receipt']),pins)
        else:
            ans=short.for_successor(body,pins['c85_receipt'])
            need(ans['run_id']==short.RUN and ans['receipt_sha256']==pins['c85_receipt'] and ans['prior_rejected_sha256']==short.PRIOR
                 and len(ans['layer_live_sha256'])==50 and ans['sources']['c85_compensated_short']==FROZEN['c85_compensated_short.py'],
                 'incomplete independent short-stack C85 original')
            reviewed['short_gate']={k:ans[k] for k in ('run_id','receipt_sha256','prior_rejected_sha256','fixture_input_sha256','final_live_sha256',
                                                      'final_all_sha256','backend','legacy_split_components_total')}
    b=core.original(c.read_generated(ref.ROOT/'receipt.json',131072,root=ref.ROOT),core.C51);ref.check_plan(b['packing'])
    need(b['completed'] is True and b['fixture_seed']==ref.SEED and b['staging']['full_sha256']==ls.bp.FULL_SHA
         and b['full_forward']['backbone']['first_stations']['input']==core.PRE and b['head_weight_pins']=={k:v[2] for k,v in ref.dit.PINS.items()},
         'different pre-attention C51 fixture')
    reviewed.update({k:b[k] for k in ('packing','head_weight_pins','model_times','head_role_times')})
    need(auth() is True, 'expired during admission');return dict(pins=pins, **reviewed)


def measure(t,npu,lib,auth,admitted,r,deadline):
    # A caller-supplied summary cannot launch a walk. Re-read the private, source-
    # pinned admission and execute the unchanged C85 validator inside this worker.
    need(auth() is True and admitted==collect_prereqs(auth), 'unbound or changed C89 admission')
    import conditioning as con
    need(time.monotonic()+600<deadline,'insufficient time for both 50-layer returns')
    ls.bp._runtime_guard(t);t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'})
    kw,tags,pres=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,pres);del kw,tags
    need(p.receipt()==admitted['packing'],'wrong C51 primary packing');r['packing']=p.receipt()
    with ExitStack() as ctx, t.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*')
        obj=core.object_for(admitted);_,path=ctx.enter_context(c.sealed_kernel_object(obj))
        handle=lib.fa910a_register(os.fsencode(path),core.SYMBOL.encode());need(bool(handle),'sealed C79 registration failed');del obj
        dispatch=core._INT8Dispatch(lib)
        st=ctx.enter_context(ls.open_store(t,npu,dispatch,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False))
        need(st.stats['full_sha256']==ls.bp.FULL_SHA and st.stats['registrations']==4 and st.stats['marker_count']==200
             and st.stats['fills']==[1]*10+[0]*40,'wrong original INT8 10+1 resident store')
        io=ref._head(st,t,auth);x,meta,clocks=core.fixture.fixture(t,p,io);aux=core.fixture.prepare_inputs(t,st,x,meta)
        need(list(meta['times'])==admitted['model_times'] and list(clocks)==admitted['head_role_times'] and meta['live']==core.L
             and core.h(meta['position_ids'].detach().cpu().contiguous().numpy())==ref.PACK_PINS['fp32_position_sha256'], 'wrong fixture clocks, keys or positions')
        r.update(input_live_sha256=core.PRE,model_times=meta['times'],head_clocks=clocks,head_weight_sha256=admitted['head_weight_pins'],
                 memory_before=ls._memory(t,core.lb.workspace_bytes(core.N,core.N),ref.RESERVE,ref.LIMIT),walks={})
        op=core._Primary(t,npu,lib,handle,auth,admitted['layer0_fa']);estimate=160.
        for i,name in enumerate(('first','repeat')):
            need(auth() is True and time.monotonic()+(2-i)*estimate+30<deadline,'inadequate budget for all remaining walks')
            r['phase']=name;w=r['walks'][name]={};before=st.stats['h2d_bytes'];prev=len(dispatch.calls);t.npu.reset_peak_memory_stats(0);start=time.monotonic()
            core.walk(t,st,io,p,x,meta,clocks,aux,op,w,dispatch=dispatch);r['actual_full_returns']+=1
            elapsed=time.monotonic()-start;w.update(audited_pass_wall_s=elapsed,successful_int8_launches=len(dispatch.calls)-prev,
                peak_allocated=t.npu.max_memory_allocated(0),peak_reserved=t.npu.max_memory_reserved(0),h2d_bytes=st.stats['h2d_bytes']-before)
            need(w['successful_int8_launches']==2600 and w['peak_reserved']<=ref.LIMIT and st.stats['fills']==[1]*10+[i+1]*40
                 and w['h2d_bytes']==40*st.stats['slot_payload_bytes'], 'INT8 dispatch/HBM/staging mismatch')
            if name=='repeat':core.compare_walks(r['walks']['first'],w)
            estimate=max(estimate,elapsed)
        r.update(staging=st.stats,successful_int8_launches=len(dispatch.calls),total_raw_fa_launches=sum(w['fa_launches'] for w in r['walks'].values()))
        need((r['actual_full_returns'],r['successful_int8_launches'],r['total_raw_fa_launches'])==(2,5200,100),'incomplete true dispatch coverage')
    need(auth() is True and time.monotonic()<deadline,'expired during cleanup')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--diagnostic',action='store_true',required=True);p.parse_args()
    import round43_cases as cases
    from round43_guard import verified
    parent,comment,_=registration(cases);c.check_private_runtime_root(ROOT,__file__)
    need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker')
    c.write_new(ROOT/'attempt.json',encode(dict(run_id=RUN,pid=os.getpid())));signal.signal(signal.SIGTERM,c.stop_on_term);start=time.monotonic()
    r=dict(run_id=RUN,parent=parent,registration_comment=comment,completed=False,phase='admission',actual_full_returns=0,generation_nfe=0,
           production_admitted=False,cuda_compared=False,full_clip=False,compiled=False,scope='C51 synthetic post-refiner/media, same immutable input twice; audited full primary stack and both FP32 heads only')
    try:
        auth=verified(ROOT,'c89');admitted=collect_prereqs(auth);r.update(reviewed=admitted['pins'],short_stack_separately_qualified=admitted['short_gate'],anchors=core.ANCHORS,fixture_seed=ref.SEED)
        so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(core.h(c.read_small(so,4<<20))==ref.OMP,'OMP mismatch');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL)
        sys.path.insert(1,str(c.RUNTIME/'omni'));r['runtime']={}
        c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,admitted,r,start+LIMIT))
        need(auth() is True and r['runtime']['process_math_modes_restored'] is True and time.monotonic()<start+LIMIT,'runtime restoration/lease failed')
        r.update(completed=True,phase='two_audited_primary_returns')
    except Exception as e:
        r.update(error_type=type(e).__name__,error=str(e)[:640])
    r['attempt_wall_s']=time.monotonic()-start;blob=encode(r);need(len(blob)<131072,'oversize receipt');c.write_new(ROOT/'receipt.json',blob);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
