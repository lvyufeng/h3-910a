"""C124: stop at the real C123 QKV boundary. Never dispatch its refused attention.

Use C123's exact measure/walk functions with per-call namespaces, not global
patches. Only scope the private request helpers and observe the walk. The
original four-walk time check stays in force: the fourth walk is never run.
Only a private, registered, single-use ts-58 execution may enter this worker.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from types import FunctionType
import warnings

if __package__:
    from . import c123_native_prefix as p, c124_readonly_site as site
else:
    import c123_native_prefix as p, c124_readonly_site as site

c, need = p.c, p.need
ROOT = p.core.folder('c124')
NEW = ('c124_abs_envelope.py', 'c124_readonly_site.py', 'c124_probe.py')
LIMIT, MARGIN = 2100, 2240


class EndOfAudit(Exception):
    """Normal read-only exit, caught only *outside* the entire store context."""


def request_local(fn):
    need(fn in (p.w.condition, p.w.originals, p.old.load), 'unknown request helper')
    return FunctionType(fn.__code__, {**fn.__globals__, 'RUN':site.RUN, 'ROOT':ROOT},
                        fn.__name__, fn.__defaults__, fn.__closure__)


def prereqs(auth):
    import round43_cases as cases
    need(auth() is True and ROOT==Path.cwd()==Path(__file__).resolve().parent and c.private_dir(ROOT)
         and cases.CASES['c124'][:3]==('c124_probe',LIMIT,MARGIN) and cases.parent('c124')==site.RUN
         and cases.comment('c124')==site.COMMENT, 'fresh C124 only')
    local=lambda n:c.read_small(ROOT/n,16384,private=True)
    g=p.w.front.parse(local('execution-gate.json'))
    src=g['sources']
    need(g['run_id']==site.RUN and g['scope']=='convrot_ts58_card0_c124' and len(src)==93 and
         set(src)==set(cases.files('c124'))==set(cases.files('c123'))|set(NEW), 'wrong C124 manifest')
    raw=lambda path:c.read_generated(path,262144,root=path.parent)
    root=p.core.folder('c123')
    gate,r,walks=site.history(c.read_small(root/'execution-gate.json',16384,private=True),
                              raw(root/'receipt.json'), [raw(root/f'walk-{j}.json') for j in range(3)])
    need(set(gate['sources'])==set(cases.files('c123')) and
         all(src[k]==h for k,h in gate['sources'].items() if k!='round43_cases.py') and
         src['c124_abs_envelope.py']=='aff8fed7bf61ca47ec2ee2d9d68c602d81068c68ce9434b8834fd136870bdd3b'
         and src['c124_readonly_site.py']=='f236bd0a5b1158c9101f9e0eadd9e773b1d30308dc95967ce7327af4ff971c4a',
         'changed parent or diagnostic')
    for module in (site,site.env,p,p.fused.base,p.fused.q100.wide):
        path=Path(module.__file__).resolve()
        need(path.parent==ROOT and src[path.name]==p.w.sh(c.read_small(path,131072,private=True)),
             'nonprivate dependency')
    p.reviewed(local(p.ADMISSION))
    p.prev.reviewed(local('c121-admission.json'))
    p.old.reviewed_plan(local('c119-admission.json'))
    p.fused.review(local(p.fused.ADMISSION),src[p.fused.ADMISSION])
    # Revalidate C123's original prerequisites from the target, not staged copies.
    pieces={}
    for key,pins in (('c121',p.PARENT),('c119',p.prev.FAIL),('c112',p.old.HIST),('c113',p.prev.QUAL),
                     ('c109',dict(gate=p.fused.PINS['c109_gate'],receipt=p.fused.PINS['c109_receipt']))):
        root=p.core.folder(key)
        need(auth() and c.private_dir(root),'missing private history')
        gb=c.read_small(root/'execution-gate.json',16384,private=True)
        rb=raw(root/'receipt.json')
        og=site.original(gb,pins['gate'])
        need(p.w.sh(rb)==pins['receipt'] and og['run_id']=='e2e20261210'+key
             and og['scope']=='convrot_ts58_card0_'+key and
             all(src.get(n)==h for n,h in og['sources'].items() if n!='round43_cases.py'), 'different original: '+key)
        if key=='c112':
            p.old.admission(rb,gb,p.old.HIST)
        pieces[key]=rb
    parent=p.parent(pieces['c121'])
    p.prev.check_failure(pieces['c119'])
    need(p.w.front.parse(pieces['c113'])['reviewed']==p.fused.PINS and
         src[p.w.ADMISSION]=='5dc570d4289739921d608bd8c3eaccf59d796ab43b0f347e5ebef98689f17333','prior admission')
    ctrl,request=request_local(p.w.originals)(c,auth)
    need(request==p.old.REQUEST==site.REQUEST and p.ls.bp.FULL_SHA==site.MODEL,'request or weights')
    p.fused.accepted109(pieces['c109'],ctrl['c100'])
    return ctrl,parent,r,walks


def replay_prefix(detail,expected,count):
    """Only unordered reference metrics may vary; retain both fresh gates."""
    rows=detail['layers']
    need(count in (49,50) and len(rows)==len(expected['layers'])==50 and
         detail['first_input_live_sha256']==expected['first_input_live_sha256'],'prefix geometry or ingress')
    for i in range(count):
        row=rows[i]
        hist=expected['layers'][i]
        need(row['index']==i and row['successful_int8_launches']==52 and
             row['domain']['certified'] is True and set(row)==set(hist),'layer identity')
        p.prev.replay(row,{k:v for k,v in hist.items() if k!='audit_s'})
    if count==49:
        need(rows[48]['output_sha256']==site.ENTRY and rows[49]==dict(index=49,input_sha256=site.ENTRY),
             'not the original stop')
    else:
        need(all(detail[k]==expected[k] for k in ('video','audio','final_live_sha256','int8_launches','h2d_bytes')),
             'changed complete walk')


def at_boundary(r,previous,clocks,st,calls):
    need(len(r['steps'])==3 and r['actual_positive_model_returns']==r['sampler_updates']==2 and
         r['phase']=='walk_2' and r['model_hash']==site.MODEL and r['store_open_count']==1,
         'missing genuine prefix')
    for i,(row,old) in enumerate(zip(r['steps'],previous['steps'],strict=True)):
        need(row['index']==i and row['model_clocks_f32le']==old['model_clocks_f32le'],'step or clock drift')
        if i<2:
            need(all(row[k]==old[k] for k in ('native_update','next_native_clocks_f32le','next_step_index','next_targets')),
                 'native state transition drift')
    need(clocks==previous['steps'][2]['model_clocks_f32le'],'not step 2')
    need(tuple(calls)==p.core.KERNEL_ORDER*149+('qkv',)*13 and len(calls)==7761,'projection order')
    delta=st.stats['h2d_bytes']-r['initial_store_h2d_bytes']
    need(st.stats['fills']==[1]*10+[3]*40 and delta==3*p.H2D,'transient weight coverage')
    return dict(int8=len(calls),step_h2d_bytes=delta,complete_layers=149,final_qkv=13,
                final_attention=0,poison_pairs_step2=49,step2_input=site.ENTRY)


def observe(t,npu,lib,auth,controls,r,save,deadline,start):
    ctrl,parent,previous,walks=controls
    state={}
    def observed_walk(t,npu,lib,auth,st,io,disp,handles,step,rows,cap,media,md,clocks,hist,detail):
        need(auth() is True and type(step) is int and 0<=step<=2 and len(r['steps'])==step+1,
             'wrong observation step')
        args=(t,npu,lib,auth,st,io,disp,handles,step,rows,cap,media,md,clocks,hist,detail)
        if step<2:
            outputs=p.walk(*args)
            replay_prefix(detail,walks[step],50)
            return outputs
        need(hist is None and not state,'attempted repetition')
        state['store']=st
        def stop(t,op,j,i,q,k,v,pad,row):
            need(j==2 and type(i) is int and 0<=i<=49 and auth() is True,'unexpected site')
            if i<49:
                return p.attention(t,op,j,i,q,k,v,pad,row)
            need(row is detail['layers'][-1] and 'diagnostic' not in r,'duplicate terminal site')
            replay_prefix(detail,walks[2],49)
            r['prefix']=at_boundary(r,previous,p.old.n._fp_words(clocks),st,disp.calls)
            r['phase']='qk_diagnostic'
            r['diagnostic']=site.inspect(t,op,q,k,v,pad,walks[2]['layers'][49]['domain'],p,deadline)
            need(auth() is True and len(disp.calls)==7761,'post-scan drift')
            raise EndOfAudit()
        # The local observer cannot mutate the shared implementation or the
        # sealed code used by previous steps. It never supplies an attention.
        local=FunctionType(p.walk.__code__,{**p.walk.__globals__,'attention':stop},'terminal_walk')
        local(*args)
        raise ValueError('step 2 must never return')
    measure=FunctionType(p.measure.__code__,{**p.measure.__globals__,'scope':request_local,
                                             'walk':observed_walk},'observed_prefix')
    try:
        measure(t,npu,lib,auth,ctrl,parent,r,save,deadline,start)
    except EndOfAudit:
        st=state['store']
        t.npu.synchronize()
        need(st._plan.closed and st._plan.active is None and not st._slots and not st._regs and
             not st._globals and r['diagnostic']['attention_enqueued'] is False, 'unclosed diagnostic')
        r['store_closed']=True
        return
    raise ValueError('unexpected model completion')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--diagnostic',required=True,action='store_true')
    parser.parse_args()
    from round43_guard import verified
    c.check_private_runtime_root(ROOT,__file__)
    need(c.read_small(ROOT/'launcher-started',64,private=True)==(site.RUN+'\n').encode(),'wrong marker')
    c.write_new(ROOT/'attempt.json',json.dumps(dict(run_id=site.RUN,pid=os.getpid())).encode())
    signal.signal(signal.SIGTERM,c.stop_on_term)
    start=time.monotonic(); deadline=start+LIMIT
    r=dict(run_id=site.RUN,request_sha256=site.REQUEST,prior_negative=site.OLD_RECEIPT,
           steps=[],actual_positive_model_returns=0,sampler_updates=0,completed_clips=0,full_clip=False,
           production_admitted=False,cuda_compared=False,generation_nfe=None,completed=False,
           phase='gate',runtime={})
    def save(name,value):
        raw=(json.dumps(value,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode()
        need(len(raw)<262144,'receipt size')
        c.write_new(ROOT/(name+'.json'),raw)
        return p.w.sh(raw)
    def persist_partial():
        for row in r['steps']:
            if 'inflight_walk' in row:
                name='walk-'+str(row['index'])
                row['partial_walk_sha256']=save(name,row.pop('inflight_walk'))
                row['partial_walk_file']=name+'.json'
    try:
        auth=verified(ROOT,'c124')
        controls=prereqs(auth)
        r['execution_gate_sha256']=c.digest(c.read_small(ROOT/'execution-gate.json',16384,private=True))
        so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0'
        need(c.digest(c.read_small(so,4<<20))==p.ref.OMP,'wrong OpenMP')
        omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL)
        sys.path.insert(1,str(c.RUNTIME/'omni'))
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*')
            c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),
                                   lambda t,n,plat,k,l,lib:observe(t,n,lib,auth,controls,r,save,deadline,start))
        persist_partial()
        need(auth() and time.monotonic()<deadline and r['runtime']['process_math_modes_restored'] is True
             and r['store_closed'] and r['actual_positive_model_returns']==r['sampler_updates']==2
             and len(r['diagnostic']['heads'])==56 and r['diagnostic']['signed_elements']==site.TOTAL_SIGNED
             and 'partial_walk_sha256' in r['steps'][2],'incomplete or expired diagnostic')
        r.update(completed=True,phase='diagnostic_only_no_third_return',
                 disposition='REVIEW_ONLY' if r['diagnostic']['all_bounds_within_limit'] else 'UNRESOLVED')
    except Exception as exc:
        try:
            persist_partial()
        except Exception as error:
            r['partial_error']=type(error).__name__
        r.update(error_type=type(exc).__name__,error=str(exc)[:600])
        c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8192:].encode())
    r['wall_s']=time.monotonic()-start
    save('receipt',r)
    return int(not r['completed'])


if __name__=='__main__':
    sys.exit(main())
