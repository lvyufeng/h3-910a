"""C109: lower only C105's two mixed-rank vector API operands to flat spans.

The CANN 9.2 checker rejects high-level h_sub(d,scores[g,:,:],w): an
indexed view of [7,64,16] is not the same TIK TensorSlice step descriptor as
an owning [64,16] allocation. Contiguous *addresses* alone don't satisfy the
high-level API checker. The adjacent h_cast(tmp[g,:,:],d) has the same risk.
Use explicit aligned flat starts, 64 FP32 lanes x 16 repeats in each plane.
All block strides=1. In 32-byte units 64 FP32 lanes advance by 8 and 64
FP16 lanes by 4. The last (g=6) plane ends exactly at element 7168 in both
banks. No change to precision, exp, masses, padding, powers of two, reciprocal,
MMAD operands or number of score/PV passes. No UB/L1/GM allocation added.

Remaining high vector ops use complete tensors with identical logical extents:
row vectors [64], flattened hi/lo/residual [7168] and wide PVs [8192]. exp is
in-place; the per-plane reductions are frozen C79 flat-offset vec_max/sub/add
and [64,16] to [64] reductions. Scalar indexing and row duplicates retain the
C79 pattern. Leave the frozen C105 forward/PV source byte-identical.

Future private C109 root, 600s timeout/730s margin and fresh C109 parent.
Manifest = files(c105) plus c109_tail_layout.py and c109-admission.json.
Review all 14 originals: the previous 12, plus the rejected C105 gate and
private native log. No C105 success receipt exists. C107 remains blocked.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from types import FunctionType

if __package__:
    from . import c105_fused_tail as old
else:
    import c105_fused_tail as old

c,core,prev,need=old.c,old.core,old.prev,old.need
RUN='e2e20261210c109'; ROOT=core.folder('c109'); LIMIT,MARGIN=600,730
ADMISSION='c109-admission.json'; COMMENT105='7586822047'
RUN105='9f3c3ef0069ac6cc5b8e55f5232c9a351f3345f0b0f3f037bb0bf9ed505be2ba'
LIMB105='9ef0d76caf6ba9821d4a83da2cc07279411c91a37efcabdc284b1baab561d6bb'
ORIGINAL_SOFT='8aaf5b0b52a64cf0df57944ce803eebfcb5509064244be6cc25e0033838ba124'
FORWARD='260a9eb9372994f40323c7607ea1c0dcb2fdd98a5fd85c7ebbc6d94b29c8e159'
PINS={**old.PINS,'c105_gate':'139b8903352f1698fe3d8b236dbe248425e61a8212fe1ed8bbc9d92c2da77eec',
      'c105_log':'0f3f5df6e1aa100379bb5a43a82a72eab21fdb03ae6ea5f24e6cf20c477576e3'}
KEY='b1_h56_n12992_d128_br64_bc112_c32_k12990_v3_dual109';SYM=KEY+'__kernel0'
OLD_LOOP=b'''            for g in range(n1):
                t.h_sub(d,scores[g,:,:],w)
                t.h_cast(tmp[g,:,:],d,'none')'''
NEW_LOOP=b'''            sf=scores.reshape((n1*m*n0,))
            df=d.reshape((m*n0,))
            wf=w.reshape((m*n0,))
            for g in range(n1):
                t.vsub(64,df,sf[g*m*n0],wf,m*n0//64,1,1,1,8,8,8)
                t.vconv(64,'none',flat[g*m*n0],df,m*n0//64,1,1,4,8)'''


def lower(src):
    """Input is the complete already-generated C105 softmax, not external code."""
    need(core.h(src)==ORIGINAL_SOFT and src.count(OLD_LOOP)==1,'wrong C105 softmax or lowering site')
    return src.replace(OLD_LOOP,NEW_LOOP)


def refusal(raw):
    need(type(raw) is bytes and len(raw)<65536 and core.h(raw)==PINS['c105_log'],'missing or changed original C105 log')
    root=str(old.ROOT).encode();site=root+b'/private_source/c105_softmax.py, line 32'
    need(raw.count(b'Error: src0 and dst tensor should be the same step')==1 and site in raw and
         b'32 ->                 t.h_sub(d,scores[g,:,:],w)' in raw and b't.h_cast(tmp[g,:,:],d,' in raw and
         raw.rstrip().endswith(b't.h_sub(d,scores[g,:,:],w)'), 'wrong target failure signature')
    # Return the bounded diagnostic only. Do not save/emit the private stderr.
    return dict(stage='private_build',source='c105_softmax.py',line=32,error='src0 and dst tensor should be the same step',
                object_produced=False,model_calls=0,original_log_sha256=PINS['c105_log'])


def review(raw,pin):
    need(type(raw) is bytes and len(raw)<=4096 and core.is_sha(pin) and core.h(raw)==pin,'unbound C109 admission')
    def unique(pairs):
        z=dict(pairs);need(len(z)==len(pairs),'duplicate C109 pin');return z
    pins=json.loads(raw,object_pairs_hook=unique);need(pins==PINS,'fourteen independently reviewed original pins required');return pins


def register(cases):
    need('c109' in cases.CASES and cases.CASES['c109'][:3]==('c109_tail_layout',LIMIT,MARGIN) and cases.parent('c109')==RUN,
         'C109 requires its own preregistered fresh lease')
    issue=cases.comment('c109');files=set(cases.files('c105'))|{'c109_tail_layout.py',ADMISSION}
    need(re.fullmatch('[1-9][0-9]+',issue) and issue not in {cases.comment(k) for k in ('c79','c85','c89','c92','c100','c105')}
         and files==set(cases.files('c109')),'different C109 start comment or source manifest');return issue,files


def history(auth):
    from datetime import datetime
    import round43_cases as cases
    issue,files=register(cases);frozen={**prev.FROZEN,'c89_primary_join.py':old.base.C89_RUNNER,'c92_certified_domain.py':old.q100.C92_RUNNER,
        'c100_tail_precision.py':old.C100_SRC,'c105_fused_tail.py':RUN105,'c105_tik_limb.py':LIMB105}
    need(auth() is True,'expired C109 before admission');g=json.loads(c.read_small(ROOT/'execution-gate.json',16384,private=True));src=prev.bind_gate(g,'c109',RUN,issue,frozen)
    need(set(src)==files,'incorrect C109 gate inventory');pins=review(c.read_small(ROOT/ADMISSION,4096,private=True),src[ADMISSION])
    for mod in (old,old.limb,old.c79,old.q100,old.base,old.core,prev,prev.short,prev.short.old):
        f=Path(mod.__file__);need(f.resolve()==ROOT/f.name and core.h(c.read_small(ROOT/f.name,131072,private=True))==src[f.name],'wrong staged module '+f.name)
    def read(k,n,cap):return c.read_generated(core.folder(k)/n,cap,root=core.folder(k))
    hist=neg=first=short=dense=failed=None
    for k,p,cm in [('c79','e2e20261210c76',prev.C79_COMMENT),('c85',prev.short.RUN,prev.C85_COMMENT),('c89',prev.short.RUN,old.base.C89_COMMENT),
                   ('c92',old.base.RUN,old.q100.C92_COMMENT),('c100',old.q100.RUN,'7586373676'),('c105',old.q100.RUN,COMMENT105)]:
        gate=core.original(read(k,'execution-gate.json',16384),pins[k+'_gate']);ss=prev.bind_gate(gate,k,p,cm,{n:v for n,v in frozen.items() if n in cases.files(k)})
        need(set(ss)==set(cases.files(k)) and all(src[n]==v for n,v in ss.items() if n!='round43_cases.py'),'source/gate drift '+k)
        if k=='c105':
            need(datetime.fromisoformat(g['lease']['claimed_at'])>datetime.fromisoformat(gate['lease']['claimed_at']), 'not a later C109 lease')
            need(old.review(read(k,old.ADMISSION,4096),ss[old.ADMISSION])==old.PINS,'wrong C105 admission');failed=refusal(read(k,'log/native.log',65536))
            # The error text alone is not proof of absence of a later .o. Check
            # the immutable original private root read-only; never invoke C105.
            need(not os.path.lexists(old.ROOT/'receipt.json') and (old.ROOT/'fa_cache').is_dir() and not any((old.ROOT/'fa_cache').rglob('*.o')),'C105 original no longer matches no-object/no-receipt control')
            continue
        b=read(k,'receipt.json',262144)
        if k=='c79':first=core.check_c79(core.original(b,pins['c79_receipt']),pins)
        elif k=='c85':short=prev.short.for_successor(b,pins['c85_receipt'])
        elif k=='c89':
            need(ss[prev.ADMISSION]==old.base.C89_FILE and prev.review_admission(read(k,prev.ADMISSION,4096),ss[prev.ADMISSION])=={n:pins[n] for n in prev.REQUIRED_PINS},'C89 admission');hist=old.base.prior(b)
        elif k=='c92':
            need(old.base.review(read(k,old.base.ADMISSION,4096),ss[old.base.ADMISSION])==old.base.PINS,'C92 admission');neg=old.q100.prior(b,hist)
        elif k=='c100':
            need(old.q100.review(read(k,old.q100.ADMISSION,4096),ss[old.q100.ADMISSION])==old.q100.PINS,'C100 admission');dense=old.passed_c100(b)
    z=core.original(read('c51','receipt.json',131072),core.C51);old.ref.check_plan(z['packing'])
    need(z['packing']==hist['packing']==neg['packing'] and z['head_weight_pins']==neg['head_weight_sha256'] and short['receipt_sha256']==neg['short_stack_separately_qualified']['receipt_sha256'] and first==neg['walks']['first']['layers'][0]['layer0_full_live_fa_sha256'] and auth() is True,'historical input mismatch')
    return dict(pins=pins,prior=hist,negative=neg,first=first,dense=dense,build_refusal=failed)


def build(fa,auth,r):
    """Private instance/source copy; fresh object name. No historical file writes."""
    import importlib,types
    c79=old.c79;need(Path(fa.__file__).resolve()==ROOT/'fa910a.py' and core.h(c.read_small(ROOT/'fa910a.py',131072,private=True))==core.raw.f64.c58.DRIVER_SHA and Path(fa._KERNEL_DIR)==ROOT/'fa_cache' and fa._runtime_core_budget()==32 and auth() is True,'wrong C109 builder')
    home=(c.RUNTIME/'fa/flash_attention/ops/flash_attention').resolve(strict=True);prefix='flash_attention.ops.flash_attention.';mods={};src={};place=ROOT/'private_source';place.mkdir(mode=0o700)
    for name,pin in c79.old.PINS.items():
        mod=importlib.import_module(prefix+name);f=home/(name+'.py');need(Path(mod.__file__).resolve()==f,'nonoriginal package');b=c.read_small(f,131072);need(core.h(b)==pin,'changed builder '+name);mods[name]=mod;src[name]=b
    fw=old.limb.forward_source(src['flash_attention_fwd']);sm=lower(old.limb.softmax_source(c.read_small(ROOT/'c79_tik_softmax.py',131072,private=True)));rec=c79.old.patch_source(src['tik_ops_utils']);need(core.h(fw)==FORWARD,'C105 forward/PV math changed')
    pf=c79._private('c109_fwd',fw,place);ps=c79._private('c109_softmax',sm,place);pr=c79._private('c109_recip',rec,place)
    need(mods['attention'].TikOpsUtils is mods['tik_ops_utils'].TikOpsUtils and Path(importlib.import_module(prefix+'tiling_strategy.strategy').__file__).resolve()==home/'tiling_strategy/strategy.py','unexpected original classes');traces=[];bound=[];mm_sites=[]
    def install(ob,limit):
        need(limit==core.L and not bound and type(ob) is mods['flash_attention_fwd'].FlashAttentionFwd and type(ob.tik_ops_utils) is mods['tik_ops_utils'].TikOpsUtils,'wrong local builder instance');bound.append(ob)
        for n in ('compute_in_each_q_block','compute_in_each_kv_block','output_norm_and_write','output_compute'):setattr(ob,n,types.MethodType(getattr(pf.FlashAttentionFwd,n),ob))
        u=ob.tik_ops_utils;u.calc_vec_rec=types.MethodType(pr.TikOpsUtils.calc_vec_rec,u);orig=u.mmad_compute
        def traced(*args,**kw):
            need(kw['precision_type']=='float32' and list(map(int,args[0].shape))==[7,64,16],'unexpected PV MMAD');mm_sites.append(args[0].name);return orig(*args,**kw)
        u.mmad_compute=traced
        def soft(obj,score,li,mi,ki,drop):
            need(score.dtype==mi.dtype=='float32','narrowed score/origin');out=ps.wide_softmax(obj,score,li,mi,ki,drop);need(isinstance(out[0],tuple) and len(out[0])==2,'single P limb');traces.append(tuple(z.name for z in out[0]));return out
        ob.softmax_compute=types.MethodType(soft,ob)
    mask=fa._install_key_sequence_limit;key=fa._kernel_cache_key;paths=list(sys.path);env={n:os.environ.get(n) for n in ('FA_BR','FA_BC')}
    def new_key(*args,**kw):need(key(*args,**kw)==KEY.removesuffix('_dual109'),'unexpected C109 shape');return KEY
    need(auth() is True and not fa._CACHE and not (ROOT/'fa_cache'/KEY).exists(),'not a fresh C109 candidate build');start=time.monotonic();r.update(source_c105_softmax=ORIGINAL_SOFT,softmax_sha256=core.h(sm),forward_sha256=core.h(fw),reciprocal_sha256=core.h(rec),lowered_plane_elements=1024,private_hooks_restored=False)
    try:
        fa._kernel_cache_key=new_key;fa._install_key_sequence_limit=install
        path,sym,bd=fa._build(1,core.H,core.N,core.D,br_cap=64,bc_cap=112,key_seq_limit=core.L)
    finally:
        fa._install_key_sequence_limit=mask;fa._kernel_cache_key=key;sys.path[:]=paths
        for n,v in env.items():
            if v is None:os.environ.pop(n,None)
            else:os.environ[n]=v
        r['private_hooks_restored']=(fa._install_key_sequence_limit is mask and fa._kernel_cache_key is key and sys.path==paths and all(os.environ.get(n)==v for n,v in env.items()))
        need(r['private_hooks_restored'],'private builder restoration failed')
    need(len(bound)==1 and traces and all(a!=b for a,b in traces) and mm_sites==[n for z in traces for n in z], 'incomplete dual MMAD build trace');ob=bound[0];need([int(z) for z in (ob.Br,ob.Bc,ob.Tr,ob.Tc)]==[64,112,203,116] and sym==SYM and bd==32,'unexpected generated geometry')
    stem=ROOT/'fa_cache'/KEY/KEY;need(Path(path)==stem.with_suffix('.o'),'wrong build publication');o=c.read_generated(Path(path),8<<20,root=ROOT);meta=c.read_generated(stem.with_suffix('.json'),131072,root=ROOT);md=json.loads(meta)
    need(md['kernelName']==SYM and md['blockDim']==32 and md['fa910a_key_seq_limit']==core.L and md['fa910a_kernel_version']==3 and md['sha256']==core.h(o) and md['sha256'] not in (old.q100.PINS['c79_object'],*core.REJECTED),'wrong compiled C109 object');r.update(private_build_s=time.monotonic()-start,original_sources=c79.old.PINS,softmax_sites=traces,pv_mmad_sites=mm_sites,explicit_bytes_per_core=old.limb.footprint(),object_sha256=core.h(o),metadata_sha256=core.h(meta),symbol=SYM);return o


def experiment(t,npu,lib,auth,admit,report,deadline):
    # Functions use a PRIVATE globals dictionary, not edits to C105 globals or
    # the common FA wrapper. Preserve C105's complete numerical/ABA body and
    # control/peer comparison bytecode verbatim; only bind the new case's root,
    # symbol, build and prerequisites. No checker, tensor or return is faked.
    g=dict(vars(old),ROOT=ROOT,SYM=SYM,history=history,build=build)
    probe=FunctionType(old.run_probe.__code__,g,'run_probe',old.run_probe.__defaults__,old.run_probe.__closure__);probe.__kwdefaults__=dict(old.run_probe.__kwdefaults__ or {})
    g['run_probe']=probe
    execute=FunctionType(old.once.__code__,g,'once',old.once.__defaults__,old.once.__closure__)
    return execute(t,npu,lib,auth,admit,report,deadline)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--diagnostic',required=True,action='store_true');p.parse_args()
    import round43_cases as cs
    from round43_guard import verified
    issue,_=register(cs);c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong C109 marker')
    c.write_new(ROOT/'attempt.json',prev.encode(dict(run_id=RUN,pid=os.getpid())));signal.signal(signal.SIGTERM,c.stop_on_term);beg=time.monotonic()
    r=dict(run_id=RUN,parent=RUN,comment=issue,completed=False,phase='admission',artifact=None,full_clip=False,production_admitted=False,cuda_compared=False,generation_nfe=0,runtime={},scope='C109 new lowering and private object; C105 compiler refusal only. Isolated layer45 comparison, never a C105/C107 pass.')
    prior_path=list(sys.path)
    try:
        auth=verified(ROOT,'c109');a=history(auth);r.update(reviewed=a['pins'],anchors=core.ANCHORS,prior_failure=a['build_refusal']);so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(core.h(c.read_small(so,4<<20))==old.ref.OMP,'OMP mismatch');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'))
        c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:experiment(t,n,lib,auth,a,r,beg+LIMIT));need(auth() and r['runtime']['process_math_modes_restored'] and r['candidate_build']['private_hooks_restored'] and time.monotonic()<beg+LIMIT,'missing restoration or expired lease')
        r.update(completed=True,phase='qualified_c109_single_site',disposition='PASS_C109_LAYER45_DIAGNOSTIC_ONLY',artifact=dict(symbol=SYM,object_sha256=r['candidate_build']['object_sha256'],metadata_sha256=r['candidate_build']['metadata_sha256'],stem='fa_cache/'+KEY+'/'+KEY,block_dim=32,key_seq_limit=core.L,kernel_geometry=[1,core.H,core.N,core.D,64,112],abi=core.ABI))
    except (Exception,SystemExit) as e:
        # TIK diagnostics can exit instead of raising RuntimeError. Do not turn
        # a lost exit into success, retry, or emit the earlier private traceback.
        r.update(completed=False,error_type=type(e).__name__,error=str(e)[:512],disposition='REJECT_OR_INCOMPLETE',artifact=None)
    finally:sys.path[:]=prior_path
    r['attempt_wall_s']=time.monotonic()-beg;b=prev.encode(r);need(len(b)<262144,'oversized C109 receipt');c.write_new(ROOT/'receipt.json',b);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
