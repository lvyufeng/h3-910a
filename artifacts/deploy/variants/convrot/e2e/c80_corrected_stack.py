"""C80: two audited walks on the same C51 *synthetic*, pre-attention input.

Disabled without separately preregistered, reviewed C79 and C82 originals. C82
qualifies M1024/1001 separately, with corrected small-stack oracles; it is NOT
permission to dispatch its backend on M12992. C79 must pass on its own actual
primary object. No compile, alternate backend, synthetic success or bypass of
old engine flags. C43/C51 downstream words are never gold after replacing FA.
Absolute times include per-layer hashing and independent attention checks; this
is neither two generation NFEs nor quality, CUDA parity, P95 or a speedup.

Future C80 case: 900s / 1040s margin, fresh private root. The externally reviewed
c80-admission.json must be included in the source-pinned execution gate, with
fields in ADMISSION below (all lowercase SHA256s from verified originals).
Input SHA pins are never obtained by hashing a file and accepting that same hash.
Only metadata is persisted. Raw registration and all tensor traffic stay local.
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
    from . import c55_qkv as fixture, c71_raw_primary as raw, c74_tree_reference as fixed
else:
    import c55_qkv as fixture, c71_raw_primary as raw, c74_tree_reference as fixed

ref, lb, c, ls = fixture.ref, fixture.lb, fixture.c, fixture.ls
RUN = 'e2e20261210c80'
ROOT = Path('/home/h3-convrot-i8-' + RUN)
C51 = '75cb15c8ee3fce72bba96f9156624a109cb37907e3d448ec36a44a69e69f0fac'
C75 = 'b1962bad91d08e6fe02bd991c28ab59a8353e2f99c0ffd5a13576bed92883caf'
REJECTED = {fixture.FA_PINS['o'], '2486fc8c51814bb953f066824e16f9bd6022df74df3564af71878fb1980d392f'}
PRE = 'fb5d2d802a9e63df5d78218f13cd19ead48c54d86aed074db1cad7ef57866bef'
C82_VALIDATOR='d9b9e06976495ca444e56ea92406f509d8951f0111a305eeea8fb408be66f34f'
C79_SOFTMAX='39399eadc6148c450ec14e6409ddf884322b1163599a4bf2410accd0366f81b5'
C79_RUNNER='1dfba93c2fa292d83dd16ffcd89af7885c8862494e027097a120a41a0a0c94b5'
KEY = 'b1_h56_n12992_d128_br64_bc112_c32_k12990_v3_center79'
SYMBOL = KEY+'__kernel0'
DOMAIN = dict(score_abs_bound=16384, method='scaled_q_max_times_live_k_max_times_128',layer_specific_constants=False)
ADMISSION = frozenset(('c79_receipt','c79_gate','c79_object','c79_metadata','c82_receipt','c82_gate'))
N,L,H,D = 12992,12990,56,128
ANCHORS = (tuple(dict.fromkeys(raw.q65.ANCHORS+((0,95),(0,96),(0,111),(0,112),(31,207),(31,208))))
           + ((0,1),(1,0),(1,63),(1,64),(1,112),(17,2047),(42,8967),(55,12988)))
ABI = ['q_scaled_fp16_nz','k_fp16_nz','v_fp16_nz','o_fp16_nz','lse_fp32_bhn']
LIMIT,MARGIN = 900,1040


def need(condition, msg):
    if not condition:
        raise ValueError(msg)


def h(b): return hashlib.sha256(b).hexdigest()

def is_sha(s): return isinstance(s,str) and re.fullmatch('[0-9a-f]{64}',s) is not None and len(set(s))>1

def original(raw_bytes, pin):
    need(is_sha(pin) and isinstance(raw_bytes,bytes) and 0<len(raw_bytes)<=1<<20 and h(raw_bytes)==pin,
         'missing, unreviewed or changed original bytes')
    return json.loads(raw_bytes)

def folder(key): return Path('/home/h3-convrot-i8-e2e20261210'+key)

def review(a):
    need(isinstance(a,dict) and set(a)==ADMISSION and all(is_sha(x) for x in a.values()) and len(set(a.values()))==len(a),
         'HOLD: require independent C79 object, C82 qualification, and both preregistrations')
    need(a['c79_receipt']!=C75 and a['c79_object'] not in REJECTED,'C75/C57 rejected, no substitute')


def same_geometry_oracles(cases):
    return (cases[raw.CASES[-1]]['control']['clean']['sample']['violations_per_anchor'][:18]==[7,3]+[0]*16
        and all(z['reference']['repeat_exact'] is True and z['reference']['sample_count']==len(ANCHORS)
                and is_sha(z['reference']['fixed_tree_sha256']) and z['input_domain']['limit']==DOMAIN['score_abs_bound']
                and 0<=z['input_domain']['dot_bound']<=DOMAIN['score_abs_bound'] for z in cases.values())
        and all(cases[name]['control']['passed'] is True for name in raw.CASES[:3]))


def check_c79(r, pins):
    need(r.get('run_id')=='e2e20261210c79' and r.get('completed') is True
         and r.get('independent_oracle_passed') is True and r.get('control_reproduced') is True
         and r.get('disposition')=='KEEP_PRIVATE_PRIMARY_FA_DIAGNOSTIC' and r.get('process_math_modes_restored') is True,
         'C79 has not independently qualified a primary object')
    a=r.get('artifact');need(isinstance(a,dict),'C79 did not release object metadata')
    need(a['symbol']==SYMBOL and a['stem']=='fa_cache/'+KEY+'/'+KEY and a['object_sha256']==pins['c79_object']
         and a['object_sha256'] not in REJECTED and a['metadata_sha256']==pins['c79_metadata']
         and a['block_dim']==32 and a['key_seq_limit']==L and a['input_domain']==DOMAIN,'C79 artifact or domain mismatch')
    need(a['block_dim']==32 and a['key_seq_limit']==L and a['input_domain']==DOMAIN and a['abi']==ABI and a['kernel_geometry']==[1,H,N,D,64,112] and a['pins']==r['build']['pins'] and a['pins']['softmax_module_sha256']==C79_SOFTMAX and a['pins']['driver_sha256']==raw.f64.c58.DRIVER_SHA, 'unexpected C79 builder/packet ABI or input domain')
    need(r['anchors']==[list(a) for a in ANCHORS] and r['score_magnitude_protocol']==DOMAIN, 'C79 independent anchors/domain changed')
    cases=r['cases'];need(set(cases)==set(raw.CASES),'missing original C79 case')
    need(same_geometry_oracles(cases), 'C79 control fault not reproduced on the registered inputs')
    for name in raw.CASES:
        leg=cases[name]['candidate'];need(leg['passed'] is True,'C79 candidate failed '+name)
        for tag in ('clean','repeat','poison'):
            v=leg[tag];s=v['sample'];need(v['all_live_words']==H*L*D and v['passed'] is True and v['live_nonfinite']==0 and v['zero_or_nonfinite_tile_check'] is True
                and v['repeat_or_poison_exact'] is True and is_sha(v['raw_live_o_sha256']) and v['raw_live_o_sha256']==leg['clean']['raw_live_o_sha256']
                and s['passed'] is True and s['nonfinite']==s['violations']==s['real_row_rrmse_violations']==0
                and s['abs_tol']==.002 and s['rel_tol']==(.005 if name==raw.CASES[-1] else .002)
                 and s['words']==len(ANCHORS)*D and v['lse']['violations']==0 and v['lse']['all_finite'] is True,
                'C79 component, LSE, repeat or poison gate failed')
            if name!=raw.CASES[-1]: need(v['full_live_analytic_violations']==0,'incomplete full analytic oracle')
    return cases[raw.CASES[-1]]['candidate']['clean']['raw_live_o_sha256']


def check_gate(value,key):
    need(value['run_id']=='e2e20261210'+key and value['scope']=='convrot_ts58_card0_'+key
         and re.fullmatch(r'https://github\.com/lvyufeng/h3-910a/issues/30#issuecomment-[1-9][0-9]+',value['start_comment'])
         and value.get('project_in_progress_verified') is True and value['lease']['pool']=='dormant'
         and value['lease']['host']=='ts-58' and value['bridge_sha256']==c.BRIDGE_SHA and bool(value['sources']),
         'wrong historical preregistration: '+key)
    return value['sources']


def registration(cases):
    need('c80' in cases.CASES and cases.CASES['c80'][:3]==('c80_corrected_stack',LIMIT,MARGIN)
         and cases.parent('c80')==RUN and str(cases.comment('c80')).isdigit(),'HOLD: missing distinct fresh C80 registration')
    required=set(cases.files('c71'))|set(cases.files('c74'))|set(cases.files('c82'))|{'c80_corrected_stack.py','c80-admission.json'}
    need(required<=set(cases.files('c80')),'incomplete staged sources or missing preregistered C80 review pins')


def prereqs(auth):
    need(auth() is True,'missing live C80 lease')
    # Do not allow a post-registration local edit of the admission JSON.
    gate=json.loads(c.read_small(ROOT/'execution-gate.json',16384,private=True));src=check_gate(gate,'c80')
    ar=c.read_small(ROOT/'c80-admission.json',4096,private=True);pins=original(ar,src['c80-admission.json']);review(pins)
    def prior(key,name,cap):return c.read_generated(folder(key)/name,cap,root=folder(key))
    pack={}
    for key in ('c79','c82'):
        original_gate=original(prior(key,'execution-gate.json',16384),pins[key+'_gate']);ss=check_gate(original_gate,key)
        if key=='c79':
            need(ss.get('c79_centered_fa.py')==C79_RUNNER and ss.get('c79_tik_softmax.py')==C79_SOFTMAX,'missing reviewed C79 preregistered builder/recipe')
        else:
            need(ss['c82_small_stack.py']==src['c82_small_stack.py']==C82_VALIDATOR,'C82 validator not the same reviewed producer')
        blob=prior(key,'receipt.json',1<<20);doc=original(blob,pins[key+'_receipt'])
        if key=='c79': pack['first_fa_hash']=check_c79(doc,pins)
        else:
            import c82_small_stack as small
            need(Path(small.__file__).resolve()==ROOT/'c82_small_stack.py','nonprivate C82 validator')
            short=small.for_c80(blob,pins['c82_receipt'])
            need(short['receipt_sha256']==pins['c82_receipt'] and short['run_id']=='e2e20261210c82' and len(short['layer_live_sha256'])==50 and is_sha(short['final_all_sha256']), 'incomplete independent short-stack qualification')
            pack['c82_summary']={k:short[k] for k in ('run_id','receipt_sha256','fixture_input_sha256','final_live_sha256','final_all_sha256')}
    control=original(prior('c51','receipt.json',131072),C51);ref.check_plan(control['packing'])
    need(control['completed'] is True and control['fixture_seed']==ref.SEED and control['staging']['full_sha256']==ls.bp.FULL_SHA
         and control['full_forward']['backbone']['first_stations']['input']==PRE
         and control['head_weight_pins']=={k:v[2] for k,v in ref.dit.PINS.items()},'wrong C51 upstream')
    # Keep no old downstream hash or time in the control passed to this stack.
    pack.update({k:control[k] for k in ('head_weight_pins','packing','head_role_times','model_times')});pack['pins']=pins
    need(auth() is True,'expired after reading prerequisites');return pack


def object_for(pack):
    pins=pack['pins'];stem=folder('c79')/'fa_cache'/KEY/KEY
    obj=c.read_generated(stem.with_suffix('.o'),8<<20,root=folder('c79'))
    md=original(c.read_generated(stem.with_suffix('.json'),131072,root=folder('c79')),pins['c79_metadata'])
    need(h(obj)==md['sha256']==pins['c79_object'] and h(obj) not in REJECTED and md['kernelName']==SYMBOL
         and (md['blockDim'],md['fa910a_key_seq_limit'],md['fa910a_kernel_version'])==(32,L,3),'C79 object is not the reviewed executable')
    return obj


def verify_stack(w):
    rows=w['layers'];need(len(rows)==50 and w['fa_launches']==50 and w['projection_tile_calls']==dict.fromkeys(lb.OPS,650),
                            'incomplete primary 50-layer walk')
    prev=PRE
    for i,q in enumerate(rows):
        need(q['index']==i and q['input_sha256']==prev and is_sha(q['output_sha256']) and prev!=q['output_sha256'] and is_sha(q['all_rows_sha256'])
             and q['fa_launches']==1 and q['successful_int8_launches']==len(KERNEL_ORDER) and q['tiles']==dict.fromkeys(lb.OPS,13) and q['oracle']['passed'] is True,
             'missing layer, stale state, or failed projection/FA audit')
        prev=q['output_sha256']
    for role,shape in [('video',[11200,96]),('audio',[356,32])]:
        o=w[role];need(o['dtype']=='FP32' and o['finite'] is True and o['shape']==shape and is_sha(o['sha256']), 'invalid final '+role+' head')


def compare_walks(first,repeat):
    verify_stack(first);verify_stack(repeat)
    for a,b in zip(first['layers'],repeat['layers']):
        for key in ('input_sha256','output_sha256','all_rows_sha256','sample_sha256','reference_sha256'):
            need(a[key]==b[key],'same-input repeat differs at layer '+str(a['index'])+': '+key)
    need(first['video']==repeat['video'] and first['audio']==repeat['audio'],'same-input final head differs')


def input_bound(max_scaled_q,max_live_k):
    vals=(max_scaled_q,max_live_k);need(all(type(x) in (int,float) and math.isfinite(x) and x>=0 for x in vals),'nonfinite attention domain')
    v=max_scaled_q*max_live_k*D;need(v<=DOMAIN['score_abs_bound'],'outside C79 verified pre-centering domain');return v


def residual_words(t,x):
    live=hashlib.sha256();allrows=hashlib.sha256();need(x.device==t.device('npu:0') and x.dtype==t.float32
        and tuple(x.shape)==(N,5376) and x.is_contiguous(),'bad residual layout')
    for begin in range(0,N,lb.TILE):
        z=x[begin:begin+lb.TILE];need(bool(z.isfinite().all()) and t.equal(z,lb.lane._bf16_rne(t,z,False)),'nonfinite or non-BF16 station')
        words=lb.lane.word_store(t,z).detach().cpu().contiguous().numpy();allrows.update(words);live.update(words[:max(0,L-begin)])
    return live.hexdigest(),allrows.hexdigest()


class _Primary:
    """One registered C79 object. No wrapper or lazy build. Scratch is not a KV cache."""
    def __init__(self,t,npu,lib,handle,auth,first_fa):
        self.t,self.lib,self.handle,self.auth,self.first_fa=t,lib,handle,auth,first_fa
        self.stream=int(t.npu.current_stream().npu_stream);need(self.stream and handle and auth() is True,'invalid registration/stream')
        self.buf={k:t.empty(H*N*D,device='npu:0',dtype=t.float16).view(raw.NZ) for k in ('q','k','v','o')}
        self.buf['l']=t.empty(H*N,device='npu:0',dtype=t.float32).view(1,H,N);raw.f64.gm_operands(t,npu,self.buf,raw.G)

    def call(self,idx,row,q,k,v,*,n_pad):
        import numpy as np
        t=self.t;ng=t.npu
        need(self.auth() is True and (ng.current_device(),int(ng.current_stream().npu_stream))==(0,self.stream) and n_pad==2
             and 'fa_launches' not in row and all(x.device==t.device('npu:0') and x.dtype==t.float16 and tuple(x.shape)==raw.G.shape and x.is_contiguous() for x in (q,k,v)), 'expired, repeated or wrong primary call')
        scaled=(q*raw.q65.SCALE).contiguous();need(all(bool(x.isfinite().all()) for x in (scaled,k,v)), 'nonfinite FA operands')
        row['score_abs_bound']=input_bound(float(scaled.abs().amax().item()),float(k[:,:,:L].abs().amax().item()))
        for key,x in zip(('q','k','v'),(scaled,k,v)):raw.f64.copy_to_nz(x,self.buf[key],raw.G)
        del scaled
        # Poison output on every real invocation; no stale scratch may satisfy a return.
        self.buf['o'].fill_(float('nan'));self.buf['l'].fill_(float('nan'))
        trace={};args=(self.handle,SYMBOL.encode(),32,*(self.buf[k].data_ptr() for k in raw.f64.BODY))
        raw.f64.FenceBridge(self.lib,ng.synchronize,args,self.stream,before=True,after=True,trace=trace).fa910a_launch(*args,ctypes.c_void_p(self.stream));ng.synchronize()
        need(trace==dict(pre_torch_fence=True,pre_raw_stream_sync_rc=0,launch_rc=0,post_raw_stream_sync_rc=0),'incomplete C79 raw launch')
        y=raw.f64.torch_unpack(self.buf['o'],raw.G);need(bool(y.isfinite().all()) and bool(self.buf['l'].isfinite().all()),'nonfinite or incomplete C79 O/LSE')
        row['fa_launches']=1
        if idx==0:
            out=hashlib.sha256()
            for head in range(H):out.update(y[0,head,:L].detach().cpu().contiguous().numpy())
            need(out.hexdigest()==self.first_fa,'layer0 output differs from genuinely qualified C79 object')
            row['layer0_full_live_fa_sha256']=out.hexdigest()
        # Independent, fixed-tree reference over every valid key; a fresh sample
        # on *each* changed downstream layer. Never return reference rows to model.
        gold=fixed.fixed(t,q,k,v,ANCHORS,L,raw.q65.SCALE).detach().cpu().contiguous().numpy()
        got=t.stack([y[0,head,i] for head,i in ANCHORS]).detach().cpu().contiguous().numpy()
        g=raw.q65.metrics(np,got,gold,'real');row.update(oracle={k:g.get(k) for k in ('words','passed','max_abs','max_row_rrmse','violations','nonfinite','real_row_rrmse_violations')},reference_sha256=h(gold),sample_sha256=h(got))
        need(g['passed'] and g['words']==len(ANCHORS)*D and self.auth() is True,'C80 layer-specific independent row oracle failed');return y


# Order in long_block._once: fill all 13 QKV slabs, one FA, then O/FC1/FC2 per slab.
KERNEL_ORDER = ('qkv',)*13 + ('out','fc1','fc2')*13

class _INT8Dispatch:
    def __init__(self, lib):
        self.lib=lib; self.calls=[]
        self.symbols={(s.stem+'__kernel0').encode():key for key,s in ls.bp.SPECS.items()}
    def __getattr__(self,name): return getattr(self.lib,name)
    def fa910a_launch(self,handle,symbol,*args):
        need(symbol in self.symbols,'non-INT8 object used by resident projections')
        rc=self.lib.fa910a_launch(handle,symbol,*args)
        if rc==0: self.calls.append(self.symbols[symbol])
        return rc


def walk(t,store,io,p,x0,meta,clocks,aux,operator,w,*,dispatch):
    x=x0;need(residual_words(t,x)[0]==PRE,'changed original synthetic embedding');src=PRE
    co,si,tv,seg,live=aux
    w.update(layers=[],fa_launches=0,projection_tile_calls=dict.fromkeys(lb.OPS,0));t.npu.synchronize();begin=time.monotonic()
    for idx in range(50):
        need(operator.auth() is True,'expired mid-stack');row=dict(index=idx,input_sha256=src);w['layers'].append(row)
        start=time.monotonic();start_call=len(dispatch.calls)
        def attention(q,k,v,n_pad):
            need(tuple(dispatch.calls[start_call:])==KERNEL_ORDER[:13], 'FA launched before all 13 real QKV kernels')
            return operator.call(idx,row,q,k,v,n_pad=n_pad)
        with store.layer(idx) as layer:
            y,_,counts=lb._once(t,layer,x,co,si,tv,seg,live,attention,tile=1024,collect=False,poison=False)
        need(counts==dict.fromkeys(lb.OPS,13) and row['fa_launches']==1 and tuple(dispatch.calls[start_call:])==KERNEL_ORDER,'missing or extra full geometry work')
        row['successful_int8_launches']=len(dispatch.calls)-start_call
        src,allrows=residual_words(t,y);row.update(output_sha256=src,all_rows_sha256=allrows,tiles=counts,audited_wall_s=time.monotonic()-start)
        need(row['input_sha256']!=src,'unchanged hidden state');x=y
        w['fa_launches']+=1
        for key,n in counts.items():w['projection_tile_calls'][key]+=n
        ls._memory(t,0,ref.RESERVE,ref.LIMIT)
    t.npu.synchronize();w['stack_wall_with_oracles_s']=time.monotonic()-begin
    v,a=io.finish(p.layout,x,clocks);t.npu.synchronize();w['through_both_heads_s']=time.monotonic()-begin
    w.update(video=ref.fp32_receipt(t,v),audio=ref.fp32_receipt(t,a));verify_stack(w)


def _measure(t,npu,lib,auth,pack,r,deadline):
    need(pack==prereqs(auth), 'no unchecked in-process pack; C79/C82 original controls changed')
    import conditioning as con
    need(auth() is True and time.monotonic()+600<deadline,'insufficient reserved time for two full walks')
    ls.bp._runtime_guard(t);t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'})
    kw,tags,pres=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,pres);del kw,tags
    need(p.receipt()==pack['packing'],'wrong primary packing');r['packing']=p.receipt();r['fixture_seed']=ref.SEED
    with ExitStack() as resources, warnings.catch_warnings(), t.inference_mode():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*')
        obj=object_for(pack);_,path=resources.enter_context(c.sealed_kernel_object(obj));handle=lib.fa910a_register(os.fsencode(path),SYMBOL.encode());need(handle,'sealed C79 registration failed');del obj
        dispatch=_INT8Dispatch(lib)
        st=resources.enter_context(ls.open_store(t,npu,dispatch,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False));need(st.stats['full_sha256']==ls.bp.FULL_SHA and st.stats['fills']==[1]*10+[0]*40 and st.stats['registrations']==4 and st.stats['marker_count']==200,'wrong genuine 10+1 store')
        io=ref._head(st,t,auth);x,meta,clocks=fixture.fixture(t,p,io);aux=fixture.prepare_inputs(t,st,x,meta);need(list(meta['times'])==pack['model_times'] and list(clocks)==pack['head_role_times'] and h(meta['position_ids'].detach().cpu().contiguous().numpy())==ref.PACK_PINS['fp32_position_sha256'] and meta['live']==L,'clock/key/position mismatch')
        r.update(input_live_sha256=PRE,model_times=meta['times'],head_clocks=clocks,head_weight_sha256=pack['head_weight_pins'],memory_before=ls._memory(t,lb.workspace_bytes(N,N),ref.RESERVE,ref.LIMIT))
        op=_Primary(t,npu,lib,handle,auth,pack['first_fa_hash']);r['walks']={};estimate=160.
        for i,label in enumerate(('first','repeat')):
            need(auth() is True and time.monotonic()+(2-i)*estimate+30<deadline,'insufficient time for complete preregistered walks');r['phase']=label
            start=time.monotonic();before=st.stats['h2d_bytes'];t.npu.reset_peak_memory_stats(0);w=r['walks'][label]={}
            walk(t,st,io,p,x,meta,clocks,aux,op,w,dispatch=dispatch);elapsed=time.monotonic()-start
            w.update(peak_allocated=t.npu.max_memory_allocated(0),peak_reserved=t.npu.max_memory_reserved(0),audited_pass_wall_s=elapsed,h2d_bytes=st.stats['h2d_bytes']-before)
            need(w['peak_reserved']<=ref.LIMIT and st.stats['fills']==[1]*10+[i+1]*40 and w['h2d_bytes']==40*st.stats['slot_payload_bytes'],'wrong residency/traffic/allocator cap');estimate=max(estimate,elapsed)
            if label=='repeat':compare_walks(r['walks']['first'],w)
        r['staging']=st.stats;r['actual_full_returns']=2;r['total_raw_fa_launches']=sum(w['fa_launches'] for w in r['walks'].values())
    need(auth() is True and time.monotonic()<deadline,'expired during cleanup')


def main():
    pp=argparse.ArgumentParser();pp.add_argument('--diagnostic',action='store_true',required=True);pp.parse_args()
    import round43_cases as cases
    from round43_guard import verified
    registration(cases);c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker')
    c.write_new(ROOT/'attempt.json',json.dumps(dict(run_id=RUN,pid=os.getpid())).encode());signal.signal(signal.SIGTERM,c.stop_on_term);start=time.monotonic()
    r=dict(run_id=RUN,completed=False,phase='prereqs',scope='two identical synthetic upstream fixture evaluations with independently qualified C79 primary FA; no old downstream numerical/timing reference',full_clip=False,production_admitted=False,cuda_compared=False,actual_full_returns=0,generation_nfe=0,collectives=0,build=False)
    try:
        auth=verified(ROOT,'c80');q=prereqs(auth);r['reviewed']=dict(q['pins']);r['short_stack_separately_qualified']=q['c82_summary'];r['anchors']=ANCHORS
        so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(h(c.read_small(so,4<<20))==ref.OMP,'libgomp mismatch');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['runtime']={}
        c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:_measure(t,n,lib,auth,q,r,start+LIMIT));need(auth() is True and r['runtime']['process_math_modes_restored'] is True,'runtime restoration or lease failed');r.update(completed=True,phase='two_audited_primary_returns')
    except Exception as e:
        r.update(error_type=type(e).__name__,error=str(e)[:640]);r['actual_full_returns']=sum(w.get('audited_pass_wall_s') is not None for w in r.get('walks',{}).values())
    r['attempt_wall_s']=time.monotonic()-start;blob=(json.dumps(r,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode();need(len(blob)<128<<10,'oversize receipt');c.write_new(ROOT/'receipt.json',blob);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
