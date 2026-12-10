"""C87: two genuine joined Qwen -> C84 projection -> C78 two-layer refiner passes.

The fixed condition projector runs inside the native weight-owner's real linear
call. Return its actual checked tensor; never splice a receipt, a stored hidden,
C67's projection, or a C78 downstream result into the execution path. The other
eight linear calls retain their implementation. All artifacts here are metadata.
No sampler, CUDA output, AV clip or timing-parity claim. One private worker only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import warnings

if __package__:
    from . import c84_condition_projection as projection
else:
    import c84_condition_projection as projection

attention=projection.p
encoder=projection.enc
gate=projection.gate
need=projection.need
RUN='e2e20261210c87'
ROOT=Path('/home/h3-convrot-i8-'+RUN)
C84='ea31dd4815780fff411aa57e09dc13399b164c7ff52f1d397c9ddd236664ee52'
PROJECTED='aac712c74482c504f97d5a02d9929fba9c7db79f9d679721847f2d10d6e66aeb'
PINS={**projection.PINS,'c84_condition_projection.py':'7cf445d9abf79e30df46b4226ca99e2b7420bf673e5bb3652716c2f053fa342e'}
STATIONS={'qwen_rows_as_bf16','condition_projection','0_attn_residual','0_ffn_residual','1_attn_residual','1_ffn_residual','refined'}
LINEARS=('condition_proj',)+tuple(f'token_refiner.blocks.{i}.{site}' for i in (0,1) for site in ('attn.qkv_proj','attn.out_proj','mlp.fc1','mlp.fc2'))


def _check_dots(proof):
    checks=proof['anchors']
    need(proof['all_anchors_passed'] is True and proof['phase']=='projection_done' and
         proof['k_tile']==projection.KT and proof['n_tile']==projection.NT and proof['wide_calls']>0 and
         len(checks)==len(projection.A)==37 and {(a['row'],a['column']) for a in checks}==set(projection.A),
         'incomplete C84 projection anchors or arithmetic')
    for a in checks:
        need(a['passed'] is a['word_match'] is a['nearest_unambiguous'] is True and
             0<=a['abs_error_upper']<=min(a['abs_rel_bound'],a['conditioned_bound']) and
             a['observed_bf16']==a['oracle_bf16'],'projection anchor failed full-K nearest-word/condition gate')


def _output_station(v):return v==dict(shape=[734,5376],bf16_words_sha256=PROJECTED)


def admitted(raw,env,base):
    need(hashlib.sha256(raw).hexdigest()==C84==env.get('H3_C84_RECEIPT_SHA256'),'C84 control receipt changed')
    r=json.loads(raw)
    need(r['run_id']=='e2e20261210c84' and r['completed'] is True and r['phase']=='sampled_projection_and_full_repeat_pass' and
         r['disposition']=='PASS_SAMPLED_PROJECTION_ONLY' and r['sampled_projection_pass'] is True and
         r['production_admitted'] is r['cuda_compared'] is r['full_clip'] is False and
         r['candidate_repeat_different_bf16_words']==0 and r['compared_bf16_words']==734*5376 and
         r['sample_coordinates']==[list(a) for a in projection.A] and r['actual_hidden']==base['actual_hidden'] and
         r['projection_input']==base['refiner']['stations']['qwen_rows_as_bf16'],'C84 scope or original input not admitted')
    for label in ('candidate','repeat'):
        leg=r['legs'][label];_check_dots(leg)
        need(_output_station(leg['output']) and leg['tensors']=={k:v for k,v in base['refiner']['tensors'].items() if k.startswith('condition_proj.')},'wrong C84 projection bytes')
    return r


def _controls(c,root,env):
    data=[]
    for key in ('c52','c53','c56','c59','c61','c62','c67','c65','c73','c78','c84'):
        prior=Path('/home/h3-convrot-i8-e2e20261210'+key);need(c.private_dir(prior),'invalid prior directory');data.append(c.read_small(prior/'receipt.json',1<<20,private=True))
    encoder.controls(data[:6],env);base=attention.old.admit(data[6],data[7],env);attention.control(data[8],env);projection.prior(data[9],env);qualified=admitted(data[10],env,base)
    for name,pin in PINS.items():need(c.digest(c.read_small(root/name,1<<20,private=True))==pin,'unverified staged source '+name)
    return base,qualified,[c.digest(blob) for blob in data]


def _digest(x):
    """Private readback in bounded stripes; no raw activation enters receipt."""
    h=hashlib.sha256()
    for i in range(0,x.shape[0],32):h.update(x[i:i+32].detach().cpu().contiguous().numpy())
    return h.hexdigest()


def _compare_site(name,prior,row):
    if prior is None:return
    before=prior.get(name)
    need(before is not None and 'output_fp32_bytes_sha256' in before,'missing prior actual site: '+name)
    row['same_input_as_first']=row['input_fp32_bytes_sha256']==before['input_fp32_bytes_sha256']
    row['same_output_as_first']=row['output_fp32_bytes_sha256']==before['output_fp32_bytes_sha256']
    row['changed_output_with_identical_input']=row['same_input_as_first'] and not row['same_output_as_first']
    need(row['same_input_as_first'] and row['same_output_as_first'],
         ('same-input projection result changed at ' if row['changed_output_with_identical_input'] else 'upstream input changed before ')+name)


@contextmanager
def joined_sites(t,ref,root,auth,qualified,rr,tracked,prior,save,label,earlier,keep):
    need(Path.cwd()==root==Path(ref.__file__).resolve().parent==Path(attention.__file__).resolve().parent,'private scope required');original=ref._Weights;oldroot=attention.ROOT
    class JoinedWeights(original):
        def linear(self,name,x):
            need(name not in tracked and len(tracked)<len(LINEARS) and LINEARS[len(tracked)]==name,'unexpected linear execution order: '+name)
            info=tracked[name]={'input_fp32_bytes_sha256':_digest(x)}
            if name=='condition_proj':
                need(ref._stage(t,x)==qualified['projection_input'],'refiner constructed different projection input')
                proof={}
                try:
                    y=projection.fixed(t,self,x,auth,proof);_check_dots(proof);station=ref._stage(t,y)
                    need(_output_station(station) and self.report['tensors']==qualified['legs']['candidate']['tensors'],'new condition_proj not admitted: changed projection words or weight bytes')
                    proof['output']=station;self.report['linear_gates'][name]=dict(route='C84 fixed',wide_mm_calls=proof['wide_calls'],checked_anchors=len(proof['anchors']),qualified_output=station)
                finally:save(label+'-projection',proof)
            else:y=super().linear(name,x)
            info['output_fp32_bytes_sha256']=_digest(y);_compare_site(name,prior,info);return y
    try:
        attention.ROOT=root;ref._Weights=JoinedWeights
        with attention.substitute(ref,t,auth,rr,earlier,keep,save,label):yield
    finally:ref._Weights=original;attention.ROOT=oldroot


def _gate_attention(rr,label):
    sites=rr['candidate_attention'];need(set(sites)=={'0','1'},'missing refiner attention')
    for g in sites.values():
        need(g['passed'] is True and not g['oracles']['tree_vs_legacy_violations'] and not g['oracles']['repeat_wrong_fp32_words'],'independent references drifted')
        for leg in ('normal','repeat','poison'):
            z=g['legs'][leg];need(z['vs_vector']['passed'] and z['vs_tree']['passed'] and z['finite_summary'] and z['valid_keys']==734 and z['query_rows']==56*736,'incomplete full attention/anchor validation')
            if leg!='normal':need(z['live_word_diffs_vs_normal']==0,'repeat/poison differs')
            elif label=='repeat':need(z['priorpass_live_word_diffs']==0,'different words across complete passes')


def _two_passes(t,root,authorize,report,save,ref,fa,bp,hidden,tags,base,qualified):
    import conditioning as con
    gc.collect();t.npu.synchronize();con._permit(authorize)
    need(con.inspect_native_hidden(authorize=authorize,hidden=hidden,tags=tags)==qualified['actual_hidden'] and con._tensor_sha(tags)==base['presentation']['token_tags_sha256'],'actual hidden or tags changed')
    need(t.npu.mem_get_info(0)[0]>=4<<30 and t.npu.memory_reserved(0)+(4<<30)<=12<<30,'refiner lacks headroom');rows=hidden.contiguous().to(t.device('npu:0'));prior_attention={};prior_sites=None;prior_stations=None;first_words=None
    with bp.trusted_checkpoint() as ck:
        for label in ('first','repeat'):
            con._permit(authorize);report['phase']='joined_'+label;bundle=report['passes'][label]={};rr={'input_origin':'fresh true FP16 Qwen layer 50','input_rows_sha256':attention.old.HIDDEN};sites=bundle['linear_io']={};keep={};t.npu.reset_peak_memory_stats(0);t.npu.synchronize();st=time.perf_counter()
            with joined_sites(t,ref,root,authorize,qualified,rr,sites,prior_sites,save,label,prior_attention,keep):
                y=ref.refine(t,ck,rows,authorize=authorize,attention=fa.flash_attention_910a,report=rr)
            t.npu.synchronize();bundle['wall_including_evidence_and_weight_reads_s']=time.perf_counter()-st
            sts=rr['stations'];need(tuple(y.shape)==(734,5376) and y.device==t.device('npu:0') and y.dtype==t.float32 and rr['completed'] and rr['tensors']==base['refiner']['tensors'] and tuple(sites)==LINEARS and set(rr['linear_gates'])==set(LINEARS) and len(keep)==2 and not fa._CACHE,'incomplete refiner or unexpected attention backend');_gate_attention(rr,label)
            need(set(sts)==STATIONS and sts['qwen_rows_as_bf16']==qualified['projection_input'] and _output_station(sts['condition_projection']),'projection checked at producer but not at actual consumer')
            words=ref.lane.word_store(t,y.contiguous());bundle.update(stations=sts,linear_gates=rr['linear_gates'],tensor_digests={k:v['observed_sha256'] for k,v in rr['tensors'].items()},peak_reserved=t.npu.max_memory_reserved(0))
            need(bundle['peak_reserved']<=12<<30,'refiner HBM cap exceeded')
            if label=='first':first_words=words.clone();prior_sites=sites;prior_stations=sts.copy();prior_attention=keep
            else:
                bundle['station_drift']=[name for name in sorted(STATIONS) if sts[name]!=prior_stations[name]];bundle['all_final_bf16_word_differences']=int((words!=first_words).sum());bundle['final_words_compared']=words.numel()
                need(not bundle['station_drift'] and bundle['final_words_compared']==734*5376 and bundle['all_final_bf16_word_differences']==0,'downstream station/final words changed despite matched linear paths')
            save('summary-'+label,bundle);del words
    con._permit(authorize);return y


def execute_joined(t,root,authorize,report,save,refined_sink=None):
    """Future private caller: refined_sink(actual expanded-BF16 device rows, actual CPU tags).
    These large objects never enter the public report. No callback until all
    independent gates, both full passes AND restoration have succeeded.
    """
    import chain_c43 as chain,text_refiner as ref,conditioning as con
    root=Path(root);con._target(authorize);need(root==Path.cwd()==Path(__file__).resolve().parent and root==Path(chain.__file__).resolve().parent and chain.common.private_dir(root),'only private checked worker');need(callable(save) and (refined_sink is None or callable(refined_sink)) and 'passes' not in report,'duplicate execution or invalid callbacks');base,qualified,hashes=_controls(chain.common,root,os.environ);report.update(prior_receipt_sha256=hashes,caps=dict(gate.CAPS),passes={},projection_control=PROJECTED)
    bp=chain.ls.bp;bp._runtime_guard(t);attention.wide._runtime(t,authorize);fa=chain.configure_fa(root);need(not fa._CACHE,'unexpected legacy FA state');ref._check_attention(fa.flash_attention_910a);dev=t.device('npu:0');report['wide_witness']=attention.wide.witness(t,dev);report['wide_condition_witness']=ref._cube_proof(t,dev)
    def publish(md):need(md['hidden']['words_sha256']==attention.old.HIDDEN and md['vision_calls']==54 and md['text_calls']==50,'wrong encoder output');save('01-hidden',md)
    hold=[]
    def sink(hidden,tags):
        need(not hold,'more than one hidden output');new_rows=_two_passes(t,root,authorize,report,save,ref,fa,bp,hidden,tags,base,qualified);hold.append((new_rows,tags))
    encoder.execute_joined(t,root,authorize,report,publish,sink);need(len(hold)==1 and not fa._CACHE and report['rope']['restored'] is True and report['wide_attention']['restored'] is True,'incomplete encoder/refiner restoration');con._permit(authorize);report.update(joined_checks_passed=True,phase='verified_joined_rows',scope='true Qwen; independently sampled condition projection and both attention sites; all-word repeated outputs, no sampler/backbone/clip/CUDA parity');save('02-refined',dict(run_id=report.get('run_id'),stage='joined_conditioning_verified',projection_sha256=PROJECTED,new_output=report['passes']['repeat']['stations']['refined'],all_final_words_equal=True,production_admitted=False))
    if refined_sink is not None:refined_sink(*hold[0])


def main():
    a=argparse.ArgumentParser();a.add_argument('--diagnostic',action='store_true',required=True);a.parse_args();import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',gate.packed(dict(run_id=RUN,pid=os.getpid())));signal.signal(signal.SIGTERM,c.stop_on_term);st=time.perf_counter();r=dict(run_id=RUN,completed=False,phase='gate',runtime={},cuda_compared=False,production_admitted=False,full_clip=False)
    def save(name,obj):
        raw=gate.packed(obj);need(len(raw)<=131072,'oversize diagnostic receipt');c.write_new(ROOT/(name+'.json'),raw)
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c87');need(auth(),'expired lease');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==gate.GOMP,'openmp identity');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['phase']='runtime'
        def run(t,*_):t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});execute_joined(t,ROOT,auth,r,save)
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*');c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),run)
        need(r['runtime']['process_math_modes_restored'] and auth(),'runtime restoration/lease failed');r.update(completed=True,disposition='PASS_TWO_PASSES_SAMPLED_CONDITIONING_ONLY')
    except Exception as e:r.update(error_type=type(e).__name__,error=str(e)[:650],location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}' for f in traceback.extract_tb(e.__traceback__)[-9:]],disposition='REJECT_OR_INCOMPLETE');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['elapsed_s']=time.perf_counter()-st;save('receipt',r);return int(not r['completed'])
if __name__=='__main__':raise SystemExit(main())
