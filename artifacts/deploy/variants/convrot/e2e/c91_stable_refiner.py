"""C91: fixed split-K FP32 output for all eight real token-refiner projections.

The outer C87 runner still owns the C84 condition projection, both C78
attention checks, actual Qwen rows and the two-pass full-chain gate. Only the
remaining eight weight-owner calls use the BF16 matrices with the C84 operand
bands / <=256 K fragments / fixed pairwise FP32 addition tree. They have NO
bias in the verified release. Round to BF16 once at the original matrix output
boundary. Check nearest-even admission on the same input, not historical output.
No CPU inference or activation persistence; no backend promotion or CUDA claim.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import ctypes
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
    from . import c87_conditioning_join as joined
else:
    import c87_conditioning_join as joined

proj=joined.projection
need=joined.need
RUN='e2e20261210c91';ROOT=Path('/home/h3-convrot-i8-'+RUN)
P87='b35e1208b0a7e210b3e4449c731148c873f9c86d238ccdad9748d575e373ee46'
J87='6c00a167f9f58afeb271ae8471a98ef62dd912fc3046b7c4895ae7d6dfd1ca6a'
M=734; K_TILE=256; N_TILE=1024
DIMS={'attn.qkv_proj':(21504,5376),'attn.out_proj':(5376,7168),'mlp.fc1':(28672,5376),'mlp.fc2':(5376,14336)}
SITES={f'token_refiner.blocks.{block}.{kind}':shape for block in (0,1) for kind,shape in DIMS.items()}
FAULT='token_refiner.blocks.0.attn.qkv_proj'
# Prespecified rows spanning all five C47 presentation runs. The column schedule
# includes both sides of Q|K|V / gate|up boundaries, independent of any data.
QROWS=(0,1,5,6,15,31,32,111,255,256,356,357,358,363,364,365,511,512,640,715,716,717,732,733)


def anchors(n):
    need(n in {v[0] for v in DIMS.values()},'unrecognized width');cols=[(i*(n-1))//(len(QROWS)-1) for i in range(len(QROWS))]
    if n==21504: cols[7:11]=[7167,7168,14335,14336]
    if n==28672: cols[11:13]=[14335,14336]
    return tuple(zip(QROWS,cols))


def prior(raw,env):
    need(hashlib.sha256(raw).hexdigest()==P87==env.get('H3_C87_RECEIPT_SHA256'),'wrong C87 receipt')
    r=json.loads(raw);row=r['passes']['repeat']['linear_io'][FAULT];first=r['passes']['first']['linear_io'][FAULT]
    need(r['completed'] is False and r['disposition']=='REJECT_OR_INCOMPLETE' and r['error']=='same-input projection result changed at '+FAULT and
         r['phase']=='joined_repeat' and r['actual_hidden']['words_sha256']==joined.attention.old.HIDDEN and
         r['passes']['first']['stations']['condition_projection']['bf16_words_sha256']==joined.PROJECTED and row['changed_output_with_identical_input'] is True and
         row['same_input_as_first'] is True and row['same_output_as_first'] is False and row['input_fp32_bytes_sha256']==first['input_fp32_bytes_sha256'] and row['output_fp32_bytes_sha256']!=first['output_fp32_bytes_sha256'],
         'C87 is not the admitted same-input projection drift')
    return r


def stable_linear(t,ref,weights,name,x,auth,proof):
    dev=t.device('npu:0');key=name+'.weight';need(name in SITES and weights.expected[key]==SITES[name] and name+'.bias' not in weights.expected,'unadmitted non-condition linear')
    n,k=SITES[name];need(x.device==weights.dev==dev and x.dtype==t.float32 and tuple(x.shape)==(M,k),'unadmitted real projection input');need(auth() is True,'expired at projection')
    # Invariant at each original model boundary: x is expanded BF16, not general
    # FP32 to be quietly requantized here. Never change the actual supplied rows.
    for i in range(0,M,64):
        stripe=x[i:i+64].contiguous();need(t.equal(stripe,ref._bf(t,stripe)),'non-BF16 model input')
    checks=anchors(n);bands=ref._bands(t,x);out=x.new_empty((M,n));sha=hashlib.sha256();zero=x.new_zeros(());proof.update(site=name,mnk=[M,n,k],k_tile=K_TILE,n_tile=N_TILE,uses_bias=False,input_bands=len(bands),wide_calls=0,checked=[],completed_columns=0)
    for i in range(0,n,N_TILE):
        need(auth() is True,'expired at weight tile');e=min(i+N_TILE,n);w=weights._read(key,i,e,sha);wp=ref._bands(t,w);y,calls=proj.sliced(t,bands,wp,M,e-i,k,proj.p.wide._mm,x);proof['wide_calls']+=calls
        # Actual release has no bias on these eight names. Do not perturb a
        # signed zero by adding a fabricated stream of bias zeros before RNE.
        need(bool(t.isfinite(y).all()),'nonfinite pre-round output');z=ref._bf(t,y);out[:,i:e].copy_(z)
        for row,col in checks:
            if i<=col<e:
                oracle=proj.independent(t,x[row],w[col-i],zero);word=int(ref.lane.word_store(t,z[row,col-i].reshape(1).contiguous())[0].item())&65535
                evidence=proj.judge(oracle,float(y[row,col-i].item()),word);proof['checked'].append(dict(row=row,column=col,observed_bf16=word,oracle_bf16=oracle['nearest_word'],nearest_unambiguous=oracle['unambiguous'],oracle_radius=oracle['radius'],**evidence))
        del w,wp,y,z;proof['completed_columns']=e
    weights._done(key,sha);a=proof['checked'];need(len(a)==len(checks) and {(d['row'],d['column']) for d in a}==set(checks),'missing fixed projection sample');need(all(d['passed'] and d['word_match'] and d['nearest_unambiguous'] for d in a),'full-K projection sample or BF16 word failed at '+name);proof['all_anchors_passed']=True;return out


@contextmanager
def fixed_sites(t,ref,root,authorize,save,proofs,masters):
    # The C87 joined_sites class derives from this private owner during each
    # pass. Its condition_proj override is untouched; super().linear() for the
    # other 8 sites resolves here. Never replace a module in installed code.
    need(Path.cwd()==Path(root)==Path(ref.__file__).resolve().parent==Path(joined.__file__).resolve().parent and not proofs and not masters,'private fresh scope required');base=ref._Weights
    class StableWeights(base):
        def linear(self,name,x):
            need(name in SITES,'unexpected non-C84 site');history=proofs.setdefault(name,[]);leg=len(history);need(leg<2,'too many site invocations');label=('first','repeat')[leg];p={'leg':label,'site':name};history.append(p)
            try:
                y=stable_linear(t,ref,self,name,x,authorize,p);bits=ref.lane.word_store(t,y.contiguous());need(tuple(bits.shape)==(M,SITES[name][0]) and bits.dtype==t.int16,'actual boundary words missing');words=bits.numel()
                if not leg:
                    need(name not in masters,'already captured');masters[name]=bits
                else:
                    need(name in masters,'missing complete prior producer output');prev=masters.pop(name);p['repeat_different_words']=int((prev!=bits).sum().item());p['repeat_compared_words']=words;need(not p['repeat_different_words'],'full-word repeat mismatch at '+name);del prev
                digest=joined._digest(bits);p['all_output_words_sha256']=digest;p['passed']=True;self.report['linear_gates'][name]=dict(route='C91 bias-free original BF16 weight / fixed split-K wide GEMM',anchor_count=len(p['checked']),all_anchors_passed=True,wide_calls=p['wide_calls'],full_bf16_words=words,all_output_words_sha256=digest,repeat_different_words=p.get('repeat_different_words'))
                return y
            finally:save(label+'-fixed-'+name,p)
    try:ref._Weights=StableWeights;yield
    finally:ref._Weights=base


def checked_all(proofs,masters):
    need(not masters and set(proofs)==set(SITES),'eight complete site repeats required')
    for name,rows in proofs.items():
        need(len(rows)==2 and rows[0].get('passed') is True and rows[1].get('passed') is True and all(z['all_anchors_passed'] for z in rows) and rows[1]['repeat_different_words']==0 and rows[1]['repeat_compared_words']==M*SITES[name][0] and rows[0]['all_output_words_sha256']==rows[1]['all_output_words_sha256'],'projection repeat incomplete at '+name)


def execute_joined(t,root,authorize,report,save,refined_sink=None):
    """Forward actual device-side rows via sink(rows,tags) only after full admission.

    C87's fixed condition projector, original reader, 2-pass refiner, all-key
    attention oracles, and exact final-word checks remain live. No previous
    failed downstream digest is accepted as a mathematical reference.
    """
    import chain_c43 as chain,text_refiner as ref,conditioning as con
    root=Path(root);con._target(authorize);need(root==Path.cwd()==Path(__file__).resolve().parent and chain.common.private_dir(root),'private C91 root required');c=chain.common
    need(c.digest(c.read_small(root/'c87_conditioning_join.py',1<<20,private=True))==J87,'C87 runner source drift');need(c.private_dir(joined.ROOT),'nonprivate C87 control');prior(c.read_small(joined.ROOT/'receipt.json',1<<20,private=True),os.environ);report['c87_reject_sha256']=P87
    proofs={};masters={};held=[];report['c91_expected_site_count']=len(SITES);report['c91_scope']='real FP16 Qwen -> C84 independently qualified condition projection -> eight new fixed-slice BF16 linears; both C78 attention gates at actual transformed inputs; no prior downstream output golden'
    def capture(y,tags):need(not held,'duplicate refined output');checked_all(proofs,masters);held.append((y,tags))
    def milestone(name,obj):
        # C87 records physical comparisons and throws on any prior gate failure.
        # Its nested final milestone must NOT be a C91 success signal yet.
        save('inner-02-refined' if name=='02-refined' else name,obj)
    # Do not include all 384 individual anchor rows inside the main receipt.
    # Each completed or failing site publishes its bounded dedicated evidence.
    try:
        with fixed_sites(t,ref,root,authorize,save,proofs,masters):joined.execute_joined(t,root,authorize,report,milestone,refined_sink=capture)
        checked_all(proofs,masters);need(len(held)==1 and report.get('joined_checks_passed') is True and authorize() is True,'C91 full joined gate incomplete')
    finally:
        report['c91_sites']={name:[dict(leg=x['leg'],completed_columns=x.get('completed_columns',0),checked=len(x.get('checked',[])),passed=x.get('passed',False),wide_calls=x.get('wide_calls',0),all_output_words_sha256=x.get('all_output_words_sha256'),repeat_different_words=x.get('repeat_different_words'),repeat_compared_words=x.get('repeat_compared_words')) for x in rows] for name,rows in proofs.items()}
    report.update(c91_verified=True,phase='all_eight_projections_and_joined_chain_pass');save('02-refined',dict(run_id=report.get('run_id'),scope='two genuine passes, full-word repeat, sampled full depth math only',projection_control=joined.PROJECTED,checked_full_k_dots_per_pass=len(SITES)*len(QROWS)+37,checked_final_words=report['passes']['repeat']['final_words_compared'],new_output=report['passes']['repeat']['stations']['refined'],production_admitted=False,cuda_compared=False))
    if refined_sink is not None:refined_sink(*held[0])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--diagnostic',action='store_true',required=True);ap.parse_args();import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',gate.packed(dict(run_id=RUN,pid=os.getpid())));signal.signal(signal.SIGTERM,c.stop_on_term);start=time.perf_counter();r=dict(run_id=RUN,completed=False,phase='gate',runtime={},production_admitted=False,cuda_compared=False,full_clip=False)
    def save(name,x):
        raw=gate.packed(x);need(len(raw)<=131072,'oversize receipt');c.write_new(ROOT/(name+'.json'),raw)
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c91');need(auth(),'expired lease');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==gate.GOMP,'openmp identity');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['phase']='runtime'
        def run(t,*_):t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});execute_joined(t,ROOT,auth,r,save)
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*');c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),run)
        need(r['runtime']['process_math_modes_restored'] and auth(),'restore/lease failed');r.update(completed=True,disposition='PASS_TWO_PASSES_SAMPLED_CONDITIONING_ONLY')
    except Exception as e:r.update(error_type=type(e).__name__,error=str(e)[:650],location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}' for f in traceback.extract_tb(e.__traceback__)[-8:]],disposition='REJECT_OR_INCOMPLETE');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['elapsed_s']=time.perf_counter()-start;save('receipt',r);return int(not r['completed'])
if __name__=='__main__':raise SystemExit(main())
