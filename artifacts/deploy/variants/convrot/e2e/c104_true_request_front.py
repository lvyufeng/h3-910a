"""C104: *front only*, source candidate. No generation, timing or parity score.

The 4090 reference is SGLang 0.5.23 (not the vLLM-Omni R126 49-call run).
Before model I/O a new operator must preregister a C104 lease, four immutable
JSONs (FILES), fresh reviewed positive C94/C100/C102 original receipts AND
original gates, and obtain an isolated C98 trace and consumed input readbacks
for the exact same resolved request. No defaults, generated clocks, seed 1200
assumption, SHA placeholders, or C51 synthetic activations. The diagnostic CLI
calls execute_front only in a fresh registered worker under with_checked_runtime.
An absent/negative dependency must never cause a model launch or benchmark.

Required independent input readback: at the admitted isolated SGL worker, bind
actual ingress PNG bytes & positive prompt, seed, released checkpoint, installed
RNG/packer/DiT sources and C98 execution receipt. Hash actual CPU-generator
video/audio initial target rows and actual clean/augmented keyframe rows in
first/last order; hash actual positive refined BF16 words, consumed input IDs,
modality tags, FP32 positions & row maps, and live packed first-block input
BF16 words. Do not fill these fields with predictions produced by this replay.
C98 observes both consumed sigma tables + actual dense NFE, not these inputs.
Only bounded original hashes/scalars travel between workers; no raw tensors.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,json,os,signal,struct,sys,time,traceback,warnings
from pathlib import Path
if __package__:
    from . import c98_sampler_trace as capture, conditioning as con, lane_sampler as sampler,packed_fl2va as pack
else:
    import c98_sampler_trace as capture,conditioning as con,lane_sampler as sampler,packed_fl2va as pack

RUN='e2e20261210c104';ROOT=Path('/home/h3-convrot-i8-'+RUN)
FILES=('c104-admission.json','c104-request.json','c104-c98-trace.json','c104-input-readback.json')
R94='eb545846d93186afb9280038ed3f900df8789dc2700d3b04b064b16104c4aab3';REFINED='4dd10969a4840aba966155d27f15449ffd5d082c1ef818302b493332f1b46dcb'
ENG94='e9d8fcdd58c7bf14fe250e6f3f4b6e26d1ccb386b0c868bca620e658555f6565';ENG102='d9c525c64a54bced1b8344dd6c942ace1f01539ff1a1cc2f150b86abbde58ac9'
LOCAL={'c91_stable_refiner.py':ENG94,'c94_condition_entry.py':'b6df5822d68ae7df577ccc1aa44419ffec344030fe35a689f9101fa43a023d58','c102_deterministic_pair.py':ENG102,'c98_sampler_trace.py':'3873e08f12f79984146bb26eeb5a3ec719859d3f4561e9810a483c7e7e4f2faf','sgl_schedule.py':'ca20ea9fd4304bcca8f3aa4bd31aad25b551239c40d06b1ed940dae93585aa15','lane_sampler.py':'69c0a15a9fea121eb2a28a8676f38e9ca23fae6318e20c00c10e9c34a50b8af9','packed_fl2va.py':'1a03553b31d1ea672ee325abe20cef7650f252467481baefaca09a2e11b65dca','dit_io.py':'5b48c3884f85c33735856d7d6340d9fff013ee9782c231f0eefe2c3020eaff51'}
PACK_KEYS=('input_ids_sha256','presentation_tags_sha256','packed_tags_sha256','fp32_position_sha256','target_video_pos_sha256','audio_pos_sha256','img_pos_sha256','update_mask_sha256')
INPUT_KEYS=('video_sha256','audio_sha256','clean_cond_sha256','anchor_sha256','refined_bf16_words_sha256','live_front_bf16_words_sha256')
need=con.need

def sha(b):return hashlib.sha256(b).hexdigest()

def parse(raw):
    def unique(v):
        d=dict(v);need(len(d)==len(v),'duplicate JSON key');return d
    return json.loads(raw,object_pairs_hook=unique,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('invalid JSON number')))

def original(case,r):
    need(r['run_id']=='e2e20261210'+case and r['completed'] is True and r['runtime']['process_math_modes_restored'] is True and r['production_admitted'] is r['full_clip'] is r['cuda_compared'] is False,'HOLD: missing successful original '+case)
    if case=='c94':
        a=r['passes']['repeat'];need(r['c91_verified'] is True and r['phase']=='c94_verified' and r['engine_source_sha256']==ENG94 and a['all_final_bf16_word_differences']==0 and a['final_words_compared']==734*5376 and a['stations']['refined']==dict(shape=[734,5376],bf16_words_sha256=REFINED),'incomplete C94')
    elif case=='c102':
        need(r['c102_qualified'] is True and r['disposition']=='PASS_SAMPLED_VAE_PAIR_ONLY' and r['repeat_different_fp32_words']==dict(first=0,last=0) and r['corrected_conv_sites']==34 and r['denoiser_forwards']==0 and capture._digest(r['published_pair_sha256']),'incomplete C102')
        for k in ('first','last'):need(r['trace_counts'][k+':0']==r['trace_counts'][k+':1']>34 and r['trace_drift'][k]['different_inputs']==r['trace_drift'][k]['different_outputs']==0 and r['actual'][k+':0']['image_sha256']==con.INPUT[k],'C102 drift or different image')
    elif case=='c100':
        need(r['phase']=='two_corrected_tail_walks' and r['actual_full_returns']==2 and r['generation_nfe']==0 and r['successful_int8_launches']==5200 and set(r['walks'])=={'first','repeat'},'incomplete C100 fixture; cannot score')
        for w in r['walks'].values():need(len(w['layers'])==50 and w['prefix_layers_replayed']==45 and w['dense_tail_calls']==5 and w['successful_int8_launches']==2600,'incomplete C100 walk')
    else:raise ValueError('unknown prior')


def references(admission,req,trace,inputs):
    key=capture.request_sha256(req);need(admission['scope']=='isolated-sglang-convrot-front-only' and admission['request_sha256']==key,'wrong preregistered request');need((req['first_frame_sha256'],req['last_frame_sha256'],req['prompt_sha256'])==(con.INPUT['first'],con.INPUT['last'],sha(con.PRIMARY_PROMPT.encode())),'ingress bytes/prompt do not match genuine C31 conditioning')
    legacy,fields=capture.validate_trace(trace,request_sha=key,install_receipt_sha256=admission['install_sha256'],execution_receipt_sha256=admission['execution_sha256']);need(inputs['schema']=='h3.c104.isolated_sgl_consumed_inputs/v1' and inputs['stage']=='actual_first_positive_model_input' and inputs['runtime']==trace['runtime'] and inputs['request_sha256']==key and inputs['dit_sha256']==legacy['dit_sha256']==capture.sgl.DIT and inputs['seed']==req['seed'] and type(inputs['seed']) is int,'wrong actual ingress/provider/source')
    need(inputs['reference_kind']=='observed_native_tensor_words' and inputs['generator_device']=='cpu' and inputs['independent_generator_seeds']==[req['seed']]*4 and all(type(v) is int for v in inputs['independent_generator_seeds']) and inputs['rng_sources']==sampler.PINS and inputs['packing_sources']==pack.SOURCES,'unobserved or incompatible RNG/packing path');need(set(inputs['words'])==set(INPUT_KEYS+PACK_KEYS) and all(capture._digest(v) for v in inputs['words'].values()),'need complete consumed tensor hashes')
    clocks=tuple(capture._decode_clocks(trace['clock_words'][k+'_branch_t_f64le'],'d',legacy['effective_nfe'])[0] for k in ('video','audio','image_anchor','audio_ref_role'))
    return dict(request_sha256=key,reference_effective_nfe=fields['nfe'],sigma_tables_sha256=legacy['tables_sha256'],first_branch_clocks=clocks,first_model_clocks_hex=trace['clock_words']['model_unique_t_f32le'][0],reference_runtime=trace['runtime'])


def collect(c,auth):
    need(auth() is True and ROOT==Path.cwd()==Path(__file__).resolve().parent and c.private_dir(ROOT),'C104 requires a fresh private worker');gate=parse(c.read_small(ROOT/'execution-gate.json',65536,private=True));sources=gate['sources'];need(gate['run_id']==RUN and gate['scope']=='convrot_ts58_card0_c104' and all(sources.get(k)==v for k,v in LOCAL.items()),'staged provider/runner bindings changed')
    def read(root,name,maxbytes=131072):return c.read_small(root/name,maxbytes,private=True)
    for k,v in LOCAL.items():need(sha(read(ROOT,k))==v,'different staged file '+k)
    docs=[]
    for n in FILES:
        need(capture._digest(sources.get(n)), 'HOLD: external C104 admission/request/C98 trace/input readbacks must be bound to the gate: '+n);b=read(ROOT,n);need(sha(b)==sources[n],'wrong authority bytes: '+n);docs.append(parse(b))
    a,req,trace,inp=docs;need(a['schema']=='h3.c104.reviewed_admission/v1' and a['document_sha256']=={n:sources[n] for n in FILES[1:]} and set(a['originals'])=={'c94','c100','c102'},'wrong front admission');now=time.time_ns();need(type(a['not_before_ns']) is type(a['expires_ns']) is int and a['not_before_ns']<=now<a['expires_ns'],'outside reviewed request window');r={}
    for k,pins in a['originals'].items():
        root=Path('/home/h3-convrot-i8-e2e20261210'+k);need(c.private_dir(root) and all(capture._digest(pins[s]) for s in ('gate','receipt')),'missing original '+k);raw=read(root,'receipt.json',262144);g=read(root,'execution-gate.json',65536);need(sha(raw)==pins['receipt'] and sha(g)==pins['gate'] and parse(g)['run_id']=='e2e20261210'+k,'unbound original '+k);need(k!='c94' or sha(raw)==R94,'changed C94 original');r[k]=parse(raw);original(k,r[k])
    f=references(a,req,trace,inp);return a,req,f,inp['words'],r


def checked_producers(t,auth,save,controls):
    import c91_stable_refiner as encoder,c102_deterministic_pair as vae
    dev=t.device('npu:0');need(all(Path(m.__file__).resolve().parent==ROOT for m in (encoder,vae)),'wrong provider imports');held={}
    def pair(f,l):
        need(auth() and not held and all(x.shape==(350,96) and x.dtype==t.float32 and x.device==dev for x in (f,l)),'unverified/repeated pair callback');held['pair']=t.cat((f,l)).contiguous()
    rp={'run_id':RUN};vae.execute_pair(t,ROOT,auth,rp,lambda n,z:save('vae-'+n,z),pair);need(rp['c102_qualified'] is True and rp['published_pair_sha256']==controls['c102']['published_pair_sha256']==sampler._sha(held['pair']),'C102 actual output differs from qualified producer')
    # VAE first: its genuine historical probe requires the fresh default mode.
    # The text path executed by C94 then uses the strict mode before any model IO.
    t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});rr={'run_id':RUN};
    def text(y,tags):
        need(auth() and set(held)=={'pair'} and y.shape==(734,5376) and y.device==dev and y.dtype==t.float32 and tags.device.type=='cpu' and tags.shape==(734,) and tags.dtype==t.int64,'unverified/repeated refined callback');held.update(text=y,tags=tags)
    encoder.execute_joined(t,ROOT,auth,rr,lambda n,z:save('text-'+n,z),refined_sink=text);need(set(held)=={'text','tags','pair'} and rr['c91_verified'] is rr['joined_checks_passed'] is True and rr['passes']['repeat']['stations']['refined']==controls['c94']['passes']['repeat']['stations']['refined'],'C94 real callback not qualified');return held


def require_words(observed,expected,keys,report):
    bad=[k for k in keys if observed.get(k)!=expected[k]];report.update(observed_words=dict(observed),mismatches=bad);need(not bad,'HOLD: actual front differs from independent SGL readback: '+','.join(bad))


def _execute(t,report,save,front_sink,auth,bundle):
    """No assumed input/seed, no fake front object, no denoiser method exposed.
    Caller must itself supply an exclusive launcher/attempt/receipt with hard
    timeout. A fresh registration and evidence are checked again at this entry.
    """
    import dit_io as heads
    a,req,front,expected,prior=bundle;remaining=lambda:auth() is True and a['not_before_ns']<=time.time_ns()<a['expires_ns'];need(remaining(),'expired before model I/O');report.update(phase='real_producers',model_calls=0,sampler_updates=0,full_clip=False,matching_reference_claim=False,production_admitted=False,provider='SGLang-source front with C94/C102 IP handoffs; not vLLM-Omni request schedule',reference=front,prerequisite_receipts={k:v['receipt'] for k,v in a['originals'].items()});rows=checked_producers(t,remaining,save,prior);dev=t.device('npu:0')
    kw,tags,pres=con.prepare_c31_text(authorize=remaining);need(t.equal(tags,rows['tags']) and pres['prompt_sha256']==req['prompt_sha256'] and pres['input_files_sha256']==con.INPUT,'fresh presentation drift');p=pack.prepare(t,kw['input_ids'],tags,pres);del kw;pr=p.receipt();need([p.layout.text,p.layout.cond,p.layout.audio,p.layout.video,p.layout.pad]==[734,700,356,11200,2] and pr['cu_seqlens']==[0,12990,12992],'wrong geometry');position=p.position_on(dev);need(sampler._sha(position)==pr['fp32_position_sha256'],'position upload mismatch');clocks=front['first_branch_clocks'];md,roles=p.step(clocks[0],clocks[1],clocks[2],position);need(struct.pack('<'+'f'*len(md['times']),*md['times']).hex()==front['first_model_clocks_hex'],'real model clocks do not match native table')
    report['phase']='actual_noise_and_packing';video,audio,anc,proof=sampler.native_noise(t,rows['pair'].detach().cpu().contiguous(),seed=req['seed'],imgvid_cond_noise_aug=req['imgvid_aug'],device=dev);obs={k:pr[k] for k in PACK_KEYS};obs.update({k:proof[k] for k in ('clean_cond_sha256','video_sha256','audio_sha256','anchor_sha256')});text=rows['text'];obs['refined_bf16_words_sha256']=sampler._sha(heads.lane.word_store(t,text.contiguous()));need(obs['refined_bf16_words_sha256']==REFINED and all(sampler._sha(x)==obs[k] for x,k in ((anc,'anchor_sha256'),(audio,'audio_sha256'),(video,'video_sha256'))),'callback/upload corrupt');require_words(obs,expected,tuple(obs),report);need(remaining(),'expired before embedding');report['phase']='actual_fp32_input_projections'
    with heads.bp.trusted_checkpoint() as ck:
        io=heads.load_heads(t,ck,authorize=remaining);hidden=io.embed(p.layout,text,anc,audio,video);t.npu.synchronize();need(tuple(hidden.shape)==(12992,5376) and hidden.device==dev and hidden.dtype==t.float32 and bool(t.isfinite(hidden).all()),'wrong real request front');obs['live_front_bf16_words_sha256']=sampler._sha(heads.lane.word_store(t,hidden[:12990].contiguous()));require_words(obs,expected,PACK_KEYS+INPUT_KEYS,report)
    need(remaining(),'expired before front handoff');report.update(front_only_verified=True,phase='qualified_front_no_denoiser_call');save('verified-front',report)
    if front_sink is not None:front_sink(hidden,md,roles)


def execute_front(t,report,save,front_sink=None):
    import run_i8_micro as c
    from round43_guard import verified
    auth=verified(ROOT,'c104');bundle=collect(c,auth);return _execute(t,report,save,front_sink,auth,bundle)


def main():
    ap=argparse.ArgumentParser(description='Candidate front-only replay; requires independently captured live 4090 evidence.')
    ap.add_argument('--diagnostic',required=True,action='store_true');ap.parse_args()
    import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong C104 marker')
    c.write_new(ROOT/'attempt.json',json.dumps(dict(pid=os.getpid(),run_id=RUN)).encode());signal.signal(signal.SIGTERM,c.stop_on_term)
    r=dict(run_id=RUN,phase='external_admission',completed=False,runtime={},model_calls=0,sampler_updates=0,full_clip=False,production_admitted=False,matching_reference_claim=False);st=time.monotonic()
    def save(name,obj):
        need(isinstance(name,str) and name not in ('','.','..') and Path(name).name==name,'invalid receipt name');buf=(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode();need(len(buf)<=262144,'oversize summary');c.write_new(ROOT/(name+'.json'),buf)
    try:
        import round43_cases as cases
        from round43_guard import verified
        need(set(FILES)<=set(cases.files('c104')),'HOLD: C104 requires all four reviewed evidence files in the case manifest');auth=verified(ROOT,'c104');bundle=collect(c,auth)  # no runtime or model work on missing, failed, stale or incompatible evidence
        gomp=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(gomp,4<<20))=='611ff644ca35d5ea3f8442f539fc1e85b396507e4cf04cf2e2518f4d1e207a43','OpenMP identity');omp=ctypes.CDLL(str(gomp),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['phase']='runtime'
        def run(t,*_):_execute(t,r,save,None,auth,bundle)
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*');c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),run)
        need(auth() and r.get('front_only_verified') is True and r['runtime']['process_math_modes_restored'] is True and r['model_calls']==r['sampler_updates']==0,'incomplete front-only replay or restoration');r.update(completed=True,disposition='PASS_MATCHED_FRONT_WORDS_ONLY')
    except Exception as exc:
        r.update(disposition='HELD_OR_INCOMPLETE',error_type=type(exc).__name__,error=str(exc)[:650],location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}' for f in traceback.extract_tb(exc.__traceback__)[-9:]]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['elapsed_s']=time.monotonic()-st;save('receipt',r);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
