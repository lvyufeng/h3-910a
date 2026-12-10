"""C122: fresh *one image per role* C102-equivalent producer for a fixed PNG pair.

No activations, limbs or model objects survive a request. No text encoder,
refiner, augmentation, DiT or sampler here. The sink gets the two CURRENT clean
NPU FP32 planes, in first/last order, suitable for the unchanged R437 front.

First measure with --diagnostic on a new C122 lease (1300/1440): lean arm
first, independently reload + run full C102 AFTER it, compare BOTH current
planes bit-for-bit and per-real-site work, and require runtime restoration. Each
arm hashes and loads the original file anew; the second may have warm OS pages
and kernels. Only the C102 historical times are measurements until C122 runs.
A later private controller can call execute_pair() only after pinning the
original positive C122 receipt AND execution gate in its own source manifest.
No permission to run a card, and no timed result, is conveyed by this source.
"""
from __future__ import annotations
import argparse,ctypes,gc,hashlib,inspect,json,math,os,re,signal,sys,time,traceback,warnings
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType
if __package__:
    from . import c102_deterministic_pair as full
else:
    import c102_deterministic_pair as full
old=full.old;need=old.need
RUN='e2e20261210c122';ROOT=Path('/home/h3-convrot-i8-'+RUN);LIMIT,MARGIN=1300,1440
MODULE='c122_lean_conditioning.py';REQUEST='868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1'
C102='ff512403e20b00502f657f1993d8aeaa5202cb31709fa7c0c7026adf80ef38b9';G102='0be54298f8f9879a599313882c5fcb92d222783a77a40272651802411a658aa1';S102='d9c525c64a54bced1b8344dd6c942ace1f01539ff1a1cc2f150b86abbde58ac9'
SOURCE={**old.PINS,'c96_real_input.py':full.ENGINE,'c102_deterministic_pair.py':S102}
IMAGES={'first':'b9c48c56738f24b8983a8ec0cc3fb9bb752ddc2aa83844192e37fc17015df478','last':'7cbd7719bdbef445382a6dee1be6cd47b44ba29df9bd36fa7bec0dc08f0042ff'}
ROWS={'first':'515e862ff77e0cb97648355f81e337a67e936f9b267a1c34c018ad13120da550','last':'4abfe3bd9304a11617f6e067bf056865b5c08f07358398c23360156d330c8ef5'}
PAIR='8e23bca8258e78a3c1788f0e6bf1514f699b6d0f3e18594691caf326f7ecff9f';WITNESS=dict(activation=2**-12,weight=2**-12,range=131072.,small_negative=-2**-32)

def sha(b):return hashlib.sha256(b).hexdigest()

def object_(raw):
    def unique(pairs):
        d=dict(pairs);need(len(d)==len(pairs),'duplicate JSON key');return d
    d=json.loads(raw,object_pairs_hook=unique);need(isinstance(d,dict),'expected object');return d

def historical(raw):
    need(sha(raw)==C102,'different original C102');d=object_(raw);need(d['run_id']==full.RUN and d['completed'] is d['c102_qualified'] is d['sampled_pair_qualified'] is d['runtime']['process_math_modes_restored'] is True and d['phase']=='all_traces_and_real_pair_repeated' and d['disposition']=='PASS_SAMPLED_VAE_PAIR_ONLY' and d['patch_k_limit']==256 and d['corrected_conv_sites']==34 and d['sampled_per_site_per_encode']==3 and d['published_pair_sha256']==PAIR and d['corrected_witness']==WITNESS and d['denoiser_forwards']==0,'C102 not a verified encoder-only control')
    for role in IMAGES:
        need(d['repeat_different_fp32_words'][role]==0 and d['trace_drift'][role]['different_inputs']==d['trace_drift'][role]['different_outputs']==0 and all(d['actual'][role+':'+leg]['image_sha256']==IMAGES[role] and d['actual'][role+':'+leg]['output_sha256']==ROWS[role] and d['trace_counts'][role+':'+leg]==279 for leg in ('0','1')),'wrong image role/rows or repeated trace');
    return d

def _identity(c,root,auth):
    import pair_c50 as c50
    root=Path(root);con=old._conditioning();con._target(auth);need(root==Path.cwd()==Path(__file__).resolve().parent and root.parent==Path('/home') and c.private_dir(root) and all(Path(m.__file__).resolve().parent==root for m in (c,con,c50,full,old)),'private staged worker required');gate=object_(c.read_small(root/'execution-gate.json',16384,private=True));src=gate['sources'];rid=gate['run_id'];need(re.fullmatch(r'e2e[0-9]{8}c[0-9]+',rid) and root.name=='h3-convrot-i8-'+rid and gate['scope']=='convrot_ts58_card0_c'+rid.rsplit('c',1)[1] and src.get(MODULE)==c.digest(c.read_small(root/MODULE,131072,private=True)),'unexpected run root, scope or worker source')
    for k,h in SOURCE.items():need(src.get(k)==h==c.digest(c.read_small(root/k,131072,private=True)),'wrong staged '+k)
    gp=c.read_small(full.ROOT/'execution-gate.json',16384,private=True);need(sha(gp)==G102 and c.private_dir(full.ROOT) and object_(gp)['run_id']==full.RUN and all(src.get(k)==v for k,v in object_(gp)['sources'].items() if k!='round43_cases.py'),'C102 source/gate drift');h=historical(c.read_generated(full.ROOT/'receipt.json',131072,root=full.ROOT));need(c.private_dir(old.ROOT) and c.private_dir(c50.ROOT),'nonprivate C96/C50 control');full.prior(c.read_small(old.ROOT/'receipt.json',131072,private=True),os.environ);old.historical(c.read_small(c50.ROOT/'receipt.json',131072,private=True),os.environ);need(con.INPUT==IMAGES and auth() is True,'different original images or expired');return gate,h


def _fixed(cube):
    counter=dict(limb_pairs=0,split_products=0,max_k=0)
    def fixed(t,a,b):
        k=a.shape[1];counter['limb_pairs']+=1;counter['split_products']+=(k+full.KT-1)//full.KT;counter['max_k']=max(counter['max_k'],min(k,full.KT));return full.contract(t,a,b,cube)
    return fixed,counter


def _instance_scope(fixed):
    # Keep C96's EXACT context-manager body: use only C102's split-K cube in
    # private cloned globals, as C102.routed does. Never modify old._mm or
    # any imported module/class. Instance overrides restored by orig finally.
    body=old.override.__wrapped__;need(body.__globals__ is vars(old) and body.__name__=='override' and body.__globals__['_mm'] is old._mm and full.KT==256,'wrong convolution scope');return contextmanager(FunctionType(body.__code__,{**body.__globals__,'_mm':fixed},body.__name__,body.__defaults__,body.__closure__))


def _site_stats(st,sample_role):
    need(len(st)==34 and 'quant_conv' in st and all(name.startswith('encoder.') or name=='quant_conv' for name in st),'incomplete actual VAE sites '+sample_role)
    for name,z in st.items():
        need(type(z['calls']) is int and z['calls']>0 and z['samples']==3 and z['wide_mm']>0 and math.isfinite(z['max_abs_error']) and z['max_abs_error']>=0 and len(z['first_geometry'])==3,'missing actual convolution oracle '+name)
    return dict(sites=len(st),calls=sum(z['calls'] for z in st.values()),samples=sum(z['samples'] for z in st.values()),limb_pairs=sum(z['wide_mm'] for z in st.values()),max_abs_error=max(z['max_abs_error'] for z in st.values()))


def _encode_once(t,model,dev,auth,role,stages,open_rgb,sync):
    out={};times={}
    for key in ('first','last'):
        need(auth() is True and key not in out,'expired or duplicate actual encode');role[0]=key+':0';begin=time.monotonic()
        with open_rgb(key) as image:y=model.encode_image(image)
        sync();times[key]=time.monotonic()-begin;need(y.device.type=='cpu' and y.dtype==t.float32 and tuple(y.shape)==(350,96) and bool(t.isfinite(y).all()),'invalid original wrapper rows');need(full.words(t,y)==ROWS[key],'actual corrected '+key+' FP32 row mismatch');out[key]=y
    need(set(stages)=={'first:0','last:0'} and set(stages['first:0'])==set(stages['last:0']),'different per-role site sets');return out,times


def _stage_rows(t,rows,device,auth):
    need(auth() is True and set(rows)==set(IMAGES),'wrong current pair');y=tuple(rows[k].to(device).contiguous() for k in ('first','last'));need(all(x.device==device and x.dtype==t.float32 and tuple(x.shape)==(350,96) and full.words(t,x)==ROWS[k] for x,k in zip(y,IMAGES)) and full.words(t,t.cat(y))==PAIR,'ordered device pair differs');return y


def _lean(t,root,auth,h,report):
    import pair_c50 as c50
    import torch_npu
    from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE as VAE
    con=old._conditioning();con._target(auth);dev=t.device('npu:0');need((str(t.__version__),str(torch_npu.__version__))==('2.10.0+cpu','2.10.0.post7') and t.npu.device_count()==1 and t.npu.get_device_name(0)=='Ascend910A' and t.npu.current_device()==0 and t.is_inference_mode_enabled() and not t.is_autocast_enabled('npu') and not t.npu.matmul.allow_hf32 and not t.npu.conv.allow_hf32 and t.npu.is_jit_compile_false() and not t.distributed.is_initialized(),'wrong single-device/default runtime');con._check_source(VAE,old.WRAPPER);need(inspect.unwrap(VAE.encode_image).__globals__.get('MINIMAX_H3_KEYFRAME_ENCODE_SEED')==42,'changed seed');fixed,counters=_fixed(old._mm);report['native_witness']=c50.witness(t,dev);need(report['native_witness']==h['native_witness'],'wrong default native Conv3d mode');report['corrected_witness']=old.witnesses(t,dev,fixed,auth);need(report['corrected_witness']==WITNESS,'corrected arithmetic witness failed');witness_counts=counters.copy();comp=con.MODEL/'video_vae';ck=comp/'source/model.safetensors';need(con._sha(con._small(comp/'config.json',1<<20))==old.CFG,'VAE config drift');start=time.monotonic();stamp=con._weight_stamp(ck,con.VAE_WEIGHT,auth);report['weight_hash_s']=time.monotonic()-start;need(con.VAE_WEIGHT[1]==h['verified_weight_sha256'] and auth(),'different weights');start=time.monotonic();model=VAE(str(comp),device=dev,load_device=t.device('cpu'),encode_only=True,trust_remote_code=True);stages={};role=[None]
    try:
        need(not hasattr(model.model,'decoder') and con._stamp(ck.stat())==stamp and all(p.device.type=='cpu' and p.dtype==t.float32 for p in model.parameters()) and sum(p.nbytes for p in model.parameters())==721351552,'invalid genuine encoder');con._check_source(type(model.model.encoder),old.CNN);report['cpu_load_s']=time.monotonic()-start;start=time.monotonic();model.encoder_component.load_to_device();t.npu.synchronize();report['stage_s']=time.monotonic()-start;need(all(p.device==dev and p.dtype==t.float32 for p in model.parameters()),'invalid resident encoder');t.npu.reset_peak_memory_stats(0);initial_rng=full.rng(t,dev)
        with _instance_scope(fixed)(t,model.model,dev,auth,role,stages) as sites:
            need(len(sites)==34,'incomplete Conv3d replacement');rows,secs=_encode_once(t,model,dev,auth,role,stages,con._rgb,t.npu.synchronize);need(all(set(stages[k])==sites for k in stages),'encoder site not executed')
        need(initial_rng==full.rng(t,dev),'native per-image fork_rng was not restored');need(all('forward' not in mod.__dict__ for name,mod in model.model.named_modules() if name in sites),'per-instance kernel override leaked');report['actual']={key:dict(png_sha256=IMAGES[key],fp32_words_sha256=ROWS[key],audited_encode_s=secs[key],site_summary=_site_stats(stages[key+':0'],key)) for key in IMAGES};images={k:counters[k]-witness_counts[k] for k in ('limb_pairs','split_products')};report.update(witness_contractions=witness_counts,image_contractions=images,max_k=counters['max_k'],peak_reserved=t.npu.max_memory_reserved(0));need(images['limb_pairs']==sum(v['site_summary']['limb_pairs'] for v in report['actual'].values()) and counters['max_k']==256 and all(2*images[k]+witness_counts[k]==h['contractions'][n] for k,n in [('limb_pairs','full_limb_pairs'),('split_products','split_cube_products')]),'not exactly one corrected encode of each image');need(report['peak_reserved']<=12<<30 and con._stamp(ck.stat())==stamp,'memory/checkpoint seal');report['instance_overrides_restored']=True
    finally:
        start=time.monotonic();model.encoder_component.offload_to_cpu();t.npu.synchronize();need(all(p.device.type=='cpu' for p in model.parameters()),'encoder offload incomplete');report['offload_s']=time.monotonic()-start
    del model;gc.collect();t.npu.empty_cache();need(auth() is True,'expired after encoder cleanup');result=_stage_rows(t,rows,dev,auth);report.update(real_encode_calls=2,pre_noise_pair_sha256=PAIR);return result,stages


def _compare(t,candidate,reference,stages,baseline_sites):
    need(len(candidate)==len(reference)==2 and set(baseline_sites)=={'sites-'+k+'-'+i for k in IMAGES for i in ('0','1')},'full independent C102 repeat legs missing');comp={}
    for key,x,y in zip(('first','last'),candidate,reference):
        a=stages[key+':0'];_site_stats(a,key);need(x.device==y.device and x.dtype==y.dtype==t.float32 and x.shape==y.shape==(350,96),'incorrect live delivery geometry');diff=int((x.contiguous().view(t.int32)!=y.contiguous().view(t.int32)).sum().item());need(diff==0 and full.words(t,x)==full.words(t,y)==ROWS[key],'same-request direct FP32 word mismatch: '+key)
        for leg in ('0','1'):
            b=baseline_sites['sites-'+key+'-'+leg];_site_stats(b,key);need(set(a)==set(b) and all(all(a[site][f]==b[site][f] for f in ('calls','samples','wide_mm','first_geometry','max_abs_error')) for site in a),'per-site oracle/work mismatch: '+key+':'+leg)
        comp[key]=dict(words=x.numel(),different_words=diff,sha256=ROWS[key],sites_matched_both_legs=len(a))
    return comp


def _assert_full(report):
    need(report['c102_qualified'] is True and report['sampled_pair_qualified'] is True and report['published_pair_sha256']==PAIR and report['repeat_different_fp32_words']=={'first':0,'last':0} and report['corrected_conv_sites']==34 and report['sampled_per_site_per_encode']==3 and report['corrected_witness']==WITNESS and all(report['trace_counts'][k+':'+i]==279 and report['actual'][k+':'+i]['output_sha256']==ROWS[k] for k in IMAGES for i in ('0','1')),'full C102 control did not requalify')


def confirmation(t,root,auth,report,save,deadline):
    import run_i8_micro as c
    need(root==ROOT and report['run_id']==RUN and auth() and time.monotonic()+1000<deadline,'fresh C122 budget required for both arms');_,h=_identity(c,root,auth);report['phase']='lean_first';report['historical_c102_s']=h['elapsed_s'];r=report['candidate']={};t.npu.synchronize();st=time.monotonic();lean,sites=_lean(t,root,auth,h,r);t.npu.synchronize();r['model_cold_audited_pair_s']=time.monotonic()-st;save('01-current-lean',r)
    need(auth() and time.monotonic()+650<deadline,'insufficient budget for full C102 post-control; no endorsement');report['phase']='independent_full_c102';captured=[];original_sites={};base={'run_id':RUN}
    def publish(name,obj):
        if name.startswith('sites-'):need(name not in original_sites,'duplicate original site');original_sites[name]=obj
        save('full-'+name,obj)
    def compare_sink(a,b):
        need(not captured,'C102 repeated callback');captured.append((a,b))
    t.npu.synchronize();st=time.monotonic();full.execute_pair(t,root,auth,base,publish,compare_sink);t.npu.synchronize();report['full_control_audited_pair_s']=time.monotonic()-st;_assert_full(base);need(len(captured)==1,'no independent full C102 pair');report['comparison']=_compare(t,lean,captured[0],sites,original_sites);need(auth() and time.monotonic()<deadline,'expired after comparison');report.update(phase='both_pairs_verified',post_control={'actual':base['actual'],'contractions':base['contractions'],'trace_counts':base['trace_counts']},order=['model-cold-lean','independently-reloaded-full-c102'],warm_filesystem_possible=True,pair_sha256=PAIR);return None


def _positive(raw,pin):
    need(re.fullmatch('[0-9a-f]{64}',pin) is not None and sha(raw)==pin,'original C122 confirmation receipt mismatch');d=object_(raw);need(d['run_id']==RUN and d['request_sha256']==REQUEST and d['completed'] is True and d['phase']=='verified_same_request_image_pair_only' and d['runtime']['process_math_modes_restored'] is True and d['runtime']['device_scope']=='Ascend910A/physical0' and d['historical_c102_receipt_sha256']==C102 and d['generation_nfe'] is None and d['denoiser_forwards']==d['sampler_updates']==0 and d['pair_sha256']==PAIR and d['order']==['model-cold-lean','independently-reloaded-full-c102'] and d['candidate']['real_encode_calls']==2 and d['candidate']['instance_overrides_restored'] is True and d['candidate']['corrected_witness']==WITNESS,'C122 not numerically confirmed');need(all(d['comparison'][k]==dict(words=33600,different_words=0,sha256=ROWS[k],sites_matched_both_legs=34) and d['candidate']['actual'][k]['png_sha256']==IMAGES[k] and d['candidate']['actual'][k]['fp32_words_sha256']==ROWS[k] and d['candidate']['actual'][k]['site_summary']['samples']==102 for k in IMAGES),'C122 incomplete role-level proof');return d


def execute_pair(t,root,auth,report,save,pair_sink):
    """Post-confirmation entry for a separately registered seascape worker.

    Gate must include c122-consumer-admission.json containing exactly scope,
    request_sha256, and the independently reviewed c122_original {gate,receipt}.
    The host re-reads those exact original bytes. It never reads historical rows.
    Call once before strict text precision mode or the native C50 guard fails.
    """
    import run_i8_micro as c
    root=Path(root);g,h=_identity(c,root,auth);need(root!=ROOT and auth() and callable(pair_sink) and report.get('request_sha256')==REQUEST and 'c122_pair' not in report,'no repeat, unbound request or not a distinct consumer');raw=c.read_small(root/'c122-consumer-admission.json',16384,private=True);need(sha(raw)==g['sources']['c122-consumer-admission.json'],'unbound C122 consumer plan');p=object_(raw);need(set(p)=={'scope','request_sha256','c122_original'} and p['scope']=='c122-confirmed-single-image-per-role' and p['request_sha256']==REQUEST and set(p['c122_original'])=={'gate','receipt'},'bad consumer admission');pins=p['c122_original'];need(c.private_dir(ROOT) and auth(),'missing original C122 root');gb=c.read_small(ROOT/'execution-gate.json',16384,private=True);need(sha(gb)==pins['gate'],'different C122 execution gate');cg=object_(gb);need(cg['run_id']==RUN and cg['scope']=='convrot_ts58_card0_c122' and all(g['sources'].get(k)==v for k,v in cg['sources'].items() if k!='round43_cases.py'),'original C122 worker sources differ');_positive(c.read_generated(ROOT/'receipt.json',262144,root=ROOT),pins['receipt']);r=report['c122_pair']={};pair,stages=_lean(t,root,auth,h,r);del stages;need(auth() is True,'expired before sink');save('c122-pair',r);pair_sink(*pair)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--diagnostic',required=True,action='store_true');ap.parse_args();import run_i8_micro as c,round43_cases as cs
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong C122 marker');c.write_new(ROOT/'attempt.json',json.dumps(dict(run_id=RUN,pid=os.getpid())).encode());signal.signal(signal.SIGTERM,c.stop_on_term);start=time.monotonic();r=dict(run_id=RUN,request_sha256=REQUEST,completed=False,phase='gate',runtime={},historical_c102_receipt_sha256=C102,generation_nfe=None,denoiser_forwards=0,sampler_updates=0,full_clip=False,cuda_compared=False,production_admitted=False)
    def save(name,obj):
        b=(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode();need(len(b)<131072,'unbounded receipt');c.write_new(ROOT/(name+'.json'),b)
    try:
        from round43_guard import verified
        need(cs.CASES['c122'][:3]==('c122_lean_conditioning',LIMIT,MARGIN) and cs.parent('c122')==RUN and set(cs.files('c122'))==set(cs.files('c102'))|{MODULE},'requires independent C122 single-pair confirmation');auth=verified(ROOT,'c122');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(auth() and c.digest(c.read_small(so,4<<20))==old.GOMP,'expired or wrong OpenMP');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));deadline=start+LIMIT
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*');c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,*_:confirmation(t,ROOT,auth,r,save,deadline))
        need(auth() and time.monotonic()<deadline and r['phase']=='both_pairs_verified' and r['runtime']['process_math_modes_restored'] is True,'expired or restoration/confirmation incomplete');r.update(completed=True,phase='verified_same_request_image_pair_only')
    except Exception as e:
        r.update(error_type=type(e).__name__,error=str(e)[:700],location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}' for f in traceback.extract_tb(e.__traceback__)[-8:]]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['wall_s']=time.monotonic()-start;save('receipt',r);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
