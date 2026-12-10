"""C112: one local R437-input/ConvRot-positive diagnostic. Not HTTP/TP8, SGL,
CUDA parity, a denoise interval or a clip. Requires an independently pinned
successful C110 host control. This run creates a NEW seascape request. No C51
fixture input, clocks or activation/output hashes are employed. See companion md.
"""
from __future__ import annotations
import argparse,ast,ctypes,gc,hashlib,importlib,inspect,json,math,os,signal,struct,sys,time,traceback,warnings
from contextlib import ExitStack,contextmanager
from pathlib import Path
from types import SimpleNamespace
if __package__:
    from . import c108_native_request as native,c104_true_request_front as front
else:
    import c108_native_request as native,c104_true_request_front as front

need=native.need;RUN='e2e20261210c112';ROOT=Path('/home/h3-convrot-i8-'+RUN);LIMIT,MARGIN=1800,1940
ADMISSION='c112-admission.json';C110_REQUEST='76c8a2f9bd1bb4b65bf72b4810ea3b244451f9b18f9f5ecb6769b9b79383ce9f'
PINS={'c94':front.R94,'c100':'cd5aff5c661ca312a422f7373b36773b128af9aaa910d8c632aad3efbb1dea7d','c102':'ff512403e20b00502f657f1993d8aeaa5202cb31709fa7c0c7026adf80ef38b9','c110':'d636a66016faeff0e1b8cb5d5b11052fb1f317382861ed37734f6c40f1efe53e'}
NATIVE={**native.PINS,'packed_sequence.py':'a206d2d2fb72a5b485f224e12a71ee867cef650e7b6fe52dabf575a9cd10acb9','condition_noise.py':'4b4d2d05e55124770fd288201cd1ebe612c9e6c647f0593a4d1381b5e175b108','packed_tokens.py':native.PACKED_TOKENS_ARCHIVE_SHA}
SRC={**front.LOCAL,'c108_native_request.py':'d0f4a2bdf90b8e18e37ded4c83be8630c60b57e85b767b3d490714b7be286841','c104_true_request_front.py':'f6995f76c331af58dec86f60fc2a57b131998eb6b3876089854aa75c5c8b0aeb','c100_tail_precision.py':'01dd5f2f33a485adbb251744d67d2a778d5c9d9e9bb20c3dbea3b117a5f6a456'}
CONDITION='8e23bca8258e78a3c1788f0e6bf1514f699b6d0f3e18594691caf326f7ecff9f';RAW='c0036ecb02375b12cc0c3980ba2de6c16b94b7c5133bc6c5a810601fe9d75239'
REQUEST={**native.PROFILE,'name':'c112-local-seascape-first-positive','prompt':front.con.PRIMARY_PROMPT,'input_files_sha256':dict(native.C31_IMAGES),'anchor_indices':[0,-1],'base_schedule':None,'partition':'fl2va','lora':False,'pdd':False,'edits':False,'model':'convrot-singleton-c100','setup':'local-r437-input-convention'}

def sh(x):return hashlib.sha256(x).hexdigest()

def validate_request(q):
    need(native._json(q)==native._json(REQUEST) and q['prompt']!=native.C31_PROMPT,'requires distinct preregistered local seascape');return sh(native._json(q))

def setup_control(r):
    need(r['run_id']=='e2e20261210c110' and r['completed'] is True and r['phase']=='observed_original_setup_only' and r['model_forward_calls']==0 and r['effective_nfe'] is None and r['request_sha256']==C110_REQUEST,'C110 is not a successful original host setup');s=r['setup'];need(s['request_sha256']==C110_REQUEST and s['original_request_dispatched'] is s['original_native_anchor_pack'] is s['model_loaded_here'] is False and s['effective_nfe'] is s['first_role_clocks'] is None and s['model_forward_calls']==s['sampler_updates']==0,'wrong C110 scope');geo=s['noise']['positional_seed_and_dims'];need(geo==dict(seed=REQUEST['seed'],latent_t=32,latent_h=28,latent_w=50,audio_t=178),'different native noise args');need(s['native_sources']=={k:NATIVE[k] for k in ('pipeline_minimax_h3.py','time_request.py','packed_tokens.py')},'wrong setup sources');return s

def originals(c,auth):
    need(auth() and ROOT==Path.cwd()==Path(__file__).resolve().parent,'private run required');g=front.parse(c.read_small(ROOT/'execution-gate.json',16384,private=True));src=g['sources'];raw=c.read_small(ROOT/ADMISSION,16384,private=True);need(sh(raw)==src[ADMISSION] and g['run_id']==RUN and all(src.get(k)==v for k,v in SRC.items()),'unregistered manifest or admission');a=front.parse(raw);key=validate_request(a['request']);need(key==a['request_sha256'] and a['scope']=='one-local-positive-no-update' and set(a['originals'])=={'c94','c100','c102','c110'},'bad reviewed C112 plan');r={}
    for k,item in a['originals'].items():
        d=Path('/home/h3-convrot-i8-e2e20261210'+k);need(c.private_dir(d) and native._digest(item['receipt']) and native._digest(item['gate']),'missing prior '+k);b=c.read_generated(d/'receipt.json',1<<20,root=d);gb=c.read_small(d/'execution-gate.json',16384,private=True);og=front.parse(gb);need(sh(b)==item['receipt']==PINS.get(k,item['receipt']) and sh(gb)==item['gate'] and og['run_id']=='e2e20261210'+k,'wrong original '+k);r[k]=front.parse(b)
        if k!='c110':
            front.original(k,r[k]);need(all(src.get(f)==v for f,v in og['sources'].items() if f!='round43_cases.py'),'inherited '+k+' worker source mismatch')
        else:
            need(sh(gb)=='e3fb32ab21177d59f03739a3aeb45280469bfd2ad348a04a8103684961a74a9b','changed original host-only C110 gate');setup_control(r[k])
    return r,key


def one_def(tree,name):
    defs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name];need(len(defs)==1,'missing native definition '+name);return defs[0]

def exact_fn(node,path,gl):
    need(not node.decorator_list,'unexpected decorated native method');body=ast.Module(body=[ast.parse('from __future__ import annotations').body[0],node],type_ignores=[]);exec(compile(ast.fix_missing_locations(body),str(path),'exec'),gl);return gl[node.name]

def constants(tree,ks):
    out={}
    for n in tree.body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ks:
            k=n.targets[0].id;need(k not in out,'duplicate native binding');out[k]=ast.literal_eval(n.value)
    need(set(out)==set(ks),'native constant missing');return out

def preparing(t,auth):
    # Import native small prep/branch modules only, *never instantiate* a pipeline,
    # native model or distributed group. Original method definitions are compiled
    # intact from the verified R437 pipeline and keep their actual globals below.
    need(auth(),'expired');sources={n:native._file(native.R437,n,h) for n,h in NATIVE.items()};mods={}
    for file in ('packed_tokens.py','condition_noise.py','packed_sequence.py','time_request.py','denoise_loop.py'):
        name=file[:-3];m=importlib.import_module(native.MOD+'.'+name);mods[name]=native._module(name,sources[file][0])
    get=lambda mod,name:native._fn(getattr(mods[mod],name),mods[mod],sources[mod+'.py'][0],name)
    patch=get('packed_tokens','minimax_h3_patchify_video_latent');cond=get('condition_noise','minimax_h3_imgvid_cond_noise_aug_rows');need(cond.__globals__['minimax_h3_patchify_video_latent'] is patch,'wrong native condition RNG dependency');pk=get('packed_sequence','minimax_h3_packed_sequence');schedule=get('time_request','minimax_h3_time_shift_sigmas');lp=mods['denoise_loop'];bc=lp.MiniMaxH3DenoiseBranch;native._fn(bc.forward_kwargs,lp,sources['denoise_loop.py'][0],'forward_kwargs');init=get('denoise_loop','minimax_h3_prepare_denoise_rows');pp,pr=sources['pipeline_minimax_h3.py'];doc=ast.parse(pr);cs=constants(doc,('_STEP_SIGMAS_VIDEO','_STEP_SIGMAS_AUDIO','MINIMAX_H3_IMGVID_COND_TIMESTEP','MINIMAX_H3_AUDIO_REF_COND_TIMESTEP'));need(cs['MINIMAX_H3_IMGVID_COND_TIMESTEP']==lp.MINIMAX_H3_IMGVID_COND_TIMESTEP and cs['MINIMAX_H3_AUDIO_REF_COND_TIMESTEP']==lp.MINIMAX_H3_AUDIO_REF_COND_TIMESTEP,'native role constants differ');import logging
    gl=dict(torch=t,logger=logging.getLogger('c112.original_build'),MiniMaxH3DenoiseBranch=bc,minimax_h3_time_shift_sigmas=schedule,minimax_h3_imgvid_cond_noise_aug_rows=cond,minimax_h3_packed_sequence=pk,**cs)
    bnode=native._one_type_method(pr,'MiniMaxH3Pipeline','_build_denoise_inputs');attrs={n.attr for n in ast.walk(bnode) if isinstance(n,ast.Attribute) and isinstance(n.value,ast.Name) and n.value.id=='self'};need(attrs <= {'device','_initial_noise','od_config','transformer'},'unsupported native builder self ABI: '+str(sorted(attrs)));build=exact_fn(bnode,pp,gl);step=exact_fn(one_def(doc,'_minimax_h3_step_schedule'),pp,gl)
    # The exact pinned no-PDD source can inspect .od_config only for the
    # absent PDD branch. Never create sessions, collective groups or model stubs.
    return SimpleNamespace(build=build,step=step,init=init,patch=patch,pp=pp,pr=pr,cs=cs,branch=bc,time=mods['time_request'])


@contextmanager
def raw_handoff(encoder,box):
    chain=encoder.joined.encoder;old=chain.execute_joined
    def with_raw(t,root,auth,r,publish,sink):
        def observed(x,tags):
            need('raw' not in box and auth() is True and x.device.type=='cpu' and x.dtype==t.float16 and x.shape==(734,5120) and front.con._tensor_sha(x)==RAW,'different genuine raw hidden');box.update(raw=x,raw_tags=tags);return sink(x,tags)
        return old(t,root,auth,r,publish,observed)
    try:chain.execute_joined=with_raw;yield
    finally:chain.execute_joined=old


def condition(t,auth,save,r):
    import c91_stable_refiner as encoder,c102_deterministic_pair as vae
    need(all(Path(m.__file__).resolve().parent==ROOT for m in (encoder,vae)),'private producer imports required');box={};rows={};dev=t.device('npu:0')
    def pair(a,b):
        need(not rows and auth() and all(x.device==dev and x.dtype==t.float32 and tuple(x.shape)==(350,96) for x in (a,b)),'wrong VAE pair');rows['pair']=t.cat((a,b)).contiguous()
    rp={'run_id':RUN};vae.execute_pair(t,ROOT,auth,rp,lambda n,z:save('vae-'+n,z),pair);need(rp['c102_qualified'] and rp['published_pair_sha256']==r['c102']['published_pair_sha256']==CONDITION,'wrong C102 output')
    def text(y,tags):
        need(set(rows)=={'pair'} and auth() and y.device==dev and y.dtype==t.float32 and tuple(y.shape)==(734,5376) and tags.device.type=='cpu' and tags.dtype==t.int64 and tags.shape==(734,),'wrong actual C94 return');rows.update(text=y,tags=tags)
    rr={'run_id':RUN};t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'})
    with raw_handoff(encoder,box):encoder.execute_joined(t,ROOT,auth,rr,lambda n,z:save('text-'+n,z),refined_sink=text)
    need(rr['c91_verified'] and rr['joined_checks_passed'] and rr['passes']['repeat']['stations']['refined']==r['c94']['passes']['repeat']['stations']['refined'],'wrong C94 checked output')
    need(set(box)=={'raw','raw_tags'} and t.equal(box['raw_tags'],rows['tags']) and front.con._tensor_sha(box['raw'])==RAW and front.sampler._sha(rows['pair'])==CONDITION,'joined callback binding changed');rows['raw']=box['raw'];return rows


def pack_first(t,src,s,rows,auth,report):
    geo=native._native_geometry(src.time);need(geo==s['noise']['positional_seed_and_dims'],'same-seed geometry not reproduced');observed={};case={}
    def noise(**kw):
        need(not observed and kw==geo and auth(),'wrong/double real RNG draw');patch=native._patch_observer(t,src.patch,observed,auth);fn=native._noise_body(src.pp,src.pr,t,patch)
        with t.device('cpu'):(v,a),proof=native._capture_noise(t,lambda:fn(None,**kw),observed,geo)
        need(proof==s['noise'],'prompt-independent C110 raw/video/audio draws differ');report['live_noise']=proof;case.update(video=v,audio=a);return v,a
    dev=t.device('npu:0');ctx=SimpleNamespace(device=dev,_initial_noise=noise,transformer=None,od_config=SimpleNamespace(step_execution=False))
    # A non-PDD prep context, not an imitation TP8 serving pipeline. Text is
    # the raw current [734,5120] output; refined rows are reserved for io.embed.
    built=src.build(ctx,task='fl2va',text_embeddings=rows['raw'],text_tags=rows['tags'],seed=geo['seed'],latent_t=geo['latent_t'],latent_h=geo['latent_h'],latent_w=geo['latent_w'],audio_t=geo['audio_t'],num_frames=REQUEST['frames'],num_steps=REQUEST['requested_steps'],video_shift=REQUEST['video_shift'],audio_shift=REQUEST['audio_shift'],base_schedule=None,visual_condition=rows['pair'].detach().cpu(),visual_condition_shape=None,audio_condition=None,ref_audio_t=None,visual_condition_shapes=[(1,28,50),(1,28,50)],keyframe_frame_indices=[0,-1]);need(not any(built.get(k) is not None for k in ('pdd_plan','audio_anchor','audio_edit','video_edit')),'unexpected branch');br=built['branch'];need(type(br) is src.branch and br.seq_len==12992 and br.used_len==12990 and br.text_len==734 and br.locked_audio_rows is None,'unexpected R437 layout')
    tables={role:native._sigmas(built['sigmas_'+role]) for role in ('video','audio')};need(tables==s['tables'] and set(case)=={'video','audio'},'actual native clock tables differ from C110');cs=src.cs;extra={cs['_STEP_SIGMAS_VIDEO']:built['sigmas_video'],cs['_STEP_SIGMAS_AUDIO']:built['sigmas_audio']};clk=src.step(SimpleNamespace(step_index=0,extra=extra));roles=tuple(clk[name] for name in native.CLOCK_ARGS);need(all(type(v) is float and math.isfinite(v) for v in roles),'invalid original native step clocks')
    v,a,anchor,none=src.init(positive=br,initial_video_rows=built['video_rows'],initial_audio_rows=built['audio_rows'],keyframe_cond_rows=built['cond_anchor'],audio_ref_rows=None,device=dev);need(none is None and t.equal(anchor,built['cond_anchor']) and v.shape==(11900,96) and a.shape==(356,32),'wrong native anchor pinning');fk=br.forward_kwargs(video_rows=v,audio_rows=a,**dict(zip(native.CLOCK_ARGS,roles)));need(all(fk[k].device==dev for k in ('x','audio_x','inverse_indices','unique_timesteps','img_position_ids','prompt_embeds','token_tags')) and not any(k in fk for k in ('pdd_step','video_target_timesteps','audio_target_timesteps')),'wrong native packed kwargs');need(fk['prompt_embeds'].shape==(734,5120) and t.equal(fk['prompt_embeds'].cpu(),rows['raw']),'wrong raw text branch')
    actual_times=fk['unique_timesteps'].detach().cpu();ids=fk['inverse_indices'].reshape(-1).detach().cpu();tag=fk['token_tags'].reshape(-1).detach().cpu();pos=fk['img_position_ids'].reshape(12992,3).contiguous();need(ids.shape==tag.shape==(12992,) and actual_times.dtype==t.float32 and ids.dtype==tag.dtype==t.int64,'wrong time/tag rows');need(t.equal(tag[:734],rows['tags']) and t.equal(tag[734:1434],t.zeros(700,dtype=t.int64)) and bool((tag[1434:1790]==2).all()) and bool((tag[1790:12990]==0).all()) and bool((tag[12990:]==-1).all()),'incompatible layout/tags');need(t.equal(br.img_pos,t.cat((t.arange(734,1434),t.arange(1790,12990)))) and t.equal(br.audio_pos,t.arange(1434,1790)) and t.equal(br.update_mask,t.arange(11900)>=700) and bool(br.audio_update_mask.all()),'R437 live layout not single-C100 compatible')
    # Consume ORIGINAL branch packed RHS (both scatters and original pinned
    # anchors). Derive segments from observed per-row inverse/tags, not p.step
    # guessing. Ensure the two independent time streams plus visual role map.
    flat=fk['x'].reshape(12992,96);audio=fk['audio_x'].reshape(12992,32)[1434:1790].contiguous();anchor=flat[734:1434].contiguous();video=flat[1790:12990].contiguous();need(t.equal(video.cpu(),case['video']) and t.equal(audio.cpu(),case['audio']) and t.equal(anchor,built['cond_anchor']),'native first packed values diverge from prepared rows');from itertools import groupby
    ti=actual_times.tolist();word=t.tensor(roles[:3],dtype=t.float32).tolist();need(ti==sorted(set(word)) and ids.min().item()>=0 and ids.max().item()<len(ti),'unexpected native model role set');true=actual_times[ids];need(all(bool((true[i:j]==k).all()) for i,j,k in ((0,734,word[0]),(734,1434,word[2]),(1434,1790,word[1]),(1790,12992,word[0]))),'observed first time role does not span expected rows');segs=[];start=0
    for (iv,tag_value),g in groupby(zip(ids.tolist(),tag.tolist())):
        stop=start+sum(1 for _ in g);segs.append((start,stop,iv,tag_value));start=stop
    # C43 semantically marks pad with a geometric tag even though native token_tags=-1.
    need(segs[-1][:2]==(12990,12992) and segs[-1][3]==-1,'unexpected padding');segs[-1]=(*segs[-1][:3],0);md=dict(live=12990,position_ids=pos.float().contiguous(),segments=tuple(segs),times=tuple(ti));report.update(native_tables=tables,role_names=native.CLOCK_ARGS,model_role_f64le=native._fp_words(roles,'d'),unique_f32le=native._fp_words(ti),inverse_sha256=native._metadata(t,ids)['words_sha256'],position_fp32_sha256=front.sampler._sha(md['position_ids']),augmented_anchor_sha256=front.sampler._sha(anchor),native_source_ids=NATIVE,anchor_rows=700,prompt_word_boundary=RAW);return (anchor,audio,video),md,tuple(word)


def evaluate(t,npu,lib,root,auth,controls,rows,media,md,clocks,w):
    import c100_tail_precision as m
    import numpy as np
    core=m.core;lb=core.lb;ref=m.ref;ls=m.ls;need(md['live']==core.L and auth(),'invalid primary input');m.wide._runtime(t,auth);w['wide_cube']=m.wide.witness(t,t.device('npu:0'));pins=controls['c100']['reviewed'];need(pins==m.PINS,'wrong C100 object/qualification provenance');obj=core.object_for({'pins':pins});layout=ref.dit.Layout(734,700,356,11200,2)
    # Keep C100's signed two-key-tile cancellation control before the walk.
    dev=t.device('npu:0');q0=t.zeros((16,128),device=dev,dtype=t.float16);q0[:,0]=1.;k0=t.zeros((32,128),device=dev,dtype=t.float16);v0=t.zeros_like(k0);k0[0,0]=2**-13;k0[16,0]=-2**-13;v0[0]=4096.;v0[16]=-4096.;wy,wd,wr=m._tile(t,q0,m._chunks(t,k0,v0,32,16),m.wide._mm);need(bool(((wy-.03125).abs()<.0001).all()) and bool((wr<=m.wide.COEFF_L1_REL).all()) and bool(((wd>31)&(wd<=32)).all()),'different wide tail cancellation');w['tail_witness']=float(wy[0,0].item());del wy,wd,wr,q0,k0,v0
    def checks(q,k,v,y,row):
        gold=core.fixed.fixed(t,q,k,v,core.ANCHORS,core.L,core.raw.q65.SCALE).cpu().numpy();stock=core.raw.q65.reference_rows(t,q,k,v,anchors=core.ANCHORS,live=core.L,scale=core.raw.q65.SCALE).cpu().numpy();samples=t.stack([y[0,h,i] for h,i in core.ANCHORS]).cpu().contiguous().numpy()
        for refrows,name in ((gold,'tree'),(stock,'vector')):
            g=core.raw.q65.metrics(np,samples,refrows,'real');row[name]={k:g[k] for k in ('passed','words','max_abs','violations','max_row_rrmse')};need(g['passed'] and g['words']==len(core.ANCHORS)*128,'layer-specific '+name+' oracle failed')
        row.update(sample_sha256=core.h(samples),reference_sha256=core.h(gold),vector_reference_sha256=core.h(stock))
    with ExitStack() as stack:
        _,path=stack.enter_context(m.c.sealed_kernel_object(obj));handle=lib.fa910a_register(os.fsencode(path),core.SYMBOL.encode());need(handle,'sealed C79 registration failed');del obj
        ds=core._INT8Dispatch(lib);st=stack.enter_context(ls.open_store(t,npu,ds,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False));need(st.stats['full_sha256']==ls.bp.FULL_SHA and st.stats['registrations']==4 and st.stats['marker_count']==200 and st.stats['fills']==[1]*10+[0]*40,'unexpected original store');io=ref._head(st,t,auth);w['memory_before']=ls._memory(t,lb.workspace_bytes(core.N,core.N),ref.RESERVE,ref.LIMIT);t.npu.reset_peak_memory_stats(0);need(controls['c100']['head_weight_sha256']=={k:v[2] for k,v in ref.dit.PINS.items()},'wrong head weights');x=io.embed(layout,rows['text'],*media);co,si,tv,segments,live=core.fixture.prepare_inputs(t,st,x,md);last,_=core.residual_words(t,x);w.update(first_input_live_sha256=last,layers=[],raw_c79_launches=0,tail_dense_calls=0,tail_wide_mm=0);op=core._Primary(t,npu,lib,handle,auth,None);mstart=st.stats['h2d_bytes']
        for idx in range(50):
            need(auth(),'expired before layer');r={'index':idx,'input_sha256':last};w['layers'].append(r);at=len(ds.calls)
            def attention(q,k,v,n_pad):
                need(n_pad==2 and tuple(ds.calls[at:])==core.KERNEL_ORDER[:13] and 'backend' not in r and int(t.npu.current_stream().npu_stream)==op.stream and auth(),'wrong raw attention call');need(all(z.device==t.device('npu:0') and z.dtype==t.float16 and tuple(z.shape)==core.raw.G.shape and z.is_contiguous() and bool(z.isfinite().all()) for z in (q,k,v)),'wrong actual q/k/v');scaled=(q*core.raw.q65.SCALE).contiguous();need(bool(scaled.isfinite().all()),'nonfinite scaled Q');cert=r['domain']={};m.base.certify(t,scaled,k,auth,cert,live=core.L)
                if idx<45:
                    for key,z in zip(('q','k','v'),(scaled,k,v)):core.raw.f64.copy_to_nz(z,op.buf[key],core.raw.G)
                    op.buf['o'].fill_(float('nan'));op.buf['l'].fill_(float('nan'));args=(handle,core.SYMBOL.encode(),32,*(op.buf[n].data_ptr() for n in core.raw.f64.BODY));f={};raw=core.raw.f64.FenceBridge(lib,t.npu.synchronize,args,op.stream,before=True,after=True,trace=f);raw.fa910a_launch(*args,ctypes.c_void_p(op.stream));t.npu.synchronize();need(f==dict(pre_torch_fence=True,pre_raw_stream_sync_rc=0,launch_rc=0,post_raw_stream_sync_rc=0),'C79 fence/launch');out=core.raw.f64.torch_unpack(op.buf['o'],core.raw.G);need(bool(out.isfinite().all()) and bool(op.buf['l'].isfinite().all()),'incomplete C79 output');r['backend']='sealed-C79';w['raw_c79_launches']+=1
                else:
                    d=r['dense']={};out=m._dense(t,scaled,k,v,core.L,auth,d,qt=m.QT,kt=m.KT,mm=m.wide._mm);t.npu.synchronize();r['backend']=m.BACKEND;w['tail_dense_calls']+=1;w['tail_wide_mm']+=d['wide_mm_calls']
                checks(q,k,v,out,r);return out
            with st.layer(idx) as layer:y,_,ct=lb._once(t,layer,x,co,si,tv,segments,live,attention,tile=1024,collect=False,poison=False)
            need(ct==dict.fromkeys(lb.OPS,13) and tuple(ds.calls[at:])==core.KERNEL_ORDER and r['tree']['passed'] and r['vector']['passed'],'projection/attention audit');new,allrows=core.residual_words(t,y);need(new!=last,'unchanged residual');r.update(output_sha256=new,all_rows_sha256=allrows,tiles=ct,successful_int8_launches=len(ds.calls)-at);x=y;last=new;ls._memory(t,0,ref.RESERVE,ref.LIMIT)
        need(w['raw_c79_launches']==45 and w['tail_dense_calls']==5 and w['tail_wide_mm']==5*3*core.H*math.ceil(core.N/m.QT)*math.ceil(core.L/m.KT) and len(ds.calls)==2600 and st.stats['fills']==[1]*50 and st.stats['h2d_bytes']-mstart==40*st.stats['slot_payload_bytes'],'incomplete true 50-block pass');video,audio=io.finish(layout,x,clocks);t.npu.synchronize();w.update(video=ref.fp32_receipt(t,video),audio=ref.fp32_receipt(t,audio),int8_launches=len(ds.calls),peak_reserved=t.npu.max_memory_reserved(0),last_live_sha256=last);need(w['video']['shape']==[11200,96] and w['audio']['shape']==[356,32] and w['peak_reserved']<=ref.LIMIT,'missing both model outputs or memory cap')
    return video,audio


def execute(t,npu,lib,auth,controls,key,r,save,deadline):
    need(auth() and time.monotonic()+1350<deadline,'insufficient budget for actual producers plus full stack');src=preparing(t,auth);r['phase']='actual_pair_then_raw_and_refined_text';rows=condition(t,auth,save,controls);r['phase']='original_native_first_input';media,md,clocks=pack_first(t,src,controls['c110']['setup'],rows,auth,r);save('01-native-first-front',{k:r[k] for k in ('native_tables','role_names','model_role_f64le','unique_f32le','inverse_sha256','position_fp32_sha256','augmented_anchor_sha256','request_sha256')});del rows['raw'],rows['pair'];gc.collect();t.npu.synchronize();need(auth() and time.monotonic()+500<deadline,'insufficient time to complete 50 blocks + cleanup');r['phase']='single_actual_positive_walk';w=r['walk']={};v,a=evaluate(t,npu,lib,ROOT,auth,controls,rows,media,md,clocks,w);need(auth() and time.monotonic()<deadline and tuple(v.shape)==(11200,96) and tuple(a.shape)==(356,32),'late/incomplete return');r['actual_positive_model_returns']=1


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--diagnostic',required=True,action='store_true');ap.parse_args();import run_i8_micro as c,round43_cases as cases
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong C112 launcher marker');c.write_new(ROOT/'attempt.json',json.dumps(dict(run_id=RUN,pid=os.getpid())).encode());signal.signal(signal.SIGTERM,c.stop_on_term);st=time.monotonic();r=dict(run_id=RUN,completed=False,runtime={},phase='gate',actual_positive_model_returns=0,sampler_updates=0,completed_clips=0,full_clip=False,cuda_compared=False,production_admitted=False,stock_tp_pipeline=False)
    def save(name,z):
        b=(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode();need(len(b)<=262144,'unbounded receipt');c.write_new(ROOT/(name+'.json'),b)
    try:
        from round43_guard import verified
        need(cases.CASES['c112'][:3]==('c112_local_first_forward',LIMIT,MARGIN),'requires separately registered 1800/1940 C112');auth=verified(ROOT,'c112');r['parent']=cases.parent('c112');controls,key=originals(c,auth);r.update(request_sha256=key,request=REQUEST,host_setup_origin_request=C110_REQUEST,historical_receipts={**PINS,'c110':sh(c.read_small(Path('/home/h3-convrot-i8-e2e20261210c110/receipt.json'),16384,private=True))});so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))=='611ff644ca35d5ea3f8442f539fc1e85b396507e4cf04cf2e2518f4d1e207a43','wrong openmp');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['phase']='runtime'
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*');c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:execute(t,n,lib,auth,controls,key,r,save,st+LIMIT))
        need(auth() and r['runtime']['process_math_modes_restored'] and r['actual_positive_model_returns']==1 and time.monotonic()<st+LIMIT,'one-call/restore gate failed');r.update(completed=True,phase='returned_one_local_positive_no_update')
    except Exception as e:r.update(error_type=type(e).__name__,error=str(e)[:700],location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}' for f in traceback.extract_tb(e.__traceback__)[-9:]]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['wall_s']=time.monotonic()-st;save('receipt',r);return int(not r['completed'])
if __name__=='__main__':raise SystemExit(main())
