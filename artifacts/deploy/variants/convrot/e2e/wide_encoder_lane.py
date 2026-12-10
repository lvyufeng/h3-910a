"""C59: immutable C56 TP1 construction and offload with the two C58 wide hooks.

Only in-process tensors cross the hidden_sink boundary; never write rows. The
first callback is bounded metadata and is called before encoder cleanup, so it
survives e.g. a subsequent refiner rejection. The second callback may use live
CPU rows *after* releasing the encoder. Do not monkeypatch any old launcher.
"""
from contextlib import ExitStack
from types import SimpleNamespace
import importlib,os,time
from pathlib import Path
if __package__:
    from . import plain_tp1_encoder as plain,encoder_wide_attention as wide
else:
    import plain_tp1_encoder as plain,encoder_wide_attention as wide
lane,c,need=plain.lane,plain.c,plain.need


def _actual_weights(t,open_safetensors,auth,index,selected,verified,rep):
    for base in lane.NAMES:
        c._permit(auth);p=lane.MODEL/base;need(c._stamp(p.stat())==verified[base],'shard changed before load')
        with open_safetensors(str(p),framework='pt',device='cpu') as f:
            for name in sorted(f.keys()):
                if name in selected:
                    v=f.get_tensor(name);dt,shape=selected[name];need(index[name]==base and dt=='BF16' and v.dtype==t.bfloat16 and tuple(v.shape)==shape and v.device.type=='cpu','unexpected saved weight');yield name,v;rep['loader_sources']+=1
        need(c._stamp(p.stat())==verified[base],'shard changed during load')


def _owned_forward(t,auth,rep,caps,publish):
    from safetensors import safe_open
    need(os.environ.get('VLLM_OMNI_910A_TE_DTYPE')=='fp16' and os.environ.get('VLLM_OMNI_910A_TEXT_HF_MATH')=='1' and t.get_default_device().type=='cpu' and t.get_default_dtype()==t.float32,'requires explicit native FP16 diagnostic environment')
    root,objects=lane._entry(auth);dev=t.device('npu:0');lane._device(t)
    rep['phase']='read_headers'; m,parts,index,selected,stamps=lane._metadata(objects);need((m['text_blocks'],m['vision_blocks'],m['selected_parameter_bytes_fp16'])==(50,27,51506191840),'C52 geometry drift')
    def budget():return lane._budget(m,lane._linux_ram(),lane._device(t),host_limit=caps['host_limit_bytes'],device_limit=caps['device_limit_bytes'],workspace=caps['workspace_bytes'])
    m.update(budget());rep['metadata']=m;n=plain.new_native(root)
    from vllm_omni.diffusion.offloader import layerwise_backend as backend
    for name,pin in lane.OFFLOADER.items():
        mod=importlib.import_module('vllm_omni.diffusion.offloader.'+name); path=Path(mod.__file__).resolve();need(path==(lane.ROOT_RUNTIME/(name+'.py')).resolve() and c._sha(c._small(path,1<<20))==pin,'active offloader source drift')
    rep['phase']='early_plain_admission';rep['toy_route_counts']=cnt=plain.counters()
    with plain.installed(n,t,cnt):rep['toy']=plain.toy(t,n,dev)
    need(not t.distributed.is_initialized(),'unexpected collective group');t.npu.synchronize()
    rep['phase']='wide_attention_admission'
    with wide.attach(t,n,authorize=auth,report=rep) as verify_wide, ExitStack() as resources:
        # Both score and FP32-PV witnesses completed *before* this expensive pass.
        rep['phase']='real_presentation';kw,tags,pres=c.prepare_c31_text(authorize=auth);lane._bind_presentation(t,kw,tags);rep['presentation']={k:pres[k] for k in ('input_files_sha256','prompt_sha256','grid_thw','input_ids_sha256','pixels_sha256','token_tags_sha256','text_len')}
        rep['phase']='verify_original_payloads';verified={};rep['verified_shards']=[];st=time.perf_counter()
        for name,pin in parts.items():
            c._permit(auth);s=c._weight_stamp(lane.MODEL/name,pin,auth);need(s==stamps[name],'shard changed after header inspection');verified[name]=s;rep['verified_shards'].append(name)
        rep.update(hash_s=time.perf_counter()-st,payloads_verified=True,loader_sources=0,blocks_entered={'vision':[],'text':[]},blocks_completed={'vision':[],'text':[]})
        rep['model_route_counts']=counts=plain.counters();rep['phase']='native_construction';c._permit(auth);budget();st=time.perf_counter();resources.enter_context(plain.installed(n,t,counts))
        enc=n.MiniMaxH3Qwen3VLEncoder(str(lane.MODEL),device=dev,load_model=True,encoder_group=None,quant_config=None).eval();need(counts['created']=={'qkv':50,'gate_up':50,'row':100},'actual projection counts wrong')
        rep['phase']='native_weight_load';c._permit(auth);loaded=enc.load_weights(_actual_weights(t,safe_open,auth,index,selected,verified,rep));params=dict(enc.named_parameters());need(loaded==set(params) and rep['loader_sources']==len(selected)==902 and sum(p.nbytes for p in params.values())==m['selected_parameter_bytes_fp16'] and all(p.dtype==t.float16 and p.device.type=='cpu' for p in params.values()),'incomplete native load');del params
        need(counts['load_parts']=={'qkv:q':50,'qkv:k':50,'qkv:v':50,'gate_up:0':50,'gate_up:1':50,'row:None':100},'bad actual loader mapping');rep['cpu_load_s']=time.perf_counter()-st
        seq=(enc.vision.blocks,enc.text_model.layers);need(tuple(map(len,seq))==(27,50) and enc.text_model.selected_layer==50 and enc.tp_size==1,'bad model graph')
        rep['phase']='native_offloader';c._permit(auth);st=time.perf_counter();stream=backend.current_omni_platform.current_stream();comp=SimpleNamespace(path='text_encoder',module=enc,on_demand=True,stacks=[SimpleNamespace(blocks=g) for g in seq]);need(backend.enable_plan_encoder_layerwise_offload(comp,device=dev,stream=stream,pin_memory=False),'offloader unavailable');resources.callback(backend.disable_plan_encoder_layerwise_offload,enc,restore_weights=False)
        need(enc._omni_layerwise_enabled and len(enc._omni_layerwise_hooks)==77 and all(p.numel()==0 for g in seq for m0 in g for p in m0.parameters()),'streamable stacks not empty')
        stager=n.PinnedModuleStager(enc._omni_non_block_modules(),dev,pin_memory=False,copy_stream=stream);enc._omni_non_block_stager=stager;resources.callback(stager.offload);stager._load_once();t.npu.synchronize();need(stager.loaded and enc.text_model.embed_tokens.weight.device==dev,'embedding not staged');rep['stage_s']=time.perf_counter()-st
        def before(kind,i):
            def hook(m,args):
                c._permit(auth);need(t.npu.memory_reserved(0)<=caps['device_limit_bytes'],'process cap exceeded');rep['blocks_entered'][kind].append(i)
            return hook
        def after(kind,i):
            def hook(m,args,y):
                need(y.device==dev and y.dtype==t.float16,'block output metadata');rep['blocks_completed'][kind].append(i)
            return hook
        for kind,blocks in zip(('vision','text'),seq):
            for i,block in enumerate(blocks):
                resources.callback(block.register_forward_pre_hook(before(kind,i)).remove);resources.callback(block.register_forward_hook(after(kind,i)).remove)
        rep['phase']='encode_ids';t.npu.reset_peak_memory_stats(0);c._permit(auth);st=time.perf_counter();out=enc.encode_ids(**kw);t.npu.synchronize();rep['forward_wall_s']=time.perf_counter()-st
        verify_wide();need(rep['blocks_completed']==rep['blocks_entered']=={'vision':list(range(27)),'text':list(range(50))} and counts['module_apply']=={'row':100},'actual traversal/maths mismatch');rep['actual_hidden']=c.inspect_native_hidden(authorize=auth,hidden=out,tags=tags);need(tuple(out.shape)==(734,5120) and out.dtype==t.float16 and rep['actual_hidden']['finite'] is True and not rep['actual_hidden']['dtype_matches_stock_return'],'hidden failed');rep.update(peak_allocated=t.npu.max_memory_allocated(0),peak_reserved=t.npu.max_memory_reserved(0));need(rep['peak_reserved']<=caps['device_limit_bytes'],'reservation cap exceeded')
        rep.update(phase='verified_true_hidden',hidden_states_available=True);publish(dict(stage='actual_native_qwen_hidden',hidden=rep['actual_hidden'],tag_sha256=pres['token_tags_sha256'],input_sha256=pres['input_files_sha256'],prompt_sha256=pres['prompt_sha256'],vision_calls=54,text_calls=50,forward_wall_s=rep['forward_wall_s'],dtype='native FP16 diagnostic (stock CUDA returns BF16)',cuda_compared=False))
    return out,tags


def execute(t,auth,rep,caps,*,publish,hidden_sink=None):
    """No receipt contains rows. Optional sink(out_cpu_fp16, tags_cpu_i64) runs only after encoder cleanup."""
    need(callable(publish) and (hidden_sink is None or callable(hidden_sink)),'invalid in-process callbacks');out,tags=_owned_forward(t,auth,rep,caps,publish);t.npu.synchronize();c._permit(auth)
    if hidden_sink is not None:
        rep['phase']='inprocess_hidden_handoff';hidden_sink(out,tags)
