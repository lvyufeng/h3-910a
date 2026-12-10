"""C56 private TP1 adapter. The three archived unquantized projection classes
keep the original method-resolution chain and load/forward routines. Only their
constructors allocate ordinary, unfused-storage torch Parameters in place of
vLLM ModelWeightParameter's process-group-dependent TP metadata. QKV and gate/up
are still *packed* in the native row order; the parent layer slices each for the
actual separate GEMMs. No distributed initialization, mock rank group, SDK patch,
quantization, visible installations, or shared torch changes.
"""
from contextlib import contextmanager,ExitStack
from collections import Counter
import importlib,importlib.util,os,sys,time
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from . import encoder_lane as lane
else:
    import encoder_lane as lane

c=lane.c
need=lane._need
QN='MiniMaxH3Qwen3VLQKVParallelLinear'; GN='MiniMaxH3Qwen3VLMergedColumnParallelLinear'; RN='MiniMaxH3Qwen3VLRowParallelLinear'

@contextmanager
def installed(n,t,record):
    """Caller owns ``n``: it must be the one newly imported private R124 copy."""
    oq,og,orr=(getattr(n,k) for k in (QN,GN,RN));oldrange=n._tp_range
    def local(group):
        need(group is None,'not an isolated TP1 constructor');return 0,1
    class Method(n.UnquantizedLinearMethod):
        def __init__(self): pass  # no vLLM constructor or TP lookup
        def apply(self,layer,x,bias=None):
            need(bias is None and x.device==layer.weight.device and x.dtype==layer.weight.dtype,'plain bias/device/dtype mismatch');record['module_apply'][layer._route]+=1
            return t.nn.functional.linear(x,layer.weight)
    def init(a,route,group,dt,q,ni,no):
        need(local(group)==(0,1) and q is None and dt==t.float16 and ni>0 and no>0,'unadmitted plain constructor')
        t.nn.Module.__init__(a);a.group=None;a._tp_size=1;a._tp_rank=0;a.output_dtype=dt;a._route=route;a.quant_method=Method();a.weight=t.nn.Parameter(t.empty((no,ni),dtype=dt,device='cpu'),requires_grad=False)
        def load(param,w,shard_id=None):
            need(param is a.weight and w.device.type==param.device.type=='cpu','load only from original host state');record['load_parts'][route+':'+str(shard_id)]+=1
            return a.weight_loader(param,w,shard_id)
        a.weight.weight_loader=load;record['created'][route]+=1
    class Q(oq):
        def __init__(self,group,hidden_size,num_heads,num_kv_heads,head_dim,dtype,quant_config=None,prefix=''):
            init(self,'qkv',group,dtype,quant_config,hidden_size,(num_heads+2*num_kv_heads)*head_dim);self.hidden_size=hidden_size;self.num_heads=self.local_num_heads=num_heads;self.num_kv_heads=self.local_num_kv_heads=num_kv_heads;self.head_dim=head_dim
    class G(og):
        def __init__(self,group,input_size,intermediate_size,dtype,quant_config=None,prefix=''):
            init(self,'gate_up',group,dtype,quant_config,input_size,2*intermediate_size);self.intermediate_size=self.intermediate_size_per_partition=intermediate_size
    class R(orr):
        def __init__(self,group,input_size,output_size,dtype,input_is_parallel=True,quant_config=None,prefix=''):
            init(self,'row',group,dtype,quant_config,input_size,output_size);self.input_size_per_partition=input_size;self.input_is_parallel=input_is_parallel
    with ExitStack() as stack:
        for k,old,new in [(QN,oq,Q),(GN,og,G),(RN,orr,R),('_tp_range',oldrange,local)]:
            stack.callback(setattr,n,k,old);setattr(n,k,new)
        yield


def counters():return {k:Counter() for k in ('created','load_parts','module_apply')}


def toy(t,n,dev):
    # Independent integer-valued fixture, identity input. No host inference GEMM.
    q=getattr(n,QN)(None,16,2,1,8,t.float16);g=getattr(n,GN)(None,16,16,t.float16);r=getattr(n,RN)(None,16,16,t.float16)
    need(n._fused_source_shards(q)==(('q','q'),('k','k'),('v','v')) and n._fused_source_shards(g)==(('gate',0),('up',1)) and n._fused_source_shards(r) is None,'native fused-shard coverage changed')
    need(all(not n._is_quantized_linear(m) for m in (q,g,r)),'unexpected quantized path')
    def fixture(rows,mark): return ((t.arange(rows*16,dtype=t.int32).view(rows,16)%11)+mark).to(t.float16)
    groups=[(q,[('q',fixture(16,1)),('k',fixture(8,12)),('v',fixture(8,23))]),(g,[(0,fixture(16,34)),(1,fixture(16,45))]),(r,[(None,fixture(16,56))])]
    eye=t.eye(16,dtype=t.float16).to(dev); proof={}
    for m,parts in groups:
        for sh,w in parts:m.weight.weight_loader(m.weight,w,sh)
        gold=t.cat([v for _,v in parts]);need(t.equal(m.weight.detach(),gold),'packed weight changed: '+m._route);m.to(dev)
        whole=m(eye); splits=m.weight.split([len(w) for _,w in parts]); used=t.cat([t.nn.functional.linear(eye,w) for w in splits],-1) if len(parts)>1 else whole
        want=gold.T.contiguous();need(whole.device==dev and used.device==dev and t.equal(whole.cpu(),want) and t.equal(used.cpu(),want),'tiny operand failure: '+m._route);proof[m._route]={'values':want.numel(),'exact':True,'rows':[len(w) for _,w in parts]}
    return proof


def new_native(root):
    key='NPU_encoder_FP16_executed124';p=root/(key+'.py');need(key not in sys.modules and Path(importlib.util.find_spec(key).origin).resolve()==p,'not a fresh isolated encoder archive');n=importlib.import_module(key);c._check_source(n.MiniMaxH3Qwen3VLEncoder,c.NATIVE_ENCODER);return n


def execute(t,auth,rep,caps):
    from safetensors import safe_open
    need(os.environ.get('VLLM_OMNI_910A_TE_DTYPE')=='fp16' and os.environ.get('VLLM_OMNI_910A_TEXT_HF_MATH')=='1' and t.get_default_device().type=='cpu' and t.get_default_dtype()==t.float32,'unconfigured FP16 diagnostic')
    root,objects=lane._entry(auth);device=t.device('npu:0');card=lane._device(t)
    rep['phase']='read_headers'; m,parts,index,selected,stamps=lane._metadata(objects);need((m['text_blocks'],m['vision_blocks'],m['selected_parameter_bytes_fp16'])==(50,27,51506191840),'C52 geometry drift')
    def budget():return lane._budget(m,lane._linux_ram(),lane._device(t),host_limit=caps['host_limit_bytes'],device_limit=caps['device_limit_bytes'],workspace=caps['workspace_bytes'])
    m.update(budget());rep['metadata']=m;rep['phase']='early_plain_kernel_admission';n=new_native(root)
    from vllm_omni.diffusion.offloader import layerwise_backend as backend
    for name,pin in lane.OFFLOADER.items():
        mod=importlib.import_module('vllm_omni.diffusion.offloader.'+name); path=Path(mod.__file__).resolve();need(path==(lane.ROOT_RUNTIME/(name+'.py')).resolve() and c._sha(c._small(path,1<<20))==pin,'active offloader source drift')
    rep['toy_route_counts']=cnt=counters()
    with installed(n,t,cnt): rep['toy']=toy(t,n,device)
    need(not t.distributed.is_initialized(),'unexpected collective group');t.npu.synchronize()
    rep['phase']='real_presentation';kw,tags,_=c.prepare_c31_text(authorize=auth);lane._bind_presentation(t,kw,tags)
    rep['phase']='verify_weight_payloads';verified={};rep['verified_shards']=[];st=time.perf_counter()
    for name,pin in parts.items():
        c._permit(auth);s=c._weight_stamp(lane.MODEL/name,pin,auth);need(s==stamps[name],'shard changed after header inspection');verified[name]=s;rep['verified_shards'].append(name)
    rep['hash_s']=time.perf_counter()-st;rep['payloads_verified']=True
    rep['loader_sources']=0
    def weights():
        for base in lane.NAMES:
            c._permit(auth);p=lane.MODEL/base;need(c._stamp(p.stat())==verified[base],'shard changed before load')
            with safe_open(str(p),framework='pt',device='cpu') as f:
                for name in sorted(f.keys()):
                    if name in selected:
                        w=f.get_tensor(name);dt,sh=selected[name];need(index[name]==base and w.dtype==t.bfloat16 and dt=='BF16' and tuple(w.shape)==sh and w.device.type=='cpu','unexpected stored weight');yield name,w;rep['loader_sources']+=1
            need(c._stamp(p.stat())==verified[base],'shard changed during use')
    rep['causal_calls']=0;rep['blocks_entered']={'vision':[],'text':[]};rep['blocks_completed']={'vision':[],'text':[]}
    def attention(q,k,v):
        y=lane._causal(t,q,k,v);rep['causal_calls']+=1;return y
    counts=counters();rep['model_route_counts']=counts;rep['phase']='native_plain_construction';c._permit(auth);budget();st=time.perf_counter()
    with ExitStack() as stack:
        stack.enter_context(installed(n,t,counts));previous=n._scaled_dot_product_attention;stack.callback(setattr,n,'_scaled_dot_product_attention',previous);n._scaled_dot_product_attention=attention
        enc=n.MiniMaxH3Qwen3VLEncoder(str(lane.MODEL),device=device,load_model=True,encoder_group=None,quant_config=None).eval();need(counts['created']=={'qkv':50,'gate_up':50,'row':100},'actual projection counts wrong')
        rep['phase']='native_weight_load';c._permit(auth);loaded=enc.load_weights(weights());params=dict(enc.named_parameters());need(loaded==set(params) and rep['loader_sources']==len(selected) and sum(p.nbytes for p in params.values())==m['selected_parameter_bytes_fp16'] and all(p.dtype==t.float16 and p.device.type=='cpu' for p in params.values()),'load coverage');del params
        need(counts['load_parts']=={'qkv:q':50,'qkv:k':50,'qkv:v':50,'gate_up:0':50,'gate_up:1':50,'row:None':100},'bad actual loader mapping');rep['cpu_load_s']=time.perf_counter()-st
        seq=(enc.vision.blocks,enc.text_model.layers);need(tuple(map(len,seq))==(27,50) and enc.text_model.selected_layer==50 and enc.tp_size==1,'bad model graph')
        rep['phase']='native_offloader';c._permit(auth);st=time.perf_counter(); stream=backend.current_omni_platform.current_stream();comp=SimpleNamespace(path='text_encoder',module=enc,on_demand=True,stacks=[SimpleNamespace(blocks=g) for g in seq]);need(backend.enable_plan_encoder_layerwise_offload(comp,device=device,stream=stream,pin_memory=False),'offloader unavailable');stack.callback(backend.disable_plan_encoder_layerwise_offload,enc,restore_weights=False)
        need(enc._omni_layerwise_enabled and len(enc._omni_layerwise_hooks)==77 and all(p.numel()==0 for g in seq for m0 in g for p in m0.parameters()),'streamable stacks not empty')
        stager=n.PinnedModuleStager(enc._omni_non_block_modules(),device,pin_memory=False,copy_stream=stream);enc._omni_non_block_stager=stager;stack.callback(stager.offload);stager._load_once();t.npu.synchronize();need(stager.loaded and enc.text_model.embed_tokens.weight.device==device,'embedding not staged');rep['stage_s']=time.perf_counter()-st
        def before(kind,i):
            def hook(m,args):
                c._permit(auth);need(t.npu.memory_reserved(0)<=caps['device_limit_bytes'],'process cap exceeded');rep['blocks_entered'][kind].append(i)
            return hook
        def after(kind,i):
            def hook(m,args,y):
                need(y.device==device and y.dtype==t.float16,'block output metadata');rep['blocks_completed'][kind].append(i)
            return hook
        for kind,blocks in zip(('vision','text'),seq):
            for i,block in enumerate(blocks):
                stack.callback(block.register_forward_pre_hook(before(kind,i)).remove);stack.callback(block.register_forward_hook(after(kind,i)).remove)
        rep['phase']='encode_ids';t.npu.reset_peak_memory_stats(0);c._permit(auth);st=time.perf_counter();out=enc.encode_ids(**kw);t.npu.synchronize();rep['forward_wall_s']=time.perf_counter()-st
        need(rep['blocks_completed']==rep['blocks_entered']=={'vision':list(range(27)),'text':list(range(50))} and rep['causal_calls']==50 and counts['module_apply']=={'row':100},'actual traversal/maths mismatch')
        # Unquantized QKV and gate/up run as separate F.linear on loaded weights
        # within their parent layer, not via the adapter's fused forward.
        rep['actual_hidden']=c.inspect_native_hidden(authorize=auth,hidden=out,tags=tags);need(tuple(out.shape)==(734,5120) and out.dtype==t.float16 and rep['actual_hidden']['finite'] is True and not rep['actual_hidden']['dtype_matches_stock_return'],'hidden failed');rep.update(peak_allocated=t.npu.max_memory_allocated(0),peak_reserved=t.npu.max_memory_reserved(0));need(rep['peak_reserved']<=caps['device_limit_bytes'],'reservation cap exceeded')
        del out,tags,kw
    rep['hidden_states_available']=True
