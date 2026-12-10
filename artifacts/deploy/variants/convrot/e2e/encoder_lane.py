"""Single-card Qwen3-VL conditioning diagnostic, not an engine or acceptance test.

Stage this module, conditioning.py, the *unmodified* R124 archive
NPU_encoder_FP16_executed124.py and release_metadata/component-identities-323.json
in a new private worker root. No component installation, shard downloads, CPU
GEMM, transfer of activations or restart. Only diagnostic_fp16 is runnable: the
stock SGLang encoder returns BF16, so successful native FP16 words are NOT a
CUDA reference. The first admission mode reads bounded metadata, not payloads.
Both calls require the caller's verified, live lease gate on ts-58:physical0.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import time
from types import SimpleNamespace

if __package__:
    from . import conditioning as c
else:
    import conditioning as c

G=1<<30
ROOT_RUNTIME=Path('/home/h3-variants-437-copied-runtime/omni/vllm_omni/diffusion/offloader')
OFFLOADER={'layerwise_backend':'c8fd112e08d1ecb6e079d5b995400689bff28f83f2c520ee3c22143e7a65331c',
           'component_utils':'525df66c8e508cc19aedd63274c310b36453b33201c918599665b584649ea004',
           'module_residency':'a14078b882321b1bac6299a80a8eec2b2511c766b8b84bc0f1a994ceb2f134e4',
           'tensor_utils':'06fb691521d36d6f3dccad6ff7bd816c0a6e66cf7e5f4a0eb7ad8653f40aee5e'}
IDS='507e8055b7cb3d599e5643c1ce6319bb9bd2358ba2235313ef078a28ffa09043'
TAGS='531108c31479259d96027d49aa98fb4ef94ec7965ba48f292a025c9421958216'
PIX='0af45f2129f3ca017e75bfc784b9bf628bedf778878bcd179c440ad1b7a7800e'
SHARD_BYTES=66714912872
NAMES=tuple(f'model-{i:05d}-of-00014.safetensors' for i in range(1,15))
MODEL=c.MODEL/'text_encoder'


def _need(x,msg):
    if not x: raise ValueError(msg)


def _object(pairs):
    out={}
    for k,v in pairs:
        _need(k not in out,'duplicate key in encoder metadata'); out[k]=v
    return out


def _json(b): return json.loads(b,object_pairs_hook=_object)


def _entry(check):
    c._target(check); root=Path(__file__).resolve().parent
    _need(root==Path.cwd() and root.parent==Path('/home') and root.name.startswith('h3-convrot-i8-') and
          root.stat().st_uid==os.geteuid() and stat.S_IMODE(root.stat().st_mode)==0o700 and sys.dont_write_bytecode,'target-private source root required')
    native=root/'NPU_encoder_FP16_executed124.py'
    _need(native.is_file() and not native.is_symlink() and native.stat().st_uid==os.geteuid() and not (native.stat().st_mode & 0o077),'stage exact private native encoder source first')
    _need(c._sha(c._small(native,1<<20))==c.NATIVE_ENCODER,'unadmitted staged R124 native encoder source')
    for k,h in OFFLOADER.items():
        p=ROOT_RUNTIME/(k+'.py'); actual=c._sha(c._small(p,1<<20)); _need(actual==h,'unadmitted installed offloader source: '+str(p)+' sha256='+actual)
    manifest=c._small(root/'component-identities-323.json',1<<20)
    _need(c._sha(manifest)==c.RELEASE_MANIFEST_SHA,'unadmitted local release metadata'); return root,_json(manifest)['objects']


def _header(f,size):
    n=int.from_bytes(f.read(8),'little'); _need(0<n<=1<<20 and 8+n<size,'bad shard header size'); raw=f.read(n); _need(len(raw)==n,'short shard header'); table=_json(raw);table.pop('__metadata__',None)
    ordered=[];out={}
    for name,d in table.items():
        dt,shape,offsets=d['dtype'],d['shape'],d['data_offsets']; _need(dt in ('F16','BF16','F32') and isinstance(shape,list) and all(type(i) is int and i>0 for i in shape),'bad original encoder tensor')
        lo,hi=offsets; _need(type(lo) is type(hi) is int and 0<=lo<hi<=size-n-8 and hi-lo==math.prod(shape)*({'F32':4,'F16':2,'BF16':2}[dt]),'invalid shard offsets')
        ordered.append((lo,hi));out[name]=(dt,tuple(shape),hi-lo)
    end=0
    for lo,hi in sorted(ordered): _need(lo==end,'gap/overlap in encoder shard');end=hi
    _need(end==size-n-8,'invalid coverage of encoder shard');return out


def _group(name):
    m=re.fullmatch(r'model\.language_model\.layers\.(\d+)\..+',name)
    if m: return ('text',int(m.group(1))) if int(m.group(1))<50 else None
    m=re.fullmatch(r'model\.visual\.blocks\.(\d+)\..+',name)
    if m: return 'vision',int(m.group(1))
    if name=='model.language_model.embed_tokens.weight' or name.startswith('model.visual.'): return 'shared',0
    _need(name in ('lm_head.weight','model.language_model.norm.weight'),'unmapped encoder checkpoint tensor: '+name);return None


def _metadata(objects):
    def blob(name):
        meta=objects['text_encoder/'+name]; b=c._small(MODEL/name,meta['bytes']);_need(len(b)==meta['bytes'] and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==meta['digest'],'config/index mismatch');return _json(b)
    config=blob('config.json'); index=blob('model.safetensors.index.json')['weight_map']; _need(set(index.values())==set(NAMES),'wrong shard set')
    parts={};used=Counter(); saved=Counter(); kept=Counter(); retained={}; stamps={}
    for base in NAMES:
        m=objects['text_encoder/'+base]; size=m['bytes']; _need(m['algorithm']=='sha256','bad shard digest scheme');parts[base]=(size,m['digest'])
        with (MODEL/base).open('rb') as f:
            s=os.fstat(f.fileno());_need(stat.S_ISREG(s.st_mode) and s.st_size==size,'wrong encoder extent'); table=_header(f,size);_need(c._stamp(s)==c._stamp(os.fstat(f.fileno()))==c._stamp((MODEL/base).stat()),'changing encoder shard')
        _need(set(table)=={n for n,v in index.items() if v==base},'shard index mismatch');stamps[base]=c._stamp(s)
        for name,(dt,shape,nbytes) in table.items():
            saved[dt]+=nbytes;grp=_group(name)
            if grp is not None:
                used[grp]+=math.prod(shape)*2  # Explicit target storage in this FP16-only diagnostic
                kept[dt]+=nbytes;retained[name]=(dt,shape)
    vision=[b for (k,_),b in used.items() if k=='vision']; text=[b for (k,_),b in used.items() if k=='text']; vc=config['vision_config'];tc=config['text_config']
    _need({i for k,i in used if k=='text'}==set(range(50)) and {i for k,i in used if k=='vision'}==set(range(vc['depth'])) and len(vision)>1 and tc['hidden_size']==5120 and tc['num_attention_heads']==64 and tc['num_key_value_heads']==8 and sum(v[0] for v in parts.values())==SHARD_BYTES,'unexpected Qwen geometry')
    # Native hook rings leave the first block of a finished stack prefetched. Use
    # two max blocks of EACH stack, nonblock state, and the caller's extra reserve.
    info=dict(shard_bytes=SHARD_BYTES,saved_payload_bytes_by_dtype=dict(saved),selected_payload_bytes_by_dtype=dict(kept),
              selected_parameter_bytes_fp16=sum(used.values()),shared_fp16_bytes=used['shared',0],
              text_blocks=len(text),vision_blocks=len(vision),npu_staging_bytes=used['shared',0]+2*max(text)+2*max(vision),
              max_text_block_bytes=max(text),max_vision_block_bytes=max(vision),native_input_tokens=734,vision_grid=[[1,28,50]]*2,
              header_only=True,payloads_verified=False,source_encoder_sha256=c.NATIVE_ENCODER,offloader_sha256=dict(OFFLOADER),production_admitted=False)
    return info,parts,index,retained,stamps


def _cgroup_limit(entries,mounts):
    # Respect either v1 memory or v2 hierarchy, including nested limits. Resolve
    # the mount's root rather than assuming a system.slice path maps to /sys/fs/cgroup.
    caps=[]
    for row in entries.splitlines():
        _,ctrl,sub=row.split(':',2); v2=not ctrl
        if not v2 and 'memory' not in ctrl.split(','): continue
        for mount in mounts.splitlines():
            before,after=mount.split(' - ',1); ftype,_,opts=after.split()[:3]; fields=before.split();base,mapped=Path(fields[3]),Path(fields[4]);subpath=Path(sub)
            if ftype!=('cgroup2' if v2 else 'cgroup') or (not v2 and 'memory' not in opts.split(',')): continue
            _need(subpath.is_absolute() and '..' not in subpath.parts and mapped.is_absolute(),'unverified process cgroup mount')
            if not subpath.is_relative_to(base): continue
            leaf=mapped/subpath.relative_to(base); _need(leaf.is_dir(),'missing cgroup path')
            for p in (leaf,*leaf.parents):
                l=p/('memory.max' if v2 else 'memory.limit_in_bytes'); u=p/('memory.current' if v2 else 'memory.usage_in_bytes')
                if l.is_file():
                    cap=l.read_text().strip(); caps.append(None if cap=='max' else int(cap)-int(u.read_text()))
                if p==mapped: break
    _need(caps,'cannot verify effective memory controller headroom');return min((x for x in caps if x is not None),default=None)


def _linux_ram():
    def kb(path,key): return int(next(l.split()[1] for l in Path(path).read_text().splitlines() if l.startswith(key+':')))*1024
    available=kb('/proc/meminfo','MemAvailable'); rss=kb('/proc/self/status','VmRSS'); cap=_cgroup_limit(Path('/proc/self/cgroup').read_text(),Path('/proc/self/mountinfo').read_text());return (min(available,cap) if cap is not None else available),rss


def _budget(info,host,card,*,host_limit,device_limit,workspace):
    # Conservative CPU envelope: the whole reduced native module, potentially a
    # second copy while flattening, plus largest mapped shard and scratch; not a measured peak.
    _need(all(type(x) is int and x>0 for x in (host_limit,device_limit,workspace)) and workspace>=2*G,'explicit byte caps and >=2 GiB NPU scratch required')
    available,rss=host; free,total,reserved=card
    need_host=2*info['selected_parameter_bytes_fp16']+max(5*G,info['max_text_block_bytes'])+4*G
    need_dev=info['npu_staging_bytes']+workspace
    _need(available>=need_host and rss+need_host<=host_limit,'insufficient host/cgroup headroom before preload')
    _need(0<=reserved<=total and 0<free<=total and need_dev<=free and reserved+need_dev<=device_limit<=total,'insufficient device/process headroom before preload')
    return dict(cpu_increment_budget_bytes=need_host,npu_increment_budget_bytes=need_dev,process_rss_before=rss,host_available_before=available,device_free_before=free)


def _device(torch):
    _need(torch.npu.device_count()==1 and torch.npu.current_device()==0 and torch.npu.get_device_name(0)=='Ascend910A' and not torch.distributed.is_initialized() and not torch.is_autocast_enabled('npu') and not torch.npu.matmul.allow_hf32 and not torch.npu.conv.allow_hf32 and torch.npu.is_jit_compile_false(),'requires already checked 910A modes'); return (*map(int,torch.npu.mem_get_info(0)),int(torch.npu.memory_reserved(0)))


def preflight(*,authorize,host_limit_bytes,device_limit_bytes,workspace_bytes):
    """Return source/metadata/budget facts only (no full hashes or weight load)."""
    root,objects=_entry(authorize); import torch,torch_npu
    _need((str(torch.__version__),str(torch_npu.__version__))==('2.10.0+cpu','2.10.0.post7'),'runtime identity')
    info,*_=_metadata(objects); info.update(_budget(info,_linux_ram(),_device(torch),host_limit=host_limit_bytes,device_limit=device_limit_bytes,workspace=workspace_bytes));return info


def _causal(t,q,k,v):
    # Target-private alternative to native F.sdpa / historical clamp(-50000,50000)
    # shim. No clamp, cpu math, implicit mask polarity, or half-precision scores.
    _need(q.ndim==4 and tuple(q.shape)==(1,64,734,128) and k.shape==v.shape and tuple(k.shape)==(1,8,734,128) and q.dtype==v.dtype==k.dtype==t.float16 and q.device==k.device==v.device==t.device('npu:0'),'unexpected Qwen attention ABI')
    return _causal_math(t,q,k,v)


def _causal_math(t,q,k,v):
    n=q.shape[-2]; group=q.shape[1]//k.shape[1]; k=k.repeat_interleave(group,1).float().transpose(-2,-1).contiguous();v=v.repeat_interleave(group,1).float();cols=t.arange(n,device=q.device);outs=[]
    for r in range(0,n,64):
        rows=cols[r:r+64]; scores=(q[:,:,r:r+64].float()@k)*(q.shape[-1]**-.5)
        scores=scores.masked_fill(cols[None,:]>rows[:,None],float('-inf'))
        outs.append((t.softmax(scores,-1)@v).to(q.dtype))
    return t.cat(outs,dim=-2)


def _bind_presentation(t,kw,tags):
    _need(set(kw)=={'input_ids','image_grid_thw','pixel_values'} and tags.dtype==kw['image_grid_thw'].dtype==kw['input_ids'].dtype==t.int64 and tuple(tags.shape)==tuple(kw['input_ids'].shape)==(734,) and kw['image_grid_thw'].tolist()==[[1,28,50]]*2 and kw['pixel_values'].dtype==t.float32 and tuple(kw['pixel_values'].shape)==(2800,1536),'C47 geometry')
    _need((c._tensor_sha(kw['input_ids']),c._tensor_sha(tags),c._tensor_sha(kw['pixel_values']))==(IDS,TAGS,PIX),'C47 presentation bytes')


def run_c31_hidden(*,authorize,host_limit_bytes,device_limit_bytes,workspace_bytes,diagnostic_fp16=False):
    """One in-process diagnostic (fresh hidden CPU FP16, tags, receipt); no file output.

    Caller must stage the archive and set native VLLM_OMNI_910A_TE_DTYPE=fp16
    and VLLM_OMNI_910A_TEXT_HF_MATH=1 at private worker startup. No fallback
    to all-resident/TP8/native fused FA, and no output if any admission fails.
    Do NOT feed these words to parity scoring without a matched CUDA comparison.
    """
    root,objects=_entry(authorize);_need(diagnostic_fp16 is True and os.environ.get('VLLM_OMNI_910A_TE_DTYPE')=='fp16' and os.environ.get('VLLM_OMNI_910A_TEXT_HF_MATH')=='1','explicit diagnostic FP16 mode required')
    import torch,torch_npu
    from safetensors import safe_open
    _need((str(torch.__version__),str(torch_npu.__version__))==('2.10.0+cpu','2.10.0.post7') and torch.get_default_device().type=='cpu' and torch.get_default_dtype()==torch.float32,'unexpected runtime/default dtype/device')
    dev=torch.device('npu:0');card=_device(torch); info,parts,index,selected,stamps=_metadata(objects)
    info.update(_budget(info,_linux_ram(),card,host_limit=host_limit_bytes,device_limit=device_limit_bytes,workspace=workspace_bytes));kw,tags,_=c.prepare_c31_text(authorize=authorize);_bind_presentation(torch,kw,tags)
    start=time.perf_counter(); verified={}
    for name,w in parts.items():
        c._permit(authorize); verified[name]=c._weight_stamp(MODEL/name,w,authorize);_need(verified[name]==stamps[name],'shard changed after header admission')
    info.update(payloads_verified=True,header_only=False,hash_s=time.perf_counter()-start)
    # Import ONLY the pinned, isolated local archive. Never alter a shared class,
    # torch.nn.functional, or installed platform code; restore even this private alias.
    key='NPU_encoder_FP16_executed124'; path=root/(key+'.py');_need(key not in sys.modules and Path(importlib.util.find_spec(key).origin).resolve()==path,'unexpected encoder module resolution')
    native=importlib.import_module(key);c._check_source(native.MiniMaxH3Qwen3VLEncoder,c.NATIVE_ENCODER)
    from vllm_omni.diffusion.offloader import layerwise_backend as backend
    _need(Path(backend.__file__).resolve()==(ROOT_RUNTIME/'layerwise_backend.py').resolve(),'unexpected active offloader path')
    for name,pin in OFFLOADER.items():
        mod=importlib.import_module('vllm_omni.diffusion.offloader.'+name); f=Path(mod.__file__).resolve();_need(f==(ROOT_RUNTIME/(name+'.py')).resolve() and c._sha(c._small(f,1<<20))==pin,'active offloader source drift')
    hits={'vision':[],'text':[]}; calls=0
    def attention(q,k,v):
        nonlocal calls
        calls+=1;return _causal(torch,q,k,v)
    def weights():
        for name in NAMES:
            c._permit(authorize);p=MODEL/name;_need(c._stamp(p.stat())==verified[name],'shard changed before use')
            with safe_open(str(p),framework='pt',device='cpu') as f:
                for n in sorted(f.keys()):
                    if n in selected:
                        x=f.get_tensor(n); dt,sh=selected[n]; _need(x.device.type=='cpu' and tuple(x.shape)==sh and x.dtype=={'BF16':torch.bfloat16,'F16':torch.float16,'F32':torch.float32}[dt],'saved encoder operand mismatch'); yield n,x
            _need(c._stamp(p.stat())==verified[name],'shard changed during use')
    start=time.perf_counter(); c._permit(authorize); _budget(info,_linux_ram(),_device(torch),host_limit=host_limit_bytes,device_limit=device_limit_bytes,workspace=workspace_bytes)
    with ExitStack() as stack,torch.inference_mode():
        old=native._scaled_dot_product_attention;stack.callback(setattr,native,'_scaled_dot_product_attention',old);native._scaled_dot_product_attention=attention
        group=SimpleNamespace(rank_in_group=0,world_size=1)  # no collective methods exist
        enc=native.MiniMaxH3Qwen3VLEncoder(str(MODEL),device=dev,load_model=True,encoder_group=group,quant_config=None).eval()
        c._permit(authorize); loaded=enc.load_weights(weights()); params=dict(enc.named_parameters()); _need(loaded==set(params) and sum(p.nbytes for p in params.values())==info['selected_parameter_bytes_fp16'] and all(p.device.type=='cpu' and p.dtype==torch.float16 for p in params.values()),'native loaded parameter coverage or dtype');del params
        seq=(enc.vision.blocks,enc.text_model.layers);_need(tuple(map(len,seq))==(info['vision_blocks'],50) and enc.text_model.selected_layer==50,'bad native graph');info['load_s']=time.perf_counter()-start
        c._permit(authorize); start=time.perf_counter(); comp=SimpleNamespace(path='text_encoder',module=enc,on_demand=True,stacks=[SimpleNamespace(blocks=g) for g in seq]); stream=backend.current_omni_platform.current_stream()
        _need(backend.enable_plan_encoder_layerwise_offload(comp,device=dev,stream=stream,pin_memory=False),'native layer offloader failed'); stack.callback(backend.disable_plan_encoder_layerwise_offload,enc,restore_weights=False)
        _need(enc._omni_layerwise_enabled and len(enc._omni_layerwise_hooks)==sum(map(len,seq)) and all(p.numel()==0 for g in seq for m in g for p in m.parameters()),'not fully offloaded BEFORE nonblock load')
        # Use the native stager with pin_memory=False and its single-attempt
        # primitive; do not silently retry OOM or empty a shared device cache.
        stager=native.PinnedModuleStager(enc._omni_non_block_modules(),dev,pin_memory=False,copy_stream=stream);enc._omni_non_block_stager=stager
        stack.callback(stager.offload); stager._load_once();torch.npu.synchronize();_need(stager.loaded and enc.text_model.embed_tokens.weight.device==dev,'embedding never staged')
        def pre(kind,idx):
            def check(m,args):
                c._permit(authorize);_need(torch.npu.memory_reserved(0)<=device_limit_bytes,'device process exceeded cap'); hits[kind].append(idx)
            return check
        def post(m,args,y):_need(y.device==dev and y.dtype==torch.float16,'block outputs must remain on physical card')
        for (kind,blocks) in zip(hits,seq):
            for i,m in enumerate(blocks):
                stack.callback(m.register_forward_pre_hook(pre(kind,i)).remove);stack.callback(m.register_forward_hook(post).remove)
        info['stage_s']=time.perf_counter()-start;torch.npu.reset_peak_memory_stats(0); c._permit(authorize);t=time.perf_counter();out=enc.encode_ids(**kw);torch.npu.synchronize();elapsed=time.perf_counter()-t
        _need(hits['vision']==list(range(len(seq[0]))) and hits['text']==list(range(50)) and calls==50,'encoder traversal/attention mismatch')
        _need(out.dtype==torch.float16 and out.device.type=='cpu' and tuple(out.shape)==(734,5120),'native H3 extraction boundary')
        info['actual_hidden']=c.inspect_native_hidden(authorize=authorize,hidden=out,tags=tags); info.update(text_calls=calls,vision_calls=len(hits['vision']),encode_wall_s=elapsed,peak_allocated=torch.npu.max_memory_allocated(0),peak_reserved=torch.npu.max_memory_reserved(0),includes_block_H2D=True,stage_mode='native two rings on same stream, pageable masters; no independent pinning or prefetch overlap claim',scope='single FP16 diagnostic, original saved weights cast on load; FP32 tiled causal attention; no matched CUDA or stock numeric claim',cuda_compared=False,production_admitted=False)
        _need(info['peak_reserved']<=device_limit_bytes,'peak device reservation exceeded diagnostic cap')
    return out,tags,info
