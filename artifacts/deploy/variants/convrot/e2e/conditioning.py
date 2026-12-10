"""Single-card, target-local C31 FL2VA conditioning. No launcher, caches of
weights/latents, downloads, text model construction, or implicit cast to DiT dtype.

Use only in a fresh isolated worker. ``authorize()`` MUST check its actual named
lease, host, device and deadline; an environment variable is not authorization.
Only the receipt may leave the target. Callers own returned CPU tensors and must
drop them after use. VAE rows precede condition-noise augmentation. Qwen pixels
and VAE rows are different inputs: never infer Qwen token counts from 350.
"""
from __future__ import annotations

import hashlib
import inspect
import io
import math
import os
from pathlib import Path
import socket
import stat
import time

MODEL = Path('/home/h3-variants-437-fl2va-source/FL2VA')
IMAGES = Path('/home/h3-convrot-i8-e2e20261210c31/inputs')
INPUT = {'first':'b9c48c56738f24b8983a8ec0cc3fb9bb752ddc2aa83844192e37fc17015df478',
         'last':'7cbd7719bdbef445382a6dee1be6cd47b44ba29df9bd36fa7bec0dc08f0042ff'}
ROWS = {'first':'3cf743860533bba9f01fb6b400bfb160b766a86c8eac44f847b46096f6bcae83',
        'last':'7f81dd61839efa8f54653f09d8c562a6154309e9e7014e61621cdb161ed426b9'}
PRIMARY_PROMPT = 'A calm seascape at sunrise, gentle waves, distant gulls, soft ambient sound.'
VAE_CFG = '3edd2cdd1ebc823c868be55ef917e1b3b8a398fde4d3150dae44a3bf05d9f627'
VAE_SOURCE = '4d5bbe4ff0f4b5d00757682b76465a16356aff5cc28b40f3caeb53e858731827'
VAE_WEIGHT = (10415548320, '5f0c2e161d895a9fee7645ca32d4a7e3a22b90cacfcbeba62ec999cdbbefe0d3')
NATIVE_PREP = '65e9af43b96ae4b3f28c669fc76d845a88fe6184759296d08e689857003a1d13'
NATIVE_ENCODER = '0959895b778fc0900d785250b71279055d3940d975f3523909856072960f5026'
RELEASE_MANIFEST_SHA = '12056b003d5c8960faa869ba6f7cacecaa3ff02e3f68b3bc12b51c43b6f5a221'
# MiniMaxAI/MiniMax-H3 42ed227e..., release_metadata/component-identities-323.json
TOKEN_FILES = {
    'merges.txt':(1671839,'20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0'),
    'vocab.json':(2776833,'4783fe10ac3adce15ac8f358ef5462739852c569'),
    'tokenizer.json':(7032403,'c6cc1014128b19d1fc46b1d30a23e3b1d35db421'),
    'tokenizer_config.json':(11003,'204d76f78dac6dedc820418c30bf01145de78a21')}
PROC_FILES = {**TOKEN_FILES,
    'preprocessor_config.json':(390,'2ea84a437d448ff71b08df68fdd949d5cc4ebb64'),
    'video_preprocessor_config.json':(385,'3ba673a5ad7d4d13f54155ecd38b2a94a6dac8fe'),
    'chat_template.json':(5499,'1081bacf1af7c7c6de4a585ce02cd0fd34e382da')}
# Verified bytes from the exact public git tree at this commit, not a trace
# or assurance that the worker did not override code or precision.
SGL_COMMIT = '297e54fd105e974cdf401e5b4d20253a22c16f90'
SGL_SOURCES = {'presentation':'e68512d92183b55d5b4c1cdaf4da6b5e5225bdbafef88ee55da54cc1631e3969',
               'text_stage':'c1be177fd2e8c0d696392585a2d434d2955d1347fafac7c3bc7d8883e8914ab6',
               'encoder':'7caed23403771e4060e23fa9b0ba08e9ad1229e256766081ce02cdb1255540b5',
               'encoder_config':'69087d075bfe7f238ba087234fe5d039c6d1c0b43e512b74eb7e1880846343f5'}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def _permit(check):
    need(callable(check) and check() is True, 'fresh named single-card authorization required')


def _target(check):
    _permit(check)
    need(socket.gethostname() == 'ascend58' and all(os.environ.get(k) == v for k,v in
         {'ASCEND_RT_VISIBLE_DEVICES':'0','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}.items()),
         'requires isolated ts-58:0 offline worker')


def _stamp(s):
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns


def _small(path, limit):
    with path.open('rb') as f:
        before=os.fstat(f.fileno()); need(stat.S_ISREG(before.st_mode) and 0 < before.st_size <= limit,'bad small file')
        data=f.read(limit+1); need(len(data)==before.st_size and _stamp(path.stat())==_stamp(before)==_stamp(os.fstat(f.fileno())), 'changed small file')
    return data


def _sha(data): return hashlib.sha256(data).hexdigest()


def _check_source(obj,pin):
    need(_sha(_small(Path(inspect.getfile(obj)),4<<20))==pin,'unexpected native source for '+obj.__name__)


def _weight_stamp(path, expected, check):
    # Only stream/hash bytes on the target, no decoding, copying to disk or transport.
    size,pin=expected; h=hashlib.sha256(); total=0
    with path.open('rb') as f:
        s=os.fstat(f.fileno()); need(stat.S_ISREG(s.st_mode) and s.st_size==size,'unexpected VAE weight extent')
        while total<size:
            if total%(256<<20)==0: _permit(check)
            part=f.read(min(8<<20,size-total)); need(bool(part),'truncated weights'); h.update(part); total+=len(part)
        need(_stamp(path.stat())==_stamp(os.fstat(f.fileno()))==_stamp(s) and h.hexdigest()==pin,'VAE identity changed')
    return _stamp(s)


def _rgb(key):
    from PIL import Image
    data=_small(IMAGES/(key+'.png'),8<<20); need(_sha(data)==INPUT[key],'C31 PNG digest')
    with Image.open(io.BytesIO(data)) as image:
        need(image.format=='PNG' and image.size==(800,448),'C31 canvas mismatch'); return image.convert('RGB')


def _tensor_sha(t):
    need(t.device.type=='cpu','receipt cannot silently stage to host'); return _sha(t.detach().contiguous().numpy().tobytes())


def _check_rows(torch,key,value):
    need(value.device.type=='cpu' and value.dtype==torch.float32 and tuple(value.shape)==(350,96) and
         bool(torch.isfinite(value).all()),'unexpected VAE conditioning rows')
    digest=_tensor_sha(value); need(digest==ROWS[key],f'{key}: encoded rows differ from C38'); return digest


def encode_c31_pair(*, authorize):
    """Return (first CPU FP32 rows, last CPU FP32 rows, bounded evidence dict).

    Requires offline native C38 runtime and the exact R124 VAE wrapper, with NPU
    options already set by the caller. No global monkeypatch. The C38 pair did
    not exercise format32; native failure on that site propagates unchanged.
    """
    _target(authorize)
    import torch, torch_npu
    from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE as VAE
    need((str(torch.__version__),str(torch_npu.__version__))==('2.10.0+cpu','2.10.0.post7') and
         torch.npu.device_count()==1 and torch.npu.current_device()==0 and torch.npu.get_device_name(0)=='Ascend910A' and
         not torch.distributed.is_initialized() and not torch.is_autocast_enabled('npu') and torch.npu.is_jit_compile_false() and
         not torch.npu.matmul.allow_hf32 and not torch.npu.conv.allow_hf32,'unadmitted conditioning runtime/modes')
    comp=MODEL/'video_vae'; ck=comp/'source/model.safetensors'; _check_source(VAE,VAE_SOURCE)
    need(_sha(_small(comp/'config.json',1<<20))==VAE_CFG,'VAE config identity'); t=time.perf_counter()
    stamp=_weight_stamp(ck,VAE_WEIGHT,authorize)
    report=dict(scope='C31 first/last, FP32 encode-only wrapper, normalized patchified rows before condition noise',
                vae_weight_sha256=VAE_WEIGHT[1],vae_config_sha256=VAE_CFG,wrapper_sha256=VAE_SOURCE,
                weight_hash_s=time.perf_counter()-t,semantic_frame_indices=[0,-1],cases=[],parity_4090=False,
                same_inputs_as_4090_verified=False,format32_repair_proven=False,production_admitted=False)
    _permit(authorize); t=time.perf_counter(); dev=torch.device('npu:0')
    vae=VAE(str(comp),device=dev,load_device=torch.device('cpu'),encode_only=True,trust_remote_code=True)
    try:
        need(_stamp(ck.stat())==stamp and not hasattr(vae.model,'decoder') and
             all(p.device.type=='cpu' and p.dtype==torch.float32 for p in vae.parameters()) and
             sum(p.nbytes for p in vae.parameters())==721351552,'bad encoder configuration')
        report['cpu_load_s']=time.perf_counter()-t
        with torch.inference_mode():
            _permit(authorize); t=time.perf_counter(); vae.encoder_component.load_to_device(); torch.npu.synchronize(); report['stage_s']=time.perf_counter()-t
            need(all(p.device==dev and p.dtype==torch.float32 for p in vae.parameters()),'encoder was not staged on card0')
            result=[]
            for key in ('first','last'):
                _permit(authorize)
                with _rgb(key) as image:
                    t=time.perf_counter(); rows=vae.encode_image(image); torch.npu.synchronize(); wall=time.perf_counter()-t
                report['cases'].append(dict(role=key,input_sha256=INPUT[key],shape=[350,96],dtype='float32',
                                            rows_sha256=_check_rows(torch,key,rows),encode_s=wall)); result.append(rows)
    finally:
        vae.encoder_component.offload_to_cpu(); torch.npu.synchronize()
    return result[0],result[1],report


def _presentation(tokenizer, prompt, counts):
    # Stock 0.5.23 presentation.py:116-131. No chat template or default specials.
    need(isinstance(prompt,str) and bool(prompt) and len(counts)==2 and all(type(n) is int and 0<n<=8192 for n in counts),'bad FL2VA inputs')
    start,pad,end=[tokenizer.convert_tokens_to_ids(s) for s in ('<|vision_start|>','<|image_pad|>','<|vision_end|>')]
    need(all(type(v) is int and v>=0 and v!=getattr(tokenizer,'unk_token_id',None) for v in (start,pad,end)) and len({start,pad,end})==3,'missing visual tokens')
    ids=[]; tags=[]
    def text(s):
        segment=list(tokenizer(s,add_special_tokens=False)['input_ids'])
        need(segment and all(type(v) is int and v>=0 and v not in (start,pad,end) for v in segment),'invalid FL2VA text IDs')
        ids.extend(segment); tags.extend([1]*len(segment))
    for index,n in enumerate(counts,1):
        text(f'<Picture {index}>: '); ids.extend([start]+[pad]*n+[end]); tags.extend([0]*(n+2))
    text(prompt); return ids,tags


def _counts(grids, merge):
    need(type(merge) is int and merge>0 and len(grids)==2,'bad image merge/grid')
    for g in grids:
        need(len(g)==3 and all(type(v) is int and v>0 for v in g) and g[0]==1 and g[1]%merge==g[2]%merge==0,'bad image grid')
    counts=[math.prod(g)//merge**2 for g in grids]; need(all(0<c<=8192 for c in counts),'oversized image grid'); return counts


def _verify_components():
    identities={}
    for sub,files in (('tokenizer',TOKEN_FILES),('processor',PROC_FILES)):
        d=MODEL/sub
        need({f.name for f in d.iterdir() if not f.name.startswith('.')}==set(files),'unexpected '+sub+' files')
        for name,(size,pin) in files.items():
            data=_small(d/name,size); need(len(data)==size and hashlib.sha1(b'blob '+str(size).encode()+b'\0'+data).hexdigest()==pin,'unverified '+sub+'/'+name)
            identities[sub+'/'+name]=_sha(data)
    return identities


def inspect_native_hidden(*, authorize, hidden, tags):
    """Describe the actual native encode_ids return, never change it or admit parity.

    Use only when another authorized caller has already computed fresh Qwen rows.
    A float16 to bfloat16 conversion here is NOT a reference encoder and this
    module deliberately does not offer one. No teacher activations or byte dumps.
    """
    _target(authorize)
    import torch
    need(tags.device.type=='cpu' and tags.dtype==torch.int64 and tags.ndim==1 and tags.numel()>0 and
         set(tags.tolist())=={0,1},'requires ordered multimodal tags')
    need(hidden.device.type=='cpu' and hidden.dtype in (torch.float16,torch.bfloat16,torch.float32) and
         tuple(hidden.shape)==(tags.numel(),5120),'native hidden metadata')
    finite=bool(torch.isfinite(hidden).all()); need(finite,'nonfinite native hidden rows')
    words=hidden.detach().contiguous().view(torch.uint8)
    return dict(shape=list(hidden.shape),observed_dtype=str(hidden.dtype),finite=True,words_sha256=_tensor_sha(words),
                reported_stock_source_return_dtype='torch.bfloat16',dtype_matches_stock_return=hidden.dtype==torch.bfloat16,
                parity_4090=False,production_admitted=False,scope='metadata and bytes of caller-supplied CPU rows, not proof of executed encoder identity')


def prepare_c31_text(*, authorize):
    """Return (native encode_ids kwargs, token tags, report). No Qwen forward.

    The reference uses BF16 vision pixels and BF16 returned states. Do NOT
    pre-round pixels here: the encoder owns its own arithmetic. The native R124
    encoder may be FP16, and its pipeline broadcasts FP16; no cast can establish
    equivalence. Layer 50, without the language-model final norm or LM head,
    is a *selection* contract. Actual 4090 tokens, hidden rows, dtype overrides,
    optional conditioning projection and full encoder weight identity are not verified.
    """
    _target(authorize)
    import torch
    from transformers import Qwen2TokenizerFast, Qwen3VLProcessor
    from vllm_omni.model_executor.models.minimax_h3.preprocessing import build_minimax_h3_presentation as native_build
    _check_source(native_build,NATIVE_PREP); files=_verify_components(); _permit(authorize)
    tokenizer=Qwen2TokenizerFast.from_pretrained(str(MODEL),subfolder='tokenizer',local_files_only=True)
    proc=Qwen3VLProcessor.from_pretrained(str(MODEL),subfolder='processor',local_files_only=True)
    with _rgb('first') as a, _rgb('last') as b:
        vision=proc.image_processor(images=[a,b],return_tensors='pt')
    pixels,grid=vision['pixel_values'],vision['image_grid_thw']; merge=proc.image_processor.merge_size
    need(grid.device.type==pixels.device.type=='cpu' and tuple(grid.shape)==(2,3) and grid.dtype==torch.int64,'unexpected processor grid')
    grids=grid.tolist(); ns=_counts(grids,merge)
    need(pixels.ndim==2 and pixels.shape[0]==sum(math.prod(g) for g in grids) and pixels.dtype==torch.float32 and bool(torch.isfinite(pixels).all()),'unverified processor output')
    ids,tags=native_build(tokenizer,prompt=PRIMARY_PROMPT,task='fl2va',condition_labels=[],image_grid_thw=grid,video_grid_thw=None,video_timestamps=None,merge_size=merge)
    ref_ids,ref_tags=_presentation(tokenizer,PRIMARY_PROMPT,ns)
    need(ids.device.type==tags.device.type=='cpu' and ids.dtype==tags.dtype==torch.long and ids.tolist()==ref_ids and tags.tolist()==ref_tags,'FL2VA presentation drift')
    report=dict(scope='frozen primary prompt, C31 target canvas; no native or CUDA Qwen forward',
                prompt_sha256=_sha(PRIMARY_PROMPT.encode()),input_files_sha256=dict(INPUT),text_len=len(ids),grid_thw=grids,
                merge_size=merge,image_token_counts=ns,pixel_shape=list(pixels.shape),pixel_dtype=str(pixels.dtype),
                input_ids_sha256=_tensor_sha(ids),token_tags_sha256=_tensor_sha(tags),pixels_sha256=_tensor_sha(pixels),
                component_files_sha256=files,native_presentation_sha256=NATIVE_PREP,sglang_commit=SGL_COMMIT,sglang_sources=dict(SGL_SOURCES),
                stock_hidden_selection='first 50 layers, identity final norm, [seq,5120], encoder returns BF16; optional conditioning projection if configured',
                parity_4090=False,hidden_states_available=False,same_inputs_as_4090_verified=False,production_admitted=False)
    return dict(input_ids=ids,pixel_values=pixels,image_grid_thw=grid),tags,report
