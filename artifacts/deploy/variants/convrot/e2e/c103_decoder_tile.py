"""C103: run one original FL2VA VIDEO decoder tile on a fresh 910A lease.

The original per-tile graph runs unmodified except for scoped attention. Each
actual layer's Q/K/V passes C101 dual FP32 numerical and complete live-word
repeat/poison/restore checks before its clean result may reach that layer's
original output projection. No fallback. Raw tile only, never a blended,
trimmed or encoded clip; no tensor export, no deployment enrollment.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import math
import os
import re
import signal
import time
import traceback
import warnings
from contextlib import ExitStack, contextmanager
from pathlib import Path

if __package__:
    from . import c101_decoder_fast as fa
else:
    import c101_decoder_fast as fa

need, sha, pin = fa.need, fa.sha, fa.pin
RUN, PARENT = 'e2e20261210c103','e2e20261210c100'
ROOT = Path('/home/h3-convrot-i8-'+RUN)
BUDGET, MARGIN = 600, 730
C101_ROOT = Path('/home/h3-convrot-i8-e2e20261210c101')
C101_RECEIPT = 'f504bc9cd3d3b1fc31fdc8f9ab98a0b01092b439116ffc8378b7f072a07b2595'
C101_GATE = 'd0d2be3ac4d5fc770923d0524a1f3f26082a30067946b5dd09f9b3a332ef1552'
C101_COMMENT = '7585930174'
PINS = {**fa.PINS, 'c101_decoder_fast.py':'0c5129f734aee551ac72745a23fbc4e074936f34f159326208b22f55e826c1d7'}
MANIFEST = fa.MANIFEST | {'c103_decoder_tile.py'}
BLOCKS, PREFIX = 36,4
TILE, PIXELS = (1,24,7,16,16),(1,3,28,256,256)
TILE_WORDS = math.prod(PIXELS)
D_MODEL = fa.H*fa.D
TOKENS = fa.LIVE
PATCHES = math.prod(TILE[2:])
ATTN_SHAPE = (1,TOKENS,fa.H,fa.D)
CAP, RESERVE = 20<<30, 2<<30
LEGS = fa.base.LEGS


def registration(cases):
    need('c103' in cases.CASES,'C103 needs its own fresh C100 case')
    files,comment = tuple(cases.files('c103')),cases.comment('c103')
    need(cases.CASES['c103'][:3]==('c103_decoder_tile',BUDGET,MARGIN) and cases.parent('c103')==PARENT
         and set(files)==MANIFEST and len(files)==len(MANIFEST) and re.fullmatch('[1-9][0-9]{0,15}',comment)
         and comment not in {cases.COMMENT,C101_COMMENT} and all(comment!=cases.comment(x) for x in cases.CASES if x!='c103'),
         'wrong C103 manifest/lease/Issue binding')
    return comment


def prior_gate(d, raw, receipt, bridge):
    need(sha(raw)==C101_GATE,'wrong C101 historical execution-gate bytes')
    g=d._json(raw)
    need(set(g)=={'scope','run_id','start_comment','project_in_progress_verified','lease','clock','sources',
                 'cann_env_sha256','bridge_sha256'} and g['project_in_progress_verified'] is True
         and (g['scope'],g['run_id'],g['start_comment'],g['cann_env_sha256'],g['bridge_sha256'])==
         ('convrot_ts58_card0_c101','e2e20261210c101',
          'https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-'+C101_COMMENT,pin.FULL_CANN,bridge)
         and (g['lease']['host'],g['lease']['pool'],g['lease']['note'])==('ts-58','dormant','#30:e2e20261210c92')
         and receipt['issue_comment']==C101_COMMENT and receipt['parent']==fa.PARENT and receipt['run_id']==g['run_id'],
         'wrong historical C101 scope/bridge')
    src=g['sources']
    need(set(src)==fa.MANIFEST and all(type(h) is str and re.fullmatch('[0-9a-f]{64}',h) for h in src.values())
         and all(src[k]==v for k,v in PINS.items()),'historical C101 source manifest differs')
    return src  # historical provenance only, never returned as an authorization


def _gate_summary(report):
    """Keep scalar gate evidence, including partial failure, not full vectors."""
    ref=report.get('reference',{})
    r=dict(reference={k:ref[k] for k in ('compared_components','fixed_repeat_exact','agreement_max_abs','violations',
                                        'absolute_limit','relative_rmse_limit','nearest_half_floor_exemption') if k in ref},legs={})
    for name,x in report.get('legs',{}).items():
        row=r['legs'][name]={k:x[k] for k in ('passed','finite','query_rows','qk_cube_calls','pv_cube_calls','used_full_live_key_count',
                                             'max_limb_error_fraction','max_component_limb_error_bound','lse_violations','lse_max_abs',
                                             'full_live_half_word_differences_vs_clean','full_live_lse_word_differences_vs_clean') if k in x}
        for k in ('strict_c77_metrics','independent_tree_metrics'):
            if k in x:
                z=x[k]
                row[k]={a:z[a] for a in ('passed','sampled_components','absolute_limit','relative_rmse_limit','max_abs','abs_violations',
                                         'max_row_relative_rmse','floor_max_abs','nearest_half_floor_above_cap',
                                         'abs_violations_where_half_could_pass') if a in z}
    r.update({k:report[k] for k in ('sampled_attention_passed','checked_live_half_words','checked_live_lse_words','source_output_shape') if k in report})
    return r


def _check_site(r):
    ref=r['reference']
    need(r.get('sampled_attention_passed') is True and r['checked_live_half_words']==fa.WORDS and r['checked_live_lse_words']==fa.H*TOKENS
         and r['source_output_shape']==list(ATTN_SHAPE) and ref['compared_components']==768 and ref['fixed_repeat_exact'] is True
         and ref['absolute_limit']==fa.ABS and ref['relative_rmse_limit']==fa.RRMSE and ref['violations']==0
         and ref['nearest_half_floor_exemption'] is False and set(r['legs'])==set(LEGS),'incomplete independently gated C101 site')
    for name in LEGS:
        rr=r['legs'][name]
        need(rr['passed'] is rr['finite'] is True and rr['used_full_live_key_count']==TOKENS and rr['query_rows']==fa.H*TOKENS
             and (rr['qk_cube_calls'],rr['pv_cube_calls'])==(64,512)
             and rr['full_live_half_word_differences_vs_clean']==rr['full_live_lse_word_differences_vs_clean']==rr['lse_violations']==0,
             'C103 site lacks complete live coverage/stability: '+name)
        for reference in ('strict_c77_metrics','independent_tree_metrics'):
            m=rr[reference]
            need(m['passed'] is True and m['sampled_components']==768 and m['absolute_limit']==fa.ABS
                 and m['relative_rmse_limit']==fa.RRMSE and m['max_abs']<=fa.ABS and m['max_row_relative_rmse']<=fa.RRMSE
                 and m['nearest_half_floor_above_cap']==m['abs_violations']==0,'C103 site strict FP32 gate: '+name+'/'+reference)


def history(replay, raw, gate, c):
    need(sha(raw)==C101_RECEIPT,'wrong frozen C101 actual first-site receipt')
    r=replay.d._json(raw)
    src=prior_gate(replay.d,gate,r,c.BRIDGE_SHA)
    need((r['schema'],r['phase'],r['disposition'])==('h3.convrot.c101_decoder_fast/v1','c101_sampled_first_attention_only','PASS_SAMPLED_FIRST_ATTENTION_ONLY')
         and all(r[k] is True for k in ('completed','model_weights_loaded','first_decoder_attention_passed','original_hook_restored',
                                        'decode_stopped_before_attention_return','prefix_restored_to_cpu'))
         and all(r[k] is False for k in ('decoder_enrolled','full_clip','new_object_compiled','model_activations_exported','model_precision_approved'))
         and r['original_attention_entries']==1 and r['fa_kernel_pins'] is None and r['denoiser_forwards']==0
         and r['source_sha256']==fa.PINS and r['runtime']['device_scope']=='Ascend910A/physical0'
         and r['runtime']['process_math_modes_restored'] is r['private_prefix_scope']['restored'] is True
         and r['private_prefix_scope']['verified_live_cann']==pin.FULL_CANN and r['video_source_objects']==18
         and r['wrapper_sha256']==replay.d.WRAPPER_SHA and r['release_manifest_sha256']==replay.d.ROLE_MANIFEST_SHA
         and r['original_video_weight_sha256']==replay.d.WEIGHTS['video_vae/source/model.safetensors'][1]
         and (r['tile']['shape'],r['tile']['seed'],r['tile']['normalized_input_sha256'])==(list(TILE),replay.SEED,replay.LATENT_SHA),
         'unqualified historical C101 first-site proof')
    a=r['actual_first_attention']
    _check_site(_gate_summary(a['c101']))
    need(a['sampled_attention_passed'] is a['same_worker_exact_c95']['sampled_attention_passed'] is True
         and r['history']['c95_receipt_sha256']==fa.C95_RECEIPT and r['candidate_synthetic']['passed'] is True,
         'missing original C101 C95/FP32 controls')
    return src,dict(receipt_sha256=C101_RECEIPT,execution_gate_sha256=C101_GATE,first_site_only=True,
                    historical_gate_never_authorizes=True,first_site_wall_s=a['timing']['c101_median_s'])


def _plan(full, prefix, free, reserved):
    """Conservative FP32 residency + upper bound for possible Half casts."""
    need(all(type(x) is int and 0<=x for x in (full,prefix,free,reserved)) and 0<prefix<full,
         'invalid decoder storage or device inventory')
    for name,n,b in (('all_36',BLOCKS,full),('bounded_first_4',PREFIX,prefix)):
        extra=b+(b+1)//2+RESERVE
        if free>=extra and reserved+extra<=CAP:
            return dict(mode=name,planned_blocks=n,stage_original_bytes=b,conservative_additional_bytes=extra)
    raise ValueError('neither full original tile nor four-block prefix fits the 20 GiB memory guard')


def _snapshot(modules):
    """Local structural/storage identity. Never serialize pointers or contents."""
    out={}
    groups={}
    for m in modules:
        for x in (*m.parameters(),*m.buffers()):
            storage=x.untyped_storage()
            addr=storage.data_ptr()
            desc=(x.device,x.dtype,tuple(x.shape),tuple(x.stride()),x.storage_offset(),addr,storage.nbytes())
            out[id(x)]=desc
            groups[(x.device,addr)]=storage.nbytes()
    return out,sum(groups.values())


def _tensors(t, modules, dev):
    return all(not m.training and all(p.device==dev and p.dtype==t.float32 for p in m.parameters())
               and all(b.device==dev and (not b.is_floating_point() or b.dtype==t.float32) for b in m.buffers()) for m in modules)


def _architecture(t,replay,model,mods):
    inner=model.model
    dec=inner.decoder
    blocks=tuple(dec.transformer_blocks)
    state=mods['parallel'].get_parallel_state()
    need(model.decode_only and not model.training and not hasattr(inner,'encoder') and not hasattr(inner,'quant_conv')
         and model.parallel_size==1 and inner.use_vit_decoder and (inner.vae_ratio,inner.vae_ratio_t)==(16,4)
         and inner.decoder_tiling and (inner.decoder_tile_size,inner.clip_length)==(256,17)
         and model.config_dict['latent_channels']==24 and not dec.t_causal and not dec.spatial_parallel
         and not dec.gradient_checkpointing and dec.num_register_tokens==4 and (dec.config.patch_size,dec.config.patch_size_t)==(16,4)
         and type(dec) is mods['vae_vit'].ViT3DDecoder and type(inner) is mods['klvae'].AutoencoderKLLegacy
         and state.get('sp_size')==state.get('tp_size')==1 and state.get('sp_enabled') is False
         and len(blocks)==BLOCKS and len({id(b) for b in blocks})==BLOCKS
         and all(type(b) is mods['base_module'].TransformerBlock and not b.training and
                 type(b.attn) is mods['attention'].Attention and not b.attn.spatial_parallel and (b.attn.heads,b.attn.dim_head)==(fa.H,fa.D)
                 and not b.ff._compile_forward_enabled and b.ff._compiled_forward is None for b in blocks)
         and tuple(dec.register_tokens.shape)==(1,4,D_MODEL) and set(dict(dec.named_parameters(recurse=False)))=={'register_tokens'},
         'not the original eager 36-block decoder and SP/TP1 layout')
    return inner,dec,blocks


def _prefix_modules(t,inner,dec,blocks):
    # Carrier binds references to original direct decoder parameters/buffers,
    # not new values, code paths or module slots in the original model.
    direct=t.nn.Module().eval()
    for name,p in dec.named_parameters(recurse=False):
        direct.register_parameter(name,p)
    for name,b in dec.named_buffers(recurse=False):
        direct.register_buffer(name,b)
    return (inner.post_quant_conv,dec.x_embedder,dec.pos_embed,direct,*blocks[:PREFIX])


@contextmanager
def _resident(t,replay,wrapper,model,inner,dec,blocks,authorize,r):
    full=(inner.post_quant_conv,dec)
    head=_prefix_modules(t,inner,dec,blocks)
    cpu,dev=t.device('cpu'),t.device('npu:0')
    need(_tensors(t,full,cpu),'decoder parameters or FP32 buffers were not original CPU masters')
    original,full_bytes=_snapshot(full)
    _,prefix_bytes=_snapshot(head)
    free,total=map(int,t.npu.mem_get_info(0))
    reserved=int(t.npu.memory_reserved(0))
    mem=r['residency']=dict(full_original_storage_bytes=full_bytes,prefix_original_storage_bytes=prefix_bytes,
                             free_before=free,capacity=total,reserved_before=reserved,cap=CAP,reserve=RESERVE,restored=False)
    plan=_plan(full_bytes,prefix_bytes,free,reserved)
    mem.update(plan)
    mods=full if plan['planned_blocks']==BLOCKS else head
    stager_cls=wrapper.PinnedModuleStager
    need(stager_cls.__module__=='vllm_omni.diffusion.offloader.module_residency', 'wrong native CPU-master stager')
    # The private wrapper already prepared the immutable masters. Rebind the
    # selected originals without allocating another pinned master bank. Both
    # groups kept here use the same native stager and identical FP32 bytes.
    stager=stager_cls(mods,dev,pin_memory=False)
    try:
        need(authorize() is True,'expired before C103 staging')
        start=time.monotonic_ns()
        stager.load()
        t.npu.synchronize()
        mem['stage_sync_s']=(time.monotonic_ns()-start)/1e9
        current=int(t.npu.memory_reserved(0))
        mem['reserved_after_stage']=current
        need(current+RESERVE<=CAP and _tensors(t,mods,dev)
             and (plan['planned_blocks']==BLOCKS or _tensors(t,blocks[PREFIX:],cpu)),
             'C103 staging exceeds cap or changed FP32/native storage')
        yield plan['planned_blocks']
    finally:
        try:
            stager.offload()
        finally:
            try:
                t.npu.synchronize()
            finally:
                after,_=_snapshot(full)
                mem['restored']=_tensors(t,full,cpu) and original==after and not stager.loaded
                mem['peak_reserved_bytes']=int(t.npu.max_memory_reserved(0))
                mem['peak_allocated_bytes']=int(t.npu.max_memory_allocated(0))
        need(mem['restored'] and mem['peak_reserved_bytes']<=CAP,'C103 FP32 master restoration or device memory cap failed')


class PrefixStop(Exception):
    """Private sentinel caught only at the predeclared natural block boundary."""


class Walk:
    """Sequence witness for the original calls; no return counting from a loop."""
    def __init__(self,limit,r):
        need(limit in (BLOCKS,PREFIX),'unknown original tile extent')
        self.limit,self.r=limit,r
        self.stop=PrefixStop()
        self.state='post_quant:in'
        self.active=None
        self.entered=[]
        self.completed=[]
        self.returns=[]
        self.projected=[]
        self.boundary=False
        r.update(blocks_entered=self.entered,blocks_completed=self.completed,qualified_attention_returns=self.returns,
                 blocks_past_original_attention_projection=self.projected,planned_blocks=limit,sites={},stations={})

    def step(self,state,next_state):
        need(self.state==state,'out-of-order original native decoder call, expected '+self.state+' but saw '+state)
        self.state=next_state

    def start_block(self,i):
        need(self.active is None and i==len(self.completed) and self.state=='block:in' and i<BLOCKS,'original block order/owner changed')
        if i==self.limit:
            self.boundary=True
            self.r['intentional_stop_before_block']=i
            self.state='stopped'
            raise self.stop
        need(i<self.limit,'unadmitted block entered')
        self.active=i
        self.entered.append(i)
        self.state='attention:in'

    def start_fa(self):
        need(self.active is not None,'attention not owned by an original block')
        self.step('flash:in','flash:running')
        return self.active

    def pass_fa(self,i):
        need(i==self.active and i==len(self.returns),'unexpected cross-block FA return')
        self.step('flash:running','attention:out')
        self.returns.append(i)

    def post_attn(self,i):
        need(i==self.active and bool(self.returns) and i==self.returns[-1],'original attention projection without qualified FA')
        self.step('attention:out','block:out')
        self.projected.append(i)

    def end_block(self,i):
        need(i==self.active and bool(self.projected) and i==self.projected[-1],'original block did not complete attention projection')
        self.step('block:out','norm:in' if i==BLOCKS-1 else 'block:in')
        self.completed.append(i)
        self.active=None

    def finish(self, tile_returned):
        expected=list(range(self.limit))
        need(self.entered==self.completed==self.returns==self.projected==expected and self.active is None
             and ((tile_returned is True and self.limit==BLOCKS and not self.boundary and self.state=='tile:out')
                  or (tile_returned is False and self.limit==PREFIX and self.boundary and self.state=='stopped')),
             'incomplete native block walk or tile return')


def _tensor(t,x,dev,shape,dtypes):
    need(x.device==dev and tuple(x.shape)==shape and x.dtype in dtypes and not x.requires_grad and bool(t.isfinite(x).all()),
         'unexpected original tensor shape/precision/device or nonfinite output')
    return dict(shape=list(shape),dtype=str(x.dtype),elements=x.numel(),finite=True)


def _install_hooks(stack,t,replay,inner,dec,blocks,walk,dev,authorize,r):
    act=(t.float32,t.float16)
    rows=(1,TOKENS,D_MODEL)
    def guard():
        need(authorize() is True and t.is_autocast_enabled('npu') and t.get_autocast_dtype('npu')==t.float16
             and t.npu.max_memory_reserved(0)<=CAP,'C103 native autocast, time or HBM guard')
    def boundary(module,name,nxt,shape,dtypes=act):
        def before(m,args):
            guard()
            need(m is module and len(args)==1,'wrong original '+name+' call')
            walk.step(name+':in',name+':out')
        def after(m,args,x):
            guard()
            need(m is module,'wrong original '+name+' return')
            walk.step(name+':out',nxt)
            walk.r['stations'][name]=_tensor(t,x,dev,shape,dtypes)
        stack.callback(module.register_forward_pre_hook(before).remove)
        stack.callback(module.register_forward_hook(after).remove)
    boundary(inner.post_quant_conv,'post_quant','embed:in',TILE)
    boundary(dec.x_embedder,'embed','block:in',(1,PATCHES,D_MODEL))
    boundary(dec.norm_out,'norm','projection:in',rows,(t.float32,))
    boundary(dec.proj_out,'projection','tile:out',(1,TOKENS,3*4*16*16))
    def per_block(i,b):
        def before(m,args):
            guard()
            need(m is b,'wrong original block entry')
            r['phase']='original_block_'+str(i)
            walk.start_block(i)
            _tensor(t,args[0],dev,rows,(t.float32,))
        def attn_before(m,args):
            guard()
            need(m is b.attn and i==walk.active,'wrong original attention owner')
            walk.step('attention:in','flash:in')
        def attn_after(m,args,out):
            guard()
            need(m is b.attn,'wrong original attention projection owner')
            row=walk.r['sites'][str(i)]
            row['original_attention_projection']=_tensor(t,out,dev,rows,act)
            walk.post_attn(i)
        def after(m,args,out):
            guard()
            need(m is b,'wrong original block return owner')
            row=walk.r['sites'][str(i)]
            row['original_block_return']=_tensor(t,out,dev,rows,(t.float32,))
            walk.end_block(i)
        stack.callback(b.register_forward_pre_hook(before).remove)
        stack.callback(b.attn.register_forward_pre_hook(attn_before).remove)
        stack.callback(b.attn.register_forward_hook(attn_after).remove)
        stack.callback(b.register_forward_hook(after).remove)
    for i,b in enumerate(blocks):
        per_block(i,b)


def _attempt(t,npu,np,replay,auth,r):
    d=replay.d
    d._target(ROOT,auth)
    r['acl_precision_mode_observed']=d._runtime(t,npu)
    r['phase']='verify_all_original_video_payloads'
    mark=time.monotonic_ns()
    roles,stamps=replay._video_identities(auth)
    r.update(video_source_objects=len(roles),original_video_weight_sha256=d.WEIGHTS['video_vae/source/model.safetensors'][1],
             release_manifest_sha256=d.ROLE_MANIFEST_SHA,weight_verification_s=(time.monotonic_ns()-mark)/1e9)
    wrapper=d._private_wrapper(ROOT)
    dev=t.device('npu:0')
    mark=time.monotonic_ns()
    r['phase']='load_original_video_decoder_only_cpu'
    model=wrapper.MiniMaxH3VideoVAE(str(d.MODEL/'video_vae'),device=dev,load_device=t.device('cpu'),
                                    encode_only=False,decode_only=True,trust_remote_code=True).eval()
    r.update(model_weights_loaded=True,wrapper_sha256=d.WRAPPER_SHA,cpu_load_wall_s=(time.monotonic_ns()-mark)/1e9)
    mods=d._loaded_bundle(model,'video_vae',roles,ROOT)
    d._verify_stamps(stamps)
    fp32_bytes=d._fp32_modules(t,model,t.device('cpu'))
    r['original_fp32_parameter_bytes']=fp32_bytes
    inner,dec,blocks=_architecture(t,replay,model,mods)
    host=replay.frozen_latent(np)
    need(host.shape==TILE and str(host.dtype)=='float32' and sha(host)==replay.LATENT_SHA,'changed frozen synthetic tile')
    r['tile_input']=dict(shape=list(TILE),dtype='torch.float32',seed=replay.SEED,normalized_sha256=replay.LATENT_SHA,
                         origin='predeclared synthetic local tile, not terminal sampler rows')
    t.npu.reset_peak_memory_stats(0)
    r['phase']='admit_original_fp32_decoder_residency'
    original_flash=mods['flash'].flash_attn
    r['original_hook_restored']=False
    try:
        with _resident(t,replay,wrapper,model,inner,dec,blocks,auth,r) as limit:
            session=r['native_tile_walk']={}
            walk=Walk(limit,session)
            stream=int(t.npu.current_stream().npu_stream)
            need(stream>0,'C103 worker missing original stream')
            def hook(q,k,v,causal=False,mask_mod=None,block_sparse=None,aux_tensors=None):
                i=walk.start_fa()
                r['phase']='qualify_original_attention_'+str(i)
                need(causal is False and mask_mod is block_sparse is aux_tensors is None
                     and t.is_autocast_enabled('npu') and t.get_autocast_dtype('npu')==t.float16
                     and all(x.shape==ATTN_SHAPE and x.dtype==t.float16 and x.device==dev for x in (q,k,v))
                     and int(t.npu.current_stream().npu_stream)==stream and auth() is True,
                     'unsupported original D64 producer layout/mask/stream')
                site=session['sites'][str(i)]=dict(source_qkv_shape=list(ATTN_SHAPE),source_qkv_dtype='torch.float16')
                checkpoint={}
                beg=time.monotonic_ns()
                try:
                    with t.autocast('npu',enabled=False):
                        out=fa.qualify_site(replay,t,q,k,v,authorize=auth,report=checkpoint)
                        _check_site(_gate_summary(checkpoint))
                        need(out.device==dev and out.shape==ATTN_SHAPE and out.dtype==t.float16 and out.is_contiguous()
                             and t.npu.max_memory_reserved(0)<=CAP and auth() is True,'unqualified C103 writeback')
                finally:
                    site.update(_gate_summary(checkpoint),guarded_attention_with_oracles_wall_s=(time.monotonic_ns()-beg)/1e9)
                walk.pass_fa(i)
                return out
            output=None
            latent=t.from_numpy(host).to(dev)
            t.npu.synchronize()
            started=time.monotonic_ns()
            try:
                with ExitStack() as stack:
                    _install_hooks(stack,t,replay,inner,dec,blocks,walk,dev,auth,r)
                    with d._video_fa(model,mods,hook),t.autocast('npu',dtype=t.float16):
                        output=inner.decode(model._denormalize_latent(latent))
            except PrefixStop as step:
                need(step is walk.stop and output is None,'unexpected decoder interruption')
            finally:
                session['last_original_graph_state']=walk.state
                session['observed_last_active_block']=walk.active
                session['observation_wall_s']=(time.monotonic_ns()-started)/1e9
            t.npu.synchronize()
            session['audited_walk_sync_wall_s']=(time.monotonic_ns()-started)/1e9
            walk.finish(output is not None)
            if output is not None:
                r['phase']='validate_original_unpatch_tile_return'
                summary=_tensor(t,output,dev,PIXELS,(t.float32,))
                need(output.numel()==TILE_WORDS and output.is_contiguous() and bool((output!=0).any()),'invalid raw original tile')
                summary.update(min=float(output.amin()),max=float(output.amax()),nonzero=True)
                r['raw_tile_output']=summary
                del output
            r['planned_extent_passed']=True
    finally:
        r['original_hook_restored']=mods['attention'].flash_attn is mods['flash'].flash_attn is original_flash
        d._verify_stamps(stamps)
        r['original_payload_file_stamps_preserved']=True
    need(auth() is True and r['original_hook_restored'] and r['residency']['restored']
         and d._fp32_modules(t,model,t.device('cpu'))==fp32_bytes and r['planned_extent_passed'],
         'missing original scope/restoration or tile block gates')
    r['one_raw_native_tile_completed']=r.get('raw_tile_output') is not None


@contextmanager
def _native_scope(c,guards,replay,auth,r):
    d=replay.d
    saved=replay.ROOT,d.CANN_SHA
    need(saved==(pin.C70_ROOT,pin.BAD_CANN) and d.CANN_ENV==pin.CANN_ENV==c.SDK/'set_env.sh','original decoder source scope changed')
    need(auth() is True and guards.CANN==pin.FULL_CANN==sha(c.read_small(d.CANN_ENV.resolve(strict=True),128<<10)),
         'live C103 canonical CANN verification failed')
    r['scope']=dict(restored=False,original_source_checks_retained=True)
    replay.ROOT,d.CANN_SHA=ROOT,pin.FULL_CANN
    try:
        yield
    finally:
        replay.ROOT,d.CANN_SHA=saved
        r['scope']['restored']=(replay.ROOT,d.CANN_SHA)==saved


def _sources(c, src, historical):
    need(not os.path.lexists(ROOT/'__pycache__') and set(src)==MANIFEST,'C103 wrong private source root/inventory')
    # Reproduce original audited source bytes; only the lead-owned launch
    # registry necessarily changes between C101 and C103.
    for name,p in historical.items():
        if name!='round43_cases.py':
            need(src[name]==p and sha(c.read_small(ROOT/name,128<<10,private=True))==p,'historical C101 dependency changed: '+name)
    replay=importlib.import_module('c70_fenced_decoder_fa')
    for mod in (fa,fa.base,fa.old,fa.old.kernel,fa.old.kernel.c79,fa.c83,pin,fa.wide,replay,replay.d,replay.c64,replay.c58,replay.plain):
        p=Path(mod.__file__).resolve(strict=True)
        need(p.parent==ROOT and p.name in PINS,'non-private C103 decoder module')
    need(replay.TILE==TILE and replay.G.shape==(1,fa.H,fa.N,fa.D) and replay.G.live==TOKENS
         and replay.MAX_ABS==fa.ABS and replay.MAX_RRMSE==fa.RRMSE and replay.SCALE==fa.SCALE
         and replay.d._target.__globals__ is replay.d.__dict__,'original C103 runtime contract changed')
    return replay


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--diagnostic',required=True,action='store_true')
    ap.parse_args(argv)
    import round43_cases as cases
    import round43_guard as guards
    import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__)
    comment=registration(cases)
    need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong fresh C103 one-shot marker')
    c.write_new(ROOT/'attempt.json',json.dumps(dict(run_id=RUN,pid=os.getpid())).encode())
    signal.signal(signal.SIGTERM,c.stop_on_term)
    start=time.monotonic_ns()
    r=dict(schema='h3.convrot.c103_decoder_tile/v1',run_id=RUN,parent=PARENT,issue_comment=comment,phase='lease_and_original_c101',
           completed=False,disposition='REJECT_OR_INCOMPLETE',wall_budget_s=BUDGET,one_raw_native_tile_completed=False,
           decoder_enrolled=False,full_clip=False,audio_decoded=False,tile_outputs_exported=False,model_activations_exported=False,
           model_precision_approved=False,model_weights_loaded=False,denoiser_forwards=0,new_object_compiled=False,
           numerical_scope='per-site two independent 768-component FP32 references + complete Half/LSE replay words; no video quality comparison',
           timing_scope='guarded walk with per-site qualification, not production tile or clip latency')
    try:
        auth=guards.verified(ROOT,'c103')
        need(auth() is True,'C103 fresh lease gate absent')
        replay=importlib.import_module('c70_fenced_decoder_fa')
        h,r['history']=history(replay,c.read_generated(C101_ROOT/'receipt.json',128<<10,root=C101_ROOT),
                               c.read_generated(C101_ROOT/'execution-gate.json',16<<10,root=C101_ROOT),c)
        g=replay.d._json(c.read_small(ROOT/'execution-gate.json',16<<10,private=True))
        replay=_sources(c,g['sources'],h)
        r['source_sha256']=PINS
        with _native_scope(c,guards,replay,auth,r):
            replay._private_hf(c)
            so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0'
            need(sha(c.read_small(so,4<<20))==replay.GOMP_SHA,'wrong OMP runtime')
            omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL)
            def work(t,npu,p,k,l,lib):
                import numpy as np
                r['phase']='fresh_native_C101_math_witness'
                with t.inference_mode(),warnings.catch_warnings():
                    warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*')
                    fa.synthetic(replay,t,np,auth,r.setdefault('native_c101_witness',{}))
                    _attempt(t,npu,np,replay,auth,r)
            c.with_checked_runtime(r.setdefault('runtime',{}),c.SDK.resolve(strict=True),work)
            need(omp is not None and r['runtime']['process_math_modes_restored'] is True,'C103 math modes not restored')
        need(auth() is True and r['scope']['restored'] is True and (time.monotonic_ns()-start)/1e9<BUDGET,'C103 wall/restore gate failed')
        if r['one_raw_native_tile_completed']:
            r.update(completed=True,disposition='ONE_AUDITED_RAW_VIDEO_TILE_ONLY',phase='original_single_native_tile_returned')
        else:
            r.update(completed=True,disposition='BOUNDED_ORIGINAL_PREFIX_ONLY',phase='original_four_block_prefix_returned')
    except (Exception,SystemExit) as ex:
        r.update(error_type=type(ex).__name__,error=str(ex)[:550])
        c.write_new(ROOT/'private-error.txt',traceback.format_exc().encode()[-9000:])
    r['attempt_wall_s']=(time.monotonic_ns()-start)/1e9
    raw=(json.dumps(r,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    need(len(raw)<256<<10,'unbounded C103 scalar receipt')
    c.write_new(ROOT/'receipt.json',raw)
    return int(not r['completed'])


if __name__=='__main__':
    raise SystemExit(main())
