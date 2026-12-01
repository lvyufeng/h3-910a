#!/usr/bin/env python3
"""Pika original T2VA-on-FL2VA request hook for a pinned private Omni worker.

No code is patched by importing this module. An explicitly isolated loader may
install the hook on the already allocated pipeline and manager instance. The
request-mode runner uses the original Pika re-noise arithmetic; no native Euler,
Turbo classifier, Ref2VA, reference image or production integration is implied.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import socket

import pika_native_denoise as D
import pika_peft_dynamic as P
import pika_private_runtime as R
import pika_real_manager_canary as C
from pika_tensor_runtime import make_initial_noise

ALIAS='pika-h3-flex-fl2va-6'
ARTIFACT=Path('/home/h3-variants-436-peer/pika-fl2va-adapter.safetensors')
SCOPE='private_pika_t2va_fp16_candidate_fp32_latents_not_ref2va'


def require_geometry(context):
    if context.get('task')!='t2va' or context.get('num_steps')!=6 or context.get('video_shift')!=12 or context.get('audio_shift')!=3:
        raise R.PrivateRuntimeError('independent Pika T2VA request only: 6/12/3; no conditioned task or substitute sampler')
    if any(context.get(x) is not None for x in ('visual_condition','audio_condition','pdd_plan','base_schedule','locked_audio_rows','ref_blocks',
                                                'video_edit_clean_rows','audio_edit_clean_rows','continuation')):
        raise R.PrivateRuntimeError('reference/edit/PDD/native ladder unsupported in this exact T2VA first lane')
    try: t,h,w,a=[context[k] for k in ('latent_t','latent_h','latent_w','audio_t')]
    except KeyError as exc:raise R.PrivateRuntimeError('explicit native geometry is required') from exc
    if any(type(n) is not int or n<=0 for n in (t,h,w,a)) or h%2 or w%2:
        raise R.PrivateRuntimeError('invalid native Pika noise geometry')
    if type(context.get('seed')) is not int or context['seed']<0:raise R.PrivateRuntimeError('nonnegative actual request seed required')
    return t,h,w,a


def runtime_request(pipeline, manager, logical, context, *, torch, publish=None):
    t,h,w,a=require_geometry(context); seed=context['seed']; D.require_guard()
    physical=R.physical_wrapper_names(logical)
    R.require_routing(R.audit_live_manager(manager,physical))
    if (getattr(manager,'_active_adapter_id',None)!=C.LORA_ID or getattr(manager,'_registered_adapters',{}).get(C.LORA_ID) is not pipeline._pika_model):
        raise R.PrivateRuntimeError('request requires this exact pinned active manager adapter')
    if pipeline.partition!='fl2va' or pipeline._fasth3 or pipeline._fasth3_checkpoint:
        raise R.PrivateRuntimeError('actual pipeline must be dedicated FL2VA base with no distilled checkpoint')
    options=getattr(pipeline,'od_config',None)
    if getattr(options,'step_execution',False) or getattr(pipeline,'_model_cpu_offload_modules',None) or getattr(pipeline,'_dlo_residency_controller',None):
        raise R.PrivateRuntimeError('request mode/resident model required')
    checked_context=dict(context)
    # Use native branch assembly only. Its provisional native noise is overridden
    # by a pinned external-shape initial draw below; it is never used by the sampler.
    inputs=pipeline._build_denoise_inputs(**checked_context)
    branch=inputs['branch']
    if any(inputs.get(x) is not None for x in ('pdd_plan','cond_anchor','audio_anchor','video_edit','audio_edit')):
        raise R.PrivateRuntimeError('unexpected native condition/edits or PDD')
    if not bool(branch.update_mask.all()) or not bool(branch.audio_update_mask.all()):
        raise R.PrivateRuntimeError('this first T2VA variant may not contain anchors or locked audio')
    plan=D.build_plan(variant='fl2va', request_seed=seed,latent_grid=(t,h,w),
                      video_noise_shape=(1,t,24,h,w),audio_noise_shape=(1,a,64))
    backend=D.native_torch_backend(torch_module=torch,device=str(pipeline.device))
    converter=D.native_noise_converter()
    vi,au=make_initial_noise(backend,video_shape=plan.video_noise_shape,audio_shape=plan.audio_noise_shape,seed=seed)
    v,aud=converter('video',vi),converter('audio',au)
    if v.dtype!=torch.float32 or aud.dtype!=torch.float32:raise R.PrivateRuntimeError('original FP32 latent state expected')
    pipeline._release_stage_cache()
    result=R.run_six_forward(sampler=D.native_pika_denoise, model=pipeline.transformer,positive=branch,
                           backend=backend,plan=plan,initial_target_video_rows=v,initial_target_audio_rows=aud,
                           request_seed=seed,noise_to_rows=converter,lora_binding='all_312_live_logical_208_physical',publish=publish)['result']
    report=result.summary(); report.update(scope=SCOPE,device_rng=str(pipeline.device),native_rng_used_for_pika=False,full_vae_or_av_verified=False)
    torch.npu.synchronize()
    print('H3_PIKA_REAL_REQUEST '+json.dumps(report,sort_keys=True),flush=True)
    pipeline._release_stage_cache()
    return pipeline._unpack_denoised_rows(branch,result.video_rows,result.audio_rows,latent_t=t,latent_h=h,latent_w=w,audio_t=a)


def bind_adapter(pipeline, *, lora_request, lora_path, dtype):
    """Loader hook for exactly one distinct adapter in the actual manager ABI."""
    import torch
    from importlib import import_module

    p=Path(lora_path)
    if p!=ARTIFACT or p.resolve()!=p or dtype!=torch.float16 or int(lora_request.lora_int_id)!=C.LORA_ID:
        raise R.PrivateRuntimeError('wrong original FL2VA Pika artifact/FP16 candidate/id')
    C.require_exact_artifact(p,P.FL2VA_ADAPTER_SHA256)
    header=C.load_real_header(p); spec=P.spec_from_real_header(header); lora=import_module('vllm_omni.diffusion.models.minimax_h3.lora')
    model=C._build_peft_lora_model({'torch':torch,'safetensors':import_module('safetensors'),
                    'vllm_omni.diffusion.models.minimax_h3.lora':lora},p,spec)
    C._pack_fc1(lora,model); C._audit_lora_model(model,spec)
    R.physical_wrapper_names(model.loras)
    pipeline._pika_model=model
    return model,C._peft_helper(lora,spec)


def activate_worker(worker, cls, backend):
    """Called only by the new private DiffusionWorker after its real model load."""
    import torch
    from vllm_omni.lora.request import LoRARequest

    if os.environ.get('H3_PIKA_PRIVATE_PROFILE')!=ALIAS or socket.gethostname()!='ascend58' or str(backend.value).lower()!='peft':
        raise R.PrivateRuntimeError('isolated Pika PEFT worker only')
    pipe=worker.model_runner.pipeline
    if pipe is None or pipe.partition!='fl2va' or worker.od_config.lora_path is not None:
        raise R.PrivateRuntimeError('use the explicit independent runtime with no static CLI lora')
    if not torch.distributed.is_initialized() or torch.distributed.get_world_size()!=8 or torch.npu.get_device_name(worker.device)!='Ascend910A':
        raise R.PrivateRuntimeError('must bind real 910A TP8 isolated worker')
    manager=cls(pipeline=pipe,device=worker.device,dtype=worker.od_config.dtype,max_cached_adapters=1,lora_path=None,lora_scale=1.0)
    restore=attach(pipe,manager,source=Path(inspect.getsourcefile(type(pipe))).resolve())
    static_request=LoRARequest(lora_name=ALIAS,lora_int_id=C.LORA_ID,lora_path=str(ARTIFACT))
    try:
        manager.set_active_adapter(static_request,1.0)
        result=R.require_routing(R.audit_live_manager(manager,R.physical_wrapper_names(pipe._pika_model.loras)))
        # Server requests carry no explicit loader selector. A dedicated manager
        # instance keeps this one adapter resident, while any alternate request-
        # level adapter or scale is refused (not ignored or silently substituted).
        activate=manager.set_active_adapter
        def require_fixed(lora_request,lora_scale=1.0):
            if lora_request is not None or float(lora_scale)!=1.0:
                raise R.PrivateRuntimeError('dedicated Pika does not accept request LoRA/scale changes')
            activate(static_request,1.0)
        manager.set_active_adapter=require_fixed
        worker.lora_manager=manager
    except BaseException:
        restore()
        raise
    print('H3_PIKA_REAL_BIND '+json.dumps({'rank':torch.distributed.get_rank(),'logical':312,'physical':208,'routing':result,
                                         'alias':ALIAS,'precision':'fp16-candidate','scope':SCOPE},sort_keys=True),flush=True)


WORKER_PIN='ba93ac7c418325e67f4a8a73732dc7f3727a738066759f131bc64d66195f9302'
WORKER_ANCHOR='        lora_backend = self.od_config.lora_backend\n'
WORKER_INSERT=WORKER_ANCHOR+'''        import os as _pika_os
        if _pika_os.environ.get("H3_PIKA_PRIVATE_PROFILE"):
            from pika_request_hook import activate_worker
            activate_worker(self, DiffusionLoRAManager, lora_backend)
            return
'''


def patch_worker(data):
    if hashlib.sha256(data).hexdigest()!=WORKER_PIN:raise R.PrivateRuntimeError('worker source is not the exact audited revision')
    src=data.decode()
    if src.count(WORKER_ANCHOR)!=1:raise R.PrivateRuntimeError('unexpected actual worker manager init anchor')
    out=src.replace(WORKER_ANCHOR,WORKER_INSERT,1); compile(out,'diffusion_worker.py','exec');return out.encode()


def attach(pipeline, manager, *, source):
    """Use exact native object identities; caller owns lifecycle/served alias.

    No HTTP or worker registration is attempted here. The actual worker must
    call this before enabling any request, and must guarantee independent PID,
    static adapter ID/path, model ABI and same-generation hardware.
    """
    if socket.gethostname()!='ascend58' or not type(pipeline).__module__.startswith('vllm_omni.') or manager.pipeline is not pipeline:
        raise R.PrivateRuntimeError('only exact separately leased native pipeline/manager pair')
    source=Path(source)
    if source!=Path(inspect.getsourcefile(type(pipeline))).resolve():raise R.PrivateRuntimeError('wrong bound pipeline source')
    R.verify_pinned_pipeline(source)
    if hasattr(pipeline,'_pika_model'):raise R.PrivateRuntimeError('separate new private pipeline instance required')
    old_loader,old_validate,old_diffuse=[getattr(pipeline,x) for x in ('_load_diffusion_lora_adapter','_validate_diffusion_lora_binding','diffuse')]
    before=R.classifier_snapshot(pipeline)
    def loader(**kw):
        model,helper=bind_adapter(pipeline,**kw)
        R.assert_classifiers_untouched(pipeline,before,adapter_id=model.id)
        return model,helper
    def validate(**kw):
        model=kw['lora_model']; logical=kw['bound_lora_names']
        if model is not pipeline._pika_model or len(logical)!=312 or set(model.loras)!=set(logical):
            raise R.PrivateRuntimeError('complete all-312 Pika manager bind required; no baseline fallback')
    def request(**kw):
        import torch

        if not hasattr(pipeline,'_pika_model'):raise R.PrivateRuntimeError('Pika was not activated')
        R.assert_classifiers_untouched(pipeline,before,adapter_id=pipeline._pika_model.id)
        return runtime_request(pipeline,manager,pipeline._pika_model.loras,kw,torch=torch)
    slots=('_load_diffusion_lora_adapter','_validate_diffusion_lora_binding','diffuse')
    for n,fn in zip(slots,(loader,validate,request)):object.__setattr__(pipeline,n,fn)
    def restore():
        for n,fn in zip(slots,(old_loader,old_validate,old_diffuse)):object.__setattr__(pipeline,n,fn)
        if hasattr(pipeline,'_pika_model'):object.__delattr__(pipeline,'_pika_model')
    return restore
